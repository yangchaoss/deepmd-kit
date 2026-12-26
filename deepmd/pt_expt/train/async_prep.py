# SPDX-License-Identifier: LGPL-3.0-or-later
"""Async CPU fetch + pinned-H2D + NeighborGraph prefetcher on a dedicated MUSA stream."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

import torch

from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph, compact_nodes
from deepmd.pt_expt.utils.graph_builder import build_neighbor_graph_for_method


@dataclass
class PrefetchedBatch:
    """One prefetched step ready for consumption on the compute stream."""

    ng: NeighborGraph
    node_index: torch.Tensor
    input_dict: dict[str, Any]
    label_dict: dict[str, Any]
    ready_event: Any
    identity_node_index: bool = False


def _pin_cpu_tensors(obj: Any) -> Any:
    if torch.is_tensor(obj):
        if obj.device.type == "cpu" and not obj.is_pinned():
            try:
                return obj.pin_memory()
            except Exception:
                return obj
        return obj
    if isinstance(obj, dict):
        return {k: _pin_cpu_tensors(v) for k, v in obj.items()}
    return obj


def _to_device_async(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        if obj.device == device:
            return obj
        if obj.device.type == "cpu" and not obj.is_pinned():
            try:
                obj = obj.pin_memory()
            except Exception:
                pass
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device_async(v, device) for k, v in obj.items()}
    return obj


class AsyncPrepPrefetcher:
    """Overlap step ``t+1`` CPU data fetch + pinning with step ``t`` compute, then launch H2D + neighbor graph on ``prep_stream``."""

    def __init__(self, device: torch.device | str = "musa:0") -> None:
        self.device = torch.device(device)
        self.prep_stream = (
            torch.musa.Stream(device=self.device)
            if self.device.type == "musa"
            else torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        self._pending: PrefetchedBatch | None = None
        self._pending_cpu: Future[tuple[Any, dict[str, Any], dict[str, Any], bool | None]] | None = None
        self._executor: ThreadPoolExecutor | None = None

    def has_pending(self) -> bool:
        """Return whether a prefetched batch is pending or in flight."""
        return self._pending is not None or self._pending_cpu is not None

    def _prepare_sync(
        self,
        model: Any,
        input_dict_cpu: dict[str, Any],
        label_dict_cpu: dict[str, Any],
        all_real_cpu: bool | None = None,
    ) -> PrefetchedBatch:
        if all_real_cpu is None:
            atype_cpu = input_dict_cpu["atype"]
            all_real_cpu = (
                bool((atype_cpu >= 0).all())
                if torch.is_tensor(atype_cpu) and atype_cpu.device.type == "cpu"
                else None
            )
        input_gpu = _to_device_async(input_dict_cpu, self.device)
        label_gpu = _to_device_async(label_dict_cpu, self.device)

        coord = input_gpu["coord"]
        atype = input_gpu["atype"]
        box = input_gpu.get("box")
        pair_excl = input_gpu.get("pair_excl")

        nframes, nloc = atype.shape[:2]
        n_padded = nframes * nloc
        coord_3d = coord.detach().reshape(nframes, nloc, 3)
        box_flat = box.reshape(nframes, 9) if box is not None else None
        rcut = float(model.get_rcut())
        method = getattr(model, "neighbor_graph_method", "dense")

        ng = build_neighbor_graph_for_method(
            method, coord_3d, atype, box_flat, rcut, pair_excl
        )
        atype_flat = atype.reshape(n_padded)
        identity_node_index = (
            bool(all_real_cpu) if all_real_cpu is not None else bool((atype_flat >= 0).all())
        )
        if identity_node_index:
            node_index = torch.arange(n_padded, device=self.device, dtype=torch.int64)
        else:
            ng, node_index = compact_nodes(ng, atype_flat >= 0, validate=False)

        from deepmd.pt_expt.train.musa_graph_step import (
            _edge_bucket,
            pad_neighbor_graph_edges,
        )

        e_real = int(ng.edge_vec.shape[0])
        e_bucket = _edge_bucket(e_real)
        if e_bucket > e_real:
            ng = pad_neighbor_graph_edges(ng, e_bucket)

        if self.device.type == "musa":
            ev = torch.musa.Event()
            ev.record(self.prep_stream)
        elif self.device.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(self.prep_stream)
        else:
            ev = None

        return PrefetchedBatch(
            ng=ng,
            node_index=node_index,
            input_dict=input_gpu,
            label_dict=label_gpu,
            ready_event=ev,
            identity_node_index=identity_node_index,
        )

    def _run_on_prep_stream(
        self,
        model: Any,
        input_dict_cpu: dict[str, Any],
        label_dict_cpu: dict[str, Any],
        all_real_cpu: bool | None = None,
    ) -> PrefetchedBatch:
        if self.prep_stream is None:
            return self._prepare_sync(model, input_dict_cpu, label_dict_cpu, all_real_cpu)
        ctx = (
            torch.musa.stream(self.prep_stream)
            if self.device.type == "musa"
            else torch.cuda.stream(self.prep_stream)
        )
        with ctx:
            return self._prepare_sync(model, input_dict_cpu, label_dict_cpu, all_real_cpu)

    def submit(
        self,
        model: Any,
        input_dict_cpu: dict[str, Any],
        label_dict_cpu: dict[str, Any],
    ) -> None:
        """Schedule step ``t+1`` H2D + neighbor graph build on ``prep_stream``."""
        if self.has_pending():
            raise RuntimeError("Previous prefetched batch was not consumed")
        self._pending = self._run_on_prep_stream(model, input_dict_cpu, label_dict_cpu)

    def submit_async(
        self,
        model: Any,
        fetch_fn: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
    ) -> None:
        """Offload step ``t+1`` CPU data fetch + pinning to a worker thread (no MUSA calls off-thread)."""
        if self.has_pending():
            raise RuntimeError("Previous prefetched batch was not consumed")
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="dp-async-prep"
            )

        def _cpu_worker() -> PrefetchedBatch:
            if self.device.type == "musa":
                torch.musa.set_device(self.device)
            elif self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            inp_cpu, lbl_cpu = fetch_fn()
            atype_cpu = inp_cpu["atype"]
            all_real = (
                bool((atype_cpu >= 0).all())
                if torch.is_tensor(atype_cpu) and atype_cpu.device.type == "cpu"
                else None
            )
            from deepmd.pt_expt.train.musa_graph_step import (
                _edge_bucket,
                pad_neighbor_graph_edges,
            )

            def _build_and_pad() -> (
                tuple[Any, torch.Tensor, dict[str, Any], dict[str, Any]]
            ):
                inp_gpu = _to_device_async(inp_cpu, self.device)
                lbl_gpu = _to_device_async(lbl_cpu, self.device)
                coord = inp_gpu["coord"]
                atype = inp_gpu["atype"]
                box = inp_gpu.get("box")
                pair_excl = inp_gpu.get("pair_excl")
                nframes, nloc = atype.shape[:2]
                n_padded = nframes * nloc
                coord_3d = coord.detach().reshape(nframes, nloc, 3)
                box_flat = box.reshape(nframes, 9) if box is not None else None
                rcut = float(model.get_rcut())
                method = getattr(model, "neighbor_graph_method", "dense")
                ng = build_neighbor_graph_for_method(
                    method, coord_3d, atype, box_flat, rcut, pair_excl
                )
                atype_flat = atype.reshape(n_padded)
                if (
                    all_real
                    if all_real is not None
                    else bool((atype_flat >= 0).all())
                ):
                    node_index = torch.arange(
                        n_padded, device=self.device, dtype=torch.int64
                    )
                else:
                    ng, node_index = compact_nodes(
                        ng, atype_flat >= 0, validate=False
                    )
                e_real = int(ng.edge_vec.shape[0])
                e_bucket = _edge_bucket(e_real)
                if e_bucket > e_real:
                    ng = pad_neighbor_graph_edges(ng, e_bucket)
                return ng, node_index, inp_gpu, lbl_gpu

            if self.prep_stream is not None:
                ctx = (
                    torch.musa.stream(self.prep_stream)
                    if self.device.type == "musa"
                    else torch.cuda.stream(self.prep_stream)
                )
                with ctx:
                    ng, node_index, inp_gpu, lbl_gpu = _build_and_pad()
                    ev = (
                        torch.musa.Event()
                        if self.device.type == "musa"
                        else torch.cuda.Event()
                    )
                    ev.record(self.prep_stream)
            else:
                ng, node_index, inp_gpu, lbl_gpu = _build_and_pad()
                ev = None

            return PrefetchedBatch(
                ng=ng,
                node_index=node_index,
                input_dict=inp_gpu,
                label_dict=lbl_gpu,
                ready_event=ev,
            )

        self._pending_cpu = self._executor.submit(_cpu_worker)

    def consume(self, compute_stream: Any = None) -> PrefetchedBatch:
        """Wait for the prefetched batch on ``compute_stream`` and return it."""
        if compute_stream is None and self.device.type in ("musa", "cuda"):
            compute_stream = (
                torch.musa.current_stream(self.device)
                if self.device.type == "musa"
                else torch.cuda.current_stream(self.device)
            )
        if self._pending_cpu is not None:
            future, self._pending_cpu = self._pending_cpu, None
            batch = future.result()
        elif self._pending is not None:
            batch = self._pending
            self._pending = None
        else:
            raise RuntimeError("No prefetched batch pending")
        if batch.ready_event is not None:
            compute_stream.wait_event(batch.ready_event)
        return batch

    def close(self) -> None:
        """Shut down the background worker thread if active."""
        if self._pending_cpu is not None:
            try:
                self._pending_cpu.result()
            except Exception:
                pass
            self._pending_cpu = None
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
