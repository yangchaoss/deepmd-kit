# SPDX-License-Identifier: LGPL-3.0-or-later
"""Async H2D + NeighborGraph prefetcher on a dedicated MUSA stream."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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


def _to_device_async(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        if obj.device == device:
            return obj
        if obj.device.type == "cpu" and not obj.is_pinned():
            obj = obj.pin_memory()
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device_async(v, device) for k, v in obj.items()}
    return obj


class AsyncPrepPrefetcher:
    """Overlap step ``t+1`` H2D + ``build_neighbor_graph`` with step ``t`` compute."""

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

    def _prepare_sync(
        self,
        model: Any,
        input_dict_cpu: dict[str, Any],
        label_dict_cpu: dict[str, Any],
    ) -> PrefetchedBatch:
        atype_cpu = input_dict_cpu["atype"]
        all_real_cpu = bool((atype_cpu >= 0).all()) if torch.is_tensor(atype_cpu) and atype_cpu.device.type == "cpu" else None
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
        if all_real_cpu if all_real_cpu is not None else bool((atype_flat >= 0).all()):
            node_index = torch.arange(n_padded, device=self.device, dtype=torch.int64)
        else:
            ng, node_index = compact_nodes(ng, atype_flat >= 0, validate=False)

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
        )

    def submit(
        self,
        model: Any,
        input_dict_cpu: dict[str, Any],
        label_dict_cpu: dict[str, Any],
    ) -> None:
        """Schedule step ``t+1`` H2D + neighbor graph build on ``prep_stream``."""
        if self._pending is not None:
            raise RuntimeError("Previous prefetched batch was not consumed")
        if self.prep_stream is None:
            self._pending = self._prepare_sync(model, input_dict_cpu, label_dict_cpu)
            return
        ctx = (
            torch.musa.stream(self.prep_stream)
            if self.device.type == "musa"
            else torch.cuda.stream(self.prep_stream)
        )
        with ctx:
            self._pending = self._prepare_sync(model, input_dict_cpu, label_dict_cpu)

    def consume(self, compute_stream: Any = None) -> PrefetchedBatch:
        """Wait for the prefetched batch on ``compute_stream`` and return it."""
        if self._pending is None:
            raise RuntimeError("No prefetched batch pending")
        batch = self._pending
        self._pending = None
        if batch.ready_event is not None:
            if compute_stream is None:
                compute_stream = (
                    torch.musa.current_stream(self.device)
                    if self.device.type == "musa"
                    else torch.cuda.current_stream(self.device)
                )
            compute_stream.wait_event(batch.ready_event)
        return batch
