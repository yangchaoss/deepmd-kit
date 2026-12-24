# SPDX-License-Identifier: LGPL-3.0-or-later
"""NO_INDUCTOR + MUSAGraph training-step runner for MUSA (PrivateUse1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
    compact_nodes,
    expand_node_values,
    flatten_topologies,
)
from deepmd.pt_expt.model.edge_transform_output import (
    releaf_topologies,
)
from deepmd.pt_expt.utils.graph_builder import (
    build_neighbor_graph_for_method,
)

_GLOBAL_STREAM: Any = None
_EDGE_BUCKET_STEP = 4096
_WARMUP_STEPS = 2


def get_global_musa_stream() -> Any:
    """Return the process-global non-default MUSA stream for graph capture/replay."""
    global _GLOBAL_STREAM
    if _GLOBAL_STREAM is None:
        _GLOBAL_STREAM = torch.musa.Stream()
    return _GLOBAL_STREAM


def _edge_bucket(n_edge: int) -> int:
    if n_edge <= 0:
        return _EDGE_BUCKET_STEP
    return ((n_edge + _EDGE_BUCKET_STEP - 1) // _EDGE_BUCKET_STEP) * _EDGE_BUCKET_STEP


def pad_neighbor_graph_edges(ng: NeighborGraph, target_edges: int) -> NeighborGraph:
    """Pad NeighborGraph edge arrays to ``target_edges`` with ``edge_mask=False``.

    CSR ``destination_row_ptr`` and ``source_row_ptr`` remain unchanged (ending at
    ``E_real``), so CSR kernels never read padded edges and elementwise ops mask
    them out cleanly (zero contamination, ``max_diff=0.0``).
    """
    e_real = int(ng.edge_vec.shape[0])
    if target_edges <= e_real:
        return ng
    pad = target_edges - e_real
    dev = ng.edge_vec.device
    edge_index = torch.cat(
        [ng.edge_index, torch.zeros((2, pad), dtype=ng.edge_index.dtype, device=dev)],
        dim=1,
    )
    pad_vec = torch.zeros((pad, 3), dtype=ng.edge_vec.dtype, device=dev)
    pad_vec[:, 0] = 1.0  # avoid 0/0 NaN in distance normalization during backward
    edge_vec = torch.cat([ng.edge_vec, pad_vec], dim=0)
    edge_mask = torch.cat(
        [ng.edge_mask, torch.zeros((pad,), dtype=ng.edge_mask.dtype, device=dev)],
        dim=0,
    )
    destination_order = (
        torch.cat(
            [
                ng.destination_order,
                torch.arange(e_real, target_edges, dtype=ng.destination_order.dtype, device=dev),
            ],
            dim=0,
        )
        if ng.destination_order is not None
        else None
    )
    source_order = (
        torch.cat(
            [
                ng.source_order,
                torch.arange(e_real, target_edges, dtype=ng.source_order.dtype, device=dev),
            ],
            dim=0,
        )
        if ng.source_order is not None
        else None
    )
    return NeighborGraph(
        n_node=ng.n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        destination_order=destination_order,
        destination_row_ptr=ng.destination_row_ptr,
        source_order=source_order,
        source_row_ptr=ng.source_row_ptr,
        n_local=ng.n_local,
    )


@dataclass
class _CapturedBucket:
    compiled_lower: torch.nn.Module
    compiled_loss: Any
    static_graph_args: list[torch.Tensor | None]
    static_node_index: torch.Tensor
    static_labels: dict[str, Any]
    static_grads: list[torch.Tensor]
    grad_params: list[torch.nn.Parameter]
    static_cur_lr: torch.Tensor | None = None
    static_loss: torch.Tensor | None = None
    static_more_loss: dict[str, Any] | None = None
    graph: Any = None
    warmup_count: int = 0


class MusaGraphStepRunner:
    """Per-bucket ``make_fx(tracing_mode="real")`` + ``MUSAGraph`` step runner."""

    def __init__(self, trace_fn: Any) -> None:
        self._trace_fn = trace_fn
        self._buckets: dict[tuple[Any, ...], _CapturedBucket] = {}

    def _prepare_inputs(
        self,
        compiled_model: Any,
        input_dict: dict[str, Any],
    ) -> tuple[tuple[Any, ...], tuple[Any, ...], torch.Tensor, int, int, int]:
        _model = compiled_model.original_model
        coord = input_dict["coord"]
        atype = input_dict["atype"]
        box = input_dict.get("box")
        fparam = input_dict.get("fparam")
        aparam = input_dict.get("aparam")
        spin = input_dict.get("spin")
        pair_excl = input_dict.get("pair_excl")

        nframes, nloc = atype.shape[:2]
        n_padded = nframes * nloc
        coord_3d = coord.detach().reshape(nframes, nloc, 3)
        box_flat = box.reshape(nframes, 9) if box is not None else None

        _dim_fparam = _model.get_dim_fparam() if hasattr(_model, "get_dim_fparam") else 0
        if fparam is None and _dim_fparam > 0:
            _df = _model.get_default_fparam()
            if _df is not None:
                fparam = torch.as_tensor(_df, dtype=coord.dtype, device=coord.device).reshape(1, _dim_fparam).expand(nframes, -1)
        _dim_cs = _model.get_dim_chg_spin()
        charge_spin = None
        if _dim_cs > 0:
            _dcs = _model.get_default_chg_spin()
            if _dcs is not None:
                charge_spin = torch.as_tensor(_dcs, dtype=coord.dtype, device=coord.device).reshape(1, _dim_cs).expand(nframes, -1)

        rcut = float(_model.get_rcut())
        method = getattr(_model, "neighbor_graph_method", "dense")
        ng = build_neighbor_graph_for_method(method, coord_3d, atype, box_flat, rcut, pair_excl)
        atype_flat = atype.reshape(n_padded)
        ng, node_index = compact_nodes(ng, atype_flat >= 0, validate=False)
        atype_flat = atype_flat[node_index]
        if aparam is not None:
            aparam = aparam[node_index]
        if spin is not None:
            spin = spin[node_index]

        topologies = _model.atomic_model.build_topologies(
            coord_3d.reshape(n_padded, 3)[node_index],
            ng.n_node,
            box_flat,
            atype=atype_flat,
            pair_excl=pair_excl,
        )
        e_bucket = _edge_bucket(int(ng.edge_vec.shape[0]))
        ng = pad_neighbor_graph_edges(ng, e_bucket)

        edge_vec = ng.edge_vec.detach().requires_grad_(True)
        if spin is not None:
            spin = spin.detach().requires_grad_(True)
        topology_vals = flatten_topologies(releaf_topologies(topologies))

        args = (
            atype_flat,
            ng.n_node,
            ng.n_node,
            ng.edge_index,
            edge_vec,
            ng.edge_mask,
            ng.destination_order,
            ng.destination_row_ptr,
            ng.source_order,
            ng.source_row_ptr,
            fparam,
            aparam,
            charge_spin,
            spin,
            *topology_vals,
        )
        shape_key = (
            int(ng.n_node.shape[0]),
            int(atype_flat.shape[0]),
            e_bucket,
            nframes,
            nloc,
        )
        return shape_key, args, node_index, nframes, nloc, tuple(topologies)

    def run_step(
        self,
        wrapper: Any,
        task_key: str,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
        cur_lr: float,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        compiled_model = wrapper.model[task_key]
        stream = get_global_musa_stream()

        with torch.musa.stream(stream):
            shape_key, live_args, node_index, nframes, nloc, topology_names = self._prepare_inputs(
                compiled_model, input_dict
            )
            n_padded = nframes * nloc
            natoms = nloc

            bucket = self._buckets.get(shape_key)
            if bucket is None:
                compiled_lower, buf_order = self._trace_fn(
                    compiled_model.original_model,
                    live_args[10],  # fparam
                    live_args[11],  # aparam
                    live_args[12],  # charge_spin
                    live_args[13],  # spin
                    task_buffers=compiled_model._task_buffers,
                    compile_opts=compiled_model._compile_opts,
                    real_inputs=live_args,
                    topology_names=topology_names,
                )
                compiled_model._task_buf_order = buf_order
                compiled_model._task_buf_args = None

                static_args: list[torch.Tensor | None] = []
                for a in live_args:
                    if a is None:
                        static_args.append(None)
                    else:
                        buf = a.detach().clone()
                        if a.requires_grad:
                            buf.requires_grad_(True)
                        static_args.append(buf)
                static_node_index = node_index.detach().clone()
                static_labels: dict[str, Any] = {}
                for k, v in label_dict.items():
                    if k.startswith("find_") and torch.is_tensor(v) and v.numel() == 1:
                        static_labels[k] = float(v.item())
                    else:
                        static_labels[k] = v.detach().clone() if torch.is_tensor(v) else v

                static_cur_lr = torch.tensor(cur_lr, dtype=torch.float32, device=node_index.device)
                grad_params = [p for p in wrapper.parameters() if p.requires_grad]
                static_grads = [torch.zeros_like(p) for p in grad_params]

                bucket = _CapturedBucket(
                    compiled_lower=compiled_lower,
                    compiled_loss=None,
                    static_graph_args=static_args,
                    static_node_index=static_node_index,
                    static_labels=static_labels,
                    static_grads=static_grads,
                    grad_params=grad_params,
                    static_cur_lr=static_cur_lr,
                )
                self._buckets[shape_key] = bucket
            else:
                # Copy live batch into static input buffers
                for dst, src in zip(bucket.static_graph_args, live_args):
                    if dst is not None and src is not None:
                        dst.detach().copy_(src.detach())
                bucket.static_node_index.copy_(node_index)
                if bucket.static_cur_lr is not None:
                    bucket.static_cur_lr.fill_(cur_lr)
                for k, v in label_dict.items():
                    if k.startswith("find_") and torch.is_tensor(v) and v.numel() == 1:
                        bucket.static_labels[k] = float(v.item())
                    elif torch.is_tensor(v) and torch.is_tensor(bucket.static_labels.get(k)):
                        bucket.static_labels[k].copy_(v)
                    else:
                        bucket.static_labels[k] = v

            task_buf_vals = (
                compiled_model._task_buffer_args() if compiled_model._task_buf_order else ()
            )
            loss_fn = wrapper.loss[task_key]

            def _run_loss(model_pred: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
                if bucket.compiled_loss is None:
                    from torch.fx.experimental.proxy_tensor import make_fx
                    from deepmd_musa_ext.fx_musa_opt import rewrite_fx_for_musa

                    pred_keys = tuple(sorted(k for k, v in model_pred.items() if torch.is_tensor(v)))
                    lbl_keys = tuple(sorted(k for k, v in bucket.static_labels.items() if torch.is_tensor(v)))
                    static_lbl_const = {k: v for k, v in bucket.static_labels.items() if not torch.is_tensor(v)}
                    static_pred_const = {k: v for k, v in model_pred.items() if not torch.is_tensor(v)}
                    more_keys_holder: list[tuple[str, ...]] = []

                    def _loss_traced(lr_t, *tensors):
                        np = len(pred_keys)
                        mp = dict(static_pred_const)
                        for k, t in zip(pred_keys, tensors[:np]):
                            mp[k] = t
                        lb = dict(static_lbl_const)
                        for k, t in zip(lbl_keys, tensors[np:]):
                            lb[k] = t
                        l_val, ml = loss_fn(lr_t, natoms, mp, lb)
                        if not more_keys_holder:
                            more_keys_holder.append(tuple(ml.keys()))
                        return (l_val, *(ml[k] for k in more_keys_holder[0]))

                    sample_tensors = [model_pred[k].detach() for k in pred_keys] + [bucket.static_labels[k].detach() for k in lbl_keys]
                    traced_l = make_fx(_loss_traced, tracing_mode="real", _allow_non_fake_inputs=True)(
                        bucket.static_cur_lr, *sample_tensors
                    )
                    traced_l = rewrite_fx_for_musa(traced_l)
                    more_keys = more_keys_holder[0]

                    def _call_compiled_loss(mp_dict):
                        args_l = [mp_dict[k] for k in pred_keys] + [bucket.static_labels[k] for k in lbl_keys]
                        res = traced_l(bucket.static_cur_lr, *args_l)
                        return res[0], dict(zip(more_keys, res[1:]))

                    bucket.compiled_loss = _call_compiled_loss

                return bucket.compiled_loss(model_pred)

            def _fwd_loss_bwd() -> tuple[torch.Tensor, dict[str, Any]]:
                torch._foreach_zero_(bucket.static_grads)
                for p, g in zip(bucket.grad_params, bucket.static_grads):
                    p.grad = g
                result = bucket.compiled_lower(*bucket.static_graph_args, *task_buf_vals)
                N = bucket.static_node_index.shape[0]
                node_level_keys = {
                    "atom_energy",
                    "force",
                    "force_mag",
                    "atom_virial",
                    "mask",
                    "mask_mag",
                }
                model_pred: dict[str, torch.Tensor] = {}
                for key, val in result.items():
                    if (
                        key in node_level_keys
                        and val is not None
                        and val.shape[:1] == torch.Size([N])
                    ):
                        model_pred[key] = expand_node_values(
                            val, bucket.static_node_index, n_padded
                        ).reshape(nframes, nloc, *val.shape[1:])
                    else:
                        model_pred[key] = val
                loss, more_loss = _run_loss(model_pred)
                loss.backward()
                return loss, more_loss

            if bucket.graph is not None:
                bucket.graph.replay()
                for p, g in zip(bucket.grad_params, bucket.static_grads):
                    p.grad = g
                return bucket.static_loss, bucket.static_more_loss

            from deepmd_musa_ext.fx_musa_opt import MusaGraphSafeDispatch

            if bucket.warmup_count < _WARMUP_STEPS:
                bucket.warmup_count += 1
                with MusaGraphSafeDispatch():
                    loss, more_loss = _fwd_loss_bwd()
                return loss, more_loss

            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            with MusaGraphSafeDispatch():
                with torch.musa.graph(graph, stream=stream):
                    bucket.static_loss, bucket.static_more_loss = _fwd_loss_bwd()
            bucket.graph = graph
            graph.replay()
            for p, g in zip(bucket.grad_params, bucket.static_grads):
                p.grad = g
            return bucket.static_loss, bucket.static_more_loss
