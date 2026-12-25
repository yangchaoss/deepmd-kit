# SPDX-License-Identifier: LGPL-3.0-or-later
"""NO_INDUCTOR + full_gm (fwd + bwd1 + loss + bwd2) + MUSAGraph step runner for MUSA."""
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


def _build_dst_csr(dst: torch.Tensor, n_cap: int) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.argsort(dst, dim=0, stable=True)
    counts = (
        dst.new_zeros(n_cap, dtype=torch.int32)
        .index_add(0, dst, torch.ones(dst.shape[0], dtype=torch.int32, device=dst.device))
        .to(torch.int64)
    )
    row_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
    return order, row_ptr


def pad_neighbor_graph_edges(ng: NeighborGraph, target_edges: int) -> NeighborGraph:
    """Pad NeighborGraph edge arrays to ``target_edges`` with ``edge_mask=False``."""
    e_real = int(ng.edge_vec.shape[0])
    dev = ng.edge_vec.device
    n_cap = (
        int(ng.destination_row_ptr.shape[0]) - 1
        if ng.destination_row_ptr is not None
        else max(1, int(ng.n_node.sum()))
    )
    if target_edges <= e_real:
        if ng.destination_order is None or ng.destination_row_ptr is None:
            dst_order, dst_row_ptr = _build_dst_csr(ng.edge_index[1], max(1, n_cap))
            return NeighborGraph(
                n_node=ng.n_node,
                edge_index=ng.edge_index,
                edge_vec=ng.edge_vec,
                edge_mask=ng.edge_mask,
                destination_order=dst_order,
                destination_row_ptr=dst_row_ptr,
                source_order=ng.source_order,
                source_row_ptr=ng.source_row_ptr,
                n_local=ng.n_local,
            )
        return ng
    pad = target_edges - e_real
    pad_idx = torch.arange(pad, dtype=ng.edge_index.dtype, device=dev) % max(1, n_cap)
    edge_index = torch.cat(
        [ng.edge_index, torch.stack([pad_idx, pad_idx], dim=0)],
        dim=1,
    )
    pad_vec = torch.zeros((pad, 3), dtype=ng.edge_vec.dtype, device=dev)
    pad_vec[:, 0] = 1.0  # avoid 0/0 NaN in distance normalization during backward
    edge_vec = torch.cat([ng.edge_vec, pad_vec], dim=0)
    edge_mask = torch.cat(
        [ng.edge_mask, torch.zeros((pad,), dtype=ng.edge_mask.dtype, device=dev)],
        dim=0,
    )
    destination_order, destination_row_ptr = _build_dst_csr(edge_index[1], max(1, n_cap))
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
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=ng.source_row_ptr,
        n_local=ng.n_local,
    )


@dataclass
class _CapturedBucket:
    full_gm: torch.nn.Module
    more_keys: tuple[str, ...]
    non_none_ga_indices: tuple[int, ...]
    lbl_keys: tuple[str, ...]
    static_graph_args: list[torch.Tensor | None]
    static_node_index: torch.Tensor
    static_labels: dict[str, Any]
    grad_params: list[torch.nn.Parameter]
    static_cur_lr: torch.Tensor
    static_grads: list[torch.Tensor] | None = None
    static_loss: torch.Tensor | None = None
    static_more_loss: dict[str, Any] | None = None
    graph: Any = None
    warmup_count: int = 0
    n_fused: int = 0


class MusaGraphStepRunner:
    """Per-bucket ``full_gm`` (fwd+bwd1+loss+bwd2) + ``selective_fusion`` + ``MUSAGraph`` runner."""

    def __init__(self, trace_fn: Any) -> None:
        self._trace_fn = trace_fn
        self._buckets: dict[tuple[Any, ...], _CapturedBucket] = {}

    def _finalize_prepared_inputs(
        self,
        _model: Any,
        coord_3d: torch.Tensor,
        atype_flat: torch.Tensor,
        box_flat: torch.Tensor | None,
        fparam: Any,
        aparam: Any,
        charge_spin: Any,
        spin: Any,
        pair_excl: Any,
        ng: Any,
        node_index: torch.Tensor,
        nframes: int,
        nloc: int,
    ) -> tuple[Any, ...]:
        n_padded = nframes * nloc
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
        e_real = int(ng.edge_vec.shape[0])
        e_bucket = _edge_bucket(e_real)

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
        return shape_key, ng, args, e_real, e_bucket, node_index, nframes, nloc, tuple(topologies)

    def _prepare_defaults(
        self,
        _model: Any,
        coord: torch.Tensor,
        fparam: Any,
        nframes: int,
    ) -> tuple[Any, Any]:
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
        return fparam, charge_spin

    def _prepare_inputs(
        self,
        compiled_model: Any,
        input_dict: dict[str, Any],
    ) -> tuple[Any, ...]:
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
        fparam, charge_spin = self._prepare_defaults(_model, coord, fparam, nframes)

        rcut = float(_model.get_rcut())
        method = getattr(_model, "neighbor_graph_method", "dense")
        ng = build_neighbor_graph_for_method(method, coord_3d, atype, box_flat, rcut, pair_excl)
        atype_flat = atype.reshape(n_padded)
        if bool((atype_flat >= 0).all()):
            node_index = torch.arange(n_padded, device=atype.device, dtype=torch.int64)
        else:
            ng, node_index = compact_nodes(ng, atype_flat >= 0, validate=False)
        return self._finalize_prepared_inputs(
            _model, coord_3d, atype_flat, box_flat, fparam, aparam, charge_spin, spin, pair_excl,
            ng, node_index, nframes, nloc,
        )

    def _prepare_from_prefetched(
        self,
        compiled_model: Any,
        prefetched: Any,
    ) -> tuple[Any, ...]:
        _model = compiled_model.original_model
        input_dict = prefetched.input_dict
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
        fparam, charge_spin = self._prepare_defaults(_model, coord, fparam, nframes)
        atype_flat = atype.reshape(n_padded)
        return self._finalize_prepared_inputs(
            _model, coord_3d, atype_flat, box_flat, fparam, aparam, charge_spin, spin, pair_excl,
            prefetched.ng, prefetched.node_index, nframes, nloc,
        )

    def _build_full_gm(
        self,
        compiled_model: Any,
        loss_fn: Any,
        pad_args: tuple[Any, ...],
        static_args: list[torch.Tensor | None],
        static_node_index: torch.Tensor,
        static_labels: dict[str, Any],
        static_cur_lr: torch.Tensor,
        grad_params: list[torch.nn.Parameter],
        topology_names: tuple[str, ...],
        nframes: int,
        nloc: int,
        task_buf_vals: tuple[Any, ...],
    ) -> tuple[torch.nn.Module, tuple[str, ...], tuple[int, ...], tuple[str, ...], int]:
        from torch._decomp import get_decompositions
        from torch.fx.experimental.proxy_tensor import make_fx

        compiled_lower_raw, buf_order = self._trace_fn(
            compiled_model.original_model,
            pad_args[10],
            pad_args[11],
            pad_args[12],
            pad_args[13],
            task_buffers=compiled_model._task_buffers,
            compile_opts=compiled_model._compile_opts,
            real_inputs=pad_args,
            topology_names=topology_names,
            skip_post_passes=True,
        )
        compiled_model._task_buf_order = buf_order
        compiled_model._task_buf_args = None
        task_buf_vals = (
            compiled_model._task_buffer_args() if compiled_model._task_buf_order else ()
        )

        non_none_ga_indices = tuple(i for i, a in enumerate(static_args) if a is not None)
        lbl_keys = tuple(sorted(k for k, v in static_labels.items() if torch.is_tensor(v)))
        static_lbl_const = {k: v for k, v in static_labels.items() if not torch.is_tensor(v)}
        n_padded = nframes * nloc
        natoms = nloc
        more_keys_holder: list[tuple[str, ...]] = []
        n_ga = len(non_none_ga_indices)
        n_tb = len(task_buf_vals)

        node_level_keys = {
            "atom_energy",
            "force",
            "force_mag",
            "atom_virial",
            "mask",
            "mask_mag",
        }

        def _full_step_fn(cur_lr_t, node_idx_t, *rest):
            ga_vals = rest[:n_ga]
            tb_vals = rest[n_ga : n_ga + n_tb]
            lbl_vals = rest[n_ga + n_tb :]
            ga: list[Any] = [None] * len(static_args)
            for idx, val in zip(non_none_ga_indices, ga_vals):
                ga[idx] = val
            result = compiled_lower_raw(*ga, *tb_vals)
            N = node_idx_t.shape[0]
            model_pred: dict[str, torch.Tensor] = {}
            for key, val in result.items():
                if (
                    key in node_level_keys
                    and val is not None
                    and val.shape[:1] == torch.Size([N])
                ):
                    model_pred[key] = expand_node_values(val, node_idx_t, n_padded).reshape(
                        nframes, nloc, *val.shape[1:]
                    )
                else:
                    model_pred[key] = val
            lb_dict = dict(static_lbl_const)
            for k, t in zip(lbl_keys, lbl_vals):
                lb_dict[k] = t
            loss, more_loss = loss_fn(cur_lr_t, natoms, model_pred, lb_dict)
            if not more_keys_holder:
                more_keys_holder.append(tuple(more_loss.keys()))
            grads = torch.autograd.grad(loss, grad_params, allow_unused=True)
            out_grads = tuple(
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(grads, grad_params)
            )
            return (loss, *(more_loss[k] for k in more_keys_holder[0]), *out_grads)

        sample_ga = [static_args[i] for i in non_none_ga_indices]
        sample_lbl = [static_labels[k] for k in lbl_keys]
        decomp_table = get_decompositions([torch.ops.aten.silu_backward.default])
        full_gm = make_fx(
            _full_step_fn,
            tracing_mode="real",
            _allow_non_fake_inputs=True,
            decomposition_table=decomp_table,
        )(static_cur_lr, static_node_index, *sample_ga, *task_buf_vals, *sample_lbl)

        dev = static_node_index.device
        for attr_name in dir(full_gm):
            if attr_name.startswith("_tensor_constant"):
                val = getattr(full_gm, attr_name, None)
                if torch.is_tensor(val) and val.device.type == "cpu":
                    setattr(full_gm, attr_name, val.to(dev))

        n_fused = 0
        try:
            from deepmd_musa_ext.selective_fusion import apply_selective_inductor_fusion

            full_gm, n_fused = apply_selective_inductor_fusion(full_gm)
        except ImportError:
            pass
        try:
            from deepmd_musa_ext.triton_2d_fuse import apply_triton_2d_fusion

            full_gm, self._last_t2d_stats = apply_triton_2d_fusion(full_gm)
        except ImportError:
            pass
        try:
            from deepmd_musa_ext.fx_musa_opt import rewrite_fx_for_musa

            full_gm = rewrite_fx_for_musa(full_gm)
        except ImportError:
            pass

        return full_gm, more_keys_holder[0], non_none_ga_indices, lbl_keys, n_fused

    def run_step(
        self,
        wrapper: Any,
        task_key: str,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
        cur_lr: float,
        prefetched: Any = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        compiled_model = wrapper.model[task_key]
        stream = get_global_musa_stream()

        with torch.musa.stream(stream):
            if prefetched is not None:
                shape_key, ng, live_args, e_real, e_bucket, node_index, nframes, nloc, topology_names = self._prepare_from_prefetched(
                    compiled_model, prefetched
                )
            else:
                shape_key, ng, live_args, e_real, e_bucket, node_index, nframes, nloc, topology_names = self._prepare_inputs(
                    compiled_model, input_dict
                )
            bucket = self._buckets.get(shape_key)
            if bucket is None:
                ng_pad = pad_neighbor_graph_edges(ng, e_bucket)
                pad_args = (
                    live_args[0],
                    ng_pad.n_node,
                    ng_pad.n_node,
                    ng_pad.edge_index,
                    ng_pad.edge_vec.detach().requires_grad_(True),
                    ng_pad.edge_mask,
                    ng_pad.destination_order,
                    ng_pad.destination_row_ptr,
                    ng_pad.source_order,
                    ng_pad.source_row_ptr,
                    *live_args[10:],
                )
                static_args: list[torch.Tensor | None] = []
                for a in pad_args:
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

                full_gm, more_keys, non_none_ga_indices, lbl_keys, n_fused = self._build_full_gm(
                    compiled_model,
                    wrapper.loss[task_key],
                    pad_args,
                    static_args,
                    static_node_index,
                    static_labels,
                    static_cur_lr,
                    grad_params,
                    topology_names,
                    nframes,
                    nloc,
                    (),
                )
                bucket = _CapturedBucket(
                    full_gm=full_gm,
                    more_keys=more_keys,
                    non_none_ga_indices=non_none_ga_indices,
                    lbl_keys=lbl_keys,
                    static_graph_args=static_args,
                    static_node_index=static_node_index,
                    static_labels=static_labels,
                    grad_params=grad_params,
                    static_cur_lr=static_cur_lr,
                    n_fused=n_fused,
                )
                self._buckets[shape_key] = bucket
            else:
                for idx, (dst, src) in enumerate(zip(bucket.static_graph_args, live_args)):
                    if dst is None or src is None:
                        continue
                    if idx == 3:
                        dst[:, :e_real].copy_(src)
                        if e_bucket > e_real:
                            n_cap = max(1, int(bucket.static_node_index.shape[0]))
                            pad_idx = (
                                torch.arange(e_bucket - e_real, dtype=dst.dtype, device=dst.device)
                                % n_cap
                            )
                            dst[0, e_real:].copy_(pad_idx)
                            dst[1, e_real:].copy_(pad_idx)
                    elif idx == 4:
                        dst_d = dst.detach()
                        dst_d[:e_real].copy_(src.detach())
                        if e_bucket > e_real:
                            dst_d[e_real:, 0].fill_(1.0)
                            dst_d[e_real:, 1:].zero_()
                    elif idx in (5, 6, 8):
                        dst[:e_real].copy_(src)
                        if e_bucket > e_real:
                            dst[e_real:].zero_()
                    else:
                        dst.detach().copy_(src.detach())
                if (
                    bucket.static_graph_args[6] is not None
                    and bucket.static_graph_args[7] is not None
                    and (live_args[6] is None or live_args[7] is None or e_bucket > e_real)
                ):
                    n_cap = max(1, int(bucket.static_node_index.shape[0]))
                    d_ord, d_rp = _build_dst_csr(bucket.static_graph_args[3][1], n_cap)
                    bucket.static_graph_args[6].copy_(d_ord)
                    bucket.static_graph_args[7].copy_(d_rp)
                bucket.static_node_index.copy_(node_index)
                bucket.static_cur_lr.fill_(cur_lr)
                for k, v in label_dict.items():
                    if k.startswith("find_") and torch.is_tensor(v) and v.numel() == 1:
                        if v.device.type == "cpu":
                            bucket.static_labels[k] = float(v.item())
                    elif torch.is_tensor(v) and torch.is_tensor(bucket.static_labels.get(k)):
                        bucket.static_labels[k].copy_(v)
                    else:
                        bucket.static_labels[k] = v

            task_buf_vals = (
                compiled_model._task_buffer_args() if compiled_model._task_buf_order else ()
            )
            call_ga = [bucket.static_graph_args[i] for i in bucket.non_none_ga_indices]
            call_lbl = [bucket.static_labels[k] for k in bucket.lbl_keys]

            def _exec_full_gm() -> tuple[torch.Tensor, dict[str, Any], list[torch.Tensor]]:
                with torch.no_grad():
                    out = bucket.full_gm(
                        bucket.static_cur_lr,
                        bucket.static_node_index,
                        *call_ga,
                        *task_buf_vals,
                        *call_lbl,
                    )
                n_more = len(bucket.more_keys)
                loss = out[0]
                more_loss = dict(zip(bucket.more_keys, out[1 : 1 + n_more]))
                grads = list(out[1 + n_more :])
                return loss, more_loss, grads

            if bucket.graph is not None:
                bucket.graph.replay()
                for p, g in zip(bucket.grad_params, bucket.static_grads):
                    p.grad = g
                return bucket.static_loss, bucket.static_more_loss

            if bucket.warmup_count < _WARMUP_STEPS:
                bucket.warmup_count += 1
                loss, more_loss, grads = _exec_full_gm()
                for p, g in zip(bucket.grad_params, grads):
                    p.grad = g
                return loss, more_loss

            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                bucket.static_loss, bucket.static_more_loss, bucket.static_grads = _exec_full_gm()
            bucket.graph = graph
            graph.replay()
            for p, g in zip(bucket.grad_params, bucket.static_grads):
                p.grad = g
            return bucket.static_loss, bucket.static_more_loss


@dataclass
class _CapturedOptEntry:
    graph: Any
    static_tot: torch.Tensor | None
    hm_sig: tuple[int, ...] | None = None


class MusaClipOptZeroGraph:
    """Single-MUSAGraph capture/replay for ``clip_grad_norm_ + optimizer.step() + zero_grad()``."""

    def __init__(
        self,
        optimizer: Any,
        scheduler: Any,
        gradient_max_norm: float,
        nonfinite_grad_guard: Any,
    ) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.gradient_max_norm = float(gradient_max_norm)
        self.nonfinite_grad_guard = nonfinite_grad_guard
        self._graphs: dict[tuple[int, ...], _CapturedOptEntry] = {}
        self._warmup_steps = 0
        self._static_lrs: list[torch.Tensor] | None = None
        self._hm_routed = False

    def _ensure_static_lrs(self, device: torch.device) -> list[torch.Tensor]:
        if self._static_lrs is None:
            self._static_lrs = [
                torch.tensor(float(g["lr"]), dtype=torch.float32, device=device)
                for g in self.optimizer.param_groups
            ]
        return self._static_lrs

    @torch.no_grad()
    def step(self, wrapper: Any) -> bool:
        """Run fused ``clip + opt.step + zero_grad`` via MUSAGraph; return False if unsupported."""
        from deepmd.pt.optimizer.hybrid_muon import HybridMuonOptimizer

        is_adam = isinstance(self.optimizer, (torch.optim.Adam, torch.optim.AdamW))
        is_hybrid = isinstance(self.optimizer, HybridMuonOptimizer)
        if not (is_adam or is_hybrid):
            return False

        params = [p for p in wrapper.parameters() if p.grad is not None]
        if not params:
            return False
        grads = [p.grad for p in params]
        ne_grads = [g for g in grads if g.numel() > 0]
        if not ne_grads:
            return False

        device = ne_grads[0].device
        stream = get_global_musa_stream()
        grad_key = tuple(g.data_ptr() for g in grads)
        max_norm = self.gradient_max_norm

        if is_hybrid and not self._hm_routed:
            self.optimizer._build_param_routing()
            self.optimizer._migrate_bias_corrections()
            for grp in self.optimizer.param_groups:
                self.optimizer._ensure_group_tensors(grp, device)
            self._hm_routed = True

        def _clip_and_step(grad_map: dict[int, torch.Tensor] | None) -> torch.Tensor | None:
            tot = None
            if max_norm > 0.0:
                norms = torch._foreach_norm(ne_grads, 2.0)
                tot = torch.linalg.vector_norm(
                    torch.stack([n.float() for n in norms]), 2.0
                )
                coef = (max_norm / (tot + 1e-6)).clamp_max(1.0)
                torch._foreach_mul_(ne_grads, coef)
            if is_adam:
                self.optimizer.step()
            else:
                self.optimizer._step_impl(grad_map)
            return tot

        if self._warmup_steps < _WARMUP_STEPS:
            self._warmup_steps += 1
            if is_adam:
                static_lrs = self._ensure_static_lrs(device)
                orig_lrs = [g["lr"] for g in self.optimizer.param_groups]
                for g, slr, olr in zip(self.optimizer.param_groups, static_lrs, orig_lrs):
                    slr.fill_(float(olr))
                    g["lr"] = slr
                try:
                    tot = _clip_and_step(None)
                finally:
                    for g, olr in zip(self.optimizer.param_groups, orig_lrs):
                        g["lr"] = olr
            else:
                sig, _ = self.optimizer._collect_gradients()
                self.optimizer._prepare_adam_clock(sig)
                for grp in self.optimizer.param_groups:
                    grp["lr_device"].fill_(float(grp["lr"]))
                tot = _clip_and_step({id(p): g for p, g in zip(params, grads)})
            if tot is not None:
                self.nonfinite_grad_guard.update(tot)
            self.scheduler.step()
            return True

        entry = self._graphs.get(grad_key)
        if entry is None:
            grad_map = {id(p): g for p, g in zip(params, grads)} if is_hybrid else None
            hm_sig = None
            if is_adam:
                static_lrs = self._ensure_static_lrs(device)
                orig_lrs = [g["lr"] for g in self.optimizer.param_groups]
                for g, slr, olr in zip(self.optimizer.param_groups, static_lrs, orig_lrs):
                    slr.fill_(float(olr))
                    g["lr"] = slr
            else:
                hm_sig, _ = self.optimizer._collect_gradients()
                self.optimizer._prepare_adam_clock(hm_sig)
                for grp in self.optimizer.param_groups:
                    grp["lr_device"].fill_(float(grp["lr"]))

            try:
                torch.musa.synchronize()
                graph = torch.musa.MUSAGraph()
                with torch.musa.graph(graph, stream=stream):
                    static_tot = _clip_and_step(grad_map)
                    torch._foreach_zero_(ne_grads)
            finally:
                if is_adam:
                    for g, olr in zip(self.optimizer.param_groups, orig_lrs):
                        g["lr"] = olr

            entry = _CapturedOptEntry(graph=graph, static_tot=static_tot, hm_sig=hm_sig)
            self._graphs[grad_key] = entry
        else:
            if is_adam:
                static_lrs = self._ensure_static_lrs(device)
                for g, slr in zip(self.optimizer.param_groups, static_lrs):
                    slr.fill_(float(g["lr"]))
            else:
                self.optimizer._prepare_adam_clock(entry.hm_sig)
                for grp in self.optimizer.param_groups:
                    grp["lr_device"].fill_(float(grp["lr"]))

        entry.graph.replay()
        if entry.static_tot is not None:
            self.nonfinite_grad_guard.update(entry.static_tot)
        self.scheduler.step()
        return True
