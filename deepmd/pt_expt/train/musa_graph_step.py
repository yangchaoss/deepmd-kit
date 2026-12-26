# SPDX-License-Identifier: LGPL-3.0-or-later
"""NO_INDUCTOR + full_gm (fwd + bwd1 + loss + bwd2) + MUSAGraph step runner for MUSA."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import struct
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
_WARMUP_STEPS = 1

try:
    import triton
    import triton.language as tl

    _TRITON_COPY_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_COPY_AVAILABLE = False

if _TRITON_COPY_AVAILABLE:

    @triton.jit
    def _mt_copy_u32_16_kernel(
        s0: tl.int64, d0: tl.int64, w0: tl.int64,
        s1: tl.int64, d1: tl.int64, w1: tl.int64,
        s2: tl.int64, d2: tl.int64, w2: tl.int64,
        s3: tl.int64, d3: tl.int64, w3: tl.int64,
        s4: tl.int64, d4: tl.int64, w4: tl.int64,
        s5: tl.int64, d5: tl.int64, w5: tl.int64,
        s6: tl.int64, d6: tl.int64, w6: tl.int64,
        s7: tl.int64, d7: tl.int64, w7: tl.int64,
        s8: tl.int64, d8: tl.int64, w8: tl.int64,
        s9: tl.int64, d9: tl.int64, w9: tl.int64,
        s10: tl.int64, d10: tl.int64, w10: tl.int64,
        s11: tl.int64, d11: tl.int64, w11: tl.int64,
        s12: tl.int64, d12: tl.int64, w12: tl.int64,
        s13: tl.int64, d13: tl.int64, w13: tl.int64,
        s14: tl.int64, d14: tl.int64, w14: tl.int64,
        s15: tl.int64, d15: tl.int64, w15: tl.int64,
        sp0: tl.int64, sv0: tl.uint32, sp1: tl.int64, sv1: tl.uint32,
        BLOCK: tl.constexpr,
    ):
        tid = tl.program_id(0)
        cid = tl.program_id(1)
        offs = cid * BLOCK + tl.arange(0, BLOCK)
        if tid == 0 and cid == 0:
            mask_s = offs == 0
            if sp0 != 0:
                tl.store(sp0.to(tl.pointer_type(tl.uint32)) + offs, sv0, mask=mask_s)
            if sp1 != 0:
                tl.store(sp1.to(tl.pointer_type(tl.uint32)) + offs, sv1, mask=mask_s)
        sp = tl.where(tid == 0, s0, tl.where(tid == 1, s1, tl.where(tid == 2, s2, tl.where(tid == 3, s3,
             tl.where(tid == 4, s4, tl.where(tid == 5, s5, tl.where(tid == 6, s6, tl.where(tid == 7, s7,
             tl.where(tid == 8, s8, tl.where(tid == 9, s9, tl.where(tid == 10, s10, tl.where(tid == 11, s11,
             tl.where(tid == 12, s12, tl.where(tid == 13, s13, tl.where(tid == 14, s14, s15)))))))))))))))
        dp = tl.where(tid == 0, d0, tl.where(tid == 1, d1, tl.where(tid == 2, d2, tl.where(tid == 3, d3,
             tl.where(tid == 4, d4, tl.where(tid == 5, d5, tl.where(tid == 6, d6, tl.where(tid == 7, d7,
             tl.where(tid == 8, d8, tl.where(tid == 9, d9, tl.where(tid == 10, d10, tl.where(tid == 11, d11,
             tl.where(tid == 12, d12, tl.where(tid == 13, d13, tl.where(tid == 14, d14, d15)))))))))))))))
        nw = tl.where(tid == 0, w0, tl.where(tid == 1, w1, tl.where(tid == 2, w2, tl.where(tid == 3, w3,
             tl.where(tid == 4, w4, tl.where(tid == 5, w5, tl.where(tid == 6, w6, tl.where(tid == 7, w7,
             tl.where(tid == 8, w8, tl.where(tid == 9, w9, tl.where(tid == 10, w10, tl.where(tid == 11, w11,
             tl.where(tid == 12, w12, tl.where(tid == 13, w13, tl.where(tid == 14, w14, w15)))))))))))))))
        if cid * BLOCK >= nw:
            return
        mask = offs < nw
        src_base = sp.to(tl.pointer_type(tl.uint32))
        dst_base = dp.to(tl.pointer_type(tl.uint32))
        val = tl.load(src_base + offs, mask=mask)
        tl.store(dst_base + offs, val, mask=mask)


    @triton.jit
    def _mt_zero_ptr_kernel(ptrs_ptr, numels_ptr, BLOCK: tl.constexpr):
        tid = tl.program_id(0)
        cid = tl.program_id(1)
        nw = tl.load(numels_ptr + tid)
        if cid * BLOCK >= nw:
            return
        base = tl.load(ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        offs = cid * BLOCK + tl.arange(0, BLOCK)
        tl.store(base + offs, 0.0, mask=offs < nw)

    @triton.jit
    def _mt_norm_sq_ptr_kernel(ptrs_ptr, numels_ptr, out_sq_ptr, BLOCK: tl.constexpr):
        tid = tl.program_id(0)
        nw = tl.load(numels_ptr + tid)
        base = tl.load(ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, nw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            v = tl.load(base + offs, mask=offs < nw, other=0.0)
            acc += v * v
        tl.store(out_sq_ptr + tid, tl.sum(acc, axis=0))

    @triton.jit
    def _mt_clip_reduce_kernel(
        out_sq_ptr,
        coef_ptr,
        nf_ptr,
        max_norm,
        n_tensors: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        sq = tl.load(out_sq_ptr + offs, mask=offs < n_tensors, other=0.0)
        tot = tl.sqrt(tl.sum(sq, axis=0))
        coef = max_norm / (tot + 1e-6)
        coef = tl.minimum(coef, 1.0)
        tl.store(coef_ptr, coef)
        is_nf = (tot * 0.0) != 0.0
        if is_nf:
            tl.store(nf_ptr, 1)


    @triton.jit
    def _mt_mul_ptr_kernel(ptrs_ptr, numels_ptr, coef_ptr, BLOCK: tl.constexpr):
        tid = tl.program_id(0)
        cid = tl.program_id(1)
        nw = tl.load(numels_ptr + tid)
        if cid * BLOCK >= nw:
            return
        coef = tl.load(coef_ptr)
        base = tl.load(ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        offs = cid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < nw
        v = tl.load(base + offs, mask=mask)
        tl.store(base + offs, v * coef, mask=mask)


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _batched_copy_same_shape(
    bucket: Any,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    scalar_writes: list[tuple[torch.Tensor, float]] | None = None,
) -> None:
    """Copy ``src -> dst`` for same-shape, same-dtype tensor pairs with 0 H2D DMA."""
    sw = list(scalar_writes) if scalar_writes else []
    if not pairs:
        for t, v in sw:
            t.fill_(v)
        return
    if not _TRITON_COPY_AVAILABLE or len(pairs) < 2:
        for dst, src in pairs:
            dst.copy_(src)
        for t, v in sw:
            t.fill_(v)
        return

    mt_pairs: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    fallback: list[tuple[torch.Tensor, torch.Tensor]] = []
    for dst, src in pairs:
        nbytes = dst.numel() * dst.element_size()
        if (
            nbytes > 0
            and (nbytes & 3) == 0
            and dst.is_contiguous()
            and src.is_contiguous()
            and (dst.data_ptr() & 3) == 0
            and (src.data_ptr() & 3) == 0
        ):
            mt_pairs.append((dst, src, nbytes >> 2))
        else:
            fallback.append((dst, src))

    sw_idx = 0
    block = 1024
    for start in range(0, len(mt_pairs), 16):
        chunk = mt_pairs[start : start + 16]
        if len(chunk) < 2:
            for dst, src, _ in chunk:
                dst.copy_(src)
            continue
        args: list[int] = []
        max_words = 1
        for dst, src, nwords in chunk:
            args.extend((src.data_ptr(), dst.data_ptr(), nwords))
            if nwords > max_words:
                max_words = nwords
        while len(args) < 48:
            args.extend((0, 0, 0))
        sp0, sv0, sp1, sv1 = 0, 0, 0, 0
        if sw_idx < len(sw) and sw[sw_idx][0].dtype == torch.float32:
            sp0, sv0 = sw[sw_idx][0].data_ptr(), _f32_to_u32(sw[sw_idx][1])
            sw_idx += 1
        if sw_idx < len(sw) and sw[sw_idx][0].dtype == torch.float32:
            sp1, sv1 = sw[sw_idx][0].data_ptr(), _f32_to_u32(sw[sw_idx][1])
            sw_idx += 1
        grid = (len(chunk), (max_words + block - 1) // block)
        _mt_copy_u32_16_kernel[grid](
            *args,
            int(sp0),
            int(sv0),
            int(sp1),
            int(sv1),
            BLOCK=block,
        )

    for dst, src in fallback:
        dst.copy_(src)
    while sw_idx < len(sw):
        t, v = sw[sw_idx]
        t.fill_(v)
        sw_idx += 1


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
        need_dst = ng.destination_order is None or ng.destination_row_ptr is None
        need_src = ng.source_order is None or ng.source_row_ptr is None
        if need_dst or need_src:
            dst_order, dst_row_ptr = (
                _build_dst_csr(ng.edge_index[1], max(1, n_cap))
                if need_dst
                else (ng.destination_order, ng.destination_row_ptr)
            )
            src_order, src_row_ptr = (
                _build_dst_csr(ng.edge_index[0], max(1, n_cap))
                if need_src
                else (ng.source_order, ng.source_row_ptr)
            )
            return NeighborGraph(
                n_node=ng.n_node,
                edge_index=ng.edge_index,
                edge_vec=ng.edge_vec,
                edge_mask=ng.edge_mask,
                destination_order=dst_order,
                destination_row_ptr=dst_row_ptr,
                source_order=src_order,
                source_row_ptr=src_row_ptr,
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
    source_order, source_row_ptr = _build_dst_csr(edge_index[0], max(1, n_cap))
    return NeighborGraph(
        n_node=ng.n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        destination_order=destination_order,
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=source_row_ptr,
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
        self._shared_static_grads: dict[
            tuple[str, str, tuple[int, ...]], list[torch.Tensor]
        ] = {}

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
        identity_node_index: bool = False,
    ) -> tuple[Any, ...]:
        n_padded = nframes * nloc
        coord_flat = coord_3d.reshape(n_padded, 3)
        if not identity_node_index:
            atype_flat = atype_flat[node_index]
            coord_flat = coord_flat[node_index]
            if aparam is not None:
                aparam = aparam[node_index]
            if spin is not None:
                spin = spin[node_index]

        topologies = _model.atomic_model.build_topologies(
            coord_flat,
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
            identity_node_index=getattr(prefetched, "identity_node_index", False),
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
        extra_lr_tensor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        compiled_model = wrapper.model[task_key]
        stream = get_global_musa_stream()
        mm_policy = getattr(wrapper, "matmul_precision", None)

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
            mm_ctx = (
                mm_policy.applied(training=True)
                if mm_policy is not None and (bucket is None or bucket.graph is None)
                else nullcontext()
            )
            with mm_ctx:
                return self._run_step_with_bucket(
                    wrapper,
                    compiled_model,
                    task_key,
                    shape_key,
                    bucket,
                    ng,
                    live_args,
                    e_real,
                    e_bucket,
                    node_index,
                    nframes,
                    nloc,
                    topology_names,
                    label_dict,
                    cur_lr,
                    stream,
                    extra_lr_tensor=extra_lr_tensor,
                )

    def _run_step_with_bucket(
        self,
        wrapper: Any,
        compiled_model: Any,
        task_key: str,
        shape_key: Any,
        bucket: _CapturedBucket | None,
        ng: Any,
        live_args: tuple[Any, ...],
        e_real: int,
        e_bucket: int,
        node_index: torch.Tensor,
        nframes: int,
        nloc: int,
        topology_names: tuple[str, ...],
        label_dict: dict[str, Any],
        cur_lr: float,
        stream: Any,
        extra_lr_tensor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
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
                if e_bucket == e_real:
                    plan = getattr(bucket, "_fast_copy_plan", None) if bucket.graph is not None else None
                    if plan is not None:
                        slots_spec, args_buf, grid, sp0, sp1, const_lbl_keys = plan
                        ok = True
                        for k in const_lbl_keys:
                            v = label_dict.get(k)
                            if torch.is_tensor(v) and v.numel() == 1 and v.device.type == "cpu":
                                bucket.static_labels[k] = float(v.item())
                            elif v is not None and not torch.is_tensor(v):
                                bucket.static_labels[k] = v
                        for kind, key, a_idx, exp_shape, exp_dtype in slots_spec:
                            if kind == 0:
                                src = live_args[key].detach()
                            elif kind == 1:
                                src = node_index.detach()
                            else:
                                src = label_dict[key].detach()
                            if (
                                src.shape != exp_shape
                                or src.dtype != exp_dtype
                                or not src.is_contiguous()
                            ):
                                ok = False
                                break
                            ptr = src.data_ptr()
                            if (ptr & 3) != 0:
                                ok = False
                                break
                            args_buf[a_idx] = ptr
                        if ok:
                            sv0 = _f32_to_u32(cur_lr) if sp0 != 0 else 0
                            sv1 = sv0 if sp1 != 0 else 0
                            _mt_copy_u32_16_kernel[grid](
                                *args_buf,
                                int(sp0),
                                int(sv0),
                                int(sp1),
                                int(sv1),
                                BLOCK=1024,
                            )
                            bucket.graph.replay()
                            for p, g in zip(bucket.grad_params, bucket.static_grads):
                                p.grad = g
                            return bucket.static_loss, bucket.static_more_loss
                        bucket._fast_copy_plan = None

                    copy_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                    slots_meta: list[tuple[int, Any, torch.Tensor, torch.Size, torch.dtype]] = []
                    const_lbl: list[str] = []
                    can_cache = (
                        bucket.graph is not None
                        and _TRITON_COPY_AVAILABLE
                        and bucket.static_cur_lr.dtype == torch.float32
                        and (extra_lr_tensor is None or extra_lr_tensor.dtype == torch.float32)
                    )
                    for idx, (dst, src) in enumerate(zip(bucket.static_graph_args, live_args)):
                        if dst is None or src is None:
                            continue
                        d_t = dst.detach()
                        s_t = src.detach()
                        if d_t.shape == s_t.shape and d_t.dtype == s_t.dtype:
                            copy_pairs.append((d_t, s_t))
                            if can_cache:
                                slots_meta.append((0, idx, d_t, d_t.shape, d_t.dtype))
                        else:
                            d_t.copy_(s_t)
                            can_cache = False
                    ni_d = bucket.static_node_index.detach()
                    ni_s = node_index.detach()
                    if ni_d.shape == ni_s.shape and ni_d.dtype == ni_s.dtype:
                        copy_pairs.append((ni_d, ni_s))
                        if can_cache:
                            slots_meta.append((1, 0, ni_d, ni_d.shape, ni_d.dtype))
                    else:
                        ni_d.copy_(ni_s)
                        can_cache = False
                    for k, v in label_dict.items():
                        if k.startswith("find_") and torch.is_tensor(v) and v.numel() == 1:
                            if v.device.type == "cpu":
                                bucket.static_labels[k] = float(v.item())
                            if can_cache:
                                const_lbl.append(k)
                        elif torch.is_tensor(v) and torch.is_tensor(bucket.static_labels.get(k)):
                            ld = bucket.static_labels[k].detach()
                            ls = v.detach()
                            if ld.shape == ls.shape and ld.dtype == ls.dtype:
                                copy_pairs.append((ld, ls))
                                if can_cache:
                                    slots_meta.append((2, k, ld, ld.shape, ld.dtype))
                            else:
                                ld.copy_(ls)
                                can_cache = False
                        else:
                            bucket.static_labels[k] = v
                            if can_cache:
                                const_lbl.append(k)
                    scalar_writes: list[tuple[torch.Tensor, float]] = [
                        (bucket.static_cur_lr, cur_lr)
                    ]
                    if extra_lr_tensor is not None:
                        scalar_writes.append((extra_lr_tensor, cur_lr))
                    _batched_copy_same_shape(bucket, copy_pairs, scalar_writes)
                    if can_cache and 2 <= len(slots_meta) <= 16:
                        args_buf = [0] * 48
                        slots_spec = []
                        max_words = 1
                        valid_plan = True
                        for i, (kind, key, d_t, exp_shape, exp_dtype) in enumerate(slots_meta):
                            nbytes = d_t.numel() * d_t.element_size()
                            d_ptr = d_t.data_ptr()
                            if nbytes <= 0 or (nbytes & 3) != 0 or not d_t.is_contiguous() or (d_ptr & 3) != 0:
                                valid_plan = False
                                break
                            nwords = nbytes >> 2
                            if nwords > max_words:
                                max_words = nwords
                            args_buf[i * 3 + 1] = d_ptr
                            args_buf[i * 3 + 2] = nwords
                            slots_spec.append((kind, key, i * 3, exp_shape, exp_dtype))
                        if valid_plan:
                            sp0 = bucket.static_cur_lr.data_ptr()
                            sp1 = extra_lr_tensor.data_ptr() if extra_lr_tensor is not None else 0
                            grid = (len(slots_spec), (max_words + 1023) // 1024)
                            bucket._fast_copy_plan = (
                                tuple(slots_spec),
                                args_buf,
                                grid,
                                sp0,
                                sp1,
                                tuple(const_lbl),
                            )
                else:
                    for idx, (dst, src) in enumerate(zip(bucket.static_graph_args, live_args)):
                        if dst is None or src is None:
                            continue
                        if idx == 3:
                            dst[:, :e_real].copy_(src)
                            if e_bucket > e_real:
                                n_cap = max(1, int(bucket.static_node_index.shape[0]))
                                pad_cache = getattr(bucket, "_pad_idx_cache", None)
                                if pad_cache is None:
                                    pad_cache = {}
                                    bucket._pad_idx_cache = pad_cache
                                pad_key = (e_real, e_bucket, n_cap)
                                pad_idx = pad_cache.get(pad_key)
                                if pad_idx is None:
                                    pad_idx = (
                                        torch.arange(
                                            e_bucket - e_real,
                                            dtype=dst.dtype,
                                            device=dst.device,
                                        )
                                        % n_cap
                                    )
                                    pad_cache[pad_key] = pad_idx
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

            if bucket.graph is not None:
                bucket.graph.replay()
                for p, g in zip(bucket.grad_params, bucket.static_grads):
                    p.grad = g
                return bucket.static_loss, bucket.static_more_loss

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
                grads = [
                    g if g.is_contiguous() else g.contiguous()
                    for g in out[1 + n_more :]
                ]
                return loss, more_loss, grads

            if bucket.warmup_count < _WARMUP_STEPS:
                bucket.warmup_count += 1
                loss, more_loss, grads = _exec_full_gm()
                for p, g in zip(bucket.grad_params, grads):
                    p.grad = g
                return loss, more_loss

            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                loss, more_loss, grads = _exec_full_gm()
                grad_key = (
                    str(task_key),
                    str(grads[0].device) if grads else str(DEVICE),
                    tuple(id(p) for p in bucket.grad_params),
                )
                cached = self._shared_static_grads.get(grad_key)
                if cached is not None and len(cached) == len(grads) and all(
                    dst.device == src.device
                    and dst.data_ptr() == src.data_ptr()
                    and dst.shape == src.shape
                    and dst.dtype == src.dtype
                    for dst, src in zip(cached, grads)
                ):
                    grads = cached
                else:
                    self._shared_static_grads[grad_key] = grads
                bucket.static_loss = loss
                bucket.static_more_loss = more_loss
                bucket.static_grads = grads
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
    ptr_ctx: tuple[Any, ...] | None = None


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
        self._warmups_by_key: dict[tuple[int, ...], int] = {}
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

        params = getattr(self, "_cached_grad_params", None)
        if params is None or any(p.grad is None for p in params):
            params = [p for p in wrapper.parameters() if p.grad is not None]
            if not params:
                return False
            self._cached_grad_params = params
        grads = [p.grad for p in params]
        ne_indices = getattr(self, "_cached_ne_indices", None)
        if ne_indices is None:
            ne_indices = tuple(i for i, g in enumerate(grads) if g.numel() > 0)
            if not ne_indices:
                return False
            self._cached_ne_indices = ne_indices
        ne_grads = [grads[i] for i in ne_indices]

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

        use_triton_ptrs = (
            _TRITON_COPY_AVAILABLE
            and len(ne_grads) >= 40
            and all(
                g.dtype == torch.float32 and g.is_contiguous() and (g.data_ptr() & 3) == 0
                for g in ne_grads
            )
        )

        def _clip_and_step(
            grad_map: dict[int, torch.Tensor] | None,
            ptr_ctx: tuple[Any, ...] | None = None,
        ) -> torch.Tensor | None:
            tot = None
            if max_norm > 0.0:
                if ptr_ctx is not None:
                    ptrs_t, numels_t, out_sq_t, coef_t, nf_u8_t, n_t, max_blk, red_blk = ptr_ctx
                    _mt_norm_sq_ptr_kernel[(n_t,)](ptrs_t, numels_t, out_sq_t, BLOCK=1024)
                    _mt_clip_reduce_kernel[(1,)](
                        out_sq_t, coef_t, nf_u8_t, max_norm, n_tensors=n_t, BLOCK=red_blk
                    )
                    _mt_mul_ptr_kernel[(n_t, max_blk)](ptrs_t, numels_t, coef_t, BLOCK=1024)
                else:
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

        entry = self._graphs.get(grad_key)
        if entry is None:
            warmups = self._warmups_by_key.get(grad_key, 0)
            if warmups < _WARMUP_STEPS:
                self._warmups_by_key[grad_key] = warmups + 1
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
            self._warmups_by_key.pop(grad_key, None)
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
                if is_hybrid and hasattr(self.optimizer, "_warm_magma_triton_cache"):
                    self.optimizer._warm_magma_triton_cache(grad_map, device)
                if max_norm > 0.0 and self.nonfinite_grad_guard._nonfinite is None:
                    self.nonfinite_grad_guard._nonfinite = torch.zeros(
                        (), dtype=torch.bool, device=device
                    )
                ptr_ctx = None
                if use_triton_ptrs:
                    n_t = len(ne_grads)
                    ptrs_t = torch.tensor(
                        [g.data_ptr() for g in ne_grads], dtype=torch.int64, device=device
                    )
                    numels_t = torch.tensor(
                        [g.numel() for g in ne_grads], dtype=torch.int64, device=device
                    )
                    max_blk = (max(g.numel() for g in ne_grads) + 1023) // 1024
                    red_blk = 1 << (max(1, n_t) - 1).bit_length()
                    out_sq_t = torch.empty((n_t,), dtype=torch.float32, device=device)
                    coef_t = torch.empty((), dtype=torch.float32, device=device)
                    nf_u8_t = (
                        self.nonfinite_grad_guard._nonfinite.view(torch.uint8)
                        if self.nonfinite_grad_guard._nonfinite is not None
                        else torch.zeros((), dtype=torch.uint8, device=device)
                    )
                    ptr_ctx = (
                        ptrs_t, numels_t, out_sq_t, coef_t, nf_u8_t, n_t, max_blk, red_blk
                    )
                    # Warm up Triton kernels on dummy buffers so ne_grads are untouched before capture.
                    _d_val = torch.zeros((1,), dtype=torch.float32, device=device)
                    _d_ptrs = torch.tensor([_d_val.data_ptr()], dtype=torch.int64, device=device)
                    _d_num = torch.tensor([1], dtype=torch.int64, device=device)
                    _d_nf = torch.zeros((), dtype=torch.uint8, device=device)
                    if max_norm > 0.0:
                        out_sq_t.zero_()
                        _mt_norm_sq_ptr_kernel[(1,)](_d_ptrs, _d_num, out_sq_t, BLOCK=1024)
                        _mt_clip_reduce_kernel[(1,)](
                            out_sq_t, coef_t, _d_nf, max_norm, n_tensors=n_t, BLOCK=red_blk
                        )
                        _mt_mul_ptr_kernel[(1, 1)](_d_ptrs, _d_num, coef_t, BLOCK=1024)
                    _mt_zero_ptr_kernel[(1, 1)](_d_ptrs, _d_num, BLOCK=1024)
                    torch.musa.synchronize()
                graph = torch.musa.MUSAGraph()
                with torch.musa.graph(graph, stream=stream):
                    static_tot = _clip_and_step(grad_map, ptr_ctx=ptr_ctx)
                    if static_tot is not None:
                        self.nonfinite_grad_guard._nonfinite.logical_or_(
                            (static_tot * 0.0).ne(0.0)
                        )
                    if ptr_ctx is not None:
                        _mt_zero_ptr_kernel[(ptr_ctx[5], ptr_ctx[6])](
                            ptr_ctx[0], ptr_ctx[1], BLOCK=1024
                        )
                    else:
                        torch._foreach_zero_(ne_grads)
            finally:
                if is_adam:
                    for g, olr in zip(self.optimizer.param_groups, orig_lrs):
                        g["lr"] = olr

            entry = _CapturedOptEntry(graph=graph, static_tot=static_tot, hm_sig=hm_sig, ptr_ctx=ptr_ctx)
            self._graphs[grad_key] = entry
        else:
            if is_adam:
                static_lrs = self._ensure_static_lrs(device)
                for g, slr in zip(self.optimizer.param_groups, static_lrs):
                    slr.fill_(float(g["lr"]))
            else:
                self.optimizer._prepare_adam_clock(entry.hm_sig)
                pre_synced = getattr(self, "_lr_pre_synced_val", None)
                self._lr_pre_synced_val = None
                if not (
                    pre_synced is not None
                    and len(self.optimizer.param_groups) == 1
                    and float(self.optimizer.param_groups[0]["lr"]) == pre_synced
                ):
                    for grp in self.optimizer.param_groups:
                        grp["lr_device"].fill_(float(grp["lr"]))

        entry.graph.replay()
        self.scheduler.step()
        return True
