# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-agnostic schema, FakeTensor, and 1st/2nd-order autograd contracts
for the unified DPA4 / SeZM native operators.

Every operator lives on the ``deepmd::`` library namespace.  Device plugins
(CUDA, MUSA, CPU, etc.) register their own ``TORCH_LIBRARY_IMPL(deepmd, <KEY>, ...)``
kernels behind these schemas, while this module supplies the single shared
Python-level contract:

- ``sezm_so2_value_{fwd,bwd,bwd2}``
- ``dpa4_grid_pair{,_backward}``
- ``dpa4_zonal_scatter{,_backward}``
- ``dpa4_flash_atten_{fwd,bwd,bwd2}``
- ``dpa4_segment_softmax_{fwd,bwd,bwd2}``
- ``dpa4_equiv_rmsnorm_{fwd,bwd,bwd2}``
"""

from __future__ import (
    annotations,
)

from collections.abc import (
    Callable,
)
from functools import (
    cache,
)
from typing import (
    Any,
)

import torch
from torch import (
    Tensor,
)

__all__ = [
    "dpa4_equiv_rmsnorm",
    "dpa4_flash_atten",
    "dpa4_grid_pair",
    "dpa4_segment_softmax",
    "dpa4_zonal_scatter",
    "ensure_registered",
]

_LIB = torch.library.Library("deepmd", "FRAGMENT")

_SCHEMAS: tuple[tuple[str, str], ...] = (
    # 1. sezm_so2_value_{fwd,bwd,bwd2}
    (
        "sezm_so2_value_fwd",
        "sezm_so2_value_fwd(Tensor x, Tensor src, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, int lmax, int n_focus, "
        "int rank, bool apply_alpha, float softmax_tau, float label_smoothing, "
        "float norm_eps) "
        "-> (Tensor x_out, Tensor z_all, Tensor u_final, Tensor alpha)",
    ),
    (
        "sezm_so2_value_bwd",
        "sezm_so2_value_bwd(Tensor grad_x_local, Tensor x, Tensor src, "
        "Tensor src_order, Tensor src_rowptr, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, "
        "Tensor z_all, Tensor u_final, Tensor alpha, Tensor? h_z, "
        "Tensor? h_uf, Tensor? h_alpha, int lmax, int n_focus, int rank, "
        "bool apply_alpha, float softmax_tau, float label_smoothing, "
        "float norm_eps, bool keep_state, bool with_weights) "
        "-> (Tensor grad_x, Tensor grad_runs, Tensor grad_kc, "
        "Tensor grad_cb, Tensor grad_w_fc, Tensor grad_bias, "
        "Tensor grad_w0_all, Tensor grad_w1_all, Tensor grad_gw_all, "
        "Tensor kept_grad_u0, Tensor kept_upstream, Tensor kept_grad_z, "
        "Tensor kept_gate_logit, Tensor kept_grad_alpha_mix, "
        "Tensor grad_scale)",
    ),
    (
        "sezm_so2_value_bwd2",
        "sezm_so2_value_bwd2(Tensor h_gx, Tensor? h_gruns, Tensor? h_gkc, "
        "Tensor grad_x_local, Tensor x, Tensor src, Tensor src_order, "
        "Tensor src_rowptr, Tensor runs, Tensor kc, Tensor cb, Tensor? w_fc, "
        "Tensor? fc_bias, Tensor? norm_scale, Tensor w0_all, Tensor w1_all, "
        "Tensor gw_all, Tensor x_local, Tensor z_all, Tensor u_final, "
        "Tensor alpha, Tensor? kept_grad_u0, Tensor? kept_upstream, "
        "Tensor? kept_grad_z, Tensor? kept_gate_logit, "
        "Tensor? kept_grad_alpha_mix, int lmax, int n_focus, int rank, "
        "bool apply_alpha, float softmax_tau, float label_smoothing, "
        "float norm_eps) "
        "-> (Tensor grad_grad_x_local, Tensor gx2, Tensor gruns2, Tensor gkc2, "
        "Tensor gcb2, Tensor gwfc2, Tensor gbias2, Tensor gscale2, "
        "Tensor gw02, Tensor gw12, Tensor ggw2, Tensor gxl2, Tensor galpha2, "
        "Tensor gz2, Tensor guf2)",
    ),
    # 2. dpa4_grid_pair{,_backward}
    (
        "dpa4_grid_pair",
        "dpa4_grid_pair(Tensor left, Tensor right, Tensor to_grid, "
        "Tensor from_grid) -> Tensor",
    ),
    (
        "dpa4_grid_pair_backward",
        "dpa4_grid_pair_backward(Tensor grad_out, Tensor left, Tensor right, "
        "Tensor to_grid, Tensor from_grid) -> (Tensor g_left, Tensor g_right)",
    ),
    # 3. dpa4_zonal_scatter{,_backward}
    (
        "dpa4_zonal_scatter",
        "dpa4_zonal_scatter(Tensor zonal, Tensor radial, Tensor dst, "
        "Tensor dst_order, Tensor dst_rowptr, Tensor node_scale, "
        "SymInt node_count) -> Tensor",
    ),
    (
        "dpa4_zonal_scatter_backward",
        "dpa4_zonal_scatter_backward(Tensor grad_out, Tensor zonal, "
        "Tensor radial, Tensor dst, Tensor node_scale) -> "
        "(Tensor g_zonal, Tensor g_radial)",
    ),
    # 4. dpa4_flash_atten_{fwd,bwd,bwd2}
    (
        "dpa4_flash_atten_fwd",
        "dpa4_flash_atten_fwd(Tensor x_local, Tensor wigner_dt, "
        "Tensor rescale, Tensor alpha, Tensor order, Tensor row_ptr, "
        "Tensor dst, int lmax, int n_head) -> Tensor",
    ),
    (
        "dpa4_flash_atten_bwd",
        "dpa4_flash_atten_bwd(Tensor grad_pre_gate, Tensor x_local, "
        "Tensor wigner_dt, Tensor rescale, Tensor alpha, Tensor order, "
        "Tensor row_ptr, Tensor dst, int lmax, int n_head) "
        "-> (Tensor grad_x_local, Tensor grad_wigner_dt, Tensor grad_alpha)",
    ),
    (
        "dpa4_flash_atten_bwd2",
        "dpa4_flash_atten_bwd2(Tensor grad_pre_gate, Tensor x_local, "
        "Tensor? h_x, Tensor wigner_dt, Tensor? h_wigner, Tensor rescale, "
        "Tensor alpha, Tensor? h_alpha, Tensor order, Tensor row_ptr, "
        "Tensor dst, int lmax, int n_head) "
        "-> (Tensor grad_grad_out, Tensor grad_x, Tensor grad_wigner, "
        "Tensor grad_alpha)",
    ),
    # 5. dpa4_segment_softmax_{fwd,bwd,bwd2}
    (
        "dpa4_segment_softmax_fwd",
        "dpa4_segment_softmax_fwd(Tensor logits, Tensor edge_env, "
        "Tensor null_logit, Tensor order, Tensor row_ptr, Tensor dst) "
        "-> (Tensor alpha, Tensor alpha_null)",
    ),
    (
        "dpa4_segment_softmax_bwd",
        "dpa4_segment_softmax_bwd(Tensor galpha, Tensor logits, "
        "Tensor edge_env, Tensor null_logit, Tensor alpha, Tensor alpha_null, "
        "Tensor order, Tensor row_ptr) "
        "-> (Tensor glogit, Tensor genv, Tensor gnull)",
    ),
    (
        "dpa4_segment_softmax_bwd2",
        "dpa4_segment_softmax_bwd2(Tensor? h_logit, Tensor? h_env, "
        "Tensor? h_null, Tensor galpha, Tensor alpha, Tensor alpha_null, "
        "Tensor edge_env, Tensor order, Tensor row_ptr) "
        "-> (Tensor dgalpha, Tensor dlogit, Tensor denv, Tensor dnull)",
    ),
    # 6. dpa4_equiv_rmsnorm_{fwd,bwd,bwd2}
    (
        "dpa4_equiv_rmsnorm_fwd",
        "dpa4_equiv_rmsnorm_fwd(Tensor x, Tensor balance_weight, "
        "Tensor adam_scale, Tensor expand_index, Tensor bias, float eps) "
        "-> (Tensor out, Tensor inv_rms, Tensor x0_mean)",
    ),
    (
        "dpa4_equiv_rmsnorm_bwd",
        "dpa4_equiv_rmsnorm_bwd(Tensor grad_out, Tensor x, "
        "Tensor balance_weight, Tensor adam_scale, Tensor expand_index, "
        "Tensor inv_rms, Tensor x0_mean) "
        "-> (Tensor grad_x, Tensor grad_scale, Tensor grad_bias)",
    ),
    (
        "dpa4_equiv_rmsnorm_bwd2",
        "dpa4_equiv_rmsnorm_bwd2(Tensor? h_gx, Tensor? h_gscale, "
        "Tensor? h_gbias, Tensor grad_out, Tensor x, Tensor balance_weight, "
        "Tensor adam_scale, Tensor expand_index, Tensor inv_rms, "
        "Tensor x0_mean) "
        "-> (Tensor grad_grad_out, Tensor gx2, Tensor gscale2)",
    ),
)


def _define_if_missing(op_name: str, schema: str) -> None:
    if not isinstance(
        getattr(torch.ops.deepmd, op_name, None), torch._ops.OpOverloadPacket
    ):
        _LIB.define(schema)


def _register_fake_if_missing(op_name: str, fn: Callable[..., Any]) -> None:
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        f"deepmd::{op_name}", "Meta"
    ):
        torch.library.register_fake(f"deepmd::{op_name}")(fn)


def _register_autograd_if_missing(
    op_name: str,
    backward_fn: Callable[..., Any],
    *,
    setup_context: Callable[..., Any],
) -> None:
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        f"deepmd::{op_name}", "Autograd"
    ):
        torch.library.register_autograd(
            f"deepmd::{op_name}", backward_fn, setup_context=setup_context
        )


def _build_csr_from_idx(
    idx: Tensor, n_nodes: int | torch.SymInt
) -> tuple[Tensor, Tensor]:
    """Build a CSR ``(order, row_ptr)`` view from an endpoint index tensor."""
    order = torch.argsort(idx, stable=True)
    counts = torch.zeros(n_nodes, dtype=torch.int64, device=idx.device).index_add(
        0, idx.to(torch.int64), torch.ones_like(idx, dtype=torch.int64)
    )
    row_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    return order.to(idx.dtype), row_ptr.to(idx.dtype)


def _stat_dtype(working: torch.dtype) -> torch.dtype:
    return torch.float64 if working is torch.float64 else torch.float32


def _accumulate(acc: Tensor | None, term: Tensor | None) -> Tensor | None:
    if term is None:
        return acc
    return term if acc is None else acc + term


# ======================================================================
# 1. sezm_so2_value_{fwd,bwd,bwd2}
# ======================================================================


def _so2_value_fwd_fake(
    x: Tensor,
    src: Tensor,
    runs: Tensor,
    kc: Tensor,
    cb: Tensor,
    w_fc: Tensor | None,
    fc_bias: Tensor | None,
    norm_scale: Tensor | None,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
    apply_alpha: bool,
    softmax_tau: float,
    label_smoothing: float,
    norm_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del runs, kc, cb, w_fc, fc_bias, norm_scale, w0_all, w1_all
    del rank, apply_alpha, softmax_tau, label_smoothing, norm_eps
    n_edge = src.shape[0]
    cf = x.shape[2] // n_focus
    row = (3 * lmax + 1) * cf
    return (
        x.new_empty((n_edge, n_focus, row)),
        x.new_empty((gw_all.shape[0], n_focus, n_edge, row)),
        x.new_empty((n_focus, n_edge, row)),
        x.new_empty((n_edge, n_focus), dtype=_stat_dtype(x.dtype)),
    )


def _so2_value_bwd_fake(
    grad_x_local: Tensor,
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    runs: Tensor,
    kc: Tensor,
    cb: Tensor,
    w_fc: Tensor | None,
    fc_bias: Tensor | None,
    norm_scale: Tensor | None,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    h_z: Tensor | None,
    h_uf: Tensor | None,
    h_alpha: Tensor | None,
    lmax: int,
    n_focus: int,
    rank: int,
    apply_alpha: bool,
    softmax_tau: float,
    label_smoothing: float,
    norm_eps: float,
    keep_state: bool,
    with_weights: bool,
) -> tuple[Tensor, ...]:
    del grad_x_local, src, src_order, src_rowptr, x_local
    del h_z, h_uf, h_alpha, n_focus, softmax_tau, label_smoothing, norm_eps
    n_gated, n_focus_z, n_edge, row = z_all.shape
    lg = lmax * (row // (3 * lmax + 1))
    if keep_state:
        kept = (
            u_final.new_empty((n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, lg)),
            (
                alpha.new_empty((n_edge, n_focus_z))
                if apply_alpha
                else alpha.new_empty((0, n_focus_z))
            ),
        )
    else:
        kept = (
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
        )
    return (
        x.new_empty(x.shape),
        runs.new_empty(runs.shape),
        kc.new_empty(kc.shape),
        cb.new_empty(cb.shape) if rank > 0 else x.new_empty(0),
        (
            w_fc.new_empty(w_fc.shape)
            if (with_weights and w_fc is not None)
            else x.new_empty(0)
        ),
        (
            fc_bias.new_empty(fc_bias.shape)
            if (with_weights and fc_bias is not None)
            else x.new_empty(0)
        ),
        w0_all.new_empty(w0_all.shape) if with_weights else x.new_empty(0),
        w1_all.new_empty(w1_all.shape) if with_weights else x.new_empty(0),
        gw_all.new_empty(gw_all.shape) if with_weights else x.new_empty(0),
        *kept,
        (
            norm_scale.new_empty(norm_scale.shape)
            if (with_weights and apply_alpha and norm_scale is not None)
            else x.new_empty(0)
        ),
    )


def _so2_value_bwd2_fake(
    h_gx: Tensor,
    h_gruns: Tensor | None,
    h_gkc: Tensor | None,
    grad_x_local: Tensor,
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    runs: Tensor,
    kc: Tensor,
    cb: Tensor,
    w_fc: Tensor | None,
    fc_bias: Tensor | None,
    norm_scale: Tensor | None,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    kept_grad_u0: Tensor | None,
    kept_upstream: Tensor | None,
    kept_grad_z: Tensor | None,
    kept_gate_logit: Tensor | None,
    kept_grad_alpha_mix: Tensor | None,
    lmax: int,
    n_focus: int,
    rank: int,
    apply_alpha: bool,
    softmax_tau: float,
    label_smoothing: float,
    norm_eps: float,
) -> tuple[Tensor, ...]:
    del h_gx, h_gruns, h_gkc, src, src_order, src_rowptr, u_final
    del kept_grad_u0, kept_upstream, kept_grad_z, kept_gate_logit, kept_grad_alpha_mix
    del lmax, n_focus, softmax_tau, label_smoothing, norm_eps
    return (
        grad_x_local.new_empty(grad_x_local.shape),
        x.new_empty(x.shape),
        runs.new_empty(runs.shape),
        kc.new_empty(kc.shape),
        cb.new_empty(cb.shape) if rank > 0 else x.new_empty(0),
        w_fc.new_empty(w_fc.shape) if w_fc is not None else x.new_empty(0),
        fc_bias.new_empty(fc_bias.shape) if fc_bias is not None else x.new_empty(0),
        (
            norm_scale.new_empty(norm_scale.shape)
            if (apply_alpha and norm_scale is not None)
            else x.new_empty(0)
        ),
        w0_all.new_empty(w0_all.shape),
        w1_all.new_empty(w1_all.shape),
        gw_all.new_empty(gw_all.shape),
        x_local.new_empty(x_local.shape) if apply_alpha else x.new_empty(0),
        (
            alpha.new_empty(alpha.shape)
            if apply_alpha
            else alpha.new_empty((0, alpha.shape[1]))
        ),
        z_all.new_empty(z_all.shape),
        x.new_empty(0),
    )


def _so2_value_fwd_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]) -> None:
    (
        x,
        src,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        lmax,
        n_focus,
        rank,
        apply_alpha,
        softmax_tau,
        label_smoothing,
        norm_eps,
    ) = inputs
    x_local, z_all, u_final, alpha = output
    ctx.save_for_backward(
        x,
        src,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
    )
    ctx.set_materialize_grads(False)
    ctx.lmax = int(lmax)
    ctx.n_focus = int(n_focus)
    ctx.rank = int(rank)
    ctx.apply_alpha = bool(apply_alpha)
    ctx.softmax_tau = float(softmax_tau)
    ctx.label_smoothing = float(label_smoothing)
    ctx.norm_eps = float(norm_eps)


def _so2_value_fwd_backward(
    ctx: Any,
    grad_x_local: Tensor | None,
    h_z: Tensor | None,
    h_uf: Tensor | None,
    h_alpha: Tensor | None,
) -> tuple[Any, ...]:
    if grad_x_local is None and h_z is None and h_uf is None and h_alpha is None:
        return (None,) * 18
    (
        x,
        src,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
    ) = ctx.saved_tensors
    if grad_x_local is None:
        grad_x_local = torch.zeros_like(x_local)
    src_order, src_rowptr = _build_csr_from_idx(src, x.shape[0])
    keep_state = torch.is_grad_enabled()
    with_weights = any(ctx.needs_input_grad[i] for i in (4, 5, 6, 7, 8, 9, 10))
    (
        grad_x,
        grad_runs,
        grad_kc,
        grad_cb,
        grad_w_fc,
        grad_bias,
        grad_w0_all,
        grad_w1_all,
        grad_gw_all,
        _kept_u0,
        _kept_up,
        _kept_gz,
        _kept_gl,
        _kept_gam,
        grad_scale,
    ) = torch.ops.deepmd.sezm_so2_value_bwd(
        grad_x_local.contiguous(),
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        h_z,
        h_uf,
        h_alpha,
        ctx.lmax,
        ctx.n_focus,
        ctx.rank,
        ctx.apply_alpha,
        ctx.softmax_tau,
        ctx.label_smoothing,
        ctx.norm_eps,
        keep_state,
        with_weights,
    )
    apply_alpha = ctx.apply_alpha
    rank = ctx.rank
    return (
        grad_x,
        None,
        grad_runs,
        grad_kc,
        grad_cb if (rank > 0 and ctx.needs_input_grad[4]) else None,
        grad_w_fc if (apply_alpha and w_fc is not None and ctx.needs_input_grad[5]) else None,
        grad_bias if (apply_alpha and fc_bias is not None and ctx.needs_input_grad[6]) else None,
        grad_scale if (apply_alpha and norm_scale is not None and ctx.needs_input_grad[7]) else None,
        grad_w0_all if ctx.needs_input_grad[8] else None,
        grad_w1_all if ctx.needs_input_grad[9] else None,
        grad_gw_all if ctx.needs_input_grad[10] else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _so2_value_bwd_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]) -> None:
    (
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        h_z,
        h_uf,
        h_alpha,
        lmax,
        n_focus,
        rank,
        apply_alpha,
        softmax_tau,
        label_smoothing,
        norm_eps,
        keep_state,
        _with_weights,
    ) = inputs
    kept = output[9:14]
    ctx.save_for_backward(
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        *kept,
    )
    ctx.set_materialize_grads(False)
    ctx.had_upstream = h_z is not None or h_uf is not None or h_alpha is not None
    ctx.keep_state = bool(keep_state)
    ctx.lmax = int(lmax)
    ctx.n_focus = int(n_focus)
    ctx.rank = int(rank)
    ctx.apply_alpha = bool(apply_alpha)
    ctx.softmax_tau = float(softmax_tau)
    ctx.label_smoothing = float(label_smoothing)
    ctx.norm_eps = float(norm_eps)


def _so2_value_bwd_backward(
    ctx: Any, h_gx: Tensor | None, *h_rest: Tensor | None
) -> tuple[Any, ...]:
    h_gruns, h_gkc = h_rest[0], h_rest[1]
    if h_gx is None and all(h is None for h in h_rest):
        return (None,) * 30
    if any(h is not None for h in h_rest[2:]) or ctx.had_upstream:
        raise NotImplementedError(
            "sezm_so2_value_bwd second order supports the force-loss regime "
            "only: cotangents on parameter gradients are not implemented"
        )
    (
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        kept_grad_u0,
        kept_upstream,
        kept_grad_z,
        kept_gate_logit,
        kept_grad_alpha_mix,
    ) = ctx.saved_tensors
    apply_alpha = ctx.apply_alpha
    rank = ctx.rank
    (
        grad_grad_x_local,
        gx2,
        gruns2,
        gkc2,
        gcb2,
        gwfc2,
        gbias2,
        gscale2,
        gw02,
        gw12,
        ggw2,
        gxl2,
        galpha2,
        gz2,
        _guf2,
    ) = torch.ops.deepmd.sezm_so2_value_bwd2(
        h_gx.contiguous() if h_gx is not None else torch.zeros_like(x),
        h_gruns,
        h_gkc,
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        kept_grad_u0,
        kept_upstream,
        kept_grad_z,
        kept_gate_logit,
        kept_grad_alpha_mix,
        ctx.lmax,
        ctx.n_focus,
        rank,
        apply_alpha,
        ctx.softmax_tau,
        ctx.label_smoothing,
        ctx.norm_eps,
    )
    return (
        grad_grad_x_local,
        gx2,
        None,
        None,
        None,
        gruns2,
        gkc2,
        gcb2 if rank > 0 else None,
        gwfc2 if (apply_alpha and w_fc is not None) else None,
        gbias2 if (apply_alpha and fc_bias is not None) else None,
        gscale2 if (apply_alpha and norm_scale is not None) else None,
        gw02,
        gw12,
        ggw2,
        gxl2 if (apply_alpha and gxl2.numel() > 0) else None,
        gz2,
        None,
        galpha2 if apply_alpha else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


# ======================================================================
# 2. dpa4_grid_pair{,_backward}
# ======================================================================


def _grid_pair_fake(
    left: Tensor, right: Tensor, to_grid: Tensor, from_grid: Tensor
) -> Tensor:
    del right, to_grid, from_grid
    return left.new_empty(left.shape)


def _grid_pair_bwd_fake(
    grad_out: Tensor,
    left: Tensor,
    right: Tensor,
    to_grid: Tensor,
    from_grid: Tensor,
) -> tuple[Tensor, Tensor]:
    del grad_out, to_grid, from_grid
    return left.new_empty(left.shape), right.new_empty(right.shape)


def _grid_pair_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    del output
    ctx.save_for_backward(*inputs)
    ctx.set_materialize_grads(False)


def _grid_pair_backward(ctx: Any, grad_out: Tensor | None) -> tuple[Any, ...]:
    if grad_out is None:
        return (None, None, None, None)
    left, right, to_grid, from_grid = ctx.saved_tensors
    g_left, g_right = torch.ops.deepmd.dpa4_grid_pair_backward(
        grad_out.contiguous(), left, right, to_grid, from_grid
    )
    return g_left, g_right, None, None


def _grid_pair_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    del output
    ctx.save_for_backward(*inputs)
    ctx.set_materialize_grads(False)


def _grid_pair_bwd_backward(
    ctx: Any, h_left: Tensor | None, h_right: Tensor | None
) -> tuple[Any, ...]:
    if h_left is None and h_right is None:
        return (None,) * 5
    grad_out, left, right, to_grid, from_grid = ctx.saved_tensors
    g_grad_out: Tensor | None = None
    if ctx.needs_input_grad[0]:
        if h_left is not None:
            g_grad_out = _accumulate(
                g_grad_out,
                torch.ops.deepmd.dpa4_grid_pair(
                    h_left.contiguous(), right, to_grid, from_grid
                ),
            )
        if h_right is not None:
            g_grad_out = _accumulate(
                g_grad_out,
                torch.ops.deepmd.dpa4_grid_pair(
                    left, h_right.contiguous(), to_grid, from_grid
                ),
            )
    g_left2: Tensor | None = None
    if h_right is not None and ctx.needs_input_grad[1]:
        g_left2, _ = torch.ops.deepmd.dpa4_grid_pair_backward(
            grad_out, left, h_right.contiguous(), to_grid, from_grid
        )
    g_right2: Tensor | None = None
    if h_left is not None and ctx.needs_input_grad[2]:
        _, g_right2 = torch.ops.deepmd.dpa4_grid_pair_backward(
            grad_out, h_left.contiguous(), right, to_grid, from_grid
        )
    return g_grad_out, g_left2, g_right2, None, None


# ======================================================================
# 3. dpa4_zonal_scatter{,_backward}
# ======================================================================


def _zonal_scatter_fake(
    zonal: Tensor,
    radial: Tensor,
    dst: Tensor,
    dst_order: Tensor,
    dst_rowptr: Tensor,
    node_scale: Tensor,
    node_count: int | torch.SymInt,
) -> Tensor:
    del dst, dst_order, dst_rowptr, node_scale
    return zonal.new_empty((node_count, zonal.shape[1] + 1, radial.shape[2]))


def _zonal_scatter_bwd_fake(
    grad_out: Tensor,
    zonal: Tensor,
    radial: Tensor,
    dst: Tensor,
    node_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    del grad_out, dst, node_scale
    return zonal.new_empty(zonal.shape), radial.new_empty(radial.shape)


def _zonal_scatter_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    zonal, radial, dst = inputs[:3]
    ctx.save_for_backward(zonal, radial, dst, inputs[5], output)
    ctx.set_materialize_grads(False)


def _zonal_scatter_backward(ctx: Any, grad_out: Tensor | None) -> tuple[Any, ...]:
    if grad_out is None:
        return (None,) * 7
    zonal, radial, dst, node_scale, out = ctx.saved_tensors
    grad_out = grad_out.contiguous()
    g_zonal, g_radial = torch.ops.deepmd.dpa4_zonal_scatter_backward(
        grad_out, zonal, radial, dst, node_scale
    )
    g_scale = None
    if ctx.needs_input_grad[5]:
        g_scale = (grad_out * out).sum(dim=(1, 2)) / node_scale.reshape(-1)
    return g_zonal, g_radial, None, None, None, g_scale, None


def _zonal_scatter_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    del output
    ctx.save_for_backward(*inputs)
    ctx.set_materialize_grads(False)


def _zonal_scatter_bwd_backward(
    ctx: Any, h_zonal: Tensor | None, h_radial: Tensor | None
) -> tuple[Any, ...]:
    if h_zonal is None and h_radial is None:
        return (None,) * 5
    grad_out, zonal, radial, dst, node_scale = ctx.saved_tensors
    n_nodes = grad_out.shape[0]
    g_grad_out: Tensor | None = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[4]:
        dst_order, dst_rowptr = _build_csr_from_idx(dst, n_nodes)
        if h_zonal is not None:
            g_grad_out = _accumulate(
                g_grad_out,
                torch.ops.deepmd.dpa4_zonal_scatter(
                    h_zonal.contiguous(),
                    radial,
                    dst,
                    dst_order,
                    dst_rowptr,
                    node_scale,
                    n_nodes,
                ),
            )
        if h_radial is not None:
            g_grad_out = _accumulate(
                g_grad_out,
                torch.ops.deepmd.dpa4_zonal_scatter(
                    zonal,
                    h_radial.contiguous(),
                    dst,
                    dst_order,
                    dst_rowptr,
                    node_scale,
                    n_nodes,
                ),
            )
    g_zonal2: Tensor | None = None
    g_radial2: Tensor | None = None
    need_z2 = h_radial is not None and ctx.needs_input_grad[1]
    need_r2 = h_zonal is not None and ctx.needs_input_grad[2]
    if need_z2 and need_r2:
        g_zonal2, g_radial2 = torch.ops.deepmd.dpa4_zonal_scatter_backward(
            grad_out, h_zonal.contiguous(), h_radial.contiguous(), dst, node_scale
        )
    elif need_z2:
        g_zonal2, _ = torch.ops.deepmd.dpa4_zonal_scatter_backward(
            grad_out, zonal, h_radial.contiguous(), dst, node_scale
        )
    elif need_r2:
        _, g_radial2 = torch.ops.deepmd.dpa4_zonal_scatter_backward(
            grad_out, h_zonal.contiguous(), radial, dst, node_scale
        )
    g_scale2: Tensor | None = None
    if ctx.needs_input_grad[4] and g_grad_out is not None:
        g_scale2 = (grad_out * g_grad_out).sum(dim=(1, 2)) / node_scale.reshape(-1)
    return (
        g_grad_out if ctx.needs_input_grad[0] else None,
        g_zonal2,
        g_radial2,
        None,
        g_scale2,
    )


# ======================================================================
# 4. dpa4_flash_atten_{fwd,bwd,bwd2}
# ======================================================================


def _flash_atten_fwd_fake(
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> Tensor:
    del wigner_dt, rescale, alpha, order, dst, n_head
    dim = (int(lmax) + 1) ** 2
    return x_local.new_empty((row_ptr.shape[0] - 1, dim, x_local.shape[1] * x_local.shape[3]))


def _flash_atten_bwd_fake(
    grad_pre_gate: Tensor,
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> tuple[Tensor, Tensor, Tensor]:
    del grad_pre_gate, rescale, order, row_ptr, dst, lmax, n_head
    return (
        x_local.new_empty(x_local.shape),
        wigner_dt.new_empty(wigner_dt.shape),
        alpha.new_empty(alpha.shape),
    )


def _flash_atten_bwd2_fake(
    grad_pre_gate: Tensor,
    x_local: Tensor,
    h_x: Tensor | None,
    wigner_dt: Tensor,
    h_wigner: Tensor | None,
    rescale: Tensor,
    alpha: Tensor,
    h_alpha: Tensor | None,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del h_x, h_wigner, rescale, h_alpha, order, row_ptr, dst, lmax, n_head
    return (
        grad_pre_gate.new_empty(grad_pre_gate.shape),
        x_local.new_empty(x_local.shape),
        wigner_dt.new_empty(wigner_dt.shape),
        alpha.new_empty(alpha.shape),
    )


def _flash_atten_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    del output
    x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head = inputs
    ctx.save_for_backward(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst)
    ctx.set_materialize_grads(False)
    ctx.lmax = int(lmax)
    ctx.n_head = int(n_head)


def _flash_atten_backward(ctx: Any, grad_out: Tensor | None) -> tuple[Any, ...]:
    if grad_out is None:
        return (None,) * 9
    x_local, wigner_dt, rescale, alpha, order, row_ptr, dst = ctx.saved_tensors
    gx, gdt, galpha = torch.ops.deepmd.dpa4_flash_atten_bwd(
        grad_out.contiguous(),
        x_local,
        wigner_dt,
        rescale,
        alpha,
        order,
        row_ptr,
        dst,
        ctx.lmax,
        ctx.n_head,
    )
    return gx, gdt, None, galpha, None, None, None, None, None


def _flash_atten_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
) -> None:
    del output
    (
        grad_pre_gate,
        x_local,
        wigner_dt,
        rescale,
        alpha,
        order,
        row_ptr,
        dst,
        lmax,
        n_head,
    ) = inputs
    ctx.save_for_backward(
        grad_pre_gate, x_local, wigner_dt, rescale, alpha, order, row_ptr, dst
    )
    ctx.set_materialize_grads(False)
    ctx.lmax = int(lmax)
    ctx.n_head = int(n_head)


def _flash_atten_bwd_backward(
    ctx: Any,
    h_x: Tensor | None,
    h_wigner: Tensor | None,
    h_alpha: Tensor | None,
) -> tuple[Any, ...]:
    if h_x is None and h_wigner is None and h_alpha is None:
        return (None,) * 10
    grad_pre_gate, x_local, wigner_dt, rescale, alpha, order, row_ptr, dst = (
        ctx.saved_tensors
    )
    dg_out, gx2, gdt2, galpha2 = torch.ops.deepmd.dpa4_flash_atten_bwd2(
        grad_pre_gate.contiguous(),
        x_local,
        h_x.contiguous() if h_x is not None else None,
        wigner_dt,
        h_wigner.contiguous() if h_wigner is not None else None,
        rescale,
        alpha,
        h_alpha.contiguous() if h_alpha is not None else None,
        order,
        row_ptr,
        dst,
        ctx.lmax,
        ctx.n_head,
    )
    return (
        dg_out if ctx.needs_input_grad[0] else None,
        gx2 if ctx.needs_input_grad[1] else None,
        gdt2 if ctx.needs_input_grad[2] else None,
        None,
        galpha2 if ctx.needs_input_grad[4] else None,
        None,
        None,
        None,
        None,
        None,
    )


# ======================================================================
# 5. dpa4_segment_softmax_{fwd,bwd,bwd2}
# ======================================================================


def _segment_softmax_fwd_fake(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
) -> tuple[Tensor, Tensor]:
    del edge_env, null_logit, order, dst
    n_nodes = row_ptr.shape[0] - 1
    return logits.new_empty(logits.shape), logits.new_empty((n_nodes, logits.shape[1]))


def _segment_softmax_bwd_fake(
    galpha: Tensor,
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    alpha: Tensor,
    alpha_null: Tensor,
    order: Tensor,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    del logits, null_logit, alpha, order, row_ptr
    return (
        galpha.new_empty(galpha.shape),
        edge_env.new_empty(edge_env.shape),
        alpha_null.new_empty(alpha_null.shape),
    )


def _segment_softmax_bwd2_fake(
    h_logit: Tensor | None,
    h_env: Tensor | None,
    h_null: Tensor | None,
    galpha: Tensor,
    alpha: Tensor,
    alpha_null: Tensor,
    edge_env: Tensor,
    order: Tensor,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del h_logit, h_env, h_null, alpha, order, row_ptr
    return (
        galpha.new_empty(galpha.shape),
        galpha.new_empty(galpha.shape),
        edge_env.new_empty(edge_env.shape),
        alpha_null.new_empty(alpha_null.shape),
    )


def _segment_softmax_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    logits, edge_env, null_logit, order, row_ptr, _dst = inputs
    alpha, alpha_null = output
    ctx.save_for_backward(
        logits, edge_env, null_logit, alpha, alpha_null, order, row_ptr
    )
    ctx.set_materialize_grads(False)


def _segment_softmax_backward(
    ctx: Any, galpha: Tensor | None, _galpha_null: Tensor | None
) -> tuple[Any, ...]:
    if galpha is None:
        return (None,) * 6
    logits, edge_env, null_logit, alpha, alpha_null, order, row_ptr = ctx.saved_tensors
    glogit, genv, gnull = torch.ops.deepmd.dpa4_segment_softmax_bwd(
        galpha.contiguous(), logits, edge_env, null_logit, alpha, alpha_null, order, row_ptr
    )
    return glogit, genv, (gnull.sum(dim=0) if gnull.ndim > 1 else gnull), None, None, None


def _segment_softmax_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
) -> None:
    del output
    galpha, _logits, edge_env, _null_logit, alpha, alpha_null, order, row_ptr = inputs
    ctx.save_for_backward(galpha, alpha, alpha_null, edge_env, order, row_ptr)
    ctx.set_materialize_grads(False)


def _segment_softmax_bwd_backward(
    ctx: Any,
    h_logit: Tensor | None,
    h_env: Tensor | None,
    h_null: Tensor | None,
) -> tuple[Any, ...]:
    if h_logit is None and h_env is None and h_null is None:
        return (None,) * 8
    galpha, alpha, alpha_null, edge_env, order, row_ptr = ctx.saved_tensors
    dgalpha, dlogit, denv, dnull = torch.ops.deepmd.dpa4_segment_softmax_bwd2(
        h_logit.contiguous() if h_logit is not None else None,
        h_env.contiguous() if h_env is not None else None,
        h_null.contiguous() if h_null is not None else None,
        galpha,
        alpha,
        alpha_null,
        edge_env,
        order,
        row_ptr,
    )
    return (
        dgalpha if ctx.needs_input_grad[0] else None,
        dlogit if ctx.needs_input_grad[1] else None,
        denv if ctx.needs_input_grad[2] else None,
        (dnull.sum(dim=0) if dnull.ndim > 1 else dnull) if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
        None,
    )


# ======================================================================
# 6. dpa4_equiv_rmsnorm_{fwd,bwd,bwd2}
# ======================================================================


def _equiv_rmsnorm_fwd_fake(
    x: Tensor,
    balance_weight: Tensor,
    adam_scale: Tensor,
    expand_index: Tensor,
    bias: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    del balance_weight, adam_scale, expand_index, bias, eps
    n, _, f, _ = x.shape
    sd = _stat_dtype(x.dtype)
    return (
        x.new_empty(x.shape),
        x.new_empty((n, f), dtype=sd),
        x.new_empty((n, f), dtype=sd),
    )


def _equiv_rmsnorm_bwd_fake(
    grad_out: Tensor,
    x: Tensor,
    balance_weight: Tensor,
    adam_scale: Tensor,
    expand_index: Tensor,
    inv_rms: Tensor,
    x0_mean: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    del grad_out, balance_weight, expand_index, inv_rms, x0_mean
    return (
        x.new_empty(x.shape),
        adam_scale.new_empty(adam_scale.shape),
        x.new_empty((x.shape[2], x.shape[3]), dtype=adam_scale.dtype),
    )


def _equiv_rmsnorm_bwd2_fake(
    h_gx: Tensor | None,
    h_gscale: Tensor | None,
    h_gbias: Tensor | None,
    grad_out: Tensor,
    x: Tensor,
    balance_weight: Tensor,
    adam_scale: Tensor,
    expand_index: Tensor,
    inv_rms: Tensor,
    x0_mean: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    del h_gx, h_gscale, h_gbias, balance_weight, expand_index, inv_rms, x0_mean
    return (
        grad_out.new_empty(grad_out.shape),
        x.new_empty(x.shape),
        adam_scale.new_empty(adam_scale.shape),
    )


def _equiv_rmsnorm_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    x, balance_weight, adam_scale, expand_index, _bias, _eps = inputs
    _out, inv_rms, x0_mean = output
    ctx.save_for_backward(x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean)
    ctx.set_materialize_grads(False)


def _equiv_rmsnorm_backward(
    ctx: Any,
    grad_out: Tensor | None,
    _g_inv_rms: Tensor | None,
    _g_x0_mean: Tensor | None,
) -> tuple[Any, ...]:
    if grad_out is None:
        return (None,) * 6
    x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean = ctx.saved_tensors
    gx, gscale, gbias = torch.ops.deepmd.dpa4_equiv_rmsnorm_bwd(
        grad_out.contiguous(),
        x,
        balance_weight,
        adam_scale,
        expand_index,
        inv_rms,
        x0_mean,
    )
    return (
        gx if ctx.needs_input_grad[0] else None,
        None,
        gscale if ctx.needs_input_grad[2] else None,
        None,
        gbias if ctx.needs_input_grad[4] else None,
        None,
    )


def _equiv_rmsnorm_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    del output
    grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean = inputs
    ctx.save_for_backward(
        grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean
    )
    ctx.set_materialize_grads(False)


def _equiv_rmsnorm_bwd_backward(
    ctx: Any,
    h_gx: Tensor | None,
    h_gscale: Tensor | None,
    h_gbias: Tensor | None,
) -> tuple[Any, ...]:
    if h_gx is None and h_gscale is None and h_gbias is None:
        return (None,) * 7
    grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean = (
        ctx.saved_tensors
    )
    dg_out, gx2, gscale2 = torch.ops.deepmd.dpa4_equiv_rmsnorm_bwd2(
        h_gx.contiguous() if h_gx is not None else None,
        h_gscale.contiguous() if h_gscale is not None else None,
        h_gbias.contiguous() if h_gbias is not None else None,
        grad_out,
        x,
        balance_weight,
        adam_scale,
        expand_index,
        inv_rms,
        x0_mean,
    )
    return (
        dg_out if ctx.needs_input_grad[0] else None,
        gx2 if ctx.needs_input_grad[1] else None,
        None,
        gscale2 if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
    )


# ======================================================================
# Registration & Public Helpers
# ======================================================================


@cache
def ensure_registered() -> None:
    """Define missing ``deepmd::*`` schemas and register fake/autograd contracts."""
    for op_name, schema in _SCHEMAS:
        _define_if_missing(op_name, schema)

    _register_fake_if_missing("sezm_so2_value_fwd", _so2_value_fwd_fake)
    _register_fake_if_missing("sezm_so2_value_bwd", _so2_value_bwd_fake)
    _register_fake_if_missing("sezm_so2_value_bwd2", _so2_value_bwd2_fake)
    _register_autograd_if_missing(
        "sezm_so2_value_fwd", _so2_value_fwd_backward, setup_context=_so2_value_fwd_setup
    )
    _register_autograd_if_missing(
        "sezm_so2_value_bwd", _so2_value_bwd_backward, setup_context=_so2_value_bwd_setup
    )

    _register_fake_if_missing("dpa4_grid_pair", _grid_pair_fake)
    _register_fake_if_missing("dpa4_grid_pair_backward", _grid_pair_bwd_fake)
    _register_autograd_if_missing(
        "dpa4_grid_pair", _grid_pair_backward, setup_context=_grid_pair_setup
    )
    _register_autograd_if_missing(
        "dpa4_grid_pair_backward",
        _grid_pair_bwd_backward,
        setup_context=_grid_pair_bwd_setup,
    )

    _register_fake_if_missing("dpa4_zonal_scatter", _zonal_scatter_fake)
    _register_fake_if_missing("dpa4_zonal_scatter_backward", _zonal_scatter_bwd_fake)
    _register_autograd_if_missing(
        "dpa4_zonal_scatter",
        _zonal_scatter_backward,
        setup_context=_zonal_scatter_setup,
    )
    _register_autograd_if_missing(
        "dpa4_zonal_scatter_backward",
        _zonal_scatter_bwd_backward,
        setup_context=_zonal_scatter_bwd_setup,
    )

    _register_fake_if_missing("dpa4_flash_atten_fwd", _flash_atten_fwd_fake)
    _register_fake_if_missing("dpa4_flash_atten_bwd", _flash_atten_bwd_fake)
    _register_fake_if_missing("dpa4_flash_atten_bwd2", _flash_atten_bwd2_fake)
    _register_autograd_if_missing(
        "dpa4_flash_atten_fwd",
        _flash_atten_backward,
        setup_context=_flash_atten_setup,
    )
    _register_autograd_if_missing(
        "dpa4_flash_atten_bwd",
        _flash_atten_bwd_backward,
        setup_context=_flash_atten_bwd_setup,
    )

    _register_fake_if_missing("dpa4_segment_softmax_fwd", _segment_softmax_fwd_fake)
    _register_fake_if_missing("dpa4_segment_softmax_bwd", _segment_softmax_bwd_fake)
    _register_fake_if_missing("dpa4_segment_softmax_bwd2", _segment_softmax_bwd2_fake)
    _register_autograd_if_missing(
        "dpa4_segment_softmax_fwd",
        _segment_softmax_backward,
        setup_context=_segment_softmax_setup,
    )
    _register_autograd_if_missing(
        "dpa4_segment_softmax_bwd",
        _segment_softmax_bwd_backward,
        setup_context=_segment_softmax_bwd_setup,
    )

    _register_fake_if_missing("dpa4_equiv_rmsnorm_fwd", _equiv_rmsnorm_fwd_fake)
    _register_fake_if_missing("dpa4_equiv_rmsnorm_bwd", _equiv_rmsnorm_bwd_fake)
    _register_fake_if_missing("dpa4_equiv_rmsnorm_bwd2", _equiv_rmsnorm_bwd2_fake)
    _register_autograd_if_missing(
        "dpa4_equiv_rmsnorm_fwd",
        _equiv_rmsnorm_backward,
        setup_context=_equiv_rmsnorm_setup,
    )
    _register_autograd_if_missing(
        "dpa4_equiv_rmsnorm_bwd",
        _equiv_rmsnorm_bwd_backward,
        setup_context=_equiv_rmsnorm_bwd_setup,
    )


def dpa4_grid_pair(
    left: Tensor, right: Tensor, to_grid: Tensor, from_grid: Tensor
) -> Tensor:
    ensure_registered()
    return torch.ops.deepmd.dpa4_grid_pair(left, right, to_grid, from_grid)


def dpa4_zonal_scatter(
    zonal: Tensor,
    radial: Tensor,
    dst: Tensor,
    dst_order: Tensor,
    dst_rowptr: Tensor,
    node_scale: Tensor,
    node_count: int | torch.SymInt,
) -> Tensor:
    ensure_registered()
    return torch.ops.deepmd.dpa4_zonal_scatter(
        zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count
    )


def dpa4_flash_atten(
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> Tensor:
    ensure_registered()
    if wigner_dt.dim() == 3:
        parts = [
            torch.cat(
                [wigner_dt[:, l * l : (l + 1) * (l + 1), l * l + l] for l in range(int(lmax) + 1)],
                dim=1,
            )
        ]
        if int(lmax) >= 1:
            parts.append(
                torch.cat(
                    [wigner_dt[:, l * l : (l + 1) * (l + 1), l * l + l - 1] for l in range(1, int(lmax) + 1)],
                    dim=1,
                )
            )
            parts.append(
                torch.cat(
                    [wigner_dt[:, l * l : (l + 1) * (l + 1), l * l + l + 1] for l in range(1, int(lmax) + 1)],
                    dim=1,
                )
            )
        wigner_dt = torch.cat(parts, dim=1)
    return torch.ops.deepmd.dpa4_flash_atten_fwd(
        x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, int(lmax), int(n_head)
    )


def dpa4_segment_softmax(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
) -> Tensor:
    ensure_registered()
    alpha, _alpha_null = torch.ops.deepmd.dpa4_segment_softmax_fwd(
        logits, edge_env, null_logit, order, row_ptr, dst
    )
    return alpha


def dpa4_equiv_rmsnorm(
    x: Tensor,
    balance_weight: Tensor,
    adam_scale: Tensor,
    expand_index: Tensor,
    bias: Tensor,
    eps: float,
) -> Tensor:
    ensure_registered()
    out, _inv_rms, _x0_mean = torch.ops.deepmd.dpa4_equiv_rmsnorm_fwd(
        x, balance_weight, adam_scale, expand_index, bias, float(eps)
    )
    return out
