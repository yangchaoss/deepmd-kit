# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gate tests for the unified DPA4 native operator schemas, FakeTensor, and 2nd-order tracing."""

from __future__ import (
    annotations,
)

import os
import unittest
from unittest import (
    mock,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.pt_expt.kernels.dpa4_native import (
    ensure_registered,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
    native_infer_level,
    native_op_allowed,
    native_train_enabled,
    register_default_native_levels,
    register_native_op_policy,
)


def _trace_symbolic_bwd2(fn, *args):
    """Trace ``fn`` + 1st-order grad + 2nd-order grad under ``make_fx(symbolic)``."""
    return make_fx(fn, tracing_mode="symbolic")(*args)


def _op_names(gm: torch.fx.GraphModule) -> set[str]:
    return {
        str(n.target)
        for n in gm.graph.nodes
        if n.op == "call_function" and "deepmd." in str(n.target)
    }


class TestNativeRegistry(unittest.TestCase):
    def test_levels_and_policy(self) -> None:
        dev = backend_device_type()
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DP_NATIVE_INFER", "DP_NATIVE_TRAIN")
        }
        with mock.patch.dict(os.environ, env, clear=True):
            register_default_native_levels(dev, infer=1, train=1)
            self.assertEqual(native_infer_level(), 1)
            self.assertTrue(native_train_enabled())

        register_native_op_policy(
            dev, lambda op_name, **kw: op_name != "blocked_op" and kw.get("ok", True)
        )
        self.assertTrue(native_op_allowed(dev, "dpa4_grid_pair", ok=True))
        self.assertFalse(native_op_allowed(dev, "blocked_op"))
        self.assertFalse(native_op_allowed(dev, "dpa4_grid_pair", ok=False))


class TestDpa4NativeSchemas(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_registered()

    def test_sezm_so2_value_symbolic_bwd2(self) -> None:
        N, E, F, L, Cf, rank, n_gated = 4, 8, 2, 2, 8, 4, 1
        D = (L + 1) ** 2
        C_wide = F * Cf
        D_m = 3 * L + 1
        x = torch.randn(N, D, C_wide, requires_grad=True)
        src = torch.randint(0, N, (E,), dtype=torch.int64)
        runs = torch.randn(E, 2 * L + 1, 2, requires_grad=True)
        kc = torch.randn(E, L + 1, rank, requires_grad=True)
        cb = torch.randn(L + 1, rank, C_wide)
        w_fc = torch.randn(F, C_wide)
        fc_bias = torch.randn(F)
        norm_scale = torch.randn(F)
        w0 = torch.randn(n_gated, F, D_m * Cf, D_m * Cf)
        w1 = torch.randn(n_gated, F, D_m * Cf, D_m * Cf)
        gw = torch.randn(n_gated, F, L * Cf, D_m * Cf)

        def fn(
            x_in,
            src_in,
            runs_in,
            kc_in,
            cb_in,
            w_fc_in,
            fc_bias_in,
            norm_scale_in,
            w0_in,
            w1_in,
            gw_in,
        ):
            x_out, _, _, _ = torch.ops.deepmd.sezm_so2_value_fwd(
                x_in,
                src_in,
                runs_in,
                kc_in,
                cb_in,
                w_fc_in,
                fc_bias_in,
                norm_scale_in,
                w0_in,
                w1_in,
                gw_in,
                L,
                F,
                rank,
                True,
                1.0,
                0.0,
                1e-5,
            )
            g1 = torch.autograd.grad(
                x_out.sum(), (x_in, runs_in, kc_in), create_graph=True
            )
            loss = sum(g.sum() for g in g1)
            return torch.autograd.grad(loss, (x_in, runs_in, kc_in))

        gm = _trace_symbolic_bwd2(
            fn, x, src, runs, kc, cb, w_fc, fc_bias, norm_scale, w0, w1, gw
        )
        ops = _op_names(gm)
        self.assertIn("deepmd.sezm_so2_value_fwd.default", ops)
        self.assertIn("deepmd.sezm_so2_value_bwd.default", ops)
        self.assertIn("deepmd.sezm_so2_value_bwd2.default", ops)

    def test_grid_pair_symbolic_bwd2(self) -> None:
        N, P, C, G = 4, 12, 16, 20
        left = torch.randn(N, P, C, requires_grad=True)
        right = torch.randn(N, P, C, requires_grad=True)
        to_grid = torch.randn(G, P)
        from_grid = torch.randn(G, P)

        def fn(l_in, r_in, tg_in, fg_in):
            out = torch.ops.deepmd.dpa4_grid_pair(l_in, r_in, tg_in, fg_in)
            g1 = torch.autograd.grad(out.sum(), (l_in, r_in), create_graph=True)
            return torch.autograd.grad(g1[0].sum() + g1[1].sum(), (l_in, r_in))

        gm = _trace_symbolic_bwd2(fn, left, right, to_grid, from_grid)
        ops = _op_names(gm)
        self.assertIn("deepmd.dpa4_grid_pair.default", ops)
        self.assertIn("deepmd.dpa4_grid_pair_backward.default", ops)

    def test_zonal_scatter_symbolic_bwd2(self) -> None:
        N, E, L, C = 4, 8, 2, 16
        R = (L + 1) ** 2 - 1
        zonal = torch.randn(E, R, requires_grad=True)
        radial = torch.randn(E, L + 1, C, requires_grad=True)
        dst = torch.randint(0, N, (E,), dtype=torch.int64)
        order = torch.argsort(dst, stable=True)
        row_ptr = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)
        node_scale = torch.ones(N, requires_grad=True)

        def fn(z_in, r_in, d_in, o_in, rp_in, s_in):
            out = torch.ops.deepmd.dpa4_zonal_scatter(
                z_in, r_in, d_in, o_in, rp_in, s_in, N
            )
            g1 = torch.autograd.grad(out.sum(), (z_in, r_in, s_in), create_graph=True)
            return torch.autograd.grad(
                sum(g.sum() for g in g1), (z_in, r_in, s_in)
            )

        gm = _trace_symbolic_bwd2(fn, zonal, radial, dst, order, row_ptr, node_scale)
        ops = _op_names(gm)
        self.assertIn("deepmd.dpa4_zonal_scatter.default", ops)
        self.assertIn("deepmd.dpa4_zonal_scatter_backward.default", ops)

    def test_flash_atten_symbolic_bwd2(self) -> None:
        N, E, L, F, Cf, H = 4, 8, 2, 2, 8, 2
        D = (L + 1) ** 2
        D_m = 3 * L + 1
        x_local = torch.randn(E, F, D_m, Cf, requires_grad=True)
        wigner_dt = torch.randn(E, D, D, requires_grad=True)
        rescale = torch.ones(D)
        alpha = torch.randn(E, F, H, requires_grad=True)
        dst = torch.randint(0, N, (E,), dtype=torch.int64)
        order = torch.argsort(dst, stable=True)
        row_ptr = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)

        def fn(xl_in, dt_in, rs_in, a_in, o_in, rp_in, d_in):
            out = torch.ops.deepmd.dpa4_flash_atten_fwd(
                xl_in, dt_in, rs_in, a_in, o_in, rp_in, d_in, L, H
            )
            g1 = torch.autograd.grad(
                out.sum(), (xl_in, dt_in, a_in), create_graph=True
            )
            return torch.autograd.grad(sum(g.sum() for g in g1), (xl_in, dt_in, a_in))

        gm = _trace_symbolic_bwd2(
            fn, x_local, wigner_dt, rescale, alpha, order, row_ptr, dst
        )
        ops = _op_names(gm)
        self.assertIn("deepmd.dpa4_flash_atten_fwd.default", ops)
        self.assertIn("deepmd.dpa4_flash_atten_bwd.default", ops)
        self.assertIn("deepmd.dpa4_flash_atten_bwd2.default", ops)

    def test_segment_softmax_symbolic_bwd2(self) -> None:
        N, E, C = 4, 8, 4
        logits = torch.randn(E, C, requires_grad=True)
        edge_env = torch.ones(E, requires_grad=True)
        null_logit = torch.zeros(C, requires_grad=True)
        dst = torch.randint(0, N, (E,), dtype=torch.int64)
        order = torch.argsort(dst, stable=True)
        row_ptr = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)

        def fn(l_in, e_in, n_in, o_in, rp_in, d_in):
            alpha, _ = torch.ops.deepmd.dpa4_segment_softmax_fwd(
                l_in, e_in, n_in, o_in, rp_in, d_in
            )
            g1 = torch.autograd.grad(
                alpha.sum(), (l_in, e_in, n_in), create_graph=True
            )
            return torch.autograd.grad(sum(g.sum() for g in g1), (l_in, e_in, n_in))

        gm = _trace_symbolic_bwd2(fn, logits, edge_env, null_logit, order, row_ptr, dst)
        ops = _op_names(gm)
        self.assertIn("deepmd.dpa4_segment_softmax_fwd.default", ops)
        self.assertIn("deepmd.dpa4_segment_softmax_bwd.default", ops)
        self.assertIn("deepmd.dpa4_segment_softmax_bwd2.default", ops)

    def test_equiv_rmsnorm_symbolic_bwd2(self) -> None:
        N, L, F, C = 4, 2, 2, 8
        D = (L + 1) ** 2
        x = torch.randn(N, D, F, C, requires_grad=True)
        balance_weight = torch.ones(D)
        adam_scale = torch.ones(L + 1, F, C, requires_grad=True)
        expand_index = torch.zeros(D, dtype=torch.int64)
        bias = torch.zeros(F, C, requires_grad=True)

        def fn(x_in, bw_in, s_in, ei_in, b_in):
            out, _, _ = torch.ops.deepmd.dpa4_equiv_rmsnorm_fwd(
                x_in, bw_in, s_in, ei_in, b_in, 1e-5
            )
            g1 = torch.autograd.grad(
                out.sum(), (x_in, s_in, b_in), create_graph=True
            )
            return torch.autograd.grad(sum(g.sum() for g in g1), (x_in, s_in))

        gm = _trace_symbolic_bwd2(
            fn, x, balance_weight, adam_scale, expand_index, bias
        )
        ops = _op_names(gm)
        self.assertIn("deepmd.dpa4_equiv_rmsnorm_fwd.default", ops)
        self.assertIn("deepmd.dpa4_equiv_rmsnorm_bwd.default", ops)
        self.assertIn("deepmd.dpa4_equiv_rmsnorm_bwd2.default", ops)


if __name__ == "__main__":
    unittest.main()
