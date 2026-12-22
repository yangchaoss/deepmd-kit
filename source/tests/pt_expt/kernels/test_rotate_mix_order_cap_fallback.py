from __future__ import annotations

# SPDX-License-Identifier: LGPL-3.0-or-later
"""Order-cap fallback coverage for rank-zero and low-rank rotate-mix."""

from types import SimpleNamespace

import pytest
import torch

from deepmd.pt_expt.kernels.triton.sezm import so2_value_path


def _unexpected(*args) -> None:
    raise AssertionError("denied bwd2 re-entered a Triton rotate-mix op")


@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize("subset", ("x", "w", "k", "xw", "xk", "wk", "xwk"))
def test_rotate_mix_bwd2_uses_eager_references(
    monkeypatch, rank: int, subset: str
) -> None:
    """Every cotangent subset remains eager at the configured second order."""
    torch.manual_seed(59 + rank)
    lmax, n_focus, focus_dim = 1, 2, 2
    n_edge, dim, reduced_dim, c_wide = 2, 4, 4, 4
    src = torch.tensor([0, 1])
    x = torch.randn(n_edge, dim, c_wide, dtype=torch.float64)
    wigner = torch.randn(n_edge, dim, dim, dtype=torch.float64)
    if rank == 0:
        kc = torch.randn(n_edge, lmax + 1, c_wide, dtype=torch.float64)
        cb = torch.empty(0, c_wide, dtype=torch.float64)
    else:
        kernel_slots = (lmax + 1) ** 2 + lmax**2
        kc = torch.randn(n_edge, kernel_slots, rank, dtype=torch.float64)
        cb = torch.randn(rank, c_wide, dtype=torch.float64)
    grad_u = torch.randn(n_focus, n_edge, reduced_dim * focus_dim, dtype=torch.float64)
    cotangents = {
        "x": torch.randn_like(x) if "x" in subset else None,
        "w": torch.randn_like(wigner) if "w" in subset else None,
        "k": torch.randn_like(kc) if "k" in subset else None,
    }

    ref_x = x.clone().requires_grad_()
    ref_wigner = wigner.clone().requires_grad_()
    ref_kc = kc.clone().requires_grad_()
    ref_cb = cb.clone().requires_grad_(rank > 0)
    ref_grad_u = grad_u.clone().requires_grad_()
    ref_output = so2_value_path._rotate_mix_reference(
        ref_x, src, ref_wigner, ref_kc, ref_cb, lmax, n_focus, rank
    )
    first_inputs = (ref_x, ref_wigner, ref_kc, ref_cb) if rank else (
        ref_x,
        ref_wigner,
        ref_kc,
    )
    first = torch.autograd.grad(
        ref_output, first_inputs, ref_grad_u, create_graph=True
    )
    scalar = sum(
        (
            (gradient * cotangents[name]).sum()
            for name, gradient in zip(("x", "w", "k"), first, strict=False)
            if name in cotangents and cotangents[name] is not None
        ),
        torch.zeros((), dtype=torch.float64),
    )
    second_inputs = (ref_grad_u, ref_x, ref_wigner, ref_kc, ref_cb) if rank else (
        ref_grad_u,
        ref_x,
        ref_wigner,
        ref_kc,
    )
    expected = torch.autograd.grad(scalar, second_inputs, allow_unused=True)

    calls: list[tuple[str | None, int]] = []
    monkeypatch.setattr(
        so2_value_path,
        "triton_handles",
        lambda device, op=None, order=0: calls.append((op, order)) or False,
    )
    eager_calls = {"forward": 0, "backward": 0}
    forward_impl = so2_value_path._rotate_mix_reference
    backward_impl = so2_value_path._rotate_mix_backward_reference

    def forward(*args):
        eager_calls["forward"] += 1
        return forward_impl(*args)

    def backward(*args):
        eager_calls["backward"] += 1
        return backward_impl(*args)

    monkeypatch.setattr(so2_value_path, "_rotate_mix_reference", forward)
    monkeypatch.setattr(so2_value_path, "_rotate_mix_backward_reference", backward)
    monkeypatch.setattr(
        so2_value_path,
        "_rotate_mix_op",
        _unexpected,
    )
    monkeypatch.setattr(
        so2_value_path,
        "_rotate_mix_bwd_op",
        _unexpected,
    )
    ctx = SimpleNamespace(
        saved_tensors=(grad_u, x, src, wigner, kc, cb),
        lmax=lmax,
        n_focus=n_focus,
        rank=rank,
        needs_input_grad=(True, True, False, True, True, rank > 0),
    )
    actual = so2_value_path._rotate_mix_bwd_backward(
        ctx, cotangents["x"], cotangents["w"], cotangents["k"]
    )
    actual_values = (actual[0], actual[1], actual[3], actual[4], actual[5])

    assert calls == [("sezm_triton::so2_rotate_mix", 2)]
    assert eager_calls == {"forward": len(subset), "backward": len(subset)}
    for got, want in zip(actual_values[: len(expected)], expected, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-9)
