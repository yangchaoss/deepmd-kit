from __future__ import annotations

# SPDX-License-Identifier: LGPL-3.0-or-later
"""Eager second-order fallback for full and partial flash cotangents."""

from types import SimpleNamespace

import pytest
import torch

from deepmd.pt_expt.kernels.triton.sezm import flash_atten


def _unexpected(*args) -> None:
    raise AssertionError("denied bwd2 entered a Triton second-order kernel")


@pytest.mark.parametrize("subset", ("x", "w", "a", "xw", "xa", "wa", "xwa"))
def test_flash_bwd2_cotangents_use_eager_references(
    monkeypatch, subset: str
) -> None:
    """All seven cotangent subsets avoid the order-capped Triton re-entry."""
    torch.manual_seed(43)
    lmax, n_head, n_nodes = 1, 1, 3
    n_edge, n_focus, focus_dim = 2, 2, 2
    dim, reduced_dim = 4, 4
    x = torch.randn(n_edge, n_focus, reduced_dim, focus_dim, dtype=torch.float64)
    wigner = torch.randn(n_edge, dim, dim, dtype=torch.float64)
    rescale = torch.rand(dim, dtype=torch.float64)
    alpha = torch.rand(n_edge, n_focus, n_head, dtype=torch.float64)
    order = torch.tensor([0, 1])
    row_ptr = torch.tensor([0, 1, 1, 2])
    dst = torch.tensor([0, 2])
    grad_out = torch.randn(n_nodes, dim, n_focus * focus_dim, dtype=torch.float64)
    cotangents = {
        "x": torch.randn_like(x) if "x" in subset else None,
        "w": torch.randn_like(wigner) if "w" in subset else None,
        "a": torch.randn_like(alpha) if "a" in subset else None,
    }

    ref_x = x.clone().requires_grad_()
    ref_wigner = wigner.clone().requires_grad_()
    ref_alpha = alpha.clone().requires_grad_()
    ref_grad_out = grad_out.clone().requires_grad_()
    ref_output = flash_atten.flash_atten_aggregate_reference(
        ref_x, ref_wigner, rescale, ref_alpha, dst, n_nodes, lmax, n_head
    )
    first = torch.autograd.grad(
        ref_output,
        (ref_x, ref_wigner, ref_alpha),
        ref_grad_out,
        create_graph=True,
    )
    scalar = sum(
        (
            (gradient * cotangents[name]).sum()
            for name, gradient in zip(("x", "w", "a"), first, strict=True)
            if cotangents[name] is not None
        ),
        torch.zeros((), dtype=torch.float64),
    )
    expected = torch.autograd.grad(
        scalar,
        (ref_grad_out, ref_x, ref_wigner, ref_alpha),
        allow_unused=True,
    )

    calls: list[tuple[str | None, int]] = []
    monkeypatch.setattr(
        flash_atten,
        "triton_handles",
        lambda device, op=None, order=0: calls.append((op, order)) or False,
    )
    eager_calls = {"forward": 0, "backward": 0}
    forward_impl = flash_atten.flash_atten_aggregate_reference
    backward_impl = flash_atten._flash_atten_backward_reference

    def forward(*args):
        eager_calls["forward"] += 1
        return forward_impl(*args)

    def backward(*args):
        eager_calls["backward"] += 1
        return backward_impl(*args)

    monkeypatch.setattr(flash_atten, "flash_atten_aggregate_reference", forward)
    monkeypatch.setattr(flash_atten, "_flash_atten_backward_reference", backward)
    monkeypatch.setattr(
        flash_atten,
        "_flash_2nd_gather_op",
        _unexpected,
    )
    monkeypatch.setattr(
        flash_atten,
        "_flash_2nd_edge_op",
        _unexpected,
    )
    ctx = SimpleNamespace(
        saved_tensors=(grad_out, x, wigner, rescale, alpha, order, row_ptr, dst),
        lmax=lmax,
        n_head=n_head,
        needs_input_grad=(True,),
    )
    actual = flash_atten._bwd_backward(
        ctx, cotangents["x"], cotangents["w"], cotangents["a"]
    )

    assert calls == [("sezm_triton::flash_atten_aggregate", 2)]
    assert eager_calls == {"forward": len(subset), "backward": len(subset)}
    for got, want in zip((actual[0], actual[1], actual[2], actual[4]), expected, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-10)
