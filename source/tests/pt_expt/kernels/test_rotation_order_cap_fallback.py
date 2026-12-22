# SPDX-License-Identifier: LGPL-3.0-or-later
"""Order-cap fallback coverage for block SO(2) rotation autograd."""

from types import SimpleNamespace

import pytest
import torch

from deepmd.pt_expt.kernels.triton.sezm import so2_rotation as rotation


@pytest.mark.parametrize("operation", ("to_local", "back", "back_so2"))
def test_block_bwd2_uses_eager_references(monkeypatch, operation: str) -> None:
    """A denied second order uses eager callables and preserves each layout."""
    calls: list[tuple[str, int]] = []

    def gate(device, op=None, order=0):
        calls.append((op, order))
        return order < 2

    monkeypatch.setattr(rotation, "triton_handles", gate)
    triton_calls = []
    for name in (
        "_block_to_local_op",
        "_block_to_local_bwd_op",
        "_block_back_op",
        "_block_back_bwd_op",
        "_block_back_so2_op",
        "_block_back_so2_bwd_op",
    ):
        monkeypatch.setattr(
            rotation,
            name,
            lambda *args, _name=name: triton_calls.append(_name),
        )

    lmax = 1
    dim = 4
    torch.manual_seed(31)
    wigner = torch.randn(2, dim, dim, dtype=torch.float64)
    grad_out = torch.randn(2, dim, 2, dtype=torch.float64)
    grad_wigner = torch.randn_like(wigner)
    eager_calls = {"forward": 0, "backward": 0}

    if operation == "to_local":
        x = torch.randn(3, dim, 2, dtype=torch.float64)
        src = torch.tensor([0, 2])
        grad_x = torch.randn_like(x)
        forward_impl = rotation.rotate_to_local_reference
        backward_impl = rotation._rotate_to_local_bwd_eager

        def forward(*args):
            eager_calls["forward"] += 1
            return forward_impl(*args)

        def backward(*args):
            eager_calls["backward"] += 1
            return backward_impl(*args)

        monkeypatch.setattr(rotation, "rotate_to_local_reference", forward)
        monkeypatch.setattr(rotation, "_rotate_to_local_bwd_eager", backward)
        ctx = SimpleNamespace(
            saved_tensors=(grad_out, x, src, wigner),
            lmax=lmax,
            needs_input_grad=(True,),
        )
        actual = rotation._block_to_local_bwd_backward(ctx, grad_x, grad_wigner)
        coeff = rotation.build_m_major_index(lmax, 1, device=x.device)
        expected_out = forward_impl(grad_x, src, wigner, coeff, dim) + forward_impl(
            x, src, grad_wigner, coeff, dim
        )
        expected_x, expected_w = backward_impl(
            grad_out, grad_x, src, grad_wigner, coeff, dim
        )
        expected = (expected_out, expected_x, None, expected_w, None)
        op_key = "sezm_triton::rotate_to_local_block"
    elif operation == "back":
        x = torch.randn(2, dim, 2, dtype=torch.float64)
        grad_x = torch.randn_like(x)
        forward_impl = rotation.rotate_back_reference
        backward_impl = rotation._rotate_back_bwd_eager

        def forward(*args):
            eager_calls["forward"] += 1
            return forward_impl(*args)

        def backward(*args):
            eager_calls["backward"] += 1
            return backward_impl(*args)

        monkeypatch.setattr(rotation, "rotate_back_reference", forward)
        monkeypatch.setattr(rotation, "_rotate_back_bwd_eager", backward)
        ctx = SimpleNamespace(
            saved_tensors=(grad_out, x, wigner),
            lmax=lmax,
            needs_input_grad=(True,),
        )
        actual = rotation._block_back_bwd_backward(ctx, grad_x, grad_wigner)
        coeff = rotation.build_m_major_index(lmax, 1, device=x.device)
        expected_out = forward_impl(grad_x, wigner, coeff, dim) + forward_impl(
            x, grad_wigner, coeff, dim
        )
        expected_x, expected_w = backward_impl(
            grad_out, grad_x, grad_wigner, coeff, dim
        )
        expected = (expected_out, expected_x, expected_w, None)
        op_key = "sezm_triton::rotate_back_block"
    else:
        x = torch.randn(2, 2, dim, 1, dtype=torch.float64)
        grad_x = torch.randn_like(x)
        forward_impl = rotation.rotate_back_reference
        backward_impl = rotation._rotate_back_bwd_eager

        def eager_forward(*args):
            eager_calls["forward"] += 1
            return forward_impl(*args)

        def eager_backward(*args):
            eager_calls["backward"] += 1
            return backward_impl(*args)

        monkeypatch.setattr(rotation, "rotate_back_reference", eager_forward)
        monkeypatch.setattr(rotation, "_rotate_back_bwd_eager", eager_backward)
        ctx = SimpleNamespace(
            saved_tensors=(grad_out, x, wigner),
            lmax=lmax,
            needs_input_grad=(True,),
        )
        actual = rotation._block_back_so2_bwd_backward(ctx, grad_x, grad_wigner)
        coeff = rotation.build_m_major_index(lmax, 1, device=x.device)
        x_std = x.transpose(1, 2).reshape(2, dim, -1)
        h_std = grad_x.transpose(1, 2).reshape(2, dim, -1)
        expected_out = forward_impl(h_std, wigner, coeff, dim) + forward_impl(
            x_std, grad_wigner, coeff, dim
        )
        expected_std, expected_w = backward_impl(
            grad_out, h_std, grad_wigner, coeff, dim
        )
        expected = (
            expected_out,
            expected_std.view_as(grad_x.transpose(1, 2)).transpose(1, 2),
            expected_w,
            None,
        )
        op_key = "sezm_triton::rotate_back_block_so2"

    assert calls == [(op_key, 2)]
    assert triton_calls == []
    assert eager_calls["forward"] == 2
    assert eager_calls["backward"] == 1
    for got, want in zip(actual, expected, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want)


def test_rotate_back_bwd1_respects_order_zero_cap(monkeypatch) -> None:
    """A dense backward cap selects the existing eager implementation."""
    calls = []
    eager_calls = []
    monkeypatch.setattr(
        rotation,
        "triton_handles",
        lambda device, op=None, order=0: calls.append((op, order)) or False,
    )
    original = rotation._rotate_back_bwd_eager

    def eager(*args):
        eager_calls.append(True)
        return original(*args)

    monkeypatch.setattr(rotation, "_rotate_back_bwd_eager", eager)
    x = torch.randn(2, 4, 2)
    wigner = torch.randn(2, 4, 4)
    grad_out = torch.randn_like(x)
    coeff = rotation.build_m_major_index(1, 1, device=x.device)
    result = rotation._rotate_back_bwd_impl(grad_out, x, wigner, coeff, 4)
    expected = original(grad_out, x, wigner, coeff, 4)

    assert calls == [("sezm_triton::rotate_back", 1)]
    assert eager_calls == [True]
    for got, want in zip(result, expected, strict=True):
        torch.testing.assert_close(got, want)
