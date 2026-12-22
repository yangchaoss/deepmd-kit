# SPDX-License-Identifier: LGPL-3.0-or-later
"""The segmented-softmax backward keeps the forward's fail-closed gate.

On a device whose Triton build has no backend for it the forward falls back to
the eager reference.  The first-order and second-order backward must do the
same instead of entering the Triton kernels unconditionally; this exercises a
device the Triton registry does not serve and checks that both backward orders
stay on the eager reference and agree with autograd through the forward
reference.
"""

from __future__ import (
    annotations,
)

import torch

from deepmd.pt_expt.kernels.triton.sezm import (
    segment_softmax as seg,
)


def _graph() -> tuple[torch.Tensor, ...]:
    """A three-node CSR graph with a degenerate single-edge segment."""
    counts = (2, 1, 2)
    n_nodes = len(counts)
    n_edge = sum(counts)
    row_ptr = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
    order = torch.arange(n_edge, dtype=torch.int64)
    dst = torch.repeat_interleave(
        torch.arange(n_nodes, dtype=torch.int64), torch.tensor(counts)
    )
    torch.manual_seed(0)
    logits = torch.randn(n_edge, 4)
    edge_env = torch.rand(n_edge) + 0.1
    null_logit = torch.randn(4)
    return logits, edge_env, null_logit, order, row_ptr, dst, n_nodes


def test_bwd_and_second_order_fall_back_to_eager(monkeypatch) -> None:
    logits, edge_env, null_logit, order, row_ptr, dst, n_nodes = _graph()
    # Force a device the Triton registry does not serve.
    monkeypatch.setattr(seg, "triton_handles", lambda device: False)
    assert seg._use_triton(logits) is False

    l = logits.clone().requires_grad_()
    e = edge_env.clone().requires_grad_()
    n = null_logit.clone().requires_grad_()
    alpha = seg.segment_softmax(l, e, n, order, row_ptr, dst)

    lr = logits.clone().requires_grad_()
    er = edge_env.clone().requires_grad_()
    nr = null_logit.clone().requires_grad_()
    alpha_ref = seg._segment_softmax_reference(lr, er, nr, dst, n_nodes)
    torch.testing.assert_close(alpha, alpha_ref)

    g = torch.randn_like(alpha).requires_grad_()
    # First order: the gated Triton backward is never entered.
    grads = torch.autograd.grad(alpha, (l, e, n), g, create_graph=True)
    grads_ref = torch.autograd.grad(alpha_ref, (lr, er, nr), g, create_graph=True)
    for got, want in zip(grads, grads_ref):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    # Second order: differentiate the first-order outputs again.
    h = [torch.randn_like(t) for t in grads]
    loss = sum((a * b).sum() for a, b in zip(grads, h))
    loss_ref = sum((a * b).sum() for a, b in zip(grads_ref, h))
    second = torch.autograd.grad(loss, (l, e, n, g), allow_unused=True)
    second_ref = torch.autograd.grad(loss_ref, (lr, er, nr, g), allow_unused=True)
    for got, want in zip(second, second_ref):
        assert (got is None) == (want is None)
        if want is not None:
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)
