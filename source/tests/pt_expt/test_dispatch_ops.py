# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standard ``torch.ops.deepmd`` dispatch entries for the generic hot paths.

The operators are the cross-route contract: a stock installation runs the
device-agnostic native reference registered here, and an out-of-tree provider
binds its own kernel for its device with :func:`register_dispatch_kernel`
without the host branching on the device type.
"""

import pytest
import torch

from deepmd.pt_expt import dispatch
from deepmd.pt_expt.dispatch import (
    HYBRIDMUON_NS5_STEP,
    SEGMENT_REDUCE_CSR,
    V22_BUILD_GRAPH,
    has_native_fallback,
    hybridmuon_ns5_step,
    register_dispatch_kernel,
    segment_reduce_csr,
)

# The published cross-route schemas (ARCHITECTURE_V2.md §2, route-3 parity).
_PUBLISHED_SCHEMAS = {
    HYBRIDMUON_NS5_STEP: (
        "hybridmuon_ns5_step(Tensor[] updates, Tensor(a1!)[] parameters, "
        "Tensor(a2!)[] momentum, Tensor(a3!)[] magma_scores, float[] lr_scales, "
        "float[] decays, float[] dampings, float momentum_factor, "
        "bool use_momentum, bool use_magma) -> ()"
    ),
    V22_BUILD_GRAPH: (
        "v22_build_graph(Tensor xyz, Tensor types, Tensor owner, int nloc, float cutoff) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    SEGMENT_REDUCE_CSR: (
        "segment_reduce_csr(Tensor data, Tensor dst, Tensor order, Tensor ptr, Tensor mask) "
        "-> Tensor"
    ),
}

# Newton-Schulz / Magma constants of the reference recurrence.
_NS_A, _NS_B, _NS_C, _NS_EPS, _NS_STEPS = 3.4445, -4.7750, 2.0315, 1.0e-7, 5
_MAGMA_EMA, _MAGMA_MIN, _MAGMA_EPS = 0.9, 0.1, 1.0e-12
_MAGMA_SMIN, _MAGMA_SMAX = 0.3775406687981454, 0.6224593312018546


def _short(op_name: str) -> str:
    return op_name.split("::")[-1]


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Newton-Schulz amplifies floating-point association differences between the
    # batched kernel and the per-matrix reference, so allow a small tolerance.
    torch.testing.assert_close(actual, expected, rtol=1.0e-4, atol=1.0e-4)


def _reference_orthogonalize(value: torch.Tensor) -> torch.Tensor:
    """Independent five-step Newton-Schulz on one matrix, wide orientation."""
    flipped = value.shape[0] > value.shape[1]
    wide = value.transpose(0, 1) if flipped else value
    wide = wide / wide.norm().clamp_min(_NS_EPS)
    for _ in range(_NS_STEPS):
        gram = wide @ wide.transpose(0, 1)
        cross = gram @ wide
        square = gram @ cross
        wide = _NS_A * wide + _NS_B * cross + _NS_C * square
    return wide.transpose(0, 1) if flipped else wide


def _reference_matrix_update(
    update,
    parameter,
    momentum,
    score,
    lr_scale,
    decay,
    damping,
    factor,
    use_momentum,
    use_magma,
) -> None:
    if use_momentum:
        momentum.mul_(factor).add_(update, alpha=1.0 - factor)
        value = update + factor * (momentum - update)
    else:
        value = update
    orth = _reference_orthogonalize(value)
    if use_magma:
        dot = torch.sum(momentum * update)
        denom = (momentum.norm() * update.norm()).clamp_min(_MAGMA_EPS)
        cosine = torch.clamp(dot / denom, -1.0, 1.0)
        raw = torch.clamp(
            (torch.sigmoid(cosine * 0.5) - _MAGMA_SMIN) / (_MAGMA_SMAX - _MAGMA_SMIN),
            0.0,
            1.0,
        )
        updated = _MAGMA_EMA * score + (1.0 - _MAGMA_EMA) * raw
        score.copy_(updated)
        damp = _MAGMA_MIN + (1.0 - _MAGMA_MIN) * updated
    else:
        damp = torch.as_tensor(float(damping))
    parameter.mul_(decay).sub_(orth * (float(lr_scale) * damp))


@pytest.mark.parametrize("op_name", list(_PUBLISHED_SCHEMAS))
def test_op_surface_matches_the_published_contract(op_name: str) -> None:
    assert hasattr(torch.ops.deepmd, _short(op_name))
    assert dispatch._SCHEMAS[op_name] == _PUBLISHED_SCHEMAS[op_name]


@pytest.mark.parametrize("op_name", list(_PUBLISHED_SCHEMAS))
def test_native_fallback_is_registered(op_name: str) -> None:
    assert has_native_fallback(op_name)


def test_hybridmuon_ns5_step_matches_a_reference() -> None:
    torch.manual_seed(0)
    count = 3
    updates = [torch.randn(32, 32) for _ in range(count)]
    parameters = [torch.randn(32, 32) for _ in range(count)]
    momentum = [torch.zeros(32, 32) for _ in range(count)]
    scores = [torch.zeros(1) for _ in range(count)]
    lr_scales = [0.05, 0.08, 0.1]
    decays = [0.99, 0.98, 0.97]
    dampings = [1.0, 0.9, 0.8]
    factor = 0.9

    expected_parameters = [p.clone() for p in parameters]
    expected_momentum = [m.clone() for m in momentum]
    expected_scores = [s.clone() for s in scores]
    torch.ops.deepmd.hybridmuon_ns5_step(
        list(updates),
        list(parameters),
        list(momentum),
        list(scores),
        lr_scales,
        decays,
        dampings,
        factor,
        True,
        True,
    )
    for index in range(count):
        _reference_matrix_update(
            updates[index],
            expected_parameters[index],
            expected_momentum[index],
            expected_scores[index],
            lr_scales[index],
            decays[index],
            dampings[index],
            factor,
            True,
            True,
        )
    for index in range(count):
        _assert_close(parameters[index], expected_parameters[index])
        _assert_close(momentum[index], expected_momentum[index])
        _assert_close(scores[index], expected_scores[index])


def test_hybridmuon_ns5_step_without_momentum_matches_a_reference() -> None:
    torch.manual_seed(1)
    update = torch.randn(64, 48)
    parameter = torch.randn(64, 48)
    expected = parameter.clone()
    torch.ops.deepmd.hybridmuon_ns5_step(
        [update], [parameter], [], [], [0.1], [0.95], [0.75], 0.0, False, False
    )
    _reference_matrix_update(
        update, expected, None, None, 0.1, 0.95, 0.75, 0.0, False, False
    )
    _assert_close(parameter, expected)


def test_hybridmuon_ns5_step_validates_its_lists() -> None:
    matrix = torch.zeros(4, 4)
    with pytest.raises(ValueError, match="equal length"):
        torch.ops.deepmd.hybridmuon_ns5_step(
            [matrix],
            [matrix, matrix],
            [],
            [],
            [0.1, 0.1],
            [1.0],
            [1.0],
            0.0,
            False,
            False,
        )
    with pytest.raises(ValueError, match="matrix count"):
        torch.ops.deepmd.hybridmuon_ns5_step(
            [matrix], [matrix], [], [], [0.1], [], [1.0], 0.0, False, False
        )
    with pytest.raises(ValueError, match="momentum buffers"):
        torch.ops.deepmd.hybridmuon_ns5_step(
            [matrix],
            [matrix],
            [],
            [torch.zeros(1)],
            [0.1],
            [1.0],
            [1.0],
            0.0,
            False,
            True,
        )


def test_hybridmuon_ns5_step_wrapper_defaults_to_no_momentum() -> None:
    update = torch.randn(16, 16)
    parameter = torch.randn(16, 16)
    before = parameter.clone()
    hybridmuon_ns5_step(
        [update], [parameter], learning_rate=0.1, lr_adjust_coeff=0.18, weight_decay=0.0
    )
    # The step must move the parameter and leave it finite.
    assert not torch.equal(parameter, before)
    assert torch.isfinite(parameter).all()


def test_v22_build_graph_builds_the_dense_graph() -> None:
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.0, 1.0]]])
    types = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    owner = torch.tensor([[0, 1, 1]], dtype=torch.int64)
    fields = torch.ops.deepmd.v22_build_graph(xyz, types, owner, 2, 2.0)
    (
        n_node,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
    ) = fields
    assert torch.equal(n_node, torch.tensor([2]))
    # Row-major edge order: (src, dst) = (1,0), (1,0), (0,1), (1,1).
    assert torch.equal(edge_index, torch.tensor([[1, 1, 0, 1], [0, 0, 1, 1]]))
    assert torch.equal(destination_row_ptr, torch.tensor([0, 2, 4]))
    assert torch.equal(source_order, torch.tensor([2, 0, 1, 3]))
    assert torch.equal(source_row_ptr, torch.tensor([0, 1, 4]))
    assert torch.equal(destination_order, torch.tensor([0, 1, 2, 3]))
    assert edge_mask.all()
    assert torch.allclose(
        edge_vec,
        torch.tensor(
            [[1.5, 0.0, 0.0], [1.5, 0.0, 1.0], [-1.5, 0.0, 0.0], [0.0, 0.0, 1.0]]
        ),
    )


def test_v22_build_graph_rejects_a_bad_owner() -> None:
    xyz = torch.zeros((1, 2, 3))
    types = torch.zeros((1, 2), dtype=torch.int64)
    owner = torch.tensor([[0, 5]], dtype=torch.int64)
    with pytest.raises(ValueError, match="owner indices"):
        torch.ops.deepmd.v22_build_graph(xyz, types, owner, 1, 1.0)


def test_segment_reduce_csr_matches_a_manual_reduction_and_differentiates() -> None:
    values = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], requires_grad=True
    )
    dst = torch.tensor([0, 1, 1, 2], dtype=torch.int64)
    order = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    ptr = torch.tensor([0, 1, 3, 4], dtype=torch.int64)
    mask = torch.ones(4, dtype=torch.bool)
    actual = segment_reduce_csr(values, dst, order, ptr, mask)
    expected = torch.stack([values[0], values[1] + values[2], values[3]])
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    # Every edge contributes the cotangent of the node it points at; all ones.
    assert torch.equal(values.grad, torch.ones_like(values))


def test_segment_reduce_csr_drops_masked_edges() -> None:
    values = torch.tensor([[1.0], [2.0], [3.0]])
    dst = torch.tensor([0, 1, 1], dtype=torch.int64)
    order = torch.tensor([0, 1, 2], dtype=torch.int64)
    ptr = torch.tensor([0, 1, 3], dtype=torch.int64)
    mask = torch.tensor([True, False, True])
    actual = segment_reduce_csr(values, dst, order, ptr, mask)
    torch.testing.assert_close(actual, torch.tensor([[1.0], [3.0]]))


def test_register_dispatch_kernel_validates_arguments() -> None:
    with pytest.raises(ValueError, match="Unknown deepmd dispatch op"):
        register_dispatch_kernel("deepmd::not_an_op", "cpu", lambda: None)
    with pytest.raises(ValueError, match="non-empty"):
        register_dispatch_kernel(V22_BUILD_GRAPH, "", lambda: None)
    with pytest.raises(TypeError, match="callable"):
        register_dispatch_kernel(V22_BUILD_GRAPH, "cpu", None)


def test_provider_kernel_overrides_the_native_fallback() -> None:
    calls = []
    native = dispatch._NATIVE_KERNELS[V22_BUILD_GRAPH]

    def provider(*args):
        calls.append(args[3])
        return native(*args)

    register_dispatch_kernel(V22_BUILD_GRAPH, "CPU", provider)
    xyz = torch.zeros((1, 3, 3))
    types = torch.zeros((1, 3), dtype=torch.int64)
    owner = torch.tensor([[0, 1, 1]], dtype=torch.int64)
    torch.ops.deepmd.v22_build_graph(xyz, types, owner, 2, 1.0)
    assert calls == [2]


def test_ops_are_traceable_with_registered_fake() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    def graph(data, dst, order, ptr, mask):
        return torch.ops.deepmd.segment_reduce_csr.default(data, dst, order, ptr, mask)

    data = torch.zeros((3, 2))
    dst = torch.tensor([0, 1, 1], dtype=torch.int64)
    order = torch.tensor([0, 1, 2], dtype=torch.int64)
    ptr = torch.tensor([0, 1, 3], dtype=torch.int64)
    mask = torch.ones(3, dtype=torch.bool)
    with FakeTensorMode() as mode:
        traced = make_fx(graph, tracing_mode="fake")(
            mode.from_tensor(data),
            mode.from_tensor(dst),
            mode.from_tensor(order),
            mode.from_tensor(ptr),
            mode.from_tensor(mask),
        )
    assert "torch.ops.deepmd.segment_reduce_csr.default" in traced.code
