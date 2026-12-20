# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standard ``torch.library`` operator surface for the generic accelerator paths.

The DPA4 / DPA4C host pipeline and the out-of-tree accelerator packages need one
device-agnostic contract for the few primitives that a private-use device wants
to serve with its own kernel. This module owns that surface under the ``deepmd``
namespace, matching ``ARCHITECTURE_V2.md`` and the route-3 registration:

* ``deepmd::hybridmuon_ns5_step`` -- the HybridMuon NS5 matrix update over a list
  of 2-D matrices (any shape, any group length) with optional Nesterov momentum,
  Magma damping and weight decay; it mutates ``parameters`` / ``momentum`` /
  ``magma_scores`` in place.
* ``deepmd::v22_build_graph`` -- the dense V22 neighbour graph and its stable CSR
  views from caller-enumerated extended coordinates.
* ``deepmd::segment_reduce_csr`` -- the deterministic CSR segment reduction.

Each operator carries a native, device-agnostic PyTorch reference registered at
``CompositeExplicitAutograd``, so a stock installation runs on CUDA, CPU and any
private-use accelerator with no provider installed and no device branch in the
host. An accelerator package binds a faster kernel for its own dispatch key with
:func:`register_dispatch_kernel`; the PyTorch dispatcher then routes every tensor
to that kernel by device and leaves the reference for the other devices.

Registration is idempotent and co-exists with a provider that registered the same
operator first: an existing operator is reused instead of redefined.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )

HYBRIDMUON_NS5_STEP = "deepmd::hybridmuon_ns5_step"
V22_BUILD_GRAPH = "deepmd::v22_build_graph"
SEGMENT_REDUCE_CSR = "deepmd::segment_reduce_csr"

#: The dispatch key the native, device-agnostic reference is registered under.
#: The dispatcher consults it only for a device that has no kernel of its own.
NATIVE_FALLBACK_KEY = "CompositeExplicitAutograd"

_NAMESPACE = "deepmd"

# --- Operator schemas (the cross-route contract, ARCHITECTURE_V2.md §2) -------

_HYBRIDMUON_NS5_STEP_SCHEMA = (
    "hybridmuon_ns5_step(Tensor[] updates, Tensor(a1!)[] parameters, "
    "Tensor(a2!)[] momentum, Tensor(a3!)[] magma_scores, float[] lr_scales, "
    "float[] decays, float[] dampings, float momentum_factor, "
    "bool use_momentum, bool use_magma) -> ()"
)
_V22_BUILD_GRAPH_SCHEMA = (
    "v22_build_graph(Tensor xyz, Tensor types, Tensor owner, int nloc, float cutoff) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)
_SEGMENT_REDUCE_CSR_SCHEMA = (
    "segment_reduce_csr(Tensor data, Tensor dst, Tensor order, Tensor ptr, Tensor mask) "
    "-> Tensor"
)

_SCHEMAS: dict[str, str] = {
    HYBRIDMUON_NS5_STEP: _HYBRIDMUON_NS5_STEP_SCHEMA,
    V22_BUILD_GRAPH: _V22_BUILD_GRAPH_SCHEMA,
    SEGMENT_REDUCE_CSR: _SEGMENT_REDUCE_CSR_SCHEMA,
}

# --- Newton-Schulz / Magma constants (route-3 parity) ------------------------

_NS_EPS = 1.0e-7
_NS_STEPS = 5
# x <- A * x + B * cross + C * square for the quintic Newton-Schulz polynomial.
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

_MAGMA_EMA = 0.9
_MAGMA_MIN = 0.1
_MAGMA_EPS = 1.0e-12
_MAGMA_SMIN = 0.3775406687981454
_MAGMA_SMAX = 0.6224593312018546


# ---------------------------------------------------------------------------
# Native reference kernels
# ---------------------------------------------------------------------------


def _wide_view(matrix: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(wide_matrix, transposed)`` with the small side as rows."""
    rows, cols = matrix.shape
    if rows <= cols:
        return matrix, False
    return matrix.transpose(0, 1), True


def _orthogonalize_wide(matrices: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Run the five-step NS recurrence on same-shape wide matrices as GEMMs."""
    stacked = torch.stack(list(matrices), dim=0)
    flat = stacked.reshape(stacked.shape[0], -1)
    norm = torch.linalg.vector_norm(flat, dim=1).clamp_min(_NS_EPS)
    value = stacked / norm.view(-1, 1, 1)
    for _ in range(_NS_STEPS):
        gram = torch.bmm(value, value.transpose(1, 2))
        cross = torch.bmm(gram, value)
        square = torch.bmm(gram, cross)
        value = _NS_A * value + _NS_B * cross + _NS_C * square
    return list(value.unbind(dim=0))


def _magma_damp(
    momentum_buffer: torch.Tensor,
    grad: torch.Tensor,
    score: torch.Tensor,
) -> torch.Tensor:
    """Return the Magma-lite damping for one matrix, updating ``score``."""
    dot = torch.sum(momentum_buffer * grad)
    norm_m = torch.sqrt(torch.sum(momentum_buffer * momentum_buffer))
    norm_g = torch.sqrt(torch.sum(grad * grad))
    denom = torch.clamp(norm_m * norm_g, min=_MAGMA_EPS)
    cosine = torch.clamp(dot / denom, -1.0, 1.0)
    raw = torch.clamp(
        (torch.sigmoid(cosine * 0.5) - _MAGMA_SMIN) / (_MAGMA_SMAX - _MAGMA_SMIN),
        0.0,
        1.0,
    )
    updated = _MAGMA_EMA * score + (1.0 - _MAGMA_EMA) * raw
    score.copy_(updated)
    return _MAGMA_MIN + (1.0 - _MAGMA_MIN) * updated


def _native_hybridmuon_ns5_step(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    momentum: Sequence[torch.Tensor],
    magma_scores: Sequence[torch.Tensor],
    lr_scales: Sequence[float],
    decays: Sequence[float],
    dampings: Sequence[float],
    momentum_factor: float,
    use_momentum: bool,
    use_magma: bool,
) -> None:
    """Device-agnostic full-size HybridMuon NS5 update (route-3 CPU reference)."""
    if len(updates) != len(parameters):
        raise ValueError("updates and parameters must have equal length")
    count = len(updates)
    if count < 1:
        raise ValueError("at least one matrix is required")
    for label, group in (
        ("lr_scales", lr_scales),
        ("decays", decays),
        ("dampings", dampings),
    ):
        if len(group) != count:
            raise ValueError(f"{label} must match the matrix count")
    if use_momentum and len(momentum) != count:
        raise ValueError("momentum must match the matrix count")
    if use_magma and len(magma_scores) != count:
        raise ValueError("magma_scores must match the matrix count")
    if use_magma and not use_momentum:
        raise ValueError("magma damping requires momentum buffers")

    device = parameters[0].device
    canonical: list[torch.Tensor] = []
    transposed: list[bool] = []
    damps: list[torch.Tensor] = []
    for index, (update, parameter) in enumerate(zip(updates, parameters)):
        if update.device != parameter.device or update.shape != parameter.shape:
            raise ValueError("updates and parameters must be 2-D pairs on one device")
        if update.ndim != 2:
            raise ValueError("each update/parameter must be a 2-D matrix")
        if update.device != device:
            raise ValueError("all matrices must share one device")
        if use_momentum:
            buffer = momentum[index]
            if buffer.shape != update.shape or buffer.device != device:
                raise ValueError(f"momentum[{index}] shape/device mismatch")
            buffer.mul_(float(momentum_factor)).add_(
                update, alpha=1.0 - float(momentum_factor)
            )
            value = update + float(momentum_factor) * (buffer - update)
            wide, flipped = _wide_view(value.contiguous())
        else:
            wide, flipped = _wide_view(update.contiguous())
        canonical.append(wide)
        transposed.append(flipped)
        if use_magma:
            score = magma_scores[index]
            if score.numel() != 1:
                raise ValueError(f"magma_score[{index}] must hold one float")
            damps.append(_magma_damp(momentum[index], update, score))
        else:
            damps.append(torch.as_tensor(float(dampings[index]), device=device))

    buckets: dict[tuple[int, int], list[int]] = {}
    for index, matrix in enumerate(canonical):
        buckets.setdefault(tuple(matrix.shape), []).append(index)

    for indices in buckets.values():
        group = _orthogonalize_wide([canonical[i] for i in indices])
        for index, matrix in zip(indices, group):
            orth = matrix.transpose(0, 1) if transposed[index] else matrix
            scaled = orth * (float(lr_scales[index]) * damps[index])
            parameters[index].mul_(float(decays[index])).sub_(scaled)


def _make_csr_ready(
    index: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable-sort an index already validated to lie in ``[0, rows)``."""
    device = index.device
    if index.numel() == 0:
        order = torch.empty((0,), dtype=torch.int64, device=device)
        ptr = torch.zeros((rows + 1,), dtype=torch.int64, device=device)
        return order, ptr
    if rows <= 2**31 - 1:
        key = index if index.dtype == torch.int32 else index.to(torch.int32)
    else:
        key = index.to(torch.int64)
    order = torch.argsort(key, stable=True)
    sorted_key = key.index_select(0, order)
    boundaries = torch.arange(rows + 1, dtype=key.dtype, device=device)
    ptr = torch.searchsorted(sorted_key, boundaries).to(torch.int64)
    return order.to(torch.int64), ptr


def _native_v22_build_graph(
    xyz: torch.Tensor,
    types: torch.Tensor,
    owner: torch.Tensor,
    nloc: int,
    cutoff: float,
) -> tuple[torch.Tensor, ...]:
    """Device-agnostic dense V22 neighbour graph (route-3 CPU reference).

    Periodic ghost enumeration stays with the caller: ``xyz`` holds the extended
    coordinates, ``types`` their (non-negative) types and ``owner[f, j]`` maps an
    extended atom/image in frame ``f`` to its local atom index.
    """
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or types.shape != xyz.shape[:2]:
        raise ValueError("expected xyz [frames, extended_atoms, 3] and matching types")
    if owner.shape != types.shape or owner.device != xyz.device:
        raise ValueError("owner must match the extended type tensor and device")
    if owner.dtype not in (torch.int32, torch.int64):
        raise ValueError("owner must be integral")
    if type(nloc) is not int or not 0 < nloc <= xyz.shape[1]:
        raise ValueError("invalid local atom count")

    frames, nall, _ = xyz.shape
    rows_count = frames * nloc
    local = xyz[:, :nloc, :]
    delta = xyz[:, None, :, :] - local[:, :, None, :]
    dx, dy, dz = delta.unbind(dim=-1)
    # Same association as the device kernel: (dx*dx + dz*dz) + dy*dy.
    distance = torch.sqrt((dx * dx + dz * dz) + dy * dy)
    valid_type = (types[:, :nloc] >= 0).unsqueeze(-1) & (types >= 0).unsqueeze(1)
    local_ids = torch.arange(nloc, device=xyz.device).view(1, nloc, 1)
    extended_ids = torch.arange(nall, device=xyz.device).view(1, 1, nall)
    mask = valid_type & (local_ids != extended_ids) & (distance <= cutoff)

    flat_owner = owner.reshape(-1)
    if bool(((flat_owner < 0) | (flat_owner >= nloc)).any()):
        raise ValueError("owner indices must address local atoms")
    keep = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    row = torch.div(keep, nall, rounding_mode="floor")
    frame = torch.div(row, nloc, rounding_mode="floor")
    local_dst = row - frame * nloc
    extended_src = keep - row * nall
    src_local = flat_owner.index_select(0, frame * nall + extended_src).to(torch.int64)
    src = frame * nloc + src_local
    dst = row
    edge_index = torch.stack((src, dst), dim=0)
    edge_vec = xyz[frame, extended_src] - xyz[frame, local_dst]
    edge_mask = torch.ones((keep.numel(),), device=xyz.device, dtype=torch.bool)
    destination_order = torch.arange(keep.numel(), dtype=torch.int64, device=xyz.device)
    boundaries = torch.arange(rows_count + 1, dtype=torch.int64, device=xyz.device)
    destination_row_ptr = torch.searchsorted(dst, boundaries).to(torch.int64)
    source_order, source_row_ptr = _make_csr_ready(src, rows_count)
    n_node = torch.full((frames,), nloc, device=xyz.device, dtype=torch.int64)
    return (
        n_node,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
    )


def _native_segment_reduce_csr(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Reduce active ``[edge, channel]`` rows by destination with a CSR view."""
    if data.ndim != 2 or ptr.ndim != 1 or ptr.dtype != torch.int64:
        raise ValueError("segment_reduce_csr expects a (E, C) payload and int64 ptr")
    nodes = ptr.shape[0] - 1
    ordered = data.index_select(0, order.to(torch.int64))
    keep = mask.index_select(0, order.to(torch.int64))
    keep = keep.view(keep.shape[0], *([1] * (data.dim() - 1)))
    positions = torch.arange(data.shape[0], device=data.device)
    row = (torch.searchsorted(ptr, positions, side="right") - 1).clamp_(0, nodes - 1)
    out = data.new_zeros((nodes, *data.shape[1:]))
    out.index_add_(
        0,
        row.to(torch.int64),
        torch.where(keep, ordered, torch.zeros_like(ordered)),
    )
    return out


# ---------------------------------------------------------------------------
# Fake kernels and autograd formula
# ---------------------------------------------------------------------------


def _fake_hybridmuon_ns5_step(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    momentum: Sequence[torch.Tensor],
    magma_scores: Sequence[torch.Tensor],
    lr_scales: Sequence[float],
    decays: Sequence[float],
    dampings: Sequence[float],
    momentum_factor: float,
    use_momentum: bool,
    use_magma: bool,
) -> None:
    return None


def _fake_v22_build_graph(
    xyz: torch.Tensor,
    types: torch.Tensor,
    owner: torch.Tensor,
    nloc: int,
    cutoff: float,
) -> tuple[torch.Tensor, ...]:
    frames, nall = xyz.shape[0], xyz.shape[1]
    edges = torch.library.get_ctx().new_dynamic_size()
    rows = frames * nloc
    n_node = xyz.new_full((frames,), nloc, dtype=torch.int64)
    return (
        n_node,
        xyz.new_empty((2, edges), dtype=torch.int64),
        xyz.new_empty((edges, 3)),
        xyz.new_empty((edges,), dtype=torch.bool),
        xyz.new_empty((edges,), dtype=torch.int64),
        xyz.new_empty((rows + 1,), dtype=torch.int64),
        xyz.new_empty((edges,), dtype=torch.int64),
        xyz.new_empty((rows + 1,), dtype=torch.int64),
    )


def _fake_segment_reduce_csr(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return data.new_empty((ptr.shape[0] - 1, data.shape[1]))


def _segment_reduce_csr_setup_context(ctx: Any, inputs: Any, output: Any) -> None:
    _, dst, order, ptr, mask = inputs
    ctx.save_for_backward(dst, order, ptr, mask)


def _segment_reduce_csr_backward(
    ctx: Any, grad_output: torch.Tensor
) -> tuple[torch.Tensor, None, None, None, None]:
    """Scatter each row's cotangent back onto its edges, dropping masked edges."""
    dst, _order, _ptr, mask = ctx.saved_tensors
    gathered = grad_output.index_select(0, dst.to(torch.int64))
    valid = mask.view(mask.shape[0], *([1] * (gathered.dim() - 1)))
    return (
        torch.where(valid, gathered, torch.zeros_like(gathered)),
        None,
        None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_DEFINE_LIBRARY: Any = None
_IMPL_LIBRARY: Any = None

#: The native reference kernel of every op, keyed by name.
_NATIVE_KERNELS: dict[str, Callable] = {
    HYBRIDMUON_NS5_STEP: _native_hybridmuon_ns5_step,
    V22_BUILD_GRAPH: _native_v22_build_graph,
    SEGMENT_REDUCE_CSR: _native_segment_reduce_csr,
}

_FAKE_KERNELS: dict[str, Callable] = {
    HYBRIDMUON_NS5_STEP: _fake_hybridmuon_ns5_step,
    V22_BUILD_GRAPH: _fake_v22_build_graph,
    SEGMENT_REDUCE_CSR: _fake_segment_reduce_csr,
}


def _short_name(op_name: str) -> str:
    return op_name.split("::")[-1]


def _exists(op_name: str) -> bool:
    return hasattr(torch.ops.deepmd, _short_name(op_name))


def _define_library() -> Any:
    global _DEFINE_LIBRARY
    if _DEFINE_LIBRARY is None:
        # A FRAGMENT block keeps this surface loadable next to the C++ operator
        # library and any provider that already opened the ``deepmd`` namespace.
        _DEFINE_LIBRARY = torch.library.Library(_NAMESPACE, "FRAGMENT")
    return _DEFINE_LIBRARY


def _impl_library() -> Any:
    global _IMPL_LIBRARY
    if _IMPL_LIBRARY is None:
        _IMPL_LIBRARY = torch.library.Library(_NAMESPACE, "IMPL")
    return _IMPL_LIBRARY


def _register() -> None:
    """Define every operator and its native fallback once, idempotently."""
    lib = _define_library()
    for op_name, schema in _SCHEMAS.items():
        if _exists(op_name):
            # A provider (or an earlier import) owns this operator already; reuse
            # it instead of redefining its schema.
            continue
        short = _short_name(op_name)
        lib.define(schema)
        lib.impl(short, _NATIVE_KERNELS[op_name], NATIVE_FALLBACK_KEY)
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "Meta"):
            torch.library.register_fake(op_name, _FAKE_KERNELS[op_name])
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        SEGMENT_REDUCE_CSR, "Autograd"
    ):
        torch.library.register_autograd(
            torch.ops.deepmd.segment_reduce_csr.default,
            _segment_reduce_csr_backward,
            setup_context=_segment_reduce_csr_setup_context,
        )


_register()


# ---------------------------------------------------------------------------
# Public call wrappers
# ---------------------------------------------------------------------------


def hybridmuon_ns5_step(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    learning_rate: float,
    lr_adjust_coeff: float = 0.18,
    momentum: float | None = None,
    momentum_buffers: Sequence[torch.Tensor] | None = None,
    weight_decay: float = 0.0,
    magma_scores: Sequence[torch.Tensor] | None = None,
    damping: Sequence[float] | None = None,
) -> None:
    """Apply the full-size HybridMuon NS5 update through the standard entry."""
    count = len(parameters)
    if len(updates) != count or count < 1:
        raise ValueError("updates and parameters must be non-empty and equal length")
    decay = 1.0 - float(learning_rate) * float(weight_decay)
    lr_scales = [
        float(learning_rate) * float(lr_adjust_coeff) * float(max(p.shape)) ** 0.5
        for p in parameters
    ]
    dampings = [1.0] * count if damping is None else [float(v) for v in damping]
    torch.ops.deepmd.hybridmuon_ns5_step(
        list(updates),
        list(parameters),
        list(momentum_buffers) if momentum_buffers is not None else [],
        list(magma_scores) if magma_scores is not None else [],
        lr_scales,
        [decay] * count,
        dampings,
        0.0 if momentum is None else float(momentum),
        momentum is not None,
        magma_scores is not None,
    )


def v22_build_graph(
    xyz: torch.Tensor,
    types: torch.Tensor,
    owner: torch.Tensor,
    nloc: int,
    cutoff: float,
) -> NeighborGraph:
    """Build the dense V22 graph through the standard entry, as a graph object."""
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )

    fields = torch.ops.deepmd.v22_build_graph(
        xyz, types, owner, int(nloc), float(cutoff)
    )
    return NeighborGraph(
        n_node=fields[0],
        edge_index=fields[1],
        edge_vec=fields[2],
        edge_mask=fields[3],
        destination_order=fields[4],
        destination_row_ptr=fields[5],
        source_order=fields[6],
        source_row_ptr=fields[7],
    )


def segment_reduce_csr(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Reduce ``data`` over the CSR rows through the standard entry."""
    return torch.ops.deepmd.segment_reduce_csr(data, dst, order, ptr, mask)


# ---------------------------------------------------------------------------
# Provider registration
# ---------------------------------------------------------------------------


def register_dispatch_kernel(op_name: str, device_type: str, kernel: Callable) -> None:
    """Bind a provider kernel to one operator for one device type.

    An accelerator package calls this once, as its device runtime loads, passing
    its own device type (the same string torch uses, e.g. ``"musa"``) and a
    kernel with the operator's schema. PyTorch then routes every tensor of that
    device to ``kernel``; every other device keeps the native reference.

    Parameters
    ----------
    op_name : str
        One of :data:`HYBRIDMUON_NS5_STEP`, :data:`V22_BUILD_GRAPH` or
        :data:`SEGMENT_REDUCE_CSR`.
    device_type : str
        Device type string the kernel serves.
    kernel : Callable
        Kernel with the same signature and return shape as the operator.
    """
    if op_name not in _SCHEMAS:
        raise ValueError(f"Unknown deepmd dispatch op: {op_name!r}")
    if not isinstance(device_type, str) or not device_type:
        raise ValueError("device_type must be a non-empty string")
    if not callable(kernel):
        raise TypeError("Dispatch kernel must be callable")
    _impl_library().impl(_short_name(op_name), kernel, device_type)


def has_native_fallback(op_name: str) -> bool:
    """Whether the operator carries the device-agnostic native fallback kernel."""
    return torch._C._dispatch_has_kernel_for_dispatch_key(op_name, NATIVE_FALLBACK_KEY)
