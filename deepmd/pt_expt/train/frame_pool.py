# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-neutral contracts for frame-resident training batches."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from deepmd.utils.batch_size import ceil_div


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class BatchSpec:
    """Frame selection, per-frame nodes, valid edges, and edge capacity."""

    frame_ids: tuple[int, ...]
    n_node: tuple[int, ...]
    edge_count: int
    edge_bucket: int

    def __post_init__(self) -> None:
        frame_ids = tuple(
            _integer(value, "frame id", minimum=0) for value in self.frame_ids
        )
        n_node = tuple(
            _integer(value, "node count", minimum=1) for value in self.n_node
        )
        if not frame_ids or len(frame_ids) != len(n_node):
            raise ValueError("frame_ids and n_node must have equal nonzero length")
        edge_count = _integer(self.edge_count, "edge_count", minimum=0)
        edge_bucket = _integer(self.edge_bucket, "edge_bucket", minimum=0)
        if edge_bucket < edge_count:
            raise ValueError("edge_bucket cannot be smaller than edge_count")
        if edge_bucket and edge_bucket != edge_count and edge_bucket % 1024:
            raise ValueError("padded edge_bucket must be a multiple of 1024")
        object.__setattr__(self, "frame_ids", frame_ids)
        object.__setattr__(self, "n_node", n_node)
        object.__setattr__(self, "edge_count", edge_count)
        object.__setattr__(self, "edge_bucket", edge_bucket)

    @property
    def atom_count(self) -> int:
        """Number of real atoms represented by the selected frames."""
        return sum(self.n_node)


class FrameBatch(Protocol):
    """Aligned frame fields and concatenated destination/source CSR.

    ``fields``, ``frame_ids``, and ``n_node`` share a frame axis. Edge arrays
    use ``edge_bucket`` capacity, while ``edge_mask`` identifies the valid
    ``edge_count`` entries; ``row_ptr`` describes only valid edges.
    """

    fields: Mapping[str, Any]
    frame_ids: Any
    n_node: Any
    row_ptr: Any
    edge_src: Any
    col_idx: Any
    shift: Any
    edge_mask: Any
    edge_count: int
    edge_bucket: int
    destination_order: Any
    destination_row_ptr: Any
    source_order: Any
    source_row_ptr: Any
    total_nodes: int

    @property
    def atom_count(self) -> int:
        """Return the number of real nodes in the batch."""


@runtime_checkable
class FramePool(Protocol):
    """Storage adapter that assembles the shared ``FrameBatch`` contract."""

    def assemble(
        self, frame_ids: Sequence[int], *, edge_bucket: int | None = None
    ) -> FrameBatch:
        """Gather frames in the requested order and apply edge-only padding."""


def auto1024_batch_size(natoms: int, budget: int = 1024) -> int:
    """Return the Stage 2 whole-frame batch size for one fixed-size system."""
    natoms = _integer(natoms, "natoms", minimum=1)
    budget = _integer(budget, "budget", minimum=1)
    return max(1, ceil_div(budget, natoms))


def assemble_batch(pool: FramePool, spec: BatchSpec) -> FrameBatch:
    """Assemble a planned batch and check its public size metadata."""
    batch = pool.assemble(spec.frame_ids, edge_bucket=spec.edge_bucket)
    if batch.atom_count != spec.atom_count:
        raise ValueError("FramePool returned a different atom_count than BatchSpec")
    if batch.edge_count != spec.edge_count or batch.edge_bucket != spec.edge_bucket:
        raise ValueError("FramePool returned edge metadata that differs from BatchSpec")
    return batch


def plan_auto1024_batches(
    frame_ids: Sequence[int],
    n_node: Sequence[int],
    edge_counts: Sequence[int],
    *,
    atom_budget: int = 1024,
) -> tuple[BatchSpec, ...]:
    """Plan stable whole-frame batches using the Stage 2 ``auto:1024`` rule.

    Consecutive frames with equal node counts are chunked together. A short
    final chunk is retained, frame order is unchanged, and only the edge axis
    receives capacity padding. The ceiling rule matches the Stage 2 FrameStore
    contract; the native evaluator remains responsible for its own batching.
    """
    ids = tuple(_integer(value, "frame id", minimum=0) for value in frame_ids)
    nodes = tuple(_integer(value, "node count", minimum=1) for value in n_node)
    edges = tuple(_integer(value, "edge count", minimum=0) for value in edge_counts)
    budget = _integer(atom_budget, "atom_budget", minimum=1)
    if not ids or len(ids) != len(nodes) or len(ids) != len(edges):
        raise ValueError(
            "frame_ids, n_node, and edge_counts must have equal nonzero length"
        )

    specs: list[BatchSpec] = []
    start = 0
    while start < len(ids):
        atoms = nodes[start]
        frames_per_batch = auto1024_batch_size(atoms, budget)
        stop = start + 1
        limit = min(start + frames_per_batch, len(ids))
        while stop < limit and nodes[stop] == atoms:
            stop += 1
        edge_count = sum(edges[start:stop])
        edge_bucket = (
            0 if edge_count == 0 else ((edge_count + 1023) // 1024) * 1024
        )
        specs.append(
            BatchSpec(
                ids[start:stop],
                nodes[start:stop],
                edge_count,
                edge_bucket,
            )
        )
        start = stop
    return tuple(specs)
