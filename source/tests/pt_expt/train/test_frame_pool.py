# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the backend-neutral FramePool and BatchSpec contract."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from deepmd.pt_expt.train.frame_pool import (
    BatchSpec,
    FramePool,
    assemble_batch,
    auto1024_batch_size,
    plan_auto1024_batches,
)


@dataclass
class _Batch:
    edge_count: int
    edge_bucket: int
    atom_count: int


class _Pool:
    def __init__(self, batch: _Batch):
        self.batch = batch
        self.request = None

    def assemble(self, frame_ids, *, edge_bucket=None):
        self.request = (tuple(frame_ids), edge_bucket)
        return self.batch


def test_auto1024_plans_whole_frames_and_keeps_short_tail():
    specs = plan_auto1024_batches(
        range(12), [108] * 12, [130] * 12
    )
    assert [spec.frame_ids for spec in specs] == [
        tuple(range(10)),
        (10, 11),
    ]
    assert [spec.atom_count for spec in specs] == [1080, 216]
    assert [spec.edge_count for spec in specs] == [1300, 260]
    assert [spec.edge_bucket for spec in specs] == [2048, 1024]


@pytest.mark.parametrize("natoms, expected", [(108, 10), (72, 15), (2048, 1)])
def test_auto1024_batch_size_uses_whole_frames(natoms, expected):
    assert auto1024_batch_size(natoms) == expected


def test_auto1024_supports_the_72_atom_frame_size():
    specs = plan_auto1024_batches(range(16), [72] * 16, [0] * 16)
    assert [len(spec.frame_ids) for spec in specs] == [15, 1]
    assert [spec.atom_count for spec in specs] == [1080, 72]
    assert [spec.edge_bucket for spec in specs] == [0, 0]


def test_auto1024_splits_at_node_count_changes_without_reordering():
    specs = plan_auto1024_batches(
        (5, 3, 8), (108, 108, 72), (1, 2, 3)
    )
    assert [spec.frame_ids for spec in specs] == [(5, 3), (8,)]
    assert [spec.n_node for spec in specs] == [(108, 108), (72,)]


def test_assemble_batch_matches_frame_store_contract():
    spec = BatchSpec((4, 7), (108, 108), 1200, 2048)
    batch = _Batch(edge_count=1200, edge_bucket=2048, atom_count=216)
    pool = _Pool(batch)
    assert isinstance(pool, FramePool)
    assert assemble_batch(pool, spec) is batch
    assert pool.request == ((4, 7), 2048)


@pytest.mark.parametrize(
    "values",
    [
        ((), (), 0, 0),
        ((1,), (), 0, 0),
        ((True,), (1,), 0, 0),
        ((1,), (0,), 0, 0),
        ((1,), (1,), 3, 2),
        ((1,), (1,), 3, 5),
    ],
)
def test_batch_spec_rejects_invalid_metadata(values):
    with pytest.raises(ValueError):
        BatchSpec(*values)


def test_assemble_batch_rejects_pool_metadata_mismatch():
    spec = BatchSpec((1,), (108,), 1200, 2048)
    pool = _Pool(_Batch(edge_count=1199, edge_bucket=2048, atom_count=108))
    with pytest.raises(ValueError, match="edge metadata"):
        assemble_batch(pool, spec)
