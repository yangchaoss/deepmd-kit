# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampler continuation preserves training and full-validation order."""

import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np

from deepmd.pt_expt.train.sampler_checkpoint import (
    SamplerCheckpoint,
    _digest,
    _encode_random_state,
)
from deepmd.utils import random as dp_random
from deepmd.utils.data import DeepmdData
from deepmd.utils.data_system import DeepmdDataSystem


def make_pool(sizes, batch_size, *, offset=0):
    reader = DeepmdData.__new__(DeepmdData)
    reader.dirs = list(range(len(sizes)))
    reader.modifier = None
    reader.pbc = False
    reader.shuffle_test = True
    reader.data_dict = {}
    reader.set_count = reader.iterator = 0

    def load(index):
        count = sizes[index]
        return {
            "coord": np.arange(count * 3, dtype=float).reshape(count, 3)
            + offset
            + 100 * index,
            "numb_copy": np.ones((count, 1), dtype=np.int64),
            "find_coord": np.float32(1),
        }

    reader._load_set = load
    pool = DeepmdDataSystem.__new__(DeepmdDataSystem)
    pool.data_systems = [reader]
    pool.sys_probs = np.array([1.0])
    pool.batch_size = [batch_size]
    pool.mixed_systems = False
    return pool


def as_v1(state):
    body = {
        key: value
        for key, value in state.items()
        if key not in {"digest", "validation", "schedule"}
    }
    body["version"] = 1
    return {**body, "digest": _digest(body)}


class SamplerCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.rng = dp_random._RANDOM_GENERATOR
        previous = self.rng.get_state()
        self.addCleanup(self.rng.set_state, previous)
        self.rng.seed(42)

    def make_readers(self, *, shuffle=True, state=None, schedule=None, preload=False):
        train = make_pool([7], 1)
        valid = make_pool([5, 6], 1, offset=1000)
        validation_reader = valid.data_systems[0]
        validation_reader.shuffle_test = shuffle
        if preload:
            validation_reader.get_test()
        sampler = SamplerCheckpoint(
            train,
            valid,
            self.rng,
            [42],
            state,
            state["step"] if state is not None else 0,
            schedule=[[0, 8]] if schedule is None else schedule,
        )
        return train.data_systems[0], validation_reader, sampler

    def segment(self, train, valid, first, last):
        result = []
        for step in range(first, last + 1):
            batch = train.get_batch(1)["coord"].tolist()
            full = valid.get_test()["coord"].tolist() if step % 8 == 0 else None
            result.append((batch, full, _encode_random_state(self.rng)))
        return result

    def test_round_trip_across_cyclic_training_shuffles(self):
        for sizes, batch_size in (([5], 1), ([7], 3), ([4, 8], 3), ([3, 2], 6)):
            with self.subTest(sizes=sizes, batch_size=batch_size):
                pool = make_pool(sizes, batch_size)
                reader = pool.data_systems[0]
                reader.get_batch(batch_size)
                sampler = SamplerCheckpoint(pool, None, self.rng, [42])
                for _ in range(7):
                    reader.get_batch(batch_size)
                state = sampler.snapshot(7)
                expected = [
                    reader.get_batch(batch_size)["coord"].tolist() for _ in range(15)
                ]
                end = sampler.snapshot(22)
                self.rng.seed(13)
                resumed = make_pool(sizes, batch_size)
                restored = SamplerCheckpoint(resumed, None, self.rng, [42], state, 7)
                resumed_reader = resumed.data_systems[0]
                actual = [
                    resumed_reader.get_batch(batch_size)["coord"].tolist()
                    for _ in range(15)
                ]
                self.assertEqual(actual, expected)
                self.assertEqual(restored.snapshot(22), end)

    def test_resume_after_full_validation_preserves_rng(self):
        for shuffle in (True, False):
            for preload in (True, False):
                with self.subTest(shuffle=shuffle, preload=preload):
                    train, valid, sampler = self.make_readers(
                        shuffle=shuffle, preload=preload
                    )
                    self.segment(train, valid, 1, 20)
                    before = _encode_random_state(self.rng)
                    state = json.loads(json.dumps(sampler.snapshot(20)))
                    self.assertEqual(_encode_random_state(self.rng), before)
                    self.assertEqual(state["version"], 2)
                    self.assertEqual(
                        len(state["validation"][0][1]), 11 if shuffle else 0
                    )
                    expected = self.segment(train, valid, 21, 40)
                    end = sampler.snapshot(40)
                    self.rng.seed(13)
                    resumed_train, resumed_valid, restored = self.make_readers(
                        shuffle=shuffle, state=state
                    )
                    self.assertEqual(_encode_random_state(self.rng), before)
                    self.assertEqual(restored.snapshot(20), state)
                    self.assertEqual(
                        self.segment(resumed_train, resumed_valid, 21, 40), expected
                    )
                    self.assertEqual(restored.snapshot(40), end)

    def test_lazy_validation_order_is_drawn_once_after_resume(self):
        train, valid, sampler = self.make_readers()
        self.segment(train, valid, 1, 4)
        state = sampler.snapshot(4)
        self.assertEqual(state["validation"], [[True, None]])
        expected = self.segment(train, valid, 5, 16)
        self.rng.seed(13)
        resumed_train, resumed_valid, _ = self.make_readers(state=state, preload=True)
        self.assertFalse(hasattr(resumed_valid, "test_set"))
        self.assertEqual(self.segment(resumed_train, resumed_valid, 5, 16), expected)

    def test_legacy_checkpoint_fails_closed_after_shuffled_validation(self):
        train, valid, sampler = self.make_readers()
        self.segment(train, valid, 1, 20)
        old_state = as_v1(sampler.snapshot(20))
        with self.assertRaisesRegex(ValueError, "v1 sampler lacks shuffled validation"):
            self.make_readers(state=old_state)

    def test_corrupt_state_does_not_mutate_reader_or_rng(self):
        train, valid, sampler = self.make_readers()
        self.segment(train, valid, 1, 20)
        good = sampler.snapshot(20)
        old_test_set = valid.test_set
        before_rng = _encode_random_state(self.rng)
        bad = copy.deepcopy(good)
        bad["validation"] = [[True, [0] * 11]]
        bad.pop("digest")
        bad["digest"] = _digest(bad)
        with self.assertRaises(ValueError):
            sampler._restore(bad, 20)
        self.assertIs(valid.test_set, old_test_set)
        self.assertEqual(_encode_random_state(self.rng), before_rng)
        self.assertEqual(sampler.snapshot(20), good)

    def test_dataset_and_sampling_policy_must_match(self):
        pool = make_pool([5], 1)
        sampler = SamplerCheckpoint(pool, None, self.rng, [42])
        pool.data_systems[0].get_batch(1)
        state = sampler.snapshot(1)
        for fresh, policy in (
            (make_pool([5], 2), [42]),
            (make_pool([5], 1, offset=1), [42]),
            (make_pool([5], 1), [7]),
        ):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                SamplerCheckpoint(fresh, None, self.rng, policy, state, 1)

    def test_trainer_rejects_unsupported_modes(self):
        trainer = SimpleNamespace(
            multi_task=False,
            is_distributed=False,
            change_bias_after_training=False,
            restart_training=True,
        )
        with self.assertRaisesRegex(ValueError, "sampler state on restart"):
            SamplerCheckpoint.for_trainer(trainer, {}, None)
        trainer.multi_task = True
        with self.assertRaises(ValueError):
            SamplerCheckpoint.for_trainer(trainer, {}, {})


if __name__ == "__main__":
    unittest.main()
