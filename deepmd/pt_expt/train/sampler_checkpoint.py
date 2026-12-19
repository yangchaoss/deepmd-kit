# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint completed synchronous NPY sampler draws without model state."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from copy import copy
from typing import Any

import numpy as np


def _digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _fields(data: dict[str, Any]) -> list[str]:
    nframes = len(data["coord"])
    return sorted(
        key
        for key, value in data.items()
        if isinstance(value, np.ndarray)
        and value.ndim == 2
        and len(value) == nframes
        and "find_" not in key
    )


def _file_id(data: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(data.items()):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise ValueError("sampler checkpoints require numeric NPY data")
        digest.update(repr((key, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _permutation(reference: dict[str, Any], current: dict[str, Any]) -> np.ndarray:
    fields = _fields(reference)

    def frame_id(data: dict[str, Any], index: int) -> bytes:
        digest = hashlib.sha256()
        for field in fields:
            digest.update(np.ascontiguousarray(data[field][index]).tobytes())
        return digest.digest()

    indices = defaultdict(deque)
    for index in range(len(reference["coord"])):
        indices[frame_id(reference, index)].append(index)
    if len(reference["coord"]) != len(current["coord"]):
        raise ValueError("reader frame count changed")
    try:
        return np.asarray(
            [
                indices[frame_id(current, i)].popleft()
                for i in range(len(current["coord"]))
            ],
            dtype=np.int64,
        )
    except IndexError as exc:
        raise ValueError("reader data differs from the sampler checkpoint") from exc


def _encode_random_state(generator: Any) -> list[Any]:
    name, keys, position, has_gauss, cached_gaussian = generator.get_state()
    if name != "MT19937":
        raise ValueError("sampler checkpoint requires MT19937")
    return [keys.tolist(), int(position), int(has_gauss), float(cached_gaussian)]


def _decode_random_state(state: list[Any]) -> tuple[str, np.ndarray, int, int, float]:
    keys, position, has_gauss, cached_gaussian = state
    if (
        len(keys) != 624
        or any(type(value) is not int or not 0 <= value < 2**32 for value in keys)
        or not any(keys)
        or type(position) is not int
        or not 0 <= position <= 624
        or type(has_gauss) is not int
        or has_gauss not in (0, 1)
        or not isinstance(cached_gaussian, (int, float))
        or not math.isfinite(cached_gaussian)
    ):
        raise ValueError("invalid sampler random state")
    decoded = (
        "MT19937",
        np.asarray(keys, dtype=np.uint32),
        position,
        has_gauss,
        cached_gaussian,
    )
    np.random.RandomState(0).set_state(decoded)
    return decoded


class SamplerCheckpoint:
    """Record one trainer's synchronous reader cursors and RNG state."""

    @classmethod
    def for_trainer(
        cls, trainer: Any, config: dict[str, Any], state: dict[str, Any] | None
    ) -> SamplerCheckpoint:
        from deepmd.utils import random as dp_random

        if (
            trainer.multi_task
            or trainer.is_distributed
            or trainer.change_bias_after_training
            or (config.get("training_data") or {}).get("min_pair_dist", 0) > 0
            or (trainer.restart_training and state is None)
        ):
            raise ValueError(
                "checkpoint_sampler requires synchronous single-task data and "
                "sampler state on restart"
            )
        policy = [
            config.get("seed"),
            trainer.disp_freq,
            trainer.display_in_training,
            int(trainer.valid_numb_batch),
        ]
        validators = (
            getattr(trainer, "full_validator", None),
            getattr(trainer, "ema_full_validator", None),
        )
        schedule = [
            [validator.start_step, validator.validation_freq]
            for validator in validators
            if validator is not None and validator.enabled
        ]
        return cls(
            trainer.training_data,
            trainer.validation_data,
            dp_random._RANDOM_GENERATOR,
            policy,
            state,
            int(trainer.start_step),
            schedule=schedule,
        )

    def __init__(
        self,
        train: Any,
        valid: Any,
        generator: Any,
        policy: list[Any],
        state: dict[str, Any] | None = None,
        step: int = 0,
        *,
        schedule: list[list[int]] | None = None,
    ) -> None:
        self.generator = generator
        self.publisher = None
        self.readers = []
        self.layout = []
        self.validation = []
        self.schedule = schedule or []
        active_orders = []
        if step and state is None:
            raise ValueError("missing saved sampler state")

        random_before = generator.get_state()
        try:
            for pool in (train, valid):
                if pool is None:
                    self.layout.append(None)
                    continue
                if (
                    pool.mixed_systems
                    or not hasattr(pool, "data_systems")
                    or type(pool).__name__ != "DeepmdDataSystem"
                ):
                    raise ValueError("unsupported sampler layout")
                systems = []
                for reader, batch_size in zip(
                    pool.data_systems, pool.batch_size, strict=True
                ):
                    if (
                        type(reader).__name__ != "DeepmdData"
                        or reader.modifier is not None
                        or getattr(reader, "mixed_type", False)
                        or not reader.dirs
                        or int(batch_size) < 1
                        or hasattr(reader, "_checkpoint_order")
                    ):
                        raise ValueError(
                            "expected an idle synchronous fixed-type NPY reader"
                        )
                    sizes = []
                    contents = []
                    current_order = None
                    for index, path in enumerate(reader.dirs):
                        raw = reader._load_set(path)
                        count = len(raw["coord"])
                        if not count or not np.all(np.asarray(raw["numb_copy"]) == 1):
                            raise ValueError(
                                "sampler checkpoints require nonempty sets and unit copies"
                            )
                        sizes.append(count)
                        contents.append(_file_id(raw))
                        if (
                            state is None
                            and hasattr(reader, "batch_set")
                            and index == (reader.set_count - 1) % len(reader.dirs)
                        ):
                            current_order = _permutation(raw, reader.batch_set)
                    self.readers.append((reader, int(batch_size), sizes))
                    if pool is valid:
                        self.validation.append((reader, sum(sizes)))
                    systems.append([int(batch_size), bool(reader.pbc), sizes, contents])
                    active_orders.append(current_order)
                self.layout.append(
                    [np.asarray(pool.sys_probs, dtype=float).tolist(), systems]
                )

            if len({id(reader) for reader, _, _ in self.readers}) != len(self.readers):
                raise ValueError("sampler checkpoint cannot share mutable readers")
            self.signature = _digest([policy, self.layout])
            if state is not None:
                self._restore(state, step)
            else:
                for (reader, _, _), order in zip(
                    self.readers, active_orders, strict=True
                ):
                    reader._checkpoint_order = order
                for reader, _ in self.validation:
                    order = None
                    if reader.shuffle_test and hasattr(reader, "test_set"):
                        raw = copy(reader)
                        raw._load_test_set(False)
                        order = _permutation(raw.test_set, reader.test_set)
                    reader._checkpoint_test_order = order
                generator.set_state(random_before)
        except Exception:
            generator.set_state(random_before)
            raise

    def _validate_readers(self, rows: list[list[Any]]) -> None:
        if type(rows) is not list or len(rows) != len(self.readers):
            raise ValueError("invalid sampler reader count")
        for (_, batch_size, sizes), row in zip(self.readers, rows, strict=True):
            if (
                type(row) is not list
                or len(row) != 3
                or type(row[0]) is not int
                or row[0] < 0
                or type(row[1]) is not int
                or row[1] < 0
                or type(row[2]) is not list
                or any(type(index) is not int for index in row[2])
            ):
                raise ValueError("invalid sampler reader cursor")
            count, position, order = row
            if not count:
                if position or order:
                    raise ValueError("unopened sampler reader has data")
                continue
            frame_count = sizes[(count - 1) % len(sizes)]
            if (
                position > max(batch_size, frame_count)
                or len(order) != frame_count
                or sorted(order) != list(range(frame_count))
            ):
                raise ValueError("invalid sampler reader permutation")

    def _validation_orders(self) -> list[list[Any]]:
        rows = []
        for reader, _ in self.validation:
            order = None
            if hasattr(reader, "test_set"):
                order = (
                    reader._checkpoint_test_order.tolist()
                    if reader.shuffle_test
                    else []
                )
            rows.append([bool(reader.shuffle_test), order])
        return rows

    def _stage_validation(
        self, rows: list[list[Any]]
    ) -> list[tuple[Any, dict[str, Any] | None, np.ndarray | None]]:
        if type(rows) is not list or len(rows) != len(self.validation):
            raise ValueError("invalid validation reader count")
        staged = []
        for (reader, count), row in zip(self.validation, rows, strict=True):
            if (
                type(row) is not list
                or len(row) != 2
                or row[0] is not bool(reader.shuffle_test)
            ):
                raise ValueError("incompatible validation shuffle policy")
            ids = row[1]
            data = order = None
            if ids is not None:
                expected = list(range(count)) if reader.shuffle_test else []
                if (
                    type(ids) is not list
                    or any(type(index) is not int for index in ids)
                    or sorted(ids) != expected
                ):
                    raise ValueError("invalid validation permutation")
                temporary = copy(reader)
                temporary._load_test_set(False)
                data = temporary.test_set
                if ids:
                    order = np.asarray(ids, dtype=np.int64)
                    for field in _fields(data):
                        data[field] = data[field][order]
            staged.append((reader, data, order))
        return staged

    def encode(
        self, step: int, random_state: list[Any], readers: list[list[Any]]
    ) -> dict[str, Any]:
        if type(step) is not int or step < 0:
            raise ValueError("invalid sampler step")
        self._validate_readers(readers)
        _decode_random_state(random_state)
        body = {
            "version": 2,
            "validation": self._validation_orders(),
            "schedule": [row.copy() for row in self.schedule],
            "step": step,
            "dataset": self.signature,
            "random": random_state,
            "readers": readers,
        }
        return {**body, "digest": _digest(body)}

    def snapshot(self, step: int) -> dict[str, Any]:
        if self.publisher is not None:
            return self.publisher(step)
        rows = []
        for reader, _, _ in self.readers:
            order = reader._checkpoint_order
            rows.append(
                [
                    int(reader.set_count),
                    int(reader.iterator),
                    [] if order is None else order.tolist(),
                ]
            )
        return self.encode(step, _encode_random_state(self.generator), rows)

    def _restore(self, state: dict[str, Any], step: int) -> None:
        if not isinstance(state, dict):
            raise TypeError("invalid sampler checkpoint")
        body = dict(state)
        digest = body.pop("digest", None)
        version = body.get("version")
        keys = {"version", "step", "dataset", "random", "readers"}
        if version == 2:
            keys.update(("validation", "schedule"))
        if (
            type(version) is not int
            or version not in (1, 2)
            or body.keys() != keys
            or type(body.get("step")) is not int
            or body["step"] < 0
            or body["step"] != step
            or body.get("dataset") != self.signature
            or _digest(body) != digest
        ):
            raise ValueError("incompatible or corrupt sampler checkpoint")

        self._validate_readers(body["readers"])
        random_state = _decode_random_state(body["random"])
        if version == 1:
            if any(
                step >= (start or frequency) for start, frequency in self.schedule
            ) and any(reader.shuffle_test for reader, _ in self.validation):
                raise ValueError(
                    "v1 sampler lacks shuffled validation order; restart before "
                    "full validation or disable checkpoint_sampler"
                )
            validation_orders = [
                [bool(reader.shuffle_test), None] for reader, _ in self.validation
            ]
        else:
            if body["schedule"] != self.schedule:
                raise ValueError("incompatible full validation schedule")
            validation_orders = body["validation"]
        staged_validation = self._stage_validation(validation_orders)

        staged_readers = []
        for (reader, _, sizes), (count, position, ids) in zip(
            self.readers, body["readers"], strict=True
        ):
            data = order = None
            if count:
                data = reader._load_set(reader.dirs[(count - 1) % len(sizes)])
                order = np.asarray(ids, dtype=np.int64)
                for field in _fields(data):
                    data[field] = data[field][order]
            staged_readers.append((reader, count, position, data, order))

        # Validate every dataset and permutation before mutating readers or RNG.
        self.generator.set_state(random_state)
        for reader, count, position, data, order in staged_readers:
            reader.set_count = count
            reader.iterator = position
            reader._checkpoint_order = order
            if data is not None:
                reader.batch_set = data
            elif hasattr(reader, "batch_set"):
                del reader.batch_set
        for reader, data, order in staged_validation:
            reader._checkpoint_test_order = order
            if data is not None:
                reader.test_set = data
            elif hasattr(reader, "test_set"):
                del reader.test_set
