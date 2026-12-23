# SPDX-License-Identifier: LGPL-3.0-or-later
"""A device plugin can register its dispatch key and zero-env Triton levels.

``register_dispatch_key`` extends the dispatch table so ``operator_available``
and the fused selectors resolve a custom backend through its registered key
instead of falling back to CPU.  ``register_default_triton_levels`` supplies
hardware defaults that apply only while the corresponding environment variable
is unset; an explicit environment value always wins.
"""

from __future__ import (
    annotations,
)

import types

import pytest
import torch

from deepmd.pt_expt.kernels import (
    utils as kernel_utils,
)

_DEVICE = "accel"
_KEY = "PrivateUse1"


@pytest.fixture
def fresh_tables(monkeypatch) -> None:
    """Isolate the process-global registration tables per test."""
    monkeypatch.setattr(
        kernel_utils, "_DISPATCH_KEYS", dict(kernel_utils._DISPATCH_KEYS)
    )
    monkeypatch.setattr(
        kernel_utils,
        "_DEFAULT_TRITON_LEVELS",
        {k: dict(v) for k, v in kernel_utils._DEFAULT_TRITON_LEVELS.items()},
    )


def _capture_key(monkeypatch) -> list[tuple[str, str]]:
    """Record the dispatcher key each availability probe asks for."""
    seen: list[tuple[str, str]] = []

    def fake_has_kernel(op: str, key: str) -> bool:
        seen.append((op, key))
        return True

    monkeypatch.setattr(
        torch._C, "_dispatch_has_kernel_for_dispatch_key", fake_has_kernel
    )
    # ``operator_available`` only needs the attribute to be an overload packet.
    monkeypatch.setattr(
        torch.ops,
        "deepmd",
        types.SimpleNamespace(demo=torch.ops.aten.add),
        raising=False,
    )
    return seen


def test_register_dispatch_key_routes_probes_to_registered_key(
    monkeypatch, fresh_tables
) -> None:
    seen = _capture_key(monkeypatch)
    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: _DEVICE)
    monkeypatch.setattr(kernel_utils, "cuda_infer_level", lambda: 0)

    assert kernel_utils.operator_available("demo") is False
    assert seen == []

    kernel_utils.register_dispatch_key(_DEVICE, _KEY)

    assert kernel_utils.operator_available("demo") is True
    assert seen == [("deepmd::demo", _KEY)]
    assert seen[-1] != ("deepmd::demo", "CPU")
    assert kernel_utils.fused_operators_enabled() is True
    assert kernel_utils.fused_energy_force_enabled() is True


def test_register_default_triton_levels_used_when_env_unset(
    monkeypatch, fresh_tables
) -> None:
    monkeypatch.delenv("DP_TRITON_INFER", raising=False)
    monkeypatch.delenv("DP_TRITON_TRAIN", raising=False)
    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: _DEVICE)

    assert kernel_utils.triton_infer_level() == 0
    assert kernel_utils.triton_train_level() == 0

    kernel_utils.register_default_triton_levels(_DEVICE, infer=2, train=1)

    assert kernel_utils.triton_infer_level() == 2
    assert kernel_utils.triton_train_level() == 1


def test_register_default_triton_levels_are_overridden_by_env(
    monkeypatch, fresh_tables
) -> None:
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "0")
    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: _DEVICE)

    kernel_utils.register_default_triton_levels(_DEVICE, infer=3, train=1)

    assert kernel_utils.triton_infer_level() == 1
    assert kernel_utils.triton_train_level() == 0


@pytest.mark.parametrize("level", [2, 3])
def test_triton_train_accepts_higher_levels(monkeypatch, level) -> None:
    monkeypatch.setenv("DP_TRITON_TRAIN", str(level))

    assert kernel_utils.triton_train_level() == level


def test_explicit_empty_env_still_raises(monkeypatch, fresh_tables) -> None:
    monkeypatch.setenv("DP_TRITON_INFER", "")
    monkeypatch.setenv("DP_TRITON_TRAIN", "")
    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: _DEVICE)

    kernel_utils.register_default_triton_levels(_DEVICE, infer=2, train=1)

    with pytest.raises(ValueError):
        kernel_utils.triton_infer_level()
    with pytest.raises(ValueError):
        kernel_utils.triton_train_level()


@pytest.mark.parametrize(
    ("kwargs", "level"),
    [({"infer": 9}, "infer"), ({"infer": -1}, "infer"), ({"train": 4}, "train")],
)
def test_register_default_triton_levels_rejects_invalid(
    fresh_tables, kwargs, level
) -> None:
    with pytest.raises(ValueError, match=level):
        kernel_utils.register_default_triton_levels(_DEVICE, **kwargs)
    assert _DEVICE not in kernel_utils._DEFAULT_TRITON_LEVELS
