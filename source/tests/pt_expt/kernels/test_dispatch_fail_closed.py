# SPDX-License-Identifier: LGPL-3.0-or-later
"""The operator dispatch selectors resolve the backend device fail-closed.

``operator_available``, ``fused_operators_enabled`` and
``fused_energy_force_enabled`` read the backend device type and map it to a
dispatcher key.  CUDA and CPU keep their previous key choice, and any other
backend device -- one without a registered kernel -- answers ``False`` instead
of falling back to the CPU key.
"""

from __future__ import (
    annotations,
)

import types

import torch

from deepmd.pt_expt.kernels import (
    utils as kernel_utils,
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


def test_dispatch_key_default_cpu_cuda_unchanged(monkeypatch) -> None:
    seen = _capture_key(monkeypatch)

    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: "cpu")
    monkeypatch.setattr(kernel_utils, "cuda_infer_level", lambda: 0)
    assert kernel_utils.operator_available("demo") is True
    assert seen[-1] == ("deepmd::demo", "CPU")
    assert kernel_utils.fused_operators_enabled() is True
    assert kernel_utils.fused_energy_force_enabled() is True

    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: "cuda")
    assert kernel_utils.operator_available("demo") is True
    assert seen[-1] == ("deepmd::demo", "CUDA")
    assert kernel_utils.fused_operators_enabled() is False  # level 0
    assert kernel_utils.fused_energy_force_enabled() is False
    monkeypatch.setattr(kernel_utils, "cuda_infer_level", lambda: 1)
    assert kernel_utils.fused_operators_enabled() is True
    assert kernel_utils.fused_energy_force_enabled() is False
    monkeypatch.setattr(kernel_utils, "cuda_infer_level", lambda: 2)
    assert kernel_utils.fused_energy_force_enabled() is True


def test_dispatch_key_unknown_device_fails_closed(monkeypatch) -> None:
    seen = _capture_key(monkeypatch)
    monkeypatch.setattr(kernel_utils, "backend_device_type", lambda: "musa")
    monkeypatch.setattr(kernel_utils, "cuda_infer_level", lambda: 2)

    assert kernel_utils.operator_available("demo") is False
    # The unknown device never resolves to a dispatcher key at all.
    assert seen == []
    assert kernel_utils.fused_operators_enabled() is False
    assert kernel_utils.fused_energy_force_enabled() is False
