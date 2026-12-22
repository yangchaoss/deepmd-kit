# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Triton dispatch gate follows the installed backend registry.

The SeZM/DPA1 kernels ask :func:`triton_handles` whether Triton can compile for
an operand's device type instead of asking ``tensor.is_cuda``.  A device type
without a registered backend must answer ``False`` -- never raise -- so CPU and
accelerators without a Triton port stay on the eager reference path.
"""

from __future__ import (
    annotations,
)

import sys
import types

import torch

import deepmd.pt_expt.kernels.triton.device as triton_device
from deepmd.pt_expt.kernels.triton.device import (
    register_triton_order_cap,
    triton_handles,
)
from deepmd.pt_expt.kernels.utils import (
    triton_backend_supports,
)


def _install_registry(monkeypatch, keys: tuple[str, ...]) -> None:
    package = types.ModuleType("triton")
    backends = types.ModuleType("triton.backends")
    backends.backends = {key: object() for key in keys}
    package.backends = backends
    monkeypatch.setitem(sys.modules, "triton", package)
    monkeypatch.setitem(sys.modules, "triton.backends", backends)


def test_backend_lookup_reads_registry(monkeypatch) -> None:
    _install_registry(monkeypatch, ("musa",))
    assert triton_backend_supports("musa") is True
    assert triton_backend_supports("cuda") is False
    assert triton_backend_supports("cpu") is False


def test_gate_is_device_independent(monkeypatch) -> None:
    _install_registry(monkeypatch, ("cuda", "musa"))

    class _Device:
        def __init__(self, device_type: str) -> None:
            self.type = device_type

    # A device the local torch cannot construct is still classified by its type.
    assert triton_handles(_Device("musa")) is True
    assert triton_handles(_Device("cpu")) is False
    assert triton_handles(torch.device("cuda:0")) is True


def test_absent_registry_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "triton.backends", None)
    assert triton_backend_supports("cuda") is False
    assert triton_handles(torch.device("cpu")) is False


def test_operation_order_caps(monkeypatch) -> None:
    monkeypatch.setattr(triton_device, "_TRITON_ORDER_CAPS", {})
    _install_registry(monkeypatch, ("cpu",))
    device = torch.device("cpu")
    register_triton_order_cap("cpu", {"kernel": 0})
    assert triton_handles(device) is triton_backend_supports("cpu")
    assert not triton_handles(device, "kernel", 1)
    register_triton_order_cap("cpu", {"kernel": 1})
    assert triton_handles(device, "kernel", 0)
    assert triton_handles(device, "kernel", 1)
    assert not triton_handles(device, "kernel", 2)
    assert triton_handles(device, "unknown", 2)
    monkeypatch.setattr(triton_device, "_TRITON_ORDER_CAPS", {})
    assert triton_handles(device, "kernel", 99)
