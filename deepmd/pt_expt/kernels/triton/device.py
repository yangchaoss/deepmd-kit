# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Triton backend gate shared by the SeZM/DPA1 kernel dispatch sites."""

from __future__ import annotations

import torch

from deepmd.pt_expt.kernels.utils import (
    triton_backend_supports,
)

_TRITON_ORDER_CAPS: dict[str, dict[str, int]] = {}


def register_triton_order_cap(device_type: str, caps: dict[str, int]) -> None:
    """Register per-operation maximum derivative orders for a device."""
    _TRITON_ORDER_CAPS[device_type] = dict(caps)


def triton_handles(device: torch.device, op: str | None = None, order: int = 0) -> bool:
    """Return whether Triton can compile a kernel launched on ``device``.

    Derivative orders are fwd=0, bwd1=1, and bwd2=2.

    Triton picks its backend from the operand's device *type* at launch time,
    so a build that ships a backend for a device compiles and launches there
    even when the tensor does not report itself as CUDA.  A device type without
    a registered backend -- CPU on every build, or an accelerator whose Triton
    port is not installed -- returns ``False`` so the caller keeps the eager
    reference path instead of raising.

    Parameters
    ----------
    device
        The device of the operands.

    Returns
    -------
    bool
        Whether Triton has a backend for ``device.type``.
    """
    caps = _TRITON_ORDER_CAPS.get(device.type)
    return triton_backend_supports(device.type) and (
        op is None or caps is None or order <= caps.get(op, 2)
    )
