# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical safeguards around the gradient of a training step.

Two hazards are handled here, both of which have to be addressed without
slowing the step down.

A gradient that is large but still representable can overflow the sum of
squares of a naive L2 reduction, so a finite gradient would be reported as
infinite and clipped as if training had diverged. Scaling the gradients by
their largest magnitude before the reduction removes that failure mode.

A gradient that is genuinely non-finite must stop the run before it reaches
a checkpoint, but reading that condition back on every step would serialize
the host against the device. The condition is therefore accumulated on
device and read only at a checkpoint boundary.
"""

from __future__ import (
    annotations,
)

import os
from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

__all__ = [
    "NonFiniteGradGuard",
    "clip_grad_norm_",
    "raise_nonfinite_gradient_norm",
]


_CLIP_PRECISION_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _clip_accumulation_dtype(device_type: str | None = None) -> torch.dtype:
    """Resolve the diagnostic accumulation dtype; default to FP32 on MUSA and FP64 elsewhere."""
    default_prec = "float32" if device_type == "musa" else "float64"
    precision = os.environ.get("DP_GRADIENT_CLIP_PRECISION", default_prec).lower()
    try:
        return _CLIP_PRECISION_DTYPES[precision]
    except KeyError as err:
        supported = ", ".join(_CLIP_PRECISION_DTYPES)
        raise ValueError(
            "DP_GRADIENT_CLIP_PRECISION must be one of "
            f"{supported}, got {precision!r}"
        ) from err


def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    stable: bool = True,
) -> torch.Tensor:
    """
    Clip gradients in place so their global L2 norm does not exceed ``max_norm``.

    The norm is computed and applied on device and returned without a host
    synchronization. Non-finite gradients are not reported here; see
    :class:`NonFiniteGradGuard`.

    Parameters
    ----------
    parameters : Iterable[torch.nn.Parameter]
        Parameters whose gradients are clipped in place.
    max_norm : float
        Maximum allowed global L2 norm of the gradients.
    stable : bool, optional
        Norm reduction strategy. ``True`` scales the gradients by their largest
        magnitude before the accumulation-dtype reduction, keeping the norm
        finite for an arbitrarily large but finite gradient of any dtype. The
        diagnostic ``DP_GRADIENT_CLIP_PRECISION`` setting selects float32 or
        float64 and defaults to the original float64 behavior. ``False`` uses the
        native reduction, which propagates ``DTensor`` sharding under FSDP2 but is
        not overflow-safe.

    Returns
    -------
    torch.Tensor
        The global gradient norm before clipping, or a CPU zero when no gradient
        is present.
    """
    params = [p for p in parameters if p.grad is not None and p.grad.numel() > 0]
    if not params:
        return torch.zeros((), dtype=_clip_accumulation_dtype(), device="cpu")
    grads = [p.grad for p in params]
    accumulation_dtype = _clip_accumulation_dtype(grads[0].device.type)

    # === Step 1. Global L2 norm ===
    if stable:
        # Normalize by the largest magnitude before the float64 reduction; the
        # factor cancels in the product and keeps the sum of squares finite for
        # any dtype. The ``foreach`` ops fuse the per-parameter passes.
        scale = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
        # ``where`` keeps the reciprocal finite when every gradient is zero.
        # ``masked_fill`` expresses the same rule without a ternary select, so
        # the one-element replacement runs on any device backend, including
        # those whose ternary kernel does not accept the reduced dtype.
        scale = scale.masked_fill(scale <= 0, 1)
        scaled = torch._foreach_norm(torch._foreach_div(grads, scale), 2.0)
        total_norm = scale.to(accumulation_dtype) * torch.linalg.vector_norm(
            torch.stack([value.to(accumulation_dtype) for value in scaled])
        )
    else:
        total_norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=False)

    # === Step 2. Rescale gradients by the clamped coefficient ===
    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm)
    return total_norm


class NonFiniteGradGuard:
    """
    Detect non-finite gradient norms without a per-step host synchronization.

    :meth:`update` accumulates the non-finite condition on device; the result is
    read back only by :meth:`raise_if_nonfinite`. Calling the check before each
    checkpoint keeps a diverged interval from being written while leaving the
    training step free of host reads.
    """

    def __init__(self) -> None:
        self._nonfinite: torch.Tensor | None = None

    def update(self, total_norm: torch.Tensor) -> None:
        """
        Accumulate whether ``total_norm`` is non-finite.

        Parameters
        ----------
        total_norm : torch.Tensor
            The gradient norm returned by :func:`clip_grad_norm_`.
        """
        nonfinite = (total_norm * 0.0).ne(0.0)
        if self._nonfinite is None:
            self._nonfinite = nonfinite
        elif self._nonfinite.device == nonfinite.device:
            self._nonfinite.logical_or_(nonfinite)
        else:
            self._nonfinite.logical_or_(nonfinite.to(self._nonfinite.device))

    def raise_if_nonfinite(
        self,
        named_parameters: Callable[[], Iterable[tuple[str, torch.nn.Parameter]]],
    ) -> None:
        """
        Raise if any norm accumulated since the previous call was non-finite.

        On failure the current gradient state is reported via
        :func:`raise_nonfinite_gradient_norm`.

        Parameters
        ----------
        named_parameters : Callable[[], Iterable[tuple[str, torch.nn.Parameter]]]
            Accessor for the model's named parameters, consulted only when raising.

        Raises
        ------
        RuntimeError
            If a non-finite gradient norm was recorded.
        """
        if self._nonfinite is None:
            return
        diverged = bool(self._nonfinite)
        self._nonfinite.zero_()
        if diverged:
            raise_nonfinite_gradient_norm(named_parameters())


def raise_nonfinite_gradient_norm(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> None:
    """
    Raise a ``RuntimeError`` reporting the current non-finite gradients.

    Parameters whose current gradient is non-finite are listed by name and shape.
    When every current individual gradient is finite, the accumulated guard flag
    came from an earlier step in the checkpoint interval or from the norm
    reduction.

    Parameters
    ----------
    named_parameters : Iterable[tuple[str, torch.nn.Parameter]]
        The model's named parameters.

    Raises
    ------
    RuntimeError
        Always; this is the divergence-reporting path.
    """
    bad_params = []
    for name, param in named_parameters:
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().norm()
        if not torch.isfinite(grad_norm):
            bad_params.append(
                f"  {name}: grad_norm={grad_norm}, shape={list(param.shape)}"
            )
    detail = (
        "\n".join(bad_params)
        if bad_params
        else (
            "  (all current individual gradients are finite; non-finite norm was "
            "recorded earlier in the checkpoint interval or in the norm reduction)"
        )
    )
    raise RuntimeError(
        "Non-finite gradient norm; training has diverged.\n"
        f"Parameters with non-finite gradients:\n{detail}"
    )
