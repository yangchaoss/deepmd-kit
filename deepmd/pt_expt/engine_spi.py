# SPDX-License-Identifier: LGPL-3.0-or-later
"""Whole-engine training SPI for optional PyTorch Exportable providers.

Providers return gradients for the host trainer to apply. The host keeps
ownership of optimizer updates, gradient clipping, checkpointing, and EMA.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch

API_VERSION = 1


@dataclass(frozen=True)
class TrainingEngineRequest:
    """Inputs needed by a provider to compute one training objective."""

    task_key: str
    step: int
    wrapper: Any
    inputs: Mapping[str, Any]
    labels: Mapping[str, Any]
    batch_size: int | str | list[int]
    frame_count: int
    learning_rate: float
    optimizer_name: str
    parameters: Mapping[str, torch.nn.Parameter]


@dataclass(frozen=True)
class TrainingEngineResult:
    """Objective values and full named gradients from one provider step."""

    loss: torch.Tensor
    metrics: Mapping[str, Any]
    param_grads: Mapping[str, torch.Tensor | None]


class TrainingEngine(Protocol):
    """Provider contract; ``supports`` must not mutate model or optimizer state."""

    api_version: int

    def supports(self, request: TrainingEngineRequest) -> bool:
        """Return whether this provider accepts the request without side effects."""
        ...

    def train_step(self, request: TrainingEngineRequest) -> TrainingEngineResult:
        """Compute the objective and gradients without applying an optimizer."""
        ...


def validate_and_assign_gradients(
    parameters: Mapping[str, torch.nn.Parameter],
    param_grads: Mapping[str, torch.Tensor | None],
) -> None:
    """Validate the complete gradient map before assigning any ``.grad`` values."""
    expected = {
        name for name, parameter in parameters.items() if parameter.requires_grad
    }
    actual = set(param_grads)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            "Training engine returned an incomplete gradient map "
            f"(missing={missing}, unexpected={unexpected})"
        )

    for name in sorted(expected):
        parameter = parameters[name]
        gradient = param_grads[name]
        if gradient is None:
            continue
        if not torch.is_tensor(gradient):
            raise TypeError(f"Training engine gradient {name!r} is not a tensor")
        if gradient.shape != parameter.shape:
            raise ValueError(
                f"Training engine gradient {name!r} has shape {tuple(gradient.shape)}; "
                f"expected {tuple(parameter.shape)}"
            )
        if gradient.dtype != parameter.dtype:
            raise ValueError(
                f"Training engine gradient {name!r} has dtype {gradient.dtype}; "
                f"expected {parameter.dtype}"
            )
        if gradient.device != parameter.device:
            raise ValueError(
                f"Training engine gradient {name!r} is on {gradient.device}; "
                f"expected {parameter.device}"
            )

    # No parameter has been touched before all names and tensor metadata pass.
    for name in sorted(expected):
        gradient = param_grads[name]
        parameters[name].grad = None if gradient is None else gradient.detach()


def validate_engine_result(result: Any) -> TrainingEngineResult:
    """Reject malformed provider output before native clipping or optimizer work."""
    if not isinstance(result, TrainingEngineResult):
        raise TypeError("Training engine train_step must return TrainingEngineResult")
    if not torch.is_tensor(result.loss) or result.loss.numel() != 1:
        raise TypeError("Training engine loss must be a scalar tensor")
    if not isinstance(result.metrics, Mapping):
        raise TypeError("Training engine metrics must be a mapping")
    if not isinstance(result.param_grads, Mapping):
        raise TypeError("Training engine param_grads must be a mapping")
    return result
