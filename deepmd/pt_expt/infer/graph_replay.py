# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt-in provider contract for replaying inference graph lowers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from typing import Any, Protocol, Sequence

log = logging.getLogger(__name__)
ENTRY_POINT_GROUP = "deepmd.pt_expt.eval_graph_replay"


@dataclass(frozen=True)
class TensorInputSpec:
    """Backend-neutral metadata for one tensor argument."""

    shape: tuple[int, ...]
    dtype: str
    stride: tuple[int, ...] | None
    device: str | None


@dataclass(frozen=True)
class GraphCallSpec:
    """Signature presented to a replay provider before it launches work."""

    device_type: str
    inputs: tuple[Any, ...]
    tensor_inputs: tuple[TensorInputSpec | None, ...]
    frame_count: int | None


class EvaluationGraphReplayProvider(Protocol):
    """Provider interface; preflight must not submit device work."""

    def preflight(self, spec: GraphCallSpec) -> str | None:
        """Return a refusal reason, or ``None`` when replay is safe to start."""

    def replay(
        self,
        lower: Any,
        inputs: tuple[Any, ...],
        spec: GraphCallSpec,
    ) -> Any:
        """Run one replay. Exceptions propagate; callers never retry the lower."""


def plan_frame_windows(
    frame_ids: Sequence[int], *, frames_per_window: int
) -> tuple[tuple[int, ...], ...]:
    """Partition frames in stable order without padding the frame dimension."""
    if (
        isinstance(frames_per_window, bool)
        or not isinstance(frames_per_window, int)
        or frames_per_window <= 0
    ):
        raise ValueError("frames_per_window must be a positive integer")
    ids = tuple(frame_ids)
    return tuple(
        ids[start : start + frames_per_window]
        for start in range(0, len(ids), frames_per_window)
    )


def _tensor_spec(value: Any) -> TensorInputSpec | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        shape_tuple = tuple(int(size) for size in shape)
    except (TypeError, ValueError):
        return None
    stride_method = getattr(value, "stride", None)
    stride = None
    if callable(stride_method):
        try:
            stride = tuple(int(item) for item in stride_method())
        except (TypeError, ValueError, RuntimeError):
            stride = None
    dtype = getattr(value, "dtype", None)
    device = getattr(value, "device", None)
    return TensorInputSpec(
        shape_tuple,
        str(dtype),
        stride,
        None if device is None else str(device),
    )


def _call_spec(inputs: tuple[Any, ...], device_type: str) -> GraphCallSpec:
    tensor_inputs = tuple(_tensor_spec(value) for value in inputs)
    first_tensor = next((item for item in tensor_inputs if item is not None), None)
    frame_count = first_tensor.shape[0] if first_tensor and first_tensor.shape else None
    return GraphCallSpec(device_type, inputs, tensor_inputs, frame_count)


@lru_cache(maxsize=None)
def _find_provider_factory(device_type: str) -> Any | None:
    entries = metadata.entry_points()
    if hasattr(entries, "select"):
        candidates = tuple(entries.select(group=ENTRY_POINT_GROUP))
    else:  # pragma: no cover - compatibility with older importlib.metadata
        candidates = tuple(entries.get(ENTRY_POINT_GROUP, ()))
    matches = [entry for entry in candidates if entry.name == device_type]
    if not matches:
        matches = [entry for entry in candidates if entry.name == "default"]
    if len(matches) > 1:
        raise RuntimeError(
            f"multiple evaluation replay providers match {device_type!r}"
        )
    if not matches:
        return None
    return matches[0].load()


def _load_provider(device_type: str) -> EvaluationGraphReplayProvider | None:
    factory = _find_provider_factory(device_type)
    if factory is None:
        return None
    provider = factory(device_type)
    if not callable(getattr(provider, "preflight", None)) or not callable(
        getattr(provider, "replay", None)
    ):
        raise TypeError("evaluation replay entry point returned an invalid provider")
    return provider


def run_graph_eval(
    lower: Any,
    inputs: tuple[Any, ...],
    *,
    policy: str,
    device_type: str,
    provider: EvaluationGraphReplayProvider | None = None,
) -> Any:
    """Use a registered replay provider or safely call the native lower.

    ``auto`` may fall back only before a provider begins replay. Any replay
    exception propagates because device work may already have been submitted.
    """
    if policy == "off":
        return lower(*inputs)
    if policy not in ("auto", "required"):
        raise ValueError(
            "evaluation graph replay policy must be off, auto, or required"
        )
    if provider is None:
        try:
            provider = _load_provider(device_type)
        except Exception as exc:
            if policy == "required":
                raise RuntimeError(
                    "evaluation graph replay provider failed to load"
                ) from exc
            log.info(
                "Evaluation graph replay uses native lower: provider load failed: %s",
                exc,
            )
            return lower(*inputs)
    if provider is None:
        reason = f"no provider registered for device type {device_type!r}"
        if policy == "required":
            raise RuntimeError(reason)
        log.info("Evaluation graph replay uses native lower: %s", reason)
        return lower(*inputs)

    spec = _call_spec(inputs, device_type)
    try:
        reason = provider.preflight(spec)
    except Exception as exc:
        if policy == "required":
            raise RuntimeError("evaluation graph replay preflight failed") from exc
        log.info("Evaluation graph replay uses native lower: preflight failed: %s", exc)
        return lower(*inputs)
    if reason is not None:
        if policy == "required":
            raise RuntimeError(f"evaluation graph replay is unavailable: {reason}")
        log.info("Evaluation graph replay uses native lower: %s", reason)
        return lower(*inputs)
    return provider.replay(lower, inputs, spec)
