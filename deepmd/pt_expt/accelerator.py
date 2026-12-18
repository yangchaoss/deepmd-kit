# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lazy entry-point registry for optional PyTorch Exportable engines."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any
from threading import RLock

if TYPE_CHECKING:
    from collections.abc import Callable

API_VERSION = 1
ENTRY_POINT_GROUP = "deepmd.pt_expt.training_engine"
_ENGINE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_LOG = logging.getLogger(__name__)
_LOCK = RLock()
_FACTORIES: dict[str, Callable[[], Any]] = {}
_WARNED: set[tuple[str, str, str, int]] = set()


class EngineUnavailableError(RuntimeError):
    """Raised by a provider when its engine cannot safely accept a run."""


def _policy(value: str) -> str:
    if value not in ("off", "auto", "required"):
        raise ValueError(f"Unknown training.acceleration.policy: {value!r}")
    return value


def register_engine(
    name: str, factory: Callable[[], Any], *, api_version: int = API_VERSION
) -> None:
    """Register an engine factory without importing its device runtime."""
    if not isinstance(name, str) or not _ENGINE_NAME.fullmatch(name):
        raise ValueError("Engine names must be lowercase entry-point names")
    if type(api_version) is not int or api_version != API_VERSION:
        raise ValueError(f"Unsupported training engine API version {api_version}")
    if not callable(factory):
        raise TypeError("Engine factory must be callable")
    with _LOCK:
        previous = _FACTORIES.setdefault(name, factory)
        if previous is not factory:
            raise ValueError(f"Conflicting training engine registration: {name}")


def warn_native_fallback(name: str, reason: str, *, task: str, rank: int) -> None:
    """Emit one concise native-fallback warning for each run boundary."""
    key = (name or "", reason, task, rank)
    with _LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    _LOG.warning(
        "feature=training_engine requested=auto resolved=native "
        "reason=%s task=%s rank=%d",
        reason,
        task,
        rank,
    )


def _entry_point_factory(name: str) -> Callable[[], Any] | None:
    from importlib.metadata import entry_points

    discovered = entry_points()
    if hasattr(discovered, "select"):
        entries = discovered.select(group=ENTRY_POINT_GROUP)
    else:  # Python versions where entry_points() returns a mapping.
        entries = discovered.get(ENTRY_POINT_GROUP, ())
    matches = [entry for entry in entries if entry.name == name]
    if len(matches) > 1:
        raise ImportError(f"Multiple training engines are registered as {name!r}")
    if not matches:
        return None
    factory = matches[0].load()
    if not callable(factory):
        raise TypeError(f"Training engine entry point {name!r} is not a factory")
    return factory


def resolve_engine(name: str | None, policy: str) -> Any | None:
    """Create a selected engine only when policy opts in to discovery.

    ``off`` returns before entry-point discovery. ``auto`` resolves unavailable
    providers to the native path. ``required`` raises before a training step.
    """
    mode = _policy(policy)
    if mode == "off":
        return None
    if name is None:
        if mode == "required":
            raise ValueError("training.acceleration.engine is required")
        warn_native_fallback("", "missing_engine", task="startup", rank=0)
        return None
    if not isinstance(name, str) or not _ENGINE_NAME.fullmatch(name):
        raise ValueError("training.acceleration.engine must be an entry-point name")

    with _LOCK:
        factory = _FACTORIES.get(name)
    try:
        if factory is None:
            factory = _entry_point_factory(name)
    except ImportError as exc:
        if mode == "auto":
            warn_native_fallback(name, "provider_import_failed", task="startup", rank=0)
            return None
        raise ImportError(f"Unable to load training engine {name!r}") from exc
    if factory is None:
        if mode == "auto":
            warn_native_fallback(name, "provider_not_installed", task="startup", rank=0)
            return None
        raise ImportError(f"No training engine entry point named {name!r}")

    try:
        engine = factory()
    except (ImportError, EngineUnavailableError) as exc:
        if mode == "auto":
            warn_native_fallback(name, "provider_unavailable", task="startup", rank=0)
            return None
        raise
    if getattr(engine, "api_version", None) != API_VERSION:
        reason = "incompatible_api_version"
        if mode == "auto":
            warn_native_fallback(name, reason, task="startup", rank=0)
            return None
        raise RuntimeError(
            f"Training engine {name!r} requires API version {API_VERSION}"
        )
    if not callable(getattr(engine, "supports", None)) or not callable(
        getattr(engine, "train_step", None)
    ):
        if mode == "auto":
            warn_native_fallback(
                name, "invalid_engine_contract", task="startup", rank=0
            )
            return None
        raise TypeError(f"Training engine {name!r} does not implement the SPI")
    return engine
