# SPDX-License-Identifier: LGPL-3.0-or-later
"""Install-time discovery of device-provider plugins for the pt_expt backend.

An out-of-tree accelerator package declares one entry point in the
``deepmd.pt_expt.device_plugins`` group. Importing :mod:`deepmd.pt_expt` loads
every installed plugin once, so a stock ``dp --pt-expt train input.json``
reaches an installed device runtime without an environment variable such as
``DP_DEVICE_PROVIDER`` and without a proprietary field in the input file.

A plugin owns its own device binding: it registers ``torch.library`` kernels
for its dispatch key and, when it wants to drive training, the training-engine
SPI. This module only discovers and calls the plugin; it never selects a device
or imports a device runtime on its own.

Discovery failure is a warning under the default ``auto`` policy and an error
under the ``required`` policy, so a stock host without any plugin is unchanged
while a deployment that insists on its plugin fails loudly before training.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any
from threading import RLock

from deepmd.utils.entry_point import group_entry_points

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

API_VERSION = 1
ENTRY_POINT_GROUP = "deepmd.pt_expt.device_plugins"
POLICIES = ("auto", "required")
# Selecting a policy is the only optional environment variable in this module;
# it never names a device or a provider, so it does not reintroduce the
# ``DP_DEVICE_PROVIDER`` coupling the plugin group exists to remove.
POLICY_ENV = "DP_DEVICE_PLUGIN_POLICY"
_LOG = logging.getLogger(__name__)
_LOCK = RLock()
_REGISTERED: dict[str, Callable[[], Any]] = {}
_LOADED: dict[str, Any] = {}
_POLICY = "auto"


class DevicePluginError(RuntimeError):
    """Base error for a device plugin that cannot be honored."""


class PluginUnavailableError(DevicePluginError):
    """Raised by a plugin when its device runtime is not usable on this host."""


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Device plugin names must be non-empty strings")
    return name


def register_device_plugin(
    name: str, loader: Callable[[], Any], *, api_version: int = API_VERSION
) -> None:
    """Register a plugin loader without importing its device runtime.

    The loader is called by :func:`load_device_plugins`; it performs the
    actual ``torch.library`` registration and returns any handle it wants to
    expose. Registering the same name with a different loader raises, so a
    package cannot silently shadow another provider.
    """
    _check_name(name)
    if type(api_version) is not int or api_version != API_VERSION:
        raise ValueError(f"Unsupported device plugin API version {api_version}")
    if not callable(loader):
        raise TypeError("Device plugin loader must be callable")
    with _LOCK:
        previous = _REGISTERED.setdefault(name, loader)
        if previous is not loader:
            raise ValueError(f"Conflicting device plugin registration: {name}")


def device_plugin_policy() -> str:
    """Return the active discovery policy (``auto`` or ``required``)."""
    return _POLICY


def policy_from_env() -> str:
    """Resolve the configured policy, defaulting to ``auto``.

    A host without any plugin stays on the native path; a deployment that
    insists on its plugin exports ``DP_DEVICE_PLUGIN_POLICY=required`` to fail
    loudly instead.
    """
    value = os.environ.get(POLICY_ENV, "auto").strip().lower()
    if not value:
        return "auto"
    if value not in POLICIES:
        raise DevicePluginError(
            f"{POLICY_ENV} must be one of {POLICIES}, got {value!r}"
        )
    return value


def loaded_device_plugins() -> dict[str, Any]:
    """Return the plugins loaded so far, keyed by entry-point name."""
    with _LOCK:
        return dict(_LOADED)


def _entry_points() -> tuple:
    from importlib.metadata import entry_points

    try:
        return tuple(entry_points(group=ENTRY_POINT_GROUP))
    except TypeError:  # pragma: no cover - Python 3.9 legacy mapping
        return group_entry_points(entry_points(), ENTRY_POINT_GROUP)


def _invoke(name: str, loaded: Any) -> Any:
    """Call one plugin object and validate the minimum contract."""
    if isinstance(loaded, tuple) and len(loaded) == 2:
        # ``(api_version, loader)`` is the explicit form; the bare callable
        # form is the common case and is kept for a one-line entry point.
        version, loader = loaded
        if version != API_VERSION:
            raise DevicePluginError(
                f"Device plugin {name!r} requires API version {version}"
            )
    else:
        loader = loaded
    if not callable(loader):
        raise TypeError(f"Device plugin {name!r} is not callable")
    return loader()


def _load_one(
    name: str, load: Callable[[], Any]
) -> tuple[bool, str, BaseException | None]:
    """Load one plugin, reporting ``(loaded, reason, error)`` instead of raising."""
    with _LOCK:
        if name in _LOADED:
            return True, "already_loaded", None
    try:
        plugin = _invoke(name, load())
    except PluginUnavailableError as exc:
        reason = "plugin_unavailable" if not str(exc) else f"plugin_unavailable:{exc}"
        return False, reason, exc
    except ImportError as exc:
        return False, f"import_failed:{exc}", exc
    except Exception as exc:
        return False, f"plugin_error:{exc}", exc
    with _LOCK:
        _LOADED[name] = plugin
    return True, "loaded", None


def _discover() -> Iterable[tuple[str, Callable[[], Any]]]:
    with _LOCK:
        known = dict(_REGISTERED)
    for name in known:
        yield name, lambda loader=known[name]: loader
    for entry in _entry_points():
        yield entry.name, entry.load


def load_device_plugins(*, policy: str | None = None) -> dict[str, Any]:
    """Discover and load every device plugin once.

    Parameters
    ----------
    policy : str, optional
        ``auto`` warns and continues when a plugin is missing or unusable;
        ``required`` propagates the failure. Defaults to :func:`policy_from_env`
        (``auto`` unless ``DP_DEVICE_PLUGIN_POLICY`` says otherwise).

    Returns
    -------
    dict[str, Any]
        The plugins that are now loaded, keyed by name.

    Raises
    ------
    DevicePluginError
        Under ``required`` when a discovered plugin cannot be loaded.
    """
    global _POLICY
    policy = policy_from_env() if policy is None else policy
    if policy not in POLICIES:
        raise ValueError(f"Unknown device plugin policy: {policy!r}")
    _POLICY = policy

    def honor(name: str, load: Callable[[], Any]) -> None:
        loaded, reason, error = _load_one(name, load)
        if loaded:
            return
        if policy == "required":
            raise DevicePluginError(
                f"Required device plugin {name!r} could not be loaded: {reason}"
            ) from error
        _LOG.warning(
            "feature=device_plugin requested=auto resolved=native plugin=%s reason=%s",
            name,
            reason,
        )

    for name, load in _discover():
        honor(name, load)
    # A plugin may register more plugins while it loads; settle them too.
    with _LOCK:
        pending = [name for name in _REGISTERED if name not in _LOADED]
    for name in pending:
        with _LOCK:
            loader = _REGISTERED[name]
        honor(name, loader)
    return loaded_device_plugins()
