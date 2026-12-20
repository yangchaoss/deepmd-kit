# SPDX-License-Identifier: LGPL-3.0-or-later
"""Auto-discovery of device plugins for the pt_expt backend.

The plugin group replaces an environment variable such as
``DP_DEVICE_PROVIDER``: importing :mod:`deepmd.pt_expt` loads every installed
plugin once, warns on a failure under the default ``auto`` policy, and fails
loudly under ``required``.
"""

import importlib

import pytest

import deepmd.pt_expt
from deepmd.pt_expt import device_plugins
from deepmd.pt_expt.device_plugins import (
    API_VERSION,
    ENTRY_POINT_GROUP,
    DevicePluginError,
    PluginUnavailableError,
    load_device_plugins,
    loaded_device_plugins,
    register_device_plugin,
)


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(device_plugins, "_REGISTERED", {})
    monkeypatch.setattr(device_plugins, "_LOADED", {})


class _EntryPoint:
    """Minimal stand-in for an ``importlib.metadata`` entry point."""

    def __init__(self, name, loader):
        self.name = name
        self._loader = loader

    def load(self):
        return self._loader


def test_registered_plugin_is_loaded_once(monkeypatch) -> None:
    calls = []
    register_device_plugin("vendor", lambda: calls.append("vendor") or "handle")
    assert load_device_plugins(policy="auto") == {"vendor": "handle"}
    # A second discovery does not re-run the loader.
    assert load_device_plugins(policy="auto") == {"vendor": "handle"}
    assert calls == ["vendor"]


def test_entry_point_group_is_discovered(monkeypatch) -> None:
    seen = {}

    def loader():
        seen["group"] = ENTRY_POINT_GROUP
        return "ep-handle"

    monkeypatch.setattr(
        device_plugins, "_entry_points", lambda: (_EntryPoint("ep-plugin", loader),)
    )
    assert load_device_plugins(policy="auto") == {"ep-plugin": "ep-handle"}
    assert seen["group"] == ENTRY_POINT_GROUP


def test_api_version_mismatch_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        device_plugins,
        "_entry_points",
        lambda: (_EntryPoint("old", (API_VERSION + 1, lambda: "x")),),
    )
    # auto warns and keeps the native path; required fails.
    assert load_device_plugins(policy="auto") == {}
    with pytest.raises(DevicePluginError, match="API version"):
        load_device_plugins(policy="required")


def test_unavailable_plugin_warns_in_auto_and_fails_in_required(
    monkeypatch, caplog
) -> None:
    def unavailable():
        raise PluginUnavailableError("no device runtime")

    monkeypatch.setattr(
        device_plugins,
        "_entry_points",
        lambda: (_EntryPoint("vendor", unavailable),),
    )
    with caplog.at_level("WARNING", logger="deepmd.pt_expt.device_plugins"):
        assert load_device_plugins(policy="auto") == {}
    assert any("feature=device_plugin" in record.message for record in caplog.records)
    with pytest.raises(DevicePluginError, match="Required"):
        load_device_plugins(policy="required")


def test_importing_pt_expt_triggers_discovery(monkeypatch) -> None:
    """Importing the package is enough to load an installed plugin."""
    monkeypatch.setattr(
        device_plugins,
        "_entry_points",
        lambda: (_EntryPoint("auto-loaded", lambda: "auto-handle"),),
    )
    importlib.reload(deepmd.pt_expt)
    assert loaded_device_plugins() == {"auto-loaded": "auto-handle"}


def test_plugin_names_must_be_non_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        register_device_plugin("", lambda: None)
    with pytest.raises(ValueError, match="API version"):
        register_device_plugin("vendor", lambda: None, api_version=API_VERSION + 1)
    with pytest.raises(TypeError, match="callable"):
        register_device_plugin("vendor", None)


def test_conflicting_registration_is_rejected() -> None:
    register_device_plugin("vendor", lambda: None)
    with pytest.raises(ValueError, match="Conflicting"):
        register_device_plugin("vendor", lambda: None)


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown device plugin policy"):
        load_device_plugins(policy="sometimes")
