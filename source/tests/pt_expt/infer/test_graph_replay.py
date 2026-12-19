# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the generic inference graph-replay provider contract."""

from __future__ import annotations

import pytest

from deepmd.pt_expt.infer.graph_replay import (
    GraphCallSpec,
    plan_frame_windows,
    run_graph_eval,
)


class _Tensor:
    shape = (3, 5, 3)
    dtype = "float32"
    device = "cpu"

    def stride(self) -> tuple[int, int, int]:
        return (15, 3, 1)


class _Provider:
    def __init__(self, reason: str | None = None, error: Exception | None = None):
        self.reason = reason
        self.error = error
        self.calls = 0
        self.spec: GraphCallSpec | None = None

    def preflight(self, spec: GraphCallSpec) -> str | None:
        self.spec = spec
        return self.reason

    def replay(self, lower, inputs, spec):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ("replayed", spec.frame_count)


def test_provider_discovery_is_cached_per_device_type(monkeypatch):
    from deepmd.pt_expt.infer import graph_replay

    calls = []

    class _Entries:
        def select(self, group):
            calls.append(group)
            return ()

    monkeypatch.setattr(graph_replay.metadata, "entry_points", lambda: _Entries())
    graph_replay._find_provider_factory.cache_clear()
    try:
        assert graph_replay._find_provider_factory("musa") is None
        assert graph_replay._find_provider_factory("musa") is None
        assert calls == [graph_replay.ENTRY_POINT_GROUP]
    finally:
        graph_replay._find_provider_factory.cache_clear()


def test_off_uses_native_lower_without_provider_lookup(monkeypatch):
    monkeypatch.setattr(
        "deepmd.pt_expt.infer.graph_replay._load_provider",
        lambda device_type: pytest.fail("off policy must not load providers"),
    )
    assert (
        run_graph_eval(
            lambda value: value + 1, (2,), policy="off", device_type="cpu"
        )
        == 3
    )


def test_auto_without_provider_uses_native_lower(monkeypatch):
    monkeypatch.setattr(
        "deepmd.pt_expt.infer.graph_replay._load_provider", lambda device_type: None
    )
    assert (
        run_graph_eval(lambda: "native", (), policy="auto", device_type="cpu")
        == "native"
    )


def test_required_without_provider_fails_closed(monkeypatch):
    monkeypatch.setattr(
        "deepmd.pt_expt.infer.graph_replay._load_provider", lambda device_type: None
    )
    with pytest.raises(RuntimeError, match="no provider registered"):
        run_graph_eval(
            lambda: pytest.fail("native lower must not run"),
            (),
            policy="required",
            device_type="cpu",
        )


def test_auto_falls_back_when_provider_cannot_load(monkeypatch):
    def fail_to_load(device_type):
        raise ImportError("provider dependency missing")

    monkeypatch.setattr(
        "deepmd.pt_expt.infer.graph_replay._load_provider", fail_to_load
    )
    assert (
        run_graph_eval(lambda: "native", (), policy="auto", device_type="cpu")
        == "native"
    )


def test_required_fails_closed_when_provider_cannot_load(monkeypatch):
    def fail_to_load(device_type):
        raise ImportError("provider dependency missing")

    monkeypatch.setattr(
        "deepmd.pt_expt.infer.graph_replay._load_provider", fail_to_load
    )
    with pytest.raises(RuntimeError, match="provider failed to load"):
        run_graph_eval(
            lambda: pytest.fail("native lower must not run"),
            (),
            policy="required",
            device_type="cpu",
        )


def test_auto_falls_back_before_replay_on_provider_refusal():
    provider = _Provider(reason="dynamic edge capacity")
    calls = []
    result = run_graph_eval(
        lambda value: calls.append(value) or "native",
        (_Tensor(),),
        policy="auto",
        device_type="cpu",
        provider=provider,
    )
    assert result == "native"
    assert calls == [provider.spec.inputs[0]]
    assert provider.calls == 0
    assert provider.spec is not None
    assert provider.spec.frame_count == 3
    assert provider.spec.tensor_inputs[0].stride == (15, 3, 1)


def test_required_refusal_fails_before_native_lower():
    provider = _Provider(reason="unsupported input signature")
    calls = []
    with pytest.raises(RuntimeError, match="unsupported input signature"):
        run_graph_eval(
            lambda: calls.append("native"),
            (),
            policy="required",
            device_type="cpu",
            provider=provider,
        )
    assert calls == []


def test_replay_error_does_not_retry_native_lower():
    provider = _Provider(error=RuntimeError("replay failed after submission"))
    calls = []
    with pytest.raises(RuntimeError, match="after submission"):
        run_graph_eval(
            lambda: calls.append("native"),
            (),
            policy="auto",
            device_type="cpu",
            provider=provider,
        )
    assert provider.calls == 1
    assert calls == []


def test_frame_windows_preserve_order_and_keep_short_tail():
    assert plan_frame_windows(range(7), frames_per_window=3) == (
        (0, 1, 2),
        (3, 4, 5),
        (6,),
    )


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_frame_windows_reject_invalid_sizes(size):
    with pytest.raises(ValueError, match="positive integer"):
        plan_frame_windows((1, 2), frames_per_window=size)
