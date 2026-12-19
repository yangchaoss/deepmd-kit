# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fail-closed tests for the optional whole-engine training SPI."""

import json
from types import SimpleNamespace

import pytest
import torch

from deepmd.pt_expt import accelerator
from deepmd.pt_expt.engine_spi import (
    TrainingEngineRequest,
    TrainingEngineResult,
    validate_and_assign_gradients,
)
from deepmd.utils.argcheck import gen_json_schema, training_acceleration_check


def test_off_policy_does_not_discover_entry_points(monkeypatch) -> None:
    def unexpected_discovery():
        raise AssertionError("off policy must not discover entry points")

    monkeypatch.setattr("importlib.metadata.entry_points", unexpected_discovery)
    assert accelerator.resolve_engine("unused", "off") is None


def test_auto_missing_provider_falls_back_and_required_fails(monkeypatch) -> None:
    monkeypatch.setattr(accelerator, "_FACTORIES", {})
    monkeypatch.setattr(accelerator, "_entry_point_factory", lambda name: None)
    assert accelerator.resolve_engine("absent", "auto") is None
    with pytest.raises(ImportError, match="No training engine"):
        accelerator.resolve_engine("absent", "required")


@pytest.mark.parametrize("name", ["vendor.engine", "Upper", "", "9engine"])
def test_engine_names_are_entry_point_names(name: str) -> None:
    with pytest.raises(ValueError, match="entry-point name"):
        accelerator.resolve_engine(name, "required")


def test_acceleration_schema_and_required_provider_validation() -> None:
    schema = json.loads(gen_json_schema())
    assert "acceleration" in json.dumps(schema)
    assert training_acceleration_check({"policy": "off", "engine": None})
    assert training_acceleration_check({"policy": "auto", "engine": None})
    with pytest.raises(ValueError, match="required"):
        training_acceleration_check({"policy": "required", "engine": None})
    with pytest.raises(ValueError, match="entry-point name"):
        training_acceleration_check({"policy": "auto", "engine": "vendor.engine"})


@pytest.mark.parametrize("optimizer_name", ["HybridMuon", "Adam"])
def test_auto_request_preserves_batch_and_full_119_row_gradients(
    optimizer_name: str,
) -> None:
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros((119, 3)))
    parameters = dict(model.named_parameters())
    request = TrainingEngineRequest(
        task_key="Default",
        step=1,
        wrapper=model,
        inputs={"coord": torch.zeros((4, 8, 3))},
        labels={},
        batch_size="auto:1024",
        frame_count=4,
        learning_rate=1.0e-3,
        optimizer_name=optimizer_name,
        parameters=parameters,
    )

    class FakeEngine:
        api_version = accelerator.API_VERSION

        def supports(self, candidate: TrainingEngineRequest) -> bool:
            return (
                candidate.batch_size == "auto:1024"
                and candidate.frame_count == 4
                and candidate.optimizer_name == optimizer_name
            )

        def train_step(self, candidate: TrainingEngineRequest) -> TrainingEngineResult:
            return TrainingEngineResult(
                loss=torch.tensor(1.0, requires_grad=True),
                metrics={},
                param_grads={
                    name: torch.ones_like(param)
                    for name, param in candidate.parameters.items()
                },
            )

    engine = FakeEngine()
    assert engine.supports(request)
    result = engine.train_step(request)
    validate_and_assign_gradients(parameters, result.param_grads)
    assert tuple(model.weight.grad.shape) == (119, 3)


def test_auto_unsupported_request_runs_native_path_once() -> None:
    from deepmd.dpmodel.train import TrainingTask
    from deepmd.pt_expt.train.training import Trainer

    class TinyWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((1,)))
            self.calls = 0

        def forward(self, coord, cur_lr, label, task_key):
            self.calls += 1
            loss = self.weight.sum() * coord.shape[0]
            return None, loss, {}

    class UnsupportedEngine:
        api_version = accelerator.API_VERSION

        def supports(self, request: TrainingEngineRequest) -> bool:
            return False

        def train_step(self, request: TrainingEngineRequest) -> TrainingEngineResult:
            pytest.fail("unsupported engine must not run")

    wrapper = TinyWrapper()
    optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.1)
    scheduler_steps = []
    trainer = Trainer.__new__(Trainer)
    trainer.training_engine = UnsupportedEngine()
    trainer.acceleration_policy = "auto"
    trainer.acceleration_engine_name = "unsupported"
    trainer.training_batch_size_by_task = {"Default": "auto:1024"}
    trainer.multi_task = False
    trainer.wrapper = wrapper
    trainer.optimizer = optimizer
    trainer.scheduler = SimpleNamespace(
        get_last_lr=lambda: [0.1], step=lambda: scheduler_steps.append(1)
    )
    trainer.opt_type = "Adam"
    trainer.gradient_max_norm = 0.0
    trainer.model_ema = None
    trainer.metric_accumulator = None
    trainer.rank = 0
    batches = []

    def get_data(is_train, task_key):
        batches.append(task_key)
        return {"coord": torch.zeros((4, 8, 3))}, {"label": torch.zeros(())}

    trainer.get_data = get_data
    trainer._optimizer_step = lambda: (optimizer.step(), trainer.scheduler.step())
    result = Trainer.train_step(
        trainer,
        TrainingTask(key="Default", training_data=None),
        1,
    )

    assert result.task_key == "Default"
    assert batches == ["Default"]
    assert wrapper.calls == 1
    assert scheduler_steps == [1]
    torch.testing.assert_close(wrapper.weight, torch.full_like(wrapper.weight, -0.4))


def test_required_unsupported_request_fails_before_optimizer_mutation() -> None:
    from deepmd.dpmodel.train import TrainingTask
    from deepmd.pt_expt.train.training import Trainer

    class RequiredUnsupportedEngine:
        api_version = accelerator.API_VERSION

        def supports(self, request: TrainingEngineRequest) -> bool:
            return False

        def train_step(self, request: TrainingEngineRequest) -> TrainingEngineResult:
            pytest.fail("required unsupported engine must not run")

    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.weight.grad = torch.ones_like(model.weight)
    original_grad = model.weight.grad
    trainer = Trainer.__new__(Trainer)
    trainer.training_engine = RequiredUnsupportedEngine()
    trainer.acceleration_policy = "required"
    trainer.acceleration_engine_name = "required"
    trainer.training_batch_size_by_task = {"Default": "auto:1024"}
    trainer.multi_task = False
    trainer.wrapper = model
    trainer.optimizer = optimizer
    trainer.scheduler = SimpleNamespace(get_last_lr=lambda: [0.1])
    trainer.opt_type = "HybridMuon"
    trainer.rank = 0
    trainer.get_data = lambda is_train, task_key: (
        {"coord": torch.zeros((4, 8, 3))},
        {"label": torch.zeros(())},
    )

    with pytest.raises(RuntimeError, match="does not support"):
        Trainer.train_step(
            trainer,
            TrainingTask(key="Default", training_data=None),
            1,
        )
    assert model.weight.grad is original_grad


def test_invalid_gradient_map_is_rejected_atomically() -> None:
    model = torch.nn.Module()
    model.left = torch.nn.Parameter(torch.zeros((119, 3)))
    model.right = torch.nn.Parameter(torch.zeros((2,)))
    parameters = dict(model.named_parameters())
    original = torch.full_like(model.left, 7.0)
    model.left.grad = original
    model.right.grad = torch.full_like(model.right, 8.0)

    with pytest.raises(ValueError, match="shape"):
        validate_and_assign_gradients(
            parameters,
            {
                "left": torch.ones_like(model.left),
                "right": torch.ones((3,)),
            },
        )
    assert model.left.grad is original
    torch.testing.assert_close(model.right.grad, torch.full_like(model.right, 8.0))


def test_train_step_keeps_native_optimizer_clipping_and_ema(monkeypatch) -> None:
    from deepmd.dpmodel.train import TrainStepResult, TrainingTask
    from deepmd.pt_expt.train.training import Trainer
    import deepmd.pt_expt.train.training as training_module

    class TinyWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((119, 3)))

        def forward(self, coord, cur_lr, label, task_key):
            loss = self.weight.sum() * coord.shape[0]
            return None, loss, {"native": loss.detach()}

    class FakeEngine:
        api_version = accelerator.API_VERSION

        def supports(self, request: TrainingEngineRequest) -> bool:
            assert request.batch_size == "auto:1024"
            assert request.frame_count == 4
            assert request.optimizer_name == "HybridMuon"
            return True

        def train_step(self, request: TrainingEngineRequest) -> TrainingEngineResult:
            return TrainingEngineResult(
                loss=torch.tensor(2.0, requires_grad=True),
                metrics={"engine": torch.tensor(2.0)},
                param_grads={
                    name: torch.ones_like(param)
                    for name, param in request.parameters.items()
                },
            )

    wrapper = TinyWrapper()
    optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.1)
    calls = {"clip": 0, "ema": 0, "scheduler": 0}

    class Scheduler:
        def get_last_lr(self):
            return [0.1]

        def step(self):
            calls["scheduler"] += 1

    class EMA:
        def update(self, model):
            assert model is wrapper
            calls["ema"] += 1

    class GradGuard:
        def update(self, norm):
            pass

    def clip(parameters, maximum, *, stable):
        assert wrapper.weight.grad is not None
        assert maximum == 1.0
        assert stable
        calls["clip"] += 1
        return torch.tensor(1.0)

    monkeypatch.setattr(training_module, "clip_grad_norm_", clip)
    trainer = Trainer.__new__(Trainer)
    trainer.training_engine = FakeEngine()
    trainer.acceleration_policy = "auto"
    trainer.acceleration_engine_name = "fake"
    trainer.training_batch_size_by_task = {"Default": "auto:1024"}
    trainer.multi_task = False
    trainer.wrapper = wrapper
    trainer.optimizer = optimizer
    trainer.scheduler = Scheduler()
    trainer.opt_type = "HybridMuon"
    trainer.gradient_max_norm = 1.0
    trainer.nonfinite_grad_guard = GradGuard()
    trainer.sharding = SimpleNamespace(shards_parameters=False)
    trainer.model = wrapper
    trainer.model_ema = EMA()
    trainer.metric_accumulator = None
    trainer.rank = 0
    trainer.get_data = lambda is_train, task_key: (
        {"coord": torch.zeros((4, 8, 3)), "natoms": torch.ones((4, 1))},
        {"label": torch.zeros(())},
    )
    trainer._optimizer_step = lambda: (optimizer.step(), trainer.scheduler.step())

    result = Trainer.train_step(
        trainer,
        TrainingTask(key="Default", training_data=None),
        1,
    )
    assert isinstance(result, TrainStepResult)
    assert calls == {"clip": 1, "ema": 1, "scheduler": 1}
    torch.testing.assert_close(wrapper.weight, torch.full_like(wrapper.weight, -0.1))
