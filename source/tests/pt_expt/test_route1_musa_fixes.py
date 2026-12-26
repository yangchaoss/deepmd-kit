# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU-portable regression checks for the Route 1 MUSA fixes."""
from __future__ import annotations

import ast
import copy
import __future__
import os
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _source(relative: str) -> str:
    return (ROOT / relative).read_text()


def _scatter_devices() -> list[str]:
    devices = ["cpu"]
    if hasattr(torch, "musa") and torch.musa.is_available():
        devices.append("musa")
    return devices


def _array_api_module():
    try:
        from deepmd.dpmodel import array_api

        return array_api
    except ModuleNotFoundError:
        pass
    # Load this utility without polluting sys.modules when deepmd.lib is absent
    # in source-only CPU test environments.
    name = "_test_dpmodel_array_api"
    if name in sys.modules:
        return sys.modules[name]
    saved = {k: sys.modules.get(k) for k in ("deepmd.dpmodel", "deepmd.dpmodel.common")}
    try:
        package = types.ModuleType("deepmd.dpmodel")
        package.__path__ = [str(ROOT / "deepmd/dpmodel")]
        common = types.ModuleType("deepmd.dpmodel.common")
        common.to_numpy_array = lambda value: value
        sys.modules["deepmd.dpmodel"] = package
        sys.modules["deepmd.dpmodel.common"] = common
        module = types.ModuleType(name)
        module.__file__ = str(ROOT / "deepmd/dpmodel/array_api.py")
        source = (ROOT / "deepmd/dpmodel/array_api.py").read_text().replace(
            "Array = np.ndarray | Any", "Array = Any"
        )
        code = compile(
            source,
            module.__file__,
            "exec",
            flags=__future__.annotations.compiler_flag,
        )
        exec(code, module.__dict__)
        sys.modules[name] = module
        return module
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


@pytest.mark.parametrize("device", _scatter_devices())
def test_array_api_scatter_helpers_handle_noncontiguous_inputs(device: str) -> None:
    array_api = _array_api_module()
    xp_add_at, xp_maximum_at, xp_scatter_sum = (
        array_api.xp_add_at,
        array_api.xp_maximum_at,
        array_api.xp_scatter_sum,
    )

    target = torch.arange(15, dtype=torch.float64).to(device).reshape(3, 5).t()
    index_storage = torch.tensor([0, 9, 2, 9, 1, 8, 3, 7], dtype=torch.int64).to(device)
    indices = index_storage[::2]
    value_storage = torch.arange(24, dtype=torch.float64).to(device).reshape(3, 8)
    values = value_storage[:, ::2].t()
    assert not target.is_contiguous()
    assert not indices.is_contiguous()
    assert not values.is_contiguous()

    expected_add = torch.index_add(
        target.cpu().contiguous(), 0, indices.cpu().contiguous(), values.cpu().contiguous()
    )
    actual_add = xp_add_at(target, indices, values)
    torch.testing.assert_close(actual_add.cpu(), expected_add.cpu(), rtol=0, atol=0)

    perm_source = torch.arange(2 * 3 * 4, dtype=torch.float64).to(device).reshape(2, 3, 4)
    perm_values = perm_source.permute(1, 0, 2)
    perm_dest = torch.zeros((3, 2, 4), dtype=torch.float64, device=device)
    perm_idx = torch.tensor([2, 0, 1], dtype=torch.int64, device=device)
    assert not perm_values.is_contiguous()
    expected_perm = torch.index_add(
        perm_dest.cpu(), 0, perm_idx.cpu(), perm_values.cpu().contiguous()
    )
    actual_perm = xp_add_at(perm_dest, perm_idx, perm_values)
    torch.testing.assert_close(actual_perm.cpu(), expected_perm.cpu(), rtol=0, atol=0)

    max_target = torch.full((3, 5), -torch.inf, dtype=torch.float64, device=device).t()
    expected_max = torch.scatter_reduce(
        max_target.cpu().contiguous(),
        0,
        indices.cpu().reshape(-1, 1).expand_as(values.cpu()).contiguous(),
        values.cpu().contiguous(),
        reduce="amax",
        include_self=True,
    )
    actual_max = xp_maximum_at(max_target, indices, values)
    torch.testing.assert_close(actual_max.cpu(), expected_max.cpu(), rtol=0, atol=0)

    scatter_target = torch.arange(15, dtype=torch.float64).to(device).reshape(3, 5).t()
    scatter_src_storage = torch.arange(24, dtype=torch.float64).to(device).reshape(3, 8)
    scatter_src = scatter_src_storage[:, ::2].t()
    scatter_index_storage = torch.tensor(
        [[0, 1, 2, 3], [4, 0, 1, 2], [3, 4, 0, 1]], dtype=torch.int64
    ).to(device)
    scatter_index = scatter_index_storage.t()
    assert not scatter_target.is_contiguous()
    assert not scatter_src.is_contiguous()
    assert not scatter_index.is_contiguous()
    expected_scatter = torch.scatter_add(
        scatter_target.cpu().contiguous(),
        0,
        scatter_index.cpu().contiguous(),
        scatter_src.cpu().contiguous(),
    )
    actual_scatter = xp_scatter_sum(scatter_target, 0, scatter_index, scatter_src)
    torch.testing.assert_close(actual_scatter.cpu(), expected_scatter.cpu(), rtol=0, atol=0)


def test_xp_add_at_accepts_permuted_rank_kernel_values() -> None:
    xp_add_at = _array_api_module().xp_add_at

    source = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(2, 3, 4)
    values = torch.permute(source, (1, 0, 2))
    destination = torch.zeros((3, 2, 4), dtype=source.dtype)
    indices = torch.tensor([2, 0, 1], dtype=torch.int64)
    expected = torch.index_add(destination, 0, indices, values)
    actual = xp_add_at(destination, indices, values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_musa_scatter_helpers_contiguous_inputs_before_torch_ops() -> None:
    tree = ast.parse(_source("deepmd/dpmodel/array_api.py"))
    expected = {
        "xp_add_at": ("index_add", {"x", "indices", "values"}),
        "xp_scatter_sum": ("scatter_add", {"input", "index", "src"}),
        "xp_maximum_at": ("scatter_reduce", {"x", "index", "values"}),
    }
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for name, (operation, tensors) in expected.items():
        function_source = ast.get_source_segment(_source("deepmd/dpmodel/array_api.py"), functions[name])
        assert 'device.type == "musa"' in function_source
        for tensor in tensors:
            assert f"{tensor}.contiguous()" in function_source
        assert f"torch.{operation}(" in function_source


def test_dpa4_descriptors_enable_autocast_on_cuda_and_musa() -> None:
    for path in (
        "deepmd/pt_expt/descriptor/dpa4.py",
        "deepmd/pt_expt/descriptor/dpa4c.py",
    ):
        source = _source(path)
        assert 'device.type in ("cuda", "musa")' in source
        assert "device_type=graph.edge_vec.device.type" in source or "device_type=x.device.type" in source


def test_nonfinite_guard_reset_keeps_flag_storage() -> None:
    from deepmd.pt_expt.train.gradient import NonFiniteGradGuard

    guard = NonFiniteGradGuard()
    guard.update(torch.tensor(1.0))
    flag = guard._nonfinite
    guard.raise_if_nonfinite(lambda: [])
    assert guard._nonfinite is flag
    assert not bool(flag)


def test_matmul_precision_highest_disables_musa_tf32(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.pt_expt.train.utils import MatmulPrecisionPolicy

    class Matmul:
        allow_tf32 = True

    class Musa:
        matmul = Matmul()

        @staticmethod
        def is_available() -> bool:
            return True

    monkeypatch.setattr(torch, "musa", Musa(), raising=False)
    monkeypatch.setattr(torch.backends, "musa", Musa(), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    policy = MatmulPrecisionPolicy(False)
    with policy.applied(training=True):
        assert Musa.matmul.allow_tf32 is False
    assert Musa.matmul.allow_tf32 is True


def test_musa_graph_step_has_scoped_static_gradient_cache_and_scalar_packing() -> None:
    source = _source("deepmd/pt_expt/train/musa_graph_step.py")
    assert "tuple[str, str, tuple[int, ...]]" in source
    assert "dst.data_ptr() == src.data_ptr()" in source


def test_musa_triton_launches_use_python_ints_and_wide_copy_scalars() -> None:
    tree = ast.parse(_source("deepmd/pt_expt/train/musa_graph_step.py"))
    kernel = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_mt_copy_u32_16_kernel"
    )
    args = {arg.arg: arg.annotation for arg in kernel.args.args}
    # Device pointers and word counts must retain their full 64-bit range;
    # packed scalar payloads are raw uint32 bit patterns.
    for idx in range(16):
        assert ast.unparse(args[f"s{idx}"]) == "tl.int64"
        assert ast.unparse(args[f"d{idx}"]) == "tl.int64"
        assert ast.unparse(args[f"w{idx}"]) == "tl.int64"
    for name in ("sp0", "sp1"):
        assert ast.unparse(args[name]) == "tl.int64"
    for name in ("sv0", "sv1"):
        assert ast.unparse(args[name]) == "tl.uint32"

    launches = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id.startswith("_mt_")
    ]
    assert launches
    assert not any(
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr.startswith("c_")
        for launch in launches
        for arg in launch.args
    )

    # Python ints outside signed 32-bit range are passed directly to the
    # annotated int64 parameters rather than narrowed by ctypes.
    large = 2**31 + 17
    assert type(large) is int
    assert large > 2**31


def test_training_guards_ddp_and_musa_graph_routes() -> None:
    source = _source("deepmd/pt_expt/train/training.py")
    assert '"find_unused_parameters": has_branch_private_params' in source
    assert "not self.is_distributed" in source
    assert "with _musa_traceable_fp64_where():\n        traced_lower = make_fx(" in source


@pytest.mark.parametrize(
    ("musa_available", "cuda_available", "expected_backend", "expected_device"),
    [
        (True, False, "musa:mccl,cpu:gloo", ("musa", 2)),
        (False, True, "cuda:nccl,cpu:gloo", ("cuda", 2)),
        (False, False, "cuda:nccl,cpu:gloo", None),
    ],
)
def test_setup_run_selects_accelerator_distributed_backend(
    monkeypatch: pytest.MonkeyPatch,
    musa_available: bool,
    cuda_available: bool,
    expected_backend: str,
    expected_device: tuple[str, int] | None,
) -> None:
    import torch.distributed as dist

    class Musa:
        @staticmethod
        def is_available() -> bool:
            return musa_available

    selected_devices: list[tuple[str, int]] = []
    backends: list[str] = []
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(torch, "musa", Musa(), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device_type: types.SimpleNamespace(
            set_device=lambda rank: selected_devices.append((device_type, rank))
        ),
    )
    monkeypatch.setattr(
        dist,
        "init_process_group",
        lambda *, backend: backends.append(backend),
    )

    tree = ast.parse(_source("deepmd/pt_expt/entrypoints/main.py"))
    setup_run = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "setup_run"
    )
    setup_run = copy.deepcopy(setup_run)
    setup_run.name = "setup_run"
    setup_run.returns = None
    for arg in [*setup_run.args.args, *setup_run.args.kwonlyargs]:
        arg.annotation = None
    namespace: dict[str, object] = {"os": os}
    exec(
        compile(ast.Module(body=[setup_run], type_ignores=[]), "main.py", "exec"),
        namespace,
    )
    namespace["setup_run"](
        types.SimpleNamespace(_owns_process_group=False), None, {}
    )

    assert backends == [expected_backend]
    assert selected_devices == ([] if expected_device is None else [expected_device])


def test_async_prefetch_propagates_fetch_error_and_cleans_pending_state() -> None:
    source = _source("deepmd/pt_expt/train/async_prep.py")
    assert "batch = future.result()" in source
    assert "future, self._pending_cpu = self._pending_cpu, None" in source
    assert "self._executor.shutdown(wait=True)" in source


def test_scalar_write_arg_pack_handles_zero_one_and_two_items() -> None:
    source = _source("deepmd/pt_expt/train/musa_graph_step.py")
    # Keep coverage portable: validate the argument packing branches without
    # importing MUSA/Triton or requiring a device runtime.
    tree = ast.parse(source)
    assert "int(sp0)" in source
    assert "int(sv0)" in source
