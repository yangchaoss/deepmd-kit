# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 accelerated descriptor bindings accept non-CPU device types."""

import importlib
from types import SimpleNamespace

import torch

from deepmd.pt_expt.descriptor.dpa4_nn import activation, embedding, so2, wignerd


def _module(cls):
    instance = cls.__new__(cls)
    torch.nn.Module.__init__(instance)
    return instance


def test_embedding_scatter_accepts_any_non_cpu_device() -> None:
    module = SimpleNamespace(
        _force_fused_scatter=None, _cuda_scatter=True, training=False
    )
    cpu = torch.empty(1)
    non_cpu = torch.empty(1, device="meta")

    assert not embedding.GeometricInitialEmbedding._can_fuse_scatter(module, cpu)
    assert embedding.GeometricInitialEmbedding._can_fuse_scatter(module, non_cpu)


def test_gated_activation_uses_non_cpu_binding(monkeypatch) -> None:
    module = _module(activation.GatedActivation)
    module._fused_gated_act = lambda x, *args: x
    module.triton_train_level = 1
    module.triton_infer_level = 1
    module.channels = 2
    module.n_focus = 2
    module.lmax = 1
    module.gate_linear = SimpleNamespace(
        weight=torch.empty(2, 2, 2, device="meta")
    )
    fallback = object()
    monkeypatch.setattr(
        activation.GatedActivationDP,
        "call",
        lambda self, x, gate=None: fallback,
    )

    assert module.call(torch.empty(2, 3, 2, 2)) is fallback
    non_cpu = torch.empty(2, 3, 2, 2, device="meta")
    assert module.call(non_cpu).shape == non_cpu.shape


def test_wignerd_monomial_paths_accept_non_cpu_device(monkeypatch) -> None:
    module = _module(wignerd.WignerDCalculator)
    module.eval()
    module._monomial_exponents_flat = {"exp_l3": [1, 0, 0, 0], "exp_l2": [1, 0, 0, 0]}
    module._use_cutile_monomials = False
    module._use_triton_monomials = True
    module._kernel_on = lambda name, tensor: torch.empty(
        35, 25, dtype=tensor.dtype, device=tensor.device
    )
    super_calls = []
    fallback_m = torch.zeros(3, 25)
    fallback_l2 = torch.zeros(3, 5, 5)
    monkeypatch.setattr(
        wignerd.WignerDCalculatorDP,
        "_monomial_matrix",
        lambda self, edge, name, power: (super_calls.append(("m", edge.device.type)), fallback_m)[1],
    )
    monkeypatch.setattr(
        wignerd.WignerDCalculatorDP,
        "_compute_l2_block",
        lambda self, edge: (super_calls.append(("l2", edge.device.type)), fallback_l2)[1],
    )
    monomial_module = importlib.import_module(
        "deepmd.pt_expt.kernels.triton.sezm.wigner_monomials"
    )
    calls = []

    def monomials(edge, exponents, max_power):
        calls.append((edge.device.type, max_power))
        n_monomials = 35 if max_power == 4 else (max_power + 1) ** 2
        return torch.empty(edge.shape[0], n_monomials, device=edge.device)

    monkeypatch.setattr(monomial_module, "wigner_monomials", monomials)
    edge = torch.empty(3, 4, device="meta")

    assert module._monomial_matrix(edge, "exp_l3", 3).shape == (3, 16)
    assert module._compute_l2_block(edge).shape == (3, 5, 5)
    assert calls == [("meta", 3), ("meta", 4)]
    assert module._monomial_matrix(torch.empty(3, 4), "exp_l3", 3) is fallback_m
    assert module._compute_l2_block(torch.empty(3, 4)) is fallback_l2
    assert super_calls == [("m", "cpu"), ("l2", "cpu")]


def test_attention_softmax_uses_non_cpu_binding(monkeypatch) -> None:
    module = _module(so2.SO2Convolution)
    module._segment_softmax_fn = lambda logits, *args: torch.empty(
        logits.shape[0], logits.shape[1], device=logits.device
    )
    module.adamw_attn_z_bias_raw = torch.zeros(2, device="meta")
    module.attn_n_focus = 2
    module.n_atten_head = 1
    module.eps = 1e-5
    fallback = object()
    monkeypatch.setattr(so2, "_active_triton_level", lambda self: 1)
    monkeypatch.setattr(
        so2,
        "cached_edge_csr",
        lambda cache, name, nodes: (
            torch.empty(2, dtype=torch.long, device=cache.dst.device),
            torch.empty(nodes + 1, dtype=torch.long, device=cache.dst.device),
        ),
    )
    monkeypatch.setattr(
        so2.SO2ConvolutionDP,
        "_attention_softmax",
        lambda self, logits, cache, nodes: fallback,
    )
    cpu_cache = SimpleNamespace(edge_env=torch.empty(2), dst=torch.empty(2, dtype=torch.long))
    cpu = torch.empty(2, 2)
    assert module._attention_softmax(cpu, cpu_cache, 3) is fallback

    non_cpu_cache = SimpleNamespace(
        edge_env=torch.empty(2, device="meta"),
        dst=torch.empty(2, dtype=torch.long, device="meta"),
    )
    non_cpu = torch.empty(2, 2, device="meta")
    assert module._attention_softmax(non_cpu, non_cpu_cache, 3).shape == (2, 2, 1)
