# SPDX-License-Identifier: LGPL-3.0-or-later

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from deepmd.pt_expt.kernels import graph_fitting
from deepmd.pt_expt.kernels import utils


def test_graph_fitting_schemas_and_privateuse1_fake_registration(monkeypatch):
    monkeypatch.setattr(
        "deepmd.pt_expt.kernels.utils.backend_device_type", lambda: "privateuseone"
    )
    monkeypatch.setitem(utils._DISPATCH_KEYS, "privateuseone", "PrivateUse1")
    graph_fitting.ensure_schemas()
    graph_fitting.ensure_schemas()
    assert not graph_fitting.op_available()

    library = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    library.impl("graph_fitting", lambda *args: (args[0], args[0]))
    library.impl("graph_fitting_backward", lambda *args: args[0])
    library.impl("graph_fitting_energy_gradient", lambda *args: args[0])
    graph_fitting.ensure_registered()
    assert graph_fitting.op_available()

    with FakeTensorMode() as mode:
        x = mode.from_tensor(torch.empty(3, 4))
        atype = mode.from_tensor(torch.empty(3, dtype=torch.int32))
        weights = [mode.from_tensor(torch.empty(4, 1))]
        biases = [mode.from_tensor(torch.empty(1))]
        head = mode.from_tensor(torch.empty(1, 1))
        bias = mode.from_tensor(torch.empty(1))
        energy, saved = torch.ops.deepmd.graph_fitting(
            x, atype, weights, biases, [], head, bias, bias, 0
        )
    assert energy.shape == (3, 1)
    assert saved.shape[0] == 3
