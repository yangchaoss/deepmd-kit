# SPDX-License-Identifier: LGPL-3.0-or-later

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from deepmd.pt_expt.kernels import utils
from deepmd.pt_expt.kernels.dpa4c import graph_compress


def test_dpa4c_graph_compress_schemas_and_privateuse1_fake_registration(monkeypatch):
    monkeypatch.setattr(
        "deepmd.pt_expt.kernels.utils.backend_device_type", lambda: "privateuseone"
    )
    monkeypatch.setitem(utils._DISPATCH_KEYS, "privateuseone", "PrivateUse1")
    graph_compress.ensure_schemas()
    graph_compress.ensure_schemas()
    assert not graph_compress.op_available(spin=False)

    library = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    library.impl("dpa4c_graph_compress", lambda *args: (args[0], args[0]))
    library.impl("dpa4c_graph_compress_backward", lambda *args: (args[0],) * 4)
    graph_compress.ensure_registered()
    assert graph_compress.op_available(spin=False)

    with FakeTensorMode() as mode:
        tensors = [mode.from_tensor(torch.empty(2, 2)) for _ in range(22)]
        tensors[5] = mode.from_tensor(torch.empty(3, dtype=torch.int32))
        tensors[11] = mode.from_tensor(torch.empty(1, 8))
        tensors[18] = mode.from_tensor(torch.empty(0))
        descriptor, state = torch.ops.deepmd.dpa4c_graph_compress(
            *tensors, False, 2, 0.1, 5.0, 6.0, 1e-6, 1e-8, 0.0, 0.0
        )
    assert descriptor.shape == (3, 32)
    assert state.shape[0] == 3
