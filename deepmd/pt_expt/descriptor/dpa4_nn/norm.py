# SPDX-License-Identifier: LGPL-3.0-or-later
"""pt_expt DPA4 normalization layers with optional native operator dispatch."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa4_nn.norm import (
    EquivariantRMSNorm as EquivariantRMSNormDP,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
    native_infer_level,
    native_op_allowed,
    native_train_enabled,
    operator_available,
)


@torch_module
class EquivariantRMSNorm(EquivariantRMSNormDP):
    """EquivariantRMSNorm with an opt-in native ``deepmd::dpa4_equiv_rmsnorm`` path."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._native_infer = native_infer_level() >= 1
        self._native_train = native_train_enabled()
        self._native_norm_fn = None
        dev = backend_device_type()
        if (
            (self._native_infer or self._native_train)
            and get_xp_precision(torch, self.precision) is torch.float32
            and operator_available("dpa4_equiv_rmsnorm_fwd")
            and native_op_allowed(
                dev,
                "dpa4_equiv_rmsnorm",
                lmax=self.lmax,
                channels=self.channels,
                n_focus=self.n_focus,
            )
        ):
            from deepmd.pt_expt.kernels.dpa4_native import (
                dpa4_equiv_rmsnorm,
            )

            self._native_norm_fn = dpa4_equiv_rmsnorm

    def call(self, x: Any) -> Any:
        active = self._native_train if self.training else self._native_infer
        if (
            self._native_norm_fn is not None
            and active
            and x.device.type != "cpu"
        ):
            in_dtype = x.dtype
            x_prec = x.to(get_xp_precision(torch, self.precision))
            out = self._native_norm_fn(
                x_prec,
                self.balance_weight,
                self.adam_scale,
                self.expand_index,
                self.bias,
                self.eps,
            )
            return out.to(in_dtype)
        return super().call(x)
