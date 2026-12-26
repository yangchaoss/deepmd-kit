# SPDX-License-Identifier: LGPL-3.0-or-later
"""pt_expt DPA4 grid nets with the optional fused pair projections."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import S2GridNet as S2GridNetDP
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import SO3GridNet as SO3GridNetDP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
    cuda_infer_level,
    native_infer_level,
    native_op_allowed,
    native_train_enabled,
    operator_available,
    triton_train_level,
)


def _native_grid_pair_train(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    n_frames: int,
) -> torch.Tensor:
    from deepmd.pt_expt.kernels.dpa4_native import (
        dpa4_grid_pair,
    )

    n_batch, coeff_dim, n_focus, flat_c = left.shape
    c_wide = flat_c // n_frames
    flat_p = coeff_dim * n_frames
    out = dpa4_grid_pair(
        left.reshape(n_batch, flat_p, c_wide),
        right.reshape(n_batch, flat_p, c_wide),
        to_grid,
        from_grid,
    )
    return out.reshape(n_batch, coeff_dim, n_focus, flat_c)


def _bind_grid_pair(module: Any) -> None:
    """Bind the fused coefficient-grid pair operators that serve the layout.

    The inference operator (CUDA, register-resident walk) and the training
    operator (Triton tensor-core sandwich with analytic first and second
    order) are independent bindings; ``_pair_grid`` dispatches on the
    training mode. The training binding follows the measured crossover:
    below 75 slots the dense section is small and the operator's dispatch
    chain costs more than its kernels save on the host-bound
    configurations, so the narrow grids stay with the compiler.
    """
    if module.projector.to_grid_mat.dtype is not torch.float32:
        return
    slots = int(module.projector.to_grid_mat.shape[1])
    if cuda_infer_level() >= 1:
        from deepmd.pt_expt.kernels.cuda.dpa4.grid_pair import (
            SUPPORTED_SLOTS,
            grid_pair,
            op_available,
        )

        if op_available() and slots in SUPPORTED_SLOTS:
            module._grid_pair_fn = grid_pair
    if triton_train_level() >= 1 and slots >= 75:
        from deepmd.pt_expt.kernels.triton.sezm.grid_pair import (
            GRID_PAIR_TRITON_AVAILABLE,
            grid_pair_train,
        )

        if GRID_PAIR_TRITON_AVAILABLE:
            module._grid_pair_train_fn = grid_pair_train

    dev = backend_device_type()
    if (
        module._grid_pair_fn is None
        and native_infer_level() >= 1
        and operator_available("dpa4_grid_pair")
        and native_op_allowed(
            dev,
            "dpa4_grid_pair",
            slots=slots,
            n_frames=module.n_frames,
            training=False,
        )
    ):
        from deepmd.pt_expt.kernels.dpa4_native import (
            dpa4_grid_pair,
        )

        module._grid_pair_fn = dpa4_grid_pair

    if (
        module._grid_pair_train_fn is None
        and native_train_enabled()
        and operator_available("dpa4_grid_pair")
        and native_op_allowed(
            dev,
            "dpa4_grid_pair",
            slots=slots,
            n_frames=module.n_frames,
            training=True,
        )
    ):
        module._grid_pair_train_fn = _native_grid_pair_train


@torch_module
class S2GridNet(S2GridNetDP):
    """S2 grid net with an opt-in fused CUDA pair projection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _bind_grid_pair(self)


@torch_module
class SO3GridNet(SO3GridNetDP):
    """SO(3) grid net with an opt-in fused CUDA pair projection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _bind_grid_pair(self)

    def _apply_scalar_path(
        self,
        coeff: Any,
        scalar_pair: Any,
        *,
        compact_scalar: bool,
    ) -> Any:
        if (
            not compact_scalar
            and torch.is_tensor(coeff)
            and coeff.device.type == "musa"
            and coeff.dtype == torch.float32
            and coeff.shape[2] == 1
        ):
            try:
                from deepmd_musa_ext.triton_scalar_path import fused_scalar_path

                scalar_out = self.scalar_act(scalar_pair)
                scalar_gate = torch.sigmoid(self.scalar_gate(scalar_pair))
                return fused_scalar_path(
                    coeff,
                    scalar_gate,
                    scalar_out,
                    self.n_frames,
                    self.channels,
                    self.frame_zero_index,
                )
            except ImportError:
                pass
        return super()._apply_scalar_path(
            coeff, scalar_pair, compact_scalar=compact_scalar
        )
