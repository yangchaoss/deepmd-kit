# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch runtime bindings for DPA4 initial embeddings."""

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
from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    EnvironmentInitialEmbedding as EnvironmentInitialEmbeddingDP,
    GeometricInitialEmbedding as GeometricInitialEmbeddingDP,
)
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
)

from .edge_cache import (
    cached_edge_csr,
)


@torch_module
class GeometricInitialEmbedding(GeometricInitialEmbeddingDP):
    """Geometric initial embedding with an optional fused CUDA scatter."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # === Fused message-and-scatter operator ===
        # The reference composition materializes the per-edge message, an
        # (E, D-1, C) tensor that dominates the cost of this module. The fused
        # operator keeps it in registers and reduces through the destination CSR.
        self._cuda_scatter = False
        self._native_scatter = False
        # ``None`` keeps the runtime device dispatch; the
        # freeze pins it to the AOTI target because tracing always runs on CPU.
        self._force_fused_scatter: bool | None = None
        if (
            cuda_infer_level() >= 1
            and get_xp_precision(torch, self.precision) is torch.float32
        ):
            from deepmd.pt_expt.kernels.cuda.dpa4.zonal_scatter import (
                op_available,
                supported,
            )

            self._cuda_scatter = op_available() and supported(
                self.lmax, self.ebed_dim - 1, self.channels
            )
        dev = backend_device_type()
        if (
            not self._cuda_scatter
            and (native_infer_level() >= 1 or native_train_enabled())
            and get_xp_precision(torch, self.precision) is torch.float32
            and operator_available("dpa4_zonal_scatter")
            and native_op_allowed(
                dev,
                "dpa4_zonal_scatter",
                lmax=self.lmax,
                n_row=self.ebed_dim - 1,
                channels=self.channels,
            )
        ):
            self._native_scatter = True

    def _can_fuse_scatter(self, zonal_coupling: torch.Tensor) -> bool:
        """Return whether the fused scatter serves the runtime or trace target."""
        target_is_non_cpu = (
            zonal_coupling.device.type != "cpu"
            if self._force_fused_scatter is None
            else self._force_fused_scatter
        )
        if not target_is_non_cpu:
            return False
        if self._cuda_scatter and not self.training:
            return True
        if self._native_scatter and (not self.training or native_train_enabled()):
            return True
        return False

    def forward_fused_scatter(
        self,
        n_nodes: int | torch.SymInt,
        edge_cache: Any,
        radial_feat: torch.Tensor,
        zonal_coupling: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build and reduce the geometric message with the fused CUDA operator.

        Parameters
        ----------
        n_nodes : int or torch.SymInt
            Number of nodes (nf * nloc).
        edge_cache : EdgeCache
            Per-edge cache supplying the destination endpoint, its CSR view and
            the smooth degree normalization.
        radial_feat : torch.Tensor
            Per-edge radial features with shape (E, lmax, C) for degrees
            1 to lmax.
        zonal_coupling : torch.Tensor
            Zonal coupling with shape (E, D-1).

        Returns
        -------
        torch.Tensor
            Initial features to add with shape (N, D, C), with l=0 zero.
        """
        if self._native_scatter and not self._cuda_scatter:
            from deepmd.pt_expt.kernels.dpa4_native import (
                dpa4_zonal_scatter as scatter_fn,
            )
        else:
            from deepmd.pt_expt.kernels.cuda.dpa4.zonal_scatter import (
                zonal_scatter as scatter_fn,
            )

        # === Step 1. Destination CSR, shared with every other edge consumer ===
        order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)

        # === Step 2. Fused message build, reduction, padding and normalization ===
        # The operator emits the packed node layout already normalized, so the
        # scalar row and the degree scaling cost no extra pass. The scaling is
        # differentiated: the smooth degree is a sum over the cutoff envelope
        # and carries a gradient back to the geometry.
        return scatter_fn(
            zonal_coupling.contiguous(),
            radial_feat.contiguous(),
            edge_cache.dst,
            order,
            row_ptr,
            edge_cache.inv_sqrt_deg.reshape(-1),
            n_nodes,
        )  # (N, D, C)


@torch_module
class EnvironmentInitialEmbedding(EnvironmentInitialEmbeddingDP):
    """Environment initial embedding with fused MUSA CSR outer-product scatter."""

    def _aggregate_outer_graph(
        self,
        r_tilde: torch.Tensor,
        g: torch.Tensor,
        edge_cache: Any,
        n_nodes: int | torch.SymInt,
    ) -> torch.Tensor:
        if (
            self.spin_flags is None
            and edge_cache.edge_mask is None
            and r_tilde.device.type == "musa"
            and r_tilde.dtype == torch.float32
            and g.dtype == torch.float32
        ):
            try:
                from deepmd_musa_ext.sezm.env_outer_agg import ensure_registered

                ensure_registered()
                order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)
                return torch.ops.deepmd.sezm_env_outer_agg(
                    r_tilde, g, edge_cache.dst, order, row_ptr, n_nodes
                )
            except Exception:
                pass
        return super()._aggregate_outer_graph(r_tilde, g, edge_cache, n_nodes)
