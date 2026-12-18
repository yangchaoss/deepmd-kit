# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C graph edge dtype follows the model and public interface precision."""

from types import SimpleNamespace
from unittest.mock import patch

import deepmd.dpmodel.descriptor.dpa4c as dpa4c_module
from deepmd.pt_expt.model.graph_lower import graph_edge_dtype


def _edge_dtype(model_precision: str, interface_precision: str, compress: bool) -> str:
    with patch.dict(
        dpa4c_module.PRECISION_DICT,
        {
            "default": interface_precision,
            model_precision: model_precision,
        },
    ):
        return dpa4c_module.DescrptDPA4C.graph_edge_dtype(
            SimpleNamespace(precision=model_precision, compress=compress)
        )


def test_uncompressed_float32_edges_match_float32_interface() -> None:
    assert _edge_dtype("float32", "float32", False) == "float32"


def test_uncompressed_float32_edges_keep_float64_interface() -> None:
    assert _edge_dtype("float32", "float64", False) == "float64"


def test_compressed_float32_edges_remain_float32() -> None:
    assert _edge_dtype("float32", "float64", True) == "float32"


def test_float64_model_keeps_float64_edges_on_float32_interface() -> None:
    assert _edge_dtype("float64", "float32", False) == "float64"


def test_graph_lower_uses_atomic_model_edge_dtype() -> None:
    model = SimpleNamespace(
        atomic_model=SimpleNamespace(graph_edge_dtype=lambda: "float32")
    )
    assert graph_edge_dtype(model, "graph") == "float32"
    assert graph_edge_dtype(model, "nlist") == "float64"
