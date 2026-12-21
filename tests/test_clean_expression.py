from types import SimpleNamespace

import anndata as ad
import numpy as np
import torch

from dynast.data.graph import build_graph
from dynast.eval.loto import _interp_lognorm_expr_profile
from dynast.cli.collect_sim_results import parse_stem
from dynast.cli.run_sim import SETTINGS
from dynast.utils.expression import normalize_log1p


def test_normalize_log1p_matches_cellwise_definition():
    matrix = np.array([[1.0, 3.0], [0.0, 0.0]], dtype=np.float32)
    expected = np.array([
        [np.log1p(2500.0), np.log1p(7500.0)],
        [0.0, 0.0],
    ], dtype=np.float32)
    np.testing.assert_allclose(normalize_log1p(matrix), expected, rtol=1e-6)


def test_build_graph_carries_clean_mu_in_cell_order():
    counts = np.array([[1, 0], [0, 2], [3, 1]], dtype=np.float32)
    clean = counts + np.array([0.1, 0.2], dtype=np.float32)
    a = ad.AnnData(X=counts)
    a.layers["mu_true"] = clean
    a.obsm["spatial"] = np.arange(9, dtype=np.float32).reshape(3, 3)
    a.obs["time_idx"] = 0
    a.obs["time"] = 0.0
    a.obs["domain"] = [0, 1, 0]

    graph = build_graph(a, k=1)

    assert graph.mu_clean is not None
    np.testing.assert_allclose(graph.mu_clean.numpy(), clean)


def test_lognorm_baseline_normalizes_before_interpolating():
    graphs = {
        0: SimpleNamespace(
            expr=torch.tensor([[1.0, 99.0], [2.0, 98.0]]),
            domain=torch.tensor([0, 0]),
        ),
        2: SimpleNamespace(
            expr=torch.tensor([[99.0, 1.0], [98.0, 2.0]]),
            domain=torch.tensor([0, 0]),
        ),
    }
    got = _interp_lognorm_expr_profile(
        graphs, [0, 2], 1, np.array([0.0, 1.0, 2.0]), 1)
    expected = 0.5 * (
        normalize_log1p(graphs[0].expr.numpy()).mean(axis=0)
        + normalize_log1p(graphs[2].expr.numpy()).mean(axis=0)
    )
    np.testing.assert_allclose(got[0], expected, rtol=1e-6)


def test_collect_result_stem_ignores_experiment_prefix():
    from pathlib import Path

    assert parse_stem(Path("clean_corr_vdp_shear_interp.json")) == (
        "corr_vdp", "shear", "interp")


def test_sine_rotation_supplement_matches_correspondence_base():
    cfg = SETTINGS["corr_sine_rot"]
    assert cfg["dynamics_type"] == "nl_sine"
    assert cfg["flow_type"] == "rotation+growth"
    assert cfg["omega"] == 0.25
    assert cfg["growth"] == 0.12
    assert cfg["cell_correspondence"] is True
    assert cfg["spatial_expr_mode"] == "gradient"
    assert cfg["spatial_grad_scale"] == 100.0
