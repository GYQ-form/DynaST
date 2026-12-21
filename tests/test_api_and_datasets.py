"""Tests for the high-level DynaST API, datasets registry, and contrib helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import dynast
from dynast.contrib.hair_follicle import (
    compute_intracompartment_depth_quintile_profiles,
    label_window,
    temporal_centroid,
)
from dynast.contrib.spac_seq import (
    compute_half_amplitude_windows,
    niche_label,
    score_programs,
    threshold_activation_intervals,
)
from dynast.data.simulate import SimConfig, simulate_4d_st


def _tiny_sim_adatas():
    cfg = SimConfig(T=3, n_cells_per_t=60, G=24, n_domains=2, seed=42)
    adatas = simulate_4d_st(cfg)
    for a in adatas:
        a.obs["domain"] = [f"D{int(d)}" for d in a.obs["domain"]]
    return adatas, [float(t) for t in cfg.time_points]


def test_version_and_exports():
    assert dynast.__version__ == "0.1.0"
    assert hasattr(dynast, "DynaST")
    assert hasattr(dynast, "DynaSTConfig")
    assert hasattr(dynast, "datasets")


def test_datasets_registry():
    df = dynast.datasets.list_datasets()
    assert set(df["key"]) == {"simulation", "drosophila", "hair_follicle", "spac_seq"}
    assert len(df) == 4


def test_api_fit_predict_save_load(tmp_path):
    adatas, times = _tiny_sim_adatas()
    model = dynast.DynaST(
        d_latent=8,
        hidden=32,
        depth=1,
        dom_emb_dim=4,
        pre_epochs=3,
        dyn_epochs=3,
        pre_batch_size=32,
        loss_n_cap=32,
        seed=0,
    )
    model.fit(adatas, time_points=times, device="cpu", verbose=False)

    # Single query returns AnnData
    pred_one = model.predict(0.5)
    assert pred_one.n_obs == adatas[0].n_obs
    assert pred_one.n_vars == adatas[0].n_vars
    assert pred_one.obsm["spatial"].shape == (adatas[0].n_obs, 3)
    assert "log1p_norm" in pred_one.layers
    assert np.isfinite(pred_one.X).all()

    # Sequence query returns list of AnnData frames
    preds = model.predict([0.25, 1.5])
    assert isinstance(preds, list) and len(preds) == 2

    # Save & reload roundtrip
    ckpt_dir = tmp_path / "ckpt"
    model.save(ckpt_dir)
    reloaded = dynast.DynaST.load(ckpt_dir, device="cpu")
    pred_reload = reloaded.predict(0.5)
    assert pred_reload.shape == pred_one.shape
    np.testing.assert_allclose(pred_reload.obsm["spatial"], pred_one.obsm["spatial"], rtol=1e-4, atol=1e-4)


def test_hair_follicle_helpers():
    assert label_window(0.10) == "S0"
    assert label_window(0.20) == "G1"
    assert label_window(0.95) == "S4"
    assert label_window(0.01) == "outside"

    t = np.array([0.0, 0.5, 1.0])
    assert abs(temporal_centroid(np.array([0.0, 0.0, 1.0]), t) - 1.0) < 1e-6

    rng = np.random.default_rng(0)
    recs = [
        {
            "mouse": f"WT{m}",
            "hf": f"HF{m}",
            "structure": np.array(["Upper_bulge"] * 20),
            "genes": ["Col17a1", "Lhx2"],
            "counts": rng.integers(0, 10, size=(20, 2)).astype(np.float32),
            "xyz": np.column_stack([rng.normal(size=20), rng.normal(size=20), np.linspace(0, 100, 20)]),
        }
        for m in (1, 2)
    ]
    prof = compute_intracompartment_depth_quintile_profiles(
        recs, structures=("Upper_bulge",), genes=("Col17a1", "Lhx2"), min_cells=10
    )
    assert set(prof["quintile"]) == {0, 1, 2, 3, 4}
    assert set(prof["gene"]) == {"Col17a1", "Lhx2"}
    assert list(prof.columns) == [
        "source", "structure", "quintile", "depth_center", "gene", "mean_expr", "sem_mouse"
    ]


def test_spac_seq_helpers():
    assert "antigen presentation" in niche_label(3).lower()
    t = np.array([4.0, 5.0, 6.0, 7.0])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    ivs = threshold_activation_intervals(t, y, threshold=0.5)
    assert len(ivs) == 1
    assert ivs[0][0] == pytest.approx(4.5, abs=1e-6)
    assert ivs[0][1] == pytest.approx(6.5, abs=1e-6)

    df = pd.DataFrame(
        {
            "niche": ["N4"] * 4,
            "program": ["GP1"] * 4,
            "time_day": t,
            "score": y,
        }
    )
    win = compute_half_amplitude_windows(df)
    assert win.loc[0, "active_duration_days"] == pytest.approx(2.0, abs=1e-6)

    loadings = pd.DataFrame({"gene": ["A", "B"], "GP1": [1.0, 0.0], "GP2": [0.0, 1.0]})
    scored = score_programs(np.array([[2.0, 5.0]]), ["A", "B"], loadings)
    assert scored.loc[0, "GP1"] == pytest.approx(2.0)
    assert scored.loc[0, "GP2"] == pytest.approx(5.0)
