import numpy as np
import scipy.sparse as sp

from dynast.analysis.temporal_dynamics import (
    baseline_lognorm_curve,
    normalize_log_matrix,
)


def test_normalize_log_matrix_matches_scanpy_dense():
    import anndata as ad
    import scanpy as sc

    X = np.array([
        [0.0, 2.0, 3.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [4.0, 1.0, 5.0],
    ], dtype=np.float32)
    expected = ad.AnnData(X=X.copy())
    sc.pp.normalize_total(expected, target_sum=1e4)
    sc.pp.log1p(expected)

    got = normalize_log_matrix(X, target_sum=1e4)
    np.testing.assert_allclose(got, expected.X, rtol=1e-5, atol=1e-6)


def test_normalize_log_matrix_matches_scanpy_sparse():
    import anndata as ad
    import scanpy as sc

    X = sp.csr_matrix(np.array([
        [0.0, 2.0, 3.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [4.0, 1.0, 5.0],
    ], dtype=np.float32))
    expected = ad.AnnData(X=X.copy())
    sc.pp.normalize_total(expected, target_sum=1e4)
    sc.pp.log1p(expected)
    exp = expected.X.toarray() if hasattr(expected.X, "toarray") else expected.X

    got = normalize_log_matrix(X, target_sum=1e4)
    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-6)


def test_baseline_lognorm_curve_interpolates_in_lognorm_space(tmp_path):
    import anndata as ad
    import json
    import pandas as pd

    genes = ["g0", "g1"]
    rows = []
    # Baseline source has one cell per frame; model is present but irrelevant.
    for hour, g0_count in [(15.0, 1.0), (16.0, 50.0), (17.0, 100.0)]:
        X = np.array([
            [0.0, 1.0],
            [g0_count, 100.0 - g0_count],
        ], dtype=np.float32)
        obs = pd.DataFrame({
            "source": pd.Categorical(["model", "baseline"]),
            "domain": pd.Categorical(["d0", "d0"]),
        })
        a = ad.AnnData(X=X, obs=obs)
        a.var_names = genes
        a.obsm["spatial"] = np.zeros((2, 3), dtype=np.float32)
        path = tmp_path / f"dense_t{hour:05.1f}h.h5ad"
        a.write_h5ad(path)
        rows.append({"hour": hour, "path": str(path)})
    with open(tmp_path / "manifest.json", "w") as f:
        json.dump({"times": rows, "genes": genes}, f)

    curve = baseline_lognorm_curve(
        tmp_path, "g0", obs_hours=(15.0, 17.0), target_sum=1e4)
    v15 = np.log1p(1.0 / 100.0 * 1e4)
    v17 = np.log1p(100.0 / 100.0 * 1e4)
    expected_mid = 0.5 * (v15 + v17)
    got_mid = float(curve.loc[curve["hour"] == 16.0, "value"].iloc[0])
    np.testing.assert_allclose(got_mid, expected_mid, rtol=1e-6)
