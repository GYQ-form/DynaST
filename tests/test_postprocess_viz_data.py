import numpy as np

from dynast.data.h5ad_io import prediction_arrays_to_adata
from dynast.cli.postprocess_viz_data import (
    filter_common_domains,
    scale_model_coords_to_truth,
)


def test_prediction_arrays_accept_source_specific_domain_keys():
    arrays = {
        "gene_names": np.array(["g0", "g1"], dtype=object),
        "domain_names": np.array(["A", "B"], dtype=object),
        "X_true": np.zeros((2, 3), dtype=np.float32),
        "x_true": np.ones((2, 2), dtype=np.float32),
        "domain_true": np.array([0, 1]),
        "X_pred": np.ones((1, 3), dtype=np.float32),
        "x_hat": np.ones((1, 2), dtype=np.float32) * 2,
        "domain_model": np.array([0]),
        "X_lin": np.ones((3, 3), dtype=np.float32) * 3,
        "x_lin": np.ones((3, 2), dtype=np.float32) * 4,
        "domain_baseline": np.array([0, 1, 1]),
    }

    adata = prediction_arrays_to_adata(arrays)

    assert adata.shape == (6, 2)
    assert list(adata.obs["source"].astype(str)) == [
        "truth", "truth", "model", "baseline", "baseline", "baseline"
    ]
    assert list(adata.obs["domain"].astype(str)) == ["A", "B", "A", "A", "B", "B"]


def test_postprocess_filters_truth_model_and_scales_model_only():
    arrays = {
        "gene_names": np.array(["g0"], dtype=object),
        "domain_names": np.array(["A", "B", "C"], dtype=object),
        "X_true": np.array([[0, 0, 0], [2, 4, 8], [9, 9, 9]], dtype=np.float32),
        "x_true": np.ones((3, 1), dtype=np.float32),
        "domain_true": np.array([0, 1, 2]),
        "X_pred": np.array([[10, 10, 10], [11, 12, 14], [20, 20, 20]], dtype=np.float32),
        "x_hat": np.ones((3, 1), dtype=np.float32),
        "domain_model": np.array([0, 1, 1]),
        "X_lin": np.array([[5, 5, 5], [6, 7, 8]], dtype=np.float32),
        "x_lin": np.ones((2, 1), dtype=np.float32),
        "domain_baseline": np.array([0, 2]),
    }
    adata = prediction_arrays_to_adata(arrays)
    baseline_before = np.asarray(
        adata.obsm["spatial"][adata.obs["source"].astype(str).to_numpy() == "baseline"])

    filtered, info = filter_common_domains(adata)
    scaled, scale_info = scale_model_coords_to_truth(filtered)
    source = scaled.obs["source"].astype(str).to_numpy()
    domain = scaled.obs["domain"].astype(str).to_numpy()

    assert set(domain[source == "truth"]) == {"A", "B"}
    assert set(domain[source == "model"]) == {"A", "B"}
    assert set(domain[source == "baseline"]) == {"A", "C"}
    assert info["dropped_truth_domains"] == ["C"]

    truth = scaled.obsm["spatial"][source == "truth"]
    model = scaled.obsm["spatial"][source == "model"]
    baseline = scaled.obsm["spatial"][source == "baseline"]
    assert np.allclose(truth, np.array([[0, 0, 0], [2, 4, 8]], dtype=np.float32))
    assert np.allclose(baseline, baseline_before)
    assert np.allclose(model.min(axis=0), truth.min(axis=0))
    assert np.allclose(model.max(axis=0), truth.max(axis=0))
    assert scale_info["model_range_after"] == [2.0, 4.0, 8.0]
