from types import SimpleNamespace

import numpy as np
import pandas as pd

from dynast.data.align_mouse_embryo import (
    E16_MEDIAN_Z_GAP_BINS,
    _orient_stage,
    _stage_z_values,
)
from dynast.data import real_mouse
from dynast.eval.shell_clip import build_shell, clip_to_shell
from dynast.cli.dense_inference import _raw_to_normalized_time
from reproducibility.fig4_mouse_embryo.mouse_bio_insights import (
    _best_lag_correlation,
    _interdomain_timing_table,
    _lognorm_linear_baseline,
)
from dynast.cli.run_real import _checkpoint_dir, _dataset_storage_name


def test_mouse_stage_z_values_keep_physical_scale():
    e16, mode = _stage_z_values("E16.5", list(range(1, 14)))
    early, early_mode = _stage_z_values("E12.5", [1, 2, 4, 5])

    assert mode == "physical_nonuniform"
    assert np.isclose(e16[6], 0.0)
    assert early_mode == "uniform_E16_median_physical_gap"
    assert np.allclose(np.diff(early), E16_MEDIAN_Z_GAP_BINS)


def test_aligned_e16_vocabulary_uses_counts_and_excludes_cavity(monkeypatch):
    annotations = np.asarray(
        ["Brain"] * 60 + ["Cavity"] * 70 + ["Testis"] * 49,
        dtype=object,
    )
    monkeypatch.setattr(
        real_mouse, "_aligned_payload",
        lambda stage: {"annotations": annotations},
    )

    assert real_mouse.e16_domain_vocabulary_aligned() == ["Brain"]
    assert real_mouse.e16_domain_vocabulary_aligned(
        include_cavity=True) == ["Brain", "Cavity"]
    assert real_mouse.e16_domain_vocabulary_aligned(
        min_cells=49) == ["Brain", "Testis"]


def test_aligned_union_vocabulary_counts_all_stages_and_excludes_cavity(monkeypatch):
    payloads = {
        stage: {"annotations": np.asarray(["Brain"] * 2, dtype=object)}
        for stage in real_mouse.STAGES
    }
    payloads[real_mouse.STAGES[0]] = {
        "annotations": np.asarray(
            ["Brain"] * 2 + ["Notochord"] * 3 + ["Cavity"] * 9,
            dtype=object),
    }
    monkeypatch.setattr(real_mouse, "_aligned_payload", lambda stage: payloads[stage])

    assert real_mouse.aligned_union_domain_vocabulary(min_cells=3) == [
        "Brain", "Notochord"]
    assert real_mouse.aligned_union_domain_vocabulary(
        min_cells=3, include_cavity=True) == ["Brain", "Cavity", "Notochord"]


def test_proportional_sample_preserves_large_domains_and_floor():
    annotations = np.asarray(["large"] * 600 + ["medium"] * 300 + ["tiny"] * 100)
    eligible = np.arange(len(annotations))
    selected = real_mouse._proportional_sample(
        annotations, eligible, 300, np.random.default_rng(0), floor=20)
    sampled = annotations[selected]

    assert len(selected) == 300
    assert len(np.unique(selected)) == 300
    assert all(np.sum(sampled == domain) >= 20
               for domain in ("large", "medium", "tiny"))
    assert abs(np.mean(sampled == "large") - 0.6) / 0.6 < 0.15

    constrained = real_mouse._proportional_sample(
        annotations, eligible, 10, np.random.default_rng(0), floor=120)
    assert len(constrained) == 10
    assert set(annotations[constrained]) == {"large", "medium", "tiny"}


def test_mouse_cache_signature_contains_variant_fields(tmp_path, monkeypatch):
    cache_root = tmp_path / "backward_full30k"
    cache_root.mkdir()
    monkeypatch.setattr(real_mouse, "cache_dir", lambda variant: cache_root)
    monkeypatch.setattr(real_mouse, "_extract_stage_sample", lambda *args, **kwargs: None)

    manifest = real_mouse._build_cache(
        genes=["Gene1"], domain_names=["Brain"],
        cache_cells_per_period=30000, seed=0, panel_signature={}, verbose=False,
        domain_vocab="aligned_full", sampling="proportional", sample_floor=120,
        cache_variant="backward_full30k",
    )

    signature = manifest["signature"]
    assert signature["cache_cells_per_period"] == 30000
    assert signature["domain_vocab"] == "aligned_full"
    assert signature["sampling"] == "proportional"
    assert signature["sample_floor"] == 120
    assert signature["include_cavity"] is False

    cavity_manifest = real_mouse._build_cache(
        genes=["Gene1"], domain_names=["Brain", "Cavity"],
        cache_cells_per_period=30000, seed=0, panel_signature={}, verbose=False,
        domain_vocab="aligned_full", sampling="proportional", sample_floor=120,
        include_cavity=True, cache_variant="backward_cavity_full30k",
    )
    assert cavity_manifest["signature"]["include_cavity"] is True


def test_mouse_landmarks_pin_both_axes():
    rng = np.random.default_rng(0)
    brain = rng.normal([4.0, 2.0, 0.0], [0.2, 0.1, 0.1], size=(100, 3))
    liver = rng.normal([-4.0, 0.0, 0.0], [0.2, 0.1, 0.1], size=(100, 3))
    heart = rng.normal([0.0, 4.0, 0.0], [0.2, 0.1, 0.1], size=(100, 3))
    coords = np.vstack([brain, liver, heart])
    annotations = np.repeat(["Brain", "Liver", "Heart"], 100)

    _, oriented = _orient_stage(coords, annotations)
    brain_center = oriented[annotations == "Brain"].mean(axis=0)
    liver_center = oriented[annotations == "Liver"].mean(axis=0)
    heart_center = oriented[annotations == "Heart"].mean(axis=0)

    assert brain_center[0] < liver_center[0]
    assert heart_center[1] < brain_center[1]


def test_shell_clip_reports_domain_removals():
    reference = np.asarray([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=float)
    predicted = np.asarray([[0, 0, 0], [2, 0, 0]], dtype=float)
    domains = np.asarray([0, 1])

    shell = build_shell(reference, method="hull")
    clipped, clipped_domains, keep, summary = clip_to_shell(
        predicted, domains, shell, domain_names=["inside", "outside"])

    assert keep.tolist() == [True, False]
    assert clipped.shape == (1, 3)
    assert clipped_domains.tolist() == [0]
    assert summary["removed_fraction"] == 0.5


def test_backward_raw_time_maps_to_increasing_ode_time():
    meta = {
        "time_points_raw": [16.5, 15.5, 14.5, 13.5, 12.5, 11.5, 10.5, 9.5],
        "time_points": np.linspace(0.0, 1.0, 8).tolist(),
    }
    mapped = _raw_to_normalized_time(meta, [16.5, 16.0, 15.5, 9.5])
    assert np.allclose(mapped, [0.0, 1 / 14, 1 / 7, 1.0])


def test_mouse_baseline_interpolates_lognorm_truth_means():
    ages = np.asarray([15.5, 16.0, 16.5])
    truth = np.full((3, 1, 1), np.nan, dtype=np.float32)
    truth[0, 0, 0] = 1.0
    truth[2, 0, 0] = 3.0

    baseline = _lognorm_linear_baseline(ages, truth)

    assert np.allclose(baseline[:, 0, 0], [1.0, 2.0, 3.0])


def test_mouse_default_checkpoint_uses_mouse_embryo_directory():
    args = SimpleNamespace(
        checkpoint_dir=None, dataset="mouse", tag="backward")

    checkpoint = _checkpoint_dir(args)

    assert checkpoint.parts[-4:] == (
        "real", "mouse_embryo", "results", "backward")


def test_mouse_prediction_arrays_use_mouse_embryo_directory():
    assert _dataset_storage_name("mouse") == "mouse_embryo"
    assert _dataset_storage_name("drosophila") == "drosophila"


def test_positive_lag_means_expression_leads_geometry():
    ages = np.arange(10, dtype=float) * 0.25
    expression = np.asarray([0.2, 1.1, -0.4, 0.8, 1.7,
                             -0.9, 0.3, 1.4, -0.2, 0.6])
    geometry = np.concatenate([[2.5], expression[:-1]])

    result = _best_lag_correlation(
        ages, geometry, ages, expression, step_days=0.25)

    assert result["best_lag_steps"] == 1
    assert result["best_lag_days"] == 0.25
    assert np.isclose(result["best_lag_corr"], 1.0)
    assert result["lag_interpretation"] == "expression change leads geometry"


def test_interdomain_timing_uses_truth_order_and_peak_delay():
    candidates = pd.DataFrame([
        {
            "domain": "Brain", "gene": "Mapt", "peak_rate_age": 11.0,
            "peak_rate": 1.0, "peak_rate_at_boundary": False,
            "anchor_pass": True, "n_truth_anchors": 4,
        },
        {
            "domain": "Spinal cord", "gene": "Mapt",
            "peak_rate_age": 12.0, "peak_rate": 0.7,
            "peak_rate_at_boundary": False, "anchor_pass": True,
            "n_truth_anchors": 4,
        },
    ])
    truth_centroids = np.full((4, 2, 3), np.nan)
    truth_centroids[:, 0, 0] = [0.20, 0.22, 0.21, 0.23]
    truth_centroids[:, 1, 0] = [0.80, 0.81, 0.83, 0.82]
    bounds = np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    table = _interdomain_timing_table(
        candidates, np.asarray(["Brain", "Spinal cord"]),
        truth_centroids, bounds,
        pairs=[("neural_ap", "Brain", "Spinal cord", ["Mapt"])])

    row = table.iloc[0]
    assert bool(row["timing_qc_pass"])
    assert row["timing_order"] == "Brain -> Spinal cord"
    assert row["peak_rate_delay_days"] == 1.0
    assert row["truth_x_order_consistency"] == 1.0
    assert 0.5 < row["relative_coord_per_day"] < 0.7
