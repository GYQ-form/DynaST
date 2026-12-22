import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from reproducibility.fig4_mouse_embryo.liver_erythroid_viz import (
    ADULT_GLOBINS,
    EMBRYONIC_GLOBINS,
    ERYTHROID_STAGES,
    GLOBIN_GENES,
    HB_GATE_GENES,
    MARKER_CAVEATS,
    _anchor_nrmse,
    _half_rise_age,
    _model_scaled,
    _zero_crossing,
    build_liver_erythroid_figures,
    load_liver_curves,
    plot_erythroid_maturation,
    plot_globin_six_genes,
    plot_globin_switch,
    rank_one_diagnostics,
)


ALL_STAGE_GENES = [
    gene for genes in ERYTHROID_STAGES.values() for gene in genes]
PANEL_GENES = list(dict.fromkeys(
    GLOBIN_GENES + ["Hba-a2", "Sox6", "Klf1", "Bcl11a"] + ALL_STAGE_GENES))


def _write_dense_fixture(root: Path, ages=(9.5, 10.5, 11.5, 12.5),
                         observed=(9.5, 10.5, 11.5, 12.5), n_cells=24):
    """Synthetic dense dir: rank-1 model plus heterogeneous truth in Liver."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    times = []
    n_genes = len(PANEL_GENES)
    embryonic_index = [PANEL_GENES.index(gene) for gene in EMBRYONIC_GLOBINS]
    adult_index = [PANEL_GENES.index(gene) for gene in ADULT_GLOBINS]
    for age in ages:
        span = (age - min(ages)) / max(max(ages) - min(ages), 1e-9)
        profile = np.full(n_genes, 4.0)
        # Embryonic globins fall, adult globins rise: switch crosses mid-range.
        profile[embryonic_index] = 90.0 * (1.0 - span) + 2.0
        profile[adult_index] = 90.0 * span + 2.0

        domains, sources, matrix = [], [], []
        for domain, size in (("Liver", n_cells), ("Brain", n_cells)):
            offset = 0.0 if domain == "Liver" else 1.5
            for source in ("model", "baseline", "truth"):
                if source == "truth" and not any(
                        np.isclose(age, value) for value in observed):
                    continue
                for cell in range(size):
                    if source == "truth":
                        # Half the truth cells are hemoglobin-high.
                        row = profile + offset + rng.normal(0.0, 1.0, n_genes)
                        if cell % 2 == 0:
                            row[embryonic_index + adult_index] *= 6.0
                        else:
                            row[embryonic_index + adult_index] *= 0.05
                    else:
                        # Rank-1: a per-cell library scalar times one profile.
                        scale = 1.0 + 0.35 * ((cell % 7) / 6.0)
                        row = (profile + offset) * scale
                        if source == "baseline":
                            row = row * 1.15
                    matrix.append(np.clip(row, 0.0, None))
                    domains.append(domain)
                    sources.append(source)
        frame = ad.AnnData(
            X=np.asarray(matrix, dtype=np.float32),
            obs=pd.DataFrame({
                "source": pd.Categorical(sources),
                "domain": pd.Categorical(domains),
            }),
            var=pd.DataFrame(index=PANEL_GENES))
        path = root / f"dense_t{age:06.1f}.h5ad"
        frame.write_h5ad(path)
        times.append({"time_raw": float(age), "path": str(path)})
    manifest = {
        "time_unit": "embryonic_day",
        "observed_ages": [float(value) for value in observed],
        "genes": PANEL_GENES,
        "domain_names": ["Liver", "Brain"],
        "times": times,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture(scope="module")
def dense_dir(tmp_path_factory):
    return _write_dense_fixture(tmp_path_factory.mktemp("dense"))


def test_zero_crossing_interpolates_and_reports_missing():
    assert _zero_crossing([1.0, 2.0], [-1.0, 1.0]) == pytest.approx(1.5)
    assert _zero_crossing([5.0, 6.0], [0.0, 3.0]) == pytest.approx(5.0)
    # Unsorted input is sorted by age before scanning for a sign change.
    assert _zero_crossing([2.0, 1.0], [1.0, -3.0]) == pytest.approx(1.75)
    # Never crosses zero.
    assert np.isnan(_zero_crossing([1.0, 2.0], [1.0, 2.0]))
    assert np.isnan(_zero_crossing([1.0, 2.0], [np.nan, np.nan]))


def test_anchor_nrmse_is_zero_when_prediction_matches_truth():
    rows = [
        {"age": age, "gene": "Hba-x", "source": source,
         "mean_log1p_cp10k": value}
        for age, value in zip([9.5, 10.5, 11.5], [3.0, 2.0, 1.0])
        for source, value in (("model", value), ("truth", value))
    ]
    assert _anchor_nrmse(pd.DataFrame(rows), "Hba-x") == pytest.approx(0.0)


def test_model_scaled_can_borrow_an_external_reference_range():
    reference = pd.DataFrame([
        {"age": 9.5, "gene": "Klf1", "source": "model",
         "mean_log1p_cp10k": 0.0},
        {"age": 10.5, "gene": "Klf1", "source": "model",
         "mean_log1p_cp10k": 10.0},
    ])
    gated = pd.DataFrame([
        {"age": 9.5, "gene": "Klf1", "source": "truth",
         "mean_log1p_cp10k": 5.0},
    ])
    borrowed = _model_scaled(gated, "Klf1", reference_frame=reference)
    assert borrowed["scaled"].tolist() == pytest.approx([0.5])
    # Without a reference the single row collapses to its own zero span.
    assert _model_scaled(gated, "Klf1")["scaled"].tolist() == pytest.approx([0.0])


def test_model_scaled_returns_nan_when_reference_is_all_nan():
    frame = pd.DataFrame([
        {"age": 9.5, "gene": "Gypa", "source": "model",
         "mean_log1p_cp10k": np.nan},
    ])
    assert _model_scaled(frame, "Gypa")["scaled"].isna().all()


def test_load_liver_curves_restricts_truth_to_observed_ages(dense_dir):
    curves = load_liver_curves(dense_dir, ["Hba-x", "Hbb-bs"])
    assert set(curves["source"]) == {"model", "baseline", "truth"}
    assert set(curves["domain"]) == {"Liver"}
    truth = curves[curves["source"] == "truth"]
    assert sorted(truth["age"].unique()) == [9.5, 10.5, 11.5, 12.5]
    assert curves["pseudobulk_cp10k"].gt(0).all()
    # Ungated curves keep every domain cell.
    assert curves["gated_fraction"].eq(1.0).all()


def test_load_liver_curves_rejects_genes_outside_the_panel(dense_dir):
    with pytest.raises(ValueError, match="missing from dense panel"):
        load_liver_curves(dense_dir, ["NotAGene"])


def test_gating_selects_a_truth_subset_but_never_splits_the_model(dense_dir):
    gated = load_liver_curves(
        dense_dir, ["Hba-x"], sources=("model", "truth"), gate_threshold=0.2)
    truth = gated[gated["source"] == "truth"]
    model = gated[gated["source"] == "model"]
    # Half the synthetic truth cells are hemoglobin-high.
    assert truth["gated_fraction"].between(0.3, 0.7).all()
    assert truth["n_cells"].lt(truth["n_domain_cells"]).all()
    # Rank-1 model output can only be kept whole or dropped whole.
    assert model["gated_fraction"].isin([0.0, 1.0]).all()


def test_rank_one_diagnostics_separates_model_from_truth(dense_dir):
    diagnostics = rank_one_diagnostics(dense_dir)
    model = diagnostics[diagnostics["source"] == "model"]
    truth = diagnostics[diagnostics["source"] == "truth"]
    assert not model.empty and not truth.empty
    assert model["sv1_variance_explained"].min() > 0.999999
    assert model["max_relative_sd_after_cp10k"].max() < 1e-6
    assert truth["median_relative_sd_after_cp10k"].min() > 1e-3


def test_globin_six_gene_panel_reports_both_classes(dense_dir, tmp_path):
    curves = load_liver_curves(dense_dir, GLOBIN_GENES)
    paths = plot_globin_six_genes(curves, tmp_path)
    assert Path(paths["png"]).exists() and Path(paths["svg"]).exists()
    summary = paths["summary"]
    assert list(summary["gene"]) == GLOBIN_GENES
    assert set(summary.loc[
        summary["globin_class"] == "embryonic", "gene"]) == set(EMBRYONIC_GLOBINS)
    assert summary["n_truth_ages"].eq(4).all()
    # Embryonic globins fall and adult globins rise in the fixture.
    embryonic = summary[summary["globin_class"] == "embryonic"]
    adult = summary[summary["globin_class"] == "adult"]
    assert embryonic["model_peak_age"].max() < adult["model_peak_age"].min()


def test_globin_switch_finds_a_crossing_inside_the_age_range(dense_dir, tmp_path):
    curves = load_liver_curves(dense_dir, GLOBIN_GENES + ["Klf1", "Sox6"])
    paths = plot_globin_switch(curves, tmp_path)
    assert Path(paths["png"]).exists()
    crossing = paths["switch_ages"]["model"]
    assert 9.5 < crossing < 12.5
    ratios = paths["ratios"]
    assert set(ratios["source"]) == {"model", "baseline", "truth"}
    model_ratio = ratios[ratios["source"] == "model"].sort_values("age")
    assert model_ratio["log2_adult_over_embryonic"].is_monotonic_increasing
    programs = paths["programs"]
    assert set(programs["globin_class"]) == {"embryonic", "adult"}


def test_erythroid_maturation_writes_stage_scores(dense_dir, tmp_path):
    curves = load_liver_curves(dense_dir, ALL_STAGE_GENES)
    paths = plot_erythroid_maturation(curves, tmp_path)
    assert Path(paths["png"]).exists()
    summary = paths["marker_summary"]
    assert set(summary["stage"]) == set(ERYTHROID_STAGES)
    assert len(summary) == len(ALL_STAGE_GENES)
    scores = paths["stage_scores"]
    assert set(scores["source"]) == {"model", "truth"}
    # Stage scores are computed twice: over all markers and over the subset
    # whose stage assignment survived the literature check.
    assert set(scores["marker_scope"]) == {"all", "core"}
    assert len(paths["model_stage_order"]) == len(ERYTHROID_STAGES)
    assert all(
        {"stage", "half_rise_age", "peak_age"} <= set(entry)
        for entry in paths["model_stage_order"])


def test_core_marker_scope_drops_the_caveated_markers(dense_dir, tmp_path):
    curves = load_liver_curves(dense_dir, ALL_STAGE_GENES)
    paths = plot_erythroid_maturation(curves, tmp_path, prefix="scoped")
    scores = paths["stage_scores"]
    for stage, genes in ERYTHROID_STAGES.items():
        core_expected = len([g for g in genes if g not in MARKER_CAVEATS])
        for scope, expected in (("all", len(genes)), ("core", core_expected)):
            counts = scores[
                (scores["stage"] == stage)
                & (scores["marker_scope"] == scope)
                & (scores["source"] == "model")]["n_markers"]
            assert counts.max() == expected
    # Every caveated marker is flagged in the per-marker table.
    summary = paths["marker_summary"]
    flagged = summary[summary["gene"].isin(MARKER_CAVEATS)]
    assert not flagged.empty
    assert flagged["stage_caveat"].ne("").all()
    assert summary[~summary["gene"].isin(MARKER_CAVEATS)]["stage_caveat"].eq(
        "").all()


def test_half_rise_age_orders_curves_that_share_a_peak():
    late = pd.DataFrame(
        {"age": [9.5, 10.5, 11.5, 12.5], "scaled": [0.0, 0.0, 0.2, 1.0]})
    early = pd.DataFrame(
        {"age": [9.5, 10.5, 11.5, 12.5], "scaled": [0.0, 0.8, 1.0, 1.0]})
    # Both peak at 1.0 but turn on at different times, so peak age cannot
    # separate them while half-rise age can.
    assert _half_rise_age(early, "scaled") < _half_rise_age(late, "scaled")
    # A flat curve has no half-rise point.
    flat = pd.DataFrame({"age": [9.5, 10.5], "scaled": [0.3, 0.3]})
    assert np.isnan(_half_rise_age(flat, "scaled"))
    assert np.isnan(_half_rise_age(flat.iloc[:0], "scaled"))


def test_gated_maturation_keeps_the_full_model_curve(dense_dir, tmp_path):
    ungated = load_liver_curves(dense_dir, ALL_STAGE_GENES)
    gated = load_liver_curves(
        dense_dir, ALL_STAGE_GENES, sources=("model", "truth"),
        gate_threshold=0.9)
    paths = plot_erythroid_maturation(
        gated, tmp_path, prefix="gated_model_source",
        reference_curves=ungated, model_curves=ungated)
    model = paths["stage_scores"].query("source == 'model'")
    # Gating a rank-1 model drops whole ages, so without model_curves the model
    # line would be truncated rather than subset.
    assert sorted(model["age"].unique()) == sorted(
        ungated["age"].unique().tolist())


def test_maturation_scaling_is_comparable_between_gated_and_ungated(
        dense_dir, tmp_path):
    ungated = load_liver_curves(dense_dir, ALL_STAGE_GENES)
    gated = load_liver_curves(
        dense_dir, ALL_STAGE_GENES, sources=("model", "truth"),
        gate_threshold=0.2)
    plain = plot_erythroid_maturation(ungated, tmp_path, prefix="plain")
    borrowed = plot_erythroid_maturation(
        gated, tmp_path, prefix="borrowed", reference_curves=ungated)
    model_plain = plain["stage_scores"].query("source == 'model'")
    model_borrowed = borrowed["stage_scores"].query("source == 'model'")
    merged = model_plain.merge(
        model_borrowed, on=["stage", "age"], suffixes=("_plain", "_borrowed"))
    assert not merged.empty
    # Model rows are identical under gating, so a shared reference must agree.
    np.testing.assert_allclose(
        merged["program_score_plain"], merged["program_score_borrowed"],
        rtol=1e-9, atol=1e-9)


def test_build_liver_erythroid_figures_writes_every_artifact(
        dense_dir, tmp_path):
    summary = build_liver_erythroid_figures(dense_dir, tmp_path)
    for key in ("globin_six_genes", "globin_switch", "erythroid_maturation",
                "erythroid_maturation_gated", "erythroid_gating"):
        assert Path(summary["figures"][key]["png"]).exists()
        assert Path(summary["figures"][key]["svg"]).exists()
    for path in summary["tables"].values():
        assert Path(path).exists()
    assert Path(summary["summary_path"]).exists()
    assert summary["genes_skipped_not_in_panel"] == []
    assert summary["gate_genes"] == HB_GATE_GENES
    assert summary["model_min_sv1_variance_explained"] > 0.999999
    assert 9.5 < summary["switch_ages"]["model"] < 12.5
    assert summary["limitations"]
    fractions = pd.read_csv(
        summary["tables"]["liver_erythroid_truth_fraction"])
    assert set(fractions["source"]) == {"model", "truth"}


def test_build_skips_genes_absent_from_the_panel(tmp_path, monkeypatch):
    dense = _write_dense_fixture(tmp_path / "narrow")
    manifest_path = dense / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    dropped = "Foxo3"
    manifest["genes"] = [
        gene for gene in manifest["genes"] if gene != dropped]
    manifest_path.write_text(json.dumps(manifest))

    summary = build_liver_erythroid_figures(dense, tmp_path / "narrow_out")

    assert summary["genes_skipped_not_in_panel"] == [dropped]
    assert dropped not in summary["genes_used"]
    marker_summary = pd.read_csv(
        summary["tables"]["liver_erythroid_marker_summary"])
    assert dropped not in set(marker_summary["gene"])
