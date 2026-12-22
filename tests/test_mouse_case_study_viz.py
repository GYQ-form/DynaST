from pathlib import Path

import numpy as np
import pandas as pd

from reproducibility.fig4_mouse_embryo.mouse_case_study_viz import (
    BRAIN_GENES,
    DEFAULT_GIF_DURATION,
    LIVER_HEMATOPOIETIC_MARKERS,
    LIVER_ANIMATION_GENES,
    LIVER_GENES,
    LIVER_GLOBIN_GENES,
    _minmax,
    batch_gene_animations,
    plot_liver_hematopoietic_order,
    plot_brain_cascade_single_panel,
    plot_brain_observed_truth_panel,
)


def test_minmax_handles_variable_and_constant_curves():
    np.testing.assert_allclose(_minmax([2.0, 4.0, 6.0]), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(_minmax([3.0, 3.0]), [0.0, 0.0])


def test_batch_gene_animations_forwards_faster_duration(
        tmp_path: Path, monkeypatch):
    calls = []

    def fake_write_dense_time_animations(dense_dir, out_dir, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(
        "reproducibility.fig4_mouse_embryo.mouse_case_study_viz.write_dense_time_animations",
        fake_write_dense_time_animations)

    batch_gene_animations("dense", tmp_path)

    assert len(calls) == 3
    assert all(call["gif_duration"] == DEFAULT_GIF_DURATION for call in calls)
    assert all(call["projection"] == "mean" for call in calls)

    # The liver animation includes the complete globin switch panel while the
    # quantitative LIVER_GENES panel remains unchanged.
    assert LIVER_ANIMATION_GENES == list(
        dict.fromkeys(LIVER_GENES + LIVER_GLOBIN_GENES))
    assert calls[0]["genes"] == LIVER_ANIMATION_GENES


def test_batch_gene_animations_supports_middle_slice_projection(
        tmp_path: Path, monkeypatch):
    calls = []

    def fake_write_dense_time_animations(dense_dir, out_dir, **kwargs):
        calls.append((Path(out_dir), kwargs))
        return []

    monkeypatch.setattr(
        "reproducibility.fig4_mouse_embryo.mouse_case_study_viz.write_dense_time_animations",
        fake_write_dense_time_animations)

    batch_gene_animations("dense", tmp_path, projection="mid",
                          output_suffix="mid")

    assert len(calls) == 3
    assert all(call[1]["projection"] == "mid" for call in calls)
    assert all(path.parts[-1] == "animations_mid" for path, _ in calls)


def test_brain_panel_writes_normalized_model_only_curve_table(tmp_path: Path):
    ages = np.asarray([9.5, 10.5, 11.5, 12.5])
    curve_rows = []
    case_rows = []
    for index, gene in enumerate(BRAIN_GENES):
        values = np.roll(np.asarray([1.0, 2.0, 1.5, 0.5]), index)
        curve_rows.extend([
            {
                "age": age, "domain": "Brain", "gene": gene,
                "source": "model", "value": value,
            }
            for age, value in zip(ages, values)
        ])
        case_rows.append({
            "domain": "Brain", "gene": gene,
            "peak_age": float(ages[index]),
            "anchor_nrmse": 0.4 + index * 0.05,
            "anchor_pass": False,
        })

    paths = plot_brain_cascade_single_panel(
        pd.DataFrame(curve_rows), pd.DataFrame(case_rows), tmp_path)

    assert Path(paths["png"]).exists()
    assert Path(paths["svg"]).exists()
    svg = Path(paths["svg"]).read_text()
    assert "E9.5" not in svg
    assert "E10.5" not in svg
    table = pd.read_csv(paths["table"])
    assert set(table["gene"]) == set(BRAIN_GENES)
    assert not table["anchor_pass"].any()
    assert table.groupby("gene")["normalized_model_expression"].max().eq(1.0).all()


def test_liver_hematopoietic_order_writes_marker_tables(tmp_path: Path):
    ages = np.asarray([9.5, 10.5, 11.5, 12.5])
    rows = []
    for group_index, genes in enumerate(LIVER_HEMATOPOIETIC_MARKERS.values()):
        for gene_index, gene in enumerate(genes):
            model_values = np.roll(
                np.asarray([0.1, 0.7, 1.0, 0.4]),
                group_index + gene_index)
            for source, values in (
                    ("model", model_values),
                    ("truth", model_values * 0.9)):
                for age, value in zip(ages, values):
                    rows.append({
                        "age": age, "time_label": f"E{age:g}",
                        "domain": "Liver", "gene": gene,
                        "source": source,
                        "mean_log1p_cp10k": value,
                        "n_cells": 100,
                    })
    paths = plot_liver_hematopoietic_order(pd.DataFrame(rows), tmp_path)

    assert Path(paths["png"]).exists()
    assert Path(paths["svg"]).exists()
    assert Path(paths["marker_summary"]).exists()
    assert Path(paths["program_scores"]).exists()
    summary = pd.read_csv(paths["marker_summary"])
    assert set(summary["group"]) == set(LIVER_HEMATOPOIETIC_MARKERS)
    assert len(summary) == sum(map(len, LIVER_HEMATOPOIETIC_MARKERS.values()))
    assert summary["n_truth_ages"].eq(4).all()


def test_brain_observed_panel_shows_endpoint_maxima(tmp_path: Path):
    ages = np.asarray([9.5, 12.5, 16.5])
    maxima = {
        "Sox2": [3.0, 2.0, 1.0],
        "Pax6": [4.0, 2.0, 1.0],
        "Neurod1": [1.0, 2.0, 3.0],
        "Foxg1": [1.0, 2.0, 4.0],
    }
    rows = [
        {
            "age": age, "domain": "Brain", "gene": gene,
            "source": "truth", "value": value,
        }
        for gene, values in maxima.items()
        for age, value in zip(ages, values)
    ]

    paths = plot_brain_observed_truth_panel(pd.DataFrame(rows), tmp_path)

    assert Path(paths["png"]).exists()
    assert Path(paths["svg"]).exists()
    assert paths["observed_maxima"] == {
        "Sox2": [9.5], "Pax6": [9.5],
        "Neurod1": [16.5], "Foxg1": [16.5],
    }
    table = pd.read_csv(paths["table"])
    assert set(table["source"]) == {"truth"}
    assert table.groupby("gene")["normalized_observed_expression"].max().eq(1.0).all()
