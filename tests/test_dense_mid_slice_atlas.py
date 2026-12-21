import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from dynast.cli.dense_mid_slice_atlas import (
    _display_axes,
    _domain_colors,
    _domain_age_exclusion_mask,
    _frame_slice,
    _growth_scale_at_age,
    _knn_fill_grid,
    _load_growth_scale,
    _middle_slice_mask,
    _pad_y_bounds,
    _parse_exclude_before,
    _parse_exclude_domains,
    render_mid_slice_atlas,
)
from dynast.viz.domain_mesh import domain_color_map


def test_middle_slice_mask_selects_centered_slab():
    coords = np.asarray([
        [0.0, 0.0, -1.0],
        [1.0, 0.0, -0.1],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.1],
        [4.0, 0.0, 1.0],
    ])

    mask, center, half_width = _middle_slice_mask(
        coords, axis=2, half_width_fraction=0.1)

    assert np.isclose(center, 0.0)
    assert np.isclose(half_width, 0.2)
    assert mask.tolist() == [False, True, True, True, False]


def test_middle_slice_mask_validates_axis_and_fraction():
    coords = np.zeros((3, 3))
    with pytest.raises(ValueError, match="axis"):
        _middle_slice_mask(coords, axis=3)
    with pytest.raises(ValueError, match="half_width"):
        _middle_slice_mask(coords, half_width_fraction=-0.1)


def test_display_axes_drop_slice_axis():
    assert _display_axes(0) == (1, 2)
    assert _display_axes(1) == (0, 2)
    assert _display_axes(2) == (0, 1)


def test_panel_y_padding_expands_only_vertical_bounds():
    bounds = np.asarray([[-2.0, 2.0], [-1.0, 1.0]])

    padded = _pad_y_bounds(bounds, 0.2)

    np.testing.assert_allclose(padded[0], [-2.0, 2.0])
    np.testing.assert_allclose(padded[1], [-1.2, 1.2])
    with pytest.raises(ValueError, match="padding"):
        _pad_y_bounds(bounds, -0.1)


def test_knn_fill_stays_inside_outline_and_uses_present_domains():
    slice_data = {
        "coords": np.asarray([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
        "domains": np.asarray(["Brain", "Liver", "Liver", "Brain"]),
    }
    outline = np.asarray([
        [x, y, 0.0] for x in np.linspace(0.0, 1.0, 20)
        for y in np.linspace(0.0, 1.0, 20)
    ])
    grid = _knn_fill_grid(
        slice_data, (0, 1), np.asarray([[-0.2, 1.2], [-0.2, 1.2]]),
        grid_size=40, k=3, outline_coords=outline)
    assert grid is not None
    _gx, _gy, labels, inside = grid
    assert np.all(labels[inside] != "")
    assert set(labels[inside]) <= {"Brain", "Liver"}
    assert not np.any(inside[:4, :])


def test_mip_projection_keeps_all_source_cells(tmp_path):
    frame = ad.AnnData(
        X=np.zeros((4, 1), dtype=np.float32),
        obs=pd.DataFrame({
            "source": ["model", "model", "baseline", "model"],
            "domain": ["Brain", "Liver", "Liver", "Heart"],
        }),
    )
    frame.obsm["spatial"] = np.asarray([
        [0.0, 0.0, -1.0], [1.0, 0.0, 0.0],
        [2.0, 0.0, 1.0], [3.0, 0.0, 1.0],
    ], dtype=np.float32)
    path = tmp_path / "frame.h5ad"
    frame.write_h5ad(path)

    result = _frame_slice(path, projection="mip")

    assert result["n_source"] == 3
    assert result["n_slice"] == 3
    assert set(result["domains"]) == {"Brain", "Liver", "Heart"}
    assert np.isnan(result["center"])

    filtered = _frame_slice(
        path, projection="mip", time_raw=10.0,
        exclude_before=[("Heart", 12.5)])
    assert filtered["n_source_before_filter"] == 3
    assert filtered["n_source"] == 2
    assert filtered["n_excluded"] == 1
    assert "Heart" not in filtered["domains"]

    boundary = _frame_slice(
        path, projection="mip", time_raw=12.5,
        exclude_before=[("Heart", 12.5)])
    assert boundary["n_excluded"] == 0

    globally_filtered = _frame_slice(
        path, projection="mip", exclude_domains=["Liver"])
    assert globally_filtered["n_source_before_filter"] == 3
    assert globally_filtered["n_source"] == 2
    assert globally_filtered["n_excluded"] == 1
    assert "Liver" not in globally_filtered["domains"]

    scaled = _frame_slice(path, projection="mip", coordinate_scale=0.5)
    np.testing.assert_allclose(
        scaled["coords"], result["coords"] * 0.5)

    sampled = _frame_slice(
        path, projection="mip", max_points=2, sample_floor=1,
        rng=np.random.default_rng(0))
    assert sampled["n_source"] == 3
    assert sampled["n_plotted"] == 2
    assert sampled["n_source_before_sampling"] == 3
    assert len(sampled["coords"]) == 2

    middle = _frame_slice(
        path, projection="mid", axis=2, half_width_fraction=1.0,
        max_points=2, sample_floor=1, rng=np.random.default_rng(0))
    assert middle["n_source"] == 3
    assert middle["n_slice_before_sampling"] == 3
    assert middle["n_slice"] == 2
    assert len(middle["coords"]) == 2

    unsampled = _frame_slice(
        path, projection="mid", axis=2, half_width_fraction=1.0,
        max_points=0, sample_floor=1, rng=np.random.default_rng(0))
    assert unsampled["n_slice_before_sampling"] == 3
    assert unsampled["n_plotted"] == 3
    np.testing.assert_array_equal(unsampled["coords"], result["coords"])


def test_prediction_slab_can_be_wider_than_anchor_slab(tmp_path):
    frame = ad.AnnData(
        X=np.zeros((7, 1), dtype=np.float32),
        obs=pd.DataFrame({
            "source": ["model"] * 7,
            "domain": ["Brain"] * 7,
        }),
    )
    frame.obsm["spatial"] = np.asarray([
        [0.0, 0.0, -1.0], [1.0, 0.0, -0.2], [2.0, 0.0, -0.1],
        [3.0, 0.0, 0.0], [4.0, 0.0, 0.1], [5.0, 0.0, 0.2],
        [6.0, 0.0, 1.0],
    ], dtype=np.float32)
    path = tmp_path / "model.h5ad"
    frame.write_h5ad(path)

    narrow = _frame_slice(path, projection="mid", half_width_fraction=0.05)
    thick = _frame_slice(
        path, projection="mid", half_width_fraction=0.05,
        prediction_half_width_fraction=0.20)

    assert narrow["selected_source"] == "model"
    assert narrow["n_slice"] == 1
    assert thick["n_slice"] == 5
    assert thick["half_width"] == pytest.approx(0.4)


def test_domain_colors_support_reference_palette():
    assert _domain_colors(["Brain", "Spinal cord"], "reference") == {
        "Brain": "#bf6f30",
        "Spinal cord": "#e2c7aa",
    }
    with pytest.raises(ValueError, match="color palette"):
        _domain_colors(["Brain"], "unknown")


def test_hybrid_source_prefers_truth_and_falls_back_to_model(tmp_path):
    frame = ad.AnnData(
        X=np.zeros((5, 1), dtype=np.float32),
        obs=pd.DataFrame({
            "source": ["model", "truth", "truth", "baseline", "model"],
            "domain": ["Brain", "Heart", "Liver", "Heart", "Brain"],
        }),
    )
    frame.obsm["spatial"] = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0], [4.0, 0.0, 0.0],
    ], dtype=np.float32)
    observed_path = tmp_path / "observed.h5ad"
    frame.write_h5ad(observed_path)

    observed = _frame_slice(observed_path, source="hybrid", projection="mip")

    assert observed["selected_source"] == "truth"
    assert observed["n_source"] == 2
    assert set(observed["domains"]) == {"Heart", "Liver"}

    predicted = frame[frame.obs["source"] != "truth"].copy()
    predicted_path = tmp_path / "predicted.h5ad"
    predicted.write_h5ad(predicted_path)
    fallback = _frame_slice(predicted_path, source="hybrid", projection="mip")

    assert fallback["selected_source"] == "model"
    assert fallback["n_source"] == 2
    assert set(fallback["domains"]) == {"Brain"}


def test_growth_scale_restores_stage_radii_and_interpolates(tmp_path):
    manifest = {
        "stages": {
            "E9.5": {
                "age": 9.5,
                "cross_stage_transform": {"xy_radius_before_scale": 20.0},
            },
            "E12.5": {
                "age": 12.5,
                "cross_stage_transform": {"xy_radius_before_scale": 50.0},
            },
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    growth_scale = _load_growth_scale(path)

    assert growth_scale["reference_stage"] == "E12.5"
    assert _growth_scale_at_age(9.5, growth_scale) == pytest.approx(0.4)
    assert _growth_scale_at_age(11.0, growth_scale) == pytest.approx(0.7)
    assert _growth_scale_at_age(12.5, growth_scale) == pytest.approx(1.0)


def test_parse_and_apply_domain_age_exclusion_rule():
    rules = _parse_exclude_before(["Spinal cord=12.5"])
    assert rules == [("Spinal cord", 12.5)]
    domains = np.asarray(["Brain", "Spinal cord", "Heart"])
    assert _domain_age_exclusion_mask(domains, 12.25, rules).tolist() == [
        False, True, False]
    assert not _domain_age_exclusion_mask(domains, 12.5, rules).any()

    with pytest.raises(ValueError, match="DOMAIN=EMBRYONIC_AGE"):
        _parse_exclude_before(["Spinal cord"])


def test_parse_global_domain_exclusions_deduplicates_and_strips():
    assert _parse_exclude_domains([
        "Cavity", " Cavity ", "Spinal cord", "",
    ]) == ["Cavity", "Spinal cord"]


def test_render_global_domain_exclusion_updates_legend_and_summary(tmp_path):
    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    path = dense_dir / "dense_13.h5ad"
    frame = ad.AnnData(
        X=np.zeros((3, 1), dtype=np.float32),
        obs=pd.DataFrame({
            "source": ["model"] * 3,
            "domain": ["Cavity", "Brain", "Cavity"],
        }),
    )
    frame.obsm["spatial"] = np.eye(3, dtype=np.float32)
    frame.write_h5ad(path)
    (dense_dir / "manifest.json").write_text(json.dumps({
        "time_unit": "embryonic_day",
        "domain_names": ["Cavity", "Brain"],
        "times": [{
            "time_raw": 13.0,
            "time_label": "E13",
            "path": path.name,
            "is_observed": False,
        }],
    }))

    output = render_mid_slice_atlas(
        dense_dir, tmp_path / "out", source="model", projection="mip",
        exclude_domains=["Cavity"], max_points=0, fill=False, ncols=1)
    summary = pd.read_csv(output["summary_csv"])

    assert output["exclude_domains"] == ["Cavity"]
    assert output["domain_order"] == ["Brain"]
    assert output["n_excluded_total"] == 2
    assert summary.loc[0, "n_source_before_filter"] == 3
    assert summary.loc[0, "n_source"] == 1
    assert summary.loc[0, "n_plotted"] == 1


def test_mouse_atlas_palette_has_unique_colors_for_23_domains():
    domains = [f"domain_{index}" for index in range(23)]
    colors = domain_color_map(domains)
    assert len(set(colors.values())) == 23


def test_domain_palette_does_not_reuse_colors_for_larger_vocabularies():
    domains = [f"domain_{index}" for index in range(45)]
    colors = domain_color_map(domains)
    assert len(set(colors.values())) == 45
