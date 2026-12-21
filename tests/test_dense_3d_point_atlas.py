import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import dynast.scripts.dense_3d_point_atlas as atlas_module
from dynast.cli.dense_3d_point_atlas import (
    _clip_grid_segments_by_3d_occupancy,
    _domain_exclusion_mask,
    _domain_colors,
    _equal_bounds,
    _estimate_point_spacing,
    _frame_max_points,
    _parse_exclude_domain_at,
    _parse_exclude_domains,
    _parse_mirror_y_at,
    _parse_origin_max_points,
    _parse_views,
    _sample_frame,
    _scatter_frame,
    _scaled_point_sizes,
    _select_frame_source,
    _should_mirror_y,
    _split_atlas_legend_handles,
    _style_3d_axis,
    _volume_grid_outside_occupancy,
    _volume_grid_segments,
    render_3d_point_atlas,
)


def test_parse_views_preserves_order_and_rejects_unknown():
    assert _parse_views("right_oblique,left_oblique,right_oblique") == [
        "right_oblique", "left_oblique"]
    with pytest.raises(ValueError, match="unknown 3D views"):
        _parse_views("rear")


def test_reference_palette_uses_semantic_mouse_colors_and_fallbacks():
    colors = _domain_colors(["Brain", "Spinal cord", "new domain"], "reference")
    assert colors["Brain"] == "#bf6f30"
    assert colors["Spinal cord"] == "#e2c7aa"
    assert colors["new domain"].startswith("#")
    with pytest.raises(ValueError, match="color palette"):
        _domain_colors(["Brain"], "unknown")


def test_atlas_legend_reserves_five_by_three_inset_and_sends_rest_bottom():
    domains = [f"domain_{index}" for index in range(46)]
    colors = {domain: "#123456" for domain in domains}

    inset, bottom = _split_atlas_legend_handles(
        domains, colors, inset_nrows=5, inset_ncols=3)

    assert [handle.get_label() for handle in inset] == domains[:15]
    assert [handle.get_label() for handle in bottom] == domains[15:]
    with pytest.raises(ValueError, match="dimensions must be positive"):
        _split_atlas_legend_handles(
            domains, colors, inset_nrows=0, inset_ncols=3)


def test_mirror_y_selection_matches_exact_labels_or_ages():
    labels = _parse_mirror_y_at("E9.5,E9.75")
    assert labels == ["E9.5", "E9.75"]
    assert _should_mirror_y({"time_label": "E9.5", "time_raw": 9.5}, labels)
    assert _should_mirror_y({"time_label": "E9.75", "time_raw": 9.75}, labels)
    assert not _should_mirror_y({"time_label": "E10", "time_raw": 10.0}, labels)


def test_3d_grid_uses_hidden_labels_and_validates_style():
    figure = atlas_module.plt.figure()
    axis = figure.add_subplot(111, projection="3d")
    bounds = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=float)
    _style_3d_axis(
        axis, bounds, "dorsal_oblique", show_grid=True,
        grid_line_count=5, grid_alpha=0.32)

    assert len(axis.get_xticks()) == 5
    assert all(label.get_text() == "" for label in axis.get_xticklabels())
    assert axis.xaxis._axinfo["grid"]["color"][-1] == pytest.approx(0.32)
    atlas_module.plt.close(figure)

    figure = atlas_module.plt.figure()
    axis = figure.add_subplot(111, projection="3d")
    with pytest.raises(ValueError, match="at least 2"):
        _style_3d_axis(
            axis, bounds, "dorsal_oblique", show_grid=True,
            grid_line_count=1)
    atlas_module.plt.close(figure)


def test_volume_grid_has_three_line_families_and_sparse_level_count():
    bounds = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=float)
    segments = _volume_grid_segments(bounds, 3)
    assert segments.shape == (27, 2, 3)
    np.testing.assert_allclose(segments[0], [[0, 2, 4], [1, 2, 4]])
    np.testing.assert_allclose(segments[9], [[0, 2, 4], [0, 3, 4]])
    np.testing.assert_allclose(segments[18], [[0, 2, 4], [0, 2, 5]])


def test_3d_occupancy_clips_only_the_interval_that_enters_embryo():
    segments = np.asarray([[[0, 0, 0], [1, 0, 0]]], dtype=float)
    embryo_coords = np.asarray([[0.5, 0, 0]], dtype=float)

    visible = _clip_grid_segments_by_3d_occupancy(
        segments, embryo_coords, occupancy_radius=0.1, line_samples=100)

    assert visible.shape == (2, 2, 3)
    np.testing.assert_allclose(visible[0, 0], [0, 0, 0])
    np.testing.assert_allclose(visible[-1, 1], [1, 0, 0])
    assert visible[0, 1, 0] <= 0.4
    assert visible[1, 0, 0] >= 0.6


def test_3d_occupancy_keeps_projection_overlap_when_depth_is_far():
    segments = np.asarray([[[0, 0, 0], [1, 0, 0]]], dtype=float)
    # This point overlaps the line in x/y, but is far away in z.
    embryo_coords = np.asarray([[0.5, 0, 5.0]], dtype=float)

    visible = _clip_grid_segments_by_3d_occupancy(
        segments, embryo_coords, occupancy_radius=0.1, line_samples=100)

    np.testing.assert_allclose(visible, segments)


def test_occupancy_radius_scales_with_3d_point_spacing():
    coords = np.column_stack([
        np.arange(10, dtype=float) * 0.1,
        np.zeros(10),
        np.zeros(10),
    ])
    bounds = np.asarray([[0, 1], [-1, 1], [-1, 1]], dtype=float)

    assert _estimate_point_spacing(coords) == pytest.approx(0.1)
    _, spacing, radius = _volume_grid_outside_occupancy(
        bounds, coords, grid_line_count=3, occupancy_multiplier=2.5,
        line_samples=100)
    assert spacing == pytest.approx(0.1)
    assert radius == pytest.approx(0.25)


def test_volume_grid_is_black_thick_dashed_and_above_visible_points():
    bounds = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=float)

    figure = atlas_module.plt.figure()
    axis = figure.add_subplot(111, projection="3d")
    frame = {
        "coords": np.asarray([[0.5, 2.5, 4.5]], dtype=float),
        "domains": np.asarray(["Brain"]),
    }
    _scatter_frame(
        axis, frame, {"Brain": "#bf6f30"}, bounds, "dorsal_oblique",
        point_size=10, alpha=1.0, show_grid=True, grid_line_count=3,
        grid_alpha=0.52, grid_mode="volume", grid_line_samples=100,
        grid_color="#000000", grid_linewidth=1.05,
        grid_linestyle="dashed")
    assert axis.computed_zorder is False
    assert [collection.get_zorder() for collection in axis.collections] == [3, 4]
    grid_collection = axis.collections[-1]
    np.testing.assert_allclose(grid_collection.get_colors()[0, :3], [0, 0, 0])
    assert grid_collection.get_linewidths()[0] == pytest.approx(1.05)
    assert grid_collection.get_linestyles()[0][1] is not None
    atlas_module.plt.close(figure)


def test_sample_frame_caps_points_and_keeps_small_domains():
    domains = np.asarray(["large"] * 500 + ["small"] * 20)
    coords = np.column_stack([
        np.arange(len(domains)), np.zeros(len(domains)), np.ones(len(domains))])
    sampled_coords, sampled_domains = _sample_frame(
        coords, domains, 100, np.random.default_rng(0), floor=10)

    assert sampled_coords.shape == (100, 3)
    assert set(sampled_domains) == {"large", "small"}
    assert np.sum(sampled_domains == "small") >= 10


def test_sample_frame_zero_cap_disables_sampling():
    domains = np.asarray(["a", "b", "a", "c"])
    coords = np.arange(12, dtype=np.float32).reshape(4, 3)

    plotted_coords, plotted_domains = _sample_frame(
        coords, domains, 0, np.random.default_rng(0), floor=30)

    np.testing.assert_array_equal(plotted_coords, coords)
    np.testing.assert_array_equal(plotted_domains, domains)


def test_equal_bounds_uses_one_common_xyz_span():
    frames = [
        {"coords": np.asarray([[0, 0, 0], [2, 1, 1]], dtype=float)},
        {"coords": np.asarray([[-1, 0, 0], [1, 3, 1]], dtype=float)},
    ]
    bounds = _equal_bounds(frames, pad_fraction=0.0)

    np.testing.assert_allclose(bounds[:, 1] - bounds[:, 0], [3, 3, 3])
    np.testing.assert_allclose(bounds.mean(axis=1), [0.5, 1.5, 0.5])


def test_scaled_point_sizes_follow_displayed_embryo_growth():
    sizes = _scaled_point_sizes([0.2, 0.6, 1.0], 2.0, 0.75)

    np.testing.assert_allclose(sizes, [2.0, 2.75, 3.5])
    np.testing.assert_allclose(
        _scaled_point_sizes([1.0, 1.0], 2.0, 0.75), [2.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        _scaled_point_sizes([0.2, 1.0], 2.0, -0.1)


def test_hybrid_source_prefers_truth_only_when_available():
    assert _select_frame_source(["model", "baseline", "truth"], "hybrid") == "truth"
    assert _select_frame_source(["model", "baseline"], "hybrid") == "model"
    assert _select_frame_source(["model", "truth"], "model") == "model"


def test_origin_cap_override_and_source_cap_are_explicit():
    overrides = _parse_origin_max_points(["E16.5=36000"])
    row = {"origin_stage": "E16.5"}
    assert _frame_max_points(row, 12000, overrides) == 36000
    assert _frame_max_points({"origin_stage": "E15.5"}, 12000, overrides) == 12000

    domains = np.asarray(["a"] * 4 + ["b"])
    coords = np.zeros((len(domains), 3))
    sampled_coords, sampled_domains = _sample_frame(
        coords, domains, 36000, np.random.default_rng(0), floor=1)
    assert sampled_coords.shape[0] == len(domains)
    assert sampled_domains.shape[0] == len(domains)


def test_exact_period_domain_exclusion_supports_label_and_numeric_age():
    rules = _parse_exclude_domain_at(["E13=Spinal cord", "12.5=Brain"])
    domains = np.asarray(["Spinal cord", "Brain", "Heart"])
    mask = _domain_exclusion_mask(domains, 13.0, "E13", rules)
    np.testing.assert_array_equal(mask, [True, False, False])
    mask = _domain_exclusion_mask(domains, 12.5, "E12p5", rules)
    np.testing.assert_array_equal(mask, [False, True, False])


def test_global_domain_exclusion_is_deduplicated_and_applies_all_periods():
    assert _parse_exclude_domains(["Cavity", " Cavity ", "Spinal cord"]) == [
        "Cavity", "Spinal cord"]
    domains = np.asarray(["Cavity", "Spinal cord", "Brain"])
    mask = _domain_exclusion_mask(
        domains, 13.0, "E13", [], exclude_domains=["Cavity"])
    np.testing.assert_array_equal(mask, [True, False, False])


def test_render_summary_records_origin_cap_and_exact_domain_filter(
        tmp_path, monkeypatch):
    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    rows = []
    fixtures = [
        (13.0, "E13.5", ["Spinal cord", "Spinal cord", "Brain", "Brain", "Heart"]),
        (16.5, "E16.5", ["Spinal cord", "Brain", "Brain", "Heart", "Heart"]),
    ]
    for age, origin, domains in fixtures:
        path = dense_dir / f"dense_{age:g}.h5ad"
        n_cells = len(domains)
        frame = ad.AnnData(
            X=np.zeros((n_cells, 1), dtype=np.float32),
            obs=pd.DataFrame({
                "source": ["model"] * n_cells,
                "domain": domains,
            }),
        )
        frame.obsm["spatial"] = np.column_stack([
            np.arange(n_cells), np.zeros(n_cells), np.ones(n_cells),
        ]).astype(np.float32)
        frame.write_h5ad(path)
        rows.append({
            "time_raw": age,
            "path": path.name,
            "origin_stage": origin,
            "origin_age": float(origin.removeprefix("E")),
            "is_observed": False,
        })
    (dense_dir / "manifest.json").write_text(json.dumps({
        "time_unit": "embryonic_day",
        "domain_names": ["Spinal cord", "Brain", "Heart"],
        "times": rows,
    }))

    monkeypatch.setattr(
        atlas_module, "_save_view_atlas",
        lambda path, *args, **kwargs: path)
    monkeypatch.setattr(
        atlas_module, "_save_period_views",
        lambda path, *args, **kwargs: path)
    output = render_3d_point_atlas(
        dense_dir, tmp_path / "out", max_points=3,
        origin_max_points={"E16.5": 9},
        exclude_domain_at=[("E13", "Spinal cord")],
        views=["left_oblique"], seed=0)
    summary = pd.read_csv(output["summary_csv"]).set_index("time_label")

    assert summary.loc["E16.5", "requested_max_points"] == 9
    assert summary.loc["E16.5", "n_source"] == 5
    assert summary.loc["E16.5", "n_plotted"] == 5
    assert summary.loc["E13", "n_source_before_filter"] == 5
    assert summary.loc["E13", "n_excluded"] == 2
    assert summary.loc["E13", "n_source"] == 3
    assert output["exclude_domain_at"] == [
        {"time": "E13", "domain": "Spinal cord"}]


def test_render_summary_records_global_domain_filter(tmp_path, monkeypatch):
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
        "times": [{"time_raw": 13.0, "time_label": "E13",
                   "path": path.name, "origin_stage": "E13.5",
                   "origin_age": 13.5, "is_observed": False}],
    }))
    monkeypatch.setattr(
        atlas_module, "_save_view_atlas",
        lambda path, *args, **kwargs: path)
    monkeypatch.setattr(
        atlas_module, "_save_period_views",
        lambda path, *args, **kwargs: path)

    output = render_3d_point_atlas(
        dense_dir, tmp_path / "out", max_points=0,
        exclude_domains=["Cavity"], views=["left_oblique"], seed=0)
    summary = pd.read_csv(output["summary_csv"])

    assert output["exclude_domains"] == ["Cavity"]
    assert "Cavity" not in output["domain_order"]
    assert summary.loc[0, "n_source_before_filter"] == 3
    assert summary.loc[0, "n_excluded"] == 2
    assert summary.loc[0, "n_source"] == 1
    assert summary.loc[0, "n_plotted"] == 1
