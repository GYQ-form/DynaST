import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dynast.analysis.temporal_dynamics import dense_manifest, normalize_log_matrix
from dynast.cli.dense_time_animation import (
    _global_grid_vmax,
    _global_projection_vmax,
    _normalize_gene_columns,
    _write_projection_gif,
    _write_mip_gif,
)
from dynast.viz.slice_view import (
    _slice_specs,
    write_orthogonal_slices_png,
    write_slice_timeseries_panel,
)


def test_selected_gene_normalization_matches_full_matrix():
    counts = np.array([
        [0, 3, 7, 0],
        [4, 0, 1, 5],
        [2, 2, 2, 2],
    ], dtype=np.float32)
    selected = [0, 2]
    actual = _normalize_gene_columns(counts, selected, target_sum=1e4)
    expected = normalize_log_matrix(counts, target_sum=1e4)[:, selected]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_shared_grid_scale_and_appendix_panel(tmp_path: Path):
    grids = []
    for scale in (0.5, 1.0, 2.0, 4.0):
        grid = np.zeros((8, 6, 4), dtype=np.float32)
        grid[2:6, 1:5, 2] = scale
        grids.append(grid)
    positive = np.concatenate([grid[grid > 0] for grid in grids])
    vmax = _global_grid_vmax(grids)
    assert vmax == pytest.approx(np.quantile(positive, 0.995))

    paths = write_slice_timeseries_panel(
        grids, [15, 17, 36, 60], tmp_path / "appendix_gene_xy",
        view="xy", gene="gene", extents=(8.0, 3.0, 2.0),
        vmax=vmax, ncols=2, dpi=72,
    )
    assert paths["png"].exists()
    assert paths["svg"].exists()
    svg = paths["svg"].read_text()
    assert "Expression" in svg
    assert "full trajectory" not in svg
    assert "log1p-normalized expression" not in svg
    with Image.open(paths["png"]) as image:
        assert image.size[0] > image.size[1]

    with pytest.raises(ValueError, match="unknown slice view"):
        write_slice_timeseries_panel(
            grids, [15, 17, 36, 60], tmp_path / "bad",
            view="bad", gene="gene",
        )


def test_mouse_manifest_uses_embryonic_age_labels(tmp_path: Path):
    payload = {
        "time_unit": "embryonic_day",
        "times": [
            {"time_raw": 16.5, "age": 16.5, "path": "late.h5ad"},
            {"time_raw": 9.5, "age": 9.5, "path": "early.h5ad"},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(payload))

    manifest, rows = dense_manifest(tmp_path)

    assert manifest["time_unit"] == "embryonic_day"
    assert [row["time_raw"] for row in rows] == [9.5, 16.5]
    assert [row["time_label"] for row in rows] == ["E9.5", "E16.5"]
    assert [row["hour"] for row in rows] == [9.5, 16.5]


def test_projection_specs_include_offcenter_signal_without_changing_mid_default():
    grid = np.zeros((3, 4, 5), dtype=np.float32)
    grid[0, 0, 0] = 7.0

    mid = _slice_specs(grid)
    mip = _slice_specs(grid, projection="mip")
    mean = _slice_specs(grid, projection="mean")
    summed = _slice_specs(grid, projection="sum")

    assert all(float(np.max(spec[0])) == 0.0 for spec in mid)
    assert all(float(np.max(spec[0])) == 7.0 for spec in mip)
    np.testing.assert_array_equal(mip[0][0], np.max(grid, axis=2).T)
    np.testing.assert_array_equal(mip[1][0], np.max(grid, axis=1).T)
    np.testing.assert_array_equal(mip[2][0], np.max(grid, axis=0).T)
    assert [spec[2] for spec in mip] == [
        "z-MIP (x,y)", "y-MIP (x,z)", "x-MIP (y,z)"]
    np.testing.assert_array_equal(mean[0][0], np.mean(grid, axis=2).T)
    np.testing.assert_array_equal(mean[1][0], np.mean(grid, axis=1).T)
    np.testing.assert_array_equal(mean[2][0], np.mean(grid, axis=0).T)
    np.testing.assert_array_equal(summed[0][0], np.sum(grid, axis=2).T)
    np.testing.assert_array_equal(summed[1][0], np.sum(grid, axis=1).T)
    np.testing.assert_array_equal(summed[2][0], np.sum(grid, axis=0).T)

    with pytest.raises(ValueError, match="projection"):
        _slice_specs(grid, projection="median")


def test_projection_vmax_uses_projected_values():
    grid = np.zeros((2, 2, 2), dtype=np.float32)
    grid[0, 0, :] = [2.0, 4.0]

    assert _global_projection_vmax(
        [grid], projection="mean", quantile=1.0) == (
        pytest.approx(3.0))
    assert _global_projection_vmax(
        [grid], projection="sum", quantile=1.0) == (
        pytest.approx(6.0))


def test_projection_vmax_accepts_middle_slice():
    grid = np.zeros((3, 3, 3), dtype=np.float32)
    grid[1, 1, 1] = 5.0

    assert _global_projection_vmax(
        [grid], projection="mid", quantile=1.0) == pytest.approx(5.0)


def test_static_orthogonal_plot_accepts_mean_projection(tmp_path: Path):
    grid = np.zeros((4, 4, 4), dtype=np.float32)
    grid[1:3, 1:3, :] = np.arange(1, 5, dtype=np.float32)

    path = write_orthogonal_slices_png(
        grid, tmp_path / "mean_projection.png", projection="mean")

    assert path.exists()
    with Image.open(path) as image:
        assert image.width > image.height


def test_mip_gif_uses_seconds_and_loops(tmp_path: Path):
    grids = []
    for index in range(2):
        grid = np.zeros((4, 4, 4), dtype=np.float32)
        grid[index + 1, 1:3, 1:3] = index + 1
        grids.append(grid)
    gif_path = _write_mip_gif(
        grids, [9.5, 9.75], tmp_path / "animation.gif",
        gene="Sox2", time_labels=["E9.5", "E9.75"],
        duration=0.65, vmax=2.0,
    )

    with Image.open(gif_path) as image:
        assert image.n_frames == 2
        assert image.info["loop"] == 0
        for index in range(image.n_frames):
            image.seek(index)
            assert image.info["duration"] == 650


def test_mean_projection_gif_uses_requested_reduction(tmp_path: Path):
    grid = np.zeros((4, 4, 4), dtype=np.float32)
    grid[1:3, 1:3, :] = np.arange(1, 5, dtype=np.float32)
    gif_path = _write_projection_gif(
        [grid, grid], [9.5, 9.75], tmp_path / "mean.gif",
        gene="Sox2", time_labels=["E9.5", "E9.75"],
        projection="mean", duration=0.65)

    with Image.open(gif_path) as image:
        assert image.n_frames == 2
        assert image.info["duration"] == 650
