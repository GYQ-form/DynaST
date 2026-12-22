import json

import numpy as np
import pytest

from reproducibility.fig4_mouse_embryo.raw_mouse_3d_point_cloud import (
    _load_aligned_points,
    render_raw_mouse_3d_point_cloud,
)


def _write_tiny_aligned_npz(path):
    np.savez(
        path,
        spatial=np.asarray([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 1.0, 1.0],
        ], dtype=np.float32),
        annotation_codes=np.asarray([0, 1, 1, 2, 0], dtype=np.uint8),
        annotation_names=np.asarray(["Brain", "Cavity", "Liver"], dtype=object),
    )


def test_load_aligned_points_keeps_all_points_and_labels(tmp_path):
    path = tmp_path / "stage.npz"
    _write_tiny_aligned_npz(path)

    coords, codes, names = _load_aligned_points(path)

    assert coords.shape == (5, 3)
    assert codes.tolist() == [0, 1, 1, 2, 0]
    assert names.tolist() == ["Brain", "Cavity", "Liver"]


def test_raw_point_cloud_writes_png_and_unsampled_metadata(tmp_path):
    npz_path = tmp_path / "stage.npz"
    png_path = tmp_path / "raw.png"
    _write_tiny_aligned_npz(npz_path)

    metadata = render_raw_mouse_3d_point_cloud(
        npz_path, png_path, point_size=0.2, alpha=0.5, dpi=40)

    assert png_path.exists()
    assert metadata["n_points"] == 5
    assert metadata["sampling"] == "none"
    assert metadata["cavity_included"] is True
    assert metadata["domain_counts"] == {"Brain": 2, "Cavity": 2, "Liver": 1}
    stored = json.loads(open(metadata["summary_json"]).read())
    assert stored["n_points"] == 5


def test_raw_point_cloud_requires_png_output(tmp_path):
    npz_path = tmp_path / "stage.npz"
    _write_tiny_aligned_npz(npz_path)

    with pytest.raises(ValueError, match="PNG-only"):
        render_raw_mouse_3d_point_cloud(npz_path, tmp_path / "raw.svg")
