import json

import numpy as np

from reproducibility.fig4_mouse_embryo.raw_mouse_2d_slices import (
    _load_aligned_slices,
    render_raw_mouse_2d_slices,
)


def _write_tiny_slices_npz(path):
    np.savez(
        path,
        spatial=np.asarray([
            [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0],
            [0.0, 0.0, 0.0], [1.0, 1.0, 0.0],
        ], dtype=np.float32),
        annotation_codes=np.asarray([0, 1, 1, 0, 2], dtype=np.uint8),
        annotation_names=np.asarray(["Brain", "Cavity", "Liver"], dtype=object),
        slice_index=np.asarray([0, 0, 0, 1, 1], dtype=np.uint8),
        slice_names=np.asarray(["E16.5_E2S1.MOSTA.h5ad", "E16.5_E2S2.MOSTA.h5ad"], dtype=object),
        slice_numbers=np.asarray([1, 2], dtype=np.int16),
        z_values=np.asarray([-2.0, 3.5], dtype=np.float32),
    )


def test_load_aligned_slices_reads_slice_metadata(tmp_path):
    path = tmp_path / "stage.npz"
    _write_tiny_slices_npz(path)

    data = _load_aligned_slices(path)

    assert data["coords"].shape == (5, 3)
    assert data["slice_index"].tolist() == [0, 0, 0, 1, 1]
    assert data["slice_numbers"].tolist() == [1, 2]
    assert data["z_values"].tolist() == [-2.0, 3.5]


def test_render_raw_mouse_2d_slices_writes_atlas_and_each_slice(tmp_path):
    npz_path = tmp_path / "stage.npz"
    out_dir = tmp_path / "out"
    _write_tiny_slices_npz(npz_path)

    metadata = render_raw_mouse_2d_slices(
        npz_path, out_dir, point_size=0.5, alpha=0.6, dpi=40, ncols=2)

    assert (out_dir / "figures/raw_E16p5_slices_atlas.png").exists()
    assert len(list((out_dir / "figures/slices").glob("*.png"))) == 2
    assert metadata["n_points"] == 5
    assert metadata["n_slices"] == 2
    assert metadata["sampling"] == "none"
    stored = json.loads((out_dir / "raw_E16p5_slices_summary.json").read_text())
    assert stored["slice_counts"] == [3, 2]
