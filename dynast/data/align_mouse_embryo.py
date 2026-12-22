"""Build and register 3D MOSTA mouse embryo volumes from 2D sections."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from dynast.utils import data_dir, results_dir


STAGES = [f"E{day}.5" for day in range(9, 17)]
STAGE_AGES = {stage: float(stage[1:]) for stage in STAGES}
SLICE_RE = re.compile(r"^(E\d+\.5)_(E\d+)S(\d+)\.MOSTA\.h5ad$")
E16_Z_MICRONS = {
    1: -2120.0, 2: -1810.0, 3: -1400.0, 4: -1150.0,
    5: -450.0, 6: -230.0, 7: 0.0, 8: 210.0, 9: 430.0,
    10: 740.0, 11: 1160.0, 12: 1460.0, 13: 1770.0,
}
XY_BIN_MICRONS = 25.0
E16_Z_SPAN_BINS = (
    max(E16_Z_MICRONS.values()) - min(E16_Z_MICRONS.values())
) / XY_BIN_MICRONS
E16_MEDIAN_Z_GAP_BINS = float(np.median(np.diff(sorted(E16_Z_MICRONS.values())))) \
    / XY_BIN_MICRONS
DEFAULT_EXCLUDED_FILES = {"E12.5_E1S3.MOSTA.h5ad"}


def raw_dir() -> Path:
    return data_dir("real", "mouse_embryo", "raw", create=False)


def aligned_dir() -> Path:
    return data_dir("real", "mouse_embryo", "aligned", create=True)


def _decode(values):
    return np.asarray([
        value.decode() if isinstance(value, bytes) else str(value)
        for value in values
    ], dtype=object)


def _read_categorical(handle, key):
    dataset = handle[f"obs/{key}"]
    if isinstance(dataset, h5py.Group):
        return dataset["codes"][:], _decode(dataset["categories"][:])
    reference = dataset.attrs.get("categories")
    categories = None if reference is None else _decode(handle[reference][:])
    return dataset[:], categories


def _slice_number(path: Path) -> int:
    match = SLICE_RE.match(path.name)
    if match is None:
        raise ValueError(f"unexpected MOSTA slice filename: {path.name}")
    return int(match.group(3))


def stage_files(stage, *, excluded_files=None):
    excluded_files = set(excluded_files or DEFAULT_EXCLUDED_FILES)
    files = [
        path for path in raw_dir().glob(f"{stage}_*.MOSTA.h5ad")
        if path.name not in excluded_files
    ]
    return sorted(files, key=_slice_number)


def _load_slice(path):
    with h5py.File(path, "r") as handle:
        coords = handle["obsm/spatial"][:].astype(np.float64)
        codes, categories = _read_categorical(handle, "annotation")
        n_obs = int(handle["X"].attrs["shape"][0])
        if coords.shape != (n_obs, 2):
            raise ValueError(f"{path.name}: expected spatial ({n_obs}, 2), got {coords.shape}")
        if len(codes) != n_obs:
            raise ValueError(f"{path.name}: annotation length does not match X")
    return coords, np.asarray(codes), np.asarray(categories, dtype=object)


def _bbox_center(coords):
    return (coords.min(axis=0) + coords.max(axis=0)) / 2.0


def _nearest_neighbor_spacing(slices):
    distances = []
    for coords in slices:
        step = max(1, len(coords) // 20_000)
        sampled = coords[::step]
        distance, _ = cKDTree(sampled).query(sampled, k=2, workers=-1)
        distances.append(distance[:, 1])
    return float(np.median(np.concatenate(distances)))


def _stage_z_values(stage, slice_numbers):
    if stage == "E16.5":
        missing = [number for number in slice_numbers if number not in E16_Z_MICRONS]
        if missing:
            raise ValueError(f"E16.5 z map lacks slices {missing}")
        return np.asarray([
            E16_Z_MICRONS[number] / XY_BIN_MICRONS
            for number in slice_numbers
        ], dtype=np.float64), "physical_nonuniform"
    if len(slice_numbers) == 1:
        return np.zeros(1, dtype=np.float64), "single_slice"
    offsets = np.arange(len(slice_numbers), dtype=np.float64)
    offsets -= offsets.mean()
    return offsets * E16_MEDIAN_Z_GAP_BINS, "uniform_E16_median_physical_gap"


def _landmark_centroid(coords, annotations, names):
    mask = np.isin(annotations, np.asarray(names, dtype=object))
    if not mask.any():
        return None, 0
    return coords[mask].mean(axis=0), int(mask.sum())


def _orient_stage(coords, annotations):
    coords = np.asarray(coords, dtype=np.float64)
    xy = coords[:, :2]
    z = coords[:, 2]
    xy_center = xy.mean(axis=0)
    z_center = float(np.median(z))
    centered = xy - xy_center
    sample_step = max(1, len(centered) // 200_000)
    _, _, vt = np.linalg.svd(centered[::sample_step], full_matrices=False)
    pc1 = vt[0]
    angle = float(-np.arctan2(pc1[1], pc1[0]))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    rotated = centered @ rotation.T
    oriented = np.column_stack([rotated, z - z_center])

    brain, brain_n = _landmark_centroid(oriented, annotations, ["Brain"])
    liver, liver_n = _landmark_centroid(oriented, annotations, ["Liver"])
    heart, heart_n = _landmark_centroid(oriented, annotations, ["Heart"])
    flip_x = brain is not None and liver is not None and brain[0] > liver[0]
    if flip_x:
        oriented[:, 0] *= -1.0
    brain, _ = _landmark_centroid(oriented, annotations, ["Brain"])
    liver, _ = _landmark_centroid(oriented, annotations, ["Liver"])
    heart, _ = _landmark_centroid(oriented, annotations, ["Heart"])
    flip_y = heart is not None and brain is not None and heart[1] > brain[1]
    if flip_y:
        oriented[:, 1] *= -1.0

    brain, _ = _landmark_centroid(oriented, annotations, ["Brain"])
    liver, _ = _landmark_centroid(oriented, annotations, ["Liver"])
    heart, _ = _landmark_centroid(oriented, annotations, ["Heart"])
    landmark_shift = np.zeros(2, dtype=np.float64)
    if brain is not None and liver is not None:
        landmark_shift[0] = (brain[0] + liver[0]) / 2.0
    if heart is not None and brain is not None:
        landmark_shift[1] = (heart[1] + brain[1]) / 2.0
    oriented[:, :2] -= landmark_shift

    params = {
        "xy_center": xy_center.tolist(),
        "z_center": z_center,
        "rotation_radians": angle,
        "flip_x": bool(flip_x),
        "flip_y": bool(flip_y),
        "landmark_shift": landmark_shift.tolist(),
        "landmark_counts": {
            "Brain": brain_n, "Liver": liver_n, "Heart": heart_n,
        },
    }
    return params, oriented


def _similarity_register(coords, annotations):
    params, oriented = _orient_stage(coords, annotations)
    radius = float(np.sqrt(np.mean(np.sum(oriented[:, :2] ** 2, axis=1))))
    scale = 1.0 / max(radius, 1e-8)
    aligned = (oriented * scale).astype(np.float32)
    params["scale"] = scale
    params["xy_radius_before_scale"] = radius
    return params, aligned


def _landmark_qc(coords, annotations):
    table = {}
    centroids = {}
    for name in ["Brain", "Liver", "Heart", "Spinal cord", "Cavity"]:
        centroid, count = _landmark_centroid(coords, annotations, [name])
        centroids[name] = centroid
        table[name] = {
            "count": count,
            "centroid": None if centroid is None else [float(x) for x in centroid],
        }
    issues = []
    brain = centroids["Brain"]
    liver = centroids["Liver"]
    heart = centroids["Heart"]
    if brain is None or liver is None:
        issues.append("Brain/Liver landmark missing")
    elif not (brain[0] < liver[0]):
        issues.append("Brain is not headward of Liver on x")
    if brain is None or heart is None:
        issues.append("Brain/Heart landmark missing")
    elif not (heart[1] < brain[1]):
        issues.append("Heart is not ventral to Brain on y")
    table["extent"] = np.ptp(coords, axis=0).astype(float).tolist()
    table["pass"] = not issues
    table["issues"] = issues
    return table


def build_stage(stage, *, excluded_files=None, output_dir=None, verbose=True):
    files = stage_files(stage, excluded_files=excluded_files)
    if not files:
        raise FileNotFoundError(f"no readable slice files for {stage}")
    slice_coords = []
    slice_annotations = []
    for path in files:
        coords, codes, categories = _load_slice(path)
        slice_coords.append(coords)
        slice_annotations.append(categories[codes])

    reference_index = len(files) // 2
    reference_center = _bbox_center(slice_coords[reference_index])
    translated = [
        coords + (reference_center - _bbox_center(coords))
        for coords in slice_coords
    ]
    slice_numbers = [_slice_number(path) for path in files]
    z_values, z_mode = _stage_z_values(stage, slice_numbers)
    stacked_parts = [
        np.column_stack([coords, np.full(len(coords), z_value)])
        for coords, z_value in zip(translated, z_values)
    ]
    stacked = np.concatenate(stacked_parts).astype(np.float32)
    annotations = np.concatenate(slice_annotations).astype(object)
    slice_index = np.concatenate([
        np.full(len(coords), index, dtype=np.uint8)
        for index, coords in enumerate(slice_coords)
    ])
    source_row = np.concatenate([
        np.arange(len(coords), dtype=np.int32) for coords in slice_coords
    ])
    internal_params, internally_oriented = _orient_stage(stacked, annotations)
    transform, aligned = _similarity_register(internally_oriented, annotations)
    dorsoventral_flip = stage in {"E9.5", "E10.5"}
    if dorsoventral_flip:
        aligned[:, 1] *= -1.0
        if verbose:
            print(f"  applied y-flip for {stage} to match E11.5+ orientation")
    categories = np.asarray(sorted(set(annotations.tolist())), dtype=object)
    category_index = {name: index for index, name in enumerate(categories)}
    annotation_codes = np.asarray([
        category_index[name] for name in annotations
    ], dtype=np.uint8)
    z_gaps = np.diff(z_values)
    xy_nn = _nearest_neighbor_spacing(slice_coords)
    qc = _landmark_qc(aligned, annotations)
    qc.update({
        "xy_nn_median_bins": xy_nn,
        "z_gap_min_bins": None if not len(z_gaps) else float(np.min(z_gaps)),
        "z_gap_median_bins": None if not len(z_gaps) else float(np.median(z_gaps)),
        "z_gap_max_bins": None if not len(z_gaps) else float(np.max(z_gaps)),
        "z_gap_to_xy_nn_median": (
            None if not len(z_gaps) else float(np.median(z_gaps) / xy_nn)
        ),
    })

    output_dir = Path(output_dir or aligned_dir())
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / f"{stage}.npz",
        spatial=aligned,
        spatial_stacked=stacked,
        annotation_codes=annotation_codes,
        annotation_names=categories,
        slice_index=slice_index,
        source_row=source_row,
        slice_names=np.asarray([path.name for path in files], dtype=object),
        slice_numbers=np.asarray(slice_numbers, dtype=np.int16),
        z_values=z_values.astype(np.float32),
    )
    record = {
        "age": STAGE_AGES[stage],
        "files": [path.name for path in files],
        "reference_slice": files[reference_index].name,
        "n_slices": len(files),
        "n_bins": int(len(aligned)),
        "z_mode": z_mode,
        "z_values_bins": z_values.astype(float).tolist(),
        "internal_transform": internal_params,
        "cross_stage_transform": transform,
        "dorsoventral_flip": dorsoventral_flip,
        "qc": qc,
    }
    if verbose:
        status = "OK" if qc["pass"] else "FAIL"
        print(
            f"[{status}] {stage} slices={len(files)} N={len(aligned):,} "
            f"xyNN={xy_nn:.2f} z/xy={qc['z_gap_to_xy_nn_median']} "
            f"issues={qc['issues']}"
        )
    return record


def _plot_qc(stages, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(18, 9))
    for panel, stage in enumerate(stages, start=1):
        payload = np.load(aligned_dir() / f"{stage}.npz", allow_pickle=True)
        coords = payload["spatial"]
        slice_index = payload["slice_index"]
        step = max(1, len(coords) // 40_000)
        axis = figure.add_subplot(2, 4, panel, projection="3d")
        points = coords[::step]
        colors = slice_index[::step]
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors,
                     cmap="viridis", s=0.2, rasterized=True)
        axis.set_title(stage)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
    figure.suptitle("MOSTA stage-wise 3D stacking and common-frame registration")
    figure.tight_layout()
    figure.savefig(output_dir / "stage0_3d_stacks.png", dpi=220)
    plt.close(figure)


def align_all(stages=None, *, excluded_files=None, qc_dir=None, verbose=True):
    stages = stages or list(STAGES)
    output_dir = aligned_dir()
    manifest = {
        "convention": (
            "per-slice bbox translation; stage-wise PCA long axis to x; "
            "Brain headward of Liver; Heart ventral to Brain; z and xy share "
            "the cross-stage isotropic scale"
        ),
        "excluded_files": sorted(set(excluded_files or DEFAULT_EXCLUDED_FILES)),
        "stages": {},
    }
    for stage in stages:
        manifest["stages"][stage] = build_stage(
            stage, excluded_files=excluded_files, output_dir=output_dir,
            verbose=verbose)
    manifest["all_pass"] = all(
        record["qc"]["pass"] for record in manifest["stages"].values()
    )
    with (output_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    if qc_dir is not False:
        qc_dir = qc_dir or results_dir(
            "20260724b-mouse-embryo", "figures", "stage0")
        _plot_qc(stages, qc_dir)
    if verbose:
        print(f"manifest -> {output_dir / 'manifest.json'} all_pass={manifest['all_pass']}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", default=None,
                        help="comma-separated subset, default E9.5..E16.5")
    parser.add_argument("--include-low-gene-slice", action="store_true",
                        help="include E12.5_E1S3 despite its 17,337-gene panel")
    parser.add_argument("--no-qc-plot", action="store_true")
    args = parser.parse_args()
    stages = None if args.stages is None else [
        value.strip() for value in args.stages.split(",") if value.strip()
    ]
    excluded = set() if args.include_low_gene_slice else DEFAULT_EXCLUDED_FILES
    align_all(stages, excluded_files=excluded,
              qc_dir=False if args.no_qc_plot else None)


if __name__ == "__main__":
    main()
