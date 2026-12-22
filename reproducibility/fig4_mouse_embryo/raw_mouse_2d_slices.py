"""Render every aligned E16.5 raw slice as a domain-colored 2D PNG."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from reproducibility.fig4_mouse_embryo.raw_mouse_3d_point_cloud import _load_aligned_points
from dynast.viz.domain_mesh import domain_color_map


def _load_aligned_slices(npz_path):
    """Load aligned points plus the raw slice metadata kept alongside them."""
    coords, codes, names = _load_aligned_points(npz_path)
    with np.load(npz_path, allow_pickle=True) as data:
        required = {"slice_index", "slice_names", "slice_numbers", "z_values"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"{npz_path} is missing arrays: {', '.join(missing)}")
        slice_index = np.asarray(data["slice_index"], dtype=np.int64)
        slice_names = np.asarray(data["slice_names"]).astype(str)
        slice_numbers = np.asarray(data["slice_numbers"], dtype=np.int64)
        z_values = np.asarray(data["z_values"], dtype=np.float32)
    n_slices = len(slice_names)
    if slice_index.ndim != 1 or len(slice_index) != len(coords):
        raise ValueError("slice_index must be one-dimensional and match spatial")
    if not (len(slice_numbers) == len(z_values) == n_slices):
        raise ValueError("slice metadata arrays must have the same length")
    if n_slices == 0 or np.any(slice_index < 0) or np.any(slice_index >= n_slices):
        raise ValueError("slice_index contains values outside slice metadata")
    if not np.all(np.isfinite(z_values)):
        raise ValueError("z_values contains non-finite values")
    return {
        "coords": coords,
        "codes": codes,
        "names": names,
        "slice_index": slice_index,
        "slice_names": slice_names,
        "slice_numbers": slice_numbers,
        "z_values": z_values,
    }


def _xy_bounds(coords, pad_fraction=0.035):
    points = np.asarray(coords, dtype=float)[:, :2]
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = span * float(pad_fraction)
    return np.column_stack([lo - pad, hi + pad])


def _slice_label(slice_name, number, z_value):
    stem = Path(str(slice_name)).stem
    if stem.endswith(".MOSTA"):
        stem = stem[:-len(".MOSTA")]
    return f"S{int(number):02d} | {stem} | z={float(z_value):g}"


def _legend_handles(domain_order, colors):
    return [
        Line2D(
            [0], [0], marker="s", linestyle="", markersize=5,
            markerfacecolor=colors[domain], markeredgewidth=0, label=domain)
        for domain in domain_order
    ]


def _scatter_slice(axis, coords, codes, names, colors, bounds, *,
                   point_size, alpha):
    counts_by_code = np.bincount(codes, minlength=len(names))
    ordered_codes = [
        int(code) for code, name in enumerate(names)
        if str(name) == "Cavity" and int(counts_by_code[code])
    ]
    ordered_codes.extend(
        int(code) for code, name in enumerate(names)
        if str(name) != "Cavity" and int(counts_by_code[code])
    )
    for code in ordered_codes:
        domain = str(names[code])
        points = coords[codes == code]
        domain_alpha = min(float(alpha), 0.14) if domain == "Cavity" else float(alpha)
        axis.scatter(
            points[:, 0], points[:, 1], c=colors[domain],
            s=float(point_size), alpha=domain_alpha, marker="s", linewidths=0,
            rasterized=True)
    axis.set_xlim(bounds[0, 0], bounds[0, 1])
    axis.set_ylim(bounds[1, 0], bounds[1, 1])
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])


def render_raw_mouse_2d_slices(npz_path, out_dir, *, point_size=0.45,
                               alpha=0.65, dpi=260, ncols=4):
    """Render all raw aligned slices without sampling, as PNG files only."""
    if float(point_size) <= 0:
        raise ValueError("point_size must be positive")
    if not 0 < float(alpha) <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if int(dpi) <= 0:
        raise ValueError("dpi must be positive")
    if int(ncols) < 1:
        raise ValueError("ncols must be positive")

    data = _load_aligned_slices(npz_path)
    coords = data["coords"]
    codes = data["codes"]
    names = data["names"]
    slice_index = data["slice_index"]
    slice_names = data["slice_names"]
    slice_numbers = data["slice_numbers"]
    z_values = data["z_values"]
    n_slices = len(slice_names)
    bounds = _xy_bounds(coords)
    domain_order = sorted({str(name) for name in names[codes]})
    colors = domain_color_map(domain_order)
    counts_by_slice = np.bincount(slice_index, minlength=n_slices)

    out_dir = Path(out_dir)
    figure_dir = out_dir / "figures"
    slice_dir = figure_dir / "slices"
    slice_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        _slice_label(name, number, z_value)
        for name, number, z_value in zip(slice_names, slice_numbers, z_values)
    ]

    ncols = min(int(ncols), n_slices)
    nrows = int(np.ceil(n_slices / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(3.9 * ncols, 3.55 * nrows + 2.2),
        squeeze=False)
    for index, (axis, label) in enumerate(zip(axes.ravel(), labels)):
        mask = slice_index == index
        _scatter_slice(
            axis, coords[mask], codes[mask], names, colors, bounds,
            point_size=point_size, alpha=alpha)
        axis.set_title(f"{label} | N={int(mask.sum()):,}", fontsize=10, pad=3)
    for axis in axes.ravel()[n_slices:]:
        axis.set_axis_off()
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.72,
                           wspace=0.08, hspace=0.20)
    figure.legend(
        handles=_legend_handles(domain_order, colors), loc="upper center",
        bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=7,
        ncol=min(6, len(domain_order)), columnspacing=1.1,
        handletextpad=0.25)
    figure.suptitle(
        "E16.5 raw Stage-0 aligned slices | domain-colored xy views | "
        "no subsampling", fontsize=15, y=0.735)
    atlas_path = figure_dir / "raw_E16p5_slices_atlas.png"
    figure.savefig(atlas_path, dpi=int(dpi), facecolor="white")
    plt.close(figure)

    single_paths = []
    for index, label in enumerate(labels):
        mask = slice_index == index
        figure, axis = plt.subplots(figsize=(9.5, 7.5))
        figure.subplots_adjust(left=0.04, right=0.98, bottom=0.05, top=0.77)
        _scatter_slice(
            axis, coords[mask], codes[mask], names, colors, bounds,
            point_size=point_size, alpha=alpha)
        axis.set_title(
            f"E16.5 raw aligned slice | {label} | N={int(mask.sum()):,}",
            fontsize=14, pad=5)
        axis.legend(
            handles=_legend_handles(domain_order, colors), loc="upper center",
            bbox_to_anchor=(0.5, 1.20), frameon=False, fontsize=7,
            ncol=min(6, len(domain_order)), columnspacing=1.0,
            handletextpad=0.25)
        safe_name = f"slice_{int(slice_numbers[index]):02d}_{Path(str(slice_names[index])).stem}"
        if safe_name.endswith(".MOSTA"):
            safe_name = safe_name[:-len(".MOSTA")]
        path = slice_dir / f"{safe_name}.png"
        figure.savefig(path, dpi=int(dpi), facecolor="white")
        plt.close(figure)
        single_paths.append(path)

    metadata = {
        "input_npz": str(npz_path),
        "coordinate_key": "spatial",
        "coordinate_description": "Stage-0 aligned common coordinates; xy only",
        "n_points": int(len(coords)),
        "n_slices": int(n_slices),
        "n_domains": int(len(domain_order)),
        "domain_order": domain_order,
        "slice_counts": [int(value) for value in counts_by_slice],
        "slices": [
            {
                "index": int(index),
                "slice_number": int(number),
                "slice_name": str(name),
                "z_value": float(z_value),
                "n_points": int(counts_by_slice[index]),
                "png": str(path),
            }
            for index, (number, name, z_value, path) in enumerate(
                zip(slice_numbers, slice_names, z_values, single_paths))
        ],
        "sampling": "none",
        "point_size": float(point_size),
        "alpha": float(alpha),
        "dpi": int(dpi),
        "ncols": int(ncols),
        "global_xy_bounds": bounds.tolist(),
        "atlas_png": str(atlas_path),
        "single_slice_dir": str(slice_dir),
    }
    metadata_path = out_dir / "raw_E16p5_slices_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2)
    metadata["summary_json"] = str(metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="aligned mouse stage NPZ")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--point-size", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--dpi", type=int, default=260)
    parser.add_argument("--ncols", type=int, default=4)
    args = parser.parse_args()
    output = render_raw_mouse_2d_slices(
        args.npz, args.out_dir, point_size=args.point_size,
        alpha=args.alpha, dpi=args.dpi, ncols=args.ncols)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
