"""Render an unsampled aligned mouse stage as a domain-colored 3D PNG."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from dynast.viz.domain_mesh import domain_color_map


VIEW_SPECS = {
    "left_oblique": {"label": "left oblique", "elev": 40.0, "azim": -62.0},
    "right_oblique": {"label": "right oblique", "elev": 40.0, "azim": 118.0},
    "dorsal_oblique": {"label": "dorsal oblique", "elev": 68.0, "azim": -62.0},
    "ventral_oblique": {"label": "ventral oblique", "elev": -20.0, "azim": -62.0},
}


def _load_aligned_points(npz_path):
    """Load all aligned Stage-0 bins and their encoded domain labels."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=True) as data:
        required = {"spatial", "annotation_codes", "annotation_names"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"{npz_path} is missing arrays: {', '.join(missing)}")
        coords = np.asarray(data["spatial"], dtype=np.float32)
        codes = np.asarray(data["annotation_codes"], dtype=np.int64)
        names = np.asarray(data["annotation_names"]).astype(str)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("spatial must have shape [N, 3]")
    if codes.ndim != 1 or len(codes) != len(coords):
        raise ValueError("annotation_codes must be one-dimensional and match spatial")
    if len(names) == 0 or np.any(codes < 0) or np.any(codes >= len(names)):
        raise ValueError("annotation_codes contains values outside annotation_names")
    if not np.all(np.isfinite(coords)):
        raise ValueError("spatial contains non-finite coordinates")
    return coords, codes, names


def _equal_bounds(coords, pad_fraction=0.035):
    lo = np.min(coords, axis=0)
    hi = np.max(coords, axis=0)
    center = (lo + hi) / 2.0
    radius = max(float(np.max(hi - lo)) / 2.0, 1e-6)
    radius *= 1.0 + float(pad_fraction)
    return np.column_stack([center - radius, center + radius])


def _style_axis(axis, bounds, view):
    axis.set_xlim(*bounds[0])
    axis.set_ylim(*bounds[1])
    axis.set_zlim(*bounds[2])
    axis.set_box_aspect((1, 1, 1))
    spec = VIEW_SPECS[view]
    axis.view_init(elev=spec["elev"], azim=spec["azim"])
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_zticks([])
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((0.96, 0.97, 0.98, 0.65))
        pane.set_edgecolor((0.55, 0.58, 0.62, 0.65))
    axis.grid(False)


def _domain_counts(codes, names):
    counts = np.bincount(codes, minlength=len(names))
    return {
        str(name): int(count)
        for name, count in zip(names, counts)
        if int(count) > 0
    }


def render_raw_mouse_3d_point_cloud(npz_path, out_path, *,
                                     view="dorsal_oblique", point_size=0.4,
                                     alpha=0.65, dpi=360):
    """Render every bin in an aligned mouse NPZ without sampling.

    ``Cavity`` remains in the plot because the requested raw point cloud is
    complete. It is drawn first with lower opacity to preserve visibility of
    the annotated embryonic tissues.
    """
    if view not in VIEW_SPECS:
        raise ValueError(f"unknown view {view!r}; choices are {sorted(VIEW_SPECS)}")
    if float(point_size) <= 0:
        raise ValueError("point_size must be positive")
    if not 0 < float(alpha) <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if int(dpi) <= 0:
        raise ValueError("dpi must be positive")
    out_path = Path(out_path)
    if out_path.suffix.lower() != ".png":
        raise ValueError("out_path must end with .png; raw point clouds are PNG-only")

    coords, codes, names = _load_aligned_points(npz_path)
    counts = _domain_counts(codes, names)
    counts_by_code = np.bincount(codes, minlength=len(names))
    domain_order = sorted(counts)
    colors = domain_color_map(domain_order)
    ordered_codes = [
        int(code) for code, name in enumerate(names)
        if str(name) == "Cavity" and int(counts_by_code[code])
    ]
    ordered_codes.extend(
        int(code) for code, name in enumerate(names)
        if str(name) != "Cavity" and int(counts_by_code[code]))

    figure = plt.figure(figsize=(15.0, 12.0))
    axis = figure.add_subplot(111, projection="3d")
    for code in ordered_codes:
        domain = str(names[code])
        point_indices = np.flatnonzero(codes == code)
        points = coords[point_indices]
        domain_alpha = min(float(alpha), 0.14) if domain == "Cavity" else float(alpha)
        axis.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=colors[domain], s=float(point_size), alpha=domain_alpha,
            marker="o", linewidths=0, depthshade=False, rasterized=True)
    _style_axis(axis, _equal_bounds(coords), view)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.77)
    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=5,
            markerfacecolor=colors[domain], markeredgewidth=0, label=domain)
        for domain in domain_order
    ]
    figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        frameon=False, fontsize=8, ncol=6, columnspacing=1.0,
        handletextpad=0.25)
    figure.suptitle(
        "E16.5 raw Stage-0 aligned 3D point cloud | "
        f"N={len(coords):,} bins | no subsampling | {VIEW_SPECS[view]['label']} view",
        fontsize=15, y=0.815)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=int(dpi), facecolor="white")
    plt.close(figure)

    metadata = {
        "input_npz": str(npz_path),
        "output_png": str(out_path),
        "coordinate_key": "spatial",
        "coordinate_description": "Stage-0 aligned common coordinates",
        "n_points": int(len(coords)),
        "n_domains": int(len(counts)),
        "domain_counts": counts,
        "cavity_included": "Cavity" in counts,
        "sampling": "none",
        "view": {"name": view, **VIEW_SPECS[view]},
        "point_size": float(point_size),
        "alpha": float(alpha),
        "dpi": int(dpi),
        "global_equal_xyz_bounds": _equal_bounds(coords).tolist(),
    }
    metadata_path = out_path.with_name(f"{out_path.stem}_summary.json")
    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2)
    metadata["summary_json"] = str(metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="aligned mouse stage NPZ")
    parser.add_argument("--out", required=True, help="output PNG path")
    parser.add_argument("--view", choices=sorted(VIEW_SPECS),
                        default="dorsal_oblique")
    parser.add_argument("--point-size", type=float, default=0.4)
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--dpi", type=int, default=360)
    args = parser.parse_args()
    output = render_raw_mouse_3d_point_cloud(
        args.npz, args.out, view=args.view, point_size=args.point_size,
        alpha=args.alpha, dpi=args.dpi)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
