"""2D slice views from 3D voxelized expression fields."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _slice_specs(grid, extents=None, *, projection="mid"):
    if extents is None:
        xr, yr, zr = [float(s) for s in grid.shape]
    else:
        xr, yr, zr = [float(x) for x in extents]
    if projection == "mid":
        mids = [s // 2 for s in grid.shape]
        return [
            (grid[:, :, mids[2]].T, "xy", "z-mid (x,y)", xr, yr),
            (grid[:, mids[1], :].T, "xz", "y-mid (x,z)", xr, zr),
            (grid[mids[0], :, :].T, "yz", "x-mid (y,z)", yr, zr),
        ]
    if projection == "mip":
        return [
            (np.max(grid, axis=2).T, "xy", "z-MIP (x,y)", xr, yr),
            (np.max(grid, axis=1).T, "xz", "y-MIP (x,z)", xr, zr),
            (np.max(grid, axis=0).T, "yz", "x-MIP (y,z)", yr, zr),
        ]
    if projection in {"mean", "sum"}:
        reducer = np.mean if projection == "mean" else np.sum
        label = "mean" if projection == "mean" else "sum"
        return [
            (reducer(grid, axis=2).T, "xy", f"z-{label} (x,y)", xr, yr),
            (reducer(grid, axis=1).T, "xz", f"y-{label} (x,z)", xr, zr),
            (reducer(grid, axis=0).T, "yz", f"x-{label} (y,z)", yr, zr),
        ]
    raise ValueError("projection must be 'mid', 'mip', 'mean', or 'sum'")


def _ranges_from_edges(edges):
    return tuple(float(e[-1] - e[0]) for e in edges)


def write_orthogonal_slices_png(grid, out_path, *, title="", cmap="magma",
                                extents=None, projection="mid"):
    out_path = Path(out_path)
    slices = _slice_specs(
        np.asarray(grid), extents=extents, projection=projection)
    width_ratios = [max(w, 1e-6) for _img, _name, _label, w, _h in slices]
    fig_w = max(8.0, 3.0 * sum(width_ratios) / max(width_ratios))
    fig, axes = plt.subplots(
        1, 3, figsize=(fig_w, 3.2), constrained_layout=True,
        gridspec_kw={"width_ratios": width_ratios})
    vmax = max(float(np.nanmax(img)) for img, *_rest in slices)
    vmax = vmax if vmax > 0 else 1.0
    for ax, (img, _name, label, w, h) in zip(axes, slices):
        im = ax.imshow(
            img, origin="lower", cmap=cmap, vmin=0, vmax=vmax,
            extent=[0, w, 0, h], aspect="equal")
        ax.set_title(f"{label}\n{w:.2f} x {h:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def write_orthogonal_slice_frames(grid, out_dir, prefix, *, title="",
                                  cmap="magma", extents=None, vmin=0.0,
                                  vmax=None, colorbar_label=None, dpi=180,
                                  projection="mid"):
    """Write separate xy/xz/yz slice PNGs with physical aspect ratios."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slices = _slice_specs(
        np.asarray(grid), extents=extents, projection=projection)
    if vmax is None:
        vmax = float(np.nanmax(grid)) if np.nanmax(grid) > 0 else 1.0
    paths = {}
    for img, name, label, w, h in slices:
        fig_w = max(3.0, min(9.0, 4.0 * w / max(h, 1e-6)))
        fig_h = max(3.0, min(9.0, 4.0 * h / max(w, 1e-6)))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
        im = ax.imshow(
            img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
            extent=[0, w, 0, h], aspect="equal")
        ax.set_title(f"{title} / {label}")
        ax.set_xticks([])
        ax.set_yticks([])
        colorbar = fig.colorbar(im, ax=ax, shrink=0.8)
        if colorbar_label:
            colorbar.set_label(colorbar_label)
        path = out_dir / f"{prefix}_{name}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths[name] = path
    return paths


def write_slice_timeseries_panel(grids, hours, out_prefix, *, view, gene="",
                                 cmap="magma", extents=None, vmin=0.0,
                                 vmax=None, ncols=6, dpi=300,
                                 time_labels=None, projection="mid"):
    """Write one publication-scale panel containing every time for one view."""
    grids = [np.asarray(grid) for grid in grids]
    hours = list(hours)
    if not grids or len(grids) != len(hours):
        raise ValueError("grids and hours must be non-empty and have equal length")
    if time_labels is None:
        time_labels = [f"{float(hour):g} h AEL" for hour in hours]
    else:
        time_labels = list(time_labels)
        if len(time_labels) != len(hours):
            raise ValueError("time_labels and hours must have equal length")
    if view not in {"xy", "xz", "yz"}:
        raise ValueError(f"unknown slice view: {view!r}")
    ncols = max(1, min(int(ncols), len(grids)))
    nrows = int(math.ceil(len(grids) / ncols))
    first = {
        spec[1]: spec for spec in _slice_specs(
            grids[0], extents, projection=projection)
    }[view]
    _img, _name, label, width, height = first
    panel_h = max(1.55, 2.8 * height / max(width, 1e-6) + 0.45)
    fig = plt.figure(figsize=(3.0 * ncols + 1.0, panel_h * nrows + 0.8))
    axes = np.asarray([
        fig.add_subplot(nrows, ncols, i + 1)
        for i in range(nrows * ncols)
    ]).reshape(nrows, ncols)
    if vmax is None:
        vmax = max(float(np.nanmax(grid)) for grid in grids)
        vmax = vmax if vmax > vmin else vmin + 1.0
    image = None
    for ax, grid, time_label in zip(axes.ravel(), grids, time_labels):
        img, _name, _label, width, height = {
            spec[1]: spec for spec in _slice_specs(
                grid, extents, projection=projection)
        }[view]
        image = ax.imshow(
            img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
            extent=[0, width, 0, height], aspect="equal")
        ax.set_title(str(time_label), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(grids):]:
        ax.set_axis_off()
    fig.subplots_adjust(left=0.015, right=0.925, bottom=0.025, top=0.91,
                        wspace=0.05, hspace=0.22)
    color_ax = fig.add_axes([0.945, 0.13, 0.012, 0.70])
    colorbar = fig.colorbar(image, cax=color_ax)
    colorbar.set_label("Expression", fontsize=9)
    title = f"{gene} / {label}" if gene else label
    fig.suptitle(title, fontsize=14, y=0.975)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "png": out_prefix.with_suffix(".png"),
        "svg": out_prefix.with_suffix(".svg"),
    }
    fig.savefig(paths["png"], dpi=dpi)
    fig.savefig(paths["svg"])
    plt.close(fig)
    return paths


def build_slices_fig(grid, *, title="", z_index=None, colorscale="Magma"):
    """Build interactive orthogonal slice heatmaps from a 3D grid."""
    grid = np.asarray(grid, dtype=np.float32)
    mids = [s // 2 for s in grid.shape]
    if z_index is not None:
        mids[2] = int(np.clip(z_index, 0, grid.shape[2] - 1))
    slices = [
        (grid[mids[0], :, :].T, f"x={mids[0]}"),
        (grid[:, mids[1], :].T, f"y={mids[1]}"),
        (grid[:, :, mids[2]].T, f"z={mids[2]}"),
    ]
    vmax = float(np.nanmax(grid)) if np.nanmax(grid) > 0 else 1.0
    fig = make_subplots(rows=1, cols=3, subplot_titles=[s[1] for s in slices])
    for i, (img, _label) in enumerate(slices, start=1):
        fig.add_trace(go.Heatmap(
            z=img, colorscale=colorscale, zmin=0, zmax=vmax,
            showscale=(i == 3), colorbar=dict(thickness=12, len=0.75)),
            row=1, col=i)
    fig.update_layout(title=title, margin=dict(l=20, r=20, b=20, t=50))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, scaleanchor=None)
    return fig
