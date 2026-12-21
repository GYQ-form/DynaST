"""Multi-gene RGB-style overlays on voxel grids."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from .volume_render import grid_centers, voxelize


_COLORS = ["red", "green", "blue", "cyan", "magenta", "orange"]


def write_multi_gene_overlay_html(coords, gene_values, out_path, *, grid_size=36,
                                  smooth_sigma=1.0, title=""):
    """Write a compact overlay: top voxels per gene as colored 3D markers."""
    fig = build_multi_gene_overlay_fig(
        coords, gene_values, grid_size=grid_size, smooth_sigma=smooth_sigma,
        title=title)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path)
    return out_path


def build_multi_gene_overlay_fig(coords, gene_values, *, grid_size=36,
                                 smooth_sigma=1.0, title=""):
    """Build a compact overlay: top voxels per gene as colored 3D markers."""
    traces = []
    bounds = None
    for i, (gene, values) in enumerate(gene_values.items()):
        grid, edges = voxelize(coords, values, grid_size=grid_size,
                               bounds=bounds, smooth_sigma=smooth_sigma)
        if bounds is None:
            bounds = (np.array([e[0] for e in edges]),
                      np.array([e[-1] for e in edges]))
        centers = grid_centers(edges)
        X, Y, Z = np.meshgrid(*centers, indexing="ij")
        positive = grid[grid > 0]
        if positive.size == 0:
            continue
        cutoff = np.quantile(positive, 0.93)
        mask = grid >= cutoff
        val = grid[mask]
        size = 2.5 + 7.5 * (val / (val.max() + 1e-8))
        traces.append(go.Scatter3d(
            x=X[mask], y=Y[mask], z=Z[mask],
            mode="markers",
            marker=dict(size=size, color=_COLORS[i % len(_COLORS)],
                        opacity=0.38),
            name=str(gene),
        ))
    fig = go.Figure(data=traces)
    fig.update_layout(title=title, scene=dict(aspectmode="data"),
                      margin=dict(l=0, r=0, b=0, t=42))
    return fig
