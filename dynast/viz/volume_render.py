"""Voxelization and Plotly volume rendering for spatial expression clouds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter


def to_dense_vector(X, gene_idx: int) -> np.ndarray:
    col = X[:, gene_idx]
    if hasattr(col, "toarray"):
        col = col.toarray()
    return np.asarray(col, dtype=np.float32).reshape(-1)


def source_mask(adata, source: str | None = None) -> np.ndarray:
    if source is None or "source" not in adata.obs:
        return np.ones(adata.n_obs, dtype=bool)
    return adata.obs["source"].astype(str).to_numpy() == source


def get_source_arrays(adata, *, source: str, gene: str | None = None):
    mask = source_mask(adata, source)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)[mask]
    domain = adata.obs["domain"].astype(str).to_numpy()[mask]
    expr = None
    if gene is not None:
        j = list(adata.var_names).index(gene)
        expr = to_dense_vector(adata.X, j)[mask]
    return coords, expr, domain


def voxelize(coords, values=None, *, grid_size=40, bounds=None,
             smooth_sigma=1.0, log_values=True):
    """Map point values to a regular 3D grid.

    Returns ``(grid, edges)`` where grid stores mean value per occupied voxel.
    Empty voxels remain 0 after smoothing.
    """
    coords = np.asarray(coords, dtype=np.float32)
    if bounds is None:
        lo = coords.min(axis=0)
        hi = coords.max(axis=0)
        pad = np.maximum((hi - lo) * 0.02, 1e-6)
        bounds = (lo - pad, hi + pad)
    lo, hi = [np.asarray(x, dtype=np.float32) for x in bounds]
    bins = [np.linspace(lo[i], hi[i], grid_size + 1) for i in range(3)]
    counts, edges = np.histogramdd(coords, bins=bins)
    if values is None:
        grid = counts.astype(np.float32)
    else:
        vals = np.asarray(values, dtype=np.float32)
        if log_values:
            vals = np.log1p(np.clip(vals, 0, None))
        sums, _ = np.histogramdd(coords, bins=bins, weights=vals)
        grid = sums / np.maximum(counts, 1.0)
        grid[counts == 0] = 0.0
        grid = grid.astype(np.float32)
    if smooth_sigma and smooth_sigma > 0:
        grid = gaussian_filter(grid, sigma=float(smooth_sigma)).astype(np.float32)
    return grid, edges


def grid_centers(edges):
    return [(e[:-1] + e[1:]) / 2.0 for e in edges]


def volume_trace(grid, edges, *, colorscale="Magma", opacity=0.12,
                 surface_count=16):
    """Return one Plotly Volume trace for a voxel grid."""
    x, y, z = grid_centers(edges)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    values = np.asarray(grid, dtype=np.float32)
    vmax = float(np.nanmax(values))
    if vmax <= 0:
        isomin = 0.0
    else:
        positive = values[values > 0]
        isomin = float(np.quantile(positive, 0.65)) if positive.size else 0.0
    return go.Volume(
        x=X.ravel(), y=Y.ravel(), z=Z.ravel(), value=values.ravel(),
        isomin=isomin, isomax=vmax, opacity=float(opacity),
        surface_count=int(surface_count), colorscale=colorscale,
        caps=dict(x_show=False, y_show=False, z_show=False),
    )


def build_volume_fig(grid, edges, *, title="", colorscale="Viridis",
                     opacity=0.12, surface_count=16):
    fig = go.Figure(data=volume_trace(
        grid, edges, colorscale=colorscale, opacity=opacity,
        surface_count=surface_count))
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, b=0, t=42),
    )
    return fig


def write_volume_html(grid, edges, out_path, *, title="", colorscale="Viridis",
                      opacity=0.12, surface_count=16):
    out_path = Path(out_path)
    fig = build_volume_fig(
        grid, edges, title=title, colorscale=colorscale,
        opacity=opacity, surface_count=surface_count)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path)
    return out_path
