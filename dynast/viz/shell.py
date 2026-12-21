"""Whole-body shell helpers for the integrated 4D viewer."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from dynast.viz.domain_mesh import distfield_mesh, hull_mesh


def _sample(coords, max_points=4000, seed=0):
    pts = np.asarray(coords, dtype=np.float32)
    if pts.shape[0] <= int(max_points):
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(pts.shape[0], size=int(max_points), replace=False)
    return pts[idx]


def shell_mesh(coords, *, method="hull", grid=64, dist_tol_multiplier=2.5,
               max_points=4000, seed=0):
    """Return one domain-agnostic whole-body shell mesh."""
    pts = _sample(coords, max_points=max_points, seed=seed)
    method = str(method).lower()
    if pts.shape[0] < 4:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    if method == "distfield":
        try:
            return distfield_mesh(
                pts, grid=grid, dist_tol_multiplier=dist_tol_multiplier)
        except Exception:
            return hull_mesh(pts)
    if method != "hull":
        raise ValueError(f"unknown shell method: {method}")
    return hull_mesh(pts)


def add_shell_trace(fig, coords, *, method="hull", opacity=0.12,
                    color="#888888", name="Shell", grid=64,
                    dist_tol_multiplier=2.5, max_points=4000, seed=0):
    verts, faces = shell_mesh(
        coords, method=method, grid=grid,
        dist_tol_multiplier=dist_tol_multiplier, max_points=max_points,
        seed=seed)
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        return fig
    fig.add_trace(go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        name=name, color=color, opacity=float(opacity),
        hoverinfo="skip", showlegend=True, flatshading=True,
        lighting=dict(ambient=0.85, diffuse=0.25, specular=0.05,
                      roughness=0.95),
    ))
    return fig
