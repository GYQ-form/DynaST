"""Domain boundary and trajectory visualizations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull

from dynast.viz.domain_mesh import write_domain_mesh_html


def add_domain_hulls(fig, coords, domains, *, max_points=1200, opacity=0.18,
                     seed=0):
    rng = np.random.default_rng(seed)
    coords = np.asarray(coords, dtype=np.float32)
    domains = np.asarray(domains).astype(str)
    for dom in sorted(np.unique(domains)):
        pts = coords[domains == dom]
        if pts.shape[0] < 4:
            continue
        if pts.shape[0] > max_points:
            pts = pts[rng.choice(pts.shape[0], size=max_points, replace=False)]
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        fig.add_trace(go.Mesh3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            i=hull.simplices[:, 0], j=hull.simplices[:, 1],
            k=hull.simplices[:, 2],
            name=dom, opacity=opacity,
        ))
    return fig


def write_domain_hulls_html(coords, domains, out_path, *, title="Domain hulls"):
    return write_domain_mesh_html(coords, domains, out_path, title=title,
                                  method="hull", show_points=False)


def write_centroid_trajectory_html(table, out_path, *, title="Domain centroids"):
    fig = go.Figure()
    add_centroid_trajectory_traces(fig, table)
    fig.update_layout(title=title, scene=dict(aspectmode="data"),
                      margin=dict(l=0, r=0, b=0, t=42))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path)
    return out_path


def add_centroid_trajectory_traces(fig, table, *, color_map=None,
                                   name_suffix=" centroid"):
    for dom, sub in table.groupby("domain"):
        sub = sub.sort_values("time")
        marker = {}
        line = {}
        if color_map and str(dom) in color_map:
            marker["color"] = color_map[str(dom)]
            line["color"] = color_map[str(dom)]
        fig.add_trace(go.Scatter3d(
            x=sub["centroid_x"], y=sub["centroid_y"], z=sub["centroid_z"],
            mode="lines+markers+text",
            text=sub["period"], textposition="top center",
            name=f"{dom}{name_suffix}", legendgroup=str(dom),
            marker=marker, line=line,
        ))
    return fig
