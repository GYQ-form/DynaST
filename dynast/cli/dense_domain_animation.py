"""Per-domain mesh morphology animation from dense h5ad predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import plotly.graph_objects as go

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.viz.domain_mesh import (
    domain_color_map,
    domain_mesh_frame_traces,
    parse_domains_arg,
)


DOMAIN_COLORS = {
    "CNS": "#1f77b4",
    "carcass": "#8c564b",
    "epidermis": "#d62728",
    "fat body": "#9467bd",
    "midgut": "#ff7f0e",
    "muscle": "#2ca02c",
}


def _resolve_path(path, base_dir):
    p = Path(path)
    if p.exists():
        return p
    q = Path(base_dir) / p.name
    if q.exists():
        return q
    return Path(base_dir) / p


def _frame_rows(dense_dir):
    manifest, rows = dense_manifest(dense_dir)
    out = []
    for row in rows:
        out.append({
            **row,
            "time_raw": float(row["time_raw"]),
            "time_label": str(row["time_label"]),
            "path": _resolve_path(row["path"], dense_dir),
        })
    return manifest, sorted(out, key=lambda r: r["time_raw"])


def _load_frame(path, *, source="model", domains=None,
                max_points_per_domain=3000, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.read_h5ad(path)
    src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
    dom = a.obs["domain"].astype(str).to_numpy()
    coords = np.asarray(a.obsm["spatial"], dtype=np.float32)
    out = {}
    selected_domains = parse_domains_arg(domains)
    domain_order = selected_domains or sorted(set(dom))
    for domain in domain_order:
        idx = np.where((src == source) & (dom == domain))[0]
        if idx.size > max_points_per_domain:
            idx = rng.choice(idx, size=max_points_per_domain, replace=False)
        if idx.size:
            out[domain] = coords[idx]
    return out


def _bounds(frames):
    vals = [pts for frame in frames for pts in frame.values() if pts.size]
    coords = np.vstack(vals)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    pad = np.maximum((hi - lo) * 0.02, 1e-6)
    return lo - pad, hi + pad


def _animation_color_map(domains):
    colors = domain_color_map(domains)
    colors.update({
        domain: color for domain, color in DOMAIN_COLORS.items()
        if domain in colors
    })
    return colors


def _empty_mesh_trace(domain, color_map):
    empty_f = np.empty(0, dtype=np.int32)
    empty_x = np.empty(0, dtype=np.float32)
    return go.Mesh3d(
        x=empty_x, y=empty_x, z=empty_x,
        i=empty_f, j=empty_f, k=empty_f,
        name=str(domain), legendgroup=str(domain),
        color=color_map[str(domain)],
        opacity=0.0, hoverinfo="name", showlegend=True,
    )


def _mesh_traces(frame, domain_order, *, method="distfield", grid=32,
                 max_points_per_domain=2500, opacity=0.32, seed=0,
                 dist_tol_multiplier=1.1, color_map=None):
    color_map = color_map or _animation_color_map(domain_order)
    coords, domains = [], []
    for domain in domain_order:
        pts = frame.get(domain)
        if pts is None or pts.size == 0:
            continue
        coords.append(pts)
        domains.extend([domain] * pts.shape[0])
    if not coords:
        return [_empty_mesh_trace(d, color_map) for d in domain_order]
    coords = np.vstack(coords)
    domains = np.asarray(domains, dtype=str)
    return list(domain_mesh_frame_traces(
        coords, domains, domain_order,
        method=method, grid=grid, max_points=max_points_per_domain,
        opacity=opacity, seed=seed, color_map=color_map,
        dist_tol_multiplier=dist_tol_multiplier,
        alpha_multiplier=dist_tol_multiplier * 5.0))


def _mesh_frames(frames, domain_order, *, method="distfield", grid=32,
                 max_points_per_domain=2500, opacity=0.32, seed=0,
                 dist_tol_multiplier=1.1, color_map=None):
    out = []
    for k, frame in enumerate(frames):
        out.append(_mesh_traces(
            frame, domain_order, method=method, grid=grid,
            max_points_per_domain=max_points_per_domain, opacity=opacity,
            seed=seed + k, dist_tol_multiplier=dist_tol_multiplier,
            color_map=color_map))
    return out


def _visibility_buttons(domains):
    buttons = [
        dict(label="All domains", method="restyle",
             args=[{"visible": [True] * len(domains)}])
    ]
    for i, domain in enumerate(domains):
        visible = [False] * len(domains)
        visible[i] = True
        buttons.append(dict(label=str(domain), method="restyle",
                            args=[{"visible": visible}]))
    return buttons


def _write_html(frames, mesh_frames, time_labels, out_html, domain_order):
    domains = list(domain_order)
    lo, hi = _bounds(frames)
    plot_frames = [
        go.Frame(data=mesh_traces, name=str(time_label))
        for mesh_traces, time_label in zip(mesh_frames, time_labels)
    ]
    fig = go.Figure(data=plot_frames[0].data, frames=plot_frames)
    fig.update_layout(
        title="Selected-domain morphology over biological time (geometry QC)",
        scene=dict(
            aspectmode="data",
            xaxis=dict(range=[float(lo[0]), float(hi[0])]),
            yaxis=dict(range=[float(lo[1]), float(hi[1])]),
            zaxis=dict(range=[float(lo[2]), float(hi[2])]),
        ),
        updatemenus=[dict(type="buttons", buttons=[
            dict(label="Play", method="animate",
                 args=[None, {"frame": {"duration": 650, "redraw": True},
                              "fromcurrent": True}])
        ], x=0.0, y=1.05),
            dict(type="dropdown", buttons=_visibility_buttons(domains),
                 direction="down", x=0.16, y=1.05, showactive=True)],
        sliders=[dict(steps=[
            dict(method="animate", args=[[f.name], {"mode": "immediate",
                                                    "frame": {"duration": 0,
                                                               "redraw": True}}],
                 label=f.name)
            for f in plot_frames
        ])],
        margin=dict(l=0, r=0, b=0, t=42),
    )
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html)
    return out_html


def _trace_vertices_faces(trace):
    verts = np.column_stack([
        np.asarray(trace.x, dtype=float),
        np.asarray(trace.y, dtype=float),
        np.asarray(trace.z, dtype=float),
    ])
    faces = np.column_stack([
        np.asarray(trace.i, dtype=int),
        np.asarray(trace.j, dtype=int),
        np.asarray(trace.k, dtype=int),
    ])
    return verts, faces


def _set_equal_3d(ax, lo, hi):
    center = (lo + hi) / 2.0
    radius = float(np.max(hi - lo) / 2.0)
    radius = max(radius, 1e-6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def _domain_bounds(frames, domain):
    vals = [frame[domain] for frame in frames
            if domain in frame and frame[domain].size]
    if not vals:
        return None
    coords = np.vstack(vals)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    pad = np.maximum((hi - lo) * 0.04, 1e-6)
    return lo - pad, hi + pad


def _write_gif(frames, mesh_frames, time_labels, out_gif, domain_order, *,
               duration=0.65, elev=18.0, azim=-62.0):
    domains = list(domain_order)
    domain_bounds = {d: _domain_bounds(frames, d) for d in domains}
    images = []
    n_cols = min(3, max(1, len(domains)))
    n_rows = int(np.ceil(len(domains) / n_cols))
    fig = plt.figure(figsize=(3.2 * n_cols, 2.9 * n_rows),
                     constrained_layout=True)
    axes = [
        fig.add_subplot(n_rows, n_cols, i + 1, projection="3d")
        for i in range(len(domains))
    ]
    for mesh_traces, time_label in zip(mesh_frames, time_labels):
        trace_by_name = {str(trace.name): trace for trace in mesh_traces}
        for ax, domain in zip(axes, domains):
            ax.clear()
            trace = trace_by_name.get(domain)
            if trace is None:
                ax.set_axis_off()
                continue
            verts, faces = _trace_vertices_faces(trace)
            if verts.size == 0 or faces.size == 0:
                ax.set_axis_off()
                continue
            polys = verts[faces]
            coll = Poly3DCollection(
                polys, facecolor=trace.color, edgecolor="#ffffff",
                linewidths=0.08, alpha=max(float(trace.opacity or 0.32), 0.55))
            ax.add_collection3d(coll)
            bounds = domain_bounds.get(domain)
            if bounds is not None:
                _set_equal_3d(ax, bounds[0], bounds[1])
            ax.view_init(elev=float(elev), azim=float(azim))
            ax.set_axis_off()
            ax.set_title(str(domain), fontsize=9)
        for ax in axes[len(domains):]:
            ax.clear()
            ax.set_axis_off()
        fig.suptitle(
            f"Selected-domain geometry QC · {time_label}", fontsize=12)
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, images, duration=float(duration))
    return out_gif


def write_domain_animation(dense_dir, out_dir, *, source="model",
                           domains=None,
                           max_points_per_domain=2500, seed=0,
                           method="distfield", grid=32, opacity=0.32,
                           dist_tol_multiplier=1.1, gif_elev=18.0,
                           gif_azim=-62.0):
    _manifest, rows = _frame_rows(dense_dir)
    selected_domains = parse_domains_arg(domains)
    frames, time_labels = [], []
    for k, row in enumerate(rows):
        frames.append(_load_frame(
            row["path"], source=source, domains=selected_domains,
            max_points_per_domain=max_points_per_domain, seed=seed + k))
        time_labels.append(str(row["time_label"]))
    domain_order = selected_domains or sorted({d for frame in frames for d in frame})
    if not any(frame for frame in frames):
        raise ValueError(
            f"no cells found for source={source!r}, domains={domain_order!r}")
    color_map = _animation_color_map(domain_order)
    mesh_frames = _mesh_frames(
        frames, domain_order, method=method, grid=grid,
        max_points_per_domain=max_points_per_domain, opacity=opacity,
        seed=seed, dist_tol_multiplier=dist_tol_multiplier,
        color_map=color_map)
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    html = _write_html(
        frames, mesh_frames, time_labels,
        fig_dir / "anim_domains.html", domain_order)
    gif = _write_gif(
        frames, mesh_frames, time_labels,
        fig_dir / "anim_domains.gif", domain_order,
        elev=gif_elev, azim=gif_azim)
    return {
        "html": str(html),
        "gif": str(gif),
        "domains": list(domain_order),
        "time_labels": list(time_labels),
        "interpretation": "geometry QC only",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--source", default="model")
    ap.add_argument("--domains", default="all",
                    help="comma-separated domain subset; default all")
    ap.add_argument("--max_points_per_domain", type=int, default=2500)
    ap.add_argument("--mesh_method", choices=["distfield", "alpha", "hull"],
                    default="distfield")
    ap.add_argument("--mesh_grid", type=int, default=32)
    ap.add_argument("--mesh_tightness", type=float, default=1.1)
    ap.add_argument("--mesh_opacity", type=float, default=0.32)
    ap.add_argument("--gif_elev", type=float, default=18.0)
    ap.add_argument("--gif_azim", type=float, default=-62.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    output = write_domain_animation(
        args.dense_dir, args.out_dir, source=args.source,
        domains=args.domains,
        max_points_per_domain=args.max_points_per_domain, seed=args.seed,
        method=args.mesh_method, grid=args.mesh_grid,
        opacity=args.mesh_opacity, dist_tol_multiplier=args.mesh_tightness,
        gif_elev=args.gif_elev, gif_azim=args.gif_azim)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
