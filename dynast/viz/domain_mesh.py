"""Non-convex domain mesh helpers for 3D spatial domain visualization."""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, cKDTree


def _as_coords(coords):
    pts = np.asarray(coords, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"coords must be [N,3], got {pts.shape}")
    return pts


def _bounds(coords, pad=0.05):
    lo = coords.min(axis=0).astype(np.float32)
    hi = coords.max(axis=0).astype(np.float32)
    span = np.maximum(hi - lo, 1e-6).astype(np.float32)
    return lo - float(pad) * span, hi + float(pad) * span


def _avg_nn_distance(coords):
    if coords.shape[0] < 2:
        return 1.0
    kd = cKDTree(coords)
    dist = kd.query(coords, k=2)[0][:, 1]
    finite = dist[np.isfinite(dist) & (dist > 0)]
    if finite.size == 0:
        return 1.0
    return float(np.mean(finite))


def distfield_mesh(coords, *, grid=64, dist_tol_multiplier=2.0, pad=0.05):
    """Build a point-cloud boundary from an unsigned nearest-cell distance field."""
    pts = _as_coords(coords)
    if pts.shape[0] < 4:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    from skimage.measure import marching_cubes

    grid = int(grid)
    if grid < 8:
        raise ValueError("grid must be >= 8")
    lo, hi = _bounds(pts, pad=pad)
    xs = [np.linspace(lo[c], hi[c], grid, dtype=np.float32) for c in range(3)]
    gx, gy, gz = np.meshgrid(*xs, indexing="ij")
    query = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    kd = cKDTree(pts)
    dist = kd.query(query)[0].reshape(grid, grid, grid).astype(np.float32)
    level = _avg_nn_distance(pts) * float(dist_tol_multiplier)
    if not (float(dist.min()) < level < float(dist.max())):
        return hull_mesh(pts)
    verts, faces, _normals, _values = marching_cubes(dist, level=level)
    verts = lo + verts.astype(np.float32) / float(grid - 1) * (hi - lo)
    return verts.astype(np.float32), faces.astype(np.int32)


def alpha_shape_mesh(coords, *, alpha_multiplier=14.0, min_faces=100,
                     max_retry=5, fallback_grid=64):
    """Build an Open3D alpha-shape mesh, falling back to distance-field mesh."""
    pts = _as_coords(coords)
    if pts.shape[0] < 4:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    try:
        import open3d as o3d
    except Exception:
        return distfield_mesh(pts, grid=fallback_grid)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    avg = float(np.mean(pcd.compute_nearest_neighbor_distance()))
    alpha = max(avg * float(alpha_multiplier), 1e-6)
    best_v = np.empty((0, 3), dtype=np.float32)
    best_f = np.empty((0, 3), dtype=np.int32)
    for _ in range(int(max_retry)):
        try:
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                pcd, alpha)
            v = np.asarray(mesh.vertices, dtype=np.float32)
            f = np.asarray(mesh.triangles, dtype=np.int32)
            if f.shape[0] > best_f.shape[0]:
                best_v, best_f = v, f
            if f.shape[0] >= int(min_faces) and v.shape[0] >= 10:
                return v, f
        except Exception:
            pass
        alpha *= 1.5
    if best_f.shape[0] > 0:
        return best_v, best_f
    return distfield_mesh(pts, grid=fallback_grid)


def hull_mesh(coords):
    """Convex-hull mesh kept as a coarse comparison path."""
    pts = _as_coords(coords)
    if pts.shape[0] < 4:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    return pts.astype(np.float32), hull.simplices.astype(np.int32)


def mesh_for_domain(coords, *, method="distfield", grid=64,
                    dist_tol_multiplier=2.0, alpha_multiplier=14.0):
    method = str(method).lower()
    if method == "distfield":
        return distfield_mesh(coords, grid=grid,
                              dist_tol_multiplier=dist_tol_multiplier)
    if method == "alpha":
        return alpha_shape_mesh(coords, alpha_multiplier=alpha_multiplier,
                                fallback_grid=grid)
    if method == "hull":
        return hull_mesh(coords)
    raise ValueError(f"unknown mesh method: {method}")


def voxel_occupancy_volume(coords, *, grid_size=64, dist_tol_multiplier=2.0,
                           pad=0.05):
    """Distance-field occupied volume: count dist<thr voxels times voxel volume."""
    pts = _as_coords(coords)
    if pts.shape[0] == 0:
        return np.nan, 0
    grid_size = int(grid_size)
    lo, hi = _bounds(pts, pad=pad)
    xs = [np.linspace(lo[c], hi[c], grid_size, dtype=np.float32)
          for c in range(3)]
    gx, gy, gz = np.meshgrid(*xs, indexing="ij")
    query = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    dist = cKDTree(pts).query(query)[0]
    thr = _avg_nn_distance(pts) * float(dist_tol_multiplier)
    occ = int(np.count_nonzero(dist < thr))
    voxel_size = (hi - lo) / float(max(grid_size - 1, 1))
    volume = float(occ * np.prod(voxel_size))
    return volume, occ


def domain_color_map(domains):
    palette = (
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2",
        "#b279a2", "#ff9da6", "#9d755d", "#bab0ac",
        "#003f5c", "#ffa600", "#bc5090", "#00a087",
    )
    names = sorted({str(d) for d in domains})
    colors = {}
    for i, domain in enumerate(names):
        if i < len(palette):
            colors[domain] = palette[i]
            continue
        # Keep colors deterministic and unique when a source vocabulary is
        # larger than the hand-tuned base palette.
        hue = ((i - len(palette)) + 0.5) / max(len(names) - len(palette), 1)
        rgb = colorsys.hsv_to_rgb(hue % 1.0, 0.68, 0.82)
        colors[domain] = "#%02x%02x%02x" % tuple(round(channel * 255) for channel in rgb)
    return colors


# Muted, organ-specific colors matched to the supplied mouse embryo atlas.
# Keep the mapping semantic (rather than alphabetical) so colors remain stable
# when a domain is absent from an individual developmental frame.
MOUSE_REFERENCE_DOMAIN_COLORS = {
    "AGM": "#413283",
    "Adipose tissue": "#80133c",
    "Adrenal gland": "#943780",
    "Blood vessel": "#979227",
    "Bone": "#1b2d18",
    "Brain": "#bf6f30",
    "Branchial arch": "#90774f",
    "Cartilage": "#324355",
    "Cartilage primordium": "#599a3d",
    "Choroid plexus": "#693985",
    "Connective tissue": "#5fa88d",
    "Dermomyotome": "#b9395f",
    "Dorsal root ganglion": "#8b4a29",
    "Epidermis": "#3b4e9d",
    "Eye": "#7ba22e",
    "Facial nerve": "#ad6632",
    "GI tract": "#49428a",
    "Head mesenchyme": "#9e8660",
    "Heart": "#972147",
    "Inner ear": "#81b9c0",
    "Jaw and tooth": "#905a98",
    "Kidney": "#7cb3d3",
    "Liver": "#7e2b7b",
    "Lung": "#75a434",
    "Lung primordium": "#8cae43",
    "Meninges": "#c1b73d",
    "Mesenchyme": "#665c29",
    "Mesentery": "#a69b42",
    "Mesothelium": "#c66e73",
    "Mucosal epithelium": "#445ea9",
    "Muscle": "#741a33",
    "Notochord": "#bb6a78",
    "Olfactory epithelium": "#6d8cce",
    "Ovary": "#6194b6",
    "Pancreas": "#769f35",
    "Pancreas primordium": "#688527",
    "Primitive gut tube": "#868dc4",
    "Sclerotome": "#3c5880",
    "Smooth muscle": "#ba4444",
    "Spinal cord": "#e2c7aa",
    "Surface ectoderm": "#516db7",
    "Sympathetic nerve": "#984b21",
    "Testis": "#5c80a4",
    "Thymus": "#6a468e",
    "Urethra": "#5c9396",
    "Urogenital ridge": "#6c60a2",
    "Cavity": "#d0d0d0",
}


def mouse_reference_domain_color_map(domains):
    """Return reference-atlas colors with deterministic fallback for new domains."""
    names = sorted({str(d) for d in domains})
    fallback = domain_color_map([name for name in names
                                 if name not in MOUSE_REFERENCE_DOMAIN_COLORS])
    return {
        name: (MOUSE_REFERENCE_DOMAIN_COLORS[name]
               if name in MOUSE_REFERENCE_DOMAIN_COLORS else fallback[name])
        for name in names
    }


def parse_domains_arg(domains):
    if domains is None:
        return None
    if isinstance(domains, str):
        text = domains.strip()
        if not text or text.lower() == "all":
            return None
        return [x.strip() for x in text.split(",") if x.strip()]
    out = [str(x).strip() for x in domains if str(x).strip()]
    return out or None


def filter_domain_points(coords, domains, selected_domains=None):
    pts = _as_coords(coords)
    dom = np.asarray(domains).astype(str)
    selected = parse_domains_arg(selected_domains)
    if selected is None:
        return pts, dom
    keep = np.isin(dom, np.asarray(selected, dtype=str))
    return pts[keep], dom[keep]


def write_domain_mesh_html(coords, domains, out_path, *, title="Domain mesh",
                           domains_filter=None, method="distfield", grid=64,
                           max_points=2500, opacity=0.28, seed=0,
                           show_points=True):
    fig = build_domain_mesh_fig(
        coords, domains, title=title, domains_filter=domains_filter,
        method=method, grid=grid, max_points=max_points, opacity=opacity,
        seed=seed, show_points=show_points)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path)
    return out_path


def _empty_mesh_trace(dom, color, opacity):
    empty_f = np.empty(0, dtype=np.int32)
    empty_x = np.empty(0, dtype=np.float32)
    return go.Mesh3d(
        x=empty_x, y=empty_x, z=empty_x,
        i=empty_f, j=empty_f, k=empty_f,
        name=str(dom), legendgroup=str(dom), color=color,
        opacity=float(opacity), hoverinfo="name", showlegend=True,
    )


def domain_mesh_frame_traces(coords, domains, domain_order, *, method="distfield",
                             grid=36, max_points=1500, opacity=0.30, seed=0,
                             color_map=None, dist_tol_multiplier=1.1,
                             alpha_multiplier=6.0):
    """Return exactly one Mesh3d trace per domain in ``domain_order``.

    Empty / too-small / degenerate domains get an empty Mesh3d placeholder so
    Plotly animation frames keep a stable trace count and order.
    """
    rng = np.random.default_rng(seed)
    coords, domains = filter_domain_points(coords, domains, None)
    domain_order = [str(d) for d in domain_order]
    colors = color_map or domain_color_map(domain_order)
    traces = []
    for dom in domain_order:
        color = colors.get(str(dom), "#4c78a8")
        pts = coords[domains == str(dom)]
        if pts.shape[0] < 4:
            traces.append(_empty_mesh_trace(dom, color, opacity))
            continue
        mesh_pts = pts
        if mesh_pts.shape[0] > max_points:
            mesh_pts = mesh_pts[rng.choice(mesh_pts.shape[0], size=max_points,
                                           replace=False)]
        try:
            verts, faces = mesh_for_domain(
                mesh_pts, method=method, grid=grid,
                dist_tol_multiplier=dist_tol_multiplier,
                alpha_multiplier=alpha_multiplier)
        except Exception:
            verts = np.empty((0, 3), dtype=np.float32)
            faces = np.empty((0, 3), dtype=np.int32)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            traces.append(_empty_mesh_trace(dom, color, opacity))
        else:
            traces.append(go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                name=str(dom), legendgroup=str(dom), color=color,
                opacity=float(opacity), hoverinfo="name", showlegend=True,
            ))
    return traces


def build_domain_mesh_fig(coords, domains, *, title="Domain mesh",
                          domains_filter=None, method="distfield", grid=64,
                          max_points=2500, opacity=0.28, seed=0,
                          show_points=True, color_map=None,
                          dist_tol_multiplier=1.1,
                          alpha_multiplier=6.0):
    rng = np.random.default_rng(seed)
    coords, domains = filter_domain_points(coords, domains, domains_filter)
    colors = color_map or domain_color_map(domains)
    fig = go.Figure()
    for dom in sorted(np.unique(domains)):
        pts = coords[domains == dom]
        if pts.shape[0] < 4:
            continue
        mesh_pts = pts
        if mesh_pts.shape[0] > max_points:
            mesh_pts = mesh_pts[rng.choice(mesh_pts.shape[0], size=max_points,
                                           replace=False)]
        verts, faces = mesh_for_domain(
            mesh_pts, method=method, grid=grid,
            dist_tol_multiplier=dist_tol_multiplier,
            alpha_multiplier=alpha_multiplier)
        if verts.shape[0] and faces.shape[0]:
            fig.add_trace(go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                name=str(dom), legendgroup=str(dom), color=colors[str(dom)],
                opacity=float(opacity), hoverinfo="name",
            ))
        if show_points:
            plot_pts = pts
            if plot_pts.shape[0] > max_points:
                plot_pts = plot_pts[rng.choice(plot_pts.shape[0],
                                               size=max_points,
                                               replace=False)]
            fig.add_trace(go.Scatter3d(
                x=plot_pts[:, 0], y=plot_pts[:, 1], z=plot_pts[:, 2],
                mode="markers", name=f"{dom} cells",
                legendgroup=str(dom), showlegend=False,
                marker=dict(size=1.4, color=colors[str(dom)], opacity=0.18),
                hoverinfo="skip",
            ))
    fig.update_layout(title=title, scene=dict(aspectmode="data"),
                      margin=dict(l=0, r=0, b=0, t=42))
    return fig
