"""Geometric shell construction and prediction clipping for 3D point clouds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


@dataclass
class Shell:
    method: str
    equations: np.ndarray
    tree: cKDTree | None = None
    distance_radius: float | None = None

    def contains(self, coords, *, tolerance=1e-7, chunk_size=20_000):
        coords = np.asarray(coords, dtype=np.float64)
        keep = np.zeros(len(coords), dtype=bool)
        normals = self.equations[:, :-1]
        offsets = self.equations[:, -1]
        for start in range(0, len(coords), chunk_size):
            stop = min(start + chunk_size, len(coords))
            block = coords[start:stop]
            inside = np.all(
                block @ normals.T + offsets <= float(tolerance), axis=1)
            if self.tree is not None and self.distance_radius is not None:
                distance, _ = self.tree.query(block, k=1, workers=-1)
                inside &= distance <= self.distance_radius
            keep[start:stop] = inside
        return keep


def build_shell(coords, method="hull", *, distance_quantile=0.99,
                distance_factor=4.0, max_reference_points=100_000):
    """Build a convex or distance-gated shell from reference 3D coordinates."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"shell coordinates must have shape [N,3], got {coords.shape}")
    if len(coords) < 4:
        raise ValueError("at least four 3D points are required")
    step = max(1, len(coords) // int(max_reference_points))
    reference = coords[::step]
    hull = ConvexHull(reference)
    method = str(method).lower()
    if method == "hull":
        return Shell(method=method, equations=hull.equations.copy())
    if method not in {"distance", "distfield"}:
        raise ValueError("shell method must be hull, distance, or distfield")
    tree = cKDTree(reference)
    neighbor_distance, _ = tree.query(reference, k=2, workers=-1)
    radius = float(np.quantile(
        neighbor_distance[:, 1], float(distance_quantile))) * float(distance_factor)
    return Shell(
        method="distance", equations=hull.equations.copy(), tree=tree,
        distance_radius=radius)


def clip_to_shell(pred_coords, pred_domain, shell, *, domain_names=None):
    """Clip a predicted cloud and return arrays, mask, and per-domain stats."""
    pred_coords = np.asarray(pred_coords)
    pred_domain = np.asarray(pred_domain)
    if len(pred_coords) != len(pred_domain):
        raise ValueError("pred_coords and pred_domain lengths differ")
    keep = shell.contains(pred_coords)
    rows = []
    for domain in np.unique(pred_domain):
        mask = pred_domain == domain
        kept = int(np.sum(keep & mask))
        total = int(mask.sum())
        name = (
            str(domain_names[int(domain)])
            if domain_names is not None else str(domain)
        )
        rows.append({
            "domain": int(domain),
            "domain_name": name,
            "total": total,
            "kept": kept,
            "removed": total - kept,
            "removed_fraction": (total - kept) / max(total, 1),
        })
    summary = {
        "method": shell.method,
        "total": int(len(keep)),
        "kept": int(keep.sum()),
        "removed": int((~keep).sum()),
        "removed_fraction": float((~keep).mean()) if len(keep) else 0.0,
        "domains": rows,
    }
    return pred_coords[keep], pred_domain[keep], keep, summary
