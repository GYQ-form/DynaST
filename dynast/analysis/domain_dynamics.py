"""3D anatomical compartment volume, surface, and centroid drift dynamics across continuous frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from dynast.viz.domain_mesh import voxel_occupancy_volume


def domain_geometry_table(period_arrays, *, grid_size=32,
                          dist_tol_multiplier=2.0):
    """Compute per-domain cell counts, 3D centroids, bounding extents, and voxelized tissue volumes across developmental frames.

    Parameters
    ----------
    period_arrays : Sequence[Mapping[str, Any]] or Mapping[str, Any]
        Ordered frame records supplying 3D/2D ``coords``, categorical ``domain``
        labels, and frame timestamps.
    grid_size : int, default=32
        Number of regular voxels per spatial axis used for volume estimation.
    dist_tol_multiplier : float, default=2.0
        Multiplier on median nearest-neighbor spacing defining occupied tissue voxels.

    Returns
    -------
    pandas.DataFrame
        Tidy morphometric summary table indexed by developmental time and domain.
    """
    rows = []
    for item in period_arrays:
        period = item["period"]
        time = float(item["time"])
        coords = np.asarray(item["coords"], dtype=np.float32)
        domains = np.asarray(item["domain"]).astype(str)
        lo = coords.min(axis=0)
        hi = coords.max(axis=0)
        spans = np.maximum(hi - lo, 1e-8)
        voxel = np.floor((coords - lo) / spans * grid_size).astype(int)
        voxel = np.clip(voxel, 0, grid_size - 1)
        for dom in sorted(np.unique(domains)):
            m = domains == dom
            pts = coords[m]
            centroid = pts.mean(axis=0)
            hull_volume = np.nan
            if pts.shape[0] >= 4:
                try:
                    hull_volume = float(ConvexHull(pts).volume)
                except Exception:
                    hull_volume = np.nan
            vol_voxel, distfield_occ = voxel_occupancy_volume(
                pts, grid_size=grid_size,
                dist_tol_multiplier=dist_tol_multiplier)
            if np.isfinite(hull_volume) and np.isfinite(vol_voxel) and vol_voxel > 0:
                hull_over_voxel_ratio = float(hull_volume / vol_voxel)
            else:
                hull_over_voxel_ratio = np.nan
            occ = np.unique(voxel[m], axis=0).shape[0]
            cov = np.cov(pts.T) if pts.shape[0] > 3 else np.eye(3)
            eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
            eccentricity = float(1.0 - eig[-1] / (eig[0] + 1e-8))
            rows.append({
                "period": period,
                "time": time,
                "domain": dom,
                "n_cells": int(m.sum()),
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "centroid_z": float(centroid[2]),
                "hull_volume": hull_volume,
                "vol_hull": hull_volume,
                "vol_voxel": vol_voxel,
                "hull_over_voxel_ratio": hull_over_voxel_ratio,
                "voxel_occupancy": int(occ),
                "distfield_voxel_occupancy": int(distfield_occ),
                "eccentricity": eccentricity,
            })
    out = pd.DataFrame(rows)
    out = out.sort_values(["domain", "time"]).reset_index(drop=True)
    if not out.empty:
        speeds = []
        for _dom, sub in out.groupby("domain", sort=False):
            sub = sub.sort_values("time")
            pts = sub[["centroid_x", "centroid_y", "centroid_z"]].to_numpy()
            t = sub["time"].to_numpy()
            sp = np.zeros(len(sub), dtype=float)
            if len(sub) > 1:
                dist = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                dt = np.maximum(np.diff(t), 1e-8)
                step = dist / dt
                sp[0] = step[0]
                sp[1:] = step
            speeds.extend(sp.tolist())
        out["centroid_speed"] = speeds
    return out
