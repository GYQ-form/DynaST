"""Spatial expression wave-front propagation speed diagnostics across continuous 4D frames."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wave_speed_table(feature_table):
    """Estimate spatial centroid propagation velocity and net directional displacement per gene.

    Parameters
    ----------
    feature_table : pandas.DataFrame
        Gene spatiotemporal feature table produced by
        :func:`~dynast.analysis.gene_clustering.build_gene_feature_table`.

    Returns
    -------
    pandas.DataFrame
        Per-gene spatial wave speed, net displacement magnitude, and primary
        propagation axis summary.
    """
    rows = []
    for gene, sub in feature_table.groupby("gene"):
        sub = sub.sort_values("time")
        t = sub["time"].to_numpy(dtype=float)
        c = sub[["expr_centroid_x", "expr_centroid_y", "expr_centroid_z"]].to_numpy(float)
        mean = sub["mean_expr"].to_numpy(float)
        if len(sub) < 2:
            continue
        dt = np.maximum(np.diff(t), 1e-8)
        centroid_speed = np.linalg.norm(np.diff(c, axis=0), axis=1) / dt
        d_expr = np.diff(mean) / dt
        rows.append({
            "gene": gene,
            "mean_centroid_speed": float(np.nanmean(centroid_speed)),
            "max_centroid_speed": float(np.nanmax(centroid_speed)),
            "max_abs_dexpr_dt": float(np.nanmax(np.abs(d_expr))),
            "net_expr_change": float(mean[-1] - mean[0]),
            "early_peak_period": str(sub.iloc[int(np.argmax(mean))]["period"]),
        })
    return pd.DataFrame(rows).sort_values(
        ["max_centroid_speed", "max_abs_dexpr_dt"], ascending=False)
