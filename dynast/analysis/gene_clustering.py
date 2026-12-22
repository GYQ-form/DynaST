"""Spatiotemporal gene-feature extraction and co-expression module clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def morans_i_matrix(expr, coords, *, k=12):
    """Compute per-gene Moran's :math:`I` spatial autocorrelation for a single snapshot.

    Parameters
    ----------
    expr : numpy.ndarray
        Cell-by-gene expression matrix of shape ``(N, G)``.
    coords : numpy.ndarray
        Spatial coordinates of shape ``(N, C)``.
    k : int, default=12
        Number of spatial nearest neighbors used to construct the contiguity graph.

    Returns
    -------
    numpy.ndarray
        Per-gene Moran's :math:`I` vector of shape ``(G,)``.
    """
    expr = np.asarray(expr, dtype=np.float32)
    coords = np.asarray(coords, dtype=np.float32)
    n, g = expr.shape
    if n <= k + 1:
        return np.zeros(g, dtype=np.float32)
    idx = cKDTree(coords).query(coords, k=k + 1, workers=-1)[1][:, 1:]
    x = expr - expr.mean(axis=0, keepdims=True)
    denom = np.square(x).sum(axis=0) + 1e-8
    neigh = x[idx].sum(axis=1)
    num = (x * neigh).sum(axis=0)
    return (n / float(n * k)) * num / denom


def expression_centroids(expr, coords):
    """Compute expression-weighted spatial center of mass for every gene.

    Parameters
    ----------
    expr : numpy.ndarray
        Non-negative cell-by-gene expression matrix of shape ``(N, G)``.
    coords : numpy.ndarray
        Spatial coordinate matrix of shape ``(N, C)``.

    Returns
    -------
    numpy.ndarray
        Expression-weighted spatial centroids of shape ``(G, C)``.
    """
    w = np.asarray(expr, dtype=np.float32)
    coords = np.asarray(coords, dtype=np.float32)
    denom = w.sum(axis=0) + 1e-8
    return (w.T @ coords) / denom[:, None]


def build_gene_feature_table(period_expr, genes, *, k=12):
    """Assemble per-gene temporal peak, derivative, spatial centroid shift, and Moran's :math:`I` summary features.

    Parameters
    ----------
    period_expr : Sequence[Mapping[str, Any]]
        Time-ordered frame records containing ``"time"``, ``"expr"`` ``(N, G)``, and
        ``"coords"`` ``(N, C)``.
    genes : Sequence[str]
        Gene symbols of length ``G`` corresponding to columns of ``expr``.
    k : int, default=12
        Number of spatial nearest neighbors used for Moran's :math:`I`.

    Returns
    -------
    pandas.DataFrame
        Gene-indexed spatiotemporal feature table ready for module clustering.
    """
    rows = []
    for item in period_expr:
        expr = np.log1p(np.clip(np.asarray(item["expr"], dtype=np.float32), 0, None))
        coords = np.asarray(item["coords"], dtype=np.float32)
        mi = morans_i_matrix(expr, coords, k=k)
        cent = expression_centroids(expr, coords)
        mean = expr.mean(axis=0)
        var = expr.var(axis=0)
        for j, gene in enumerate(genes):
            rows.append({
                "period": item["period"],
                "time": float(item["time"]),
                "source": item.get("source", "model"),
                "gene": str(gene),
                "mean_expr": float(mean[j]),
                "var_expr": float(var[j]),
                "morans_i": float(mi[j]),
                "expr_centroid_x": float(cent[j, 0]),
                "expr_centroid_y": float(cent[j, 1]),
                "expr_centroid_z": float(cent[j, 2]),
            })
    return pd.DataFrame(rows)


def cluster_gene_features(feature_table, *, n_modules=10, random_state=0):
    """Standardize spatiotemporal gene features and partition genes into kinetic co-expression modules.

    Parameters
    ----------
    feature_table : pandas.DataFrame
        Per-gene spatiotemporal feature table returned by :func:`build_gene_feature_table`.
    n_modules : int, default=10
        Number of spatiotemporal gene modules (:math:`K`-means clusters).
    random_state : int, default=0
        Random seed for deterministic clustering.

    Returns
    -------
    pandas.DataFrame
        Copy of ``feature_table`` augmented with integer ``"module"`` assignments.
    """
    pivot = feature_table.pivot_table(
        index="gene", columns="period",
        values=["mean_expr", "var_expr", "morans_i"],
        aggfunc="mean",
    )
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.fillna(0.0)
    n_modules = min(int(n_modules), max(1, len(pivot)))
    x = StandardScaler().fit_transform(pivot.to_numpy())
    labels = KMeans(n_clusters=n_modules, n_init=20,
                    random_state=random_state).fit_predict(x)
    out = pivot.reset_index()
    out["module"] = labels
    summary = out.groupby("module").agg(
        n_genes=("gene", "count"),
        genes=("gene", lambda s: ",".join(list(s)[:12])),
    ).reset_index()
    return out, summary

