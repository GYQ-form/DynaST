"""Data-driven temporal archetypes from dense full-trajectory predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from dynast.analysis.temporal_dynamics import dense_manifest
try:
    from dynast.analysis.temporal_dynamics import normalize_log_matrix
except ImportError:  # pragma: no cover - compatibility until Phase A lands
    def normalize_log_matrix(X, target_sum=1e4):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        totals = X.sum(axis=1, keepdims=True)
        totals = np.where(totals > 0, totals, 1.0)
        return np.log1p(X / totals * float(target_sum)).astype(np.float32)

from dynast.data.h5ad_io import SOURCE_OBS_KEY


KNOWN_GENES = ["Lsp2", "Lsp1beta", "br", "Eip71CD", "Cpr51A", "TwdlO", "Gapdh2", "Act57B"]


def _resolve_path(path, base_dir: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    q = base_dir / p.name
    if q.exists():
        return q
    return base_dir / p


def _source_domain_mask(adata, source: str, domain: str | None) -> np.ndarray:
    if SOURCE_OBS_KEY in adata.obs:
        keep = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy() == str(source)
    else:
        keep = np.ones(adata.n_obs, dtype=bool)
    if domain not in (None, "", "all"):
        keep &= adata.obs["domain"].astype(str).to_numpy() == str(domain)
    return keep


def _shape_normalize(curves: np.ndarray) -> np.ndarray:
    x = np.asarray(curves, dtype=np.float32)
    x = x - np.nanmean(x, axis=1, keepdims=True)
    norm = np.linalg.norm(np.nan_to_num(x, nan=0.0), axis=1, keepdims=True)
    norm = np.where(norm > 1e-8, norm, 1.0)
    return np.nan_to_num(x / norm, nan=0.0)


def _pearson_1d(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    x = x[mask] - x[mask].mean()
    y = y[mask] - y[mask].mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(x, y) / denom)


def _metrics(hours: np.ndarray, curves: np.ndarray) -> pd.DataFrame:
    ramp = np.linspace(-1.0, 1.0, curves.shape[1])
    rows = []
    for y in curves:
        yy = np.asarray(y, dtype=float)
        finite = np.isfinite(yy)
        if not finite.any():
            rows.append({
                "shape_nli": np.nan,
                "curvature": np.nan,
                "peak_hour": np.nan,
                "monotonicity": np.nan,
            })
            continue
        corr = abs(_pearson_1d(yy, ramp))
        dif1 = np.diff(yy)
        dif2 = np.diff(yy, n=2)
        denom = np.nansum(np.abs(dif1)) + 1e-8
        rows.append({
            "shape_nli": float(1.0 - corr),
            "curvature": float(np.nansum(np.abs(dif2)) / denom),
            "peak_hour": float(hours[int(np.nanargmax(yy))]),
            "monotonicity": float((yy[-1] - yy[0]) / denom),
        })
    return pd.DataFrame(rows)


def _mean_curves(dense_dir, *, source="model", domain=None, target_sum=1e4):
    dense_dir = Path(dense_dir)
    manifest, rows = dense_manifest(dense_dir)
    genes = list(map(str, manifest["genes"]))
    hours = []
    values = []
    for row in rows:
        a = ad.read_h5ad(_resolve_path(row["path"], dense_dir))
        keep = _source_domain_mask(a, source, domain)
        if not np.any(keep):
            mean = np.full(len(genes), np.nan, dtype=np.float32)
        else:
            X_log = normalize_log_matrix(a.X[keep], target_sum=target_sum)
            mean = np.asarray(X_log, dtype=np.float32).mean(axis=0)
        values.append(mean)
        hours.append(float(row["hour"]))
    return np.asarray(hours, dtype=float), genes, np.stack(values, axis=0).T


def analyze_temporal_archetypes(dense_dir, out_dir, n_clusters=6, source="model",
                                domain=None, target_sum=1e4, random_state=0):
    """Cluster all genes by log-normalized mean temporal shape."""
    out_dir = Path(out_dir)
    table_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    hours, genes, curves = _mean_curves(
        dense_dir, source=source, domain=domain, target_sum=target_sum)
    shape = _shape_normalize(curves)
    metrics = _metrics(hours, curves)
    valid = np.isfinite(shape).all(axis=1) & np.isfinite(metrics["shape_nli"].to_numpy())
    labels = np.full(len(genes), -1, dtype=int)
    if valid.sum() > 0:
        k = max(1, min(int(n_clusters), int(valid.sum())))
        km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels[valid] = km.fit_predict(shape[valid])

    table = pd.DataFrame({
        "gene": genes,
        "cluster": labels,
        "source": source,
        "domain": "all" if domain in (None, "", "all") else str(domain),
    })
    table = pd.concat([table, metrics], axis=1)
    table["mean_lognorm_expr"] = np.nanmean(curves, axis=1)
    table = table.sort_values(["cluster", "shape_nli", "gene"],
                              ascending=[True, False, True])
    table.to_csv(table_dir / "temporal_archetypes.csv", index=False)

    _plot_archetype_curves(hours, shape, table, fig_dir / "G1_archetype_curves")
    _plot_shape_rank(table, fig_dir / "G2_shape_nli_rank")
    return table


def _plot_archetype_curves(hours, shape, table: pd.DataFrame, out_prefix):
    clusters = [c for c in sorted(table["cluster"].unique()) if c >= 0]
    if not clusters:
        fig, ax = plt.subplots(figsize=(6, 2.3))
        ax.axis("off")
        ax.text(0.5, 0.5, "No valid gene curves", ha="center", va="center")
    else:
        ncols = min(3, len(clusters))
        nrows = int(np.ceil(len(clusters) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.8 * nrows),
                                 sharex=True, sharey=True)
        axes = np.asarray(axes).reshape(-1)
        for ax, cluster in zip(axes, clusters):
            idx = table.index[table["cluster"] == cluster].to_numpy()
            y = shape[idx]
            for line in y[:80]:
                ax.plot(hours, line, color="#9ecae1", lw=0.5, alpha=0.22)
            ax.plot(hours, np.nanmean(y, axis=0), color="#08519c", lw=2.0)
            ax.axhline(0, color="#bbbbbb", lw=0.7)
            ax.set_title(f"cluster {cluster} (n={len(idx)})")
            ax.set_xlabel("h AEL")
            ax.set_ylabel("shape-normalized expr")
        for ax in axes[len(clusters):]:
            ax.axis("off")
        fig.tight_layout()
    out_prefix = Path(out_prefix)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_shape_rank(table: pd.DataFrame, out_prefix, n=30):
    top = table[table["cluster"] >= 0].sort_values("shape_nli", ascending=False).head(n)
    fig, ax = plt.subplots(figsize=(8.0, max(3.4, 0.22 * len(top) + 1.0)))
    if top.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "No valid gene curves", ha="center", va="center")
    else:
        colors = ["#d62728" if g in KNOWN_GENES else "#4c78a8" for g in top["gene"]]
        ax.barh(np.arange(len(top)), top["shape_nli"], color=colors)
        ax.set_yticks(np.arange(len(top)), top["gene"])
        ax.invert_yaxis()
        ax.set_xlabel("shape_nli = 1 - |corr(curve, linear ramp)|")
        ax.set_title("Top temporal shape nonlinearity genes")
    fig.tight_layout()
    out_prefix = Path(out_prefix)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_clusters", type=int, default=6)
    ap.add_argument("--source", default="model")
    ap.add_argument("--domain", default=None)
    ap.add_argument("--target_sum", type=float, default=1e4)
    ap.add_argument("--random_state", type=int, default=0)
    args = ap.parse_args()
    analyze_temporal_archetypes(
        args.dense_dir,
        args.out_dir,
        n_clusters=args.n_clusters,
        source=args.source,
        domain=None if args.domain in (None, "", "all") else args.domain,
        target_sum=args.target_sum,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
