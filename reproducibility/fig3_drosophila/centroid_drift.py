"""Compare model-vs-baseline domain centroid drift across dense trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY


def _resolve_path(path, base_dir):
    p = Path(path)
    if p.exists():
        return p
    q = Path(base_dir) / p.name
    if q.exists():
        return q
    return Path(base_dir) / p


def _centroids(adata, source):
    src = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
    dom = adata.obs["domain"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    out = {}
    for d in sorted(set(dom)):
        keep = (src == source) & (dom == d)
        if np.any(keep):
            out[d] = coords[keep].mean(axis=0)
    return out


def drift_table(dense_dir, *, label):
    _manifest, rows = dense_manifest(dense_dir)
    recs = []
    for row in rows:
        a = ad.read_h5ad(_resolve_path(row["path"], dense_dir))
        model = _centroids(a, "model")
        baseline = _centroids(a, "baseline")
        for domain in sorted(set(model) & set(baseline)):
            dist = float(np.linalg.norm(model[domain] - baseline[domain]))
            recs.append({
                "run": label,
                "hour": float(row["hour"]),
                "domain": domain,
                "centroid_drift": dist,
            })
    return pd.DataFrame(recs)


def plot_centroid_drift(table, out_prefix):
    out_prefix = Path(out_prefix)
    domains = sorted(table["domain"].unique())
    fig, axes = plt.subplots(
        len(domains), 1, figsize=(7.5, max(2.2, 1.9 * len(domains))),
        sharex=True)
    if len(domains) == 1:
        axes = [axes]
    colors = {"anchor": "#1f77b4", "no_anchor": "#7f7f7f"}
    for ax, domain in zip(axes, domains):
        sub = table[table["domain"] == domain]
        for run, g in sub.groupby("run"):
            g = g.sort_values("hour")
            ax.plot(g["hour"], g["centroid_drift"], marker="o", ms=3,
                    label=run, color=colors.get(run))
        ax.axvline(36, color="#999999", lw=0.7, ls=":")
        ax.axvline(60, color="#999999", lw=0.7, ls=":")
        ax.axvline(96, color="#999999", lw=0.7, ls=":")
        ax.set_ylabel(domain)
        ax.legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("h AEL")
    fig.suptitle("Model centroid drift from linear baseline", y=1.01)
    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_dense", required=True)
    ap.add_argument("--no_anchor_dense", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    table = pd.concat([
        drift_table(args.anchor_dense, label="anchor"),
        drift_table(args.no_anchor_dense, label="no_anchor"),
    ], ignore_index=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tables" / "centroid_drift.csv", index=False)
    plot_centroid_drift(table, out / "figures" / "E0_centroid_drift")


if __name__ == "__main__":
    main()
