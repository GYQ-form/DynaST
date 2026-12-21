"""LOTO interpolation credibility checks against dense full-trajectory curves."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynast.analysis.temporal_dynamics import baseline_lognorm_curve, dense_manifest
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
from dynast.utils import data_dir


DEFAULT_GENES = [
    "Lsp2", "Lsp1beta", "br", "Eip71CD",
    "Cpr51A", "TwdlO", "Gapdh2", "Act57B",
]
LOTO_HOURS = {1: 17.0, 2: 36.0, 3: 60.0, 4: 96.0}


def _resolve_path(path, base_dir: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    q = base_dir / p.name
    if q.exists():
        return q
    q = base_dir / p
    return q


def _source_domain_mask(adata, source: str, domain: str | None) -> np.ndarray:
    if SOURCE_OBS_KEY in adata.obs:
        keep = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy() == str(source)
    else:
        keep = np.ones(adata.n_obs, dtype=bool)
    if domain not in (None, "", "all"):
        keep &= adata.obs["domain"].astype(str).to_numpy() == str(domain)
    return keep


def _gene_means_lognorm(adata, genes, *, source: str, domain: str | None,
                        target_sum=1e4) -> dict[str, float]:
    present = {str(g): i for i, g in enumerate(adata.var_names)}
    idx = [present[g] for g in genes if g in present]
    out = {g: np.nan for g in genes}
    if not idx:
        return out
    keep = _source_domain_mask(adata, source, domain)
    if not np.any(keep):
        return out
    X = adata.X[keep]
    X_log = normalize_log_matrix(X, target_sum=target_sum)
    means = np.asarray(X_log[:, idx], dtype=np.float32).mean(axis=0)
    for g, val in zip([g for g in genes if g in present], means):
        out[g] = float(val)
    return out


def _parse_loto_path(path: Path) -> tuple[int, str]:
    m = re.search(r"loto_(\d+)_(.+?)_normalized_aligned", path.parent.name)
    if not m:
        raise ValueError(f"cannot parse LOTO result path: {path}")
    return int(m.group(1)), m.group(2)


def _loto_paths(loto_root: Path) -> list[dict]:
    rows = []
    for p in loto_root.glob("loto_*_normalized_aligned_panel2/loto_prediction.h5ad"):
        idx, period = _parse_loto_path(p)
        if idx not in LOTO_HOURS:
            continue
        rows.append({"idx": idx, "period": period, "hour": LOTO_HOURS[idx], "path": p})
    return sorted(rows, key=lambda r: r["hour"])


def _dense_curves(dense_dir, genes, *, domain=None, target_sum=1e4) -> pd.DataFrame:
    dense_dir = Path(dense_dir)
    _manifest, rows = dense_manifest(dense_dir)
    records = []
    for row in rows:
        path = _resolve_path(row["path"], dense_dir)
        a = ad.read_h5ad(path)
        means = _gene_means_lognorm(
            a, genes, source="model", domain=domain, target_sum=target_sum)
        for gene, value in means.items():
            records.append({
                "hour": float(row["hour"]),
                "gene": gene,
                "source": "model",
                "value": value,
            })
    for gene in genes:
        base = baseline_lognorm_curve(
            dense_dir, gene, domain=domain, target_sum=target_sum)
        for rec in base.to_dict("records"):
            records.append({
                "hour": float(rec["hour"]),
                "gene": gene,
                "source": "baseline",
                "value": float(rec["value"]),
            })
    return pd.DataFrame(records)


def _interp_curve(curves: pd.DataFrame, gene: str, source: str, hour: float) -> float:
    sub = curves[(curves["gene"] == gene) & (curves["source"] == source)]
    sub = sub.sort_values("hour")
    mask = np.isfinite(sub["value"].to_numpy(dtype=float))
    if mask.sum() == 0:
        return np.nan
    hours = sub["hour"].to_numpy(dtype=float)[mask]
    values = sub["value"].to_numpy(dtype=float)[mask]
    if np.any(np.isclose(hours, hour)):
        return float(values[np.argmin(np.abs(hours - hour))])
    return float(np.interp(hour, hours, values))


def analyze_interp_credibility(dense_dir, out_dir, *, genes=DEFAULT_GENES,
                               domain=None, loto_root=None, target_sum=1e4):
    """Write credibility table and overlay plot for selected genes."""
    out_dir = Path(out_dir)
    table_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dense_manifest_data, _ = dense_manifest(dense_dir)
    dense_genes = set(map(str, dense_manifest_data.get("genes", [])))
    genes = [g for g in genes if g in dense_genes]
    if not genes:
        raise ValueError("none of the requested genes are present in dense manifest")

    if loto_root is None:
        loto_root = data_dir("real", "drosophila", "results", create=False)
    loto_rows = _loto_paths(Path(loto_root))
    if not loto_rows:
        raise FileNotFoundError(f"no panel2 LOTO h5ad files found under {loto_root}")

    curves = _dense_curves(dense_dir, genes, domain=domain, target_sum=target_sum)
    records = []
    for item in loto_rows:
        a = ad.read_h5ad(item["path"])
        loto_vals = {
            source: _gene_means_lognorm(
                a, genes, source=source, domain=domain, target_sum=target_sum)
            for source in ("truth", "model", "baseline")
        }
        for gene in genes:
            truth = loto_vals["truth"].get(gene, np.nan)
            loto_model = loto_vals["model"].get(gene, np.nan)
            loto_baseline = loto_vals["baseline"].get(gene, np.nan)
            dense_model = _interp_curve(curves, gene, "model", item["hour"])
            dense_baseline = _interp_curve(curves, gene, "baseline", item["hour"])
            records.append({
                "gene": gene,
                "domain": "all" if domain in (None, "", "all") else str(domain),
                "period": item["period"],
                "hour": item["hour"],
                "truth": truth,
                "loto_model": loto_model,
                "loto_baseline": loto_baseline,
                "dense_model": dense_model,
                "dense_baseline": dense_baseline,
                "abs_err_loto_model": abs(loto_model - truth),
                "abs_err_loto_baseline": abs(loto_baseline - truth),
                "abs_err_dense_model": abs(dense_model - truth),
                "abs_err_dense_baseline": abs(dense_baseline - truth),
            })
    table = pd.DataFrame(records)
    table["dense_model_better_than_dense_baseline"] = (
        table["abs_err_dense_model"] <= table["abs_err_dense_baseline"])
    table["dense_model_better_than_loto_baseline"] = (
        table["abs_err_dense_model"] <= table["abs_err_loto_baseline"])
    table.to_csv(table_dir / "interp_credibility.csv", index=False)

    _plot_overlay(curves, table, genes, fig_dir / "F1_credibility_overlay",
                  domain=domain)
    return table


def _plot_overlay(curves: pd.DataFrame, table: pd.DataFrame, genes, out_prefix,
                  *, domain=None):
    n = len(genes)
    fig, axes = plt.subplots(n, 1, figsize=(7.6, max(2.8, 2.55 * n)),
                             sharex=True)
    if n == 1:
        axes = [axes]
    for ax, gene in zip(axes, genes):
        for source, color, ls, label in [
            ("model", "#1f77b4", "-", "dense model"),
            ("baseline", "#777777", "--", "dense baseline"),
        ]:
            sub = curves[(curves["gene"] == gene) & (curves["source"] == source)]
            sub = sub.sort_values("hour")
            ax.plot(sub["hour"], sub["value"], color=color, lw=1.8,
                    ls=ls, label=label)
        pts = table[table["gene"] == gene].sort_values("hour")
        ax.scatter(pts["hour"], pts["truth"], s=38, color="#111111",
                   marker="o", label="LOTO truth", zorder=5)
        ax.scatter(pts["hour"], pts["loto_model"], s=46, color="#d62728",
                   marker="x", label="LOTO model", zorder=5)
        ax.scatter(pts["hour"], pts["loto_baseline"], s=34, color="#7f7f7f",
                   marker="^", label="LOTO baseline", zorder=5)
        for h in sorted(table["hour"].unique()):
            ax.axvline(float(h), color="#c7c7c7", lw=0.7, ls=":", zorder=0)
        ax.set_title(f"{gene} / {domain or 'all'}")
        ax.set_ylabel("mean lognorm expr")
        ax.legend(frameon=False, ncol=3, fontsize=8)
    axes[-1].set_xlabel("h AEL")
    fig.tight_layout()
    out_prefix = Path(out_prefix)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _parse_genes(text: str) -> list[str]:
    return [g.strip() for g in str(text).split(",") if g.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--genes", default=",".join(DEFAULT_GENES),
                    help="comma-separated gene names")
    ap.add_argument("--domain", default=None,
                    help="domain name; omit or use 'all' for all cells")
    ap.add_argument("--loto_root", default=None,
                    help="root containing loto_*_normalized_aligned_panel2 dirs")
    ap.add_argument("--target_sum", type=float, default=1e4)
    args = ap.parse_args()
    analyze_interp_credibility(
        args.dense_dir,
        args.out_dir,
        genes=_parse_genes(args.genes),
        domain=None if args.domain in (None, "", "all") else args.domain,
        loto_root=args.loto_root,
        target_sum=args.target_sum,
    )


if __name__ == "__main__":
    main()
