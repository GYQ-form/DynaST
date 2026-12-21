"""Additional biological deep-dive plots for dense full-trajectory outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import anndata as ad
import numpy as np
import pandas as pd

from dynast.analysis.temporal_dynamics import (
    baseline_lognorm_curve, dense_manifest,
)
from dynast.data.h5ad_io import SOURCE_OBS_KEY


DOMAINS = ["CNS", "carcass", "epidermis", "fat body", "midgut", "muscle"]
MOLT_WINDOWS = [(48, 52, "L1->L2"), (72, 76, "L2->L3")]
ANNOTATIONS = {
    "CG42656": ("predicted/uncharacterized protein",
                "High shape_nli candidate; functional annotation sparse.",
                "FlyBase gene report"),
    "CG15282": ("predicted/uncharacterized protein",
                "High shape_nli candidate; functional annotation sparse.",
                "FlyBase gene report"),
    "TwdlO": ("TweedleO",
              "Tweedle/cuticle-associated protein family; relevant to cuticle dynamics.",
              "FlyBase gene report"),
    "ATPsynB": ("ATP synthase beta subunit",
                "Mitochondrial ATP synthase complex V; energy metabolism.",
                "FlyBase/UniProt"),
    "Rm62": ("RNA helicase Rm62",
             "DEAD-box RNA helicase; RNA metabolism and stress/developmental regulation.",
             "FlyBase/UniProt"),
    "awd": ("abnormal wing discs",
            "Nucleoside diphosphate kinase; developmental growth and metastasis-related model gene.",
            "FlyBase/UniProt"),
    "Pgi": ("Phosphoglucose isomerase",
            "Glycolysis/gluconeogenesis enzyme; metabolic temporal candidate.",
            "FlyBase/UniProt"),
    "ND-30": ("NADH dehydrogenase 30 kDa subunit",
              "Mitochondrial complex I component; oxidative phosphorylation.",
              "FlyBase/UniProt"),
    "Sec61gamma": ("Sec61 gamma",
                   "ER translocon component; protein translocation/secretory pathway.",
                   "FlyBase/UniProt"),
    "SkpA": ("SkpA",
             "SCF ubiquitin ligase adaptor family; protein turnover/cell-cycle regulation.",
             "FlyBase/UniProt"),
    "Eip71CD": ("Ecdysone-induced protein 71CD",
                "Ecdysone-responsive gene; marker for hormone-response timing.",
                "FlyBase/literature"),
    "br": ("broad",
           "Ecdysone-response transcription factor complex.",
           "FlyBase/literature"),
}


def _save(fig, out_prefix):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _style(ax, *, show_molt=False):
    for h in [15, 17, 36, 60, 96]:
        ax.axvline(h, color="#aaaaaa", lw=0.7, ls=":")
    if show_molt:
        for lo, hi, label in MOLT_WINDOWS:
            ax.axvspan(lo, hi, color="#f1c40f", alpha=0.15, lw=0)
            ax.text((lo + hi) / 2, 0.98, label, ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=7,
                    color="#6b4f00")
    ax.set_xlabel("h AEL")
    ax.set_ylabel("mean lognorm expr")


def _resolve_path(path, dense_dir):
    p = Path(path)
    if p.exists():
        return p
    q = Path(dense_dir) / p.name
    if q.exists():
        return q
    return Path(dense_dir) / p


def _lognorm_columns(X, idx, target_sum=1e4):
    totals = np.asarray(X.sum(axis=1)).reshape(-1, 1).astype(np.float32)
    totals = np.where(totals > 0, totals, 1.0)
    cols = X[:, idx]
    if hasattr(cols, "toarray"):
        cols = cols.toarray()
    cols = np.asarray(cols, dtype=np.float32)
    return np.log1p(cols / totals * np.float32(target_sum)).astype(np.float32)


def build_curve_cache(dense_dir, genes, *, domains=DOMAINS):
    manifest, rows = dense_manifest(dense_dir)
    present = set(map(str, manifest["genes"]))
    genes = [g for g in genes if g in present]
    recs = []
    for row in rows:
        a = ad.read_h5ad(_resolve_path(row["path"], dense_dir))
        pos = {str(g): i for i, g in enumerate(a.var_names)}
        idx = [pos[g] for g in genes]
        X_log = _lognorm_columns(a.X, idx)
        src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        dom = a.obs["domain"].astype(str).to_numpy()
        for domain in domains:
            keep = (src == "model") & (dom == domain)
            vals = X_log[keep]
            means = (vals.mean(axis=0) if vals.size
                     else np.full(len(genes), np.nan))
            for gene, value in zip(genes, means):
                recs.append({
                    "hour": float(row["hour"]),
                    "gene": gene,
                    "domain": domain,
                    "value": float(value) if np.isfinite(value) else np.nan,
                })
    return pd.DataFrame(recs)


def _curve(curves, gene, domain):
    return curves[
        (curves["gene"] == gene) & (curves["domain"] == domain)
    ].sort_values("hour")


def write_gene_annotation(out_dir, genes):
    rows = []
    for gene in genes:
        full, summary, source = ANNOTATIONS.get(
            gene, ("", "No curated annotation added in this run.", ""))
        rows.append({
            "gene": gene,
            "full_name": full,
            "GO_summary": summary,
            "known_temporal_role": _temporal_role(gene),
            "source": source,
        })
    table = pd.DataFrame(rows)
    path = Path(out_dir) / "tables" / "gene_annotation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def _temporal_role(gene):
    if gene in {"ATPsynB", "ND-30", "Pgi"}:
        return "energy/metabolic temporal pattern candidate"
    if gene in {"TwdlO"}:
        return "cuticle-associated temporal pattern candidate"
    if gene in {"Eip71CD", "br"}:
        return "ecdysone-response hypothesis marker"
    return "data-driven high-shape-nonlinearity candidate"


def plot_archetype_domain_curves(curves, out_dir, genes):
    n = len(genes)
    fig, axes = plt.subplots(n, 1, figsize=(8.0, max(2.5, 2.5 * n)),
                             sharex=True)
    if n == 1:
        axes = [axes]
    for ax, gene in zip(axes, genes):
        for domain in DOMAINS:
            df = _curve(curves, gene, domain)
            ax.plot(df["hour"], df["value"], lw=1.2, label=domain)
        _style(ax)
        ax.set_title(gene)
        ax.legend(frameon=False, ncol=3, fontsize=7)
    _save(fig, Path(out_dir) / "figures" / "G3_archetype_domain_curves")


def plot_eip71cd_domain_curves(dense_dir, out_dir, curves):
    gene = "Eip71CD"
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    for domain in DOMAINS:
        df = _curve(curves, gene, domain)
        ax.plot(df["hour"], df["value"], marker="o", ms=2.5, lw=1.3,
                label=domain)
    base = baseline_lognorm_curve(dense_dir, gene, domain=None)
    ax.plot(base["hour"], base["value"], color="#555555", ls="--",
            label="all baseline (linear lognorm)")
    _style(ax, show_molt=True)
    ax.set_title("Eip71CD domain-resolved model curves")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    _save(fig, Path(out_dir) / "figures" / "G4_Eip71CD_domain_curves")


def plot_ecdysone_coactivation(dense_dir, out_dir, genes=("Eip71CD", "br"),
                               domain="epidermis", curves=None):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for gene in genes:
        df = _curve(curves, gene, domain)
        ax.plot(df["hour"], df["value"], marker="o", ms=3, lw=1.5,
                label=f"{gene}/{domain}")
    _style(ax, show_molt=True)
    ax.set_title("Ecdysone-marker coactivation check")
    ax.legend(frameon=False)
    _save(fig, Path(out_dir) / "figures" / "G5_ecdysone_coactivation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--genes",
        default="CG42656,CG15282,TwdlO,ATPsynB,Rm62,awd,Pgi,ND-30,Sec61gamma,SkpA",
        help="comma-separated genes for annotation and domain curves")
    args = ap.parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    write_gene_annotation(args.out_dir, genes + ["Eip71CD", "br"])
    curve_genes = sorted(set(genes[:6] + ["Eip71CD", "br"]))
    curves = build_curve_cache(args.dense_dir, curve_genes)
    plot_archetype_domain_curves(curves, args.out_dir, genes[:6])
    plot_eip71cd_domain_curves(args.dense_dir, args.out_dir, curves)
    plot_ecdysone_coactivation(args.dense_dir, args.out_dir, curves=curves)


if __name__ == "__main__":
    main()
