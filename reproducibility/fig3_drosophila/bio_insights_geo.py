"""Biological insight plots from dense full-trajectory 4D predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynast.analysis.temporal_dynamics import (
    baseline_lognorm_curve,
    dense_manifest,
    expression_curve,
    finite_difference,
    multi_curve_table,
    normalize_log_matrix,
    nonlinear_index_per_gene,
)
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.viz.slice_view import (write_orthogonal_slice_frames,
                                    write_orthogonal_slices_png)
from dynast.viz.volume_render import voxelize, write_volume_html


MOLT_WINDOWS = [(48, 52, "L1->L2 molt"), (72, 76, "L2->L3 molt")]
OBS_HOURS = [15, 17, 36, 60, 96]
OBS_LABELS = {
    15: "E14-16h",
    17: "E16-18h",
    36: "L1",
    60: "L2",
    96: "L3",
}
BIO_GROUPS = {
    "ecdysone": ["br", "Eip71CD"],
    "cuticle": ["Cpr51A", "TwdlO"],
    "storage": ["Lsp2", "Lsp1beta"],
}


def _available(out_dir, genes):
    manifest, _rows = dense_manifest(out_dir)
    present = set(manifest["genes"])
    return [g for g in genes if g in present]


def _availability_summary(out_dir):
    manifest, _rows = dense_manifest(out_dir)
    present = set(manifest["genes"])
    return {
        group: {
            "requested": genes,
            "present": [g for g in genes if g in present],
            "missing": [g for g in genes if g not in present],
        }
        for group, genes in BIO_GROUPS.items()
    }


def _save_empty(out_prefix, title, message):
    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes)
    _save(fig, out_prefix)
    return pd.DataFrame()


def _lognorm_columns(X, idx, target_sum=1e4):
    totals = np.asarray(X.sum(axis=1)).reshape(-1, 1).astype(np.float32)
    totals = np.where(totals > 0, totals, 1.0)
    cols = X[:, idx]
    if hasattr(cols, "toarray"):
        cols = cols.toarray()
    cols = np.asarray(cols, dtype=np.float32)
    return np.log1p(cols / totals * np.float32(target_sum)).astype(np.float32)


def build_candidate_curve_table(out_dir, genes, *, domains, sources=("model", "baseline"),
                                linearize_baseline=True):
    """Load dense frames once and aggregate lognorm curves for selected genes."""
    manifest, rows = dense_manifest(out_dir)
    present = set(manifest["genes"])
    genes = [g for g in genes if g in present]
    if not genes:
        return pd.DataFrame(columns=["gene", "domain", "source", "hour", "value"])
    domains = list(domains)
    records = []
    for row in rows:
        a = ad.read_h5ad(_resolve_dense_path(row["path"], out_dir))
        pos = {str(g): i for i, g in enumerate(a.var_names)}
        idx = [pos[g] for g in genes]
        X_log = _lognorm_columns(a.X, idx)
        src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        dom = a.obs["domain"].astype(str).to_numpy()
        for source in sources:
            src_keep = src == source
            for domain in domains:
                keep = src_keep.copy()
                dom_name = "all" if domain is None else str(domain)
                if domain is not None:
                    keep &= dom == str(domain)
                vals = X_log[keep]
                means = (np.nanmean(vals, axis=0) if vals.size
                         else np.full(len(genes), np.nan))
                for gene, value in zip(genes, means):
                    records.append({
                        "gene": gene,
                        "domain": dom_name,
                        "source": source,
                        "hour": float(row["hour"]),
                        "value": float(value) if np.isfinite(value) else np.nan,
                    })
    out = pd.DataFrame(records)
    if linearize_baseline and "baseline" in sources and not out.empty:
        parts = [out[out["source"] != "baseline"]]
        for gene in genes:
            for domain in domains:
                dom_name = "all" if domain is None else str(domain)
                df = baseline_lognorm_curve(out_dir, gene, domain=domain)
                parts.append(df.assign(gene=gene, domain=dom_name,
                                       source="baseline"))
        out = pd.concat(parts, ignore_index=True)
    return out


def _cached_curve(curves, gene, *, domain=None, source="model"):
    if curves is None:
        return None
    dom_name = "all" if domain is None else str(domain)
    out = curves[
        (curves["gene"] == gene)
        & (curves["domain"] == dom_name)
        & (curves["source"] == source)
    ].sort_values("hour")
    return out[["hour", "value"]].reset_index(drop=True)


def _style_axes(ax, *, show_molt=False, ylabel="mean log1p-normalized expression"):
    if show_molt:
        for lo, hi, label in MOLT_WINDOWS:
            ax.axvline(lo, color="#b58900", lw=0.8, ls="--", alpha=0.8)
            ax.axvline(hi, color="#b58900", lw=0.8, ls="--", alpha=0.8)
            ax.text((lo + hi) / 2, 0.98, label, ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=8,
                    color="#6b4f00")
    for h in OBS_HOURS:
        ax.axvline(h, color="#999999", lw=0.7, ls=":", alpha=0.8)
        label = OBS_LABELS.get(h)
        if label:
            ax.text(h, 1.01, label, ha="center", va="bottom",
                    transform=ax.get_xaxis_transform(), fontsize=7,
                    color="#555555", rotation=30)
    ax.set_xlabel("h AEL")
    ax.set_ylabel(ylabel)


def _save(fig, out_prefix):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_gene_curves(out_dir, genes, out_prefix, *, domain=None, title="",
                     show_molt=False, curves=None, show_legend=True):
    genes = _available(out_dir, genes)
    if not genes:
        return _save_empty(out_prefix, title, "No requested genes are present in this panel.")
    fig, axes = plt.subplots(len(genes), 1, figsize=(7.2, 3.0 * max(1, len(genes))),
                             sharex=True)
    if len(genes) == 1:
        axes = [axes]
    curve_rows = []
    for ax, gene in zip(axes, genes):
        for source, color, ls in [("model", "#1f77b4", "-"),
                                  ("baseline", "#7f7f7f", "--")]:
            df = (_cached_curve(curves, gene, domain=domain, source=source)
                  if curves is not None
                  else expression_curve(out_dir, gene, domain=domain, source=source))
            curve_rows.append(df.assign(gene=gene, source=source,
                                        domain="all" if domain is None else domain))
            label = (source if source == "model"
                     else "baseline (linear in lognorm)")
            marker = "o" if source == "model" else "s"
            ax.plot(df["hour"], df["value"], marker=marker, ms=3,
                    color=color, ls=ls, label=label)
        _style_axes(ax, show_molt=show_molt)
        ax.set_title(f"{gene}" + ("" if domain is None else f" / {domain}"))
        if show_legend:
            ax.legend(frameon=False)
    fig.suptitle(title, y=1.01)
    _save(fig, out_prefix)
    return pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame()


def plot_domain_specific(out_dir, genes, domains, out_prefix, *, title="",
                         show_molt=False, curves=None):
    genes = _available(out_dir, genes)
    if not genes:
        return _save_empty(out_prefix, title, "No requested genes are present in this panel.")
    rows = []
    fig, axes = plt.subplots(len(genes), 1, figsize=(7.4, 3.1 * max(1, len(genes))),
                             sharex=True)
    if len(genes) == 1:
        axes = [axes]
    colors = {"epidermis": "#d62728", "CNS": "#1f77b4", "muscle": "#2ca02c",
              "fat body": "#9467bd", "midgut": "#ff7f0e", "all": "#333333"}
    for ax, gene in zip(axes, genes):
        for dom in domains:
            df = (_cached_curve(curves, gene, domain=dom, source="model")
                  if curves is not None
                  else expression_curve(out_dir, gene, domain=dom, source="model"))
            rows.append(df.assign(gene=gene, source="model", domain=dom))
            ax.plot(df["hour"], df["value"], marker="o", ms=3,
                    color=colors.get(dom, None), label=dom)
        base = (_cached_curve(curves, gene, domain=domains[0], source="baseline")
                if curves is not None
                else expression_curve(out_dir, gene, domain=domains[0], source="baseline"))
        rows.append(base.assign(gene=gene, source="baseline", domain=domains[0]))
        ax.plot(base["hour"], base["value"], color="#777777", ls="--",
                label=f"baseline/{domains[0]} (linear lognorm)")
        _style_axes(ax, show_molt=show_molt)
        ax.set_title(gene)
        ax.legend(frameon=False, ncol=2)
    fig.suptitle(title, y=1.01)
    _save(fig, out_prefix)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_derivative_storage(out_dir, genes, out_prefix, *, curves=None,
                            show_legend=True):
    genes = _available(out_dir, genes)
    if not genes:
        return _save_empty(
            out_prefix, "Larval serum protein accumulation",
            "No requested genes are present in this panel.")
    fig, axes = plt.subplots(len(genes), 1, figsize=(7.2, 2.8 * max(1, len(genes))),
                             sharex=True)
    if len(genes) == 1:
        axes = [axes]
    rows = []
    for ax, gene in zip(axes, genes):
        model = (_cached_curve(curves, gene, domain="fat body", source="model")
                 if curves is not None
                 else expression_curve(out_dir, gene, domain="fat body", source="model"))
        baseline = (_cached_curve(curves, gene, domain="fat body", source="baseline")
                    if curves is not None
                    else baseline_lognorm_curve(out_dir, gene, domain="fat body"))
        model_deriv = finite_difference(model["hour"], model["value"])
        base_deriv = finite_difference(baseline["hour"], baseline["value"])
        rec = model.assign(
            gene=gene, source="model", domain="fat body",
            model_value=model["value"].to_numpy(dtype=float),
            baseline_value=baseline["value"].to_numpy(dtype=float),
            model_derivative=model_deriv,
            baseline_derivative=base_deriv)
        rows.append(rec)
        l1, = ax.plot(model["hour"], model["value"], marker="o", ms=3,
                      color="#9467bd", label="model expr")
        l2, = ax.plot(baseline["hour"], baseline["value"], marker="s", ms=3,
                      color="#777777", ls="--",
                      label="baseline expr (linear lognorm)")
        ax2 = ax.twinx()
        l3, = ax2.plot(model["hour"], model_deriv, color="#d62728",
                       lw=1.7, label="d(model)/dt")
        l4, = ax2.step(baseline["hour"], base_deriv, where="mid",
                       color="#555555", ls=":", lw=1.5,
                       label="d(baseline)/dt")
        ax2.axhline(0, color="#bbbbbb", lw=0.8)
        ax2.set_ylabel("d expression / h")
        _style_axes(ax, ylabel="mean log1p-normalized expression")
        ax.set_title(f"{gene} / fat body")
        if show_legend:
            ax.legend([l1, l2, l3, l4],
                      [x.get_label() for x in [l1, l2, l3, l4]],
                      frameon=False, loc="upper left", ncol=2, fontsize=8)
    fig.suptitle("Larval serum protein expression and derivative", y=1.01)
    _save(fig, out_prefix)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _dense_col(X, idx):
    col = X[:, idx]
    if hasattr(col, "toarray"):
        col = col.toarray()
    return np.asarray(col, dtype=np.float32).reshape(-1)


def _resolve_dense_path(path, dense_dir):
    p = Path(path)
    if p.exists():
        return p
    q = Path(dense_dir) / p.name
    if q.exists():
        return q
    return Path(dense_dir) / p


def spatial_projection_volume(out_dir, gene, out_prefix, *, domain=None,
                              hour=None, grid_size=48, smooth_sigma=1.0,
                              curves=None, projection="mid"):
    manifest, rows = dense_manifest(out_dir)
    if gene not in manifest["genes"]:
        return None
    if hour is None:
        df = (_cached_curve(curves, gene, domain=domain, source="model")
              if curves is not None
              else expression_curve(out_dir, gene, domain=domain, source="model"))
        ok = np.isfinite(df["value"].to_numpy(dtype=float))
        if not ok.any():
            return None
        hour = float(df.loc[df.loc[ok, "value"].idxmax(), "hour"])
    row = min(rows, key=lambda r: abs(float(r["hour"]) - float(hour)))
    a = ad.read_h5ad(_resolve_dense_path(row["path"], out_dir))
    src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
    keep = src == "model"
    if domain is not None:
        keep &= (a.obs["domain"].astype(str).to_numpy() == domain)
    coords = np.asarray(a.obsm["spatial"], dtype=np.float32)[keep]
    if coords.size == 0:
        return None
    X_log = normalize_log_matrix(a.X[keep])
    vals = X_log[:, list(a.var_names).index(gene)]
    grid, edges = voxelize(
        coords, vals, grid_size=grid_size, smooth_sigma=smooth_sigma,
        log_values=False)
    extents = tuple(float(e[-1] - e[0]) for e in edges)
    title = f"{gene} / {domain or 'all'} / {row['hour']:.1f}h"
    out_prefix = Path(out_prefix)
    write_orthogonal_slices_png(
        grid, out_prefix.with_suffix(".png"), title=title, extents=extents,
        projection=projection)
    frame_dir = out_prefix.parent / f"frames_{out_prefix.name}"
    frame_paths = write_orthogonal_slice_frames(
        grid, frame_dir, f"t{float(row['hour']):05.1f}h",
        title=title, extents=extents, projection=projection)
    write_volume_html(
        grid, edges, out_prefix.with_suffix(".html"), title=title,
        colorscale="Magma", opacity=0.12, surface_count=16)
    return {
        "gene": gene,
        "domain": domain or "all",
        "hour": row["hour"],
        "projection": projection,
        "slice_png": str(out_prefix.with_suffix(".png")),
        "volume_html": str(out_prefix.with_suffix(".html")),
        "slice_frames": {k: str(v) for k, v in frame_paths.items()},
    }


def plot_nli(out_dir, nli, out_prefix):
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.scatter(nli["NLI_L1L2"], nli["NLI_L2L3"], s=8, alpha=0.35,
               color="#4c78a8")
    highlights = sum(BIO_GROUPS.values(), [])
    for gene in highlights:
        row = nli[nli["gene"] == gene]
        if row.empty:
            continue
        x = float(row["NLI_L1L2"].iloc[0])
        y = float(row["NLI_L2L3"].iloc[0])
        ax.scatter([x], [y], s=40, color="#d62728")
        ax.text(x, y, gene, fontsize=8)
    ax.set_xlabel("NLI L1->L2")
    ax.set_ylabel("NLI L2->L3")
    ax.set_title("Nonlinear dynamics index")
    _save(fig, out_prefix)


def annotate_nli(nli):
    labels = {}
    for group, genes in BIO_GROUPS.items():
        for g in genes:
            labels[g] = group
    nli = nli.copy()
    nli["bio_annotation"] = [labels.get(g, "") for g in nli["gene"]]
    return nli


def marker_window_eval(out_dir, out_prefix, genes=None, *, curves=None):
    genes = _available(out_dir, genes or (BIO_GROUPS["ecdysone"] + BIO_GROUPS["cuticle"]))
    if not genes:
        return pd.DataFrame()
    domains = [None, "epidermis"]
    rows = []
    fig, axes = plt.subplots(len(genes), len(domains),
                             figsize=(6.2 * len(domains), 2.6 * len(genes)),
                             sharex=True)
    axes = np.asarray(axes).reshape(len(genes), len(domains))
    for i, gene in enumerate(genes):
        for j, domain in enumerate(domains):
            ax = axes[i, j]
            df = (_cached_curve(curves, gene, domain=domain, source="model")
                  if curves is not None
                  else expression_curve(out_dir, gene, domain=domain, source="model"))
            base = (_cached_curve(curves, gene, domain=domain, source="baseline")
                    if curves is not None
                    else baseline_lognorm_curve(out_dir, gene, domain=domain))
            ax.plot(df["hour"], df["value"], marker="o", ms=3,
                    color="#1f77b4", label="model")
            ax.plot(base["hour"], base["value"], marker="s", ms=2.5,
                    color="#777777", ls="--", label="baseline linear")
            _style_axes(ax, show_molt=True)
            dom_name = "all" if domain is None else domain
            ax.set_title(f"{gene} / {dom_name}")
            for lo, hi, label in MOLT_WINDOWS:
                in_win = df[(df["hour"] >= lo) & (df["hour"] <= hi)]
                before = df[df["hour"] < lo].tail(1)
                after = df[df["hour"] > hi].head(1)
                win_max = float(in_win["value"].max()) if not in_win.empty else np.nan
                flank_vals = pd.concat([before, after])["value"].to_numpy(dtype=float)
                flank_max = float(np.nanmax(flank_vals)) if flank_vals.size else np.nan
                base_win = base[(base["hour"] >= lo) & (base["hour"] <= hi)]
                base_win_max = (float(base_win["value"].max())
                                if not base_win.empty else np.nan)
                has_peak = bool(np.isfinite(win_max) and np.isfinite(flank_max)
                                and win_max > flank_max)
                rows.append({
                    "gene": gene,
                    "domain": dom_name,
                    "window": label,
                    "window_start": lo,
                    "window_end": hi,
                    "window_max": win_max,
                    "neighbor_flank_max": flank_max,
                    "baseline_window_max": base_win_max,
                    "model_minus_baseline_window_max": (
                        win_max - base_win_max
                        if np.isfinite(win_max) and np.isfinite(base_win_max)
                        else np.nan),
                    "local_peak_in_window": has_peak,
                })
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Marker hypothesis check on log-normalized full-period curves", y=1.01)
    _save(fig, out_prefix)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    candidate_genes = sorted(set(sum(BIO_GROUPS.values(), [])))
    candidate_curves = build_candidate_curve_table(
        args.dense_dir, candidate_genes,
        domains=[None, "epidermis", "CNS", "muscle", "fat body"],
        sources=("model", "baseline"))

    curves = []
    curves.append(plot_gene_curves(
        args.dense_dir, BIO_GROUPS["ecdysone"], fig_dir / "A1_ecdysone_curves",
        title="Ecdysone response genes", curves=candidate_curves))
    plot_gene_curves(
        args.dense_dir, BIO_GROUPS["ecdysone"],
        fig_dir / "A1_ecdysone_curves_no_legend",
        title="Ecdysone response genes", curves=candidate_curves,
        show_legend=False)
    curves.append(plot_domain_specific(
        args.dense_dir, BIO_GROUPS["cuticle"], ["epidermis", "CNS", "muscle"],
        fig_dir / "B1_cuticle_domain_curves",
        title="Cuticle genes across domains", curves=candidate_curves))
    storage_deriv = plot_derivative_storage(
        args.dense_dir, BIO_GROUPS["storage"], fig_dir / "C1_storage_derivative",
        curves=candidate_curves)
    plot_derivative_storage(
        args.dense_dir, BIO_GROUPS["storage"],
        fig_dir / "C1_storage_derivative_no_legend",
        curves=candidate_curves, show_legend=False)
    curves.append(storage_deriv)

    spatial_records = []
    for gene, prefix, domain in [
        ("br", "A2_br_peak_projection", None),
        ("Cpr51A", "B2_Cpr51A_epidermis_projection", "epidermis"),
        ("Lsp2", "C2_Lsp2_fatbody_projection", "fat body"),
    ]:
        rec = spatial_projection_volume(args.dense_dir, gene, fig_dir / prefix,
                                        domain=domain, curves=candidate_curves)
        if rec is not None:
            spatial_records.append(rec)

    curve_table = pd.concat([c for c in curves if not c.empty], ignore_index=True)
    curve_table.to_csv(table_dir / "temporal_curves.csv", index=False)
    if not storage_deriv.empty:
        storage_deriv.to_csv(table_dir / "storage_derivative.csv", index=False)
    nli = nonlinear_index_per_gene(
        args.dense_dir, segments={"L1L2": (36, 60), "L2L3": (60, 96)},
        baseline_mode="lognorm_linear")
    nli = annotate_nli(nli)
    nli.sort_values(["NLI_L1L2", "NLI_L2L3"], ascending=False).to_csv(
        table_dir / "nonlinear_index_per_gene.csv", index=False)
    plot_nli(args.dense_dir, nli, fig_dir / "D1_nonlinear_index")
    marker_eval = marker_window_eval(
        args.dense_dir, fig_dir / "H1_marker_honest_eval",
        curves=candidate_curves)
    marker_eval.to_csv(table_dir / "marker_window_eval.csv", index=False)

    with open(out / "bio_insights_summary.json", "w") as f:
        json.dump({
            "dense_dir": str(args.dense_dir),
            "gene_availability": _availability_summary(args.dense_dir),
            "figures": sorted(str(p) for p in fig_dir.glob("*.png")),
            "tables": sorted(str(p) for p in table_dir.glob("*.csv")),
            "spatial_records": spatial_records,
        }, f, indent=2)
    print(f"saved bio insight outputs -> {out}")


if __name__ == "__main__":
    main()
