"""Paper-oriented mouse embryo case-study figures and dense animations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.cli.dense_time_animation import (
    _normalize_gene_columns,
    _resolve_path,
    write_dense_time_animations,
)


LIVER_GENES = ["Hba-x", "Hbb-bh1", "Afp", "Alb"]
# The quantitative liver panel intentionally remains the original four genes.
# Spatial animations additionally cover the full six-gene globin switch panel.
LIVER_GLOBIN_GENES = [
    "Hbb-y", "Hba-x", "Hbb-bh1", "Hbb-bs", "Hbb-bt", "Hba-a1",
]
LIVER_ANIMATION_GENES = list(dict.fromkeys(LIVER_GENES + LIVER_GLOBIN_GENES))
LIVER_HEMATOPOIETIC_MARKERS = {
    "Erythroid": ["Hba-x", "Hbb-bh1", "Klf1", "Gypa"],
    "Leukocyte/myeloid": ["Tyrobp", "Lsp1", "Csf1r"],
    "Lymphoid": ["Ebf1", "Bcl11a"],
}
BRAIN_GENES = ["Sox2", "Pax6", "Neurod1", "Foxg1"]
SYMPATHETIC_GENES = ["Stmn3", "Tubb3", "Stmn2", "Gap43", "Uchl1"]
SYMPATHETIC_ANIMATION_GENES = ["Stmn3", "Gap43"]

MODEL_COLOR = "#24557a"
BASELINE_COLOR = "#c39b6a"
TRUTH_COLOR = "#555b61"
BRAIN_COLORS = ["#2166ac", "#1b9e77", "#d98c10", "#b2182b"]
SYMPATHETIC_COLORS = ["#24557a", "#1b9e77", "#d98c10", "#8e5aa9", "#c54e52"]
HEMATOPOIETIC_COLORS = {
    "Erythroid": "#b2182b",
    "Leukocyte/myeloid": "#16817a",
    "Lymphoid": "#2166ac",
}
DEFAULT_GIF_DURATION = 0.45


def _save_figure(figure, prefix, *, dpi=300):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {"png": prefix.with_suffix(".png"), "svg": prefix.with_suffix(".svg")}
    figure.savefig(paths["png"], dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {key: str(path) for key, path in paths.items()}


def _curve(curves, domain, gene, source):
    result = curves[
        (curves["domain"] == domain)
        & (curves["gene"] == gene)
        & (curves["source"] == source)
    ].sort_values("age")
    if result.empty:
        raise ValueError(f"missing curve: {domain}/{gene}/{source}")
    return result


def _case_row(cases, domain, gene):
    result = cases[(cases["domain"] == domain) & (cases["gene"] == gene)]
    if result.empty:
        raise ValueError(f"missing case row: {domain}/{gene}")
    return result.iloc[0]


def _minmax(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    output = np.full_like(values, np.nan, dtype=float)
    if not finite.any():
        return output
    lo = float(np.nanmin(values))
    span = float(np.nanmax(values) - lo)
    output[finite] = 0.0 if span <= 1e-12 else (values[finite] - lo) / span
    return output


def plot_liver_four_gene_panel(curves, cases, out_dir):
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharex=True)
    for panel_index, (axis, gene) in enumerate(zip(axes.ravel(), LIVER_GENES)):
        model = _curve(curves, "Liver", gene, "model")
        baseline = _curve(curves, "Liver", gene, "baseline")
        truth = _curve(curves, "Liver", gene, "truth")
        case = _case_row(cases, "Liver", gene)
        axis.plot(
            model["age"], model["value"], color=MODEL_COLOR,
            linewidth=2.4, label="DynaST model")
        axis.plot(
            baseline["age"], baseline["value"], color=BASELINE_COLOR,
            linewidth=1.8, linestyle="--", label="linear baseline")
        axis.plot(
            truth["age"], truth["value"], color=TRUTH_COLOR,
            linewidth=1.2, marker="o", markersize=4.2,
            label="observed truth")
        axis.set_title(
            f"{gene} · anchor pass · NRMSE {case.anchor_nrmse:.3f}",
            fontsize=11, color="#1b7837")
        axis.set_ylabel("mean log1p(CP10K)")
        if panel_index >= 2:
            axis.set_xlabel("embryonic age (day)")
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)
    legend = [
        Line2D([0], [0], color=MODEL_COLOR, linewidth=2.4, label="DynaST model"),
        Line2D([0], [0], color=BASELINE_COLOR, linewidth=1.8, linestyle="--",
               label="linear baseline"),
        Line2D([0], [0], color=TRUTH_COLOR, linewidth=1.2, marker="o",
               markersize=4.2, label="observed truth"),
    ]
    figure.legend(handles=legend, loc="upper center", ncol=3,
                  frameon=False, bbox_to_anchor=(0.5, 0.955))
    figure.suptitle(
        "Liver: transient erythroid program and hepatocyte maturation",
        fontsize=14, y=0.995)
    figure.text(
        0.5, 0.012,
        "All four markers pass anchor NRMSE <= 0.25; single embryo per age.",
        ha="center", fontsize=9, color="#42464b")
    figure.subplots_adjust(top=0.86, bottom=0.10, left=0.09, right=0.98,
                           hspace=0.34, wspace=0.24)
    return _save_figure(
        figure, Path(out_dir) / "liver" / "A1_liver_four_genes_refined")


def _model_scaled_curves(curves, gene):
    gene_curves = curves[curves["gene"] == gene].copy()
    model = gene_curves[gene_curves["source"] == "model"]
    lo = float(model["mean_log1p_cp10k"].min())
    span = float(model["mean_log1p_cp10k"].max() - lo)
    if span <= 1e-12:
        gene_curves["normalized_expression"] = 0.0
    else:
        gene_curves["normalized_expression"] = (
            gene_curves["mean_log1p_cp10k"] - lo) / span
    return gene_curves


def _peak_age(curve, value_column="normalized_expression"):
    finite = curve[np.isfinite(curve[value_column])]
    if finite.empty:
        return np.nan
    return float(finite.loc[finite[value_column].idxmax(), "age"])


def _anchor_nrmse(curves, gene):
    gene_curves = curves[curves["gene"] == gene]
    model = gene_curves[gene_curves["source"] == "model"].set_index("age")
    truth = gene_curves[gene_curves["source"] == "truth"].set_index("age")
    common = model.index.intersection(truth.index)
    if len(common) < 2:
        return np.nan
    predicted = model.loc[common, "mean_log1p_cp10k"].to_numpy(dtype=float)
    observed = truth.loc[common, "mean_log1p_cp10k"].to_numpy(dtype=float)
    scale = float(np.ptp(observed))
    if scale <= 1e-12:
        return np.nan
    return float(np.sqrt(np.mean((predicted - observed) ** 2)) / scale)


def plot_liver_hematopoietic_order(curves, out_dir):
    scaled_parts = []
    gene_rows = []
    group_scores = []
    marker_colors = {}
    for group, genes in LIVER_HEMATOPOIETIC_MARKERS.items():
        base = np.asarray(matplotlib.colors.to_rgb(HEMATOPOIETIC_COLORS[group]))
        blends = np.linspace(0.0, 0.45, len(genes))
        for gene, blend in zip(genes, blends):
            marker_colors[gene] = tuple(base * (1.0 - blend) + blend)
            scaled = _model_scaled_curves(curves, gene)
            scaled["group"] = group
            scaled_parts.append(scaled)
            model = scaled[scaled["source"] == "model"]
            truth = scaled[scaled["source"] == "truth"]
            gene_rows.append({
                "group": group,
                "gene": gene,
                "model_peak_age": _peak_age(model),
                "truth_peak_age": _peak_age(truth),
                "anchor_nrmse": _anchor_nrmse(curves, gene),
                "n_truth_ages": int(len(truth)),
            })
    scaled_curves = pd.concat(scaled_parts, ignore_index=True)
    for group, genes in LIVER_HEMATOPOIETIC_MARKERS.items():
        for source in ("model", "truth"):
            selected = scaled_curves[
                (scaled_curves["group"] == group)
                & (scaled_curves["source"] == source)
            ]
            if selected.empty:
                continue
            scores = selected.groupby("age", as_index=False).agg(
                program_score=("normalized_expression", "mean"),
                n_markers=("gene", "nunique"))
            scores["group"] = group
            scores["source"] = source
            group_scores.append(scores)
    group_scores = pd.concat(group_scores, ignore_index=True)

    figure, axes = plt.subplots(2, 2, figsize=(12.4, 8.5), sharex=True)
    for axis, (group, genes) in zip(
            axes.ravel()[:3], LIVER_HEMATOPOIETIC_MARKERS.items()):
        for gene in genes:
            gene_curve = scaled_curves[scaled_curves["gene"] == gene]
            model = gene_curve[gene_curve["source"] == "model"].sort_values("age")
            truth = gene_curve[gene_curve["source"] == "truth"].sort_values("age")
            color = marker_colors[gene]
            axis.plot(model["age"], model["normalized_expression"],
                      color=color, linewidth=2.0, label=gene)
            axis.scatter(truth["age"], truth["normalized_expression"],
                         color=color, s=20, edgecolor="white", linewidth=0.5,
                         zorder=3)
        axis.set_title(f"{group} markers", color=HEMATOPOIETIC_COLORS[group])
        axis.set_ylabel("expression scaled to model range")
        axis.legend(frameon=False, fontsize=8, ncol=2)
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)

    score_axis = axes.ravel()[3]
    peak_rows = []
    for group in LIVER_HEMATOPOIETIC_MARKERS:
        color = HEMATOPOIETIC_COLORS[group]
        for source, linestyle, marker in (
                ("model", "-", None), ("truth", "--", "o")):
            score = group_scores[
                (group_scores["group"] == group)
                & (group_scores["source"] == source)
            ].sort_values("age")
            score_axis.plot(
                score["age"], score["program_score"], color=color,
                linewidth=2.6 if source == "model" else 1.5,
                linestyle=linestyle, marker=marker, markersize=4,
                label=f"{group} {source}")
            peak_rows.append({
                "group": group, "source": source,
                "peak_age": _peak_age(score, "program_score"),
                "n_markers": int(score["n_markers"].max()),
            })
    peaks = pd.DataFrame(peak_rows)
    model_peaks = peaks[peaks["source"] == "model"].sort_values("peak_age")
    order = " -> ".join(
        f"{row.group} E{row.peak_age:g}" for row in model_peaks.itertuples())
    score_axis.set_title(f"Marker-program peak order (model): {order}", fontsize=10)
    score_axis.set_ylabel("mean normalized marker score")
    score_axis.legend(frameon=False, fontsize=7.5, ncol=2)
    score_axis.grid(False)
    score_axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[2:]:
        axis.set_xlabel("embryonic age (day)")
    figure.suptitle(
        "Liver hematopoietic programs: erythroid, leukocyte/myeloid, and lymphoid",
        fontsize=14, y=0.985)
    figure.text(
        0.5, 0.012,
        "Solid lines: model; points/dashed lines: observed truth. Marker programs "
        "do not measure lineage abundance; Bcl11a also participates in erythropoiesis.",
        ha="center", fontsize=8.7, color="#4a4f55")
    figure.subplots_adjust(
        left=0.08, right=0.98, top=0.90, bottom=0.09,
        hspace=0.30, wspace=0.22)
    paths = _save_figure(
        figure, Path(out_dir) / "liver" / "A2_liver_hematopoietic_order")
    table_dir = Path(out_dir) / "liver" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    curve_path = table_dir / "liver_hematopoietic_marker_curves.csv"
    gene_path = table_dir / "liver_hematopoietic_marker_summary.csv"
    score_path = table_dir / "liver_hematopoietic_program_scores.csv"
    scaled_curves.to_csv(curve_path, index=False)
    pd.DataFrame(gene_rows).to_csv(gene_path, index=False)
    group_scores.merge(peaks, on=["group", "source"], how="left").to_csv(
        score_path, index=False)
    paths.update({
        "curve_table": str(curve_path),
        "marker_summary": str(gene_path),
        "program_scores": str(score_path),
        "model_peak_order": [
            {"group": row.group, "peak_age": float(row.peak_age)}
            for row in model_peaks.itertuples()
        ],
        "truth_peak_order": [
            {"group": row.group, "peak_age": float(row.peak_age)}
            for row in peaks[peaks["source"] == "truth"].sort_values(
                "peak_age").itertuples()
        ],
    })
    return paths


def plot_brain_cascade_single_panel(curves, cases, out_dir):
    figure, axis = plt.subplots(figsize=(10.8, 5.6))
    peak_ages = []
    normalized_rows = []
    nrmse_values = []
    for gene, color in zip(BRAIN_GENES, BRAIN_COLORS):
        model = _curve(curves, "Brain", gene, "model")
        case = _case_row(cases, "Brain", gene)
        values = _minmax(model["value"])
        peak_age = float(case.peak_age)
        peak_ages.append(peak_age)
        nrmse_values.append(float(case.anchor_nrmse))
        axis.plot(
            model["age"], values, color=color, linewidth=2.5,
            label=f"{gene} (anchor FAIL {case.anchor_nrmse:.3f})")
        for age, value in zip(model["age"], values):
            normalized_rows.append({
                "age": float(age), "gene": gene,
                "normalized_model_expression": float(value),
                "peak_age": peak_age,
                "anchor_nrmse": float(case.anchor_nrmse),
                "anchor_pass": bool(case.anchor_pass),
            })
    for start, end in zip(peak_ages[:-1], peak_ages[1:]):
        axis.annotate(
            "", xy=(end, 1.17), xytext=(start, 1.17),
            arrowprops=dict(arrowstyle="->", color="#4a4f55", linewidth=1.2))
    axis.set_xlim(9.35, 16.65)
    axis.set_ylim(-0.04, 1.24)
    axis.set_xlabel("embryonic age (day)")
    axis.set_ylabel("model expression, min-max normalized per gene")
    axis.set_title(
        "Brain model trajectories: Sox2 -> Pax6 -> Neurod1 -> Foxg1",
        fontsize=13, pad=14)
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                frameon=False, fontsize=8.5)
    axis.text(
        0.5, -0.18,
        "Relative timing order only; quantitative anchor validation failed "
        f"(NRMSE range {min(nrmse_values):.3f}-{max(nrmse_values):.3f}).",
        transform=axis.transAxes, ha="center", va="top", fontsize=9,
        color="#8b1d1d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff2f0",
                  edgecolor="#d8a2a2", linewidth=0.8))
    figure.subplots_adjust(left=0.09, right=0.76, top=0.88, bottom=0.24)
    paths = _save_figure(
        figure, Path(out_dir) / "brain" / "B1_brain_cascade_single_panel")
    table_path = Path(out_dir) / "brain" / "brain_normalized_model_curves.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(normalized_rows).to_csv(table_path, index=False)
    paths["table"] = str(table_path)
    return paths


def plot_brain_observed_truth_panel(curves, out_dir):
    figure, axis = plt.subplots(figsize=(10.8, 5.6))
    normalized_rows = []
    observed_maxima = {}
    for gene, color in zip(BRAIN_GENES, BRAIN_COLORS):
        truth = _curve(curves, "Brain", gene, "truth")
        values = _minmax(truth["value"])
        maximum = float(np.nanmax(truth["value"]))
        peak_ages = truth.loc[
            np.isclose(truth["value"], maximum), "age"].astype(float).tolist()
        observed_maxima[gene] = peak_ages
        peak_label = "/".join(f"E{age:g}" for age in peak_ages)
        axis.plot(
            truth["age"], values, color=color, linewidth=2.2,
            marker="o", markersize=5.2,
            label=f"{gene} (observed max {peak_label})")
        axis.scatter(
            peak_ages, np.ones(len(peak_ages)), color=color,
            s=42, edgecolor="white", linewidth=0.7, zorder=4)
        for age, raw_value, value in zip(
                truth["age"], truth["value"], values):
            normalized_rows.append({
                "age": float(age),
                "gene": gene,
                "source": "truth",
                "observed_mean_log1p_cp10k": float(raw_value),
                "normalized_observed_expression": float(value),
                "observed_max_ages": ";".join(
                    f"{peak_age:g}" for peak_age in peak_ages),
                "n_observed_ages": int(len(truth)),
            })

    axis.set_xlim(9.35, 16.65)
    axis.set_ylim(-0.04, 1.08)
    axis.set_xlabel("embryonic age (day)")
    axis.set_ylabel("observed expression, min-max normalized per gene")
    axis.set_title(
        "Brain observed data alone does not resolve the model-derived sequence",
        fontsize=13, pad=14)
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                frameon=False, fontsize=8.5)
    axis.text(
        0.5, -0.18,
        "Observed maxima collapse to two boundary groups: Sox2/Pax6 at E9.5; "
        "Neurod1/Foxg1 at E16.5. Eight observed ages; connecting lines are "
        "visual guides only.",
        transform=axis.transAxes, ha="center", va="top", fontsize=9,
        color="#42464b",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f2f5f7",
                  edgecolor="#aab5bd", linewidth=0.8))
    figure.subplots_adjust(left=0.09, right=0.73, top=0.88, bottom=0.24)
    paths = _save_figure(
        figure, Path(out_dir) / "brain" / "B2_brain_observed_truth_four_genes")
    table_path = Path(out_dir) / "brain" / "brain_normalized_truth_curves.csv"
    pd.DataFrame(normalized_rows).to_csv(table_path, index=False)
    paths["table"] = str(table_path)
    paths["observed_maxima"] = observed_maxima
    return paths


def load_domain_expression_curves(dense_dir, genes, domain, *,
                                  sources=("model",), target_sum=1e4):
    dense_dir = Path(dense_dir)
    manifest, rows = dense_manifest(dense_dir)
    observed_ages = np.asarray(manifest.get("observed_ages", []), dtype=float)
    available = list(map(str, manifest.get("genes", [])))
    missing = [gene for gene in genes if gene not in available]
    if missing:
        raise ValueError(f"genes missing from dense panel: {missing}")
    output = []
    for row in rows:
        path = _resolve_path(row["path"], dense_dir)
        frame = ad.read_h5ad(path, backed="r")
        try:
            source_values = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            domains = frame.obs["domain"].astype(str).to_numpy()
            gene_index = {str(gene): index for index, gene in enumerate(frame.var_names)}
            indices = [gene_index[gene] for gene in genes]
            for source in sources:
                if source == "truth" and (
                        observed_ages.size == 0
                        or not np.any(np.isclose(
                            float(row["time_raw"]), observed_ages))):
                    continue
                keep = (source_values == str(source)) & (domains == str(domain))
                values = np.full(len(genes), np.nan, dtype=float)
                n_cells = int(keep.sum())
                if n_cells:
                    normalized = _normalize_gene_columns(
                        frame.X[keep], indices, target_sum=target_sum)
                    values = np.nanmean(normalized, axis=0)
                for gene, value in zip(genes, values):
                    output.append({
                        "age": float(row["time_raw"]),
                        "time_label": str(row["time_label"]),
                        "domain": str(domain), "gene": gene,
                        "source": str(source),
                        "mean_log1p_cp10k": float(value),
                        "n_cells": n_cells,
                    })
        finally:
            frame.file.close()
    return pd.DataFrame(output)


def load_domain_model_curves(dense_dir, genes, domain, *, target_sum=1e4):
    """Backward-compatible model-only domain curves for the sympathetic panel."""
    curves = load_domain_expression_curves(
        dense_dir, genes, domain, sources=("model",), target_sum=target_sum)
    return curves.rename(columns={
        "mean_log1p_cp10k": "model_mean_log1p_cp10k",
        "n_cells": "n_model_cells",
    }).drop(columns=["source"])


def plot_sympathetic_expr_geom_coupling(expression, motion, coupling, out_dir):
    figure, axis = plt.subplots(figsize=(11.2, 6.0))
    for gene, color in zip(SYMPATHETIC_GENES, SYMPATHETIC_COLORS):
        curve = expression[expression["gene"] == gene].sort_values("age")
        axis.plot(
            curve["age"], curve["model_mean_log1p_cp10k"],
            color=color, linewidth=2.1, label=gene)
    axis.set_xlabel("embryonic age (day)")
    axis.set_ylabel("Sympathetic nerve mean log1p(CP10K)")
    axis.grid(False)
    axis.spines["top"].set_visible(False)

    domain_motion = motion[motion["domain"] == "Sympathetic nerve"].sort_values(
        "midpoint_age")
    other = axis.twinx()
    other.plot(
        domain_motion["midpoint_age"], domain_motion["centroid_speed"],
        color="#3e4349", linewidth=2.8, linestyle="--",
        label="matched-trajectory centroid speed")
    failed = domain_motion[~domain_motion["geometry_interval_qc_pass"]]
    if not failed.empty:
        other.scatter(
            failed["midpoint_age"], failed["centroid_speed"], marker="x",
            s=38, linewidth=1.3, color="#b2182b", label="speed interval QC fail")
    other.set_ylabel("domain centroid speed")
    other.spines["top"].set_visible(False)

    lines = axis.lines + other.lines
    labels = [line.get_label() for line in lines]
    if not failed.empty:
        lines.append(other.collections[-1])
        labels.append("speed interval QC fail")
    figure.legend(lines, labels, loc="upper left", ncol=1,
                  frameon=False, bbox_to_anchor=(0.76, 0.82), fontsize=8.5)
    axis.set_title(
        "Sympathetic nerve: axon-growth expression program and domain motion",
        fontsize=13, pad=14)
    axis.text(
        0.5, -0.18,
        "Domain-level exploratory analysis; global geometry QC failed; "
        "lag-selected correlations are descriptive and make no causal claim.",
        transform=axis.transAxes, ha="center", va="top", fontsize=9,
        color="#8b1d1d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff2f0",
                  edgecolor="#d8a2a2", linewidth=0.8))
    figure.subplots_adjust(left=0.09, right=0.73, top=0.87, bottom=0.23)
    paths = _save_figure(
        figure, Path(out_dir) / "sympathetic" / "C1_sympathetic_expr_geom_coupling")

    table_dir = Path(out_dir) / "sympathetic" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    expression_path = table_dir / "sympathetic_five_gene_curves.csv"
    coupling_path = table_dir / "sympathetic_five_gene_coupling.csv"
    motion_path = table_dir / "sympathetic_motion.csv"
    expression.to_csv(expression_path, index=False)
    coupling[
        (coupling["domain"] == "Sympathetic nerve")
        & coupling["gene"].isin(SYMPATHETIC_GENES)
    ].to_csv(coupling_path, index=False)
    domain_motion.to_csv(motion_path, index=False)
    paths.update({
        "expression_table": str(expression_path),
        "coupling_table": str(coupling_path),
        "motion_table": str(motion_path),
    })
    return paths


def batch_gene_animations(dense_dir, out_dir, *, grid_size=40,
                          appendix_ncols=6,
                          gif_duration=DEFAULT_GIF_DURATION,
                          projection="mean", output_suffix=""):
    groups = [
        ("liver", LIVER_ANIMATION_GENES, None),
        ("brain", BRAIN_GENES, None),
        ("sympathetic", SYMPATHETIC_ANIMATION_GENES, "Sympathetic nerve"),
    ]
    output = {}
    for case_name, genes, domain in groups:
        animation_name = (
            "animations" if not output_suffix else f"animations_{output_suffix}")
        animation_dir = Path(out_dir) / case_name / animation_name
        print(
            f"rendering {case_name} animations: {','.join(genes)} "
            f"domain={domain or 'all'}", flush=True)
        output[case_name] = write_dense_time_animations(
            dense_dir, animation_dir, genes=genes, domain=domain,
            grid_size=grid_size, appendix_panels=True,
            appendix_ncols=appendix_ncols, separate_gene_dirs=True,
            projection=projection, gif_duration=gif_duration)
    return output


def _write_output_readme(out_dir, *, gif_duration=DEFAULT_GIF_DURATION):
    duration_ms = int(round(float(gif_duration) * 1000))
    text = f"""#  case study 

- `liver/` truth/model/linear baseline  globin panel Afp/Alb  mean-projection  middle-slice 
- `liver/A2_liver_hematopoietic_order.*`/ marker  model truth marker program 
- `brain/`normalized model  mean-projection  middle-slice  29  `summary.json`
- `brain/B2_brain_observed_truth_four_genes.*` 8 Timepoint
- `sympathetic/`Gene expression domain  Stmn3/Gap43  19  mean-projection  middle-slice domain 

 mean-projection  middle-slice GIF volume HTML  xy/xz/yz Timepoint PNG/SVGSympathetic nerve
 domain presence mask Timepoint 29 
GIF  {duration_ms} ms/

 dense  `source=model`  E12.5  Spinal cord 
dense manifest  `summary.json` truth  baseline 

Brain Sympathetic  domain 
 shell 
"""
    path = Path(out_dir) / "README.md"
    path.write_text(text, encoding="utf-8")
    return str(path)


def build_case_study_visualizations(dense_dir, bio_dir, out_dir, *,
                                    animations=True, grid_size=40,
                                    appendix_ncols=6,
                                    gif_duration=DEFAULT_GIF_DURATION):
    bio_dir = Path(bio_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(bio_dir / "tables" / "A_temporal_curves.csv")
    cases = pd.read_csv(bio_dir / "tables" / "organ_marker_case_studies.csv")
    motion = pd.read_csv(
        bio_dir / "tables" / "domain_matched_trajectory_motion.csv")
    coupling = pd.read_csv(bio_dir / "tables" / "C_domain_coupling.csv")

    dense_manifest_data, dense_rows = dense_manifest(dense_dir)
    sympathetic_expression = load_domain_model_curves(
        dense_dir, SYMPATHETIC_GENES, "Sympathetic nerve")
    hematopoietic_genes = list(dict.fromkeys(
        gene for genes in LIVER_HEMATOPOIETIC_MARKERS.values()
        for gene in genes))
    hematopoietic_curves = load_domain_expression_curves(
        dense_dir, hematopoietic_genes, "Liver", sources=("model", "truth"))
    brain_figures = plot_brain_cascade_single_panel(curves, cases, out_dir)
    observed_brain = plot_brain_observed_truth_panel(curves, out_dir)
    brain_figures.update({
        "observed_png": observed_brain["png"],
        "observed_svg": observed_brain["svg"],
        "observed_table": observed_brain["table"],
        "observed_maxima": observed_brain["observed_maxima"],
    })
    liver_figures = plot_liver_four_gene_panel(curves, cases, out_dir)
    liver_figures["hematopoietic_order"] = plot_liver_hematopoietic_order(
        hematopoietic_curves, out_dir)
    figures = {
        "liver": liver_figures,
        "brain": brain_figures,
        "sympathetic": plot_sympathetic_expr_geom_coupling(
            sympathetic_expression, motion, coupling, out_dir),
    }
    animation_outputs = {}
    middle_slice_outputs = {}
    if animations:
        animation_outputs = batch_gene_animations(
            dense_dir, out_dir, grid_size=grid_size,
            appendix_ncols=appendix_ncols,
            gif_duration=gif_duration,
            projection="mean")
        middle_slice_outputs = batch_gene_animations(
            dense_dir, out_dir, grid_size=grid_size,
            appendix_ncols=appendix_ncols,
            gif_duration=gif_duration,
            projection="mid", output_suffix="mid")
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dense_dir": str(dense_dir),
        "bio_dir": str(bio_dir),
        "n_dense_frames": len(dense_rows),
        "gif_duration_seconds": float(gif_duration),
        "dense_postprocess_filters": dense_manifest_data.get(
            "postprocess_filters", []),
        "figures": figures,
        "animations": animation_outputs,
        "middle_slice_animations": middle_slice_outputs,
        "liver_anchor_pass": {
            gene: bool(_case_row(cases, "Liver", gene).anchor_pass)
            for gene in LIVER_GENES
        },
        "liver_hematopoietic_order": figures["liver"]["hematopoietic_order"],
        "brain_anchor_nrmse": {
            gene: float(_case_row(cases, "Brain", gene).anchor_nrmse)
            for gene in BRAIN_GENES
        },
        "sympathetic_scope": (
            "domain-level exploratory expression-motion overlay; global geometry "
            "QC failed; no single-cell or causal claim"),
        "limitations": [
            "single embryo per observed age",
            "Brain marker interpretation remains subject to anchor validation",
            "Sympathetic motion is domain-level and global geometry QC failed",
            "Stage 2 broadcasts one expression latent per domain",
        ],
    }
    summary["readme"] = _write_output_readme(
        out_dir, gif_duration=gif_duration)
    summary_path = out_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument("--bio-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--grid-size", type=int, default=40)
    parser.add_argument("--appendix-ncols", type=int, default=6)
    parser.add_argument(
        "--gif-duration", type=float, default=DEFAULT_GIF_DURATION,
        help="seconds displayed per GIF frame")
    parser.add_argument("--skip-animations", action="store_true")
    args = parser.parse_args()
    summary = build_case_study_visualizations(
        args.dense_dir, args.bio_dir, args.out_dir,
        animations=not args.skip_animations, grid_size=args.grid_size,
        appendix_ncols=args.appendix_ncols,
        gif_duration=args.gif_duration)
    print(json.dumps({
        "summary": str(Path(args.out_dir) / "summary.json"),
        "figures": summary["figures"],
        "animation_cases": list(summary["animations"]),
    }, indent=2))


if __name__ == "__main__":
    main()
