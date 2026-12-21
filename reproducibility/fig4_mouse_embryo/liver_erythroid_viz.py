"""Liver globin-switch and erythroid-maturation figures for the mouse case study.

Two scopes are kept strictly separate here:

* Domain-level curves (``Liver`` domain mean) are available for model, linear
  baseline and observed truth. These drive the globin-switch and maturation
  program figures.
* Erythroid-cell gating is only meaningful on observed truth. The model decoder
  emits one expression latent per domain, so after per-cell CP10K normalization
  every model cell inside a domain is identical (rank-1). Gating the model by a
  hemoglobin-fraction threshold therefore selects all cells or none, and cannot
  isolate an erythroid subpopulation. ``rank_one_diagnostics`` quantifies this.
"""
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
import scipy.sparse as sp

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.cli.dense_time_animation import _resolve_path


EMBRYONIC_GLOBINS = ["Hbb-y", "Hba-x", "Hbb-bh1"]
ADULT_GLOBINS = ["Hbb-bs", "Hbb-bt", "Hba-a1"]
GLOBIN_GENES = EMBRYONIC_GLOBINS + ADULT_GLOBINS

# Used only to score how erythroid an observed cell is; deliberately wider than
# the six figure genes so the gate does not depend on the switch itself.
HB_GATE_GENES = [
    "Hbb-y", "Hba-x", "Hbb-bh1", "Hbb-bs", "Hbb-bt", "Hba-a1", "Hba-a2",
]
HB_GATE_THRESHOLD = 0.2

ERYTHROID_STAGES = {
    "Early / progenitor": ["Cd34", "Lmo2", "Tal1", "Mki67"],
    "Mid / heme synthesis": [
        "Klf1", "Alas2", "Fech", "Hmbs", "Cpox", "Alad",
        "Slc25a37", "Abcb10", "Tfrc", "Gypa", "Car2", "Blvrb",
    ],
    "Late / membrane and terminal": [
        "Slc4a1", "Sptb", "Dmtn", "Tmod1", "Gypc", "Prdx2", "Rhd", "Foxo3",
    ],
}

# Markers whose stage assignment does not survive a literature check. They are
# still plotted -- dropping them would hide the caveat -- but are flagged in the
# figure legend and in the marker summary table so they are never read as
# erythroid-stage evidence.
#   not_erythroid_specific: broadly expressed outside the erythroid lineage, so
#     a non-haematopoietic signal here is real biology, not contamination.
#   stage_spans_mid_and_late / stage_is_early_mid: real erythroid genes whose
#     peak sits outside the group they are grouped under.
#   stage_unverified: no mouse erythroid staging evidence found.
MARKER_CAVEATS = {
    "Cd34": "not_erythroid_specific",     # HSC/progenitor pan-marker
    "Mki67": "not_erythroid_specific",    # generic proliferation
    "Car2": "not_erythroid_specific",     # kidney, bone, stomach, brain
    "Tfrc": "stage_is_early_mid",         # CD71 peaks pro/basophilic, then falls
    "Klf1": "stage_spans_mid_and_late",   # also drives enucleation
    "Foxo3": "stage_spans_mid_and_late",  # also cell-cycle exit
    "Rhd": "stage_unverified",
    "Blvrb": "stage_unverified",
}

SWITCH_REGULATORS = ["Klf1", "Sox6", "Bcl11a"]

MODEL_COLOR = "#24557a"
BASELINE_COLOR = "#c39b6a"
TRUTH_COLOR = "#555b61"
EMBRYONIC_COLOR = "#b2182b"
ADULT_COLOR = "#2166ac"
STAGE_COLORS = {
    "Early / progenitor": "#2166ac",
    "Mid / heme synthesis": "#b28b16",
    "Late / membrane and terminal": "#b2182b",
}
REGULATOR_COLORS = {"Klf1": "#16817a", "Sox6": "#8e5aa9", "Bcl11a": "#c54e52"}

RANK_ONE_NOTE = (
    "Model decoder emits one expression latent per domain: after CP10K "
    "normalization all model cells in a domain are identical (rank-1), so "
    "erythroid gating is only possible on observed truth."
)


def _save_figure(figure, prefix, *, dpi=300):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {"png": prefix.with_suffix(".png"), "svg": prefix.with_suffix(".svg")}
    figure.savefig(paths["png"], dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {key: str(path) for key, path in paths.items()}


def _dense_array(matrix):
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def _minmax(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    output = np.full_like(values, np.nan, dtype=float)
    if not finite.any():
        return output
    lo = float(np.nanmin(values[finite]))
    span = float(np.nanmax(values[finite]) - lo)
    output[finite] = 0.0 if span <= 1e-12 else (values[finite] - lo) / span
    return output


def _model_scaled(frame, gene, value_column="mean_log1p_cp10k",
                  reference_frame=None):
    """Scale every source of one gene to that gene's model min-max range.

    ``reference_frame`` lets a gated frame reuse the ungated model range, so
    gated and ungated curves stay on one comparable axis. Falls back to any
    finite rows when the model side is missing or entirely NaN.
    """
    subset = frame[frame["gene"] == gene].copy()
    source_frame = frame if reference_frame is None else reference_frame
    candidates = source_frame[source_frame["gene"] == gene]
    reference = candidates[
        (candidates["source"] == "model")
        & np.isfinite(candidates[value_column])]
    if reference.empty:
        reference = candidates[np.isfinite(candidates[value_column])]
    if reference.empty:
        subset["scaled"] = np.nan
        return subset
    lo = float(reference[value_column].min())
    span = float(reference[value_column].max() - lo)
    subset["scaled"] = (
        0.0 if span <= 1e-12 else (subset[value_column] - lo) / span)
    return subset


def _peak_age(frame, value_column):
    finite = frame[np.isfinite(frame[value_column])]
    if finite.empty:
        return float("nan")
    return float(finite.loc[finite[value_column].idxmax(), "age"])


def _half_rise_age(frame, value_column):
    """Age at which a curve first reaches half its own min-to-max range.

    Peak age cannot order monotone curves: every rising program peaks at the
    last frame regardless of when it actually turns on. Half-rise time is the
    ordering statistic used for the maturation panels; peak age is kept only as
    a secondary descriptor.
    """
    finite = frame[np.isfinite(frame[value_column])].sort_values("age")
    if finite.empty:
        return float("nan")
    ages = finite["age"].to_numpy(dtype=float)
    values = finite[value_column].to_numpy(dtype=float)
    low, high = float(np.min(values)), float(np.max(values))
    if high - low <= 1e-12:
        return float("nan")
    target = low + 0.5 * (high - low)
    for index in range(len(values) - 1):
        left, right = values[index], values[index + 1]
        if (left - target) * (right - target) <= 0.0 and left != right:
            weight = abs(left - target) / abs(right - left)
            return float(ages[index] + weight * (ages[index + 1] - ages[index]))
    return float("nan")


def _anchor_nrmse(frame, gene, value_column="mean_log1p_cp10k",
                  source="model"):
    """NRMSE of one source against truth at shared observed ages."""
    gene_frame = frame[frame["gene"] == gene]
    predicted = gene_frame[gene_frame["source"] == source].set_index("age")
    observed = gene_frame[gene_frame["source"] == "truth"].set_index("age")
    common = predicted.index.intersection(observed.index)
    if len(common) < 2:
        return float("nan")
    left = predicted.loc[common, value_column].to_numpy(dtype=float)
    right = observed.loc[common, value_column].to_numpy(dtype=float)
    scale = float(np.ptp(right))
    if scale <= 1e-12:
        return float("nan")
    return float(np.sqrt(np.mean((left - right) ** 2)) / scale)


def _zero_crossing(ages, values):
    """First age where ``values`` crosses zero, linearly interpolated."""
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(ages)
    ages, values = ages[order], values[order]
    finite = np.isfinite(values)
    ages, values = ages[finite], values[finite]
    for index in range(len(values) - 1):
        low, high = values[index], values[index + 1]
        if low == 0.0:
            return float(ages[index])
        if low * high < 0.0:
            weight = abs(low) / (abs(low) + abs(high))
            return float(ages[index] + weight * (ages[index + 1] - ages[index]))
    return float("nan")


def load_liver_curves(dense_dir, genes, *, domain="Liver",
                      sources=("model", "baseline", "truth"),
                      target_sum=1e4, gate_genes=HB_GATE_GENES,
                      gate_threshold=None):
    """Domain-level expression curves, optionally gated to erythroid cells.

    Returns one row per (age, gene, source) with both a per-cell mean of
    log1p(CP10K) -- matching the existing case-study panels -- and a pseudobulk
    CP10K value, which is what group ratios should be built from.
    """
    dense_dir = Path(dense_dir)
    manifest, rows = dense_manifest(dense_dir)
    observed_ages = np.asarray(manifest.get("observed_ages", []), dtype=float)
    available = set(map(str, manifest.get("genes", [])))
    missing = [gene for gene in genes if gene not in available]
    if missing:
        raise ValueError(f"genes missing from dense panel: {missing}")

    output = []
    for row in rows:
        frame = ad.read_h5ad(_resolve_path(row["path"], dense_dir), backed="r")
        try:
            names = list(map(str, frame.var_names))
            index = {gene: position for position, gene in enumerate(names)}
            columns = [index[gene] for gene in genes]
            gate_columns = [
                index[gene] for gene in gate_genes if gene in index]
            source_values = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            domains = frame.obs["domain"].astype(str).to_numpy()
            age = float(row["time_raw"])
            for source in sources:
                if source == "truth" and not (
                        observed_ages.size
                        and np.any(np.isclose(age, observed_ages))):
                    continue
                keep = (source_values == str(source)) & (domains == str(domain))
                n_domain = int(keep.sum())
                counts = (
                    _dense_array(frame.X[keep]) if n_domain
                    else np.zeros((0, len(names))))
                totals = counts.sum(axis=1)
                gate_fraction = np.full(n_domain, np.nan, dtype=float)
                if n_domain and gate_columns:
                    gate_fraction = np.divide(
                        counts[:, gate_columns].sum(axis=1),
                        np.maximum(totals, 1.0))
                selected = np.ones(n_domain, dtype=bool)
                if gate_threshold is not None and n_domain:
                    selected = gate_fraction >= float(gate_threshold)
                n_cells = int(selected.sum())
                safe = np.maximum(totals[selected], 1.0)
                pool = counts[selected]
                pooled_total = float(safe.sum())
                for position, gene in zip(columns, genes):
                    values = pool[:, position]
                    output.append({
                        "age": age,
                        "time_label": str(row["time_label"]),
                        "domain": str(domain),
                        "gene": gene,
                        "source": str(source),
                        "mean_log1p_cp10k": (
                            float(np.mean(np.log1p(values / safe * target_sum)))
                            if n_cells else float("nan")),
                        "pseudobulk_cp10k": (
                            float(values.sum() / pooled_total * target_sum)
                            if pooled_total > 0 else float("nan")),
                        "n_cells": n_cells,
                        "n_domain_cells": n_domain,
                        "gate_threshold": (
                            float("nan") if gate_threshold is None
                            else float(gate_threshold)),
                        "gated_fraction": (
                            float(n_cells / n_domain) if n_domain
                            else float("nan")),
                        "median_gate_fraction": (
                            float(np.nanmedian(gate_fraction)) if n_domain
                            else float("nan")),
                    })
        finally:
            frame.file.close()
    return pd.DataFrame(output)


def rank_one_diagnostics(dense_dir, *, domain="Liver",
                         sources=("model", "truth"), target_sum=1e4):
    """Quantify whether each source has within-domain expression heterogeneity."""
    dense_dir = Path(dense_dir)
    manifest, rows = dense_manifest(dense_dir)
    observed_ages = np.asarray(manifest.get("observed_ages", []), dtype=float)
    output = []
    for row in rows:
        age = float(row["time_raw"])
        frame = ad.read_h5ad(_resolve_path(row["path"], dense_dir), backed="r")
        try:
            source_values = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            domains = frame.obs["domain"].astype(str).to_numpy()
            for source in sources:
                if source == "truth" and not (
                        observed_ages.size
                        and np.any(np.isclose(age, observed_ages))):
                    continue
                keep = (source_values == str(source)) & (domains == str(domain))
                if keep.sum() < 3:
                    continue
                counts = _dense_array(frame.X[keep])
                totals = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
                normalized = counts / totals * target_sum
                means = normalized.mean(axis=0)
                relative = np.divide(
                    normalized.std(axis=0), np.maximum(means, 1e-12))
                singular = np.linalg.svd(counts, compute_uv=False)
                output.append({
                    "age": age,
                    "domain": str(domain),
                    "source": str(source),
                    "n_cells": int(keep.sum()),
                    "max_relative_sd_after_cp10k": float(relative.max()),
                    "median_relative_sd_after_cp10k": float(
                        np.median(relative)),
                    "sv1_variance_explained": float(
                        singular[0] ** 2 / float((singular ** 2).sum())),
                })
        finally:
            frame.file.close()
    return pd.DataFrame(output)


def plot_globin_six_genes(curves, out_dir, *, prefix="D1_liver_globin_six_genes"):
    """Absolute model/baseline/truth curves for three embryonic + three adult globins."""
    figure, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), sharex=True)
    rows = []
    for axis, gene in zip(axes.ravel(), GLOBIN_GENES):
        is_embryonic = gene in EMBRYONIC_GLOBINS
        accent = EMBRYONIC_COLOR if is_embryonic else ADULT_COLOR
        for source, color, style, width, marker in (
                ("model", MODEL_COLOR, "-", 2.4, None),
                ("baseline", BASELINE_COLOR, "--", 1.8, None),
                ("truth", TRUTH_COLOR, "-", 1.2, "o")):
            subset = curves[
                (curves["gene"] == gene) & (curves["source"] == source)
            ].sort_values("age")
            if subset.empty:
                continue
            axis.plot(
                subset["age"], subset["mean_log1p_cp10k"], color=color,
                linestyle=style, linewidth=width, marker=marker,
                markersize=4.2, label=source)
        model_nrmse = _anchor_nrmse(curves, gene, source="model")
        baseline_nrmse = _anchor_nrmse(curves, gene, source="baseline")
        model_curve = curves[
            (curves["gene"] == gene) & (curves["source"] == "model")]
        truth_curve = curves[
            (curves["gene"] == gene) & (curves["source"] == "truth")]
        axis.set_title(
            f"{gene} · {'embryonic' if is_embryonic else 'adult'}\n"
            f"model NRMSE {model_nrmse:.3f} · baseline {baseline_nrmse:.3f}",
            fontsize=10.5, color=accent)
        axis.set_ylabel("mean log1p(CP10K)")
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)
        rows.append({
            "gene": gene,
            "globin_class": "embryonic" if is_embryonic else "adult",
            "model_peak_age": _peak_age(model_curve, "mean_log1p_cp10k"),
            "truth_peak_age": _peak_age(truth_curve, "mean_log1p_cp10k"),
            "model_half_rise_age": _half_rise_age(
                model_curve, "mean_log1p_cp10k"),
            "truth_half_rise_age": _half_rise_age(
                truth_curve, "mean_log1p_cp10k"),
            "model_anchor_nrmse": model_nrmse,
            "baseline_anchor_nrmse": baseline_nrmse,
            "model_beats_baseline": bool(
                np.isfinite(model_nrmse) and np.isfinite(baseline_nrmse)
                and model_nrmse < baseline_nrmse),
            "n_truth_ages": int(len(truth_curve)),
        })
    for axis in axes[-1]:
        axis.set_xlabel("embryonic age (day)")
    handles = [
        Line2D([0], [0], color=MODEL_COLOR, linewidth=2.4, label="DynaST model"),
        Line2D([0], [0], color=BASELINE_COLOR, linewidth=1.8, linestyle="--",
               label="linear baseline"),
        Line2D([0], [0], color=TRUTH_COLOR, linewidth=1.2, marker="o",
               markersize=4.2, label="observed truth"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.947))
    figure.suptitle(
        "Liver globin genes: embryonic (top) and adult (bottom) types",
        fontsize=14, y=0.995)
    figure.text(
        0.5, 0.012,
        "Liver domain mean over 29 dense frames; truth shown at the 8 observed "
        "ages only. " + RANK_ONE_NOTE,
        ha="center", fontsize=8.4, color="#42464b", wrap=True)
    figure.subplots_adjust(top=0.845, bottom=0.115, left=0.07, right=0.985,
                           hspace=0.40, wspace=0.27)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    paths["summary"] = pd.DataFrame(rows)
    return paths


def plot_globin_switch(curves, out_dir, *, prefix="D1b_liver_globin_switch"):
    """Normalized class programs plus the log2(adult/embryonic) switch ratio."""
    figure, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))

    program_rows = []
    class_axis = axes[0]
    for label, genes, color in (
            ("embryonic", EMBRYONIC_GLOBINS, EMBRYONIC_COLOR),
            ("adult", ADULT_GLOBINS, ADULT_COLOR)):
        for source, style, width, marker in (
                ("model", "-", 2.6, None), ("truth", "--", 1.4, "o")):
            parts = []
            for gene in genes:
                scaled = _model_scaled(curves, gene)
                parts.append(scaled[scaled["source"] == source])
            combined = pd.concat(parts, ignore_index=True)
            if combined.empty:
                continue
            score = combined.groupby("age", as_index=False).agg(
                program_score=("scaled", "mean"),
                n_markers=("gene", "nunique"))
            class_axis.plot(
                score["age"], score["program_score"], color=color,
                linestyle=style, linewidth=width, marker=marker,
                markersize=4.4, label=f"{label} {source}")
            score["globin_class"] = label
            score["source"] = source
            score["peak_age"] = _peak_age(score, "program_score")
            program_rows.append(score)
    class_axis.set_xlabel("embryonic age (day)")
    class_axis.set_ylabel("mean expression scaled to model range")
    class_axis.set_title("Globin class programs", fontsize=11.5)
    class_axis.legend(frameon=False, fontsize=8.5)
    class_axis.grid(False)
    class_axis.spines[["top", "right"]].set_visible(False)
    programs = pd.concat(program_rows, ignore_index=True)

    ratio_axis = axes[1]
    ratio_rows = []
    crossings = {}
    for source, color, style, width, marker in (
            ("model", MODEL_COLOR, "-", 2.6, None),
            ("baseline", BASELINE_COLOR, "--", 1.8, None),
            ("truth", TRUTH_COLOR, "-", 1.3, "o")):
        subset = curves[curves["source"] == source]
        if subset.empty:
            continue
        pivot = subset.pivot_table(
            index="age", columns="gene", values="pseudobulk_cp10k",
            aggfunc="mean")
        embryonic = pivot.reindex(
            columns=EMBRYONIC_GLOBINS).sum(axis=1, min_count=1)
        adult = pivot.reindex(columns=ADULT_GLOBINS).sum(axis=1, min_count=1)
        ratio = np.log2(
            np.maximum(adult, 1e-9) / np.maximum(embryonic, 1e-9))
        ratio_axis.plot(
            ratio.index, ratio.to_numpy(), color=color, linestyle=style,
            linewidth=width, marker=marker, markersize=4.4, label=source)
        crossing = _zero_crossing(ratio.index.to_numpy(), ratio.to_numpy())
        crossings[source] = crossing
        for age, value in ratio.items():
            ratio_rows.append({
                "age": float(age), "source": source,
                "embryonic_pseudobulk_cp10k": float(embryonic.loc[age]),
                "adult_pseudobulk_cp10k": float(adult.loc[age]),
                "log2_adult_over_embryonic": float(value),
                "zero_crossing_age": crossing,
            })
        if np.isfinite(crossing):
            ratio_axis.axvline(crossing, color=color, linestyle=":",
                               linewidth=1.2, alpha=0.8)
    ratio_axis.axhline(0.0, color="#8b8f94", linewidth=1.0)
    ratio_axis.set_xlabel("embryonic age (day)")
    ratio_axis.set_ylabel("log2(adult / embryonic) pseudobulk CP10K")
    crossing_label = " · ".join(
        f"{source} E{value:.2f}"
        for source, value in crossings.items() if np.isfinite(value))
    ratio_axis.set_title(
        f"Switch point (ratio = 1)\n{crossing_label or 'no crossing'}",
        fontsize=11.5)
    ratio_axis.legend(frameon=False, fontsize=8.5)
    ratio_axis.grid(False)
    ratio_axis.spines[["top", "right"]].set_visible(False)
    ratios = pd.DataFrame(ratio_rows)

    regulator_axis = axes[2]
    regulator_rows = []
    for gene in SWITCH_REGULATORS:
        if gene not in set(curves["gene"]):
            continue
        scaled = _model_scaled(curves, gene)
        model = scaled[scaled["source"] == "model"].sort_values("age")
        truth = scaled[scaled["source"] == "truth"].sort_values("age")
        color = REGULATOR_COLORS.get(gene, "#4a4f55")
        regulator_axis.plot(
            model["age"], model["scaled"], color=color, linewidth=2.3,
            label=gene)
        regulator_axis.scatter(
            truth["age"], truth["scaled"], color=color, s=22,
            edgecolor="white", linewidth=0.5, zorder=3)
        regulator_rows.append({
            "gene": gene,
            "model_peak_age": _peak_age(model, "scaled"),
            "truth_peak_age": _peak_age(truth, "scaled"),
            "anchor_nrmse": _anchor_nrmse(curves, gene),
        })
    model_crossing = crossings.get("model", float("nan"))
    if np.isfinite(model_crossing):
        regulator_axis.axvline(
            model_crossing, color="#8b8f94", linestyle=":", linewidth=1.4)
        regulator_axis.text(
            model_crossing, 1.02, f" switch E{model_crossing:.2f}",
            fontsize=8.5, color="#4a4f55", va="bottom")
    regulator_axis.set_xlabel("embryonic age (day)")
    regulator_axis.set_ylabel("expression scaled to model range")
    regulator_axis.set_title("Switch regulators", fontsize=11.5)
    regulator_axis.legend(frameon=False, fontsize=8.5)
    regulator_axis.grid(False)
    regulator_axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        "Liver globin switch: embryonic-to-adult transition and its regulators",
        fontsize=14, y=0.99)
    figure.text(
        0.5, 0.015,
        "Ratios use pseudobulk CP10K summed over each globin class; class "
        "programs use per-gene model-range scaling. Regulator panel is "
        "descriptive co-timing, not a causal claim.",
        ha="center", fontsize=8.4, color="#42464b")
    figure.subplots_adjust(top=0.80, bottom=0.175, left=0.06, right=0.985,
                           wspace=0.29)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    paths["programs"] = programs
    paths["ratios"] = ratios
    paths["regulators"] = pd.DataFrame(regulator_rows)
    paths["switch_ages"] = {
        source: float(value) for source, value in crossings.items()}
    return paths


def plot_erythroid_maturation(curves, out_dir, *,
                              prefix="D2_liver_erythroid_maturation",
                              gate_label=None, reference_curves=None,
                              model_curves=None):
    """Early / mid / late erythroid maturation programs in the Liver domain.

    ``model_curves`` supplies the model rows separately. A gated frame must use
    this: gating a rank-1 model drops whole ages at once, which would truncate
    the model curve rather than subset it.
    """
    if model_curves is not None:
        curves = pd.concat(
            [curves[curves["source"] != "model"],
             model_curves[model_curves["source"] == "model"]],
            ignore_index=True)
    scaled_parts = []
    marker_rows = []
    marker_colors = {}
    for stage, genes in ERYTHROID_STAGES.items():
        present = [gene for gene in genes if gene in set(curves["gene"])]
        base = np.asarray(matplotlib.colors.to_rgb(STAGE_COLORS[stage]))
        blends = np.linspace(0.0, 0.55, max(len(present), 1))
        for gene, blend in zip(present, blends):
            marker_colors[gene] = tuple(base * (1.0 - blend) + blend)
            scaled = _model_scaled(
                curves, gene, reference_frame=reference_curves)
            scaled["stage"] = stage
            scaled_parts.append(scaled)
            model = scaled[scaled["source"] == "model"]
            truth = scaled[scaled["source"] == "truth"]
            marker_rows.append({
                "stage": stage,
                "gene": gene,
                "stage_caveat": MARKER_CAVEATS.get(gene, ""),
                "model_half_rise_age": _half_rise_age(model, "scaled"),
                "truth_half_rise_age": _half_rise_age(truth, "scaled"),
                "model_peak_age": _peak_age(model, "scaled"),
                "truth_peak_age": _peak_age(truth, "scaled"),
                "anchor_nrmse": _anchor_nrmse(curves, gene),
                "n_truth_ages": int(len(truth)),
            })
    scaled_curves = pd.concat(scaled_parts, ignore_index=True)

    # "core" drops markers whose stage assignment failed the literature check,
    # so the ordering statistic is not carried by non-erythroid genes.
    stage_rows = []
    for stage in ERYTHROID_STAGES:
        for source in ("model", "truth"):
            for scope in ("all", "core"):
                subset = scaled_curves[
                    (scaled_curves["stage"] == stage)
                    & (scaled_curves["source"] == source)]
                if scope == "core":
                    subset = subset[~subset["gene"].isin(MARKER_CAVEATS)]
                if subset.empty:
                    continue
                score = subset.groupby("age", as_index=False).agg(
                    program_score=("scaled", "mean"),
                    n_markers=("gene", "nunique"))
                score["stage"] = stage
                score["source"] = source
                score["marker_scope"] = scope
                stage_rows.append(score)
    stage_scores = pd.concat(stage_rows, ignore_index=True)

    figure, axes = plt.subplots(2, 2, figsize=(13.4, 8.8), sharex=True)
    for axis, (stage, genes) in zip(axes.ravel()[:3], ERYTHROID_STAGES.items()):
        for gene in genes:
            if gene not in marker_colors:
                continue
            gene_curve = scaled_curves[scaled_curves["gene"] == gene]
            model = gene_curve[gene_curve["source"] == "model"].sort_values("age")
            truth = gene_curve[gene_curve["source"] == "truth"].sort_values("age")
            color = marker_colors[gene]
            caveat = MARKER_CAVEATS.get(gene, "")
            axis.plot(model["age"], model["scaled"], color=color,
                      linewidth=1.9,
                      linestyle=":" if caveat else "-",
                      label=f"{gene}*" if caveat else gene)
            axis.scatter(truth["age"], truth["scaled"], color=color, s=17,
                         edgecolor="white", linewidth=0.4, zorder=3)
        n_flagged = sum(
            1 for gene in genes if gene in marker_colors
            and gene in MARKER_CAVEATS)
        axis.set_title(
            f"{stage} markers"
            + (f"  (*{n_flagged} stage caveat)" if n_flagged else ""),
            color=STAGE_COLORS[stage], fontsize=11.5)
        axis.set_ylabel("expression scaled to model range")
        axis.legend(frameon=False, fontsize=7.6, ncol=2)
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)

    score_axis = axes.ravel()[3]
    peak_rows = []
    for stage in ERYTHROID_STAGES:
        color = STAGE_COLORS[stage]
        for source, style, width, marker in (
                ("model", "-", 2.6, None), ("truth", "--", 1.5, "o")):
            for scope in ("all", "core"):
                score = stage_scores[
                    (stage_scores["stage"] == stage)
                    & (stage_scores["source"] == source)
                    & (stage_scores["marker_scope"] == scope)
                ].sort_values("age")
                if score.empty:
                    continue
                half_rise = _half_rise_age(score, "program_score")
                peak_rows.append({
                    "stage": stage, "source": source, "marker_scope": scope,
                    "half_rise_age": half_rise,
                    "peak_age": _peak_age(score, "program_score"),
                    "n_stage_markers": int(score["n_markers"].max()),
                })
                if scope != "core":
                    continue
                score_axis.plot(
                    score["age"], score["program_score"], color=color,
                    linestyle=style, linewidth=width, marker=marker,
                    markersize=4.0, label=f"{stage} {source}")
                if source == "model" and np.isfinite(half_rise):
                    score_axis.axvline(half_rise, color=color, linestyle=":",
                                       linewidth=1.1, alpha=0.75)
    peaks = pd.DataFrame(peak_rows)
    model_peaks = peaks[
        (peaks["source"] == "model") & (peaks["marker_scope"] == "core")
    ].sort_values("half_rise_age")
    order = " -> ".join(
        f"{row.stage.split(' /')[0]} E{row.half_rise_age:.2f}"
        for row in model_peaks.itertuples()
        if np.isfinite(row.half_rise_age))
    score_axis.set_title(
        f"Model half-rise order, stage-verified markers only:\n{order}",
        fontsize=9.5)
    score_axis.set_ylabel("mean scaled marker score")
    score_axis.legend(frameon=False, fontsize=7.2, ncol=1)
    score_axis.grid(False)
    score_axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[2:]:
        axis.set_xlabel("embryonic age (day)")

    scope = gate_label or "all Liver-domain cells (no erythroid gating)"
    figure.suptitle(
        "Liver erythroid maturation programs: early, mid and late markers",
        fontsize=14, y=0.985)
    figure.text(
        0.5, 0.012,
        f"Scope: {scope}. Solid lines model, points/dashed truth. Dotted lines "
        "marked * have a stage-assignment caveat (not erythroid-specific, or "
        "peak outside this stage) and are excluded from the ordering. Stages "
        "are ordered by half-rise age, not peak age: these programs rise "
        "monotonically, so every peak lands on the last frame. Stage scores "
        "are marker programs, not cell-type abundance. " + RANK_ONE_NOTE,
        ha="center", fontsize=8.0, color="#42464b", wrap=True)
    figure.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.10,
                           hspace=0.30, wspace=0.22)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    paths["marker_summary"] = pd.DataFrame(marker_rows)
    paths["stage_scores"] = stage_scores.merge(
        peaks, on=["stage", "source", "marker_scope"], how="left",
        suffixes=("", "_stage"))
    paths["scaled_curves"] = scaled_curves
    paths["model_stage_order"] = [
        {"stage": row.stage,
         "half_rise_age": float(row.half_rise_age),
         "peak_age": float(row.peak_age)}
        for row in model_peaks.itertuples()]
    return paths


def plot_erythroid_gating(ungated, gated, diagnostics, out_dir, *,
                          prefix="D3_liver_erythroid_gating",
                          gate_threshold=HB_GATE_THRESHOLD):
    """Truth erythroid fraction, gating effect, and the rank-1 model diagnostic."""
    figure, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))

    fraction_axis = axes[0]
    fraction_rows = []
    for source, color, marker in (
            ("truth", TRUTH_COLOR, "o"), ("model", MODEL_COLOR, None)):
        subset = gated[
            (gated["source"] == source) & (gated["gene"] == GLOBIN_GENES[0])
        ].sort_values("age")
        if subset.empty:
            continue
        fraction_axis.plot(
            subset["age"], subset["gated_fraction"], color=color,
            linewidth=2.3, marker=marker, markersize=5.0,
            label=f"{source} erythroid fraction")
        for row in subset.itertuples():
            fraction_rows.append({
                "age": float(row.age), "source": source,
                "gated_fraction": float(row.gated_fraction),
                "median_gate_fraction": float(row.median_gate_fraction),
                "n_domain_cells": int(row.n_domain_cells),
                "n_gated_cells": int(row.n_cells),
            })
    fraction_axis.set_xlabel("embryonic age (day)")
    fraction_axis.set_ylabel(
        f"fraction of Liver cells with Hb share >= {gate_threshold:g}")
    fraction_axis.set_ylim(-0.03, 1.03)
    fraction_axis.set_title("Erythroid share of the Liver domain", fontsize=11.5)
    fraction_axis.legend(frameon=False, fontsize=8.5)
    fraction_axis.grid(False)
    fraction_axis.spines[["top", "right"]].set_visible(False)

    effect_axis = axes[1]
    effect_rows = []
    for stage, genes in ERYTHROID_STAGES.items():
        color = STAGE_COLORS[stage]
        for label, frame, style, width in (
                ("all cells", ungated, "--", 1.5),
                ("erythroid-gated", gated, "-", 2.5)):
            subset = frame[
                (frame["source"] == "truth") & frame["gene"].isin(genes)]
            if subset.empty:
                continue
            parts = [
                _model_scaled(frame, gene, reference_frame=ungated)
                for gene in genes if gene in set(frame["gene"])]
            combined = pd.concat(parts, ignore_index=True)
            combined = combined[combined["source"] == "truth"]
            score = combined.groupby("age", as_index=False).agg(
                program_score=("scaled", "mean"))
            effect_axis.plot(
                score["age"], score["program_score"], color=color,
                linestyle=style, linewidth=width, marker="o", markersize=3.6,
                label=f"{stage.split(' /')[0]} {label}")
            for row in score.itertuples():
                effect_rows.append({
                    "age": float(row.age), "stage": stage, "scope": label,
                    "program_score": float(row.program_score),
                })
    effect_axis.set_xlabel("embryonic age (day)")
    effect_axis.set_ylabel("truth program score, model-range scaled")
    effect_axis.set_title(
        "Does erythroid gating change the truth program?", fontsize=11.5)
    effect_axis.legend(frameon=False, fontsize=7.0, ncol=1)
    effect_axis.grid(False)
    effect_axis.spines[["top", "right"]].set_visible(False)

    diagnostic_axis = axes[2]
    for source, color, marker in (
            ("model", MODEL_COLOR, "o"), ("truth", TRUTH_COLOR, "s")):
        subset = diagnostics[
            diagnostics["source"] == source].sort_values("age")
        if subset.empty:
            continue
        diagnostic_axis.plot(
            subset["age"], subset["median_relative_sd_after_cp10k"],
            color=color, linewidth=2.2, marker=marker, markersize=4.6,
            label=source)
    diagnostic_axis.set_yscale("log")
    diagnostic_axis.set_xlabel("embryonic age (day)")
    diagnostic_axis.set_ylabel(
        "median within-domain relative SD after CP10K")
    diagnostic_axis.set_title(
        "Why the model cannot be gated:\nrank-1 output per domain",
        fontsize=11.5)
    diagnostic_axis.legend(frameon=False, fontsize=8.5)
    diagnostic_axis.grid(False)
    diagnostic_axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        "Erythroid gating is possible on observed truth only",
        fontsize=14, y=0.99)
    figure.text(
        0.5, 0.015,
        "Gate: summed haemoglobin counts as a share of panel counts per cell. "
        "Model curves in the left panel are all-or-none because model cells "
        "within a domain are identical up to a library-size scalar.",
        ha="center", fontsize=8.4, color="#42464b")
    figure.subplots_adjust(top=0.80, bottom=0.175, left=0.06, right=0.985,
                           wspace=0.30)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    paths["fractions"] = pd.DataFrame(fraction_rows)
    paths["gating_effect"] = pd.DataFrame(effect_rows)
    return paths


def build_liver_erythroid_figures(dense_dir, out_dir, *,
                                  gate_threshold=HB_GATE_THRESHOLD):
    out_dir = Path(out_dir)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    maturation_genes = list(dict.fromkeys(
        gene for genes in ERYTHROID_STAGES.values() for gene in genes))
    requested = list(dict.fromkeys(
        GLOBIN_GENES + SWITCH_REGULATORS + maturation_genes))
    manifest, rows = dense_manifest(dense_dir)
    available = set(map(str, manifest.get("genes", [])))
    genes = [gene for gene in requested if gene in available]
    skipped = [gene for gene in requested if gene not in available]

    print(f"loading Liver curves for {len(genes)} genes "
          f"across {len(rows)} frames", flush=True)
    ungated = load_liver_curves(dense_dir, genes)
    print("loading erythroid-gated Liver curves", flush=True)
    gated = load_liver_curves(
        dense_dir, genes, sources=("model", "truth"),
        gate_threshold=gate_threshold)
    print("computing rank-1 diagnostics", flush=True)
    diagnostics = rank_one_diagnostics(dense_dir)

    globins = plot_globin_six_genes(ungated, out_dir)
    switch = plot_globin_switch(ungated, out_dir)
    maturation = plot_erythroid_maturation(ungated, out_dir)
    gated_maturation = plot_erythroid_maturation(
        gated, out_dir, prefix="D2b_liver_erythroid_maturation_gated",
        reference_curves=ungated, model_curves=ungated,
        gate_label=(
            f"observed-truth cells with haemoglobin share >= {gate_threshold:g}"
            "; model curves are ungated by construction"))
    gating = plot_erythroid_gating(
        ungated, gated, diagnostics, out_dir, gate_threshold=gate_threshold)

    written = {}
    for name, frame in (
            ("liver_globin_erythroid_curves", ungated),
            ("liver_globin_erythroid_curves_gated", gated),
            ("liver_globin_six_gene_summary", globins.pop("summary")),
            ("liver_globin_class_programs", switch.pop("programs")),
            ("liver_globin_switch_ratio", switch.pop("ratios")),
            ("liver_globin_switch_regulators", switch.pop("regulators")),
            ("liver_erythroid_marker_summary",
             maturation.pop("marker_summary")),
            ("liver_erythroid_stage_scores", maturation.pop("stage_scores")),
            ("liver_erythroid_stage_curves", maturation.pop("scaled_curves")),
            ("liver_erythroid_marker_summary_gated",
             gated_maturation.pop("marker_summary")),
            ("liver_erythroid_stage_scores_gated",
             gated_maturation.pop("stage_scores")),
            ("liver_erythroid_truth_fraction", gating.pop("fractions")),
            ("liver_erythroid_gating_effect", gating.pop("gating_effect")),
            ("liver_rank_one_diagnostics", diagnostics)):
        path = table_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        written[name] = str(path)
    gated_maturation.pop("scaled_curves", None)

    model_rank_one = diagnostics[diagnostics["source"] == "model"]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dense_dir": str(dense_dir),
        "n_dense_frames": len(rows),
        "domain": "Liver",
        "genes_used": genes,
        "genes_skipped_not_in_panel": skipped,
        "embryonic_globins": EMBRYONIC_GLOBINS,
        "adult_globins": ADULT_GLOBINS,
        "erythroid_stages": ERYTHROID_STAGES,
        "gate_genes": [gene for gene in HB_GATE_GENES if gene in available],
        "gate_threshold": float(gate_threshold),
        "figures": {
            "globin_six_genes": globins,
            "globin_switch": switch,
            "erythroid_maturation": maturation,
            "erythroid_maturation_gated": gated_maturation,
            "erythroid_gating": gating,
        },
        "tables": written,
        "switch_ages": switch.get("switch_ages", {}),
        "model_max_relative_sd_after_cp10k": (
            float(model_rank_one["max_relative_sd_after_cp10k"].max())
            if not model_rank_one.empty else None),
        "model_min_sv1_variance_explained": (
            float(model_rank_one["sv1_variance_explained"].min())
            if not model_rank_one.empty else None),
        "limitations": [
            RANK_ONE_NOTE,
            "MOSTA annotation is tissue-level; no erythroid cell-type label "
            "exists, so gating relies on a haemoglobin-share threshold",
            "single embryo per observed age; truth available at 8 ages only",
            "marker programs do not measure cell-type abundance",
            "shell geometry acceptance still fails for this run",
        ],
    }
    summary_path = out_dir / "liver_erythroid_summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    summary["summary_path"] = str(summary_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--gate-threshold", type=float, default=HB_GATE_THRESHOLD,
        help="minimum haemoglobin share of panel counts for an erythroid cell")
    args = parser.parse_args()
    summary = build_liver_erythroid_figures(
        args.dense_dir, args.out_dir, gate_threshold=args.gate_threshold)
    print(json.dumps({
        "summary": summary["summary_path"],
        "switch_ages": summary["switch_ages"],
        "model_min_sv1_variance_explained": summary[
            "model_min_sv1_variance_explained"],
        "genes_skipped": summary["genes_skipped_not_in_panel"],
    }, indent=2))


if __name__ == "__main__":
    main()
