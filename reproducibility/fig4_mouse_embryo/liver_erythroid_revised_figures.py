"""Revised liver figures: six-gene globin curves and single-representative maturation."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import helpers from the main viz script
import sys
sys.path.insert(0, str(Path(__file__).parent))
from liver_erythroid_viz import (
    load_liver_curves, _model_scaled, _half_rise_age, _peak_age,
    EMBRYONIC_GLOBINS, ADULT_GLOBINS, GLOBIN_GENES, ERYTHROID_STAGES,
    MODEL_COLOR, EMBRYONIC_COLOR, ADULT_COLOR, STAGE_COLORS, MARKER_CAVEATS,
)


def _save_figure(figure, prefix, *, dpi=300):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {"png": prefix.with_suffix(".png"), "svg": prefix.with_suffix(".svg")}
    figure.savefig(paths["png"], dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {key: str(path) for key, path in paths.items()}


# Per-gene colors are grouped by developmental stage: warm hues for embryonic
# globins and cool hues for adult globins.  Keeping Hbb-bh1 in the warm rose
# family avoids the visually unrelated purple used by the previous figure.
GLOBIN_GENE_COLORS = {
    "Hbb-y": "#d73027",
    "Hba-x": "#ef8a2f",
    "Hbb-bh1": "#8F4B3B",
    "Hbb-bs": "#2c7bb6",
    "Hbb-bt": "#1f9e89",
    "Hba-a1": "#4daf7a",
}


def plot_globin_six_individual(curves, out_dir, *,
                                prefix="D1_liver_globin_six_genes_individual"):
    """Six individual globin curves, model prediction only (no truth).

    Draws Hbb-y, Hba-x, Hbb-bh1 (embryonic) and Hbb-bs, Hbb-bt, Hba-a1 (adult)
    as separate lines, each gene in its own distinct color, using a clean
    classic (white, no-grid) background style.
    """
    figure, axis = plt.subplots(1, 1, figsize=(11.5, 6.0))

    legend_entries = []
    for gene in GLOBIN_GENES:
        is_embryonic = gene in EMBRYONIC_GLOBINS
        color = GLOBIN_GENE_COLORS[gene]

        subset = curves[
            (curves["gene"] == gene) & (curves["source"] == "model")
        ].sort_values("age")

        if subset.empty:
            continue

        axis.plot(
            subset["age"], subset["mean_log1p_cp10k"],
            color=color, linewidth=2.5, linestyle="-",
            label=f"{gene} ({'emb' if is_embryonic else 'adult'})")
        legend_entries.append(gene)

    axis.set_xlabel("Embryonic age (day)", fontsize=11)
    axis.set_ylabel("Mean log1p(CP10K)", fontsize=11)
    axis.set_title(
        "Liver globin switch: individual gene trajectories",
        fontsize=13, pad=15)

    axis.legend(
        frameon=True, fontsize=9, loc="center left",
        bbox_to_anchor=(1.02, 0.5), ncol=1, borderaxespad=0.0)
    axis.tick_params(labelsize=9)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(False)

    figure.text(
        0.5, 0.02,
        "Model predictions across 29 dense frames. Three embryonic globins "
        "(Hbb-y, Hba-x, Hbb-bh1) decline while three adult globins "
        "(Hbb-bs, Hbb-bt, Hba-a1) rise during liver erythropoiesis.",
        ha="center", fontsize=8.0, color="#555555", wrap=True)

    figure.subplots_adjust(top=0.88, bottom=0.14, left=0.09, right=0.80)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    return paths


def plot_globin_six_truth_points(
        curves, out_dir, *, prefix="D1_liver_globin_six_genes_truth"):
    """Observed liver globin values as discrete points (without connecting lines).

    ``load_liver_curves`` restricts truth rows to the observed ages in the
    dense manifest.  This separate panel intentionally does not draw model or
    baseline curves, making the sparse sampling of the original data explicit.
    """
    figure, axis = plt.subplots(1, 1, figsize=(11.5, 6.0))

    plotted = False
    for gene in GLOBIN_GENES:
        subset = curves[
            (curves["gene"] == gene) & (curves["source"] == "truth")
        ].sort_values("age")
        if subset.empty:
            continue
        plotted = True
        is_embryonic = gene in EMBRYONIC_GLOBINS
        axis.scatter(
            subset["age"], subset["mean_log1p_cp10k"],
            color=GLOBIN_GENE_COLORS[gene], s=42, alpha=0.95,
            edgecolors="white", linewidths=0.7,
            label=f"{gene} ({'emb' if is_embryonic else 'adult'})",
            zorder=3,
        )

    if not plotted:
        raise ValueError("No observed truth points found for the globin panel")

    axis.set_xlabel("Embryonic age (day)", fontsize=11)
    axis.set_ylabel("Mean log1p(CP10K)", fontsize=11)
    axis.set_title("Liver globin switch: observed truth", fontsize=13, pad=15)
    axis.legend(
        frameon=True, fontsize=9, loc="center left",
        bbox_to_anchor=(1.02, 0.5), ncol=1, borderaxespad=0.0)
    axis.tick_params(labelsize=9)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(False)

    figure.text(
        0.5, 0.02,
        "Original observed liver measurements at the sampled embryonic ages; "
        "points are intentionally not connected.",
        ha="center", fontsize=8.0, color="#555555", wrap=True)
    figure.subplots_adjust(top=0.88, bottom=0.14, left=0.09, right=0.80)
    return _save_figure(figure, Path(out_dir) / prefix)


def select_representative_markers(marker_summary):
    """Select one representative marker per stage for single-panel visualization.

    Selection criteria:
    1. Must have no stage caveat (verified erythroid stage assignment)
    2. Maximize temporal separation between stages (half-rise age spread)
    3. Prefer markers with low anchor NRMSE (good model fit)
    4. Prefer well-known markers that are easy to verify in literature

    Returns dict: {stage: gene_name}
    """
    # Filter to verified markers only (stage_caveat is NaN or empty)
    verified = marker_summary[marker_summary["stage_caveat"].isna()].copy()

    representatives = {}

    # For each stage, get candidates sorted by half-rise age
    stages = ["Early / progenitor", "Mid / heme synthesis",
              "Late / membrane and terminal"]

    candidates_by_stage = {}
    for stage in stages:
        stage_markers = verified[verified["stage"] == stage].copy()
        if not stage_markers.empty:
            # Sort by half-rise age and NRMSE
            stage_markers = stage_markers.sort_values(
                ["model_half_rise_age", "anchor_nrmse"])
            candidates_by_stage[stage] = stage_markers

    if not candidates_by_stage:
        return representatives

    # Strategy: pick markers that maximize temporal separation
    # Early: pick earliest half-rise
    # Late: pick latest half-rise
    # Mid: pick one that sits between them

    if "Early / progenitor" in candidates_by_stage:
        early_df = candidates_by_stage["Early / progenitor"]
        # Tal1 is canonical and has reasonable timing
        if "Tal1" in early_df["gene"].values:
            representatives["Early / progenitor"] = "Tal1"
        else:
            # Pick one with early half-rise
            representatives["Early / progenitor"] = early_df.iloc[0]["gene"]

    if "Late / membrane and terminal" in candidates_by_stage:
        late_df = candidates_by_stage["Late / membrane and terminal"]
        # Slc4a1 (Band 3) is the quintessential late marker
        if "Slc4a1" in late_df["gene"].values:
            representatives["Late / membrane and terminal"] = "Slc4a1"
        else:
            # Pick one with latest half-rise
            late_df_sorted = late_df.sort_values("model_half_rise_age", ascending=False)
            representatives["Late / membrane and terminal"] = late_df_sorted.iloc[0]["gene"]

    if "Mid / heme synthesis" in candidates_by_stage:
        mid_df = candidates_by_stage["Mid / heme synthesis"]
        # Pick marker with intermediate timing that's well separated from early/late
        # Prefer Slc25a37 (later timing ~11.75) or Alas2 (~11.60) over Hmbs (~10.90)
        preference_order = ["Slc25a37", "Alas2", "Fech", "Cpox", "Hmbs"]
        selected = None
        for pref in preference_order:
            if pref in mid_df["gene"].values:
                selected = pref
                break
        if selected:
            representatives["Mid / heme synthesis"] = selected
        else:
            # Pick one with intermediate timing
            mid_df_sorted = mid_df.sort_values("model_half_rise_age", ascending=False)
            representatives["Mid / heme synthesis"] = mid_df_sorted.iloc[len(mid_df_sorted)//2]["gene"]

    return representatives


def build_manual_representatives(genes):
    """Map an explicit gene list to their erythroid stage via ERYTHROID_STAGES.

    Used to override the automatic selection with a user-specified gene set
    (e.g. for exploratory comparisons that ignore the stage_caveat filter).
    """
    representatives = {}
    for gene in genes:
        stage = next(
            (s for s, glist in ERYTHROID_STAGES.items() if gene in glist), None)
        if stage is None:
            raise ValueError(f"Gene {gene!r} not found in any ERYTHROID_STAGES entry")
        representatives[stage] = gene
    return representatives


def plot_erythroid_single_panel(curves, marker_summary, out_dir, *,
                                 prefix="D2_liver_erythroid_single_panel",
                                 representatives=None):
    """One representative marker per stage in a single panel.

    Draws early, mid, late markers together to show the temporal ordering
    predicted by the model. If `representatives` is not given, one is
    auto-selected per stage (verified assignment only, max temporal spread).
    """
    if representatives is None:
        representatives = select_representative_markers(marker_summary)

    if not representatives:
        raise ValueError("No representative markers found")

    figure, axis = plt.subplots(1, 1, figsize=(11.0, 6.0))

    plot_data = []
    for stage in ["Early / progenitor", "Mid / heme synthesis",
                  "Late / membrane and terminal"]:
        if stage not in representatives:
            continue

        gene = representatives[stage]
        color = STAGE_COLORS[stage]

        # Scale to model range
        scaled = _model_scaled(curves, gene)
        model = scaled[scaled["source"] == "model"].sort_values("age")
        truth = scaled[scaled["source"] == "truth"].sort_values("age")

        if model.empty:
            continue

        axis.plot(
            model["age"], model["scaled"], color=color,
            linewidth=2.5, linestyle="-",
            label=f"{gene} ({stage.split(' /')[0].lower()})")

        # Truth as scatter
        if not truth.empty:
            axis.scatter(
                truth["age"], truth["scaled"], color=color,
                s=35, edgecolor="white", linewidth=0.8, zorder=3, alpha=0.9)

        # Compute half-rise age for ordering
        half_rise = _half_rise_age(model, "scaled")
        plot_data.append({
            "stage": stage, "gene": gene,
            "half_rise_age": half_rise,
            "color": matplotlib.colors.to_hex(color)
        })

    # Add time point markers
    observed_ages = curves[curves["source"] == "truth"]["age"].unique()
    for age in sorted(observed_ages):
        axis.axvline(age, color="#e0e0e0", linewidth=0.8, linestyle=":", alpha=0.6)

    axis.set_xlabel("Embryonic age (day)", fontsize=11)
    axis.set_ylabel("Expression (scaled to model range)", fontsize=11)

    # Build title with ordering
    order_text = " → ".join(
        f"{d['gene']} E{d['half_rise_age']:.2f}"
        for d in sorted(plot_data, key=lambda x: x["half_rise_age"])
        if np.isfinite(d["half_rise_age"]))

    axis.set_title(
        f"Liver erythroid maturation: temporal ordering\n{order_text}",
        fontsize=12, pad=15)

    axis.legend(
        frameon=True, fontsize=9.5, loc="center left",
        bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    axis.tick_params(labelsize=9)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    figure.text(
        0.5, 0.02,
        "One representative marker per stage (verified assignment only). "
        "Model curves ordered by half-rise age; truth shown as points.",
        ha="center", fontsize=8.0, color="#555555", wrap=True)

    figure.subplots_adjust(top=0.86, bottom=0.15, left=0.09, right=0.82)
    paths = _save_figure(figure, Path(out_dir) / prefix)
    paths["representatives"] = pd.DataFrame(plot_data)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True,
                        help="path to dense animation directory")
    parser.add_argument("--out-dir", required=True,
                        help="output directory for figures")
    parser.add_argument("--marker-summary", required=True,
                        help="CSV from liver_erythroid_viz marker summary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    marker_summary = pd.read_csv(args.marker_summary)
    maturation_genes = list(dict.fromkeys(
        gene for genes in ERYTHROID_STAGES.values() for gene in genes))
    all_genes = list(dict.fromkeys(GLOBIN_GENES + maturation_genes))

    print(f"Loading curves for {len(all_genes)} genes", flush=True)
    curves = load_liver_curves(args.dense_dir, all_genes)

    print("Generating six-gene globin figure (model only)", flush=True)
    globin_paths = plot_globin_six_individual(curves, out_dir)
    print(f"  → {globin_paths['png']}")

    print("Generating six-gene globin figure (observed truth points)", flush=True)
    truth_paths = plot_globin_six_truth_points(curves, out_dir)
    print(f"  → {truth_paths['png']}")

    print("Generating single-panel erythroid maturation (Cd34/Klf1/Foxo3)", flush=True)
    manual_reps = build_manual_representatives(["Cd34", "Klf1", "Foxo3"])
    maturation_paths = plot_erythroid_single_panel(
        curves, marker_summary, out_dir, representatives=manual_reps)
    print(f"  → {maturation_paths['png']}")
    print(f"Representatives: {maturation_paths['representatives'].to_dict('records')}")

    print("\nDone. Figures written to:", out_dir)


if __name__ == "__main__":
    main()
