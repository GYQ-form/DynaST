#!/usr/bin/env python3
"""Re-analyse the four SPAC stories from the 20260816b single-run dense outputs.

The cell and domain dense files are kept separate throughout.  All timing calls
use the global maximum of the complete curve; the first time is selected for an
exact tie.  Story 4A is intentionally marked as observed-space rather than a
model prediction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from dynast.contrib.spac_seq import niche_label
from dynast.contrib.spac_seq import earliest_global_max, threshold_activation_summary
from dynast.utils import results_dir


BASE = results_dir("05-spac-seq", "20260816b-dynast-four-story-reanalysis", create=False)
PROGRAMS = [
    "IFN_signaling", "ROS_oxidative_stress", "antigen_presentation",
    "fibrosis_ECM", "necrosis_hypoxia", "tumor_core",
]
IMMUNE = ["IFN_signaling", "antigen_presentation", "ROS_oxidative_stress"]
# N6 keeps all three immune maxima inside the observed Day 4-10 interval and
# shows the requested IFN -> antigen -> ROS ordering without an endpoint peak.
STORY1_FOCUS_DOMAIN = 5
MODES = ("cell", "domain")
MODE_STYLE = {
    "cell": {"color": "#16A34A", "label": "Post-aggregate cell"},
    "domain": {"color": "#C2410C", "label": "Domain-level"},
}
PROGRAM_COLORS = {
    "IFN_signaling": "#3B6DFF", "ROS_oxidative_stress": "#FF6B6B",
    "antigen_presentation": "#E9A568", "fibrosis_ECM": "#22A06B",
    "necrosis_hypoxia": "#64748B", "tumor_core": "#8B5CF6",
}

# Keep the reference guide first in every matrix, followed by all perturbations
# present in the single-run guide-conditioned predictions.
GUIDE_ORDER = [
    "sgnon-targeting", "sgFbxo7", "sgGata3", "sgTmem64", "sgZc3h12a", "sgZhx2",
]
GUIDE_LABELS = {"sgnon-targeting": "NTC"}
GUIDE_LABELS.update({guide: guide for guide in GUIDE_ORDER if guide != "sgnon-targeting"})
NICHE_SHORT = [f"N{i + 1}" for i in range(12)]
TARGET_DELTA = 0.5
STORY4_ACTIVATION_QUANTILE = 0.8
STORY4_TOP10_ACTIVATION_QUANTILE = 0.9


def dense_path(mode: str) -> Path:
    return BASE / "dense" / ("cell_niche" if mode == "cell" else "domain_niche") / "dense_domain_program_scores.csv"


def load_dense(mode: str) -> pd.DataFrame:
    path = dense_path(mode)
    frame = pd.read_csv(path)
    required = {"time", "domain", "program", "score", "state_mode"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {path}")
    if set(frame.state_mode.astype(str)) != {mode}:
        raise ValueError(f"Expected state_mode={mode} in {path}")
    frame = frame[frame.domain.between(0, 11)].copy()
    frame["day"] = 4.0 + 6.0 * frame.time.astype(float)
    frame["domain_scheme"] = "niche"
    frame["source_dense"] = str(path)
    return frame.sort_values(["state_mode", "domain", "program", "day"])


def load_all_dense() -> pd.DataFrame:
    return pd.concat([load_dense(mode) for mode in MODES], ignore_index=True)


def global_max_events(curves: pd.DataFrame, *, day_start: float | None = None,
                      day_end: float | None = None) -> pd.DataFrame:
    rows = []
    work = curves.copy()
    if day_start is not None:
        work = work[work.day >= day_start]
    if day_end is not None:
        work = work[work.day <= day_end]
    for keys, group in work.groupby(["state_mode", "domain", "program"], sort=True):
        mode, domain, program = keys
        group = group.sort_values("day")
        peak_day, tied = earliest_global_max(group.day.to_numpy(float), group.score.to_numpy(float))
        rows.append({"state_mode": mode, "domain_scheme": "niche", "domain": int(domain),
                     "niche": niche_label(int(domain)), "program": program,
                     "peak_day": peak_day, "peak_kind": "global_max",
                     "n_tied_maxima": tied, "n_timepoints": len(group),
                     "score_max": float(np.nanmax(group.score.to_numpy(float)))
                     if np.isfinite(group.score).any() else np.nan})
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)


def niche_key_text() -> str:
    """Compact one-time key used below dense multi-panel guide figures."""
    labels = [niche_label(domain) for domain in range(12)]
    lines = [
        "Niche key: " + " | ".join(labels[:4]),
        "           " + " | ".join(labels[4:8]),
        "           " + " | ".join(labels[8:]),
    ]
    return "\n".join(lines)


def _guide_matrix(events: pd.DataFrame, program: str) -> pd.DataFrame:
    """Return guide x niche delta matrix in a stable, complete order."""
    sub = events[events.program == program]
    matrix = sub.pivot(index="guide", columns="domain", values="delta_peak_day_vs_ntc")
    matrix = matrix.reindex(index=GUIDE_ORDER, columns=range(12))
    matrix.index = [GUIDE_LABELS.get(str(guide), str(guide)) for guide in matrix.index]
    return matrix


def _annotate_target_cells(ax: plt.Axes, matrix: pd.DataFrame, *, positive: bool) -> None:
    """Mark cells passing the requested directional half-day gate."""
    values = matrix.to_numpy(float)
    for row, col in zip(*np.where(np.isfinite(values))):
        value = values[row, col]
        passes = value >= TARGET_DELTA if positive else value <= -TARGET_DELTA
        if passes:
            ax.add_patch(plt.Rectangle((col - .48, row - .48), .96, .96,
                                       fill=False, edgecolor="#111827", linewidth=1.4))
            ax.text(col, row, "*", ha="center", va="center", fontsize=10,
                    color="#111827", fontweight="bold", zorder=4)


def _heatmap_axis(ax: plt.Axes, matrix: pd.DataFrame, norm, *, title: str,
                  annotate: str | None = None) -> plt.cm.ScalarMappable:
    image = ax.imshow(matrix.to_numpy(float), cmap="RdBu_r", norm=norm,
                      aspect="auto", interpolation="none")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xticks(range(12)); ax.set_xticklabels(NICHE_SHORT, fontsize=8)
    ax.set_yticks(range(len(matrix.index))); ax.set_yticklabels(matrix.index, fontsize=8)
    ax.set_xlabel("Niche")
    style_axis(ax)
    for row in range(len(matrix.index) + 1):
        ax.axhline(row - .5, color="#FFFFFF", linewidth=.45, alpha=.8)
    for col in range(13):
        ax.axvline(col - .5, color="#FFFFFF", linewidth=.45, alpha=.8)
    if annotate:
        ax.text(.99, 1.02, annotate, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color="#4B5563")
    return image


def plot_story1(curves: pd.DataFrame, events: pd.DataFrame, out: Path,
                mode: str) -> None:
    # Story 1A: use one illustrative niche; Story 1B still covers all niches.
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    focus_label = niche_label(STORY1_FOCUS_DOMAIN)
    sub_mode = curves[(curves.state_mode == mode) &
                      (curves.domain == STORY1_FOCUS_DOMAIN) &
                      curves.program.isin(IMMUNE)]
    peak_days = {}
    for order, program in enumerate(IMMUNE, start=1):
        sub = sub_mode[sub_mode.program == program].sort_values("day")
        y = sub.score.to_numpy(float)
        span = float(np.nanmax(y) - np.nanmin(y))
        relative = ((y - np.nanmin(y)) / span if span > 1e-12
                    else np.full(len(y), 0.5))
        peak = events[(events.state_mode == mode) &
                      (events.domain == STORY1_FOCUS_DOMAIN) &
                      (events.program == program)].iloc[0].peak_day
        peak_days[program] = float(peak)
        idx = int(np.abs(sub.day.to_numpy(float) - peak).argmin())
        ax.plot(sub.day, relative, lw=2.4, color=PROGRAM_COLORS[program],
                label=f"{program.replace('_', ' ')} (Day {peak:.1f})")
        ax.scatter(peak, relative[idx], s=58, color=PROGRAM_COLORS[program],
                   edgecolor="white", linewidth=.8, zorder=3)
        label_y = .955
        if order > 1 and abs(peak - peak_days[IMMUNE[order - 2]]) < .2:
            label_y = .90
        ax.text(peak, label_y, str(order), ha="center", va="top", fontsize=9,
                fontweight="bold", color=PROGRAM_COLORS[program], zorder=4,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                      "edgecolor": "none", "alpha": .85})
        ax.axvline(peak, color=PROGRAM_COLORS[program], lw=0.8, ls=":", alpha=.35)
    if not all(peak_days[left] < peak_days[right]
               for left, right in zip(IMMUNE, IMMUNE[1:])):
        raise ValueError(f"Story 1A focus niche does not show IFN -> antigen -> ROS: {peak_days}")
    short_names = {"IFN_signaling": "IFN", "antigen_presentation": "antigen",
                   "ROS_oxidative_stress": "ROS"}
    order_text = " -> ".join(short_names[program] for program in IMMUNE)
    days_text = " -> ".join(f"{peak_days[program]:.1f}" for program in IMMUNE)
    ax.set_title(f"{focus_label} program trajectories")
    ax.set_xlim(4, 10); ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("Time (Day)"); ax.set_ylabel("Within-program relative activity")
    style_axis(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
              title="Program (global peak)")
    fig.suptitle(f"Story 1A | Immune activation in {focus_label}\n"
                 f"Peak order: {order_text} | global peaks {days_text} d",
                 fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=.11, right=.72, top=.82, bottom=.12)
    save_figure(fig, out, "story1_immune_cascade_20260816b")

    # Story 1B: all niches from the same dense state mode.
    fig, ax = plt.subplots(figsize=(13, 9))
    ymap = {domain: i for i, domain in enumerate(range(12))}
    for domain, group in events[(events.state_mode == mode) &
                                events.program.isin(IMMUNE)].groupby("domain"):
        group = group.set_index("program").reindex(IMMUNE).dropna(subset=["peak_day"])
        if len(group) > 1:
            ax.plot(group.peak_day, [ymap[domain]] * len(group),
                    color=MODE_STYLE[mode]["color"], alpha=.22, lw=1.1)
        for program, row in group.iterrows():
            ax.scatter(row.peak_day, ymap[domain], s=72, marker="o",
                       color=PROGRAM_COLORS[program], edgecolor="white",
                       linewidth=.7, zorder=3)
    ax.set_yticks(range(12)); ax.set_yticklabels([niche_label(d) for d in range(12)], fontsize=8)
    ax.set_xlabel("Earliest global maximum (Day)"); ax.set_ylabel("Niche")
    ax.set_title("Story 1B | Immune program timing by niche")
    ax.set_xlim(4, 10); style_axis(ax)
    handles = [Line2D([], [], marker="o", linestyle="None", color=PROGRAM_COLORS[p],
                       label=p.replace("_", " ")) for p in IMMUNE]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
              title="Program", numpoints=1)
    fig.subplots_adjust(left=.36, right=.77, top=.90, bottom=.10)
    save_figure(fig, out, "story1_immune_activation_20260816b")


def normalized_track(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    group = group.sort_values("day")
    day = group.day.to_numpy(float)
    value = group.score.to_numpy(float)
    span = float(np.nanmax(value) - np.nanmin(value))
    rel = ((value - np.nanmin(value)) / span if span > 1e-12
           else np.full(len(value), .5))
    return day, rel


def plot_story2(curves: pd.DataFrame, events: pd.DataFrame, out: Path,
                mode: str) -> None:
    work = curves[(curves.state_mode == mode) & curves.day.between(4, 7) &
                  (curves.program == "fibrosis_ECM")]
    peaks = events[(events.state_mode == mode) & (events.program == "fibrosis_ECM")]
    fig, axes = plt.subplots(4, 3, figsize=(14, 11), sharex=True, squeeze=False)
    for ax, domain in zip(axes.ravel(), range(12)):
        group = work[work.domain == domain]
        if not group.empty:
            day, rel = normalized_track(group)
            ax.plot(day, rel, color="#16803C", lw=1.7)
            row = peaks[peaks.domain == domain].iloc[0]
            idx = int(np.abs(day - row.peak_day).argmin())
            ax.scatter(row.peak_day, rel[idx], marker="o", color="#16803C",
                       edgecolor="white", s=48, zorder=3)
        ax.set_title(niche_label(domain), fontsize=8.5, loc="left")
        ax.set_xlim(4, 7); ax.set_ylim(-.04, 1.04); ax.set_xticks([4, 5, 6, 7])
        style_axis(ax)
    for ax in axes[-1, :]: ax.set_xlabel("Time (Day)")
    for ax in axes[:, 0]: ax.set_ylabel("Relative activity")
    fig.suptitle("Story 2A | Fibrosis / ECM activity, Day 4-7", fontsize=15, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="None", color="#374151",
                               label="Global maximum")],
               loc="upper left", bbox_to_anchor=(.76, .95), frameon=False,
               title="Timing", numpoints=1)
    fig.subplots_adjust(left=.09, right=.75, top=.91, bottom=.08, hspace=.46, wspace=.27)
    save_figure(fig, out, "story2_fibrosis_spatiotemporal_20260816b")

    fig, axes = plt.subplots(4, 3, figsize=(14, 11), sharex=True, squeeze=False)
    for ax, domain in zip(axes.ravel(), range(12)):
        group = work[work.domain == domain]
        if not group.empty:
            day, rel = normalized_track(group)
            velocity = np.gradient(rel, day)
            ax.plot(day, velocity, color="#16803C", lw=1.6)
        ax.axhline(0, color="#6B7280", lw=.7)
        ax.set_title(niche_label(domain), fontsize=8.5, loc="left")
        ax.set_xlim(4, 7); ax.set_xticks([4, 5, 6, 7]); style_axis(ax)
    for ax in axes[-1, :]: ax.set_xlabel("Time (Day)")
    for ax in axes[:, 0]: ax.set_ylabel("d relative activity / day")
    fig.suptitle("Story 2B | Fibrosis / ECM velocity, Day 4-7", fontsize=15, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color="#16803C", lw=2,
                               label="Fibrosis / ECM")],
               loc="upper left", bbox_to_anchor=(.76, .95), frameon=False, title="Program")
    fig.subplots_adjust(left=.09, right=.75, top=.91, bottom=.08, hspace=.46, wspace=.27)
    save_figure(fig, out, "story2_fibrosis_velocity_20260816b")

    fig, ax = plt.subplots(figsize=(12, 8))
    for row in peaks.itertuples():
        group = work[work.domain == row.domain]
        _, rel = normalized_track(group)
        curvature = float(np.linalg.norm(np.diff(rel, n=2))) if len(rel) >= 3 else 0.0
        curvature_scale = max(
            float(np.nanmax([
                np.linalg.norm(np.diff(normalized_track(g)[1], n=2))
                for _, g in work.groupby("domain") if len(g) >= 3
            ] or [0.0])), 1e-12)
        ax.scatter(row.peak_day, 11 - row.domain, marker="o",
                   s=100 + 900 * curvature / curvature_scale,
                   color="#16803C", edgecolor="white", linewidth=.8,
                   alpha=.85)
    ax.set_yticks([11 - d for d in range(12)]); ax.set_yticklabels([niche_label(d) for d in range(12)], fontsize=8)
    ax.set_xlim(4, 7); ax.set_xticks([4, 5, 6, 7]); ax.set_xlabel("Earliest global maximum (Day 4-7)")
    ax.set_ylabel("Niche"); ax.set_title("Story 2C | Fibrosis timing by niche")
    style_axis(ax)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="None", color="#16803C", label="Global maximum")],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="Timing", numpoints=1)
    fig.subplots_adjust(left=.34, right=.78, top=.90, bottom=.10)
    save_figure(fig, out, "story2_fibrosis_peak_bubble_20260816b")


def load_guide_scores() -> pd.DataFrame:
    frames = []
    for mode in MODES:
        path = BASE / "guide" / mode / "guide_scores.csv"
        frame = pd.read_csv(path)
        frame["state_mode"] = mode
        frame["domain_scheme"] = "niche"
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def guide_global_max_events(guide: pd.DataFrame, mode: str, out: Path) -> pd.DataFrame:
    """Compute one global-maximum event for every guide x niche x program curve."""
    rows = []
    work = guide[guide.state_mode == mode].copy()
    for keys, group in work.groupby(["guide", "domain", "program"], sort=True):
        guide_name, domain, program = keys
        group = group.sort_values("day")
        peak, tied = earliest_global_max(group.day.to_numpy(float), group.score.to_numpy(float))
        rows.append({"state_mode": mode, "domain_scheme": "niche", "guide": guide_name,
                     "domain": int(domain), "niche": niche_label(int(domain)),
                     "program": program, "peak_day": peak, "peak_kind": "global_max",
                     "n_tied_maxima": tied, "n_timepoints": len(group),
                     "score_max": float(np.nanmax(group.score.to_numpy(float)))})
    events = pd.DataFrame(rows)
    ntc = events[events.guide == "sgnon-targeting"][["domain", "program", "peak_day"]]
    ntc = ntc.rename(columns={"peak_day": "ntc_peak_day"})
    events = events.merge(ntc, on=["domain", "program"], how="left")
    events["delta_peak_day_vs_ntc"] = events.peak_day - events.ntc_peak_day
    events["delta_peak_day_vs_ntc"] = events.delta_peak_day_vs_ntc.round(6)
    events.to_csv(out / "story3_guide_global_max_events.csv", index=False)
    return events


def save_guide_target_tables(events: pd.DataFrame, out: Path) -> None:
    """Write the complete target-program table and compact candidate summary."""
    target = events[events.program.isin(["fibrosis_ECM", "tumor_core"])].copy()
    target["candidate_type"] = "none"
    fibrosis = target.program.eq("fibrosis_ECM")
    tumor = target.program.eq("tumor_core")
    perturbation = target.guide.ne("sgnon-targeting")
    target.loc[fibrosis & perturbation & target.delta_peak_day_vs_ntc.le(-TARGET_DELTA),
               "candidate_type"] = "fibrosis_acceleration"
    target.loc[tumor & perturbation & target.delta_peak_day_vs_ntc.ge(TARGET_DELTA),
               "candidate_type"] = "tumor_core_delay"
    target["passes_target_gate"] = target.candidate_type.ne("none")
    target.to_csv(out / "story3_fibrosis_tumor_effects.csv", index=False)

    candidates = target[target.passes_target_gate].copy()
    candidate_types = ["fibrosis_acceleration", "tumor_core_delay"]
    perturbation_guides = [guide for guide in GUIDE_ORDER if guide != "sgnon-targeting"]
    full_index = pd.MultiIndex.from_product(
        [[events.state_mode.iloc[0]], candidate_types, perturbation_guides],
        names=["state_mode", "candidate_type", "guide"],
    ).to_frame(index=False)
    if candidates.empty:
        summary = full_index
        summary["n_niches"] = 0
        summary["min_delta_day"] = np.nan
        summary["max_delta_day"] = np.nan
        summary["mean_delta_day"] = np.nan
    else:
        observed = (candidates.groupby(["state_mode", "candidate_type", "guide"], as_index=False)
                    .agg(n_niches=("domain", "nunique"),
                         min_delta_day=("delta_peak_day_vs_ntc", "min"),
                         max_delta_day=("delta_peak_day_vs_ntc", "max"),
                         mean_delta_day=("delta_peak_day_vs_ntc", "mean")))
        summary = full_index.merge(observed, how="left",
                                   on=["state_mode", "candidate_type", "guide"])
        summary["n_niches"] = summary.n_niches.fillna(0).astype(int)
        summary[["min_delta_day", "max_delta_day", "mean_delta_day"]] = \
            summary[["min_delta_day", "max_delta_day", "mean_delta_day"]].round(3)
    summary.to_csv(out / "story3_fibrosis_tumor_candidate_summary.csv", index=False)


def plot_story3_targeted(events: pd.DataFrame, out: Path, mode: str) -> None:
    """Main figure for fibrosis acceleration and tumor-core delay screening."""
    selected = events[events.guide.isin(GUIDE_ORDER)].copy()
    target_programs = [("fibrosis_ECM", "Fibrosis / ECM: acceleration"),
                       ("tumor_core", "Tumor core: delay")]
    all_values = selected[selected.program.isin([item[0] for item in target_programs])].delta_peak_day_vs_ntc
    vmax = max(float(np.nanmax(np.abs(all_values))), TARGET_DELTA, 1.0)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.4), squeeze=False)
    axes = axes.ravel()
    images = []
    for ax, (program, title) in zip(axes, target_programs):
        matrix = _guide_matrix(selected, program)
        values = matrix.to_numpy(float)
        if program == "fibrosis_ECM":
            qualifying = int(((values <= -TARGET_DELTA) & np.isfinite(values)).sum())
            annotation = f"gate: {qualifying} pairs (Delta <= -{TARGET_DELTA:.1f} d)"
        else:
            qualifying = int(((values >= TARGET_DELTA) & np.isfinite(values)).sum())
            annotation = f"gate: {qualifying} pairs (Delta >= +{TARGET_DELTA:.1f} d)"
        image = _heatmap_axis(ax, matrix, norm, title=title, annotate=annotation)
        images.append(image)
        _annotate_target_cells(ax, matrix, positive=(program == "tumor_core"))
    cbar_ax = fig.add_axes([.875, .39, .016, .42])
    cbar = fig.colorbar(images[0], cax=cbar_ax)
    cbar.set_label("Delta global-maximum day vs NTC")
    fig.suptitle("Guide-conditioned timing screen | target effects", fontsize=15,
                 fontweight="bold", y=.98)
    fig.text(.5, .015, niche_key_text(), ha="center", va="bottom", fontsize=7.2,
             color="#374151", linespacing=1.35)
    fig.text(.5, .20, "Global maximum over the complete Day 4–10 curve; asterisk marks the requested directional gate."
             " Endpoint shifts should be interpreted as timing hypotheses, not causal proof.",
             ha="center", va="bottom", fontsize=8, color="#4B5563")
    fig.subplots_adjust(left=.08, right=.85, top=.86, bottom=.30, wspace=.24)
    save_figure(fig, out, "story3_fibrosis_tumor_candidates_20260816b")


def plot_story3_appendix_extended(events: pd.DataFrame, out: Path, mode: str) -> None:
    """Extended Story 3B: all guides, niches and six programs in one heatmap."""
    work = events[events.guide.isin(GUIDE_ORDER) & events.program.isin(PROGRAMS)].copy()
    max_delta = float(np.nanmax(np.abs(work.delta_peak_day_vs_ntc)))
    vmax = max(max_delta, TARGET_DELTA, 1.0)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    fig, axes = plt.subplots(2, 3, figsize=(16.6, 9.2), squeeze=False)
    images = []
    for ax, program in zip(axes.ravel(), PROGRAMS):
        matrix = _guide_matrix(work, program)
        image = _heatmap_axis(ax, matrix, norm, title=program.replace("_", " "))
        images.append(image)
        values = matrix.to_numpy(float)
        for row, col in zip(*np.where(np.isfinite(values) & (np.abs(values) > TARGET_DELTA))):
            ax.text(col, row, "*", ha="center", va="center", fontsize=9,
                    color="#111827", fontweight="bold", zorder=4)
        if ax is not axes[-1, 0] and ax is not axes[-1, 1] and ax is not axes[-1, 2]:
            ax.set_xlabel("")
    for ax in axes[:, 1:].ravel():
        ax.set_yticklabels([])
        ax.set_ylabel("")
    cbar_ax = fig.add_axes([.905, .38, .014, .43])
    cbar = fig.colorbar(images[0], cax=cbar_ax)
    cbar.set_label("Delta global-maximum day vs NTC")
    fig.suptitle("Story 3B | Appendix: all guide-conditioned global-maximum shifts",
                 fontsize=15, fontweight="bold", y=.98)
    fig.text(.925, .075, "* |Delta| > 0.5 day", ha="right", va="bottom", fontsize=8,
             color="#374151")
    fig.text(.06, .015, niche_key_text(), ha="left", va="bottom", fontsize=7.2,
             color="#374151", linespacing=1.35)
    fig.subplots_adjust(left=.07, right=.88, top=.87, bottom=.28, wspace=.18, hspace=.36)
    save_figure(fig, out, "story3_guide_effects_appendix_20260816b")


def plot_story3(guide: pd.DataFrame, out: Path, mode: str) -> pd.DataFrame:
    events = guide_global_max_events(guide, mode, out)
    effects = events[(events.guide != "sgnon-targeting") &
                     events.delta_peak_day_vs_ntc.abs().gt(TARGET_DELTA)].copy()
    effects["abs_delta"] = effects.delta_peak_day_vs_ntc.abs()
    top = effects.nlargest(24, "abs_delta").sort_values("delta_peak_day_vs_ntc")
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(top))
    colors = ["#C2410C" if value > 0 else "#2563EB" for value in top.delta_peak_day_vs_ntc]
    ax.barh(y, top.delta_peak_day_vs_ntc, color=colors, alpha=.82)
    labels = [f"{niche_label(r.domain)} | {r.program.replace('_', ' ')} | {r.guide}"
              for r in top.itertuples()]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7); ax.axvline(0, color="#333", lw=.8)
    ax.set_xlabel("Global-maximum time shift vs NTC (days)")
    ax.set_title("Story 3A | Guide-conditioned global-maximum shifts")
    style_axis(ax)
    ax.legend(handles=[Patch(facecolor="#C2410C", label="Delayed"),
                       Patch(facecolor="#2563EB", label="Accelerated")],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="Timing shift")
    fig.subplots_adjust(left=.40, right=.78, top=.90, bottom=.10)
    save_figure(fig, out, "story3_guide_effects_20260816b")

    guides = list(effects.guide.drop_duplicates())
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), squeeze=False)
    for ax, guide_name in zip(axes.ravel(), guides):
        sub = effects[effects.guide == guide_name].sort_values("delta_peak_day_vs_ntc")
        y = np.arange(len(sub)); colors = ["#C2410C" if value > 0 else "#2563EB" for value in sub.delta_peak_day_vs_ntc]
        ax.barh(y, sub.delta_peak_day_vs_ntc, color=colors, alpha=.8)
        ax.set_yticks(y); ax.set_yticklabels([f"N{int(r.domain) + 1} | {r.program.replace('_', ' ')}" for r in sub.itertuples()], fontsize=6)
        ax.axvline(0, color="#333", lw=.8); ax.set_title(guide_name, fontweight="bold"); style_axis(ax)
    for ax in axes.ravel()[len(guides):]: ax.axis("off")
    fig.legend(handles=[Patch(facecolor="#C2410C", label="Delayed"),
                        Patch(facecolor="#2563EB", label="Accelerated")],
               loc="upper center", bbox_to_anchor=(.5, .995), ncol=2, frameon=False)
    fig.suptitle("Story 3B | Selected guide shifts with |Delta global maximum| > 0.5 day", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=.22, right=.98, top=.91, bottom=.07, wspace=.40, hspace=.38)
    save_figure(fig, out, "story3_guide_effects_appendix_selected_20260816b")
    save_guide_target_tables(events, out)
    plot_story3_targeted(events, out, mode)
    plot_story3_appendix_extended(events, out, mode)
    return events


def _plot_story4b_activation_window(
    curves: pd.DataFrame,
    out: Path,
    mode: str,
    *,
    activation_quantile: float,
    top_percent: int,
    figure_stem: str,
    table_suffix: str,
) -> None:
    """Plot one cell-level cross-niche activation-window threshold variant."""
    detail_rows = []
    summary_rows = []
    filtered = curves[(curves.state_mode == mode) &
                      curves.program.isin(PROGRAMS)].copy()
    for program in PROGRAMS:
        program_curves = filtered[filtered.program == program]
        niche_windows = []
        for domain, group in program_curves.groupby("domain", sort=True):
            group = group.sort_values("day")
            day = group.day.to_numpy(float)
            score = group.score.to_numpy(float)
            finite_scores = score[np.isfinite(score)]
            if not len(finite_scores):
                continue
            # Each niche decides activation relative to its own program curve.
            threshold = float(np.quantile(finite_scores, activation_quantile))
            activation = threshold_activation_summary(day, score, threshold)
            first_active = activation["first_active_day"]
            last_active = activation["last_active_day"]
            detail_rows.append({
                "state_mode": mode,
                "domain_scheme": "niche",
                "domain": int(domain),
                "niche": niche_label(int(domain)),
                "program": program,
                "activation_quantile": activation_quantile,
                "activation_threshold_score": threshold,
                "first_active_day": first_active,
                "last_active_day": last_active,
                "active_duration_day": activation["active_duration_day"],
                "n_active_timepoints": int(np.sum(np.isfinite(score) &
                                                   (score >= threshold))),
                "n_timepoints": int(np.sum(np.isfinite(day) & np.isfinite(score))),
                "day_start": float(np.nanmin(day)),
                "day_end": float(np.nanmax(day)),
            })
            if np.isfinite(first_active) and np.isfinite(last_active):
                niche_windows.append((float(first_active), float(last_active)))
        if not niche_windows:
            continue
        starts, ends = np.asarray(niche_windows).T
        summary_rows.append({
            "state_mode": mode,
            "domain_scheme": "niche",
            "program": program,
            "activation_quantile": activation_quantile,
            "activation_start_day": float(np.min(starts)),
            "activation_end_day": float(np.max(ends)),
            "activation_window_day": float(np.max(ends) - np.min(starts)),
            "n_niches": int(len(niche_windows)),
        })

    details = pd.DataFrame(detail_rows).sort_values(["program", "domain"])
    summary = pd.DataFrame(summary_rows)
    details.to_csv(out / f"story4_activation_windows{table_suffix}_by_niche.csv", index=False)
    summary.to_csv(out / f"story4_activation_windows{table_suffix}_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 9))
    labels = [row.program.replace("_", " ") for row in summary.itertuples()]
    y = np.arange(len(summary))
    for i, row in summary.reset_index(drop=True).iterrows():
        color = PROGRAM_COLORS[row.program]
        ax.plot([row.activation_start_day, row.activation_end_day], [i, i],
                lw=7, color=color, alpha=.9, solid_capstyle="round")
        ax.scatter([row.activation_start_day, row.activation_end_day], [i, i],
                   s=46, color=color, edgecolor="white", linewidth=.8, zorder=3)
        ax.text(row.activation_end_day + .08, i,
                f"{row.activation_start_day:.1f}–{row.activation_end_day:.1f} d",
                va="center", fontsize=8, color="#374151")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Activation window across niches (Day)")
    ax.set_title("Story 4B | Cross-niche activation window\n"
                 f"Each niche is active at the top {top_percent}% of its own program curve")
    style_axis(ax); ax.set_xlim(4, 10.8)
    ax.legend(handles=[Patch(facecolor=PROGRAM_COLORS[p], label=p.replace("_", " "))
                       for p in PROGRAMS],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="Program")
    fig.subplots_adjust(left=.34, right=.77, top=.86, bottom=.10)
    save_figure(fig, out, figure_stem)


def plot_story4b(curves: pd.DataFrame, _events: pd.DataFrame, out: Path,
                 mode: str) -> None:
    """Write the cell-level top-20% and top-10% activation-window variants."""
    if mode != "cell":
        return
    _plot_story4b_activation_window(
        curves, out, mode,
        activation_quantile=STORY4_ACTIVATION_QUANTILE,
        top_percent=20,
        figure_stem="story4_spatial_heterogeneity_20260816b",
        table_suffix="",
    )
    _plot_story4b_activation_window(
        curves, out, mode,
        activation_quantile=STORY4_TOP10_ACTIVATION_QUANTILE,
        top_percent=10,
        figure_stem="story4_spatial_heterogeneity_top10_20260816b",
        table_suffix="_top10",
    )


def write_manifest(out: Path, dense: pd.DataFrame, guide: pd.DataFrame) -> None:
    def digest(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    checkpoints = {
        mode: str(BASE / "checkpoints" / ("cell_niche" if mode == "cell" else "domain_niche") / "model_checkpoint.pt")
        for mode in MODES
    }
    manifest = {
        "experiment": "20260816b-dynast-four-story-reanalysis",
        "seed": 20260816,
        "dense_readout": "expected",
        "peak_rule": "global maximum; earliest exact tie",
        "story4b_activation_rule": {
            "state_mode": "cell only",
            "threshold": "each niche x program quantile over its own Day 4-10 curve",
            "active_if": "score >= threshold",
            "window": "earliest niche entry to latest niche exit",
            "variants": [
                {"top_percent": 20, "quantile": STORY4_ACTIVATION_QUANTILE},
                {"top_percent": 10, "quantile": STORY4_TOP10_ACTIVATION_QUANTILE},
            ],
        },
        "models": {mode: {"state_mode": mode, "domain_scheme": "niche",
                           "checkpoint": checkpoints[mode],
                           "checkpoint_sha256": digest(Path(checkpoints[mode])),
                           "dense_csv": str(dense_path(mode)),
                           "dense_sha256": digest(dense_path(mode))}
                   for mode in MODES},
        "guide_scores": {mode: str(BASE / "guide" / mode / "guide_scores.csv") for mode in MODES},
        "guide_target_screen": {
            "peak_rule": "global maximum over Day 4-10; earliest exact tie",
            "delta_definition": "guide peak day minus sgnon-targeting peak day",
            "threshold_day": TARGET_DELTA,
            "fibrosis_direction": "delta <= -0.5 day",
            "tumor_core_direction": "delta >= +0.5 day",
            "outputs_per_mode": [
                "story3_fibrosis_tumor_candidates_20260816b.png",
                "story3_fibrosis_tumor_candidates_20260816b.svg",
                "story3_guide_effects_appendix_20260816b.png",
                "story3_guide_effects_appendix_20260816b.svg",
                "story3_fibrosis_tumor_effects.csv",
                "story3_fibrosis_tumor_candidate_summary.csv",
            ],
        },
        "story4a_source": "raw SPAC 100um observed sections; not model dense",
        "story_analysis_dirs": {mode: str(BASE / "story_analysis" / f"{mode}_level")
                                for mode in MODES},
    }
    (out / "provenance_manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    out = BASE / "story_analysis"
    out.mkdir(parents=True, exist_ok=True)
    curves = load_all_dense()
    events = global_max_events(curves)
    guide = load_guide_scores()
    observed_files = [
        "story1_immune_cascade_spatial_days.png", "story1_immune_cascade_spatial_days.svg",
        "story2_fibrosis_seeds_spatial_days.png", "story2_fibrosis_seeds_spatial_days.svg",
        "story3_guide_clock_spatial_days.png", "story3_guide_clock_spatial_days.svg",
        "story4_spatial_heterogeneity_days.png", "story4_spatial_heterogeneity_days.svg",
        "story_spatial_100um.csv",
    ]
    for mode in MODES:
        mode_out = out / f"{mode}_level"
        mode_out.mkdir(parents=True, exist_ok=True)
        mode_curves = curves[curves.state_mode == mode].copy()
        mode_events = events[events.state_mode == mode].copy()
        mode_events.to_csv(mode_out / "story1_2_4_global_max_events.csv", index=False)
        mode_events[mode_events.program.isin(IMMUNE)].to_csv(
            mode_out / "story1_immune_global_max_events.csv", index=False)
        mode_events[mode_events.program == "fibrosis_ECM"].to_csv(
            mode_out / "story2_fibrosis_global_max_events.csv", index=False)
        plot_story1(mode_curves, mode_events, mode_out, mode)
        plot_story2(mode_curves, mode_events, mode_out, mode)
        plot_story3(guide, mode_out, mode)
        plot_story4b(mode_curves, mode_events, mode_out, mode)
        for name in observed_files:
            source = out / name
            if source.exists():
                shutil.copy2(source, mode_out / name)
    write_manifest(out, curves, guide)
    print(f"wrote 20260816b story outputs to {out}")


if __name__ == "__main__":
    main()
