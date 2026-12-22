#!/usr/bin/env python3
"""Plot representative CRISPR guide-niche trajectories and half-amplitude active persistence windows (Fig. 6e-g)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from dynast.contrib.spac_seq import niche_label
from dynast.utils import results_dir

RUN = "20261123a-spac-nmf-biological-reannotation"
OUT = results_dir("05-spac-seq", RUN)
NTC = "sgnon-targeting"
IDS = [f"GP{i}" for i in range(1, 7)]
COLORS = dict(zip(IDS, ["#2378B5", "#CDA349", "#AE4388", "#738F42", "#CC7766", "#805AA4"]))

CASES_V2 = [
    ("sgWipf1", "GP1", 0),
    ("sgWipf1", "GP1", 6),
    ("sgFlot1", "GP1", 10),
    ("sgSrgn", "GP3", 2),
    ("sgSrgn", "GP3", 10),
    ("sgCd44", "GP3", 8),
    ("sgMark3", "GP6", 2),
    ("sgPiezo1", "GP6", 8),
    ("sgGlb1l2", "GP6", 0),
]


def normalize(y: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    return (arr - np.min(arr)) / max(float(np.ptp(arr)), 1e-12)


def parse_intervals(raw: str) -> list[tuple[float, float]]:
    if pd.isna(raw) or not str(raw).strip():
        return []
    return [(float(a), float(b)) for a, b in json.loads(raw)]


def main() -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "axes.titlesize": 10,
    })

    tables = OUT / "tables"
    events = pd.read_csv(tables / "guide_events.csv")
    guides = pd.read_csv(tables / "guide_curves.csv")
    annotations = pd.read_csv(tables / "niche_annotations.csv")

    fig, axes = plt.subplots(3, 3, figsize=(16.5, 12.8), sharex=True, sharey=True)
    case_rows = []
    normalized_rows = []

    y_ntc = -0.14
    y_guide = -0.26

    for ax, (guide, gp, niche) in zip(axes.flat, CASES_V2):
        g = guides[guides.guide.eq(guide) & guides.gp.eq(gp) & guides.niche_id.eq(niche)].sort_values("day")
        n = guides[guides.guide.eq(NTC) & guides.gp.eq(gp) & guides.niche_id.eq(niche)].sort_values("day")
        r = events[events.guide.eq(guide) & events.gp.eq(gp) & events.niche_id.eq(niche)].iloc[0]
        case_rows.append(r)

        # Score = 0.5 half-amplitude threshold reference line and window track divider
        ax.plot([4.0, 10.0], [0.5, 0.5], color="#888888", ls="--", lw=1.1, alpha=0.85, zorder=1)
        ax.plot([4.0, 10.0], [-0.05, -0.05], color="#dddddd", ls="-", lw=0.8, zorder=0)

        for condition, curve in [(NTC, n), (guide, g)]:
            norm_vals = normalize(curve.score)
            ax.plot(
                curve.day,
                norm_vals,
                color="#333333" if condition == NTC else COLORS[gp],
                ls="-" if condition == NTC else "--",
                lw=2.0,
                zorder=3,
                label="NTC" if condition == NTC else guide,
            )
            normalized_rows.extend(
                {
                    "case_guide": guide,
                    "condition": condition,
                    "gp": gp,
                    "niche_id": niche,
                    "day": float(day),
                    "score": float(score),
                    "normalized_score": float(value),
                }
                for day, score, value in zip(curve.day, curve.score, norm_vals)
            )

        # Plot half-amplitude activation windows (score >= 0.5) and their total durations
        ntc_intervals = parse_intervals(r.ntc_amp50_intervals)
        guide_intervals = parse_intervals(r.guide_amp50_intervals)
        for intervals, y_bar, col, dur, bold in [
            (ntc_intervals, y_ntc, "#333333", float(r.ntc_amp50_duration), False),
            (guide_intervals, y_guide, COLORS[gp], float(r.guide_amp50_duration), True),
        ]:
            for t0, t1 in intervals:
                ax.plot([t0, t1], [y_bar, y_bar], color=col, lw=3.2, solid_capstyle="butt", zorder=3)
                ax.scatter([t0, t1], [y_bar, y_bar], color=col, s=18, zorder=4)
                for t_edge in (t0, t1):
                    if 4.02 < t_edge < 9.98:
                        ax.plot([t_edge, t_edge], [y_bar, 0.5], color=col, ls=":", lw=0.9, alpha=0.55, zorder=1)
            ax.text(
                10.16,
                y_bar,
                f"{dur:.2f} d",
                color=col,
                fontsize=8.2,
                fontweight="bold" if bold else "normal",
                va="center",
                ha="left",
            )

        ax.set(
            title=f"{guide} | {gp}" + chr(10) + niche_label(niche),
            xticks=range(4, 11),
            xlim=(3.85, 11.45),
            yticks=[0, 0.5, 1],
            ylim=(-0.35, 1.05),
            xlabel="Day",
            ylabel="Normalized program score",
        )
        ax.text(
            0.5,
            -0.23,
            f"Peak {r.delta_peak_day:+.1f} d | ΔWindow {r.delta_amp50_duration:+.2f} d ({r.ntc_amp50_duration:.2f} → {r.guide_amp50_duration:.2f} d)",
            transform=ax.transAxes,
            fontsize=8.8,
            ha="center",
        )

    pd.DataFrame(case_rows).merge(annotations, on="niche_id", validate="many_to_one").to_csv(
        tables / "representative_guide_cases_v2.csv", index=False
    )
    pd.DataFrame(normalized_rows).merge(annotations, on="niche_id", validate="many_to_one").to_csv(
        tables / "representative_guide_curves_normalized_v2.csv", index=False
    )

    fig.suptitle("Guide-associated program trajectories & half-amplitude activation windows", fontsize=15.5, y=0.99)
    fig.legend(
        handles=[
            Line2D([], [], color="#333333", lw=2, label="NTC"),
            Line2D([], [], color="#333333", ls="--", lw=2, label="Guide"),
            Line2D([], [], color="#888888", ls="--", lw=1.1, label="Threshold (score = 0.5)"),
            Line2D([], [], color="#333333", lw=3.2, marker="o", ms=4, label="Active window (score ≥ 0.5)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.945), h_pad=4.2)

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"08_guide_cases_normalized_v2.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved representative guide-case figures and summary tables.")


if __name__ == "__main__":
    main()
