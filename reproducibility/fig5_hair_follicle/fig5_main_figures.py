#!/usr/bin/env python3
"""Generate publication-grade Figure 5 (a-j, v5) for 4D hair follicle organogenesis.

Revision v5 (2026-12-20):
1. Matches the 10-panel (a-j) numbering and clean title-free panel style of the user's edited manuscript:
   - a: Sparse-anchor experimental design timeline + 9-stage 3D orthographic follicle reconstructions + legend
   - b: Unseen G3 (r, Z) anatomical compartment map
   - c: Same-20-um-slab concentric radial order in unseen G3 and G4
   - d: Continuous 83-frame DynaST four-wave cascade waterfall heatmap (Waves I-IV)
   - e: Unseen-window 224-gene temporal centroid scatter (t_CoM)
   - f: Longitudinal hair-follicle 3D conveyor schematic + shallow-to-deep axial crossover curves (Q1-Q5)
   - g: 224-gene axial polarity validation bar chart + two-column axial conveyor gradient heatmaps
   - h: Forecasting unseen Foxn1-KO divergence across 816 strict 3v3 mouse-separated events in G1-G3
   - i: Baseline subtraction (DeltaDelta = Delta_gap - Delta_S0) dot plot
   - j: Three-group nascent Hair shaft continuous trajectories + multi-scale pure-vector follicle schematics
2. Enlarges typography across all panels for effortless page-scale readability and uses pure black (#000000)
   for all axes, ticks, axis labels, and text annotations.
"""
from __future__ import annotations

import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from dynast.utils import repo_root, results_dir
from dynast.contrib.hair_follicle import design as story_design

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig5_vector_cartoons as vec

TOPIC = "07-hair-follicle"
RUN_OUT = "20261220a-hair-follicle-manuscript-v5"
OUT_DIR = results_dir(TOPIC, RUN_OUT, create=True)
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

ROOT = repo_root()
T_20261208A = results_dir(TOPIC, "20261208a-hair-follicle-manuscript", create=False) / "tables"
T_20261207A = results_dir(TOPIC, "20261207a-hair-follicle-paper-story", create=False) / "tables"
T_20261206C = results_dir(TOPIC, "20261206c-hair-follicle-discovery", create=False) / "tables"
D_20261206D = results_dir(TOPIC, "20261206d-hair-follicle-geometry-atlas", create=False)

WT_TEAL = "#147A75"
KO_RED = "#C04A35"
OBS_DARK_BAR = "#2B353E"
ACCENT_GOLD = "#B87D1E"
SHALLOW_BLUE = "#1F629E"
DEEP_CRIMSON = "#B53242"
GAP_FILL = "#EDF3F3"
PURE_BLACK = "#000000"
GRID_LIGHT = "#E3EAEB"

WAVE_COLORS = {
    "I": "#355382",
    "II": "#148075",
    "III": "#C2781B",
    "IV": "#AD3449",
}

ANCHORS_PT = [
    ("S0", 0.05, 0.15),
    ("S1", 0.28, 0.35),
    ("S2", 0.52, 0.60),
    ("S3", 0.72, 0.80),
    ("S4", 0.85, 0.95),
]
GAPS_PT = [
    ("G1", 0.15, 0.28),
    ("G2", 0.35, 0.52),
    ("G3", 0.60, 0.72),
    ("G4", 0.80, 0.85),
]

SHORT_DOM = {
    "Bulb_melanocyte": "Bulb melanocyte",
    "Bulge_melanocyte": "Bulge melanocyte",
    "DC/DP": "DC / DP",
    "Epi-suprabasal": "Epi-suprabasal",
    "Epidermal_melanocyte": "Epi melanocyte",
    "Hairshaft": "Hair shaft",
    "IRS": "IRS",
    "Lower_bulge": "Lower bulge",
    "Lower_fibroblast": "Lower FB",
    "Matrix": "Matrix",
    "ORS": "ORS",
    "Upper_bulge": "Upper bulge",
    "Upper_fibroblast": "Upper FB",
    "mCP": "Companion (mCP)",
    "uHF-basal": "uHF-basal",
    "uHF-supra": "uHF-supra",
}


def set_pub_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.titlecolor": PURE_BLACK,
        "axes.labelsize": 10.0,
        "axes.labelcolor": PURE_BLACK,
        "xtick.labelsize": 9.1,
        "ytick.labelsize": 9.1,
        "legend.fontsize": 8.8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": PURE_BLACK,
        "axes.linewidth": 0.95,
        "xtick.color": PURE_BLACK,
        "ytick.color": PURE_BLACK,
        "xtick.major.width": 0.90,
        "ytick.major.width": 0.90,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "text.color": PURE_BLACK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save_pub_fig(fig: plt.Figure, stem: str, dpi: int = 350) -> list[str]:
    paths = []
    for ext in ("png", "svg", "pdf"):
        out = FIG_DIR / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.08, "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = dpi
        fig.savefig(out, **kwargs)
        paths.append(out.name)
    plt.close(fig)
    return paths


def add_panel_label(fig: plt.Figure, ax: plt.Axes, letter: str, dx: float = -0.016, dy: float = 0.008) -> None:
    pos = ax.get_position()
    fig.text(
        max(0.003, pos.x0 + dx),
        min(0.996, pos.y1 + dy),
        letter,
        fontsize=15.5,
        fontweight="bold",
        color=PURE_BLACK,
        ha="left",
        va="bottom",
    )


def shade_gaps(ax: plt.Axes) -> None:
    for _, lo, hi in GAPS_PT:
        ax.axvspan(lo, hi, color=GAP_FILL, zorder=0, lw=0)


def local_linear_smooth(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth: float = 0.055,
    x_eval: np.ndarray | None = None,
    nonneg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) == 0:
        return np.array([]), np.array([])
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 4:
        return x, y
    if x_eval is None:
        x_eval = np.linspace(float(x.min()), float(x.max()), 180)
    y_out = np.empty_like(x_eval, dtype=float)
    for i, t0 in enumerate(x_eval):
        dt = x - t0
        w = np.exp(-0.5 * (dt / bandwidth) ** 2)
        s0 = float(np.sum(w))
        s1 = float(np.sum(w * dt))
        s2 = float(np.sum(w * dt * dt))
        t_y0 = float(np.sum(w * y))
        t_y1 = float(np.sum(w * dt * y))
        denom = s0 * s2 - s1 * s1
        if abs(denom) > 1e-12:
            val = (s2 * t_y0 - s1 * t_y1) / denom
        else:
            val = t_y0 / max(s0, 1e-12)
        y_out[i] = max(0.0, val) if nonneg else val
    return x_eval, y_out


def unpack_cloud(packed: dict | None, coord_key: str = "xyz") -> tuple[np.ndarray, np.ndarray]:
    if not packed or not packed.get(coord_key):
        return np.empty((0, 3), dtype=float), np.empty((0,), dtype=int)
    xyz = np.frombuffer(base64.b64decode(packed[coord_key]), dtype="<i2").reshape(-1, 3).astype(float) / 10.0
    dom = np.frombuffer(base64.b64decode(packed["dom"]), dtype="u1").astype(int)
    return xyz, dom


def project_3d(xyz: np.ndarray, bounds: dict, yaw: float = 32.0, pitch: float = 12.0) -> np.ndarray:
    if len(xyz) == 0:
        return np.empty((0, 3), dtype=float)
    angle, tilt = np.deg2rad([yaw, pitch])
    horiz = xyz[:, 0] * np.cos(angle) + xyz[:, 1] * np.sin(angle)
    lat = -xyz[:, 0] * np.sin(angle) + xyz[:, 1] * np.cos(angle)
    zmid = 0.5 * (bounds["zlo"] + bounds["zhi"])
    axial = xyz[:, 2] - zmid
    x2d = horiz
    y2d = -(axial * np.cos(tilt) - lat * np.sin(tilt))
    depth = lat * np.sin(tilt) + axial * np.cos(tilt)
    return np.column_stack([x2d, y2d, depth])


def draw_follicle_tile(
    ax: plt.Axes,
    xyz: np.ndarray,
    dom: np.ndarray,
    bounds: dict,
    palette: list[str],
    dot_size: float = 3.2,
    show_scalebar: bool = False,
    bg_tint: str | None = None,
) -> None:
    tilt = np.deg2rad(12.0)
    half_h = 0.5 * (bounds["zhi"] - bounds["zlo"]) * np.cos(tilt) + bounds["radius"] * np.sin(tilt)
    half_w = bounds["radius"] * 1.06
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-half_h - 15, half_h + 15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if bg_tint:
        ax.set_facecolor(bg_tint)

    border = bounds["radius"] * 0.74
    for depth_um in [0, 100, 200, 300, 400, 500]:
        if bounds["zlo"] <= depth_um <= bounds["zhi"]:
            pts = np.array([[-border, 0.0, depth_um], [border, 0.0, depth_um]])
            p2 = project_3d(pts, bounds)
            ax.plot(p2[:, 0], p2[:, 1], color="#E3EBEB", lw=0.55, zorder=1)

    if len(xyz) > 0:
        proj = project_3d(xyz, bounds)
        order = np.argsort(proj[:, 2], kind="stable")
        cols = [palette[d] for d in dom[order]]
        ax.scatter(
            proj[order, 0],
            proj[order, 1],
            c=cols,
            s=dot_size,
            edgecolors="none",
            alpha=0.92,
            zorder=3,
            rasterized=True,
        )
    else:
        ax.text(0, 0, "No obs\nin window", ha="center", va="center", fontsize=7.8, color=PURE_BLACK)

    if show_scalebar:
        p_top = project_3d(np.array([[-half_w * 0.80, 0.0, 40.0]]), bounds)[0]
        p_bot = project_3d(np.array([[-half_w * 0.80, 0.0, 140.0]]), bounds)[0]
        ax.plot([p_top[0], p_bot[0]], [p_top[1], p_bot[1]], color=PURE_BLACK, lw=1.8, zorder=5)
        ax.text(
            p_top[0] - 4.5,
            0.5 * (p_top[1] + p_bot[1]),
            "100 µm",
            rotation=90,
            ha="right",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=PURE_BLACK,
        )


def load_all_data() -> dict:
    print("Verifying sealed prediction provenance...", flush=True)
    story_design.verify()

    with gzip.open(D_20261206D / "display_data.json.gz", "rt") as f:
        atlas = json.load(f)

    paired_speed_path = TAB_DIR / "WT_paired_speed_curves.tsv"
    if not paired_speed_path.exists() and (T_20261208A / "WT_paired_speed_curves.tsv").exists():
        shutil.copy2(T_20261208A / "WT_paired_speed_curves.tsv", paired_speed_path)
    quintile_path = TAB_DIR / "intracompartment_depth_quintile_profiles.tsv"
    if not quintile_path.exists() and (T_20261208A / "intracompartment_depth_quintile_profiles.tsv").exists():
        shutil.copy2(T_20261208A / "intracompartment_depth_quintile_profiles.tsv", quintile_path)

    return {
        "atlas": atlas,
        "cohort_windows": pd.read_csv(T_20261207A / "cohort_windows.tsv", sep="\t"),
        "cohort_by_mouse": pd.read_csv(T_20261207A / "cohort_by_mouse.tsv", sep="\t"),
        "wt_83": pd.read_csv(T_20261207A / "WT_83frame_expression_224.tsv.gz", sep="\t"),
        "wt_gap_subbins": pd.read_csv(T_20261207A / "WT_gap_subbins.tsv.gz", sep="\t"),
        "wt_gap_levels": pd.read_csv(T_20261207A / "WT_gap_levels_224.tsv.gz", sep="\t"),
        "timing_centroids": pd.read_csv(T_20261207A / "timing_centroids_224.tsv.gz", sep="\t"),
        "timing_waves": pd.read_csv(T_20261207A / "timing_wave_medians.tsv", sep="\t"),
        "timing_agree": pd.read_csv(T_20261207A / "timing_agreement.tsv", sep="\t"),
        "axial_224": pd.read_csv(T_20261207A / "axial_gradient_224.tsv.gz", sep="\t"),
        "axial_mouse": pd.read_csv(T_20261207A / "axial_gradient_by_mouse.tsv.gz", sep="\t"),
        "axial_val": pd.read_csv(T_20261207A / "axial_validation.tsv", sep="\t"),
        "quintile_prof": pd.read_csv(quintile_path, sep="\t"),
        "radial_slab": pd.read_csv(T_20261207A / "radial_same_slab_summary.tsv", sep="\t"),
        "radial_unmatched": pd.read_csv(T_20261207A / "radial_unmatched_summary.tsv", sep="\t"),
        "genotype_all": pd.read_csv(T_20261207A / "genotype_all_224.tsv.gz", sep="\t"),
        "genotype_planned": pd.read_csv(T_20261207A / "genotype_planned_markers.tsv", sep="\t"),
        "genotype_traj": pd.read_csv(T_20261207A / "genotype_marker_trajectories.tsv.gz", sep="\t"),
        "expr_mouse": pd.read_csv(T_20261207A / "expression_by_mouse_224.tsv.gz", sep="\t"),
        "prog_contrasts": pd.read_csv(T_20261207A / "marker_program_contrasts.tsv", sep="\t"),
        "prog_mouse": pd.read_csv(T_20261207A / "marker_programs_by_mouse.tsv.gz", sep="\t"),
        "support_sens": pd.read_csv(T_20261207A / "marker_support_sensitivity.tsv", sep="\t"),
        "codet_hf": pd.read_csv(T_20261207A / "jag1_aqp3_codetection_by_hf.tsv", sep="\t"),
        "codet_mouse": pd.read_csv(T_20261207A / "jag1_aqp3_codetection_by_mouse.tsv", sep="\t"),
        "ablation_geom": pd.read_csv(T_20261207A / "ablation_hidden_geometry.tsv", sep="\t"),
        "hidden_geom_hf": pd.read_csv(D_20261206D / "hidden_geometry_by_hf.tsv.gz", sep="\t"),
    }


def draw_panel_a(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "a") -> plt.Axes:
    """Panel a: sparse-anchor timeline bar + 9-stage 3D point clouds + compartment legend."""
    atlas = data["atlas"]
    bounds = atlas["bounds"]
    palette = atlas["colors"]
    domains = atlas["domains"]
    grid = [round(float(x), 2) for x in atlas["grid"]]
    wt_case = atlas["cases"]["WT_independent_cell"]["frames"]
    wt_obs = atlas["observed"]["WT"]

    left_gs = gridspec.GridSpecFromSubplotSpec(
        4, 9, subplot_spec=gs_slot, height_ratios=[0.26, 0.98, 0.98, 0.28], hspace=0.13, wspace=0.03
    )

    ax_time = fig.add_subplot(left_gs[0, :])
    ax_time.set_xlim(0.04, 0.96)
    ax_time.set_ylim(0, 1)
    ax_time.axis("off")
    ax_time.plot([0.05, 0.95], [0.50, 0.50], color=PURE_BLACK, lw=1.2, zorder=1)
    for sname, lo, hi in ANCHORS_PT:
        rect = FancyBboxPatch(
            (lo, 0.18), hi - lo, 0.64, boxstyle="round,pad=0.003,rounding_size=0.01",
            facecolor="#DCE7EC", edgecolor="#233746", lw=1.0, zorder=3
        )
        ax_time.add_patch(rect)
        ax_time.text(0.5 * (lo + hi), 0.50, sname, ha="center", va="center", fontsize=9.2, fontweight="bold", color=PURE_BLACK)
    for gname, lo, hi in GAPS_PT:
        rect = FancyBboxPatch(
            (lo, 0.18), hi - lo, 0.64, boxstyle="round,pad=0.003,rounding_size=0.01",
            facecolor="#DCEEEB", edgecolor=WT_TEAL, lw=1.1, linestyle="--", zorder=3
        )
        ax_time.add_patch(rect)
        ax_time.text(0.5 * (lo + hi), 0.50, gname, ha="center", va="center", fontsize=9.2, fontweight="bold", color=WT_TEAL)

    milestones = [
        (0.10, "S0", False),
        (0.20, "G1", True),
        (0.31, "S1", False),
        (0.46, "G2", True),
        (0.56, "S2", False),
        (0.65, "G3", True),
        (0.76, "S3", False),
        (0.83, "G4", True),
        (0.89, "S4", False),
    ]
    for col_idx, (pt_val, win_name, is_unseen) in enumerate(milestones):
        f_idx = grid.index(round(pt_val, 2))
        ax_mod = fig.add_subplot(left_gs[1, col_idx])
        ax_obs = fig.add_subplot(left_gs[2, col_idx])

        xyz_m, dom_m = unpack_cloud(wt_case[f_idx], "off")
        xyz_o, dom_o = unpack_cloud(wt_obs[f_idx], "xyz")
        tint = "#F3F9F8" if is_unseen else None

        draw_follicle_tile(ax_mod, xyz_m, dom_m, bounds, palette, dot_size=2.9, show_scalebar=(col_idx == 0), bg_tint=tint)
        draw_follicle_tile(ax_obs, xyz_o, dom_o, bounds, palette, dot_size=2.9, show_scalebar=False, bg_tint=tint)

        badge_col = WT_TEAL if is_unseen else PURE_BLACK
        ax_mod.set_title(f"{win_name} ({pt_val:.2f})", fontsize=9.0, fontweight="bold", color=badge_col, pad=3)
        if col_idx == 0:
            ax_mod.text(-80, 0, "DynaST", ha="right", va="center", fontsize=9.6, fontweight="bold", color=WT_TEAL)
            ax_obs.text(-80, 0, "3DEEP-\nHybISS", ha="right", va="center", fontsize=9.2, fontweight="bold", color=PURE_BLACK)

    ax_leg = fig.add_subplot(left_gs[3, :])
    ax_leg.axis("off")
    key_doms = [
        "Epi-suprabasal", "uHF-basal", "Upper_bulge", "Lower_bulge",
        "ORS", "mCP", "IRS", "Hairshaft",
        "Matrix", "DC/DP", "Upper_fibroblast", "Lower_fibroblast",
        "Bulge_melanocyte", "Bulb_melanocyte",
    ]
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=5.8,
               markerfacecolor=palette[domains.index(d)], markeredgecolor="none", label=SHORT_DOM[d])
        for d in key_doms
    ]
    ax_leg.legend(
        handles=handles, loc="center", ncol=7, frameon=False,
        fontsize=8.6, handletextpad=0.25, columnspacing=0.82
    )
    if label:
        add_panel_label(fig, ax_time, label, dx=-0.022, dy=0.002)
    return ax_time


def draw_panel_b(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "b") -> plt.Axes:
    """Panel b: unseen G3 median axial-radial (r, Z) compartment map."""
    atlas = data["atlas"]
    palette = atlas["colors"]
    domains = atlas["domains"]

    ax_rad_map = fig.add_subplot(gs_slot)
    ru = data["radial_unmatched"]
    ru_g3 = ru[(ru["window"] == "G3") & (ru["source"].isin(["observed", "cell_off"]))].copy()
    focus_layers = ["Hairshaft", "mCP", "ORS", "IRS", "Matrix", "DC/DP", "Upper_bulge", "Upper_fibroblast", "Lower_fibroblast"]
    dom_col_map = dict(zip(domains, palette))

    for st in focus_layers:
        r_obs = ru_g3[(ru_g3["source"] == "observed") & (ru_g3["structure"] == st)]
        r_mod = ru_g3[(ru_g3["source"] == "cell_off") & (ru_g3["structure"] == st)]
        if len(r_obs) and len(r_mod):
            ro, zo = float(r_obs["r"].iloc[0]), float(r_obs["z"].iloc[0])
            rm, zm = float(r_mod["r"].iloc[0]), float(r_mod["z"].iloc[0])
            c = dom_col_map[st]
            ax_rad_map.plot([ro, rm], [zo, zm], color=c, lw=1.15, alpha=0.75, zorder=2)
            ax_rad_map.scatter([ro], [zo], color=c, s=36, marker="o", edgecolors=PURE_BLACK, linewidths=0.65, zorder=4)
            ax_rad_map.scatter([rm], [zm], color=c, s=40, marker="^", edgecolors=WT_TEAL, linewidths=0.8, zorder=4)

    label_offsets = {
        "Hairshaft": (-0.6, -12, "center"),
        "IRS": (1.6, -8, "left"),
        "ORS": (-1.5, -5, "right"),
        "Lower_fibroblast": (0.8, 14, "center"),
        "Matrix": (1.4, 12, "left"),
        "DC/DP": (-1.4, 13, "right"),
        "Upper_bulge": (0.2, -12, "right"),
        "Upper_fibroblast": (2.0, -3, "left"),
        "mCP": (0.9, 13, "left"),
    }
    for st, (dx, dy, ha_align) in label_offsets.items():
        r_obs = ru_g3[(ru_g3["source"] == "observed") & (ru_g3["structure"] == st)]
        if len(r_obs):
            ro, zo = float(r_obs["r"].iloc[0]), float(r_obs["z"].iloc[0])
            short = SHORT_DOM[st].replace("Companion (mCP)", "mCP")
            ax_rad_map.text(ro + dx, zo + dy, short, fontsize=8.2, ha=ha_align, va="center", color=PURE_BLACK)

    ax_rad_map.set_ylim(278, 74)
    ax_rad_map.set_xlim(0.0, 32.5)
    ax_rad_map.set_xlabel("Median radius (µm)")
    ax_rad_map.set_ylabel("Median depth Z (µm)")
    ax_rad_map.grid(True, color=GRID_LIGHT, lw=0.55)
    h_rad = [
        Line2D([0], [0], marker="o", linestyle="none", color=PURE_BLACK, markersize=5.4, label="Unseen WT"),
        Line2D([0], [0], marker="^", linestyle="none", color=WT_TEAL, markersize=5.6, label="DynaST"),
    ]
    ax_rad_map.legend(handles=h_rad, loc="lower left", fontsize=8.3, handletextpad=0.25)
    if label:
        add_panel_label(fig, ax_rad_map, label, dx=-0.032, dy=0.002)
    return ax_rad_map


def draw_panel_c(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "c") -> plt.Axes:
    """Panel c: same-20-um-slab concentric radial ordering in unseen G3 and G4."""
    ax_order = fig.add_subplot(gs_slot)
    slab = data["radial_slab"]
    slab_sub = slab[
        (slab["min_cells_per_layer"] == 1)
        & (slab["scope"] == "deep_half")
        & (slab["axis"] == "registered")
        & (slab["source"].isin(["observed", "cell_off"]))
    ].copy()
    pairs_show = [
        ("Hairshaft < IRS", "G3", "Shaft < IRS\n(G3)"),
        ("Hairshaft < IRS", "G4", "Shaft < IRS\n(G4)"),
        ("ORS < Lower_fibroblast", "G3", "ORS < FB\n(G3)"),
        ("ORS < Lower_fibroblast", "G4", "ORS < FB\n(G4)"),
    ]
    y_pos = np.arange(len(pairs_show))[::-1]
    for idx, (comp, win, _) in enumerate(pairs_show):
        y = y_pos[idx]
        ro = slab_sub[(slab_sub["comparison"] == comp) & (slab_sub["window"] == win) & (slab_sub["source"] == "observed")]
        rm = slab_sub[(slab_sub["comparison"] == comp) & (slab_sub["window"] == win) & (slab_sub["source"] == "cell_off")]
        if len(ro):
            fo = float(ro["fraction_ordered"].iloc[0])
            ax_order.barh(y + 0.16, fo, height=0.28, color=OBS_DARK_BAR, alpha=0.88)
            ax_order.text(fo + 0.03, y + 0.16, f"{fo*100:.0f}%", va="center", ha="left", fontsize=8.3, color=PURE_BLACK)
        if len(rm):
            fm = float(rm["fraction_ordered"].iloc[0])
            ax_order.barh(y - 0.16, fm, height=0.28, color=WT_TEAL, alpha=0.92)
            ax_order.text(fm + 0.03, y - 0.16, f"{fm*100:.0f}%", va="center", ha="left", fontsize=8.3, color=WT_TEAL, fontweight="bold")

    ax_order.set_yticks(y_pos)
    ax_order.set_yticklabels([p[2] for p in pairs_show], fontsize=8.6)
    ax_order.set_xlim(0, 1.36)
    ax_order.set_xticks([0.0, 0.5, 1.0])
    ax_order.set_xlabel("Ordered fraction\n(same 20-µm slab)")
    ax_order.axvline(0.5, color="#8D99A4", lw=0.8, ls=":")
    if label:
        add_panel_label(fig, ax_order, label, dx=-0.030, dy=0.002)
    return ax_order


def draw_top_band_abc(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, labels: tuple[str, str, str] | None = ("a", "b", "c")) -> None:
    """Panels a (design + 9-stage 3D), b (unseen G3 (r,Z) map), and c (20-um concentric radial order)."""
    outer = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_slot, width_ratios=[2.54, 1.12], wspace=0.15
    )
    right_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.14, 0.96], wspace=0.46
    )
    la, lb, lc = labels if labels else (None, None, None)
    draw_panel_a(fig, outer[0], data, label=la)
    draw_panel_b(fig, right_gs[0], data, label=lb)
    draw_panel_c(fig, right_gs[1], data, label=lc)


def draw_panel_d(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "d") -> plt.Axes:
    """Panel d: continuous 83-frame DynaST 4-wave cascade waterfall heatmap."""
    ax_hm = fig.add_subplot(gs_slot)

    wt83 = data["wt_83"]
    wt_off = wt83[wt83["source"] == "cell_off"].sort_values("pt").reset_index(drop=True)
    pts = wt_off["pt"].to_numpy()
    dense_grid = np.linspace(float(pts[0]), float(pts[-1]), 165)

    ordered_genes = []
    for w in ["I", "II", "III", "IV"]:
        ordered_genes.extend(story_design.WAVES[w])

    smooth_mat = np.zeros((len(ordered_genes), len(dense_grid)))
    for i, g in enumerate(ordered_genes):
        _, ys = local_linear_smooth(pts, wt_off[g].to_numpy(), bandwidth=0.032, x_eval=dense_grid)
        smooth_mat[i] = (ys - ys.min()) / max(float(np.ptp(ys)), 1e-9)

    im = ax_hm.imshow(
        smooth_mat,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        extent=[pts[0], pts[-1], len(ordered_genes) - 0.5, -0.5],
        interpolation="bilinear",
    )

    cursor = 0
    for w in ["I", "II", "III", "IV"]:
        n_w = len(story_design.WAVES[w])
        if cursor > 0:
            ax_hm.axhline(cursor - 0.5, color="white", lw=1.4)
        ax_hm.plot(
            [pts[0] - 0.018, pts[0] - 0.018],
            [cursor - 0.35, cursor + n_w - 0.65],
            color=WAVE_COLORS[w], lw=4.2, clip_on=False, solid_capstyle="butt",
        )
        ax_hm.text(
            pts[0] - 0.032, cursor + 0.5 * (n_w - 1), w,
            color=WAVE_COLORS[w], fontsize=9.4, fontweight="bold",
            ha="right", va="center", clip_on=False,
        )
        cursor += n_w

    for gname, lo, hi in GAPS_PT:
        lo_c, hi_c = max(lo, pts[0]), min(hi, pts[-1])
        ax_hm.plot([lo_c, hi_c], [-0.95, -0.95], color=WT_TEAL, lw=2.5, clip_on=False)
        ax_hm.text(0.5 * (lo_c + hi_c), -1.28, gname, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=WT_TEAL, clip_on=False)

    ax_hm.set_yticks(np.arange(len(ordered_genes)))
    ax_hm.set_yticklabels(ordered_genes, fontsize=8.4, fontstyle="italic", color=PURE_BLACK)
    ax_hm.tick_params(axis="y", pad=2.5)
    ax_hm.set_xlabel("Pseudotime (continuous DynaST trajectory)")

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.024)
    cbar.set_label("Scaled expression", fontsize=9.4, color=PURE_BLACK)
    cbar.ax.tick_params(labelsize=8.6, colors=PURE_BLACK)
    if label:
        add_panel_label(fig, ax_hm, label, dx=-0.040, dy=0.012)
    return ax_hm


def draw_panel_e(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "e") -> plt.Axes:
    """Panel e: 224-gene unseen temporal centroid (t_CoM) scatter."""
    ax_sc = fig.add_subplot(gs_slot)

    tc = data["timing_centroids"]
    tc_sub = tc[(tc["scope"] == "G1-G4") & (tc["mouse"] == "group") & (tc["source"].isin(["observed", "cell_off"]))].copy()
    piv = tc_sub.pivot_table(index=["gene", "wave"], columns="source", values="t_com").reset_index().dropna()

    unassigned = piv[piv["wave"] == "unassigned"]
    ax_sc.scatter(
        unassigned["observed"], unassigned["cell_off"],
        color="#A6B4BE", s=20, alpha=0.58, edgecolors="none", zorder=2
    )
    for w in ["I", "II", "III", "IV"]:
        pw = piv[piv["wave"] == w]
        ax_sc.scatter(
            pw["observed"], pw["cell_off"],
            color=WAVE_COLORS[w], s=38, alpha=0.94, edgecolors="white", linewidths=0.5,
            zorder=4, label=f"Wave {w}"
        )

    ax_sc.plot([0.24, 0.84], [0.24, 0.84], color="#4D5A66", lw=1.05, ls="--", zorder=1)

    tw = data["timing_waves"]
    tw_g = tw[(tw["scope"] == "G1-G4") & (tw["mouse"] == "group") & (tw["source"].isin(["observed", "cell_off"]))]
    tw_piv = tw_g.pivot_table(index="wave", columns="source", values="median")
    for w in ["I", "II", "III", "IV"]:
        xo, ym = float(tw_piv.loc[w, "observed"]), float(tw_piv.loc[w, "cell_off"])
        ax_sc.scatter([xo], [ym], color=WAVE_COLORS[w], s=86, marker="D", edgecolors=PURE_BLACK, linewidths=1.0, zorder=6)

    callouts = {
        "Col17a1": (-0.028, 0.095, "center"),
        "Shh": (0.058, -0.042, "left"),
        "Lhx2": (0.052, -0.072, "left"),
        "Krt79": (-0.058, 0.042, "right"),
        "Dct": (-0.058, -0.042, "right"),
        "Gata3": (-0.062, 0.034, "right"),
        "Krt27": (0.040, -0.056, "left"),
        "S100a3": (-0.054, 0.036, "right"),
    }
    for gname, (dx, dy, ha_al) in callouts.items():
        row = piv[piv["gene"] == gname]
        if len(row):
            x0, y0 = float(row["observed"].iloc[0]), float(row["cell_off"].iloc[0])
            w = str(row["wave"].iloc[0])
            col = WAVE_COLORS.get(w, PURE_BLACK)
            ax_sc.annotate(
                gname,
                xy=(x0, y0),
                xytext=(x0 + dx, y0 + dy),
                fontsize=8.8,
                fontstyle="italic",
                fontweight="bold",
                color=col,
                ha=ha_al,
                va="center",
                arrowprops=dict(arrowstyle="-", color=PURE_BLACK, lw=0.7, shrinkA=0, shrinkB=2),
                zorder=7,
            )

    ax_sc.set_xlim(0.24, 0.85)
    ax_sc.set_ylim(0.24, 0.85)
    ax_sc.set_xlabel("Unseen WT temporal centroid (pt)")
    ax_sc.set_ylabel("DynaST temporal centroid (pt)")
    ax_sc.legend(loc="lower right", fontsize=8.6, handletextpad=0.28, labelspacing=0.28)
    if label:
        add_panel_label(fig, ax_sc, label, dx=-0.040, dy=0.006)
    return ax_sc


def draw_panels_de(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, labels: tuple[str, str] | None = ("d", "e")) -> None:
    """Panel d (top): continuous 83-frame DynaST 4-wave cascade; Panel e (bottom): 224-gene temporal centroid scatter."""
    sub_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_slot, height_ratios=[1.24, 1.0], hspace=0.30
    )
    ld, le = labels if labels else (None, None)
    draw_panel_d(fig, sub_gs[0], data, label=ld)
    draw_panel_e(fig, sub_gs[1], data, label=le)


def draw_follicle_conveyor_schematic(fig: plt.Figure, ax: plt.Axes) -> None:
    """Longitudinal hair-follicle anatomical illustration with 350-dpi iteratively fitted callout cards."""
    ax.set_xlim(-40.0, 140.0)
    ax.set_ylim(284, -12)
    ax.axis("off")

    # Depth ruler on left in pure black
    ax.plot([-30.5, -30.5], [0, 265], color=PURE_BLACK, lw=1.0)
    for z_tick, z_lab in [(0, "0 µm\n(Epidermis)"), (95, "100 µm"), (195, "200 µm"), (265, "265 µm\n(Bulb)")]:
        ax.plot([-32.5, -28.5], [z_tick, z_tick], color=PURE_BLACK, lw=1.0)
        ax.text(-33.8, z_tick, z_lab, ha="right", va="center", fontsize=7.8, color=PURE_BLACK)

    epi_left = Polygon([(-26.5, 0), (-7, 0), (-11, 22), (-14, 52), (-19, 52), (-19, 18), (-26.5, 18)], closed=True, facecolor="#F2D7BA", edgecolor="#9E7650", lw=0.95, zorder=2)
    epi_right = Polygon([(26.5, 0), (7, 0), (11, 22), (14, 52), (19, 52), (19, 18), (26.5, 18)], closed=True, facecolor="#F2D7BA", edgecolor="#9E7650", lw=0.95, zorder=2)
    ax.add_patch(epi_left)
    ax.add_patch(epi_right)

    ors_left = Polygon([(-18.5, 134), (-12.5, 134), (-12.5, 204), (-18.5, 204)], closed=True, facecolor="#F6E5A8", edgecolor="#B59432", lw=0.85, zorder=2)
    ors_right = Polygon([(12.5, 134), (18.5, 134), (18.5, 204), (12.5, 204)], closed=True, facecolor="#F6E5A8", edgecolor="#B59432", lw=0.85, zorder=2)
    ax.add_patch(ors_left)
    ax.add_patch(ors_right)
    ax.text(-15.5, 169, "ORS", rotation=90, ha="center", va="center", fontsize=7.3, fontweight="bold", color=PURE_BLACK, zorder=5)

    n_grad = 18
    cmap_br = plt.cm.RdBu_r
    z_bulge = np.linspace(52, 134, n_grad + 1)
    for i in range(n_grad):
        za, zb = z_bulge[i], z_bulge[i + 1]
        frac = (i + 0.5) / n_grad
        swell_a = 3.2 * np.sin(np.pi * (za - 52) / 82.0)
        swell_b = 3.2 * np.sin(np.pi * (zb - 52) / 82.0)
        col = cmap_br(0.14 + 0.72 * frac)
        for sgn in (-1, 1):
            poly = Polygon([
                (sgn * 12.5, za), (sgn * (19.0 + swell_a), za),
                (sgn * (19.0 + swell_b), zb), (sgn * 12.5, zb)
            ], closed=True, facecolor=col, edgecolor="none", alpha=0.88, zorder=3)
            ax.add_patch(poly)
    for sgn in (-1, 1):
        zs = np.linspace(52, 134, 30)
        xs_out = sgn * (19.0 + 3.2 * np.sin(np.pi * (zs - 52) / 82.0))
        ax.plot(xs_out, zs, color="#14736A", lw=1.4, zorder=4)
        ax.plot([sgn * 12.5, sgn * 12.5], [52, 134], color="#14736A", lw=0.95, zorder=4)

    z_irs = np.linspace(82, 216, n_grad + 1)
    for i in range(n_grad):
        za, zb = z_irs[i], z_irs[i + 1]
        frac = (i + 0.5) / n_grad
        col = cmap_br(0.12 + 0.76 * frac)
        for sgn in (-1, 1):
            poly = Polygon([
                (sgn * 5.4, za), (sgn * 11.8, za),
                (sgn * 11.8, zb), (sgn * 5.4, zb)
            ], closed=True, facecolor=col, edgecolor="none", alpha=0.90, zorder=3)
            ax.add_patch(poly)
    for sgn in (-1, 1):
        ax.plot([sgn * 11.8, sgn * 11.8], [82, 216], color="#C05812", lw=1.15, zorder=4)
        ax.plot([sgn * 5.4, sgn * 5.4], [82, 216], color="#8E491F", lw=0.85, zorder=4)

    shaft = Polygon([(-3.2, 42), (3.2, 42), (5.0, 95), (5.0, 216), (-5.0, 216), (-5.0, 95)], closed=True, facecolor="#8E491F", edgecolor="#5E2E10", lw=0.85, alpha=0.88, zorder=3)
    ax.add_patch(shaft)
    ax.text(0.0, 145, "Hair\nshaft", rotation=90, ha="center", va="center", fontsize=7.3, fontweight="bold", color="white", zorder=6)

    z_mat = np.linspace(204, 270, 14)
    for i in range(len(z_mat) - 1):
        za, zb = z_mat[i], z_mat[i + 1]
        frac = (i + 0.5) / (len(z_mat) - 1)
        bulb_wa = 18.5 + 4.2 * np.sin(np.pi * (za - 204) / 66.0)
        bulb_wb = 18.5 + 4.2 * np.sin(np.pi * (zb - 204) / 66.0)
        col = cmap_br(0.16 + 0.74 * frac)
        poly = Polygon([(-bulb_wa, za), (bulb_wa, za), (bulb_wb, zb), (-bulb_wb, zb)], closed=True, facecolor=col, edgecolor="none", alpha=0.90, zorder=3)
        ax.add_patch(poly)
    zs_b = np.linspace(204, 270, 30)
    wb = 18.5 + 4.2 * np.sin(np.pi * (zs_b - 204) / 66.0)
    ax.plot(-wb, zs_b, color="#A8283B", lw=1.35, zorder=4)
    ax.plot(wb, zs_b, color="#A8283B", lw=1.35, zorder=4)
    ax.plot([-wb[-1], wb[-1]], [270, 270], color="#A8283B", lw=1.35, zorder=4)

    theta = np.linspace(0, 2 * np.pi, 40)
    dp_x = 6.8 * np.sin(theta)
    dp_z = 247 + 19.0 * np.cos(theta)
    dp_poly = Polygon(np.column_stack([dp_x, dp_z]), closed=True, facecolor="#2B508A", edgecolor="white", lw=1.1, zorder=5)
    ax.add_patch(dp_poly)
    ax.text(0.0, 248, "DC /\nDP", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=7)

    cards = [
        (
            48, 76, "#14736A", "1. Upper bulge niche",
            "Shallow: Col17a1, Krt15, Tgfb1 (anchor)",
            "Deep: Lhx2, Ptn, Aqp3 (stem reservoir)",
            (21.5, 86),
        ),
        (
            129, 76, "#C05812", "2. IRS upward conveyor",
            "Shallow: Krt25/27/71, Tchh, Klk7 (sheath)",
            "Deep: Gata3, Ccnd2, Cdc20 (progenitors)",
            (11.8, 162),
        ),
        (
            210, 74, "#A8283B", "3. Bulb matrix polarity",
            "Shallow: Dmkn, Col17a1 (pre-cortex border)",
            "Deep: Shh, Rrm2, Ptn (DP-adjacent core)",
            (21.5, 240),
        ),
    ]
    box_x0 = 28.5
    txt_x0 = 31.0
    text_artists = []
    boxes = []
    for z_top, h_box, border_c, title_c, line_shal, line_deep, (px, pz) in cards:
        box = FancyBboxPatch(
            (box_x0, z_top), 96.0, h_box - 12,
            boxstyle="round,pad=1.2,rounding_size=4.0",
            facecolor="#FAFDFD", edgecolor=border_c, lw=1.2, zorder=4
        )
        ax.add_patch(box)
        boxes.append(box)
        z_mid = z_top + 0.5 * (h_box - 12)
        ax.plot([px, box_x0], [pz, z_mid], color=border_c, lw=1.1, ls="--", zorder=3)
        ax.scatter([px], [pz], color=border_c, s=24, zorder=6)
        t1 = ax.text(txt_x0, z_top + 13, title_c, fontsize=8.0, fontweight="bold", color=border_c, va="center", zorder=8)
        t2 = ax.text(txt_x0, z_top + 31.5, line_shal, fontsize=7.0, color=SHALLOW_BLUE, fontweight="bold", va="center", zorder=8)
        t3 = ax.text(txt_x0, z_top + 49, line_deep, fontsize=7.0, color=DEEP_CRIMSON, fontweight="bold", va="center", zorder=8)
        text_artists.extend([t1, t2, t3])

    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        max_x1 = txt_x0 + 10.0
        for ta in text_artists:
            bb_disp = ta.get_window_extent(renderer=renderer)
            x1_data = inv.transform((bb_disp.x1, bb_disp.y0))[0]
            if x1_data > max_x1:
                max_x1 = x1_data
        fitted_width = (max_x1 - box_x0) + 5.2
        for box in boxes:
            box.set_width(fitted_width)
        ax.set_xlim(-40.5, box_x0 + fitted_width + 2.8)


def draw_panel_f(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "f") -> plt.Axes:
    """Panel f: longitudinal 3D conveyor schematic + shallow-to-deep axial crossover curves."""
    sub_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_slot, width_ratios=[1.18, 1.32], wspace=0.14
    )
    ax_schem = fig.add_subplot(sub_gs[0])
    draw_follicle_conveyor_schematic(fig, ax_schem)

    prof_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=sub_gs[1], hspace=0.64)
    qp = data["quintile_prof"]
    specs = [
        ("Upper_bulge", "Upper bulge axial crossover", ("Col17a1", "Col17a1 (shallow)"), ("Lhx2", "Lhx2 (deep)")),
        ("IRS", "IRS upward conveyor crossover", ("Krt27", "Krt27 (shallow)"), ("Ccnd2", "Ccnd2 (deep)")),
        ("Matrix", "Bulb matrix axial crossover", ("Dmkn", "Dmkn (shallow)"), ("Shh", "Shh (deep)")),
    ]
    x_q = np.arange(1, 6)
    for idx, (st, t_str, (g_sh, lab_sh), (g_dp, lab_dp)) in enumerate(specs):
        ax = fig.add_subplot(prof_gs[idx])
        sub = qp[qp["structure"] == st]

        for g_name, col, g_lab in [(g_sh, SHALLOW_BLUE, lab_sh), (g_dp, DEEP_CRIMSON, lab_dp)]:
            s_obs = sub[(sub["source"] == "observed") & (sub["gene"] == g_name)].sort_values("quintile")["mean_expr"].to_numpy()
            s_dyn = sub[(sub["source"] == "dynast_cell") & (sub["gene"] == g_name)].sort_values("quintile")["mean_expr"].to_numpy()

            def norm01(v: np.ndarray) -> np.ndarray:
                rng = float(np.ptp(v))
                if rng < 1e-4:
                    return np.full_like(v, 0.5)
                return (v - float(v.min())) / rng

            xo_s, _ = local_linear_smooth(x_q, norm01(s_obs), bandwidth=0.85, x_eval=np.linspace(1, 5, 60))
            _, yo_dyn = local_linear_smooth(x_q, norm01(s_dyn), bandwidth=0.85, x_eval=np.linspace(1, 5, 60))

            ax.plot(xo_s, yo_dyn, color=col, lw=2.2, ls="-", label=g_lab, zorder=4)
            ax.plot(x_q, norm01(s_obs), color=col, lw=1.25, ls="--", marker="o", markersize=4.4, alpha=0.84, zorder=3)

        ax.set_xlim(0.82, 5.18)
        ax.set_ylim(-0.08, 1.15)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xticks([1, 2, 3, 4, 5])
        if idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels(["Q1\n(Shallow)", "Q2", "Q3", "Q4", "Q5\n(Deep)"], fontsize=8.6)
        if idx == 1:
            ax.set_ylabel("Scaled axial profile")
        ax.set_title(t_str, fontsize=9.6, pad=14.5, color=PURE_BLACK)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 0.96),
            ncol=2, fontsize=8.0, columnspacing=1.0, handlelength=1.5, borderaxespad=0.0
        )

    if label:
        add_panel_label(fig, ax_schem, label, dx=-0.020, dy=0.008)
    return ax_schem


def draw_panel_g(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "g") -> plt.Axes:
    """Panel g: 224-gene quantitative validation of sub-compartmental 3D polarity."""
    sub_gs = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs_slot, width_ratios=[1.22, 0.80, 0.80, 0.80], wspace=0.40
    )
    ax_bar = fig.add_subplot(sub_gs[0])

    av = data["axial_val"]
    av_all = av[(av["window"] == "all_gaps") & (av["structure"].isin(["Epi-suprabasal", "Matrix", "Upper_bulge", "IRS"]))].copy()
    order_st = ["Epi-suprabasal", "Matrix", "Upper_bulge", "IRS"]
    y_pos = np.arange(len(order_st))[::-1]

    for idx, st in enumerate(order_st):
        y = y_pos[idx]
        rc = av_all[(av_all["structure"] == st) & (av_all["source"] == "cell_off")]
        rho_c = float(rc["rho"].iloc[0])
        sign_c = float(rc["sign_agree"].iloc[0]) * 100
        ax_bar.barh(y, rho_c, height=0.48, color=WT_TEAL)
        ax_bar.text(rho_c + 0.02, y, f"{rho_c:.2f} ({sign_c:.0f}%)", va="center", ha="left", fontsize=8.2, fontweight="bold", color=WT_TEAL)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([SHORT_DOM[s] for s in order_st], fontsize=9.0, color=PURE_BLACK)
    ax_bar.set_xlim(0, 1.54)
    ax_bar.set_xticks([0.0, 0.5, 1.0])
    ax_bar.set_xlabel("224-gene axial polarity ρ\n(vs unseen WT follicles)")
    ax_bar.set_title("224-gene polarity\nvalidation", fontsize=9.8, pad=10, color=PURE_BLACK)

    ax_df = data["axial_224"]
    gene_cols = [c for c in ax_df.columns if c not in ("source", "window", "structure", "n_hf", "n_mice")]
    sub = ax_df[ax_df["window"] == "all_gaps"].melt(
        id_vars=["source", "structure"], value_vars=gene_cols, var_name="gene", value_name="val"
    )

    conveyor_specs = [
        ("Upper_bulge", "Upper bulge\n(156 unseen HFs)", ["Krt15", "Col17a1", "Tgfb1", "Ptn", "Lhx2", "Aqp3"], 0.40),
        ("Matrix", "Matrix\n(157 unseen HFs)", ["Krt15", "Col17a1", "Dmkn", "Rrm2", "Ptn", "Shh"], 0.40),
        ("IRS", "IRS conveyor\n(56 unseen HFs)", ["Krt27", "Krt71", "Tchh", "Gata3", "Krt28", "Ccnd2"], 1.00),
    ]
    for k, (st, title_str, g_list, vlim) in enumerate(conveyor_specs):
        ax_h = fig.add_subplot(sub_gs[k + 1])
        st_sub = sub[(sub["structure"] == st) & (sub["gene"].isin(g_list))]
        piv = st_sub.pivot_table(index="gene", columns="source", values="val").reindex(index=g_list, columns=["observed", "cell_off"])
        arr = piv.to_numpy(dtype=float)
        ax_h.imshow(arr, aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        for r_i in range(arr.shape[0]):
            for c_i in range(arr.shape[1]):
                val = arr[r_i, c_i]
                if np.isfinite(val):
                    txt_col = "white" if abs(val) > 0.56 * vlim else PURE_BLACK
                    ax_h.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=8.1, fontweight="bold" if abs(val) > 0.56 * vlim else "normal", color=txt_col)
        ax_h.axhline(2.5, color="white", lw=1.6)
        ax_h.set_yticks(np.arange(len(g_list)))
        ax_h.set_yticklabels(g_list, fontsize=8.7, fontstyle="italic", color=PURE_BLACK)
        ax_h.tick_params(axis="y", pad=2.2)
        ax_h.set_xticks([0, 1])
        ax_h.set_xticklabels(["Unseen", "DynaST"], fontsize=8.7, color=PURE_BLACK)
        ax_h.set_title(title_str, fontsize=9.5, pad=8, color=PURE_BLACK)
        for sp in ax_h.spines.values():
            sp.set_visible(False)

    if label:
        add_panel_label(fig, ax_bar, label, dx=-0.024, dy=0.010)
    return ax_bar


def draw_panel_h(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "h") -> plt.Axes:
    """Panel h: forecasting unseen Foxn1-KO divergence across 816 strict 3v3 events in G1-G3."""
    ax = fig.add_subplot(gs_slot)
    g_all = data["genotype_all"]
    sep = g_all[
        (g_all["gap_mice_WT"] == 3)
        & (g_all["gap_mice_KO"] == 3)
        & (g_all["strict_gap_separation"] == 1)
        & (g_all["structure"] != "all")
        & (g_all["window"].isin(["G1", "G2", "G3"]))
    ].dropna(subset=["observed_delta", "cell_off_delta"]).copy()

    win_cols = {"G1": "#446F9C", "G2": WT_TEAL, "G3": KO_RED}
    ax.axhline(0, color="#9BA8B3", lw=0.85, ls="--", zorder=1)
    ax.axvline(0, color="#9BA8B3", lw=0.85, ls="--", zorder=1)
    ax.plot([-1.0, 1.5], [-1.0, 1.5], color="#5B6773", lw=0.9, ls=":", zorder=1)

    for w in ["G1", "G2", "G3"]:
        sw = sep[sep["window"] == w]
        rho_w = spearmanr(sw["observed_delta"], sw["cell_off_delta"])[0]
        agree_w = (np.sign(sw["observed_delta"]) == np.sign(sw["cell_off_delta"])).mean() * 100
        ax.scatter(
            sw["observed_delta"], sw["cell_off_delta"],
            color=win_cols[w], s=21, alpha=0.76, edgecolors="none",
            label=f"{w} (n={len(sw)}, ρ={rho_w:.2f}, {agree_w:.0f}%)", zorder=3
        )

    highlights = [
        ("G2", "Hairshaft", "Krt27", "Shaft Krt27", (-0.18, 0.27, "right")),
        ("G3", "Hairshaft", "Aqp3", "Shaft Aqp3", (0.17, -0.19, "left")),
        ("G3", "Hairshaft", "Jag1", "Shaft Jag1", (-0.18, 0.36, "right")),
        ("G2", "Hairshaft", "Sox9", "Shaft Sox9", (-0.28, 0.17, "right")),
        ("G3", "Hairshaft", "S100a3", "Shaft S100a3", (0.16, -0.06, "left")),
        ("G3", "mCP", "Cxcl14", "mCP Cxcl14", (0.18, -0.23, "left")),
        ("G3", "Lower_fibroblast", "Fabp4", "FB Fabp4", (-0.18, 0.23, "right")),
        ("G2", "Lower_fibroblast", "Col3a1", "FB Col3a1 (G2)", (0.14, -0.22, "left")),
        ("G1", "Lower_fibroblast", "Col3a1", "FB Col3a1 (G1)", (-0.22, -0.04, "right")),
    ]
    for w, st, g, txt, (dx, dy, ha_al) in highlights:
        row = sep[(sep["window"] == w) & (sep["structure"] == st) & (sep["gene"] == g)]
        if len(row):
            x0 = float(row["observed_delta"].iloc[0])
            y0 = float(row["cell_off_delta"].iloc[0])
            ax.scatter([x0], [y0], color=win_cols[w], s=44, edgecolors=PURE_BLACK, linewidths=0.9, zorder=5)
            ax.annotate(
                txt,
                xy=(x0, y0),
                xytext=(x0 + dx, y0 + dy),
                fontsize=8.0,
                fontweight="bold",
                color=PURE_BLACK,
                ha=ha_al,
                va="center",
                arrowprops=dict(arrowstyle="-", color=PURE_BLACK, lw=0.65, shrinkA=0, shrinkB=2),
                zorder=6,
            )

    ax.set_xlim(-0.98, 1.72)
    ax.set_ylim(-1.12, 1.62)
    ax.set_xlabel("Unseen held-out KO − WT (log1p CP100)")
    ax.set_ylabel("DynaST predicted KO − WT")
    ax.legend(loc="upper left", fontsize=8.2, handletextpad=0.22, labelspacing=0.26)

    if label:
        add_panel_label(fig, ax, label, dx=-0.032, dy=0.006)
    return ax


def draw_panel_i(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "i") -> plt.Axes:
    """Panel i: S0 anchor baseline subtraction (DeltaDelta = Delta_gap - Delta_S0)."""
    ax = fig.add_subplot(gs_slot)
    g_all = data["genotype_all"]

    items = [
        ("G3", "Lower_fibroblast", "Col3a1", "Lower FB · Col3a1 (G3)"),
        ("G3", "Lower_fibroblast", "Col1a2", "Lower FB · Col1a2 (G3)"),
        ("G3", "Lower_fibroblast", "Fabp4", "Lower FB · Fabp4 (G3)"),
        ("G3", "Lower_fibroblast", "Scd1", "Lower FB · Scd1 (G3)"),
        ("G2", "Lower_fibroblast", "Aqp3", "Lower FB · Aqp3 (G2)"),
        ("G3", "Matrix", "Notch1", "Matrix · Notch1 (G3)"),
        ("G2", "Matrix", "Dkk1", "Matrix · Dkk1 (G2)"),
        ("G2", "Hairshaft", "Krt27", "Hair shaft · Krt27* (G2)"),
        ("G3", "Hairshaft", "S100a3", "Hair shaft · S100a3* (G3)"),
    ]
    y_pos = np.arange(len(items))[::-1]
    ax.axvline(0.0, color="#6E7B87", lw=0.95, ls="--", zorder=1)
    ax.axhline(1.5, color="#CFD8DE", lw=0.9, ls="-", zorder=1)

    for idx, (win, st, gene, _) in enumerate(items):
        y = y_pos[idx]
        row = g_all[(g_all["window"] == win) & (g_all["structure"] == st) & (g_all["gene"] == gene)]
        if not len(row):
            continue
        r = row.iloc[0]
        obs_s0 = r["observed_s0"]
        obs_gap = r["observed_delta"]
        obs_dd = r["observed_dd"]
        mod_dd = r["cell_off_dd"]
        mod_gap = r["cell_off_delta"]

        if pd.notna(obs_s0) and pd.notna(obs_dd):
            ax.plot([obs_s0, obs_gap], [y, y], color="#B8C3CC", lw=1.8, zorder=2)
            ax.scatter([obs_s0], [y], color="#63707C", marker="s", s=36, zorder=3, label="S0 baseline Δ" if idx == 0 else "")
            ax.scatter([obs_gap], [y], color=ACCENT_GOLD, marker="o", s=38, zorder=4, label="Unseen gap Δ" if idx == 0 else "")
            ax.scatter([obs_dd], [y], color=KO_RED, marker="D", s=40, zorder=5, label="Unseen ΔΔ (gap − S0)" if idx == 0 else "")
            if pd.notna(mod_dd):
                ax.scatter([mod_dd], [y], facecolors="none", edgecolors=WT_TEAL, marker="o", s=64, linewidths=1.5, zorder=6, label="DynaST ΔΔ / gap*" if idx == 0 else "")
        else:
            ax.scatter([obs_gap], [y], color=ACCENT_GOLD, marker="o", s=40, zorder=4)
            if pd.notna(mod_gap):
                ax.scatter([mod_gap], [y], facecolors="none", edgecolors=WT_TEAL, marker="o", s=64, linewidths=1.5, zorder=6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[3] for it in items], fontsize=8.6, color=PURE_BLACK)
    ax.set_xlim(-1.48, 2.12)
    ax.set_xlabel("KO − WT contrast (log1p CP100)")
    ax.text(0.98, 0.03, "*Absent at S0 (raw gap Δ)", transform=ax.transAxes, ha="right", fontsize=7.9, color=PURE_BLACK)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=8.0, handletextpad=0.22, labelspacing=0.25)

    if label:
        add_panel_label(fig, ax, label, dx=-0.032, dy=0.006)
    return ax


def draw_cartoon_mechanism_panel(ax: plt.Axes, group_idx: int) -> None:
    titles = [
        "Mechanism I: Lineage-boundary blurring (G2)",
        "Mechanism II: Transitional precursor arrest (G2–G3)",
        "Mechanism III: Wave IV cornification failure (G2–G4)",
    ]
    vec.draw_style_c(ax, group_idx)
    ax.set_title(titles[group_idx], fontsize=9.5, fontweight="bold", pad=5, color=PURE_BLACK)


def draw_panel_j(fig: plt.Figure, gs_slot: gridspec.SubplotSpec, data: dict, label: str | None = "j") -> plt.Axes:
    """Panel j: Three-group nascent Hairshaft trajectories paired with multi-scale hair-follicle schematics."""
    outer_g = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_slot, height_ratios=[0.075, 1.0], hspace=0.10
    )
    ax_leg_top = fig.add_subplot(outer_g[0])
    ax_leg_top.axis("off")
    h_leg = [
        Line2D([0], [0], color=WT_TEAL, lw=2.3, label="WT DynaST trajectory"),
        Line2D([0], [0], color=KO_RED, lw=2.3, label="Foxn1-KO DynaST trajectory"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=PURE_BLACK, markeredgecolor=PURE_BLACK, markersize=5.4, label="Unseen mouse mean (G2–G4)"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=PURE_BLACK, markersize=5.4, label="Anchor mouse mean (S2–S4)"),
    ]
    ax_leg_top.legend(handles=h_leg, loc="center", ncol=4, fontsize=8.5, columnspacing=1.0, handlelength=1.6)

    rows_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer_g[1], hspace=0.40)
    traj = data["genotype_traj"]
    traj_off = traj[traj["source"] == "cell_off"].copy()
    traj_off["terminal_prog"] = traj_off[["S100a3", "Krtap7-1", "Krtap8-1", "Krtap11-1"]].mean(axis=1)

    em = data["expr_mouse"]
    em_obs = em[em["source"] == "observed"].copy()
    em_obs["terminal_prog"] = em_obs[["S100a3", "Krtap7-1", "Krtap8-1", "Krtap11-1"]].mean(axis=1)
    win_centers = {
        "S0": 0.105, "G1": 0.215, "S1": 0.315, "G2": 0.435,
        "S2": 0.560, "G3": 0.660, "S3": 0.760, "G4": 0.825, "S4": 0.890
    }
    jitter_map = {"WT1": -0.010, "WT2": 0.0, "WT3": 0.010, "KO1": -0.010, "KO2": 0.0, "KO3": 0.010}

    grouped_specs = [
        [
            ("Hairshaft", "Krt27", "Group I · Hair shaft Krt27"),
            ("Hairshaft", "Sox9", "Group I · Hair shaft Sox9"),
        ],
        [
            ("Hairshaft", "Jag1", "Group II · Hair shaft Jag1"),
            ("Hairshaft", "Aqp3", "Group II · Hair shaft Aqp3"),
        ],
        [
            ("Hairshaft", "S100a3", "Group III · Hair shaft S100a3"),
            ("Hairshaft", "terminal_prog", "Group III · Terminal 4-gene program"),
        ],
    ]

    for g_idx, pair_list in enumerate(grouped_specs):
        r_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=rows_gs[g_idx], width_ratios=[0.90, 0.90, 1.46], wspace=0.22)
        for p_idx, (st, col, title_s) in enumerate(pair_list):
            ax = fig.add_subplot(r_gs[p_idx])
            shade_gaps(ax)
            ymax_val = 0.0
            for grp, c in [("WT", WT_TEAL), ("KO", KO_RED)]:
                t_sub = traj_off[(traj_off["structure"] == st) & (traj_off["group"] == grp)].sort_values("pt")
                if len(t_sub):
                    xs, ys = local_linear_smooth(t_sub["pt"].to_numpy(), t_sub[col].to_numpy(), bandwidth=0.055)
                    ax.plot(xs, ys, color=c, lw=2.2, zorder=4)
                    ymax_val = max(ymax_val, float(ys.max()))

                m_sub = em_obs[(em_obs["structure"] == st) & (em_obs["group"] == grp)].dropna(subset=[col])
                for _, r in m_sub.iterrows():
                    w = str(r["window"])
                    if w not in win_centers:
                        continue
                    x = win_centers[w] + jitter_map.get(str(r["mouse"]), 0.0)
                    yv = float(r[col])
                    ymax_val = max(ymax_val, yv)
                    is_gap = w.startswith("G")
                    ax.scatter(
                        [x], [yv],
                        facecolors=c if is_gap else "white",
                        edgecolors=c,
                        s=25 if is_gap else 23,
                        linewidths=1.0,
                        alpha=0.94,
                        zorder=5 if is_gap else 3,
                    )

            ax.set_xlim(0.32, 0.92)
            ax.set_ylim(bottom=-0.04 * max(ymax_val, 0.5), top=max(ymax_val * 1.15, 0.3))
            ax.set_title(title_s, fontsize=9.5, pad=5, color=PURE_BLACK)
            if g_idx == 2:
                ax.set_xlabel("Pseudotime")
            if p_idx == 0:
                ax.set_ylabel("Expression\n(log1p CP100)")

        ax_mech = fig.add_subplot(r_gs[2])
        draw_cartoon_mechanism_panel(ax_mech, g_idx)

    if label:
        add_panel_label(fig, ax_leg_top, label, dx=-0.022, dy=-0.002)
    return ax_leg_top


def generate_main_figure(data: dict) -> dict[str, list[str]]:
    for pat in ("Fig5_*.*",):
        for old_f in FIG_DIR.glob(pat):
            old_f.unlink()

    outputs = {}
    fig = plt.figure(figsize=(19.8, 26.2), dpi=350)
    root_gs = gridspec.GridSpec(
        3, 1, figure=fig, height_ratios=[1.10, 1.92, 1.94], hspace=0.23
    )

    # Top Band: Panels a, b, c
    draw_top_band_abc(fig, root_gs[0], data, labels=("a", "b", "c"))

    # Middle Band: Left = Panels d (top) & e (bottom); Right = Panels f (top) & g (bottom)
    band2_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=root_gs[1], width_ratios=[0.88, 1.28], wspace=0.22
    )
    draw_panels_de(fig, band2_gs[0], data, labels=("d", "e"))

    rfg_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=band2_gs[1], height_ratios=[1.22, 0.96], hspace=0.36
    )
    draw_panel_f(fig, rfg_gs[0], data, label="f")
    draw_panel_g(fig, rfg_gs[1], data, label="g")

    # Bottom Band: Left = Panels h (top) & i (bottom); Right = Panel j
    band3_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=root_gs[2], width_ratios=[0.74, 1.42], wspace=0.22
    )
    lhi_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=band3_gs[0], height_ratios=[1.02, 1.00], hspace=0.32
    )
    draw_panel_h(fig, lhi_gs[0], data, label="h")
    draw_panel_i(fig, lhi_gs[1], data, label="i")

    draw_panel_j(fig, band3_gs[1], data, label="j")

    outputs["Fig5_main_hair_follicle"] = save_pub_fig(fig, "Fig5_main_hair_follicle", dpi=350)
    return outputs


def generate_individual_panels(data: dict) -> dict[str, list[str]]:
    """Export each of the 10 sub-panels (a-j) as standalone high-res PNG/PDF/SVG files for flexible manual layout."""
    panel_specs = [
        ("01_Fig5a_4d_sparse_anchor_reconstruction", (13.8, 5.6), draw_panel_a),
        ("02_Fig5b_g3_radial_axial_map",             (3.8, 5.3),  draw_panel_b),
        ("03_Fig5c_concentric_radial_order",         (3.6, 5.3),  draw_panel_c),
        ("04_Fig5d_four_wave_waterfall",             (8.2, 5.4),  draw_panel_d),
        ("05_Fig5e_temporal_centroid_scatter",       (7.6, 4.9),  draw_panel_e),
        ("06_Fig5f_conveyor_spatial_mechanism",      (11.6, 5.5), draw_panel_f),
        ("07_Fig5g_intracompartment_polarity_validation", (11.6, 4.4), draw_panel_g),
        ("08_Fig5h_unseen_ko_forecast",              (6.9, 5.1),  draw_panel_h),
        ("09_Fig5i_baseline_subtraction_dd",         (6.9, 5.0),  draw_panel_i),
        ("10_Fig5j_nascent_shaft_mechanisms",        (12.9, 10.1), draw_panel_j),
    ]
    out: dict[str, list[str]] = {}
    for stem, fsize, draw_fn in panel_specs:
        fig_p = plt.figure(figsize=fsize, dpi=350)
        gs_p = gridspec.GridSpec(1, 1, figure=fig_p)
        draw_fn(fig_p, gs_p[0], data, label=None)
        out[stem] = save_pub_fig(fig_p, stem, dpi=350)
    return out


def main() -> None:
    set_pub_style()
    data = load_all_data()
    print("Rendering Main Figure 5 (a-j, v5 larger black typography)...", flush=True)
    outputs = generate_main_figure(data)
    print("Rendering standalone panels 01_Fig5a..10_Fig5j...", flush=True)
    outputs.update(generate_individual_panels(data))
    manifest = {
        "run": RUN_OUT,
        "revision": "v5_10panel_a_to_j_large_pure_black_typography",
        "upstream_seal_sha256": story_design.SEAL,
        "figures": outputs,
    }
    (OUT_DIR / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done! Main Figure 5 and 10 standalone panels saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
