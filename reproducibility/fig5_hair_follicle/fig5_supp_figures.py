#!/usr/bin/env python3
"""Generate streamlined Supplementary Figures 12-16 (v5) for 4D hair follicle organogenesis.

Revision v5 (2026-12-20):
- SuppFig12 (Morphology & 3D Landmarks): Adds organ-normalized relative error (% of follicle length Q98(Z))
  alongside absolute MAE (um) in Panel c, and annotates the single isolated G4 KO follicle (n = 1) in the
  right-hand downward axial growth plot.
- SuppFig13 (224-gene sub-compartmental axial polarity & 20-um slab radial audit): Larger pure-black text.
- SuppFig14 (Complete 224-gene continuous developmental cascade): Removes former panels b and c.
- SuppFig15 (Per-mouse cohort support, strict 3v3 census & inclusion-threshold sensitivity): Larger pure-black text.
- SuppFig16 (Single-cell G3 Jag1/Aqp3 co-detection [a] & extended continuous trajectories [b]): Removes former panel a.
- Former SuppFig17 (length/speed/coupling audit) is removed per manuscript revision.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig5_main_figures as core


def draw_supp12(data: dict) -> list[str]:
    """Supplementary Fig. 12: 4D continuous morphological reconstruction in WT & Foxn1-KO and unseen 3D landmark MAE + relative error."""
    fig = plt.figure(figsize=(18.4, 15.0), dpi=320)
    gs = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.02, 1.02, 0.94], hspace=0.28)

    atlas = data["atlas"]
    bounds = atlas["bounds"]
    palette = atlas["colors"]
    grid = [round(float(x), 2) for x in atlas["grid"]]
    key_pts = [
        (0.10, "S0", False), (0.20, "G1", True), (0.31, "S1", False), (0.40, "G2", True),
        (0.46, "G2", True), (0.56, "S2", False), (0.65, "G3", True), (0.70, "G3", True),
        (0.76, "S3", False), (0.83, "G4", True), (0.89, "S4", False),
    ]

    for block_idx, (grp_key, case_key, grp_label, grp_col, p_let) in enumerate([
        ("WT", "WT_independent_cell", "Wild-type (WT)", core.WT_TEAL, "a"),
        ("KO", "KO_independent_cell", "Foxn1-deficient (KO)", core.KO_RED, "b"),
    ]):
        frames = atlas["cases"][case_key]["frames"]
        obs_frames = atlas["observed"][grp_key]
        sub_gs = gridspec.GridSpecFromSubplotSpec(2, len(key_pts), subplot_spec=gs[block_idx], hspace=0.06, wspace=0.03)
        first_ax = None
        for c_i, (pt_v, w_tag, unseen) in enumerate(key_pts):
            f_i = grid.index(round(pt_v, 2))
            tint = "#F3F9F8" if unseen else None
            ax_dyn = fig.add_subplot(sub_gs[0, c_i])
            ax_obs = fig.add_subplot(sub_gs[1, c_i])
            if first_ax is None:
                first_ax = ax_dyn

            xyz_m, dom_m = core.unpack_cloud(frames[f_i], "off")
            xyz_o, dom_o = core.unpack_cloud(obs_frames[f_i], "xyz")
            core.draw_follicle_tile(ax_dyn, xyz_m, dom_m, bounds, palette, dot_size=2.6, show_scalebar=(c_i == 0), bg_tint=tint)
            core.draw_follicle_tile(ax_obs, xyz_o, dom_o, bounds, palette, dot_size=2.6, show_scalebar=False, bg_tint=tint)
            ax_dyn.set_title(f"{w_tag} ({pt_v:.2f})", fontsize=8.8, fontweight="bold", color=core.WT_TEAL if unseen else core.PURE_BLACK, pad=2)
            if c_i == 0:
                ax_dyn.text(-80, 0, f"{grp_label}\nDynaST", ha="right", va="center", fontsize=8.8, fontweight="bold", color=grp_col)
                ax_obs.text(-80, 0, f"{grp_label}\n3DEEP-HybISS", ha="right", va="center", fontsize=8.6, fontweight="bold", color=core.PURE_BLACK)
        if first_ax is not None:
            core.add_panel_label(fig, first_ax, p_let, dx=-0.052, dy=0.015)

    # Panel c: Left = Absolute MAE (um), Middle = Relative error (% of follicle length Q98(Z)), Right = Downward growth with G4 n=1 KO note
    bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], width_ratios=[1.05, 0.96, 1.24], wspace=0.28)
    ax_c1 = fig.add_subplot(bot[0])
    ax_c_rel = fig.add_subplot(bot[1])
    ax_c2 = fig.add_subplot(bot[2])

    ag = data["ablation_geom"]
    ag_sub = ag[(ag["variant"] == "independent_cell") & (ag["gap"] == "all") & (ag["reference"] == "cap64")].copy()
    hg = data["hidden_geom_hf"]
    hg_sub = hg[(hg["variant"] == "independent_cell") & (hg["reference"] == "cap64")].copy()
    hg_sub["abs_err"] = (hg_sub["prediction_off"] - hg_sub["measured"]).abs()
    depth_lookup = hg_sub[hg_sub["metric"] == "depth_q98"].set_index(["group", "hf"])["measured"].to_dict()
    hg_sub["hf_len"] = [depth_lookup.get((r.group, r.hf), np.nan) for _, r in hg_sub.iterrows()]
    hg_sub["rel_len_pct"] = hg_sub["abs_err"] / hg_sub["hf_len"] * 100.0

    metrics_order = [
        ("depth_q98", "Axial depth Q98(Z)"),
        ("irs_q05", "IRS shallow end Q05(Z)"),
        ("dp_matrix", "DC/DP–Matrix distance"),
        ("radius_q90", "Cross-section radius Q90(r)"),
    ]
    ym = np.arange(len(metrics_order))[::-1]
    for idx, (m_key, _) in enumerate(metrics_order):
        for grp, dy, col in [("WT", 0.16, core.WT_TEAL), ("KO", -0.16, core.KO_RED)]:
            row = ag_sub[(ag_sub["metric"] == m_key) & (ag_sub["group"] == grp)]
            df_m = hg_sub[(hg_sub["metric"] == m_key) & (hg_sub["group"] == grp)].dropna(subset=["measured", "prediction_off", "rel_len_pct"])
            if len(row) and len(df_m):
                mae = float(row["mae_off"].iloc[0])
                nhf = int(row["hf"].iloc[0])
                rel_pct = float(df_m.groupby("mouse")["rel_len_pct"].mean().mean())

                ax_c1.barh(ym[idx] + dy, mae, height=0.28, color=col, alpha=0.90, label=f"{grp} unseen follicles" if idx == 0 else "")
                ax_c1.text(mae + 0.8, ym[idx] + dy, f"{mae:.1f} µm (n={nhf})", va="center", ha="left", fontsize=8.3, fontweight="bold", color=col)

                ax_c_rel.barh(ym[idx] + dy, rel_pct, height=0.28, color=col, alpha=0.90)
                ax_c_rel.text(rel_pct + 0.45, ym[idx] + dy, f"{rel_pct:.1f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color=col)

    ax_c1.set_yticks(ym)
    ax_c1.set_yticklabels([m[1] for m in metrics_order], fontsize=9.2, color=core.PURE_BLACK)
    ax_c1.set_xlim(0, 56)
    ax_c1.set_xlabel("Held-out 3D landmark MAE (µm)")
    ax_c1.set_title("Absolute 3D landmark error", fontsize=10.2)
    ax_c1.legend(loc="lower right", fontsize=8.4)

    ax_c_rel.set_yticks(ym)
    ax_c_rel.set_yticklabels([])
    ax_c_rel.set_xlim(0, 29.5)
    ax_c_rel.set_xlabel("Relative error (% of follicle length)")
    ax_c_rel.set_title("Organ-normalized relative error", fontsize=10.2)

    hg_d = hg_sub[hg_sub["metric"] == "depth_q98"].dropna(subset=["measured", "prediction_off"]).copy()
    gaps = ["G1", "G2", "G3", "G4"]
    xg = np.arange(len(gaps))
    ko_g4_obs = None
    for grp, col, dx in [("WT", core.WT_TEAL, -0.04), ("KO", core.KO_RED, 0.04)]:
        sub_g = hg_d[hg_d["group"] == grp]
        by_m = sub_g.groupby(["gap", "mouse"])[["measured", "prediction_off"]].mean().reset_index()
        by_w = by_m.groupby("gap")[["measured", "prediction_off"]].mean().reindex(gaps)
        ax_c2.plot(xg + dx, by_w["measured"], marker="o", markersize=6.2, lw=1.8, ls="--", color=col, alpha=0.84, label=f"{grp} unseen 3DEEP-HybISS")
        ax_c2.plot(xg + dx, by_w["prediction_off"], marker="^", markersize=6.6, lw=2.2, ls="-", color=col, label=f"{grp} DynaST")
        if grp == "KO":
            ko_g4_obs = float(by_w.loc["G4", "measured"])

    if ko_g4_obs is not None:
        ax_c2.annotate(
            "Single isolated\nKO follicle (n = 1)",
            xy=(3.04, ko_g4_obs),
            xytext=(2.18, ko_g4_obs - 88),
            fontsize=8.3,
            fontweight="bold",
            color=core.KO_RED,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color=core.KO_RED, lw=1.1, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF6F4", edgecolor=core.KO_RED, lw=0.85),
            zorder=8,
        )

    ax_c2.set_xticks(xg)
    ax_c2.set_xticklabels([
        "Unseen G1\n(54 WT, 68 KO)",
        "Unseen G2\n(67 WT, 56 KO)",
        "Unseen G3\n(29 WT, 23 KO)",
        "Unseen G4\n(8 WT, 1 KO)",
    ], fontsize=8.4)
    ax_c2.set_ylabel("Mean follicle depth Q98(Z) (µm)")
    ax_c2.set_title("Downward axial growth across withheld windows", fontsize=10.2)
    ax_c2.legend(loc="upper left", fontsize=8.1, ncol=2, columnspacing=0.8)

    core.add_panel_label(fig, ax_c1, "c", dx=-0.032, dy=0.015)

    return core.save_pub_fig(fig, "SuppFig12_4d_morphology_landmark_validation", dpi=320)


def draw_supp13(data: dict) -> list[str]:
    """Supplementary Fig. 13: All-compartment 224-gene axial polarity validation and 20-um slab radial audit."""
    fig = plt.figure(figsize=(17.2, 11.0), dpi=320)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.30], height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    av = data["axial_val"]
    av_all = av[av["window"] == "all_gaps"].copy()
    epi_order = ["Epi-suprabasal", "Matrix", "Upper_bulge", "IRS", "uHF-basal", "ORS", "Lower_bulge", "uHF-supra", "Hairshaft", "mCP"]
    mat = np.full((len(epi_order), 1), np.nan)
    for r_i, st in enumerate(epi_order):
        row = av_all[(av_all["structure"] == st) & (av_all["source"] == "cell_off")]
        if len(row) and pd.notna(row["rho"].iloc[0]):
            mat[r_i, 0] = float(row["rho"].iloc[0])

    masked = np.ma.masked_invalid(mat)
    cmap_a = plt.cm.RdBu_r.copy()
    cmap_a.set_bad("#EAEEF0")
    ax_a.imshow(masked, aspect="auto", cmap=cmap_a, vmin=-1.0, vmax=1.0)
    for r_i in range(mat.shape[0]):
        v = mat[r_i, 0]
        if np.isfinite(v):
            col = "white" if abs(v) > 0.55 else core.PURE_BLACK
            ax_a.text(0, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        else:
            ax_a.text(0, r_i, "—", ha="center", va="center", fontsize=8.6, color=core.PURE_BLACK)
    ax_a.set_yticks(np.arange(len(epi_order)))
    ax_a.set_yticklabels([core.SHORT_DOM.get(s, s) for s in epi_order], fontsize=9.0)
    ax_a.set_xticks([0])
    ax_a.set_xticklabels(["DynaST"], fontsize=9.4)
    ax_a.set_title("224-gene axial polarity Spearman ρ (all unseen gaps)", fontsize=10.2, pad=8)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    b_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[:, 1], hspace=0.38, wspace=0.30)
    ax_df = data["axial_224"]
    gene_cols = [c for c in ax_df.columns if c not in ("source", "window", "structure", "n_hf", "n_mice")]
    sub = ax_df[ax_df["window"] == "all_gaps"].melt(
        id_vars=["source", "structure"], value_vars=gene_cols, var_name="gene", value_name="val"
    )
    piv = sub.pivot_table(index=["structure", "gene"], columns="source", values="val").reset_index()

    sc_specs = [
        ("Epi-suprabasal", "Epi-suprabasal (ρ = 0.931)", {
            "Krt15": (-0.28, 0.14, "right"), "Krt10": (0.18, -0.14, "left"), "Col17a1": (-0.25, 0.22, "right"),
            "Notch1": (-0.24, 0.14, "right"), "Ugcg": (0.22, -0.14, "left"), "Klk7": (0.24, -0.10, "left"), "Krt23": (0.24, 0.12, "left"),
        }),
        ("Matrix", "Matrix (ρ = 0.834)", {
            "Mt1": (-0.16, 0.08, "right"), "Shh": (0.16, -0.15, "left"), "Lhx2": (-0.16, 0.25, "right"),
            "Ptn": (-0.24, 0.03, "right"), "Rrm2": (0.18, 0.06, "left"), "Col17a1": (0.18, -0.15, "left"), "Dmkn": (0.20, -0.04, "left"),
        }),
        ("Upper_bulge", "Upper bulge (ρ = 0.811)", {
            "Aqp3": (-0.08, 0.05, "right"), "Ptn": (-0.12, 0.07, "right"), "Lhx2": (-0.12, -0.02, "right"),
            "Krt17": (-0.06, 0.10, "center"), "Col17a1": (0.11, 0.04, "left"), "Tgfb1": (0.12, -0.04, "left"), "Krt15": (0.10, -0.05, "left"),
        }),
        ("IRS", "IRS (ρ = 0.656)", {
            "Hmgb2": (-0.24, 0.16, "right"), "Mt1": (0.18, 0.14, "left"), "Ccnd2": (0.22, -0.10, "left"),
            "Gata3": (-0.24, 0.12, "right"), "Tchh": (0.22, -0.10, "left"), "Krt71": (0.22, 0.12, "left"), "Krt27": (0.22, 0.10, "left"),
        }),
    ]
    first_b = None
    for idx, (st, t_str, ann_map) in enumerate(sc_specs):
        ax_s = fig.add_subplot(b_gs[idx // 2, idx % 2])
        if first_b is None:
            first_b = ax_s
        ps = piv[piv["structure"] == st].dropna(subset=["observed", "cell_off"])
        lim = max(float(ps[["observed", "cell_off"]].abs().max().max()) * 1.20, 0.36)
        ax_s.axhline(0, color="#B8C4CC", lw=0.8)
        ax_s.axvline(0, color="#B8C4CC", lw=0.8)
        ax_s.plot([-lim, lim], [-lim, lim], color="#55626E", lw=0.9, ls="--")
        ax_s.scatter(ps["observed"], ps["cell_off"], color=core.WT_TEAL, s=18, alpha=0.65, edgecolors="none")
        for g, (dx, dy, ha_al) in ann_map.items():
            rg = ps[ps["gene"] == g]
            if len(rg):
                x0, y0 = float(rg["observed"].iloc[0]), float(rg["cell_off"].iloc[0])
                ax_s.scatter([x0], [y0], color=core.KO_RED, s=32, zorder=5)
                ax_s.annotate(
                    g, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                    fontsize=8.0, fontstyle="italic", fontweight="bold", color=core.PURE_BLACK,
                    ha=ha_al, va="center",
                    arrowprops=dict(arrowstyle="-", color=core.PURE_BLACK, lw=0.6, shrinkA=0, shrinkB=2),
                )
        ax_s.set_xlim(-lim, lim)
        ax_s.set_ylim(-lim, lim)
        ax_s.set_title(t_str, fontsize=9.8)
        if idx // 2 == 1:
            ax_s.set_xlabel("Unseen deep − shallow gradient")
        if idx % 2 == 0:
            ax_s.set_ylabel("DynaST single-cell gradient")

    ax_c = fig.add_subplot(gs[1, 0])
    slab = data["radial_slab"]
    slab_s = slab[(slab["min_cells_per_layer"] == 1) & (slab["scope"] == "deep_half") & (slab["axis"] == "registered")].copy()
    comps = [
        ("Hairshaft < IRS", "Hair shaft < IRS"),
        ("IRS < mCP", "IRS < mCP"),
        ("mCP < ORS", "mCP < ORS"),
        ("ORS < Lower_fibroblast", "ORS < Lower FB"),
        ("Hairshaft < IRS < mCP < ORS < Lower_fibroblast", "All 5 layers in 1 slab"),
    ]
    cols_c = [("cell_off", "G3", "DynaST\nG3"), ("observed", "G3", "Unseen\nG3"), ("cell_off", "G4", "DynaST\nG4"), ("observed", "G4", "Unseen\nG4")]
    mat_c = np.full((len(comps), len(cols_c)), np.nan)
    nhf_c = np.zeros((len(comps), len(cols_c)), dtype=int)
    for r_i, (ck, _) in enumerate(comps):
        for c_i, (sk, wk, _) in enumerate(cols_c):
            row = slab_s[(slab_s["comparison"] == ck) & (slab_s["source"] == sk) & (slab_s["window"] == wk)]
            if len(row):
                nhf_c[r_i, c_i] = int(row["n_hf"].iloc[0])
                if pd.notna(row["fraction_ordered"].iloc[0]):
                    mat_c[r_i, c_i] = float(row["fraction_ordered"].iloc[0])

    masked_c = np.ma.masked_invalid(mat_c)
    cmap_c = plt.cm.Blues.copy()
    cmap_c.set_bad("#EAEEF0")
    ax_c.imshow(masked_c, aspect="auto", cmap=cmap_c, vmin=0.0, vmax=1.0)
    for r_i in range(mat_c.shape[0]):
        for c_i in range(mat_c.shape[1]):
            v = mat_c[r_i, c_i]
            n_val = nhf_c[r_i, c_i]
            if np.isfinite(v) and n_val > 0:
                col = "white" if v > 0.56 else core.PURE_BLACK
                ax_c.text(c_i, r_i, f"{v*100:.0f}%\n(n={n_val})", ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)
            else:
                ax_c.text(c_i, r_i, f"n={n_val}", ha="center", va="center", fontsize=8.2, color=core.PURE_BLACK)
    ax_c.set_yticks(np.arange(len(comps)))
    ax_c.set_yticklabels([c[1] for c in comps], fontsize=8.8)
    ax_c.set_xticks(np.arange(len(cols_c)))
    ax_c.set_xticklabels([c[2] for c in cols_c], fontsize=8.8)
    ax_c.set_title("Same-follicle 20-µm slab radial ordering & support", fontsize=10.2, pad=8)
    for sp in ax_c.spines.values():
        sp.set_visible(False)

    core.add_panel_label(fig, ax_a, "a", dx=-0.032, dy=0.012)
    if first_b is not None:
        core.add_panel_label(fig, first_b, "b", dx=-0.025, dy=0.012)
    core.add_panel_label(fig, ax_c, "c", dx=-0.032, dy=0.012)

    return core.save_pub_fig(fig, "SuppFig13_intracompartment_polarity_radial_audit", dpi=320)


def draw_supp14(data: dict) -> list[str]:
    """Supplementary Fig. 14: Complete 224-gene continuous 83-frame developmental cascade paired with unseen WT profiles (former b,c removed)."""
    fig = plt.figure(figsize=(12.2, 6.4), dpi=320)
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.55, 0.72], wspace=0.14)
    ax_a1 = fig.add_subplot(gs[0])
    ax_a2 = fig.add_subplot(gs[1])

    wt83 = data["wt_83"]
    wt_off = wt83[wt83["source"] == "cell_off"].sort_values("pt")
    pts = wt_off["pt"].to_numpy()
    dense_grid = np.linspace(float(pts[0]), float(pts[-1]), 165)

    tc = data["timing_centroids"]
    tc_full = tc[(tc["source"] == "cell_off") & (tc["scope"] == "full83") & (tc["mouse"] == "group")].sort_values("t_com")
    gene_order = tc_full["gene"].tolist()

    mat83_s = np.zeros((len(gene_order), len(dense_grid)))
    for i, g in enumerate(gene_order):
        _, ys = core.local_linear_smooth(pts, wt_off[g].to_numpy(), bandwidth=0.032, x_eval=dense_grid)
        mat83_s[i] = (ys - ys.min()) / max(float(np.ptp(ys)), 1e-9)

    ax_a1.imshow(mat83_s, aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=[0.08, 0.90, len(gene_order), 0], interpolation="bilinear")
    ax_a1.set_xlabel("Pseudotime (continuous DynaST trajectory)")
    ax_a1.set_ylabel("All 224 genes (sorted by DynaST temporal centroid)")
    ax_a1.set_title("DynaST continuous 224-gene cascade", fontsize=10.6)

    gl = data["wt_gap_levels"]
    gl_obs = gl[gl["source"] == "observed"].set_index("window").reindex(["G1", "G2", "G3", "G4"])
    mat4 = gl_obs[gene_order].to_numpy().T
    mat4_n = (mat4 - np.nanmin(mat4, axis=1, keepdims=True)) / np.maximum(np.nanmax(mat4, axis=1, keepdims=True) - np.nanmin(mat4, axis=1, keepdims=True), 1e-9)
    im2 = ax_a2.imshow(mat4_n, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax_a2.set_xticks([0, 1, 2, 3])
    ax_a2.set_xticklabels(["G1", "G2", "G3", "G4"])
    ax_a2.set_yticks([])
    ax_a2.set_xlabel("Withheld discovery windows")
    ax_a2.set_title("Unseen WT (4 gaps)", fontsize=10.6)

    cbar = fig.colorbar(im2, ax=ax_a2, fraction=0.060, pad=0.04)
    cbar.set_label("Min–max scaled expression", fontsize=9.6, color=core.PURE_BLACK)
    cbar.ax.tick_params(labelsize=8.8, colors=core.PURE_BLACK)

    return core.save_pub_fig(fig, "SuppFig14_224gene_continuous_cascade", dpi=320)


def draw_supp15(data: dict) -> list[str]:
    """Supplementary Fig. 15: Per-mouse cohort support, strict 3v3 mouse-separation census and shaft inclusion sensitivity."""
    fig = plt.figure(figsize=(17.2, 5.8), dpi=320)
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.25, 0.96, 0.96], wspace=0.30)

    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    cm = data["cohort_by_mouse"]
    wins_all = ["S0", "G1", "S1", "G2", "S2", "G3", "S3", "G4", "S4"]
    mice_all = ["WT1", "WT2", "WT3", "KO1", "KO2", "KO3"]
    piv = cm.pivot_table(index="sample", columns="window", values="n_hf", fill_value=0).reindex(index=mice_all, columns=wins_all, fill_value=0)
    arr = piv.to_numpy(dtype=int)
    ax_a.imshow(arr, aspect="auto", cmap="YlGnBu", vmin=0, vmax=30)
    for r_i in range(arr.shape[0]):
        for c_i in range(arr.shape[1]):
            v = arr[r_i, c_i]
            col = "white" if v >= 18 else core.PURE_BLACK
            ax_a.text(c_i, r_i, str(v), ha="center", va="center", fontsize=8.8, fontweight="bold" if v > 0 else "normal", color=col)
    ax_a.axhline(2.5, color="white", lw=2.0)
    ax_a.set_yticks(np.arange(len(mice_all)))
    ax_a.set_yticklabels(mice_all, fontsize=9.2)
    ax_a.set_xticks(np.arange(len(wins_all)))
    ax_a.set_xticklabels(wins_all, fontsize=9.2)
    ax_a.set_title("Per-mouse follicle census (anchors S & gaps G)", fontsize=10.1)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    ga = data["genotype_all"]
    ga_comp = ga[ga["structure"] != "all"]
    wins_g = ["G1", "G2", "G3", "G4"]
    sup_counts, sep_counts = [], []
    for w in wins_g:
        gw = ga_comp[ga_comp["window"] == w]
        s33 = gw[(gw["gap_mice_WT"] == 3) & (gw["gap_mice_KO"] == 3)]
        sup_counts.append(len(s33))
        sep_counts.append(int((s33["strict_gap_separation"] == 1).sum()))
    xg = np.arange(4)
    ax_b.bar(xg, sup_counts, width=0.55, color="#C8D6DD", label="3 WT + 3 KO mice supported")
    ax_b.bar(xg, sep_counts, width=0.55, color=core.WT_TEAL, label="Zero-overlap mouse ranges")
    for i in range(4):
        ax_b.text(i, sup_counts[i] + 65, f"{sep_counts[i]}/{sup_counts[i]}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=core.PURE_BLACK)
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(wins_g, fontsize=9.4)
    ax_b.set_ylim(0, 4250)
    ax_b.set_ylabel("Compartment × gene contrasts")
    ax_b.set_title("Strict 3 vs 3 mouse-separation census", fontsize=10.1)
    ax_b.legend(loc="upper right", fontsize=8.2)

    ss = data["support_sens"]
    ss_h = ss[(ss["structure"] == "Hairshaft") & (ss["window"].isin(["G2", "G3"]))].copy()
    foc = [("G2", "Krt27"), ("G2", "Sox9"), ("G3", "Jag1"), ("G3", "Aqp3"), ("G3", "S100a3")]
    yc = np.arange(len(foc))[::-1]
    ax_c.axvline(0.0, color="#6C7883", lw=0.9, ls="--")
    for idx, (w, g) in enumerate(foc):
        for m_val, dy, col, mk, lab in [(1, 0.15, core.WT_TEAL, "o", "≥1 cell/HF, ≥1 HF/mouse"), (2, -0.15, core.KO_RED, "s", "≥2 cells/HF, ≥2 HFs/mouse")]:
            rw = ss_h[(ss_h["window"] == w) & (ss_h["gene"] == g) & (ss_h["min_cells"] == m_val) & (ss_h["min_hf_per_mouse"] == m_val)]
            if len(rw) and pd.notna(rw["delta"].iloc[0]):
                val = float(rw["delta"].iloc[0])
                ax_c.scatter([val], [yc[idx] + dy], color=col, marker=mk, s=44, label=lab if idx == 0 else "")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{w} · {g}" for w, g in foc], fontsize=9.0)
    ax_c.set_xlabel("Observed Hair shaft KO − WT (log1p CP100)")
    ax_c.set_title("Inclusion-threshold sensitivity", fontsize=10.1)
    ax_c.legend(loc="lower right", fontsize=8.0)

    core.add_panel_label(fig, ax_a, "a", dx=-0.026, dy=0.015)
    core.add_panel_label(fig, ax_b, "b", dx=-0.024, dy=0.015)
    core.add_panel_label(fig, ax_c, "c", dx=-0.024, dy=0.015)

    return core.save_pub_fig(fig, "SuppFig15_cohort_census_support_sensitivity", dpi=320)


def draw_supp16(data: dict) -> list[str]:
    """Supplementary Fig. 16: Single-cell G3 Jag1/Aqp3 co-detection breakdown (a) and extended smooth trajectories (b); former panel a removed."""
    fig = plt.figure(figsize=(17.6, 5.4), dpi=320)
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.90, 2.55], wspace=0.22)

    # Panel a: Single-cell G3 marker breakdown
    ax_a = fig.add_subplot(outer[0])
    cm = data["codet_mouse"]
    cm_g3 = cm[cm["window"] == "G3"].copy()
    cats = [
        ("Hairshaft", "Jag1", "Shaft\nJag1+"),
        ("Hairshaft", "Aqp3", "Shaft\nAqp3+"),
        ("Hairshaft", "both", "Shaft\nDouble+"),
        ("mCP", "both", "mCP\nDouble+"),
    ]
    xb = np.arange(len(cats))
    for idx, (st, col_k, _) in enumerate(cats):
        for grp, dx, col in [("WT", -0.17, core.WT_TEAL), ("KO", 0.17, core.KO_RED)]:
            sub = cm_g3[(cm_g3["structure"] == st) & (cm_g3["group"] == grp)]
            if len(sub):
                vals = sub[col_k].to_numpy() * 100.0
                ax_a.bar(xb[idx] + dx, vals.mean(), width=0.30, color=col, alpha=0.32)
                jit = np.linspace(-0.05, 0.05, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax_a.scatter(np.full(len(vals), xb[idx] + dx) + jit, vals, color=col, s=34, zorder=4, label=f"{grp} mice" if idx == 0 else "")
    ax_a.set_xticks(xb)
    ax_a.set_xticklabels([c[2] for c in cats], fontsize=8.8)
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Unseen G3 positive cells (%)")
    ax_a.set_title("Single-cell G3 marker breakdown", fontsize=10.2)
    ax_a.legend(loc="upper right", fontsize=8.4)

    # Panel b: Smooth continuous trajectories across IRS, mCP, and Lower fibroblast
    outer_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[0.13, 1.0], hspace=0.18)
    ax_leg_b = fig.add_subplot(outer_b[0])
    ax_leg_b.axis("off")
    ax_leg_b.legend(
        handles=[
            Line2D([0], [0], color=core.WT_TEAL, lw=2.2, label="WT DynaST trajectory"),
            Line2D([0], [0], color=core.KO_RED, lw=2.2, label="Foxn1-KO DynaST trajectory"),
            Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=core.PURE_BLACK, markeredgecolor=core.PURE_BLACK, markersize=5.2, label="Unseen mouse mean (G1–G4)"),
            Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=core.PURE_BLACK, markersize=5.2, label="Anchor mouse mean (S0–S4)"),
        ],
        loc="center", ncol=4, fontsize=8.3, columnspacing=1.0, handlelength=1.6,
    )
    bot = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer_b[1], wspace=0.28)
    traj = data["genotype_traj"]
    traj_off = traj[traj["source"] == "cell_off"]
    em = data["expr_mouse"]
    em_obs = em[em["source"] == "observed"]
    win_centers = {
        "S0": 0.105, "G1": 0.215, "S1": 0.315, "G2": 0.435,
        "S2": 0.560, "G3": 0.660, "S3": 0.760, "G4": 0.825, "S4": 0.890
    }
    jitter_map = {"WT1": -0.010, "WT2": 0.0, "WT3": 0.010, "KO1": -0.010, "KO2": 0.0, "KO3": 0.010}
    ext_specs = [
        ("IRS", "Krt25", "IRS · Krt25", (0.28, 0.93)),
        ("IRS", "Tchh", "IRS · Tchh", (0.28, 0.93)),
        ("mCP", "Sox9", "Companion · Sox9", (0.40, 0.93)),
        ("Lower_fibroblast", "Col3a1", "Lower FB · Col3a1", (0.06, 0.93)),
        ("Lower_fibroblast", "Fabp4", "Lower FB · Fabp4", (0.06, 0.93)),
    ]
    for idx, (st, g, t_s, xlim_pair) in enumerate(ext_specs):
        ax_t = fig.add_subplot(bot[idx])
        core.shade_gaps(ax_t)
        for grp, c in [("WT", core.WT_TEAL), ("KO", core.KO_RED)]:
            ts = traj_off[(traj_off["structure"] == st) & (traj_off["group"] == grp)].sort_values("pt")
            ts = ts[ts["pt"] >= xlim_pair[0]]
            if len(ts):
                xs, ys = core.local_linear_smooth(ts["pt"].to_numpy(), ts[g].to_numpy(), bandwidth=0.055)
                ax_t.plot(xs, ys, color=c, lw=2.1)
            ms = em_obs[(em_obs["structure"] == st) & (em_obs["group"] == grp)].dropna(subset=[g])
            for _, r in ms.iterrows():
                w = str(r["window"])
                if w in win_centers and win_centers[w] >= xlim_pair[0] - 0.02:
                    is_g = w.startswith("G")
                    x_pt = win_centers[w] + jitter_map.get(str(r["mouse"]), 0.0)
                    ax_t.scatter([x_pt], [float(r[g])], facecolors=c if is_g else "white", edgecolors=c, s=22, linewidths=0.95, zorder=5)
        ax_t.set_xlim(*xlim_pair)
        ax_t.set_xlabel("Pseudotime")
        if idx == 0:
            ax_t.set_ylabel("Expression (log1p CP100)")
        ax_t.set_title(t_s, fontsize=9.4)

    core.add_panel_label(fig, ax_a, "a", dx=-0.032, dy=0.015)
    core.add_panel_label(fig, ax_leg_b, "b", dx=-0.022, dy=0.002)

    return core.save_pub_fig(fig, "SuppFig16_codetection_extended_trajectories", dpi=320)


def main() -> None:
    core.set_pub_style()
    data = core.load_all_data()
    print("Rendering streamlined Supplementary Figures 12-16 (v5)...", flush=True)
    draw_supp12(data)
    draw_supp13(data)
    draw_supp14(data)
    draw_supp15(data)
    draw_supp16(data)
    print(f"Done! Saved SuppFig12..16 to {core.FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
