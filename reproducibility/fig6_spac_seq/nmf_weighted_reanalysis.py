#!/usr/bin/env python3
"""Run and visualise the 20260819a SPAC-seq NMF-loading reanalysis.

The script keeps the 20260816b checkpoints immutable, projects the complete
NMF loading matrix onto each checkpoint's exact 2,000-gene decoder panel, and
then runs dense and guide-conditioned inference with those weights.  Figures
are descriptive timing summaries; they do not imply a causal immune cascade.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from dynast.contrib.spac_seq import niche_label
from dynast.contrib.spac_seq import (
    threshold_activation_intervals,
    threshold_activation_summary,
)
from dynast.data.spac_seq import load_section
from dynast.cli.spac_probe import load_programs, score_programs
from dynast.utils import data_dir


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiment/results/05-spac-seq/20260819a-spac-nmf-weighted-reanalysis"
OLD = ROOT / "experiment/results/05-spac-seq/20260816b-dynast-four-story-reanalysis"
NMF = ROOT / "experiment/results/05-spac-seq/20260806a-spac-seq-dynast-biology/programs/program_loadings.csv"
PROGRAMS = ["IFN_signaling", "ROS_oxidative_stress", "antigen_presentation",
            "necrosis_hypoxia", "fibrosis_ECM", "tumor_core"]
COLORS = {"IFN_signaling": "#276FBF", "ROS_oxidative_stress": "#D98E04",
          "antigen_presentation": "#14866D", "fibrosis_ECM": "#8C6D9E",
          "necrosis_hypoxia": "#C44E52", "tumor_core": "#B23A8A"}
PROGRAM_LABELS = {
    "IFN_signaling": "IFN signaling",
    "ROS_oxidative_stress": "ROS / oxidative stress",
    "antigen_presentation": "Antigen presentation",
    "necrosis_hypoxia": "Necrosis / hypoxia",
    "fibrosis_ECM": "Fibrosis / ECM",
    "tumor_core": "Tumor core",
}
REPRESENTATIVE_GUIDES = [
    "sgDdit3", "sgPiezo1", "sgZc3h12a", "sgGata3",
    "sgMcoln1", "sgSrgn", "sgArntl",
]
BOUNDARY_LIMITED_PROGRAMS = {"fibrosis_ECM", "tumor_core"}
NTC_COLOR = "#6B7280"
DIRECTIONAL_GATE_DAYS = 0.5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def savefig(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def prepare_weights() -> tuple[Path, dict[str, Path]]:
    full = pd.read_csv(NMF)
    required = {"paper_label", "gene", "loading"}
    if not required.issubset(full.columns):
        raise ValueError(f"NMF file lacks {sorted(required - set(full.columns))}")
    full = full.rename(columns={"paper_label": "program", "loading": "weight"})
    full = full[full.program.isin(PROGRAMS)].copy()
    full["gene"] = full.gene.astype(str)
    full["weight"] = full.weight.astype(float)
    full = full.sort_values(["program", "rank" if "rank" in full else "gene"])
    wdir = OUT / "program_weights"; wdir.mkdir(parents=True, exist_ok=True)
    full.to_csv(wdir / "program_weights_full.csv", index=False)
    panel_paths: dict[str, Path] = {}
    for name, ckpt in [("cell_niche", OLD / "checkpoints/cell_niche/model_checkpoint.pt"),
                       ("domain_niche", OLD / "checkpoints/domain_niche/model_checkpoint.pt")]:
        import torch
        cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
        panel = [str(g) for g in cfg["loader_args"]["gene_subset"]]
        pset = set(panel)
        table = full[full.gene.isin(pset)].copy()
        # Preserve checkpoint panel order for auditable intersection metadata.
        table["panel_rank"] = table.gene.map({g: i for i, g in enumerate(panel)})
        table = table.sort_values(["program", "panel_rank"])
        table.to_csv(wdir / f"program_weights_{name}.csv", index=False)
        panel_paths[name] = wdir / f"program_weights_{name}.csv"
        (wdir / f"{name}_gene_panel.txt").write_text("\n".join(panel) + "\n")
    (wdir / "weight_metadata.json").write_text(json.dumps({
        "source": str(NMF), "source_sha256": sha256(NMF),
        "scoring": "sum(weight * log1p(CPM)) / sum(abs(weight))",
        "programs": PROGRAMS,
        "full_rows": int(len(full)),
        "full_genes_per_program": {p: int((full.program == p).sum()) for p in PROGRAMS},
        "panel_files": {k: str(v) for k, v in panel_paths.items()},
    }, indent=2) + "\n")
    return wdir / "program_weights_full.csv", panel_paths


def run_cmd(cmd: list[str], *, gpu: str) -> None:
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = gpu
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_dense(panel_paths: dict[str, Path], device: str) -> None:
    py = sys.executable
    jobs = [("cell_niche", "cell", "6"), ("domain_niche", "domain", "7")]
    for name, mode, gpu in jobs:
        out = OUT / "dense" / name
        if (out / "dense_domain_program_scores.csv").exists():
            print(f"[skip] dense output exists: {out}")
            continue
        run_cmd([py, "dynast/scripts/spac_dense.py", "--checkpoint",
                 str(OLD / f"checkpoints/{name}/model_checkpoint.pt"),
                 "--out-dir", str(out), "--t-eval", "0:1:61",
                 "--programs-file", str(panel_paths[name]), "--readout", "expected",
                 "--skip-gene-scores", "--device", device], gpu=gpu)


def run_guides(panel_paths: dict[str, Path], device: str) -> Path:
    out = OUT / "guide" / "full_panel" / "cell"
    if (out / "guide_scores.csv").exists():
        print(f"[skip] guide output exists: {out}")
        return out
    run_cmd([sys.executable, "dynast/scripts/spac_guide_ode.py", "--guides", "all",
             "--programs-file", str(panel_paths["cell_niche"]), "--stage1-checkpoint",
             str(OLD / "checkpoints/cell_niche/model_checkpoint.pt"), "--out-dir", str(out),
             "--replicate", "rep1", "--domain-scheme", "niche", "--state-mode", "cell",
             "--guide-stratified", "--guide-floor", "800", "--min-bins", "30",
             "--n-splits", "0", "--dyn-epochs", "100", "--n-times", "61",
             "--seed", "20260816", "--device", device], gpu="6")
    return out


def load_dense() -> pd.DataFrame:
    frames = []
    for mode in ["cell", "domain"]:
        p = OUT / "dense" / ("cell_niche" if mode == "cell" else "domain_niche") / "dense_domain_program_scores.csv"
        d = pd.read_csv(p); d["state_mode"] = mode; d["day"] = 4 + 6 * d.time
        frames.append(d[d.domain.between(0, 11)])
    return pd.concat(frames, ignore_index=True)


def peak_table(curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, dom, p), g in curves.groupby(["state_mode", "domain", "program"]):
        g = g.sort_values("day"); i = int(np.nanargmax(g.score.to_numpy(float)))
        rows.append({"state_mode": mode, "domain": int(dom), "niche": niche_label(int(dom)),
                     "program": p, "peak_day": float(g.day.iloc[i]),
                     "peak_score": float(g.score.iloc[i])})
    return pd.DataFrame(rows)


def _raw_spatial_program_scores(full_weights_path: Path, max_points: int = 70000):
    programs, _ = load_programs(full_weights_path)
    raw = data_dir("real", "SPAC_seq_tumor", create=False)
    raw = raw / "raw" if (raw / "raw").is_dir() else raw
    rng = np.random.default_rng(20260819)
    sections = []
    for day in (4, 7, 10):
        sec = load_section(raw, f"Day{day}_rep1", with_guides=False, with_labels=False)
        scores, _ = score_programs(sec.counts, sec.genes, programs)
        n = min(max_points, sec.n_bins)
        idx = np.sort(rng.choice(sec.n_bins, size=n, replace=False))
        sections.append({"day": day, "coords": np.asarray(sec.coords)[idx],
                         "scores": {p: np.asarray(scores[p])[idx] for p in PROGRAMS}})
    return sections


def plot_figure_3f(full_weights: pd.DataFrame, full_weights_path: Path,
                   out: Path) -> None:
    """Recreate the three-part logic of paper Figure 3F with local NMF outputs."""
    sections = _raw_spatial_program_scores(full_weights_path)
    loading = (full_weights.pivot(index="program", columns="gene", values="weight")
               .reindex(PROGRAMS).fillna(0.0))
    corr = np.corrcoef(loading.to_numpy(float))
    fig = plt.figure(figsize=(18, 12), constrained_layout=True)
    grid = fig.add_gridspec(6, 5, width_ratios=[1.15, 1, 1, 1, 1.15])
    ax = fig.add_subplot(grid[:, 0])
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(6), [PROGRAM_LABELS[p] for p in PROGRAMS],
                  rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(6), [PROGRAM_LABELS[p] for p in PROGRAMS], fontsize=8)
    ax.set_title("NMF component\nloading correlation", fontweight="bold")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=.055, pad=.03, label="Pearson r")
    for row, program in enumerate(PROGRAMS):
        pooled = np.concatenate([section["scores"][program] for section in sections])
        lo, hi = np.nanquantile(pooled, [.02, .98])
        scatter = None
        for col, section in enumerate(sections, start=1):
            axis = fig.add_subplot(grid[row, col])
            coords = section["coords"]
            scatter = axis.scatter(coords[:, 0], coords[:, 1],
                                   c=np.clip(section["scores"][program], lo, hi),
                                   cmap="magma", vmin=lo, vmax=hi, s=.18,
                                   linewidths=0, rasterized=True)
            axis.set_aspect("equal"); axis.invert_yaxis(); axis.set_axis_off()
            if row == 0:
                axis.set_title(f"Day {section['day']}", fontweight="bold")
            if col == 1:
                axis.text(-.05, .5, PROGRAM_LABELS[program], transform=axis.transAxes,
                          rotation=90, ha="right", va="center",
                          color=COLORS[program], fontweight="bold", fontsize=8)
        axis = fig.add_subplot(grid[row, 4])
        top = full_weights[full_weights.program == program].nsmallest(5, "rank")
        ypos = np.arange(len(top))
        axis.barh(ypos, top.weight, color=COLORS[program], alpha=.88)
        axis.set_yticks(ypos, top.gene, fontsize=8); axis.invert_yaxis()
        axis.set_xlabel("Loading", fontsize=8); axis.spines[["top", "right"]].set_visible(False)
        if row == 0:
            axis.set_title("Top loading genes", fontweight="bold")
    fig.suptitle("Figure 3F-like | NMF programs, Day 4/7/10 spatial activity, and loading genes",
                 fontsize=15, fontweight="bold")
    savefig(fig, out, "figure_3F_like_nmf_programs")


def _normalise(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float); lo, hi = np.nanmin(y), np.nanmax(y)
    return (y-lo)/(hi-lo) if hi > lo else np.full_like(y, .5)


def plot_niche_trajectories(curves: pd.DataFrame, out: Path) -> None:
    for dom in range(12):
        for selected, stem in [(PROGRAMS[:3], "three_programs"), (PROGRAMS, "six_programs")]:
            fig, ax = plt.subplots(figsize=(7.4, 4.5))
            d = curves[(curves.state_mode == "cell") & curves.domain.eq(dom) & curves.program.isin(selected)]
            for p, g in d.groupby("program"):
                g=g.sort_values("day"); ax.plot(g.day, _normalise(g.score.to_numpy(float)), lw=2.2, color=COLORS[p], label=PROGRAM_LABELS[p])
            ax.set_title(f"{niche_label(dom)} | weighted program trajectories", loc="left", fontweight="bold")
            ax.set_xlabel("Day"); ax.set_ylabel("Within-program relative activity"); ax.set_xticks([4,7,10]); ax.set_ylim(-.03,1.03); ax.grid(axis="y", color="#e5e7eb"); ax.spines[["top","right"]].set_visible(False); ax.legend(frameon=False, ncol=2 if len(selected) == 6 else 3, fontsize=8)
            savefig(fig, out/stem, f"niche_N{dom+1:02d}_{stem}")
    for selected, stem in [(PROGRAMS[:3], "all_niches_three_programs"), (PROGRAMS, "all_niches_six_programs")]:
        # Reserve a dedicated header band for the figure title and the
        # multi-row legend.  ``constrained_layout`` does not account for
        # figure-level legends, so explicit margins keep the legend clear of
        # the first row of trajectories.
        fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.055, right=0.995, bottom=0.055, top=0.84,
                            hspace=0.30, wspace=0.08)
        for ax, dom in zip(axes.flat, range(12)):
            d = curves[(curves.state_mode == "cell") & curves.domain.eq(dom) & curves.program.isin(selected)]
            for p, g in d.groupby("program"):
                g=g.sort_values("day"); ax.plot(g.day, _normalise(g.score.to_numpy(float)), lw=1.5, color=COLORS[p], label=PROGRAM_LABELS[p])
            ax.set_title(f"N{dom+1} {niche_label(dom).split(' ',1)[1]}", fontsize=8, loc="left"); ax.set_xticks([4,7,10]); ax.set_ylim(-.03,1.03); ax.grid(axis="y", color="#eef0f2"); ax.spines[["top","right"]].set_visible(False)
        handles = [Line2D([], [], color=COLORS[p], lw=2,
                          label=PROGRAM_LABELS[p]) for p in selected]
        fig.legend(handles=handles, frameon=False, ncol=3, fontsize=8,
                   loc="upper center", bbox_to_anchor=(.5, .925))
        fig.suptitle(f"Weighted program trajectories across niches ({'3' if len(selected)==3 else '6'} programs)",
                     y=0.985, fontsize=14, fontweight="bold")
        savefig(fig, out/("three_programs" if len(selected)==3 else "six_programs"), stem)


def activation_tables(curves: pd.DataFrame, table_out: Path, figure_out: Path) -> pd.DataFrame:
    rows=[]
    d=curves[curves.state_mode == "cell"]
    for (dom,p),g in d.groupby(["domain","program"]):
        g=g.sort_values("day"); day=g.day.to_numpy(float); score=g.score.to_numpy(float); q=float(np.nanquantile(score,.8)); s=threshold_activation_summary(day,score,q)
        intervals = threshold_activation_intervals(day, score, q)
        rows.append({"domain":int(dom),"niche":niche_label(int(dom)),"program":p,
                     "activation_quantile":.8,"threshold":q,
                     "active_intervals":json.dumps(intervals),**s})
    tab=pd.DataFrame(rows); tab.to_csv(table_out/"activation_windows_by_niche.csv",index=False)
    for dom in range(12):
        fig, ax=plt.subplots(figsize=(7.8,4.8)); sub=tab[tab.domain==dom]
        for i,row in enumerate(sub.set_index("program").reindex(PROGRAMS).itertuples()):
            for start, end in json.loads(row.active_intervals):
                ax.plot([start, end], [i, i], lw=7, color=COLORS[row.Index],
                        solid_capstyle="round")
                ax.scatter([start, end], [i, i], s=35, color=COLORS[row.Index],
                           edgecolor="white", zorder=3)
        ax.set_yticks(range(6),[PROGRAM_LABELS[p] for p in PROGRAMS]); ax.set_xlim(4,10); ax.set_xticks(range(4, 11)); ax.set_xlabel("Activation window (Day; within-niche top 20%)"); ax.set_title(f"{niche_label(dom)} | weighted activation windows",loc="left",fontweight="bold"); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="x",color="#e5e7eb")
        savefig(fig,figure_out,f"niche_N{dom+1:02d}_activation_windows")

    # Assemble the same per-niche activation-window panels into one overview.
    fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, dom in zip(axes.flat, range(12)):
        sub = tab[tab.domain == dom].set_index("program").reindex(PROGRAMS)
        for i, row in enumerate(sub.itertuples()):
            for start, end in json.loads(row.active_intervals):
                ax.plot([start, end], [i, i], lw=5, color=COLORS[row.Index],
                        solid_capstyle="round")
                ax.scatter([start, end], [i, i], s=22, color=COLORS[row.Index],
                           edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_title(f"N{dom + 1} {niche_label(dom).split(' ', 1)[1]}",
                     fontsize=9, loc="left")
        ax.set_yticks(range(6), [PROGRAM_LABELS[p] for p in PROGRAMS], fontsize=8)
        ax.set_xticks(range(4, 11))
        ax.set_xlim(4, 10)
        ax.grid(axis="x", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Day")
    fig.suptitle("Weighted activation windows across niches",
                 fontsize=14, fontweight="bold")
    savefig(fig, figure_out, "all_niches_activation_windows_grid")

    # Keep a cross-niche summary alongside the tiled per-niche view.
    fig, ax=plt.subplots(figsize=(9,6));
    for p,g in tab.groupby("program"):
        a=g.sort_values("domain"); ax.plot(a.domain+1,a.first_active_day,color=COLORS[p],marker="o",lw=1.7,label=PROGRAM_LABELS[p])
    ax.set_xticks(range(1,13)); ax.set_xlabel("Niche"); ax.set_ylabel("First active day (top 20% threshold)"); ax.set_title("Cross-niche activation onset",fontweight="bold"); ax.spines[["top","right"]].set_visible(False); ax.legend(frameon=False,ncol=3)
    savefig(fig,figure_out,"all_niches_activation_onset")
    return tab


def _clear_figures(path: Path) -> None:
    """Remove only generated raster/vector figures before a deterministic redraw."""
    if not path.exists():
        return
    for old in path.glob("*.png"):
        old.unlink()
    for old in path.glob("*.svg"):
        old.unlink()


def _plot_representative_guide_panel(events: pd.DataFrame, out: Path) -> None:
    """Plot the fixed seven-guide mechanism panel used as the curve candidate pool."""
    panel = (events[events.guide.isin(REPRESENTATIVE_GUIDES)]
             .assign(guide_order=lambda d: d.guide.map({g: i for i, g in enumerate(REPRESENTATIVE_GUIDES)}),
                     program_order=lambda d: d.program.map({p: i for i, p in enumerate(PROGRAMS)}))
             .sort_values(["program_order", "guide_order", "domain"]))
    matrix = panel.pivot_table(index=["program", "guide"], columns="domain",
                                values="delta_peak_day", aggfunc="first")
    row_index = [(p, g) for p in PROGRAMS for g in REPRESENTATIVE_GUIDES]
    matrix = matrix.reindex(row_index).reindex(columns=range(12))
    values = matrix.to_numpy(float)
    finite = np.abs(values[np.isfinite(values)])
    lim = max(0.5, float(np.nanmax(finite)) if finite.size else 0.5)
    fig, ax = plt.subplots(figsize=(15.5, 17.5), constrained_layout=True)
    masked = np.ma.masked_invalid(values)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#F7F7F7")
    im = ax.imshow(masked, aspect="auto", cmap=cmap,
                   norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                   interpolation="none")
    ax.set_xticks(range(12), [f"N{i + 1}" for i in range(12)], fontsize=18)
    ax.set_xlabel("Niche (N1-N12)", fontsize=22, labelpad=12)
    ax.set_yticks(range(len(row_index)), [g for _, g in row_index], fontsize=16)
    ax.set_ylabel("Representative guide", fontsize=22, labelpad=14)
    for row, (program, _guide) in enumerate(row_index):
        if row % len(REPRESENTATIVE_GUIDES) == 0:
            ax.axhline(row - 0.5, color="#111827", lw=1.8)
            label = PROGRAM_LABELS[program]
            if program in BOUNDARY_LIMITED_PROGRAMS:
                label += " (boundary-limited)"
            ax.text(-0.36, row + (len(REPRESENTATIVE_GUIDES) - 1) / 2,
                    label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=20, fontweight="bold",
                    color=COLORS[program])
    ax.axhline(len(row_index) - 0.5, color="#111827", lw=1.8)
    ax.set_xlim(-0.5, 11.5)
    ax.set_title("Representative guide effects across six gene programs",
                 fontsize=30, fontweight="bold", pad=20)
    colorbar = fig.colorbar(im, ax=ax, shrink=.62, pad=.025)
    colorbar.set_label("Guide peak day - NTC peak day (days)", fontsize=22,
                       labelpad=14)
    colorbar.ax.tick_params(labelsize=16)
    savefig(fig, out, "representative_guide_main_panel")


def guide_delta_and_curves(guide_dir: Path, table_out: Path,
                           heatmap_out: Path, representative_out: Path,
                           representative_panel_out: Path) -> None:
    scores=pd.read_csv(guide_dir/"guide_scores.csv"); scores=scores[scores.state_mode.astype(str)=="cell"].copy()
    ntc=scores[scores.guide=="sgnon-targeting"].groupby(["time","day","domain","program"],as_index=False).score.mean().rename(columns={"score":"ntc_score"})
    scores=scores.merge(ntc,on=["time","day","domain","program"],how="left"); scores["delta_vs_ntc"]=scores.score-scores.ntc_score
    rows=[]
    for (g,dom,p),x in scores.groupby(["guide","domain","program"]):
        x=x.sort_values("day");
        if g=="sgnon-targeting" or not np.isfinite(x.score).any(): continue
        pi=int(np.nanargmax(x.score.to_numpy(float))); ni=int(np.nanargmax(x.ntc_score.to_numpy(float)))
        rows.append({"guide":g,"domain":int(dom),"niche":niche_label(int(dom)),"program":p,"guide_peak_day":float(x.day.iloc[pi]),"ntc_peak_day":float(x.day.iloc[ni]),"delta_peak_day":float(x.day.iloc[pi]-x.day.iloc[ni])})
    events=pd.DataFrame(rows); events.to_csv(table_out/"guide_peak_events_weighted.csv",index=False)
    # No size/outline circles: color alone encodes delta time.
    fig,axes=plt.subplots(2,3,figsize=(16,10),constrained_layout=True)
    perturbation_guides=sorted(events.guide.unique())
    lim=max(.5,float(np.nanmax(np.abs(events.delta_peak_day))))
    for ax,p in zip(axes.flat,PROGRAMS):
        m=events[events.program==p].pivot(index="guide",columns="domain",values="delta_peak_day").reindex(index=perturbation_guides,columns=range(12)); im=ax.imshow(m.to_numpy(float),aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),interpolation="none"); ax.set_title(PROGRAM_LABELS[p],color=COLORS[p],fontweight="bold",fontsize=10); ax.set_xticks(range(12),[f"N{i+1}" for i in range(12)],fontsize=7); ax.set_yticks(range(len(perturbation_guides)),perturbation_guides,fontsize=7); ax.set_xlabel("Niche"); ax.grid(False)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label="Guide peak day - NTC peak day (days)")
    fig.suptitle("Weighted guide timing shifts across niches (color encodes delta t; no size encoding)",fontweight="bold",fontsize=14)
    savefig(fig,heatmap_out,"guide_delta_heatmaps_no_ntc")
    # The main panel is the source of truth for the curve candidate pool.
    representative_panel_out.mkdir(parents=True, exist_ok=True)
    _plot_representative_guide_panel(events, representative_panel_out)
    panel_events = events[events.guide.isin(REPRESENTATIVE_GUIDES)].copy()
    panel_events.to_csv(table_out / "representative_guide_panel_events.csv", index=False)

    # Select exactly three representative combinations per program from the main panel.
    selected=[]
    for p in PROGRAMS:
        sub = panel_events[panel_events.program == p].copy()
        picks = []
        negative = sub[sub.delta_peak_day <= -DIRECTIONAL_GATE_DAYS]
        positive = sub[sub.delta_peak_day >= DIRECTIONAL_GATE_DAYS]
        if not negative.empty:
            picks.append(negative.nsmallest(1, "delta_peak_day"))
        if not positive.empty:
            picks.append(positive.nlargest(1, "delta_peak_day"))
        used = pd.concat(picks).index if picks else pd.Index([])
        remaining = sub.drop(index=used).sort_values(
            "delta_peak_day", key=lambda s: s.abs(), ascending=False)
        picks.append(remaining.head(3 - sum(len(x) for x in picks)))
        selected.append(pd.concat(picks))
    selected=pd.concat(selected,ignore_index=True)
    selected["selected_from_representative_panel"] = True
    selected.to_csv(table_out/"representative_program_niche_guides.csv",index=False)
    _clear_figures(representative_out)
    for row in selected.itertuples(index=False):
        sub=scores[(scores.domain==row.domain)&(scores.program==row.program)&scores.guide.isin([row.guide,"sgnon-targeting"])].sort_values("day")
        fig,ax=plt.subplots(figsize=(6.5,4.2))
        for guide, color, ls in [("sgnon-targeting",NTC_COLOR,"-"),(row.guide,COLORS[row.program],"--")]:
            g=sub[sub.guide==guide]
            relative_score=_normalise(g.score.to_numpy(float))
            ax.plot(g.day, relative_score, color=color, ls=ls, lw=2,
                    label="NTC" if guide == "sgnon-targeting" else guide)
        ax.set_title(f"{PROGRAM_LABELS[row.program]} | N{row.domain+1} | {row.guide} vs NTC\nΔ peak = {row.delta_peak_day:+.2f} day",loc="left",fontweight="bold"); ax.set_xlabel("Day"); ax.set_ylabel("Within-curve relative activity"); ax.set_xticks([4,7,10]); ax.set_ylim(-.03,1.03); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",color="#e5e7eb"); ax.legend(frameon=False)
        savefig(fig,representative_out,f"representative_{row.program}_N{row.domain+1:02d}_{row.guide}")

    # One compact view of all 18 selected guide-by-niche comparisons.
    fig, axes = plt.subplots(len(PROGRAMS), 3, figsize=(13.5, 16.5),
                             sharex=True, sharey=True, constrained_layout=True)
    for i, program in enumerate(PROGRAMS):
        program_selected = selected[selected.program == program].reset_index(drop=True)
        for j, ax in enumerate(axes[i]):
            if j >= len(program_selected):
                ax.set_axis_off()
                continue
            row = program_selected.iloc[j]
            sub = scores[(scores.domain == row.domain) &
                         (scores.program == row.program) &
                         scores.guide.isin([row.guide, "sgnon-targeting"])].sort_values("day")
            for guide, color, ls in [("sgnon-targeting", NTC_COLOR, "-"),
                                     (row.guide, COLORS[row.program], "--")]:
                g = sub[sub.guide == guide]
                ax.plot(g.day, _normalise(g.score.to_numpy(float)),
                        color=color, ls=ls, lw=1.5)
            ax.set_title(f"{PROGRAM_LABELS[row.program]} | N{row.domain + 1} | {row.guide}\n"
                         f"Δ peak {row.delta_peak_day:+.2f} d",
                         fontsize=8, loc="left", color=COLORS[row.program])
            ax.set_xticks([4, 7, 10]); ax.set_ylim(-.03, 1.03)
            ax.grid(axis="y", color="#e5e7eb")
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Relative activity", fontsize=8)
            if i == len(PROGRAMS) - 1:
                ax.set_xlabel("Day", fontsize=8)
    handles = [Line2D([], [], color=NTC_COLOR, ls="-", lw=1.8, label="NTC"),
               Line2D([], [], color="#374151", ls="--", lw=1.8, label="Guide")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.99, .995),
               frameon=False, ncol=2, fontsize=9)
    fig.suptitle("Representative guide effects across programs and niches\n"
                 "Each NTC and guide curve is min-max normalized over Day 4-10",
                 fontsize=14, fontweight="bold")
    savefig(fig, representative_out, "all_representative_guide_curves")


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--device",default="cuda"); ap.add_argument("--skip-inference",action="store_true"); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); full,panel=prepare_weights(); (OUT/"guide").mkdir(exist_ok=True)
    if not args.skip_inference:
        run_dense(panel,args.device); run_guides(panel,args.device)
    curves=load_dense(); peaks=peak_table(curves); (OUT/"tables").mkdir(parents=True, exist_ok=True); peaks.to_csv(OUT/"tables/dense_peak_events.csv",index=False)
    full_weights=pd.read_csv(full); plot_figure_3f(full_weights,full,OUT/"figures/figure_3f"); plot_niche_trajectories(curves,OUT/"figures/program_trajectories"); activation_tables(curves,OUT/"tables",OUT/"figures/activation_windows")
    guide_delta_and_curves(
        OUT / "guide/full_panel/cell", OUT / "tables",
        OUT / "figures/guide_effects/timing_heatmap",
        OUT / "figures/guide_effects/representative_curves",
        OUT / "figures/guide_effects/representative_panel",
    )
    manifest={"experiment":"20260819a-spac-nmf-weighted-reanalysis","weight_source":str(NMF),"weight_source_sha256":sha256(NMF),"checkpoint_source":str(OLD),"checkpoint_immutable":True,"guide_panel":"all","programs":PROGRAMS,"program_labels":PROGRAM_LABELS,"representative_guides":REPRESENTATIVE_GUIDES,"representative_curve_directional_gate_days":DIRECTIONAL_GATE_DAYS,"score_formula":"sum(weight*log1p(CPM))/sum(abs(weight))","guide_representative_normalization":"per curve min-max over Day 4-10","figures":sorted(str(p.relative_to(OUT/"figures")) for p in (OUT/"figures").rglob("*.png"))}
    (OUT/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"outputs -> {OUT}")


if __name__ == "__main__":
    main()
