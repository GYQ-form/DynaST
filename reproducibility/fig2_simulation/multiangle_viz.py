"""Combo-level PNG visualization for correspondence simulations.

One gene set is selected jointly across backward/interp/extrap, then each gene
is rendered as a clean/truth/model/baseline comparison across all modes.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

from reproducibility.fig2_simulation.loto_static_viz import _coords3, _set_equal_axes
from dynast.utils.expression import normalize_log1p


MODES = ("backward", "interp", "extrap")
SOURCES = (
    ("clean", "X_true", "x_true_clean", True),
    ("truth", "X_true", "x_true", True),
    ("model", "X_pred", "x_hat", True),
    ("baseline", "X_lin", "x_lin_norm", False),
)


def _configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
    })


def _read_per_gene(path: Path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            g = int(row["gene_idx"])
            rows[g] = {
                key: float(row[key])
                for key in (
                    "model_spatial_pcc", "baseline_spatial_pcc",
                    "model_spatial_ssim", "baseline_spatial_ssim",
                )
            }
    return rows


def load_combo(sim_root: Path, combo: str):
    arrays = {}
    per_gene = {}
    sim_npz = None
    for mode in MODES:
        root = sim_root / f"{combo}_{mode}"
        pred_path = root / "loto_prediction.npz"
        gene_path = root / "per_gene_spatial.csv"
        if not pred_path.exists() or not gene_path.exists():
            print(f"warning: missing {mode} artifacts under {root}; skipping")
            continue
        arrays[mode] = dict(np.load(pred_path, allow_pickle=True))
        per_gene[mode] = _read_per_gene(gene_path)
        candidate = root / "sim_ground_truth.npz"
        if sim_npz is None and candidate.exists():
            sim_npz = candidate
    if not arrays:
        raise FileNotFoundError(f"no mode artifacts found for {combo} under {sim_root}")
    return arrays, per_gene, sim_npz


def select_genes_unified(per_gene_by_mode, top_genes=6):
    modes = [m for m in MODES if m in per_gene_by_mode]
    common = set.intersection(*(set(per_gene_by_mode[m]) for m in modes))
    rows = []
    for gene in sorted(common):
        row = {"gene_idx": gene}
        gaps = []
        model_pccs = []
        finite = True
        for mode in modes:
            vals = per_gene_by_mode[mode][gene]
            for key, value in vals.items():
                row[f"{mode}_{key}"] = value
                finite = finite and np.isfinite(value)
            gap = vals["model_spatial_pcc"] - vals["baseline_spatial_pcc"]
            row[f"{mode}_pcc_gap"] = gap
            gaps.append(gap)
            model_pccs.append(vals["model_spatial_pcc"])
        if not finite:
            continue
        row["agg_gap"] = float(np.mean(gaps))
        row["mean_model_pcc"] = float(np.mean(model_pccs))
        rows.append(row)
    positive = [r for r in rows if r["agg_gap"] > 0]
    pool = positive if len(positive) >= top_genes else rows
    pool.sort(key=lambda r: (r["agg_gap"], r["mean_model_pcc"]), reverse=True)
    return pool[:top_genes]


def write_selected_genes(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = ["gene_idx", "agg_gap", "mean_model_pcc"]
    for mode in MODES:
        fields.extend([
            f"{mode}_model_spatial_pcc",
            f"{mode}_baseline_spatial_pcc",
            f"{mode}_pcc_gap",
            f"{mode}_model_spatial_ssim",
            f"{mode}_baseline_spatial_ssim",
        ])
    fields = [f for f in fields if f in rows[0]]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _quantile_limits(values):
    values = np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in values])
    vmin, vmax = np.nanquantile(values, [0.02, 0.98])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        if vmax <= vmin:
            vmax = vmin + 1e-6
    return float(vmin), float(vmax)


def _available_sources(arrays_by_mode, modes):
    available = []
    for source in SOURCES:
        name, coord_key, expr_key, _normalize = source
        missing = [
            mode for mode in modes
            if coord_key not in arrays_by_mode[mode]
            or expr_key not in arrays_by_mode[mode]
        ]
        if missing:
            warnings.warn(
                f"skipping source {name!r}; missing {coord_key!r} or "
                f"{expr_key!r} for modes: {', '.join(missing)}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        available.append(source)
    return available


def _expression_matrices(arrays_by_mode, modes, sources, target_sum):
    matrices = {}
    for mode in modes:
        for source, _coord_key, expr_key, should_normalize in sources:
            values = np.asarray(arrays_by_mode[mode][expr_key])
            matrices[(mode, source)] = (
                normalize_log1p(values, target_sum)
                if should_normalize else values.astype(np.float32, copy=False)
            )
    return matrices


def plot_gene_multiangle(arrays_by_mode, selected_row, angles, out_png,
                         point_size=1.8, color_scope="gene_global",
                         target_sum=1e4, cmap="viridis",
                         coord_reference=None, color_limits=None):
    modes = [m for m in MODES if m in arrays_by_mode]
    sources = _available_sources(arrays_by_mode, modes)
    if not sources:
        raise ValueError("no complete visualization source is available")
    matrices = _expression_matrices(
        arrays_by_mode, modes, sources, target_sum)
    gene = int(selected_row["gene_idx"])
    all_values = [
        matrices[(m, source)][:, gene]
        for m in modes for source, _coord_key, _expr_key, _norm in sources
    ]
    global_lim = (
        _quantile_limits(all_values)
        if color_limits is None else tuple(color_limits)
    )
    mode_lim = {
        mode: _quantile_limits([
            matrices[(mode, source)][:, gene]
            for source, _coord_key, _expr_key, _norm in sources
        ])
        for mode in modes
    }

    n_rows = len(modes) * len(sources)
    fig = plt.figure(figsize=(3.0 * len(angles) + 0.8, 1.55 * n_rows))
    axes_by_mode = {mode: [] for mode in modes}
    for mi, mode in enumerate(modes):
        arr = arrays_by_mode[mode]
        coords_mode = (
            [arr[coord_key] for _, coord_key, _expr_key, _norm in sources]
            if coord_reference is None else coord_reference
        )
        vmin, vmax = global_lim if color_scope == "gene_global" else mode_lim[mode]
        for si, (source, coord_key, _expr_key, _norm) in enumerate(sources):
            row_idx = mi * len(sources) + si
            xyz = _coords3(arr[coord_key])
            values = matrices[(mode, source)][:, gene]
            for ai, angle in enumerate(angles):
                ax = fig.add_subplot(n_rows, len(angles),
                                     row_idx * len(angles) + ai + 1,
                                     projection="3d")
                ax.scatter(
                    xyz[:, 0], xyz[:, 1], xyz[:, 2], c=values,
                    s=point_size, cmap=cmap, vmin=vmin, vmax=vmax,
                    alpha=0.78, linewidths=0,
                )
                _set_equal_axes(ax, coords_mode)
                ax.view_init(elev=20, azim=float(angle))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])
                if row_idx == 0:
                    ax.set_title(f"az={angle:g}", fontsize=9)
                if ai == 0:
                    label = f"{mode.capitalize()} - {source}"
                    ax.text2D(-0.25, 0.5, label, transform=ax.transAxes,
                              ha="right", va="center", fontsize=8.5,
                              color=("#b00020" if mode == "backward"
                                     else "#1f5a91" if source == "clean"
                                     else "black"))
                axes_by_mode[mode].append(ax)

    gaps = ", ".join(
        f"{m}={selected_row.get(f'{m}_pcc_gap', float('nan')):.3f}"
        for m in modes
    )
    fig.suptitle(f"gene_{gene} | PCC gap: {gaps}", fontsize=11, y=0.995)
    fig.subplots_adjust(left=0.12, right=0.90, top=0.975, bottom=0.015,
                        hspace=0.06, wspace=0.02)
    if color_scope == "gene_global":
        sm = ScalarMappable(norm=Normalize(*global_lim), cmap=cmap)
        fig.colorbar(sm, ax=[ax for axes in axes_by_mode.values() for ax in axes],
                     fraction=0.018, pad=0.015,
                     label=f"log1p normalized expression (target={target_sum:g})")
    else:
        for mode in modes:
            sm = ScalarMappable(norm=Normalize(*mode_lim[mode]), cmap=cmap)
            fig.colorbar(sm, ax=axes_by_mode[mode], fraction=0.018, pad=0.015,
                         label=f"{mode} log1p normalized expression")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _sim_time_indices(sim, expression_prefix="mu_true"):
    tids = []
    i = 0
    while f"coords_{i}" in sim and f"{expression_prefix}_{i}" in sim:
        tids.append(i)
        i += 1
    return tids


def _timeseries_expression(sim, tids, gene, *, source, target_sum):
    if source not in {"clean", "observed"}:
        raise ValueError(f"unknown time-series source: {source!r}")
    key = "mu_true" if source == "clean" else "X"
    return {
        ti: normalize_log1p(sim[f"{key}_{ti}"], target_sum)[:, gene]
        for ti in tids
    }


def _timeseries_limits(values):
    return _quantile_limits(list(values.values()))


def _shared_timeseries_limits(sim, gene, *, target_sum,
                              include_observed=True):
    """Return the expression scale shared by time-series comparison plots."""
    values = []
    for source, prefix in (("clean", "mu_true"), ("observed", "X")):
        if source == "observed" and not include_observed:
            continue
        tids = _sim_time_indices(sim, prefix)
        values.extend(_timeseries_expression(
            sim, tids, gene, source=source,
            target_sum=target_sum,
        ).values())
    return _quantile_limits(values) if values else None


def _timeseries_coord_reference(sim):
    """Return the same all-time coordinate reference used by time-series plots."""
    return [sim[f"coords_{ti}"] for ti in _sim_time_indices(sim, "X")]


def _timeseries_axes(fig, n_times):
    """Reserve a dedicated right-hand column for a colorbar or legend."""
    grid = fig.add_gridspec(
        1, n_times + 1, width_ratios=[1.0] * n_times + [0.10],
        wspace=0.02,
    )
    axes = [fig.add_subplot(grid[0, i], projection="3d")
            for i in range(n_times)]
    side = fig.add_subplot(grid[0, -1])
    return axes, side


def plot_timeseries_gene(sim, gene, out_png, point_size=1.8,
                         target_sum=1e4, cmap="viridis", source="clean",
                         limits=None):
    tids = _sim_time_indices(sim, "mu_true" if source == "clean" else "X")
    if not tids:
        warnings.warn(
            f"skipping {source} time-series plot; required expression arrays "
            "are missing",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    coords_all = [sim[f"coords_{i}"] for i in tids]
    expression = _timeseries_expression(
        sim, tids, gene, source=source, target_sum=target_sum)
    lim = _timeseries_limits(expression) if limits is None else limits
    times = np.asarray(sim.get("time_points", tids), dtype=float)
    fig = plt.figure(figsize=(3.0 * len(tids) + 1.7, 3.1))
    axes, side = _timeseries_axes(fig, len(tids))
    for ax, ti in zip(axes, tids):
        xyz = _coords3(sim[f"coords_{ti}"])
        ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2], c=expression[ti],
            s=point_size, cmap=cmap, vmin=lim[0], vmax=lim[1],
            alpha=0.78, linewidths=0,
        )
        _set_equal_axes(ax, coords_all)
        ax.view_init(elev=20, azim=-55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(f"t{ti}={times[ti]:g}", fontsize=8.5)
    sm = ScalarMappable(norm=Normalize(*lim), cmap=cmap)
    cbar = fig.colorbar(sm, cax=side)
    cbar.set_label(
        f"{source} log1p expression\n(target={target_sum:g})",
        fontsize=8,
    )
    label = "clean mean" if source == "clean" else "observed"
    fig.suptitle(f"gene_{gene} {label} time series", fontsize=10.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02)
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_timeseries_domains(sim, out_png, point_size=1.6):
    """Plot the domain-colored cell cloud at every simulated time point."""
    tids = _sim_time_indices(sim, "X")
    if not tids:
        warnings.warn(
            "skipping domain time-series plot; required X/domain arrays are missing",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    coords_all = [sim[f"coords_{i}"] for i in tids]
    domains = np.unique(np.concatenate([
        np.asarray(sim[f"domain_{i}"]) for i in tids
    ]))
    cmap = plt.get_cmap("tab10")
    colors = {int(domain): cmap(i % 10)
              for i, domain in enumerate(domains)}
    times = np.asarray(sim.get("time_points", tids), dtype=float)
    fig = plt.figure(figsize=(3.0 * len(tids) + 2.1, 3.1))
    axes, side = _timeseries_axes(fig, len(tids))
    for ax, ti in zip(axes, tids):
        xyz = _coords3(sim[f"coords_{ti}"])
        domain_values = np.asarray(sim[f"domain_{ti}"])
        for domain in domains:
            mask = domain_values == domain
            if mask.any():
                ax.scatter(
                    xyz[mask, 0], xyz[mask, 1], xyz[mask, 2],
                    s=point_size, c=[colors[int(domain)]], alpha=0.72,
                    linewidths=0,
                )
        _set_equal_axes(ax, coords_all)
        ax.view_init(elev=20, azim=-55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(f"t{ti}={times[ti]:g}", fontsize=8.5)
    handles = [Line2D(
        [0], [0], marker="o", color="none", label=f"domain {int(domain)}",
        markerfacecolor=colors[int(domain)], markeredgecolor="none",
        markersize=6,
    ) for domain in domains]
    side.set_axis_off()
    side.legend(handles=handles, loc="center left", frameon=False,
                fontsize=8, title="Domains", title_fontsize=8)
    fig.suptitle("Domain evolution over time", fontsize=10.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02)
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim_root", default="data/simulation")
    ap.add_argument("--combo", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--angles", default="-55,35,125")
    ap.add_argument("--top_genes", type=int, default=6)
    ap.add_argument("--point_size", type=float, default=1.8)
    ap.add_argument("--color_scope", choices=["gene_global", "per_mode"],
                    default="gene_global")
    ap.add_argument("--target_sum", type=float, default=1e4)
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--timeseries", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--observed-timeseries",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="also render observed-count expression time series")
    ap.add_argument("--domain-timeseries",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="render domain-colored cell-cloud time series")
    ap.add_argument("--timeseries-only", action="store_true",
                    help="skip multi-angle figures and only refresh time series")
    ap.add_argument(
        "--match-timeseries-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=("use the all-time coordinate bounds and clean/observed expression "
              "limits from the time-series plots for multi-angle figures"),
    )
    args = ap.parse_args()

    _configure_style()
    sim_root = Path(args.sim_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    angles = [float(x) for x in args.angles.split(",") if x.strip()]
    arrays, per_gene, sim_npz = load_combo(sim_root, args.combo)
    sim = (
        dict(np.load(sim_npz, allow_pickle=True))
        if sim_npz is not None else None
    )
    selected = select_genes_unified(per_gene, args.top_genes)
    write_selected_genes(selected, out_dir / "selected_genes.csv")
    if not args.timeseries_only:
        coord_reference = (
            _timeseries_coord_reference(sim)
            if args.match_timeseries_scale and sim is not None else None
        )
        for row in selected:
            gene = int(row["gene_idx"])
            path = out_dir / f"gene_{gene}_multiangle.png"
            color_limits = (
                _shared_timeseries_limits(
                    sim, gene, target_sum=args.target_sum,
                    include_observed=args.observed_timeseries,
                )
                if args.match_timeseries_scale and sim is not None else None
            )
            plot_gene_multiangle(
                arrays, row, angles, path,
                point_size=args.point_size, color_scope=args.color_scope,
                target_sum=args.target_sum, cmap=args.cmap,
                coord_reference=coord_reference,
                color_limits=color_limits,
            )
            print(f"saved gene PNG -> {path}")
    if args.timeseries and sim is not None:
        for row in selected:
            gene = int(row["gene_idx"])
            shared_limits = _shared_timeseries_limits(
                sim, gene, target_sum=args.target_sum,
                include_observed=args.observed_timeseries,
            )
            path = out_dir / f"timeseries_gene_{gene}.png"
            saved = plot_timeseries_gene(
                sim, gene, path, point_size=args.point_size,
                target_sum=args.target_sum, cmap=args.cmap,
                limits=shared_limits,
            )
            if saved:
                print(f"saved time PNG -> {path}")
            if args.observed_timeseries:
                observed_path = out_dir / f"timeseries_gene_{gene}_observed.png"
                observed_saved = plot_timeseries_gene(
                    sim, gene, observed_path, point_size=args.point_size,
                    target_sum=args.target_sum, cmap=args.cmap,
                    source="observed",
                    limits=shared_limits,
                )
                if observed_saved:
                    print(f"saved observed time PNG -> {observed_path}")
        if args.domain_timeseries:
            domain_path = out_dir / "timeseries_domains.png"
            if plot_timeseries_domains(sim, domain_path,
                                       point_size=args.point_size):
                print(f"saved domain time PNG -> {domain_path}")
    print(f"saved selection -> {out_dir / 'selected_genes.csv'}")


if __name__ == "__main__":
    main()
