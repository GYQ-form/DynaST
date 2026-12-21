"""Static visualization for simulated LOTO predictions.

Produces:
  1. domain_multiangle.png: truth/model/baseline 3D domain clouds by angle.
  2. top_genes_expression.png: truth/model/baseline expression clouds for genes
     where model spatial PCC improves over the linear baseline.
  3. selected_genes.csv: selected gene indices and per-gene scores.
  4. timeseries_domains.png / timeseries_gene_<g>.png when --sim_npz is given.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _coords3(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"coords must be 2-D, got {x.shape}")
    if x.shape[1] == 2:
        x = np.c_[x, np.zeros(x.shape[0])]
    if x.shape[1] > 3:
        x = x[:, :3]
    return x


def _load_per_gene(csv_path=None, json_path=None):
    if csv_path and Path(csv_path).exists():
        rows = []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append({
                    "gene_idx": int(row["gene_idx"]),
                    "model_spatial_pcc": float(row["model_spatial_pcc"]),
                    "baseline_spatial_pcc": float(row["baseline_spatial_pcc"]),
                    "model_spatial_ssim": float(row.get("model_spatial_ssim", "nan")),
                    "baseline_spatial_ssim": float(row.get("baseline_spatial_ssim", "nan")),
                })
        return rows
    if json_path and Path(json_path).exists():
        with open(json_path) as f:
            obj = json.load(f)
        pg = obj.get("_per_gene", {})
        model = pg.get("model_spatial_pcc", [])
        base = pg.get("baseline_spatial_pcc", [])
        model_ssim = pg.get("model_spatial_ssim", [float("nan")] * len(model))
        base_ssim = pg.get("baseline_spatial_ssim", [float("nan")] * len(model))
        return [
            {
                "gene_idx": i,
                "model_spatial_pcc": float(model[i]),
                "baseline_spatial_pcc": float(base[i]),
                "model_spatial_ssim": float(model_ssim[i]),
                "baseline_spatial_ssim": float(base_ssim[i]),
            }
            for i in range(min(len(model), len(base)))
        ]
    return []


def _set_equal_axes(ax, coords_list):
    pts = np.concatenate([_coords3(c) for c in coords_list], axis=0)
    lo = pts.min(0)
    hi = pts.max(0)
    center = (lo + hi) / 2
    radius = max(float((hi - lo).max()) / 2, 1e-6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def plot_domain_multiangle(arr, out_path, angles, point_size=1.5):
    sources = [
        ("truth", arr["X_true"], arr["domain_true"]),
        ("model", arr["X_pred"], arr["domain_pred"]),
        ("baseline", arr["X_lin"], arr["domain_pred"]),
    ]
    coords_all = [s[1] for s in sources]
    domains = np.unique(np.concatenate([np.asarray(s[2]) for s in sources]))
    cmap = plt.get_cmap("tab10")
    colors = {int(d): cmap(int(d) % 10) for d in domains}

    fig = plt.figure(figsize=(3.2 * len(angles), 7.2), dpi=220)
    for r, (name, coords, dom) in enumerate(sources):
        xyz = _coords3(coords)
        dom = np.asarray(dom)
        for c, azim in enumerate(angles):
            ax = fig.add_subplot(len(sources), len(angles), r * len(angles) + c + 1,
                                 projection="3d")
            for d in domains:
                m = dom == d
                if m.any():
                    ax.scatter(xyz[m, 0], xyz[m, 1], xyz[m, 2],
                               s=point_size, c=[colors[int(d)]], alpha=0.72,
                               linewidths=0)
            _set_equal_axes(ax, coords_all)
            ax.view_init(elev=20, azim=float(azim))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_zlabel("")
            ax.set_title(f"{name} az={azim}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _select_genes(per_gene, top_genes):
    rows = []
    for row in per_gene:
        m = row["model_spatial_pcc"]
        b = row["baseline_spatial_pcc"]
        if np.isfinite(m) and np.isfinite(b):
            out = dict(row)
            out["pcc_gap"] = float(m - b)
            rows.append(out)
    if not rows:
        return []
    positive = [r for r in rows if r["pcc_gap"] > 0]
    pool = positive if positive else rows
    pool.sort(key=lambda r: r["pcc_gap"], reverse=True)
    return pool[:top_genes]


def plot_top_genes(arr, selected, out_path, point_size=2.0):
    if not selected:
        return False
    sources = [
        ("truth", arr["X_true"], arr["x_true"]),
        ("model", arr["X_pred"], arr["x_hat"]),
        ("baseline", arr["X_lin"], arr["x_lin"]),
    ]
    coords_all = [s[1] for s in sources]
    fig = plt.figure(figsize=(8.6, 2.4 * len(selected)), dpi=220)
    for r, row in enumerate(selected):
        g = int(row["gene_idx"])
        vals = np.concatenate([np.asarray(expr)[:, g] for _, _, expr in sources])
        vmin, vmax = np.nanquantile(vals, [0.02, 0.98])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals) + 1e-6)
        for c, (name, coords, expr) in enumerate(sources):
            xyz = _coords3(coords)
            val = np.asarray(expr)[:, g]
            ax = fig.add_subplot(len(selected), 3, r * 3 + c + 1,
                                 projection="3d")
            sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=val, s=point_size,
                            cmap="viridis", vmin=vmin, vmax=vmax, alpha=0.78,
                            linewidths=0)
            _set_equal_axes(ax, coords_all)
            ax.view_init(elev=20, azim=-55)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            title = f"{name} gene_{g}"
            if c == 0:
                title += f" gap={row['pcc_gap']:.3f}"
            ax.set_title(title, fontsize=8.5)
            if c == 2:
                fig.colorbar(sc, ax=ax, shrink=0.58, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _sim_time_indices(sim):
    out = []
    i = 0
    while f"coords_{i}" in sim and f"domain_{i}" in sim and f"X_{i}" in sim:
        out.append(i)
        i += 1
    return out


def plot_timeseries_domains(sim, out_path, target_idx=None, point_size=1.6):
    tids = _sim_time_indices(sim)
    if not tids:
        return False
    coords_all = [sim[f"coords_{i}"] for i in tids]
    domains = np.unique(np.concatenate([np.asarray(sim[f"domain_{i}"]) for i in tids]))
    cmap = plt.get_cmap("tab10")
    colors = {int(d): cmap(int(d) % 10) for d in domains}
    time_points = np.asarray(sim.get("time_points", tids), dtype=float)

    fig = plt.figure(figsize=(3.0 * len(tids), 2.8), dpi=220)
    for c, ti in enumerate(tids):
        xyz = _coords3(sim[f"coords_{ti}"])
        dom = np.asarray(sim[f"domain_{ti}"])
        ax = fig.add_subplot(1, len(tids), c + 1, projection="3d")
        for d in domains:
            m = dom == d
            if m.any():
                ax.scatter(xyz[m, 0], xyz[m, 1], xyz[m, 2],
                           s=point_size, c=[colors[int(d)]], alpha=0.72,
                           linewidths=0)
        _set_equal_axes(ax, coords_all)
        ax.view_init(elev=20, azim=-55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        title = f"t{ti}={time_points[ti]:g}"
        if target_idx is not None and ti == int(target_idx):
            title += " (held-out)"
            ax.set_title(title, fontsize=8.5, color="#b00020")
        else:
            ax.set_title(title, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_timeseries_gene(sim, gene_idx, out_path, target_idx=None, point_size=1.8):
    tids = _sim_time_indices(sim)
    if not tids:
        return False
    coords_all = [sim[f"coords_{i}"] for i in tids]
    vals = np.concatenate([np.asarray(sim[f"X_{i}"])[:, gene_idx] for i in tids])
    vmin, vmax = np.nanquantile(vals, [0.02, 0.98])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals) + 1e-6)
    time_points = np.asarray(sim.get("time_points", tids), dtype=float)

    fig = plt.figure(figsize=(3.0 * len(tids), 2.8), dpi=220)
    for c, ti in enumerate(tids):
        xyz = _coords3(sim[f"coords_{ti}"])
        val = np.asarray(sim[f"X_{ti}"])[:, gene_idx]
        ax = fig.add_subplot(1, len(tids), c + 1, projection="3d")
        sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=val,
                        s=point_size, cmap="viridis", vmin=vmin, vmax=vmax,
                        alpha=0.78, linewidths=0)
        _set_equal_axes(ax, coords_all)
        ax.view_init(elev=20, azim=-55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        title = f"gene_{gene_idx} t{ti}={time_points[ti]:g}"
        if target_idx is not None and ti == int(target_idx):
            title += " *"
            ax.set_title(title, fontsize=8.0, color="#b00020")
        else:
            ax.set_title(title, fontsize=8.0)
        if c == len(tids) - 1:
            fig.colorbar(sc, ax=ax, shrink=0.58, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--sim_npz", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--per_gene_csv", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_idx", type=int, default=None)
    ap.add_argument("--angles", default="0,90,180,270")
    ap.add_argument("--top_genes", type=int, default=6)
    ap.add_argument("--point_size", type=float, default=1.8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = dict(np.load(args.npz, allow_pickle=True))
    angles = [float(x) for x in args.angles.split(",") if x.strip()]
    target_idx = args.target_idx
    if target_idx is None and args.json and Path(args.json).exists():
        with open(args.json) as f:
            target_idx = json.load(f).get("target_idx")
    if target_idx is None and "target_idx" in arr:
        target_idx = int(np.asarray(arr["target_idx"]).reshape(-1)[0])

    plot_domain_multiangle(
        arr, out_dir / "domain_multiangle.png", angles,
        point_size=args.point_size)

    per_gene = _load_per_gene(args.per_gene_csv, args.json)
    selected = _select_genes(per_gene, args.top_genes)
    with open(out_dir / "selected_genes.csv", "w", newline="") as f:
        fieldnames = [
            "gene_idx", "model_spatial_pcc", "baseline_spatial_pcc",
            "model_spatial_ssim", "baseline_spatial_ssim", "pcc_gap",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow(row)
    made_expr = plot_top_genes(
        arr, selected, out_dir / "top_genes_expression.png",
        point_size=args.point_size)
    print(f"saved domain figure -> {out_dir / 'domain_multiangle.png'}")
    if made_expr:
        print(f"saved gene figure   -> {out_dir / 'top_genes_expression.png'}")
    else:
        print("no finite per-gene PCC rows; skipped gene expression figure")
    print(f"saved gene list    -> {out_dir / 'selected_genes.csv'}")

    if args.sim_npz:
        sim = dict(np.load(args.sim_npz, allow_pickle=True))
        if plot_timeseries_domains(
                sim, out_dir / "timeseries_domains.png",
                target_idx=target_idx, point_size=args.point_size):
            print(f"saved time domains -> {out_dir / 'timeseries_domains.png'}")
        for row in selected:
            g = int(row["gene_idx"])
            out_path = out_dir / f"timeseries_gene_{g}.png"
            if plot_timeseries_gene(
                    sim, g, out_path, target_idx=target_idx,
                    point_size=args.point_size):
                print(f"saved time gene    -> {out_path}")


if __name__ == "__main__":
    main()
