"""Plot 9-combo x 3-mode model-minus-baseline heatmaps as SVG."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DYNAMICS = ("sine", "vdp", "cubic")
GEOMETRIES = ("shear", "pulse", "twist")
MODES = ("backward", "interp", "extrap")


def _combo_from_row(row):
    latent = row["latent"]
    if latent.startswith("corr_"):
        latent = latent[5:]
    return f"corr_{latent}_{row['geom']}"


def load_summary(path: Path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[(_combo_from_row(row), row["mode"])] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    rows = load_summary(Path(args.summary_csv))
    combos = [f"corr_{dyn}_{geom}" for dyn in DYNAMICS for geom in GEOMETRIES]
    labels = [c.replace("corr_", "").replace("_", " × ") for c in combos]
    specs = (
        ("Matching score delta", lambda r: float(r["fgw_baseline"]) - float(r["fgw_model"])),
        ("SVG-Jaccard delta", lambda r: float(r["svg_delta"])),
        ("Moran's I corr delta", lambda r: float(r["morans_delta"])),
    )
    matrices = []
    for _, getter in specs:
        matrix = np.full((len(combos), len(MODES)), np.nan)
        for i, combo in enumerate(combos):
            for j, mode in enumerate(MODES):
                row = rows.get((combo, mode))
                if row is not None:
                    matrix[i, j] = getter(row)
        matrices.append(matrix)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 5.6), constrained_layout=True)
    for idx, (ax, (title, _), matrix) in enumerate(zip(axes, specs, matrices)):
        vmax = max(float(np.nanmax(np.abs(matrix))), 1e-6)
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(MODES)), [m.capitalize() for m in MODES], fontsize=8)
        ax.set_yticks(range(len(combos)))
        if idx == 0:
            ax.set_yticklabels(labels, fontsize=8)
        else:
            ax.set_yticklabels([])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value):
                    star = "*" if value > 0 else ""
                    color = "white" if abs(value) > 0.55 * vmax else "black"
                    ax.text(j, i, f"{value:.3f}{star}", ha="center", va="center",
                            fontsize=6.8, color=color)
        ax.set_xlabel("LOTO mode", fontsize=8.5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
        cbar.set_label("Model improvement (>0 better)", fontsize=7.5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"saved heatmap -> {out}")


if __name__ == "__main__":
    main()
