"""Draw the paper-style DynaST model architecture figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Arc,
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)


OUT_STEM = Path("docs/figures/dynast_model_architecture_nbt")
RNG = np.random.default_rng(7)

TEXT = "#1f2933"
MUTED = "#667085"
GRAY = "#c9ced6"
LIGHT_GRAY = "#f7f8fa"
GOLD = "#d7a827"
BLUE = "#4c78a8"
ORANGE = "#e68a2e"
PALE_YELLOW = "#fff4cf"
PALE_BLUE = "#eaf4ff"

TISSUE_COLORS = [
    "#9ecae1",  # light blue
    "#f6b26b",  # orange
    "#c5b0d5",  # purple
    "#a8ddb5",  # green
    "#fb9a99",  # red
    "#f7b6d2",  # pink
]


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def rounded_box(ax, xy, w, h, *, fc="white", ec=GRAY, lw=1.0,
                ls="-", radius=0.08, zorder=0):
    patch = FancyBboxPatch(
        xy, w, h,
        boxstyle=f"round,pad=0.015,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, *, color=GRAY, lw=1.5, ls="-", rad=0.0,
          mutation_scale=13, zorder=5, alpha=1.0):
    a = FancyArrowPatch(
        start, end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_clock(ax, x, y, r=0.12):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=GRAY, lw=1.1))
    ax.plot([x, x], [y, y + r * 0.55], color=MUTED, lw=0.8)
    ax.plot([x, x + r * 0.43], [y, y - r * 0.25], color=MUTED, lw=0.8)


def projected_cloud(cx, cy, sx=0.42, sy=0.28, rot=0.0, n=96, flatten=0.18):
    groups = RNG.integers(0, len(TISSUE_COLORS), size=n)
    base = RNG.normal(size=(n, 3))
    base[:, 0] *= sx
    base[:, 1] *= sy
    base[:, 2] *= sy * flatten
    c, s = np.cos(rot), np.sin(rot)
    x = c * base[:, 0] - s * base[:, 1] + base[:, 2] * 0.65
    y = s * base[:, 0] + c * base[:, 1] + base[:, 2] * 0.38
    return cx + x, cy + y, groups


def draw_cell_cloud(ax, cx, cy, *, sx=0.42, sy=0.28, rot=0.0, n=96,
                    alpha=0.88, hollow=False, dashed=False, size=18,
                    zorder=3):
    x, y, groups = projected_cloud(cx, cy, sx=sx, sy=sy, rot=rot, n=n)
    if dashed:
        ax.add_patch(Circle(
            (cx, cy), max(sx, sy) * 1.22, facecolor="none",
            edgecolor="#9aa4b2", linestyle=(0, (3, 2)), lw=1.1, zorder=zorder - 1))
    for k, color in enumerate(TISSUE_COLORS):
        m = groups == k
        if hollow:
            ax.scatter(
                x[m], y[m], s=size, facecolors="none", edgecolors=color,
                linewidths=1.0, alpha=alpha, zorder=zorder)
        else:
            ax.scatter(
                x[m], y[m], s=size, c=color, edgecolors="white",
                linewidths=0.35, alpha=alpha, zorder=zorder)


def draw_heatmap(ax, x, y, w, h, rows=5, cols=24, cmap="viridis",
                 border=True, zorder=4):
    vals = np.linspace(0, 1, cols)[None, :] * 0.6 + RNG.random((rows, cols)) * 0.4
    ax.imshow(
        vals, extent=(x, x + w, y, y + h), origin="lower",
        cmap=cmap, aspect="auto", interpolation="nearest", zorder=zorder)
    if border:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none",
                               edgecolor="#475467", lw=0.7, zorder=zorder + 1))


def draw_funnel(ax, x, y, w, h, *, reverse=False, color="#d9e2ec"):
    widths = np.linspace(h, h * 0.35, 4)
    if reverse:
        widths = widths[::-1]
    gap = w / 4.3
    for i, hh in enumerate(widths):
        xi = x + i * gap
        rect = FancyBboxPatch(
            (xi, y - hh / 2), gap * 0.72, hh,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=color, edgecolor="#aeb8c4", lw=0.8, zorder=3)
        ax.add_patch(rect)


def draw_latent_dots(ax, cx, cy, *, n=7, radius=0.035, color="#486581",
                     spread=0.18, hollow=False, zorder=5):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for i, a in enumerate(angles):
        rr = spread * (0.35 + 0.65 * (i % 3) / 2)
        x = cx + rr * np.cos(a)
        y = cy + rr * np.sin(a) * 0.65
        ax.add_patch(Circle(
            (x, y), radius,
            facecolor=("white" if hollow else color),
            edgecolor=color, lw=1.0, zorder=zorder))


def draw_left_panel(ax):
    ax.text(0.35, 8.55, "Observed 3D spatial omics", fontsize=13,
            fontweight="bold", color=TEXT)
    ax.text(0.35, 8.25, "Sparse developmental timepoints",
            fontsize=9.5, color=MUTED)
    ax.plot([0.58, 0.58], [1.35, 7.75], color="#d0d5dd", lw=1.3, zorder=1)
    labels = [
        (r"$t_1$ = E14h", 7.35, 0.00, 0.43, 0.27),
        (r"$t_2$ = L1", 5.55, 0.18, 0.48, 0.30),
        (r"$t_3$ = L2", 3.75, -0.15, 0.52, 0.33),
        (r"$t_4$ = L3", 1.95, 0.28, 0.58, 0.36),
    ]
    for i, (lab, y, rot, sx, sy) in enumerate(labels):
        draw_clock(ax, 0.58, y, 0.12)
        draw_cell_cloud(ax, 1.78, y, sx=sx, sy=sy, rot=rot, n=95, size=16)
        ax.text(0.78, y + 0.38, lab, fontsize=10.5, color=TEXT, va="center")
        if i < len(labels) - 1:
            arrow(ax, (0.58, y - 0.25), (0.58, y - 1.25),
                  color="#d0d5dd", lw=1.2, mutation_scale=8)
    ax.text(0.35, 0.72, "Cells colored by tissue type",
            fontsize=8.7, color=MUTED)
    for i, c in enumerate(TISSUE_COLORS):
        ax.add_patch(Circle((0.38 + i * 0.28, 0.42), 0.055,
                            facecolor=c, edgecolor="white", lw=0.4))


def draw_stage1(ax):
    x, y, w, h = 3.48, 5.25, 7.82, 3.1
    rounded_box(ax, (x, y), w, h, fc=LIGHT_GRAY, ec="#98a2b3",
                lw=1.2, ls=(0, (4, 3)), radius=0.10, zorder=0)
    ax.text(x + 0.2, y + h - 0.32,
            "Stage 1: per-timepoint VAE (frozen in Stage 2)",
            fontsize=11.2, fontweight="bold", color=TEXT)

    draw_cell_cloud(ax, x + 0.68, y + 1.92, sx=0.28, sy=0.18, rot=0.2,
                    n=50, size=13)
    draw_funnel(ax, x + 1.15, y + 1.92, 1.35, 0.92, reverse=False)
    arrow(ax, (x + 2.48, y + 1.92), (x + 2.95, y + 1.92),
          color="#98a2b3", lw=1.4)
    draw_latent_dots(ax, x + 3.27, y + 1.92, n=7, spread=0.18)
    ax.text(x + 0.28, y + 2.55, "Encoder: spatial omics " + r"$\rightarrow$ latent $z$",
            fontsize=9.3, color=TEXT)

    draw_latent_dots(ax, x + 0.72, y + 0.78, n=7, spread=0.17)
    draw_funnel(ax, x + 1.15, y + 0.78, 1.35, 0.92, reverse=True,
                color="#e4ecf5")
    arrow(ax, (x + 2.48, y + 0.78), (x + 2.98, y + 0.78),
          color="#98a2b3", lw=1.4)
    draw_heatmap(ax, x + 3.15, y + 0.50, 1.72, 0.56, rows=5, cols=26)
    ax.text(x + 0.28, y + 1.22, "Decoder: " + r"$z$ $\rightarrow$ gene expression",
            fontsize=9.3, color=TEXT)

    ax.text(x + 5.28, y + 2.48, "raw counts", fontsize=8.6, color=MUTED)
    ax.text(x + 5.28, y + 2.19, "ZINB likelihood", fontsize=8.6, color=MUTED)
    ax.text(x + 5.28, y + 1.90, "posterior mean " + r"$\mu$ to Stage 2",
            fontsize=8.6, color=MUTED)
    arrow(ax, (x + 3.42, y + 1.72), (x + 5.05, y + 2.05),
          color="#c1c7d0", lw=1.0, mutation_scale=8)
    return (x + 3.28, y + 1.92), (x + 0.68, y + 0.78)


def draw_stage2(ax):
    x, y, w, h = 3.48, 0.58, 7.82, 4.35
    rounded_box(ax, (x, y), w, h, fc="white", ec=GOLD, lw=3.0,
                radius=0.10, zorder=0)
    rounded_box(ax, (x + 0.08, y + 0.08), w - 0.16, h - 0.16,
                fc="none", ec=BLUE, lw=2.0, radius=0.08, zorder=1)
    rounded_box(ax, (x + 0.48, y + h - 0.55), 6.88, 0.38,
                fc="#fff2c7", ec=GOLD, lw=1.0, radius=0.06, zorder=2)
    ax.text(x + w / 2, y + h - 0.36,
            "Continuous spatiotemporal dynamics in 4D",
            fontsize=11.4, fontweight="bold", ha="center", va="center",
            color=TEXT)
    ax.text(x + w / 2, y + h - 0.82,
            "Neural ODEs learn smooth trajectories between sparse observations",
            fontsize=9.2, ha="center", color=MUTED)

    # Latent ODE curve.
    t = np.linspace(0, 1, 160)
    cx = x + 0.75 + 2.85 * t
    cy = y + 2.10 + 0.52 * np.sin(1.4 * np.pi * t - 0.25) - 0.18 * t
    ax.plot(cx, cy, color=ORANGE, lw=2.2, zorder=3)
    solid_ts = [0.02, 0.34, 0.68, 0.98]
    for i, tt in enumerate(solid_ts, start=1):
        px = x + 0.75 + 2.85 * tt
        py = y + 2.10 + 0.52 * np.sin(1.4 * np.pi * tt - 0.25) - 0.18 * tt
        ax.add_patch(Circle((px, py), 0.075, facecolor=ORANGE,
                            edgecolor="white", lw=0.8, zorder=5))
        ax.text(px, py + 0.20, rf"$z_{i}$", fontsize=9.0,
                ha="center", color=TEXT)
    for tt in [0.20, 0.52, 0.83]:
        px = x + 0.75 + 2.85 * tt
        py = y + 2.10 + 0.52 * np.sin(1.4 * np.pi * tt - 0.25) - 0.18 * tt
        ax.add_patch(Circle((px, py), 0.075, facecolor="white",
                            edgecolor=ORANGE, lw=1.5, zorder=5))
        ax.text(px, py - 0.25, r"$z^*$", fontsize=8.5,
                ha="center", color=TEXT)
    rounded_box(ax, (x + 0.95, y + 0.78), 2.3, 0.52,
                fc=PALE_YELLOW, ec="#e2b44b", lw=0.9, radius=0.05, zorder=2)
    ax.text(x + 2.10, y + 1.04, r"$dz/dt = f_\theta(z,t)$",
            fontsize=12.0, ha="center", va="center", color=TEXT)
    ax.text(x + 1.32, y + 3.08, "Latent ODE", fontsize=10.5,
            fontweight="bold", color=TEXT)

    # Coordinate flow ODE.
    base_x = x + 5.22
    base_y = y + 2.28
    for i, (dx, dy, sc, rot) in enumerate([
        (0.00, 0.10, 0.32, 0.2),
        (0.55, -0.02, 0.35, 0.42),
        (1.10, 0.18, 0.39, 0.15),
    ]):
        draw_cell_cloud(ax, base_x + dx, base_y + dy, sx=sc, sy=sc * 0.62,
                        rot=rot, n=55, size=11, alpha=0.62, zorder=3 + i)
        if i < 2:
            arrow(ax, (base_x + dx + 0.35, base_y + dy + 0.02),
                  (base_x + dx + 0.58, base_y + dy + 0.04),
                  color=BLUE, lw=1.5, mutation_scale=10)
    rounded_box(ax, (x + 5.12, y + 0.78), 2.28, 0.52,
                fc=PALE_BLUE, ec="#9cc7ef", lw=0.9, radius=0.05, zorder=2)
    ax.text(x + 6.26, y + 1.04, r"$dX/dt = v_\theta(X,t)$",
            fontsize=12.0, ha="center", va="center", color=TEXT)
    ax.text(x + 5.32, y + 3.08, "Coordinate flow ODE", fontsize=10.5,
            fontweight="bold", color=TEXT)
    return (x + 0.80, y + 2.08), (x + 3.65, y + 2.08), (x + 6.95, y + 2.28)


def draw_right_panel(ax):
    ax.text(11.65, 8.55, "Predicted at any " + r"$t^* \in [t_1, t_4]$",
            fontsize=13, fontweight="bold", color=TEXT)
    ax.text(11.65, 8.25, "Unobserved 3D cell states + expression",
            fontsize=9.5, color=MUTED)
    rows = [
        (r"$t^*_1 \approx 25h$", 7.10, 0.38, 0.46),
        (r"$t^*_2 \approx 48h$", 4.78, -0.18, 0.52),
        (r"$t^*_3 \approx 78h$", 2.46, 0.28, 0.58),
    ]
    for lab, y, rot, sc in rows:
        draw_cell_cloud(ax, 12.72, y, sx=sc, sy=sc * 0.62, rot=rot,
                        n=92, alpha=0.55, hollow=True, dashed=True,
                        size=17, zorder=3)
        ax.text(11.72, y + 0.63, lab, fontsize=10.3, color=TEXT)
        draw_heatmap(ax, 14.05, y - 0.32, 1.20, 0.62, rows=5, cols=18)
        ax.text(14.05, y + 0.46, "3-5 genes", fontsize=8.0, color=MUTED)
        arrow(ax, (13.38, y), (13.95, y), color="#b7bec8", lw=1.1,
              mutation_scale=10)


def main():
    fig, ax = setup()
    ax.text(8.0, 8.92, "DynaST: continuous 4D spatial-omics prediction",
            fontsize=15.0, fontweight="bold", color=TEXT, va="top",
            ha="center")

    ax.plot([3.22, 3.22], [0.45, 8.55], color="#eef0f3", lw=1.0)
    ax.plot([11.48, 11.48], [0.45, 8.55], color="#eef0f3", lw=1.0)

    draw_left_panel(ax)
    stage1_z, decoder_z = draw_stage1(ax)
    ode_in, ode_out, flow_out = draw_stage2(ax)
    draw_right_panel(ax)

    # Cross-stage connections kept in the inter-stage gap to avoid obscuring
    # the latent trajectory and expression panels.
    arrow(ax, (stage1_z[0], 5.24), (stage1_z[0], 4.95),
          color="#6b7280", lw=2.8, mutation_scale=16)
    ax.text(stage1_z[0] + 0.15, 5.00, "encoded " + r"$z$",
            fontsize=8.5, color="#6b7280", va="center")
    arrow(ax, (ode_out[0] + 0.10, 4.95), (decoder_z[0] + 0.05, 5.24),
          color="#6b7280", lw=1.5, ls=(0, (4, 3)), rad=0.18,
          mutation_scale=12, alpha=0.8, zorder=2)
    ax.text(7.25, 5.00, "decode at any " + r"$t^*$",
            fontsize=8.8, color="#6b7280", va="center")
    arrow(ax, (flow_out[0] + 0.22, flow_out[1]), (11.65, 4.78),
          color="#98a2b3", lw=1.6, mutation_scale=12)

    ax.text(0.35, 0.15,
            "Vector schematic. Tissue colors are illustrative; latent dynamics use posterior mean states.",
            fontsize=7.8, color="#8a94a6")

    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".svg"))
    fig.savefig(OUT_STEM.with_suffix(".pdf"))
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
