#!/usr/bin/env python3
"""Parametric vector Hair Follicle anatomical schematics (Style C, v5 larger pure-black typography) for Fig. 5j."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

WT_FILL = "#B4E1DA"
WT_EDGE = "#156B61"
WT_NUC = "#6BBBAE"

KO_FILL = "#F3BCB1"
KO_EDGE = "#A33E2D"
KO_NUC = "#DB8779"

IRS_FILL = "#F5D99B"
IRS_EDGE = "#9F7326"
IRS_NUC = "#D4A75A"

ORS_FILL = "#F3EADF"
ORS_EDGE = "#A88D70"

EPI_FILL = "#EED5BD"
EPI_EDGE = "#9A7452"

DP_FILL = "#7BA3CC"
DP_EDGE = "#2D527A"

JAG_COL = "#B83372"
AQP_COL = "#1E6FA8"
GOLD_X = "#E5A524"
BLACK_TXT = "#000000"
DIV_GRAY = "#B8C4CC"


def _organic_cell(
    ax: plt.Axes,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    fill: str,
    edge: str,
    nuc_col: str | None = None,
    lw: float = 1.25,
    ruffle: float = 0.04,
    phase: float = 0.4,
    highlight: bool = True,
    zorder: int = 4,
) -> None:
    t = np.linspace(0, 2 * np.pi, 72, endpoint=True)
    mod = 1.0 + ruffle * np.cos(3 * t + phase) + 0.5 * ruffle * np.sin(5 * t - phase)
    xs = cx + rx * mod * np.cos(t)
    ys = cy + ry * mod * np.sin(t)
    ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, facecolor=fill, edgecolor=edge, lw=lw, zorder=zorder))

    if highlight:
        th = np.linspace(1.85, 2.75, 20)
        hx = cx + 0.76 * rx * np.cos(th)
        hy = cy + 0.76 * ry * np.sin(th)
        ax.plot(hx, hy, color="white", lw=0.95, alpha=0.68, solid_capstyle="round", zorder=zorder + 0.2)

    if nuc_col is not None:
        nrx, nry = 0.44 * rx, 0.42 * ry
        nt = np.linspace(0, 2 * np.pi, 48)
        indent = 1.0 - 0.12 * np.exp(-((nt - 0.8) / 0.55) ** 2)
        nx = cx + nrx * indent * np.cos(nt)
        ny = cy + nry * indent * np.sin(nt)
        ax.add_patch(Polygon(np.column_stack([nx, ny]), closed=True, facecolor=nuc_col, edgecolor=edge, lw=0.65, alpha=0.88, zorder=zorder + 0.4))
        ax.add_patch(Circle((cx + 0.11 * rx, cy - 0.04 * ry), min(nrx, nry) * 0.22, facecolor=edge, edgecolor="none", alpha=0.45, zorder=zorder + 0.5))


def _pointer_label(
    ax: plt.Axes,
    tip_xy: tuple[float, float],
    txt_xy: tuple[float, float],
    text: str,
    color: str = BLACK_TXT,
    fontsize: float = 7.3,
    bold: bool = False,
    ha: str = "center",
    va: str = "center",
    zorder: int = 12,
) -> None:
    ax.annotate(
        text,
        xy=tip_xy,
        xytext=txt_xy,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=ha,
        va=va,
        arrowprops=dict(arrowstyle="-", color="#000000", lw=0.85, shrinkA=1, shrinkB=1),
        zorder=zorder,
    )


def _draw_mini_follicle_locator(ax: plt.Axes, focus_zone: int) -> None:
    epi_l = Polygon([(2.0, 84), (8.2, 84), (9.0, 74), (7.0, 74), (6.5, 79), (2.0, 79)], closed=True, facecolor=EPI_FILL, edgecolor=EPI_EDGE, lw=0.85, zorder=2)
    epi_r = Polygon([(20.0, 84), (13.8, 84), (13.0, 74), (15.0, 74), (15.5, 79), (20.0, 79)], closed=True, facecolor=EPI_FILL, edgecolor=EPI_EDGE, lw=0.85, zorder=2)
    ax.add_patch(epi_l)
    ax.add_patch(epi_r)
    ax.text(11.0, 94.5, "Hair follicle", ha="center", va="center", fontsize=7.3, fontweight="bold", color=BLACK_TXT)

    ys = np.linspace(16, 75, 50)
    bulb_swell = 2.6 * np.exp(-((ys - 23.0) / 9.0) ** 2)
    hw = 3.8 + bulb_swell
    pts_out = np.vstack([
        np.column_stack([11.0 - hw, ys]),
        np.column_stack([11.0 + hw[::-1], ys[::-1]]),
    ])
    ax.add_patch(Polygon(pts_out, closed=True, facecolor=ORS_FILL, edgecolor=ORS_EDGE, lw=0.95, zorder=2))

    ax.add_patch(Polygon([
        (8.6, 22), (13.4, 22), (13.0, 72), (9.0, 72)
    ], closed=True, facecolor=IRS_FILL, edgecolor=IRS_EDGE, lw=0.7, alpha=0.85, zorder=3))

    y_shaft_tip = (55, 73, 88)[focus_zone]
    ax.add_patch(Polygon([
        (9.8, 25), (12.2, 25), (11.8, y_shaft_tip), (10.2, y_shaft_tip)
    ], closed=True, facecolor=WT_FILL, edgecolor=WT_EDGE, lw=0.75, zorder=4))

    t = np.linspace(0, 2 * np.pi, 32)
    ax.add_patch(Polygon(np.column_stack([11.0 + 1.6 * np.sin(t), 19.5 + 4.2 * np.cos(t)]), closed=True, facecolor=DP_FILL, edgecolor=DP_EDGE, lw=0.8, zorder=5))

    zone_specs = [
        (21, 41, "#A84E2C", "Suprabulbar\nemergence"),
        (40, 62, "#8D2B5D", "Mid-follicle\nshaft column"),
        (65, 89, "#A32F44", "Hair canal &\nepidermis"),
    ]
    y_lo, y_hi, z_col, z_txt = zone_specs[focus_zone]
    cone = Polygon([(16.2, y_hi), (24.2, 88), (24.2, 11), (16.2, y_lo)], closed=True, facecolor=z_col, edgecolor="none", alpha=0.08, zorder=1)
    ax.add_patch(cone)
    ax.plot([16.2, 24.2], [y_hi, 88], color=z_col, lw=0.75, ls="--", alpha=0.70, zorder=2)
    ax.plot([16.2, 24.2], [y_lo, 11], color=z_col, lw=0.75, ls="--", alpha=0.70, zorder=2)
    hl = FancyBboxPatch((5.8, y_lo), 10.4, y_hi - y_lo, boxstyle="round,pad=0.3,rounding_size=1.8", facecolor="none", edgecolor=z_col, lw=1.3, zorder=8)
    ax.add_patch(hl)
    ax.text(11.0, 6.2, z_txt, ha="center", va="center", fontsize=6.9, fontweight="bold", color=z_col)


def _draw_receptor_jag1(ax: plt.Axes, x0: float, y0: float, dx: float, dy: float, zorder: int = 8) -> None:
    ax.plot([x0, x0 + dx], [y0, y0 + dy], color="#7A1D4D", lw=1.35, zorder=zorder)
    ax.add_patch(Circle((x0 + 1.18 * dx, y0 + 1.18 * dy), 1.38, facecolor=JAG_COL, edgecolor="#5A1137", lw=0.65, zorder=zorder + 0.2))


def _draw_channel_aqp3(ax: plt.Axes, cx: float, cy: float, angle_deg: float = 0.0, zorder: int = 8) -> None:
    el1 = Ellipse((cx, cy + 0.65), 2.55, 1.45, angle=angle_deg, facecolor="#6DB5E8", edgecolor="#164A70", lw=0.65, zorder=zorder)
    el2 = Ellipse((cx, cy - 0.65), 2.55, 1.45, angle=angle_deg, facecolor=AQP_COL, edgecolor="#164A70", lw=0.65, zorder=zorder)
    ax.add_patch(el1)
    ax.add_patch(el2)


def draw_style_c(ax: plt.Axes, group_idx: int) -> None:
    """Multi-scale whole-follicle locator (left) + zoomed epithelial-layer cutaway (WT vs Foxn1-KO) with crisp large labels."""
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 99)
    ax.axis("off")

    _draw_mini_follicle_locator(ax, group_idx)
    ax.plot([64.0, 64.0], [8, 90], color=DIV_GRAY, lw=1.05, ls="--", zorder=2)

    if group_idx == 0:
        for xc, is_ko in [(43.2, False), (85.0, True)]:
            t = np.linspace(0, np.pi, 30)
            dp_pts = np.column_stack([xc + 4.8 * np.cos(t), 12 + 12.0 * np.sin(t)])
            ax.add_patch(Polygon(dp_pts, closed=True, facecolor=DP_FILL, edgecolor=DP_EDGE, lw=1.0, zorder=3))
            ax.text(xc, 16.5, "DP", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=6)

            for sgn in (-1, 1):
                for cy in (24, 38, 52, 66):
                    _organic_cell(ax, xc + sgn * 15.0, cy, 2.6, 6.2, ORS_FILL, ORS_EDGE, nuc_col=None, lw=0.85, ruffle=0.02, zorder=3)
                for cy in (26, 41, 56, 70):
                    _organic_cell(ax, xc + sgn * 10.1, cy, 2.8, 6.6, IRS_FILL, IRS_EDGE, nuc_col=IRS_NUC, lw=1.05, ruffle=0.03, zorder=4)

            c_fill = KO_FILL if is_ko else WT_FILL
            c_edge = KO_EDGE if is_ko else WT_EDGE
            c_nuc = KO_NUC if is_ko else WT_NUC
            for cy in (33, 49, 65):
                for sx in (-3.1, 3.1):
                    _organic_cell(ax, xc + sx, cy, 3.35, 7.0, c_fill, c_edge, nuc_col=c_nuc, lw=1.15, ruffle=0.04, zorder=5)

            if not is_ko:
                for sgn in (-1, 1):
                    ax.plot([xc + sgn * 6.85, xc + sgn * 6.85], [23, 75], color=WT_EDGE, lw=1.9, zorder=7)
                _pointer_label(ax, (xc - 10.1, 74), (xc - 11.2, 86.5), "IRS (KRT27+)", color=BLACK_TXT, bold=False, fontsize=7.0)
                _pointer_label(ax, (xc + 3.1, 66), (xc + 8.5, 86.5), "FOXN1+", color=WT_EDGE, bold=True, fontsize=7.3)
                ax.text(xc, 4.8, "WT follicle", ha="center", va="center", fontsize=7.5, fontweight="bold", color=WT_EDGE)
            else:
                for sgn in (-1, 1):
                    ax.plot([xc + sgn * 6.85, xc + sgn * 6.85], [23, 75], color=KO_EDGE, lw=1.45, ls="--", zorder=7)
                for fy in (34, 48, 63):
                    xs_f = np.linspace(xc - 9.2, xc + 9.2, 28)
                    ys_f = fy + 1.4 * np.sin(0.75 * (xs_f - xc))
                    ax.plot(xs_f, ys_f, color="#D68818", lw=1.6, solid_capstyle="round", zorder=8)
                _pointer_label(ax, (xc - 2.2, 64.2), (xc - 9.6, 86.5), "Ectopic KRT27/25", color="#8A5104", bold=True, fontsize=6.8)
                _pointer_label(ax, (xc + 3.3, 66), (xc + 12.2, 86.5), "SOX9+", color=KO_EDGE, bold=True, fontsize=7.3)
                ax.text(xc, 4.8, "Foxn1-KO follicle", ha="center", va="center", fontsize=7.5, fontweight="bold", color=KO_EDGE)

    elif group_idx == 1:
        for xc, is_ko in [(43.2, False), (85.0, True)]:
            for sgn in (-1, 1):
                for cy in (19, 35, 51, 67):
                    _organic_cell(ax, xc + sgn * 14.8, cy, 2.35, 7.2, ORS_FILL, ORS_EDGE, nuc_col=None, lw=0.8, ruffle=0.02, zorder=3)
                    _organic_cell(ax, xc + sgn * 10.4, cy, 2.45, 7.2, IRS_FILL, IRS_EDGE, nuc_col=IRS_NUC, lw=0.95, ruffle=0.02, zorder=4)

            if not is_ko:
                _organic_cell(ax, xc, 21, 5.4, 6.2, WT_FILL, WT_EDGE, nuc_col=WT_NUC, lw=1.2, zorder=5)
                _organic_cell(ax, xc, 41, 4.7, 8.5, WT_FILL, WT_EDGE, nuc_col=WT_NUC, lw=1.2, zorder=5)
                _organic_cell(ax, xc, 64, 4.0, 10.8, WT_FILL, WT_EDGE, nuc_col=WT_NUC, lw=1.25, zorder=5)
                arr = FancyArrowPatch((xc - 6.8, 22), (xc - 6.8, 68), arrowstyle="->,head_width=2.8,head_length=3.4", color=WT_EDGE, lw=1.3, zorder=7)
                ax.add_patch(arr)
                _pointer_label(ax, (xc + 3.8, 66), (xc + 1.5, 86.5), "JAG1/AQP3 silenced", color=WT_EDGE, bold=True, fontsize=7.1)
                ax.text(xc, 4.8, "WT mid-shaft", ha="center", va="center", fontsize=7.5, fontweight="bold", color=WT_EDGE)
            else:
                for cy in (22, 43, 64):
                    _organic_cell(ax, xc, cy, 5.5, 6.8, KO_FILL, KO_EDGE, nuc_col=KO_NUC, lw=1.25, ruffle=0.05, zorder=5)
                    _draw_receptor_jag1(ax, xc - 5.2, cy + 2.2, -2.0, 1.4)
                    _draw_receptor_jag1(ax, xc - 5.4, cy - 1.8, -2.1, -1.0)
                    _draw_channel_aqp3(ax, xc + 5.5, cy + 2.0)
                    _draw_channel_aqp3(ax, xc + 5.5, cy - 2.2)
                _pointer_label(ax, (xc - 7.7, 68), (xc - 9.2, 86.5), "JAG1+", color=JAG_COL, bold=True, fontsize=7.3)
                _pointer_label(ax, (xc + 6.1, 67), (xc + 8.8, 86.5), "AQP3+", color="#164A70", bold=True, fontsize=7.3)
                ax.text(xc, 4.8, "Foxn1-KO arrest", ha="center", va="center", fontsize=7.5, fontweight="bold", color=KO_EDGE)

    else:
        for xc, is_ko in [(43.2, False), (85.0, True)]:
            epi_l = Polygon([
                (xc - 17.2, 72), (xc - 6.8, 72), (xc - 5.8, 58), (xc - 5.8, 16),
                (xc - 9.5, 16), (xc - 9.5, 63), (xc - 17.2, 63)
            ], closed=True, facecolor=EPI_FILL, edgecolor=EPI_EDGE, lw=1.0, zorder=3)
            epi_r = Polygon([
                (xc + 17.2, 72), (xc + 6.8, 72), (xc + 5.8, 58), (xc + 5.8, 16),
                (xc + 9.5, 16), (xc + 9.5, 63), (xc + 17.2, 63)
            ], closed=True, facecolor=EPI_FILL, edgecolor=EPI_EDGE, lw=1.0, zorder=3)
            ax.add_patch(epi_l)
            ax.add_patch(epi_r)
            ax.text(xc - 13.0, 76.0, "Epidermis", ha="center", va="center", fontsize=6.8, color=BLACK_TXT)

            if not is_ko:
                ax.add_patch(FancyBboxPatch((xc - 3.6, 15), 7.2, 70, boxstyle="round,pad=0.1,rounding_size=1.8", facecolor=WT_FILL, edgecolor=WT_EDGE, lw=1.35, zorder=5))
                for fx in (-1.8, 0.0, 1.8):
                    ax.plot([xc + fx, xc + fx], [17, 83], color=WT_EDGE, lw=0.75, alpha=0.55, zorder=6)
                for ry in (23, 34, 45, 56, 67, 78):
                    ax.plot([xc - 3.3, xc + 3.3], [ry, ry], color=GOLD_X, lw=1.85, solid_capstyle="round", zorder=7)
                _pointer_label(ax, (xc + 2.8, 78), (xc + 11.2, 88.0), "S100A3/\nKRTAP", color="#855804", bold=True, fontsize=7.0)
                ax.text(xc, 4.8, "WT erupting shaft", ha="center", va="center", fontsize=7.5, fontweight="bold", color=WT_EDGE)
            else:
                ys_b = np.linspace(16, 68, 90)
                wave_x = xc + 3.6 * np.sin(0.24 * (ys_b - 16))
                pts_shaft = np.vstack([
                    np.column_stack([wave_x - 2.9, ys_b]),
                    np.column_stack([(wave_x + 2.9)[::-1], ys_b[::-1]]),
                ])
                ax.add_patch(Polygon(pts_shaft, closed=True, facecolor=KO_FILL, edgecolor=KO_EDGE, lw=1.3, zorder=5))
                for df in (-1.2, 1.2):
                    ax.plot(wave_x + df, ys_b, color=KO_EDGE, lw=0.7, alpha=0.5, zorder=6)
                for cy_f, cx_f in [(39, xc - 2.8), (54, xc + 2.6)]:
                    ax.plot([cx_f - 2.5, cx_f + 2.5], [cy_f - 1.4, cy_f + 1.6], color="white", lw=2.2, zorder=7)
                    ax.plot([cx_f - 2.5, cx_f + 2.5], [cy_f - 1.4, cy_f + 1.6], color=KO_EDGE, lw=0.95, ls=":", zorder=8)
                _pointer_label(ax, (xc + 1.5, 62), (xc + 4.8, 86.8), "Buckled & shattered\nin hair canal", color=KO_EDGE, bold=True, fontsize=6.9)
                ax.text(xc, 4.8, "Foxn1-KO collapse", ha="center", va="center", fontsize=7.5, fontweight="bold", color=KO_EDGE)
