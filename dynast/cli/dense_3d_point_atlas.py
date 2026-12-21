"""Render dense mouse predictions as multi-view domain-colored 3D point clouds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.data.real_mouse import _proportional_sample
from dynast.cli.dense_mid_slice_atlas import (
    _growth_scale_at_age,
    _load_growth_scale,
    _resolve_dense_path,
)
from dynast.viz.domain_mesh import (
    domain_color_map,
    mouse_reference_domain_color_map,
)


VIEW_SPECS = {
    "left_oblique": {"label": "left oblique", "elev": 40.0, "azim": -62.0},
    "right_oblique": {"label": "right oblique", "elev": 40.0, "azim": 118.0},
    "dorsal_oblique": {"label": "dorsal oblique", "elev": 68.0, "azim": -62.0},
    "ventral_oblique": {"label": "ventral oblique", "elev": -20.0, "azim": -62.0},
}


def _parse_views(value):
    names = [item.strip() for item in str(value).split(",") if item.strip()]
    if not names:
        raise ValueError("at least one 3D view is required")
    unknown = [name for name in names if name not in VIEW_SPECS]
    if unknown:
        raise ValueError(
            f"unknown 3D views {unknown}; choices are {sorted(VIEW_SPECS)}")
    return list(dict.fromkeys(names))


def _parse_origin_max_points(values):
    """Parse repeatable ``ORIGIN=CAP`` sampling overrides."""
    overrides = {}
    for value in values or []:
        origin, separator, cap = str(value).rpartition("=")
        if not separator or not origin.strip() or not cap.strip():
            raise ValueError(
                "origin-max-points rules must use ORIGIN_STAGE=CAP")
        try:
            parsed_cap = int(cap)
        except ValueError as exc:
            raise ValueError(f"invalid origin point cap: {cap!r}") from exc
        if parsed_cap < 0:
            raise ValueError("origin point cap must be non-negative")
        overrides[origin.strip()] = parsed_cap
    return overrides


def _parse_exclude_domain_at(values):
    """Parse repeatable ``TIME=DOMAIN`` exact-period exclusions."""
    rules = []
    for value in values or []:
        time_key, separator, domain = str(value).partition("=")
        if not separator or not time_key.strip() or not domain.strip():
            raise ValueError(
                "exclude-domain-at rules must use TIME_LABEL=DOMAIN")
        rules.append((time_key.strip(), domain.strip()))
    return rules


def _parse_exclude_domains(values):
    """Parse repeatable domain names excluded at every period."""
    domains = []
    for value in values or []:
        domain = str(value).strip()
        if domain:
            domains.append(domain)
    return list(dict.fromkeys(domains))


def _parse_mirror_y_at(value):
    """Parse exact time labels/ages that should use ``y <- -y``."""
    if value is None:
        return []
    if isinstance(value, str):
        values = value.split(",")
    else:
        values = value
    labels = [str(item).strip() for item in values if str(item).strip()]
    return list(dict.fromkeys(labels))


def _should_mirror_y(row, mirror_y_at):
    labels = set(mirror_y_at or [])
    if str(row.get("time_label", "")) in labels:
        return True
    try:
        return any(np.isclose(float(row["time_raw"]), float(label))
                   for label in labels)
    except (KeyError, ValueError):
        return False


def _frame_max_points(row, max_points, origin_max_points=None):
    """Return the cap for a frame, applying an exact origin-stage override."""
    origin_max_points = origin_max_points or {}
    origin_stage = str(row.get("origin_stage", ""))
    return int(origin_max_points.get(origin_stage, max_points))


def _domain_exclusion_mask(domains, time_raw, time_label, rules,
                           exclude_domains=None):
    """Mask domains excluded at one exact time label or numeric age."""
    domains = np.asarray(domains).astype(str)
    excluded = np.zeros(len(domains), dtype=bool)
    for time_key, domain in rules or []:
        matches_label = str(time_label) == str(time_key)
        try:
            matches_age = np.isclose(float(time_raw), float(time_key))
        except ValueError:
            matches_age = False
        if matches_label or matches_age:
            excluded |= domains == str(domain)
    if exclude_domains:
        excluded |= np.isin(domains, [str(domain) for domain in exclude_domains])
    return excluded


def _select_frame_source(available_sources, requested):
    """Resolve a per-frame source; hybrid prefers exact observed truth."""
    available = set(np.asarray(available_sources).astype(str).tolist())
    if requested == "hybrid":
        return "truth" if "truth" in available else "model"
    return str(requested)


def _sample_frame(coords, domains, max_points, rng, floor=30):
    coords = np.asarray(coords, dtype=np.float32)
    domains = np.asarray(domains).astype(str)
    if coords.shape != (len(domains), 3):
        raise ValueError("coords and domains must describe the same 3D points")
    cap = None if max_points is None or int(max_points) <= 0 else int(max_points)
    selected = _proportional_sample(
        domains, np.arange(len(domains)), cap, rng, floor=int(floor))
    return coords[selected], domains[selected]


def _equal_bounds(frames, pad_fraction=0.04):
    points = np.vstack([frame["coords"] for frame in frames if len(frame["coords"])])
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float(np.max(hi - lo)) / 2.0, 1e-6)
    radius *= 1.0 + float(pad_fraction)
    return np.column_stack([center - radius, center + radius])


def _scaled_point_sizes(display_scales, base_size, growth):
    """Increase marker area smoothly with the displayed embryo scale."""
    scales = np.asarray(display_scales, dtype=float)
    base_size = float(base_size)
    growth = float(growth)
    if base_size <= 0:
        raise ValueError("point_size must be positive")
    if growth < 0:
        raise ValueError("point_size_growth must be non-negative")
    if scales.size == 0:
        return scales
    span = float(np.ptp(scales))
    if span <= np.finfo(float).eps:
        relative_scale = np.zeros_like(scales)
    else:
        relative_scale = (scales - float(scales.min())) / span
    return base_size * (1.0 + growth * relative_scale)


def _legend_handles(domain_order, colors, marker_size=4.5):
    return [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=float(marker_size),
            markerfacecolor=colors[domain], markeredgewidth=0, label=domain)
        for domain in domain_order
    ]


def _split_atlas_legend_handles(domain_order, colors, *, inset_nrows=5,
                                inset_ncols=3, marker_size=6.0):
    """Reserve the last-row empty panels for a compact inset legend."""
    inset_capacity = int(inset_nrows) * int(inset_ncols)
    if inset_capacity <= 0:
        raise ValueError("inset legend dimensions must be positive")
    handles = _legend_handles(domain_order, colors, marker_size=marker_size)
    return handles[:inset_capacity], handles[inset_capacity:]


def _domain_colors(domain_order, palette="default"):
    palette = str(palette).lower()
    if palette == "default":
        return domain_color_map(domain_order)
    if palette == "reference":
        return mouse_reference_domain_color_map(domain_order)
    raise ValueError("color palette must be 'default' or 'reference'")


def _validate_grid_style(grid_line_count, grid_alpha):
    grid_line_count = int(grid_line_count)
    grid_alpha = float(grid_alpha)
    if grid_line_count < 2:
        raise ValueError("grid_line_count must be at least 2")
    if not 0 <= grid_alpha <= 1:
        raise ValueError("grid_alpha must be in [0, 1]")
    return grid_line_count, grid_alpha


def _volume_grid_segments(bounds, grid_line_count):
    """Build x-, y-, and z-parallel line families through a 3D box."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (3, 2):
        raise ValueError("bounds must have shape [3, 2]")
    grid_line_count, _ = _validate_grid_style(grid_line_count, 1.0)
    positions = [
        np.linspace(float(bound[0]), float(bound[1]), grid_line_count)
        for bound in bounds
    ]
    segments = []
    for y in positions[1]:
        for z in positions[2]:
            segments.append(((bounds[0, 0], y, z), (bounds[0, 1], y, z)))
    for x in positions[0]:
        for z in positions[2]:
            segments.append(((x, bounds[1, 0], z), (x, bounds[1, 1], z)))
    for x in positions[0]:
        for y in positions[1]:
            segments.append(((x, y, bounds[2, 0]), (x, y, bounds[2, 1])))
    return np.asarray(segments, dtype=np.float32)


def _estimate_point_spacing(coords, max_queries=10000):
    """Estimate local 3D point spacing from nearest-neighbour distances."""
    coords = np.asarray(coords, dtype=float)
    coords = coords[np.all(np.isfinite(coords), axis=1)]
    if len(coords) < 2:
        return 0.0
    tree = cKDTree(coords)
    if len(coords) > int(max_queries):
        query_indices = np.linspace(
            0, len(coords) - 1, int(max_queries), dtype=int)
        query_coords = coords[query_indices]
    else:
        query_coords = coords
    distances = tree.query(query_coords, k=2)[0][:, 1]
    distances = distances[np.isfinite(distances) & (distances > 0)]
    return float(np.median(distances)) if len(distances) else 0.0


def _clip_grid_segments_by_3d_occupancy(
        segments, embryo_coords, occupancy_radius, line_samples=320):
    """Remove only grid intervals that enter the point cloud in 3D space."""
    segments = np.asarray(segments, dtype=float)
    embryo_coords = np.asarray(embryo_coords, dtype=float)
    occupancy_radius = float(occupancy_radius)
    line_samples = int(line_samples)
    if segments.ndim != 3 or segments.shape[1:] != (2, 3):
        raise ValueError("segments must have shape [n, 2, 3]")
    if occupancy_radius <= 0:
        raise ValueError("grid_occupancy_radius must be positive")
    if line_samples < 2:
        raise ValueError("grid_line_samples must be at least 2")
    finite_coords = embryo_coords[np.all(np.isfinite(embryo_coords), axis=1)]
    if len(finite_coords) == 0:
        return segments.astype(np.float32, copy=True)

    tree = cKDTree(finite_coords)
    fractions = np.linspace(0.0, 1.0, line_samples + 1)
    visible_segments = []
    for start, end in segments:
        points = start[None, :] + fractions[:, None] * (end - start)[None, :]
        mid_points = (points[:-1] + points[1:]) / 2.0
        distances = tree.query(
            mid_points, k=1, distance_upper_bound=occupancy_radius)[0]
        visible = ~np.isfinite(distances)

        # Merge adjacent visible samples so the dash pattern is continuous.
        transitions = np.diff(np.r_[False, visible, False].astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        for first, stop in zip(starts, stops):
            visible_segments.append((points[first], points[stop]))
    return np.asarray(visible_segments, dtype=np.float32).reshape((-1, 2, 3))


def _volume_grid_outside_occupancy(
        bounds, embryo_coords, grid_line_count=3,
        occupancy_multiplier=2.5, line_samples=320):
    """Build a view-independent grid clipped by local 3D point occupancy."""
    occupancy_multiplier = float(occupancy_multiplier)
    if occupancy_multiplier <= 0:
        raise ValueError("grid_occupancy_multiplier must be positive")
    spacing = _estimate_point_spacing(embryo_coords)
    if spacing <= 0:
        span = float(np.max(np.asarray(bounds)[:, 1] - np.asarray(bounds)[:, 0]))
        spacing = max(span / max(int(line_samples), 2), np.finfo(float).eps)
    occupancy_radius = spacing * occupancy_multiplier
    visible = _clip_grid_segments_by_3d_occupancy(
        _volume_grid_segments(bounds, grid_line_count), embryo_coords,
        occupancy_radius, line_samples=line_samples)
    return visible, spacing, occupancy_radius


def _add_grid_collection(
        axis, segments, *, zorder, alpha, color="#000000", linewidth=1.05,
        linestyle="dashed"):
    if len(segments) == 0:
        return None
    collection = Line3DCollection(
        segments, colors=[color], alpha=float(alpha),
        linewidths=float(linewidth), linestyles=linestyle, zorder=int(zorder))
    axis.add_collection3d(collection)
    return collection


def _style_3d_axis(axis, bounds, view, *, show_labels=True, show_grid=False,
                   grid_line_count=5, grid_alpha=0.32, grid_mode="pane"):
    axis.set_xlim(*bounds[0])
    axis.set_ylim(*bounds[1])
    axis.set_zlim(*bounds[2])
    axis.set_box_aspect((1, 1, 1))
    spec = VIEW_SPECS[view]
    axis.view_init(elev=spec["elev"], azim=spec["azim"])
    grid_mode = str(grid_mode).lower()
    if grid_mode not in {"pane", "volume"}:
        raise ValueError("grid_mode must be 'pane' or 'volume'")
    if show_grid:
        grid_line_count, grid_alpha = _validate_grid_style(
            grid_line_count, grid_alpha)
    if show_grid and grid_mode == "pane":
        ticks = [
            np.linspace(float(bound[0]), float(bound[1]), grid_line_count)
            for bound in bounds
        ]
        axis.set_xticks(ticks[0], labels=[])
        axis.set_yticks(ticks[1], labels=[])
        axis.set_zticks(ticks[2], labels=[])
        axis.tick_params(axis="both", which="both", length=0, pad=-4)
        grid_style = {
            "color": (0.48, 0.52, 0.57, grid_alpha),
            "linewidth": 0.55,
            "linestyle": "-",
        }
        for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate_axis._axinfo["grid"].update(grid_style)
        axis.grid(True)
    else:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_zticks([])
        axis.grid(False)
    if show_labels:
        axis.set_xlabel("x", labelpad=-7, fontsize=7)
        axis.set_ylabel("y", labelpad=-7, fontsize=7)
        axis.set_zlabel("z", labelpad=-7, fontsize=7)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((0.96, 0.97, 0.98, 0.65))
        pane.set_edgecolor((0.55, 0.58, 0.62, 0.65))


def _scatter_frame(axis, frame, colors, bounds, view, *, point_size, alpha,
                   show_labels=True, show_grid=False, grid_line_count=3,
                   grid_alpha=0.52, grid_mode="pane",
                   grid_occupancy_multiplier=2.5, grid_line_samples=320,
                   grid_color="#000000", grid_linewidth=1.05,
                   grid_linestyle="dashed"):
    coords = frame["coords"]
    domains = frame["domains"]
    point_colors = [colors[domain] for domain in domains]
    frame_point_size = float(frame.get("point_size", point_size))
    grid_mode = str(grid_mode).lower()
    _style_3d_axis(
        axis, bounds, view, show_labels=show_labels, show_grid=show_grid,
        grid_line_count=grid_line_count, grid_alpha=grid_alpha,
        grid_mode=grid_mode)
    visible_grid_segments = np.empty((0, 2, 3), dtype=np.float32)
    if show_grid and grid_mode == "volume":
        axis.computed_zorder = False
        if "visible_grid_segments" in frame:
            visible_grid_segments = frame["visible_grid_segments"]
        else:
            visible_grid_segments, _, _ = _volume_grid_outside_occupancy(
                bounds, frame.get("occupancy_coords", coords),
                grid_line_count=grid_line_count,
                occupancy_multiplier=grid_occupancy_multiplier,
                line_samples=grid_line_samples)
    axis.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2], c=point_colors,
        s=frame_point_size, alpha=float(alpha), marker="o", linewidths=0,
        depthshade=True, rasterized=True, zorder=3)
    if show_grid and grid_mode == "volume":
        _add_grid_collection(
            axis, visible_grid_segments, zorder=4, alpha=grid_alpha,
            color=grid_color, linewidth=grid_linewidth,
            linestyle=grid_linestyle)


def _save_view_atlas(path, frames, domain_order, colors, bounds, view, *,
                     source="model", ncols=8, point_size=0.8, alpha=0.72,
                     legend_ncols=4, panel_size=2.55,
                     time_label_size=12.0, row_spacing=0.08,
                     panels_top=0.68, top_margin=2.0, show_grid=False,
                     grid_line_count=3, grid_alpha=0.52, grid_mode="pane",
                     grid_occupancy_multiplier=2.5, grid_line_samples=320,
                     grid_color="#000000", grid_linewidth=1.05,
                     grid_linestyle="dashed", legend_fontsize=9.5,
                     legend_marker_size=6.0,
                     inset_legend_nrows=5, inset_legend_ncols=3,
                     bottom_legend_ncols=8, bottom_margin=0.16):
    ncols = max(1, min(int(ncols), len(frames)))
    nrows = int(np.ceil(len(frames) / ncols))
    figure = plt.figure(figsize=(
        float(panel_size) * ncols,
        float(panel_size) * nrows + float(top_margin)))
    axes = [
        figure.add_subplot(nrows, ncols, index + 1, projection="3d")
        for index in range(len(frames))
    ]
    for axis, frame in zip(axes, frames):
        _scatter_frame(
            axis, frame, colors, bounds, view, point_size=point_size,
            alpha=alpha, show_labels=True, show_grid=show_grid,
            grid_line_count=grid_line_count, grid_alpha=grid_alpha,
            grid_mode=grid_mode,
            grid_occupancy_multiplier=grid_occupancy_multiplier,
            grid_line_samples=grid_line_samples, grid_color=grid_color,
            grid_linewidth=grid_linewidth, grid_linestyle=grid_linestyle)
        axis.set_title(
            frame["time_label"], fontsize=float(time_label_size), pad=1,
            fontweight="normal", color="#111111")
    figure.subplots_adjust(
        left=0.01, right=0.99, bottom=float(bottom_margin),
        top=float(panels_top),
        wspace=0.0, hspace=float(row_spacing))
    inset_handles, bottom_handles = _split_atlas_legend_handles(
        domain_order, colors, inset_nrows=inset_legend_nrows,
        inset_ncols=inset_legend_ncols, marker_size=legend_marker_size)
    row_height = (float(panels_top) - float(bottom_margin)) / nrows
    inset_center_y = float(bottom_margin) + row_height * 0.50
    # The final row has three unused slots when ncols=8 and n_frames=29.
    inset_center_x = float(1.0 - (float(inset_legend_ncols) / 2.0) / ncols)
    if inset_handles:
        figure.legend(
            handles=inset_handles, loc="center",
            bbox_to_anchor=(inset_center_x, inset_center_y),
            bbox_transform=figure.transFigure, frameon=False,
            fontsize=float(legend_fontsize), ncol=max(1, int(inset_legend_ncols)),
            columnspacing=0.45, handletextpad=0.20,
            labelspacing=0.55, borderaxespad=0.0)
    if bottom_handles:
        figure.legend(
            handles=bottom_handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.015), bbox_transform=figure.transFigure,
            frameon=False, fontsize=float(legend_fontsize),
            ncol=max(1, int(bottom_legend_ncols)), columnspacing=0.80,
            handletextpad=0.25, labelspacing=0.55, borderaxespad=0.0)
    subject = (
        "observed anchors + nearest-origin predictions"
        if source == "hybrid" else "dense prediction")
    figure.suptitle(
        f"Mouse embryo atlas | {subject} | "
        f"{VIEW_SPECS[view]['label']} view", fontsize=15,
        y=min(float(panels_top) + 0.035, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240, facecolor="white")
    figure.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(figure)
    return path


def _save_period_views(path, frame, domain_order, colors, bounds, views, *,
                       point_size=1.8, alpha=0.75, legend_ncols=4,
                       show_grid=False, grid_line_count=3, grid_alpha=0.52,
                       grid_mode="pane", grid_occupancy_multiplier=2.5,
                       grid_line_samples=320, grid_color="#000000",
                       grid_linewidth=1.05, grid_linestyle="dashed"):
    ncols = 2 if len(views) > 1 else 1
    nrows = int(np.ceil(len(views) / ncols))
    figure = plt.figure(figsize=(6.0 * ncols, 5.2 * nrows + 1.8))
    axes = [
        figure.add_subplot(nrows, ncols, index + 1, projection="3d")
        for index in range(len(views))
    ]
    for axis, view in zip(axes, views):
        _scatter_frame(
            axis, frame, colors, bounds, view, point_size=point_size,
            alpha=alpha, show_labels=True, show_grid=show_grid,
            grid_line_count=grid_line_count, grid_alpha=grid_alpha,
            grid_mode=grid_mode,
            grid_occupancy_multiplier=grid_occupancy_multiplier,
            grid_line_samples=grid_line_samples, grid_color=grid_color,
            grid_linewidth=grid_linewidth, grid_linestyle=grid_linestyle)
        axis.set_title(VIEW_SPECS[view]["label"], fontsize=11, pad=2)
    figure.subplots_adjust(
        left=0.02, right=0.98, bottom=0.02, top=0.77,
        wspace=0.0, hspace=0.02)
    figure.legend(
        handles=_legend_handles(domain_order, colors), loc="upper center",
        bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=7.5,
        ncol=max(1, int(legend_ncols)), columnspacing=1.0,
        handletextpad=0.25)
    figure.suptitle(
        f"{frame['time_label']} | {frame['source']} | 3D domain point cloud",
        fontsize=15, y=0.815)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240, facecolor="white")
    figure.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(figure)
    return path


def render_3d_point_atlas(dense_dir, out_dir, *, source="model",
                          growth_scale_manifest=None, max_points=12000,
                          origin_max_points=None, exclude_domain_at=None,
                          exclude_domains=None,
                          mirror_y_at=None,
                          color_palette="default",
                          sample_floor=30, point_size=1.6, alpha=0.72,
                          point_size_growth=0.0, ncols=8, legend_ncols=4,
                          atlas_panel_size=2.55, time_label_size=12.0,
                          atlas_row_spacing=0.08, atlas_panels_top=0.86,
                          atlas_top_margin=2.0,
                          legend_fontsize=9.5, legend_marker_size=6.0,
                          inset_legend_nrows=5,
                          inset_legend_ncols=3, bottom_legend_ncols=8,
                          atlas_bottom_margin=0.16,
                          show_grid=False, grid_line_count=3, grid_alpha=0.52,
                          grid_mode="pane",
                          grid_occupancy_multiplier=2.5,
                          grid_line_samples=320, grid_color="#000000",
                          grid_linewidth=1.05, grid_linestyle="dashed",
                          views=None, seed=0):
    dense_dir = Path(dense_dir)
    out_dir = Path(out_dir)
    manifest, rows = dense_manifest(dense_dir)
    views = list(views or VIEW_SPECS)
    growth_scale = (
        _load_growth_scale(growth_scale_manifest)
        if growth_scale_manifest else None)
    rng = np.random.default_rng(seed)
    origin_max_points = dict(origin_max_points or {})
    exclude_domain_at = list(exclude_domain_at or [])
    exclude_domains = _parse_exclude_domains(exclude_domains)
    mirror_y_at = _parse_mirror_y_at(mirror_y_at)
    frames = []
    summary_rows = []
    for row in rows:
        path = _resolve_dense_path(row["path"], dense_dir)
        frame = ad.read_h5ad(path, backed="r")
        try:
            available_sources = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            selected_source = _select_frame_source(available_sources, source)
            source_mask = (
                available_sources == selected_source)
            coords = np.asarray(frame.obsm["spatial"], dtype=np.float32)[source_mask]
            domains = frame.obs["domain"].astype(str).to_numpy()[source_mask]
        finally:
            frame.file.close()
        display_scale = (
            _growth_scale_at_age(row["time_raw"], growth_scale)
            if growth_scale else 1.0)
        coords = coords * float(display_scale)
        y_mirrored = _should_mirror_y(row, mirror_y_at)
        if y_mirrored:
            coords = coords.copy()
            coords[:, 1] *= -1.0
        n_source_before_filter = int(len(coords))
        excluded = _domain_exclusion_mask(
            domains, row["time_raw"], row["time_label"], exclude_domain_at,
            exclude_domains=exclude_domains)
        if np.any(excluded):
            coords = coords[~excluded]
            domains = domains[~excluded]
        n_excluded = n_source_before_filter - int(len(coords))
        frame_max_points = _frame_max_points(
            row, max_points, origin_max_points)
        sampled_coords, sampled_domains = _sample_frame(
            coords, domains, frame_max_points, rng, floor=sample_floor)
        frames.append({
            "time_raw": float(row["time_raw"]),
            "time_label": str(row["time_label"]),
            "origin_stage": str(row.get("origin_stage", "")),
            "origin_age": float(row.get("origin_age", np.nan)),
            "is_observed": bool(row.get("is_observed", False)),
            "y_mirrored": bool(y_mirrored),
            "coords": sampled_coords,
            "occupancy_coords": coords,
            "domains": sampled_domains,
            "source": selected_source,
            "display_scale_factor": float(display_scale),
        })
        summary_rows.append({
            "time_raw": float(row["time_raw"]),
            "time_label": str(row["time_label"]),
            "origin_stage": str(row.get("origin_stage", "")),
            "origin_age": float(row.get("origin_age", np.nan)),
            "is_observed": bool(row.get("is_observed", False)),
            "y_mirrored": bool(y_mirrored),
            "n_source_before_filter": int(n_source_before_filter),
            "n_excluded": int(n_excluded),
            "n_source": int(len(coords)),
            "n_plotted": int(len(sampled_coords)),
            "n_domains_plotted": int(len(set(sampled_domains))),
            "display_scale_factor": float(display_scale),
            "selected_source": selected_source,
            "requested_max_points": int(frame_max_points),
        })
    if not frames or not any(len(frame["coords"]) for frame in frames):
        raise ValueError(f"no cells found for source={source!r}")
    frame_point_sizes = _scaled_point_sizes(
        [frame["display_scale_factor"] for frame in frames],
        point_size, point_size_growth)
    for frame, summary_row, frame_point_size in zip(
            frames, summary_rows, frame_point_sizes):
        frame["point_size"] = float(frame_point_size)
        summary_row["point_size"] = float(frame_point_size)
    excluded_domain_set = set(exclude_domains)
    domain_order = [
        str(domain) for domain in manifest.get("domain_names", [])
        if str(domain) not in excluded_domain_set
    ]
    present = {domain for frame in frames for domain in frame["domains"]}
    if not domain_order:
        domain_order = sorted(present)
    else:
        domain_order.extend(sorted(present - set(domain_order)))
    colors = _domain_colors(domain_order, color_palette)
    bounds = _equal_bounds(frames)
    if show_grid and str(grid_mode).lower() == "volume":
        for frame, summary_row in zip(frames, summary_rows):
            segments, spacing, occupancy_radius = (
                _volume_grid_outside_occupancy(
                    bounds, frame["occupancy_coords"],
                    grid_line_count=grid_line_count,
                    occupancy_multiplier=grid_occupancy_multiplier,
                    line_samples=grid_line_samples))
            frame["visible_grid_segments"] = segments
            summary_row["grid_point_spacing"] = float(spacing)
            summary_row["grid_occupancy_radius"] = float(occupancy_radius)

    figure_dir = out_dir / "figures"
    atlas_paths = {}
    for view in views:
        atlas = _save_view_atlas(
            figure_dir / f"domain_3d_atlas_{view}.png",
            frames, domain_order, colors, bounds, view,
            source=source, ncols=ncols, point_size=point_size, alpha=alpha,
            legend_ncols=legend_ncols, panel_size=atlas_panel_size,
            time_label_size=time_label_size,
            row_spacing=atlas_row_spacing, panels_top=atlas_panels_top,
            top_margin=atlas_top_margin, show_grid=show_grid,
            legend_fontsize=legend_fontsize,
            legend_marker_size=legend_marker_size,
            inset_legend_nrows=inset_legend_nrows,
            inset_legend_ncols=inset_legend_ncols,
            bottom_legend_ncols=bottom_legend_ncols,
            bottom_margin=atlas_bottom_margin,
            grid_line_count=grid_line_count, grid_alpha=grid_alpha,
            grid_mode=grid_mode,
            grid_occupancy_multiplier=grid_occupancy_multiplier,
            grid_line_samples=grid_line_samples, grid_color=grid_color,
            grid_linewidth=grid_linewidth, grid_linestyle=grid_linestyle)
        atlas_paths[view] = {
            "png": str(atlas), "svg": str(atlas.with_suffix(".svg"))}

    period_dir = figure_dir / "period_multi_view"
    period_paths = {}
    for frame in frames:
        safe_label = frame["time_label"].replace(".", "p")
        path = _save_period_views(
            period_dir / f"dense_{safe_label}_3d_views.png",
            frame, domain_order, colors, bounds, views,
            point_size=max(float(point_size), 1.0), alpha=alpha,
            legend_ncols=legend_ncols, show_grid=show_grid,
            grid_line_count=grid_line_count, grid_alpha=grid_alpha,
            grid_mode=grid_mode,
            grid_occupancy_multiplier=grid_occupancy_multiplier,
            grid_line_samples=grid_line_samples, grid_color=grid_color,
            grid_linewidth=grid_linewidth, grid_linestyle=grid_linestyle)
        period_paths[frame["time_label"]] = {
            "png": str(path), "svg": str(path.with_suffix(".svg"))}

    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = table_dir / "domain_3d_point_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    metadata = {
        "dense_dir": str(dense_dir),
        "source": str(source),
        "color_palette": str(color_palette),
        "n_frames": len(frames),
        "domain_order": domain_order,
        "views": {view: VIEW_SPECS[view] for view in views},
        "max_points_per_frame": int(max_points),
        "origin_max_points": {
            str(origin): int(cap)
            for origin, cap in sorted(origin_max_points.items())
        },
        "exclude_domain_at": [
            {"time": str(time_key), "domain": str(domain)}
            for time_key, domain in exclude_domain_at
        ],
        "exclude_domains": list(exclude_domains),
        "mirror_y_at": list(mirror_y_at),
        "sample_floor_per_domain": int(sample_floor),
        "point_size": float(point_size),
        "point_size_growth": float(point_size_growth),
        "point_size_range": [
            float(np.min(frame_point_sizes)),
            float(np.max(frame_point_sizes)),
        ],
        "alpha": float(alpha),
        "legend_ncols": int(legend_ncols),
        "atlas_panel_size": float(atlas_panel_size),
        "time_label_size": float(time_label_size),
        "atlas_row_spacing": float(atlas_row_spacing),
        "atlas_panels_top": float(atlas_panels_top),
        "atlas_top_margin": float(atlas_top_margin),
        "legend_fontsize": float(legend_fontsize),
        "legend_marker_size": float(legend_marker_size),
        "inset_legend_nrows": int(inset_legend_nrows),
        "inset_legend_ncols": int(inset_legend_ncols),
        "bottom_legend_ncols": int(bottom_legend_ncols),
        "atlas_bottom_margin": float(atlas_bottom_margin),
        "show_3d_grid": bool(show_grid),
        "grid_line_count_per_axis": int(grid_line_count),
        "grid_alpha": float(grid_alpha),
        "grid_mode": str(grid_mode),
        "grid_occlusion_method": "3d_nearest_neighbor_occupancy",
        "grid_occupancy_multiplier": float(grid_occupancy_multiplier),
        "grid_line_samples": int(grid_line_samples),
        "grid_color": str(grid_color),
        "grid_linewidth": float(grid_linewidth),
        "grid_linestyle": str(grid_linestyle),
        "seed": int(seed),
        "growth_scale": growth_scale,
        "global_equal_xyz_bounds": bounds.tolist(),
        "view_atlases": atlas_paths,
        "period_multi_view": period_paths,
        "summary_csv": str(summary_csv),
        "interpretation": (
            "domain-colored cells rendered in 3D with common equal x/y/z bounds; "
            + ("hybrid uses truth at observed ages and nearest-origin model cells "
               "between observations; " if source == "hybrid" else "")
            + "this is a display, not a new geometry metric"),
    }
    metadata["summary_json"] = str(out_dir / "domain_3d_point_summary.json")
    with (out_dir / "domain_3d_point_summary.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source", default="model")
    parser.add_argument(
        "--color-palette", choices=["default", "reference"], default="default",
        help="domain colors; 'reference' follows the supplied mouse atlas")
    parser.add_argument(
        "--growth-scale-manifest", default=None,
        help="Stage 0 aligned manifest used to restore relative embryo size")
    parser.add_argument("--max-points", type=int, default=12000)
    parser.add_argument(
        "--origin-max-points", action="append", default=[],
        metavar="ORIGIN_STAGE=CAP",
        help="override the rendered-point cap for one origin stage; repeatable")
    parser.add_argument(
        "--exclude-domain-at", action="append", default=[],
        metavar="TIME_LABEL=DOMAIN",
        help="drop a selected-source domain at one exact time; repeatable")
    parser.add_argument(
        "--exclude-domain", action="append", default=[], metavar="DOMAIN",
        help="drop a domain from the selected source at every time; repeatable")
    parser.add_argument(
        "--mirror-y-at", default=None, metavar="TIME[,TIME,...]",
        help="mirror coordinates with y <- -y at exact time labels/ages")
    parser.add_argument("--sample-floor", type=int, default=30)
    parser.add_argument("--point-size", type=float, default=1.6)
    parser.add_argument(
        "--point-size-growth", type=float, default=0.0,
        help="relative increase from the smallest to largest display scale")
    parser.add_argument("--alpha", type=float, default=0.72)
    parser.add_argument("--ncols", type=int, default=8)
    parser.add_argument("--legend-ncols", type=int, default=4)
    parser.add_argument("--atlas-panel-size", type=float, default=2.55)
    parser.add_argument("--time-label-size", type=float, default=12.0)
    parser.add_argument("--atlas-row-spacing", type=float, default=0.08)
    parser.add_argument("--atlas-panels-top", type=float, default=0.86)
    parser.add_argument("--atlas-top-margin", type=float, default=2.0)
    parser.add_argument("--legend-fontsize", type=float, default=9.5)
    parser.add_argument("--legend-marker-size", type=float, default=6.0)
    parser.add_argument("--inset-legend-nrows", type=int, default=5)
    parser.add_argument("--inset-legend-ncols", type=int, default=3)
    parser.add_argument("--bottom-legend-ncols", type=int, default=8)
    parser.add_argument("--atlas-bottom-margin", type=float, default=0.16)
    parser.add_argument(
        "--show-grid", action="store_true",
        help="draw subtle grid lines on all three coordinate panes")
    parser.add_argument("--grid-line-count", type=int, default=3)
    parser.add_argument("--grid-alpha", type=float, default=0.52)
    parser.add_argument(
        "--grid-mode", choices=["pane", "volume"], default="pane",
        help="pane draws surface grids; volume draws lines through the 3D box")
    parser.add_argument(
        "--grid-occupancy-multiplier", type=float, default=2.5,
        help="3D occupancy radius as a multiple of median point spacing")
    parser.add_argument("--grid-line-samples", type=int, default=320)
    parser.add_argument("--grid-color", default="#000000")
    parser.add_argument("--grid-linewidth", type=float, default=1.05)
    parser.add_argument(
        "--grid-linestyle", choices=["solid", "dashed", "dashdot", "dotted"],
        default="dashed")
    parser.add_argument(
        "--views", default=",".join(VIEW_SPECS),
        help=f"comma-separated views: {','.join(VIEW_SPECS)}")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    origin_max_points = _parse_origin_max_points(args.origin_max_points)
    exclude_domain_at = _parse_exclude_domain_at(args.exclude_domain_at)
    exclude_domains = _parse_exclude_domains(args.exclude_domain)
    mirror_y_at = _parse_mirror_y_at(args.mirror_y_at)
    metadata = render_3d_point_atlas(
        args.dense_dir, args.out_dir, source=args.source,
        growth_scale_manifest=args.growth_scale_manifest,
        max_points=args.max_points, origin_max_points=origin_max_points,
        exclude_domain_at=exclude_domain_at,
        exclude_domains=exclude_domains,
        mirror_y_at=mirror_y_at,
        color_palette=args.color_palette,
        sample_floor=args.sample_floor,
        point_size=args.point_size, point_size_growth=args.point_size_growth,
        alpha=args.alpha, ncols=args.ncols,
        legend_ncols=args.legend_ncols,
        atlas_panel_size=args.atlas_panel_size,
        time_label_size=args.time_label_size,
        atlas_row_spacing=args.atlas_row_spacing,
        atlas_panels_top=args.atlas_panels_top,
        atlas_top_margin=args.atlas_top_margin,
        legend_fontsize=args.legend_fontsize,
        legend_marker_size=args.legend_marker_size,
        inset_legend_nrows=args.inset_legend_nrows,
        inset_legend_ncols=args.inset_legend_ncols,
        bottom_legend_ncols=args.bottom_legend_ncols,
        atlas_bottom_margin=args.atlas_bottom_margin,
        show_grid=args.show_grid, grid_line_count=args.grid_line_count,
        grid_alpha=args.grid_alpha, grid_mode=args.grid_mode,
        grid_occupancy_multiplier=args.grid_occupancy_multiplier,
        grid_line_samples=args.grid_line_samples, grid_color=args.grid_color,
        grid_linewidth=args.grid_linewidth,
        grid_linestyle=args.grid_linestyle,
        views=_parse_views(args.views), seed=args.seed)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
