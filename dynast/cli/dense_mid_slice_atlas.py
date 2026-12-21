"""Render dense mouse predictions as a domain-colored 2D slice/projection atlas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes

from dynast.analysis.temporal_dynamics import dense_manifest
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.data.real_mouse import _proportional_sample
from dynast.viz.domain_mesh import (
    domain_color_map,
    mouse_reference_domain_color_map,
)


def _resolve_dense_path(path, dense_dir):
    path = Path(path)
    if path.exists():
        return path
    candidate = Path(dense_dir) / path.name
    if candidate.exists():
        return candidate
    return Path(dense_dir) / path


def _select_frame_source(available_sources, requested):
    """Resolve the source used for one frame, including observed/model hybrid."""
    available = set(np.asarray(available_sources).astype(str).tolist())
    requested = str(requested)
    if requested == "hybrid":
        if "truth" in available:
            return "truth"
        if "model" in available:
            return "model"
        raise ValueError(
            "hybrid source requires a frame containing truth or model cells")
    return requested


def _load_outline_coords(row, dense_dir):
    """Load the full Stage-0 shell used to clip the corresponding dense frame."""
    reference = row.get("shell_reference") or {}
    shell_path = reference.get("path")
    if not shell_path:
        return None
    path = Path(shell_path)
    if not path.exists():
        path = Path(dense_dir) / path
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return np.asarray(data["spatial"], dtype=np.float32)
    except (KeyError, OSError, ValueError):
        return None


def _middle_slice_mask(coords, axis=2, half_width_fraction=0.02):
    """Return a centered slab mask and its coordinate center/half-width."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must have shape [N, 3], got {coords.shape}")
    axis = int(axis)
    if axis not in {0, 1, 2}:
        raise ValueError("axis must be 0, 1, or 2")
    fraction = float(half_width_fraction)
    if fraction < 0:
        raise ValueError("half_width_fraction must be non-negative")
    values = coords[:, axis]
    center = float(np.median(values))
    span = float(np.ptp(values))
    half_width = max(span * fraction, np.finfo(float).eps)
    mask = np.abs(values - center) <= half_width
    if not np.any(mask):
        mask[np.argmin(np.abs(values - center))] = True
    return mask, center, half_width


def _parse_exclude_before(values):
    rules = []
    for value in values or []:
        domain, separator, cutoff = str(value).rpartition("=")
        if not separator or not domain.strip() or not cutoff.strip():
            raise ValueError(
                "exclude-before rules must use DOMAIN=EMBRYONIC_AGE")
        try:
            cutoff_age = float(cutoff)
        except ValueError as exc:
            raise ValueError(f"invalid exclusion cutoff: {cutoff!r}") from exc
        rules.append((domain.strip(), cutoff_age))
    return rules


def _parse_exclude_domains(values):
    """Parse repeatable domain names excluded at every period."""
    domains = []
    for value in values or []:
        domain = str(value).strip()
        if domain:
            domains.append(domain)
    return list(dict.fromkeys(domains))


def _domain_colors(domain_order, palette="reference"):
    """Resolve the stable domain palette used by the atlas renderers."""
    palette = str(palette).lower()
    if palette == "default":
        return domain_color_map(domain_order)
    if palette == "reference":
        return mouse_reference_domain_color_map(domain_order)
    raise ValueError("color palette must be 'default' or 'reference'")


def _domain_age_exclusion_mask(domains, time_raw, rules):
    domains = np.asarray(domains).astype(str)
    excluded = np.zeros(len(domains), dtype=bool)
    for domain, cutoff_age in rules or []:
        if float(time_raw) < float(cutoff_age):
            excluded |= domains == str(domain)
    return excluded


def _load_growth_scale(path):
    path = Path(path)
    with path.open() as handle:
        manifest = json.load(handle)
    stages = []
    for stage, record in manifest.get("stages", {}).items():
        transform = record.get("cross_stage_transform") or {}
        radius = transform.get("xy_radius_before_scale")
        age = record.get("age")
        if age is None or radius is None:
            continue
        stages.append({
            "stage": str(stage), "age": float(age),
            "xy_radius_before_scale": float(radius),
        })
    stages.sort(key=lambda item: item["age"])
    if len(stages) < 2:
        raise ValueError(
            "growth-scale manifest needs at least two stages with age and "
            "cross_stage_transform.xy_radius_before_scale")
    reference = stages[-1]
    reference_radius = float(reference["xy_radius_before_scale"])
    if not np.isfinite(reference_radius) or reference_radius <= 0:
        raise ValueError("growth-scale reference radius must be positive")
    for item in stages:
        if (not np.isfinite(item["xy_radius_before_scale"])
                or item["xy_radius_before_scale"] <= 0):
            raise ValueError("all growth-scale radii must be positive and finite")
        item["relative_scale"] = (
            float(item["xy_radius_before_scale"]) / reference_radius)
    return {
        "manifest": str(path),
        "reference_stage": reference["stage"],
        "reference_age": reference["age"],
        "reference_xy_radius": reference_radius,
        "stages": stages,
    }


def _growth_scale_at_age(age, growth_scale):
    stages = growth_scale["stages"]
    ages = np.asarray([item["age"] for item in stages], dtype=float)
    radii = np.asarray([
        item["xy_radius_before_scale"] for item in stages], dtype=float)
    radius = float(np.interp(float(age), ages, radii))
    return radius / float(growth_scale["reference_xy_radius"])


def _frame_slice(path, *, source="model", axis=2, half_width_fraction=0.02,
                 prediction_half_width_fraction=None,
                 projection="mid", time_raw=None, exclude_before=None,
                 exclude_domains=None,
                 coordinate_scale=1.0, max_points=None, sample_floor=30,
                 rng=None):
    if projection not in {"mid", "mip"}:
        raise ValueError("projection must be 'mid' or 'mip'")
    frame = ad.read_h5ad(path, backed="r")
    try:
        sources = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        selected_source = _select_frame_source(sources, source)
        source_mask = sources == selected_source
        coords = np.asarray(frame.obsm["spatial"], dtype=np.float32)
        domains = frame.obs["domain"].astype(str).to_numpy()
    finally:
        frame.file.close()
    source_coords = coords[source_mask]
    source_domains = domains[source_mask]
    n_source_before_filter = int(source_coords.shape[0])
    excluded = np.zeros(n_source_before_filter, dtype=bool)
    if exclude_before:
        if time_raw is None:
            raise ValueError("time_raw is required when exclude_before is used")
        excluded |= _domain_age_exclusion_mask(
            source_domains, time_raw, exclude_before)
    if exclude_domains:
        excluded |= np.isin(
            source_domains,
            [str(domain) for domain in exclude_domains],
        )
    if np.any(excluded):
        source_coords = source_coords[~excluded]
        source_domains = source_domains[~excluded]
    coordinate_scale = float(coordinate_scale)
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be positive and finite")
    source_coords = source_coords * coordinate_scale
    n_excluded = n_source_before_filter - int(source_coords.shape[0])
    n_source = int(source_coords.shape[0])
    if source_coords.shape[0] == 0:
        return {
            "coords": source_coords,
            "domains": source_domains,
            "selected_source": selected_source,
            "n_source": n_source,
            "n_source_before_sampling": n_source,
            "n_slice_before_sampling": 0,
            "n_plotted": 0,
            "n_source_before_filter": n_source_before_filter,
            "n_excluded": n_excluded,
            "n_slice": 0,
            "center": np.nan,
            "half_width": np.nan,
        }
    # Model coordinates can drift along the slice axis between time points.
    # Use a wider slab for predictions while keeping observed anchors on the
    # historical narrow slab.  ``None`` preserves the direct-call behavior.
    slice_fraction = float(half_width_fraction)
    if (selected_source == "model"
            and prediction_half_width_fraction is not None):
        slice_fraction = float(prediction_half_width_fraction)
    if projection == "mid":
        center_mask, center, half_width = _middle_slice_mask(
            source_coords, axis=axis, half_width_fraction=slice_fraction)
        render_coords = source_coords[center_mask]
        render_domains = source_domains[center_mask]
    else:
        center = np.nan
        half_width = np.nan
        render_coords = source_coords
        render_domains = source_domains
    n_slice_before_sampling = int(len(render_coords))
    if (max_points is not None and int(max_points) > 0
            and n_slice_before_sampling > int(max_points)):
        if rng is None:
            rng = np.random.default_rng(0)
        selected = _proportional_sample(
            render_domains, np.arange(n_slice_before_sampling), int(max_points), rng,
            floor=int(sample_floor))
        render_coords = render_coords[selected]
        render_domains = render_domains[selected]
    n_plotted = int(len(render_coords))
    return {
        "coords": render_coords,
        "domains": render_domains,
        "selected_source": selected_source,
        "n_source": n_source,
        "n_source_before_sampling": n_source,
        "n_slice_before_sampling": n_slice_before_sampling,
        "n_plotted": n_plotted,
        "n_source_before_filter": n_source_before_filter,
        "n_excluded": n_excluded,
        "n_slice": n_plotted,
        "center": center,
        "half_width": half_width,
    }


def _display_axes(axis):
    axis = int(axis)
    remaining = [index for index in range(3) if index != axis]
    return remaining[0], remaining[1]


def _bounds_for_slice(slice_data, display_axes, *, global_bounds=None):
    if global_bounds is not None:
        return global_bounds
    coords = slice_data["coords"][:, display_axes]
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = span * 0.04
    return np.column_stack([lo - pad, hi + pad])


def _outline_mask(outline_coords, display_axes, bounds, grid_size):
    """Rasterize a dense shell projection into a filled embryo silhouette."""
    points = np.asarray(outline_coords, dtype=float)[:, display_axes]
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 3:
        return None
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    ix = np.floor((points[:, 0] - x0) / max(x1 - x0, 1e-8) * grid_size).astype(int)
    iy = np.floor((points[:, 1] - y0) / max(y1 - y0, 1e-8) * grid_size).astype(int)
    valid = (ix >= 0) & (ix < grid_size) & (iy >= 0) & (iy < grid_size)
    occupied = np.zeros((grid_size, grid_size), dtype=bool)
    occupied[iy[valid], ix[valid]] = True
    # A small morphology operation closes sampling gaps while preserving the
    # observed outer silhouette; fill_holes makes the interior fully opaque.
    occupied = binary_dilation(occupied, iterations=1)
    occupied = binary_closing(occupied, iterations=2)
    mask = binary_fill_holes(occupied)
    return mask


def _knn_fill_grid(slice_data, display_axes, bounds, *, grid_size=180, k=8,
                   outline_coords=None):
    """Return a dense domain-label grid inside the point-cloud silhouette.

    The convex hull is used only as a conservative outer silhouette.  Labels
    inside it are assigned by inverse-distance weighted KNN, which fills gaps
    caused by sparse projected cells without painting the outside background.
    """
    coords = np.asarray(slice_data["coords"], dtype=float)
    domains = np.asarray(slice_data["domains"]).astype(str)
    if coords.shape[0] < 3:
        return None
    grid_size = int(grid_size)
    if grid_size < 16:
        raise ValueError("fill grid_size must be >= 16")
    k = int(k)
    if k < 1:
        raise ValueError("fill k must be >= 1")
    points = coords[:, display_axes]
    x = np.linspace(float(bounds[0, 0]), float(bounds[0, 1]), grid_size)
    y = np.linspace(float(bounds[1, 0]), float(bounds[1, 1]), grid_size)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    query = np.column_stack([gx.ravel(), gy.ravel()])
    inside = None
    if outline_coords is not None:
        try:
            outline_mask = _outline_mask(
                outline_coords, display_axes, bounds, grid_size)
            if outline_mask is not None and np.any(outline_mask):
                inside = outline_mask.ravel()
        except Exception:
            inside = None
    if inside is None:
        try:
            hull = ConvexHull(points)
            inside = MplPath(points[hull.vertices]).contains_points(query)
        except Exception:
            return None
    labels = np.empty(query.shape[0], dtype=object)
    labels[:] = ""
    if np.any(inside):
        tree = cKDTree(points)
        distances, indices = tree.query(query[inside], k=min(k, points.shape[0]))
        distances = np.atleast_2d(distances)
        indices = np.atleast_2d(indices)
        if distances.shape[0] != indices.shape[0]:
            distances = distances.T
            indices = indices.T
        # Inverse-distance weights give nearby cells more influence while the
        # vote keeps isolated labels from producing single-pixel holes.
        weights = 1.0 / np.maximum(distances, 1e-8)
        inside_labels = domains[indices]
        for row, (row_labels, row_weights) in enumerate(
                zip(inside_labels, weights)):
            totals = {}
            for label, weight in zip(row_labels, row_weights):
                totals[label] = totals.get(label, 0.0) + float(weight)
            labels[np.flatnonzero(inside)[row]] = max(
                totals, key=totals.get)
    return gx, gy, labels.reshape(gx.shape), inside.reshape(gx.shape)


def _pad_y_bounds(bounds, fraction=0.0):
    fraction = float(fraction)
    if not np.isfinite(fraction) or fraction < 0:
        raise ValueError("panel y padding must be finite and non-negative")
    padded = np.asarray(bounds, dtype=float).copy()
    span = float(padded[1, 1] - padded[1, 0])
    pad = span * fraction / 2.0
    padded[1, 0] -= pad
    padded[1, 1] += pad
    return padded


def _plot_slice(axis, slice_data, colors, display_axes, bounds, *, point_size=3.0,
                fill=True, fill_grid_size=180, fill_k=8):
    coords = slice_data["coords"]
    domains = slice_data["domains"]
    if fill and len(coords) >= 3:
        filled = _knn_fill_grid(
            slice_data, display_axes, bounds, grid_size=fill_grid_size, k=fill_k,
            outline_coords=slice_data.get("outline_coords"))
        if filled is not None:
            gx, gy, labels, inside = filled
            rgba = np.zeros(labels.shape + (4,), dtype=float)
            for domain, color in colors.items():
                mask = (labels == str(domain)) & inside
                if np.any(mask):
                    rgba[mask] = mcolors.to_rgba(color, alpha=0.92)
            rgba[..., 3] *= inside
            axis.imshow(
                rgba, extent=(gx.min(), gx.max(), gy.min(), gy.max()),
                origin="lower", interpolation="nearest", aspect="auto",
                rasterized=True, zorder=0)
    for domain in sorted(set(domains)):
        mask = domains == domain
        axis.scatter(
            coords[mask, display_axes[0]], coords[mask, display_axes[1]],
            s=float(point_size), c=colors[str(domain)], marker="s", linewidths=0,
            alpha=0.48 if fill else 0.82, rasterized=True, zorder=1)
    axis.set_xlim(bounds[0, 0], bounds[0, 1])
    axis.set_ylim(bounds[1, 0], bounds[1, 1])
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])


def _legend_handles(domain_order, colors):
    return [
        Line2D(
            [0], [0], marker="s", linestyle="", markersize=5,
            markerfacecolor=colors[domain], markeredgewidth=0,
            label=domain,
        )
        for domain in domain_order
    ]


def _global_bounds(slices, display_axes):
    coords = np.vstack([
        item["coords"][:, display_axes] for item in slices if item["n_slice"]
    ])
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = span * 0.03
    return np.column_stack([lo - pad, hi + pad])


def _save_single_slice(path, label, slice_data, colors, domain_order,
                       display_axes, *, bounds=None, point_size=4.0,
                       axis_label="z-mid", filter_label="",
                       legend_ncols=4, panel_y_padding=0.12, fill=True,
                       fill_grid_size=180, fill_k=8):
    figure, axis = plt.subplots(figsize=(11.5, 5.0))
    figure.subplots_adjust(left=0.04, right=0.52, bottom=0.06, top=0.88)
    bounds = _bounds_for_slice(slice_data, display_axes, global_bounds=bounds)
    bounds = _pad_y_bounds(bounds, panel_y_padding)
    _plot_slice(axis, slice_data, colors, display_axes, bounds,
                point_size=point_size, fill=fill,
                fill_grid_size=fill_grid_size, fill_k=fill_k)
    suffix = f" · {filter_label}" if filter_label else ""
    source_labels = {
        "truth": "observed truth",
        "model": "predicted model",
        "baseline": "linear baseline",
    }
    source_label = source_labels.get(
        str(slice_data.get("selected_source", "model")),
        str(slice_data.get("selected_source", "model")))
    axis.set_title(
        f"{label} · {source_label} · {axis_label}{suffix}", fontsize=13)
    axis.legend(
        handles=_legend_handles(domain_order, colors), loc="upper left",
        bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=7,
        ncol=max(1, int(legend_ncols)), borderaxespad=0.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return path


def _save_atlas(path, labels, slices, colors, domain_order, display_axes,
                *, ncols=8, global_bounds=False, point_size=2.2,
                axis_label="z-mid", projection_title="middle slices",
                filter_label="", legend_ncols=4, panel_y_padding=0.12,
                panel_title_fontsize=11, fill=True, fill_grid_size=180,
                fill_k=8, source="model"):
    ncols = max(1, min(int(ncols), len(slices)))
    nrows = int(np.ceil(len(slices) / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(2.25 * ncols, 2.45 * nrows + 1.8),
        squeeze=False)
    common_bounds = _global_bounds(slices, display_axes) if global_bounds else None
    for axis, label, slice_data in zip(axes.ravel(), labels, slices):
        bounds = _bounds_for_slice(
            slice_data, display_axes, global_bounds=common_bounds)
        bounds = _pad_y_bounds(bounds, panel_y_padding)
        _plot_slice(axis, slice_data, colors, display_axes, bounds,
                    point_size=point_size, fill=fill,
                    fill_grid_size=fill_grid_size, fill_k=fill_k)
        axis.set_title(str(label), fontsize=float(panel_title_fontsize), pad=3)
    for axis in axes.ravel()[len(slices):]:
        axis.set_axis_off()
    legend_ncols = max(1, min(int(legend_ncols), len(domain_order)))
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.64,
                           wspace=0.04, hspace=0.16)
    figure.legend(
        handles=_legend_handles(domain_order, colors), loc="upper center",
        bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=7,
        ncol=legend_ncols,
        columnspacing=1.2, handletextpad=0.25)
    suffix = f" · {filter_label}" if filter_label else ""
    subject = (
        "observed anchors + nearest-origin predictions"
        if source == "hybrid" else "dense prediction")
    figure.suptitle(
        f"Mouse embryo atlas · {subject} · domain-colored {axis_label} "
        f"{projection_title}{suffix}", fontsize=15, y=0.705)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=260)
    figure.savefig(path.with_suffix(".svg"))
    plt.close(figure)
    return path


def render_mid_slice_atlas(dense_dir, out_dir, *, source="model", axis=2,
                           half_width_fraction=0.05,
                           prediction_half_width_fraction=0.15, ncols=8,
                           global_bounds=False, point_size=3.2,
                           projection="mid", exclude_before=None,
                           exclude_domains=None,
                           growth_scale_manifest=None, legend_ncols=4,
                           panel_y_padding=0.12,
                           panel_title_fontsize=11, fill=True,
                           fill_grid_size=180, fill_k=8,
                           max_points=12000, sample_floor=30, seed=0,
                           color_palette="reference"):
    dense_dir = Path(dense_dir)
    out_dir = Path(out_dir)
    manifest, rows = dense_manifest(dense_dir)
    exclude_before = list(exclude_before or [])
    exclude_domains = _parse_exclude_domains(exclude_domains)
    legend_ncols = max(1, int(legend_ncols))
    palette = str(color_palette).lower()
    if palette not in {"default", "reference"}:
        raise ValueError("color palette must be 'default' or 'reference'")
    growth_scale = (
        _load_growth_scale(growth_scale_manifest)
        if growth_scale_manifest else None)
    slices = []
    labels = []
    summary_rows = []
    outline_cache = {}
    rng = np.random.default_rng(seed)
    for row in rows:
        display_scale = (
            _growth_scale_at_age(row["time_raw"], growth_scale)
            if growth_scale else 1.0)
        path = _resolve_dense_path(row["path"], dense_dir)
        data = _frame_slice(
            path, source=source, axis=axis,
            half_width_fraction=half_width_fraction,
            prediction_half_width_fraction=prediction_half_width_fraction,
            projection=projection, time_raw=float(row["time_raw"]),
            exclude_before=exclude_before,
            exclude_domains=exclude_domains,
            coordinate_scale=display_scale, max_points=max_points,
            sample_floor=sample_floor, rng=rng)
        shell_path = (row.get("shell_reference") or {}).get("path")
        if shell_path not in outline_cache:
            outline_cache[shell_path] = _load_outline_coords(row, dense_dir)
        outline = outline_cache[shell_path]
        if outline is not None:
            data["outline_coords"] = outline * display_scale
        slices.append(data)
        labels.append(str(row["time_label"]))
        summary_rows.append({
            "time_raw": float(row["time_raw"]),
            "time_label": str(row["time_label"]),
            "source": str(source),
            "selected_source": str(data["selected_source"]),
            "projection": str(projection),
            "axis": int(axis),
            "half_width_fraction": float(
                prediction_half_width_fraction
                if data["selected_source"] == "model"
                and prediction_half_width_fraction is not None
                else half_width_fraction),
            "slice_center": data["center"],
            "slice_half_width": data["half_width"],
            "n_source": data["n_source"],
            "n_source_before_filter": data["n_source_before_filter"],
            "n_source_before_sampling": data.get(
                "n_source_before_sampling", data["n_source"]),
            "n_slice_before_sampling": data.get(
                "n_slice_before_sampling", data["n_slice"]),
            "n_plotted": data["n_plotted"],
            "n_excluded": data["n_excluded"],
            "n_slice": data["n_slice"],
            "n_domains": int(len(set(data["domains"]))),
            "display_scale_factor": float(display_scale),
        })
    if not slices or not any(item["n_slice"] for item in slices):
        raise ValueError(f"no cells found for source={source!r}")
    # Keep the complete domain vocabulary from the source manifest in the
    # legend, even when a sampled frame has no cells for some domains.
    excluded_domain_set = set(exclude_domains)
    domain_order = [
        str(domain) for domain in manifest.get("domain_names", [])
        if str(domain) not in excluded_domain_set
    ]
    present = {str(domain) for item in slices for domain in item["domains"]}
    if not domain_order:
        domain_order = sorted(present)
    else:
        domain_order.extend(sorted(present - set(domain_order)))
    colors = _domain_colors(domain_order, palette)
    display_axes = _display_axes(axis)
    axis_name = ["x", "y", "z"][axis]
    axis_label = (
        f"{axis_name}-mid" if projection == "mid"
        else f"{axis_name}-projection")
    projection_title = (
        "middle slices" if projection == "mid" else "full-depth overlays")
    filter_label = ", ".join(
        f"filtered {domain}<E{cutoff_age:g}"
        for domain, cutoff_age in exclude_before)
    global_filter_label = ", ".join(
        f"excluded {domain}" for domain in exclude_domains)
    filter_label = " · ".join(filter(None, [filter_label, global_filter_label]))
    if growth_scale:
        scale_label = (
            f"growth scale restored relative to "
            f"{growth_scale['reference_stage']}=1.00×")
        filter_label = " · ".join(filter(None, [filter_label, scale_label]))
    atlas_stem = (
        "domain_mid_slice_atlas" if projection == "mid"
        else "domain_mip_atlas")
    single_dir_name = "mid_slices" if projection == "mid" else "mip_projections"
    summary_stem = (
        "domain_mid_slice_summary" if projection == "mid"
        else "domain_mip_summary")
    figure_dir = out_dir / "figures"
    atlas = _save_atlas(
        figure_dir / f"{atlas_stem}.png", labels, slices, colors,
        domain_order, display_axes, ncols=ncols,
        global_bounds=bool(global_bounds or growth_scale),
        point_size=point_size, axis_label=axis_label,
        projection_title=projection_title, filter_label=filter_label,
        legend_ncols=legend_ncols, panel_y_padding=panel_y_padding,
        panel_title_fontsize=panel_title_fontsize, fill=fill,
        fill_grid_size=fill_grid_size, fill_k=fill_k, source=source)
    single_dir = figure_dir / single_dir_name
    common_bounds = (
        _global_bounds(slices, display_axes)
        if global_bounds or growth_scale else None)
    for label, slice_data in zip(labels, slices):
        safe_label = str(label).replace(".", "p")
        _save_single_slice(
            single_dir / f"dense_{safe_label}.png", label, slice_data,
            colors, domain_order, display_axes,
            bounds=common_bounds,
            point_size=max(point_size, 3.5), axis_label=axis_label,
            filter_label=filter_label, legend_ncols=legend_ncols,
            panel_y_padding=panel_y_padding, fill=fill,
            fill_grid_size=fill_grid_size, fill_k=fill_k)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(
        tables_dir / f"{summary_stem}.csv", index=False)
    metadata = {
        "dense_dir": str(dense_dir),
        "source": str(source),
        "selected_source_counts": pd.Series(
            [row["selected_source"] for row in summary_rows]
        ).value_counts().to_dict(),
        "projection": str(projection),
        "exclude_domain_before": [
            {"domain": domain, "cutoff_age": float(cutoff_age)}
            for domain, cutoff_age in exclude_before
        ],
        "exclude_domains": list(exclude_domains),
        "n_excluded_total": int(sum(
            row["n_excluded"] for row in summary_rows)),
        "axis": int(axis),
        "axis_label": axis_label,
        "half_width_fraction": float(half_width_fraction),
        "prediction_half_width_fraction": (
            None if prediction_half_width_fraction is None
            else float(prediction_half_width_fraction)),
        "n_frames": len(slices),
        "domain_order": domain_order,
        "color_palette": palette,
        "global_bounds": bool(global_bounds or growth_scale),
        "legend_ncols": int(legend_ncols),
        "panel_y_padding_fraction": float(panel_y_padding),
        "panel_title_fontsize": float(panel_title_fontsize),
        "fill": bool(fill),
        "fill_method": "shell_mask_knn_with_hull_fallback" if fill else "none",
        "fill_grid_size": int(fill_grid_size),
        "fill_k": int(fill_k),
        "max_points_per_frame": (
            None if max_points is None else int(max_points)),
        "sample_floor_per_domain": int(sample_floor),
        "seed": int(seed),
        "growth_scale": growth_scale,
        "atlas_png": str(atlas),
        "atlas_svg": str(atlas.with_suffix(".svg")),
        "single_slice_dir": str(single_dir),
        "summary_csv": str(tables_dir / f"{summary_stem}.csv"),
        "interpretation": (
            ("observed truth cells at measured ages and model cells at "
             "interpolated ages " if source == "hybrid" else
             "domain-colored predicted model cells ")
            + ("in a source-specific centered z slab; " if projection == "mid" else
               "projected along z; ")
            + ("Stage 0 growth scale restored; " if growth_scale else "")
            + "this is a 2D display, not a new geometry validation metric"
        ),
    }
    metadata["summary_json"] = str(out_dir / f"{summary_stem}.json")
    with (out_dir / f"{summary_stem}.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source", default="model")
    parser.add_argument("--projection", choices=["mid", "mip"], default="mid")
    parser.add_argument("--axis", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--half-width-fraction", type=float, default=0.05)
    parser.add_argument(
        "--prediction-half-width-fraction", type=float, default=0.15,
        help="half-width as a fraction of the per-frame axis span for model cells")
    parser.add_argument("--ncols", type=int, default=8)
    parser.add_argument("--global-bounds", action="store_true")
    parser.add_argument("--legend-ncols", type=int, default=4)
    parser.add_argument("--panel-y-padding", type=float, default=0.12)
    parser.add_argument("--panel-title-fontsize", type=float, default=11)
    parser.add_argument(
        "--no-fill", action="store_true",
        help="disable convex-hull KNN raster filling and draw sparse points only")
    parser.add_argument("--fill-grid-size", type=int, default=180)
    parser.add_argument("--fill-k", type=int, default=8)
    parser.add_argument(
        "--growth-scale-manifest", default=None,
        help="Stage 0 aligned manifest used to restore relative embryo size")
    parser.add_argument("--point-size", type=float, default=3.2)
    parser.add_argument("--max-points", type=int, default=12000,
                        help="per-frame rendered-point cap; for mid, applied after slab selection; <=0 disables sampling")
    parser.add_argument("--sample-floor", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--color-palette", choices=["default", "reference"], default="reference",
        help="domain color palette; reference matches the 3D mouse atlas")
    parser.add_argument(
        "--exclude-before", action="append", default=[],
        metavar="DOMAIN=AGE",
        help="drop selected-source cells for raw ages below AGE; repeatable")
    parser.add_argument(
        "--exclude-domain", action="append", default=[], metavar="DOMAIN",
        help="drop a selected-source domain at every time; repeatable")
    args = parser.parse_args()
    exclude_before = _parse_exclude_before(args.exclude_before)
    exclude_domains = _parse_exclude_domains(args.exclude_domain)
    output = render_mid_slice_atlas(
        args.dense_dir, args.out_dir, source=args.source, axis=args.axis,
        half_width_fraction=args.half_width_fraction, ncols=args.ncols,
        prediction_half_width_fraction=args.prediction_half_width_fraction,
        global_bounds=args.global_bounds, point_size=args.point_size,
        projection=args.projection, exclude_before=exclude_before,
        exclude_domains=exclude_domains,
        growth_scale_manifest=args.growth_scale_manifest,
        legend_ncols=args.legend_ncols,
        panel_y_padding=args.panel_y_padding,
        panel_title_fontsize=args.panel_title_fontsize,
        fill=not args.no_fill, fill_grid_size=args.fill_grid_size,
        fill_k=args.fill_k, max_points=args.max_points,
        sample_floor=args.sample_floor, seed=args.seed,
        color_palette=args.color_palette)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
