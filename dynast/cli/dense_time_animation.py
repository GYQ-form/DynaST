"""Volume-style dense time animations for full-trajectory h5ad predictions."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import anndata as ad
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from dynast.analysis.temporal_dynamics import dense_manifest
try:
    from dynast.analysis.temporal_dynamics import normalize_log_matrix
except ImportError:  # pragma: no cover - compatibility until Phase A lands
    def normalize_log_matrix(X, target_sum=1e4):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        totals = X.sum(axis=1, keepdims=True)
        totals = np.where(totals > 0, totals, 1.0)
        return np.log1p(X / totals * float(target_sum)).astype(np.float32)

from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.viz.slice_view import (_slice_specs,
                                    write_orthogonal_slice_frames,
                                    write_slice_timeseries_panel)
from dynast.viz.volume_render import grid_centers, voxelize


DEFAULT_GENES = ["Lsp2"]


def _resolve_path(path, base_dir: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    q = base_dir / p.name
    if q.exists():
        return q
    return base_dir / p


def _source_domain_mask(adata, source: str, domain: str | None) -> np.ndarray:
    if SOURCE_OBS_KEY in adata.obs:
        keep = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy() == str(source)
    else:
        keep = np.ones(adata.n_obs, dtype=bool)
    if domain not in (None, "", "all"):
        keep &= adata.obs["domain"].astype(str).to_numpy() == str(domain)
    return keep


def _sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(text)).strip("_") or "gene"


def _parse_genes(text: str | None) -> list[str]:
    if not text:
        return list(DEFAULT_GENES)
    return [g.strip() for g in str(text).split(",") if g.strip()]


def _normalize_gene_columns(X, indices, *, target_sum=1e4):
    """Log-normalize selected columns using each cell's full count total."""
    totals = np.asarray(X.sum(axis=1)).reshape(-1, 1).astype(np.float32)
    totals = np.where(totals > 0, totals, 1.0)
    values = X[:, indices]
    if hasattr(values, "toarray"):
        values = values.toarray()
    values = np.asarray(values, dtype=np.float32)
    return np.log1p(values / totals * np.float32(target_sum)).astype(np.float32)


def _global_grid_vmax(grids, quantile=0.995):
    """Robust shared upper color limit across every grid of one gene."""
    values = np.concatenate([
        np.asarray(grid, dtype=np.float32).ravel() for grid in grids
    ])
    positive = values[np.isfinite(values) & (values > 0)]
    vmax = float(np.quantile(positive, quantile)) if positive.size else 1.0
    return max(vmax, 1e-6)


def _global_projection_vmax(grids, projection="mip", quantile=0.995):
    values = np.concatenate([
        np.asarray(spec[0], dtype=np.float32).ravel()
        for grid in grids
        for spec in _slice_specs(grid, projection=projection)
    ])
    positive = values[np.isfinite(values) & (values > 0)]
    vmax = float(np.quantile(positive, quantile)) if positive.size else 1.0
    return max(vmax, 1e-6)


def _frame_rows(dense_dir):
    dense_dir = Path(dense_dir)
    manifest, rows = dense_manifest(dense_dir)
    out = []
    for row in rows:
        out.append({
            **row,
            "time_raw": float(row["time_raw"]),
            "time_label": str(row["time_label"]),
            "path": _resolve_path(row["path"], dense_dir),
        })
    return manifest, sorted(out, key=lambda r: r["time_raw"])


def _global_bounds(rows, *, source="model", domain=None):
    lows, highs = [], []
    for row in rows:
        a = ad.read_h5ad(row["path"], backed="r")
        try:
            keep = _source_domain_mask(a, source, domain)
            if not np.any(keep):
                continue
            coords = np.asarray(a.obsm["spatial"], dtype=np.float32)[keep]
            lows.append(coords.min(axis=0))
            highs.append(coords.max(axis=0))
        finally:
            a.file.close()
    if not lows:
        raise ValueError(f"no cells found for source={source!r}, domain={domain!r}")
    lo = np.min(np.stack(lows), axis=0)
    hi = np.max(np.stack(highs), axis=0)
    pad = np.maximum((hi - lo) * 0.02, 1e-6)
    return lo - pad, hi + pad


def _choose_top_genes(rows, requested, *, source="model", domain=None,
                      top_genes=0, target_sum=1e4):
    if top_genes <= 0:
        return requested
    sums = None
    n = 0
    genes = None
    for row in rows:
        a = ad.read_h5ad(row["path"])
        genes = list(map(str, a.var_names))
        keep = _source_domain_mask(a, source, domain)
        if not np.any(keep):
            continue
        X = normalize_log_matrix(a.X[keep], target_sum=target_sum)
        mean = np.asarray(X, dtype=np.float32).mean(axis=0)
        sums = mean if sums is None else sums + mean
        n += 1
    if sums is None or genes is None:
        return requested
    requested_set = set(requested)
    ranked = [genes[i] for i in np.argsort(-(sums / max(n, 1)))
              if genes[i] not in requested_set]
    return requested + ranked[:int(top_genes)]


def _volume_trace(grid, x, y, z, *, gene, isomin, isomax):
    return go.Volume(
        x=x, y=y, z=z, value=np.asarray(grid, dtype=np.float32).ravel(),
        isomin=float(isomin), isomax=float(isomax), opacity=0.12,
        surface_count=14, colorscale="Magma",
        caps=dict(x_show=False, y_show=False, z_show=False),
        colorbar=dict(title=gene),
    )


def _write_volume_html(grids, edges, times, out_html, *, gene, time_labels):
    centers = grid_centers(edges)
    X, Y, Z = np.meshgrid(*centers, indexing="ij")
    x, y, z = X.ravel(), Y.ravel(), Z.ravel()
    vals = np.concatenate([g.ravel() for g in grids])
    positive = vals[vals > 0]
    isomin = float(np.quantile(positive, 0.55)) if positive.size else 0.0
    isomax = float(np.quantile(positive, 0.995)) if positive.size else 1.0
    if isomax <= isomin:
        isomax = float(max(vals.max(), isomin + 1e-6))
    frames = [
        go.Frame(
            data=[_volume_trace(grid, x, y, z, gene=gene, isomin=isomin, isomax=isomax)],
            name=str(time_label),
        )
        for grid, time_label in zip(grids, time_labels)
    ]
    fig = go.Figure(data=frames[0].data if frames else [], frames=frames)
    fig.update_layout(
        title=f"{gene} dense model lognorm expression",
        scene=dict(aspectmode="data"),
        updatemenus=[dict(
            type="buttons",
            buttons=[dict(label="Play", method="animate",
                          args=[None, {"frame": {"duration": 650, "redraw": True},
                                       "fromcurrent": True}])],
        )],
        sliders=[dict(steps=[
            dict(method="animate", args=[[f.name], {"mode": "immediate",
                                                    "frame": {"duration": 0,
                                                               "redraw": True}}],
                 label=f.name)
            for f in frames
        ])],
        margin=dict(l=0, r=0, b=0, t=42),
    )
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html)
    return out_html


def _write_projection_gif(grids, times, out_gif, *, gene, time_labels,
                          projection="mip", duration=0.65, vmax=None):
    vmax = (
        _global_projection_vmax(grids, projection=projection)
        if vmax is None else float(vmax))
    frames = []
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), constrained_layout=True)
    for grid, time_label in zip(grids, time_labels):
        panels = [
            (spec[0], spec[2])
            for spec in _slice_specs(grid, projection=projection)
        ]
        for ax, (img, label) in zip(axes, panels):
            ax.clear()
            ax.imshow(img, origin="lower", cmap="magma", vmin=0.0, vmax=vmax)
            ax.set_title(f"{label}")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{gene} · {time_label}")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # ImageIO's current Pillow plugin forwards duration in milliseconds.
    imageio.mimsave(
        out_gif, frames,
        duration=max(1, int(round(float(duration) * 1000))),
        loop=0,
    )
    return out_gif


def _write_mip_gif(grids, times, out_gif, *, gene, time_labels,
                   duration=0.65, vmax=None):
    return _write_projection_gif(
        grids, times, out_gif, gene=gene, time_labels=time_labels,
        projection="mip", duration=duration, vmax=vmax)


def write_dense_time_animations(dense_dir, out_dir, *, genes=None, top_genes=0,
                                source="model", domain=None, grid_size=40,
                                smooth_sigma=1.0, target_sum=1e4,
                                gif_duration=0.65, dump_frames=False,
                                appendix_panels=False, appendix_ncols=6,
                                write_animations=True,
                                separate_gene_dirs=False,
                                projection="mip"):
    """Write ``anim_<gene>.html`` and ``anim_<gene>.gif`` for available genes."""
    out_dir = Path(out_dir)
    default_fig_dir = out_dir / "figures"
    if not separate_gene_dirs:
        default_fig_dir.mkdir(parents=True, exist_ok=True)
    manifest, rows = _frame_rows(dense_dir)
    requested = _parse_genes(",".join(genes) if isinstance(genes, (list, tuple)) else genes)
    genes = _choose_top_genes(
        rows, requested, source=source, domain=domain,
        top_genes=top_genes, target_sum=target_sum)
    available = set(map(str, manifest.get("genes", [])))
    genes = [g for g in genes if g in available]
    if not genes:
        raise ValueError(
            f"none of the requested genes are present in dense panel: {requested}"
        )
    if projection not in {"mid", "mip", "mean", "sum"}:
        raise ValueError(
            "projection must be 'mid', 'mip', 'mean', or 'sum'")

    bounds = _global_bounds(rows, source=source, domain=domain)
    gene_to_grids = {g: [] for g in genes}
    times = []
    time_labels = []
    edges_ref = None
    for row in rows:
        a = ad.read_h5ad(row["path"], backed="r")
        try:
            keep = _source_domain_mask(a, source, domain)
            if not np.any(keep):
                continue
            pos = {str(g): i for i, g in enumerate(a.var_names)}
            idx = [pos[g] for g in genes]
            coords = np.asarray(a.obsm["spatial"], dtype=np.float32)[keep]
            X_log = _normalize_gene_columns(
                a.X[keep], idx, target_sum=target_sum)
            for column, gene in enumerate(genes):
                grid, edges = voxelize(
                    coords, X_log[:, column], grid_size=grid_size,
                    bounds=bounds, smooth_sigma=smooth_sigma,
                    log_values=False)
                gene_to_grids[gene].append(grid)
                edges_ref = edges
            times.append(float(row["time_raw"]))
            time_labels.append(str(row["time_label"]))
        finally:
            a.file.close()

    outputs = []
    for gene, grids in gene_to_grids.items():
        safe = _sanitize_name(gene)
        if separate_gene_dirs:
            scope = _sanitize_name(domain or "all")
            fig_dir = out_dir / f"{safe}_{scope}" / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
        else:
            fig_dir = default_fig_dir
        shared_vmax = _global_projection_vmax(
            grids, projection=projection)
        html = None
        gif = None
        if write_animations:
            html = _write_volume_html(
                grids, edges_ref, times,
                fig_dir / f"anim_{safe}.html", gene=gene,
                time_labels=time_labels)
            gif = _write_projection_gif(
                grids, times, fig_dir / f"anim_{safe}.gif",
                gene=gene, time_labels=time_labels,
                projection=projection, duration=gif_duration,
                vmax=shared_vmax)
        frame_dir = None
        if dump_frames:
            extents = tuple(float(e[-1] - e[0]) for e in edges_ref)
            frame_dir = fig_dir / f"frames_{safe}"
            for grid, time, time_label in zip(grids, times, time_labels):
                write_orthogonal_slice_frames(
                    grid, frame_dir, f"t{time:05.1f}",
                    title=f"{gene} · {time_label}", extents=extents,
                    vmax=shared_vmax,
                    colorbar_label="log1p-normalized expression",
                    projection=projection)
        appendix_paths = None
        if appendix_panels:
            extents = tuple(float(e[-1] - e[0]) for e in edges_ref)
            appendix_paths = {}
            for view in ("xy", "xz", "yz"):
                prefix = fig_dir / f"appendix_{safe}_{view}_all_periods"
                paths = write_slice_timeseries_panel(
                    grids, times, prefix, view=view, gene=gene,
                    extents=extents, vmax=shared_vmax,
                    ncols=appendix_ncols, time_labels=time_labels,
                    projection=projection)
                appendix_paths[view] = {
                    fmt: str(path) for fmt, path in paths.items()
                }
        outputs.append({
            "gene": gene,
            "html": None if html is None else str(html),
            "gif": None if gif is None else str(gif),
            "gif_duration_seconds": (
                None if gif is None else float(gif_duration)),
            "n_frames": len(grids),
            "projection": projection,
            "frames": None if frame_dir is None else str(frame_dir),
            "shared_vmax": shared_vmax,
            "time_labels": list(time_labels),
            "appendix_panels": appendix_paths,
        })
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--genes", default=",".join(DEFAULT_GENES),
                    help="comma-separated genes; missing genes are skipped")
    ap.add_argument("--top_genes", type=int, default=0,
                    help="append this many top mean-expressed genes")
    ap.add_argument("--source", default="model")
    ap.add_argument("--domain", default=None)
    ap.add_argument("--grid_size", type=int, default=40)
    ap.add_argument("--smooth_sigma", type=float, default=1.0)
    ap.add_argument("--target_sum", type=float, default=1e4)
    ap.add_argument("--gif_duration", type=float, default=0.65)
    ap.add_argument("--dump_frames", action="store_true",
                    help="also write per-hour xy/xz/yz slice PNGs")
    ap.add_argument("--appendix_panels", action="store_true",
                    help="write all-time publication panels for xy/xz/yz")
    ap.add_argument("--appendix_ncols", type=int, default=6,
                    help="number of time panels per appendix row")
    ap.add_argument("--static_only", action="store_true",
                    help="skip HTML/GIF and only write requested static outputs")
    ap.add_argument(
        "--projection", choices=["mid", "mip", "mean", "sum"], default="mip",
        help="depth reduction used by GIF, frames, and appendix panels")
    ap.add_argument(
        "--separate_gene_dirs", action="store_true",
        help="write each gene under <gene>_<domain-or-all>/figures")
    args = ap.parse_args()
    outputs = write_dense_time_animations(
        args.dense_dir,
        args.out_dir,
        genes=_parse_genes(args.genes),
        top_genes=args.top_genes,
        source=args.source,
        domain=None if args.domain in (None, "", "all") else args.domain,
        grid_size=args.grid_size,
        smooth_sigma=args.smooth_sigma,
        target_sum=args.target_sum,
        gif_duration=args.gif_duration,
        dump_frames=args.dump_frames,
        appendix_panels=args.appendix_panels,
        appendix_ncols=args.appendix_ncols,
        write_animations=not args.static_only,
        separate_gene_dirs=args.separate_gene_dirs,
        projection=args.projection,
    )
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
