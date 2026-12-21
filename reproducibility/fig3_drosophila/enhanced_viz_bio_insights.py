"""Enhanced visualization and bio-insight pilot for real drosophila outputs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import anndata as ad
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import zarr

from dynast.analysis.domain_dynamics import domain_geometry_table
from dynast.analysis.gene_clustering import (
    build_gene_feature_table,
    cluster_gene_features,
)
from dynast.analysis.wave_detection import wave_speed_table
from dynast.data.align_drosophila import PERIOD_TIME
from dynast.data.h5ad_io import aligned_period_to_adata
from dynast.utils import data_dir, results_dir
from dynast.viz.domain_contour import (
    write_centroid_trajectory_html,
)
from dynast.viz.domain_mesh import (
    parse_domains_arg,
    write_domain_mesh_html,
)
from dynast.viz.multi_gene_overlay import write_multi_gene_overlay_html
from dynast.viz.slice_view import write_orthogonal_slices_png
from dynast.viz.volume_render import (
    get_source_arrays,
    to_dense_vector,
    voxelize,
    write_volume_html,
)


PERIOD_ORDER = ["E14-16h", "E16-18h", "L1", "L2", "L3"]
KNOWN_GENES = [
    "twist", "twi", "snail", "sna", "eve", "even-skipped", "wg", "hh",
    "dpp", "Notch", "Delta", "en", "hth", "br", "Act57B", "Mlc2",
    "wupA", "apolpp", "TotA", "Sdc",
]


def _parse_result_path(path: Path):
    m = re.search(r"loto_(\d+)_(.+?)_normalized_aligned(?:_.+)?$",
                  path.parent.name)
    if not m:
        raise ValueError(f"cannot parse result path: {path}")
    return int(m.group(1)), m.group(2)


def _period_time(period: str):
    return float(PERIOD_TIME[period])


def _result_paths(root: Path, result_tag: str | None = None):
    paths = []
    if result_tag:
        pattern = f"loto_*_normalized_aligned_{result_tag}/loto_prediction.h5ad"
    else:
        pattern = "loto_*_normalized_aligned/loto_prediction.h5ad"
    for p in root.glob(pattern):
        if "diffusion" in str(p):
            continue
        paths.append(p)
    return sorted(paths, key=lambda p: _parse_result_path(p)[0])


def _domain_suffix(domains_filter):
    selected = parse_domains_arg(domains_filter)
    if selected is None:
        return "all"
    text = "+".join(selected)
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_") or "selected"


def _source_expr_matrix(adata, source: str, genes: list[str]):
    src = adata.obs["source"].astype(str).to_numpy()
    mask = src == source
    gpos = {str(g): i for i, g in enumerate(adata.var_names)}
    cols = [gpos[g] for g in genes]
    X = adata.X[mask][:, cols]
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def _source_coords_domain(adata, source: str):
    src = adata.obs["source"].astype(str).to_numpy()
    mask = src == source
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)[mask]
    dom = adata.obs["domain"].astype(str).to_numpy()[mask]
    return coords, dom


def _read_svg_genes(result_dir: Path, target_idx: int, period: str, var_names):
    fp = result_dir / f"loto_{target_idx}_{period}_lists" / "svg_pred.txt"
    genes = []
    if fp.exists():
        for line in fp.read_text().splitlines():
            g = line.strip()
            if g and g in var_names and g not in genes:
                genes.append(g)
    return genes


def _choose_genes(anchor_adata, result_dir: Path, target_idx: int, period: str,
                  n=5):
    var = set(map(str, anchor_adata.var_names))
    genes = _read_svg_genes(result_dir, target_idx, period, var)
    for g in KNOWN_GENES:
        if g in var and g not in genes:
            genes.append(g)
    if len(genes) < n:
        src = anchor_adata.obs["source"].astype(str).to_numpy() == "model"
        X = anchor_adata.X[src]
        if hasattr(X, "toarray"):
            X = X.toarray()
        score = np.asarray(X, dtype=np.float32).mean(axis=0)
        for idx in np.argsort(-score):
            g = str(anchor_adata.var_names[idx])
            if g not in genes:
                genes.append(g)
            if len(genes) >= n:
                break
    return genes[:n]


def _write_volume_suite(anchor_adata, genes, out_dir, *, source="model",
                        period="L2", grid_size=40, domains_filter=None,
                        mesh_method="distfield", mesh_grid=64):
    out_dir = Path(out_dir)
    coords, _, domain = get_source_arrays(anchor_adata, source=source)
    selected = parse_domains_arg(domains_filter)
    if selected is not None:
        keep = np.isin(domain.astype(str), np.asarray(selected, dtype=str))
        coords = coords[keep]
        domain = domain[keep]
    suffix = _domain_suffix(domains_filter)
    gene_values = {}
    volume_files = []
    slice_files = []
    for gene in genes[:3]:
        _, expr, _ = get_source_arrays(anchor_adata, source=source, gene=gene)
        if selected is not None:
            expr = expr[keep]
        grid, edges = voxelize(coords, expr, grid_size=grid_size,
                               smooth_sigma=1.0)
        volume_files.append(str(write_volume_html(
            grid, edges, out_dir / f"volume_{source}_{period}_{suffix}_{gene}.html",
            title=f"{source} {period} {gene} volume")))
        slice_files.append(str(write_orthogonal_slices_png(
            grid, out_dir / f"slices_{source}_{period}_{suffix}_{gene}.png",
            title=f"{source} {period} {gene} slices")))
        gene_values[gene] = expr
    overlay = write_multi_gene_overlay_html(
        coords, {g: gene_values[g] for g in list(gene_values)[:3]},
        out_dir / f"multi_gene_overlay_{source}_{period}_{suffix}.html",
        title=f"{source} {period}: " + " / ".join(list(gene_values)[:3]))
    mesh = write_domain_mesh_html(
        coords, domain,
        out_dir / f"domain_mesh_{source}_{period}_{suffix}_{mesh_method}.html",
        title=f"{source} {period} domain boundaries ({mesh_method})",
        domains_filter=None, method=mesh_method, grid=mesh_grid)
    return {
        "volume_html": volume_files,
        "slice_png": slice_files,
        "overlay_html": str(overlay),
        "domain_mesh_html": str(mesh),
    }


def _write_time_animation(period_items, gene, out_html, out_gif, *,
                          source="model", max_points=1400, seed=0,
                          domains_filter=None):
    rng = np.random.default_rng(seed)
    frames = []
    first_data = None
    gif_frames = []
    fig2d, ax = plt.subplots(figsize=(5.2, 4.2))
    for item in period_items:
        adata = item["adata"]
        coords, expr, _domain = get_source_arrays(adata, source=source, gene=gene)
        selected = parse_domains_arg(domains_filter)
        if selected is not None:
            keep = np.isin(_domain.astype(str), np.asarray(selected, dtype=str))
            coords = coords[keep]
            expr = expr[keep]
        expr = np.log1p(np.clip(expr, 0, None))
        if coords.shape[0] > max_points:
            prob = expr + 1e-4
            prob = prob / prob.sum()
            idx = rng.choice(coords.shape[0], size=max_points, replace=False,
                             p=prob)
            coords_i = coords[idx]
            expr_i = expr[idx]
        else:
            coords_i = coords
            expr_i = expr
        scatter = go.Scatter3d(
            x=coords_i[:, 0], y=coords_i[:, 1], z=coords_i[:, 2],
            mode="markers",
            marker=dict(size=2.0, color=expr_i, colorscale="Magma",
                        opacity=0.72, colorbar=dict(title=gene)),
            name=item["period"],
        )
        if first_data is None:
            first_data = [scatter]
        frames.append(go.Frame(data=[scatter], name=item["period"]))

        ax.clear()
        sc = ax.scatter(coords_i[:, 0], coords_i[:, 1], c=expr_i, s=2,
                        cmap="magma")
        ax.set_title(f"{gene} {item['period']} ({source})")
        ax.set_xticks([])
        ax.set_yticks([])
        fig2d.canvas.draw()
        frame = np.asarray(fig2d.canvas.buffer_rgba())[..., :3].copy()
        gif_frames.append(frame)
    plt.close(fig2d)
    fig = go.Figure(data=first_data, frames=frames)
    fig.update_layout(
        title=f"{gene} expression through predicted time points ({source})",
        scene=dict(aspectmode="data"),
        updatemenus=[dict(
            type="buttons",
            buttons=[dict(label="Play", method="animate",
                          args=[None, {"frame": {"duration": 800,
                                                  "redraw": True}}])],
        )],
        sliders=[dict(steps=[
            dict(method="animate", args=[[f.name], {"mode": "immediate"}],
                 label=f.name) for f in frames
        ])],
        margin=dict(l=0, r=0, b=0, t=42),
    )
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html)
    imageio.mimsave(out_gif, gif_frames, duration=0.8)
    return str(out_html), str(out_gif)


def _load_period_items(paths):
    items = []
    for path in paths:
        target_idx, period = _parse_result_path(path)
        items.append({
            "target_idx": target_idx,
            "period": period,
            "time": _period_time(period),
            "adata": ad.read_h5ad(path),
            "path": str(path),
        })
    return sorted(items, key=lambda d: d["time"])


def _real_domain_period_arrays(common_domains, domains_filter=None):
    arrays = []
    selected = parse_domains_arg(domains_filter)
    for period in PERIOD_ORDER:
        a = aligned_period_to_adata(period)
        dom = a.obs["domain"].astype(str).to_numpy()
        keep = np.isin(dom, list(common_domains))
        if selected is not None:
            keep &= np.isin(dom, np.asarray(selected, dtype=str))
        arrays.append({
            "period": period,
            "time": _period_time(period),
            "coords": np.asarray(a.obsm["spatial"], dtype=np.float32)[keep],
            "domain": dom[keep],
        })
    return arrays


def _model_period_expr_items(period_items, genes, domains_filter=None):
    out = []
    for item in period_items:
        coords, dom = _source_coords_domain(item["adata"], "model")
        expr = _source_expr_matrix(item["adata"], "model", genes)
        selected = parse_domains_arg(domains_filter)
        if selected is not None:
            keep = np.isin(dom.astype(str), np.asarray(selected, dtype=str))
            coords = coords[keep]
            dom = dom[keep]
            expr = expr[keep]
        out.append({
            "period": item["period"],
            "time": item["time"],
            "source": "model",
            "coords": coords,
            "domain": dom,
            "expr": expr,
        })
    return out


def _write_4d_field_zarr(period_expr_items, genes, out_path, *, grid_size=32):
    out_path = Path(out_path)
    if out_path.exists():
        import shutil
        shutil.rmtree(out_path)
    all_coords = np.concatenate([x["coords"] for x in period_expr_items], axis=0)
    lo = all_coords.min(axis=0)
    hi = all_coords.max(axis=0)
    pad = np.maximum((hi - lo) * 0.02, 1e-6)
    bounds = (lo - pad, hi + pad)
    field = np.zeros((len(genes), len(period_expr_items),
                      grid_size, grid_size, grid_size), dtype=np.float32)
    for ti, item in enumerate(period_expr_items):
        for gi, gene in enumerate(genes):
            grid, _edges = voxelize(item["coords"], item["expr"][:, gi],
                                    grid_size=grid_size, bounds=bounds,
                                    smooth_sigma=1.0)
            field[gi, ti] = grid
    times = np.asarray([x["time"] for x in period_expr_items], dtype=np.float32)
    d_dt = np.gradient(field, times, axis=1).astype(np.float32)
    grad_mag = np.zeros_like(field)
    for gi in range(len(genes)):
        for ti in range(len(period_expr_items)):
            gx, gy, gz = np.gradient(field[gi, ti])
            grad_mag[gi, ti] = np.sqrt(gx * gx + gy * gy + gz * gz)
    root = zarr.open_group(out_path, mode="w")
    root.create_array("field", data=field, chunks=(1, 1, 16, 16, 16))
    root.create_array("d_expr_dt", data=d_dt, chunks=(1, 1, 16, 16, 16))
    root.create_array("spatial_grad_mag", data=grad_mag,
                      chunks=(1, 1, 16, 16, 16))
    root.create_array("times", data=times)
    root.attrs["genes"] = list(map(str, genes))
    root.attrs["periods"] = [x["period"] for x in period_expr_items]
    root.attrs["note"] = (
        "Pilot 4D field from existing LOTO model predictions, not dense "
        "global-ODE interpolation."
    )
    return out_path


def _write_domain_volume_plot(table, out_path):
    out_path = Path(out_path)
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    for dom, sub in table.groupby("domain"):
        sub = sub.sort_values("time")
        y_col = "vol_voxel" if "vol_voxel" in sub.columns else "hull_volume"
        ax.plot(sub["time"], sub[y_col], marker="o", label=dom)
    ax.set_xlabel("developmental time (hour)")
    ax.set_ylabel("Distance-field voxel volume")
    ax.set_title("Registered-coordinate domain occupied volume")
    ax.legend(fontsize=7, ncol=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _pathway_availability(genes):
    present = set(map(str, genes))
    rows = [{"gene": g, "in_panel": g in present} for g in KNOWN_GENES]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", default=None,
                    help="default: data/real/drosophila/results")
    ap.add_argument("--result-dir", default=None,
                    help="default: experiment/results/03-drosophila/20260703b-enhanced-viz-bio-insights")
    ap.add_argument("--anchor-target", type=int, default=3,
                    help="target index used for detailed figures; default L2")
    ap.add_argument("--grid-size", type=int, default=40)
    ap.add_argument("--field-grid-size", type=int, default=32)
    ap.add_argument("--n-module", type=int, default=10)
    ap.add_argument("--result-tag", default=None,
                    help="read tagged LOTO output directories, e.g. panel2 "
                         "matches *_normalized_aligned_panel2")
    ap.add_argument("--domains", default="all",
                    help="comma-separated domain names to visualize/analyze, "
                         "or 'all'")
    ap.add_argument("--mesh-method", default="distfield",
                    choices=["distfield", "alpha", "hull"])
    ap.add_argument("--mesh-grid", type=int, default=56)
    args = ap.parse_args()

    input_root = Path(args.input_root) if args.input_root else (
        data_dir() / "real" / "drosophila" / "results")
    result_dir = Path(args.result_dir) if args.result_dir else (
        results_dir("03-drosophila") / "20260703b-enhanced-viz-bio-insights")
    fig_dir = result_dir / "figures"
    table_dir = result_dir / "tables"
    field_dir = result_dir / "fields"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    field_dir.mkdir(parents=True, exist_ok=True)

    paths = _result_paths(input_root, result_tag=args.result_tag)
    if not paths:
        raise FileNotFoundError(f"no domain-aligned LOTO h5ad under {input_root}")
    period_items = _load_period_items(paths)
    anchor = next((x for x in period_items if x["target_idx"] == args.anchor_target),
                  period_items[-1])
    anchor_adata = anchor["adata"]
    common_domains = sorted(anchor_adata.obs["domain"].astype(str).unique())
    selected_domains = parse_domains_arg(args.domains)
    if selected_domains is not None:
        missing_domains = sorted(set(selected_domains) - set(common_domains))
        if missing_domains:
            raise ValueError(f"--domains not present in data: {missing_domains}")
    genes = _choose_genes(
        anchor_adata,
        results_dir("03-drosophila") / "20260703a-domain-aligned",
        anchor["target_idx"], anchor["period"], n=8)
    (table_dir / "selected_genes.txt").write_text("\n".join(genes) + "\n")

    viz_outputs = _write_volume_suite(
        anchor_adata, genes, fig_dir, source="model", period=anchor["period"],
        grid_size=args.grid_size, domains_filter=args.domains,
        mesh_method=args.mesh_method, mesh_grid=args.mesh_grid)
    suffix = _domain_suffix(args.domains)
    time_html, time_gif = _write_time_animation(
        period_items, genes[0],
        fig_dir / f"time_animation_model_{suffix}_{genes[0]}.html",
        fig_dir / f"time_animation_model_{suffix}_{genes[0]}.gif",
        source="model", domains_filter=args.domains)
    viz_outputs["time_animation_html"] = time_html
    viz_outputs["time_animation_gif"] = time_gif

    domain_table = domain_geometry_table(
        _real_domain_period_arrays(common_domains, domains_filter=args.domains),
        grid_size=32)
    domain_table.to_csv(table_dir / "domain_dynamics_registered_real.csv",
                        index=False)
    write_centroid_trajectory_html(
        domain_table, fig_dir / "domain_centroid_trajectories.html",
        title="Registered-coordinate domain centroid trajectories")

    period_expr = _model_period_expr_items(
        period_items, list(anchor_adata.var_names), domains_filter=args.domains)
    gene_features = build_gene_feature_table(
        period_expr, list(anchor_adata.var_names), k=12)
    gene_features.to_csv(table_dir / "gene_spatiotemporal_features_model.csv",
                         index=False)
    modules, module_summary = cluster_gene_features(
        gene_features, n_modules=args.n_module)
    modules.to_csv(table_dir / "gene_modules_model.csv", index=False)
    module_summary.to_csv(table_dir / "module_summary_model.csv", index=False)
    waves = wave_speed_table(gene_features)
    waves.to_csv(table_dir / "gene_wave_candidates_model.csv", index=False)

    pathway = _pathway_availability(anchor_adata.var_names)
    pathway.to_csv(table_dir / "pathway_gene_panel_availability.csv", index=False)

    selected_field_genes = genes[:5]
    field_items = _model_period_expr_items(
        period_items, selected_field_genes, domains_filter=args.domains)
    field_path = _write_4d_field_zarr(
        field_items, selected_field_genes,
        field_dir / "pilot_model_4d_field.zarr",
        grid_size=args.field_grid_size)

    # Simple model-vs-baseline case table from existing per-gene CSVs.
    case_rows = []
    for item in period_items:
        fp = (results_dir("03-drosophila") / "20260703a-domain-aligned"
              / f"loto_{item['target_idx']}_{item['period']}_per_gene.csv")
        if fp.exists():
            df = pd.read_csv(fp)
            if "ssim_gain" in df:
                top = df.sort_values("ssim_gain", ascending=False).head(20)
                top = top.assign(target_idx=item["target_idx"],
                                 period=item["period"])
                case_rows.append(top)
    if case_rows:
        cases = pd.concat(case_rows, ignore_index=True)
        cases.to_csv(table_dir / "model_vs_baseline_case_candidates.csv",
                     index=False)

    source_note = (
        f"tagged LOTO predictions ({args.result_tag})"
        if args.result_tag else "default untagged LOTO predictions"
    )
    summary = {
        "input_paths": [str(p) for p in paths],
        "anchor_period": anchor["period"],
        "anchor_target_idx": anchor["target_idx"],
        "selected_genes": genes,
        "common_domains": common_domains,
        "selected_domains": selected_domains or "all",
        "mesh_method": args.mesh_method,
        "result_tag": args.result_tag,
        "viz_outputs": viz_outputs,
        "domain_dynamics_csv": str(table_dir / "domain_dynamics_registered_real.csv"),
        "gene_features_csv": str(table_dir / "gene_spatiotemporal_features_model.csv"),
        "gene_modules_csv": str(table_dir / "gene_modules_model.csv"),
        "wave_candidates_csv": str(table_dir / "gene_wave_candidates_model.csv"),
        "pathway_availability_csv": str(table_dir / "pathway_gene_panel_availability.csv"),
        "pilot_4d_field_zarr": str(field_path),
        "note": (
            f"This is a visualization/bio-insight pilot using {source_note}. "
            "Dense 40+ time-point global ODE interpolation is not retrained here."
        ),
    }
    (result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
