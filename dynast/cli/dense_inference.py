"""Dense time inference from a full-trajectory real-data checkpoint."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from dynast.data import build_graph, load_drosophila, load_mouse_embryo
from dynast.data import real_mouse as mouse_data
from dynast.data.align_mouse_embryo import aligned_dir as mouse_aligned_dir
from dynast.eval.shell_clip import build_shell, clip_to_shell
from dynast.data.h5ad_io import SOURCE_OBS_KEY, write_adata
from dynast.models import (
    ExpressionDecoder,
    FeedForwardEncoder,
    LatentODEFunc,
    NTFDensifyConfig,
    VelocityFieldODE,
    densify_point_cloud,
)
from dynast.models.flow import make_pcw_position, predict_coords
from dynast.train import encode_all
from dynast.train.train_dynamics import aggregate_domains, predict_state
from dynast.utils import get_device, set_seed


@dataclass
class _OriginSource:
    coords: torch.Tensor
    domain: torch.Tensor
    size_factor: torch.Tensor | None
    trajectory_ids: np.ndarray


def _parse_origin_source_cells(values):
    """Parse repeated/comma-separated ``STAGE=N`` origin source overrides."""
    if values is None:
        return {}
    if isinstance(values, dict):
        entries = [f"{stage}={count}" for stage, count in values.items()]
    elif isinstance(values, str):
        entries = [values]
    else:
        entries = list(values)
    result = {}
    for value in entries:
        for entry in str(value).split(","):
            entry = entry.strip()
            if not entry:
                continue
            stage, separator, count = entry.partition("=")
            stage = stage.strip()
            if not separator or not stage:
                raise ValueError(
                    "origin source cells must use STAGE=N, for example E16.5=300000")
            try:
                count = int(count)
            except ValueError as error:
                raise ValueError(f"invalid origin source cell count: {entry}") from error
            if count <= 0:
                raise ValueError("origin source cell counts must be positive")
            if stage in result:
                raise ValueError(f"duplicate origin source stage: {stage}")
            result[stage] = count
    return result


def _graph_origin_source(graph, adata):
    return _OriginSource(
        coords=graph.coords,
        domain=graph.domain,
        size_factor=graph.size_factor,
        trajectory_ids=np.asarray(adata.obs_names, dtype=object).astype(str),
    )


def _load_mouse_origin_source(stage, cap, *, meta, loader_args, device, seed):
    """Load a stage-specific raw aligned point cloud without expression matrices."""
    if loader_args.get("align_domain_cells", False):
        raise ValueError(
            "origin source overrides do not support align_domain_cells checkpoints")
    if stage not in mouse_data.STAGES:
        raise ValueError(f"unknown mouse origin stage: {stage}")

    payload = mouse_data._aligned_payload(stage)
    domain_names = np.asarray(meta["domain_names"], dtype=object).astype(str)
    eligible = np.flatnonzero(np.isin(payload["annotations"], domain_names))
    rng = np.random.default_rng(int(seed) + mouse_data.STAGES.index(stage))
    sampling = str(loader_args.get("sampling", "quota"))
    if sampling == "proportional":
        selected = mouse_data._proportional_sample(
            payload["annotations"], eligible, int(cap), rng,
            floor=int(loader_args.get("sample_floor", 120)))
    elif sampling == "quota":
        selected = mouse_data._stratified_sample(
            payload["annotations"], eligible, int(cap), rng)
    else:
        raise ValueError(f"unsupported mouse origin sampling mode: {sampling}")

    slice_indices = payload["slice_index"][selected]
    source_rows = payload["source_row"][selected]
    libraries = np.zeros(len(selected), dtype=np.float64)
    for slice_index, slice_name in enumerate(payload["slice_names"]):
        positions = np.flatnonzero(slice_indices == slice_index)
        if not len(positions):
            continue
        with h5py.File(mouse_data.raw_dir() / slice_name, "r") as handle:
            libraries[positions] = handle["obs/total_counts"][
                source_rows[positions]]

    period_names = list(meta["period_names"])
    origin_index = period_names.index(stage)
    coords = payload["coords"][selected].astype(np.float32)
    if meta.get("normalize_coords", False):
        scaling = meta["spatial_scaling"][origin_index]
        mins = np.asarray(scaling["mins"], dtype=np.float32)
        ranges = np.asarray(scaling["ranges"], dtype=np.float32)
        coords = ((coords - mins) / ranges).astype(np.float32)
    domain_to_int = {name: index for index, name in enumerate(domain_names)}
    domains = np.asarray(
        [domain_to_int[name] for name in payload["annotations"][selected]],
        dtype=np.int64,
    )
    median = float(meta["global_library_median"])
    size_factor = np.clip(
        libraries / max(median, 1e-8), 1e-2, None).astype(np.float32)
    selected_slice_names = payload["slice_names"][slice_indices]
    trajectory_ids = np.asarray([
        f"{stage}:{slice_name}:{row}"
        for slice_name, row in zip(selected_slice_names, source_rows)
    ], dtype=object)
    print(
        f"[dense-origin] {stage} N={len(selected):,} "
        f"domains={len(np.unique(domains))} sampling={sampling}")
    return _OriginSource(
        coords=torch.as_tensor(coords, dtype=torch.float32, device=device),
        domain=torch.as_tensor(domains, dtype=torch.long, device=device),
        size_factor=torch.as_tensor(
            size_factor, dtype=torch.float32, device=device).reshape(-1, 1),
        trajectory_ids=trajectory_ids.astype(str),
    )


def _decode_expected_batched(decoder, latent, size_factor, batch_index,
                             batch_size=8192):
    """Decode a large point cloud while bounding peak accelerator memory."""
    if int(batch_size) <= 0:
        raise ValueError("decode batch size must be positive")
    parts = []
    for start in range(0, len(latent), int(batch_size)):
        stop = min(start + int(batch_size), len(latent))
        batch_sf = None if size_factor is None else size_factor[start:stop]
        output = decoder(
            latent[start:stop], size_factor=batch_sf, b_idx=batch_index)
        parts.append(
            decoder.expected(output).detach().cpu().numpy().astype(np.float32))
    if not parts:
        return np.empty((0, int(decoder.n_genes)), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def _domain_centroids_nan(coords, domain, n_domains):
    coords = np.asarray(coords, dtype=np.float32)
    domain = np.asarray(domain, dtype=int)
    out = np.full((n_domains, coords.shape[1]), np.nan, dtype=np.float32)
    for d in range(n_domains):
        m = domain == d
        if np.any(m):
            out[d] = coords[m].mean(0)
    return out


def _domain_centroids(coords, domain, n_domains):
    out = _domain_centroids_nan(coords, domain, n_domains)
    return np.nan_to_num(out, nan=0.0)


def _interp_stack(stack, knot_t, target_t):
    stack = np.asarray(stack, dtype=np.float32)
    knot_t = np.asarray(knot_t, dtype=float)
    out = np.zeros(stack.shape[1:], dtype=np.float32)
    for idx in np.ndindex(stack.shape[1:-1]):
        for j in range(stack.shape[-1]):
            vals = stack[(slice(None),) + idx + (j,)]
            mask = np.isfinite(vals)
            if not mask.any():
                out[idx + (j,)] = 0.0
            elif mask.sum() == 1:
                out[idx + (j,)] = vals[mask][0]
            else:
                out[idx + (j,)] = np.interp(target_t, knot_t[mask], vals[mask])
    return out


def _domain_mean_profiles(graphs, n_domains):
    profiles = []
    for g in graphs:
        x = g.expr.detach().cpu().numpy()
        d = g.domain.detach().cpu().numpy()
        prof = np.full((n_domains, x.shape[1]), np.nan, dtype=np.float32)
        for dom in range(n_domains):
            m = d == dom
            if np.any(m):
                prof[dom] = x[m].mean(0)
        profiles.append(prof)
    return np.stack(profiles)


def _interp_spatial_scaling(meta, t_norm):
    if "spatial_scaling" not in meta:
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
    scaling = meta["spatial_scaling"]
    knot_t = np.asarray(meta["time_points"], dtype=float)
    mins = np.stack([np.asarray(s["mins"], dtype=np.float32) for s in scaling])
    ranges = np.stack([np.asarray(s["ranges"], dtype=np.float32) for s in scaling])
    out_min = np.array([np.interp(t_norm, knot_t, mins[:, c])
                        for c in range(mins.shape[1])], dtype=np.float32)
    out_range = np.array([np.interp(t_norm, knot_t, ranges[:, c])
                          for c in range(ranges.shape[1])], dtype=np.float32)
    return out_min, out_range


def _raw_to_normalized_time(meta, raw_values):
    raw_times = np.asarray(meta["time_points_raw"], dtype=float)
    normalized = np.asarray(meta["time_points"], dtype=float)
    order = np.argsort(raw_times)
    return np.interp(np.asarray(raw_values, dtype=float),
                     raw_times[order], normalized[order])


def _nearest_observed_indices(observed_raw, target_raw, tie_break="later"):
    """Map targets to nearest observations with an explicit age tie rule."""
    if tie_break not in {"later", "earlier"}:
        raise ValueError("tie_break must be 'later' or 'earlier'")
    observed_raw = np.asarray(observed_raw, dtype=float)
    target_raw = np.asarray(target_raw, dtype=float)
    indices = []
    for target in target_raw:
        distance = np.abs(observed_raw - target)
        candidates = np.flatnonzero(np.isclose(
            distance, distance.min(), rtol=0.0, atol=1e-8))
        candidate_ages = observed_raw[candidates]
        chosen = (np.argmax(candidate_ages) if tie_break == "later"
                  else np.argmin(candidate_ages))
        indices.append(int(candidates[chosen]))
    return np.asarray(indices, dtype=int)


def _aggregate_domains_nan(z, domain, n_domains):
    aggregate = aggregate_domains(z, domain, n_domains).detach().cpu().numpy()
    domains = domain.detach().cpu().numpy()
    for index in range(n_domains):
        if not np.any(domains == index):
            aggregate[index] = np.nan
    return aggregate


def _load_dataset(config, meta):
    dataset = config.get("dataset", meta.get("dataset", "drosophila"))
    loader_args = dict(config["loader_args"])
    loader_args["gene_subset"] = list(meta["genes"])
    loader_args["force_genes"] = list(meta.get("force_genes", []))
    if dataset == "mouse":
        adatas, loaded_meta = load_mouse_embryo(verbose=True, **loader_args)
    else:
        allowed = {
            "n_hvg", "max_cells_per_period", "gene_strategy",
            "n_input_genes", "expr_prop_top", "expr_prop_min",
            "n_marker_genes", "force_genes", "filter_common_domains",
            "normalize_coords", "align_domain_cells", "seed", "gene_subset",
            "min_domain_cells",
        }
        adatas, loaded_meta = load_drosophila(
            verbose=True,
            **{key: value for key, value in loader_args.items()
               if key in allowed})
    if list(loaded_meta["genes"]) != list(meta["genes"]):
        raise ValueError("dense loader gene order differs from checkpoint")
    if list(loaded_meta["domain_names"]) != list(meta["domain_names"]):
        raise ValueError("dense loader domain vocabulary differs from checkpoint")
    return dataset, adatas, loaded_meta


def _build_models(config):
    G, T, C = int(config["G"]), int(config["T"]), int(config["C"])
    d_latent = int(config["d_latent"])
    n_domains = int(config["n_domains"])
    if config.get("scvi_encoder", True):
        enc = FeedForwardEncoder(
            n_genes=G, d_latent=d_latent, hidden=256, depth=2, n_time=T,
            variational=True,
            use_batch_emb=bool(config.get("scvi_batch_correction", False)),
            n_batch=T, count_input=True)
    else:
        raise NotImplementedError("dense inference currently supports scVI encoder checkpoints")
    dec = ExpressionDecoder(
        d_latent=d_latent, n_genes=G,
        likelihood=config.get("stage1_decoder_name") or config["decoder"],
        use_dropout_head=False,
        n_batch=(T if config.get("scvi_batch_correction", False) else 0),
        batch_emb_dim=(16 if config.get("scvi_batch_correction", False) else 0))
    odefunc = LatentODEFunc(
        d_latent=d_latent, coord_dim=C, use_flow=False, n_domains=n_domains,
        dom_emb_dim=int(config.get("dom_emb_dim", 0)))
    flowfunc = None
    if config.get("path", "B") == "B":
        flowfunc = VelocityFieldODE(
            coord_dim=C, n_domains=n_domains,
            dom_emb_dim=int(config.get("dom_emb_dim", 0)))
    return enc, dec, odefunc, flowfunc


def _load_checkpoint(checkpoint, device):
    ckpt_dir = Path(checkpoint)
    ckpt = torch.load(ckpt_dir / "model_checkpoint.pt", map_location=device)
    meta_json = json.load(open(ckpt_dir / "meta.json"))
    config = ckpt["config"]
    enc, dec, odefunc, flowfunc = _build_models(config)
    enc.load_state_dict(ckpt["encoder"])
    dec.load_state_dict(ckpt["decoder"])
    odefunc.load_state_dict(ckpt["odefunc"])
    if flowfunc is not None and ckpt.get("flowfunc") is not None:
        flowfunc.load_state_dict(ckpt["flowfunc"])
    for m in [enc, dec, odefunc, flowfunc]:
        if m is not None:
            m.to(device).eval()
    return enc, dec, odefunc, flowfunc, config, meta_json["meta"]


def _parse_t_eval(text):
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


@torch.no_grad()
def run_dense_inference(checkpoint, t_eval_raw, out_dir, *, device=None,
                        seed=0, max_write_cells=0, clip_shell=False,
                        shell_ref_dir=None, shell_method="hull",
                        include_truth=True, expected_dataset=None,
                        origin_mode="first", origin_tie_break="later",
                        origin_source_cells=None,
                        spatial_densify="none", ntf_density_factor=2.0,
                        ntf_n_generate=0, ntf_epochs=80,
                        ntf_batch_size=2048, ntf_learning_rate=1e-3,
                        ntf_dist_tol=2.0, ntf_hidden=64, ntf_depth=2,
                        ntf_n_levels=8, ntf_features_per_level=2,
                        ntf_log2_hashmap_size=15, ntf_base_resolution=2,
                        ntf_level_scale=1.5):
    set_seed(seed)
    device = device or get_device()
    enc, dec, odefunc, flowfunc, config, meta = _load_checkpoint(checkpoint, device)
    dataset, adatas, _meta_loaded = _load_dataset(config, meta)
    if expected_dataset is not None and dataset != expected_dataset:
        raise ValueError(
            f"checkpoint dataset is {dataset}, requested {expected_dataset}")
    graphs = [build_graph(a, k=int(config["k"]), feat_key=config.get("feat_key"),
                          device=device) for a in adatas]
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    n_domains = int(config["n_domains"])
    time_points = np.asarray(meta["time_points"], dtype=float)
    raw_times = np.asarray(meta["time_points_raw"], dtype=float)
    period_names = list(meta.get(
        "period_names", [str(value) for value in raw_times]))
    state_mode = config.get("state_mode", "domain")
    if state_mode == "post_aggregate":
        state_mode = "cell"
    if origin_mode not in {"first", "nearest"}:
        raise ValueError("origin_mode must be 'first' or 'nearest'")
    if spatial_densify not in {"none", "ntf"}:
        raise ValueError("spatial_densify must be 'none' or 'ntf'")
    if spatial_densify == "ntf" and ntf_n_generate < 0:
        raise ValueError("ntf_n_generate must be non-negative")
    if flowfunc is None:
        raise ValueError("dense geometry inference requires path B checkpoint")

    anchor_z_base = None
    anchor_x = None
    if config.get("anchor_state", False):
        z_knots = np.stack([
            _aggregate_domains_nan(latent[i], graphs[i].domain, n_domains)
            for i in range(len(graphs))
        ])
        anchor_z_base = make_pcw_position(time_points, z_knots, device=device)
    if config.get("anchor_geom", False) and flowfunc is not None:
        c_knots = np.stack([
            _domain_centroids_nan(
                graphs[i].coords.detach().cpu().numpy(),
                graphs[i].domain.detach().cpu().numpy(), n_domains)
            for i in range(len(graphs))
        ])
        anchor_x = make_pcw_position(time_points, c_knots, device=device)

    t_eval_raw = np.asarray(t_eval_raw, dtype=float)
    t_eval_norm = _raw_to_normalized_time(meta, t_eval_raw)
    origin_indices = (
        np.zeros(len(t_eval_raw), dtype=int)
        if origin_mode == "first" else
        _nearest_observed_indices(
            raw_times, t_eval_raw, tie_break=origin_tie_break)
    )
    source_cell_overrides = _parse_origin_source_cells(origin_source_cells)
    if source_cell_overrides and dataset != "mouse":
        raise ValueError("origin source cell overrides currently require mouse data")
    if source_cell_overrides and state_mode != "domain":
        raise ValueError(
            "origin source cell overrides require a domain-state checkpoint")
    unknown_stages = sorted(set(source_cell_overrides) - set(period_names))
    if unknown_stages:
        raise ValueError(f"origin source stages are absent from checkpoint: {unknown_stages}")
    origin_sources = {
        index: _graph_origin_source(graph, adatas[index])
        for index, graph in enumerate(graphs)
    }
    for stage, count in source_cell_overrides.items():
        origin_index = period_names.index(stage)
        origin_sources[origin_index] = _load_mouse_origin_source(
            stage, count, meta=meta, loader_args=config["loader_args"],
            device=device, seed=seed)

    predictions = {}
    for origin in np.unique(origin_indices):
        origin = int(origin)
        training_source = graphs[origin]
        source = origin_sources[origin]
        source_domain = source.domain
        source_state = (
            aggregate_domains(latent[origin], training_source.domain, n_domains)
            if state_mode == "domain" else latent[origin])
        source_anchor_z = anchor_z_base
        if state_mode == "cell" and anchor_z_base is not None:
            source_anchor_z = (
                lambda t, dom=source_domain: anchor_z_base(t)[dom])
        positions = np.flatnonzero(origin_indices == origin)
        exact = positions[np.isclose(
            t_eval_norm[positions], time_points[origin], atol=1e-8)]
        source_coords_np = source.coords.detach().cpu().numpy()
        for position in exact:
            predictions[int(position)] = {
                "state": source_state,
                "coords_norm": source_coords_np,
            }

        for direction in ("forward", "backward"):
            if direction == "forward":
                branch = positions[t_eval_norm[positions] > time_points[origin] + 1e-8]
                branch = branch[np.argsort(t_eval_norm[branch])]
            else:
                branch = positions[t_eval_norm[positions] < time_points[origin] - 1e-8]
                branch = branch[np.argsort(-t_eval_norm[branch])]
            if not len(branch):
                continue
            branch_t = np.concatenate([
                [time_points[origin]], t_eval_norm[branch]])
            z_branch = predict_state(
                odefunc, source_state, branch_t, device=device,
                anchor_fn=source_anchor_z,
                dom_ids=(source_domain if state_mode == "cell" else None))
            X_branch = predict_coords(
                flowfunc, source.coords, branch_t, device=device,
                dom_ids=source_domain, anchor_fn=anchor_x)
            for offset, position in enumerate(branch, start=1):
                predictions[int(position)] = {
                    "state": z_branch[offset],
                    "coords_norm": X_branch[offset].detach().cpu().numpy(),
                }
    if len(predictions) != len(t_eval_raw):
        missing = sorted(set(range(len(t_eval_raw))) - set(predictions))
        raise RuntimeError(f"missing dense predictions at target indices {missing}")

    prof_stack = _domain_mean_profiles(graphs, n_domains)
    cent_stack = np.stack([
        _domain_centroids_nan(
            g.coords.detach().cpu().numpy(),
            g.domain.detach().cpu().numpy(), n_domains)
        for g in graphs
    ])
    domain_names = np.asarray(meta["domain_names"], dtype=object).astype(str)
    genes = np.asarray(meta["genes"], dtype=object).astype(str)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    domain_presence = np.asarray(
        meta.get("domain_presence",
                 np.ones((len(graphs), n_domains), dtype=bool)), dtype=bool)
    time_unit = str(meta.get("time_unit", "hour"))
    for k, (raw_time, t_norm) in enumerate(zip(t_eval_raw, t_eval_norm)):
        origin_index = int(origin_indices[k])
        source = origin_sources[origin_index]
        source_domain = source.domain
        source_domain_np = source_domain.detach().cpu().numpy()
        source_coords_np = source.coords.detach().cpu().numpy()
        source_centroids = _domain_centroids(
            source_coords_np, source_domain_np, n_domains)
        source_sf = (source.size_factor
                     if getattr(enc, "count_input", False) else None)
        trajectory_ids = source.trajectory_ids
        z_state = predictions[k]["state"]
        X_model_norm = predictions[k]["coords_norm"]
        pred_z = (z_state if state_mode == "cell" else
                  z_state[source_domain])
        x_model = _decode_expected_batched(
            dec, pred_z, source_sf, origin_index)
        prof = _interp_stack(prof_stack, time_points, t_norm)
        x_base = prof[source_domain_np].astype(np.float32)
        cent = _interp_stack(cent_stack, time_points, t_norm)
        X_base_norm = (
            source_coords_np - source_centroids[source_domain_np]
            + cent[source_domain_np])
        mins, ranges = _interp_spatial_scaling(meta, t_norm)
        X_model = X_model_norm * ranges + mins
        X_base = X_base_norm * ranges + mins
        nearest_observed = origin_index
        presence_keep = domain_presence[nearest_observed, source_domain_np]
        idx = np.flatnonzero(presence_keep)
        presence_removed_fraction = float(
            1.0 - len(idx) / max(len(source_domain_np), 1))
        clip_summary = None
        shell_reference = None
        if clip_shell:
            if dataset != "mouse" and shell_ref_dir is None:
                raise ValueError("--shell_ref_dir is required outside mouse data")
            reference_dir = Path(shell_ref_dir) if shell_ref_dir else mouse_aligned_dir()
            shell_stage = period_names[nearest_observed]
            shell_path = reference_dir / f"{shell_stage}.npz"
            if not shell_path.exists():
                raise FileNotFoundError(f"shell reference missing: {shell_path}")
            shell_coords = np.load(shell_path, allow_pickle=True)["spatial"]
            shell_coords_norm = (shell_coords - mins) / ranges
            shell = build_shell(shell_coords_norm, method=shell_method)
            _, _, shell_keep, clip_summary = clip_to_shell(
                X_model_norm[idx], source_domain_np[idx], shell,
                domain_names=domain_names)
            idx = idx[shell_keep]
            shell_reference = {
                "stage": shell_stage,
                "age": float(raw_times[nearest_observed]),
                "exact_observed_age": bool(np.isclose(
                    t_norm, time_points[nearest_observed])),
                "path": str(shell_path),
            }
        if max_write_cells and len(idx) > int(max_write_cells):
            idx = idx[np.linspace(
                0, len(idx) - 1, int(max_write_cells)).astype(int)]

        model_idx = idx
        model_coords = X_model[model_idx]
        model_expr = x_model[model_idx]
        model_domains = domain_names[source_domain_np[model_idx]]
        model_trajectory_ids = trajectory_ids[model_idx]
        model_methods = np.repeat("dynast", len(model_idx))
        if spatial_densify == "ntf" and len(model_idx):
            # ``run_dense_inference`` is intentionally wrapped in no_grad for
            # the ODE/decoder path.  NTF fitting is the one opt-in operation
            # that needs gradients, so re-enable them only for this block.
            ntf_config = NTFDensifyConfig(
                n_generate=int(ntf_n_generate),
                density_factor=float(ntf_density_factor),
                epochs=int(ntf_epochs),
                batch_size=int(ntf_batch_size),
                learning_rate=float(ntf_learning_rate),
                hidden=int(ntf_hidden),
                depth=int(ntf_depth),
                n_levels=int(ntf_n_levels),
                features_per_level=int(ntf_features_per_level),
                log2_hashmap_size=int(ntf_log2_hashmap_size),
                base_resolution=int(ntf_base_resolution),
                level_scale=float(ntf_level_scale),
                dist_tol=float(ntf_dist_tol),
                seed=int(seed + k),
                device=device,
            )
            with torch.enable_grad():
                ntf_coords, ntf_expr, ntf_domains = densify_point_cloud(
                    model_coords, model_expr, model_domains, config=ntf_config)
            if len(ntf_coords):
                model_coords = np.vstack([model_coords, ntf_coords]).astype(np.float32)
                model_expr = np.vstack([model_expr, ntf_expr]).astype(np.float32)
                model_domains = np.concatenate([model_domains, ntf_domains.astype(str)])
                model_trajectory_ids = np.concatenate([
                    model_trajectory_ids,
                    np.asarray([f"ntf_{raw_time:.4f}_{i}"
                                for i in range(len(ntf_coords))], dtype=object),
                ])
                model_methods = np.concatenate([
                    model_methods,
                    np.repeat("ntf", len(ntf_coords)),
                ])

        matrices = [sp.csr_matrix(model_expr), sp.csr_matrix(x_base[idx])]
        coordinate_parts = [model_coords, X_base[idx]]
        source_parts = [
            np.repeat("model", len(model_coords)),
            np.repeat("baseline", len(idx)),
        ]
        domain_parts = [
            model_domains,
            domain_names[source_domain_np[idx]],
        ]
        trajectory_parts = [model_trajectory_ids, trajectory_ids[idx]]
        method_parts = [model_methods, np.repeat("linear", len(idx))]
        obs_indices = [
            np.asarray([f"model_{value}" for value in model_trajectory_ids], dtype=object),
            np.asarray([f"baseline_{value}" for value in trajectory_ids[idx]], dtype=object),
        ]
        truth_index = None
        if include_truth:
            matches = np.flatnonzero(np.isclose(time_points, t_norm, atol=1e-7))
            if len(matches):
                truth_index = int(matches[0])
                truth_graph = graphs[truth_index]
                truth_expr = truth_graph.expr.detach().cpu().numpy()
                truth_coords_norm = truth_graph.coords.detach().cpu().numpy()
                truth_domains = truth_graph.domain.detach().cpu().numpy()
                truth_ids = np.asarray(
                    adatas[truth_index].obs_names, dtype=object).astype(str)
                if max_write_cells and len(truth_expr) > int(max_write_cells):
                    truth_select = np.linspace(
                        0, len(truth_expr) - 1,
                        int(max_write_cells)).astype(int)
                else:
                    truth_select = np.arange(len(truth_expr))
                truth_coords = truth_coords_norm[truth_select] * ranges + mins
                matrices.append(sp.csr_matrix(truth_expr[truth_select]))
                coordinate_parts.append(truth_coords)
                source_parts.append(np.repeat("truth", len(truth_select)))
                domain_parts.append(domain_names[truth_domains[truth_select]])
                trajectory_parts.append(truth_ids[truth_select])
                method_parts.append(np.repeat("observed", len(truth_select)))
                obs_indices.append(np.asarray([
                    f"truth_{value}" for value in truth_ids[truth_select]
                ], dtype=object))

        sources = np.concatenate(source_parts)
        categories = ["model", "baseline"] + (["truth"] if truth_index is not None else [])
        X_stack = sp.vstack(matrices).tocsr()
        coords = np.vstack(coordinate_parts).astype(np.float32)
        obs = pd.DataFrame({
            SOURCE_OBS_KEY: pd.Categorical(sources, categories=categories),
            "domain": pd.Categorical(np.concatenate(domain_parts)),
            "trajectory_id": np.concatenate(trajectory_parts),
            "spatial_method": pd.Categorical(
                np.concatenate(method_parts),
                categories=["dynast", "ntf", "linear", "observed"],
            ),
            "time_raw": float(raw_time),
            "time_norm": float(t_norm),
        }, index=np.concatenate(obs_indices))
        if time_unit == "embryonic_day":
            obs["embryonic_age"] = float(raw_time)
        elif "hour" in time_unit:
            obs["time_hour"] = float(raw_time)
        if not obs.index.is_unique:
            obs.index = [f"{name}_{index}" for index, name in enumerate(obs.index)]
        a = ad.AnnData(X=X_stack, obs=obs)
        a.var_names = genes
        a.obsm["spatial"] = coords
        fn = out_dir / f"dense_t{raw_time:05.1f}.h5ad"
        write_adata(a, fn)
        source_counts = {
            source: int(np.sum(sources == source)) for source in categories
        }
        time_record = {
            "time_raw": float(raw_time),
            "time_norm": float(t_norm),
            "path": str(fn),
            "n_cells_by_source": source_counts,
            "origin_index": origin_index,
            "origin_stage": period_names[origin_index],
            "origin_age": float(raw_times[origin_index]),
            "origin_time_norm": float(time_points[origin_index]),
            "origin_mode": origin_mode,
            "origin_tie_break": origin_tie_break,
            "origin_source_n_cells": int(len(source_domain_np)),
            "origin_source_override": period_names[origin_index] in source_cell_overrides,
            "spatial_densify": spatial_densify,
            "ntf_density_factor": (float(ntf_density_factor)
                                   if spatial_densify == "ntf" else None),
            "ntf_n_generate": (int(ntf_n_generate)
                                if spatial_densify == "ntf" else None),
            "n_ntf_points": int(np.sum(model_methods == "ntf")),
            "is_observed": bool(truth_index is not None),
            "presence_reference_stage": period_names[nearest_observed],
            "presence_removed_fraction": presence_removed_fraction,
            "shell_reference": shell_reference,
            "shell_clip": clip_summary,
        }
        if time_unit == "embryonic_day":
            time_record["age"] = float(raw_time)
        elif "hour" in time_unit:
            time_record["hour"] = float(raw_time)
        summary.append(time_record)
        print(f"saved dense h5ad -> {fn}")
    with open(out_dir / "manifest.json", "w") as f:
        json.dump({"checkpoint": str(checkpoint), "dataset": dataset,
                   "time_direction": meta.get("time_direction"),
                   "origin_mode": origin_mode,
                   "origin_tie_break": origin_tie_break,
                   "origin_source_cells": source_cell_overrides,
                   "spatial_densify": spatial_densify,
                   "ntf": ({
                       "density_factor": float(ntf_density_factor),
                       "n_generate": int(ntf_n_generate),
                       "epochs": int(ntf_epochs),
                       "batch_size": int(ntf_batch_size),
                       "learning_rate": float(ntf_learning_rate),
                       "dist_tol": float(ntf_dist_tol),
                       "hidden": int(ntf_hidden),
                       "depth": int(ntf_depth),
                       "n_levels": int(ntf_n_levels),
                       "features_per_level": int(ntf_features_per_level),
                       "log2_hashmap_size": int(ntf_log2_hashmap_size),
                       "base_resolution": int(ntf_base_resolution),
                       "level_scale": float(ntf_level_scale),
                   } if spatial_densify == "ntf" else None),
                   "time_unit": time_unit,
                   "observed_ages": raw_times.tolist(), "times": summary,
                   "genes": genes.tolist(),
                   "domain_names": domain_names.tolist()}, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["drosophila", "mouse"], default=None,
                    help="optional checkpoint dataset assertion")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--t_eval", required=True,
                    help="comma-separated raw times in dataset units")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_write_cells", type=int, default=0)
    ap.add_argument("--clip_shell", action="store_true")
    ap.add_argument("--shell_ref_dir", default=None)
    ap.add_argument("--shell_method", default="hull",
                    choices=["hull", "distance", "distfield"])
    ap.add_argument("--include_truth", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--origin_mode", choices=["first", "nearest"],
                    default="first")
    ap.add_argument("--origin_tie_break", choices=["later", "earlier"],
                    default="later",
                    help="biological-age tie rule for equidistant observations")
    ap.add_argument(
        "--origin_source_cells", action="append", default=[], metavar="STAGE=N",
        help=("use N raw aligned points for one origin stage; repeat or use "
              "commas for multiple stages"),
    )
    ap.add_argument("--spatial_densify", choices=["none", "ntf"], default="none",
                    help="optional NTF-style 3-D implicit-field densification")
    ap.add_argument("--ntf_density_factor", type=float, default=2.0,
                    help="total model point count / original count when NTF is enabled")
    ap.add_argument("--ntf_n_generate", type=int, default=0,
                    help="explicit number of new NTF points per time (0 uses density factor)")
    ap.add_argument("--ntf_epochs", type=int, default=80)
    ap.add_argument("--ntf_batch_size", type=int, default=2048)
    ap.add_argument("--ntf_learning_rate", type=float, default=1e-3)
    ap.add_argument("--ntf_dist_tol", type=float, default=2.0,
                    help="KD-tree shell radius in nearest-neighbour spacings")
    ap.add_argument("--ntf_hidden", type=int, default=64)
    ap.add_argument("--ntf_depth", type=int, default=2)
    ap.add_argument("--ntf_n_levels", type=int, default=8)
    ap.add_argument("--ntf_features_per_level", type=int, default=2)
    ap.add_argument("--ntf_log2_hashmap_size", type=int, default=15)
    ap.add_argument("--ntf_base_resolution", type=int, default=2)
    ap.add_argument("--ntf_level_scale", type=float, default=1.5)
    args = ap.parse_args()
    run_dense_inference(
        args.checkpoint, _parse_t_eval(args.t_eval), args.out_dir,
        seed=args.seed, max_write_cells=args.max_write_cells,
        clip_shell=args.clip_shell, shell_ref_dir=args.shell_ref_dir,
        shell_method=args.shell_method, include_truth=args.include_truth,
        expected_dataset=args.dataset, origin_mode=args.origin_mode,
        origin_tie_break=args.origin_tie_break,
        origin_source_cells=args.origin_source_cells,
        spatial_densify=args.spatial_densify,
        ntf_density_factor=args.ntf_density_factor,
        ntf_n_generate=args.ntf_n_generate,
        ntf_epochs=args.ntf_epochs,
        ntf_batch_size=args.ntf_batch_size,
        ntf_learning_rate=args.ntf_learning_rate,
        ntf_dist_tol=args.ntf_dist_tol,
        ntf_hidden=args.ntf_hidden,
        ntf_depth=args.ntf_depth,
        ntf_n_levels=args.ntf_n_levels,
        ntf_features_per_level=args.ntf_features_per_level,
        ntf_log2_hashmap_size=args.ntf_log2_hashmap_size,
        ntf_base_resolution=args.ntf_base_resolution,
        ntf_level_scale=args.ntf_level_scale)


if __name__ == "__main__":
    main()
