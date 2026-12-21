"""Dense inference for simulated 4D data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from dynast.data import SimConfig, build_graph, simulate_4d_st
from dynast.data.h5ad_io import SOURCE_OBS_KEY, prediction_arrays_to_adata, write_adata
from dynast.models import ExpressionDecoder, FeedForwardEncoder, LatentODEFunc, VelocityFieldODE
from dynast.models.flow import make_pcw_position, predict_coords
from dynast.train import encode_all
from dynast.train.train_dynamics import aggregate_domains, predict_state
from dynast.utils import data_dir, get_device


def _build_models(config):
    G = int(config["G"])
    T = int(config["T"])
    C = int(config["C"])
    d_latent = int(config["d_latent"])
    n_domains = int(config["n_domains"])
    enc = FeedForwardEncoder(
        n_genes=G, d_latent=d_latent, hidden=256, depth=2, n_time=T,
        variational=True, use_time_emb=False, use_batch_emb=False,
        count_input=True)
    dec = ExpressionDecoder(
        d_latent=d_latent, n_genes=G,
        likelihood=config.get("decoder", "ZINB"), use_dropout_head=False)
    odefunc = LatentODEFunc(
        d_latent=d_latent, coord_dim=C, use_flow=False, n_domains=n_domains,
        dom_emb_dim=int(config.get("dom_emb_dim", 8)))
    flowfunc = None
    if config.get("path", "B") == "B":
        flowfunc = VelocityFieldODE(
            coord_dim=C, n_domains=n_domains,
            dom_emb_dim=int(config.get("dom_emb_dim", 8)))
    return enc, dec, odefunc, flowfunc


def _load_checkpoint(checkpoint, device):
    ckpt = torch.load(Path(checkpoint) / "model_checkpoint.pt", map_location=device)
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
    return enc, dec, odefunc, flowfunc, config


def _domain_centroids(coords, domain, n_domains):
    coords = np.asarray(coords, dtype=np.float32)
    domain = np.asarray(domain, dtype=int)
    out = np.full((n_domains, coords.shape[1]), np.nan, dtype=np.float32)
    for d in range(n_domains):
        m = domain == d
        if np.any(m):
            out[d] = coords[m].mean(0)
    return out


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


def _norm_time(hour, time_points):
    t0 = float(time_points[0])
    t1 = float(time_points[-1])
    return 0.0 if np.isclose(t1, t0) else (float(hour) - t0) / (t1 - t0)


def _dense_truth(sim_cfg, hour):
    cfg = SimConfig(**dict(sim_cfg, time_points=[float(hour)]))
    return simulate_4d_st(cfg)[0]


def _write_h5ad(arrays, out_path):
    adata = prediction_arrays_to_adata(arrays)
    write_adata(adata, out_path)


def run_dense_inference(checkpoint, t_eval_hours, out_dir, *, device=None):
    device = device or get_device()
    enc, dec, odefunc, flowfunc, config = _load_checkpoint(checkpoint, device)
    sim_cfg = config["sim_cfg"]
    train_adatas = simulate_4d_st(SimConfig(**sim_cfg))
    graphs = [build_graph(a, k=int(config.get("k", 12)), device=device)
              for a in train_adatas]
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    n_domains = int(config["n_domains"])
    time_points = np.asarray(sim_cfg["time_points"], dtype=float)
    t0 = 0
    g0 = graphs[t0]
    dom0 = g0.domain
    dom0_np = dom0.detach().cpu().numpy()
    X0 = g0.coords
    X0_np = X0.detach().cpu().numpy()
    sf0 = g0.size_factor if getattr(enc, "count_input", False) else None
    state_mode = config.get("state_mode", "domain")
    if state_mode == "post_aggregate":
        state_mode = "cell"
    z_state0 = (aggregate_domains(latent[t0], g0.domain, n_domains)
                if state_mode == "domain" else latent[t0])

    anchor_z = None
    anchor_x = None
    if config.get("anchor_state", False):
        z_knots = np.stack([
            aggregate_domains(latent[i], graphs[i].domain, n_domains)
            .detach().cpu().numpy()
            for i in range(len(graphs))
        ])
        anchor_z = make_pcw_position(time_points, z_knots, device=device)
    if state_mode == "cell" and anchor_z is not None:
        anchor_base = anchor_z
        anchor_z = lambda t: anchor_base(t)[dom0]
    if config.get("anchor_geom", False) and flowfunc is not None:
        c_knots = np.stack([
            _domain_centroids(
                g.coords.detach().cpu().numpy(),
                g.domain.detach().cpu().numpy(), n_domains)
            for g in graphs
        ])
        anchor_x = make_pcw_position(time_points, c_knots, device=device)

    t_eval_hours = np.asarray(t_eval_hours, dtype=float)
    prepend_start = not np.isclose(t_eval_hours[0], time_points[0])
    t_all = (np.concatenate([[time_points[0]], t_eval_hours])
             if prepend_start else t_eval_hours)
    traj_offset = 1 if prepend_start else 0
    z_traj = predict_state(
        odefunc, z_state0, t_all, device=device, anchor_fn=anchor_z,
        dom_ids=(dom0 if state_mode == "cell" else None))
    if flowfunc is None:
        raise ValueError("sim dense inference requires path B checkpoint")
    X_traj = predict_coords(flowfunc, X0, t_all, device=device, dom_ids=dom0,
                            anchor_fn=anchor_x)

    prof_stack = np.stack([
        np.stack([
            np.asarray(a.X[a.obs["domain"].to_numpy() == dom].mean(axis=0)).reshape(-1)
            if np.any(a.obs["domain"].to_numpy() == dom) else np.full(a.n_vars, np.nan)
            for dom in range(n_domains)
        ])
        for a in train_adatas
    ])
    cent_stack = np.stack([
        _domain_centroids(
            g.coords.detach().cpu().numpy(),
            g.domain.detach().cpu().numpy(), n_domains)
        for g in graphs
    ])
    cent0 = _domain_centroids(X0_np, dom0_np, n_domains)
    genes = np.asarray(train_adatas[0].var_names, dtype=object).astype(str)
    domain_names = np.array([f"domain_{i}" for i in range(n_domains)], dtype=object)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for k, hour in enumerate(t_eval_hours):
        truth = _dense_truth(sim_cfg, hour)
        z_state = z_traj[k + traj_offset]
        X_model = X_traj[k + traj_offset].detach().cpu().numpy()
        t_norm = _norm_time(hour, time_points)
        pred_z = z_state if state_mode == "cell" else z_state[dom0]
        out = dec(pred_z, size_factor=sf0, b_idx=t0)
        x_model = dec.expected(out).detach().cpu().numpy().astype(np.float32)
        prof = _interp_stack(prof_stack, time_points, hour)
        x_base = prof[dom0_np].astype(np.float32)
        cent = _interp_stack(cent_stack, time_points, hour)
        X_base = X0_np - cent0[dom0_np] + cent[dom0_np]

        truth_obs = truth.obs["domain"].to_numpy().astype(int)
        arrays = {
            "gene_names": genes,
            "domain_names": domain_names,
            "X_true": np.asarray(truth.obsm["spatial"], dtype=np.float32),
            "x_true": np.asarray(truth.X, dtype=np.float32),
            "domain_true": truth_obs,
            "X_pred": np.asarray(X_model, dtype=np.float32),
            "x_hat": np.asarray(x_model, dtype=np.float32),
            "domain_model": dom0_np.astype(int),
            "X_lin": np.asarray(X_base, dtype=np.float32),
            "x_lin": np.asarray(x_base, dtype=np.float32),
            "domain_baseline": dom0_np.astype(int),
            "target_hour": float(hour),
        }
        h5ad_path = out_dir / f"dense_t{hour:05.1f}h.h5ad"
        _write_h5ad(arrays, h5ad_path)
        summary.append({"hour": float(hour), "time_norm": float(t_norm),
                        "path": str(h5ad_path), "n_cells_per_source": int(truth.n_obs)})
        print(f"saved dense h5ad -> {h5ad_path}")

    with open(out_dir / "manifest.json", "w") as f:
        json.dump({"checkpoint": str(checkpoint), "times": summary,
                   "genes": genes.tolist(),
                   "domain_names": domain_names.tolist(),
                   "sim_cfg": sim_cfg}, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--t_eval", default=None)
    ap.add_argument("--n_eval", type=int, default=30)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.t_eval is None:
        ckpt = torch.load(Path(args.checkpoint) / "model_checkpoint.pt", map_location="cpu")
        sim_cfg = ckpt["config"]["sim_cfg"]
        time_points = np.asarray(sim_cfg["time_points"], dtype=float)
        t_eval = np.linspace(time_points[0], time_points[-1], args.n_eval)
    else:
        t_eval = [float(x.strip()) for x in str(args.t_eval).split(",") if x.strip()]
    run_dense_inference(args.checkpoint, t_eval, args.out_dir, device=args.device)


if __name__ == "__main__":
    main()
