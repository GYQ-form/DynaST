"""Latent trajectory visualizations for simulated 4D data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dynast.data import SimConfig, simulate_4d_st
from dynast.data.graph import build_graph
from dynast.models import FeedForwardEncoder, LatentODEFunc
from dynast.train import encode_all
from dynast.train.train_dynamics import (aggregate_domains,
                                          _aggregate_domains_nan,
                                          predict_state)
from dynast.utils import get_device


def _latent_trajectory(cfg: SimConfig, A: np.ndarray, z0: np.ndarray, t: float,
                       dyn_type: str | None = None) -> np.ndarray:
    from dynast.data.simulate import _latent_trajectory as _lt
    return _lt(cfg, A, z0, t, dyn_type=dyn_type)


def _project(points, method="umap", seed=0, perplexity=20):
    pts = np.asarray(points, dtype=np.float32)
    if method == "umap":
        try:
            import umap
            return umap.UMAP(n_components=2, random_state=seed).fit_transform(pts)
        except Exception:
            pass
    if method == "tsne":
        from sklearn.manifold import TSNE
        n = pts.shape[0]
        per = max(5, min(int(perplexity), max(5, n // 3)))
        return TSNE(n_components=2, perplexity=per, init="pca",
                    learning_rate="auto", random_state=seed).fit_transform(pts)
    from sklearn.decomposition import PCA
    return PCA(n_components=2, random_state=seed).fit_transform(pts)


def _plot_projection(ax, proj, labels, times, trajectories, title):
    times = np.asarray(times, dtype=float)
    sc = ax.scatter(proj[:, 0], proj[:, 1], c=times, s=7, cmap="viridis",
                    alpha=0.25, linewidths=0)
    for name, line, color in trajectories:
        ax.plot(line[:, 0], line[:, 1], lw=2.0, color=color, label=name)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=7)
    return sc


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def run_sim_latent_trajectory(checkpoint, out_dir, *, n_dense=30, seed=0):
    device = get_device()
    ckpt = torch.load(Path(checkpoint) / "model_checkpoint.pt", map_location=device)
    config = ckpt["config"]
    sim_cfg = SimConfig(**config["sim_cfg"])
    adatas = simulate_4d_st(sim_cfg)
    graphs = [build_graph(a, k=int(config.get("k", 12)), device=device).to(device)
              for a in adatas]
    enc = FeedForwardEncoder(
        n_genes=int(config["G"]), d_latent=int(config["d_latent"]), hidden=256,
        depth=2, n_time=int(config["T"]), variational=True,
        use_time_emb=False, use_batch_emb=False, count_input=True).to(device)
    enc.load_state_dict(ckpt["encoder"])
    enc.eval()
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    n_domains = int(config["n_domains"])
    time_points = np.asarray(sim_cfg.time_points, dtype=float)
    target_idx = int(config.get("target_idx", len(time_points) // 2))
    visible_idx = [i for i in range(len(time_points)) if i != target_idx]
    visible_times = time_points[visible_idx]
    z_cell = np.concatenate([latent[i].detach().cpu().numpy() for i in range(len(graphs))], axis=0)
    t_cell = np.concatenate([np.full(latent[i].shape[0], time_points[i]) for i in range(len(graphs))])
    z_true_cell = np.concatenate([np.asarray(a.obsm["z_true"], dtype=np.float32) for a in adatas], axis=0)
    t_true_cell = np.concatenate([np.full(a.n_obs, time_points[i]) for i, a in enumerate(adatas)])
    dom_true_cell = np.concatenate([np.asarray(a.obs["domain"], dtype=int) for a in adatas])
    A = np.asarray(adatas[0].uns["A"], dtype=np.float32)
    A_list = adatas[0].uns.get("A_list")
    z0_domains = np.asarray(adatas[0].uns["z0_domains"], dtype=np.float32)
    z_star_dense = np.stack([
        np.stack([
            _latent_trajectory(sim_cfg,
                               np.asarray(A_list[g], dtype=np.float32)
                               if A_list is not None else A,
                               z0_domains[g], t,
                               dyn_type=(sim_cfg.domain_dynamics[g]
                                         if sim_cfg.domain_dynamics else None))
            for g in range(n_domains)
        ])
        for t in np.linspace(time_points[0], time_points[-1], n_dense)
    ])

    state_mode = config.get("state_mode", "domain")
    if state_mode == "post_aggregate":
        state_mode = "cell"
    dom0 = graphs[visible_idx[0]].domain
    z_state0 = (aggregate_domains(latent[visible_idx[0]], dom0, n_domains)
                if state_mode == "domain" else latent[visible_idx[0]])
    odefunc = LatentODEFunc(
        d_latent=int(config["d_latent"]), coord_dim=int(config["C"]),
        use_flow=False, n_domains=n_domains, dom_emb_dim=int(config.get("dom_emb_dim", 8)))
    odefunc.load_state_dict(ckpt["odefunc"])
    odefunc.to(device).eval()
    if config.get("anchor_state", False):
        raise ValueError("sim latent trajectory expects anchor_state=False")
    z_pred_dense = predict_state(
        odefunc, z_state0,
        np.linspace(time_points[0], time_points[-1], n_dense), device=device,
        dom_ids=(dom0 if state_mode == "cell" else None))
    if state_mode == "cell":
        z_pred_dense = torch.stack([
            aggregate_domains(z, dom0, n_domains) for z in z_pred_dense])
    z_pred_dense = z_pred_dense.detach().cpu().numpy()
    z_vis = np.stack([
        _aggregate_domains_nan(latent[i], graphs[i].domain, n_domains)
        for i in visible_idx
    ]).astype(np.float32)
    dense_t = np.linspace(time_points[0], time_points[-1], n_dense)
    z_lin_dense = []
    for t in dense_t:
        rows = []
        for g in range(n_domains):
            vals = []
            for d in range(z_vis.shape[-1]):
                y = z_vis[:, g, d]
                mask = np.isfinite(y)
                if mask.sum() > 1:
                    vals.append(float(np.interp(t, visible_times[mask], y[mask])))
                elif mask.sum() == 1:
                    vals.append(float(y[mask][0]))
                else:
                    vals.append(0.0)
            rows.append(vals)
        z_lin_dense.append(rows)
    z_lin_dense = np.asarray(z_lin_dense, dtype=np.float32)

    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # GT space
    proj_gt = _project(np.vstack([z_true_cell, z_star_dense.reshape(-1, z_star_dense.shape[-1])]),
                       method="umap", seed=seed)
    cell_gt = proj_gt[:z_true_cell.shape[0]]
    traj_gt = proj_gt[z_true_cell.shape[0]:].reshape(n_dense, n_domains, 2)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _plot_projection(
        ax, cell_gt, None, t_true_cell,
        [(f"domain {g}", traj_gt[:, g, :], col)
         for g, col in zip(range(n_domains),
                           ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])]
        , "GT latent space (UMAP)")
    _save(fig, fig_dir / "latent_gt_umap")

    proj_gt_tsne = _project(np.vstack([z_true_cell, z_star_dense.reshape(-1, z_star_dense.shape[-1])]),
                            method="tsne", seed=seed)
    cell_gt = proj_gt_tsne[:z_true_cell.shape[0]]
    traj_gt = proj_gt_tsne[z_true_cell.shape[0]:].reshape(n_dense, n_domains, 2)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _plot_projection(
        ax, cell_gt, None, t_true_cell,
        [(f"domain {g}", traj_gt[:, g, :], col)
         for g, col in zip(range(n_domains),
                           ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])]
        , "GT latent space (t-SNE)")
    _save(fig, fig_dir / "latent_gt_tsne")

    # model space
    proj_model = _project(np.vstack([z_cell, z_pred_dense.reshape(-1, z_pred_dense.shape[-1]),
                                     z_lin_dense.reshape(-1, z_lin_dense.shape[-1])]),
                          method="umap", seed=seed)
    n_cell = z_cell.shape[0]
    n_pred = z_pred_dense.size // z_pred_dense.shape[-1]
    cell_model = proj_model[:n_cell]
    pred_model = proj_model[n_cell:n_cell + n_pred].reshape(n_dense, n_domains, 2)
    lin_model = proj_model[n_cell + n_pred:].reshape(n_dense, n_domains, 2)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _plot_projection(
        ax, cell_model, None, t_cell,
        [(f"pred {g}", pred_model[:, g, :], col)
         for g, col in zip(range(n_domains),
                           ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])]
        + [(f"baseline {g}", lin_model[:, g, :], "#7f7f7f")
           for g in range(n_domains)],
        "Model latent space (UMAP)")
    _save(fig, fig_dir / "latent_model_umap")

    proj_model_tsne = _project(np.vstack([z_cell, z_pred_dense.reshape(-1, z_pred_dense.shape[-1]),
                                          z_lin_dense.reshape(-1, z_lin_dense.shape[-1])]),
                               method="tsne", seed=seed)
    cell_model = proj_model_tsne[:n_cell]
    pred_model = proj_model_tsne[n_cell:n_cell + n_pred].reshape(n_dense, n_domains, 2)
    lin_model = proj_model_tsne[n_cell + n_pred:].reshape(n_dense, n_domains, 2)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _plot_projection(
        ax, cell_model, None, t_cell,
        [(f"pred {g}", pred_model[:, g, :], col)
         for g, col in zip(range(n_domains),
                           ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])]
        + [(f"baseline {g}", lin_model[:, g, :], "#7f7f7f")
           for g in range(n_domains)],
        "Model latent space (t-SNE)")
    _save(fig, fig_dir / "latent_model_tsne")

    # metrics
    rows = []
    for i, t in enumerate(dense_t):
        for g in range(n_domains):
            rows.append({
                "time": float(t),
                "domain": int(g),
                "gt_norm": float(np.linalg.norm(z_star_dense[i, g])),
                "model_norm": float(np.linalg.norm(z_pred_dense[i, g])),
                "baseline_norm": float(np.linalg.norm(z_lin_dense[i, g])),
                "model_vs_baseline": float(np.linalg.norm(z_pred_dense[i, g] - z_lin_dense[i, g])),
            })
    table = pd.DataFrame(rows)
    table.to_csv(table_dir / "latent_probe_metrics.csv", index=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "checkpoint": str(checkpoint),
            "figures": sorted(str(p) for p in fig_dir.glob("*.png")),
            "tables": sorted(str(p) for p in table_dir.glob("*.csv")),
        }, f, indent=2)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_dense", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_sim_latent_trajectory(args.checkpoint, args.out_dir, n_dense=args.n_dense, seed=args.seed)


if __name__ == "__main__":
    main()
