"""Compare Stage-1 encoder-decoder structures with LOTO reconstruction.

This intentionally stops after Stage 1: train the autoencoder on all visible
time points, then encode-decode the held-out time point itself and score the
reconstruction correlation against the original expression.

Recommended:
    CUDA_VISIBLE_DEVICES=0 python -m dynast.cli.run_stage1_loto \
      --dataset real --gene_strategy marker_hvg --target_idx 2
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch

from dynast.data import SimConfig, build_graph, load_drosophila, simulate_4d_st
from dynast.eval.loto import evaluate_stage1_reconstruction
from dynast.models import ExpressionDecoder, FeedForwardEncoder, SpatialEncoder
from dynast.train import pretrain_autoencoder
from dynast.utils import get_device, results_dir, set_seed


SIM_SETTINGS = {
    "easy": dict(flow_type="identity", dynamics_type="linear_ode",
                 T=6, G=1000, n_domains=4, d_true=16, n_cells_per_t=1200),
    "realistic": dict(
        rand_domain_flows=True, rand_domain_dynamics=True,
        dynamics_type="nonlinear", T=8, G=1000, n_domains=5, d_true=16,
        n_cells_per_t=4000, omega=0.25, growth=0.10, shear_rate=0.22,
        twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
}


def _build_encoder(kind, *, n_genes, d_latent, k, coord_dim, n_time,
                   hidden, depth, batch_correct=False):
    if kind == "spalp":
        return SpatialEncoder(n_genes=n_genes, d_latent=d_latent, k=k,
                              coord_dim=coord_dim, n_time=n_time,
                              hidden=hidden, variational=False,
                              count_input=False)
    if kind == "ae":
        return FeedForwardEncoder(n_genes=n_genes, d_latent=d_latent,
                                  hidden=hidden, depth=depth, n_time=n_time,
                                  variational=False, count_input=False)
    if kind == "scvi":
        return FeedForwardEncoder(n_genes=n_genes, d_latent=d_latent,
                                  hidden=hidden, depth=depth, n_time=n_time,
                                  n_batch=n_time, variational=True,
                                  use_batch_emb=batch_correct,
                                  count_input=True)
    raise ValueError(kind)


def _load_inputs(args):
    if args.dataset == "sim":
        cfg = SimConfig(seed=args.seed, **SIM_SETTINGS[args.setting])
        adatas = simulate_4d_st(cfg)
        meta = {"time_points": cfg.time_points, "n_domains": cfg.n_domains,
                "genes": list(adatas[0].var_names), "dataset": args.setting}
        feat_key_by_kind = {"spalp": None, "ae": None, "scvi": None}
    else:
        gene_subset = None
        if args.gene_list is not None:
            with open(args.gene_list) as f:
                gene_subset = [ln.strip() for ln in f if ln.strip()]
        adatas, meta = load_drosophila(
            n_hvg=args.n_hvg,
            max_cells_per_period=(args.max_cells or None),
            gene_subset=gene_subset,
            gene_strategy=args.gene_strategy,
            n_input_genes=args.n_input_genes,
            expr_prop_top=args.expr_prop_top,
            expr_prop_min=args.expr_prop_min,
            n_marker_genes=args.n_marker_genes,
            seed=args.seed)
        meta["dataset"] = "drosophila"
        feat_key_by_kind = {"spalp": "feat", "ae": "feat", "scvi": None}
    return adatas, meta, feat_key_by_kind


def _kl_normal(mu, logvar):
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()


def _minibatch_train(graphs, encoder, decoder, *, epochs, batch_size, lr,
                     weight_decay, lr_schedule, min_lr_ratio, w_kl,
                     kl_warmup_epochs, device, seed, verbose=True,
                     log_every=50):
    """Random minibatch training for no-graph Stage1 models."""
    encoder.to(device)
    decoder.to(device)
    xs = []
    sf = []
    tids = []
    for g in graphs:
        g = g.to(device)
        xs.append(g.feat)
        if g.size_factor is None:
            sf.append(torch.ones((g.feat.shape[0], 1), device=device))
        else:
            sf.append(g.size_factor)
        tids.append(torch.full((g.feat.shape[0],), int(g.t_idx),
                               dtype=torch.long, device=device))
    x_all = torch.cat(xs, dim=0)
    sf_all = torch.cat(sf, dim=0)
    t_all = torch.cat(tids, dim=0)
    n = x_all.shape[0]
    batch_size = min(batch_size, n)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                           lr=lr, weight_decay=weight_decay)
    sched = None
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=lr * min_lr_ratio)
    history = []
    for epoch in range(epochs):
        encoder.train(); decoder.train()
        perm = torch.randperm(n, generator=gen, device=device)
        kl_w = w_kl * min(1.0, (epoch + 1) / kl_warmup_epochs) \
            if kl_warmup_epochs and kl_warmup_epochs > 0 else w_kl
        total = 0.0
        n_seen = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_all[idx]
            tb = t_all[idx]
            sfb = sf_all[idx]
            opt.zero_grad()
            z, mu, logvar = encoder(xb, t_idx=tb, b_idx=tb)
            size_factor = sfb if getattr(encoder, "count_input", False) else None
            out = decoder(z, size_factor=size_factor, b_idx=tb)
            loss = decoder.loss(out, xb)
            if encoder.variational and mu is not None:
                loss = loss + kl_w * _kl_normal(mu, logvar)
            loss.backward()
            opt.step()
            bs = int(idx.numel())
            total += float(loss.item()) * bs
            n_seen += bs
        if sched is not None:
            sched.step()
        avg = total / max(n_seen, 1)
        history.append(avg)
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
            cur_lr = opt.param_groups[0]["lr"]
            print(f"[pretrain-mb] epoch {epoch:4d}  loss {avg:.4f}  "
                  f"lr {cur_lr:.2e}")
    return encoder, decoder, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real", choices=["real", "sim"])
    ap.add_argument("--setting", default="realistic", choices=list(SIM_SETTINGS))
    ap.add_argument("--target_idx", type=int, default=None,
                    help="held-out time index; default = middle time point")
    ap.add_argument("--all_targets", action="store_true",
                    help="run full LOTO over every time point")
    ap.add_argument("--encoders", default="ae,scvi",
                    help="comma-separated subset of {spalp,ae,scvi}")
    ap.add_argument("--decoder", default="MSE",
                    choices=["NB", "ZINB", "Gaussian", "MSE", "Huber"])
    ap.add_argument("--scvi_decoder", default="ZINB",
                    choices=["NB", "ZINB", "Gaussian", "MSE", "Huber"],
                    help="decoder for the scVI-style raw-count VAE")
    ap.add_argument("--scvi_batch_correction", action="store_false",
                    dest="scvi_batch_correction",
                    help="deprecated alias; default OFF. Enable explicitly "
                         "only for batch-correction ablations")
    ap.add_argument("--scvi_batch_emb_dim", type=int, default=16)
    ap.add_argument("--d_latent", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--pre_epochs", type=int, default=200)
    ap.add_argument("--pre_lr", type=float, default=1e-3)
    ap.add_argument("--pre_lr_schedule", default="cosine",
                    choices=["none", "cosine"])
    ap.add_argument("--pre_weight_decay", type=float, default=1e-4)
    ap.add_argument("--minibatch", action="store_true",
                    help="use random minibatch training for graph-free encoders")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--w_smooth", type=float, default=0.1,
                    help="only used by spalp; graph-free encoders force 0")
    ap.add_argument("--w_dropout", type=float, default=0.0)
    ap.add_argument("--w_kl", type=float, default=1e-3)
    ap.add_argument("--kl_warmup_epochs", type=int, default=100)
    ap.add_argument("--eval_space", default="counts",
                    choices=["auto", "feat", "log1p_counts", "counts"])
    ap.add_argument("--scale_pred_expr", action="store_true", default=False,
                    help="post-process model prediction with per-gene scaling; "
                         "default OFF")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_cells", type=int, default=0)
    ap.add_argument("--n_hvg", type=int, default=2000)
    ap.add_argument("--gene_strategy", default="marker_hvg",
                    choices=["hvg", "marker_hvg"])
    ap.add_argument("--n_input_genes", type=int, default=1000)
    ap.add_argument("--expr_prop_top", type=int, default=5000)
    ap.add_argument("--expr_prop_min", type=float, default=0.10)
    ap.add_argument("--n_marker_genes", type=int, default=500)
    ap.add_argument("--gene_list", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"device = {device}")
    encoders = [s.strip() for s in args.encoders.split(",") if s.strip()]
    bad = sorted(set(encoders) - {"spalp", "ae", "scvi"})
    if bad:
        raise ValueError(f"unknown encoders: {bad}")

    t0 = time.perf_counter()
    adatas, meta, feat_key_by_kind = _load_inputs(args)
    T = len(adatas)
    target_idx = args.target_idx if args.target_idx is not None else T // 2
    if target_idx < 0 or target_idx >= T:
        raise ValueError(f"target_idx {target_idx} outside 0..{T - 1}")
    target_indices = list(range(T)) if args.all_targets else [target_idx]
    G = adatas[0].n_vars
    C = adatas[0].obsm["spatial"].shape[1]
    print(f"loaded dataset={meta['dataset']} T={T} G={G} C={C} "
          f"targets={target_indices}")

    if args.out is None:
        target_tag = "all" if args.all_targets else str(target_idx)
        args.out = str(results_dir()
                       / f"stage1_loto_{meta['dataset']}_target{target_tag}.json")

    perf = {"load_sec": round(time.perf_counter() - t0, 2)}
    results_by_target = {}
    for target_idx in target_indices:
        visible = [i for i in range(T) if i != target_idx]
        results = {}
        print(f"[target {target_idx}] visible={visible}")
        for kind in encoders:
            run_start = time.perf_counter()
            graphs_all = [
                build_graph(a, k=args.k, feat_key=feat_key_by_kind[kind], device=device)
                for a in adatas
            ]
            train_graphs = [copy.copy(graphs_all[i]) for i in visible]
            eval_graphs = [copy.copy(g) for g in graphs_all]
            enc = _build_encoder(
                kind, n_genes=G, d_latent=args.d_latent, k=args.k, coord_dim=C,
                n_time=T, hidden=args.hidden, depth=args.depth,
                batch_correct=args.scvi_batch_correction)
            dec_lik = args.scvi_decoder if kind == "scvi" else args.decoder
            batch_emb_dim = (args.scvi_batch_emb_dim
                             if kind == "scvi" and args.scvi_batch_correction
                             else 0)
            dec = ExpressionDecoder(d_latent=args.d_latent, n_genes=G,
                                    hidden=args.hidden, likelihood=dec_lik,
                                    depth=args.depth,
                                    use_dropout_head=(args.w_dropout > 0),
                                    n_batch=(T if batch_emb_dim else 0),
                                    batch_emb_dim=batch_emb_dim)
            smooth = args.w_smooth if kind == "spalp" else 0.0
            print(f"[target {target_idx}][{kind}] decoder={dec_lik} "
                  f"smooth={smooth}")
            if args.minibatch and kind in {"ae", "scvi"}:
                enc, dec, history = _minibatch_train(
                    train_graphs, enc, dec, epochs=args.pre_epochs,
                    batch_size=args.batch_size, lr=args.pre_lr,
                    weight_decay=args.pre_weight_decay,
                    lr_schedule=args.pre_lr_schedule, min_lr_ratio=0.02,
                    w_kl=args.w_kl,
                    kl_warmup_epochs=(args.kl_warmup_epochs if kind == "scvi" else 0),
                    device=device, seed=args.seed + target_idx * 17)
            else:
                enc, dec, history = pretrain_autoencoder(
                    train_graphs, enc, dec, epochs=args.pre_epochs, lr=args.pre_lr,
                    w_smooth=smooth, w_kl=args.w_kl,
                    w_dropout=args.w_dropout if kind != "scvi" else 0.0,
                    device=device, lr_schedule=args.pre_lr_schedule,
                    weight_decay=args.pre_weight_decay,
                    kl_warmup_epochs=(args.kl_warmup_epochs if kind == "scvi" else 0))
            metrics = evaluate_stage1_reconstruction(
                eval_graphs, enc, dec, target_idx=target_idx, device=device,
                eval_space=args.eval_space, scale_pred_expr=args.scale_pred_expr)
            n_params = int(sum(p.numel() for p in enc.parameters())
                           + sum(p.numel() for p in dec.parameters()))
            metrics.update({
                "encoder": kind,
                "decoder": dec_lik,
                "train_final_loss": float(history[-1]) if history else None,
                "n_params": n_params,
                "sec": round(time.perf_counter() - run_start, 2),
            })
            results[kind] = metrics
            print(f"[target {target_idx}][{kind}] "
                  f"pearson_cell_mean={metrics['pearson_cell_mean']:.4f} "
                  f"gene_mean={metrics['pearson_gene_mean']:.4f} "
                  f"overall={metrics['pearson_overall']:.4f}")
        results_by_target[str(target_idx)] = results

    summary = {}
    for kind in encoders:
        vals = [results_by_target[str(t)][kind]["pearson_cell_mean"]
                for t in target_indices]
        gvals = [results_by_target[str(t)][kind]["pearson_gene_mean"]
                 for t in target_indices]
        ovals = [results_by_target[str(t)][kind]["pearson_overall"]
                 for t in target_indices]
        summary[kind] = {
            "pearson_cell_mean_avg": float(sum(vals) / len(vals)),
            "pearson_gene_mean_avg": float(sum(gvals) / len(gvals)),
            "pearson_overall_avg": float(sum(ovals) / len(ovals)),
        }

    out = {
        "task": "stage1_loto_reconstruction",
        "dataset": meta["dataset"],
        "target_indices": [int(t) for t in target_indices],
        "genes": meta.get("genes", []),
        "G": int(G),
        "gene_strategy": args.gene_strategy,
        "n_input_genes": args.n_input_genes,
        "expr_prop_top": args.expr_prop_top,
        "expr_prop_min": args.expr_prop_min,
        "n_marker_genes": args.n_marker_genes,
        "minibatch": bool(args.minibatch),
        "batch_size": int(args.batch_size),
        "scvi_batch_correction": bool(args.scvi_batch_correction),
        "scvi_batch_emb_dim": int(args.scvi_batch_emb_dim),
        "eval_space": args.eval_space,
        "results_by_target": results_by_target,
        "summary": summary,
        "perf": perf,
    }
    best = max(summary, key=lambda k: summary[k]["pearson_gene_mean_avg"])
    out["best_by_pearson_gene_mean_avg"] = best
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "genes"}, indent=2))
    print(f"\nsaved results -> {args.out}")


if __name__ == "__main__":
    main()
