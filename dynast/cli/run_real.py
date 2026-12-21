"""Stage-2 LOTO run on real 4D datasets (design §6 step 4).

Mirrors ``run_sim.py`` but swaps the simulator for ``load_drosophila`` (which
produces the same AnnData contract from the registered real data) and reads
``n_domains`` / ``time_points`` from the loader meta instead of a SimConfig.

Prereq: run the cross-period registration once first:
    python -m dynast.data.align_drosophila

Usage (pin to a free last GPU):
    CUDA_VISIBLE_DEVICES=0 python -m dynast.cli.run_real --mode interp --path B

The gene panel and Stage-1 encoder/decoder are fitted on every time point; only
Stage 2 excludes the requested target. This transductive protocol preserves the
historical Drosophila comparison and is not strict end-to-end LOTO. The encoder
eats the normalized ``feat``; the decoder targets raw counts with a per-cell
library-size offset (design §3). ``latent_probe`` is diagnostic only on real
data; the primary path-B metric is SVG Jaccard vs the linear baseline (§4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from dynast.data import (build_graph, load_drosophila, load_mouse_embryo,
                         load_spac_tumor)
from dynast.eval import evaluate_loto
from dynast.models import (
    ExpressionDecoder,
    FeedForwardEncoder,
    LatentODEFunc,
    SpatialEncoder,
    VelocityFieldODE,
)
from dynast.train import (
    encode_all,
    pretrain_autoencoder,
    train_dynamics,
)
from dynast.train.pretrain import pretrain_autoencoder_minibatch
from dynast.utils import get_device, results_dir, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="drosophila",
                    choices=["drosophila", "mouse", "spac_tumor"])
    ap.add_argument("--domain_scheme", default="shell",
                    choices=["global", "shell", "niche", "niche_shell"],
                    help="SPAC tumour domain definition")
    ap.add_argument("--replicate", default="both",
                    choices=["both", "rep1", "rep2"],
                    help="SPAC tumour biological replicate subset")
    ap.add_argument("--n_shells", type=int, default=10,
                    help="number of equal-count radial shells for SPAC tumour")
    ap.add_argument("--mode", default="interp", choices=["interp", "extrap"])
    ap.add_argument("--target_idx", type=int, default=None,
                    help="held-out time index for LOTO; overrides --mode's "
                         "default (interp=T//2, extrap=T-1)")
    ap.add_argument("--path", default="B", choices=["A", "B"])
    ap.add_argument("--decoder", default="ZINB",
                    choices=["NB", "ZINB", "Gaussian", "MSE", "Huber",
                             "diffusion"])
    ap.add_argument("--d_latent", type=int, default=32)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--n_hvg", type=int, default=2000)
    ap.add_argument("--gene_list", default=None,
                    help="path to a text file of gene symbols (one per line); "
                         "restricts the model's gene panel to exactly these "
                         "(order preserved, missing dropped), BYPASSING HVG. "
                         "Used to feed a curated subset, e.g. the top-k genes "
                         "by a prior run's per-gene ssim_gain.")
    ap.add_argument("--force_genes", default=None,
                    help="comma-separated gene symbols forced into marker_hvg "
                         "panel when present in the cross-period intersection")
    ap.add_argument("--force_genes_file", default=None,
                    help="text file of gene symbols forced into marker_hvg "
                         "panel, one symbol per line or comma-separated")
    ap.add_argument("--gene_strategy", default="marker_hvg",
                    choices=["hvg", "marker_hvg"],
                    help="gene panel strategy. marker_hvg ranks by nonzero "
                         "expression fraction, keeps a top candidate pool, "
                         "then combines domain markers and HVGs.")
    ap.add_argument("--n_input_genes", type=int, default=1000,
                    help="final gene count for --gene_strategy marker_hvg")
    ap.add_argument("--expr_prop_top", type=int, default=5000,
                    help="candidate-pool size for marker_hvg")
    ap.add_argument("--expr_prop_min", type=float, default=0.10,
                    help="candidate pool threshold for marker_hvg; genes with "
                         "nonzero-expression fraction > this value are kept")
    ap.add_argument("--n_marker_genes", type=int, default=500,
                    help="marker seed count for marker_hvg; remaining slots "
                         "are filled by HVGs")
    ap.add_argument("--normalize_coords", action="store_true", default=False,
                    help="normalize each period's spatial coordinates to [0,1]^C "
                         "for training/eval, then denormalize coords for path-B "
                         "metrics and saved arrays")
    ap.add_argument("--filter_common_domains", action="store_true", default=False,
                    help="only keep domains present in every period")
    ap.add_argument("--align_domain_cells", action="store_true", default=False,
                    help="downsample each period/domain to the first period's "
                         "cell count for that domain")
    ap.add_argument("--max_cells", type=int, default=0,
                    help="cells per period (scale control; design §5). "
                         "0 = use ALL cells (no input subsampling)")
    ap.add_argument("--guide_stratified", action="store_true", default=False,
                    help="SPAC only: preserve sparse guide groups when subsampling")
    ap.add_argument("--guide_floor", type=int, default=800,
                    help="SPAC only: target minimum cells per represented guide")
    ap.add_argument("--min_domain_cells", type=int, default=50)
    ap.add_argument("--cache_cells_per_period", type=int, default=0,
                    help="mouse sampled-cache cap; 0 uses --max_cells")
    ap.add_argument("--domain_vocab", default="all_stage",
                    choices=["all_stage", "aligned_full", "aligned_union"],
                    help="mouse domain vocabulary source")
    ap.add_argument(
        "--include_cavity", action="store_true", default=False,
        help="mouse only: retain Cavity in the selected domain vocabulary")
    ap.add_argument("--sampling", default="quota",
                    choices=["quota", "proportional"],
                    help="mouse sampling strategy")
    ap.add_argument("--sample_floor", type=int, default=120,
                    help="minimum sampled cells per present mouse domain when using proportional sampling")
    ap.add_argument("--panel_cells_per_stage", type=int, default=1000,
                    help="mouse representative cells/stage for panel selection")
    ap.add_argument("--time_direction", default="backward",
                    choices=["backward", "forward"],
                    help="mouse biological-time direction")
    ap.add_argument("--dom_emb_dim", type=int, default=8,
                    help="per-domain embedding dim conditioning BOTH the latent "
                         "ODE and the coordinate flow, so each domain gets its "
                         "own dynamics (shared backbone). 0 = shared field")
    ap.add_argument("--state_mode", choices=["domain", "cell", "post_aggregate"],
                    default="domain",
                    help="Stage-2 state granularity; domain is efficient default")
    ap.add_argument("--domain_ot", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="domain-specific OT; defaults on for cell mode")
    ap.add_argument("--pre_epochs", type=int, default=200)
    ap.add_argument("--pre_lr_schedule", default="cosine",
                    choices=["none", "cosine"])
    ap.add_argument("--pre_weight_decay", type=float, default=1e-4)
    ap.add_argument("--scvi_encoder", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="scVI-style encoder: eat RAW counts (no loader "
                         "pre-normalization) with in-model log1p, variational "
                         "(Gaussian posterior + reparam) latent, and KL warmup. "
                         "On by default; pass --no-scvi_encoder to fall back "
                         "to the original graph encoder on log1p-normalized feat.")
    ap.add_argument("--scvi_batch_correction", action="store_true",
                    default=False,
                    help="timepoint batch correction for scVI-style encoder")
    ap.add_argument("--kl_warmup_epochs", type=int, default=100,
                    help="scVI KL annealing window (only used with "
                         "--scvi_encoder); 0 = full KL from epoch 0")
    ap.add_argument("--w_kl", type=float, default=1e-3)
    ap.add_argument("--dyn_epochs", type=int, default=500)
    ap.add_argument(
        "--dynamics_origin_mode", choices=["first", "multi_origin_local"],
        default="first",
        help="Stage-2 trajectory origins: historical first slice or every visible "
             "slice trained against its adjacent observations")
    ap.add_argument("--anchor", action="store_true", default=False,
                    help="enable residual anchoring for both state and geometry; default OFF")
    ap.add_argument("--anchor_geom", action="store_true", default=False,
                    help="enable residual anchoring only for the coordinate flow")
    ap.add_argument("--anchor_state", action="store_true", default=False,
                    help="enable residual anchoring only for latent state dynamics")
    ap.add_argument("--no_anchor", action="store_true", default=False,
                    help=argparse.SUPPRESS)
    ap.add_argument("--bbox", action="store_true", default=False,
                    help="enable the interp bbox shape constraint; default OFF")
    ap.add_argument("--no_bbox", action="store_true", default=False,
                    help=argparse.SUPPRESS)
    ap.add_argument("--w_dropout", type=float, default=100.0,
                    help="dropout BCE loss weight (NTF paradigm). Will test "
                         "ablations at 10/100/1000. Trains a per-gene binary "
                         "classifier to predict zero expression.")
    ap.add_argument("--pre_minibatch", action="store_true", default=False,
                    help="use random minibatch Stage-1 training for no-graph "
                         "encoders (scVI / AE); auto-on for the default scVI path")
    ap.add_argument("--pre_batch_size", type=int, default=1024)
    ap.add_argument("--diffusion_epochs", type=int, default=300)
    ap.add_argument("--diffusion_batch_size", type=int, default=512)
    ap.add_argument("--diffusion_steps", type=int, default=100,
                    help="DDIM-style sampling steps at inference")
    ap.add_argument("--diffusion_train_steps", type=int, default=1000,
                    help="training diffusion time steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w_fused", type=float, default=1.0)
    ap.add_argument("--w_kin", type=float, default=1e-3)
    ap.add_argument("--w_state", type=float, default=100.0)
    ap.add_argument("--w_smooth", type=float, default=1e-2,
                    help="Stage-2 latent temporal second-difference weight")
    ap.add_argument("--w_geom", type=float, default=200.0)
    ap.add_argument("--freeze_stage1", action=argparse.BooleanOptionalAction,
                    default=True, help=argparse.SUPPRESS)
    ap.add_argument("--train_decoder_in_stage2", action="store_true",
                    help="train decoder in Stage2 (encoder is always frozen)")
    ap.add_argument("--use_latent_ot", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="compute OT in latent space (use mu) when Stage1 is "
                         "frozen; default ON")
    ap.add_argument("--eval_zero_acc", action="store_true", default=True,
                    help="include zero-expression accuracy in eval (default ON)")
    ap.add_argument("--scale_pred_expr", action="store_true", default=False,
                    help="post-process model prediction with per-gene scaling; "
                         "default OFF")
    ap.add_argument("--align_pred_zero_fraction", action="store_true", default=False,
                    help="post-process model prediction so each gene's zero rate "
                         "matches the interpolated visible-time zero fraction; "
                         "baseline stays untouched")
    ap.add_argument("--eval_zero_aligned_copy", action="store_true", default=False,
                    help="also evaluate the same trained model with "
                         "--align_pred_zero_fraction enabled and store it under "
                         "zero_fraction_aligned")
    ap.add_argument("--loss_n_cap", type=int, default=2000,
                    help="subsample cap for the O(N^2) OT/fused-Sinkhorn loss "
                         "terms per epoch (design §5); 0 = use all cells")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--fgw_alpha", type=float, default=0.5)
    ap.add_argument("--n_bins", type=int, default=16)
    ap.add_argument("--svg_topk", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None,
                    help="short run tag appended to saved array directory and "
                         "recorded in the result JSON, e.g. panel2")
    ap.add_argument("--save_arrays", action="store_true")
    ap.add_argument("--no_loto", action="store_true", default=False,
                    help="train on all time points and skip LOTO evaluation")
    ap.add_argument("--save_checkpoint", action="store_true", default=False,
                    help="save full trajectory model checkpoint for dense inference")
    ap.add_argument("--checkpoint_dir", default=None,
                    help="checkpoint output directory; defaults to data real results/<tag>")
    args = ap.parse_args()
    if args.state_mode == "post_aggregate":
        args.state_mode = "cell"
    if args.domain_ot is None:
        args.domain_ot = args.state_mode == "cell"
    is_diffusion = args.decoder == "diffusion"
    if is_diffusion and args.scvi_encoder:
        print("[config] --decoder diffusion uses deterministic no-graph AE; "
              "overriding --scvi_encoder to False")
        args.scvi_encoder = False

    if args.out is None:
        args.out = str(results_dir()
                       / f"{args.dataset}_{args.mode}_{args.decoder}_path{args.path}.json")
    anchor_both = args.anchor and not args.no_anchor
    eff_anchor_geom = (args.anchor_geom or anchor_both) and not args.no_anchor
    eff_anchor_state = (args.anchor_state or anchor_both) and not args.no_anchor

    set_seed(args.seed)
    device = get_device()
    print(f"device = {device}")

    perf = {}
    _cuda = torch.cuda.is_available() and device.type == "cuda"
    if _cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    def _stage(name, fn):
        if _cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = fn()
        if _cuda:
            torch.cuda.synchronize(device)
        perf[f"{name}_sec"] = round(time.perf_counter() - t0, 2)
        return out

    # ---- load real data (same contract as the simulator) ----
    gene_subset = None
    if args.gene_list is not None:
        with open(args.gene_list) as f:
            gene_subset = [ln.strip() for ln in f if ln.strip()]
        print(f"gene_list = {args.gene_list} ({len(gene_subset)} symbols)")
    force_genes = _parse_force_genes(args.force_genes, args.force_genes_file)
    if force_genes:
        print(f"force_genes = {len(force_genes)} symbols")
    if args.dataset == "mouse":
        loader = load_mouse_embryo
    elif args.dataset == "spac_tumor":
        loader = load_spac_tumor
    else:
        loader = load_drosophila
    if args.dataset == "spac_tumor":
        if gene_subset is not None:
            raise ValueError("SPAC loader does not yet support --gene_list; use --force_genes_file")
        loader_kwargs = dict(
            domain_scheme=args.domain_scheme, replicate=args.replicate,
            n_shells=args.n_shells, n_input_genes=args.n_input_genes,
            max_cells_per_period=(args.max_cells or None),
            force_genes=force_genes, seed=args.seed,
            guide_stratified=args.guide_stratified,
            guide_floor=args.guide_floor, verbose=True)
    else:
        loader_kwargs = dict(
            n_hvg=args.n_hvg, max_cells_per_period=(args.max_cells or None),
            gene_subset=gene_subset, gene_strategy=args.gene_strategy,
            n_input_genes=args.n_input_genes, expr_prop_top=args.expr_prop_top,
            expr_prop_min=args.expr_prop_min,
            n_marker_genes=args.n_marker_genes, force_genes=force_genes,
            filter_common_domains=args.filter_common_domains,
            normalize_coords=args.normalize_coords,
            align_domain_cells=args.align_domain_cells,
            min_domain_cells=args.min_domain_cells,
            seed=args.seed)
    if args.dataset == "mouse":
        loader_kwargs.update(
            time_direction=args.time_direction,
            cache_cells_per_period=(args.cache_cells_per_period or None),
            panel_cells_per_stage=args.panel_cells_per_stage,
            domain_vocab=args.domain_vocab,
            include_cavity=args.include_cavity,
            sampling=args.sampling,
            sample_floor=args.sample_floor)
    adatas, meta = _stage("load", lambda: loader(**loader_kwargs))
    time_points = meta["time_points"]
    n_domains = meta["n_domains"]
    G = len(meta["genes"])
    T = len(adatas)
    C = adatas[0].obsm["spatial"].shape[1]
    print(f"loaded T={T} G={G} domains={n_domains} C={C} "
          f"times={time_points}")

    # scVI encoder eats RAW counts (feat_key=None -> g.feat == g.expr == counts);
    # deterministic AE/diffusion eats the loader's log1p-normalized 'feat'.
    feat_key = None if args.scvi_encoder else "feat"
    graphs = _stage("build_graph", lambda: [
        build_graph(a, k=args.k, feat_key=feat_key, device=device) for a in adatas])

    # ---- Stage 1: spatial autoencoder (encoder eats feat, decoder targets X) ----
    if args.scvi_encoder:
        enc = FeedForwardEncoder(n_genes=G, d_latent=args.d_latent,
                                 hidden=256, depth=2, n_time=T,
                                 variational=True, use_batch_emb=args.scvi_batch_correction,
                                 n_batch=T, count_input=True)
        print("encoder = scVI(no-graph count+VAE)")
    elif is_diffusion:
        enc = FeedForwardEncoder(n_genes=G, d_latent=args.d_latent,
                                 hidden=512, depth=2, n_time=T,
                                 variational=False, use_batch_emb=False,
                                 count_input=False)
        print("encoder = deterministic no-graph AE")
    else:
        enc = SpatialEncoder(n_genes=G, d_latent=args.d_latent, k=args.k,
                             coord_dim=C, n_time=T, variational=False,
                             use_time_emb=False, use_batch_emb=False,
                             count_input=False)
    stage1_decoder_name = "MSE" if is_diffusion else args.decoder
    dec = ExpressionDecoder(d_latent=args.d_latent, n_genes=G,
                            likelihood=stage1_decoder_name,
                            use_dropout_head=(False if args.scvi_encoder else True),
                            n_batch=(T if args.scvi_batch_correction else 0),
                            batch_emb_dim=(16 if args.scvi_batch_correction else 0))
    print(f"decoder = {stage1_decoder_name} "
          f"({'deterministic' if dec.deterministic else 'probabilistic'}); "
          f"encoder = {'scVI(no-graph)' if args.scvi_encoder else ('no-graph AE' if is_diffusion else 'graph AE')}")
    if args.scvi_encoder or args.pre_minibatch or is_diffusion:
        enc, dec, pretrain_history = _stage("pretrain", lambda: pretrain_autoencoder_minibatch(
            graphs, enc, dec, epochs=args.pre_epochs, batch_size=args.pre_batch_size,
            lr=1e-3, weight_decay=args.pre_weight_decay,
            lr_schedule=args.pre_lr_schedule, w_kl=args.w_kl,
            kl_warmup_epochs=args.kl_warmup_epochs, w_dropout=0.0,
            device=device, seed=args.seed))
    else:
        enc, dec, pretrain_history = _stage("pretrain", lambda: pretrain_autoencoder(
            graphs, enc, dec, epochs=args.pre_epochs, device=device,
            lr_schedule=args.pre_lr_schedule, weight_decay=args.pre_weight_decay,
            w_kl=args.w_kl, kl_warmup_epochs=args.kl_warmup_epochs,
            w_dropout=args.w_dropout))

    # ---- Stage 2: latent dynamics ----
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    if args.no_loto:
        target_idx = None
    elif args.target_idx is not None:
        if not (0 <= args.target_idx < T):
            raise ValueError(f"--target_idx {args.target_idx} out of range [0,{T})")
        target_idx = args.target_idx
    elif args.mode == "interp":
        target_idx = T // 2
    else:
        target_idx = T - 1
    visible_idx = list(range(T)) if args.no_loto else [
        i for i in range(T) if i != target_idx]
    if args.no_loto:
        print(f"mode=fulltraj no_loto=True visible={visible_idx}")
    else:
        print(f"mode={args.mode} target_idx={target_idx} "
              f"(t*={time_points[target_idx]}) visible={visible_idx}")

    odefunc = LatentODEFunc(d_latent=args.d_latent, coord_dim=C, use_flow=False,
                            n_domains=n_domains, dom_emb_dim=args.dom_emb_dim)
    flowfunc = (VelocityFieldODE(coord_dim=C, n_domains=n_domains,
                                 dom_emb_dim=args.dom_emb_dim)
                if args.path == "B" else None)

    def _train():
        return train_dynamics(
            graphs, latent, enc, dec, odefunc, flowfunc,
            visible_idx=visible_idx, n_domains=n_domains,
            time_points=time_points, device=device, epochs=args.dyn_epochs,
            w_fused=args.w_fused, w_kin=args.w_kin, lam=args.lam,
            w_state=args.w_state, w_geom=args.w_geom, w_dropout=args.w_dropout,
            w_tv=args.w_smooth,
            anchor_state=eff_anchor_state, anchor_geom=eff_anchor_geom,
            finetune_encoder=False,
            finetune_decoder=bool(args.train_decoder_in_stage2),
            use_latent_ot=args.use_latent_ot,
            loss_n_cap=(args.loss_n_cap or None), state_mode=args.state_mode,
            domain_ot=args.domain_ot, origin_mode=args.dynamics_origin_mode)
    odefunc, dec, flowfunc, dynamics_history = _stage("train_dynamics", _train)

    if is_diffusion:
        raise NotImplementedError("Diffusion decoder is not included in this release.")

    if args.save_checkpoint:
        ckpt_dir = _checkpoint_dir(args)
        _save_checkpoint(
            ckpt_dir, enc, dec, odefunc, flowfunc, meta, args, perf,
            G=G, T=T, C=C, n_domains=n_domains,
            visible_idx=visible_idx, target_idx=target_idx,
            anchor_geom=eff_anchor_geom, anchor_state=eff_anchor_state,
            stage1_decoder_name=stage1_decoder_name,
            is_diffusion=is_diffusion)
        with (Path(ckpt_dir) / "training_history.json").open("w") as handle:
            json.dump({
                "pretrain": [float(value) for value in pretrain_history],
                "dynamics": [float(value) for value in dynamics_history],
                "pretrain_finite": bool(np.isfinite(pretrain_history).all()),
                "dynamics_finite": bool(np.isfinite(dynamics_history).all()),
            }, handle, indent=2)
        print(f"saved checkpoint -> {ckpt_dir}")

    if args.no_loto:
        import os
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        n_params = lambda m: int(sum(p.numel() for p in m.parameters())) if m else 0
        perf["total_sec"] = round(sum(v for k, v in perf.items()
                                      if k.endswith("_sec")), 2)
        perf["n_params_total"] = (n_params(enc) + n_params(dec)
                                  + n_params(odefunc) + n_params(flowfunc))
        if _cuda:
            perf["gpu_peak_mem_mb"] = round(
                torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
        res = _base_result(
            args, meta, perf, target_idx=None, visible_idx=visible_idx,
            decoder=args.decoder, path=args.path,
            anchor_both=anchor_both, anchor_geom=eff_anchor_geom,
            anchor_state=eff_anchor_state, n_domains=n_domains, G=G,
            force_genes=force_genes)
        res["mode"] = "fulltraj"
        res["loto_kind"] = "none"
        # In cell mode this is the fixed Day4 pseudo-particle population; in
        # domain mode it records the number of domain states for health tables.
        res["n_particles"] = int(graphs[0].expr.shape[0]) if args.state_mode == "cell" else int(n_domains)
        res["training_health"] = {
            "pretrain_initial": float(pretrain_history[0]),
            "pretrain_final": float(pretrain_history[-1]),
            "pretrain_finite": bool(np.isfinite(pretrain_history).all()),
            "dynamics_initial": float(dynamics_history[0]),
            "dynamics_final": float(dynamics_history[-1]),
            "dynamics_finite": bool(np.isfinite(dynamics_history).all()),
        }
        if args.save_checkpoint:
            res["checkpoint_dir"] = str(_checkpoint_dir(args))
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("domain_names",)}, indent=2))
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nsaved results -> {args.out}")
        print(f"perf: total {perf['total_sec']}s, params {perf['n_params_total']:,}"
              + (f", GPU peak {perf['gpu_peak_mem_mb']} MB" if _cuda else ""))
        return

    # ---- Stage 4: LOTO evaluation ----
    res = _stage("eval", lambda: evaluate_loto(
        graphs, enc, dec, odefunc, flowfunc, target_idx=target_idx,
        n_domains=n_domains, time_points=time_points, device=device,
        z_star=None, n_bins=args.n_bins, fgw_alpha=args.fgw_alpha,
        svg_topk=args.svg_topk, k_knn=args.k,
        anchor_state=eff_anchor_state, anchor_geom=eff_anchor_geom,
        use_bbox=(args.bbox and not args.no_bbox), use_zero_acc=args.eval_zero_acc,
        spatial_scaling=meta.get("spatial_scaling"),
        scale_pred_expr=args.scale_pred_expr,
        align_pred_zero_fraction=args.align_pred_zero_fraction,
        return_arrays=args.save_arrays, state_mode=args.state_mode,
        domain_ot=args.domain_ot))
    res_aligned = None
    if args.eval_zero_aligned_copy and not args.align_pred_zero_fraction:
        res_aligned = _stage("eval_zero_aligned", lambda: evaluate_loto(
            graphs, enc, dec, odefunc, flowfunc, target_idx=target_idx,
            n_domains=n_domains, time_points=time_points, device=device,
            z_star=None, n_bins=args.n_bins, fgw_alpha=args.fgw_alpha,
            svg_topk=args.svg_topk, k_knn=args.k,
            anchor_state=eff_anchor_state, anchor_geom=eff_anchor_geom,
            use_bbox=(args.bbox and not args.no_bbox),
            use_zero_acc=args.eval_zero_acc,
            spatial_scaling=meta.get("spatial_scaling"),
            scale_pred_expr=args.scale_pred_expr,
            align_pred_zero_fraction=True,
            return_arrays=False, state_mode=args.state_mode,
            domain_ot=args.domain_ot))
        for private_key in ("_arrays", "_per_gene", "_lists"):
            res_aligned.pop(private_key, None)

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    n_params = lambda m: int(sum(p.numel() for p in m.parameters())) if m else 0
    perf["total_sec"] = round(sum(v for k, v in perf.items()
                                  if k.endswith("_sec")), 2)
    perf["n_params_total"] = (n_params(enc) + n_params(dec)
                              + n_params(odefunc) + n_params(flowfunc))
    if _cuda:
        perf["gpu_peak_mem_mb"] = round(
            torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
    res["perf"] = perf
    period_names = meta.get("period_names") or [str(a.obs["period"].iloc[0]) for a in adatas]
    res.update(_base_result(
        args, meta, perf, target_idx=target_idx, visible_idx=visible_idx,
        decoder=args.decoder, path=args.path, anchor_both=anchor_both,
        anchor_geom=eff_anchor_geom, anchor_state=eff_anchor_state,
        n_domains=n_domains, G=G, force_genes=force_genes))
    res["target_period"] = period_names[target_idx]
    t_vis = [time_points[i] for i in visible_idx]
    res["loto_kind"] = ("interp"
                         if min(t_vis) < time_points[target_idx] < max(t_vis)
                         else "extrap")
    if is_diffusion:
        res["diffusion_epochs"] = int(args.diffusion_epochs)
        res["diffusion_batch_size"] = int(args.diffusion_batch_size)
        res["diffusion_steps"] = int(args.diffusion_steps)
        res["diffusion_train_steps"] = int(args.diffusion_train_steps)
    if res_aligned is not None:
        res["zero_fraction_aligned"] = res_aligned

    arrays = res.pop("_arrays", None)
    if args.save_arrays and arrays is not None:
        from dynast.utils import data_dir
        import os
        # embed names so the npz is self-describing for downstream viz
        arrays["gene_names"] = np.asarray(meta["genes"], dtype=object)
        arrays["domain_names"] = np.asarray(meta["domain_names"], dtype=object)
        _stem = os.path.splitext(os.path.basename(args.out))[0]
        if args.normalize_coords and not _stem.endswith("_normalized"):
            _stem = f"{_stem}_normalized"
        if args.align_domain_cells and not _stem.endswith("_aligned"):
            _stem = f"{_stem}_aligned"
        if is_diffusion and not _stem.endswith("_diffusion"):
            _stem = f"{_stem}_diffusion"
        if args.tag:
            safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.tag)).strip("_")
            if safe_tag and not _stem.endswith(f"_{safe_tag}"):
                _stem = f"{_stem}_{safe_tag}"
        save_root = (data_dir() / "real" / _dataset_storage_name(args.dataset)
                     / "results" / _stem)
        save_root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_root / "loto_prediction.npz", **arrays)
        print(f"saved arrays -> {save_root}")
        # also emit a self-describing h5ad (3 sources stacked) for the 3D viewer
        try:
            from dynast.data.h5ad_io import (prediction_arrays_to_adata,
                                              write_adata)
            adata = prediction_arrays_to_adata(arrays)
            write_adata(adata, save_root / "loto_prediction.h5ad")
            print(f"saved h5ad   -> {save_root / 'loto_prediction.h5ad'}")
        except Exception as e:  # h5ad export is best-effort, never fail the run
            print(f"[warn] h5ad export skipped: {e}")

    # ---- per-gene spatial-metric CSV (path B), sorted by model SSIM desc ----
    per_gene = res.pop("_per_gene", None)
    if per_gene is not None:
        import csv
        import os
        genes = meta["genes"]
        cols = [k for k in ("model_spatial_ssim", "model_spatial_pcc",
                            "baseline_spatial_ssim", "baseline_spatial_pcc")
                if k in per_gene]
        ssim = np.asarray(per_gene["model_spatial_ssim"], dtype=float)
        # NaN model-SSIM genes (constant spatial map -> undefined) sort to the
        # bottom; descending order on the primary metric otherwise.
        order = np.argsort(np.where(np.isnan(ssim), -np.inf, ssim))[::-1]
        csv_path = os.path.splitext(args.out)[0] + "_per_gene.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            header = ["gene"] + cols
            if {"model_spatial_ssim", "baseline_spatial_ssim"} <= set(cols):
                header.append("ssim_gain")          # model - baseline
            w.writerow(header)
            for i in order:
                row = [genes[i]] + [f"{per_gene[c][i]:.6f}" for c in cols]
                if {"model_spatial_ssim", "baseline_spatial_ssim"} <= set(cols):
                    row.append(f"{per_gene['model_spatial_ssim'][i] - per_gene['baseline_spatial_ssim'][i]:.6f}")
                w.writerow(row)
        print(f"saved per-gene metrics -> {csv_path}")

    # ---- marker/SVG lists (path B) ----
    lists = res.pop("_lists", None)
    if lists is not None:
        import os
        genes = meta["genes"]
        domain_names = meta["domain_names"]
        list_dir = os.path.splitext(args.out)[0] + "_lists"
        os.makedirs(list_dir, exist_ok=True)

        # SVG lists
        with open(os.path.join(list_dir, "svg_pred.txt"), "w") as f:
            for idx in lists["svg_pred"]:
                f.write(f"{genes[idx]}\n")
        with open(os.path.join(list_dir, "svg_true.txt"), "w") as f:
            for idx in lists["svg_true"]:
                f.write(f"{genes[idx]}\n")

        # Moran's I values
        np.savetxt(os.path.join(list_dir, "morans_i_pred.txt"),
                   lists["morans_i_pred"], fmt="%.6f")
        np.savetxt(os.path.join(list_dir, "morans_i_true.txt"),
                   lists["morans_i_true"], fmt="%.6f")

        # Domain markers
        for dom_id, marker_indices in lists["domain_markers"].items():
            dom_name = domain_names[dom_id] if dom_id < len(domain_names) else f"domain_{dom_id}"
            with open(os.path.join(list_dir, f"markers_{dom_name}.txt"), "w") as f:
                for idx in marker_indices:
                    f.write(f"{genes[idx]}\n")

        print(f"saved marker/SVG lists -> {list_dir}/")


    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("domain_names",)}, indent=2))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved results -> {args.out}")
    print(f"primary metric = {res['primary_metric']}; "
          f"model beats linear baseline: {res['beats_baseline']}")
    if "domain_expr_corr" in res:
        print(f"domain expr corr (sanity) = {res['domain_expr_corr']['mean']:.3f}")
    print(f"perf: total {perf['total_sec']}s, params {perf['n_params_total']:,}"
          + (f", GPU peak {perf['gpu_peak_mem_mb']} MB" if _cuda else ""))


def _parse_force_genes(force_genes_arg=None, force_genes_file=None):
    genes = []

    def add_token(token):
        token = str(token).strip()
        if token:
            genes.append(token)

    if force_genes_arg:
        for tok in str(force_genes_arg).replace("\n", ",").split(","):
            add_token(tok)
    if force_genes_file:
        with open(force_genes_file) as f:
            for line in f:
                for tok in line.replace(",", "\n").splitlines():
                    add_token(tok)
    out = []
    seen = set()
    for g in genes:
        if g not in seen:
            out.append(g)
            seen.add(g)
    return out


def _checkpoint_dir(args):
    if args.checkpoint_dir:
        return Path(args.checkpoint_dir)
    from dynast.utils import data_dir
    tag = args.tag or "fulltraj"
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag)).strip("_")
    return (data_dir() / "real" / _dataset_storage_name(args.dataset)
            / "results" / safe_tag)


def _dataset_storage_name(dataset):
    """Map CLI dataset names to their on-disk directory names."""
    return "mouse_embryo" if dataset == "mouse" else dataset


def _jsonable_meta(meta):
    def conv(v):
        if isinstance(v, dict):
            return {str(k): conv(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.bool_):
            return bool(v)
        return v

    return conv(meta)


def _base_result(args, meta, perf, *, target_idx, visible_idx, decoder, path,
                 anchor_both, anchor_geom, anchor_state, n_domains, G,
                 force_genes):
    period_names = meta.get("period_names")
    res = {
        "dataset": args.dataset,
        "mode": args.mode,
        "target_idx": (None if target_idx is None else int(target_idx)),
        "visible_idx": [int(i) for i in visible_idx],
        "visible_periods": [period_names[i] for i in visible_idx],
        "decoder": decoder,
        "path": path,
        "anchor": bool(anchor_both),
        "anchor_geom": bool(anchor_geom),
        "anchor_state": bool(anchor_state),
        "bbox": bool(args.bbox and not args.no_bbox),
        "w_state": args.w_state,
        "w_smooth": args.w_smooth,
        "w_geom": args.w_geom,
        "domain_scheme": (args.domain_scheme if args.dataset == "spac_tumor" else None),
        "replicate": (args.replicate if args.dataset == "spac_tumor" else None),
        "n_domains": n_domains,
        "domain_names": meta["domain_names"],
        "G": G,
        "gene_strategy": args.gene_strategy,
        "n_input_genes": args.n_input_genes,
        "expr_prop_top": args.expr_prop_top,
        "expr_prop_min": args.expr_prop_min,
        "n_marker_genes": args.n_marker_genes,
        "min_domain_cells": args.min_domain_cells,
        "cache_cells_per_period": args.cache_cells_per_period,
        "domain_vocab": args.domain_vocab,
        "include_cavity": bool(args.include_cavity),
        "sampling": args.sampling,
        "sample_floor": args.sample_floor,
        "panel_cells_per_stage": args.panel_cells_per_stage,
        "time_direction": meta.get("time_direction"),
        "tag": args.tag,
        "force_genes": meta.get("force_genes", force_genes),
        "forced_genes_present": meta.get("forced_genes_present", []),
        "forced_genes_missing": meta.get("forced_genes_missing", []),
        "normalize_coords": bool(args.normalize_coords),
        "filter_common_domains": bool(args.filter_common_domains),
        "align_domain_cells": bool(args.align_domain_cells),
        "train_decoder_in_stage2": bool(args.train_decoder_in_stage2),
        "use_latent_ot": bool(args.use_latent_ot),
        "state_mode": str(args.state_mode),
        "dynamics_origin_mode": str(args.dynamics_origin_mode),
        "domain_ot": (None if args.domain_ot is None else bool(args.domain_ot)),
        "eval_zero_acc": bool(args.eval_zero_acc),
        "align_pred_zero_fraction": bool(args.align_pred_zero_fraction),
        "eval_zero_aligned_copy": bool(args.eval_zero_aligned_copy),
        "scale_pred_expr": bool(args.scale_pred_expr),
        "perf": perf,
    }
    if "domain_alignment" in meta:
        res["domain_alignment"] = meta["domain_alignment"]
    if "common_domains" in meta:
        res["common_domains"] = meta["common_domains"]
    return res


def _save_checkpoint(ckpt_dir, enc, dec, odefunc, flowfunc, meta, args, perf, *,
                     G, T, C, n_domains, visible_idx, target_idx,
                     anchor_geom, anchor_state, stage1_decoder_name,
                     is_diffusion):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": args.dataset,
        "d_latent": args.d_latent,
        "k": args.k,
        "G": G,
        "T": T,
        "C": C,
        "n_domains": n_domains,
        "decoder": args.decoder,
        "stage1_decoder_name": stage1_decoder_name,
        "path": args.path,
        "scvi_encoder": bool(args.scvi_encoder),
        "scvi_batch_correction": bool(args.scvi_batch_correction),
        "dom_emb_dim": args.dom_emb_dim,
        "state_mode": str(args.state_mode),
        "dynamics_origin_mode": str(args.dynamics_origin_mode),
        "domain_ot": (None if args.domain_ot is None else bool(args.domain_ot)),
        "w_smooth": args.w_smooth,
        "anchor_geom": bool(anchor_geom),
        "anchor_state": bool(anchor_state),
        "visible_idx": [int(i) for i in visible_idx],
        "target_idx": None if target_idx is None else int(target_idx),
        "feat_key": None if args.scvi_encoder else "feat",
        "is_diffusion": bool(is_diffusion),
        "loader_args": {
            "n_hvg": args.n_hvg,
            "domain_scheme": args.domain_scheme,
            "replicate": args.replicate,
            "n_shells": args.n_shells,
            "max_cells_per_period": (args.max_cells or None),
            "guide_stratified": bool(args.guide_stratified),
            "guide_floor": int(args.guide_floor),
            "gene_strategy": args.gene_strategy,
            "n_input_genes": args.n_input_genes,
            "expr_prop_top": args.expr_prop_top,
            "expr_prop_min": args.expr_prop_min,
            "n_marker_genes": args.n_marker_genes,
            "min_domain_cells": args.min_domain_cells,
            "domain_vocab": args.domain_vocab,
            "include_cavity": bool(args.include_cavity),
            "sampling": args.sampling,
            "sample_floor": args.sample_floor,
            "filter_common_domains": bool(args.filter_common_domains),
            "normalize_coords": bool(args.normalize_coords),
            "align_domain_cells": bool(args.align_domain_cells),
            "seed": args.seed,
            "force_genes": meta.get("force_genes", []),
            "time_direction": meta.get("time_direction"),
            "cache_cells_per_period": meta.get("cache_cells_per_period"),
            "panel_cells_per_stage": meta.get("panel_cells_per_stage"),
            "gene_subset": meta.get("genes", []),
        },
    }
    torch.save({
        "encoder": enc.state_dict(),
        "decoder": dec.state_dict(),
        "odefunc": odefunc.state_dict(),
        "flowfunc": None if flowfunc is None else flowfunc.state_dict(),
        "config": _jsonable_meta(config),
    }, ckpt_dir / "model_checkpoint.pt")
    torch.save({"encoder": enc.state_dict()}, ckpt_dir / "stage1_checkpoint.pt")
    with open(ckpt_dir / "meta.json", "w") as f:
        json.dump({
            "meta": _jsonable_meta(meta),
            "config": config,
            "perf": perf,
        }, f, indent=2)


if __name__ == "__main__":
    main()
