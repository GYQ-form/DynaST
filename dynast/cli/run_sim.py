"""End-to-end smoke / validation run on simulated 4D data.

Usage (recommend pinning to the last GPU):
    CUDA_VISIBLE_DEVICES=0 python -m dynast.cli.run_sim --setting easy --path B

Stages:
  1. simulate 4D data with known ground truth
  2. pretrain spatial autoencoder (Stage 1)
  3. train latent Neural ODE + decoder (+ coordinate flow for path B) with
     distribution / fused losses (Stage 2/3)
  4. LOTO evaluation. Path A: gene-space metrics vs. linear baseline. Path B:
     model predicts geometry too, scored with spatially-aware metrics
     (FGW / gridded spatial PCC+SSIM / SVG-Jaccard) vs. a linear-geometry baseline.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from dynast.data import SimConfig, build_graph, simulate_4d_st
from dynast.eval import evaluate_loto
from dynast.models import (
    ExpressionDecoder,
    FeedForwardEncoder,
    LatentODEFunc,
    SpatialEncoder,
    VelocityFieldODE,
)
from dynast.train import (encode_all, pretrain_autoencoder,
                           pretrain_autoencoder_minibatch, train_dynamics)
from dynast.utils import data_dir, get_device, results_dir, set_seed

_CORR_BASE = dict(
    gen_mode="decoder", per_domain_A=False, rand_domain_dynamics=False,
    cell_correspondence=True, spatial_expr_mode="gradient",
    spatial_grad_scale=100.0,
    T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
    dropout_rate=0.25, growth=0.12, dyn_scale=0.45,
)
_CORR_GEOM = {
    "shear": dict(flow_type="shear+growth", shear_rate=0.22),
    "pulse": dict(flow_type="pulsation", pulse_amp=0.5, pulse_freq=0.9),
    "twist": dict(flow_type="twist+growth", twist_rate=0.0035),
}
_CORR_DYN = {
    "sine": "nl_sine",
    "vdp": "nl_vdp",
    "cubic": "nl_cubic",
}

SETTINGS = {
    # easiest sanity check: identity flow, linear latent ODE
    "easy": dict(flow_type="identity", dynamics_type="linear_ode",
                 T=6, G=60, n_domains=4, d_true=4, n_cells_per_t=1200),
    # add geometry: rotation + growth
    "flow": dict(flow_type="rotation+growth", dynamics_type="linear_ode",
                 T=6, G=60, n_domains=4, d_true=4, n_cells_per_t=1200),
    # nonlinear latent dynamics
    "hard": dict(flow_type="rotation+growth", dynamics_type="nonlinear",
                 T=8, G=80, n_domains=5, d_true=5, n_cells_per_t=1500),
    # stronger, faster geometry over a longer horizon: bigger rotation+growth
    # curvature so linear centroid interpolation leaves more headroom for the
    # learned flow; paired with nonlinear latent dynamics.
    "flow_strong": dict(flow_type="rotation+growth", dynamics_type="nonlinear",
                        T=9, G=80, n_domains=5, d_true=5, n_cells_per_t=1500,
                        omega=0.6, growth=0.28, dyn_scale=0.5),
    # a different geometry class: simple shear + growth (non-rotational,
    # volume-distorting). Tests whether the flow generalizes beyond rotation.
    "shear": dict(flow_type="shear+growth", dynamics_type="nonlinear",
                  T=8, G=80, n_domains=5, d_true=5, n_cells_per_t=1500,
                  shear_rate=0.22, growth=0.18, dyn_scale=0.45),
    # NON-AFFINE geometry: z-dependent rotation (twist/torsion) + growth. The
    # per-cell transform depends on height z, so no global linear map fits the
    # cloud -> tests whether the velocity field captures spatial nonlinearity
    # (rotation/shear are both affine and so within the linear baseline's reach).
    "twist": dict(flow_type="twist+growth", dynamics_type="nonlinear",
                  T=8, G=80, n_domains=5, d_true=5, n_cells_per_t=1500,
                  twist_rate=0.0035, growth=0.10, dyn_scale=0.45),
    # NON-MONOTONE geometry: anisotropic pulsation (expand-then-contract). The
    # per-domain centroid moves out-and-back, so linear temporal interpolation
    # misses the turning point -> the regime where the learned ODE should beat
    # the linear baseline by a clear margin (route: "harder, non-monotone motion").
    "pulse": dict(flow_type="pulsation", dynamics_type="nonlinear",
                  T=8, G=80, n_domains=5, d_true=5, n_cells_per_t=1500,
                  pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
    # decoder-generated simulation family: single global geometry + per-domain
    # latent dynamics + per-domain A_g + ZINB ground-truth expression decoder.
    "decgen_rot": dict(
        flow_type="rotation+growth", gen_mode="decoder", per_domain_A=True,
        rand_domain_dynamics=True, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, omega=0.25, growth=0.10, dyn_scale=0.45),
    "decgen_shear": dict(
        flow_type="shear+growth", gen_mode="decoder", per_domain_A=True,
        rand_domain_dynamics=True, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, shear_rate=0.22, growth=0.12, dyn_scale=0.45),
    "decgen_twist": dict(
        flow_type="twist+growth", gen_mode="decoder", per_domain_A=True,
        rand_domain_dynamics=True, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, twist_rate=0.0035, growth=0.10, dyn_scale=0.45),
    "decgen_pulse": dict(
        flow_type="pulsation", gen_mode="decoder", per_domain_A=True,
        rand_domain_dynamics=True, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
    # decoder-generated, unified latent dynamics family for 20260707b:
    # all domains share the same A and dynamics_type; domain differences come
    # only from different initial latent states z0.
    "dgu_rot": dict(
        flow_type="rotation+growth", gen_mode="decoder", per_domain_A=False,
        rand_domain_dynamics=False, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, omega=0.25, growth=0.10, dyn_scale=0.45),
    "dgu_shear": dict(
        flow_type="shear+growth", gen_mode="decoder", per_domain_A=False,
        rand_domain_dynamics=False, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, shear_rate=0.22, growth=0.12, dyn_scale=0.45),
    "dgu_twist": dict(
        flow_type="twist+growth", gen_mode="decoder", per_domain_A=False,
        rand_domain_dynamics=False, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, twist_rate=0.0035, growth=0.10, dyn_scale=0.45),
    "dgu_pulse": dict(
        flow_type="pulsation", gen_mode="decoder", per_domain_A=False,
        rand_domain_dynamics=False, dynamics_type="nonlinear",
        T=6, G=200, n_domains=4, d_true=6, n_cells_per_t=1500,
        dropout_rate=0.25, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
    # MORE REALISTIC regime: each domain moves with its OWN geometry within one
    # tissue (rotation / shear / pulsation / twist / static), all about a shared
    # global center so domains genuinely move relative to one another. Scaled up
    # toward real data: G=1000 genes, d_true=16 true latent dims, 4000 cells/t.
    # (The model latent stays d_latent=32 via --d_latent; >d_true for headroom.)
    "realistic": dict(
        domain_flows=["rotation+growth", "shear+growth", "pulsation",
                      "twist+growth", "identity"],
        dynamics_type="nonlinear", T=8, G=1000, n_domains=5, d_true=16,
        n_cells_per_t=4000,
        omega=0.25, growth=0.10, shear_rate=0.22,
        twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
    # DIRECT-ZINB regime: expression sampled directly from per-domain ZINB (no
    # W* decoder chain). Geometry randomly drawn from 1-2 of the 4 canonical
    # flow types per simulation run (controlled by seed). Scaled to real-data
    # regime: G=1000, 10k cells/t, d_latent=16. dropout_rate=0.3.
    "direct": dict(
        direct_zinb=True, rand_domain_flows=True,
        dynamics_type="nonlinear", T=8, G=1000, n_domains=5, d_true=16,
        n_cells_per_t=10000, dropout_rate=0.3,
        omega=0.25, growth=0.10, shear_rate=0.22,
        twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
    # W-SWEEP regime: back to the latent->decoder chain (direct_zinb=False) so
    # expression is causally tied to the recovered latent dynamics. Geometry is
    # randomly drawn from 1-2 of the 4 flow types (rand_domain_flows), AND each
    # domain independently picks linear_ode/nonlinear latent dynamics
    # (rand_domain_dynamics) -> one tissue mixes linearly- and nonlinearly-
    # evolving regions. Used to sweep w_state=w_geom in {10,100,500,1000} on ONE
    # fixed simulated dataset (same seed) to isolate the effect of the two
    # state-matching weights. d_latent=16 via --d_latent, G=1000, 10k cells/t.
    "wsweep": dict(
        rand_domain_flows=True, rand_domain_dynamics=True,
        dynamics_type="nonlinear", T=8, G=1000, n_domains=5, d_true=16,
        n_cells_per_t=10000,
        omega=0.25, growth=0.10, shear_rate=0.22,
        twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9, dyn_scale=0.45),
}

for _dyn_token, _dynamics_type in _CORR_DYN.items():
    for _geom_token, _geom_cfg in _CORR_GEOM.items():
        SETTINGS[f"corr_{_dyn_token}_{_geom_token}"] = {
            **_CORR_BASE,
            "dynamics_type": _dynamics_type,
            **_geom_cfg,
        }

# Supplemental correspondence preset. Keep it independent from the 3x3 grid
# so adding sine x rotation does not imply unrequested vdp/cubic rot runs.
SETTINGS["corr_sine_rot"] = {
    **_CORR_BASE,
    "dynamics_type": "nl_sine",
    "flow_type": "rotation+growth",
    "omega": 0.25,
}

# Regression guard for the 20260709a preset migrated into the generated grid.
assert SETTINGS["corr_sine_shear"] == {
    "gen_mode": "decoder", "per_domain_A": False,
    "rand_domain_dynamics": False, "cell_correspondence": True,
    "spatial_expr_mode": "gradient", "spatial_grad_scale": 100.0,
    "T": 6, "G": 200, "n_domains": 4, "d_true": 6,
    "n_cells_per_t": 1500, "dropout_rate": 0.25, "growth": 0.12,
    "dyn_scale": 0.45, "dynamics_type": "nl_sine",
    "flow_type": "shear+growth", "shear_rate": 0.22,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="easy", choices=list(SETTINGS))
    ap.add_argument("--mode", default="interp",
                    choices=["interp", "extrap", "backward"])
    ap.add_argument("--path", default="B", choices=["A", "B"],
                    help="A: borrow true geometry, gene-space metrics (old). "
                         "B: predict coordinate flow, spatially-aware metrics.")
    ap.add_argument("--d_latent", type=int, default=16)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--pre_epochs", type=int, default=300)
    ap.add_argument("--pre_batch_size", type=int, default=1024)
    ap.add_argument("--pre_lr_schedule", default="cosine",
                    choices=["none", "cosine"],
                    help="Stage-1 lr schedule; cosine anneals to tighten the "
                         "cross-time latent on hard G>>d compressions")
    ap.add_argument("--pre_weight_decay", type=float, default=1e-4)
    ap.add_argument("--w_kl", type=float, default=1e-3,
                    help="Stage-1 KL weight for variational pretraining")
    ap.add_argument("--kl_warmup_epochs", type=int, default=100,
                    help="epochs to linearly warm KL from 0 to w_kl")
    ap.add_argument("--dyn_epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dom_emb_dim", type=int, default=8,
                    help="per-domain embedding dim used by Stage-2 ODEs")
    ap.add_argument("--state_mode", choices=["domain", "cell", "post_aggregate"],
                    default="domain")
    ap.add_argument("--domain_ot", action=argparse.BooleanOptionalAction,
                    default=None)
    # ---- ablation overrides (None = use the chosen setting's value) ----
    ap.add_argument("--G", type=int, default=None,
                    help="override #genes (ablation: lower compression difficulty)")
    ap.add_argument("--dropout", type=float, default=None,
                    help="override ZINB extra zero-inflation prob (ablation)")
    ap.add_argument("--domain_flows", default=None,
                    help="override per-domain geometry, comma-separated list of "
                         "flow_type strings (ablation: lower domain heterogeneity)")
    ap.add_argument("--dynamics_type", default=None,
                    help="override simulator latent dynamics_type; useful for "
                         "sweeping nonlinear/nl_cubic/nl_vdp/nl_sine")
    ap.add_argument("--decoder", default="ZINB",
                    choices=["NB", "ZINB", "Gaussian", "MSE", "Huber"],
                    help="decoder family: probabilistic (NB/ZINB/Gaussian) "
                         "or deterministic point output (MSE/Huber)")
    # path-B knobs
    ap.add_argument("--lam", type=float, default=None,
                    help="coord-vs-expr scale in the fused loss (default: auto)")
    ap.add_argument("--w_fused", type=float, default=1.0)
    ap.add_argument("--w_kin", type=float, default=1e-3)
    ap.add_argument("--w_state", type=float, default=100.0,
                    help="latent state-matching weight (Stage 2)")
    ap.add_argument("--w_geom", type=float, default=200.0,
                    help="geometry (centroid) state-matching weight (Stage 2, path B)")
    ap.add_argument("--loss_n_cap", type=int, default=None,
                    help="subsample cap for O(N^2) OT/fused-Sinkhorn losses")
    ap.add_argument("--fgw_alpha", type=float, default=0.5,
                    help="FGW structure-vs-feature tradeoff (eval)")
    ap.add_argument("--n_bins", type=int, default=16,
                    help="grid resolution per axis for spatial PCC/SSIM (eval)")
    ap.add_argument("--svg_topk", type=int, default=None,
                    help="#genes in the SVG set (default: top 25%% by Moran's I)")
    ap.add_argument("--save_checkpoint", action="store_true",
                    help="save a stage-1/2 checkpoint for dense inference")
    ap.add_argument("--checkpoint_dir", default=None,
                    help="checkpoint output directory; default under data/simulation")
    ap.add_argument("--out", default=None,
                    help="output JSON path; default = "
                         "<repo>/experiment/results/<setting>_<mode>_<decoder>_path<P>.json")
    ap.add_argument("--save_arrays", action="store_true",
                    help="save full-timeseries simulation ground truth + the "
                         "held-out predicted/baseline/true arrays as .npz under "
                         "data/simulation/<setting>_<mode>_<decoder>/ for "
                         "reproduction and 3D visualization")
    ap.add_argument("--eval_clean_target", action="store_true",
                    help="evaluate against simulator layers['mu_true'] instead "
                         "of noisy sampled counts; training is unchanged")
    args = ap.parse_args()
    if args.state_mode == "post_aggregate":
        args.state_mode = "cell"
    if args.domain_ot is None:
        args.domain_ot = args.state_mode == "cell"

    if args.out is None:
        args.out = str(results_dir()
                       / f"{args.setting}_{args.mode}_{args.decoder}_path{args.path}.json")

    set_seed(args.seed)
    device = get_device()
    print(f"device = {device}")

    # ---- performance accounting (wall-clock per stage + GPU peak memory) ----
    perf = {}
    _cuda = torch.cuda.is_available() and device.type == "cuda"
    if _cuda:
        torch.cuda.set_device(device)        # ensure a context before mem stats
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    def _stage(name, fn):
        """Run fn(), record its wall-clock under perf[name+'_sec']."""
        if _cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = fn()
        if _cuda:
            torch.cuda.synchronize(device)
        perf[f"{name}_sec"] = round(time.perf_counter() - t0, 2)
        return out

    _setting = dict(SETTINGS[args.setting])
    # apply ablation overrides before building the config
    if args.G is not None:
        _setting["G"] = args.G
    if args.dropout is not None:
        _setting["dropout_rate"] = args.dropout
    if args.domain_flows is not None:
        _setting["domain_flows"] = [s.strip() for s in args.domain_flows.split(",")]
    if args.dynamics_type is not None:
        _setting["dynamics_type"] = args.dynamics_type
    cfg = SimConfig(seed=args.seed, **_setting)
    adatas = _stage("simulate", lambda: simulate_4d_st(cfg))
    time_points = cfg.time_points
    z_star = adatas[0].uns["z_star"]
    print(f"simulated T={cfg.T} G={cfg.G} domains={cfg.n_domains} "
          f"cells/t={cfg.n_cells_per_t}")

    graphs = _stage("build_graph",
                    lambda: [build_graph(a, k=args.k, device=device) for a in adatas])

    # ---- Stage 1: spatial autoencoder ----
    enc = FeedForwardEncoder(n_genes=cfg.G, d_latent=args.d_latent, hidden=256,
                             depth=2, n_time=cfg.T, variational=True,
                             use_time_emb=False, use_batch_emb=False,
                             count_input=True)
    dec = ExpressionDecoder(d_latent=args.d_latent, n_genes=cfg.G,
                            likelihood=args.decoder, use_dropout_head=False)
    print(f"decoder = {args.decoder} "
          f"({'deterministic' if dec.deterministic else 'probabilistic'})")
    enc, dec, _ = _stage("pretrain", lambda: pretrain_autoencoder_minibatch(
        graphs, enc, dec, epochs=args.pre_epochs, batch_size=args.pre_batch_size,
        device=device, lr_schedule=args.pre_lr_schedule,
        weight_decay=args.pre_weight_decay, w_kl=args.w_kl,
        kl_warmup_epochs=args.kl_warmup_epochs, w_dropout=0.0, seed=args.seed))

    # ---- Stage 2: latent dynamics ----
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    if args.mode == "interp":
        target_idx = cfg.T // 2          # hold out a middle time point
    elif args.mode == "backward":
        target_idx = 0                   # hold out the first time point
    else:
        target_idx = cfg.T - 1           # hold out the last (extrapolation)
    visible_idx = [i for i in range(cfg.T) if i != target_idx]

    odefunc = LatentODEFunc(d_latent=args.d_latent, coord_dim=cfg.C,
                            use_flow=False, n_domains=cfg.n_domains,
                            dom_emb_dim=args.dom_emb_dim)
    flowfunc = (VelocityFieldODE(coord_dim=cfg.C, n_domains=cfg.n_domains,
                                 dom_emb_dim=args.dom_emb_dim) if args.path == "B" else None)

    def _train():
        return train_dynamics(
            graphs, latent, enc, dec, odefunc, flowfunc,
            visible_idx=visible_idx, n_domains=cfg.n_domains,
            time_points=time_points, device=device, epochs=args.dyn_epochs,
            w_fused=args.w_fused, w_kin=args.w_kin, lam=args.lam,
            w_state=args.w_state, w_geom=args.w_geom,
            finetune_encoder=False, finetune_decoder=False,
            use_latent_ot=True, loss_n_cap=args.loss_n_cap,
            anchor=False, anchor_state=False, anchor_geom=False,
            state_mode=args.state_mode, domain_ot=args.domain_ot)
    odefunc, dec, flowfunc, _ = _stage("train_dynamics", _train)

    # ---- Stage 4: LOTO evaluation ----
    res = _stage("eval", lambda: evaluate_loto(
        graphs, enc, dec, odefunc, flowfunc, target_idx=target_idx,
        n_domains=cfg.n_domains, time_points=time_points,
        device=device, z_star=z_star,
        n_bins=args.n_bins, fgw_alpha=args.fgw_alpha,
        svg_topk=args.svg_topk, k_knn=args.k,
        anchor=False, anchor_state=False, anchor_geom=False, use_bbox=False,
        eval_clean_target=args.eval_clean_target,
        return_arrays=args.save_arrays, state_mode=args.state_mode,
        domain_ot=args.domain_ot))

    # finalize performance block
    n_params = lambda m: int(sum(p.numel() for p in m.parameters())) if m else 0
    perf["total_sec"] = round(sum(v for k, v in perf.items()
                                  if k.endswith("_sec")), 2)
    perf["n_params_encoder"] = n_params(enc)
    perf["n_params_decoder"] = n_params(dec)
    perf["n_params_odefunc"] = n_params(odefunc)
    perf["n_params_flowfunc"] = n_params(flowfunc)
    perf["n_params_total"] = (perf["n_params_encoder"] + perf["n_params_decoder"]
                              + perf["n_params_odefunc"] + perf["n_params_flowfunc"])
    if _cuda:
        perf["gpu_peak_mem_mb"] = round(
            torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
        perf["gpu_peak_reserved_mb"] = round(
            torch.cuda.max_memory_reserved(device) / 1024 ** 2, 1)
    res["perf"] = perf
    res["setting"] = args.setting
    res["mode"] = args.mode
    res["decoder"] = args.decoder
    res["path"] = args.path
    res["sim_dynamics_type"] = cfg.dynamics_type
    res["sim_flow_type"] = cfg.flow_type
    res["eval_clean_target"] = bool(args.eval_clean_target)
    res["state_mode"] = str(args.state_mode)
    res["domain_ot"] = (None if args.domain_ot is None else bool(args.domain_ot))

    if args.save_checkpoint:
        from pathlib import Path
        ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
            data_dir("simulation", f"{args.setting}_{args.mode}_{args.decoder}_path{args.path}"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "encoder": enc.state_dict(),
            "decoder": dec.state_dict(),
            "odefunc": odefunc.state_dict(),
            "flowfunc": None if flowfunc is None else flowfunc.state_dict(),
            "config": {
                "setting": args.setting,
                "mode": args.mode,
                "target_idx": int(target_idx),
                "visible_idx": visible_idx,
                "decoder": args.decoder,
                "path": args.path,
                "d_latent": args.d_latent,
                "k": args.k,
                "pre_batch_size": args.pre_batch_size,
                "pre_epochs": args.pre_epochs,
                "w_kl": args.w_kl,
                "kl_warmup_epochs": args.kl_warmup_epochs,
                "dyn_epochs": args.dyn_epochs,
                "dom_emb_dim": args.dom_emb_dim,
                "state_mode": str(args.state_mode),
                "domain_ot": (None if args.domain_ot is None else bool(args.domain_ot)),
                "w_state": args.w_state,
                "w_geom": args.w_geom,
                "loss_n_cap": args.loss_n_cap,
                "use_latent_ot": True,
                "finetune_encoder": False,
                "finetune_decoder": False,
                "anchor": False,
                "anchor_state": False,
                "anchor_geom": False,
                "scvi_encoder": True,
                "dom_emb_dim": args.dom_emb_dim,
                "pre_minibatch": True,
                "gen_mode": cfg.gen_mode,
                "per_domain_A": cfg.per_domain_A,
                "d_true": cfg.d_true,
                "G": cfg.G,
                "T": cfg.T,
                "C": cfg.C,
                "n_domains": cfg.n_domains,
                "n_cells_per_t": cfg.n_cells_per_t,
                "time_points": cfg.time_points,
                "domain_flows": cfg.domain_flows,
                "domain_dynamics": cfg.domain_dynamics,
                "dec_hidden": cfg.dec_hidden,
                "dec_depth": cfg.dec_depth,
                "dec_mu_bias": cfg.dec_mu_bias,
                "dec_seed": cfg.dec_seed,
                "nb_theta": cfg.nb_theta,
                "dropout_rate": cfg.dropout_rate,
                "dyn_scale": cfg.dyn_scale,
                "growth": cfg.growth,
                "omega": cfg.omega,
                "shear_rate": cfg.shear_rate,
                "twist_rate": cfg.twist_rate,
                "pulse_amp": cfg.pulse_amp,
                "pulse_freq": cfg.pulse_freq,
                "rand_domain_flows": cfg.rand_domain_flows,
                "rand_domain_dynamics": cfg.rand_domain_dynamics,
                "cell_correspondence": cfg.cell_correspondence,
                "spatial_expr_mode": cfg.spatial_expr_mode,
                "spatial_grad_scale": cfg.spatial_grad_scale,
                "base_scale": cfg.base_scale,
                "cell_noise": cfg.cell_noise,
                "domain_blob_std": cfg.domain_blob_std,
                "domain_span": cfg.domain_span,
                "sim_cfg": dict(cfg.__dict__),
            },
        }, ckpt_dir / "model_checkpoint.pt")
        with open(ckpt_dir / "meta.json", "w") as f:
            json.dump({"setting": args.setting, "mode": args.mode,
                       "decoder": args.decoder, "path": args.path,
                       "save_checkpoint": True}, f, indent=2)
        res["checkpoint_dir"] = str(ckpt_dir)

    # ---- optional: persist simulation GT + held-out predictions for repro/viz
    arrays = res.pop("_arrays", None)
    if args.save_arrays:
        # derive a UNIQUE subdir from the output JSON stem so ablation runs that
        # share one --setting (overrides differ via --G/--dropout/--out) don't
        # clobber each other's saved arrays.
        import os
        _stem = os.path.splitext(os.path.basename(args.out))[0]
        save_root = data_dir() / "simulation" / _stem
        save_root.mkdir(parents=True, exist_ok=True)
        # full-timeseries simulation ground truth (every cell, every t)
        sim = {"time_points": np.asarray(time_points, dtype=float),
               "z_star": np.asarray(z_star)}
        for i, a in enumerate(adatas):
            sim[f"X_{i}"] = np.asarray(a.X)                  # counts [N,G]
            if "mu_true" in a.layers:
                mu_true = a.layers["mu_true"]
                if hasattr(mu_true, "toarray"):
                    mu_true = mu_true.toarray()
                sim[f"mu_true_{i}"] = np.asarray(mu_true)
            sim[f"coords_{i}"] = np.asarray(a.obsm["spatial"])
            sim[f"domain_{i}"] = np.asarray(a.obs["domain"])
            sim[f"V_true_{i}"] = np.asarray(a.obsm["V_true"])
            sim[f"z_true_{i}"] = np.asarray(a.obsm["z_true"])  # per-cell GT latent [N,d_true]
            if "cell_id" in a.obs:
                sim[f"cell_id_{i}"] = np.asarray(a.obs["cell_id"].astype(str))
        # final latent encodings after training (for 2-D projection visualization)
        final_latent = encode_all(graphs, enc, device=device, use_mu=True)
        for t_idx, z_enc in final_latent.items():
            sim[f"z_enc_{t_idx}"] = z_enc.detach().cpu().numpy()  # per-cell encoded latent [N,d_latent]
        np.savez_compressed(save_root / "sim_ground_truth.npz", **sim)
        if arrays is not None:
            np.savez_compressed(save_root / "loto_prediction.npz", **arrays)
            if cfg.cell_correspondence and args.path == "B":
                Xp = arrays.get("X_pred")
                Xt = arrays.get("X_true")
                Xl = arrays.get("X_lin")
                xh = arrays.get("x_hat")
                xt = arrays.get("x_true_clean", arrays.get("x_true"))
                xl = arrays.get("x_lin")
                if (Xp is not None and Xt is not None and Xl is not None
                        and Xp.shape == Xt.shape == Xl.shape):
                    pos_model = float(np.sqrt(np.mean((Xp - Xt) ** 2)))
                    pos_base = float(np.sqrt(np.mean((Xl - Xt) ** 2)))

                    def _row_pearson(a, b):
                        if a is None or b is None or a.shape != b.shape:
                            return float("nan")
                        aa = a - a.mean(axis=1, keepdims=True)
                        bb = b - b.mean(axis=1, keepdims=True)
                        den = np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1)
                        ok = den > 1e-12
                        if not ok.any():
                            return float("nan")
                        return float(((aa[ok] * bb[ok]).sum(axis=1) / den[ok]).mean())

                    res["corr_probe"] = {
                        "pos_rmse_model": pos_model,
                        "pos_rmse_baseline": pos_base,
                        "pos_model_better": pos_model < pos_base,
                        "expr_pearson_model": _row_pearson(xh, xt),
                        "expr_pearson_baseline": _row_pearson(xl, xt),
                    }
        per_gene = res.get("_per_gene")
        if per_gene is not None:
            import csv
            csv_path = save_root / "per_gene_spatial.csv"
            keys = [
                "model_spatial_pcc",
                "model_spatial_ssim",
                "baseline_spatial_pcc",
                "baseline_spatial_ssim",
            ]
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["gene_idx", *keys])
                G = len(per_gene.get("model_spatial_pcc", []))
                for j in range(G):
                    writer.writerow([
                        j,
                        *[per_gene.get(k, [np.nan] * G)[j] for k in keys],
                    ])
        # a small manifest so the npz contents are self-describing
        with open(save_root / "manifest.json", "w") as f:
            json.dump({"setting": args.setting, "mode": args.mode,
                       "decoder": args.decoder, "path": args.path,
                       "dynamics_type": cfg.dynamics_type,
                       "cell_correspondence": bool(cfg.cell_correspondence),
                       "spatial_expr_mode": cfg.spatial_expr_mode,
                       "spatial_grad_scale": float(cfg.spatial_grad_scale),
                       "eval_clean_target": bool(args.eval_clean_target),
                       "target_idx": int(target_idx), "T": int(cfg.T),
                       "G": int(cfg.G), "n_domains": int(cfg.n_domains),
                       "d_true": int(cfg.d_true), "d_latent": int(args.d_latent),
                        "files": ["sim_ground_truth.npz", "loto_prediction.npz"],
                       "sim_keys": "X_<t>,mu_true_<t>,coords_<t>,domain_<t>,V_true_<t>,"
                                   "time_points,z_star",
                       "pred_keys": list(arrays.keys()) if arrays else []},
                      f, indent=2)
        print(f"saved arrays -> {save_root}")

    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        return str(obj)

    print(json.dumps(res, indent=2, default=_json_default))
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, default=_json_default)
    print(f"\nsaved results -> {args.out}")
    print(f"primary metric = {res['primary_metric']}; "
          f"model beats linear baseline: {res['beats_baseline']}")
    print(f"perf: total {perf['total_sec']}s, "
          f"params {perf['n_params_total']:,}"
          + (f", GPU peak {perf['gpu_peak_mem_mb']} MB" if _cuda else ""))


if __name__ == "__main__":
    main()
