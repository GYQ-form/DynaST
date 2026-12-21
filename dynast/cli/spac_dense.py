"""Dense state-only inference and program curves for SPAC tumour checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dynast.data import build_graph, load_spac_tumor
from dynast.models import ExpressionDecoder, FeedForwardEncoder, LatentODEFunc, integrate
from dynast.train import encode_all
from dynast.train.train_dynamics import aggregate_domains
from dynast.utils import get_device


def parse_times(value: str) -> np.ndarray:
    if ":" in value:
        a, b, n = value.split(":")
        return np.linspace(float(a), float(b), int(n))
    return np.asarray([float(x) for x in value.split(",") if x.strip()], dtype=float)


def _peak_time(t: np.ndarray, y: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    if not valid.any():
        return np.nan
    t_valid, y_valid = t[valid], y[valid]
    max_value = np.max(y_valid)
    tied = np.flatnonzero(np.isclose(y_valid, max_value, rtol=1e-10, atol=1e-12))
    return float(t_valid[tied[0]])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t-eval", default="0:1:61")
    ap.add_argument("--programs-file", required=True)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="override checkpoint sampling cap; default restores training cap")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--readout", choices=["expected", "mu"], default="expected",
                    help="ZINB readout; expected=(1-pi)*mu is the analysis default")
    ap.add_argument("--skip-gene-scores", action="store_true",
                    help="write program scores without the per-gene long table")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    loader = cfg.get("loader_args", {})
    restore_cap = loader.get("max_cells_per_period") if args.max_cells is None else args.max_cells
    # The checkpoint stores the exact ordered panel used by Stage 1.  Passing
    # it as the forced panel prevents a fresh HVG ranking from silently
    # permuting/replacing decoder inputs during dense inference.
    checkpoint_panel = loader.get("gene_subset") or loader.get("force_genes") or None
    adatas, meta = load_spac_tumor(
        raw_dir=args.raw_dir, domain_scheme=loader.get("domain_scheme", "shell"),
        replicate=loader.get("replicate", "both"), n_shells=loader.get("n_shells", 10),
        n_input_genes=loader.get("n_input_genes", cfg["G"]),
        max_cells_per_period=restore_cap,
        force_genes=checkpoint_panel, seed=loader.get("seed", 0),
        guide_stratified=bool(loader.get("guide_stratified", False)),
        guide_floor=int(loader.get("guide_floor", 800)),
    )
    feat_key = cfg.get("feat_key")
    graphs = [build_graph(a, k=args.k, feat_key=feat_key, device=device) for a in adatas]
    enc = FeedForwardEncoder(
        n_genes=cfg["G"], d_latent=cfg["d_latent"], hidden=256, depth=2,
        n_time=cfg["T"], variational=bool(cfg.get("scvi_encoder", True)),
        n_batch=cfg["T"], use_time_emb=False,
        use_batch_emb=bool(cfg.get("scvi_batch_correction", False)),
        count_input=bool(cfg.get("scvi_encoder", True)))
    dec = ExpressionDecoder(
        d_latent=cfg["d_latent"], n_genes=cfg["G"], likelihood=cfg.get("stage1_decoder_name", cfg.get("decoder", "MSE")),
        use_dropout_head=False,
        n_batch=(cfg["T"] if cfg.get("scvi_batch_correction", False) else 0),
        batch_emb_dim=(16 if cfg.get("scvi_batch_correction", False) else 0))
    ode = LatentODEFunc(
        d_latent=cfg["d_latent"], coord_dim=cfg.get("C", 2), use_flow=False,
        n_domains=cfg["n_domains"], dom_emb_dim=cfg.get("dom_emb_dim", 8))
    enc.load_state_dict(ckpt["encoder"])
    dec.load_state_dict(ckpt["decoder"])
    ode.load_state_dict(ckpt["odefunc"])
    enc.to(device).eval(); dec.to(device).eval(); ode.to(device).eval()
    latent = encode_all(graphs, enc, device=device, use_mu=True)
    state_mode = cfg.get("state_mode", "domain")
    if state_mode == "post_aggregate":
        state_mode = "cell"
    dom0 = graphs[0].domain
    z0 = (aggregate_domains(latent[0], dom0, cfg["n_domains"])
          if state_mode == "domain" else latent[0])
    t_eval = torch.as_tensor(parse_times(args.t_eval), dtype=torch.float32, device=device)
    dom0_np = dom0.detach().cpu().numpy()
    domain_masks = [dom0_np == domain for domain in range(cfg["n_domains"])]
    n_particles = int(latent[0].shape[0]) if state_mode == "cell" else int(cfg["n_domains"])
    sf0 = (graphs[0].size_factor if state_mode == "cell"
           and getattr(enc, "count_input", False) else None)
    decode_batch = 0 if cfg.get("scvi_batch_correction", False) else None
    # Decode one time point at a time.  A full [T, N, G] stack is prohibitively
    # large for 50k particles and is unnecessary once scores are aggregated.
    with torch.no_grad():
        z = integrate(ode, z0, t_eval,
                      dom_ids=(dom0 if state_mode == "cell" else None))
    programs = pd.read_csv(args.programs_file)
    genes = list(map(str, meta["genes"]))
    gpos = {g: i for i, g in enumerate(genes)}
    scores = []
    dist_rows = []
    jensen_rows = []
    gene_rows = []
    for j, tt in enumerate(t_eval.cpu().numpy()):
        pred_z = z[j]
        with torch.no_grad():
            out_dec = dec(pred_z, size_factor=sf0, b_idx=decode_batch)
            mu = (dec.expected(out_dec) if args.readout == "expected" else out_dec["mu"]).cpu().numpy()
        norm = np.log1p(mu / np.maximum(mu.sum(axis=1, keepdims=True), 1e-8) * 1e4)
        for program, group in programs.groupby("program"):
            idx = [gpos[str(g)] for g in group.gene if str(g) in gpos]
            if not idx:
                continue
            weights = group.assign(_gene=group.gene.astype(str)).set_index("_gene").loc[
                [str(g) for g in group.gene if str(g) in gpos], "weight"
            ].to_numpy(float) if "weight" in group.columns else np.ones(len(idx), dtype=float)
            weight_denom = float(np.abs(weights).sum())
            if not np.isfinite(weight_denom) or weight_denom <= 0:
                raise ValueError(f"program {program!r} has invalid total weight")
            for domain, mask in enumerate(domain_masks):
                if state_mode == "cell":
                    if not mask.any():
                        continue
                    cell_scores = (norm[mask][:, idx] @ weights) / weight_denom
                    value = float(cell_scores.mean())
                    gene_values = norm[mask][:, idx].mean(axis=0)
                    dist = {"p10": np.percentile(cell_scores, 10),
                            "p25": np.percentile(cell_scores, 25),
                            "p50": np.percentile(cell_scores, 50),
                            "p75": np.percentile(cell_scores, 75),
                            "p90": np.percentile(cell_scores, 90),
                            "sd": np.std(cell_scores)}
                    # Jensen readout: compare the mean of per-particle decoded
                    # scores with decoding the domain-mean latent.  The latter
                    # deliberately has no cell library-size offset because the
                    # downstream CPM normalization removes a shared scalar.
                    with torch.no_grad():
                        z_mean = pred_z[torch.as_tensor(mask, device=pred_z.device)].mean(0, keepdim=True)
                        mean_out = dec.expected(dec(z_mean, b_idx=decode_batch)).cpu().numpy()[0]
                    mean_norm = np.log1p(mean_out / max(float(mean_out.sum()), 1e-8) * 1e4)
                    jensen_rows.append({"time": float(tt), "domain": domain,
                                        "program": str(program),
                                        "mean_decode_score": value,
                                        "decode_mean_latent_score": float((mean_norm[idx] @ weights) / weight_denom),
                                        "jensen_gap": value - float((mean_norm[idx] @ weights) / weight_denom),
                                        "state_mode": state_mode,
                                        "n_particles": n_particles})
                else:
                    # Domain mode has one decoded state per domain; preserve
                    # the historical scalar curve and mark distribution fields
                    # unavailable rather than fabricating within-domain spread.
                    if domain >= norm.shape[0]:
                        continue
                    value = float((norm[domain, idx] @ weights) / weight_denom)
                    gene_values = norm[domain, idx]
                    dist = {k: np.nan for k in ("p10", "p25", "p50", "p75", "p90", "sd")}
                scores.append({"time": float(tt), "domain": domain,
                               "program": str(program), "score": value,
                               "state_mode": state_mode,
                               "n_particles": n_particles,
                               "readout": args.readout})
                dist_rows.append({"time": float(tt), "domain": domain,
                                  "program": str(program), **dist,
                                  "state_mode": state_mode,
                                  "n_particles": n_particles,
                                  "readout": args.readout})
                if not args.skip_gene_scores:
                    for gene, gene_value in zip(genes_for := [str(g) for g in group.gene
                                                              if str(g) in gpos], gene_values):
                        gene_rows.append({"time": float(tt), "domain": domain,
                                          "program": str(program), "gene": gene,
                                          "score": float(gene_value),
                                          "state_mode": state_mode,
                                          "n_particles": n_particles,
                                          "readout": args.readout})
    # Keep the historical pooled diagnostic plus the primary per-domain table.
    table = pd.DataFrame(scores)
    curve = (table.groupby(["time", "program", "state_mode", "n_particles", "readout"],
                           as_index=False)["score"].mean()
             if not table.empty else table)
    domain_curve = (table.groupby(["time", "domain", "program", "state_mode", "n_particles", "readout"],
                                  as_index=False)["score"].mean()
                    if not table.empty else table)
    # Anchor checks use the same domain weighting as the primary dense table.
    # This keeps raw observations and model readout comparable instead of
    # silently contrasting cell-weighted raw values with a pooled curve.
    anchor_rows = []
    for domain in range(cfg["n_domains"]):
        for program, group in programs.groupby("program"):
            genes_for = [str(g) for g in group["gene"] if str(g) in genes]
            idx = [gpos[g] for g in genes_for]
            weights = group.assign(_gene=group.gene.astype(str)).set_index("_gene").loc[
                genes_for, "weight"
            ].to_numpy(float) if "weight" in group.columns else np.ones(len(idx), dtype=float)
            weight_denom = float(np.abs(weights).sum())
            raw = []
            for a in adatas:
                mask = a.obs["domain"].to_numpy(dtype=int) == domain
                feat = a.obsm["feat"]
                if hasattr(feat, "toarray"):
                    feat = feat.toarray()
                if idx and mask.any() and weight_denom > 0:
                    raw_scores = (np.asarray(feat)[mask][:, idx] @ weights) / weight_denom
                    raw.append(float(np.mean(raw_scores)))
                else:
                    raw.append(np.nan)
            sub = domain_curve.loc[(domain_curve["domain"] == domain) &
                                   (domain_curve["program"] == program)].sort_values("time")
            model_by_t = {round(float(t), 8): float(v)
                          for t, v in zip(sub["time"], sub["score"])}
            model = [model_by_t.get(round(float(t), 8), np.nan)
                     for t in (0.0, 0.5, 1.0)]
            anchor_rows.append({"domain": domain, "program": program,
                                "raw_day4": raw[0], "raw_day7": raw[1],
                                "raw_day10": raw[2], "model_day4": model[0],
                                "model_day7": model[1], "model_day10": model[2],
                                "raw_shape": "peak" if raw[1] > raw[0] and raw[1] > raw[2]
                                else "increase" if raw[0] <= raw[1] <= raw[2]
                                else "decrease" if raw[0] >= raw[1] >= raw[2] else "other",
                                "anchor_scope": "per_domain",
                                "state_mode": state_mode,
                                "n_particles": n_particles,
                                "readout": args.readout})
    peak_rows = []
    for program, g in curve.groupby("program"):
        g = g.sort_values("time")
        t = g.time.to_numpy(float); y = g.score.to_numpy(float)
        peak_rows.append({"program": program, "t_star_norm": _peak_time(t, y),
                          "t_star_day": 4.0 + 6.0 * _peak_time(t, y)
                          if np.isfinite(_peak_time(t, y)) else np.nan,
                          "score_min": float(y.min()), "score_max": float(y.max()),
                          "edge": bool(np.isfinite(_peak_time(t, y)) and
                                       (_peak_time(t, y) <= 0.05 or _peak_time(t, y) >= 0.95)),
                          "readout": args.readout,
                          "state_mode": state_mode, "n_particles": n_particles})
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "spac_dense_program_scores.csv", index=False)
    curve.to_csv(out / "pooled_diagnostic_program_scores.csv", index=False)
    domain_curve.to_csv(out / "spac_dense_domain_program_scores.csv", index=False)
    domain_curve.to_csv(out / "dense_domain_program_scores.csv", index=False)
    domain_peak_rows = []
    for (domain, program), g in domain_curve.groupby(["domain", "program"]):
        g = g.sort_values("time"); t = g.time.to_numpy(float); y = g.score.to_numpy(float)
        v = _peak_time(t, y)
        domain_peak_rows.append({"domain": int(domain), "program": program,
                                 "t_star_norm": v,
                                 "t_star_day": 4.0 + 6.0 * v if np.isfinite(v) else np.nan,
                                 "edge": bool(np.isfinite(v) and (v <= 0.05 or v >= 0.95)),
                                 "readout": args.readout,
                                 "state_mode": state_mode,
                                 "n_particles": n_particles})
    pd.DataFrame(domain_peak_rows).to_csv(out / "spac_dense_domain_peaks.csv", index=False)
    pd.DataFrame(domain_peak_rows).to_csv(out / "dense_domain_peaks.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(out / "dense_domain_program_dist.csv", index=False)
    pd.DataFrame(jensen_rows).to_csv(out / "dense_jensen_compare.csv", index=False)
    pd.DataFrame(gene_rows).to_csv(out / "dense_domain_gene_scores.csv", index=False)
    pd.DataFrame(anchor_rows).to_csv(out / "spac_dense_anchor_check.csv", index=False)
    pd.DataFrame(peak_rows).to_csv(out / "spac_dense_program_peaks.csv", index=False)
    pd.DataFrame({"time": t_eval.cpu().numpy(), "state_mode": state_mode,
                  "readout": args.readout,
                  "n_particles": n_particles}).to_csv(out / "spac_dense_times.csv", index=False)
    print(pd.DataFrame(peak_rows).to_string(index=False))
    print(f"outputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
