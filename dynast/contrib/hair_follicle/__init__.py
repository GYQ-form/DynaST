"""Clean, parameterized tutorial & analysis API for 3D hair follicle organogenesis.

Ports the essential data-preparation, Stage-1 VAE, Stage-2 dual Neural ODE,
dense 4D reconstruction, four-wave cascade, and intra-compartmental depth-quintile
conveyor-belt helpers from the discovery pipeline without hard-coded GPU pins,
server paths, or mandatory cryptographic plan-file assertions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import torch

from dynast.models.decoder import ExpressionDecoder
from dynast.models.dynamics import LatentODEFunc
from dynast.models.encoder import FeedForwardEncoder
from dynast.models.flow import VelocityFieldODE
from dynast.train.pretrain import kl_normal
from dynast.utils import get_device, set_seed

DOM = [
    "Bulb_melanocyte",
    "Bulge_melanocyte",
    "DC/DP",
    "Epi-suprabasal",
    "Epidermal_melanocyte",
    "Hairshaft",
    "IRS",
    "Lower_bulge",
    "Lower_fibroblast",
    "Matrix",
    "ORS",
    "Upper_bulge",
    "Upper_fibroblast",
    "mCP",
    "uHF-basal",
    "uHF-supra",
    "Suprabasal_keratinocyte",
    "uHF",
]

ANCHORS = ("S0", "S1", "S2", "S3", "S4")
INTERVALS = [(0.05, 0.15), (0.28, 0.35), (0.52, 0.60), (0.72, 0.80), (0.85, 0.95)]
GAPS = {"G1": (0.15, 0.28), "G2": (0.35, 0.52), "G3": (0.60, 0.72), "G4": (0.80, 0.85)}
DEFAULT_GRID = np.arange(8, 91, dtype=np.float64) / 100.0

WAVES = {
    "I": ["Col17a1", "Gli1", "Wnt10a", "Shh", "Lgr6", "Bmp4", "Sox9", "Lhx2"],
    "II": ["Krt79", "Lgr5", "Foxq1", "Dct", "Tyrp1"],
    "III": ["Gata3", "Krt28", "Krt73", "Krt75", "Krt27", "Tchh", "Krt25", "Krt71"],
    "IV": ["S100a3", "Krtap11-1", "Krtap7-1", "Krtap8-1"],
}

META_COLS = {
    "cell",
    "HF",
    "x",
    "y",
    "z",
    "transformedX",
    "transformedY",
    "transformedZ",
    "Adj_transformedZ",
    "Pseudotime",
    "CellType",
    "Structure",
    "Sample",
    "Group",
}

EDGES = [(i, i + 1) for i in range(4)] + [(i + 1, i) for i in range(4)]


def label_window(pseudotime: float) -> str:
    """Map follicle pseudotime to anchor window (S0-S4), gap (G1-G4), or 'outside'."""
    for idx, (low, high) in enumerate(INTERVALS):
        if low <= pseudotime < high or (idx == 4 and pseudotime == high):
            return ANCHORS[idx]
    for name, (low, high) in GAPS.items():
        if low <= pseudotime < high:
            return name
    return "outside"


def log1p_cp100(values: np.ndarray) -> np.ndarray:
    """Panel-level log(1 + 100 * x / sum(x)) normalization matching the paper."""
    values = np.asarray(values, dtype=np.float32)
    denom = np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(100.0 * values / denom).astype(np.float32)


def prepare_from_table(
    table_path: str | Path,
    *,
    genotypes: Sequence[str] = ("WT", "KO"),
) -> dict[str, Any]:
    """Load a 224-gene count table (.tsv or .tsv.gz) into memory split by S0-S4 / G1-G4.

    Returns a dictionary containing:
      - ``genes``: list of gene symbols
      - ``meta``: per-follicle DataFrame (key, sample, group, HF, pt, window, n_cells)
      - ``follicles``: mapping ``key -> {"counts": uint16, "xyz": float32, "dom": int8, "cell": ndarray}``
    """
    table_path = Path(table_path)
    header = pd.read_csv(table_path, sep="\t", nrows=0)
    genes = [c for c in header.columns if c not in META_COLS and not c.startswith("Unnamed:")]
    usecols = [
        "Sample", "HF", "Group", "Pseudotime", "Structure", "cell",
        "transformedX", "transformedY", "transformedZ", *genes,
    ]
    df = pd.read_csv(table_path, sep="\t", usecols=usecols)
    df = df[df["Group"].isin(genotypes)].copy()
    dom_to_idx = {d: i for i, d in enumerate(DOM)}

    rows = []
    follicles: dict[str, dict[str, np.ndarray]] = {}
    for (sample, hf), part in df.groupby(["Sample", "HF"], sort=True):
        pt = float(part["Pseudotime"].iloc[0])
        group = str(part["Group"].iloc[0])
        win = label_window(pt)
        key = f"{sample}-HF{hf}"
        counts = np.clip(part[genes].to_numpy(dtype=np.float32), 0, 65535).astype(np.uint16)
        xyz = part[["transformedX", "transformedY", "transformedZ"]].to_numpy(dtype=np.float32)
        dom = part["Structure"].map(dom_to_idx).fillna(-1).to_numpy(dtype=np.int8)
        follicles[key] = {
            "counts": counts,
            "xyz": xyz,
            "dom": dom,
            "cell": part["cell"].astype(str).to_numpy(),
        }
        rows.append(
            {
                "key": key,
                "sample": str(sample),
                "group": group,
                "HF": hf,
                "pt": pt,
                "window": win,
                "role": "anchor" if win in ANCHORS else ("hidden" if win in GAPS else "outside"),
                "n_cells": len(part),
                "depth_q98": float(np.quantile(xyz[:, 2], 0.98)),
            }
        )
    meta = pd.DataFrame(rows).sort_values(["group", "pt", "key"]).reset_index(drop=True)
    return {"genes": genes, "meta": meta, "follicles": follicles}


def build_stage1_networks(
    n_genes: int = 224,
    d_latent: int = 32,
    hidden: int = 256,
    device: str | torch.device = "cpu",
) -> tuple[FeedForwardEncoder, ExpressionDecoder]:
    """Instantiate the count-based ZINB-VAE used in hair follicle organogenesis."""
    enc = FeedForwardEncoder(
        n_genes, d_latent, hidden=hidden, depth=2, variational=True,
        count_input=True, use_time_emb=False, use_batch_emb=False,
    ).to(device)
    dec = ExpressionDecoder(
        d_latent, n_genes, hidden=hidden, depth=2, likelihood="ZINB", use_dropout_head=False,
    ).to(device)
    return enc, dec


def build_stage2_fields(
    d_latent: int = 32,
    n_domains: int = 18,
    device: str | torch.device = "cpu",
) -> tuple[LatentODEFunc, VelocityFieldODE]:
    """Instantiate structure-conditioned latent and 3D coordinate velocity fields."""
    latent_ode = LatentODEFunc(
        d_latent, hidden=128, n_freqs=8, use_flow=False, n_domains=n_domains, dom_emb_dim=8,
    ).to(device)
    geom_ode = VelocityFieldODE(
        3, hidden=128, n_freqs=6, n_domains=n_domains, dom_emb_dim=8,
    ).to(device)
    return latent_ode, geom_ode


def _sinkhorn_cost(pred: torch.Tensor, target: torch.Tensor, eps: float = 0.12, iters: int = 12) -> torch.Tensor:
    cost = torch.cdist(pred, target, p=2.0).pow(2) / 35.0
    cost_shift = (cost - cost.min()).clamp_max(50.0)
    log_k = -cost_shift / eps
    n, m = cost.shape
    log_a = -math.log(n)
    log_b = -math.log(m)
    u = torch.zeros(n, device=cost.device, dtype=cost.dtype)
    v = torch.zeros(m, device=cost.device, dtype=cost.dtype)
    for _ in range(iters):
        u = log_a - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
        v = log_b - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)
    pi = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
    return (pi * cost).sum()


def _advance_midpoint(
    latent_ode: LatentODEFunc,
    geom_ode: VelocityFieldODE,
    z: torch.Tensor,
    x: torch.Tensor,
    dom: torch.Tensor,
    t0: float,
    t1: float,
    max_step: float = 0.005,
    n_steps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if n_steps is None:
        n_steps = max(2, int(math.ceil(abs(t1 - t0) / max_step)))
    dt = (t1 - t0) / n_steps
    latent_ode.set_domain(dom)
    geom_ode.set_domain(dom)
    kin = torch.zeros((), device=z.device, dtype=z.dtype)
    t = t0
    for _ in range(n_steps):
        ts = torch.tensor(t, device=z.device, dtype=z.dtype)
        tm = torch.tensor(t + 0.5 * dt, device=z.device, dtype=z.dtype)
        dz1 = latent_ode(ts, z)
        dx1 = geom_ode(ts, x)
        zm = z + 0.5 * dt * dz1
        xm = x + 0.5 * dt * dx1
        dz2 = latent_ode(tm, zm)
        dx2 = geom_ode(tm, xm)
        z = z + dt * dz2
        x = x + dt * dx2
        kin = kin + dx2.pow(2).sum(dim=1).mean() / n_steps
        t += dt
    return z, x, kin


def fit_stage1(
    dataset: dict[str, Any],
    *,
    group: str = "WT",
    epochs: int = 200,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 17,
    device: str | torch.device | None = None,
    out_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Stage 1 ZINB-VAE strictly on S0-S4 anchor follicles."""
    set_seed(seed)
    dev = torch.device(device) if device is not None else get_device()
    meta = dataset["meta"]
    anc = meta[meta["role"] == "anchor"]
    if group != "pooled":
        anc = anc[anc["group"] == group]
    keys = anc["key"].tolist()
    if not keys:
        raise ValueError(f"No anchor follicles found for group={group!r}")

    counts_np = np.concatenate([dataset["follicles"][k]["counts"] for k in keys]).astype(np.float32)
    xyz_np = np.concatenate([dataset["follicles"][k]["xyz"] for k in keys]).astype(np.float32)
    zscale = float(xyz_np[:, 2].std())

    counts = torch.from_numpy(counts_np).to(dev)
    depth = counts.sum(dim=1, keepdim=True)
    ref_depth = float(torch.quantile(depth[depth > 0], 0.5))
    sf = depth.clamp_min(1.0) / ref_depth

    enc, dec = build_stage1_networks(n_genes=counts.shape[1], device=dev)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)
    gen = torch.Generator(device=dev).manual_seed(seed)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(counts), generator=gen, device=dev)
        kl_w = 1e-3 * min(1.0, ep / max(1, min(100, epochs)))
        total_nll = 0.0
        for batch in perm.split(batch_size):
            x_b = counts[batch]
            z, mu, lv = enc(x_b)
            out = dec(z, size_factor=sf[batch])
            nll = dec.loss(out, x_b)
            kl = kl_normal(mu, lv)
            loss = nll + kl_w * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_nll += float(nll.detach()) * len(batch)
        sched.step()
        if verbose and (ep == 1 or ep % max(1, epochs // 4) == 0 or ep == epochs):
            print(f"[HF Stage 1 {group}] epoch {ep:3d}/{epochs}  nll={total_nll/len(counts):.4f}")

    enc.eval()
    dec.eval()
    with torch.no_grad():
        means = torch.cat([enc(b)[1] for b in counts.split(2048)], dim=0)
    pack = {
        "enc": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
        "dec": {k: v.detach().cpu() for k, v in dec.state_dict().items()},
        "center": means.mean(0).detach().cpu(),
        "sd": means.std(0, unbiased=False).clamp_min(1e-5).detach().cpu(),
        "depth": ref_depth,
        "zscale": zscale,
        "keys": keys,
        "family": group,
        "n_genes": counts.shape[1],
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pack, out_path)
    return pack


def load_stage1(path: str | Path, *, device: str | torch.device | None = None, n_genes: int = 224):
    """Load a Stage 1 checkpoint (strict SHA checks disabled for portability)."""
    dev = torch.device(device) if device is not None else get_device()
    pack = torch.load(path, map_location=dev)
    g = int(pack.get("n_genes", n_genes))
    enc, dec = build_stage1_networks(n_genes=g, device=dev)
    enc.load_state_dict(pack["enc"])
    dec.load_state_dict(pack["dec"])
    enc.eval()
    dec.eval()
    pack_dev = dict(pack)
    pack_dev["center"] = pack["center"].to(dev)
    pack_dev["sd"] = pack["sd"].to(dev)
    return pack_dev, enc, dec


def _build_anchor_banks(
    dataset: dict[str, Any],
    group: str,
    pack: dict[str, Any],
    enc: FeedForwardEncoder,
    device: torch.device,
):
    meta = dataset["meta"]
    anc = meta[(meta["role"] == "anchor") & (meta["group"] == group)]
    center, sd, zscale = pack["center"], pack["sd"], float(pack["zscale"])
    banks, ticks, dom_centers = {}, {}, {}
    with torch.no_grad():
        for win in ANCHORS:
            sub = anc[anc["window"] == win]
            keys = sub["key"].tolist()
            ticks[win] = float(sub["pt"].median())
            c_list = [dataset["follicles"][k]["counts"] for k in keys]
            x_list = [dataset["follicles"][k]["xyz"] for k in keys]
            d_list = [dataset["follicles"][k]["dom"] for k in keys]
            counts = torch.from_numpy(np.concatenate(c_list).astype(np.float32)).to(device)
            xyz = torch.from_numpy(np.concatenate(x_list).astype(np.float32)).to(device) / zscale
            dom = torch.from_numpy(np.concatenate(d_list).astype(np.int64)).to(device)
            valid = dom >= 0
            counts, xyz, dom = counts[valid], xyz[valid], dom[valid]
            z = torch.cat([(enc(b)[1] - center) / sd for b in counts.split(2048)], dim=0)
            banks[win] = {"z": z, "xyz": xyz, "dom": dom}
            dc = {}
            for d_id in dom.unique().tolist():
                m = dom == d_id
                dc[int(d_id)] = xyz[m].mean(0)
            dom_centers[win] = dc
    return banks, ticks, dom_centers


def fit_stage2(
    dataset: dict[str, Any],
    stage1_pack: dict[str, Any],
    enc: FeedForwardEncoder,
    *,
    group: str = "WT",
    state_mode: str = "cell",
    condition: str = "on",
    epochs: int = 500,
    lr: float = 1e-3,
    max_particles: int = 1200,
    seed: int = 17,
    device: str | torch.device | None = None,
    out_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Stage 2 bidirectional structure-conditioned dual Neural ODEs."""
    set_seed(seed)
    dev = torch.device(device) if device is not None else get_device()
    enc.eval()
    banks, ticks, _ = _build_anchor_banks(dataset, group, stage1_pack, enc, dev)
    latent_ode, geom_ode = build_stage2_fields(device=dev)
    opt = torch.optim.Adam([*latent_ode.parameters(), *geom_ode.parameters()], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    for ep in range(1, epochs + 1):
        loss_sum = 0.0
        for s_i, t_i in EDGES:
            sw, tw = ANCHORS[s_i], ANCHORS[t_i]
            bs, bt = banks[sw], banks[tw]
            shared = sorted(set(bs["dom"].unique().tolist()) & set(bt["dom"].unique().tolist()))
            if not shared:
                continue
            per_dom = max(8, max_particles // len(shared))
            idx_s, idx_t = [], []
            for d_id in shared:
                ms = torch.where(bs["dom"] == d_id)[0]
                mt = torch.where(bt["dom"] == d_id)[0]
                ns = min(per_dom, len(ms))
                nt = min(per_dom, len(mt))
                idx_s.append(ms[torch.randperm(len(ms), device=dev)[:ns]])
                idx_t.append(mt[torch.randperm(len(mt), device=dev)[:nt]])
            is_ = torch.cat(idx_s)
            it_ = torch.cat(idx_t)

            z0, x0, d0 = bs["z"][is_], bs["xyz"][is_], bs["dom"][is_]
            zt, xt, dt_dom = bt["z"][it_], bt["xyz"][it_], bt["dom"][it_]

            zp, xp, kin = _advance_midpoint(
                latent_ode, geom_ode, z0, x0, d0, ticks[sw], ticks[tw], n_steps=2
            )
            ot_loss = torch.zeros((), device=dev)
            state_loss = torch.zeros((), device=dev)
            geom_loss = torch.zeros((), device=dev)
            n_d = 0
            for d_id in shared:
                mp = d0 == d_id
                mt = dt_dom == d_id
                if mp.sum() < 2 or mt.sum() < 2:
                    continue
                fp = torch.cat([zp[mp], xp[mp]], dim=1)
                ft = torch.cat([zt[mt], xt[mt]], dim=1)
                ot_loss = ot_loss + _sinkhorn_cost(fp, ft, eps=0.12, iters=12)
                state_loss = state_loss + (zp[mp].mean(0) - zt[mt].mean(0)).pow(2).mean()
                geom_loss = geom_loss + (xp[mp].mean(0) - xt[mt].mean(0)).pow(2).mean()
                n_d += 1
            if n_d == 0:
                continue
            loss = (ot_loss / n_d) + 100.0 * (state_loss / n_d) + 200.0 * (geom_loss / n_d) + 1e-3 * kin
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*latent_ode.parameters(), *geom_ode.parameters()], 5.0)
            opt.step()
            loss_sum += float(loss.detach())
        sched.step()
        if verbose and (ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs):
            print(f"[HF Stage 2 {group}/{state_mode}/{condition}] epoch {ep:3d}/{epochs}  loss={loss_sum/len(EDGES):.4f}")

    model_pack = {
        "latent": {k: v.detach().cpu() for k, v in latent_ode.state_dict().items()},
        "geom": {k: v.detach().cpu() for k, v in geom_ode.state_dict().items()},
        "ticks": ticks,
        "group": group,
        "mode": state_mode,
        "condition": condition,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model_pack, out_path)
    return model_pack


@torch.no_grad()
def predict_dense_follicles(
    dataset: dict[str, Any],
    stage1_pack: dict[str, Any],
    enc: FeedForwardEncoder,
    dec: ExpressionDecoder,
    stage2_path_or_pack: str | Path | dict[str, Any],
    *,
    group: str = "WT",
    grid: np.ndarray | None = None,
    cap_per_hf: int = 24,
    seed: int = 17,
    device: str | torch.device | None = None,
) -> ad.AnnData:
    """Reconstruct continuous 4D hair follicle trajectories across ``grid``."""
    dev = torch.device(device) if device is not None else get_device()
    if grid is None:
        grid = DEFAULT_GRID
    model = (
        torch.load(stage2_path_or_pack, map_location=dev)
        if isinstance(stage2_path_or_pack, (str, Path))
        else stage2_path_or_pack
    )
    latent_ode, geom_ode = build_stage2_fields(device=dev)
    latent_ode.load_state_dict(model["latent"])
    geom_ode.load_state_dict(model["geom"])
    latent_ode.eval()
    geom_ode.eval()

    meta = dataset["meta"]
    anc = meta[(meta["role"] == "anchor") & (meta["group"] == group)]
    rng = np.random.default_rng(seed)

    # Sample fixed source particles per anchor window
    src_by_win: dict[str, dict[str, Any]] = {}
    ticks = {}
    center, sd, zscale = stage1_pack["center"].to(dev), stage1_pack["sd"].to(dev), float(stage1_pack["zscale"])
    ref_depth = float(stage1_pack["depth"])

    for win in ANCHORS:
        sub = anc[anc["window"] == win]
        ticks[win] = float(sub["pt"].median())
        c_list, x_list, d_list, hf_list, ms_list = [], [], [], [], []
        for _, row in sub.iterrows():
            arr = dataset["follicles"][row["key"]]
            valid = np.flatnonzero(arr["dom"] >= 0)
            if len(valid) == 0:
                continue
            take = min(cap_per_hf, len(valid))
            sel = np.sort(rng.choice(valid, size=take, replace=False))
            c_list.append(arr["counts"][sel])
            x_list.append(arr["xyz"][sel])
            d_list.append(arr["dom"][sel])
            hf_list.extend([row["key"]] * take)
            ms_list.extend([row["sample"]] * take)
        counts = torch.from_numpy(np.concatenate(c_list).astype(np.float32)).to(dev)
        sf = counts.sum(dim=1, keepdim=True).clamp_min(1.0) / ref_depth
        z = torch.cat([(enc(b)[1] - center) / sd for b in counts.split(2048)], dim=0)
        xyz = torch.from_numpy(np.concatenate(x_list).astype(np.float32)).to(dev) / zscale
        dom = torch.from_numpy(np.concatenate(d_list).astype(np.int64)).to(dev)
        src_by_win[win] = {
            "z": z, "xyz": xyz, "dom": dom, "sf": sf,
            "hf": np.asarray(hf_list, dtype=str),
            "mouse": np.asarray(ms_list, dtype=str),
        }

    # Integrate each frame from the nearest anchor window
    tick_arr = np.asarray([ticks[w] for w in ANCHORS], dtype=np.float64)
    X_rows, log_rows, xyz_rows, obs_parts = [], [], [], []
    for f_idx, t_val in enumerate(grid):
        oi = int(np.argmin(np.abs(tick_arr - t_val)))
        win = ANCHORS[oi]
        src = src_by_win[win]
        z_t, x_t, _ = _advance_midpoint(
            latent_ode, geom_ode, src["z"], src["xyz"], src["dom"],
            ticks[win], float(t_val), max_step=0.005,
        )
        z_raw = z_t * sd + center
        preds = []
        for s in range(0, len(z_raw), 2048):
            e = min(s + 2048, len(z_raw))
            preds.append(dec.mean(dec(z_raw[s:e], size_factor=src["sf"][s:e])).detach().cpu().numpy())
        expr = np.concatenate(preds, axis=0).astype(np.float32)
        X_rows.append(expr)
        log_rows.append(log1p_cp100(expr))
        xyz_rows.append((x_t.detach().cpu().numpy() * zscale).astype(np.float32))
        dom_names = np.asarray([DOM[i] for i in src["dom"].detach().cpu().numpy()], dtype=object)
        obs_parts.append(
            pd.DataFrame(
                {
                    "pt": np.full(len(expr), float(t_val), dtype=np.float32),
                    "frame": np.full(len(expr), f_idx, dtype=np.int32),
                    "source_hf": src["hf"],
                    "source_mouse": src["mouse"],
                    "structure": dom_names,
                    "origin_anchor": np.full(len(expr), win, dtype=object),
                    "group": np.full(len(expr), group, dtype=object),
                }
            )
        )
    obs = pd.concat(obs_parts, ignore_index=True)
    adata = ad.AnnData(
        X=np.concatenate(X_rows, axis=0),
        obs=obs,
        var=pd.DataFrame(index=dataset["genes"]),
        layers={"log1p_cp100": np.concatenate(log_rows, axis=0)},
    )
    adata.obsm["spatial_um"] = np.concatenate(xyz_rows, axis=0)
    return adata


def compute_wave_cascade(
    adata: ad.AnnData,
    *,
    waves: dict[str, list[str]] | None = None,
    smooth_bw: float = 0.032,
) -> pd.DataFrame:
    """Compute follicle-balanced 83-frame mean log1p CP100 expression per gene."""
    expr = adata.layers["log1p_cp100"] if "log1p_cp100" in adata.layers else log1p_cp100(adata.X)
    genes = list(adata.var_names)
    pts = np.sort(adata.obs["pt"].unique())
    mat = np.zeros((len(genes), len(pts)), dtype=np.float32)
    pt_vals = adata.obs["pt"].to_numpy()
    for j, t in enumerate(pts):
        mask = pt_vals == t
        mat[:, j] = expr[mask].mean(axis=0)
    if smooth_bw > 0 and len(pts) > 3:
        dist = pts[:, None] - pts[None, :]
        W = np.exp(-0.5 * (dist / smooth_bw) ** 2)
        W = W / W.sum(axis=1, keepdims=True)
        mat = mat @ W.T
    df = pd.DataFrame(mat, index=genes, columns=[f"{t:.2f}" for t in pts])
    if waves is not None:
        ordered = [g for w in ("I", "II", "III", "IV") for g in waves.get(w, []) if g in df.index]
        df = df.loc[ordered]
    return df


def compute_intracompartment_depth_quintile_profiles(
    adata_or_frames: ad.AnnData | Sequence[dict[str, Any]],
    *,
    structures: Sequence[str] = ("Upper_bulge", "IRS", "Matrix"),
    genes: Sequence[str] = (
        "Col17a1", "Krt15", "Tgfb1", "Lhx2", "Ptn", "Aqp3",
        "Gata3", "Ccnd2", "Krt28", "Krt27", "Krt71", "Tchh",
        "Shh", "Rrm2", "Dmkn",
    ),
    min_cells: int = 10,
    source_label: str = "dynast",
) -> pd.DataFrame:
    """Compute mouse-balanced Q1 (shallowest 0-20%) to Q5 (deepest 80-100%) depth profiles.

    Reproduces the intra-compartmental 3D differentiation conveyor-belt table
    (``intracompartment_depth_quintile_profiles.tsv``) used in Figure 5f.
    """
    rows = []
    if isinstance(adata_or_frames, ad.AnnData):
        ad_sub = adata_or_frames
        expr_all = ad_sub.layers["log1p_cp100"] if "log1p_cp100" in ad_sub.layers else log1p_cp100(ad_sub.X)
        gene_pos = {g: i for i, g in enumerate(ad_sub.var_names)}
        keep_genes = [g for g in genes if g in gene_pos]
        g_idx = [gene_pos[g] for g in keep_genes]
        z_all = ad_sub.obsm["spatial_um"][:, 2]
        df_meta = ad_sub.obs[["source_hf", "source_mouse", "structure", "pt"]].copy()
        df_meta["z"] = z_all
        df_meta = df_meta[df_meta["structure"].isin(structures)]

        for (struct, hf, mouse, _pt), part in df_meta.groupby(["structure", "source_hf", "source_mouse", "pt"], sort=False):
            if len(part) < min_cells:
                continue
            idx = part.index.to_numpy()
            ranks = pd.Series(part["z"].to_numpy()).rank(method="average", pct=True).to_numpy()
            qbin = np.clip((ranks * 5.0).astype(int), 0, 4)
            sub_expr = expr_all[idx][:, g_idx]
            for q in range(5):
                mq = qbin == q
                if not np.any(mq):
                    continue
                vals = sub_expr[mq].mean(axis=0)
                for j, g in enumerate(keep_genes):
                    rows.append((mouse, hf, struct, q, g, float(vals[j])))
    else:
        for rec in adata_or_frames:
            struct_arr = np.asarray(rec["structure"])
            gene_pos = {g: i for i, g in enumerate(rec["genes"])}
            keep_genes = [g for g in genes if g in gene_pos]
            g_idx = [gene_pos[g] for g in keep_genes]
            expr_all = log1p_cp100(rec["counts"])
            z_all = np.asarray(rec["xyz"])[:, 2]
            for struct in structures:
                mask = struct_arr == struct
                if mask.sum() < min_cells:
                    continue
                ranks = pd.Series(z_all[mask]).rank(method="average", pct=True).to_numpy()
                qbin = np.clip((ranks * 5.0).astype(int), 0, 4)
                sub_expr = expr_all[mask][:, g_idx]
                for q in range(5):
                    mq = qbin == q
                    if not np.any(mq):
                        continue
                    vals = sub_expr[mq].mean(axis=0)
                    for j, g in enumerate(keep_genes):
                        rows.append((rec["mouse"], rec["hf"], struct, q, g, float(vals[j])))

    if not rows:
        return pd.DataFrame(columns=["source", "structure", "quintile", "depth_center", "gene", "mean_expr", "sem_mouse"])
    raw_df = pd.DataFrame(rows, columns=["mouse", "hf", "structure", "quintile", "gene", "expr"])
    # Hierarchical aggregation: cell -> follicle -> mouse -> equal-mouse mean
    hf_df = raw_df.groupby(["mouse", "hf", "structure", "quintile", "gene"], as_index=False)["expr"].mean()
    ms_df = hf_df.groupby(["mouse", "structure", "quintile", "gene"], as_index=False)["expr"].mean()
    out = ms_df.groupby(["structure", "quintile", "gene"], as_index=False)["expr"].agg(
        mean_expr="mean", sem_mouse="sem"
    )
    out.insert(0, "source", source_label)
    out.insert(3, "depth_center", out["quintile"].map(lambda q: 0.1 + 0.2 * q))
    out["sem_mouse"] = out["sem_mouse"].fillna(0.0)
    return out.sort_values(["structure", "gene", "quintile"]).reset_index(drop=True)


def temporal_centroid(values: np.ndarray, times: np.ndarray) -> float:
    """Compute baseline-subtracted temporal center of mass (tCoM)."""
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    w = values - np.nanmin(values)
    total = float(np.nansum(w))
    if total <= 1e-12:
        return float(np.nanmean(times))
    return float(np.nansum(times * w) / total)


__all__ = [
    "DOM", "ANCHORS", "INTERVALS", "GAPS", "DEFAULT_GRID", "WAVES",
    "label_window", "log1p_cp100", "prepare_from_table",
    "build_stage1_networks", "build_stage2_fields",
    "fit_stage1", "load_stage1", "fit_stage2", "predict_dense_follicles",
    "compute_wave_cascade", "compute_intracompartment_depth_quintile_profiles",
    "temporal_centroid",
]
