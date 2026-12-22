"""Leave-One-Timepoint-Out (LOTO) spatial and transcriptional benchmark evaluation.

Evaluates held-out temporal interpolation and extrapolation accuracy across both
single-cell gene expression distributions and 2D/3D tissue geometry against a
correspondence-free piecewise-linear domain baseline.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch

from ..data.graph import build_neighbor_idx
from ..losses.distribution import mmd_rbf, sinkhorn_ot, sliced_wasserstein
from ..losses.spatial import (
    align_and_filter_coords,
    bin_to_grid,
    fgw_distance,
    spatial_pcc,
    spatial_ssim,
    svg_jaccard,
    svg_set,
    domain_correlation,
    morans_i_correlation,
    gearys_c_correlation,
    per_gene_morans_i,
)
from ..models.flow import make_pcw_position, predict_coords
from ..train.train_dynamics import aggregate_domains, predict_state
from ..utils.expression import normalize_log1p


def _to_t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def _pearson_rows(a, b):
    """Mean row-wise Pearson correlation for two [N,G] arrays/tensors."""
    a = np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, dtype=float)
    b = np.asarray(b.detach().cpu() if torch.is_tensor(b) else b, dtype=float)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = denom > 1e-12
    if not ok.any():
        return float("nan")
    return float(((a[ok] * b[ok]).sum(axis=1) / denom[ok]).mean())


def _pearson_cols(a, b):
    """Mean gene-wise Pearson correlation for two [N,G] arrays/tensors."""
    a = np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, dtype=float)
    b = np.asarray(b.detach().cpu() if torch.is_tensor(b) else b, dtype=float)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    ok = denom > 1e-12
    if not ok.any():
        return float("nan")
    return float(((a[:, ok] * b[:, ok]).sum(axis=0) / denom[ok]).mean())


def _binary_zero_metrics(score_zero, true_zero):
    """Binary metrics for predicting whether expression is zero.

    ``score_zero`` is a continuous score where larger means more likely zero.
    """
    s = np.asarray(score_zero, dtype=float).reshape(-1)
    y = np.asarray(true_zero, dtype=bool).reshape(-1)
    pred = s >= 0.5
    tp = float(np.logical_and(pred, y).sum())
    tn = float(np.logical_and(~pred, ~y).sum())
    fp = float(np.logical_and(pred, ~y).sum())
    fn = float(np.logical_and(~pred, y).sum())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(s), dtype=float)
    n_pos = float(y.sum())
    n_neg = float((~y).sum())
    if n_pos == 0 or n_neg == 0:
        auroc = float("nan")
    else:
        rank_sum_pos = ranks[y].sum()
        auroc = float((rank_sum_pos - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))
    return {
        "zero_accuracy": float(acc),
        "zero_precision": float(precision),
        "zero_recall": float(recall),
        "zero_f1": float(f1),
        "zero_auroc": auroc,
        "zero_rate_true": float(y.mean()),
        "zero_rate_pred": float(pred.mean()),
    }


@torch.no_grad()
def evaluate_stage1_reconstruction(graphs, encoder, decoder, *, target_idx,
                                   device="cuda", eval_space="auto",
                                   scale_pred_expr=False):
    """Evaluate standalone Stage 1 encoder-decoder reconstruction fidelity on a target snapshot.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        Collection of spatial snapshot containers including ``target_idx``.
    encoder : torch.nn.Module
        Trained Stage 1 encoder.
    decoder : dynast.models.decoder.ExpressionDecoder
        Trained Stage 1 generative expression decoder.
    target_idx : int
        Snapshot index ``t_idx`` on which reconstruction accuracy is measured.
    device : str or torch.device, default="cuda"
        Compute device used for forward inference.
    eval_space : {"auto", "counts", "log1p_counts", "feat"}, default="auto"
        Expression space in which Pearson correlations and MSE are evaluated
        (``"auto"`` selects ``"counts"`` for count-input decoders and ``"feat"`` otherwise).
    scale_pred_expr : bool, default=False
        If ``True``, min-max normalize nonzero predicted values per gene onto ``[0.1, 1.1]``.

    Returns
    -------
    dict[str, Any]
        Dictionary reporting ``pearson_cell_mean``, ``pearson_gene_mean``,
        ``pearson_overall``, ``mse``, and zero-inflation classification metrics
        (``zero_accuracy``, ``zero_precision``, ``zero_recall``, ``zero_f1``, ``zero_auroc``).
    """
    g_by_idx = {g.t_idx: g.to(device) for g in graphs}
    g = g_by_idx[target_idx]
    encoder.eval()
    decoder.eval()
    z, _, _ = encoder(g.feat, g.coords, g.knn_idx, t_idx=g.t_idx)
    size_factor = g.size_factor if getattr(encoder, "count_input", False) else None
    out = decoder(z, size_factor=size_factor, b_idx=g.t_idx)
    x_hat = decoder.expected(out)
    if scale_pred_expr:
        x_hat = _scale_per_gene(x_hat)

    if eval_space == "auto":
        eval_space = "counts" if getattr(encoder, "count_input", False) else "feat"
    if eval_space == "feat":
        pred = x_hat
        true = g.feat
    elif eval_space == "log1p_counts":
        pred = torch.log1p(torch.clamp(x_hat, min=0))
        true = torch.log1p(torch.clamp(g.expr, min=0))
    elif eval_space == "counts":
        pred = x_hat
        true = g.expr
    else:
        raise ValueError(f"unknown eval_space {eval_space}")

    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    if pred_np.std() < 1e-12 or true_np.std() < 1e-12:
        overall = float("nan")
    else:
        overall = float(np.corrcoef(pred_np.ravel(), true_np.ravel())[0, 1])
    mse = float(np.mean((pred_np - true_np) ** 2))
    if "pi_logit" in out:
        zero_score = torch.sigmoid(out["pi_logit"]).detach().cpu().numpy()
    elif "dropout_logits" in out:
        zero_score = torch.sigmoid(out["dropout_logits"]).detach().cpu().numpy()
    else:
        zero_score = (x_hat.detach().cpu().numpy() <= 1e-8).astype(float)
    zero_metrics = _binary_zero_metrics(
        zero_score, (g.expr.detach().cpu().numpy() <= 1e-8))

    metrics = {
        "target_idx": int(target_idx),
        "eval_space": eval_space,
        "pearson_cell_mean": _pearson_rows(pred_np, true_np),
        "pearson_gene_mean": _pearson_cols(pred_np, true_np),
        "pearson_overall": overall,
        "mse": mse,
    }
    metrics.update(zero_metrics)
    return metrics


def energy_distance(x, y):
    r"""Compute the empirical two-sample energy distance between two feature clouds.

    Evaluates :math:`2\,\mathbb{E}\lVert \mathbf{X} - \mathbf{Y} \rVert_2 - \mathbb{E}\lVert \mathbf{X} - \mathbf{X}' \rVert_2 - \mathbb{E}\lVert \mathbf{Y} - \mathbf{Y}' \rVert_2`.

    Parameters
    ----------
    x : torch.Tensor
        First point or expression cloud of shape ``(N, D)``.
    y : torch.Tensor
        Second point or expression cloud of shape ``(M, D)``.

    Returns
    -------
    float
        Scalar empirical energy distance (non-negative up to finite-sample diagonal bias).
    """
    def md(a, b):
        return torch.cdist(a, b).mean()
    return (2 * md(x, y) - md(x, x) - md(y, y)).item()


def _interp_latent(latent, g_by_idx, visible_idx, n_domains, tp, target_idx):
    """Per-domain, per-dim linear interpolation of the latent state to t*."""
    z_states_vis = np.stack([
        aggregate_domains(latent[i], g_by_idx[i].domain, n_domains).cpu().numpy()
        for i in visible_idx
    ])  # [Tvis, n_domains, d]
    t_vis = tp[visible_idx]
    t_target = tp[target_idx]
    z_lin = np.empty_like(z_states_vis[0])
    for g in range(n_domains):
        for c in range(z_states_vis.shape[2]):
            z_lin[g, c] = np.interp(t_target, t_vis, z_states_vis[:, g, c])
    return z_lin


def _domain_mean_profile(expr, domain, n_domains):
    """Per-domain mean expression profile [n_domains, G] (numpy)."""
    e = np.asarray(expr.detach().cpu() if torch.is_tensor(expr) else expr)
    d = np.asarray(domain.detach().cpu() if torch.is_tensor(domain) else domain)
    G = e.shape[1]
    out = np.full((n_domains, G), np.nan)
    for g in range(n_domains):
        m = d == g
        if m.any():
            out[g] = e[m].mean(0)
    return out


def _scale_per_gene(x_hat: torch.Tensor) -> torch.Tensor:
    """Per-gene scale: nonzero values normalized to [0,1], min += 0.1 for sparsity.

    For each gene: (1) find nonzero values, (2) normalize them to [0,1],
    (3) add 0.1 to the min nonzero to separate expressed from non-expressed.
    Zeros stay zero. This replaces the zero-mask post-processing.
    """
    x = x_hat.detach().cpu().numpy().copy()
    for g in range(x.shape[1]):
        col = x[:, g]
        nonzero_mask = col > 0
        if not nonzero_mask.any():
            continue
        nz = col[nonzero_mask]
        min_nz, max_nz = nz.min(), nz.max()
        if max_nz - min_nz < 1e-8:
            # constant nonzero -> set all to 0.1 (expressed)
            col[nonzero_mask] = 0.1
        else:
            # normalize to [0,1], then shift min to 0.1
            nz_scaled = (nz - min_nz) / (max_nz - min_nz)
            nz_scaled += 0.1
            col[nonzero_mask] = nz_scaled
        x[:, g] = col
    return torch.as_tensor(x, dtype=x_hat.dtype, device=x_hat.device)


def _align_pred_zero_fraction(x_hat: torch.Tensor, g_by_idx, visible_idx, tp,
                              target_idx, use_raw_counts=False) -> torch.Tensor:
    """Post-process model predictions so per-gene zero rates match the target.

    For each gene, estimate the zero fraction at the held-out time by linear
    interpolation of the visible time points' empirical zero fractions, then
    zero the lowest predicted fraction of values for that gene. We use a strict
    ``<`` comparison against the quantile threshold so tied values do not all
    collapse to zero.
    """
    t_vis = np.asarray(tp[visible_idx], dtype=float)
    t_target = float(tp[target_idx])
    key = "expr" if use_raw_counts else "feat"
    zero_vis = np.stack([
        (np.asarray(getattr(g_by_idx[i], key).detach().cpu()
                    if torch.is_tensor(getattr(g_by_idx[i], key))
                    else getattr(g_by_idx[i], key)) <= 1e-8).mean(axis=0)
        for i in visible_idx
    ])  # [Tvis, G]
    if zero_vis.shape[0] == 1:
        zero_target = zero_vis[0]
    else:
        zero_target = np.array([
            np.interp(t_target, t_vis, zero_vis[:, g])
            for g in range(zero_vis.shape[1])
        ], dtype=float)
    x = x_hat.detach().cpu().numpy().copy()
    for g, q in enumerate(zero_target):
        if not np.isfinite(q) or q <= 0:
            continue
        q = float(np.clip(q, 0.0, 1.0))
        col = x[:, g]
        thr = np.quantile(col, q)
        col[col < thr] = 0.0
        x[:, g] = col
    return torch.as_tensor(x, dtype=x_hat.dtype, device=x_hat.device)


def _interp_expr_profile(g_by_idx, visible_idx, n_domains, tp, target_idx,
                         use_raw_counts=False):
    """Observation-only expression baseline: per-domain mean profile linearly
    interpolated across visible times to t* -> [n_domains, G].

    No model decoder is involved (the decoder is part of the model under test);
    this is the fair "linear interpolation of the observed expression" baseline.
    With no cross-time cell correspondence, the per-domain mean profile is the
    natural interpolation target (mirrors the per-domain centroid baseline).
    Uses normalized feat (log1p) so it matches the decoder's output scale.
    """
    key = "expr" if use_raw_counts else "feat"
    profiles = np.stack([
        _domain_mean_profile(getattr(g_by_idx[i], key), g_by_idx[i].domain,
                             n_domains)
        for i in visible_idx
    ])  # [Tvis, n_domains, G] (NaN rows for domains absent at a visible time)
    return _interp_domain_stack(profiles, tp[visible_idx], tp[target_idx])


def _interp_lognorm_expr_profile(g_by_idx, visible_idx, n_domains, tp,
                                 target_idx, target_sum=1e4):
    """Interpolate observed domain profiles in log-normalized count space."""
    profiles = np.stack([
        _domain_mean_profile(
            normalize_log1p(g_by_idx[i].expr.detach().cpu().numpy(), target_sum),
            g_by_idx[i].domain, n_domains)
        for i in visible_idx
    ])
    return _interp_domain_stack(profiles, tp[visible_idx], tp[target_idx])


def _domain_expr_corr(x_pred, dom_pred, x_true, dom_true, n_domains):
    """Mean per-domain Pearson corr of predicted vs true mean expression profile.

    Correspondence-free real-data sanity check : for each domain
    present in BOTH clouds, correlate the two mean profiles across genes, then
    average over domains. Returns {per_domain, mean}.
    """
    pp = _domain_mean_profile(x_pred, dom_pred, n_domains)
    pt = _domain_mean_profile(x_true, dom_true, n_domains)
    per = {}
    for g in range(n_domains):
        if np.isnan(pp[g]).any() or np.isnan(pt[g]).any():
            continue
        if pp[g].std() < 1e-8 or pt[g].std() < 1e-8:
            continue
        per[g] = float(np.corrcoef(pp[g], pt[g])[0, 1])
    mean = float(np.mean(list(per.values()))) if per else float("nan")
    return {"per_domain": per, "mean": mean}


def _domain_centroids(coords, domain, n_domains):
    """Per-domain coordinate centroid [n_domains, C] (numpy)."""
    coords = np.asarray(coords)
    domain = np.asarray(domain)
    C = coords.shape[1]
    out = np.zeros((n_domains, C))
    for g in range(n_domains):
        m = domain == g
        if m.any():
            out[g] = coords[m].mean(0)
    return out


def _domain_centroids_nan(coords, domain, n_domains):
    """Like _domain_centroids but absent-domain rows are NaN (for interpolation,
    so a domain missing at a visible time is dropped rather than read as 0)."""
    out = _domain_centroids(coords, domain, n_domains)
    present = np.zeros(n_domains, dtype=bool)
    d = np.asarray(domain)
    for g in range(n_domains):
        present[g] = (d == g).any()
    out[~present] = np.nan
    return out


def _centroid_err(coords_pred, dom_pred, coords_true, dom_true, n_domains):
    """Normalized per-domain centroid distance between two clouds."""
    cp = _domain_centroids(coords_pred, dom_pred, n_domains)
    ct = _domain_centroids(coords_true, dom_true, n_domains)
    num = np.linalg.norm(cp - ct, axis=1).mean()
    denom = np.linalg.norm(ct - ct.mean(0, keepdims=True), axis=1).mean() + 1e-8
    return float(num / denom)


def _interp_domain_stack(stack, t_vis, t_target):
    """Per-domain linear interpolation of a [Tvis, n_domains, K] stack to t*.

    Domains absent at a visible time carry NaN rows (whole row); they are
    dropped before interpolating that domain. Clamps to the nearest endpoint
    when t* falls outside the visible range (matching ``np.interp``), so the
    extrapolation case freezes at the last visible value.
    """
    t_vis = np.asarray(t_vis, dtype=float)
    Tvis, n_dom, K = stack.shape
    out = np.zeros((n_dom, K), dtype=float)
    for g in range(n_dom):
        block = stack[:, g, :]                       # [Tvis, K]
        present = ~np.isnan(block).any(axis=1)
        tv, bv = t_vis[present], block[present]
        if len(tv) == 0:
            continue
        if len(tv) == 1 or t_target <= tv[0]:
            out[g] = bv[0]
        elif t_target >= tv[-1]:
            out[g] = bv[-1]
        else:
            j = int(np.searchsorted(tv, t_target))   # tv[j-1] < t* <= tv[j]
            w = (t_target - tv[j - 1]) / (tv[j] - tv[j - 1])
            out[g] = (1 - w) * bv[j - 1] + w * bv[j]
    return out


def _scale_to_bbox(X, bbox_min, bbox_max):
    """Affine per-axis rescale of cloud ``X`` so its bbox matches the target.

    Maps each axis' [min, max] of ``X`` onto [bbox_min, bbox_max] (degenerate
    axes are left at bbox_min). Used as the interp shape constraint: the
    predicted cloud is forced into a bbox linearly interpolated from the
    bracketing visible slices.
    """
    X = np.asarray(X, dtype=float)
    cur_min, cur_max = X.min(0), X.max(0)
    span = cur_max - cur_min
    span = np.where(span < 1e-8, 1.0, span)
    return (X - cur_min) / span * (np.asarray(bbox_max) - np.asarray(bbox_min)) \
        + np.asarray(bbox_min)


def _spatial_metric_block(x_hat, x_true, X_pred, X_true, *, n_bins, fgw_alpha,
                          svg_topk, k_knn, domains=None, n_domains=None,
                          domains_true=None, target_idx=0,
                          return_per_gene=False, return_lists=False):
    """Compute the path-B spatial metric block for one predicted cloud.

    With ``return_per_gene`` the block also carries a ``_per_gene`` dict of the
    per-gene spatial PCC/SSIM arrays (the same per-gene vectors whose means are
    the reported ``spatial_pcc``/``spatial_ssim``). The caller pops it before
    JSON serialization (it is [G]-long, not a scalar).

    With ``return_lists`` the block also carries ``_lists`` dict with:
      - svg_pred / svg_true: index sets of SVG genes
      - morans_i_pred / morans_i_true: per-gene Moran's I values [G]
      - domain_markers: dict mapping domain_id -> top marker gene indices
    """
    xh = x_hat.detach().cpu().numpy()
    xt = x_true.detach().cpu().numpy()
    Xp = X_pred.detach().cpu().numpy()
    Xt = X_true.detach().cpu().numpy()

    # Filter spatial outliers before gridding (design fix: extreme outliers
    # explode bounds → main cloud squeezed into few bins, and offset centroids
    # make grids barely overlap). Outlier filtering at q=0.998 (drop the most
    # extreme 0.2%). Centroid alignment is available but OFF by default: the
    # residual-anchored model already pins the predicted centroid onto the
    # baseline, so its pred/true centroid offset is tiny and IS a real geometric
    # error worth measuring rather than normalizing away. For models with large
    # genuine centroid drift (e.g. coordinate-flow overshoot), pass
    # align_centroid=True so shape similarity is not masked by the offset.
    (Xp_filt, Xt_filt), bounds, (mask_p, mask_t) = align_and_filter_coords(
        Xp, Xt, outlier_quantile=0.998, align_centroid=False)
    xh_filt = xh[mask_p]
    xt_filt = xt[mask_t]

    pred_grid = bin_to_grid(xh_filt, Xp_filt, n_bins, bounds)
    true_grid = bin_to_grid(xt_filt, Xt_filt, n_bins, bounds)
    pcc_pg, pcc = spatial_pcc(pred_grid, true_grid)
    ssim_pg, ssim = spatial_ssim(pred_grid, true_grid)

    # SVG sets: each cloud uses its OWN knn graph on its OWN coords (ORIGINAL,
    # not aligned — SVG ranking should reflect the cloud's intrinsic structure).
    knn_pred = build_neighbor_idx(Xp, k_knn).to(x_hat.device)
    knn_true = build_neighbor_idx(Xt, k_knn).to(x_true.device)
    s_pred = svg_set(x_hat, knn_pred, k_top=svg_topk)
    s_true = svg_set(x_true, knn_true, k_top=svg_topk)

    # Compute Moran's I for correlation metric
    mi_pred = per_gene_morans_i(x_hat, knn_pred)
    mi_true = per_gene_morans_i(x_true, knn_true)
    morans_i_corr = morans_i_correlation(x_hat, x_true, knn_pred, knn_true)
    gearys_c_corr = gearys_c_correlation(x_hat, x_true, knn_pred, knn_true)

    # Domain correlation (if domains provided)
    domain_corr = 0.0
    if domains is not None and n_domains is not None:
        domain_corr = domain_correlation(x_hat, x_true, domains, n_domains,
                                         domains_true=domains_true)

    block = {
        "fgw": float(fgw_distance(x_hat, x_true, X_pred, X_true,
                                  alpha=fgw_alpha, n_cap=800, seed=target_idx)),
        "spatial_pcc": float(pcc),
        "spatial_ssim": float(ssim),
        "domain_corr": float(domain_corr),
        "svg_jaccard": svg_jaccard(s_pred, s_true),
        "morans_i_corr": morans_i_corr,
        "gearys_c_corr": gearys_c_corr,
    }
    if return_per_gene:
        block["_per_gene"] = {
            "spatial_pcc": np.asarray(pcc_pg, dtype=float),
            "spatial_ssim": np.asarray(ssim_pg, dtype=float),
        }
    if return_lists:
        # Compute domain markers from TRUE expression (xt) with TRUE domain
        # labels: markers are a property of the ground-truth held-out slice,
        # used downstream to pick genes for visualization.
        domain_markers = {}
        dom_for_markers = domains_true if domains_true is not None else domains
        if dom_for_markers is not None and n_domains is not None:
            import torch
            xt_np = xt if isinstance(xt, np.ndarray) else xt
            dom_np = (dom_for_markers.cpu().numpy()
                      if torch.is_tensor(dom_for_markers) else dom_for_markers)
            for d in range(n_domains):
                mask = (dom_np == d)
                if mask.sum() == 0:
                    continue
                in_mean = xt_np[mask].mean(axis=0) + 1e-8
                out_mean = xt_np[~mask].mean(axis=0) + 1e-8
                fc = in_mean / out_mean
                top_idx = np.argsort(-fc)[:50]  # top 50 markers per domain
                domain_markers[int(d)] = [int(i) for i in top_idx]

        block["_lists"] = {
            "svg_pred": sorted(s_pred),
            "svg_true": sorted(s_true),
            "morans_i_pred": mi_pred.detach().cpu().numpy(),
            "morans_i_true": mi_true.detach().cpu().numpy(),
            "domain_markers": domain_markers,
        }
    return block


def evaluate_loto(graphs, encoder, decoder, odefunc, flowfunc=None, *, target_idx,
                  n_domains, time_points, device="cuda", phi_fn=None, z_star=None,
                  n_bins=16, fgw_alpha=0.5, svg_topk=None, k_knn=12,
                  anchor=True, use_bbox=True, use_zero_acc=False,
                  anchor_state=None, anchor_geom=None,
                  spatial_scaling=None,
                  scale_pred_expr=False,
                  align_pred_zero_fraction=False,
                  eval_clean_target=False,
                  return_arrays=False, state_mode="domain", domain_ot=None):
    r"""Evaluate held-out Leave-One-Timepoint-Out (LOTO) 4D prediction against an observation-only linear baseline.

    Integrates the trained Stage 2 Neural ODEs from visible snapshots to the withheld
    snapshot ``target_idx`` and computes distributional, spatial-grid, and structural
    preservation metrics (Sinkhorn OT, sliced Wasserstein, MMD, energy distance,
    voxelized PCC/SSIM, Fused Gromov-Wasserstein distance, Moran's :math:`I` /
    Geary's :math:`C` spatial autocorrelation, spatially variable gene Jaccard
    overlap, and per-domain profile correlation) alongside a matched linear
    interpolation/extrapolation baseline.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        All ``T`` spatial snapshot graphs (both visible snapshots and ``target_idx``).
    encoder : torch.nn.Module
        Trained Stage 1 encoder.
    decoder : dynast.models.decoder.ExpressionDecoder
        Trained Stage 1 expression decoder.
    odefunc : dynast.models.dynamics.LatentODEFunc
        Trained Stage 2 latent transcriptional Neural ODE.
    flowfunc : dynast.models.flow.VelocityFieldODE, optional
        Trained Stage 2 2D/3D coordinate-flow Neural ODE; when provided, activates
        full 4D spatial-and-expression evaluation.
    target_idx : int
        Integer index ``0 .. T - 1`` of the withheld snapshot :math:`t^*` being evaluated
        (all other snapshots in ``graphs`` are treated as visible origins).
    n_domains : int
        Total number of anatomical domains across the dataset.
    time_points : Sequence[float] or numpy.ndarray
        Physical developmental timestamps of length ``T``.
    device : str or torch.device, default="cuda"
        Compute device for ODE integration and metric evaluation.
    phi_fn : Callable[[torch.Tensor], torch.Tensor], optional
        Optional continuous context callback passed to ``odefunc``.
    z_star : numpy.ndarray or torch.Tensor, optional
        Optional ground-truth synthetic latent trajectory ``(T, n_domains, d_true)``
        for simulation procrustes/subspace diagnostics.
    n_bins : int, default=16
        Spatial voxel/pixel grid resolution per axis for gridded spatial PCC and SSIM.
    fgw_alpha : float, default=0.5
        Trade-off weight :math:`\alpha \in [0, 1]` between feature similarity and
        intra-cloud structural geometry in Fused Gromov-Wasserstein distance.
    svg_topk : int, optional
        Number of top spatially variable genes ranked by Moran's :math:`I` used to
        compute SVG Jaccard overlap (defaults to ``max(10, G // 5)`` when ``None``).
    k_knn : int, default=12
        Spatial nearest-neighbor count :math:`k` for Moran's :math:`I` and Geary's :math:`C`.
    anchor : bool, default=True
        Default residual-anchoring flag used when ``anchor_state`` or ``anchor_geom`` is ``None``.
    use_bbox : bool, default=True
        When ``True`` and ``target_idx`` lies strictly between visible timestamps
        (interpolation), align predicted and baseline bounding boxes to linearly
        interpolated visible spatial bounds for matched-scale comparison.
    use_zero_acc : bool, default=False
        If ``True``, include exact or domain-level zero-pattern agreement ``zero_acc``.
    anchor_state : bool, optional
        Whether ``odefunc`` was trained with piecewise-linear domain-latent anchoring;
        inherits ``anchor`` when ``None``.
    anchor_geom : bool, optional
        Whether ``flowfunc`` was trained with piecewise-linear domain-centroid anchoring;
        inherits ``anchor`` when ``None``.
    spatial_scaling : Sequence[dict[str, numpy.ndarray]], optional
        Per-snapshot inverse normalization metadata (``{"mins", "ranges"}``) from
        :func:`~dynast.data.real.normalize_coordinates` used to evaluate spatial
        metrics in physical tissue units (e.g., micrometers).
    scale_pred_expr : bool, default=False
        If ``True``, min-max scale predicted nonzero expression values per gene.
    align_pred_zero_fraction : bool, default=False
        If ``True``, threshold each predicted gene column at the quantile matching
        linearly interpolated visible zero fractions.
    eval_clean_target : bool, default=False
        If ``True`` and ``g_t.mu_clean`` is available (synthetic benchmarks), compare
        predicted expected rates directly against noise-free ground-truth ZINB rates.
    return_arrays : bool, default=False
        If ``True``, attach raw NumPy prediction, truth, and linear-baseline arrays
        under ``out["_arrays"]`` for downstream visualization or ``.h5ad`` export.
    state_mode : {"domain", "cell"}, default="domain"
        Latent trajectory integration granularity matching Stage 2 training.
    domain_ot : bool, optional
        Whether to evaluate Sinkhorn transport within shared anatomical domains;
        defaults to ``(state_mode == "cell")`` when ``None``.

    Returns
    -------
    dict[str, Any]
        Structured evaluation report containing ``"model"`` metrics,
        ``"baseline_linear"`` (and ``"baseline_linear_bbox"``) metrics,
        ``"primary_metric"``, ``"beats_baseline"``, ``"geometry_probe"``,
        ``"latent_probe"``, and optional ``"_arrays"`` when ``return_arrays=True``.
    """
    if anchor_state is None:
        anchor_state = anchor
    if anchor_geom is None:
        anchor_geom = anchor
    if state_mode == "post_aggregate":
        state_mode = "cell"
    if state_mode not in ("domain", "cell"):
        raise ValueError("state_mode must be 'domain' or 'cell'")

    g_by_idx = {g.t_idx: g.to(device) for g in graphs}
    all_idx = sorted(g_by_idx)
    visible_idx = [i for i in all_idx if i != target_idx]
    tp = np.asarray(time_points, dtype=float)
    use_raw_counts = bool(getattr(encoder, "count_input", False))

    # encode visible, aggregate domain states
    from ..train.pretrain import encode_all
    latent = encode_all(graphs, encoder, device=device, use_mu=True)
    t0 = visible_idx[0]
    dom0 = g_by_idx[t0].domain
    z_state0 = (aggregate_domains(latent[t0], dom0, n_domains)
                if state_mode == "domain" else latent[t0])

    # ---- residual anchors (residual mode): rebuilt here from the VISIBLE knots
    #   so the integration reproduces the linear baseline when the residual is 0.
    #   For interp the held-out time is bracketed -> the anchor interpolates across
    #   the gap; for extrap it is past the last visible knot -> the anchor freezes
    #   (np.interp clamp), exactly matching the linear baseline. Must match what
    #   train_dynamics built, else the residual field is evaluated against the
    #   wrong base trajectory.
    t_vis_np = tp[visible_idx]
    anchor_z = None
    anchor_x = None
    if anchor_state:
        z_knots = np.stack([
            aggregate_domains(latent[i], g_by_idx[i].domain,
                              n_domains).cpu().numpy()
            for i in visible_idx
        ])  # [Tvis, n_domains, d]
        anchor_z = make_pcw_position(t_vis_np, z_knots, device=device)
    anchor_z_integrate = anchor_z
    if state_mode == "cell" and anchor_z is not None:
        anchor_z_integrate = lambda t: anchor_z(t)[dom0]

    # ---- model latent prediction at the held-out time ----
    # The initial state is defined at the first visible time point. For the
    # historical interp/extrap paths that is tp[all_idx[0]], so keep the old
    # multi-knot integration exactly. If the first period is held out, however,
    # the first visible state lives at tp[1]; integrate backward from there
    # instead of accidentally treating it as a tp[0] initial condition.
    if t0 == all_idx[0]:
        t_eval_pred = tp[all_idx]
        pred_pos = all_idx.index(target_idx)
    else:
        t_eval_pred = np.asarray([tp[t0], tp[target_idx]], dtype=float)
        pred_pos = -1
    z_traj = predict_state(
        odefunc, z_state0, t_eval_pred, device=device, phi_fn=phi_fn,
        anchor_fn=anchor_z_integrate,
        dom_ids=(dom0 if state_mode == "cell" else None))
    z_state_pred = z_traj[pred_pos]
    g_t = g_by_idx[target_idx]
    if eval_clean_target and g_t.mu_clean is not None:
        x_true = g_t.mu_clean
    else:
        if eval_clean_target:
            warnings.warn(
                "eval_clean_target=True but held-out graph has no mu_clean; "
                "falling back to the observed expression target",
                RuntimeWarning,
                stacklevel=2,
            )
        x_true = g_t.expr if use_raw_counts else g_t.feat

    # linear-interp latent baseline (shared by both paths)
    z_lin = _interp_latent(latent, g_by_idx, visible_idx, n_domains, tp, target_idx)
    x_lin_norm = None

    if flowfunc is None:
        # =================== PATH A: gene-space metrics ===================
        sf_t = g_t.size_factor if use_raw_counts else None
        pred_z = z_state_pred if state_mode == "cell" else z_state_pred[g_t.domain]
        pred_sf = (g_by_idx[t0].size_factor if state_mode == "cell" else sf_t)
        pred_b = t0 if state_mode == "cell" else target_idx
        x_hat_raw = decoder.expected(
            decoder(pred_z, size_factor=pred_sf, b_idx=pred_b))
        x_hat = _scale_per_gene(x_hat_raw) if scale_pred_expr else x_hat_raw
        if align_pred_zero_fraction:
            x_hat = _align_pred_zero_fraction(
                x_hat, g_by_idx, visible_idx, tp, target_idx,
                use_raw_counts=use_raw_counts)
        metrics = {
            "wasserstein": float(sinkhorn_ot(x_hat, x_true)),
            "sliced_w": float(sliced_wasserstein(x_hat, x_true)),
            "mmd": float(mmd_rbf(x_hat, x_true)),
            "energy": energy_distance(x_hat, x_true),
        }
        # baseline = observation-only per-domain expression interpolation; the
        # model decoder is part of the system under test, so it must NOT touch
        # the baseline (design: fair linear interpolation of observed expr).
        prof_star = _interp_expr_profile(g_by_idx, visible_idx, n_domains, tp,
                                         target_idx,
                                         use_raw_counts=use_raw_counts)
        x_lin = _to_t(prof_star[
            (dom0 if state_mode == "cell" else g_t.domain).cpu().numpy()], device)
        if return_arrays:
            prof_star_norm = _interp_lognorm_expr_profile(
                g_by_idx, visible_idx, n_domains, tp, target_idx)
            x_lin_norm = prof_star_norm[
                (dom0 if state_mode == "cell" else g_t.domain).cpu().numpy()]
        metrics_baseline = {
            "wasserstein": float(sinkhorn_ot(x_lin, x_true)),
            "sliced_w": float(sliced_wasserstein(x_lin, x_true)),
            "mmd": float(mmd_rbf(x_lin, x_true)),
            "energy": energy_distance(x_lin, x_true),
        }
        metrics_baseline_bbox = None
        beats = metrics["wasserstein"] < metrics_baseline["wasserstein"]
        primary = "wasserstein"
    else:
        # =================== PATH B: predict geometry + spatial metrics ====
        g0 = g_by_idx[t0]
        X0 = g0.coords                               # [N0, C]
        dom0 = g0.domain                             # [N0]
        sf0 = g0.size_factor                         # [N0,1] or None
        X0_np = X0.cpu().numpy()
        dom0_np = dom0.cpu().numpy()
        C = X0_np.shape[1]
        t_vis = tp[visible_idx]
        t_target = tp[target_idx]

        # flow start cloud to the held-out time (carries domain labels). The
        # geometry anchor (residual mode) is built from the VISIBLE per-domain
        # centroid knots, so zero residual reproduces the linear-geometry baseline
        # (X0 + per-domain centroid translation). Must mirror train_dynamics.
        anchor_x = None
        if anchor_geom:
            c_knots = np.stack([
                _domain_centroids_nan(g_by_idx[i].coords.cpu().numpy(),
                                      g_by_idx[i].domain.cpu().numpy(), n_domains)
                for i in visible_idx
            ])  # [Tvis, n_domains, C]
            anchor_x = make_pcw_position(t_vis_np, c_knots, device=device)
        X_traj = predict_coords(flowfunc, X0, t_eval_pred, device=device,
                                dom_ids=dom0, anchor_fn=anchor_x)
        X_pred = X_traj[pred_pos].cpu().numpy()      # [N0, C] raw model geometry

        # ---- interp shape constraint: rescale the predicted cloud into a bbox
        #      linearly interpolated from the bracketing visible slices' bboxes
        #      (only when t* is bracketed -> interp; extrap has no upper anchor).
        #      Disabled when use_bbox=False -> score the raw model geometry.
        bbox = None
        if use_bbox and t_vis.min() < t_target < t_vis.max():
            mins = np.stack([g_by_idx[i].coords.cpu().numpy().min(0)
                             for i in visible_idx])   # [Tvis, C]
            maxs = np.stack([g_by_idx[i].coords.cpu().numpy().max(0)
                             for i in visible_idx])
            bb_min = np.array([np.interp(t_target, t_vis, mins[:, c])
                               for c in range(C)])
            bb_max = np.array([np.interp(t_target, t_vis, maxs[:, c])
                               for c in range(C)])
            bbox = (bb_min, bb_max)

        X_pred_eval = _scale_to_bbox(X_pred, *bbox) if bbox is not None else X_pred
        sf_pred = sf0 if use_raw_counts else None
        pred_z = z_state_pred if state_mode == "cell" else z_state_pred[dom0]
        x_hat_raw = decoder.expected(
            decoder(pred_z, size_factor=sf_pred, b_idx=t0))  # [N0, G]
        x_hat = _scale_per_gene(x_hat_raw) if scale_pred_expr else x_hat_raw
        if align_pred_zero_fraction:
            x_hat = _align_pred_zero_fraction(
                x_hat, g_by_idx, visible_idx, tp, target_idx,
                use_raw_counts=use_raw_counts)

        X_true_eval = g_t.coords.cpu().numpy()
        X_pred_metric = X_pred_eval
        X_true_metric = X_true_eval
        if spatial_scaling is not None:
            sc = spatial_scaling[target_idx]
            mins = np.asarray(sc["mins"], dtype=float)
            ranges = np.asarray(sc["ranges"], dtype=float)
            X_pred_metric = X_pred_eval * ranges + mins
            X_true_metric = X_true_eval * ranges + mins

        metrics = _spatial_metric_block(
            x_hat, x_true, _to_t(X_pred_metric, device), _to_t(X_true_metric, device),
            n_bins=n_bins, fgw_alpha=fgw_alpha, svg_topk=svg_topk, k_knn=k_knn,
            domains=dom0, n_domains=n_domains, domains_true=g_t.domain,
            target_idx=target_idx,
            return_per_gene=True, return_lists=True)

        # ---- linear-geometry baseline: per-domain centroid linear translation
        #      of the start cloud (domains move linearly, shape frozen at t0);
        #      expression is observation-only interpolation (NO model decoder) --
        cent_vis = np.stack([
            _domain_centroids_nan(g_by_idx[i].coords.cpu().numpy(),
                                  g_by_idx[i].domain.cpu().numpy(), n_domains)
            for i in visible_idx
        ])  # [Tvis, n_domains, C] (NaN rows for domains absent at a visible time)
        cent_star = _interp_domain_stack(cent_vis, t_vis, t_target)
        cent_t0 = _domain_centroids(X0_np, dom0_np, n_domains)
        X_lin = X0_np - cent_t0[dom0_np] + cent_star[dom0_np]
        X_lin_metric = X_lin
        if spatial_scaling is not None:
            X_lin_metric = X_lin * ranges + mins
        prof_star = _interp_expr_profile(g_by_idx, visible_idx, n_domains, tp,
                                         target_idx,
                                         use_raw_counts=use_raw_counts)
        x_lin = _to_t(prof_star[dom0_np], device)
        if return_arrays:
            prof_star_norm = _interp_lognorm_expr_profile(
                g_by_idx, visible_idx, n_domains, tp, target_idx)
            x_lin_norm = prof_star_norm[dom0_np]

        metrics_baseline = _spatial_metric_block(
            x_lin, x_true, _to_t(X_lin_metric, device), _to_t(X_true_metric, device),
            n_bins=n_bins, fgw_alpha=fgw_alpha, svg_topk=svg_topk, k_knn=k_knn,
            domains=dom0, n_domains=n_domains, domains_true=g_t.domain,
            target_idx=target_idx,
            return_per_gene=True)

        # ---- bbox-constrained baseline variant (same constraint as the model,
        #      so the comparison is apples-to-apples in interp) ----
        if bbox is not None:
            X_lin_bbox = _scale_to_bbox(X_lin, *bbox)
            X_lin_bbox_metric = X_lin_bbox
            if spatial_scaling is not None:
                X_lin_bbox_metric = X_lin_bbox * ranges + mins
            metrics_baseline_bbox = _spatial_metric_block(
                x_lin, x_true, _to_t(X_lin_bbox_metric, device),
                _to_t(X_true_metric, device),
                n_bins=n_bins, fgw_alpha=fgw_alpha, svg_topk=svg_topk, k_knn=k_knn,
                domains=dom0, n_domains=n_domains, domains_true=g_t.domain,
                target_idx=target_idx)
            base_match = metrics_baseline_bbox        # matched constraint
            X_lin_eval = X_lin_bbox
            X_lin_eval_metric = X_lin_bbox_metric
        else:
            metrics_baseline_bbox = None
            base_match = metrics_baseline
            X_lin_eval = X_lin
            X_lin_eval_metric = X_lin_metric

        # Higher SVG Jaccard is better; use it as the scalar comparator now
        # that the report intentionally keeps only the spatial overlap metrics.
        beats = metrics["svg_jaccard"] > base_match["svg_jaccard"]
        primary = "svg_jaccard"

        # geometry-correctness diagnostic on the scored (eval) clouds: predicted
        # vs true domain centroids (eval-only; uses held-out coords as target)
        tc = X_true_metric
        td = g_t.domain.cpu().numpy()
        geom = {
            "model_centroid_err": _centroid_err(
                X_pred_metric, dom0_np, tc, td, n_domains),
            "linear_centroid_err": _centroid_err(
                X_lin_eval_metric, dom0_np, tc, td, n_domains),
            "bbox_constrained": bool(bbox is not None),
        }
        geom["model_better"] = geom["model_centroid_err"] < geom["linear_centroid_err"]

        # pull the per-gene spatial vectors out of the metric blocks (they are
        # [G]-long, not scalars, so they must not land in the JSON metric dict);
        # run_real.py turns them into a per-gene CSV.
        pg_model = metrics.pop("_per_gene", None)
        pg_base = metrics_baseline.pop("_per_gene", None)
        lists_model = metrics.pop("_lists", None)
        per_gene = None
        if pg_model is not None:
            per_gene = {
            "model_spatial_ssim": pg_model["spatial_ssim"],
            "model_spatial_pcc": pg_model["spatial_pcc"],
        }
            if pg_base is not None:
                per_gene["baseline_spatial_ssim"] = pg_base["spatial_ssim"]
                per_gene["baseline_spatial_pcc"] = pg_base["spatial_pcc"]

    out = {"target_idx": int(target_idx), "model": metrics,
           "baseline_linear": metrics_baseline,
           "primary_metric": primary, "beats_baseline": bool(beats)}
    if flowfunc is not None:
        # bbox-constrained baseline variant (None outside bracketed interpolation); the
        # model uses the SAME constraint, so beats_baseline compares against the
        # matched variant. baseline_linear stays the unconstrained reference.
        out["baseline_linear_bbox"] = metrics_baseline_bbox
        out["bbox_constrained"] = bool(metrics_baseline_bbox is not None)
        out["geometry_probe"] = geom
        if per_gene is not None:
            out["_per_gene"] = per_gene
        if lists_model is not None:
            out["_lists"] = lists_model

    # ---- correctness probe in the encoder's OWN latent space ----
    # The encoder also embeds the held-out time point; its aggregated domain
    # state is the fair, same-space target for the ODE prediction. (This uses
    # the held-out expression only for *evaluation*, never for training.)
    z_state_true = aggregate_domains(latent[target_idx], g_t.domain, n_domains)
    pred = (aggregate_domains(z_state_pred, dom0, n_domains)
            if state_mode == "cell" else z_state_pred).detach()
    true = z_state_true.detach()
    lin = _to_t(z_lin, device)

    def rel_err(a, b):
        return float((a - b).norm() / (b.norm() + 1e-8))
    out["latent_probe"] = {
        "model_rel_err": rel_err(pred, true),
        "linear_rel_err": rel_err(lin, true),
        "model_better": rel_err(pred, true) < rel_err(lin, true),
        # On real data this only measures self-consistency with the encoder's
        # own held-out embedding (no synthetic generation chain), so it is a
        # DIAGNOSTIC, not an acceptance metric .
        "diagnostic_only": True,
    }

    if use_zero_acc:
        if x_hat.shape == x_true.shape:
            pred_zero = (x_hat <= 1e-8).float().detach().cpu().numpy()
            true_zero = (x_true <= 1e-8).float().detach().cpu().numpy()
        else:
            # Unpaired snapshots have no cell correspondence and the predicted/true clouds
            # may have different cell counts, so use the domain-level mean
            # zero pattern as a correspondence-free fallback.
            dom_for_xhat = (dom0 if state_mode == "cell" or flowfunc is not None
                            else g_t.domain)
            pred_prof = _domain_mean_profile(x_hat, dom_for_xhat, n_domains)
            true_prof = _domain_mean_profile(x_true, g_t.domain, n_domains)
            mask = np.isfinite(pred_prof).all(axis=1) & np.isfinite(true_prof).all(axis=1)
            pred_zero = (pred_prof[mask] <= 1e-8).astype(float)
            true_zero = (true_prof[mask] <= 1e-8).astype(float)
        out["zero_acc"] = float((pred_zero == true_zero).mean())

    # ---- optional raw arrays (held-out prediction vs truth) for saving /
    #      reproduction / 3D visualization. Not serialized into the metric JSON.
    if return_arrays:
        x_observed = g_t.expr if use_raw_counts else g_t.feat
        arrays = {
            "target_idx": int(target_idx),
            "x_hat": x_hat.detach().cpu().numpy(),       # predicted expression
            # Keep observed and clean truth separate even when metrics target
            # clean mu, so visualizations can show sampling noise explicitly.
            "x_true": x_observed.detach().cpu().numpy(),
            "z_state_pred": z_state_pred.detach().cpu().numpy(),
            "z_state_true": true.cpu().numpy(),
            "z_state_lin": lin.cpu().numpy(),
            "state_mode": np.asarray(state_mode),
        }
        if x_lin_norm is not None:
            arrays["x_lin_norm"] = np.asarray(x_lin_norm, dtype=np.float32)
        if g_t.mu_clean is not None:
            arrays["x_true_clean"] = g_t.mu_clean.detach().cpu().numpy()
        if flowfunc is not None:
            arrays["X_pred"] = X_pred_metric                    # model coords on eval scale
            arrays["X_pred_eval"] = X_pred_metric               # bbox-constrained (=X_pred if none)
            arrays["X_true"] = X_true_metric
            arrays["X_lin"] = X_lin_metric                      # linear-geom baseline on eval scale
            arrays["X_lin_eval"] = X_lin_eval_metric            # matched-constraint baseline
            if spatial_scaling is not None:
                arrays["X_pred_norm"] = X_pred
                arrays["X_pred_eval_norm"] = X_pred_eval
                arrays["X_true_norm"] = g_t.coords.detach().cpu().numpy()
                arrays["X_lin_norm"] = X_lin
                arrays["X_lin_eval_norm"] = X_lin_eval
            arrays["domain_pred"] = dom0_np                     # labels for X_pred
            arrays["domain_true"] = g_t.domain.detach().cpu().numpy()
            arrays["x_lin"] = x_lin.detach().cpu().numpy()
            arrays["bbox_constrained"] = bool(bbox is not None)
            arrays["coords_denormalized"] = bool(spatial_scaling is not None)
        out["_arrays"] = arrays
    return out
