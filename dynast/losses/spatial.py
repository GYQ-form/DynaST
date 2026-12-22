"""Spatially-aware losses (training) and metrics (evaluation).

Path A evaluated only in G-dim gene space (sinkhorn/sliced-W/mmd/energy on the
expression matrix), blind to where cells sit. Path B predicts geometry too, so
we score the *joint* (expression, coordinate) field:

  * fused_sinkhorn  -- TRAINING coupling surrogate. Entropic OT on the
                       concatenated feature ``cat([lam*coords, expr])``; cheap,
                       differentiable, handles the no-correspondence setting (C1).
  * fgw_distance    -- EVALUATION metric. Full Fused-Gromov-Wasserstein (POT):
                       feature cost (expression) + structure cost (intra-slice
                       coordinate geometry). Not used in the loss.
  * bin_to_grid / spatial_pcc / spatial_ssim -- rasterize each cloud onto a
                       SHARED spatial grid and compare per-gene spatial maps
                       (PCC, SSIM-3D). NTF's gridded-evaluation paradigm.
  * per_gene_morans_i / svg_set / svg_jaccard -- spatially-variable-gene overlap
                       (Moran's I ranking -> top-k/FDR set -> Jaccard).

Self-contained: torch + POT + skimage only (no Spateo import).
"""
from __future__ import annotations

import numpy as np
import torch

from .distribution import sinkhorn_ot

try:
    import ot as pot  # POT: Python Optimal Transport
except Exception:  # pragma: no cover
    pot = None

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:  # pragma: no cover
    _ssim = None

_EPS = 1e-8


# --------------------------------------------------------------------------- #
# Coordinate scaling helper
# --------------------------------------------------------------------------- #
def auto_lambda(expr, coords):
    """A scale that puts coords on comparable footing with expression.

    Returns ``std(expr) / std(coords)`` (scalar) so that ``lam*coords`` has
    roughly the per-feature spread of ``expr`` in the fused feature. Detached:
    it is a normalization constant, not a learnable quantity.
    """
    se = expr.std().detach() + _EPS
    sc = coords.std().detach() + _EPS
    return (se / sc).item()


# --------------------------------------------------------------------------- #
# TRAINING: fused entropic-OT coupling surrogate
# --------------------------------------------------------------------------- #
def fused_sinkhorn(x_expr, y_expr, x_coords, y_coords, lam=None, eps=0.1,
                   max_iter=100):
    """Entropic OT on ``cat([lam*coords, expr])`` for both clouds.

    Differentiable surrogate for FGW used during training: it couples the
    expression field and the spatial field in one transport problem without
    needing point correspondence. ``lam`` weights coordinates vs expression
    (default = ``auto_lambda`` so the two blocks have comparable spread).
    """
    if lam is None:
        lam = auto_lambda(x_expr, x_coords)
    x = torch.cat([lam * x_coords, x_expr], dim=-1)
    y = torch.cat([lam * y_coords, y_expr], dim=-1)
    return sinkhorn_ot(x, y, eps=eps, max_iter=max_iter)


def kinetic_energy(velocities):
    """Mean squared velocity ||v||^2 over a (stacked) trajectory.

    Benamou-Brenier style regularizer: among all flows that match the marginals
    (C1 leaves the flow under-determined), prefer the minimal-energy (smooth,
    near-straight) one. ``velocities``: any tensor [...,C]."""
    return (velocities ** 2).sum(-1).mean()


# --------------------------------------------------------------------------- #
# EVALUATION: Fused-Gromov-Wasserstein (POT)
# --------------------------------------------------------------------------- #
def _subsample(n, cap, rng):
    if n <= cap:
        return np.arange(n)
    return rng.choice(n, size=cap, replace=False)


def fgw_distance(x_expr, y_expr, x_coords, y_coords, alpha=0.5, n_cap=800,
                 seed=0):
    """Fused-Gromov-Wasserstein distance between two (expr, coord) clouds.

    Feature cost = pairwise expression distance ``M``; structure costs =
    intra-slice coordinate distance matrices ``C1, C2``. ``alpha`` is the
    structure-vs-feature tradeoff in POT's convention
    (``(1-alpha)*feature + alpha*structure``; alpha=0 -> pure expression,
    alpha=1 -> pure geometry). Uniform marginals; O(N^2) GW solve, so each side
    is subsampled to <= ``n_cap`` cells. Returns a float (no gradient).
    """
    if pot is None:
        raise ImportError("POT (python-optimal-transport) is required for fgw_distance")
    xe = np.asarray(x_expr.detach().cpu() if torch.is_tensor(x_expr) else x_expr,
                    dtype=np.float64)
    ye = np.asarray(y_expr.detach().cpu() if torch.is_tensor(y_expr) else y_expr,
                    dtype=np.float64)
    xc = np.asarray(x_coords.detach().cpu() if torch.is_tensor(x_coords) else x_coords,
                    dtype=np.float64)
    yc = np.asarray(y_coords.detach().cpu() if torch.is_tensor(y_coords) else y_coords,
                    dtype=np.float64)
    rng = np.random.default_rng(seed)
    ia = _subsample(xe.shape[0], n_cap, rng)
    ib = _subsample(ye.shape[0], n_cap, rng)
    xe, xc = xe[ia], xc[ia]
    ye, yc = ye[ib], yc[ib]

    M = pot.dist(xe, ye, metric="euclidean")
    C1 = pot.dist(xc, xc, metric="euclidean")
    C2 = pot.dist(yc, yc, metric="euclidean")
    # normalize each cost block to [0,1]-ish so alpha is meaningful and the two
    # terms are comparable regardless of gene count / spatial scale.
    M = M / (M.max() + _EPS)
    C1 = C1 / (C1.max() + _EPS)
    C2 = C2 / (C2.max() + _EPS)
    a = np.full(xe.shape[0], 1.0 / xe.shape[0])
    b = np.full(ye.shape[0], 1.0 / ye.shape[0])
    val = pot.gromov.fused_gromov_wasserstein2(M, C1, C2, a, b, loss_fun="square_loss",
                                               alpha=alpha)
    return float(val)


# --------------------------------------------------------------------------- #
# EVALUATION: shared-grid rasterization + per-gene spatial PCC / SSIM
# --------------------------------------------------------------------------- #
def align_and_filter_coords(*coord_arrays, outlier_quantile=0.99, align_centroid=True):
    """Align centroids and filter spatial outliers before gridding.

    Two issues with naive joint_bounds:
      1. Clouds with similar shapes but offset centroids → grids barely overlap
         → PCC/SSIM artificially low.
      2. One extreme outlier → bounds explode → main cloud squeezed into few
         bins → wasted resolution.

    Fix: (a) optionally shift each cloud to zero-mean (align centroids);
    (b) remove cells beyond the ``outlier_quantile`` percentile distance from
    the (optionally aligned) centroid in EITHER cloud; (c) compute joint bounds
    on the filtered union.

    Returns (aligned_arrays, bounds, kept_masks) where ``aligned_arrays`` are
    optionally zero-mean, ``bounds`` covers the inlier union, and
    ``kept_masks[i]`` is a bool array [N_i] marking which cells survived
    filtering in array i.
    """
    arrs = [np.asarray(c.detach().cpu() if torch.is_tensor(c) else c, dtype=np.float64)
            for c in coord_arrays]
    # (a) optionally align centroids
    if align_centroid:
        centered = [a - a.mean(0) for a in arrs]
    else:
        centered = arrs
    # (b) filter outliers: compute distance from (optionally aligned) centroid
    if align_centroid:
        dists = [np.linalg.norm(c, axis=1) for c in centered]
    else:
        dists = [np.linalg.norm(c - c.mean(0), axis=1) for c in centered]
    # threshold = quantile over the UNION of both clouds (shared cutoff)
    all_dists = np.concatenate(dists)
    thresh = np.quantile(all_dists, outlier_quantile)
    masks = [d <= thresh for d in dists]
    filtered = [c[m] for c, m in zip(centered, masks)]
    # (c) joint bounds on the filtered union
    if any(f.shape[0] == 0 for f in filtered):
        # degenerate: all filtered out in one cloud → fall back to no filter
        filtered = centered
        masks = [np.ones(a.shape[0], dtype=bool) for a in arrs]
    stacked = np.concatenate(filtered, axis=0)
    lo, hi = stacked.min(0), stacked.max(0)
    return filtered, (lo, hi), masks


def joint_bounds(*coord_arrays):
    """Min/max per axis over several [N,C] arrays -> (lo [C], hi [C])."""
    arrs = [np.asarray(c.detach().cpu() if torch.is_tensor(c) else c, dtype=np.float64)
            for c in coord_arrays]
    stacked = np.concatenate(arrs, axis=0)
    return stacked.min(0), stacked.max(0)


def bin_to_grid(expr, coords, n_bins, bounds):
    """Rasterize a point cloud onto a dense grid by MEAN-pooling cells per bin.

    expr [N,G], coords [N,C]; ``n_bins`` int (per axis); ``bounds`` = (lo, hi)
    each [C] giving the SHARED extent so pred/true grids are comparable.
    Returns a dense array of shape (*[n_bins]*C, G); empty bins are 0.

    Mean-pool (not NTF's overwrite) so denser regions are not biased, and
    shared bounds make the two grids aligned bin-for-bin.
    """
    e = np.asarray(expr.detach().cpu() if torch.is_tensor(expr) else expr, dtype=np.float64)
    c = np.asarray(coords.detach().cpu() if torch.is_tensor(coords) else coords, dtype=np.float64)
    lo, hi = np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
    C = c.shape[1]
    G = e.shape[1]
    span = (hi - lo)
    span[span < _EPS] = _EPS
    # scale to [0, n_bins), clamp into the last bin at the upper edge
    idx = ((c - lo) / span * n_bins).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)                      # [N,C]
    flat = np.ravel_multi_index([idx[:, j] for j in range(C)], dims=(n_bins,) * C)
    n_cells_grid = n_bins ** C
    sums = np.zeros((n_cells_grid, G))
    counts = np.zeros(n_cells_grid)
    np.add.at(sums, flat, e)
    np.add.at(counts, flat, 1.0)
    mean = sums / np.maximum(counts, 1.0)[:, None]
    grid = mean.reshape((n_bins,) * C + (G,))
    return grid


def spatial_pcc(pred_grid, true_grid):
    """Per-gene Pearson correlation over spatial bins.

    Grids are (*spatial, G). Correlate flattened spatial maps per gene over the
    UNION of bins non-empty in either grid (so all-empty background does not
    inflate the score). Returns (per_gene [G], mean over finite genes).
    """
    G = pred_grid.shape[-1]
    p = pred_grid.reshape(-1, G)
    t = true_grid.reshape(-1, G)
    mask = (np.abs(p).sum(1) > 0) | (np.abs(t).sum(1) > 0)
    p, t = p[mask], t[mask]
    out = np.full(G, np.nan)
    for g in range(G):
        pg, tg = p[:, g], t[:, g]
        if pg.std() < _EPS or tg.std() < _EPS:
            continue
        out[g] = np.corrcoef(pg, tg)[0, 1]
    return out, float(np.nanmean(out))


def spatial_ssim(pred_grid, true_grid):
    """Per-gene SSIM between gridded spatial maps (skimage).

    Adaptive odd ``win_size`` from the smallest spatial dim (NTF convention),
    shared per-gene ``data_range``. Returns (per_gene [G], mean).
    """
    if _ssim is None:
        raise ImportError("scikit-image is required for spatial_ssim")
    G = pred_grid.shape[-1]
    spatial_shape = pred_grid.shape[:-1]
    min_dim = min(spatial_shape)
    win = min_dim - 1 if min_dim % 2 == 0 else min_dim
    win = max(3, win)
    out = np.full(G, np.nan)
    for g in range(G):
        pv = pred_grid[..., g]
        tv = true_grid[..., g]
        dr = max(pv.max(), tv.max()) - min(pv.min(), tv.min())
        if dr < _EPS:
            out[g] = 1.0 if np.allclose(pv, tv) else 0.0
            continue
        out[g] = _ssim(tv, pv, data_range=dr, win_size=win)
    return out, float(np.nanmean(out))


# --------------------------------------------------------------------------- #
# EVALUATION: spatially-variable-gene overlap (Moran's I -> set -> Jaccard)
# --------------------------------------------------------------------------- #
def per_gene_morans_i(expr, knn_idx):
    """Per-gene Moran's I [G] (generalizes losses.distribution.morans_i, which
    returns the mean). expr [N,G], knn_idx [N,k] (KNN adjacency)."""
    N, G = expr.shape
    x = expr - expr.mean(0, keepdim=True)
    denom = (x ** 2).sum(0) + _EPS                 # [G]
    x_nbr = x[knn_idx].sum(1)                       # [N,G]
    num = (x * x_nbr).sum(0)                         # [G]
    k = knn_idx.shape[1]
    W = N * k
    return (N / W) * (num / denom)                  # [G]


def per_gene_gearys_c(expr, knn_idx):
    """Per-gene Geary's C [G] (lower = stronger spatial autocorrelation)."""
    N, G = expr.shape
    x = expr - expr.mean(0, keepdim=True)
    denom = (x ** 2).sum(0) + _EPS                 # [G]
    x_nbr = x[knn_idx]                              # [N,k,G]
    diff2 = ((x[:, None, :] - x_nbr) ** 2).sum(1)   # [N,G]
    num = diff2.sum(0)                               # [G]
    k = knn_idx.shape[1]
    W = N * k
    return ((N - 1) / (2 * W)) * (num / denom)      # [G]


def svg_set(expr, knn_idx, k_top=None, frac=0.25):
    """Index set of spatially-variable genes by Moran's I ranking.

    Select the top ``k_top`` genes (or top ``frac`` of all genes if k_top is
    None). A higher Moran's I = stronger spatial autocorrelation = more
    spatially structured. Returns a Python set of gene indices.
    """
    mi = per_gene_morans_i(expr, knn_idx).detach().cpu().numpy()
    G = mi.shape[0]
    if k_top is None:
        k_top = max(1, int(round(frac * G)))
    k_top = min(k_top, G)
    order = np.argsort(-mi)                          # descending
    return set(int(i) for i in order[:k_top])


def svg_jaccard(pred_set, true_set):
    """Jaccard overlap ``|A ∩ B| / |A ∪ B|`` of two SVG index sets."""
    if not pred_set and not true_set:
        return 1.0
    inter = len(pred_set & true_set)
    union = len(pred_set | true_set)
    return inter / union if union else 0.0


def domain_correlation(expr_pred, expr_true, domains_pred, n_domains,
                       domains_true=None):
    """Per-domain expression correlation (average across genes).

    For each domain, compute the mean expression profile across cells (pred and
    true use their OWN domain labels, since the no-correspondence setting means
    pred/true clouds have different cell counts), then correlate pred vs true
    across genes. Returns mean correlation over domains present in both.

    Args:
        expr_pred: [N_pred, G] predicted expression
        expr_true: [N_true, G] ground truth expression
        domains_pred: [N_pred] domain labels for predicted cells
        n_domains: number of domains
        domains_true: [N_true] domain labels for true cells (defaults to
            domains_pred when pred/true share the same cells)

    Returns:
        scalar: mean Pearson correlation across domains
    """
    import torch
    if torch.is_tensor(expr_pred):
        expr_pred = expr_pred.detach().cpu().numpy()
    if torch.is_tensor(expr_true):
        expr_true = expr_true.detach().cpu().numpy()
    if torch.is_tensor(domains_pred):
        domains_pred = domains_pred.detach().cpu().numpy()
    if domains_true is None:
        domains_true = domains_pred
    if torch.is_tensor(domains_true):
        domains_true = domains_true.detach().cpu().numpy()

    corrs = []
    for d in range(n_domains):
        mask_p = (domains_pred == d)
        mask_t = (domains_true == d)
        if mask_p.sum() == 0 or mask_t.sum() == 0:
            continue
        # mean expression per gene for this domain (each side uses its own cells)
        pred_mean = expr_pred[mask_p].mean(axis=0)  # [G]
        true_mean = expr_true[mask_t].mean(axis=0)  # [G]
        # pearson correlation across genes
        if pred_mean.std() > _EPS and true_mean.std() > _EPS:
            corr = np.corrcoef(pred_mean, true_mean)[0, 1]
            if not np.isnan(corr):
                corrs.append(corr)

    return float(np.mean(corrs)) if corrs else 0.0


def morans_i_correlation(expr_pred, expr_true, knn_idx_pred, knn_idx_true):
    """Correlation of per-gene Moran's I values between pred and true.

    Compute Moran's I for each gene in both predicted and true expression,
    then return the Pearson correlation of these I values across genes.

    Args:
        expr_pred: [N, G] predicted expression
        expr_true: [N, G] ground truth expression
        knn_idx_pred: [N, k] KNN adjacency for predicted coords
        knn_idx_true: [N, k] KNN adjacency for true coords

    Returns:
        scalar: Pearson correlation of Moran's I values
    """
    mi_pred = per_gene_morans_i(expr_pred, knn_idx_pred).detach().cpu().numpy()
    mi_true = per_gene_morans_i(expr_true, knn_idx_true).detach().cpu().numpy()

    if mi_pred.std() > _EPS and mi_true.std() > _EPS:
        corr = np.corrcoef(mi_pred, mi_true)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
    return 0.0


def gearys_c_correlation(expr_pred, expr_true, knn_idx_pred, knn_idx_true):
    """Correlation of per-gene Geary's C values between pred and true.

    Lower Geary's C means stronger local spatial autocorrelation, so this is a
    diagnostic correlation rather than a direct metric threshold.
    """
    gc_pred = per_gene_gearys_c(expr_pred, knn_idx_pred).detach().cpu().numpy()
    gc_true = per_gene_gearys_c(expr_true, knn_idx_true).detach().cpu().numpy()

    if gc_pred.std() > _EPS and gc_true.std() > _EPS:
        corr = np.corrcoef(gc_pred, gc_true)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
    return 0.0
