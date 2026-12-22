"""Spatially coupled optimal transport losses and 3D/2D quantitative evaluation metrics.

Provides differentiable fused coordinate-expression Sinkhorn transport and
Benamou-Brenier kinetic-energy regularization for Stage 2 training, alongside
Fused Gromov-Wasserstein (FGW) distance, gridded spatial Pearson correlation
and structural similarity (SSIM), Moran's :math:`I`, Geary's :math:`C`, and
spatially variable gene (SVG) Jaccard overlap for held-out evaluation.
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
    r"""Compute detached scale factor :math:`\lambda = \operatorname{std}(\text{expr}) / \operatorname{std}(\text{coords})` balancing spatial and transcriptional variance.

    Parameters
    ----------
    expr : torch.Tensor
        Expression feature matrix of shape ``(N, G)``.
    coords : torch.Tensor
        Spatial coordinate matrix of shape ``(N, C)``.

    Returns
    -------
    float
        Detached scalar ratio equilibrating coordinate and expression scales.
    """
    se = expr.std().detach() + _EPS
    sc = coords.std().detach() + _EPS
    return (se / sc).item()


# --------------------------------------------------------------------------- #
# TRAINING: fused entropic-OT coupling surrogate
# --------------------------------------------------------------------------- #
def fused_sinkhorn(x_expr, y_expr, x_coords, y_coords, lam=None, eps=0.1,
                   max_iter=100):
    r"""Differentiable joint entropic optimal transport on concatenated ``[lam * coords, expr]`` features.

    Couples predicted gene expression and flowed 2D/3D coordinates against observed
    snapshots in a single transport objective without cell-level correspondence.

    Parameters
    ----------
    x_expr : torch.Tensor
        Predicted expression matrix of shape ``(N, G)``.
    y_expr : torch.Tensor
        Observed target expression matrix of shape ``(M, G)``.
    x_coords : torch.Tensor
        Predicted spatial coordinates of shape ``(N, C)``.
    y_coords : torch.Tensor
        Observed target spatial coordinates of shape ``(M, C)``.
    lam : float, optional
        Coordinate-to-expression weight :math:`\lambda`; defaults to :func:`auto_lambda`.
    eps : float, default=0.1
        Entropic regularization parameter :math:`\varepsilon`.
    max_iter : int, default=100
        Maximum Sinkhorn iterations.

    Returns
    -------
    torch.Tensor
        Scalar fused Sinkhorn transport loss.
    """
    if lam is None:
        lam = auto_lambda(x_expr, x_coords)
    x = torch.cat([lam * x_coords, x_expr], dim=-1)
    y = torch.cat([lam * y_coords, y_expr], dim=-1)
    return sinkhorn_ot(x, y, eps=eps, max_iter=max_iter)


def kinetic_energy(velocities):
    r"""Benamou-Brenier kinetic-energy regularizer :math:`\mathbb{E}[\lVert \mathbf{v} \rVert_2^2]` encouraging smooth minimal-energy coordinate flows.

    Parameters
    ----------
    velocities : torch.Tensor
        Instantaneous spatial velocity tensor of shape ``(N, C)`` or ``(T, N, C)``.

    Returns
    -------
    torch.Tensor
        Scalar mean squared velocity norm.
    """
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
    r"""Fused Gromov-Wasserstein (FGW) distance combining expression feature cost and intra-snapshot spatial geometry cost.

    Evaluates :math:`(1 - \alpha)\,M_{\text{expr}} + \alpha\,C_{\text{geom}}` with
    uniform marginals over up to ``n_cap`` subsampled cells per cloud.

    Parameters
    ----------
    x_expr : numpy.ndarray or torch.Tensor
        Predicted expression matrix of shape ``(N, G)``.
    y_expr : numpy.ndarray or torch.Tensor
        Ground-truth expression matrix of shape ``(M, G)``.
    x_coords : numpy.ndarray or torch.Tensor
        Predicted spatial coordinates of shape ``(N, C)``.
    y_coords : numpy.ndarray or torch.Tensor
        Ground-truth spatial coordinates of shape ``(M, C)``.
    alpha : float, default=0.5
        Convex trade-off weight :math:`\alpha \in [0, 1]` between intra-cloud geometry
        preservation (:math:`\alpha = 1`) and feature matching (:math:`\alpha = 0`).
    n_cap : int, default=800
        Maximum cells subsampled per point cloud for POT FGW solver tractability.
    seed : int, default=0
        Random seed for reproducible cell subsampling.

    Returns
    -------
    float
        Normalized Fused Gromov-Wasserstein distance in ``[0, 1]``.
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
    """Center point clouds and compute radial outlier masks prior to spatial gridding.

    Parameters
    ----------
    *coord_arrays : numpy.ndarray
        One or more coordinate arrays of shape ``(N_i, C)`` to center and filter.
    outlier_quantile : float, default=0.99
        Radial distance quantile threshold used to flag extreme spatial outliers.
    align_centroid : bool, default=True
        Subtract each point cloud's median centroid before computing bounds.

    Returns
    -------
    aligned_coords : list[numpy.ndarray]
        Centered coordinate arrays corresponding to ``coord_arrays``.
    inlier_masks : list[numpy.ndarray]
        Boolean masks of shape ``(N_i,)`` indicating retained inlier cells.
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
    """Compute shared axis-aligned bounding box across one or more spatial point clouds.

    Parameters
    ----------
    *coord_arrays : numpy.ndarray
        Coordinate arrays of shape ``(N_i, C)``.

    Returns
    -------
    lo : numpy.ndarray
        Elementwise minimum coordinate vector of shape ``(C,)``.
    hi : numpy.ndarray
        Elementwise maximum coordinate vector of shape ``(C,)``.
    """
    arrs = [np.asarray(c.detach().cpu() if torch.is_tensor(c) else c, dtype=np.float64)
            for c in coord_arrays]
    stacked = np.concatenate(arrs, axis=0)
    return stacked.min(0), stacked.max(0)


def bin_to_grid(expr, coords, n_bins, bounds):
    """Voxelize or rasterize a spatial point cloud onto a shared regular grid by mean-pooling cells per bin.

    Parameters
    ----------
    expr : numpy.ndarray
        Expression matrix of shape ``(N, G)``.
    coords : numpy.ndarray
        Spatial coordinates of shape ``(N, C)``.
    n_bins : int
        Number of spatial bins per coordinate axis.
    bounds : tuple[numpy.ndarray, numpy.ndarray]
        Shared ``(lo, hi)`` spatial extent vectors of shape ``(C,)``.

    Returns
    -------
    numpy.ndarray
        Dense gridded expression array of shape ``(n_bins, ..., n_bins, G)`` with
        ``C`` spatial axes.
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
    """Per-gene Pearson correlation across non-empty spatial bins between predicted and ground-truth gridded fields.

    Parameters
    ----------
    pred_grid : numpy.ndarray
        Predicted gridded expression array returned by :func:`bin_to_grid`.
    true_grid : numpy.ndarray
        Ground-truth gridded expression array of identical shape.

    Returns
    -------
    float
        Mean per-gene spatial Pearson correlation across occupied voxels/pixels.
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
    """Mean per-gene structural similarity index (SSIM) between predicted and ground-truth gridded spatial maps.

    Parameters
    ----------
    pred_grid : numpy.ndarray
        Predicted gridded expression array returned by :func:`bin_to_grid`.
    true_grid : numpy.ndarray
        Ground-truth gridded expression array of identical shape.

    Returns
    -------
    float
        Mean per-gene SSIM score in ``[-1, 1]``.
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
    """Compute per-gene Moran's :math:`I` spatial autocorrelation vector.

    Parameters
    ----------
    expr : numpy.ndarray or torch.Tensor
        Expression matrix of shape ``(N, G)``.
    knn_idx : numpy.ndarray or torch.Tensor
        Spatial nearest-neighbor index array of shape ``(N, k)``.

    Returns
    -------
    numpy.ndarray
        Per-gene Moran's :math:`I` values of shape ``(G,)``.
    """
    N, G = expr.shape
    x = expr - expr.mean(0, keepdim=True)
    denom = (x ** 2).sum(0) + _EPS                 # [G]
    x_nbr = x[knn_idx].sum(1)                       # [N,G]
    num = (x * x_nbr).sum(0)                         # [G]
    k = knn_idx.shape[1]
    W = N * k
    return (N / W) * (num / denom)                  # [G]


def per_gene_gearys_c(expr, knn_idx):
    """Compute per-gene Geary's :math:`C` local spatial contiguity vector.

    Parameters
    ----------
    expr : numpy.ndarray or torch.Tensor
        Expression matrix of shape ``(N, G)``.
    knn_idx : numpy.ndarray or torch.Tensor
        Spatial nearest-neighbor index array of shape ``(N, k)``.

    Returns
    -------
    numpy.ndarray
        Per-gene Geary's :math:`C` values of shape ``(G,)`` (lower values indicate
        stronger positive local spatial autocorrelation).
    """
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
    """Select top spatially variable gene (SVG) indices ranked by Moran's :math:`I`.

    Parameters
    ----------
    expr : numpy.ndarray or torch.Tensor
        Expression matrix of shape ``(N, G)``.
    knn_idx : numpy.ndarray or torch.Tensor
        Spatial nearest-neighbor index array of shape ``(N, k)``.
    k_top : int, optional
        Exact number of top-ranked spatially variable genes to select. When ``None``,
        ``int(round(frac * G))`` genes are selected.
    frac : float, default=0.25
        Fraction of top spatially variable genes selected when ``k_top`` is ``None``.

    Returns
    -------
    set[int]
        Set of selected integer gene indices.
    """
    mi = per_gene_morans_i(expr, knn_idx).detach().cpu().numpy()
    G = mi.shape[0]
    if k_top is None:
        k_top = max(1, int(round(frac * G)))
    k_top = min(k_top, G)
    order = np.argsort(-mi)                          # descending
    return set(int(i) for i in order[:k_top])


def svg_jaccard(pred_set, true_set):
    r"""Jaccard similarity :math:`|A \cap B| / |A \cup B|` between predicted and ground-truth SVG sets.

    Parameters
    ----------
    pred_set : set[int]
        Predicted spatially variable gene index set.
    true_set : set[int]
        Ground-truth spatially variable gene index set.

    Returns
    -------
    float
        Jaccard overlap coefficient in ``[0, 1]``.
    """
    if not pred_set and not true_set:
        return 1.0
    inter = len(pred_set & true_set)
    union = len(pred_set | true_set)
    return inter / union if union else 0.0


def domain_correlation(expr_pred, expr_true, domains_pred, n_domains,
                       domains_true=None):
    """Mean gene-wise Pearson correlation between predicted and observed domain-averaged expression profiles.

    Parameters
    ----------
    expr_pred : numpy.ndarray or torch.Tensor
        Predicted expression matrix of shape ``(N_pred, G)``.
    expr_true : numpy.ndarray or torch.Tensor
        Observed ground-truth expression matrix of shape ``(N_true, G)``.
    domains_pred : numpy.ndarray or torch.Tensor
        Domain indices for predicted cells of shape ``(N_pred,)``.
    n_domains : int
        Total number of domains in the shared vocabulary.
    domains_true : numpy.ndarray or torch.Tensor, optional
        Domain indices for observed cells of shape ``(N_true,)``; defaults to
        ``domains_pred`` when predictions and observations share cell indexing.

    Returns
    -------
    float
        Mean Pearson correlation averaged across all co-occurring domains.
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
    """Pearson correlation across genes between predicted and observed per-gene Moran's :math:`I` profiles.

    Parameters
    ----------
    expr_pred : numpy.ndarray or torch.Tensor
        Predicted expression matrix of shape ``(N_pred, G)``.
    expr_true : numpy.ndarray or torch.Tensor
        Observed ground-truth expression matrix of shape ``(N_true, G)``.
    knn_idx_pred : numpy.ndarray or torch.Tensor
        Spatial k-NN indices for predicted coordinates of shape ``(N_pred, k)``.
    knn_idx_true : numpy.ndarray or torch.Tensor
        Spatial k-NN indices for ground-truth coordinates of shape ``(N_true, k)``.

    Returns
    -------
    float
        Cross-gene Pearson correlation between predicted and observed Moran's :math:`I`.
    """
    mi_pred = per_gene_morans_i(expr_pred, knn_idx_pred).detach().cpu().numpy()
    mi_true = per_gene_morans_i(expr_true, knn_idx_true).detach().cpu().numpy()

    if mi_pred.std() > _EPS and mi_true.std() > _EPS:
        corr = np.corrcoef(mi_pred, mi_true)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
    return 0.0


def gearys_c_correlation(expr_pred, expr_true, knn_idx_pred, knn_idx_true):
    """Pearson correlation across genes between predicted and observed per-gene Geary's :math:`C` profiles.

    Parameters
    ----------
    expr_pred : numpy.ndarray or torch.Tensor
        Predicted expression matrix of shape ``(N_pred, G)``.
    expr_true : numpy.ndarray or torch.Tensor
        Observed ground-truth expression matrix of shape ``(N_true, G)``.
    knn_idx_pred : numpy.ndarray or torch.Tensor
        Spatial k-NN indices for predicted coordinates of shape ``(N_pred, k)``.
    knn_idx_true : numpy.ndarray or torch.Tensor
        Spatial k-NN indices for ground-truth coordinates of shape ``(N_true, k)``.

    Returns
    -------
    float
        Cross-gene Pearson correlation between predicted and observed Geary's :math:`C`.
    """
    gc_pred = per_gene_gearys_c(expr_pred, knn_idx_pred).detach().cpu().numpy()
    gc_true = per_gene_gearys_c(expr_true, knn_idx_true).detach().cpu().numpy()

    if gc_pred.std() > _EPS and gc_true.std() > _EPS:
        corr = np.corrcoef(gc_pred, gc_true)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
    return 0.0
