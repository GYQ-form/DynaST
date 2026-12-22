"""Distribution-level optimal transport and discrepancy losses for unpaired temporal snapshots.

Because destructive spatial transcriptomics assays profile distinct specimens at
each time point without cell-to-cell correspondence, DynaST supervises predicted
populations at the distribution level via entropic Sinkhorn optimal transport,
sliced Wasserstein projections, radial-basis-function maximum mean discrepancy,
and spatial autocorrelation consistency.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import ot as pot  # POT: Python Optimal Transport
except Exception:  # pragma: no cover
    pot = None


def _pairwise_sqdist(x, y):
    # x [n,d], y [m,d] -> [n,m]
    return torch.cdist(x, y, p=2) ** 2


def sinkhorn_ot(x, y, eps=0.1, max_iter=100, p=2):
    r"""Entropic-regularized optimal transport distance between empirical point clouds.

    Parameters
    ----------
    x : torch.Tensor
        Source feature matrix of shape ``(N, D)``.
    y : torch.Tensor
        Target feature matrix of shape ``(M, D)``.
    eps : float, default=0.1
        Entropic regularization strength :math:`\varepsilon` applied to max-normalized
        squared Euclidean cost.
    max_iter : int, default=100
        Maximum Sinkhorn-Knopp scaling iterations.
    p : int, default=2
        Ground-cost exponent (:math:`p = 2` corresponds to squared Euclidean cost).

    Returns
    -------
    torch.Tensor
        Differentiable scalar entropic optimal transport loss.
    """
    n, m = x.shape[0], y.shape[0]
    a = torch.full((n,), 1.0 / n, device=x.device, dtype=x.dtype)
    b = torch.full((m,), 1.0 / m, device=y.device, dtype=y.dtype)
    M = _pairwise_sqdist(x, y)
    M = M / (M.detach().max() + 1e-8)  # scale for stable eps
    if pot is not None:
        return pot.sinkhorn2(a, b, M, reg=eps, numItermax=max_iter)
    # --- log-domain Sinkhorn fallback ---
    K = -M / eps
    log_a, log_b = a.log(), b.log()
    f = torch.zeros(n, device=x.device, dtype=x.dtype)
    g = torch.zeros(m, device=y.device, dtype=y.dtype)
    for _ in range(max_iter):
        f = log_a - torch.logsumexp(K + g[None, :], dim=1)
        g = log_b - torch.logsumexp(K + f[:, None], dim=0)
    P = torch.exp(f[:, None] + K + g[None, :])
    return (P * M).sum()


def sliced_wasserstein(x, y, n_proj=64, p=2):
    """Differentiable sliced Wasserstein distance averaged over random 1D unit projections.

    Parameters
    ----------
    x : torch.Tensor
        Source feature matrix of shape ``(N, D)``.
    y : torch.Tensor
        Target feature matrix of shape ``(M, D)``.
    n_proj : int, default=64
        Number of random unit-sphere projection directions sampled per evaluation.
    p : int, default=2
        Order :math:`p` of the 1D Wasserstein distance (:math:`W_p`).

    Returns
    -------
    torch.Tensor
        Differentiable scalar :math:`p`-sliced Wasserstein distance.
    """
    d = x.shape[1]
    theta = torch.randn(d, n_proj, device=x.device, dtype=x.dtype)
    theta = theta / theta.norm(dim=0, keepdim=True)
    xp = x @ theta  # [n, n_proj]
    yp = y @ theta  # [m, n_proj]
    xp_sorted = torch.sort(xp, dim=0).values
    yp_sorted = torch.sort(yp, dim=0).values
    # match sample counts by interpolation if n != m
    n, m = xp.shape[0], yp.shape[0]
    if n != m:
        q = torch.linspace(0, 1, steps=min(n, m), device=x.device)
        xp_sorted = _quantile_interp(xp_sorted, q)
        yp_sorted = _quantile_interp(yp_sorted, q)
    return ((xp_sorted - yp_sorted).abs() ** p).mean()


def _quantile_interp(sorted_vals, q):
    # sorted_vals [n, P] sorted ascending; q in [0,1] [Q] -> [Q, P]
    n = sorted_vals.shape[0]
    idx = q * (n - 1)
    lo = idx.floor().long().clamp(0, n - 1)
    hi = idx.ceil().long().clamp(0, n - 1)
    frac = (idx - lo).unsqueeze(1)
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def mmd_rbf(x, y, sigmas=(1.0, 2.0, 5.0, 10.0)):
    r"""Multi-bandwidth radial-basis-function squared maximum mean discrepancy (:math:`\mathrm{MMD}^2`).

    Parameters
    ----------
    x : torch.Tensor
        Source feature matrix of shape ``(N, D)``.
    y : torch.Tensor
        Target feature matrix of shape ``(M, D)``.
    sigmas : Sequence[float], default=(1.0, 2.0, 5.0, 10.0)
        Gaussian kernel bandwidth multipliers :math:`\sigma` averaged in the multi-scale RBF kernel.

    Returns
    -------
    torch.Tensor
        Differentiable scalar :math:`\mathrm{MMD}^2` discrepancy.
    """
    xx = _pairwise_sqdist(x, x)
    yy = _pairwise_sqdist(y, y)
    xy = _pairwise_sqdist(x, y)
    out = 0.0
    for s in sigmas:
        g = 1.0 / (2 * s * s)
        out = out + torch.exp(-g * xx).mean() + torch.exp(-g * yy).mean() \
            - 2 * torch.exp(-g * xy).mean()
    return out / len(sigmas)


def morans_i(expr, knn_idx):
    """Mean Moran's :math:`I` spatial autocorrelation averaged across all genes.

    Parameters
    ----------
    expr : torch.Tensor
        Gene expression matrix of shape ``(N, G)``.
    knn_idx : torch.Tensor
        Spatial nearest-neighbor index tensor of shape ``(N, k)``.

    Returns
    -------
    torch.Tensor
        Scalar mean Moran's :math:`I` across the :math:`G` genes.
    """
    N, G = expr.shape
    x = expr - expr.mean(0, keepdim=True)
    denom = (x ** 2).sum(0) + 1e-8                 # [G]
    # neighbor sum of x
    x_nbr = x[knn_idx].sum(1)                       # [N,G]
    num = (x * x_nbr).sum(0)                         # [G]
    k = knn_idx.shape[1]
    W = N * k
    I = (N / W) * (num / denom)
    return I.mean()
