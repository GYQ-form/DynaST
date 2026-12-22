"""Distribution-level losses for the no-pointwise-correspondence setting (C1).

Because different time points are different individuals, we supervise with
distribution / OT metrics rather than per-spot MSE:
  * sinkhorn_ot   : entropic-regularized OT (uses POT if available, else a
                    self-contained Sinkhorn fallback)
  * sliced_wasserstein : cheap marginal OT via random 1-D projections
  * mmd_rbf       : maximum mean discrepancy with an RBF kernel
  * morans_i      : spatial autocorrelation, for a structure-consistency term

OT appears in the training loss only; inference is OT-free.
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
    """Entropic OT distance between empirical samples x [n,d], y [m,d].

    Uniform marginals. Uses POT's stabilized sinkhorn2 when available
    (keeps gradients), otherwise a compact log-domain Sinkhorn.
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
    """Sliced-Wasserstein distance: average 1-D Wasserstein over random
    projections. x [n,d], y [m,d]. Cheap and differentiable."""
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
    """RBF-kernel MMD^2 between x [n,d], y [m,d] (multi-bandwidth)."""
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
    """Mean Moran's I across genes for spatial-structure consistency.

    expr [N,G], knn_idx [N,k] (binary adjacency via KNN). Returns scalar
    (mean over genes). Used as ``|I_pred - I_true|`` in the loss.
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
