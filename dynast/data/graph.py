"""Graph construction: cKDTree KNN over spatial coordinates.

Reuses SpaLP's approach (``SpaLP.utils.build_neighbor_idx``): a cKDTree query
with ``workers=-1`` for million-cell scalability, dropping the self index.
We additionally keep coordinates so the encoder can build distance-weighted
edges (the upgrade over vanilla SpaLP, which discards geometry).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree


def build_neighbor_idx(coords: np.ndarray, k: int) -> torch.Tensor:
    """coords [N,C] -> neighbor index [N,k] (long), excluding self."""
    coords = np.asarray(coords)
    tree = cKDTree(coords)
    # query k+1 then drop self (col 0)
    _, idx = tree.query(coords, k=k + 1, workers=-1)
    if idx.ndim == 1:  # k+1 == 1 edge case
        idx = idx[:, None]
    idx = idx[:, 1:]
    return torch.as_tensor(idx, dtype=torch.long)


@dataclass
class Graph:
    """One time point's tensors, moved to a device.

    expr      [N,G]  float32 expression target (raw counts for the NB/ZINB head)
    feat      [N,G'] float32 ENCODER input (normalized features; on simulated
                     data feat == expr so behavior is unchanged). Decoupling the
                     encoder input from the decoder target is the SpaLP-style
                     real-data upgrade (design §3).
    coords    [N,C]  float32 coordinates (flowed geometry at this t)
    knn_idx   [N,k]  long neighbor indices
    t_idx     scalar int time index (for embedding / conditioning)
    domain    [N]    long domain label (used for domain-aggregation path)
    size_factor [N,1] float32 per-cell library-size offset for the decoder
                     (counts ~ mu * size_factor; 1.0 on simulated data).
    mu_clean  [N,G]  optional clean expected expression from simulation.
    """
    expr: torch.Tensor
    feat: torch.Tensor
    coords: torch.Tensor
    knn_idx: torch.Tensor
    t_idx: int
    time: float
    domain: torch.Tensor | None = None
    size_factor: torch.Tensor | None = None
    mu_clean: torch.Tensor | None = None

    def to(self, device):
        self.expr = self.expr.to(device)
        self.feat = self.feat.to(device)
        self.coords = self.coords.to(device)
        self.knn_idx = self.knn_idx.to(device)
        if self.domain is not None:
            self.domain = self.domain.to(device)
        if self.size_factor is not None:
            self.size_factor = self.size_factor.to(device)
        if self.mu_clean is not None:
            self.mu_clean = self.mu_clean.to(device)
        return self


def build_graph(adata, k: int = 12, spatial_key: str = "spatial",
                feat_key: str | None = None, device=None) -> Graph:
    """Build one time point's graph.

    feat_key: obsm key holding the normalized ENCODER features. When None (the
    simulated default) the encoder eats ``adata.X`` directly, so ``feat==expr``
    and behavior is unchanged. On real data pass ``feat_key='feat'`` so the
    encoder sees log1p-normalized expression while the decoder still targets the
    raw counts in ``adata.X``.
    """
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    expr = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    if feat_key is not None and feat_key in adata.obsm:
        F = adata.obsm[feat_key]
        if hasattr(F, "toarray"):
            F = F.toarray()
        feat = torch.as_tensor(np.asarray(F), dtype=torch.float32)
    else:
        feat = expr
    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float32)
    knn_idx = build_neighbor_idx(coords, k)
    domain = None
    if "domain" in adata.obs:
        domain = torch.as_tensor(adata.obs["domain"].to_numpy(), dtype=torch.long)
    size_factor = None
    if "size_factor" in adata.obs:
        sf = adata.obs["size_factor"].to_numpy().astype(np.float32)
        size_factor = torch.as_tensor(sf, dtype=torch.float32).reshape(-1, 1)
    mu_clean = None
    if "mu_true" in adata.layers:
        mu = adata.layers["mu_true"]
        if hasattr(mu, "toarray"):
            mu = mu.toarray()
        mu_clean = torch.as_tensor(np.asarray(mu), dtype=torch.float32)
    t_idx = int(adata.obs["time_idx"].iloc[0]) if "time_idx" in adata.obs else 0
    time = float(adata.obs["time"].iloc[0]) if "time" in adata.obs else float(t_idx)
    g = Graph(expr=expr, feat=feat, coords=torch.as_tensor(coords),
              knn_idx=knn_idx, t_idx=t_idx, time=time, domain=domain,
              size_factor=size_factor, mu_clean=mu_clean)
    if device is not None:
        g.to(device)
    return g
