"""Stage 1 encoder: SpaLP-style attentive local pooling + distance edges.

Reuses the design of ``code-repo/SpaLP/SpaLP/LP.py`` (MLP, AttentivePooling,
LocalFeatureAggregation) but adds a distance/relative-position edge term, since
the original SpaLP ``gather_neighbour`` discards coordinates. Conditioning by
time/batch embedding is added to absorb batch effects (constraint C3).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_ch, out_ch, bn=False, act=None):
        super().__init__()
        self.linear = nn.Linear(in_ch, out_ch)
        self.bn = nn.BatchNorm1d(out_ch) if bn else None
        self.act = act

    def forward(self, x):
        x = self.linear(x)
        if self.bn is not None:
            shape = x.shape
            x = self.bn(x.reshape(-1, shape[-1])).reshape(shape)
        if self.act is not None:
            x = self.act(x)
        return x


class AttentivePooling(nn.Module):
    """Softmax-weighted pooling over the neighbor axis. From SpaLP.LP."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.score_fn = nn.Sequential(nn.Linear(in_ch, in_ch, bias=False),
                                      nn.Softmax(dim=1))
        self.mlp = MLP(in_ch, out_ch)

    def forward(self, x):            # x: [N, k, C]
        scores = self.score_fn(x)    # [N, k, C]
        feat = torch.sum(scores * x, dim=1)  # [N, C]
        return self.mlp(feat)


def gather_neighbour(point_features, neighbor_idx):
    """point_features [N,C], neighbor_idx [N,k] -> [N,k,C]. From SpaLP.LP."""
    return point_features[neighbor_idx]


class SpatialEncoder(nn.Module):
    """(expr, coords, knn_idx, t_idx) -> latent z [N, d].

    Set ``variational=True`` to output a Gaussian posterior (mu, logvar) for a
    VAE-style latent; ``forward`` then returns z plus (mu, logvar).
    """

    def __init__(self, n_genes, d_latent, k, coord_dim=3, hidden=128,
                 n_time=8, n_batch=1, use_distance_edges=True,
                 variational=False, use_time_emb=False, use_batch_emb=False,
                 count_input=False):
        super().__init__()
        self.use_distance_edges = use_distance_edges
        self.variational = variational
        # scVI paradigm: the encoder eats RAW counts (no pre-normalization in
        # the loader) and applies log(1+x) internally as its FIRST op
        # (scVI's ``log_variational``). Feeding bare counts to a Linear blows up
        # with library-size scale; the in-model log1p both compresses the range
        # and keeps "no external standardization" honest — the only transform is
        # part of the learned model. Library size is recovered by the decoder's
        # size_factor (counts ~ mu * size_factor), so the latent stays on a
        # normalized scale even though the input is counts.
        self.count_input = count_input
        # NOTE: a per-time-point embedding injects an arbitrary learned offset
        # per t that corrupts cross-time latent comparability — exactly the
        # structure the Stage-2 ODE must model. Keep it OFF unless there are
        # genuine cross-time batch effects (real data). Simulated data shares
        # one decoder W*, so both default to False.
        self.use_time_emb = use_time_emb
        self.use_batch_emb = use_batch_emb
        self.feat_mlp = MLP(n_genes, hidden, act=nn.ReLU())
        if use_distance_edges:
            self.edge_mlp = MLP(coord_dim + 1, hidden, act=nn.ReLU())
        self.pool = AttentivePooling(hidden, hidden)
        out_dim = 2 * d_latent if variational else d_latent
        self.to_latent = MLP(hidden, out_dim)
        if use_time_emb:
            self.time_emb = nn.Embedding(n_time, d_latent)
        if use_batch_emb:
            self.batch_emb = nn.Embedding(max(n_batch, 1), d_latent)
        self.d_latent = d_latent

    def _ids(self, idx, N, device):
        if torch.is_tensor(idx):
            return idx.to(device=device, dtype=torch.long).reshape(-1)
        return torch.full((N,), int(idx), device=device, dtype=torch.long)

    def forward(self, expr, coords, knn_idx, t_idx=0, b_idx=0):
        # scVI log_variational: log(1+counts) as the first op when fed raw counts
        x = torch.log1p(expr) if self.count_input else expr
        h = self.feat_mlp(x)                          # [N, hidden]
        h_nbr = gather_neighbour(h, knn_idx)          # [N, k, hidden]
        if self.use_distance_edges:
            rel = coords[knn_idx] - coords[:, None, :]      # [N, k, C]
            dist = rel.norm(dim=-1, keepdim=True)           # [N, k, 1]
            e = self.edge_mlp(torch.cat([rel, dist], dim=-1))  # [N, k, hidden]
            h_nbr = h_nbr + e
        feat = self.pool(h_nbr)                       # [N, hidden]
        out = self.to_latent(feat)                    # [N, out_dim]

        N = expr.shape[0]
        cond = 0.0
        if self.use_time_emb:
            t_ids = self._ids(t_idx, N, expr.device)
            cond = cond + self.time_emb(t_ids)
        if self.use_batch_emb:
            b_ids = self._ids(b_idx, N, expr.device)
            cond = cond + self.batch_emb(b_ids)

        if self.variational:
            mu, logvar = out[:, :self.d_latent], out[:, self.d_latent:]
            mu = mu + cond
            if self.training:
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            else:
                z = mu
            return z, mu, logvar
        z = out + cond
        return z, None, None


class FeedForwardEncoder(nn.Module):
    """No-graph encoder for Stage-1 ablations.

    This keeps the same ``forward`` signature as ``SpatialEncoder`` so the
    training/evaluation code can swap the encoder class without special cases.
    ``coords`` and ``knn_idx`` are intentionally ignored.
    """

    def __init__(self, n_genes, d_latent, hidden=256, depth=2, n_time=8,
                 n_batch=1, variational=False, use_time_emb=False,
                 use_batch_emb=False, count_input=False):
        super().__init__()
        self.variational = variational
        self.count_input = count_input
        self.use_time_emb = use_time_emb
        self.use_batch_emb = use_batch_emb
        self.d_latent = d_latent

        layers = []
        in_ch = n_genes
        for _ in range(depth):
            layers += [nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.ReLU()]
            in_ch = hidden
        self.net = nn.Sequential(*layers)
        out_dim = 2 * d_latent if variational else d_latent
        self.to_latent = nn.Linear(in_ch, out_dim)
        if use_time_emb:
            self.time_emb = nn.Embedding(n_time, d_latent)
        if use_batch_emb:
            self.batch_emb = nn.Embedding(max(n_batch, 1), d_latent)

    def _ids(self, idx, N, device):
        if torch.is_tensor(idx):
            return idx.to(device=device, dtype=torch.long).reshape(-1)
        return torch.full((N,), int(idx), device=device, dtype=torch.long)

    def forward(self, expr, coords=None, knn_idx=None, t_idx=0, b_idx=0):
        x = torch.log1p(expr) if self.count_input else expr
        out = self.to_latent(self.net(x))

        N = expr.shape[0]
        cond = 0.0
        if self.use_time_emb:
            t_ids = self._ids(t_idx, N, expr.device)
            cond = cond + self.time_emb(t_ids)
        if self.use_batch_emb:
            b_ids = self._ids(b_idx, N, expr.device)
            cond = cond + self.batch_emb(b_ids)

        if self.variational:
            mu, logvar = out[:, :self.d_latent], out[:, self.d_latent:]
            mu = mu + cond
            if self.training:
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            else:
                z = mu
            return z, mu, logvar
        return out + cond, None, None
