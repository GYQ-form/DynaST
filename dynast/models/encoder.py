"""Stage 1 variational encoders mapping per-cell gene counts onto a shared latent manifold.

DynaST uses the graph-free :class:`FeedForwardEncoder` by default so that single-cell
transcriptional states are embedded without spatial neighborhood oversmoothing,
leaving continuous 3D morphogenetic coupling to Stage 2. An optional
:class:`SpatialEncoder` with distance-weighted local :math:`k`-NN attention is
also provided for spatially pooled representations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Single linear projection block with optional batch normalization and activation.

    Parameters
    ----------
    in_ch : int
        Number of input feature channels.
    out_ch : int
        Number of output feature channels.
    bn : bool, default=False
        Apply 1D batch normalization along the channel dimension when ``True``.
    act : torch.nn.Module, optional
        Elementwise activation module (e.g., ``nn.ELU()``, ``nn.SiLU()``).
    """
    def __init__(self, in_ch, out_ch, bn=False, act=None):
        super().__init__()
        self.linear = nn.Linear(in_ch, out_ch)
        self.bn = nn.BatchNorm1d(out_ch) if bn else None
        self.act = act

    def forward(self, x):
        """Apply linear projection, optional batch normalization, and activation.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape ``(N, in_ch)`` or ``(N, k, in_ch)``.

        Returns
        -------
        torch.Tensor
            Projected tensor with trailing dimension ``out_ch``.
        """
        x = self.linear(x)
        if self.bn is not None:
            shape = x.shape
            x = self.bn(x.reshape(-1, shape[-1])).reshape(shape)
        if self.act is not None:
            x = self.act(x)
        return x


class AttentivePooling(nn.Module):
    """Softmax-weighted attention pooling across local :math:`k`-nearest neighbors.

    Parameters
    ----------
    in_ch : int
        Input channel dimension of each neighbor feature vector.
    out_ch : int
        Output channel dimension after attentive aggregation and projection.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.score_fn = nn.Sequential(nn.Linear(in_ch, in_ch, bias=False),
                                      nn.Softmax(dim=1))
        self.mlp = MLP(in_ch, out_ch)

    def forward(self, x):            # x: [N, k, C]
        """Pool local neighbor features via learned softmax attention weights.

        Parameters
        ----------
        x : torch.Tensor
            Neighbor feature tensor of shape ``(N, k, in_ch)``.

        Returns
        -------
        torch.Tensor
            Aggregated per-cell representation of shape ``(N, out_ch)``.
        """
        scores = self.score_fn(x)    # [N, k, C]
        feat = torch.sum(scores * x, dim=1)  # [N, C]
        return self.mlp(feat)


def gather_neighbour(point_features, neighbor_idx):
    """Gather local neighbor feature slices using spatial k-NN index tensor.

    Parameters
    ----------
    point_features : torch.Tensor
        Per-cell feature matrix of shape ``(N, C)``.
    neighbor_idx : torch.Tensor
        Integer neighbor index matrix of shape ``(N, k)``.

    Returns
    -------
    torch.Tensor
        Gathered neighbor feature tensor of shape ``(N, k, C)``.
    """
    return point_features[neighbor_idx]


class SpatialEncoder(nn.Module):
    r"""Optional graph-based Stage 1 encoder with distance-weighted local :math:`k`-NN attention.

    Aggregates per-cell expression features with relative 2D/3D spatial offsets
    :math:`\Delta \mathbf{x}_{ij}` and Euclidean distances :math:`\lVert \Delta \mathbf{x}_{ij} \rVert_2`
    across ``k`` nearest neighbors before projecting onto the latent space.

    Parameters
    ----------
    n_genes : int
        Number of input genes :math:`G`.
    d_latent : int
        Latent embedding dimension :math:`d`.
    k : int
        Number of spatial nearest neighbors aggregated per cell.
    coord_dim : int, default=3
        Spatial coordinate dimensionality :math:`C \in \{2, 3\}`.
    hidden : int, default=128
        Hidden channel width of the local attention layers.
    n_time : int, default=8
        Number of discrete time embeddings when ``use_time_emb=True``.
    n_batch : int, default=1
        Number of batch embeddings when ``use_batch_emb=True``.
    use_distance_edges : bool, default=True
        Concatenate relative spatial offsets and Euclidean distances onto neighbor features.
    variational : bool, default=False
        Output Gaussian posterior ``(z, mu, logvar)`` when ``True``.
    use_time_emb : bool, default=False
        Condition latent projection on discrete snapshot index ``t_idx``.
    use_batch_emb : bool, default=False
        Condition latent projection on batch index ``b_idx``.
    count_input : bool, default=False
        Apply :math:`\log(1 + x)` transformation to raw count inputs before pooling.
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
        """Encode expression, spatial coordinates, and k-NN indices into latent representations.

        Parameters
        ----------
        expr : torch.Tensor
            Per-cell expression matrix of shape ``(N, G)``.
        coords : torch.Tensor
            Spatial coordinates of shape ``(N, coord_dim)``.
        knn_idx : torch.Tensor
            Integer nearest-neighbor index tensor of shape ``(N, k)``.
        t_idx : int or torch.Tensor, default=0
            Optional discrete snapshot time index.
        b_idx : int or torch.Tensor, default=0
            Optional discrete batch index.

        Returns
        -------
        z : torch.Tensor
            Latent representation of shape ``(N, d_latent)``.
        mu : torch.Tensor, optional
            Posterior mean of shape ``(N, d_latent)``, returned when ``variational=True``.
        logvar : torch.Tensor, optional
            Posterior log-variance of shape ``(N, d_latent)``, returned when ``variational=True``.
        """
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
    r"""Default graph-free Stage 1 count encoder.

    Maps per-cell raw counts (transformed internally via :math:`\log(1 + x)` when
    ``count_input=True``) or normalized expression features through a multi-layer
    perceptron into either a deterministic latent vector :math:`\mathbf{z} \in \mathbb{R}^d`
    or Gaussian posterior parameters :math:`(\boldsymbol{\mu}_z, \log \boldsymbol{\sigma}_z^2)`.

    Parameters
    ----------
    n_genes : int
        Number of input genes :math:`G`.
    d_latent : int
        Latent embedding dimension :math:`d`.
    hidden : int, default=256
        Hidden layer width.
    depth : int, default=2
        Number of hidden MLP blocks.
    n_time : int, default=8
        Number of discrete time embeddings when ``use_time_emb=True``.
    n_batch : int, default=1
        Number of batch embeddings when ``use_batch_emb=True``.
    variational : bool, default=False
        If ``True``, output posterior ``(mu, logvar)`` and sample :math:`\mathbf{z}` via
        the reparameterization trick.
    use_time_emb : bool, default=False
        Condition the encoder on snapshot time index ``t_idx``.
    use_batch_emb : bool, default=False
        Condition the encoder on batch index ``b_idx``.
    count_input : bool, default=False
        Apply :math:`\log(1 + x)` stabilized transformation to raw count inputs.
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
        """Encode per-cell expression into latent states.

        Parameters
        ----------
        expr : torch.Tensor
            Input expression matrix of shape ``(N, G)``.
        coords : torch.Tensor, optional
            Unused placeholder accepted for interface compatibility with :class:`SpatialEncoder`.
        knn_idx : torch.Tensor, optional
            Unused placeholder accepted for interface compatibility with :class:`SpatialEncoder`.
        t_idx : int or torch.Tensor, default=0
            Optional snapshot time index used when ``use_time_emb=True``.
        b_idx : int or torch.Tensor, default=0
            Optional batch index used when ``use_batch_emb=True``.

        Returns
        -------
        z : torch.Tensor
            Sampled or deterministic latent representation of shape ``(N, d_latent)``.
        mu : torch.Tensor, optional
            Posterior mean of shape ``(N, d_latent)``, returned when ``variational=True``.
        logvar : torch.Tensor, optional
            Posterior log-variance of shape ``(N, d_latent)``, returned when ``variational=True``.
        """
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
