"""Stage 1 variational autoencoder pretraining across pooled spatial snapshots.

Trains the Stage 1 count encoder and ZINB/NB/Gaussian expression decoder to map
high-dimensional sparse transcript counts onto a shared low-dimensional latent
manifold prior to Stage 2 dynamical trajectory fitting.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.decoder import ExpressionDecoder
from ..models.encoder import SpatialEncoder


def spatial_smoothness(z, knn_idx):
    r"""Compute local spatial neighborhood latent smoothness penalty.

    Evaluates :math:`\frac{1}{N}\sum_{i=1}^N \lVert \mathbf{z}_i - \frac{1}{k}\sum_{j \in \mathcal{N}_k(i)} \mathbf{z}_j \rVert_2^2`
    over precomputed :math:`k`-nearest spatial neighbors.

    Parameters
    ----------
    z : torch.Tensor
        Cell latent embedding matrix of shape ``(N, d_latent)``.
    knn_idx : torch.Tensor
        Integer neighbor index tensor of shape ``(N, k)``.

    Returns
    -------
    torch.Tensor
        Scalar mean squared neighborhood deviation loss.
    """
    z_nbr = z[knn_idx].mean(1)
    return ((z - z_nbr) ** 2).sum(-1).mean()


def kl_normal(mu, logvar):
    r"""Compute closed-form Gaussian KL divergence against the standard normal prior.

    Evaluates :math:`D_{\mathrm{KL}}\!\left(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right)`
    averaged across cells.

    Parameters
    ----------
    mu : torch.Tensor
        Posterior latent mean tensor of shape ``(N, d_latent)``.
    logvar : torch.Tensor
        Posterior latent log-variance tensor :math:`\log \boldsymbol{\sigma}^2` of shape ``(N, d_latent)``.

    Returns
    -------
    torch.Tensor
        Scalar KL divergence averaged over the batch.
    """
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()


def pretrain_autoencoder_minibatch(graphs, encoder, decoder, *, epochs=300,
                                   batch_size=1024, lr=1e-3, weight_decay=0.0,
                                   lr_schedule="none", min_lr_ratio=0.02,
                                   w_kl=1e-3, kl_warmup_epochs=0, w_dropout=0.0,
                                   device="cuda", seed=0, log_every=50,
                                   verbose=True):
    """Train the default graph-free Stage 1 count-VAE using pooled cell minibatches.

    Pools cells across all visible spatial snapshots in ``graphs`` and optimizes the
    Stage 1 variational lower bound (count negative log-likelihood plus optional KL
    warmup and auxiliary zero-dropout supervision) via shuffled minibatches.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        Visible per-snapshot tensor containers holding ``feat``, ``size_factor``, and ``t_idx``.
    encoder : dynast.models.encoder.FeedForwardEncoder
        Graph-free Stage 1 variational count encoder.
    decoder : dynast.models.decoder.ExpressionDecoder
        Stage 1 generative expression decoder (e.g., ``"ZINB"`` or ``"NB"``).
    epochs : int, default=300
        Number of full-pass minibatch pretraining epochs.
    batch_size : int, default=1024
        Number of pooled cells per stochastic gradient update.
    lr : float, default=1e-3
        Initial Adam learning rate.
    weight_decay : float, default=0.0
        L2 weight decay penalty passed to Adam.
    lr_schedule : {"none", "cosine"}, default="none"
        Learning-rate annealing schedule across ``epochs``.
    min_lr_ratio : float, default=0.02
        Ratio ``eta_min / lr`` at the end of cosine annealing when ``lr_schedule="cosine"``.
    w_kl : float, default=1e-3
        Target weight multiplying :func:`kl_normal` in the Stage 1 ELBO.
    kl_warmup_epochs : int, default=0
        Number of initial epochs over which the KL weight ramps linearly from ``0`` to ``w_kl``
        (``0`` applies full ``w_kl`` immediately).
    w_dropout : float, default=0.0
        Optional weight on class-balanced binary cross-entropy supervision for an
        auxiliary dropout head when ``decoder.use_dropout_head=True``.
    device : str or torch.device, default="cuda"
        Target compute device for tensors and model parameters.
    seed : int, default=0
        Random seed controlling minibatch permutation order.
    log_every : int, default=50
        Epoch interval between printed training progress lines when ``verbose=True``.
    verbose : bool, default=True
        Whether to print periodic loss and learning-rate summaries.

    Returns
    -------
    encoder : dynast.models.encoder.FeedForwardEncoder
        Pretrained Stage 1 encoder on ``device``.
    decoder : dynast.models.decoder.ExpressionDecoder
        Pretrained Stage 1 expression decoder on ``device``.
    history : list[float]
        Cell-weighted mean training loss recorded at each epoch.
    """
    encoder.to(device)
    decoder.to(device)
    xs, sf, tids = [], [], []
    for g in graphs:
        g = g.to(device)
        xs.append(g.feat)
        if g.size_factor is None:
            sf.append(torch.ones((g.feat.shape[0], 1), device=device))
        else:
            sf.append(g.size_factor)
        tids.append(torch.full((g.feat.shape[0],), int(g.t_idx),
                               dtype=torch.long, device=device))
    x_all = torch.cat(xs, dim=0)
    sf_all = torch.cat(sf, dim=0)
    t_all = torch.cat(tids, dim=0)
    n = x_all.shape[0]
    batch_size = min(batch_size, n)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                           lr=lr, weight_decay=weight_decay)
    sched = None
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=lr * min_lr_ratio)
    pos_weight = None
    if w_dropout > 0 and decoder.use_dropout_head:
        nonzero_count = (x_all > 0).sum(0).float()
        zero_count = (x_all == 0).sum(0).float()
        pos_weight = (nonzero_count / (zero_count + 1e-8)).to(device)
    history = []
    for epoch in range(epochs):
        encoder.train(); decoder.train()
        perm = torch.randperm(n, generator=gen, device=device)
        kl_w = w_kl * min(1.0, (epoch + 1) / kl_warmup_epochs) \
            if kl_warmup_epochs and kl_warmup_epochs > 0 else w_kl
        total = 0.0
        n_seen = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_all[idx]
            tb = t_all[idx]
            sfb = sf_all[idx]
            opt.zero_grad()
            z, mu, logvar = encoder(xb, t_idx=tb, b_idx=tb)
            size_factor = sfb if getattr(encoder, "count_input", False) else None
            out = decoder(z, size_factor=size_factor, b_idx=tb)
            loss = decoder.loss(out, xb)
            if encoder.variational and mu is not None:
                loss = loss + kl_w * kl_normal(mu, logvar)
            if w_dropout > 0 and decoder.use_dropout_head and "dropout_logits" in out:
                target_is_zero = (xb == 0).float()
                dropout_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    out["dropout_logits"], target_is_zero, pos_weight=pos_weight)
                loss = loss + w_dropout * dropout_loss
            loss.backward()
            opt.step()
            bs = int(idx.numel())
            total += float(loss.item()) * bs
            n_seen += bs
        if sched is not None:
            sched.step()
        avg = total / max(n_seen, 1)
        history.append(avg)
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
            cur_lr = opt.param_groups[0]["lr"]
            msg = f"[pretrain-mb] epoch {epoch:4d}  loss {avg:.4f}  lr {cur_lr:.2e}"
            print(msg)
    return encoder, decoder, history


def pretrain_autoencoder(graphs, encoder: SpatialEncoder,
                         decoder: ExpressionDecoder, *, epochs=300, lr=1e-3,
                         w_smooth=0.1, w_kl=1e-3, w_dropout=0.0, device="cuda",
                         log_every=50, verbose=True, lr_schedule="none",
                         weight_decay=0.0, min_lr_ratio=0.02, kl_warmup_epochs=0):
    """Train a spatially pooled Stage 1 encoder-decoder via full-snapshot updates.

    Designed for :class:`~dynast.models.encoder.SpatialEncoder`, where each gradient
    step processes a complete spatial snapshot graph ``(feat, coords, knn_idx)`` and
    supports optional local neighborhood smoothness regularization.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        Visible spatial snapshot graphs containing ``feat``, ``coords``, ``knn_idx``,
        ``size_factor``, and ``t_idx``.
    encoder : dynast.models.encoder.SpatialEncoder
        Stage 1 encoder accepting per-snapshot spatial coordinates and ``knn_idx``.
    decoder : dynast.models.decoder.ExpressionDecoder
        Stage 1 generative expression decoder.
    epochs : int, default=300
        Number of pretraining epochs over all snapshots in ``graphs``.
    lr : float, default=1e-3
        Initial Adam learning rate.
    w_smooth : float, default=0.1
        Weight multiplying :func:`spatial_smoothness` on latent embeddings ``z``.
    w_kl : float, default=1e-3
        Target weight multiplying :func:`kl_normal` when ``encoder.variational=True``.
    w_dropout : float, default=0.0
        Optional weight on auxiliary zero-inflation binary cross-entropy loss.
    device : str or torch.device, default="cuda"
        Target compute device.
    log_every : int, default=50
        Epoch interval between printed progress logs when ``verbose=True``.
    verbose : bool, default=True
        Whether to print periodic pretraining diagnostics.
    lr_schedule : {"none", "cosine"}, default="none"
        Learning-rate schedule across ``epochs``.
    weight_decay : float, default=0.0
        L2 weight decay penalty passed to Adam.
    min_lr_ratio : float, default=0.02
        Minimum learning-rate ratio ``eta_min / lr`` under cosine annealing.
    kl_warmup_epochs : int, default=0
        Number of linear KL warmup epochs from ``0`` to ``w_kl``.

    Returns
    -------
    encoder : dynast.models.encoder.SpatialEncoder
        Pretrained Stage 1 spatial encoder on ``device``.
    decoder : dynast.models.decoder.ExpressionDecoder
        Pretrained Stage 1 expression decoder on ``device``.
    history : list[float]
        Snapshot-averaged training loss per epoch.
    """
    encoder.to(device)
    decoder.to(device)
    graphs = [g.to(device) for g in graphs]

    # compute pos_weight for dropout BCE: per-gene nonzero/zero ratio
    pos_weight = None
    if w_dropout > 0 and decoder.use_dropout_head:
        all_expr = torch.cat([g.feat for g in graphs], dim=0)  # [total_cells, G]
        nonzero_count = (all_expr > 0).sum(0).float()  # [G]
        zero_count = (all_expr == 0).sum(0).float()    # [G]
        pos_weight = (nonzero_count / (zero_count + 1e-8)).to(device)

    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                           lr=lr, weight_decay=weight_decay)
    sched = None
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=lr * min_lr_ratio)
    history = []
    for epoch in range(epochs):
        encoder.train(); decoder.train()
        # scVI KL warmup: 0 -> w_kl over kl_warmup_epochs (then held at w_kl)
        if kl_warmup_epochs and kl_warmup_epochs > 0:
            kl_w = w_kl * min(1.0, (epoch + 1) / kl_warmup_epochs)
        else:
            kl_w = w_kl
        total = 0.0
        total_recon = 0.0
        total_dropout = 0.0
        for g in graphs:
            opt.zero_grad()
            # encoder eats normalized features (g.feat == g.expr on sim data);
            # decoder reconstructs raw counts (g.expr) with a library-size offset
            z, mu, logvar = encoder(g.feat, g.coords, g.knn_idx, t_idx=g.t_idx)
            size_factor = g.size_factor if getattr(encoder, "count_input", False) else None
            out = decoder(z, size_factor=size_factor, b_idx=g.t_idx)
            recon = decoder.loss(out, g.feat)
            loss = recon
            if w_smooth > 0:
                loss = loss + w_smooth * spatial_smoothness(z, g.knn_idx)
            if encoder.variational and mu is not None:
                loss = loss + kl_w * kl_normal(mu, logvar)
            # auxiliary zero-dropout BCE supervision
            if w_dropout > 0 and decoder.use_dropout_head and "dropout_logits" in out:
                target_is_zero = (g.feat == 0).float()  # [N,G]
                dropout_loss = F.binary_cross_entropy_with_logits(
                    out["dropout_logits"], target_is_zero, pos_weight=pos_weight)
                loss = loss + w_dropout * dropout_loss
                total_dropout += float(dropout_loss.item())
            loss.backward()
            opt.step()
            total += loss.item()
            total_recon += float(recon.item())
        if sched is not None:
            sched.step()
        avg = total / len(graphs)
        history.append(avg)
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
            cur_lr = opt.param_groups[0]["lr"]
            msg = (f"[pretrain] epoch {epoch:4d}  loss {avg:.4f}  "
                   f"recon {total_recon / len(graphs):.4f}")
            if w_dropout > 0 and decoder.use_dropout_head:
                msg += f"  dropout {total_dropout / len(graphs):.4f}"
            msg += f"  lr {cur_lr:.2e}"
            print(msg)
    return encoder, decoder, history


@torch.no_grad()
def encode_all(graphs, encoder, device="cuda", use_mu=False):
    """Encode every spatial snapshot in ``graphs`` into latent tensors without gradient tracking.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        Spatial snapshot containers to embed.
    encoder : torch.nn.Module
        Trained Stage 1 encoder (:class:`~dynast.models.encoder.FeedForwardEncoder`
        or :class:`~dynast.models.encoder.SpatialEncoder`).
    device : str or torch.device, default="cuda"
        Compute device used during forward evaluation.
    use_mu : bool, default=False
        If ``True`` and ``encoder`` is variational, return posterior means ``mu``
        rather than sampled latent vectors ``z`` (recommended for deterministic
        Stage 2 dynamical fitting and evaluation).

    Returns
    -------
    dict[int, torch.Tensor]
        Mapping ``{t_idx: z_t}`` from integer snapshot index to latent matrix of
        shape ``(N_t, d_latent)``.
    """
    encoder.eval()
    out = {}
    for g in graphs:
        g = g.to(device)
        z, mu, _ = encoder(g.feat, g.coords, g.knn_idx, t_idx=g.t_idx)
        out[g.t_idx] = mu if (use_mu and mu is not None) else z
    return out
