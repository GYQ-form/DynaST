"""Stage 1 pretraining: spatial autoencoder (encoder + lightweight decoder).

This is "spatial self-encoding" with no time component, so it is
embarrassingly parallel across time points and uses shared (amortized)
weights, giving a latent space that is comparable across time points for
Stage 2 to learn dynamics on.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.decoder import ExpressionDecoder
from ..models.encoder import SpatialEncoder


def spatial_smoothness(z, knn_idx):
    """||z_i - mean_{j in knn} z_j||^2 — encourage spatially smooth latent."""
    z_nbr = z[knn_idx].mean(1)
    return ((z - z_nbr) ** 2).sum(-1).mean()


def kl_normal(mu, logvar):
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()


def pretrain_autoencoder_minibatch(graphs, encoder, decoder, *, epochs=300,
                                   batch_size=1024, lr=1e-3, weight_decay=0.0,
                                   lr_schedule="none", min_lr_ratio=0.02,
                                   w_kl=1e-3, kl_warmup_epochs=0, w_dropout=0.0,
                                   device="cuda", seed=0, log_every=50,
                                   verbose=True):
    """Random minibatch Stage-1 training for graph-free encoders.

    This mirrors the standalone Stage-1 LOTO search setting:
    full-data minibatch training, scVI-style KL warmup, optional dropout head,
    and timepoint labels reused as batch ids when the decoder is batch-
    conditioned.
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
    """Stage-1 autoencoder pretraining.

    lr_schedule: "none" (constant, original behavior) or "cosine" (anneal lr
    from ``lr`` down to ``lr * min_lr_ratio`` over ``epochs``). On the harder
    G>>d_latent compression the constant-lr/fixed-epoch default under-converges,
    leaving a noisy cross-time latent (the Stage-2 ODE target); cosine annealing
    + a longer budget + light weight decay tightens it.

    kl_warmup_epochs: scVI-style linear KL annealing. When >0 (and the encoder
    is variational) the KL weight ramps 0 -> ``w_kl`` over the first
    ``kl_warmup_epochs`` epochs. This avoids early posterior collapse: a full KL
    from epoch 0 pushes the posterior to the prior before the decoder can use z,
    so the latent goes uninformative. Standard for VAE/scVI count autoencoders.

    w_dropout: weight for the dropout BCE loss (NTF paradigm). When >0 and the
    decoder has a dropout head, trains a per-gene binary classifier to predict
    whether a cell should have zero expression (target=1 if expr==0).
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
            # dropout BCE loss (NTF paradigm)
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
    """Return per-time-point latent tensors {t_idx: z_or_mu [N_t, d]}.

    use_mu=True makes variational encoders return the posterior mean, which is
    the deterministic Stage-2 latent used by default after the requested change.
    """
    encoder.eval()
    out = {}
    for g in graphs:
        g = g.to(device)
        z, mu, _ = encoder(g.feat, g.coords, g.knn_idx, t_idx=g.t_idx)
        out[g.t_idx] = mu if (use_mu and mu is not None) else z
    return out
