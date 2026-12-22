"""Stage 1/3 decoder: lightweight MLP head.

Per the technical-route correction (sec. 5.2): the input is an information-rich
latent z, so this is just an autoencoder inverse. We deliberately do NOT use
NTF's hash-grid / PSF / heteroscedastic-variance machinery (that exists to solve
the much harder bare-coordinate -> expression problem).

Two decoder families, both selectable (do not delete one when comparing):
  * probabilistic ("NB" / "ZINB" / "Gaussian"): trained by negative
    log-likelihood; zero-inflation is a *data* property handled by the
    likelihood, not decoder complexity.
  * deterministic ("MSE" / "Huber"): a plain MLP with a point (softplus) output,
    trained by a regression loss. No sampling randomness.

Both expose a differentiable ``mean(out)`` (point estimate used by the
distribution losses during training) and a no-grad ``expected(out)`` for eval.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8

_PROB = ("NB", "ZINB", "Gaussian")
_DET = ("MSE", "Huber")


def nb_log_prob(x, mu, theta):
    """Negative-Binomial log-likelihood, elementwise. theta = dispersion (size)."""
    theta = theta + _EPS
    log_theta_mu = torch.log(theta + mu + _EPS)
    return (
        torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
        + theta * (torch.log(theta + _EPS) - log_theta_mu)
        + x * (torch.log(mu + _EPS) - log_theta_mu)
    )


def zinb_log_prob(x, mu, theta, pi_logit):
    """Zero-inflated NB log-likelihood. pi_logit: logit of the zero-inflation prob.

    Standard (scVI) numerically-stable form. Let s = softplus.
    - ``x == 0``: ``logaddexp(pi_logit, nb_zero) - softplus(pi_logit)``
    - ``x > 0``: ``-softplus(pi_logit) + nb_log_prob(x)``

    where ``nb_zero`` is the NB log-probability evaluated at 0.
    """
    theta = theta + _EPS
    log_theta_mu = torch.log(theta + mu + _EPS)
    nb_zero = theta * (torch.log(theta + _EPS) - log_theta_mu)  # NB log-prob at 0
    sp_pi = F.softplus(pi_logit)
    zero_case = torch.logaddexp(pi_logit, nb_zero) - sp_pi
    pos_case = -sp_pi + nb_log_prob(x, mu, theta)
    return torch.where(x < _EPS, zero_case, pos_case)


class ExpressionDecoder(nn.Module):
    """Lightweight MLP decoder. ``likelihood`` selects the head/loss family.

    likelihood in {"NB","ZINB","Gaussian"} -> probabilistic (NLL training)
    likelihood in {"MSE","Huber"}          -> deterministic (regression)
    """

    def __init__(self, d_latent, n_genes, hidden=256, likelihood="NB",
                 depth=2, use_dropout_head=True, n_batch=0,
                 batch_emb_dim=0):
        super().__init__()
        assert likelihood in _PROB + _DET, f"unknown likelihood {likelihood}"
        self.likelihood = likelihood
        self.deterministic = likelihood in _DET
        self.use_dropout_head = use_dropout_head
        self.n_genes = n_genes
        self.batch_emb = (nn.Embedding(n_batch, batch_emb_dim)
                          if n_batch and batch_emb_dim else None)
        net_in = d_latent + (batch_emb_dim if self.batch_emb is not None else 0)
        layers, in_ch = [], net_in
        for _ in range(depth):
            layers += [nn.Linear(in_ch, hidden), nn.ReLU()]
            in_ch = hidden
        self.net = nn.Sequential(*layers)
        self.mu_head = nn.Linear(hidden, n_genes)
        if likelihood == "ZINB":
            self.pi_head = nn.Linear(hidden, n_genes)
        if likelihood in ("NB", "ZINB"):
            self.log_theta = nn.Parameter(torch.zeros(n_genes))
        if likelihood == "Gaussian":
            self.log_sigma = nn.Parameter(torch.zeros(n_genes))
        # dropout head: independent per-gene binary classifier (NTF paradigm)
        if use_dropout_head:
            dropout_layers = []
            in_ch = net_in
            for _ in range(depth):
                dropout_layers += [nn.Linear(in_ch, hidden), nn.ReLU()]
                in_ch = hidden
            dropout_layers.append(nn.Linear(hidden, n_genes))
            self.dropout_net = nn.Sequential(*dropout_layers)

    def _condition(self, z, b_idx=None):
        if self.batch_emb is None:
            return z
        if b_idx is None:
            raise ValueError("b_idx is required for batch-conditioned decoder")
        if torch.is_tensor(b_idx):
            b_ids = b_idx.to(device=z.device, dtype=torch.long).reshape(-1)
        else:
            b_ids = torch.full((z.shape[0],), int(b_idx), device=z.device,
                               dtype=torch.long)
        return torch.cat([z, self.batch_emb(b_ids)], dim=-1)

    def forward(self, z, size_factor=None, b_idx=None):
        """Decode latent z [.,d] -> distribution params.

        size_factor [.,1] (optional): per-cell library size. For count
        likelihoods (NB/ZINB) the softplus output is a normalized RATE and the
        mean is scaled to count space as ``mu * size_factor`` (scVI paradigm),
        so the head can be trained against RAW counts while the latent stays on
        a normalized scale. None (simulated default) leaves mu unscaled.
        """
        zc = self._condition(z, b_idx=b_idx)
        h = self.net(zc)
        # softplus keeps the point estimate non-negative (counts are >= 0)
        mu = F.softplus(self.mu_head(h)) + _EPS       # [.,G]
        if size_factor is not None and self.likelihood in ("NB", "ZINB"):
            mu = mu * size_factor
        out = {"mu": mu}
        if self.likelihood in ("NB", "ZINB"):
            out["theta"] = self.log_theta.exp()
        if self.likelihood == "ZINB":
            out["pi_logit"] = self.pi_head(h)
        if self.likelihood == "Gaussian":
            out["sigma"] = self.log_sigma.exp()
        if self.use_dropout_head:
            out["dropout_logits"] = self.dropout_net(zc)  # [.,G] raw logits
        return out

    def loss(self, out, x_obs):
        """Training loss: NLL (probabilistic) or regression (deterministic).

        Both are summed over genes then averaged over cells, to keep the
        magnitude comparable across decoder families.
        """
        mu = out["mu"]
        if self.likelihood == "NB":
            ll = nb_log_prob(x_obs, mu, out["theta"])
            return -ll.sum(-1).mean()
        if self.likelihood == "ZINB":
            ll = zinb_log_prob(x_obs, mu, out["theta"], out["pi_logit"])
            return -ll.sum(-1).mean()
        if self.likelihood == "Gaussian":
            sigma = out["sigma"]
            ll = -0.5 * (((x_obs - mu) / sigma) ** 2) - torch.log(sigma) - 0.9189385
            return -ll.sum(-1).mean()
        if self.likelihood == "MSE":
            return ((mu - x_obs) ** 2).sum(-1).mean()
        if self.likelihood == "Huber":
            return F.huber_loss(mu, x_obs, delta=1.0, reduction="none").sum(-1).mean()
        raise ValueError(self.likelihood)

    def mean(self, out):
        """Differentiable point estimate (used by distribution losses in
        training). For ZINB the mean is (1-pi)*mu; otherwise mu."""
        mu = out["mu"]
        if self.likelihood == "ZINB":
            return (1.0 - torch.sigmoid(out["pi_logit"])) * mu
        return mu

    @torch.no_grad()
    def expected(self, out):
        """No-grad point estimate for evaluation/inference.

        If dropout head is enabled, apply the learned dropout mask: cells with
        predicted dropout prob < 0.5 keep their expression, others are zeroed
        (NTF paradigm).
        """
        mu = self.mean(out)
        if self.use_dropout_head and "dropout_logits" in out:
            dropout_prob = torch.sigmoid(out["dropout_logits"])  # [.,G]
            dropout_mask = (dropout_prob < 0.5).float()          # 1=keep, 0=zero
            mu = mu * dropout_mask
        return mu
