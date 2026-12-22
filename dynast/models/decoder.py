r"""Stage 1 generative count and continuous expression decoders.

Maps latent transcriptional states :math:`\mathbf{z} \in \mathbb{R}^d` back to
gene-expression space under either probabilistic count likelihoods
(``"ZINB"``, ``"NB"``, ``"Gaussian"``) or deterministic regression objectives
(``"MSE"``, ``"Huber"``). Under the default zero-inflated negative binomial
(``"ZINB"``) parameterization, per-cell library size :math:`s_i` scales the
decoded rate :math:`\mu_{ig}`:

.. math::

   p(x_{ig} \mid \mathbf{z}_i, s_i)
   = \pi_{ig}\,\delta_0(x_{ig}) + (1 - \pi_{ig})\,\mathrm{NB}\!\left(x_{ig};\,\mu_{ig} s_i,\,\theta_g\right).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8

_PROB = ("NB", "ZINB", "Gaussian")
_DET = ("MSE", "Huber")


def nb_log_prob(x, mu, theta):
    r"""Elementwise negative-binomial log-likelihood :math:`\log \mathrm{NB}(x;\,\mu,\,\theta)`.

    Parameters
    ----------
    x : torch.Tensor
        Observed non-negative counts of shape ``(N, G)``.
    mu : torch.Tensor
        Library-scaled mean parameter :math:`\mu > 0` of shape ``(N, G)``.
    theta : torch.Tensor
        Gene-specific inverse-dispersion parameter :math:`\theta > 0` broadcastable to ``(N, G)``.

    Returns
    -------
    torch.Tensor
        Elementwise log-probabilities of shape ``(N, G)``.
    """
    theta = theta + _EPS
    log_theta_mu = torch.log(theta + mu + _EPS)
    return (
        torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
        + theta * (torch.log(theta + _EPS) - log_theta_mu)
        + x * (torch.log(mu + _EPS) - log_theta_mu)
    )


def zinb_log_prob(x, mu, theta, pi_logit):
    r"""Numerically stable zero-inflated negative-binomial log-likelihood.

    Evaluates the piecewise log-density using the dropout logit ``pi_logit``:

    - For :math:`x = 0`: :math:`\operatorname{logaddexp}(\eta_\pi, \log \mathrm{NB}(0; \mu, \theta)) - \operatorname{softplus}(\eta_\pi)`
    - For :math:`x > 0`: :math:`-\operatorname{softplus}(\eta_\pi) + \log \mathrm{NB}(x; \mu, \theta)`

    where :math:`\eta_\pi` denotes ``pi_logit`` and :math:`\pi = \sigma(\eta_\pi)`.

    Parameters
    ----------
    x : torch.Tensor
        Observed non-negative transcript counts of shape ``(N, G)``.
    mu : torch.Tensor
        Library-scaled negative-binomial mean :math:`\mu > 0` of shape ``(N, G)``.
    theta : torch.Tensor
        Gene-specific inverse-dispersion parameter :math:`\theta > 0` broadcastable to ``(N, G)``.
    pi_logit : torch.Tensor
        Zero-inflation dropout logits :math:`\eta_\pi` of shape ``(N, G)``.

    Returns
    -------
    torch.Tensor
        Elementwise ZINB log-probabilities of shape ``(N, G)``.
    """
    theta = theta + _EPS
    log_theta_mu = torch.log(theta + mu + _EPS)
    nb_zero = theta * (torch.log(theta + _EPS) - log_theta_mu)  # NB log-prob at 0
    sp_pi = F.softplus(pi_logit)
    zero_case = torch.logaddexp(pi_logit, nb_zero) - sp_pi
    pos_case = -sp_pi + nb_log_prob(x, mu, theta)
    return torch.where(x < _EPS, zero_case, pos_case)


class ExpressionDecoder(nn.Module):
    """Multi-layer perceptron generative decoder supporting count and continuous likelihoods.

    Parameters
    ----------
    d_latent : int
        Input latent dimension :math:`d`.
    n_genes : int
        Number of output genes :math:`G`.
    hidden : int, default=256
        Hidden layer width.
    likelihood : {"ZINB", "NB", "Gaussian", "MSE", "Huber"}, default="NB"
        Output distribution or regression loss family.
    depth : int, default=2
        Number of hidden MLP layers.
    use_dropout_head : bool, default=True
        Include an auxiliary zero-expression classification head for continuous likelihoods.
    n_batch : int, default=0
        Optional number of batch embeddings for batch-conditioned decoding.
    batch_emb_dim : int, default=0
        Dimension of optional batch embeddings.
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
        r"""Decode latent states ``z`` of shape ``(N, d_latent)`` into distribution parameters.

        Parameters
        ----------
        z : torch.Tensor
            Latent transcriptional coordinates of shape ``(N, d_latent)``.
        size_factor : torch.Tensor, optional
            Per-cell library-size scaling factor of shape ``(N, 1)`` or ``(N,)``
            multiplying the decoded normalized rate :math:`\mu`.
        b_idx : int or torch.Tensor, optional
            Optional batch index for batch-conditioned decoding.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary of decoded parameters (``"mu"``, and where applicable
            ``"theta"``, ``"pi_logit"``, ``"var"``, or ``"dropout_logit"``).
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
        """Compute negative log-likelihood or regression loss against observed expression.

        Parameters
        ----------
        out : dict[str, torch.Tensor]
            Parameter dictionary produced by :meth:`forward`.
        x_obs : torch.Tensor
            Observed per-cell expression or raw count matrix of shape ``(N, G)``.

        Returns
        -------
        torch.Tensor
            Scalar reconstruction loss summed across genes and averaged across cells.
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
        r"""Return differentiable expected expression from decoded distribution parameters.

        Parameters
        ----------
        out : dict[str, torch.Tensor]
            Parameter dictionary produced by :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Expected expression matrix of shape ``(N, G)`` (:math:`(1 - \pi)\mu` for
            ``"ZINB"``, :math:`\mu` otherwise).
        """
        mu = out["mu"]
        if self.likelihood == "ZINB":
            return (1.0 - torch.sigmoid(out["pi_logit"])) * mu
        return mu

    @torch.no_grad()
    def expected(self, out):
        """Return detached evaluation-time point estimate of gene expression.

        Parameters
        ----------
        out : dict[str, torch.Tensor]
            Parameter dictionary produced by :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Detached expected expression matrix of shape ``(N, G)``.
        """
        mu = self.mean(out)
        if self.use_dropout_head and "dropout_logits" in out:
            dropout_prob = torch.sigmoid(out["dropout_logits"])  # [.,G]
            dropout_mask = (dropout_prob < 0.5).float()          # 1=keep, 0=zero
            mu = mu * dropout_mask
        return mu
