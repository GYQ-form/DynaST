"""Stage 2 latent dynamics: a Neural ODE in the low-dimensional latent space.

  dz/dt = g_psi(z, phi(X,t), gamma(t), u(t))

phi is the (Lagrangian) flowed coordinate, telling the dynamics "where the
cell is now"; gamma(t) is a Fourier time encoding; u(t) is an optional
perturbation input. Integrated with torchdiffeq.odeint.

On simulated data with identity flow we can omit phi; with rotation+growth we
feed the ground-truth (or Spateo-derived) flow.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.misc import FourierFeatures

try:
    from torchdiffeq import odeint, odeint_adjoint
except Exception:  # pragma: no cover
    odeint = None
    odeint_adjoint = None


class LatentODEFunc(nn.Module):
    """The vector field g_psi. Callable as func(t, z) for odeint.

    Per-step context (phi, u) is set via ``set_context`` before integration
    because torchdiffeq calls func(t, z) with only (t, z). ``phi_fn`` maps a
    scalar t -> [.,C] coordinates; ``u_fn`` maps t -> [.,U] (or None).
    """

    def __init__(self, d_latent, coord_dim=3, hidden=128, n_freqs=8,
                 use_flow=True, u_dim=0, n_domains=0, dom_emb_dim=0):
        super().__init__()
        self.use_flow = use_flow
        self.u_dim = u_dim
        self.time_enc = FourierFeatures(n_freqs=n_freqs)
        in_dim = d_latent + self.time_enc.out_dim
        if use_flow:
            in_dim += coord_dim
        if u_dim > 0:
            in_dim += u_dim
        # per-domain dynamics: the integrated state is a [n_domains, d] matrix
        # (row i == domain i), so a learned per-domain embedding conditions the
        # SHARED vector field on which domain a row belongs to -> each domain
        # gets its OWN dz/dt while the backbone weights stay shared (data
        # efficient vs. n_domains separate nets, which under-train with few
        # cells/domain). Active only when n_domains>0 and dom_emb_dim>0.
        self.per_domain = n_domains > 0 and dom_emb_dim > 0
        if self.per_domain:
            self.dom_emb = nn.Embedding(n_domains, dom_emb_dim)
            self.register_buffer("_dom_ids", torch.arange(n_domains),
                                 persistent=False)
            in_dim += dom_emb_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, d_latent),
        )
        # zero-init the last layer so the field starts near no motion; with an
        # anchor set (set_anchor) zero residual means dz/dt == v_anchor, i.e. the
        # latent linear-interp baseline IS the model's default at init.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._phi_fn = None
        self._u_fn = None
        self._anchor_fn = None
        self._context_dom_ids = None

    def set_context(self, phi_fn=None, u_fn=None):
        self._phi_fn = phi_fn
        self._u_fn = u_fn
        return self

    def set_domain(self, dom_ids=None):
        """Set row-aligned domain labels for particle-level integration.

        With no explicit labels, a ``[n_domains, d]`` state keeps the historical
        row ``d == domain d`` convention. Particle states instead pass one fixed
        label per row; all particles still share this vector field.
        """
        self._context_dom_ids = (None if dom_ids is None else
                                  torch.as_tensor(dom_ids, dtype=torch.long))
        return self

    def set_anchor(self, anchor_fn=None):
        """anchor_fn: callable t -> [n_domains, d] continuous per-domain baseline
        latent POSITION (from ``make_pcw_position`` on the visible per-domain
        latent states), or None. When set, the integrated state is the RESIDUAL R,
        the conditioning state is base(t)+R, and the net returns dR/dt; the
        ``integrate`` helper builds R0 and adds the base back. Zero net -> the
        linear latent-interp baseline, preserved exactly by any solver. The base
        is row-aligned with the [n_domains, d] domain-state matrix (no broadcast).
        """
        self._anchor_fn = anchor_fn
        return self

    def forward(self, t, z):
        # t: scalar tensor; z: [., d]. In anchored (residual) mode the integrated
        # state is the RESIDUAL R; the conditioning state is z_cond = base(t) + R
        # and we RETURN dR/dt (== net output). Zero net -> R frozen -> z_cond
        # traces the continuous linear latent baseline exactly (solver-agnostic).
        anchored = self._anchor_fn is not None
        if anchored:
            base = self._anchor_fn(t)                   # [n_domains, d]
            z_cond = base + z if base.shape[0] == z.shape[0] else z
        else:
            z_cond = z
        feats = [z_cond, self.time_enc(t).expand(z_cond.shape[0], -1)]
        if self.use_flow and self._phi_fn is not None:
            feats.append(self._phi_fn(t))
        elif self.use_flow:
            feats.append(torch.zeros(z_cond.shape[0], self.net[0].in_features
                                     - z_cond.shape[1] - self.time_enc.out_dim
                                     - self.u_dim
                                     - (self.dom_emb.embedding_dim
                                        if self.per_domain else 0),
                                     device=z_cond.device))
        if self.u_dim > 0 and self._u_fn is not None:
            feats.append(self._u_fn(t))
        if self.per_domain:
            dom_ids = self._context_dom_ids
            if dom_ids is None and z_cond.shape[0] == self._dom_ids.shape[0]:
                dom_ids = self._dom_ids
            if dom_ids is None or dom_ids.shape[0] != z_cond.shape[0]:
                raise ValueError(
                    "domain-conditioned latent ODE needs one domain id per "
                    f"state row; got {z_cond.shape[0]} rows")
            feats.append(self.dom_emb(dom_ids.to(z_cond.device)))
        return self.net(torch.cat(feats, dim=-1))


def integrate(odefunc: LatentODEFunc, z0, t_eval, method="dopri5",
              adjoint=False, rtol=1e-4, atol=1e-5, dom_ids=None):
    """Integrate the latent dynamics from z0 over the times in t_eval.

    z0: [., d];  t_eval: 1-D tensor of times (must be increasing).
    Returns z_traj [len(t_eval), ., d].

    Anchored (residual) mode: if ``odefunc`` has an anchor set, the ODE integrates
    the RESIDUAL about the continuous linear-interp base: R0 = z0 - base(t0),
    integrate dR/dt, then add base(t) back. Zero net -> exact linear baseline.
    """
    if odeint is None:
        raise ImportError("torchdiffeq is required for integrate()")
    solver = odeint_adjoint if adjoint else odeint
    anchor_fn = getattr(odefunc, "_anchor_fn", None)
    odefunc.set_domain(dom_ids)
    try:
        if anchor_fn is not None:
            base0 = anchor_fn(t_eval[0])
            if base0.shape[0] == z0.shape[0]:
                R0 = z0 - base0
                R_traj = solver(
                    odefunc, R0, t_eval, method=method, rtol=rtol, atol=atol)
                base_traj = torch.stack(
                    [anchor_fn(t_eval[j]) for j in range(len(t_eval))])
                return R_traj + base_traj
        return solver(odefunc, z0, t_eval, method=method, rtol=rtol, atol=atol)
    finally:
        odefunc.set_domain(None)
