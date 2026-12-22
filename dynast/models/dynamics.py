r"""Stage 2 continuous latent transcriptional dynamics via domain-conditioned Neural ODEs.

Models the time evolution of latent transcriptional states :math:`\mathbf{z}(t) \in \mathbb{R}^d`
conditioned on Fourier time encodings :math:`\boldsymbol{\gamma}(t)` and learned
anatomical-domain embeddings :math:`\mathbf{e}_d`:

.. math::

   \frac{d\mathbf{z}}{dt} = f_\theta\!\left(\mathbf{z}(t),\, t,\, \mathbf{e}_d\right).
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
    r"""Domain- and time-conditioned neural vector field :math:`f_\theta(\mathbf{z}, t, \mathbf{e}_d)` for ``torchdiffeq.odeint``.

    Parameters
    ----------
    d_latent : int
        Latent state dimension :math:`d`.
    coord_dim : int, default=3
        Spatial coordinate dimension :math:`C` when ``use_flow=True``.
    hidden : int, default=128
        Hidden width of the SiLU vector-field MLP.
    n_freqs : int, default=8
        Number of octave frequencies in the Fourier time encoding.
    use_flow : bool, default=True
        Condition latent velocity on concurrent spatial coordinates :math:`\mathbf{X}(t)`.
    u_dim : int, default=0
        Dimension of optional external control or perturbation input :math:`\mathbf{u}(t)`.
    n_domains : int, default=0
        Number of anatomical domains or spatial niches.
    dom_emb_dim : int, default=0
        Dimension of learned domain embeddings :math:`\mathbf{e}_d`.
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
        """Attach optional time-varying coordinate and perturbation callables prior to ODE integration.

        Parameters
        ----------
        phi_fn : Callable[[torch.Tensor], torch.Tensor], optional
            Callable mapping scalar time ``t`` to spatial coordinates of shape ``(N, coord_dim)``
            when ``use_flow=True``.
        u_fn : Callable[[torch.Tensor], torch.Tensor], optional
            Callable mapping scalar time ``t`` to external perturbation features of shape ``(N, u_dim)``
            when ``u_dim > 0``.
        """
        self._phi_fn = phi_fn
        self._u_fn = u_fn
        return self

    def set_domain(self, dom_ids=None):
        """Bind row-aligned anatomical domain indices for particle-level integration.

        Parameters
        ----------
        dom_ids : torch.Tensor, optional
            Integer domain index tensor of shape ``(N,)``. Pass ``None`` when rows of
            ``z`` already correspond 1-to-1 with ``0 .. n_domains - 1``.
        """
        self._context_dom_ids = (None if dom_ids is None else
                                  torch.as_tensor(dom_ids, dtype=torch.long))
        return self

    def set_anchor(self, anchor_fn=None):
        r"""Configure optional piecewise-linear anchor trajectory for residual ODE integration.

        When an anchor trajectory :math:`\mathbf{b}(t)` is active, the solver integrates
        the smooth residual :math:`\mathbf{R}(t) = \mathbf{z}(t) - \mathbf{b}(t)` with
        :math:`d\mathbf{R}/dt = f_\theta(\mathbf{b}(t) + \mathbf{R}(t), t, \mathbf{e}_d)`
        and reconstructs :math:`\mathbf{z}(t) = \mathbf{b}(t) + \mathbf{R}(t)`.

        Parameters
        ----------
        anchor_fn : Callable[[torch.Tensor], torch.Tensor], optional
            Baseline interpolator mapping scalar time ``t`` to anchor states of shape
            ``(n_domains, d_latent)`` or ``(N, d_latent)``; pass ``None`` to disable.
        """
        self._anchor_fn = anchor_fn
        return self

    def forward(self, t, z):
        # t: scalar tensor; z: [., d]. In anchored (residual) mode the integrated
        # state is the RESIDUAL R; the conditioning state is z_cond = base(t) + R
        # and we RETURN dR/dt (== net output). Zero net -> R frozen -> z_cond
        # traces the continuous linear latent baseline exactly (solver-agnostic).
        r"""Evaluate instantaneous latent time derivative :math:`d\mathbf{z}/dt` at scalar time ``t``.

        Parameters
        ----------
        t : torch.Tensor
            Scalar evaluation timestamp.
        z : torch.Tensor
            Current latent state (or residual state when anchored) of shape ``(M, d_latent)``.

        Returns
        -------
        torch.Tensor
            Instantaneous latent velocity :math:`d\mathbf{z}/dt` of shape ``(M, d_latent)``.
        """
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
    """Integrate latent transcriptional dynamics from initial state ``z0`` across increasing evaluation times ``t_eval``.

    Parameters
    ----------
    odefunc : LatentODEFunc
        Learned latent vector field.
    z0 : torch.Tensor
        Initial latent state at ``t_eval[0]`` of shape ``(N, d_latent)`` or ``(n_domains, d_latent)``.
    t_eval : torch.Tensor
        Strictly increasing 1D tensor of evaluation times of shape ``(T,)``.
    method : str, default="dopri5"
        ``torchdiffeq.odeint`` numerical solver name (e.g., ``"dopri5"``, ``"rk4"``).
    adjoint : bool, default=False
        Use memory-efficient adjoint backpropagation when ``True``.
    rtol : float, default=1e-4
        Relative solver tolerance.
    atol : float, default=1e-5
        Absolute solver tolerance.
    dom_ids : torch.Tensor, optional
        Per-row domain indices of shape ``(N,)`` for particle-level conditioning.

    Returns
    -------
    torch.Tensor
        Integrated latent trajectory ``z_traj`` of shape ``(T, N, d_latent)`` or ``(T, n_domains, d_latent)``.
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
