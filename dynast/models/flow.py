r"""Stage 2 physical tissue morphogenesis via domain-conditioned coordinate-flow Neural ODEs.

Evolves 2D or 3D cell coordinates :math:`\mathbf{X}(t) \in \mathbb{R}^C` continuously
along Lagrangian trajectories conditioned on Fourier time encodings and anatomical
domain embeddings :math:`\mathbf{e}_d`:

.. math::

   \frac{d\mathbf{X}}{dt} = v_\phi\!\left(\mathbf{X}(t),\, t,\, \mathbf{e}_d\right).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..utils.misc import FourierFeatures

try:
    from torchdiffeq import odeint
except Exception:  # pragma: no cover
    odeint = None


def make_pcw_position(knots_t, knots_val, device="cpu", dtype=torch.float32):
    """Construct a continuous piecewise-linear baseline interpolator across observed knot times.

    Parameters
    ----------
    knots_t : Sequence[float] or numpy.ndarray
        Strictly increasing observed time knots of shape ``(K,)``.
    knots_val : numpy.ndarray
        Per-domain knot positions of shape ``(K, M, D)``. ``NaN`` entries for domains
        absent at individual time points are skipped per domain.
    device : str or torch.device, default="cpu"
        Target device for evaluated tensors.
    dtype : torch.dtype, default=torch.float32
        Floating-point dtype of returned tensors.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Function mapping scalar time ``t`` to interpolated positions of shape ``(M, D)``,
        clamped outside the observed time interval.
    """
    knots_t = np.asarray(knots_t, dtype=float)
    val = np.asarray(knots_val, dtype=float)            # [K, M, D]
    K, M, D = val.shape
    # Per row, store its valid (t, value) knots, then pad to a common width with
    # STRICTLY-INCREASING FINITE times and value clamped to the last knot, so the
    # bracketing search always finds a valid [lo, hi] with a finite denom. Rows
    # with <2 valid knots become frozen (single value) or zero (absent domain) --
    # both finite, which matters because NaN coords blow up the ODE solver (the
    # adaptive step underflows). Absent domains carry no cells, so their value is
    # irrelevant; it only has to stay finite.
    seg_t = [np.zeros(0) for _ in range(M)]
    seg_b = [np.zeros((0, D)) for _ in range(M)]
    for m in range(M):
        present = ~np.isnan(val[:, m, :]).any(axis=1)
        seg_t[m] = knots_t[present]
        seg_b[m] = val[present, m, :]
    Kmax = max((len(t) for t in seg_t), default=2)
    Kmax = max(Kmax, 2)
    t_span = float(knots_t[-1] - knots_t[0]) if K >= 2 else 1.0
    t_span = t_span if t_span > 0 else 1.0
    tv_pad = np.zeros((M, Kmax))
    bv_pad = np.zeros((M, Kmax, D))
    nval = np.zeros(M, dtype=int)
    for m in range(M):
        k = len(seg_t[m]); nval[m] = k
        if k >= 1:
            tv_pad[m, :k] = seg_t[m]
            bv_pad[m, :k] = seg_b[m]
            bv_pad[m, k:] = seg_b[m][-1]                # clamp tail to last value
            # pad times strictly increasing past the last valid knot (finite)
            for j in range(k, Kmax):
                tv_pad[m, j] = tv_pad[m, j - 1] + t_span
        else:
            # absent domain: finite increasing dummy times, zero value (no cells)
            tv_pad[m] = knots_t[0] + np.arange(Kmax) * t_span
    tv_t = torch.as_tensor(tv_pad, device=device, dtype=dtype).contiguous()
    bv_t = torch.as_tensor(bv_pad, device=device, dtype=dtype)
    nval_t = torch.as_tensor(nval, device=device)
    rows = torch.arange(M, device=device)

    def base(t):
        tt = torch.as_tensor(t, device=device, dtype=dtype).reshape(())
        q = tt.expand(M, 1).contiguous()
        # hi = first padded time strictly greater than t (per row); the padding is
        # strictly increasing and finite, so hi in [0, Kmax]. Bracket [hi-1, hi],
        # then clamp hi into [1, Kmax-1] so lo = hi-1 in [0, Kmax-2] (never -1).
        hi = torch.searchsorted(tv_t, q, right=True).squeeze(1)   # 0..Kmax
        hi = hi.clamp(1, Kmax - 1)
        lo = hi - 1
        t_lo = tv_t[rows, lo]
        t_hi = tv_t[rows, hi]
        b_lo = bv_t[rows, lo]                           # [M, D]
        b_hi = bv_t[rows, hi]
        denom = (t_hi - t_lo)                            # > 0 by construction
        w = ((tt - t_lo) / denom).clamp(0.0, 1.0).unsqueeze(1)   # frozen-end clamp
        return (1 - w) * b_lo + w * b_hi

    return base


class VelocityFieldODE(nn.Module):
    r"""Domain- and time-conditioned spatial velocity field :math:`v_\phi(\mathbf{X}, t, \mathbf{e}_d)` for ``torchdiffeq.odeint``.

    Parameters
    ----------
    coord_dim : int, default=3
        Spatial dimension :math:`C \in \{2, 3\}`.
    hidden : int, default=128
        Hidden width of the SiLU MLP.
    n_freqs : int, default=6
        Number of Fourier time-encoding frequencies.
    use_latent : bool, default=False
        Condition spatial velocity on concurrent latent transcriptional state :math:`\mathbf{z}(t)`.
    latent_dim : int, default=0
        Dimension of :math:`\mathbf{z}(t)` when ``use_latent=True``.
    n_domains : int, default=0
        Number of anatomical domains or spatial niches.
    dom_emb_dim : int, default=0
        Dimension of learned domain embeddings :math:`\mathbf{e}_d`.
    """

    def __init__(self, coord_dim=3, hidden=128, n_freqs=6, use_latent=False,
                 latent_dim=0, n_domains=0, dom_emb_dim=0):
        super().__init__()
        self.coord_dim = coord_dim
        self.use_latent = use_latent
        self.latent_dim = latent_dim if use_latent else 0
        self.time_enc = FourierFeatures(n_freqs=n_freqs)
        # per-domain geometry: each flowed cell carries a fixed domain label, so
        # a learned per-domain embedding conditions the SHARED velocity field on
        # which domain a cell belongs to -> each domain follows its OWN motion
        # (rotation/growth) while sharing backbone weights. The per-cell domain
        # ids are set as context (set_domain) before integration, mirroring z_fn
        # (torchdiffeq calls forward(t, X) with only t, X). Active when
        # n_domains>0 and dom_emb_dim>0.
        self.per_domain = n_domains > 0 and dom_emb_dim > 0
        self.dom_emb_dim = dom_emb_dim if self.per_domain else 0
        if self.per_domain:
            self.dom_emb = nn.Embedding(n_domains, dom_emb_dim)
        in_dim = coord_dim + self.time_enc.out_dim + self.latent_dim + self.dom_emb_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, coord_dim),
        )
        # zero-init the last layer so the field starts near identity flow
        # (dX/dt ~ 0), a stable starting point for OT-matched training. With an
        # anchor (set_anchor), the integrated variable is the RESIDUAL R about a
        # continuous linear-interp base; zero net -> R constant -> the flow
        # REPRODUCES the linear baseline exactly at every solver substep.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._z_fn = None
        self._dom_ids = None
        self._anchor_fn = None

    def set_context(self, z_fn=None):
        """Bind optional latent transcriptional trajectory prior to coordinate ODE integration.

        Parameters
        ----------
        z_fn : Callable[[torch.Tensor], torch.Tensor] or torch.Tensor, optional
            Callable mapping scalar time ``t`` to latent states ``(N, latent_dim)``, or a
            static tensor of shape ``(N, latent_dim)`` when ``use_latent=True``.
        """
        self._z_fn = z_fn
        return self

    def set_anchor(self, anchor_fn=None):
        """Configure optional piecewise-linear domain-centroid anchor for residual coordinate integration.

        Parameters
        ----------
        anchor_fn : Callable[[torch.Tensor], torch.Tensor], optional
            Baseline interpolator mapping scalar time ``t`` to domain centroids of shape
            ``(n_domains, coord_dim)``; pass ``None`` to disable residual anchoring.
        """
        self._anchor_fn = anchor_fn
        return self

    def set_domain(self, dom_ids):
        """Bind per-cell anatomical domain indices along the Lagrangian trajectory.

        Parameters
        ----------
        dom_ids : torch.Tensor or None
            Integer domain index tensor of shape ``(N,)`` associating each tracked cell
            particle with its anatomical domain embedding.
        """
        self._dom_ids = dom_ids
        return self

    def forward(self, t, X):
        # t: scalar tensor; X: [., C]. In anchored (residual) mode the incoming
        # state is the RESIDUAL R; reconstruct the conditioning coordinate as
        # X_cond = base(t)[dom] + R, condition the net on it, and RETURN dR/dt
        # (== net output). Zero net -> dR/dt == 0 -> R frozen -> X_cond traces the
        # continuous linear baseline exactly, independent of the solver.
        r"""Evaluate instantaneous spatial velocity :math:`d\mathbf{X}/dt` at scalar time ``t``.

        Parameters
        ----------
        t : torch.Tensor
            Scalar evaluation timestamp.
        X : torch.Tensor
            Current spatial coordinates (or residual offsets when anchored) of shape ``(N, coord_dim)``.

        Returns
        -------
        torch.Tensor
            Instantaneous spatial velocity vectors of shape ``(N, coord_dim)``.
        """
        anchored = (self._anchor_fn is not None and self._dom_ids is not None
                    and self._dom_ids.shape[0] == X.shape[0])
        if anchored:
            X_cond = self._anchor_fn(t)[self._dom_ids] + X
        else:
            X_cond = X
        feats = [X_cond, self.time_enc(t).expand(X_cond.shape[0], -1)]
        if self.use_latent and self._z_fn is not None:
            z = self._z_fn(t) if callable(self._z_fn) else self._z_fn
            if z.shape[0] != X_cond.shape[0]:
                z = z.expand(X_cond.shape[0], -1)
            feats.append(z)
        elif self.use_latent:
            feats.append(torch.zeros(X_cond.shape[0], self.latent_dim,
                                     device=X_cond.device, dtype=X_cond.dtype))
        if self.per_domain:
            if self._dom_ids is not None and self._dom_ids.shape[0] == X_cond.shape[0]:
                feats.append(self.dom_emb(self._dom_ids))
            else:
                feats.append(torch.zeros(X_cond.shape[0], self.dom_emb_dim,
                                         device=X_cond.device, dtype=X_cond.dtype))
        return self.net(torch.cat(feats, dim=-1))


def integrate_coords(flowfunc: VelocityFieldODE, X0, t_eval, method="dopri5",
                     rtol=1e-4, atol=1e-5, z_fn=None, dom_ids=None, anchor_fn=None):
    """Integrate spatial coordinate flow from ``X0`` across increasing evaluation times ``t_eval``.

    Parameters
    ----------
    flowfunc : VelocityFieldODE
        Learned spatial velocity field.
    X0 : torch.Tensor
        Initial spatial coordinates at ``t_eval[0]`` of shape ``(N, C)``.
    t_eval : torch.Tensor
        Strictly increasing 1D tensor of evaluation times of shape ``(T,)``.
    method : str, default="dopri5"
        Numerical ODE solver passed to ``torchdiffeq.odeint``.
    rtol : float, default=1e-4
        Relative solver tolerance.
    atol : float, default=1e-5
        Absolute solver tolerance.
    z_fn : Callable or torch.Tensor, optional
        Optional latent transcriptional context when ``flowfunc.use_latent=True``.
    dom_ids : torch.Tensor, optional
        Per-cell domain labels of shape ``(N,)`` for domain-conditioned velocity.
    anchor_fn : Callable, optional
        Continuous piecewise-linear domain-centroid baseline for residual integration.

    Returns
    -------
    torch.Tensor
        Integrated coordinate trajectory ``X_traj`` of shape ``(T, N, C)``.
    """
    if odeint is None:
        raise ImportError("torchdiffeq is required for integrate_coords()")
    flowfunc.set_context(z_fn=z_fn)
    if dom_ids is not None:
        flowfunc.set_domain(dom_ids)
    flowfunc.set_anchor(anchor_fn)
    if anchor_fn is not None and dom_ids is not None:
        base0 = anchor_fn(t_eval[0])[dom_ids]            # [N, C]
        R0 = X0 - base0
        R_traj = odeint(flowfunc, R0, t_eval, method=method, rtol=rtol, atol=atol)
        base_traj = torch.stack([anchor_fn(t_eval[j])[dom_ids]
                                 for j in range(len(t_eval))])
        return R_traj + base_traj
    return odeint(flowfunc, X0, t_eval, method=method, rtol=rtol, atol=atol)


@torch.no_grad()
def predict_coords(flowfunc: VelocityFieldODE, X0, t_eval, device="cuda",
                   z_fn=None, dom_ids=None, anchor_fn=None):
    """Integrate spatial coordinates at inference time using a fixed-step ``rk4`` solver without tracking gradients.

    Parameters
    ----------
    flowfunc : VelocityFieldODE
        Trained spatial velocity field.
    X0 : torch.Tensor or numpy.ndarray
        Initial coordinates of shape ``(N, C)`` at ``t_eval[0]``.
    t_eval : Sequence[float] or torch.Tensor
        Strictly increasing 1D evaluation times of shape ``(T,)``.
    device : str or torch.device, default="cuda"
        Execution device.
    z_fn : Callable or torch.Tensor, optional
        Optional latent transcriptional context.
    dom_ids : torch.Tensor, optional
        Per-cell domain labels of shape ``(N,)``.
    anchor_fn : Callable, optional
        Optional piecewise-linear domain-centroid anchor matching training configuration.

    Returns
    -------
    torch.Tensor
        Predicted coordinate trajectory of shape ``(T, N, C)``.
    """
    flowfunc.eval()
    flowfunc.set_context(z_fn=z_fn)
    if dom_ids is not None:
        flowfunc.set_domain(dom_ids)
    flowfunc.set_anchor(anchor_fn)
    te = torch.as_tensor(t_eval, dtype=torch.float32, device=device)
    X0 = X0.to(device)
    if anchor_fn is not None and dom_ids is not None:
        base0 = anchor_fn(te[0])[dom_ids]
        R_traj = odeint(flowfunc, X0 - base0, te, method="rk4")
        base_traj = torch.stack([anchor_fn(te[j])[dom_ids]
                                 for j in range(len(te))])
        return R_traj + base_traj
    return odeint(flowfunc, X0, te, method="rk4")
