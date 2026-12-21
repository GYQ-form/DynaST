"""Stage 2 (geometry): a learned velocity-field Neural ODE for coordinate flow.

  dX/dt = v_theta(t, X, [z])

This is the path-B upgrade over path A (which borrowed the ground-truth slice
geometry at the held-out time). The field is Lagrangian: we integrate specific
*start* cells (the first visible slice's coordinates) forward in time, so each
predicted cell carries its known domain label along the trajectory.

Mirrors ``LatentODEFunc`` (models/dynamics.py): Fourier time encoding + a small
SiLU MLP, integrated with the generic ``integrate`` helper. Coordinates can be
optionally conditioned on a (broadcast) latent state z(t) so morphology may
depend on developmental state; on the simulator the flow is state-independent
(rotation+growth), so conditioning defaults OFF.

Ground-truth phi* is never used here — it is an evaluation diagnostic only.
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
    """Build the continuous piecewise-LINEAR interpolation through the knots.

    Returns a callable ``base(t_scalar) -> [M, D]`` giving the per-row (per-domain)
    linear interpolation of ``(knots_t, knots_val)`` at ``t`` (ends clamped, i.e.
    frozen outside the visible range, matching ``np.interp`` and the linear
    baseline). This is the *position* base for residual reparameterization:

        X(t) = base(t)[dom] + R(t),     dR/dt = net(t, X, ...)

    Integrating the residual R (state) from R0 == 0 reproduces the linear baseline
    EXACTLY when net == 0, at every solver substep — unlike adding a discontinuous
    velocity inside the ODE RHS, where an RK4 step straddling a knot samples the
    wrong-side derivative. The interpolated base is continuous, so net(t, base+R)
    is a smooth integrand and RK4 stays accurate after training.

    knots_t:   [K] increasing visible times.
    knots_val: [K, M, D] per-row values; a row that is NaN at knot k drops that
               knot for that row only (matching ``_interp_domain_stack``). A row
               with <1 valid knot is held at 0; with exactly 1, frozen at it.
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
    """The coordinate vector field v_theta. Callable as func(t, X) for odeint.

    Per-step latent context (a function t -> [.,d] broadcast to the cells, or a
    fixed [.,d] tensor) is set via ``set_context`` before integration, because
    torchdiffeq calls func(t, X) with only (t, X). Leave it unset (or construct
    with ``use_latent=False``) for a pure geometric flow.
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
        """z_fn: callable t -> [.,latent_dim] (or a [.,latent_dim] tensor), or None."""
        self._z_fn = z_fn
        return self

    def set_anchor(self, anchor_fn=None):
        """anchor_fn: callable t -> [n_domains, C] continuous per-domain baseline
        POSITION (from ``make_pcw_position`` on the per-domain centroid knots), or
        None.

        When set, the integrated state is the RESIDUAL R and the conditioning
        coordinate is X = anchor_fn(t)[dom] + R, so dR/dt = net(t, X, ...). Zero
        residual -> X == the linear baseline (per-domain centroid translation,
        per-cell offset frozen at t0), which the solver preserves exactly because
        R has zero derivative everywhere. theta then learns only the non-linear
        deviation. Requires per-cell domain ids via ``set_domain``; the caller
        (``integrate_coords``) builds R0 and adds the base back to the output.
        """
        self._anchor_fn = anchor_fn
        return self

    def set_domain(self, dom_ids):
        """dom_ids: [N] long tensor of per-cell domain labels for the start
        cloud (fixed along the trajectory), or None. Required for per-domain."""
        self._dom_ids = dom_ids
        return self

    def forward(self, t, X):
        # t: scalar tensor; X: [., C]. In anchored (residual) mode the incoming
        # state is the RESIDUAL R; reconstruct the conditioning coordinate as
        # X_cond = base(t)[dom] + R, condition the net on it, and RETURN dR/dt
        # (== net output). Zero net -> dR/dt == 0 -> R frozen -> X_cond traces the
        # continuous linear baseline exactly, independent of the solver.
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
    """Integrate the coordinate flow from X0 over the increasing times in t_eval.

    X0: [N,C];  t_eval: 1-D tensor (increasing). Returns X_traj [len(t_eval),N,C].
    dom_ids [N] (optional): per-cell domain labels for per-domain conditioning.
    anchor_fn (optional): continuous per-domain baseline POSITION (residual mode).
      When given, the ODE integrates the RESIDUAL R about the base: R0 = X0 -
      base(t0)[dom], integrate dR/dt, then add base(t)[dom] back so the returned
      trajectory is in absolute coordinates. Zero net -> exact linear baseline.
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
    """Eval-time coordinate integration (RK4). Returns X_traj [len(t_eval),N,C].

    anchor_fn (optional): continuous per-domain baseline POSITION (residual mode);
    integrates the residual about the base and adds it back (see integrate_coords).
    MUST match training, else the residual is evaluated against the wrong base.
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
