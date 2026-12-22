"""Synthetic 4D spatial transcriptomics generator with closed-form ground truth.

Generates multi-snapshot 2D or 3D spatial transcriptomics time series combining
non-affine coordinate flows (rotation, shear, axial 3D twist, anisotropic
pulsation, and domain-specific deformations) with linear or nonlinear latent
gene-regulatory ODEs and Zero-Inflated Negative Binomial (ZINB) count noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.linalg import expm

try:
    import anndata as ad
except Exception:  # pragma: no cover - anndata may be absent at import time
    ad = None


@dataclass
class SimConfig:
    r"""Configuration dataclass specifying geometry, latent dynamics, and ZINB count parameters for :func:`simulate_4d_st`.

    Parameters
    ----------
    n_cells_per_t : int, default=1500
        Number of cells sampled independently at each snapshot (or shared across
        time when ``cell_correspondence=True``).
    T : int, default=6
        Number of discrete observed snapshots in the simulated time series.
    G : int, default=60
        Total number of simulated genes.
    d_true : int, default=4
        Dimensionality of the ground-truth latent regulatory state :math:`\mathbf{z}^*(t)`.
    C : int, default=3
        Spatial coordinate dimensionality (``2`` for 2D slices or ``3`` for 3D volumes).
    n_domains : int, default=4
        Number of anatomical domains initialized as Gaussian spatial blobs at :math:`t_0`.
    dynamics_type : {"linear_ode", "nonlinear", "static", "nl_cubic", "nl_vdp", "nl_sine"}, default="linear_ode"
        Ground-truth latent regulatory ODE family governing :math:`\mathrm{d}\mathbf{z}^*/\mathrm{d}t`.
    dyn_scale : float, default=0.35
        Spectral magnitude multiplier scaling the ground-truth latent generator matrix.
    nl_forcing_amp : float, default=0.6
        Amplitude of explicit sinusoidal time forcing when ``dynamics_type="nl_sine"``.
    nl_forcing_freq : float, default=0.9
        Angular frequency (radians per unit time) of explicit sinusoidal forcing.
    nl_cubic_s : float, default=0.5
        Cubic bistable restoring strength when ``dynamics_type="nl_cubic"``.
    nl_vdp_mu : float, default=0.6
        Relaxation-oscillation stiffness parameter :math:`\mu` when ``dynamics_type="nl_vdp"``.
    cell_correspondence : bool, default=False
        If ``True``, propagate the exact :math:`t_0` cell set across all snapshots;
        if ``False``, resample an independent unpaired cell cohort at every snapshot.
    spatial_expr_mode : {"none", "gradient", "radial"}, default="none"
        Optional intra-domain continuous spatial offset added to cell latent states.
    spatial_grad_scale : float, default=1.5
        Magnitude of intra-domain spatial expression gradients when ``spatial_expr_mode != "none"``.
    flow_type : {"identity", "rotation+growth", "shear+growth", "twist+growth", "pulsation"}, default="rotation+growth"
        Global 2D/3D morphogenetic coordinate deformation law when ``domain_flows`` is empty.
    domain_flows : list[str], default=[]
        Optional per-domain list of deformation laws (length ``n_domains``) deformed
        about a shared global tissue center, overriding ``flow_type``.
    omega : float, default=0.25
        Planar angular rotation velocity (radians per unit time) for ``"rotation+growth"``.
    growth : float, default=0.12
        Isotropic tissue expansion rate per unit time.
    shear_rate : float, default=0.10
        Simple planar shear rate per unit time for ``"shear+growth"``.
    twist_rate : float, default=0.08
        Axial :math:`z`-dependent torsion rate (radians per unit-:math:`z` per unit time) for ``"twist+growth"``.
    pulse_amp : float, default=0.5
        Base non-monotone anisotropic expansion-contraction amplitude for ``"pulsation"``.
    pulse_freq : float, default=0.9
        Angular frequency (radians per unit time) of non-monotone pulsation.
    base_scale : float, default=2.0
        Baseline log-expression scale prior to ZINB count sampling.
    cell_noise : float, default=0.15
        Standard deviation of per-cell Gaussian latent variation around domain trajectories.
    nb_theta : float, default=5.0
        Negative Binomial inverse-overdispersion (shape) parameter :math:`\theta`
        (larger values yield closer-to-Poisson counts).
    dropout_rate : float, default=0.15
        Zero-inflation technical dropout probability :math:`\pi \in [0, 1)`.
    domain_blob_std : float, default=6.0
        Initial spatial Gaussian standard deviation of each anatomical domain at :math:`t_0`.
    domain_span : float, default=80.0
        Spatial bounding span across which initial domain centroids are arranged at :math:`t_0`.
    direct_zinb : bool, default=False
        Legacy alias setting ``gen_mode="direct_zinb"`` during initialization.
    gen_mode : {"wstar", "direct_zinb", "decoder"}, default="wstar"
        Generative mapping from latent states to clean gene rates (linear ``"wstar"``
        loading matrix, per-domain ``"direct_zinb"`` profiles, or random MLP ``"decoder"``).
    per_domain_A : bool, default=False
        If ``True``, sample an independent latent ODE generator matrix :math:`\mathbf{A}_d` per domain.
    dec_hidden : int, default=256
        Hidden width of the ground-truth MLP generator when ``gen_mode="decoder"``.
    dec_depth : int, default=2
        Number of hidden layers in the ground-truth MLP generator when ``gen_mode="decoder"``.
    dec_mu_bias : float, default=1.0
        Log-rate intercept added before softplus/exponential activation when ``gen_mode="decoder"``.
    dec_seed : int, default=0
        Random seed controlling ground-truth MLP decoder weights when ``gen_mode="decoder"``.
    rand_domain_flows : bool, default=False
        If ``True``, randomly assign heterogeneous coordinate flow laws across domains.
    domain_dynamics : list[str], default=[]
        Optional per-domain list of latent ODE integration laws (length ``n_domains``),
        overriding ``dynamics_type``.
    rand_domain_dynamics : bool, default=False
        If ``True``, randomly mix linear and nonlinear latent dynamics across domains.
    seed : int, default=0
        Master random seed for reproducible geometry, regulatory dynamics, and count sampling.
    time_points : list[float], default=[]
        Explicit snapshot timestamps of length ``T``; defaults to ``[0, 1, ..., T - 1]`` when empty.
    """
    n_cells_per_t: int = 1500
    T: int = 6                       # number of time points (0..T-1)
    G: int = 60                      # number of genes
    d_true: int = 4                  # true latent dimension
    C: int = 3                       # coordinate dim (2 or 3)
    n_domains: int = 4
    # dynamics
    dynamics_type: str = "linear_ode"   # linear_ode|nonlinear|static|nl_cubic|nl_vdp|nl_sine
    dyn_scale: float = 0.35             # magnitude of the dynamics generator
    nl_forcing_amp: float = 0.6         # explicit-time forcing amplitude (nl_sine)
    nl_forcing_freq: float = 0.9        # explicit-time forcing angular frequency
    nl_cubic_s: float = 0.5             # cubic/bistable nonlinearity strength
    nl_vdp_mu: float = 0.6              # Van der Pol relaxation strength
    cell_correspondence: bool = False   # if True, all times share one cell set
    spatial_expr_mode: str = "none"     # none|gradient|radial latent spatial offset
    spatial_grad_scale: float = 1.5     # scale of spatial latent offset
    # flow
    flow_type: str = "rotation+growth"  # identity|rotation+growth|shear+growth|twist+growth|pulsation
    # PER-DOMAIN heterogeneous geometry: if non-empty, each domain g deforms with
    # ``domain_flows[g]`` (one of the flow_type strings) instead of the single
    # ``flow_type`` above. All domains share the SAME global center (the whole
    # cloud's t0 mean), so domain centroids genuinely move/interact rather than
    # each spinning in place -- the regime closest to a real tissue where parts
    # grow, shear, twist and stay put at once. ``flow_type`` is ignored when set.
    domain_flows: List[str] = field(default_factory=list)
    omega: float = 0.25                 # rotation rate (rad per unit time)
    growth: float = 0.12                # isotropic growth per unit time
    shear_rate: float = 0.10            # simple-shear rate (per unit time, shear+growth)
    twist_rate: float = 0.08            # z-dependent rotation rate (rad/(unit-z·unit-t), twist+growth)
    pulse_amp: float = 0.5              # base anisotropic pulsation amplitude (pulsation)
    pulse_freq: float = 0.9             # pulsation angular frequency (rad per unit time)
    # decode / noise
    base_scale: float = 2.0
    cell_noise: float = 0.15            # std of per-cell latent noise
    nb_theta: float = 5.0               # NB dispersion (size); larger -> less overdispersed
    dropout_rate: float = 0.15          # extra zero-inflation probability
    domain_blob_std: float = 6.0
    domain_span: float = 80.0
    direct_zinb: bool = False           # if True, each domain gets its own ZINB params (no W* decoder)
    gen_mode: str = "wstar"             # wstar|direct_zinb|decoder
    per_domain_A: bool = False          # if True, each domain gets its own A_g
    dec_hidden: int = 256
    dec_depth: int = 2
    dec_mu_bias: float = 1.0
    dec_seed: int = 0
    rand_domain_flows: bool = False     # if True, randomly pick 1-2 flow types and assign to domains
    # PER-DOMAIN latent dynamics: if non-empty, domain g integrates its latent
    # trajectory with ``domain_dynamics[g]`` ("linear_ode"|"nonlinear"|"static")
    # instead of the single global ``dynamics_type``. All domains still share the
    # SAME generator A; only the integration law (closed-form expm vs RK4 with a
    # tanh nonlinearity) differs, so one tissue can mix linearly- and
    # nonlinearly-evolving regions. ``dynamics_type`` is the fallback when empty.
    domain_dynamics: List[str] = field(default_factory=list)
    rand_domain_dynamics: bool = False  # if True, each domain independently picks linear_ode/nonlinear
    seed: int = 0
    time_points: List[float] = field(default_factory=list)

    def __post_init__(self):
        if self.direct_zinb and self.gen_mode == "wstar":
            self.gen_mode = "direct_zinb"
        if self.gen_mode not in {"wstar", "direct_zinb", "decoder"}:
            raise ValueError(f"unknown gen_mode {self.gen_mode!r}")
        if self.spatial_expr_mode not in {"none", "gradient", "radial"}:
            raise ValueError(f"unknown spatial_expr_mode {self.spatial_expr_mode!r}")
        if not self.time_points:
            self.time_points = list(range(self.T))


# --------------------------------------------------------------------------- #
# Ground-truth generative components
# --------------------------------------------------------------------------- #
def _make_dynamics_generator(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Construct stable skew-symmetric plus damped linear generator matrix ``(d, d)``."""
    d = cfg.d_true
    M = rng.standard_normal((d, d))
    skew = (M - M.T) / 2.0            # rotation (energy-preserving)
    decay = -0.15 * np.eye(d)         # mild contraction for stability
    A = cfg.dyn_scale * (skew + decay)
    return A


def _make_one_A(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    return _make_dynamics_generator(cfg, rng)


def _rk4(f, z0: np.ndarray, t: float, n_steps: int) -> np.ndarray:
    """Integrate dz/dtau=f(z,tau) from 0 to t with fixed-step RK4."""
    if t == 0:
        return z0.copy()
    n_steps = max(1, int(n_steps))
    dt = float(t) / n_steps
    z = z0.astype(float, copy=True)
    tau = 0.0
    for _ in range(n_steps):
        k1 = f(z, tau)
        k2 = f(z + dt / 2 * k1, tau + dt / 2)
        k3 = f(z + dt / 2 * k2, tau + dt / 2)
        k4 = f(z + dt * k3, tau + dt)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(z)):
            raise FloatingPointError("latent trajectory became non-finite")
        tau += dt
    z_norm = np.linalg.norm(z, axis=-1) if z.ndim > 1 else np.linalg.norm(z)
    if np.max(z_norm) > 1e3:
        raise FloatingPointError("latent trajectory exploded")
    return z


def _latent_trajectory(cfg: SimConfig, A: np.ndarray, z0: np.ndarray,
                       t: float, dyn_type: str | None = None) -> np.ndarray:
    """Evaluate ground-truth latent state ``z*(t)`` at time ``t`` from initial state ``z0``."""
    z0 = np.asarray(z0, dtype=float)
    dt_type = dyn_type if dyn_type is not None else cfg.dynamics_type
    if dt_type == "static":
        return z0.copy()
    if dt_type == "linear_ode":
        E = expm(A * t)
        if z0.ndim == 1:
            return E @ z0
        return z0 @ E.T
    n_steps = max(8, int(abs(t) * 50))
    if dt_type in {"nl_cubic", "nl_vdp"}:
        # Large spatial offsets make these polynomial ODEs stiff. Refine the
        # fixed RK4 grid without changing the ground-truth dynamics equation.
        stiffness_factor = max(1, int(np.ceil(np.max(np.abs(z0)) / 2.0)))
        n_steps *= stiffness_factor
    linear = lambda zz: zz @ A.T if zz.ndim == 2 else A @ zz
    if dt_type == "nonlinear":
        # Known nonlinear ODE: dz/dt = A z + tanh(z)*s.
        return _rk4(lambda zz, tau: linear(zz) + 0.3 * np.tanh(zz),
                    z0, t, n_steps)
    if dt_type == "nl_cubic":
        s = float(cfg.nl_cubic_s)
        return _rk4(lambda zz, tau: linear(zz) + s * (zz - zz ** 3),
                    z0, t, n_steps)
    if dt_type == "nl_vdp":
        mu = float(cfg.nl_vdp_mu)

        def f(zz, tau):
            extra = np.zeros_like(zz)
            for j in range(0, zz.shape[-1] - 1, 2):
                if zz.ndim == 1:
                    x, v = zz[j], zz[j + 1]
                    extra[j] = v
                    extra[j + 1] = mu * (1.0 - x ** 2) * v - x
                else:
                    x, v = zz[:, j], zz[:, j + 1]
                    extra[:, j] = v
                    extra[:, j + 1] = mu * (1.0 - x ** 2) * v - x
            return linear(zz) + extra

        return _rk4(f, z0, t, n_steps)
    if dt_type == "nl_sine":
        rng = np.random.default_rng(cfg.seed + 7919)
        u = rng.standard_normal(cfg.d_true)
        u = u / (np.linalg.norm(u) + 1e-12)
        amp = float(cfg.nl_forcing_amp)
        freq = float(cfg.nl_forcing_freq)
        return _rk4(lambda zz, tau: linear(zz) + amp * np.sin(freq * tau) * u,
                    z0, t, n_steps)
    raise ValueError(f"unknown dynamics_type {dt_type}")


def _spatial_offset(cfg: SimConfig, X0: np.ndarray, center: np.ndarray,
                    seed: int):
    """Spatial latent offset plus its deterministic parameters."""
    if cfg.spatial_expr_mode == "none" or cfg.spatial_grad_scale == 0:
        return np.zeros((X0.shape[0], cfg.d_true), dtype=float), {}
    rng = np.random.default_rng(seed)
    Xc = np.asarray(X0, dtype=float) - np.asarray(center, dtype=float).reshape(1, -1)
    span = max(float(cfg.domain_span), float(np.linalg.norm(Xc, axis=1).max()), 1e-6)
    Xn = Xc / span
    if cfg.spatial_expr_mode == "gradient":
        M = rng.standard_normal((cfg.d_true, cfg.C))
        M = M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-12)
        return cfg.spatial_grad_scale * (Xn @ M.T), {"spatial_grad_M": M}
    if cfg.spatial_expr_mode == "radial":
        u = rng.standard_normal(cfg.d_true)
        u = u / (np.linalg.norm(u) + 1e-12)
        r = np.linalg.norm(Xc, axis=1, keepdims=True) / span
        return cfg.spatial_grad_scale * r * u.reshape(1, -1), {"spatial_radial_u": u}
    raise ValueError(f"unknown spatial_expr_mode {cfg.spatial_expr_mode}")


def _deform(flow_type: str, cfg: SimConfig, Xc: np.ndarray, t: float):
    """Apply analytic morphogenetic deformation and instantaneous velocity in centered coordinates."""
    scale = (1.0 + cfg.growth * t)
    if flow_type == "identity":
        # genuinely static domain: a quiescent control region that neither moves
        # nor grows, so the linear baseline should track it near-perfectly. (In
        # the per-domain path this is the only place identity is reached; the
        # single-geometry path short-circuits identity before _deform.)
        return Xc.copy(), np.zeros_like(Xc)
    if flow_type == "rotation+growth":
        a = cfg.omega * t
        ca, sa = np.cos(a), np.sin(a)
        R = np.eye(cfg.C)
        # rotate in the xy-plane (works for C=2 or 3)
        R[0, 0], R[0, 1] = ca, -sa
        R[1, 0], R[1, 1] = sa, ca
        coords = (Xc @ R.T) * scale
        # velocity: d/dt [ R(t) Xc * (1+growth t) ]
        dR = np.zeros((cfg.C, cfg.C))
        dR[0, 0], dR[0, 1] = -cfg.omega * sa, -cfg.omega * ca
        dR[1, 0], dR[1, 1] = cfg.omega * ca, -cfg.omega * sa
        V = (Xc @ dR.T) * scale + (Xc @ R.T) * cfg.growth
        return coords, V
    if flow_type == "shear+growth":
        # simple shear in the xy-plane: x <- x + (shear_rate*t)*y, plus
        # isotropic growth. A non-rotational, volume-distorting motion whose
        # per-domain centroid still moves ~linearly, so the linear baseline is
        # weaker here than for pure rotation -> a sharper test of the flow.
        S = np.eye(cfg.C)
        S[0, 1] = cfg.shear_rate * t
        coords = (Xc @ S.T) * scale
        dS = np.zeros((cfg.C, cfg.C))
        dS[0, 1] = cfg.shear_rate
        V = (Xc @ dS.T) * scale + (Xc @ S.T) * cfg.growth
        return coords, V
    if flow_type == "twist+growth":
        # NON-AFFINE motion: rotation in the xy-plane whose angle varies along
        # the z axis (a "twist"/torsion, like wringing a cloth), plus isotropic
        # growth. Unlike rotation/shear (both globally affine), the per-cell
        # transform depends on that cell's height z, so no single matrix maps the
        # cloud -> a sharper test of whether the velocity field captures spatial
        # nonlinearity rather than a global linear map. C>=3 required for a z
        # axis; for C==2 it degenerates to a plain rotation at rate twist_rate.
        z_h = Xc[:, 2] if cfg.C >= 3 else np.zeros(Xc.shape[0])
        ang = cfg.twist_rate * t * z_h                     # [N] per-cell angle
        ca, sa = np.cos(ang), np.sin(ang)
        x_, y_ = Xc[:, 0], Xc[:, 1]
        coords = Xc.copy()
        coords[:, 0] = ca * x_ - sa * y_
        coords[:, 1] = sa * x_ + ca * y_
        coords = coords * scale
        # velocity = d/dt [ R(z,t) Xc * (1+growth t) ]
        dca = -np.sin(ang) * (cfg.twist_rate * z_h)        # d(cos ang)/dt
        dsa = np.cos(ang) * (cfg.twist_rate * z_h)         # d(sin ang)/dt
        Vrot = np.zeros_like(Xc)
        Vrot[:, 0] = dca * x_ - dsa * y_
        Vrot[:, 1] = dsa * x_ + dca * y_
        rotated = np.zeros_like(Xc)
        rotated[:, 0] = ca * x_ - sa * y_
        rotated[:, 1] = sa * x_ + ca * y_
        rotated[:, 2:] = Xc[:, 2:]
        V = Vrot * scale + rotated * cfg.growth
        return coords, V
    if flow_type == "pulsation":
        # NON-MONOTONE motion: anisotropic pulsation. Each axis is scaled by a
        # (1 - cos) factor with a per-axis amplitude, so the cloud expands then
        # contracts (and stretches differently per axis) over the horizon. The
        # per-domain centroid moves radially out-and-back, so LINEAR temporal
        # interpolation systematically misses the turning point -> directly the
        # "harder, non-monotone motion" the route flags as the regime where the
        # learned ODE should beat the linear baseline by a clear margin.
        w = cfg.pulse_freq
        amps = np.array([cfg.pulse_amp, 0.6 * cfg.pulse_amp,
                         0.3 * cfg.pulse_amp])[:cfg.C]
        s_axis = 1.0 + amps * (1.0 - np.cos(w * t))        # [C] per-axis scale >=1
        coords = Xc * s_axis
        ds_axis = amps * (w * np.sin(w * t))               # d/dt per-axis scale
        V = Xc * ds_axis
        return coords, V
    raise ValueError(f"unknown flow_type {flow_type}")


def _flow(cfg: SimConfig, X0: np.ndarray, t: float, domain: np.ndarray | None = None):
    """Evaluate closed-form coordinate flow and velocity field ``(coords_t, V_t)`` of shape ``(N, C)`` at time ``t``."""
    if cfg.domain_flows and domain is not None:
        # per-domain heterogeneous geometry about a SHARED global center
        center = X0.mean(0, keepdims=True)
        Xc = X0 - center
        coords = np.empty_like(X0)
        V = np.empty_like(X0)
        if t == 0:
            return X0.copy(), np.zeros_like(X0)
        for g, ft in enumerate(cfg.domain_flows):
            m = domain == g
            if not m.any():
                continue
            c_g, v_g = _deform(ft, cfg, Xc[m], t)
            coords[m] = c_g
            V[m] = v_g
        return coords + center, V
    # ---- single global geometry (original behavior) ----
    if cfg.flow_type == "identity" or t == 0:
        return X0.copy(), np.zeros_like(X0)
    center = X0.mean(0, keepdims=True)
    Xc = X0 - center
    coords, V = _deform(cfg.flow_type, cfg, Xc, t)
    return coords + center, V


_CANDIDATE_FLOWS = ["rotation+growth", "shear+growth", "twist+growth", "pulsation"]


# --------------------------------------------------------------------------- #
# Main driver
# --------------------------------------------------------------------------- #
def simulate_4d_st(cfg: SimConfig | None = None, **kwargs):
    """Simulate an ordered list of ``T`` ``AnnData`` snapshots with closed-form 4D ground truth.

    Parameters
    ----------
    cfg : SimConfig, optional
        Structured simulation configuration dataclass. When ``None``, a fresh
        :class:`SimConfig` is instantiated from ``**kwargs``.
    **kwargs : Any
        Keyword overrides matching any field of :class:`SimConfig` (used when
        ``cfg`` is ``None``).

    Returns
    -------
    list[anndata.AnnData]
        Time-ordered list of ``T`` spatial snapshots containing raw ZINB integer
        counts in ``.X``, noise-free expected expression rates in ``.layers["mu_true"]``,
        2D/3D coordinates in ``.obsm["spatial"]``, instantaneous ground-truth
        velocities in ``.obsm["velocity_true"]``, latent states in ``.obsm["z_true"]``,
        and domain labels plus timestamps in ``.obs``.
    """
    if cfg is None:
        cfg = SimConfig(**kwargs)
    if ad is None:
        raise ImportError("anndata is required for simulate_4d_st")
    rng = np.random.default_rng(cfg.seed)

    # randomly assign 1-2 flow patterns to domains (before any other rng calls
    # so the seed controls the pattern selection deterministically)
    if cfg.rand_domain_flows and not cfg.domain_flows:
        n_cand = int(rng.integers(1, 3))  # 1 or 2
        cands = rng.choice(_CANDIDATE_FLOWS, size=n_cand, replace=False).tolist()
        cfg.domain_flows = [cands[int(rng.integers(0, len(cands)))]
                            for _ in range(cfg.n_domains)]

    # independently pick linear_ode / nonlinear latent dynamics per domain
    # (after flow selection so seed deterministically controls both)
    if cfg.rand_domain_dynamics and not cfg.domain_dynamics:
        _dyn_choices = ["linear_ode", "nonlinear"]
        cfg.domain_dynamics = [_dyn_choices[int(rng.integers(0, 2))]
                               for _ in range(cfg.n_domains)]

    # ---- shared, time-invariant ground truth ----
    A = _make_dynamics_generator(cfg, rng)
    A_list = None
    if cfg.per_domain_A:
        A_list = np.stack([_make_one_A(cfg, np.random.default_rng(cfg.seed + 17 + g))
                           for g in range(cfg.n_domains)])
    z0_domains = rng.standard_normal((cfg.n_domains, cfg.d_true))
    domain_centers = rng.uniform(0, cfg.domain_span, size=(cfg.n_domains, cfg.C))

    if cfg.gen_mode == "direct_zinb":
        # per-domain ZINB mean (log-normal, heterogeneous across domains)
        mu_domain = np.exp(rng.normal(0, 1.5, (cfg.n_domains, cfg.G))) * cfg.base_scale
        mu_domain = np.clip(mu_domain, 1e-3, 1e4).astype(np.float64)
        W_star = b_star = None
    elif cfg.gen_mode == "decoder":
        mu_domain = None
        W_star = b_star = None
    else:
        W_star = rng.standard_normal((cfg.d_true, cfg.G)) / np.sqrt(cfg.d_true)
        b_star = rng.standard_normal(cfg.G) * 0.1
        mu_domain = None

    # domain latent trajectory z_star[t, domain] (the thing the ODE must recover)
    # per-domain dynamics: domain g uses domain_dynamics[g] when set, else global
    _dom_dyn = (lambda g: cfg.domain_dynamics[g]) if cfg.domain_dynamics else (lambda g: None)
    z_star = np.stack(
        [np.stack([_latent_trajectory(cfg, A_list[g] if A_list is not None else A,
                                      z0_domains[g], t, _dom_dyn(g))
                   for g in range(cfg.n_domains)])
         for t in cfg.time_points]
    )  # [T, n_domains, d], overridden below for correspondence mode

    dec_state = None
    dec = None
    if cfg.gen_mode == "decoder":
        import torch
        from ..models.decoder import ExpressionDecoder
        torch.manual_seed(int(cfg.dec_seed))
        dec = ExpressionDecoder(
            d_latent=cfg.d_true, n_genes=cfg.G,
            hidden=cfg.dec_hidden, likelihood="ZINB", depth=cfg.dec_depth,
            use_dropout_head=False)
        dec.eval()
        with torch.no_grad():
            dec.log_theta.data.fill_(float(np.log(cfg.nb_theta)))
            dec.pi_head.bias.data.fill_(float(np.log(cfg.dropout_rate / (1.0 - cfg.dropout_rate + 1e-8))))
            dec.mu_head.bias.data.fill_(float(cfg.dec_mu_bias))
        dec_state = {k: v.detach().cpu().numpy() for k, v in dec.state_dict().items()}

    def _sample_counts(z_cell, dom):
        if cfg.gen_mode == "direct_zinb":
            mu = mu_domain[dom]                             # [N,G] domain-specific ZINB
            theta = cfg.nb_theta
            p = theta / (theta + mu)
            counts = rng.negative_binomial(theta, p).astype(np.float32)
            drop = rng.random((z_cell.shape[0], cfg.G)) < cfg.dropout_rate
            counts[drop] = 0.0
            return counts, ((1.0 - cfg.dropout_rate) * mu).astype(np.float64)
        if cfg.gen_mode == "decoder":
            import torch
            with torch.no_grad():
                out = dec(torch.as_tensor(z_cell, dtype=torch.float32))
            mu = out["mu"].detach().cpu().numpy()
            theta = out["theta"].detach().cpu().numpy()
            pi = torch.sigmoid(out["pi_logit"]).detach().cpu().numpy()
            p = theta / (theta + mu)
            counts = rng.negative_binomial(theta, p).astype(np.float32)
            drop = rng.random((z_cell.shape[0], cfg.G)) < pi
            counts[drop] = 0.0
            return counts, ((1.0 - pi) * mu).astype(np.float64)
        lin = z_cell @ W_star + b_star                      # [N,G]
        mu = np.log1p(np.exp(cfg.base_scale * lin))         # softplus -> positive mean
        mu = np.clip(mu, 1e-3, 1e4)
        theta = cfg.nb_theta
        p = theta / (theta + mu)
        counts = rng.negative_binomial(theta, p).astype(np.float32)
        drop = rng.random((z_cell.shape[0], cfg.G)) < cfg.dropout_rate
        counts[drop] = 0.0
        return counts, mu

    def _make_adata(ti, t, counts, coords_t, V_t, z_cell, mu, dom, extra_uns):
        a = ad.AnnData(X=counts)
        a.obsm["spatial"] = coords_t.astype(np.float32)
        a.obsm["V_true"] = V_t.astype(np.float32)
        a.obsm["z_true"] = z_cell.astype(np.float32)
        a.layers["mu_true"] = mu.astype(np.float32)
        a.obs["time"] = float(t)
        a.obs["domain"] = dom.astype(int)
        a.obs["time_idx"] = ti
        a.var_names = [f"gene_{j}" for j in range(cfg.G)]
        uns = dict(A=A, z0_domains=z0_domains, z_star=z_star,
                   domain_centers=domain_centers,
                   time_points=np.asarray(cfg.time_points, dtype=float),
                   cell_correspondence=bool(cfg.cell_correspondence),
                   spatial_expr_mode=cfg.spatial_expr_mode,
                   spatial_grad_scale=float(cfg.spatial_grad_scale),
                   cfg=cfg.__dict__, sim_cfg=cfg.__dict__)
        uns.update(extra_uns)
        if cfg.direct_zinb:
            uns["mu_domain"] = mu_domain
        if A_list is not None:
            uns["A_list"] = A_list
        if cfg.gen_mode == "decoder":
            uns["decoder_state"] = dec_state
            uns["dec_cfg"] = dict(hidden=cfg.dec_hidden, depth=cfg.dec_depth,
                                  mu_bias=cfg.dec_mu_bias, seed=cfg.dec_seed)
        else:
            uns.update(W_star=W_star, b_star=b_star)
        a.uns.update(uns)
        return a

    adatas = []
    if cfg.cell_correspondence:
        N = cfg.n_cells_per_t
        dom = rng.integers(0, cfg.n_domains, size=N)
        X0 = domain_centers[dom] + rng.standard_normal((N, cfg.C)) * cfg.domain_blob_std
        center = X0.mean(0, keepdims=True)
        offset, spatial_uns = _spatial_offset(cfg, X0, center, cfg.seed + 104729)
        z0_cell = (z0_domains[dom] + offset
                   + rng.standard_normal((N, cfg.d_true)) * cfg.cell_noise)
        z_cells_by_t = []
        for t in cfg.time_points:
            if A_list is None and not cfg.domain_dynamics:
                z_t = _latent_trajectory(cfg, A, z0_cell, float(t), None)
            else:
                z_t = np.empty_like(z0_cell)
                for g in range(cfg.n_domains):
                    m = dom == g
                    if not m.any():
                        continue
                    Ag = A_list[g] if A_list is not None else A
                    z_t[m] = _latent_trajectory(cfg, Ag, z0_cell[m], float(t), _dom_dyn(g))
            z_cells_by_t.append(z_t)
        z_star = np.stack([
            np.stack([
                z_t[dom == g].mean(0) if np.any(dom == g) else np.zeros(cfg.d_true)
                for g in range(cfg.n_domains)
            ])
            for z_t in z_cells_by_t
        ])
        cell_names = [f"cell_{i}" for i in range(N)]
        for ti, t in enumerate(cfg.time_points):
            coords_t, V_t = _flow(cfg, X0, float(t), domain=dom)
            z_cell = z_cells_by_t[ti]
            counts, mu = _sample_counts(z_cell, dom)
            a = _make_adata(ti, t, counts, coords_t, V_t, z_cell, mu, dom, spatial_uns)
            a.obs_names = cell_names
            a.obs["cell_id"] = cell_names
            a.obsm["cell_id"] = np.arange(N, dtype=np.int64).reshape(-1, 1)
            a.uns["z_star"] = z_star
            a.uns["cfg"] = cfg.__dict__
            a.uns["sim_cfg"] = cfg.__dict__
            adatas.append(a)
        return adatas

    for ti, t in enumerate(cfg.time_points):
        N = cfg.n_cells_per_t
        # independent re-sampling of cells each time point  (constraint C1)
        dom = rng.integers(0, cfg.n_domains, size=N)
        X0 = domain_centers[dom] + rng.standard_normal((N, cfg.C)) * cfg.domain_blob_std
        coords_t, V_t = _flow(cfg, X0, float(t), domain=dom)

        # per-cell latent = domain trajectory + cell noise (always computed for eval)
        z_cell = z_star[ti][dom] + rng.standard_normal((N, cfg.d_true)) * cfg.cell_noise
        counts, mu = _sample_counts(z_cell, dom)
        a = _make_adata(ti, t, counts, coords_t, V_t, z_cell, mu, dom, {})
        adatas.append(a)
    return adatas
