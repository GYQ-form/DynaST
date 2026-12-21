"""Fast smoke tests. Run: python -m pytest tests -q."""
import numpy as np


def test_simulator_shapes_and_groundtruth():
    from dynast.data import SimConfig, simulate_4d_st
    cfg = SimConfig(T=4, G=20, n_domains=3, d_true=3, n_cells_per_t=200,
                    flow_type="rotation+growth", dynamics_type="linear_ode",
                    seed=1)
    adatas = simulate_4d_st(cfg)
    assert len(adatas) == 4
    for ti, a in enumerate(adatas):
        assert a.X.shape == (200, 20)
        assert a.obsm["spatial"].shape == (200, 3)
        assert a.obsm["V_true"].shape == (200, 3)
        assert "z_star" in a.uns
        assert a.uns["z_star"].shape == (4, 3, 3)
        # counts are non-negative integers (NB samples)
        assert (a.X >= 0).all()
    # dynamics actually move the latent state
    zs = adatas[0].uns["z_star"]
    assert np.linalg.norm(zs[-1] - zs[0]) > 1e-3


def test_static_dynamics_is_static():
    from dynast.data import SimConfig, simulate_4d_st
    cfg = SimConfig(T=4, G=10, n_domains=2, d_true=2, n_cells_per_t=100,
                    dynamics_type="static", flow_type="identity", seed=2)
    adatas = simulate_4d_st(cfg)
    zs = adatas[0].uns["z_star"]
    # static: every time point has the same domain latent
    assert np.allclose(zs[0], zs[-1])


def test_nb_log_prob_matches_scipy():
    import torch
    from scipy.stats import nbinom
    from dynast.models.decoder import nb_log_prob
    mu = torch.tensor([2.0, 5.0, 0.5])
    theta = torch.tensor([3.0, 3.0, 3.0])
    x = torch.tensor([0.0, 4.0, 1.0])
    got = nb_log_prob(x, mu, theta).numpy()
    # scipy param: n=theta, p=theta/(theta+mu)
    p = (theta / (theta + mu)).numpy()
    exp = nbinom.logpmf(x.numpy(), n=theta.numpy(), p=p)
    assert np.allclose(got, exp, atol=1e-4)


def test_decoder_families_and_grad():
    import torch
    from dynast.models.decoder import ExpressionDecoder
    z = torch.randn(16, 8, requires_grad=True)
    x = torch.randint(0, 10, (16, 12)).float()
    for lik in ("NB", "ZINB", "Gaussian", "MSE", "Huber"):
        dec = ExpressionDecoder(d_latent=8, n_genes=12, likelihood=lik)
        out = dec(z)
        # training loss is finite and backprops
        loss = dec.loss(out, x)
        assert torch.isfinite(loss)
        # mean() is differentiable (used by distribution losses)
        m = dec.mean(out)
        assert m.requires_grad and m.shape == (16, 12)
        m.sum().backward()
        # deterministic flag is set correctly
        assert dec.deterministic == (lik in ("MSE", "Huber"))


# --------------------------------------------------------------------------- #
# Path B: coordinate flow + spatially-aware losses/metrics
# --------------------------------------------------------------------------- #
def test_velocity_field_integrates_and_grads():
    import torch
    from dynast.models.flow import VelocityFieldODE, integrate_coords
    flow = VelocityFieldODE(coord_dim=3, hidden=32, n_freqs=4)
    X0 = torch.randn(20, 3)
    t_eval = torch.linspace(0, 1, 4)
    traj = integrate_coords(flow, X0, t_eval, method="rk4")
    assert traj.shape == (4, 20, 3)
    # field is zero-initialized -> starts as (near) identity flow
    assert torch.allclose(traj[0], X0, atol=1e-5)
    # differentiable wrt field parameters
    traj.sum().backward()
    assert any(p.grad is not None for p in flow.parameters())


def test_fused_sinkhorn_finite_and_differentiable():
    import torch
    from dynast.losses.spatial import fused_sinkhorn
    xe = torch.rand(40, 6, requires_grad=True)
    ye = torch.rand(50, 6)
    xc = torch.randn(40, 3, requires_grad=True)
    yc = torch.randn(50, 3)
    val = fused_sinkhorn(xe, ye, xc, yc)
    assert torch.isfinite(val)
    val.backward()
    assert xe.grad is not None and xc.grad is not None


def test_fgw_small_when_clouds_match():
    import numpy as np
    from dynast.losses.spatial import fgw_distance
    rng = np.random.default_rng(0)
    coords = rng.standard_normal((120, 3))
    expr = rng.random((120, 8))
    same = fgw_distance(expr, expr.copy(), coords, coords.copy(), alpha=0.5)
    # shuffle space only: a spatial permutation should cost more
    perm = rng.permutation(120)
    worse = fgw_distance(expr, expr[perm], coords, coords, alpha=0.5)
    assert same <= worse + 1e-9
    assert np.isfinite(same) and np.isfinite(worse)


def test_bin_to_grid_mean_pool_and_shape():
    import numpy as np
    from dynast.losses.spatial import bin_to_grid, joint_bounds
    # two cells in the same bin should average; one cell alone keeps its value
    coords = np.array([[0.0, 0.0], [0.1, 0.1], [9.0, 9.0]])
    expr = np.array([[2.0], [4.0], [10.0]])
    bounds = joint_bounds(coords)
    grid = bin_to_grid(expr, coords, n_bins=4, bounds=bounds)
    assert grid.shape == (4, 4, 1)
    # first two cells share bin (0,0) -> mean 3.0; last cell in far corner -> 10.0
    assert np.isclose(grid[0, 0, 0], 3.0)
    assert np.isclose(grid[-1, -1, 0], 10.0)


def test_spatial_pcc_ssim_perfect_on_identical():
    import numpy as np
    from dynast.losses.spatial import bin_to_grid, joint_bounds, spatial_pcc, spatial_ssim
    rng = np.random.default_rng(1)
    coords = rng.random((200, 2)) * 10
    expr = rng.random((200, 5))
    bounds = joint_bounds(coords)
    grid = bin_to_grid(expr, coords, n_bins=8, bounds=bounds)
    _, pcc = spatial_pcc(grid, grid.copy())
    _, ssim = spatial_ssim(grid, grid.copy())
    assert pcc > 0.999
    assert ssim > 0.999


def test_svg_jaccard_bounds_and_self_overlap():
    import torch
    from dynast.data.graph import build_neighbor_idx
    from dynast.losses.spatial import svg_jaccard, svg_set
    rng = torch.Generator().manual_seed(2)
    coords = torch.rand(150, 2, generator=rng) * 10
    expr = torch.rand(150, 12, generator=rng)
    knn = build_neighbor_idx(coords.numpy(), 8)
    s = svg_set(expr, knn, k_top=4)
    assert len(s) == 4
    # identical sets -> Jaccard 1; disjoint -> 0; partial in [0,1]
    assert svg_jaccard(s, s) == 1.0
    assert svg_jaccard({0, 1}, {2, 3}) == 0.0
    j = svg_jaccard({0, 1, 2}, {1, 2, 3})
    assert 0.0 < j < 1.0


# --------------------------------------------------------------------------- #
# Simulator: analytic flow velocity must match a finite-difference derivative
# --------------------------------------------------------------------------- #
def _fd_velocity_matches(flow_type, **cfg_kwargs):
    """Central-difference check: V_analytic(t) ~= [phi(t+h) - phi(t-h)] / 2h."""
    from dynast.data.simulate import SimConfig, _flow
    cfg = SimConfig(flow_type=flow_type, C=3, **cfg_kwargs)
    rng = np.random.default_rng(0)
    X0 = rng.standard_normal((64, 3)) * 5.0
    t, h = 1.7, 1e-4
    _, V = _flow(cfg, X0, t)
    Xp, _ = _flow(cfg, X0, t + h)
    Xm, _ = _flow(cfg, X0, t - h)
    V_fd = (Xp - Xm) / (2 * h)
    assert np.allclose(V, V_fd, atol=1e-3), \
        f"{flow_type}: max |V-V_fd| = {np.abs(V - V_fd).max():.2e}"


def test_rotation_growth_velocity_matches_fd():
    _fd_velocity_matches("rotation+growth", omega=0.3, growth=0.15)


def test_shear_growth_velocity_matches_fd():
    _fd_velocity_matches("shear+growth", shear_rate=0.22, growth=0.18)


def test_twist_growth_velocity_matches_fd():
    # non-affine: z-dependent rotation; analytic V must still match FD
    _fd_velocity_matches("twist+growth", twist_rate=0.0035, growth=0.10)


def test_pulsation_velocity_matches_fd():
    # non-monotone anisotropic pulsation
    _fd_velocity_matches("pulsation", pulse_amp=0.5, pulse_freq=0.9)


def test_twist_is_non_affine_and_pulse_non_monotone():
    """The two new geometries must exhibit their distinguishing signatures:
    twist is NOT globally affine; pulsation centroid motion is non-monotone."""
    from dynast.data.simulate import SimConfig, _flow
    rng = np.random.default_rng(0)
    X0 = rng.uniform(0, 80, (400, 3)) + rng.standard_normal((400, 3)) * 6

    def affine_resid(Xt):
        A = np.c_[X0, np.ones(len(X0))]
        M = np.linalg.lstsq(A, Xt, rcond=None)[0]
        return np.linalg.norm(Xt - A @ M) / (np.linalg.norm(Xt - Xt.mean(0)) + 1e-8)

    cfg_t = SimConfig(flow_type="twist+growth", C=3, twist_rate=0.0035, growth=0.10)
    Xt, _ = _flow(cfg_t, X0, 4.0)
    assert affine_resid(Xt) > 0.05, "twist should be non-affine"

    cfg_a = SimConfig(flow_type="rotation+growth", C=3, omega=0.25, growth=0.12)
    Xa, _ = _flow(cfg_a, X0, 4.0)
    assert affine_resid(Xa) < 1e-3, "rotation should be affine (sanity)"

    # pulsation centroid displacement turns around (expand then contract)
    cfg_p = SimConfig(flow_type="pulsation", C=3, pulse_amp=0.5, pulse_freq=0.9)
    disp = [np.linalg.norm(_flow(cfg_p, X0, float(t))[0].mean(0) - X0.mean(0))
            for t in range(8)]
    d = np.diff(disp)
    assert np.any(d[:-1] * d[1:] < 0), "pulsation displacement should be non-monotone"


def test_shear_flow_simulates_with_groundtruth():
    from dynast.data import SimConfig, simulate_4d_st
    cfg = SimConfig(T=4, G=20, n_domains=3, d_true=3, n_cells_per_t=200,
                    flow_type="shear+growth", dynamics_type="nonlinear",
                    shear_rate=0.22, growth=0.18, seed=3)
    adatas = simulate_4d_st(cfg)
    assert len(adatas) == 4
    for a in adatas:
        assert a.obsm["spatial"].shape == (200, 3)
        assert a.obsm["V_true"].shape == (200, 3)
        assert (a.X >= 0).all()
    # shear actually moves coordinates relative to t0 geometry
    assert not np.allclose(adatas[0].obsm["spatial"], adatas[-1].obsm["spatial"])


def test_decoder_gen_mode_and_per_domain_A_simulate():
    from dynast.data import SimConfig, simulate_4d_st
    cfg = SimConfig(
        T=3, G=12, n_domains=3, d_true=4, n_cells_per_t=80,
        flow_type="rotation+growth", dynamics_type="linear_ode",
        gen_mode="decoder", per_domain_A=True, dec_seed=3, seed=4)
    adatas = simulate_4d_st(cfg)
    assert len(adatas) == 3
    for a in adatas:
        assert a.X.shape == (80, 12)
        assert a.obsm["z_true"].shape == (80, 4)
        assert a.uns["z_star"].shape == (3, 3, 4)
        assert "decoder_state" in a.uns
        assert "sim_cfg" in a.uns


# --------------------------------------------------------------------------- #
# Per-domain heterogeneous geometry (the "realistic" regime)
# --------------------------------------------------------------------------- #
def _per_domain_setup(n=400, seed=0):
    """A cloud with 5 domains, each assigned a different flow_type."""
    from dynast.data.simulate import SimConfig
    flows = ["rotation+growth", "shear+growth", "pulsation",
             "twist+growth", "identity"]
    cfg = SimConfig(flow_type="rotation+growth", domain_flows=flows, C=3,
                    n_domains=5, omega=0.25, growth=0.10, shear_rate=0.22,
                    twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9)
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 80, (5, 3))
    dom = rng.integers(0, 5, size=n)
    X0 = centers[dom] + rng.standard_normal((n, 3)) * 6.0
    return cfg, X0, dom, flows


def test_per_domain_velocity_matches_fd():
    """Analytic velocity of the mixed per-domain flow matches central diff."""
    from dynast.data.simulate import _flow
    cfg, X0, dom, _ = _per_domain_setup()
    t, h = 1.7, 1e-4
    _, V = _flow(cfg, X0, t, domain=dom)
    Xp, _ = _flow(cfg, X0, t + h, domain=dom)
    Xm, _ = _flow(cfg, X0, t - h, domain=dom)
    V_fd = (Xp - Xm) / (2 * h)
    assert np.allclose(V, V_fd, atol=1e-3), \
        f"per-domain: max |V-V_fd| = {np.abs(V - V_fd).max():.2e}"


def test_per_domain_identity_is_static_others_move():
    """The identity domain must not move at all; every other domain must."""
    from dynast.data.simulate import _flow
    cfg, X0, dom, flows = _per_domain_setup()
    c0 = _flow(cfg, X0, 0.0, domain=dom)[0]
    c4 = _flow(cfg, X0, 4.0, domain=dom)[0]
    for g, ft in enumerate(flows):
        m = dom == g
        moved = np.linalg.norm(c4[m] - c0[m], axis=1).mean()
        if ft == "identity":
            assert moved < 1e-5, "identity domain must stay put"
        else:
            assert moved > 1e-2, f"{ft} domain should move"


def test_per_domain_cloud_is_non_affine():
    """A whole cloud mixing several geometries (incl. twist) is NOT globally
    affine -> no single matrix fits it, which is the point of this regime."""
    from dynast.data.simulate import _flow
    cfg, X0, dom, _ = _per_domain_setup()
    Xt, _ = _flow(cfg, X0, 4.0, domain=dom)
    A = np.c_[X0, np.ones(len(X0))]
    M = np.linalg.lstsq(A, Xt, rcond=None)[0]
    resid = np.linalg.norm(Xt - A @ M) / (np.linalg.norm(Xt - Xt.mean(0)) + 1e-8)
    assert resid > 0.05, "mixed per-domain geometry should be non-affine"


def test_per_domain_simulator_end_to_end():
    """simulate_4d_st with domain_flows produces valid shapes + ground truth."""
    from dynast.data import SimConfig, simulate_4d_st
    flows = ["rotation+growth", "shear+growth", "pulsation",
             "twist+growth", "identity"]
    cfg = SimConfig(T=4, G=30, n_domains=5, d_true=8, n_cells_per_t=250,
                    domain_flows=flows, dynamics_type="nonlinear",
                    omega=0.25, growth=0.10, shear_rate=0.22,
                    twist_rate=0.0035, pulse_amp=0.5, pulse_freq=0.9, seed=4)
    adatas = simulate_4d_st(cfg)
    assert len(adatas) == 4
    for a in adatas:
        assert a.obsm["spatial"].shape == (250, 3)
        assert a.obsm["V_true"].shape == (250, 3)
        assert a.uns["z_star"].shape == (4, 5, 8)
        assert (a.X >= 0).all()
    # the cloud as a whole moves over time
    assert not np.allclose(adatas[0].obsm["spatial"], adatas[-1].obsm["spatial"])
