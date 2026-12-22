"""Stage 2 dual Neural ODE training with fused entropic optimal transport supervision.

Jointly fits the domain-conditioned latent transcriptional Neural ODE
(:class:`~dynast.models.dynamics.LatentODEFunc`) and the 2D/3D morphogenetic
coordinate-flow Neural ODE (:class:`~dynast.models.flow.VelocityFieldODE`)
across unpaired temporal snapshots without cell-to-cell lineage correspondence.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..losses.distribution import mmd_rbf, sinkhorn_ot, sliced_wasserstein
from ..losses.spatial import auto_lambda, fused_sinkhorn, kinetic_energy
from ..models.dynamics import LatentODEFunc, integrate
from ..models.flow import integrate_coords, make_pcw_position


def aggregate_domains(z, domain, n_domains):
    """Mean-pool per-cell embeddings or coordinates within each anatomical domain.

    Parameters
    ----------
    z : torch.Tensor
        Per-cell feature or coordinate matrix of shape ``(N, D)``.
    domain : torch.Tensor
        Zero-based integer domain assignment vector of shape ``(N,)`` with values in
        ``0 .. n_domains - 1``.
    n_domains : int
        Total number of anatomical domains (absent domains receive a zero row).

    Returns
    -------
    torch.Tensor
        Domain-averaged tensor of shape ``(n_domains, D)``.
    """
    d = z.shape[1]
    out = torch.zeros(n_domains, d, device=z.device, dtype=z.dtype)
    cnt = torch.zeros(n_domains, 1, device=z.device, dtype=z.dtype)
    out.index_add_(0, domain, z)
    cnt.index_add_(0, domain, torch.ones(z.shape[0], 1, device=z.device))
    return out / cnt.clamp_min(1.0)


def _aggregate_domains_nan(z, domain, n_domains):
    """Like ``aggregate_domains`` but rows for domains ABSENT at this slice are
    NaN (numpy), so the piecewise-linear anchor drops them per-domain instead of
    reading an absent domain as a zero state."""
    agg = aggregate_domains(z, domain, n_domains).detach().cpu().numpy()
    d = domain.detach().cpu().numpy()
    for g in range(n_domains):
        if not (d == g).any():
            agg[g] = np.nan
    return agg


def _domain_centroids_nan_t(coords, domain, n_domains):
    """Compute per-domain spatial centroids ``(n_domains, C)`` as a NumPy array with ``NaN`` rows for absent domains."""
    coords = coords.detach().cpu().numpy()
    domain = domain.detach().cpu().numpy()
    C = coords.shape[1]
    out = np.full((n_domains, C), np.nan)
    for g in range(n_domains):
        m = domain == g
        if m.any():
            out[g] = coords[m].mean(0)
    return out


def _subsample_idx(n, cap, device):
    """Random index subset of size min(n, cap); full range if cap is None."""
    if cap is None or n <= cap:
        return torch.arange(n, device=device)
    return torch.randperm(n, device=device)[:cap]


def _maybe_subsample2(a, b, cap):
    """Independently subsample two clouds along dim 0 (None -> unchanged)."""
    ia = _subsample_idx(a.shape[0], cap, a.device)
    ib = _subsample_idx(b.shape[0], cap, b.device)
    return a[ia], b[ib]


def _local_origin_targets(visible_idx):
    """Return adjacent targets for every visible trajectory origin."""
    visible_idx = sorted(int(index) for index in visible_idx)
    targets = {}
    for position, origin in enumerate(visible_idx):
        adjacent = []
        if position:
            adjacent.append(visible_idx[position - 1])
        if position + 1 < len(visible_idx):
            adjacent.append(visible_idx[position + 1])
        targets[origin] = adjacent
    return targets


def _domainwise_sinkhorn(pred, pred_domain, true, true_domain, n_domains,
                         cap=None):
    """Equal-weight Sinkhorn over domains shared by both clouds."""
    values = []
    present = [dom for dom in range(n_domains)
               if (pred_domain == dom).any() and (true_domain == dom).any()]
    per_domain_cap = (None if cap is None else max(1, cap // len(present))) \
        if present else cap
    for dom in present:
        ip = pred_domain == dom
        iq = true_domain == dom
        xh, yt = _maybe_subsample2(pred[ip], true[iq], per_domain_cap)
        values.append(sinkhorn_ot(xh, yt))
    if not values:
        return pred.sum() * 0.0, present
    return torch.stack(values).mean(), present


def _domainwise_fused(pred_expr, pred_coords, pred_domain, true_expr,
                      true_coords, true_domain, n_domains, lam=None, cap=None):
    """Equal-weight fused-Sinkhorn over domains shared by both clouds."""
    values = []
    present = [dom for dom in range(n_domains)
               if (pred_domain == dom).any() and (true_domain == dom).any()]
    per_domain_cap = (None if cap is None else max(1, cap // len(present))) \
        if present else cap
    for dom in present:
        ip = pred_domain == dom
        iq = true_domain == dom
        x = pred_expr[ip]
        y = true_expr[iq]
        xp = pred_coords[ip]
        yp = true_coords[iq]
        ix = _subsample_idx(x.shape[0], per_domain_cap, x.device)
        iy = _subsample_idx(y.shape[0], per_domain_cap, y.device)
        values.append(fused_sinkhorn(x[ix], y[iy], xp[ix], yp[iy], lam=lam))
    if not values:
        return pred_expr.sum() * 0.0, present
    return torch.stack(values).mean(), present


def train_dynamics(graphs, latent_states, encoder, decoder, odefunc: LatentODEFunc,
                   flowfunc=None, *, visible_idx, n_domains, time_points,
                   device="cuda", epochs=400, lr=1e-3, w_state=10.0, w_ot=1.0,
                   w_sw=1.0, w_mmd=0.5, w_rec=0.05, w_tv=1e-2,
                   w_fused=1.0, w_kin=1e-3, w_geom=10.0, w_dropout=0.0, lam=None,
                   finetune_encoder=False, finetune_decoder=True,
                   use_latent_ot=False, loss_n_cap=None,
                   log_every=50, phi_fn=None, anchor=True,
                   anchor_state=None, anchor_geom=None, verbose=True,
                   state_mode="domain", domain_ot=None, origin_mode="first"):
    r"""Train Stage 2 domain-conditioned latent transcriptional and coordinate-flow Neural ODEs.

    Integrates latent states (at domain or single-cell granularity) and physical
    2D/3D coordinates across ``visible_idx`` snapshots, supervising trajectories
    with domain state/centroid matching, distribution-level fused coordinate-expression
    entropic Sinkhorn optimal transport, decoder count-likelihood anchoring,
    temporal smoothness, and Benamou-Brenier kinetic-energy regularization.

    Parameters
    ----------
    graphs : Sequence[dynast.data.graph.Graph]
        Spatial snapshot containers (including at minimum all indices in ``visible_idx``).
    latent_states : dict[int, torch.Tensor]
        Precomputed Stage 1 latent embeddings ``{t_idx: z_t}`` from
        :func:`~dynast.train.pretrain.encode_all`.
    encoder : torch.nn.Module
        Stage 1 variational encoder.
    decoder : dynast.models.decoder.ExpressionDecoder
        Stage 1 generative expression decoder mapping predicted latent states to gene space.
    odefunc : dynast.models.dynamics.LatentODEFunc
        Domain-conditioned latent transcriptional vector field :math:`f_\theta(\mathbf{z}, t, d)`.
    flowfunc : dynast.models.flow.VelocityFieldODE, optional
        Domain-conditioned 2D/3D spatial velocity field :math:`v_\phi(\mathbf{X}, t, d)`.
        When provided, enables coupled 4D coordinate-and-expression optimal transport;
        when ``None``, trains expression dynamics alone.
    visible_idx : Sequence[int]
        Sorted or unsorted snapshot indices used as observed training time points
        (excluding held-out time points during LOTO benchmarks).
    n_domains : int
        Total number of anatomical compartments or spatial niches across the series.
    time_points : Sequence[float] or numpy.ndarray
        Physical timestamps corresponding to every snapshot index ``0 .. T - 1``.
    device : str or torch.device, default="cuda"
        Target compute device for ODE integration and optimal-transport losses.
    epochs : int, default=400
        Number of Stage 2 Adam optimization epochs.
    lr : float, default=1e-3
        Adam learning rate for Stage 2 parameters.
    w_state : float, default=10.0
        Weight on domain-mean latent state matching loss against Stage 1 embeddings.
    w_ot : float, default=1.0
        Weight on expression-only entropic Sinkhorn loss (used when ``flowfunc`` is ``None``).
    w_sw : float, default=1.0
        Weight on sliced Wasserstein distance (used when ``flowfunc`` is ``None``).
    w_mmd : float, default=0.5
        Weight on multi-bandwidth RBF Maximum Mean Discrepancy (used when ``flowfunc`` is ``None``).
    w_rec : float, default=0.05
        Weight on detached Stage 1 count-likelihood anchoring when ``finetune_decoder=True``.
    w_tv : float, default=1e-2
        Weight on second-difference temporal smoothness regularization along latent trajectories.
    w_fused : float, default=1.0
        Weight on fused coordinate-expression entropic Sinkhorn optimal transport loss
        when ``flowfunc`` is active.
    w_kin : float, default=1e-3
        Weight on squared-velocity Benamou-Brenier kinetic-energy regularization of ``flowfunc``.
    w_geom : float, default=10.0
        Weight on variance-normalized domain-centroid spatial trajectory matching loss.
    w_dropout : float, default=0.0
        Optional weight on auxiliary zero-dropout binary cross-entropy loss during decoder fine-tuning.
    lam : float, optional
        Spatial-to-expression metric balancing constant :math:`\lambda` in
        :func:`~dynast.losses.spatial.fused_sinkhorn`; automatically calibrated via
        :func:`~dynast.losses.spatial.auto_lambda` when ``None``.
    finetune_encoder : bool, default=False
        If ``True``, backpropagate Stage 2 losses into the Stage 1 encoder weights.
    finetune_decoder : bool, default=True
        If ``True``, jointly fine-tune the Stage 1 expression decoder alongside the Neural ODEs.
    use_latent_ot : bool, default=False
        If ``True``, evaluate distribution transport costs directly in latent space
        rather than decoded expression space.
    loss_n_cap : int, optional
        Maximum cells subsampled per snapshot when forming :math:`O(N^2)` Sinkhorn
        and MMD cost matrices (``None`` uses all cells).
    log_every : int, default=50
        Epoch interval between printed loss diagnostics when ``verbose=True``.
    phi_fn : Callable[[torch.Tensor], torch.Tensor], optional
        Optional continuous spatial/environmental context callback supplied to ``odefunc``.
    anchor : bool, default=True
        Default fallback controlling piecewise-linear domain residual anchoring when
        ``anchor_state`` or ``anchor_geom`` is ``None``.
    anchor_state : bool, optional
        If ``True``, integrate ``odefunc`` as a nonlinear residual around piecewise-linear
        visible domain-latent knots; inherits ``anchor`` when ``None``.
    anchor_geom : bool, optional
        If ``True``, integrate ``flowfunc`` as a nonlinear residual around piecewise-linear
        visible domain-centroid knots; inherits ``anchor`` when ``None``.
    verbose : bool, default=True
        Whether to print periodic Stage 2 loss logs.
    state_mode : {"domain", "cell"}, default="domain"
        Granularity of latent ODE integration (``"domain"`` evolves ``n_domains``
        coupled compartment trajectories; ``"cell"`` evolves individual cell particles).
    domain_ot : bool, optional
        If ``True``, evaluate Sinkhorn / fused-Sinkhorn transport separately within
        each shared anatomical domain and average across domains; defaults to
        ``(state_mode == "cell")`` when ``None``.
    origin_mode : {"first", "multi_origin_local"}, default="first"
        Trajectory integration schedule: ``"first"`` integrates forward from the
        earliest visible snapshot across all visible times, whereas
        ``"multi_origin_local"`` integrates bidirectionally across adjacent visible
        snapshot pairs.

    Returns
    -------
    odefunc : dynast.models.dynamics.LatentODEFunc
        Trained latent transcriptional Neural ODE on ``device``.
    decoder : dynast.models.decoder.ExpressionDecoder
        Fine-tuned (or frozen) Stage 1 expression decoder on ``device``.
    flowfunc : dynast.models.flow.VelocityFieldODE or None
        Trained spatial coordinate-flow Neural ODE (or ``None`` if disabled).
    history : list[float]
        Total Stage 2 composite loss value recorded at each epoch.
    """
    if state_mode == "post_aggregate":
        state_mode = "cell"
    if state_mode not in ("domain", "cell"):
        raise ValueError("state_mode must be 'domain' or 'cell'")
    if origin_mode not in ("first", "multi_origin_local"):
        raise ValueError("origin_mode must be 'first' or 'multi_origin_local'")
    if domain_ot is None:
        domain_ot = state_mode == "cell"
    if anchor_state is None:
        anchor_state = anchor
    if anchor_geom is None:
        anchor_geom = anchor

    odefunc.to(device)
    decoder.to(device)
    params = list(odefunc.parameters())
    if finetune_decoder:
        params += list(decoder.parameters())
    if flowfunc is not None:
        flowfunc.to(device)
        params += list(flowfunc.parameters())
    if finetune_encoder:
        params += list(encoder.parameters())
    if not finetune_decoder:
        decoder.eval()
        for p in decoder.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=lr)

    g_by_idx = {g.t_idx: g.to(device) for g in graphs}
    tp = torch.as_tensor(time_points, dtype=torch.float32, device=device)
    visible_idx = sorted(visible_idx)
    t0 = visible_idx[0]
    t_eval = tp[visible_idx]  # increasing
    g0 = g_by_idx[t0]
    dom0 = g0.domain
    sf0 = g0.size_factor if getattr(encoder, "count_input", False) else None

    # compute pos_weight for dropout BCE from VISIBLE slices only 
    pos_weight = None
    if w_dropout > 0 and decoder.use_dropout_head:
        all_expr = torch.cat([g_by_idx[ti].feat for ti in visible_idx], dim=0)
        nonzero_count = (all_expr > 0).sum(0).float()
        zero_count = (all_expr == 0).sum(0).float()
        pos_weight = (nonzero_count / (zero_count + 1e-8)).to(device)

    # Lagrangian start cloud = the first visible slice's cells. Their
    # coordinates are integrated forward; their (fixed) domain labels are
    # carried along so each predicted cell knows which domain latent to use.
    if flowfunc is not None:
        X0 = g0.coords.detach()                 # [N0, C]
        # one normalization constant for the fused metric (computed at t0)
        if lam is None and origin_mode == "first":
            lam = auto_lambda(latent_states[t0], g0.coords) if use_latent_ot \
                else auto_lambda(g0.feat, g0.coords)

    # precompute encoder target states for visible times (detached: targets)
    def target_state(ti):
        if finetune_encoder:
            g = g_by_idx[ti]
            z, _, _ = encoder(g.feat, g.coords, g.knn_idx, t_idx=ti)
        else:
            z = latent_states[ti]
        return aggregate_domains(z, g_by_idx[ti].domain, n_domains)

    def target_cells(ti):
        if finetune_encoder:
            g = g_by_idx[ti]
            z, _, _ = encoder(g.feat, g.coords, g.knn_idx, t_idx=ti)
            return z
        return latent_states[ti]

    # ---- residual anchoring: make the LINEAR baseline the model's default. The
    #   anchor is the piecewise-constant velocity whose integral IS the linear
    #   interpolation through the visible per-domain knots, so dz/dt = v_anchor +
    #   residual_psi (and dX/dt = v_anchor[dom] + residual_theta) reproduce the
    #   baseline exactly when the residual is zero. The model then only learns the
    #   non-linear DEVIATION from linear interp, which both (a) makes the strong
    #   linear baseline the floor and (b) cures the from-zero coordinate overshoot.
    t_eval_np = t_eval.detach().cpu().numpy()
    anchor_z = None
    anchor_x = None
    if anchor_state:
        z_knots = np.stack([
            _aggregate_domains_nan(
                latent_states[ti], g_by_idx[ti].domain, n_domains)
            for ti in visible_idx
        ])  # [Tvis, n_domains, d]
        anchor_z = make_pcw_position(t_eval_np, z_knots, device=device)
    anchor_z_integrate = anchor_z
    if state_mode == "cell" and anchor_z is not None:
        anchor_z_integrate = lambda t: anchor_z(t)[dom0]
    if anchor_state:
        odefunc.set_anchor(anchor_z_integrate)
    if anchor_geom and flowfunc is not None:
        # geometry anchor: NaN-aware per-domain centroid knots (matches the
        # eval linear-geometry baseline cent_star). The flow integrates the
        # residual about this base, so zero residual gives X0 + (cent_star[dom]
        # - cent_t0[dom]) == the X_lin baseline.
        c_knots = np.stack([
            _domain_centroids_nan_t(g_by_idx[ti].coords,
                                    g_by_idx[ti].domain, n_domains)
            for ti in visible_idx
        ])  # [Tvis, n_domains, C]
        anchor_x = make_pcw_position(t_eval_np, c_knots, device=device)
        flowfunc.set_anchor(anchor_x)

    if origin_mode == "multi_origin_local":
        if len(visible_idx) < 2:
            raise ValueError("multi_origin_local requires at least two visible times")
        if flowfunc is None:
            raise ValueError("multi_origin_local requires flowfunc (3D/2D coordinate flow)")
        origin_targets = _local_origin_targets(visible_idx)
        lam_by_origin = {
            ti: (float(lam) if lam is not None else auto_lambda(
                latent_states[ti] if use_latent_ot else g_by_idx[ti].feat,
                g_by_idx[ti].coords))
            for ti in visible_idx
        }
        history = []
        for epoch in range(epochs):
            odefunc.train(); decoder.train(); flowfunc.train()
            if not finetune_decoder:
                decoder.eval()
            opt.zero_grad()
            loss_value = 0.0

            for origin, target_indices in origin_targets.items():
                origin_loss = torch.zeros((), device=device)
                source = g_by_idx[origin]
                source_domain = source.domain
                source_sf = (source.size_factor
                             if getattr(encoder, "count_input", False) else None)
                source_state = (target_state(origin) if state_mode == "domain"
                                else target_cells(origin))
                source_coords = source.coords.detach()
                source_anchor_z = anchor_z
                if state_mode == "cell" and anchor_z is not None:
                    source_anchor_z = lambda t, dom=source_domain: anchor_z(t)[dom]
                degree = max(len(target_indices), 1)
                neighbor_states = {}

                for target in target_indices:
                    target_graph = g_by_idx[target]
                    pair_t = tp[torch.as_tensor(
                        [origin, target], dtype=torch.long, device=device)]
                    odefunc.set_context(phi_fn=phi_fn)
                    odefunc.set_anchor(source_anchor_z if anchor_state else None)
                    z_pair = integrate(
                        odefunc, source_state, pair_t,
                        dom_ids=(source_domain if state_mode == "cell" else None))
                    X_pair = integrate_coords(
                        flowfunc, source_coords, pair_t, dom_ids=source_domain,
                        anchor_fn=anchor_x)
                    z_pred_state = z_pair[-1]
                    X_pred = X_pair[-1]
                    neighbor_states[target] = z_pred_state
                    edge_weight = 1.0 / degree

                    z_target_cells = target_cells(target)
                    z_target = aggregate_domains(
                        z_target_cells, target_graph.domain, n_domains).detach()
                    target_present = torch.zeros(
                        n_domains, dtype=torch.bool, device=device)
                    target_present[target_graph.domain.unique()] = True
                    source_present = torch.zeros_like(target_present)
                    source_present[source_domain.unique()] = True
                    shared = target_present & source_present
                    if not shared.any():
                        continue
                    z_pred_mean = (
                        z_pred_state if state_mode == "domain" else
                        aggregate_domains(z_pred_state, source_domain, n_domains))
                    origin_loss = origin_loss + edge_weight * w_state * (
                        (z_pred_mean[shared] - z_target[shared]) ** 2).mean()

                    if use_latent_ot:
                        pred_feat = (z_pred_state if state_mode == "cell" else
                                     z_pred_state[source_domain])
                        true_feat = z_target_cells.detach()
                    else:
                        pred_z = (z_pred_state if state_mode == "cell" else
                                  z_pred_state[source_domain])
                        out = decoder(
                            pred_z, size_factor=source_sf, b_idx=origin)
                        pred_feat = decoder.mean(out)
                        true_feat = target_graph.feat

                    predicted_shared = shared[source_domain]
                    ip = _subsample_idx(
                        int(predicted_shared.sum().item()), loss_n_cap, device)
                    iq = _subsample_idx(
                        true_feat.shape[0], loss_n_cap, true_feat.device)
                    if domain_ot:
                        fused_value, _ = _domainwise_fused(
                            pred_feat, X_pred, source_domain,
                            true_feat, target_graph.coords, target_graph.domain,
                            n_domains, lam=lam_by_origin[origin], cap=loss_n_cap)
                    else:
                        fused_value = fused_sinkhorn(
                            pred_feat[predicted_shared][ip], true_feat[iq],
                            X_pred[predicted_shared][ip], target_graph.coords[iq],
                            lam=lam_by_origin[origin])
                    origin_loss = origin_loss + edge_weight * w_fused * fused_value

                    c_pred = aggregate_domains(X_pred, source_domain, n_domains)
                    c_target = aggregate_domains(
                        target_graph.coords, target_graph.domain, n_domains).detach()
                    c_pred_shared = c_pred[shared]
                    c_target_shared = c_target[shared]
                    spread = (
                        c_target_shared
                        - c_target_shared.mean(0, keepdim=True)
                    ).pow(2).mean()
                    origin_loss = origin_loss + edge_weight * w_geom * (
                        (c_pred_shared - c_target_shared) ** 2
                    ).mean() / (spread + 1e-8)

                    if w_kin > 0:
                        flowfunc.set_context(z_fn=None)
                        flowfunc.set_anchor(None)
                        velocities = torch.stack([
                            flowfunc(pair_t[j], X_pair[j])
                            for j in range(len(pair_t))
                        ])
                        flowfunc.set_anchor(anchor_x if anchor_geom else None)
                        origin_loss = (
                            origin_loss + edge_weight * w_kin
                            * kinetic_energy(velocities))

                if w_tv > 0 and len(target_indices) == 2:
                    left, right = sorted(target_indices)
                    origin_loss = origin_loss + w_tv * (
                        neighbor_states[right] - 2 * source_state
                        + neighbor_states[left]
                    ).pow(2).mean()

                origin_loss.backward()
                loss_value += float(origin_loss.detach().item())

            if finetune_decoder:
                decoder_loss = torch.zeros((), device=device)
                for ti in visible_idx:
                    graph = g_by_idx[ti]
                    z_target_cells = target_cells(ti)
                    z_target = aggregate_domains(
                        z_target_cells, graph.domain, n_domains).detach()
                    size_factor = (graph.size_factor
                                   if getattr(encoder, "count_input", False) else None)
                    anchor_latent = (z_target_cells if state_mode == "cell" else
                                     z_target[graph.domain])
                    out_anchor = decoder(
                        anchor_latent, size_factor=size_factor, b_idx=graph.t_idx)
                    decoder_loss = (
                        decoder_loss + w_rec
                        * decoder.loss(out_anchor, graph.feat))
                    if (w_dropout > 0 and decoder.use_dropout_head
                            and "dropout_logits" in out_anchor):
                        target_is_zero = (graph.feat == 0).float()
                        dropout_loss = F.binary_cross_entropy_with_logits(
                            out_anchor["dropout_logits"], target_is_zero,
                            pos_weight=pos_weight)
                        decoder_loss = decoder_loss + w_dropout * dropout_loss
                decoder_loss.backward()
                loss_value += float(decoder_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            history.append(loss_value)
            if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
                print(
                    f"[dynamics multi-origin] epoch {epoch:4d}  "
                    f"loss {loss_value:.4f}")
        return odefunc, decoder, flowfunc, history

    history = []
    for epoch in range(epochs):
        odefunc.train(); decoder.train()
        if flowfunc is not None:
            flowfunc.train()
        if not finetune_decoder:
            decoder.eval()
        opt.zero_grad()

        z_state0 = target_state(t0) if state_mode == "domain" else target_cells(t0)
        odefunc.set_context(phi_fn=phi_fn)
        if anchor_state:
            odefunc.set_anchor(anchor_z_integrate)
        z_traj = integrate(odefunc, z_state0, t_eval,
                           dom_ids=(dom0 if state_mode == "cell" else None))
        if flowfunc is not None:
            # per-domain geometry: carry the start cloud's domain labels so the
            # velocity field conditions on each cell's domain (set_domain). The
            # anchor (residual mode) makes the linear baseline the default flow.
            X_traj = integrate_coords(flowfunc, X0, t_eval, dom_ids=dom0,
                                      anchor_fn=anchor_x)  # [Tvis, N0, C]

        loss = 0.0
        for j, ti in enumerate(visible_idx):
            g = g_by_idx[ti]
            z_state_t = z_traj[j]

            # (1) latent state-matching against the encoder target
            z_target_cells = target_cells(ti)
            z_target = aggregate_domains(
                z_target_cells, g.domain, n_domains).detach()
            target_present = torch.zeros(
                n_domains, dtype=torch.bool, device=device)
            target_present[g.domain.unique()] = True
            if state_mode == "cell":
                pred_present = torch.zeros(
                    n_domains, dtype=torch.bool, device=device)
                pred_present[dom0.unique()] = True
                target_present = target_present & pred_present
            if not target_present.any():
                continue
            z_pred_mean = (z_state_t if state_mode == "domain" else
                           aggregate_domains(z_state_t, dom0, n_domains))
            loss = loss + w_state * (
                (z_pred_mean[target_present] - z_target[target_present]) ** 2
            ).mean()

            if flowfunc is None:
                # ---- expression-only distribution losses ----
                if use_latent_ot:
                    pred_feat = (z_state_t if state_mode == "cell" else
                                 z_state_t[g.domain])
                    true_feat = z_target_cells.detach()
                else:
                    size_factor = g.size_factor if getattr(encoder, "count_input", False) else None
                    pred_z = z_state_t if state_mode == "cell" else z_state_t[g.domain]
                    if state_mode == "cell":
                        size_factor, b_idx = sf0, t0
                    else:
                        b_idx = g.t_idx
                    out = decoder(pred_z, size_factor=size_factor, b_idx=b_idx)
                    pred_feat = decoder.mean(out)         # [N,G], keeps grad
                    true_feat = g.feat
                # subsample both clouds for the O(N^2) OT/MMD terms (OT is robust to subsampling). None -> use all cells.
                xh, ge = _maybe_subsample2(pred_feat, true_feat, loss_n_cap)
                if domain_ot:
                    pred_dom = dom0 if state_mode == "cell" else g.domain
                    ot_value, _ = _domainwise_sinkhorn(
                        pred_feat, pred_dom, true_feat, g.domain,
                        n_domains, cap=loss_n_cap)
                else:
                    ot_value = sinkhorn_ot(xh, ge)
                loss = loss + w_ot * ot_value
                loss = loss + w_sw * sliced_wasserstein(xh, ge)
                loss = loss + w_mmd * mmd_rbf(xh, ge)
            else:
                # ---- coupled 4D fused (coords, expr) optimal transport on the predicted
                #      cloud (Lagrangian start cells flowed to time ti) ----
                X_pred_t = X_traj[j]                      # [N0, C]
                if use_latent_ot:
                    pred_feat = (z_state_t if state_mode == "cell" else
                                 z_state_t[dom0])
                    true_feat = z_target_cells.detach()
                else:
                    # decode at start-cloud domains, scaled by the start cells'
                    # own library sizes (those are the cells being flowed forward)
                    size_factor = sf0 if getattr(encoder, "count_input", False) else None
                    pred_z = z_state_t if state_mode == "cell" else z_state_t[dom0]
                    out = decoder(pred_z, size_factor=size_factor, b_idx=t0)
                    pred_feat = decoder.mean(out)
                    true_feat = g.feat
                # subsample the predicted cloud and the observed slice
                # independently for the O(N^2) fused-Sinkhorn .
                predicted_present = target_present[dom0]
                pred_feat_present = pred_feat[predicted_present]
                X_pred_present = X_pred_t[predicted_present]
                ip = _subsample_idx(
                    pred_feat_present.shape[0], loss_n_cap,
                    pred_feat_present.device)
                iq = _subsample_idx(true_feat.shape[0], loss_n_cap, true_feat.device)
                if domain_ot:
                    fused_value, _ = _domainwise_fused(
                        pred_feat, X_pred_t, dom0, true_feat, g.coords,
                        g.domain, n_domains, lam=lam, cap=loss_n_cap)
                else:
                    fused_value = fused_sinkhorn(
                        pred_feat_present[ip], true_feat[iq],
                        X_pred_present[ip], g.coords[iq], lam=lam)
                loss = loss + w_fused * fused_value

                # (1b) GEOMETRY state-matching — the flow analog of w_state.
                #   The flowed cloud carries dom0 labels, so its per-domain
                #   centroid is directly comparable to the OBSERVED per-domain
                #   centroid at time ti (a legitimate, directly-observed target
                #   at a visible time, just like the latent target_state). This
                #   is the signal the flow was missing: distribution matching +
                #   a kinetic penalty alone leaves the velocity field
                #   under-determined (C1) and biases it toward NO motion, so it
                #   never recovers the true rotation/growth. Normalized by the
                #   target centroid spread so the term is dimensionless and does
                #   not dominate the clipped global grad norm.
                c_pred = aggregate_domains(X_pred_t, dom0, n_domains)
                c_target = aggregate_domains(g.coords, g.domain, n_domains).detach()
                c_pred_present = c_pred[target_present]
                c_target_present = c_target[target_present]
                spread = (
                    c_target_present
                    - c_target_present.mean(0, keepdim=True)
                ).pow(2).mean()
                loss = loss + w_geom * (
                    (c_pred_present - c_target_present) ** 2
                ).mean() / (spread + 1e-8)

            # (3) decoder anchor: train decoder on the ENCODER latent (detached
            #     from the ODE) so the count likelihood shapes the decoder
            #     without swamping the dynamics gradient.
            if finetune_decoder:
                size_factor = g.size_factor if getattr(encoder, "count_input", False) else None
                anchor_latent = (z_target_cells if state_mode == "cell" else
                                 z_target[g.domain])
                out_anchor = decoder(anchor_latent, size_factor=size_factor,
                                     b_idx=g.t_idx)
                loss = loss + w_rec * decoder.loss(out_anchor, g.feat)
                # dropout BCE loss 
                if w_dropout > 0 and decoder.use_dropout_head and "dropout_logits" in out_anchor:
                    target_is_zero = (g.feat == 0).float()
                    dropout_loss = F.binary_cross_entropy_with_logits(
                        out_anchor["dropout_logits"], target_is_zero, pos_weight=pos_weight)
                    loss = loss + w_dropout * dropout_loss
        # temporal smoothness of the latent trajectory
        if z_traj.shape[0] > 2:
            tv = ((z_traj[2:] - 2 * z_traj[1:-1] + z_traj[:-2]) ** 2).mean()
            loss = loss + w_tv * tv
        # kinetic-energy regularizer on the flow velocities. In anchored
        # mode this is computed on the RESIDUAL field (anchor off) so it penalizes
        # DEVIATION from the linear baseline, not the baseline's own motion (which
        # the anchor supplies) — penalizing the latter would pull the flow back
        # toward no-motion and defeat the anchor.
        if flowfunc is not None and w_kin > 0:
            flowfunc.set_context(z_fn=None)
            flowfunc.set_anchor(None)
            vels = torch.stack([flowfunc(t_eval[j], X_traj[j])
                                for j in range(len(visible_idx))])
            if anchor_geom:
                flowfunc.set_anchor(anchor_x)
            loss = loss + w_kin * kinetic_energy(vels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        history.append(loss.item())
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"[dynamics] epoch {epoch:4d}  loss {loss.item():.4f}")
    return odefunc, decoder, flowfunc, history


@torch.no_grad()
def predict_state(odefunc, z_state0, t_eval, device="cuda", phi_fn=None,
                  anchor_fn=None, dom_ids=None):
    """Integrate a trained latent transcriptional Neural ODE across ``t_eval`` without gradient tracking.

    Parameters
    ----------
    odefunc : dynast.models.dynamics.LatentODEFunc
        Trained Stage 2 latent vector field placed in evaluation mode.
    z_state0 : torch.Tensor
        Initial latent state tensor at ``t_eval[0]`` of shape ``(n_domains, d_latent)``
        (in ``"domain"`` mode) or ``(N, d_latent)`` (in ``"cell"`` mode).
    t_eval : Sequence[float] or numpy.ndarray or torch.Tensor
        1D monotonic sequence of evaluation timestamps (increasing for forward
        integration or decreasing for backward integration) starting at the timestamp
        of ``z_state0``.
    device : str or torch.device, default="cuda"
        Target compute device for RK4 integration.
    phi_fn : Callable[[torch.Tensor], torch.Tensor], optional
        Optional spatial/context callback attached via ``odefunc.set_context``.
    anchor_fn : Callable[[torch.Tensor], torch.Tensor], optional
        Optional piecewise-linear domain-latent anchor function attached via
        ``odefunc.set_anchor``.
    dom_ids : torch.Tensor, optional
        Per-particle integer domain indices of shape ``(N,)`` required when
        integrating single-cell particles (``state_mode="cell"``).

    Returns
    -------
    torch.Tensor
        Integrated latent trajectory tensor of shape ``(len(t_eval), M, d_latent)``.
    """
    odefunc.eval()
    odefunc.set_context(phi_fn=phi_fn)
    odefunc.set_anchor(anchor_fn)
    return integrate(odefunc, z_state0.to(device),
                     torch.as_tensor(t_eval, dtype=torch.float32, device=device),
                     method="rk4", dom_ids=dom_ids)
