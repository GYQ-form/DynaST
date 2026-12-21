"""Stage 2 training: latent Neural ODE dynamics + distribution-level losses.

Latent-state representation (pseudocode sec. 3.1):
  (A) domain aggregation  -- per-domain mean of z, evolved independently.
      Cleanest for correctness validation on simulated data, since the
      simulator's latent trajectory is defined per domain.
  (B) per-cell + graph     -- evolve z [N,d] directly (higher ceiling).

The ODE evolves a domain-state matrix z_state [n_domains, d] from t0 across the
visible/target times; the decoder maps the per-cell latent (state broadcast to
that time's cells) to expression.

Two geometry regimes (selected by ``flowfunc``):
  * path A (flowfunc=None): geometry is borrowed from the observed slice; the
    decoded field is compared in gene space only (sinkhorn/sw/mmd on expr).
  * path B (flowfunc given): a learned velocity field also evolves the cell
    COORDINATES (Lagrangian, from the first visible slice's cells); the decoded
    field is compared against observations with a JOINT fused-Sinkhorn surrogate
    on ``cat([lam*coords, expr])``, which couples expression and geometry in one
    transport problem. A kinetic-energy regularizer keeps the flow smooth (the
    no-correspondence setting C1 leaves the flow otherwise under-determined).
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
    """Mean-pool latent by domain. z [N,d], domain [N] -> [n_domains, d]."""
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
    """Per-domain coordinate centroid [n_domains, C] (numpy), NaN for absent."""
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
    """Train the latent ODE (+ optional coordinate flow) to match the field.

    latent_states: {t_idx: z [N_t,d]} from Stage 1 (encode_all).
    visible_idx:   list of time indices the model may see (others held out).
    time_points:   array of float times aligned with t_idx.
    flowfunc:      VelocityFieldODE for path B (predict geometry); None = path A.

    Loss terms:
      * state-matching (w_state): the ODE trajectory must pass through the
        encoder's aggregated latent state at each visible time. With a shared
        amortized encoder these states are legitimate, directly-observed
        targets, so this is the strongest and most direct learning signal for
        the dynamics (avoids the ODE getting starved by a large recon term).
      * path A: distribution OT/SW/MMD (w_ot/w_sw/w_mmd) on expression only.
        path B: fused-Sinkhorn (w_fused) on cat([lam*coords, expr]) between the
        model-flowed predicted cloud and the observed slice, + kinetic energy
        (w_kin) on the velocity field.
      * geometry state-matching (w_geom, path B): per-domain centroid of the
        flowed cloud vs. the OBSERVED per-domain centroid at each visible time —
        the flow analog of w_state, and the term that lets the velocity field
        recover true motion instead of collapsing toward no-motion under C1.
      * recon NLL (w_rec, small): anchors the decoder to the count likelihood.
      * temporal smoothness (w_tv) of the latent trajectory.
      * dropout BCE (w_dropout): per-gene binary classifier loss for zero
        expression (NTF paradigm), with pos_weight from visible slices.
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

    # compute pos_weight for dropout BCE from VISIBLE slices only (NTF paradigm)
    pos_weight = None
    if w_dropout > 0 and decoder.use_dropout_head:
        all_expr = torch.cat([g_by_idx[ti].feat for ti in visible_idx], dim=0)
        nonzero_count = (all_expr > 0).sum(0).float()
        zero_count = (all_expr == 0).sum(0).float()
        pos_weight = (nonzero_count / (zero_count + 1e-8)).to(device)

    # path B: Lagrangian start cloud = the first visible slice's cells. Their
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
            raise ValueError("multi_origin_local currently requires path B")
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
                # ---- path A: gene-space distribution losses ----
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
                # subsample both clouds for the O(N^2) OT/MMD terms (design §5;
                # OT is robust to subsampling). None -> use all cells.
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
                # ---- path B: fused (coords, expr) coupling on the predicted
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
                # independently for the O(N^2) fused-Sinkhorn (design §5).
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
                # dropout BCE loss (NTF paradigm)
                if w_dropout > 0 and decoder.use_dropout_head and "dropout_logits" in out_anchor:
                    target_is_zero = (g.feat == 0).float()
                    dropout_loss = F.binary_cross_entropy_with_logits(
                        out_anchor["dropout_logits"], target_is_zero, pos_weight=pos_weight)
                    loss = loss + w_dropout * dropout_loss
        # temporal smoothness of the latent trajectory
        if z_traj.shape[0] > 2:
            tv = ((z_traj[2:] - 2 * z_traj[1:-1] + z_traj[:-2]) ** 2).mean()
            loss = loss + w_tv * tv
        # path B: kinetic energy regularizer on the flow velocities. In anchored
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
    """Integrate to arbitrary times. Returns z_traj [len(t_eval), n_domains, d].

    anchor_fn (optional): per-domain baseline latent velocity (residual mode);
    MUST be passed at eval if the model was trained with an anchor, else the
    integration runs the residual-only field and the prediction is meaningless.
    """
    odefunc.eval()
    odefunc.set_context(phi_fn=phi_fn)
    odefunc.set_anchor(anchor_fn)
    return integrate(odefunc, z_state0.to(device),
                     torch.as_tensor(t_eval, dtype=torch.float32, device=device),
                     method="rk4", dom_ids=dom_ids)
