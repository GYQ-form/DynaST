from types import SimpleNamespace

import torch

from dynast.models import LatentODEFunc, integrate
from dynast.train.train_dynamics import (
    _domainwise_fused,
    _domainwise_sinkhorn,
    aggregate_domains,
    train_dynamics,
)


class TinyGraph(SimpleNamespace):
    def to(self, device):
        for key in ("feat", "coords", "domain"):
            setattr(self, key, getattr(self, key).to(device))
        return self


def _inputs():
    domain = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    graphs = []
    latent = {}
    for ti, shift in enumerate((0.0, 0.2, 0.4)):
        graphs.append(TinyGraph(
            t_idx=ti,
            feat=torch.ones(4, 2) * (ti + 1),
            coords=torch.tensor([[0.0, 0.0], [0.1, 0.0],
                                 [1.0, 0.0], [1.1, 0.0]]) + shift,
            domain=domain.clone(), size_factor=None,
        ))
        latent[ti] = torch.tensor([
            [0.0 + shift, 0.0], [0.1 + shift, 0.1],
            [1.0 + shift, 0.2], [1.1 + shift, 0.3],
        ])
    return graphs, latent, domain


def _ode():
    return LatentODEFunc(
        d_latent=2, coord_dim=2, hidden=16, n_freqs=2, use_flow=False,
        n_domains=2, dom_emb_dim=2)


def test_particle_ode_keeps_one_latent_per_cell():
    _graphs, latent, domain = _inputs()
    trajectory = integrate(
        _ode(), latent[0], torch.tensor([0.0, 1.0]), dom_ids=domain)
    assert trajectory.shape == (2, 4, 2)
    assert not torch.equal(trajectory[0, 0], trajectory[0, 1])


def test_post_aggregate_training_smoke_preserves_particle_shape():
    graphs, latent, domain = _inputs()
    ode = _ode()
    train_dynamics(
        graphs, latent, torch.nn.Identity(), torch.nn.Identity(), ode,
        visible_idx=[0, 1, 2], n_domains=2, time_points=[0.0, 1.0, 2.0],
        device="cpu", epochs=1, finetune_decoder=False, use_latent_ot=True,
        state_mode="cell", domain_ot=True, anchor=False, w_tv=0.0,
        loss_n_cap=4, verbose=False)
    trajectory = integrate(
        ode, latent[0], torch.tensor([0.0, 1.0]), dom_ids=domain)
    assert trajectory.shape[1] == latent[0].shape[0]
    assert aggregate_domains(trajectory[-1], domain, 2).shape == (2, 2)


def test_domain_specific_ot_is_finite_and_differentiable():
    pred = torch.tensor([[0.0], [0.2], [1.0], [1.2]], requires_grad=True)
    true = torch.tensor([[0.1], [0.9], [1.1]])
    pred_domain = torch.tensor([0, 0, 1, 1])
    true_domain = torch.tensor([0, 1, 1])
    ot, present = _domainwise_sinkhorn(
        pred, pred_domain, true, true_domain, 2, cap=4)
    coords_pred = torch.cat([pred, torch.zeros_like(pred)], dim=1)
    coords_true = torch.cat([true, torch.zeros_like(true)], dim=1)
    fused, fused_present = _domainwise_fused(
        pred, coords_pred, pred_domain, true, coords_true, true_domain, 2,
        cap=4)
    loss = ot + fused
    loss.backward()
    assert present == [0, 1]
    assert fused_present == [0, 1]
    assert torch.isfinite(loss)
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
