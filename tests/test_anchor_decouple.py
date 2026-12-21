from types import SimpleNamespace

import torch

from dynast.models import LatentODEFunc, VelocityFieldODE
from dynast.train.train_dynamics import train_dynamics


class TinyGraph(SimpleNamespace):
    def to(self, device):
        for key in ("feat", "coords", "domain"):
            value = getattr(self, key)
            if hasattr(value, "to"):
                setattr(self, key, value.to(device))
        return self


def _tiny_inputs():
    graphs = []
    latent = {}
    domain = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    for ti, shift in enumerate([0.0, 0.5, 1.0]):
        coords = torch.tensor([
            [0.0 + shift, 0.0],
            [0.2 + shift, 0.0],
            [1.0 + shift, 0.1],
            [1.2 + shift, 0.1],
        ], dtype=torch.float32)
        feat = torch.ones(4, 3, dtype=torch.float32) * (ti + 1)
        graphs.append(TinyGraph(
            t_idx=ti, feat=feat, coords=coords, domain=domain.clone(),
            size_factor=None))
        latent[ti] = torch.tensor([
            [0.0 + shift, 0.0],
            [0.1 + shift, 0.1],
            [1.0 + shift, 0.2],
            [1.1 + shift, 0.2],
        ], dtype=torch.float32)
    return graphs, latent


def _build_funcs():
    odefunc = LatentODEFunc(
        d_latent=2, coord_dim=2, hidden=16, n_freqs=2, use_flow=False,
        n_domains=2, dom_emb_dim=2)
    flowfunc = VelocityFieldODE(
        coord_dim=2, hidden=16, n_freqs=2, n_domains=2, dom_emb_dim=2)
    return odefunc, flowfunc


def test_anchor_state_and_geometry_can_be_enabled_independently():
    graphs, latent = _tiny_inputs()
    decoder = torch.nn.Identity()
    encoder = torch.nn.Identity()

    odefunc, flowfunc = _build_funcs()
    train_dynamics(
        graphs, latent, encoder, decoder, odefunc, flowfunc,
        visible_idx=[0, 1, 2], n_domains=2, time_points=[0.0, 1.0, 2.0],
        device="cpu", epochs=0, finetune_decoder=False,
        anchor_state=False, anchor_geom=True, verbose=False)
    assert odefunc._anchor_fn is None
    assert flowfunc._anchor_fn is not None

    odefunc, flowfunc = _build_funcs()
    train_dynamics(
        graphs, latent, encoder, decoder, odefunc, flowfunc,
        visible_idx=[0, 1, 2], n_domains=2, time_points=[0.0, 1.0, 2.0],
        device="cpu", epochs=0, finetune_decoder=False,
        anchor_state=True, anchor_geom=False, verbose=False)
    assert odefunc._anchor_fn is not None
    assert flowfunc._anchor_fn is None
