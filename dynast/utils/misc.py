"""Misc utilities: seeding, device selection, Fourier time features."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 7) -> None:
    """Reproducibility. Mirrors SpaLP.utils.set_seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer: str | None = None) -> torch.device:
    """Pick a CUDA device, defaulting to the *last* visible card.

    The project constraint is to use only the last one or two GPUs. We
    recommend launching with ``CUDA_VISIBLE_DEVICES=0`` (or ``0,1``); within
    the visible set this returns the last index.
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.device_count() - 1}")
    return torch.device("cpu")


class FourierFeatures(torch.nn.Module):
    """Map a scalar time t -> [sin(2^i pi t), cos(2^i pi t)] features.

    Output dim = 2 * n_freqs (+1 if include_input). Used to condition the
    latent ODE on continuous time (pseudocode sec. 3.2, gamma(t)).
    """

    def __init__(self, n_freqs: int = 8, include_input: bool = True):
        super().__init__()
        self.n_freqs = n_freqs
        self.include_input = include_input
        self.register_buffer(
            "freqs", 2.0 ** torch.arange(n_freqs).float() * np.pi
        )

    @property
    def out_dim(self) -> int:
        return 2 * self.n_freqs + (1 if self.include_input else 0)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [...] scalar or [B] -> [..., out_dim]
        t = t.reshape(-1, 1).float()  # [B,1]
        ang = t * self.freqs[None, :]  # [B, n_freqs]
        feats = [torch.sin(ang), torch.cos(ang)]
        if self.include_input:
            feats.insert(0, t)
        return torch.cat(feats, dim=-1)
