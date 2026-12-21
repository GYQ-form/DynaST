"""DynaST: Generative 4D Spatial Transcriptomics.

Reconstruct continuous, queryable 4D (3D space + time) spatial transcriptomes
from sparse, unpaired spatial snapshots:

- **Stage 1 (Count ZINB-VAE)**: maps raw gene counts onto a smooth latent
  manifold accounting for library size, overdispersion, and dropout.
- **Stage 2 (Domain-conditioned dual Neural ODEs)**: evolves latent
  transcriptional states (``dz/dt = f_theta(z, t, d)``) and 3D spatial
  coordinates (``dX/dt = v_phi(X, t, d)``) trained via distribution-level
  fused entropic optimal transport.
"""
from __future__ import annotations

__version__ = "0.1.0"

from . import analysis, data, datasets, eval, losses, models, train, utils  # noqa: F401
from .api import DynaST, DynaSTConfig  # noqa: F401


def __getattr__(name: str):
    if name == "viz":
        import importlib
        mod = importlib.import_module("dynast.viz")
        globals()["viz"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "DynaST",
    "DynaSTConfig",
    "datasets",
    "data",
    "models",
    "losses",
    "train",
    "eval",
    "analysis",
    "utils",
    "viz",
]
