r"""DynaST: Generative 4D Spatial Transcriptomics.

Reconstructs continuous, queryable four-dimensional (3D space + time) virtual
tissues from sparse, unpaired spatial transcriptomics snapshots:

- **Stage 1 (Graph-free Count ZINB-VAE)**: encodes per-cell raw transcript
  counts onto a smooth latent transcriptional manifold via
  :class:`~dynast.models.encoder.FeedForwardEncoder` and
  :class:`~dynast.models.decoder.ExpressionDecoder`, explicitly accounting for
  library size, overdispersion, and technical dropout.
- **Stage 2 (Domain-conditioned Dual Neural ODEs)**: evolves latent
  transcriptional states (:math:`d\mathbf{z}/dt = f_\theta(\mathbf{z}, t, \mathbf{e}_d)`)
  and physical spatial coordinates (:math:`d\mathbf{X}/dt = v_\phi(\mathbf{X}, t, \mathbf{e}_d)`)
  jointly via distribution-level fused entropic optimal transport.
"""
from __future__ import annotations

__version__ = "0.1.0"

from . import analysis, data, datasets, eval, losses, models, train, utils  # noqa: F401
from .api import DynaST, DynaSTConfig  # noqa: F401


def __getattr__(name: str):
    if name in ("viz", "contrib"):
        import importlib
        mod = importlib.import_module(f"dynast.{name}")
        globals()[name] = mod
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
    "contrib",
    "viz",
]
