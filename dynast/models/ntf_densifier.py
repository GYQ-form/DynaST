"""Optional NTF-style 3-D spatial densification.

This module implements the part of NTF that is useful after Dynast inference:
an implicit neural field with a multi-resolution hash-grid positional encoding.
It deliberately does not import the separate NTF repository, so the default
Dynast installation remains self contained.  Coordinates are sampled inside a
KD-tree distance shell, then expression is queried from the fitted field.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class NTFDensifyConfig:
    """Configuration for :func:`densify_point_cloud`."""

    n_generate: int = 0
    density_factor: float = 2.0
    epochs: int = 80
    batch_size: int = 2048
    learning_rate: float = 1e-3
    hidden: int = 64
    depth: int = 2
    n_levels: int = 8
    features_per_level: int = 2
    log2_hashmap_size: int = 15
    base_resolution: int = 2
    level_scale: float = 1.5
    dist_tol: float = 2.0
    seed: int = 0
    device: str | torch.device | None = None


def _hash(coords: torch.Tensor, log2_hashmap_size: int) -> torch.Tensor:
    """The integer hash used by NTF's PyTorch hash-grid implementation."""
    primes = (1, 2654435761, 805459861, 3674653429,
              2097192037, 1434869437, 2165219737)
    value = torch.zeros_like(coords[..., 0])
    for axis in range(coords.shape[-1]):
        value ^= coords[..., axis] * primes[axis]
    return value & ((1 << int(log2_hashmap_size)) - 1)


class _HashGrid3D(nn.Module):
    """Small pure-PyTorch multi-resolution 3-D hash-grid encoder."""

    _OFFSETS = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
        dtype=torch.long,
    )

    def __init__(self, *, n_levels: int, features_per_level: int,
                 log2_hashmap_size: int, base_resolution: int,
                 level_scale: float):
        super().__init__()
        if n_levels < 1 or features_per_level < 1:
            raise ValueError("n_levels and features_per_level must be positive")
        self.n_levels = int(n_levels)
        self.features_per_level = int(features_per_level)
        self.log2_hashmap_size = int(log2_hashmap_size)
        self.base_resolution = int(base_resolution)
        self.level_scale = float(level_scale)
        if self.base_resolution < 1 or self.level_scale <= 1:
            raise ValueError("base_resolution must be >=1 and level_scale >1")
        table_size = 1 << self.log2_hashmap_size
        self.embeddings = nn.ModuleList([
            nn.Embedding(table_size, self.features_per_level)
            for _ in range(self.n_levels)
        ])
        for embedding in self.embeddings:
            nn.init.uniform_(embedding.weight, -1e-4, 1e-4)
        self.register_buffer("offsets", self._OFFSETS, persistent=False)

    @property
    def output_dim(self) -> int:
        return self.n_levels * self.features_per_level

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # NTF expects normalized coordinates.  Clamping also prevents a query
        # on the shell boundary from indexing one voxel beyond the grid.
        xyz = xyz.clamp(0.0, 1.0)
        features = []
        offsets = self.offsets.to(device=xyz.device)
        for level, embedding in enumerate(self.embeddings):
            resolution = max(1, int(self.base_resolution * self.level_scale ** level))
            scaled = xyz * float(resolution)
            minimum = torch.floor(scaled).to(torch.long)
            fraction = scaled - minimum.to(scaled.dtype)
            vertices = minimum[:, None, :] + offsets[None, :, :]
            indices = _hash(vertices, self.log2_hashmap_size)
            values = embedding(indices)
            weights = torch.where(offsets[None].bool(), fraction[:, None],
                                  1.0 - fraction[:, None]).prod(dim=-1)
            features.append((values * weights[..., None]).sum(dim=1))
        return torch.cat(features, dim=-1)


class NTFSpatialField(nn.Module):
    """NTF-like continuous expression field used for post-inference queries."""

    def __init__(self, n_genes: int, config: NTFDensifyConfig):
        super().__init__()
        self.encoder = _HashGrid3D(
            n_levels=config.n_levels,
            features_per_level=config.features_per_level,
            log2_hashmap_size=config.log2_hashmap_size,
            base_resolution=config.base_resolution,
            level_scale=config.level_scale,
        )
        layers: list[nn.Module] = []
        in_features = self.encoder.output_dim
        for _ in range(max(0, int(config.depth))):
            layers.extend([nn.Linear(in_features, int(config.hidden)), nn.ReLU()])
            in_features = int(config.hidden)
        layers.append(nn.Linear(in_features, int(n_genes)))
        self.expression_net = nn.Sequential(*layers)

    def forward(self, xyz_normalized: torch.Tensor) -> torch.Tensor:
        # Fit in log-count space; this is numerically much more stable for the
        # highly skewed count values emitted by NB/ZINB Dynast decoders.
        return F.softplus(self.expression_net(self.encoder(xyz_normalized)))


def sample_points_in_distance_shell(coords: np.ndarray, n_points: int, *,
                                    dist_tol: float = 2.0, seed: int = 0,
                                    max_rounds: int = 100) -> np.ndarray:
    """Sample uniformly in the bbox and retain points near the observed tissue.

    The shell is the same KD-tree distance-field idea used by NTF's
    ``generate_hires_distfield.py``.  It works for non-convex embryos and does
    not require Open3D or a mesh package.
    """
    points = np.asarray(coords, dtype=np.float32)
    n_points = int(n_points)
    if n_points <= 0:
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError("at least four [N,3] coordinates are required")
    if float(dist_tol) <= 0:
        raise ValueError("dist_tol must be positive")
    rng = np.random.default_rng(int(seed))
    tree = cKDTree(points)
    nearest = tree.query(points, k=2, workers=-1)[0][:, 1]
    finite = nearest[np.isfinite(nearest) & (nearest > 0)]
    spacing = float(np.quantile(finite, 0.95)) if len(finite) else 1.0
    radius = max(spacing * float(dist_tol), np.finfo(np.float32).eps)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, np.finfo(np.float32).eps)
    accepted: list[np.ndarray] = []
    total = 0
    for _ in range(int(max_rounds)):
        # A 12x oversampling factor keeps rejection sampling practical even
        # for elongated or hollow embryos.
        candidates = rng.uniform(lo, hi, size=(max(256, n_points * 12), 3))
        distance = tree.query(candidates, workers=-1)[0]
        keep = distance <= radius
        if np.any(keep):
            accepted.append(candidates[keep].astype(np.float32))
            total += int(keep.sum())
        if total >= n_points:
            break
    if not accepted:
        # A very sparse or nearly planar cloud can have a zero-volume bbox.
        jitter = rng.normal(0.0, max(float(np.mean(span)) * 1e-3, 1e-6),
                            size=(n_points, 3))
        return (points[rng.integers(0, len(points), size=n_points)] + jitter).astype(np.float32)
    return np.concatenate(accepted, axis=0)[:n_points].astype(np.float32)


def _predict_field(model: NTFSpatialField, coords: np.ndarray, lo: np.ndarray,
                   hi: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    scale = np.maximum(np.asarray(hi) - np.asarray(lo), np.finfo(np.float32).eps)
    normalized = (np.asarray(coords, dtype=np.float32) - lo) / scale
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(normalized), max(1, int(batch_size))):
            block = torch.as_tensor(normalized[start:start + int(batch_size)],
                                    dtype=torch.float32, device=device)
            output.append(torch.expm1(model(block)).clamp_min(0).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def densify_point_cloud(coords, expression, domains, *, config=None):
    """Fit an NTF-style field and return ``(new_coords, new_expr, new_domains)``.

    The input points are training observations.  Only *new* points are
    returned, allowing callers to append them to an existing AnnData source.
    Domain labels are inherited by nearest-neighbour voting because the NTF
    expression field itself is continuous and has no categorical head.
    """
    cfg = config if isinstance(config, NTFDensifyConfig) else NTFDensifyConfig(**(config or {}))
    if cfg.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if cfg.epochs < 0:
        raise ValueError("epochs must be non-negative")
    if cfg.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    coords = np.asarray(coords, dtype=np.float32)
    if hasattr(expression, "toarray"):
        expression = expression.toarray()
    expression = np.asarray(expression, dtype=np.float32)
    domains = np.asarray(domains)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape [N,3]")
    if expression.ndim != 2 or expression.shape[0] != len(coords):
        raise ValueError("expression must have shape [N,G]")
    if expression.shape[1] < 1:
        raise ValueError("expression must contain at least one gene")
    if len(domains) != len(coords):
        raise ValueError("domains and coords must have the same length")
    if cfg.n_generate > 0:
        n_generate = int(cfg.n_generate)
    else:
        factor = float(cfg.density_factor)
        if factor < 1:
            raise ValueError("density_factor must be >= 1")
        n_generate = int(round(len(coords) * (factor - 1.0)))
    if n_generate <= 0:
        return (np.empty((0, 3), dtype=np.float32),
                np.empty((0, expression.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=domains.dtype))
    if len(coords) < 4:
        raise ValueError("at least four points are required for NTF densification")
    seed = int(cfg.seed)
    torch.manual_seed(seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.maximum(hi - lo, np.finfo(np.float32).eps)
    norm = (coords - lo) / span
    # NTF trains on raw expression; log1p targets preserve the same field
    # semantics while avoiding a few high-count genes dominating the MSE.
    target = np.log1p(np.maximum(expression, 0.0)).astype(np.float32)
    model = NTFSpatialField(expression.shape[1], cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.learning_rate))
    batch_size = max(1, min(int(cfg.batch_size), len(coords)))
    xyz = torch.as_tensor(norm, dtype=torch.float32, device=device)
    values = torch.as_tensor(target, dtype=torch.float32, device=device)
    model.train()
    for _ in range(max(0, int(cfg.epochs))):
        order = torch.randperm(len(coords), device=device)
        for start in range(0, len(coords), batch_size):
            idx = order[start:start + batch_size]
            loss = F.mse_loss(model(xyz[idx]), values[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    new_coords = sample_points_in_distance_shell(
        coords, n_generate, dist_tol=cfg.dist_tol, seed=seed)
    new_expression = _predict_field(model, new_coords, lo, hi, device, batch_size)
    nearest = cKDTree(coords).query(new_coords, k=1, workers=-1)[1]
    new_domains = domains[np.asarray(nearest, dtype=int)]
    return new_coords, new_expression, np.asarray(new_domains)


__all__ = [
    "NTFDensifyConfig", "NTFSpatialField", "densify_point_cloud",
    "sample_points_in_distance_shell",
]
