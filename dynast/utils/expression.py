"""Expression-matrix normalization helpers."""
from __future__ import annotations

import numpy as np


def normalize_log1p(matrix, target_sum: float = 1e4) -> np.ndarray:
    """Cell-wise library-size normalization followed by ``log1p``.

    Sparse inputs are accepted, and the returned matrix is always a dense
    float32 array. Rows with zero total expression remain zero.
    """
    if target_sum <= 0:
        raise ValueError("target_sum must be positive")
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D expression matrix, got {values.shape}")
    totals = values.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0).astype(np.float32)
    normalized = values / totals * np.float32(target_sum)
    return np.log1p(normalized).astype(np.float32)
