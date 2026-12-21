"""SPAC-seq tumor CRISPR-screen analysis helpers for DynaST."""
from __future__ import annotations

import numpy as np
import pandas as pd

NICHE_LABELS = {
    0: "N1 Mesenchymal transition",
    1: "N2 Macrophage interaction",
    2: "N3 Vessel generation",
    3: "N4 Parenchyma antigen presentation",
    4: "N5 Fibrosis in tumor core",
    5: "N6 Myofibril",
    6: "N7 Basement breakdown",
    7: "N8 Hypoxia fibroblasts",
    8: "N9 Hyaluronic acid metabolism",
    9: "N10 Fibroblasts interaction",
    10: "N11 Margin antigen presentation",
    11: "N12 Hypoxia tumor core",
}

IMMUNE_ZONES = {
    "N1": "Immune suppression",
    "N2": "Immune activation",
    "N3": "Fibrosis",
    "N4": "Immune activation",
    "N5": "Fibrosis",
    "N6": "Fibrosis",
    "N7": "Immune suppression",
    "N8": "Immune suppression",
    "N9": "Fibrosis",
    "N10": "Fibrosis",
    "N11": "Immune activation",
    "N12": "Immune suppression",
}

PROGRAM_NAMES = {
    "GP1": "Antigen processing & phagolysosome",
    "GP2": "Contractile / myogenic I",
    "GP3": "Migration & ECM remodeling",
    "GP4": "Contractile / myogenic II",
    "GP5": "Mitochondrial respiration",
    "GP6": "Inflammatory EMT",
}


def niche_label(domain: int | str) -> str:
    """Return the anatomical niche label for a SPAC-seq domain index or code."""
    if isinstance(domain, str) and domain.startswith("niche_"):
        domain = int(domain.split("_")[1])
    return NICHE_LABELS.get(int(domain), f"Unmapped niche {domain}")


from .spac_story_timing import threshold_activation_intervals  # noqa: F401


def normalize_01(values: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D curve onto [0, 1]."""
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if hi - lo <= 1e-12:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def compute_half_amplitude_windows(
    df: pd.DataFrame,
    *,
    time_col: str = "time_day",
    score_col: str = "score",
    group_cols: tuple[str, ...] = ("niche", "program"),
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute half-amplitude active persistence duration and peak day per trajectory."""
    rows = []
    for keys, sub in df.groupby(list(group_cols), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        sub = sub.sort_values(time_col)
        t = sub[time_col].to_numpy(dtype=float)
        y = normalize_01(sub[score_col].to_numpy(dtype=float))
        ivs = threshold_activation_intervals(t, y, threshold=threshold)
        dur = float(sum(end - start for start, end in ivs))
        peak_t = float(t[int(np.argmax(y))]) if len(y) else np.nan
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "peak_day": peak_t,
                "active_duration_days": dur,
                "n_windows": len(ivs),
                "intervals": "; ".join(f"{a:.2f}-{b:.2f}" for a, b in ivs),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def score_programs(
    expr_matrix: np.ndarray,
    genes: list[str],
    loadings_df: pd.DataFrame,
) -> pd.DataFrame:
    """Project log1p(CPM) expression onto NMF gene-program loadings.

    Matches the manuscript definition: ``score_p = sum(w_{pg} * x_g) / sum(|w_{pg}|)``.
    """
    gene_pos = {g: i for i, g in enumerate(genes)}
    gp_cols = [c for c in loadings_df.columns if c.startswith("GP")]
    if "gene" in loadings_df.columns:
        idx_genes = loadings_df["gene"].astype(str).tolist()
    else:
        idx_genes = loadings_df.index.astype(str).tolist()
    shared = [(i, gene_pos[g]) for i, g in enumerate(idx_genes) if g in gene_pos]
    row_i = [a for a, _ in shared]
    col_j = [b for _, b in shared]
    X_sub = np.asarray(expr_matrix, dtype=np.float32)[:, col_j]
    W = loadings_df.iloc[row_i][gp_cols].to_numpy(dtype=np.float32)
    denom = np.maximum(np.abs(W).sum(axis=0), 1e-12)
    scores = (X_sub @ W) / denom[None, :]
    return pd.DataFrame(scores, columns=gp_cols)



from .spac_programs import PAPER_LABEL_MARKERS, align_components  # noqa: E402,F401
from .spac_story_timing import earliest_global_max, threshold_activation_summary  # noqa: E402,F401

__all__ = [
    "NICHE_LABELS",
    "IMMUNE_ZONES",
    "PROGRAM_NAMES",
    "niche_label",
    "threshold_activation_intervals",
    "normalize_01",
    "compute_half_amplitude_windows",
    "score_programs",
    "PAPER_LABEL_MARKERS",
    "align_components",
    "earliest_global_max",
    "threshold_activation_summary",
]
