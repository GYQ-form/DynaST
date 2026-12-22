r"""Domain-specific SPAC-seq spatial CRISPR tumor microenvironment analysis utilities (``dynast.contrib.spac_seq``).

Provides anatomical niche and immune-zone mappings (``N1-N12``), NMF gene-program
projection (``GP1-GP6``), trajectory ``[0, 1]`` amplitude normalization, and
half-amplitude active persistence window (:math:`\text{score} \ge 0.5`) quantification.
"""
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
    """Map a SPAC-seq integer domain index or ``"niche_k"`` code to its anatomical niche label.

    Parameters
    ----------
    domain : int or str
        Zero-based niche index (``0..11``) or string code (e.g., ``"niche_3"``).

    Returns
    -------
    str
        Human-readable niche label (e.g., ``"N4 Parenchyma antigen presentation"``).
    """
    if isinstance(domain, str) and domain.startswith("niche_"):
        domain = int(domain.split("_")[1])
    return NICHE_LABELS.get(int(domain), f"Unmapped niche {domain}")


from .spac_story_timing import threshold_activation_intervals  # noqa: F401


def normalize_01(values: np.ndarray) -> np.ndarray:
    """Min-max scale a 1D trajectory onto ``[0, 1]`` for half-amplitude persistence analysis.

    Parameters
    ----------
    values : numpy.ndarray
        1D numeric array of program scores along developmental days.

    Returns
    -------
    numpy.ndarray
        Min-max normalized array in ``[0, 1]`` (all zeros if ``values`` is constant).
    """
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
    """Compute half-amplitude active persistence durations and peak timestamps across grouped trajectories.

    Parameters
    ----------
    df : pandas.DataFrame
        Tidy trajectory table containing time, score, and grouping columns.
    time_col : str, default="time_day"
        Column holding numeric timestamps (in days).
    score_col : str, default="score"
        Column holding raw or normalized program expression scores.
    group_cols : tuple[str, ...], default=("niche", "program")
        Columns defining individual trajectories (e.g., ``("guide", "niche", "program")``).
    threshold : float, default=0.5
        Normalized amplitude threshold defining active persistence intervals.

    Returns
    -------
    pandas.DataFrame
        Summary table with ``peak_day``, ``active_duration_days``, ``n_windows``,
        and formatted ``intervals`` per group.
    """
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
    r"""Project :math:`\log(1 + \mathrm{CPM})` expression matrices onto non-negative matrix factorization (NMF) program loadings.

    Evaluates :math:`s_{ip} = \sum_g w_{pg} x_{ig} / \sum_g |w_{pg}|` over shared genes.

    Parameters
    ----------
    expr_matrix : numpy.ndarray
        Log-normalized cell/bin-by-gene expression matrix of shape ``(N, G)``.
    genes : list[str]
        Ordered gene symbols corresponding to the ``G`` columns of ``expr_matrix``.
    loadings_df : pandas.DataFrame
        NMF loading matrix indexed by gene (or containing a ``"gene"`` column) with
        ``GP*`` loading columns.

    Returns
    -------
    pandas.DataFrame
        Cell/bin-by-program score table of shape ``(N, n_programs)``.
    """
    if {"component", "gene", "loading"}.issubset(loadings_df.columns) and not any(
        c.startswith("GP") for c in loadings_df.columns
    ):
        tmp = loadings_df.copy()
        tmp["gp"] = tmp["component"].astype(int).map(lambda k: f"GP{k + 1}")
        loadings_df = (
            tmp.pivot_table(index="gene", columns="gp", values="loading", fill_value=0.0)
            .reindex(columns=[f"GP{i}" for i in range(1, int(tmp["component"].max()) + 2)], fill_value=0.0)
            .reset_index()
        )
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
