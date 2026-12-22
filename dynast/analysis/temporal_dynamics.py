"""Continuous temporal trajectory extraction, baseline interpolation, and derivative utilities."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from dynast.data.h5ad_io import SOURCE_OBS_KEY

OBS_HOURS = (15.0, 17.0, 36.0, 60.0, 96.0)


def normalize_log_matrix(X, target_sum=1e4):
    r"""Library-size normalize count matrix to ``target_sum`` and apply :math:`\log(1 + x)`.

    Parameters
    ----------
    X : numpy.ndarray or scipy.sparse.spmatrix
        Cell-by-gene expression or count matrix of shape ``(N, G)``.
    target_sum : float, default=10000.0
        Target total count per cell prior to :math:`\log(1 + x)` transformation.

    Returns
    -------
    numpy.ndarray
        Dense ``float32`` log-normalized expression matrix of shape ``(N, G)``.
    """
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    totals = X.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0).astype(np.float32)
    out = X / totals * np.float32(target_sum)
    return np.log1p(out).astype(np.float32)


def dense_time_value(row):
    """Extract numeric developmental time from a dense-inference manifest record.

    Parameters
    ----------
    row : Mapping[str, Any] or pandas.Series
        Manifest row containing ``"time_value"`` or ``"hour"``.

    Returns
    -------
    float
        Numeric timestamp for the frame.
    """
    for key in ("time_raw", "age", "hour"):
        if key in row:
            return float(row[key])
    raise KeyError("dense manifest row lacks time_raw, age, and hour")


def dense_time_label(value, time_unit="hour"):
    """Format a numeric developmental timestamp with a human-readable unit suffix.

    Parameters
    ----------
    value : float
        Numeric developmental time value.
    time_unit : str, default="hour"
        Unit name (e.g., ``"hour"``, ``"day"``, ``"pt"``).

    Returns
    -------
    str
        Formatted timestamp label (such as ``"45.0h"`` or ``"7.0d"``).
    """
    value = float(value)
    unit = str(time_unit or "hour")
    if unit == "embryonic_day":
        return f"E{value:g}"
    if "hour" in unit:
        return f"{value:g}h"
    return f"{value:g} {unit}"


def dense_manifest(out_dir):
    """Load and sort the dense-inference trajectory manifest table from ``out_dir``.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Dense-inference output directory containing ``dense_manifest.csv`` (or ``dense/dense_manifest.csv``).

    Returns
    -------
    pandas.DataFrame
        Time-sorted manifest table with resolved ``.h5ad`` frame paths.
    """
    import json

    out_dir = Path(out_dir)
    data = json.load(open(out_dir / "manifest.json"))
    time_unit = data.get("time_unit", "hour")
    rows = []
    for raw_row in data["times"]:
        row = dict(raw_row)
        value = dense_time_value(row)
        row.setdefault("time_raw", value)
        row.setdefault("hour", value)
        row["time_label"] = dense_time_label(value, time_unit)
        rows.append(row)
    rows.sort(key=lambda row: row["time_raw"])
    return data, rows


def _resolve_dense_path(path, dense_dir):
    p = Path(path)
    if p.exists():
        return p
    q = Path(dense_dir) / p.name
    if q.exists():
        return q
    return Path(dense_dir) / p


def _dense_col(X, idx):
    col = X[:, idx]
    if hasattr(col, "toarray"):
        col = col.toarray()
    return np.asarray(col, dtype=np.float32).reshape(-1)


def _matrix_for_normalize(X, normalize):
    if normalize == "raw":
        if hasattr(X, "toarray"):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)
    if normalize == "lognorm":
        return normalize_log_matrix(X)
    raise ValueError(f"unknown normalize={normalize!r}; use 'lognorm' or 'raw'")


def _mean_gene_value(adata, gene_idx, *, source, domain=None, target_sum=1e4):
    src = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
    keep = src == source
    if domain is not None:
        keep &= (adata.obs["domain"].astype(str).to_numpy() == str(domain))
    if not np.any(keep):
        return np.nan
    X_log = normalize_log_matrix(adata.X[keep], target_sum=target_sum)
    return float(np.nanmean(X_log[:, gene_idx]))


def baseline_lognorm_curve(out_dir, gene, *, domain=None, target_sum=1e4,
                           obs_hours=OBS_HOURS):
    """Compute piecewise-linear baseline trajectory in log-normalized expression space across observed anchor times.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Dense-inference output directory containing observed and interpolated frames.
    gene : str
        Gene symbol to query.
    domain : str, optional
        Optional anatomical domain filter; ``None`` averages across all cells.
    target_sum : float, default=10000.0
        Library-size normalization target sum.
    obs_hours : Sequence[float], default=(15.0, 17.0, 36.0, 60.0, 96.0)
        Observed anchor timestamps defining piecewise-linear knots.

    Returns
    -------
    pandas.DataFrame
        Table with columns ``"hour"`` and ``"value"`` evaluated across the dense time grid.
    """
    manifest, rows = dense_manifest(out_dir)
    genes = list(map(str, manifest.get("genes", [])))
    if gene not in genes:
        return pd.DataFrame([
            {"hour": float(r["hour"]), "value": np.nan} for r in rows
        ])
    gene_idx = genes.index(gene)
    dense_dir = Path(out_dir)
    hours = np.asarray([float(r["hour"]) for r in rows], dtype=float)
    obs_hours = np.asarray(obs_hours, dtype=float)
    knot_h, knot_v = [], []
    for row in rows:
        hour = float(row["hour"])
        if not np.any(np.isclose(hour, obs_hours)):
            continue
        a = ad.read_h5ad(_resolve_dense_path(row["path"], dense_dir))
        val = _mean_gene_value(
            a, gene_idx, source="baseline", domain=domain,
            target_sum=target_sum)
        if np.isfinite(val):
            knot_h.append(hour)
            knot_v.append(val)
    if len(knot_h) < 2:
        values = np.full_like(hours, np.nan, dtype=float)
    else:
        order = np.argsort(knot_h)
        values = np.interp(hours, np.asarray(knot_h)[order],
                           np.asarray(knot_v)[order])
    return pd.DataFrame({"hour": hours, "value": values})


def expression_curve(out_dir, gene, *, domain=None, source="model",
                     normalize="lognorm"):
    """Extract continuous mean expression trajectory across dense ``.h5ad`` frames.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Directory containing dense ``.h5ad`` trajectory frames and manifest.
    gene : str
        Target gene symbol.
    domain : str, optional
        Optional anatomical compartment name; ``None`` averages over the whole tissue.
    source : {"model", "baseline"}, default="model"
        Trajectory source layer or subset to query.
    normalize : {"lognorm", "raw"}, default="lognorm"
        Expression scale (``"lognorm"`` applies :func:`normalize_log_matrix`; ``"raw"`` uses decoded counts/rates).

    Returns
    -------
    pandas.DataFrame
        Time-ordered trajectory DataFrame with columns ``"hour"`` and ``"value"``.
    """
    _manifest, rows = dense_manifest(out_dir)
    out = []
    for row in rows:
        a = ad.read_h5ad(row["path"])
        if gene not in a.var_names:
            out.append({"hour": row["hour"], "value": np.nan})
            continue
        src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        keep = src == source
        if domain is not None:
            keep &= (a.obs["domain"].astype(str).to_numpy() == str(domain))
        j = list(a.var_names).index(gene)
        if normalize == "raw":
            vals = _dense_col(a.X, j)[keep]
        else:
            vals = _matrix_for_normalize(a.X[keep], normalize)[:, j]
        out.append({
            "hour": row["hour"],
            "value": float(np.mean(vals)) if vals.size else np.nan,
        })
    return pd.DataFrame(out)


def multi_curve_table(out_dir, genes, *, domains=(None,),
                      sources=("model", "baseline"), normalize="lognorm"):
    """Extract a tidy table of continuous trajectories and time derivatives across multiple genes, domains, and sources.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Directory containing dense ``.h5ad`` trajectory frames and manifest.
    genes : Sequence[str]
        Collection of gene symbols to extract.
    domains : Sequence[str or None], default=(None,)
        Anatomical domains to evaluate (``None`` denotes whole-organism mean).
    sources : Sequence[str], default=("model", "baseline")
        Trajectory sources to compare.
    normalize : {"lognorm", "raw"}, default="lognorm"
        Expression normalization mode passed to :func:`expression_curve`.

    Returns
    -------
    pandas.DataFrame
        Tidy DataFrame containing ``gene``, ``domain``, ``source``, ``hour``,
        ``value``, and numerical ``derivative``.
    """
    rows = []
    for gene in genes:
        for domain in domains:
            for source in sources:
                df = expression_curve(
                    out_dir, gene, domain=domain, source=source,
                    normalize=normalize)
                for rec in df.to_dict("records"):
                    rows.append({
                        "gene": gene,
                        "domain": "all" if domain is None else str(domain),
                        "source": source,
                        **rec,
                    })
    return pd.DataFrame(rows)


def finite_difference(hours, values):
    """Compute numerical time derivative :math:`dy/dt` along potentially non-uniform timestamps.

    Parameters
    ----------
    hours : Sequence[float] or numpy.ndarray
        Strictly increasing 1D array of evaluation times of shape ``(T,)``.
    values : Sequence[float] or numpy.ndarray
        Trajectory values evaluated at ``hours`` of shape ``(T,)``.

    Returns
    -------
    numpy.ndarray
        Second-order central finite-difference derivative array of shape ``(T,)``.
    """
    hours = np.asarray(hours, dtype=float)
    values = np.asarray(values, dtype=float)
    if hours.size < 2:
        return np.full_like(values, np.nan, dtype=float)
    return np.gradient(values, hours)


def nonlinear_index(model_values, baseline_values):
    """Quantify trajectory non-linearity as the root-mean-square deviation from piecewise-linear interpolation.

    Parameters
    ----------
    model_values : Sequence[float] or numpy.ndarray
        Continuous DynaST trajectory values of shape ``(T,)``.
    baseline_values : Sequence[float] or numpy.ndarray
        Time-aligned piecewise-linear baseline values of shape ``(T,)``.

    Returns
    -------
    float
        Non-linearity index (RMS deviation between continuous and linear trajectories).
    """
    model_values = np.asarray(model_values, dtype=float)
    baseline_values = np.asarray(baseline_values, dtype=float)
    mask = np.isfinite(model_values) & np.isfinite(baseline_values)
    if mask.sum() == 0:
        return np.nan
    denom = np.linalg.norm(baseline_values[mask])
    if denom <= 1e-8:
        denom = np.sqrt(mask.sum())
    return float(np.linalg.norm(model_values[mask] - baseline_values[mask]) / denom)


def nonlinear_index_per_gene(out_dir, *, segments, normalize="lognorm",
                             baseline_mode="source",
                             obs_hours=OBS_HOURS):
    """Rank all genes by trajectory non-linearity index across developmental intervals.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Directory containing dense ``.h5ad`` trajectory frames and manifest.
    segments : Mapping[str, tuple[float, float]]
        Mapping from interval name to ``(t_start, t_end)`` bounds.
    normalize : {"lognorm", "raw"}, default="lognorm"
        Expression normalization mode.
    baseline_mode : {"source", "lognorm_obs"}, default="source"
        Method used to construct the piecewise-linear reference trajectory.
    obs_hours : Sequence[float], default=(15.0, 17.0, 36.0, 60.0, 96.0)
        Observed anchor timestamps used when ``baseline_mode="lognorm_obs"``.

    Returns
    -------
    pandas.DataFrame
        Per-gene non-linearity scores and peak deviation timestamps per interval.
    """
    manifest, rows = dense_manifest(out_dir)
    genes = manifest["genes"]
    hours = np.asarray([r["hour"] for r in rows], dtype=float)
    values = {"model": [], "baseline": []}
    baseline_knots = []
    obs_hours = np.asarray(obs_hours, dtype=float)
    for row in rows:
        a = ad.read_h5ad(row["path"])
        src = a.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        for source in values:
            keep = src == source
            X = _matrix_for_normalize(a.X[keep], normalize)
            values[source].append(X.mean(axis=0))
        if baseline_mode == "lognorm_linear" and np.any(
                np.isclose(float(row["hour"]), obs_hours)):
            baseline_knots.append((float(row["hour"]), values["baseline"][-1]))
    model = np.stack(values["model"])
    if baseline_mode == "source":
        baseline = np.stack(values["baseline"])
    elif baseline_mode == "lognorm_linear":
        baseline = np.full_like(model, np.nan, dtype=np.float32)
        if len(baseline_knots) >= 2:
            knot_hours = np.asarray([x[0] for x in baseline_knots], dtype=float)
            knot_values = np.stack([x[1] for x in baseline_knots])
            order = np.argsort(knot_hours)
            knot_hours = knot_hours[order]
            knot_values = knot_values[order]
            for j in range(knot_values.shape[1]):
                ok = np.isfinite(knot_values[:, j])
                if ok.sum() >= 2:
                    baseline[:, j] = np.interp(
                        hours, knot_hours[ok], knot_values[ok, j])
    else:
        raise ValueError("baseline_mode must be 'source' or 'lognorm_linear'")
    out = []
    for j, gene in enumerate(genes):
        rec = {"gene": gene}
        for name, (lo, hi) in segments.items():
            mask = (hours >= float(lo)) & (hours <= float(hi))
            rec[f"NLI_{name}"] = nonlinear_index(model[mask, j], baseline[mask, j])
        out.append(rec)
    return pd.DataFrame(out)
