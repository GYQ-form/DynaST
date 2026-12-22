"""Continuous-time biological summaries for backward MOSTA inference."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse as sp

from dynast.data.h5ad_io import SOURCE_OBS_KEY
from reproducibility.fig4_mouse_embryo.build_mouse_priors import FORCED_GENES


ORGAN_CASE_GENES = {
    "Liver": ["Afp", "Alb", "Hba-x", "Hbb-bh1"],
    "Brain": ["Sox2", "Pax6", "Neurod1", "Foxg1"],
    "Heart": ["Nppa", "Myh6", "Tnnt2", "Nkx2-5"],
    "Cartilage": ["Sox9", "Col2a1", "Runx2", "Sp7"],
    "Epidermis": ["Krt5", "Krt14", "Krt15"],
}
CASE_GENES = ORGAN_CASE_GENES["Liver"]
DOMAIN_WAVE_PAIRS = [
    ("neural_ap", "Brain", "Spinal cord",
     ["Mapt", "Snhg11", "Tubb2a", "Sox2", "Pax6", "Neurod1", "Foxg1"]),
    ("cardiac_muscle", "Heart", "Muscle",
     ["Nppa", "Myh6", "Tnnt2", "Nkx2-5"]),
    ("endochondral", "Cartilage", "Bone",
     ["Sox9", "Col2a1", "Runx2", "Sp7"]),
    ("epithelial", "Epidermis", "Mucosal epithelium",
     ["Krt5", "Krt14", "Krt15"]),
]


def _resolve_path(manifest_path, value):
    path = Path(value)
    if path.exists():
        return path
    candidate = manifest_path.parent / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(value)


def _lognorm(matrix, target_sum=1e4):
    matrix = sp.csr_matrix(matrix, dtype=np.float32)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(float(target_sum), totals, out=np.zeros_like(totals),
                      where=totals > 0)
    output = sp.diags(scale) @ matrix
    output.data = np.log1p(output.data)
    return output.tocsr()


def _domain_means(matrix, domain_codes, n_domains):
    output = np.full((n_domains, matrix.shape[1]), np.nan, dtype=np.float32)
    for domain in range(n_domains):
        mask = domain_codes == domain
        if mask.any():
            output[domain] = np.asarray(matrix[mask].mean(axis=0)).ravel()
    return output


def _domain_centroids(coords, domain_codes, n_domains):
    output = np.full((n_domains, 3), np.nan, dtype=np.float32)
    for domain in range(n_domains):
        mask = domain_codes == domain
        if mask.any():
            output[domain] = coords[mask].mean(axis=0)
    return output


def _expression_centroids(matrix, coords, domain_codes, n_domains):
    output = np.full(
        (n_domains, matrix.shape[1], 3), np.nan, dtype=np.float32)
    for domain in range(n_domains):
        mask = domain_codes == domain
        if not mask.any():
            continue
        values = matrix[mask]
        weights = np.asarray(values.sum(axis=0)).ravel()
        numerator = np.asarray(values.T @ coords[mask])
        valid = weights > 0
        output[domain, valid] = numerator[valid] / weights[valid, None]
    return output


def _finite_difference(ages, values):
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    result = np.full_like(values, np.nan, dtype=float)
    valid = np.isfinite(values)
    if valid.sum() >= 2:
        result[valid] = np.gradient(values[valid], ages[valid])
    return result


def _correlation(left, right, *, min_pairs=4):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    if (valid.sum() < int(min_pairs)
            or np.std(left[valid]) <= 0
            or np.std(right[valid]) <= 0):
        return np.nan, int(valid.sum())
    return float(np.corrcoef(left[valid], right[valid])[0, 1]), int(valid.sum())


def _best_lag_correlation(geometry_ages, geometry_values,
                          expression_ages, expression_values, *,
                          lag_steps=(-2, -1, 0, 1, 2), step_days=0.25,
                          min_pairs=4):
    """Scan lags where positive values mean expression leads geometry."""
    geometry_ages = np.asarray(geometry_ages, dtype=float)
    geometry_values = np.asarray(geometry_values, dtype=float)
    expression_ages = np.asarray(expression_ages, dtype=float)
    expression_values = np.asarray(expression_values, dtype=float)
    rows = []
    for lag_step in lag_steps:
        lag_days = float(lag_step) * float(step_days)
        paired_geometry = []
        paired_expression = []
        for age, value in zip(geometry_ages, geometry_values):
            matches = np.flatnonzero(np.isclose(
                expression_ages, age - lag_days, atol=1e-7))
            if len(matches):
                paired_geometry.append(value)
                paired_expression.append(expression_values[int(matches[0])])
        correlation, n_pairs = _correlation(
            paired_geometry, paired_expression, min_pairs=min_pairs)
        rows.append({
            "lag_steps": int(lag_step),
            "lag_days": lag_days,
            "correlation": correlation,
            "abs_correlation": abs(correlation) if np.isfinite(correlation) else np.nan,
            "n_pairs": n_pairs,
        })
    valid_rows = [row for row in rows if np.isfinite(row["correlation"])]
    if not valid_rows:
        return {
            "best_lag_steps": np.nan,
            "best_lag_days": np.nan,
            "best_lag_corr": np.nan,
            "best_lag_abs_corr": np.nan,
            "n_lag_timepoints": 0,
            "lag_interpretation": "insufficient matched intervals",
            "lag_scan": rows,
        }
    best = sorted(
        valid_rows,
        key=lambda row: (-row["abs_correlation"], abs(row["lag_steps"])),
    )[0]
    if best["lag_steps"] > 0:
        interpretation = "expression change leads geometry"
    elif best["lag_steps"] < 0:
        interpretation = "geometry leads expression change"
    else:
        interpretation = "synchronous at sampled resolution"
    return {
        "best_lag_steps": best["lag_steps"],
        "best_lag_days": best["lag_days"],
        "best_lag_corr": best["correlation"],
        "best_lag_abs_corr": best["abs_correlation"],
        "n_lag_timepoints": best["n_pairs"],
        "lag_interpretation": interpretation,
        "lag_scan": rows,
    }


def _curve_score(ages, model, baseline, observed_ages, truth):
    valid = np.isfinite(model) & np.isfinite(baseline)
    if valid.sum() < 3:
        return None
    scale = np.nanmax(model[valid]) - np.nanmin(model[valid])
    scale = max(float(scale), 1e-6)
    residual = np.abs(model[valid] - baseline[valid])
    observed_model = []
    observed_truth = []
    for age, truth_value in zip(observed_ages, truth):
        if not np.isfinite(truth_value):
            continue
        nearest = int(np.argmin(np.abs(ages - age)))
        if np.isfinite(model[nearest]):
            observed_model.append(model[nearest])
            observed_truth.append(truth_value)
    anchor_rmse = (
        float(np.sqrt(np.mean((np.asarray(observed_model)
                               - np.asarray(observed_truth)) ** 2)))
        if observed_model else np.nan
    )
    anchor_nrmse = anchor_rmse / scale if np.isfinite(anchor_rmse) else np.nan
    derivative = _finite_difference(ages, model)
    baseline_derivative = _finite_difference(ages, baseline)
    derivative_valid = np.isfinite(derivative)
    sign_changes = 0
    if derivative_valid.sum() >= 3:
        signs = np.sign(derivative[derivative_valid])
        signs = signs[signs != 0]
        sign_changes = int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0
    peak_rate_index = int(np.nanargmax(np.abs(derivative)))
    return {
        "nonlinear_index": float(np.mean(residual) / scale),
        "max_baseline_deviation": float(np.max(residual)),
        "peak_age": float(ages[np.nanargmax(model)]),
        "trough_age": float(ages[np.nanargmin(model)]),
        "derivative_sign_changes": sign_changes,
        "peak_rate_age": float(ages[peak_rate_index]),
        "peak_abs_rate": float(np.nanmax(np.abs(derivative))),
        "peak_rate": float(derivative[peak_rate_index]),
        "peak_rate_at_boundary": bool(
            peak_rate_index in {0, len(ages) - 1}),
        "baseline_peak_abs_rate": float(np.nanmax(np.abs(baseline_derivative))),
        "anchor_rmse": anchor_rmse,
        "anchor_nrmse": anchor_nrmse,
        "n_truth_anchors": int(len(observed_model)),
        "anchor_pass": bool(np.isfinite(anchor_nrmse) and anchor_nrmse <= 0.25),
    }


def _lognorm_linear_baseline(ages, truth):
    ages = np.asarray(ages, dtype=float)
    truth = np.asarray(truth, dtype=np.float32)
    baseline = np.full_like(truth, np.nan, dtype=np.float32)
    for domain_index in range(truth.shape[1]):
        for gene_index in range(truth.shape[2]):
            values = truth[:, domain_index, gene_index]
            valid = np.isfinite(values)
            if valid.sum() == 1:
                baseline[:, domain_index, gene_index] = values[valid][0]
            elif valid.sum() >= 2:
                baseline[:, domain_index, gene_index] = np.interp(
                    ages, ages[valid], values[valid])
    return baseline


def _domain_shell_fractions(row):
    fractions = {}
    for item in (row.get("shell_clip") or {}).get("domains", []):
        fractions[str(item["domain_name"])] = float(item["removed_fraction"])
    return fractions


def _matched_domain_motion(ages, domains, model_frames, manifest_rows):
    rows = []
    shell_fractions = [_domain_shell_fractions(row) for row in manifest_rows]
    for time_index in range(len(ages) - 1):
        age_start = float(ages[time_index])
        age_end = float(ages[time_index + 1])
        delta_age = age_end - age_start
        if delta_age <= 0:
            continue
        for domain in domains:
            start = model_frames[time_index].get(str(domain))
            end = model_frames[time_index + 1].get(str(domain))
            if start is None or end is None:
                continue
            start_ids, start_coords = start
            end_ids, end_coords = end
            common, start_index, end_index = np.intersect1d(
                start_ids, end_ids, assume_unique=False, return_indices=True)
            if not len(common):
                continue
            mean_displacement = np.mean(
                end_coords[end_index] - start_coords[start_index], axis=0)
            matched_fraction = len(common) / max(
                min(len(start_ids), len(end_ids)), 1)
            endpoint_shell = [
                shell_fractions[time_index].get(str(domain), np.nan),
                shell_fractions[time_index + 1].get(str(domain), np.nan),
            ]
            finite_shell = [value for value in endpoint_shell if np.isfinite(value)]
            max_shell = max(finite_shell) if finite_shell else np.nan
            rows.append({
                "domain": str(domain),
                "age_start": age_start,
                "age_end": age_end,
                "midpoint_age": (age_start + age_end) / 2.0,
                "centroid_speed": float(
                    np.linalg.norm(mean_displacement) / delta_age),
                "centroid_velocity_x": float(mean_displacement[0] / delta_age),
                "centroid_velocity_y": float(mean_displacement[1] / delta_age),
                "centroid_velocity_z": float(mean_displacement[2] / delta_age),
                "n_matched_trajectories": int(len(common)),
                "matched_fraction": float(matched_fraction),
                "max_endpoint_shell_removed_fraction": max_shell,
                "geometry_interval_qc_pass": bool(
                    len(common) >= 20
                    and matched_fraction >= 0.5
                    and np.isfinite(max_shell)
                    and max_shell <= 0.30),
            })
    return pd.DataFrame(rows)


def _load_dense(dense_dir, target_sum=1e4):
    dense_dir = Path(dense_dir)
    manifest_path = dense_dir / "manifest.json"
    manifest = json.load(manifest_path.open())
    genes = np.asarray(manifest["genes"], dtype=object).astype(str)
    domains = np.asarray(manifest["domain_names"], dtype=object).astype(str)
    rows = sorted(
        manifest["times"],
        key=lambda row: float(row.get("time_raw", row.get("age", row.get("hour")))),
    )
    ages = np.asarray([
        float(row.get("time_raw", row.get("age", row.get("hour"))))
        for row in rows
    ])
    sources = ["model", "baseline", "truth"]
    means = {
        source: np.full((len(rows), len(domains), len(genes)), np.nan,
                        dtype=np.float32)
        for source in sources
    }
    centroids = np.full((len(rows), len(domains), 3), np.nan, dtype=np.float32)
    truth_centroids = np.full_like(centroids, np.nan)
    expression_centroids = np.full(
        (len(rows), len(domains), len(genes), 3), np.nan, dtype=np.float32)
    truth_bounds = np.asarray([
        [np.inf, np.inf, np.inf], [-np.inf, -np.inf, -np.inf]
    ], dtype=float)
    model_frames = []
    domain_index = {name: index for index, name in enumerate(domains)}
    for time_index, row in enumerate(rows):
        frame = ad.read_h5ad(_resolve_path(manifest_path, row["path"]))
        frame_domains = frame.obs["domain"].astype(str).to_numpy()
        domain_codes = np.asarray([domain_index[name] for name in frame_domains])
        frame_sources = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
        frame_model = {}
        for source in sources:
            mask = frame_sources == source
            if not mask.any():
                continue
            normalized = _lognorm(frame.X[mask], target_sum=target_sum)
            source_domains = domain_codes[mask]
            means[source][time_index] = _domain_means(
                normalized, source_domains, len(domains))
            if source == "model":
                coords = np.asarray(frame.obsm["spatial"])[mask]
                centroids[time_index] = _domain_centroids(
                    coords, source_domains, len(domains))
                expression_centroids[time_index] = _expression_centroids(
                    normalized, coords, source_domains, len(domains))
                trajectory_ids = frame.obs.loc[
                    mask, "trajectory_id"].astype(str).to_numpy()
                for domain_name, index in domain_index.items():
                    domain_mask = source_domains == index
                    if domain_mask.any():
                        frame_model[domain_name] = (
                            trajectory_ids[domain_mask], coords[domain_mask])
            elif source == "truth":
                coords = np.asarray(frame.obsm["spatial"])[mask]
                truth_centroids[time_index] = _domain_centroids(
                    coords, source_domains, len(domains))
                truth_bounds[0] = np.minimum(truth_bounds[0], coords.min(axis=0))
                truth_bounds[1] = np.maximum(truth_bounds[1], coords.max(axis=0))
        model_frames.append(frame_model)
    means["baseline"] = _lognorm_linear_baseline(ages, means["truth"])
    motion_table = _matched_domain_motion(ages, domains, model_frames, rows)
    return (manifest, ages, genes, domains, means, centroids,
            expression_centroids, motion_table, truth_centroids, truth_bounds)


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(value)).strip("_").lower()


def _case_axes(n_panels):
    ncols = 2
    nrows = int(np.ceil(max(n_panels, 1) / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(12, 3.8 * nrows), sharex=True,
        squeeze=False)
    return figure, axes


def _save_case_figures(output_dir, ages, genes, domains, means, case_table):
    gene_index = {gene: index for index, gene in enumerate(genes)}
    paths = []
    status = {
        (str(row.domain), str(row.gene)): bool(row.anchor_pass)
        for row in case_table.itertuples()
    }
    for domain_name, case_genes in ORGAN_CASE_GENES.items():
        if domain_name not in domains:
            continue
        domain_index = int(np.where(domains == domain_name)[0][0])
        selected = [gene for gene in case_genes if gene in gene_index]
        if not selected:
            continue
        slug = _safe_name(domain_name)

        figure, axes = _case_axes(len(selected))
        for axis, gene in zip(axes.ravel(), selected):
            index = gene_index[gene]
            for source, style in [("model", "-"), ("baseline", "--")]:
                axis.plot(ages, means[source][:, domain_index, index], style,
                          marker="o", ms=3, label=source)
            truth = means["truth"][:, domain_index, index]
            mask = np.isfinite(truth)
            axis.scatter(ages[mask], truth[mask], marker="x", s=48,
                         label="truth", color="black")
            passed = status.get((domain_name, gene), False)
            axis.set_title(
                f"{domain_name} · {gene} · anchor {'pass' if passed else 'FAIL'}",
                color="#1b7837" if passed else "#b2182b")
            axis.set_ylabel("mean lognorm expression")
            axis.set_xlabel("embryonic age (day)")
            axis.grid(alpha=0.2)
        for axis in axes.ravel()[len(selected):]:
            axis.set_axis_off()
        axes.ravel()[0].legend(frameon=False)
        figure.tight_layout()
        for suffix in ["png", "svg"]:
            path = output_dir / "figures" / f"A1_{slug}_timing.{suffix}"
            figure.savefig(path, dpi=220 if suffix == "png" else None)
            paths.append(str(path))
        plt.close(figure)

        figure, axes = _case_axes(len(selected))
        for axis, gene in zip(axes.ravel(), selected):
            index = gene_index[gene]
            model = means["model"][:, domain_index, index]
            baseline = means["baseline"][:, domain_index, index]
            axis.plot(ages, _finite_difference(ages, model), marker="o", ms=3,
                      label="model dE/dage")
            axis.plot(ages, _finite_difference(ages, baseline), "--",
                      label="baseline dE/dage")
            axis.axhline(0, color="black", lw=0.6)
            passed = status.get((domain_name, gene), False)
            axis.set_title(
                f"{domain_name} · {gene} · anchor {'pass' if passed else 'FAIL'}",
                color="#1b7837" if passed else "#b2182b")
            axis.set_ylabel("expression rate")
            axis.set_xlabel("embryonic age (day)")
            axis.grid(alpha=0.2)
        for axis in axes.ravel()[len(selected):]:
            axis.set_axis_off()
        axes.ravel()[0].legend(frameon=False)
        figure.tight_layout()
        for suffix in ["png", "svg"]:
            path = output_dir / "figures" / f"B1_{slug}_rates.{suffix}"
            figure.savefig(path, dpi=220 if suffix == "png" else None)
            paths.append(str(path))
        plt.close(figure)
    return paths


def _expression_interval_rates(ages, values):
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    rows = []
    for index in range(len(ages) - 1):
        delta_age = ages[index + 1] - ages[index]
        if (delta_age <= 0
                or not np.isfinite(values[index:index + 2]).all()):
            continue
        rows.append({
            "midpoint_age": float((ages[index] + ages[index + 1]) / 2.0),
            "expression_rate": float(
                (values[index + 1] - values[index]) / delta_age),
        })
    return pd.DataFrame(rows)


def _build_coupling_table(ages, genes, domains, means, motion_table,
                          candidate_table, *, step_days=0.25):
    rows = []
    traces = {}
    candidate_lookup = {
        (str(row.domain), str(row.gene)): row
        for row in candidate_table.itertuples()
    }
    for domain_index, domain in enumerate(domains):
        domain_motion = motion_table[motion_table["domain"] == domain].copy()
        qc_motion = domain_motion[domain_motion["geometry_interval_qc_pass"]]
        motion_summary = {
            "n_geometry_intervals": int(len(domain_motion)),
            "n_qc_geometry_intervals": int(len(qc_motion)),
            "mean_n_matched_trajectories": float(
                domain_motion["n_matched_trajectories"].mean())
                if len(domain_motion) else np.nan,
            "min_n_matched_trajectories": int(
                domain_motion["n_matched_trajectories"].min())
                if len(domain_motion) else 0,
            "mean_matched_fraction": float(
                domain_motion["matched_fraction"].mean())
                if len(domain_motion) else np.nan,
            "max_domain_shell_removed_fraction": float(
                domain_motion["max_endpoint_shell_removed_fraction"].max())
                if len(domain_motion) else np.nan,
        }
        for gene_index, gene in enumerate(genes):
            expression = _expression_interval_rates(
                ages, means["model"][:, domain_index, gene_index])
            lag = _best_lag_correlation(
                qc_motion["midpoint_age"], qc_motion["centroid_speed"],
                expression.get("midpoint_age", pd.Series(dtype=float)),
                expression.get("expression_rate", pd.Series(dtype=float)),
                step_days=step_days)
            zero_lag = next(
                row for row in lag["lag_scan"] if row["lag_steps"] == 0)
            candidate = candidate_lookup.get((str(domain), str(gene)))
            anchor_pass = bool(candidate.anchor_pass) if candidate else False
            anchor_nrmse = float(candidate.anchor_nrmse) if candidate else np.nan
            row = {
                "domain": str(domain),
                "gene": str(gene),
                "centroid_speed_expression_rate_corr": zero_lag["correlation"],
                "n_timepoints": zero_lag["n_pairs"],
                **{key: lag[key] for key in [
                    "best_lag_steps", "best_lag_days", "best_lag_corr",
                    "best_lag_abs_corr", "n_lag_timepoints",
                    "lag_interpretation"]},
                "expression_lead_days": lag["best_lag_days"],
                "lag_at_scan_boundary": bool(
                    np.isfinite(lag["best_lag_steps"])
                    and abs(lag["best_lag_steps"]) == 2),
                "anchor_pass": anchor_pass,
                "anchor_nrmse": anchor_nrmse,
                "geometry_qc_pass": bool(
                    motion_summary["n_qc_geometry_intervals"] >= 8),
                **motion_summary,
                "interpretation_scope": (
                    "domain-level matched-trajectory coupling; exploratory because "
                    "global geometry validation failed"),
            }
            rows.append(row)
            if not expression.empty and not qc_motion.empty:
                trace = qc_motion.merge(expression, on="midpoint_age", how="outer")
                trace["domain"] = str(domain)
                trace["gene"] = str(gene)
                traces[(str(domain), str(gene))] = trace
    table = pd.DataFrame(rows)
    if not table.empty:
        table["abs_corr"] = table["best_lag_abs_corr"]
        table = table.sort_values("best_lag_abs_corr", ascending=False)
    return table, traces


def _select_coupling_cases(coupling_table, *, n_cases=3):
    if coupling_table.empty:
        return coupling_table
    selected = coupling_table[
        coupling_table["anchor_pass"]
        & coupling_table["geometry_qc_pass"]
        & ~coupling_table["lag_at_scan_boundary"]
        & (coupling_table["n_lag_timepoints"] >= 8)
    ].copy()
    selected["case_selection_status"] = "qualified"
    if selected.empty:
        selected = coupling_table[
            coupling_table["anchor_pass"]
            & coupling_table["geometry_qc_pass"]
            & (coupling_table["n_lag_timepoints"] >= 8)
        ].copy()
        selected["case_selection_status"] = "lag-boundary fallback"
    keep = []
    used_domains = set()
    for index, row in selected.sort_values(
            "best_lag_abs_corr", ascending=False).iterrows():
        if row["domain"] in used_domains:
            continue
        keep.append(index)
        used_domains.add(row["domain"])
        if len(keep) >= int(n_cases):
            break
    return selected.loc[keep].copy()


def _save_coupling_case_figures(output_dir, coupling_cases, traces):
    paths = []
    trace_rows = []
    for case in coupling_cases.itertuples():
        trace = traces.get((str(case.domain), str(case.gene)))
        if trace is None or trace.empty:
            continue
        lag_days = float(case.best_lag_days)
        figure, axis = plt.subplots(figsize=(9, 4.8))
        geometry = trace.dropna(subset=["centroid_speed"])
        expression = trace.dropna(subset=["expression_rate"])
        axis.plot(
            geometry["midpoint_age"], geometry["centroid_speed"],
            "o-", color="#2166ac", label="matched-trajectory centroid speed")
        axis.set_xlabel("embryonic age (day)")
        axis.set_ylabel("domain centroid speed", color="#2166ac")
        axis.tick_params(axis="y", labelcolor="#2166ac")
        other = axis.twinx()
        other.plot(
            expression["midpoint_age"] + lag_days,
            expression["expression_rate"], "s--", color="#b2182b",
            label=f"expression rate shifted +{lag_days:.2f} d")
        other.set_ylabel("domain mean expression rate", color="#b2182b")
        other.tick_params(axis="y", labelcolor="#b2182b")
        axis.set_title(
            f"Domain-level coupling · {case.domain} · {case.gene}\n"
            f"expression lead={lag_days:+.2f} d, r={case.best_lag_corr:.3f}; "
            "exploratory geometry QC")
        axis.grid(alpha=0.2)
        handles = axis.lines + other.lines
        axis.legend(handles, [line.get_label() for line in handles],
                    frameon=False, loc="best")
        figure.tight_layout()
        slug = f"{_safe_name(case.domain)}_{_safe_name(case.gene)}"
        for suffix in ["png", "svg"]:
            path = output_dir / "figures" / f"C2_{slug}_coupling_trace.{suffix}"
            figure.savefig(path, dpi=220 if suffix == "png" else None)
            paths.append(str(path))
        plt.close(figure)
        selected_trace = trace.copy()
        selected_trace["best_lag_days"] = lag_days
        selected_trace["best_lag_corr"] = float(case.best_lag_corr)
        trace_rows.append(selected_trace)
    if trace_rows:
        pd.concat(trace_rows, ignore_index=True).to_csv(
            output_dir / "tables" / "C2_coupling_traces.csv", index=False)
    return paths


def _interdomain_timing_table(candidate_table, domains, truth_centroids,
                              truth_bounds, *, pairs=DOMAIN_WAVE_PAIRS):
    rows = []
    domain_index = {str(domain): index for index, domain in enumerate(domains)}
    x_range = float(truth_bounds[1, 0] - truth_bounds[0, 0])
    x_range = x_range if np.isfinite(x_range) and x_range > 0 else np.nan
    for pathway, first_domain, second_domain, pathway_genes in pairs:
        if first_domain not in domain_index or second_domain not in domain_index:
            continue
        first_index = domain_index[first_domain]
        second_index = domain_index[second_domain]
        first_x = truth_centroids[:, first_index, 0]
        second_x = truth_centroids[:, second_index, 0]
        common = np.isfinite(first_x) & np.isfinite(second_x)
        signed_separations = (second_x[common] - first_x[common]) / x_range
        n_common = int(common.sum())
        if n_common:
            positive_fraction = float(np.mean(signed_separations > 0))
            negative_fraction = float(np.mean(signed_separations < 0))
            order_fraction = max(positive_fraction, negative_fraction)
            median_separation = float(np.nanmedian(signed_separations))
        else:
            order_fraction = np.nan
            median_separation = np.nan
        order_pass = bool(
            n_common >= 3 and np.isfinite(order_fraction)
            and order_fraction >= 0.75)
        for gene in pathway_genes:
            first_match = candidate_table[
                (candidate_table["domain"] == first_domain)
                & (candidate_table["gene"] == gene)]
            second_match = candidate_table[
                (candidate_table["domain"] == second_domain)
                & (candidate_table["gene"] == gene)]
            if first_match.empty or second_match.empty:
                continue
            first = first_match.iloc[0]
            second = second_match.iloc[0]
            timing_delta = float(second["peak_rate_age"] - first["peak_rate_age"])
            delay = abs(timing_delta)
            same_rate_sign = bool(
                np.sign(first["peak_rate"]) == np.sign(second["peak_rate"])
                and np.sign(first["peak_rate"]) != 0)
            timing_pass = bool(
                first["anchor_pass"] and second["anchor_pass"]
                and int(first["n_truth_anchors"]) >= 3
                and int(second["n_truth_anchors"]) >= 3
                and not first["peak_rate_at_boundary"]
                and not second["peak_rate_at_boundary"]
                and same_rate_sign and delay >= 0.5 and order_pass)
            if timing_delta > 0:
                timing_order = f"{first_domain} -> {second_domain}"
            elif timing_delta < 0:
                timing_order = f"{second_domain} -> {first_domain}"
            else:
                timing_order = "simultaneous at sampled resolution"
            rows.append({
                "pathway": pathway,
                "gene": gene,
                "domain_a": first_domain,
                "domain_b": second_domain,
                "domain_a_peak_rate_age": float(first["peak_rate_age"]),
                "domain_b_peak_rate_age": float(second["peak_rate_age"]),
                "peak_rate_delay_days": delay,
                "timing_order": timing_order,
                "same_peak_rate_sign": same_rate_sign,
                "domain_a_anchor_pass": bool(first["anchor_pass"]),
                "domain_b_anchor_pass": bool(second["anchor_pass"]),
                "domain_a_truth_anchors": int(first["n_truth_anchors"]),
                "domain_b_truth_anchors": int(second["n_truth_anchors"]),
                "peak_rate_event_interior": bool(
                    not first["peak_rate_at_boundary"]
                    and not second["peak_rate_at_boundary"]),
                "n_common_truth_ages_for_order": n_common,
                "truth_x_order_consistency": order_fraction,
                "truth_x_order_pass": order_pass,
                "median_signed_truth_x_separation": median_separation,
                "relative_coord_per_day": (
                    abs(median_separation) / delay
                    if np.isfinite(median_separation) and delay > 0 else np.nan),
                "speed_qc_pass": timing_pass,
                "timing_qc_pass": timing_pass,
                "interpretation_scope": (
                    "inter-domain response timing only; not a within-domain or "
                    "single-cell wavefront"),
            })
    return pd.DataFrame(rows)


def _save_wave_figure(output_dir, wave_table):
    if wave_table.empty or "timing_qc_pass" not in wave_table:
        return []
    display = wave_table[np.isfinite(wave_table["relative_coord_per_day"])].copy()
    if display.empty:
        return []
    display = display.sort_values("relative_coord_per_day").tail(15)
    labels = (display["domain_a"] + " / " + display["domain_b"]
              + " · " + display["gene"]
              + np.where(display["timing_qc_pass"], " · pass", " · QC FAIL"))
    colors = np.where(display["timing_qc_pass"], "#4d9221", "#bdbdbd")
    figure, axis = plt.subplots(
        figsize=(10, max(4.5, 0.42 * len(display) + 2)))
    axis.barh(labels, display["relative_coord_per_day"], color=colors)
    axis.set_xlabel("aligned truth x-range per day")
    axis.set_title(
        "Candidate inter-domain timing rates (gray = QC fail; not wavefront)")
    figure.tight_layout()
    paths = []
    for suffix in ["png", "svg"]:
        path = output_dir / "figures" / f"D2_wave_speed.{suffix}"
        figure.savefig(path, dpi=220 if suffix == "png" else None)
        paths.append(str(path))
    plt.close(figure)
    return paths


def _save_diagnostic_figures(output_dir, coupling_table, domain_drift_table):
    paths = []
    coupling = coupling_table.dropna(
        subset=["best_lag_corr"]
    ).nlargest(15, "best_lag_abs_corr").sort_values("best_lag_abs_corr")
    if not coupling.empty:
        labels = coupling["domain"] + " · " + coupling["gene"]
        figure, axis = plt.subplots(figsize=(10, 6))
        axis.barh(labels, coupling["best_lag_corr"])
        axis.axvline(0, color="black", lw=0.7)
        axis.set_xlabel("best lagged corr(speed, expression rate)")
        axis.set_title(
            "Domain-level matched-trajectory coupling candidates")
        figure.tight_layout()
        for suffix in ["png", "svg"]:
            path = output_dir / "figures" / f"C1_domain_coupling.{suffix}"
            figure.savefig(path, dpi=220 if suffix == "png" else None)
            paths.append(str(path))
        plt.close(figure)

    drift = domain_drift_table.dropna(
        subset=["mean_domain_centroid_speed"]
    ).sort_values("mean_domain_centroid_speed")
    if not drift.empty:
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.barh(drift["domain"], drift["mean_domain_centroid_speed"])
        axis.set_xlabel("mean relative centroid speed")
        axis.set_title("Geometry drift QC (not gene-specific wave speed)")
        figure.tight_layout()
        for suffix in ["png", "svg"]:
            path = output_dir / "figures" / f"D1_domain_centroid_drift.{suffix}"
            figure.savefig(path, dpi=220 if suffix == "png" else None)
            paths.append(str(path))
        plt.close(figure)
    return paths


def analyze_mouse_biology(dense_dir, out_dir, *, target_sum=1e4,
                          top_candidates=100):
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (manifest, ages, genes, domains, means, centroids,
     expression_centroids, motion_table, truth_centroids,
     truth_bounds) = _load_dense(dense_dir, target_sum=target_sum)
    observed_ages = np.asarray(manifest.get("observed_ages", []), dtype=float)
    observed_positions = [int(np.argmin(np.abs(ages - age)))
                          for age in observed_ages]

    candidates = []
    rate_rows = []
    curve_rows = []
    forced_set = set(FORCED_GENES)
    for domain_index, domain in enumerate(domains):
        for gene_index, gene in enumerate(genes):
            model = means["model"][:, domain_index, gene_index]
            baseline = means["baseline"][:, domain_index, gene_index]
            truth = means["truth"][observed_positions, domain_index, gene_index]
            score = _curve_score(
                ages, model, baseline, observed_ages, truth)
            if score is None:
                continue
            candidates.append({"domain": domain, "gene": gene, **score})
            model_rate = _finite_difference(ages, model)
            model_acceleration = _finite_difference(ages, model_rate)
            baseline_rate = _finite_difference(ages, baseline)
            for index, age in enumerate(ages):
                rate_rows.append({
                    "age": float(age), "domain": domain, "gene": gene,
                    "model_rate": model_rate[index],
                    "model_acceleration": model_acceleration[index],
                    "baseline_rate": baseline_rate[index],
                })
            if gene in forced_set:
                for source in ["model", "baseline", "truth"]:
                    for index, age in enumerate(ages):
                        value = means[source][index, domain_index, gene_index]
                        if np.isfinite(value):
                            curve_rows.append({
                                "age": float(age), "domain": domain,
                                "gene": gene, "source": source,
                                "value": float(value),
                            })
    candidate_table = pd.DataFrame(candidates)
    if not candidate_table.empty:
        candidate_table = candidate_table.sort_values(
            ["anchor_pass", "nonlinear_index", "peak_abs_rate"],
            ascending=[False, False, False])
    candidate_table.to_csv(
        out_dir / "tables" / "candidate_table.csv", index=False)
    organ_case_parts = []
    for organ, organ_genes in ORGAN_CASE_GENES.items():
        part = candidate_table[
            (candidate_table["domain"] == organ)
            & candidate_table["gene"].isin(organ_genes)
        ].copy()
        part.insert(0, "organ", organ)
        organ_case_parts.append(part)
    organ_cases = pd.concat(organ_case_parts, ignore_index=True)
    organ_cases = organ_cases.sort_values(
        ["organ", "anchor_pass", "nonlinear_index"],
        ascending=[True, False, False])
    liver_cases = organ_cases[organ_cases["organ"] == "Liver"].drop(
        columns="organ")
    organ_cases.to_csv(
        out_dir / "tables" / "organ_marker_case_studies.csv", index=False)
    liver_cases.to_csv(
        out_dir / "tables" / "liver_marker_case_studies.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(
        out_dir / "tables" / "A_temporal_curves.csv", index=False)
    pd.DataFrame(rate_rows).to_csv(
        out_dir / "tables" / "B_rate_acceleration.csv", index=False)

    domain_drift_rows = []
    for domain in domains:
        domain_motion = motion_table[motion_table["domain"] == domain]
        qc_motion = domain_motion[domain_motion["geometry_interval_qc_pass"]]
        centroid_velocity = qc_motion["centroid_speed"].to_numpy(dtype=float)
        domain_drift_rows.append({
            "domain": domain,
            "mean_domain_centroid_speed": (
                float(np.nanmean(centroid_velocity))
                if np.isfinite(centroid_velocity).any() else np.nan),
            "max_domain_centroid_speed": (
                float(np.nanmax(centroid_velocity))
                if np.isfinite(centroid_velocity).any() else np.nan),
            "n_geometry_intervals": int(len(domain_motion)),
            "n_qc_geometry_intervals": int(len(qc_motion)),
            "mean_n_matched_trajectories": float(
                domain_motion["n_matched_trajectories"].mean())
                if len(domain_motion) else np.nan,
            "mean_matched_fraction": float(
                domain_motion["matched_fraction"].mean())
                if len(domain_motion) else np.nan,
            "max_domain_shell_removed_fraction": float(
                domain_motion["max_endpoint_shell_removed_fraction"].max())
                if len(domain_motion) else np.nan,
            "gene_specific_wave_identifiable": False,
            "interpretation": (
                "matched-trajectory domain geometry drift only; Stage 2 broadcasts "
                "one expression state per domain, so gene-specific wavefront speed "
                "is not identifiable"
            ),
        })
    step_days = float(np.median(np.diff(ages))) if len(ages) > 1 else 0.25
    coupling_table, coupling_traces = _build_coupling_table(
        ages, genes, domains, means, motion_table, candidate_table,
        step_days=step_days)
    coupling_table.to_csv(
        out_dir / "tables" / "C_domain_coupling.csv", index=False)
    coupling_cases = _select_coupling_cases(coupling_table)
    coupling_cases.to_csv(
        out_dir / "tables" / "C2_coupling_cases.csv", index=False)
    domain_drift_table = pd.DataFrame(domain_drift_rows)
    domain_drift_table.sort_values("mean_domain_centroid_speed", ascending=False).to_csv(
        out_dir / "tables" / "D_expression_centroid_drift.csv", index=False)
    motion_table.to_csv(
        out_dir / "tables" / "domain_matched_trajectory_motion.csv", index=False)
    wave_table = _interdomain_timing_table(
        candidate_table, domains, truth_centroids, truth_bounds)
    wave_table.to_csv(
        out_dir / "tables" / "D2_interdomain_response_timing.csv", index=False)
    wave_table.to_csv(
        out_dir / "tables" / "D2_domain_wave_candidates.csv", index=False)

    shell_rows = []
    for row in manifest.get("times", []):
        raw_time = float(row.get(
            "time_raw", row.get("age", row.get("hour"))))
        shell_clip = row.get("shell_clip") or {}
        domain_fractions = [
            float(domain["removed_fraction"])
            for domain in shell_clip.get("domains", [])
        ]
        shell_reference = row.get("shell_reference") or {}
        shell_rows.append({
            "age": raw_time,
            "presence_reference_stage": row.get("presence_reference_stage"),
            "presence_removed_fraction": row.get("presence_removed_fraction"),
            "shell_reference_stage": shell_reference.get("stage"),
            "exact_observed_age": shell_reference.get("exact_observed_age"),
            "shell_removed_fraction": shell_clip.get("removed_fraction"),
            "max_domain_shell_removed_fraction": (
                max(domain_fractions) if domain_fractions else np.nan),
        })
    shell_table = pd.DataFrame(shell_rows).sort_values("age")
    shell_table.to_csv(
        out_dir / "tables" / "shell_clipping_summary.csv", index=False)

    figure_paths = _save_case_figures(
        out_dir, ages, genes, domains, means, organ_cases)
    figure_paths.extend(_save_diagnostic_figures(
        out_dir, coupling_table, domain_drift_table))
    figure_paths.extend(_save_coupling_case_figures(
        out_dir, coupling_cases, coupling_traces))
    figure_paths.extend(_save_wave_figure(out_dir, wave_table))
    trusted = candidate_table[candidate_table["anchor_pass"]] \
        if not candidate_table.empty else candidate_table
    top = trusted.head(int(top_candidates))
    summary = {
        "dense_dir": str(dense_dir),
        "ages": ages.tolist(),
        "observed_ages": observed_ages.tolist(),
        "n_genes": len(genes),
        "n_domains": len(domains),
        "n_candidates": int(len(candidate_table)),
        "n_anchor_pass": int(candidate_table["anchor_pass"].sum())
        if not candidate_table.empty else 0,
        "anchor_pass_fraction": (
            float(candidate_table["anchor_pass"].mean())
            if not candidate_table.empty else 0.0),
        "top_candidates": top.head(20).to_dict(orient="records"),
        "liver_marker_cases": liver_cases.to_dict(orient="records"),
        "organ_marker_cases": organ_cases.to_dict(orient="records"),
        "organ_anchor_summary": [
            {
                "organ": organ,
                "n_markers": int(len(group)),
                "n_anchor_pass": int(group["anchor_pass"].sum()),
                "anchor_pass_fraction": float(group["anchor_pass"].mean()),
            }
            for organ, group in organ_cases.groupby("organ", sort=False)
        ],
        "coupling_cases": coupling_cases.to_dict(orient="records"),
        "n_interdomain_timing_pass": int(wave_table["timing_qc_pass"].sum())
        if not wave_table.empty else 0,
        "figure_paths": figure_paths,
        "baseline_definition": (
            "piecewise-linear interpolation of observed truth domain means "
            "in log1p(CP10K) space"
        ),
        "gene_specific_wave_identifiable": False,
        "coupling_lag_convention": (
            "positive best_lag_days means domain expression change leads "
            "matched-trajectory centroid speed"
        ),
        "interdomain_timing_scope": (
            "macroscopic domain-pair response timing; not within-domain or "
            "single-cell wave propagation"
        ),
        "shell_mean_removed_fraction": float(
            shell_table["shell_removed_fraction"].mean()),
        "shell_max_removed_fraction": float(
            shell_table["shell_removed_fraction"].max()),
        "shell_frames_over_30pct": int(
            (shell_table["shell_removed_fraction"] > 0.30).sum()),
        "limitations": [
            "single embryo per age; age and individual effects are confounded",
            "C is domain-level and exploratory; geometry validation failed globally",
            "lag scanning is descriptive and selection-biased; dense ODE frames are not independent replicates",
            "D2 is inter-domain response timing, not a within-domain wavefront speed",
            "Stage 2 broadcasts one expression latent per domain, so single-cell expression-motion coupling is not identifiable",
            "intermediate-age shells use the nearest observed-age geometry",
        ],
    }
    with (out_dir / "bio_insights_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({
        "n_candidates": summary["n_candidates"],
        "n_anchor_pass": summary["n_anchor_pass"],
        "anchor_pass_fraction": summary["anchor_pass_fraction"],
        "top_candidates": summary["top_candidates"][:5],
    }, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--top-candidates", type=int, default=100)
    args = parser.parse_args()
    analyze_mouse_biology(
        args.dense_dir, args.out_dir, target_sum=args.target_sum,
        top_candidates=args.top_candidates)


if __name__ == "__main__":
    main()
