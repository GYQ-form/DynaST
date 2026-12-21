"""Post-process saved real-data visualization arrays.

This script is intentionally independent from training/evaluation.  It reads
the stacked ``loto_prediction.{h5ad,npz}`` files produced by ``run_real.py`` and
writes a visualization-only copy where:

* truth/model keep only their common domains;
* baseline remains unchanged as a visual reference;
* model coordinates are rescaled per axis to match the truth bounding box.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import anndata as ad
import numpy as np

from dynast.data.h5ad_io import write_adata
from dynast.utils import data_dir


PERIOD_DIRS = [
    "loto_t0_E14-16h",
    "loto_t1_E16-18h",
    "loto_t2_L1",
    "loto_t3_L2",
    "loto_t4_L3",
]


def _source_values(adata) -> np.ndarray:
    if "source" not in adata.obs:
        raise ValueError("input h5ad must contain obs['source']")
    return adata.obs["source"].astype(str).to_numpy()


def _domain_values(adata) -> np.ndarray:
    if "domain" not in adata.obs:
        raise ValueError("input h5ad must contain obs['domain']")
    return adata.obs["domain"].astype(str).to_numpy()


def _as_list(values) -> list[str]:
    return sorted([str(v) for v in values])


def filter_common_domains(adata):
    """Filter truth/model to common domains while leaving baseline untouched."""
    source = _source_values(adata)
    domain = _domain_values(adata)
    truth_mask = source == "truth"
    model_mask = source == "model"
    baseline_mask = source == "baseline"
    if not truth_mask.any() or not model_mask.any():
        raise ValueError("input h5ad must contain truth and model sources")

    truth_domains = set(domain[truth_mask])
    model_domains = set(domain[model_mask])
    baseline_domains = set(domain[baseline_mask])
    common_domains = truth_domains & model_domains
    dropped_truth = truth_domains - common_domains
    dropped_model = model_domains - common_domains

    keep = baseline_mask.copy()
    keep |= truth_mask & np.isin(domain, list(common_domains))
    keep |= model_mask & np.isin(domain, list(common_domains))
    filtered = adata[keep].copy()
    for col in ("source", "domain"):
        if hasattr(filtered.obs[col], "cat"):
            filtered.obs[col] = filtered.obs[col].cat.remove_unused_categories()

    info = {
        "truth_domains_before": _as_list(truth_domains),
        "model_domains_before": _as_list(model_domains),
        "baseline_domains_before": _as_list(baseline_domains),
        "common_truth_model_domains": _as_list(common_domains),
        "dropped_truth_domains": _as_list(dropped_truth),
        "dropped_model_domains": _as_list(dropped_model),
        "n_cells_before": int(adata.n_obs),
        "n_cells_after": int(filtered.n_obs),
    }
    return filtered, info


def _scale_to_truth_bbox(coords_model: np.ndarray, coords_truth: np.ndarray):
    truth_min = coords_truth.min(axis=0)
    truth_max = coords_truth.max(axis=0)
    truth_range = truth_max - truth_min
    model_min = coords_model.min(axis=0)
    model_max = coords_model.max(axis=0)
    model_range = model_max - model_min
    scale_factor = truth_range / np.where(model_range > 0, model_range, 1.0)
    scaled = (coords_model - model_min) * scale_factor + truth_min
    return scaled.astype(coords_model.dtype, copy=False), {
        "truth_min": truth_min.astype(float).tolist(),
        "truth_range": truth_range.astype(float).tolist(),
        "model_min_before": model_min.astype(float).tolist(),
        "model_range_before": model_range.astype(float).tolist(),
        "model_scale_factor": scale_factor.astype(float).tolist(),
        "model_range_after": (scaled.max(axis=0) - scaled.min(axis=0)).astype(float).tolist(),
    }


def scale_model_coords_to_truth(adata):
    """Scale model coordinates to the truth bbox; truth/baseline stay fixed."""
    source = _source_values(adata)
    truth_mask = source == "truth"
    model_mask = source == "model"
    if not truth_mask.any() or not model_mask.any():
        raise ValueError("input h5ad must contain truth and model sources")

    coords = np.asarray(adata.obsm["spatial"]).copy()
    coords_model_scaled, info = _scale_to_truth_bbox(
        coords[model_mask], coords[truth_mask])
    coords[model_mask] = coords_model_scaled
    out = adata.copy()
    out.obsm["spatial"] = coords
    out.uns["viz_scaling"] = {
        **info,
        "scaled": "model_only",
        "truth_unchanged": True,
        "baseline_unchanged": True,
    }
    return out, info


def _domain_ids(domain_names: np.ndarray, domain_set: list[str]) -> set[int]:
    lookup = {str(name): i for i, name in enumerate(domain_names)}
    return {lookup[d] for d in domain_set if d in lookup}


def postprocess_npz(input_npz: Path, output_npz: Path, h5ad_info: dict):
    """Write a npz matching the post-processed h5ad semantics."""
    arrays = {k: v for k, v in np.load(input_npz, allow_pickle=True).items()}
    domain_names = np.asarray(arrays["domain_names"], dtype=object).astype(str)
    common = h5ad_info["common_truth_model_domains"]
    keep_ids = _domain_ids(domain_names, common)

    domain_true = np.asarray(arrays["domain_true"], dtype=int)
    domain_model = np.asarray(arrays["domain_pred"], dtype=int)
    keep_true = np.isin(domain_true, list(keep_ids))
    keep_model = np.isin(domain_model, list(keep_ids))

    out = dict(arrays)
    for key in ("x_true", "X_true"):
        if key in out:
            out[key] = out[key][keep_true]
    out["domain_true"] = domain_true[keep_true]

    for key in ("x_hat", "X_pred", "X_pred_eval"):
        if key in out:
            out[key] = out[key][keep_model]
    out["domain_model"] = domain_model[keep_model]
    out["domain_baseline"] = domain_model.copy()
    out["domain_pred"] = out["domain_model"]

    # Scale model coordinates using the filtered truth/model clouds. Baseline
    # arrays are intentionally left untouched.
    x_pred_key = "X_pred_eval" if "X_pred_eval" in out else "X_pred"
    coords_model = np.asarray(out[x_pred_key])
    coords_truth = np.asarray(out["X_true"])
    coords_scaled, scale_info = _scale_to_truth_bbox(coords_model, coords_truth)
    for key in ("X_pred", "X_pred_eval"):
        if key in out:
            out[f"{key}_unscaled"] = out[key]
            out[key] = coords_scaled.astype(out[key].dtype, copy=False)

    out["viz_common_domains"] = np.asarray(common, dtype=object)
    out["viz_model_scaled"] = np.asarray([True])
    out["viz_baseline_unchanged"] = np.asarray([True])
    out["viz_truth_unchanged"] = np.asarray([True])
    out["viz_scale_factor"] = np.asarray(scale_info["model_scale_factor"], dtype=np.float32)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **out)


def process_one_period(input_root: Path, output_root: Path, period: str) -> dict:
    input_dir = input_root / period
    output_dir = output_root / period
    input_h5ad = input_dir / "loto_prediction.h5ad"
    input_npz = input_dir / "loto_prediction.npz"
    output_h5ad = output_dir / "loto_prediction.h5ad"
    output_npz = output_dir / "loto_prediction.npz"
    if not input_h5ad.exists():
        raise FileNotFoundError(input_h5ad)
    if not input_npz.exists():
        raise FileNotFoundError(input_npz)

    print(f"\n=== {period} ===")
    adata = ad.read_h5ad(input_h5ad)
    source_before = _source_values(adata)
    domain_before = _domain_values(adata)
    truth_before_mask = source_before == "truth"
    truth_coords_before = np.asarray(adata.obsm["spatial"][truth_before_mask]).copy()
    truth_domains_before = domain_before[truth_before_mask]
    baseline_coords_before = np.asarray(
        adata.obsm["spatial"][source_before == "baseline"]).copy()

    filtered, domain_info = filter_common_domains(adata)
    scaled, scale_info = scale_model_coords_to_truth(filtered)
    scaled.uns["viz_domain_filter"] = domain_info
    output_dir.mkdir(parents=True, exist_ok=True)
    write_adata(scaled, output_h5ad)
    postprocess_npz(input_npz, output_npz, domain_info)

    source = _source_values(scaled)
    truth_after = np.asarray(scaled.obsm["spatial"][source == "truth"])
    baseline_after = np.asarray(scaled.obsm["spatial"][source == "baseline"])
    truth_keep_before = np.isin(
        truth_domains_before, domain_info["common_truth_model_domains"])
    truth_unchanged = (
        truth_coords_before[truth_keep_before].shape == truth_after.shape
        and np.allclose(truth_coords_before[truth_keep_before], truth_after))
    baseline_unchanged = (
        baseline_coords_before.shape == baseline_after.shape
        and np.allclose(baseline_coords_before, baseline_after))
    truth_range = np.asarray(scale_info["truth_range"], dtype=float)
    model_range_after = np.asarray(scale_info["model_range_after"], dtype=float)
    ratio_err = np.abs(model_range_after / np.maximum(truth_range, 1e-8) - 1.0)

    summary = {
        "period": period,
        "input_h5ad": str(input_h5ad),
        "output_h5ad": str(output_h5ad),
        "output_npz": str(output_npz),
        "cells_before": domain_info["n_cells_before"],
        "cells_after": domain_info["n_cells_after"],
        "truth_domains_before": len(domain_info["truth_domains_before"]),
        "model_domains_before": len(domain_info["model_domains_before"]),
        "baseline_domains_before": len(domain_info["baseline_domains_before"]),
        "common_truth_model_domains": len(domain_info["common_truth_model_domains"]),
        "dropped_truth_domains": ",".join(domain_info["dropped_truth_domains"]),
        "dropped_model_domains": ",".join(domain_info["dropped_model_domains"]),
        "truth_unchanged": bool(truth_unchanged),
        "baseline_unchanged": bool(baseline_unchanged),
        "max_axis_ratio_error": float(ratio_err.max()),
        "truth_range_x": float(truth_range[0]),
        "truth_range_y": float(truth_range[1]),
        "truth_range_z": float(truth_range[2]),
        "model_range_after_x": float(model_range_after[0]),
        "model_range_after_y": float(model_range_after[1]),
        "model_range_after_z": float(model_range_after[2]),
    }
    print(
        f"domains truth/model/common = {summary['truth_domains_before']}/"
        f"{summary['model_domains_before']}/"
        f"{summary['common_truth_model_domains']}; "
        f"cells {summary['cells_before']} -> {summary['cells_after']}")
    print(
        "truth range = "
        f"{np.round(truth_range, 4).tolist()}, "
        "model range after = "
        f"{np.round(model_range_after, 4).tolist()}, "
        f"max ratio err = {summary['max_axis_ratio_error']:.6g}")
    print(f"saved {output_h5ad}")
    return summary


def _write_summary(rows: list[dict], json_path: Path | None, csv_path: Path | None):
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    if csv_path is not None and rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Post-process saved LOTO h5ad/npz files for 3D visualization.")
    default_root = data_dir() / "real" / "drosophila" / "results"
    ap.add_argument("--input-root", type=Path, default=default_root / "no_scale")
    ap.add_argument("--output-root", type=Path, default=default_root / "scaled")
    ap.add_argument("--periods", nargs="*", default=PERIOD_DIRS)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--summary-csv", type=Path, default=None)
    args = ap.parse_args()

    rows = [
        process_one_period(args.input_root, args.output_root, period)
        for period in args.periods
    ]
    _write_summary(rows, args.summary_json, args.summary_csv)
    print("\n=== all periods processed ===")
    if args.summary_json:
        print(f"summary json -> {args.summary_json}")
    if args.summary_csv:
        print(f"summary csv  -> {args.summary_csv}")


if __name__ == "__main__":
    main()
