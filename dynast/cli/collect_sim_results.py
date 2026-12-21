"""Collect simulated LOTO JSON results into CSV/Markdown tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _get(d, path, default=float("nan")):
    cur = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _fmt(x):
    if isinstance(x, bool):
        return "Y" if x else "N"
    if isinstance(x, str):
        return x
    try:
        xf = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(xf):
        return "nan"
    return f"{xf:.4f}"


def parse_stem(path: Path):
    parts = path.stem.split("_")
    mode = parts[-1]
    geom = parts[-2]
    latent = "_".join(parts[:-2])
    # Result stems may carry an experiment tag (for example ``clean_``) so
    # their data/checkpoint artifacts do not overwrite an earlier matrix.
    # Keep the scientific preset name stable in the summary table.
    corr_pos = latent.find("corr_")
    if corr_pos > 0:
        latent = latent[corr_pos:]
    return latent, geom, mode


def collect(result_dir: Path):
    rows = []
    for path in sorted(result_dir.glob("*.json")):
        if path.name.startswith("summary"):
            continue
        with open(path) as f:
            obj = json.load(f)
        latent, geom, mode = parse_stem(path)
        model = obj.get("model", {})
        base = obj.get("baseline_linear", {})
        probe = obj.get("latent_probe", {})
        corr = obj.get("corr_probe", {})
        row = {
            "latent": latent,
            "geom": geom,
            "mode": mode,
            "file": path.name,
            "beats_baseline": bool(obj.get("beats_baseline", False)),
            "fgw_model": _get(obj, "model.fgw"),
            "fgw_baseline": _get(obj, "baseline_linear.fgw"),
            "fgw_delta": model.get("fgw", float("nan")) - base.get("fgw", float("nan")),
            "svg_model": _get(obj, "model.svg_jaccard"),
            "svg_baseline": _get(obj, "baseline_linear.svg_jaccard"),
            "svg_delta": model.get("svg_jaccard", float("nan")) - base.get("svg_jaccard", float("nan")),
            "morans_model": _get(obj, "model.morans_i_corr"),
            "morans_baseline": _get(obj, "baseline_linear.morans_i_corr"),
            "morans_delta": model.get("morans_i_corr", float("nan")) - base.get("morans_i_corr", float("nan")),
            "gearys_model": _get(obj, "model.gearys_c_corr"),
            "gearys_baseline": _get(obj, "baseline_linear.gearys_c_corr"),
            "gearys_delta": model.get("gearys_c_corr", float("nan")) - base.get("gearys_c_corr", float("nan")),
            "spatial_pcc_model": _get(obj, "model.spatial_pcc"),
            "spatial_pcc_baseline": _get(obj, "baseline_linear.spatial_pcc"),
            "spatial_ssim_model": _get(obj, "model.spatial_ssim"),
            "spatial_ssim_baseline": _get(obj, "baseline_linear.spatial_ssim"),
            "domain_corr_model": _get(obj, "model.domain_corr"),
            "domain_corr_baseline": _get(obj, "baseline_linear.domain_corr"),
            "latent_rel_model": probe.get("model_rel_err", float("nan")),
            "latent_rel_linear": probe.get("linear_rel_err", float("nan")),
            "latent_probe_better": bool(probe.get("model_better", False)),
            "pos_rmse_model": corr.get("pos_rmse_model", float("nan")),
            "pos_rmse_baseline": corr.get("pos_rmse_baseline", float("nan")),
            "pos_model_better": bool(corr.get("pos_model_better", False)),
            "expr_pearson_model": corr.get("expr_pearson_model", float("nan")),
            "expr_pearson_baseline": corr.get("expr_pearson_baseline", float("nan")),
            "expr_model_better": (
                corr.get("expr_pearson_model", float("nan"))
                > corr.get("expr_pearson_baseline", float("nan"))
            ),
            "total_sec": _get(obj, "perf.total_sec"),
        }
        rows.append(row)
    return rows


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, path: Path):
    cols = [
        "latent", "geom", "mode", "beats_baseline",
        "svg_model", "svg_baseline", "svg_delta",
        "morans_model", "morans_baseline", "morans_delta",
        "gearys_model", "gearys_baseline", "gearys_delta",
        "fgw_model", "fgw_baseline", "fgw_delta",
        "latent_rel_model", "latent_rel_linear", "latent_probe_better",
        "pos_rmse_model", "pos_rmse_baseline", "pos_model_better",
        "expr_pearson_model", "expr_pearson_baseline", "expr_model_better",
    ]
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_dir", required=True)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--out_md", default=None)
    args = ap.parse_args()

    result_dir = Path(args.result_dir)
    rows = collect(result_dir)
    csv_path = Path(args.out_csv) if args.out_csv else result_dir / "summary_matrix.csv"
    md_path = Path(args.out_md) if args.out_md else result_dir / "summary_matrix.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    n_svg = sum(float(r["svg_delta"]) > 0 for r in rows)
    n_fgw = sum(float(r["fgw_delta"]) < 0 for r in rows)
    n_lat = sum(bool(r["latent_probe_better"]) for r in rows)
    corr_rows = [r for r in rows if math.isfinite(float(r["pos_rmse_model"]))]
    n_pos = sum(bool(r["pos_model_better"]) for r in corr_rows)
    n_expr = sum(bool(r["expr_model_better"]) for r in corr_rows)
    print(f"collected {len(rows)} runs")
    print(f"SVG wins: {n_svg}/{len(rows)}; FGW wins: {n_fgw}/{len(rows)}; latent probe wins: {n_lat}/{len(rows)}")
    if corr_rows:
        print(f"Position RMSE wins: {n_pos}/{len(corr_rows)}; expression Pearson wins: {n_expr}/{len(corr_rows)}")
    print(f"saved CSV -> {csv_path}")
    print(f"saved MD  -> {md_path}")


if __name__ == "__main__":
    main()
