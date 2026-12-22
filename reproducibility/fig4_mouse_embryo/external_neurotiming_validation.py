"""Validate developmental neuronal timing with the CELLxGENE mouse timelapse.

The source is Qiu et al. (Nature 2024), a single-cell transcriptional
timelapse from E8 to P0.  This script reads only two genes from the sparse
H5AD matrices and keeps the source's embryonic day labels.  It deliberately
reports cell-bootstrap intervals as conditional expression uncertainty: most
fine-grained time points have one embryo, so those intervals are not donor
replication intervals.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynast.utils import data_dir, results_dir


GENES = ("Tubb3", "Mapt")
DYNAST_MANIFEST = (
    "04-mouse-embryo",
    "20260805d-mouse-full-domain-highn",
    "dense_preds_backward",
    "manifest.json",
)
PNS_CELL_TYPES = {
    "DRG": "sensory neuron of dorsal root ganglion",
    "Sympathetic nerve": "sympathetic neuron",
}
CNS_CELL_TYPES = {
    "Brain": {
        "GABAergic cortical interneurons",
        "GABAergic neurons",
        "Glutamatergic neurons",
        "Cajal-Retzius cells",
        "Neural progenitor cells (Neurod1+)",
        "Neural progenitor cells (Ror1+)",
        "Thalamic neuronal precursors",
        "Neurons (Slc17a8+)",
    }
}
CNS_CELL_TYPE_COLUMN = "author_cell_type"


def _decode_array(dataset: h5py.Dataset) -> np.ndarray:
    values = dataset[...]
    if values.dtype.kind in "SO":
        return np.asarray([
            value.decode() if isinstance(value, bytes) else str(value)
            for value in values
        ], dtype=object)
    return values


def _read_obs_column(obs: h5py.Group, name: str) -> np.ndarray:
    column = obs[name]
    if isinstance(column, h5py.Group):
        if "codes" in column:
            categories = _decode_array(column["categories"])
            return categories[column["codes"][...]]
        if "values" in column:
            return _decode_array(column["values"])
    return _decode_array(column)


def _read_gene_names(var: h5py.Group) -> np.ndarray:
    for key in ("feature_name", "gene_symbol", "gene_short_name"):
        if key in var:
            return _read_obs_column(var, key)
    raise KeyError("H5AD var has no feature_name/gene_symbol/gene_short_name")


def parse_author_day(label: str) -> float:
    """Convert Qiu et al.'s labels (E0975, E1433.3) to embryonic days."""
    label = str(label)
    if not label.startswith("E"):
        return float("nan")
    if "-" in label:
        left, right = label.split("-", 1)
        return float(np.mean([parse_author_day(left), parse_author_day(right)]))
    digits = label[1:]
    if not digits:
        return float("nan")
    match = re.fullmatch(r"(\d{2})(.*)", digits)
    if match is None:
        return float("nan")
    day, fraction = match.groups()
    # The source uses hundredths of a day after the two-digit day prefix;
    # E1433.3 therefore means E14.333, while E0975 means E9.75.
    return float(day) + (float(fraction) / 100.0 if fraction else 0.0)


def read_dynast_prediction_ages(manifest_path: Path) -> np.ndarray:
    """Read the exact biological ages used by the Dynast dense prediction."""
    payload = json.loads(manifest_path.read_text())
    ages = [float(item["age"]) for item in payload.get("times", [])]
    if not ages:
        raise ValueError(f"Dynast manifest has no predicted ages: {manifest_path}")
    return np.asarray(sorted(set(ages)), dtype=float)


def select_plot_ages(curves: pd.DataFrame, ages: np.ndarray) -> pd.DataFrame:
    """Keep only curve rows at the requested ages, with float tolerance."""
    target = np.asarray(ages, dtype=float)
    mask = np.zeros(len(curves), dtype=bool)
    for age in target:
        mask |= np.isclose(curves["age"].to_numpy(dtype=float), age, atol=1e-8)
    return curves.loc[mask].copy().reset_index(drop=True)


def _extract_gene_values(path: Path, genes: tuple[str, ...] = GENES,
                         row_chunk: int = 4096) -> pd.DataFrame:
    """Extract selected columns from a CSR H5AD without materializing X."""
    rows = []
    with h5py.File(path, "r") as handle:
        gene_names = _read_gene_names(handle["var"])
        positions = {}
        for gene in genes:
            matches = np.flatnonzero(gene_names == gene)
            if len(matches) != 1:
                raise ValueError(f"expected one {gene!r} column, found {len(matches)}")
            positions[gene] = int(matches[0])

        obs = handle["obs"]
        cell_types = _read_obs_column(obs, "cell_type")
        author_cell_types = (_read_obs_column(obs, "author_cell_type")
                             if "author_cell_type" in obs else cell_types)
        days = _read_obs_column(obs, "author_day")
        donors = _read_obs_column(obs, "donor_id")
        n_rows = len(cell_types)
        matrix = handle["X"]
        if matrix.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError("only CSR H5AD matrices are supported")

        for start in range(0, n_rows, row_chunk):
            stop = min(start + row_chunk, n_rows)
            indptr = matrix["indptr"][start:stop + 1]
            data_start, data_stop = int(indptr[0]), int(indptr[-1])
            indices = matrix["indices"][data_start:data_stop]
            data = matrix["data"][data_start:data_stop]
            relative_rows = np.repeat(np.arange(stop - start), np.diff(indptr))
            values = {gene: np.zeros(stop - start, dtype=np.float64) for gene in genes}
            for gene, position in positions.items():
                mask = indices == position
                if mask.any():
                    np.add.at(values[gene], relative_rows[mask], data[mask])
            frame = pd.DataFrame(values)
            frame["cell_type"] = cell_types[start:stop]
            frame["author_cell_type"] = author_cell_types[start:stop]
            frame["author_day"] = days[start:stop]
            frame["donor_id"] = donors[start:stop]
            rows.append(frame)

    output = pd.concat(rows, ignore_index=True)
    output["age"] = output["author_day"].map(parse_author_day)
    return output[np.isfinite(output["age"])].reset_index(drop=True)


def half_rise_age(ages: np.ndarray, values: np.ndarray) -> float:
    """First linear crossing of the within-curve half min-to-max range."""
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(ages) & np.isfinite(values)
    ages, values = ages[valid], values[valid]
    if len(ages) < 2:
        return float("nan")
    order = np.argsort(ages)
    ages, values = ages[order], values[order]
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-12:
        return float("nan")
    target = low + 0.5 * (high - low)
    for index in range(len(values) - 1):
        left, right = values[index], values[index + 1]
        if (left - target) * (right - target) <= 0 and left != right:
            return float(ages[index] + (target - left) / (right - left)
                         * (ages[index + 1] - ages[index]))
    return float("nan")


def _curve_table(frame: pd.DataFrame, domain: str, cell_types: set[str],
                 gene: str, min_cells_per_age: int,
                 cell_type_column: str = "cell_type") -> pd.DataFrame:
    selected = frame[frame[cell_type_column].isin(cell_types)].copy()
    selected["domain"] = domain
    curve = (selected.groupby(["domain", "age"], as_index=False)
            .agg(expression=(gene, "mean"), n_cells=(gene, "size"),
                 n_donors=("donor_id", "nunique")))
    return curve[curve["n_cells"] >= min_cells_per_age].reset_index(drop=True)


def _bootstrap_t50(selected: pd.DataFrame, gene: str, n_boot: int,
                   seed: int, min_cells_per_age: int) -> np.ndarray:
    """Cell bootstrap within each age; see module-level caveat."""
    rng = np.random.default_rng(seed)
    groups = [(float(age), group[gene].to_numpy(dtype=float))
              for age, group in selected.groupby("age")
              if len(group) >= min_cells_per_age]
    estimates = []
    for _ in range(n_boot):
        ages, means = [], []
        for age, values in groups:
            if len(values) == 0:
                continue
            sample = rng.choice(values, size=len(values), replace=True)
            ages.append(age)
            means.append(float(sample.mean()))
        estimates.append(half_rise_age(np.asarray(ages), np.asarray(means)))
    return np.asarray(estimates)


def build_validation(pns_path: Path, cns_path: Path, *, n_boot: int = 500,
                     seed: int = 7, min_cells_per_age: int = 20
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    pns = _extract_gene_values(pns_path)
    cns = _extract_gene_values(cns_path)
    parts = []
    source_frames = {"PNS": pns, "CNS": cns}
    domain_types = {
        "DRG": ("PNS", {PNS_CELL_TYPES["DRG"]}),
        "Sympathetic nerve": ("PNS", {PNS_CELL_TYPES["Sympathetic nerve"]}),
        "Brain": ("CNS", CNS_CELL_TYPES["Brain"]),
    }
    domain_columns = {
        "DRG": "cell_type",
        "Sympathetic nerve": "cell_type",
        "Brain": CNS_CELL_TYPE_COLUMN,
    }
    summary_rows = []
    for domain, (source, cell_types) in domain_types.items():
        frame = source_frames[source]
        selected = frame[frame[domain_columns[domain]].isin(cell_types)].copy()
        for gene in GENES:
            curve = _curve_table(frame, domain, cell_types, gene, min_cells_per_age,
                                 cell_type_column=domain_columns[domain])
            curve["gene"] = gene
            curve["source"] = source
            parts.append(curve)
            estimates = _bootstrap_t50(
                selected, gene, n_boot, seed + len(summary_rows), min_cells_per_age)
            finite = estimates[np.isfinite(estimates)]
            summary_rows.append({
                "domain": domain,
                "gene": gene,
                "source": source,
                "t50": half_rise_age(curve["age"], curve["expression"]),
                "t50_ci_low": float(np.quantile(finite, 0.025)) if len(finite) else np.nan,
                "t50_ci_high": float(np.quantile(finite, 0.975)) if len(finite) else np.nan,
                "n_cells": int(len(selected)),
                "n_donors": int(selected["donor_id"].nunique()),
                "n_ages": int(curve["age"].nunique()),
                "min_cells_per_age": min_cells_per_age,
                "n_boot_finite": int(len(finite)),
            })
    return pd.concat(parts, ignore_index=True), pd.DataFrame(summary_rows)


def plot_validation(curves: pd.DataFrame, summary: pd.DataFrame, output: Path,
                    plot_ages: np.ndarray | None = None) -> None:
    if plot_ages is not None:
        curves = select_plot_ages(curves, plot_ages)
    if curves.empty:
        raise ValueError("no curve rows remain after applying plot ages")
    age_min = float(curves["age"].min())
    age_max = float(curves["age"].max())
    colors = {"Brain": "#1976D2", "DRG": "#7B1FA2", "Sympathetic nerve": "#D32F2F"}
    pairs = (
        ("brain_sympathetic", ("Brain", "Sympathetic nerve"),
         "Brain + Sympathetic nerve"),
        ("drg_sympathetic", ("DRG", "Sympathetic nerve"),
         "DRG + Sympathetic nerve"),
    )
    for suffix, domains, title in pairs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
        for axis, gene in zip(axes, GENES):
            for domain in domains:
                curve = curves[(curves["gene"] == gene) & (curves["domain"] == domain)]
                if curve.empty:
                    continue
                lo, hi = curve["expression"].min(), curve["expression"].max()
                span = hi - lo
                scaled = np.zeros(len(curve)) if span <= 1e-12 else (curve["expression"] - lo) / span
                axis.plot(curve["age"], scaled, "-o", color=colors[domain], linewidth=2.2,
                          markersize=3.2,
                          label=f"{domain} (n={int(curve['n_donors'].max())} embryos)")
            axis.set_title(gene, fontsize=14, fontweight="bold")
            axis.set_xlabel("Embryonic age (E days)")
            axis.set_xlim(age_min - 0.12, age_max + 0.12)
            axis.set_ylim(-0.05, 1.05)
            axis.grid(False)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Within-domain normalized mean expression")
        axes[1].legend(frameon=True, fontsize=9, loc="upper left")
        fig.suptitle(f"External validation: {title}\nCELLxGENE mouse timelapse",
                     fontsize=14, fontweight="bold")
        fig.tight_layout()
        pair_output = output.with_name(f"{output.name}_{suffix}")
        fig.savefig(pair_output.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(pair_output.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)


def comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the directional contrasts used to interpret the validation."""
    values = summary.pivot(index="gene", columns="domain", values="t50")
    rows = []
    for gene, row in values.iterrows():
        rows.append({
            "gene": gene,
            "t50_brain": row.get("Brain", np.nan),
            "t50_drg": row.get("DRG", np.nan),
            "t50_sympathetic": row.get("Sympathetic nerve", np.nan),
            "delta_sympathetic_minus_brain": row.get("Sympathetic nerve", np.nan) - row.get("Brain", np.nan),
            "delta_sympathetic_minus_drg": row.get("Sympathetic nerve", np.nan) - row.get("DRG", np.nan),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pns", type=Path,
                        default=data_dir("real", "cellxgene_mouse_embryo_timelapse", "pns_neurons.h5ad",
                                         create=False))
    parser.add_argument("--cns", type=Path,
                        default=data_dir("real", "cellxgene_mouse_embryo_timelapse", "cns_neurons.h5ad",
                                         create=False))
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--min-cells-per-age", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--dynast-manifest", type=Path,
        default=results_dir(*DYNAST_MANIFEST, create=False),
        help="Manifest defining the Dynast biological ages shown in the plots.",
    )
    args = parser.parse_args()
    curves, summary = build_validation(
        args.pns, args.cns, n_boot=args.n_boot, seed=args.seed,
        min_cells_per_age=args.min_cells_per_age)
    dynast_ages = read_dynast_prediction_ages(args.dynast_manifest)
    plot_curves = select_plot_ages(curves, dynast_ages)
    out_dir = results_dir("04-mouse-embryo", "20260814c-cellxgene-neurotiming")
    curves.to_csv(out_dir / "external_neurotiming_curves.csv", index=False)
    plot_curves.to_csv(out_dir / "external_neurotiming_plot_curves.csv", index=False)
    summary.to_csv(out_dir / "external_neurotiming_summary.csv", index=False)
    comparison_table(summary).to_csv(out_dir / "external_neurotiming_comparisons.csv", index=False)
    plot_validation(plot_curves, summary, out_dir / "external_neurotiming", dynast_ages)
    metadata = {
        "source": "Qiu et al., Nature 2024",
        "doi": "10.1038/s41586-024-07069-w",
        "geo": "GSE228590",
        "cellxgene_collection": "45d5d2c3-bc28-4814-aed6-0bb6f0e11c82",
        "genes": list(GENES),
        "pns_cell_types": PNS_CELL_TYPES,
        "cns_cell_types": {key: sorted(value) for key, value in CNS_CELL_TYPES.items()},
        "label_columns": {"PNS": "cell_type", "CNS": CNS_CELL_TYPE_COLUMN},
        "plots": [
            "external_neurotiming_brain_sympathetic.png",
            "external_neurotiming_brain_sympathetic.svg",
            "external_neurotiming_drg_sympathetic.png",
            "external_neurotiming_drg_sympathetic.svg",
        ],
        "dynast_manifest": str(args.dynast_manifest),
        "dynast_prediction_ages": dynast_ages.tolist(),
        "plot_n_ages_by_domain": {
            domain: int(group["age"].nunique())
            for domain, group in plot_curves.groupby("domain")
        },
        "plot_vertical_lines": False,
        "bootstrap": "cell bootstrap within each age; fine-grained ages commonly have one embryo",
        "min_cells_per_age": args.min_cells_per_age,
    }
    (out_dir / "external_neurotiming_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(summary.to_string(index=False))
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
