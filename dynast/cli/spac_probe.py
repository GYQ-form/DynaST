"""Model-independent three-point probe for the SPAC-seq tumour data.

This script deliberately does not use DynaST.  It scores gene sets after
slice-local library-size normalisation and summarises Day4/7/10 trajectories
over radial shells and cross-day-stable niches.  The built-in sets are marker
sets assembled for this probe; they are not the NMF programs from the paper.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr

from dynast.data.spac_seq import DAYS, SAMPLES, load_section
from dynast.data.spac_tumor import radial_depth
from dynast.utils import data_dir, results_dir


BUILTIN_PROGRAM_SOURCE = "builtin_marker_set_not_paper_nmf"
BUILTIN_PROGRAMS = {
    "IFN_signaling": [
        "Stat1", "Stat2", "Irf7", "Isg15", "Ifit1", "Ifit2", "Ifit3",
        "Oas1a", "Oas1b", "Mx1", "Mx2",
    ],
    "antigen_presentation": [
        "B2m", "H2-K1", "H2-D1", "H2-Aa", "H2-Ab1", "Cd74", "Tap1",
        "Tap2", "Psmb8", "Psmb9",
    ],
    "tumor_core_markers": [
        "Krt8", "Krt18", "Epcam", "Mki67", "Myc", "Hif1a",
    ],
    "ROS_oxidative_stress": [
        "Hmox1", "Nqo1", "Gclc", "Gclm", "Txnrd1", "Sod2", "Atf4",
    ],
}


def classify_three_point_shape(
    values: np.ndarray | list[float], *, flat_rel_tol: float = 0.05,
) -> str:
    """Classify a finite three-point curve without fitting a model.

    ``flat_rel_tol`` is relative to the largest absolute score.  Curves not
    called flat are classified only by the signs of the two observed changes.
    """
    y = np.asarray(values, dtype=float)
    if y.shape != (3,) or not np.isfinite(y).all():
        return "insufficient"
    scale = max(float(np.max(np.abs(y))), np.finfo(float).eps)
    if float(np.ptp(y)) <= float(flat_rel_tol) * scale:
        return "flat"
    d1, d2 = float(y[1] - y[0]), float(y[2] - y[1])
    if d1 >= 0.0 and d2 >= 0.0:
        return "monotonic_increase"
    if d1 <= 0.0 and d2 <= 0.0:
        return "monotonic_decrease"
    if d1 > 0.0 and d2 < 0.0:
        return "nonmonotonic_peak"
    return "nonmonotonic_valley"


def quadratic_vertex(
    days: np.ndarray | list[float], values: np.ndarray | list[float],
) -> float:
    """Return the vertex of the unique quadratic through three points."""
    x = np.asarray(days, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.shape != (3,) or y.shape != (3,) or not np.isfinite(x).all() \
            or not np.isfinite(y).all() or len(np.unique(x)) != 3:
        return math.nan
    a, b, _ = np.polyfit(x, y, 2)
    if abs(float(a)) <= np.finfo(float).eps:
        return math.nan
    return float(-b / (2.0 * a))


def assign_quantile_shells(depth: np.ndarray, n_shells: int) -> np.ndarray:
    """Assign equal-bin-count shells, ordered edge (0) to core."""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 1:
        raise ValueError("depth must be one-dimensional")
    if n_shells < 1:
        raise ValueError("n_shells must be positive")
    order = np.argsort(depth, kind="stable")
    shell = np.empty(len(depth), dtype=np.int32)
    shell[order] = np.minimum(
        np.arange(len(depth), dtype=np.int64) * n_shells // max(len(depth), 1),
        n_shells - 1,
    )
    return shell


def load_programs(path: str | Path | None) -> tuple[dict[str, dict[str, float]], str]:
    """Read ``program,gene[,weight]`` CSV/TSV or return built-in markers."""
    if path is None:
        programs = {p: {g: 1.0 for g in genes}
                    for p, genes in BUILTIN_PROGRAMS.items()}
        return programs, BUILTIN_PROGRAM_SOURCE
    path = Path(path)
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    table = pd.read_csv(path, sep=sep)
    required = {"program", "gene"}
    if not required.issubset(table.columns):
        raise ValueError(f"{path} must contain columns: program, gene[, weight]")
    if "weight" not in table:
        table["weight"] = 1.0
    table = table.dropna(subset=["program", "gene", "weight"])
    if table.empty:
        raise ValueError(f"no program genes found in {path}")
    programs: dict[str, dict[str, float]] = {}
    for row in table.itertuples(index=False):
        program, gene, weight = str(row.program), str(row.gene), float(row.weight)
        programs.setdefault(program, {})[gene] = weight
    return programs, f"user_file:{path.name}"


def score_programs(
    counts: sp.spmatrix,
    genes: np.ndarray | list[str],
    programs: dict[str, dict[str, float]],
    *,
    target_sum: float = 1e4,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Score programs from slice-local ``log1p(normalize_total)`` expression."""
    gene_pos = {str(g): i for i, g in enumerate(genes)}
    union = list(dict.fromkeys(
        gene for weights in programs.values() for gene in weights if gene in gene_pos
    ))
    found = {p: [g for g in weights if g in gene_pos]
             for p, weights in programs.items()}
    if not union:
        return {p: np.full(counts.shape[0], np.nan) for p in programs}, found
    idx = np.asarray([gene_pos[g] for g in union], dtype=int)
    x = counts[:, idx].tocsr().astype(np.float64)
    library = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    x = x.multiply((float(target_sum) / np.maximum(library, 1.0))[:, None]).tocsr()
    x.data = np.log1p(x.data)
    union_pos = {g: i for i, g in enumerate(union)}
    scores: dict[str, np.ndarray] = {}
    for program, weights in programs.items():
        present = found[program]
        if not present:
            scores[program] = np.full(counts.shape[0], np.nan)
            continue
        cols = np.asarray([union_pos[g] for g in present], dtype=int)
        w = np.asarray([weights[g] for g in present], dtype=float)
        denom = float(np.abs(w).sum())
        if denom <= 0:
            raise ValueError(f"program {program!r} has zero total absolute weight")
        scores[program] = np.asarray(x[:, cols] @ w).ravel() / denom
    return scores, found


def niche_stability(sections, threshold: float = 0.8) -> pd.DataFrame:
    """Measure niche identity from background-adjusted cell-type enrichment.

    This matches the preceding SPAC-seq audit: within each day, niche counts
    are pooled across replicates, while the day background is the equal-weight
    mean of the two section-wide compositions.  Correlations are computed on
    log2 niche/background enrichment profiles, removing global composition
    drift before asking whether a niche retained its identity.
    """
    cell_types = sorted({str(c) for sec in sections for c in sec.cell_type if str(c)})
    niches = sorted({int(n) for sec in sections for n in sec.niche if int(n) >= 0})
    profiles: dict[tuple[int, int], np.ndarray] = {}
    for day in DAYS:
        day_sections = [s for s in sections if int(s.day) == day]
        section_compositions = []
        for sec in day_sections:
            counts = Counter(str(c) for c in sec.cell_type if str(c))
            vec = np.asarray([counts.get(c, 0) for c in cell_types], dtype=float)
            section_compositions.append(vec / vec.sum() if vec.sum() else vec)
        background = np.mean(section_compositions, axis=0)
        for niche in niches:
            counts = Counter(
                str(c) for sec in day_sections for c in sec.cell_type[sec.niche == niche]
                if str(c)
            )
            vec = np.asarray([counts.get(c, 0) for c in cell_types], dtype=float)
            composition = vec / vec.sum() if vec.sum() else vec
            profiles[(day, niche)] = np.log2(
                np.maximum(composition, 1e-12) / np.maximum(background, 1e-12)
            )

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        if not a.any() or not b.any() or np.std(a) == 0 or np.std(b) == 0:
            return math.nan
        return float(pearsonr(a, b).statistic)

    rows = []
    for niche in niches:
        r47 = corr(profiles[(4, niche)], profiles[(7, niche)])
        r710 = corr(profiles[(7, niche)], profiles[(10, niche)])
        r410 = corr(profiles[(4, niche)], profiles[(10, niche)])
        rows.append({
            "niche": niche,
            "r_4_7": r47,
            "r_7_10": r710,
            "r_4_10": r410,
            "stable_threshold": float(threshold),
            "is_stable": bool(np.isfinite(r710) and r710 >= threshold),
        })
    return pd.DataFrame(rows)


def aggregate_probe(
    sections,
    programs: dict[str, dict[str, float]],
    *,
    program_source: str,
    n_shells: int = 10,
    stable_niche_threshold: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the domain x program x day mean-score table."""
    stability = niche_stability(sections, stable_niche_threshold)
    stable = set(stability.loc[stability["is_stable"], "niche"].astype(int))
    accum: dict[tuple[str, int, str, int], dict[str, float | set]] = {}
    requested = {p: len(g) for p, g in programs.items()}
    found_across: dict[str, set[str]] = {p: set() for p in programs}
    for sec in sections:
        depth = radial_depth(sec.coords)
        shell = assign_quantile_shells(depth, n_shells)
        scores, found = score_programs(sec.counts, sec.genes, programs)
        for p, genes in found.items():
            found_across[p].update(genes)
        domains = [("shell", i, shell == i) for i in range(n_shells)]
        domains += [("stable_niche", i, sec.niche == i) for i in sorted(stable)]
        for scheme, domain_id, mask in domains:
            n = int(mask.sum())
            if n == 0:
                continue
            for program, score in scores.items():
                key = (scheme, int(domain_id), program, int(sec.day))
                state = accum.setdefault(key, {
                    "score_sum": 0.0, "depth_sum": 0.0, "n_bins": 0,
                    "samples": set(),
                })
                state["score_sum"] += float(np.nansum(score[mask]))
                state["depth_sum"] += float(np.sum(depth[mask]))
                state["n_bins"] += n
                state["samples"].add(str(sec.sample))
    rows = []
    for (scheme, domain_id, program, day), state in sorted(accum.items()):
        n = int(state["n_bins"])
        rows.append({
            "domain_scheme": scheme,
            "domain_id": domain_id,
            "domain_label": f"{scheme}_{domain_id}",
            "program": program,
            "day": day,
            "mean_score": float(state["score_sum"]) / n,
            "mean_depth": float(state["depth_sum"]) / n,
            "n_bins": n,
            "n_sections": len(state["samples"]),
            "program_source": program_source,
            "n_genes_requested": requested[program],
            "n_genes_found": len(found_across[program]),
            "genes_found": ";".join(sorted(found_across[program])),
        })
    return pd.DataFrame(rows), stability


def shape_table(probe: pd.DataFrame, *, flat_rel_tol: float = 0.05) -> pd.DataFrame:
    """Convert the long probe table into one classified row per trajectory."""
    rows = []
    group_cols = ["domain_scheme", "domain_id", "domain_label", "program"]
    for keys, group in probe.groupby(group_cols, sort=True):
        by_day = group.set_index("day")
        values = np.asarray([
            by_day.at[d, "mean_score"] if d in by_day.index else np.nan for d in DAYS
        ], dtype=float)
        shape = classify_three_point_shape(values, flat_rel_tol=flat_rel_tol)
        vertex = (quadratic_vertex(DAYS, values)
                  if shape in {"nonmonotonic_peak", "nonmonotonic_valley"}
                  else math.nan)
        rows.append({
            **dict(zip(group_cols, keys)),
            "day4_score": values[0],
            "day7_score": values[1],
            "day10_score": values[2],
            "shape": shape,
            "quadratic_vertex_day": vertex,
            "vertex_in_observed_range": bool(np.isfinite(vertex) and 4 <= vertex <= 10),
            "flat_rel_tol": float(flat_rel_tol),
            "program_source": str(group["program_source"].iloc[0]),
        })
    return pd.DataFrame(rows)


def shell_drop_tables(probe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return shell-wise Day7->10 drops and their depth trends."""
    shell = probe.loc[probe["domain_scheme"] == "shell"].copy()
    rows = []
    for (domain_id, program), group in shell.groupby(["domain_id", "program"]):
        by_day = group.set_index("day")
        if 7 not in by_day.index or 10 not in by_day.index:
            continue
        s7, s10 = float(by_day.at[7, "mean_score"]), float(by_day.at[10, "mean_score"])
        n7, n10 = int(by_day.at[7, "n_bins"]), int(by_day.at[10, "n_bins"])
        d7, d10 = float(by_day.at[7, "mean_depth"]), float(by_day.at[10, "mean_depth"])
        rows.append({
            "shell": int(domain_id),
            "program": program,
            "mean_depth": (d7 * n7 + d10 * n10) / max(n7 + n10, 1),
            "day7_score": s7,
            "day10_score": s10,
            "drop_day7_to_day10": s7 - s10,
            "relative_drop_day7_to_day10": (s7 - s10) / max(abs(s7), 1e-12),
        })
    drops = pd.DataFrame(rows)
    trends = []
    for program, group in drops.groupby("program", sort=True):
        x = group["mean_depth"].to_numpy(float)
        y = group["drop_day7_to_day10"].to_numpy(float)
        rho, pvalue = spearmanr(x, y) if len(group) >= 3 else (math.nan, math.nan)
        slope = float(np.polyfit(x, y, 1)[0]) if len(group) >= 2 else math.nan
        trends.append({
            "program": program,
            "n_shells": len(group),
            "spearman_rho": float(rho),
            "spearman_pvalue": float(pvalue),
            "linear_slope": slope,
            "trend_direction": ("increases_with_depth" if slope > 0 else
                                "decreases_with_depth" if slope < 0 else "flat"),
        })
    return drops, pd.DataFrame(trends)


def plot_shell_drops(drops: pd.DataFrame, trends: pd.DataFrame, path: Path) -> None:
    programs = sorted(drops["program"].unique())
    ncols = min(2, max(1, len(programs)))
    nrows = int(math.ceil(len(programs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.2 * nrows),
                             squeeze=False)
    trends_by = trends.set_index("program") if not trends.empty else pd.DataFrame()
    for ax, program in zip(axes.ravel(), programs):
        group = drops.loc[drops["program"] == program].sort_values("mean_depth")
        ax.scatter(group["mean_depth"], group["drop_day7_to_day10"], s=42,
                   color="#2166ac")
        ax.plot(group["mean_depth"], group["drop_day7_to_day10"], lw=1.2,
                color="#6f6f6f")
        ax.axhline(0, color="black", lw=0.8, alpha=0.55)
        rho = trends_by.at[program, "spearman_rho"] if program in trends_by.index else math.nan
        ax.set_title(f"{program}\nSpearman rho={rho:.2f}")
        ax.set_xlabel("Mean normalized radial depth (edge to core)")
        ax.set_ylabel("Day7 - Day10 program score")
    for ax in axes.ravel()[len(programs):]:
        ax.set_visible(False)
    fig.suptitle("SPAC-seq model-independent shell probe", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_radial_depth_qc(sections, out: Path) -> None:
    """Write one spatial EDT-depth map per physical section."""
    qc_dir = out / "radial_depth_qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    for sec in sections:
        depth = radial_depth(sec.coords)
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        points = ax.scatter(sec.coords[:, 0], sec.coords[:, 1], c=depth,
                            s=0.25, cmap="viridis", rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{sec.sample}: EDT radial depth")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(points, ax=ax, label="Normalized depth (edge to core)")
        fig.tight_layout()
        fig.savefig(qc_dir / f"{sec.sample}_radial_depth.png", dpi=180)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", "--data_dir", dest="data_path", default=None,
                    help="SPAC_seq_tumor directory (default: project data/real)")
    ap.add_argument("--out-dir", "--out_dir", dest="out_path", default=None)
    ap.add_argument("--programs-file", default=None,
                    help="CSV/TSV with program,gene[,weight] columns")
    ap.add_argument("--n-shells", type=int, default=10)
    ap.add_argument("--stable-niche-threshold", type=float, default=0.8)
    ap.add_argument("--flat-rel-tol", type=float, default=0.05)
    args = ap.parse_args()

    root = Path(args.data_path) if args.data_path else data_dir(
        "real", "SPAC_seq_tumor", create=False)
    raw = root / "raw" if (root / "raw").is_dir() else root
    out = Path(args.out_path) if args.out_path else results_dir(
        "05-spac-seq", "20260806a-spac-seq-dynast-biology", "model_independent_probe")
    out.mkdir(parents=True, exist_ok=True)
    programs, source = load_programs(args.programs_file)
    print(f"[programs] source={source}; n={len(programs)}", flush=True)
    sections = []
    for sample in SAMPLES:
        print(f"[load] {sample}", flush=True)
        sections.append(load_section(raw, sample, with_guides=False, with_labels=True))
    probe, stability = aggregate_probe(
        sections, programs, program_source=source, n_shells=args.n_shells,
        stable_niche_threshold=args.stable_niche_threshold,
    )
    shapes = shape_table(probe, flat_rel_tol=args.flat_rel_tol)
    drops, trends = shell_drop_tables(probe)
    probe.to_csv(out / "probe_domain_program_3pt.csv", index=False)
    shapes.to_csv(out / "probe_shape_classification.csv", index=False)
    stability.to_csv(out / "probe_stable_niches.csv", index=False)
    drops.to_csv(out / "probe_shell_day7_day10_drop.csv", index=False)
    trends.to_csv(out / "probe_shell_drop_trend.csv", index=False)
    plot_shell_drops(drops, trends, out / "probe_shell_drop_vs_depth.png")
    plot_radial_depth_qc(sections, out)
    print("\n=== shape counts ===")
    print(shapes.groupby(["domain_scheme", "shape"]).size().to_string())
    print("\n=== shell Day7->10 drop trends ===")
    print(trends.to_string(index=False))
    print(f"\noutputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
