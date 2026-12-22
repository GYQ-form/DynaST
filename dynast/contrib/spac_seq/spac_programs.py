"""Sparse non-negative matrix factorization (NMF) program discovery and marker alignment for SPAC-seq."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import MiniBatchNMF

from dynast.data.spac_seq import SAMPLES, load_section
from dynast.utils import data_dir, results_dir


PAPER_LABEL_MARKERS = {
    "IFN_signaling": ["Stat1", "Stat2", "Irf1", "Irf7", "Isg15", "Ifit1",
                      "Ifit2", "Ifit3", "Oas1a", "Mx1", "Mx2", "Cxcl9", "Cxcl10"],
    "antigen_presentation": ["B2m", "H2-K1", "H2-D1", "H2-Aa", "H2-Ab1",
                             "H2-Eb1", "Cd74", "Tap1", "Tap2", "Psmb8", "Psmb9"],
    "fibrosis_ECM": ["Col1a1", "Col1a2", "Col3a1", "Fn1", "Sparc", "Timp1",
                     "Timp2", "Mmp2", "Mmp9", "Postn", "Acta2", "Tagln"],
    "necrosis_hypoxia": ["Hif1a", "Vegfa", "Bnip3", "Bnip3l", "Slc2a1", "Ldha",
                         "Lgals3", "Spp1", "Anxa1", "Hmgb1"],
    "tumor_core": ["Epcam", "Krt8", "Krt18", "Krt19", "Krt14", "Krt5", "Krt17",
                   "Mki67", "Top2a", "Pcna", "Myc"],
    "ROS_oxidative_stress": ["Hmox1", "Nqo1", "Gclc", "Gclm", "Txnrd1", "Sod2",
                             "Gpx1", "Gpx4", "Atf4", "Cybb"],
}


def align_components(loadings: np.ndarray, genes: list[str], min_score: float = 0.55):
    """Align NMF loading components one-to-one against canonical immune and stromal marker gene sets.

    Parameters
    ----------
    loadings : numpy.ndarray
        Non-negative component-by-gene loading matrix of shape ``(K, G)``.
    genes : list[str]
        Ordered gene symbols of length ``G`` corresponding to columns of ``loadings``.
    min_score : float, default=0.55
        Minimum marker-loading percentile score required to accept a confident biological label.

    Returns
    -------
    list[dict[str, Any]]
        Assignment records containing component index, matched program label,
        percentile alignment score, and detected marker genes.
    """
    gpos = {g: i for i, g in enumerate(genes)}
    labels = list(PAPER_LABEL_MARKERS)
    score = np.zeros((loadings.shape[0], len(labels)), dtype=float)
    found = {}
    for j, label in enumerate(labels):
        idx = [gpos[g] for g in PAPER_LABEL_MARKERS[label] if g in gpos]
        found[label] = idx
        for k in range(loadings.shape[0]):
            order = np.argsort(np.argsort(loadings[k], kind="stable"), kind="stable")
            pct = (order + 1) / max(len(genes), 1)
            score[k, j] = float(np.mean(pct[idx])) if idx else 0.0
    rows, cols = linear_sum_assignment(-score)
    out = []
    for k, j in zip(rows, cols):
        label = labels[j]
        marker_genes = [genes[i] for i in found[label]]
        out.append({
            "component": int(k), "paper_label": label,
            "alignment_score": float(score[k, j]),
            "n_markers_found": len(marker_genes),
            "markers_found": ";".join(marker_genes),
            "aligned": bool(score[k, j] >= min_score and len(marker_genes) >= 3),
        })
    return pd.DataFrame(out).sort_values("component"), score


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cells-per-section", type=int, default=5000)
    ap.add_argument("--n-components", type=int, default=6)
    ap.add_argument("--top-genes", type=int, default=50)
    ap.add_argument("--min-detection", type=float, default=0.005)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--min-alignment-score", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=20260806)
    args = ap.parse_args()

    root = Path(args.data_dir) if args.data_dir else data_dir("real", "SPAC_seq_tumor")
    raw = root / "raw" if (root / "raw").is_dir() else root
    out = Path(args.out_dir) if args.out_dir else results_dir(
        "05-spac-seq", "20260806a-spac-seq-dynast-biology", "programs")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    matrices = []
    genes = None
    sample_rows = []
    for sample in SAMPLES:
        print(f"[load] {sample}", flush=True)
        sec = load_section(raw, sample, with_guides=False, with_labels=False)
        current = list(map(str, sec.genes))
        if genes is None:
            genes = current
        elif current != genes:
            raise ValueError(f"gene order differs in {sample}")
        n = min(int(args.cells_per_section), sec.n_bins)
        idx = np.sort(rng.choice(sec.n_bins, size=n, replace=False))
        lib = np.asarray(sec.counts.sum(axis=1)).ravel().astype(float)[idx]
        x = sec.counts[idx].tocsr().astype(np.float32)
        x = (sp.diags(1e4 / np.maximum(lib, 1.0)) @ x).tocsr()
        x.data = np.log1p(x.data)
        matrices.append(x)
        sample_rows.extend([sample] * n)
    X = sp.vstack(matrices, format="csr")
    detect = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    keep = detect >= float(args.min_detection)
    if int(keep.sum()) < args.n_components:
        raise ValueError("too few detected genes for NMF")
    X = X[:, keep]
    kept_genes = [g for g, k in zip(genes, keep) if k]
    print(f"[fit] cells={X.shape[0]} genes={X.shape[1]} k={args.n_components}", flush=True)
    model = MiniBatchNMF(
        n_components=args.n_components, init="nndsvda", random_state=args.seed,
        batch_size=args.batch_size, max_iter=args.max_iter, beta_loss="frobenius",
        transform_max_iter=args.max_iter,
    )
    scores = model.fit_transform(X)
    H = np.asarray(model.components_, dtype=float)
    alignment, raw_alignment = align_components(
        H, kept_genes, min_score=args.min_alignment_score)

    load_rows, top_rows, program_rows = [], [], []
    component_label = dict(zip(alignment.component, alignment.paper_label))
    aligned_map = dict(zip(alignment.component, alignment.aligned))
    for k in range(H.shape[0]):
        order = np.argsort(-H[k], kind="stable")
        label = component_label[k]
        for rank, j in enumerate(order, 1):
            load_rows.append({"component": k, "paper_label": label,
                              "gene": kept_genes[j], "loading": H[k, j], "rank": rank})
            if rank <= args.top_genes:
                top_rows.append(load_rows[-1])
                if aligned_map[k]:
                    program_rows.append({"program": label, "gene": kept_genes[j],
                                         "weight": H[k, j]})
    pd.DataFrame(load_rows).to_csv(out / "program_loadings.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out / "program_top_genes.csv", index=False)
    pd.DataFrame(program_rows).to_csv(out / "programs_aligned.csv", index=False)
    alignment.to_csv(out / "program_alignment.csv", index=False)
    pd.DataFrame(scores, columns=[f"component_{k}" for k in range(H.shape[0])]).assign(
        sample=sample_rows).to_csv(out / "sampled_bin_scores.csv", index=False)
    force = list(dict.fromkeys(
        [r["gene"] for r in program_rows]
        + [g for markers in PAPER_LABEL_MARKERS.values() for g in markers if g in set(genes)]
        + ["Cd44", "Zc3h12a", "Cxcl16", "Ifng"]
    ))
    (out / "program_force_genes.txt").write_text("\n".join(force) + "\n")
    meta = {
        "program_source": "de_novo_minibatch_nmf_aligned_to_paper_marker_labels",
        "official_loadings_found": False,
        "n_cells": int(X.shape[0]), "n_genes": int(X.shape[1]),
        "n_components": int(args.n_components), "seed": int(args.seed),
        "reconstruction_err": float(model.reconstruction_err_),
        "n_aligned": int(alignment.aligned.sum()),
        "alignment_score_matrix": raw_alignment.tolist(),
    }
    (out / "program_meta.json").write_text(json.dumps(meta, indent=2))
    print(alignment.to_string(index=False))
    print(f"outputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
