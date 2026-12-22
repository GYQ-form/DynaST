"""AnnData loader for the SPAC-seq tumour time course.

The low-level file handling lives in :mod:`dynast.data.spac_seq`.  This module
adds the model-facing contract used by ``run_real``: one AnnData per day,
slice-local expression normalisation, selectable spatial domains, and a guide
label suitable for perturbation-stratified analyses.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy import ndimage

try:  # Keep import-time behaviour friendly for environments without AnnData.
    import anndata as ad
except Exception:  # pragma: no cover
    ad = None

from ..utils import data_dir
from .spac_seq import DAYS, SAMPLES, BIN_PITCH_UM, load_section


def _raw_root(raw_dir: str | Path | None) -> Path:
    if raw_dir is not None:
        root = Path(raw_dir)
    else:
        root = data_dir("real", "SPAC_seq_tumor", create=True)
    # download_spac_seq stores sections below ``raw``; accepting the parent is
    # convenient for callers and preserves the audit script's root convention.
    return root / "raw" if (root / "raw").is_dir() else root


def radial_depth(coords: np.ndarray, *, pitch_um: float = BIN_PITCH_UM) -> np.ndarray:
    """Return EDT depth in ``[0, 1]`` for a 2-D bin coordinate array.

    Coordinates are rasterised on the observed x/y grid (rather than assuming
    a circular tumour).  Morphological cleanup removes isolated bins and small
    internal holes before the Euclidean distance transform.
    """
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        return np.zeros(len(xy), dtype=np.float32)
    # Preserve missing grid columns/rows: rank-compressing unique coordinates
    # would falsely close large tissue gaps and inflate boundary distance.
    pitch = max(float(pitch_um), 1e-6)
    gx = np.rint(xy[:, 0] / pitch).astype(np.int64)
    gy = np.rint(xy[:, 1] / pitch).astype(np.int64)
    ix = gx - gx.min()
    iy = gy - gy.min()
    mask = np.zeros((int(iy.max()) + 1, int(ix.max()) + 1), dtype=bool)
    mask[iy, ix] = True
    if mask.size > 9:
        structure = ndimage.generate_binary_structure(2, 1)
        close_structure = ndimage.iterate_structure(structure, 3)
        mask = ndimage.binary_closing(mask, structure=close_structure)
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_opening(mask, structure=structure)
        # Never lose observed bins due to a conservative opening operation.
        mask[iy, ix] = True
    dist = ndimage.distance_transform_edt(mask)
    d = dist[iy, ix].astype(np.float32)
    mx = float(d.max()) if d.size else 0.0
    return d / mx if mx > 0 else np.zeros_like(d)


def _shell_ids(depth: np.ndarray, n_shells: int) -> np.ndarray:
    n = len(depth)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    n_shells = max(1, int(n_shells))
    # Rank-based bins guarantee coverage even when EDT values have ties.
    order = np.argsort(np.asarray(depth), kind="stable")
    out = np.empty(n, dtype=np.int32)
    out[order] = np.minimum((np.arange(n, dtype=np.int64) * n_shells) // n,
                            n_shells - 1).astype(np.int32)
    return out


def _dominant_guides(section, *, min_fraction: float = 0.5) -> np.ndarray:
    """Assign one guide per 100 um bin, or ``''`` when ambiguous/unassigned."""
    out = np.full(section.n_bins, "", dtype=object)
    if section.guide_counts is None or section.guides is None:
        return out
    bin100 = np.asarray(section.meta.get("bin100_id", np.full(section.n_bins, "", dtype=object)), dtype=object)
    if len(bin100) != section.n_bins:
        return out
    groups: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bin100):
        if str(b):
            groups[str(b)].append(i)
    for rows in groups.values():
        totals = np.asarray(section.guide_counts[rows].sum(axis=0)).ravel().astype(float)
        total = float(totals.sum())
        if total <= 0:
            continue
        j = int(np.argmax(totals))
        if float(totals[j]) / total >= float(min_fraction):
            out[np.asarray(rows, dtype=int)] = str(section.guides[j])
    return out


def _panel_indices(sections, genes: list[str], *, n_input_genes: int,
                   force_genes: list[str] | None) -> tuple[np.ndarray, list[str]]:
    """Small dependency-free marker/HVG panel selector."""
    n = len(genes)
    if n_input_genes is None or n_input_genes <= 0 or n_input_genes >= n:
        keep = np.arange(n, dtype=int)
    else:
        # Variance on slice-normalised pooled expression is a stable HVG proxy.
        n_obs = 0
        sums = np.zeros(n, dtype=np.float64)
        sumsq = np.zeros(n, dtype=np.float64)
        for sec in sections:
            lib = np.asarray(sec.counts.sum(axis=1)).ravel().astype(float)
            x = sp.diags(1e4 / np.maximum(lib, 1.0)) @ sec.counts
            x = x.tocsr().astype(np.float32)
            x.data = np.log1p(x.data)
            sums += np.asarray(x.sum(axis=0)).ravel()
            sumsq += np.asarray(x.power(2).sum(axis=0)).ravel()
            n_obs += x.shape[0]
        mean = sums / max(n_obs, 1)
        var = sumsq / max(n_obs, 1) - mean ** 2
        forced = [genes.index(g) for g in (force_genes or []) if g in genes]
        order = np.argsort(-var, kind="stable").tolist()
        selected = list(dict.fromkeys(forced + order))[: int(n_input_genes)]
        keep = np.asarray(selected, dtype=int)
    return keep, [str(genes[i]) for i in keep]


def load_spac_tumor(
    raw_dir: str | Path | None = None,
    *,
    domain_scheme: str = "shell",
    replicate: str = "both",
    n_shells: int = 10,
    min_cross_bins: int = 50,
    n_input_genes: int | None = 2000,
    max_cells_per_period: int | None = None,
    force_genes: list[str] | tuple[str, ...] | None = None,
    force_genes_file: str | Path | None = None,
    guide_stratified: bool = False,
    guide_floor: int = 800,
    guide_assignment: str = "dominant_100um",
    samples: tuple[str, ...] = SAMPLES,
    seed: int = 0,
    verbose: bool = False,
):
    """Load SPAC-seq tumour sections as ``(adatas, meta)``.

    ``replicate`` is ``both`` (default), ``rep1`` or ``rep2``.  The returned
    list is ordered Day4, Day7, Day10; replicates are concatenated within each
    day and retained in ``obs['replicate']`` for LORO analyses.
    """
    if ad is None:
        raise ImportError("anndata is required for load_spac_tumor")
    if domain_scheme not in {"global", "shell", "niche", "niche_shell"}:
        raise ValueError("domain_scheme must be global, shell, niche, or niche_shell")
    if guide_assignment not in {"dominant_100um", "20um_exclusive"}:
        raise ValueError("guide_assignment must be dominant_100um or 20um_exclusive")
    if replicate not in {"both", "rep1", "rep2"}:
        raise ValueError("replicate must be both, rep1, or rep2")
    # Accept the same comma/newline-friendly form used by run_real's CLI.
    requested_force = []
    if isinstance(force_genes, str):
        requested_force.extend(x.strip() for x in force_genes.replace("\n", ",").split(","))
    else:
        requested_force.extend(str(x).strip() for x in (force_genes or []))
    if force_genes_file is not None:
        requested_force.extend(
            x.strip() for x in Path(force_genes_file).read_text().replace("\n", ",").split(",")
        )
    requested_force = list(dict.fromkeys(x for x in requested_force if x))

    root = _raw_root(raw_dir)
    chosen = [s for s in samples if replicate == "both" or s.endswith("_" + replicate)]
    if not chosen:
        raise ValueError(f"no samples selected for replicate={replicate}")
    sections = [load_section(root, s, with_guides=True, with_labels=True) for s in chosen]
    guide_names = sorted(
        {str(guide) for section in sections
         for guide in (section.guides if section.guides is not None else ())},
        key=lambda guide: (guide != "sgnon-targeting", guide),
    )
    genes0 = [str(g) for g in sections[0].genes]
    gene_sets = [set(map(str, s.genes)) for s in sections]
    common = [g for g in genes0 if all(g in gs for gs in gene_sets)]
    if not common:
        raise ValueError("SPAC sections have no common genes")
    rng = np.random.default_rng(seed)
    # Align all sections to the common gene order before concatenation.
    panel_idx, panel_genes = _panel_indices(sections, common,
                                             n_input_genes=n_input_genes,
                                             force_genes=requested_force)
    common_pos = [{str(g): i for i, g in enumerate(s.genes)} for s in sections]

    by_day: dict[int, list] = {d: [] for d in DAYS}
    domain_labels: set[str] = set()
    sparse_cross: dict[str, bool] = {}
    for sec, pos in zip(sections, common_pos):
        day = int(sec.day)
        ci = np.asarray([pos[g] for g in common], dtype=int)[panel_idx]
        full_depth = radial_depth(sec.coords)
        depth_order = np.argsort(full_depth, kind="stable")
        full_depth_bin = np.zeros(len(full_depth), dtype=np.int8)
        if len(full_depth):
            full_depth_bin[depth_order] = np.minimum(
                (np.arange(len(full_depth)) * 10) // len(full_depth), 9)
        full_shell = _shell_ids(full_depth, n_shells)
        # Guide labels are defined on the full 20um grid first.  When capped
        # sampling is requested, optional stratification keeps sparse controls
        # (especially NTC at Day10) represented in every period.
        if guide_assignment == "20um_exclusive":
            # Keep only bins with exactly one guide detected directly in the
            # original 20 um guide matrix.  Multi-guide and empty bins remain
            # unlabeled and are excluded from guide-conditioned subsets.
            full_guide = sec.guide_assignment(min_umi=1)
        else:
            # Historical mode: assign each 20 um child the dominant guide of
            # its 100 um parent bin.
            full_guide = _dominant_guides(sec)
        row_idx = np.arange(sec.n_bins)
        if max_cells_per_period and max_cells_per_period > 0:
            n_rep = sum(int(s.day) == day for s in sections)
            cap = max(1, int(np.ceil(max_cells_per_period / n_rep)))
            if len(row_idx) > cap:
                if guide_stratified:
                    selected_parts = []
                    labels_present = [str(x) for x in np.unique(full_guide)
                                      if str(x)]
                    labels_present.sort(key=lambda x: (x != "sgnon-targeting", x))
                    # Reserve a floor for each represented guide whenever the
                    # cap permits; if not, prioritize NTC and then allocate
                    # remaining strata in deterministic order.
                    reserve = {}
                    remaining = cap
                    for label in labels_present:
                        n_label = int(np.sum(full_guide == label))
                        want = min(max(int(guide_floor), 0), n_label)
                        if label == "sgnon-targeting":
                            reserve[label] = min(want, remaining)
                        elif remaining > 0:
                            reserve[label] = min(want, remaining)
                        else:
                            reserve[label] = 0
                        remaining -= reserve[label]
                    for label in labels_present:
                        idx = np.flatnonzero(full_guide == label)
                        n_take = reserve.get(label, 0)
                        if n_take:
                            selected_parts.append(rng.choice(idx, size=n_take,
                                                              replace=False))
                    chosen = np.concatenate(selected_parts) if selected_parts else np.empty(0, dtype=int)
                    left = cap - len(chosen)
                    if left > 0:
                        available = np.setdiff1d(row_idx, chosen, assume_unique=False)
                        chosen = np.concatenate([chosen, rng.choice(available, size=left,
                                                                     replace=False)])
                    row_idx = np.sort(chosen)
                else:
                    row_idx = np.sort(rng.choice(row_idx, size=cap, replace=False))
        counts = sec.counts[row_idx][:, ci].tocsr()
        coords = np.asarray(sec.coords)[row_idx]
        depth = full_depth[row_idx]
        shell = full_shell[row_idx]
        niche = np.asarray(sec.niche, dtype=int)[row_idx]
        if domain_scheme == "global":
            # Treat the section as one undivided population. In particular,
            # do not inspect or filter niche labels, including unassigned bins.
            labels = np.full(len(niche), "global_0", dtype=object)
        elif domain_scheme == "shell":
            labels = np.asarray([f"shell_{x}" for x in shell], dtype=object)
        elif domain_scheme == "niche":
            labels = np.asarray([f"niche_{x}" for x in niche], dtype=object)
        else:
            raw = np.asarray([f"niche_{n}__shell_{s}" for n, s in zip(niche, shell)], dtype=object)
            counts_by = pd.Series(raw).value_counts().to_dict()
            labels = raw.copy()
            for i, lab in enumerate(raw):
                is_dense = int(counts_by[str(lab)]) >= int(min_cross_bins)
                sparse_cross[str(lab)] = not is_dense
                if not is_dense:
                    # Preserve presence instead of inserting an all-zero grid.
                    labels[i] = f"{lab}__sparse"
        guide = full_guide[row_idx]
        bin100 = np.asarray(sec.meta.get("bin100_id", np.full(sec.n_bins, "", dtype=object)),
                            dtype=object)[row_idx]
        cell_type = np.asarray(sec.cell_type, dtype=object)[row_idx]
        # Deciles are defined on the full physical section before any guide-
        # stratified sampling, so the matching strata are not sample-dependent.
        depth_bin = full_depth_bin[row_idx]
        full_lib = np.asarray(sec.counts.sum(axis=1)).ravel().astype(np.float64)
        lib = full_lib[row_idx]
        sf = np.clip(lib / (np.median(lib) + 1e-8), 1e-2, None).astype(np.float32)
        # Normalise each physical slice independently (before replicate merge).
        feat = (sp.diags(1e4 / np.maximum(lib, 1.0)) @ counts).tocsr().astype(np.float32)
        feat.data = np.log1p(feat.data)
        # A handful of raw transcriptome bins can lack a cluster annotation.
        # They cannot be assigned to a checkpoint niche and must not create a
        # spurious ``niche_-1`` domain in full uncapped loads.
        if domain_scheme in {"niche", "niche_shell"}:
            valid_niche = niche >= 0
            row_idx = row_idx[valid_niche]
            counts = counts[valid_niche]
            coords = coords[valid_niche]
            depth = depth[valid_niche]
            shell = shell[valid_niche]
            niche = niche[valid_niche]
            labels = labels[valid_niche]
            guide = guide[valid_niche]
            bin100 = bin100[valid_niche]
            cell_type = cell_type[valid_niche]
            depth_bin = depth_bin[valid_niche]
            lib = lib[valid_niche]
            sf = sf[valid_niche]
            feat = feat[valid_niche]
        n_rows = len(row_idx)
        obs = pd.DataFrame({
            "domain": labels,
            "time": np.full(n_rows, {4: 0.0, 7: 0.5, 10: 1.0}[day], dtype=np.float32),
            "time_idx": np.full(n_rows, {4: 0, 7: 1, 10: 2}[day], dtype=np.int32),
            "size_factor": sf,
            "replicate": np.full(n_rows, sec.replicate, dtype=object),
            "sample": np.full(n_rows, sec.sample, dtype=object),
            "guide": guide,
            "cell_type": cell_type,
            "bin100": bin100,
            "depth_bin": depth_bin,
            "radial_depth": depth.astype(np.float32),
        })
        a = ad.AnnData(X=counts.astype(np.float32), obs=obs)
        a.var_names = panel_genes
        a.obsm["feat"] = feat
        a.obsm["spatial"] = coords.astype(np.float32)
        by_day[day].append(a)
        domain_labels.update(map(str, labels))

    adatas = []
    # Use one vocabulary across days.  A local per-day remapping would make
    # domain id 0 mean different shells/niches at different time points.
    global_names = sorted(domain_labels)
    global_map = {name: i for i, name in enumerate(global_names)}
    for day in DAYS:
        parts = by_day[day]
        if not parts:
            continue
        if len(parts) == 1:
            a = parts[0]
        else:
            a = ad.concat(parts, axis=0, join="outer", merge="same", index_unique=None)
            a.X = sp.csr_matrix(a.X, dtype=np.float32)
        # Keep integer domain IDs for the model, with names in metadata.
        a.obs["domain"] = np.asarray(
            [global_map[str(x)] for x in a.obs["domain"].astype(str)],
            dtype=np.int32,
        )
        adatas.append(a)
    all_names = global_names
    meta = {
        "time_points": [0.0, 0.5, 1.0],
        "time_points_raw": [4.0, 7.0, 10.0],
        "period_names": ["Day4", "Day7", "Day10"],
        "domain_names": all_names,
        "n_domains": len(all_names),
        "genes": panel_genes,
        "domain_scheme": domain_scheme,
        "replicate": replicate,
        "n_shells": int(n_shells),
        "niche_shell_presence_mask": {k: bool(not v) for k, v in sparse_cross.items()},
        "guide_names": guide_names,
        "guide_assignment": guide_assignment,
    }
    if verbose:
        print(f"[load] SPAC tumour: days={len(adatas)} genes={len(panel_genes)} domains={len(all_names)}")
    return adatas, meta


__all__ = ["load_spac_tumor", "radial_depth"]
