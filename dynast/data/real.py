"""Real-data loader: drosophila 4D dataset -> the simulate_4d_st contract.

Produces a list of per-period AnnData objects whose fields match what the
simulator emits, so ``build_graph`` / training / evaluation run unchanged
(design §2). Coordinates come from the cross-period registration cache written
by ``align_drosophila`` (run that first); expression/counts/annotation come from
the raw h5ad.

Per-period AnnData:
  .X                  [N,G]   raw counts (decoder NB/ZINB target)
  .obsm['feat']       [N,G]   log1p-normalized features (encoder input)
  .obsm['spatial']    [N,3]   registered coordinates (common cross-period frame)
  .obs['domain']      int     merged-annotation -> global integer (time-consistent)
  .obs['time']        float   developmental time (hours, unequal axis)
  .obs['time_idx']    int     developmental order
  .obs['size_factor'] float   per-cell library size / global median

The HVG/gene set is the cross-period gene-symbol intersection, optionally
reduced to the top-``n_hvg`` highly variable genes; the SAME gene set is used
for both ``feat`` and ``X`` so the two stay column-aligned.
"""
from __future__ import annotations

import json

import numpy as np

try:
    import anndata as ad
    import scanpy as sc
    from scipy import sparse as sp
except Exception:  # pragma: no cover
    ad = None
    sc = None
    sp = None

from ..utils import data_dir
from .align_drosophila import PERIOD_FILES, PERIOD_TIME, _aligned_dir, _raw_dir


def _cache_dir():
    return data_dir("real", "drosophila", "processed", create=True)


def _build_cache(periods, verbose=True):
    """Read raw h5ads once, subset to the gene intersection, store sparse.

    Cached per period as ``<period>.npz`` (sparse counts + sparse normalized
    features + coords + merged annotation + full-library size) keyed by the
    gene intersection in ``intersection.json``. Skips work if the cache already
    covers the requested periods with a matching intersection.
    """
    cdir = _cache_dir()
    meta_fp = cdir / "intersection.json"
    if meta_fp.exists():
        cached = json.load(open(meta_fp))
        if set(cached["periods"]) >= set(periods):
            return cached["genes"]

    raw = _raw_dir()
    gene_sets = []
    per = {}
    for p in periods:
        a = ad.read_h5ad(raw / PERIOD_FILES[p])
        symbols = _gene_symbols(a)
        Xn = a.X
        Xn = sp.csr_matrix(Xn) if not sp.issparse(Xn) else Xn.tocsr()
        counts = a.layers["raw_counts"]
        counts = sp.csr_matrix(counts) if not sp.issparse(counts) else counts.tocsr()
        ann = a.obs["annotation"].astype(str).map(merge_annotation).to_numpy()
        per[p] = dict(symbols=symbols, Xn=Xn, counts=counts, ann=ann,
                      lib=np.asarray(counts.sum(1)).ravel().astype(np.float64))
        gene_sets.append(set(symbols.tolist()))
        if verbose:
            print(f"[cache] read {p:8s} N={Xn.shape[0]:6d} G={len(symbols)}")
    genes = sorted(set.intersection(*gene_sets))

    for p in periods:
        d = per[p]
        gmap = {s: i for i, s in enumerate(d["symbols"])}
        ci = np.array([gmap[g] for g in genes])
        coords = _read_aligned_coords(p)
        if coords.shape[0] != d["Xn"].shape[0]:
            raise ValueError(f"{p}: aligned coords N != expression N "
                             "(re-run alignment)")
        sp.save_npz(cdir / f"{p}_Xn.npz", d["Xn"][:, ci].tocsr())
        sp.save_npz(cdir / f"{p}_counts.npz", d["counts"][:, ci].tocsr())
        np.savez_compressed(cdir / f"{p}_meta.npz", coords=coords.astype(np.float32),
                            ann=d["ann"].astype(str), lib=d["lib"])
        if verbose:
            print(f"[cache] wrote {p}")
    json.dump({"periods": list(periods), "genes": genes}, open(meta_fp, "w"))
    return genes


def _load_cached_period(p):
    cdir = _cache_dir()
    Xn = sp.load_npz(cdir / f"{p}_Xn.npz")
    counts = sp.load_npz(cdir / f"{p}_counts.npz")
    m = np.load(cdir / f"{p}_meta.npz", allow_pickle=True)
    return dict(Xn=Xn, counts=counts, coords=m["coords"],
                ann=m["ann"].astype(str), lib=m["lib"])


def _gene_symbols(adata) -> np.ndarray:
    """Gene symbols as the column key (var index == geneID for this dataset)."""
    if "geneID" in adata.var:
        return adata.var["geneID"].astype(str).to_numpy()
    return adata.var_names.astype(str).to_numpy()


def load_drosophila(periods=None, *, n_hvg=2000, max_cells_per_period=None,
                    min_domain_cells=50, seed=0, use_cache=True,
                    normalize_time=True, gene_subset=None,
                    gene_strategy="hvg", n_input_genes=1000,
                    expr_prop_top=5000, expr_prop_min=0.10,
                    n_marker_genes=500, force_genes=None,
                    filter_common_domains=False,
                    normalize_coords=False,
                    align_domain_cells=False,
                    verbose=True):
    """Load the registered drosophila periods as the simulate_4d_st contract.

    Parameters
    ----------
    periods : list[str] | None
        Subset / order of developmental periods (default: all five in time
        order).
    n_hvg : int | None
        Reduce to the top-n highly variable genes (computed on the pooled
        normalized features over the gene intersection). None keeps the full
        intersection. Ignored when ``gene_subset`` is given.
    gene_subset : list[str] | None
        Explicit gene-symbol whitelist. When given, the gene set is restricted
        to exactly these symbols (in the order given, missing ones dropped),
        BYPASSING HVG selection. Used to feed the model a curated panel (e.g.
        the top-k genes by a prior run's per-gene metric).
    gene_strategy : {"hvg", "marker_hvg"}
        ``hvg`` is the legacy path. ``marker_hvg`` first restricts genes to the
        genes with nonzero-expression fraction > ``expr_prop_min``, then selects
        domain markers plus HVGs until ``n_input_genes`` genes are reached.
    force_genes : list[str] | None
        Gene symbols that should be included before marker/HVG fill whenever
        they are present in the cross-period gene intersection. Forced genes do
        not need to pass the expression-proportion candidate threshold.
    max_cells_per_period : int | None
        Random subsample cap per period (scale control; design §5). None keeps
        all cells.
    min_domain_cells : int
        Domains with fewer than this many cells (pooled over all periods) are
        dropped from the global vocabulary (sparse-domain guard, design §7).
    filter_common_domains : bool
        Keep only domains present in every requested period, then build a
        compact shared domain vocabulary from that intersection.
    normalize_coords : bool
        Normalize each period's coordinates independently to [0, 1]^C and store
        the original coordinate scaling in ``meta['spatial_scaling']``.
    align_domain_cells : bool
        Align cell counts per domain to the reference period (first period,
        typically E14-16h). Domains with more cells than the reference are
        downsampled; domains with fewer cells are kept unchanged.
    use_cache : bool
        Use / build the sparse processed cache (avoids re-reading the GB-scale
        dense h5ads on every call).
    normalize_time : bool
        Rescale the developmental hour axis (15..96) to [0, 1] while PRESERVING
        the unequal spacing. The raw hour span (~81 units) makes the adaptive
        Neural-ODE integrator take a huge number of steps and pushes the
        ``2^i*pi*t`` Fourier time features into a pathological range; the [0,1]
        axis matches the regime the model/integrator were tuned for on
        simulated data. ``meta['time_points_raw']`` keeps the original hours.

    Returns
    -------
    (adatas, meta) where adatas is a list aligned with ``periods`` and meta
    holds {'time_points', 'time_points_raw', 'domain_names', 'n_domains',
    'genes'}.
    """
    if ad is None or sc is None or sp is None:
        raise ImportError("anndata + scanpy + scipy are required for load_drosophila")
    periods = periods or list(PERIOD_FILES)
    rng = np.random.default_rng(seed)

    # ---- pass 1: read (cached) intersection-subset matrices + domain vocab ----
    if not use_cache:
        raise NotImplementedError("non-cached path removed; use_cache=True")
    genes = _build_cache(periods, verbose=verbose)
    cache = [_load_cached_period(p) for p in periods]
    dom_counts = {}
    for c in cache:
        u, cnt = np.unique(c["ann"], return_counts=True)
        for name, k in zip(u, cnt):
            dom_counts[name] = dom_counts.get(name, 0) + int(k)
    if verbose:
        print(f"[load] gene intersection: {len(genes)} genes")
    requested_force_genes = _dedupe_genes(force_genes)
    forced_genes_present = []
    forced_genes_missing = []

    # global domain vocabulary (drop sparse domains), sorted for determinism
    domain_filter = None
    if filter_common_domains:
        per_period_domains = [
            {str(d) for d in c["ann"].astype(str)}
            for c in cache
        ]
        domain_filter = set.intersection(*per_period_domains)
        if verbose:
            sizes = [len(s) for s in per_period_domains]
            print(f"[load] common domains: {len(domain_filter)} / {sizes} "
                  f"-> {sorted(domain_filter)}")
    domain_names = sorted([
        str(d) for d, n in dom_counts.items()
        if n >= min_domain_cells and (domain_filter is None or str(d) in domain_filter)
    ])
    if len(domain_names) == 0:
        raise ValueError("No domains remain after filtering")
    dom_to_int = {d: i for i, d in enumerate(domain_names)}
    n_domains = len(domain_names)
    if verbose:
        dropped = [d for d, n in dom_counts.items() if n < min_domain_cells]
        print(f"[load] {n_domains} domains: {domain_names}"
              + (f"  (dropped sparse: {dropped})" if dropped else ""))

    # ---- gene selection: explicit subset, marker+HVG panel, or legacy HVG ----
    keep_cols = np.arange(len(genes))
    if gene_subset is not None:
        gpos = {g: i for i, g in enumerate(genes)}
        keep_cols = np.array([gpos[g] for g in gene_subset if g in gpos])
        missing = [g for g in gene_subset if g not in gpos]
        genes = [genes[i] for i in keep_cols]
        if verbose:
            print(f"[load] gene_subset -> {len(genes)} genes"
                  + (f" ({len(missing)} requested not in intersection)"
                     if missing else ""))
        if len(genes) == 0:
            raise ValueError("gene_subset matched 0 genes in the intersection")
    elif gene_strategy == "marker_hvg":
        keep_cols, genes, forced_genes_present, forced_genes_missing = _select_marker_hvg_panel(
            cache, genes, domain_names, n_input_genes=n_input_genes,
            expr_prop_top=expr_prop_top, expr_prop_min=expr_prop_min,
            n_marker_genes=n_marker_genes, force_genes=requested_force_genes,
            verbose=verbose)
    elif n_hvg is not None and n_hvg < len(genes):
        pooled = sp.vstack([c["Xn"] for c in cache]).toarray()
        # pre-filter: keep only genes with >20% nonzero expression (avoid all-zero inputs)
        nonzero_frac = (pooled > 0).mean(0)  # [G]
        expressed_mask = nonzero_frac > 0.2
        if verbose:
            print(f"[load] pre-filter: {expressed_mask.sum()}/{len(genes)} genes "
                  f"with >20% nonzero expression")
        if expressed_mask.sum() == 0:
            raise ValueError("No genes pass the >20% nonzero threshold")
        # HVG selection from the expressed subset
        pooled_filtered = pooled[:, expressed_mask]
        genes_filtered = [genes[i] for i in np.where(expressed_mask)[0]]
        tmp = ad.AnnData(X=pooled_filtered.astype(np.float32))
        tmp.var_names = genes_filtered
        # if the expressed subset is smaller than n_hvg, take all of it
        n_hvg_actual = min(n_hvg, len(genes_filtered))
        sc.pp.highly_variable_genes(tmp, n_top_genes=n_hvg_actual, flavor="seurat")
        hvg_mask = tmp.var["highly_variable"].to_numpy()
        # map back to original gene indices
        expressed_idx = np.where(expressed_mask)[0]
        hvg_in_original = expressed_idx[hvg_mask]
        keep_cols = hvg_in_original
        genes = [genes[i] for i in keep_cols]
        if verbose:
            print(f"[load] HVG -> {len(genes)} genes (from expressed subset)")
    elif gene_strategy != "hvg":
        raise ValueError(f"unknown gene_strategy {gene_strategy}")

    # ---- developmental-time axis (preserve unequal spacing) ----
    raw_times = [float(PERIOD_TIME[p]) for p in periods]
    if normalize_time:
        t0, t1 = min(raw_times), max(raw_times)
        span = (t1 - t0) or 1.0
        times = [(t - t0) / span for t in raw_times]   # -> [0,1], unequal kept
    else:
        times = list(raw_times)

    # ---- pass 2: assemble per-period AnnData on the shared gene set ----
    adatas = []
    time_points = []
    for i, p in enumerate(periods):
        c = cache[i]
        Xn = c["Xn"][:, keep_cols].toarray()      # normalized -> feat
        counts = c["counts"][:, keep_cols].toarray()  # raw counts -> X
        ann = c["ann"]
        coords = c["coords"]

        # keep only cells whose (merged) domain is in the global vocabulary
        keep = np.array([d in dom_to_int for d in ann])
        idx = np.where(keep)[0]
        if max_cells_per_period is not None and idx.size > max_cells_per_period:
            idx = rng.choice(idx, size=max_cells_per_period, replace=False)
            idx.sort()
        Xn, counts = Xn[idx], counts[idx]
        ann, coords = ann[idx], coords[idx]
        dom_int = np.array([dom_to_int[d] for d in ann], dtype=int)

        # size factor: per-cell WHOLE-transcriptome total counts / global median
        # (full library, NOT the HVG subset — a cell can have ~0 counts within
        # the HVGs yet a normal total library, which must not give size 0).
        lib = c["lib"][idx]
        size_factor = (lib / (np.median(lib) + 1e-8)).astype(np.float32)
        size_factor = np.clip(size_factor, 1e-2, None)

        a = ad.AnnData(X=counts.astype(np.float32))
        a.var_names = genes
        a.obsm["feat"] = Xn.astype(np.float32)
        a.obsm["spatial"] = coords.astype(np.float32)
        a.obs["domain"] = dom_int
        a.obs["time"] = float(times[i])
        a.obs["time_idx"] = i
        a.obs["size_factor"] = size_factor
        a.obs["period"] = p
        adatas.append(a)
        time_points.append(float(times[i]))
        if verbose:
            print(f"[load] {p:8s} -> N={a.n_obs:6d} feat={Xn.shape[1]} "
                  f"t={times[i]:.3f} sf[{size_factor.min():.2f},{size_factor.max():.2f}]")

    spatial_scaling = None
    if normalize_coords:
        adatas, spatial_scaling = normalize_coordinates(adatas, verbose=verbose)

    # ---- domain cell count alignment ----
    # Keep coordinate normalization/scaling anchored to the full common-domain
    # slices, then downsample domains for the balanced training/eval variant.
    if align_domain_cells:
        adatas, domain_alignment = align_domain_cells_to_reference(
            adatas, reference_idx=0, seed=seed, verbose=verbose)
    else:
        domain_alignment = None

    meta = dict(time_points=time_points, time_points_raw=raw_times,
                period_names=[str(p) for p in periods],
                domain_names=domain_names, n_domains=n_domains, genes=genes,
                filter_common_domains=bool(filter_common_domains),
                normalize_coords=bool(normalize_coords),
                align_domain_cells=bool(align_domain_cells),
                force_genes=requested_force_genes,
                forced_genes_present=forced_genes_present,
                forced_genes_missing=forced_genes_missing)
    if domain_filter is not None:
        meta["common_domains"] = domain_names
    if spatial_scaling is not None:
        meta["spatial_scaling"] = spatial_scaling
    if domain_alignment is not None:
        meta["domain_alignment"] = domain_alignment
    return adatas, meta


def align_domain_cells_to_reference(adatas, *, reference_idx=0, seed=0,
                                    domain_key="domain", verbose=True):
    """Downsample each period/domain to the reference period's cell counts.

    Domains with fewer cells than the reference are kept as-is. The function
    returns copied AnnData objects plus a JSON-serializable before/after table
    for validation and experiment records.
    """
    rng = np.random.default_rng(seed)
    if not (0 <= reference_idx < len(adatas)):
        raise ValueError(f"reference_idx {reference_idx} out of range")
    ref = adatas[reference_idx]
    ref_domains, ref_counts = np.unique(ref.obs[domain_key].to_numpy(),
                                        return_counts=True)
    ref_count = {int(d): int(n) for d, n in zip(ref_domains, ref_counts)}

    aligned = []
    summary = []
    for i, a in enumerate(adatas):
        domains = a.obs[domain_key].to_numpy()
        keep_idx = []
        rows = []
        for d in sorted(np.unique(domains).tolist()):
            idx = np.where(domains == d)[0]
            before = int(idx.size)
            target = int(ref_count.get(int(d), before))
            if i != reference_idx and before > target:
                idx = rng.choice(idx, size=target, replace=False)
            after = int(idx.size)
            keep_idx.extend(idx.tolist())
            rows.append({
                "domain": int(d),
                "before": before,
                "reference": target,
                "after": after,
                "downsampled": bool(after < before),
            })
        keep_idx = np.asarray(keep_idx, dtype=int)
        keep_idx.sort()
        b = a[keep_idx].copy()
        aligned.append(b)
        period = str(a.obs["period"].iloc[0]) if "period" in a.obs else str(i)
        summary.append({
            "period_idx": int(i),
            "period": period,
            "n_before": int(a.n_obs),
            "n_after": int(b.n_obs),
            "domains": rows,
        })
        if verbose:
            changed = int(a.n_obs) - int(b.n_obs)
            print(f"[load] align_domain_cells {period:8s}: "
                  f"N {a.n_obs} -> {b.n_obs} (dropped {changed})")
    return aligned, summary


def normalize_coordinates(adatas, *, obsm_key="spatial", verbose=True):
    """Normalize each period's coordinates to [0, 1]^C.

    Returns a copied AnnData list and per-period scaling dictionaries. The
    scaling stores original-coordinate ``mins`` and ``ranges`` so evaluation can
    map predicted normalized coordinates back to the held-out period's scale.
    """
    out = []
    scaling = []
    for i, a in enumerate(adatas):
        coords = np.asarray(a.obsm[obsm_key], dtype=np.float32)
        mins = coords.min(axis=0).astype(np.float32)
        maxs = coords.max(axis=0).astype(np.float32)
        ranges = (maxs - mins).astype(np.float32)
        ranges = np.where(ranges > 0, ranges, 1.0).astype(np.float32)
        coords_norm = ((coords - mins) / ranges).astype(np.float32)
        b = a.copy()
        b.obsm[obsm_key] = coords_norm
        b.uns["spatial_scaling"] = {"mins": mins, "ranges": ranges}
        out.append(b)
        scaling.append({"mins": mins, "ranges": ranges})
        if verbose:
            lo = coords_norm.min(axis=0)
            hi = coords_norm.max(axis=0)
            period = str(a.obs["period"].iloc[0]) if "period" in a.obs else str(i)
            print(f"[load] normalize_coords {period:8s}: "
                  f"orig_min={np.round(mins, 3).tolist()} "
                  f"orig_range={np.round(ranges, 3).tolist()} "
                  f"norm_min={np.round(lo, 3).tolist()} "
                  f"norm_max={np.round(hi, 3).tolist()}")
    return out, scaling


def _dedupe_genes(genes):
    out = []
    seen = set()
    for g in genes or []:
        gg = str(g).strip()
        if not gg or gg in seen:
            continue
        out.append(gg)
        seen.add(gg)
    return out


def _select_marker_hvg_panel(cache, genes, domain_names, *, n_input_genes=1000,
                             expr_prop_top=5000, expr_prop_min=0.10,
                             n_marker_genes=500, force_genes=None,
                             verbose=True):
    """Select a fixed input panel from expression-proportion candidates.

    Candidate pool: genes with pooled nonzero-expression fraction > ``expr_prop_min``.
    Panel: domain markers (max inside-vs-outside log fold-change, with a per-domain
    seed list) plus HVGs on the same candidate pool, capped at ``n_input_genes``.
    """
    if ad is None or sc is None or sp is None:
        raise ImportError("anndata + scanpy + scipy are required")
    force_genes = _dedupe_genes(force_genes)
    gpos = {str(g): i for i, g in enumerate(genes)}
    forced_full_idx = []
    forced_present = []
    forced_missing = []
    for g in force_genes:
        if g in gpos:
            forced_full_idx.append(gpos[g])
            forced_present.append(g)
        else:
            forced_missing.append(g)

    pooled = sp.vstack([c["Xn"] for c in cache]).tocsr()
    ann = np.concatenate([c["ann"].astype(str) for c in cache])
    keep_cell = np.isin(ann, np.asarray(domain_names, dtype=str))
    pooled = pooled[keep_cell]
    ann = ann[keep_cell]

    nonzero_frac = np.asarray((pooled > 0).sum(axis=0)).ravel() / max(pooled.shape[0], 1)
    cand_idx = np.where(nonzero_frac > float(expr_prop_min))[0]
    if cand_idx.size == 0:
        n_cand = min(int(expr_prop_top), pooled.shape[1])
        cand_idx = np.argsort(-nonzero_frac)[:n_cand]
        cand_mode = f"top {n_cand}/{len(genes)} by nonzero-expression fraction"
    else:
        cand_mode = f"nonzero-expression fraction > {expr_prop_min:.2f}"
    n_cand = int(cand_idx.size)
    Xcand = pooled[:, cand_idx].tocsr()
    cand_genes = [genes[i] for i in cand_idx]
    if verbose:
        print(f"[load] marker_hvg candidates: {n_cand}/{len(genes)} genes by "
              f"{cand_mode}")

    eps = 1e-6
    marker_score = np.full(n_cand, -np.inf, dtype=np.float64)
    per_domain_top = []
    quota = max(1, int(np.ceil(max(n_marker_genes, 1) / max(len(domain_names), 1))))
    for d in domain_names:
        m_in = ann == d
        if m_in.sum() == 0 or (~m_in).sum() == 0:
            continue
        in_mean = np.asarray(Xcand[m_in].mean(axis=0)).ravel()
        out_mean = np.asarray(Xcand[~m_in].mean(axis=0)).ravel()
        score = np.log2((in_mean + eps) / (out_mean + eps))
        marker_score = np.maximum(marker_score, score)
        per_domain_top.extend(np.argsort(-score)[:quota].tolist())

    marker_order = []
    seen = set()
    for j in per_domain_top:
        if j not in seen:
            marker_order.append(j)
            seen.add(j)
    for j in np.argsort(-marker_score):
        if len(marker_order) >= n_marker_genes:
            break
        jj = int(j)
        if jj not in seen and np.isfinite(marker_score[jj]):
            marker_order.append(jj)
            seen.add(jj)
    forced_set = set(forced_full_idx)
    marker_order = [
        j for j in marker_order
        if int(cand_idx[int(j)]) not in forced_set
    ]
    marker_order = marker_order[:min(n_marker_genes, n_input_genes)]

    tmp = ad.AnnData(X=Xcand.astype(np.float32))
    tmp.var_names = cand_genes
    n_hvg_actual = min(max(n_input_genes - len(marker_order), 1), n_cand)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_hvg_actual, flavor="seurat")
    hvg_order = np.where(tmp.var["highly_variable"].to_numpy())[0].tolist()
    hvg_order.sort(key=lambda j: (-float(tmp.var["dispersions_norm"].iloc[j]), j))

    selected_full = []
    seen_full = set()
    for full_idx in forced_full_idx:
        if full_idx not in seen_full:
            selected_full.append(int(full_idx))
            seen_full.add(int(full_idx))
        if len(selected_full) >= n_input_genes:
            break

    selected = []
    seen = set()
    for block in (marker_order, hvg_order):
        for j in block:
            jj = int(j)
            full_idx = int(cand_idx[jj])
            if jj in seen or full_idx in seen_full:
                continue
            selected.append(jj)
            seen.add(jj)
            selected_full.append(full_idx)
            seen_full.add(full_idx)
            if len(selected_full) >= n_input_genes:
                break
        if len(selected_full) >= n_input_genes:
            break
    if len(selected_full) < min(n_input_genes, n_cand + len(forced_full_idx)):
        for j in np.argsort(-nonzero_frac[cand_idx]):
            jj = int(j)
            full_idx = int(cand_idx[jj])
            if jj not in seen and full_idx not in seen_full:
                selected.append(jj)
                seen.add(jj)
                selected_full.append(full_idx)
                seen_full.add(full_idx)
            if len(selected_full) >= n_input_genes:
                break

    keep_cols = np.asarray(selected_full, dtype=int)
    out_genes = [genes[i] for i in keep_cols]
    if verbose:
        if force_genes:
            print(f"[load] force_genes -> {len(forced_present)} present, "
                  f"{len(forced_missing)} missing")
        print(f"[load] marker_hvg -> {len(out_genes)} genes "
              f"({len(forced_present)} forced, {len(marker_order)} marker seeds, "
              f"{len([j for j in selected if j not in set(marker_order)])} HVG/fill)")
    return keep_cols, out_genes, forced_present, forced_missing


def merge_annotation(name: str) -> str:
    """Collapse composite annotation names to the primary tissue.

    Drosophila periods label some cells with composite names (e.g.
    ``hindgut/malpighian tubule``, ``epidermis/CNS``, ``foregut/garland
    cells``). Taking the token before the first ``/`` maps each to its primary
    tissue, giving one time-consistent domain vocabulary (design §2.2).
    """
    return name.split("/")[0].strip()


def _read_aligned_coords(period: str) -> np.ndarray:
    fp = _aligned_dir() / f"{period}.npz"
    if not fp.exists():
        raise FileNotFoundError(
            f"aligned coords for {period} missing ({fp}). Run "
            "`python -m dynast.data.align_drosophila` first.")
    return np.load(fp)["spatial"]
