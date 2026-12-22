"""MOSTA mouse embryo loader with backward time and sampled sparse caches."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

try:
    import anndata as ad
    from scipy import sparse as sp
except Exception:  # pragma: no cover
    ad = None
    sp = None

from dynast.utils import data_dir

from .align_mouse_embryo import (
    DEFAULT_EXCLUDED_FILES,
    STAGE_AGES,
    STAGES,
    aligned_dir,
    raw_dir,
    stage_files,
)
from .real import (
    _dedupe_genes,
    _select_marker_hvg_panel,
    align_domain_cells_to_reference,
)


def cache_dir(variant="backward") -> Path:
    """Return the mouse cache root for a named sampling/configuration variant."""
    return data_dir("real", "mouse_embryo", "processed", str(variant), create=True)


def _decode(values):
    return np.asarray([
        value.decode() if isinstance(value, bytes) else str(value)
        for value in values
    ], dtype=object)


def _read_categories(handle, key):
    group = handle["obs"]
    if "__categories" in group and key in group["__categories"]:
        return _decode(group["__categories"][key][:])
    dataset = group[key]
    reference = dataset.attrs.get("categories")
    return None if reference is None else _decode(handle[reference][:])


def _all_stage_path():
    return raw_dir() / "Mouse_embryo_all_stage.h5ad"


def e16_domain_vocabulary(include_cavity=False):
    with h5py.File(_all_stage_path(), "r") as handle:
        stages = _read_categories(handle, "timepoint")
        annotations = _read_categories(handle, "annotation")
        stage_codes = handle["obs/timepoint"][:]
        annotation_codes = handle["obs/annotation"][:]
    e16_code = int(np.where(stages == "E16.5")[0][0])
    present = np.unique(annotation_codes[stage_codes == e16_code])
    domains = set(annotations[present].tolist())
    if not include_cavity:
        domains.discard("Cavity")
    return sorted(domains)


def e16_domain_vocabulary_aligned(min_cells=50, include_cavity=False):
    """Build the E16.5 vocabulary from the aligned cells used for training."""
    payload = _aligned_payload("E16.5")
    annotations = payload["annotations"]
    names, counts = np.unique(annotations, return_counts=True)
    domains = [name for name, count in zip(names.tolist(), counts.tolist())
               if int(count) >= int(min_cells)]
    if not include_cavity:
        domains = [name for name in domains if name != "Cavity"]
    return sorted(domains)


def aligned_union_domain_vocabulary(min_cells=1, include_cavity=False):
    """Build a vocabulary from domains present across all aligned stages."""
    counts = {}
    for stage in STAGES:
        names, stage_counts = np.unique(
            _aligned_payload(stage)["annotations"], return_counts=True)
        for name, count in zip(names.tolist(), stage_counts.tolist()):
            counts[name] = counts.get(name, 0) + int(count)
    domains = [
        name for name, count in counts.items()
        if count >= int(min_cells) and (include_cavity or name != "Cavity")
    ]
    return sorted(domains)


def _aligned_payload(stage):
    path = aligned_dir() / f"{stage}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing aligned stage {path}; run "
            "`python -m dynast.data.align_mouse_embryo` first"
        )
    payload = np.load(path, allow_pickle=True)
    names = payload["annotation_names"].astype(str)
    annotations = names[payload["annotation_codes"].astype(int)]
    return {
        "coords": payload["spatial"].astype(np.float32),
        "annotations": annotations,
        "slice_index": payload["slice_index"].astype(int),
        "source_row": payload["source_row"].astype(int),
        "slice_names": payload["slice_names"].astype(str),
    }


def _stratified_sample(annotations, eligible, cap, rng):
    eligible = np.asarray(eligible, dtype=int)
    if cap is None or len(eligible) <= int(cap):
        return np.sort(eligible)
    cap = int(cap)
    selected = []
    present = sorted(set(annotations[eligible].tolist()))
    quota = max(1, cap // max(len(present), 1))
    for domain in present:
        candidates = eligible[annotations[eligible] == domain]
        take = min(len(candidates), quota)
        selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
    selected = np.asarray(sorted(set(selected)), dtype=int)
    if len(selected) < cap:
        remaining = np.setdiff1d(eligible, selected, assume_unique=False)
        extra = rng.choice(remaining, size=min(cap - len(selected), len(remaining)),
                           replace=False)
        selected = np.concatenate([selected, extra])
    elif len(selected) > cap:
        selected = rng.choice(selected, size=cap, replace=False)
    return np.sort(selected)


def _proportional_sample(annotations, eligible, cap, rng, floor=120):
    """Sample up to ``cap`` cells, preserving domain shares with a per-domain floor."""
    eligible = np.asarray(eligible, dtype=int)
    if cap is None or len(eligible) <= int(cap):
        return np.sort(eligible)
    cap = max(0, int(cap))
    if cap == 0 or len(eligible) == 0:
        return np.empty(0, dtype=int)
    domains, counts = np.unique(annotations[eligible], return_counts=True)
    n_domains = len(domains)
    # If the floor cannot fit, degrade to one-per-domain (then weighted fill).
    floor = max(0, int(floor))
    if floor * n_domains > cap:
        floor = cap // max(n_domains, 1)
    allocations = np.minimum(counts.astype(int), floor)
    # Ensure a non-empty domain gets a chance when cap permits it.
    if floor == 0 and cap >= n_domains:
        allocations = np.minimum(counts.astype(int), 1)
    if int(allocations.sum()) > cap:
        allocations[:] = 0
        order = np.argsort(-counts)
        for index in order[:cap]:
            allocations[index] = 1
    selected_parts = []
    for domain, amount in zip(domains, allocations):
        candidates = eligible[annotations[eligible] == domain]
        if amount:
            selected_parts.append(rng.choice(candidates, size=int(amount), replace=False))
    selected = (np.concatenate(selected_parts).astype(int)
                if selected_parts else np.empty(0, dtype=int))
    remaining_n = cap - len(selected)
    if remaining_n <= 0:
        return np.sort(selected[:cap])
    remaining = np.setdiff1d(eligible, selected, assume_unique=False)
    if len(remaining) == 0:
        return np.sort(selected)
    # Allocate the remainder by the original domain proportions using largest remainders.
    rem_domains, rem_counts = np.unique(annotations[remaining], return_counts=True)
    weights = counts.astype(float) / max(float(counts.sum()), 1.0)
    domain_weight = {domain: weight for domain, weight in zip(domains.tolist(), weights.tolist())}
    raw = np.asarray([remaining_n * domain_weight.get(domain, 0.0)
                      for domain in rem_domains], dtype=float)
    extra = np.floor(raw).astype(int)
    extra = np.minimum(extra, rem_counts)
    left = remaining_n - int(extra.sum())
    fractions = raw - np.floor(raw)
    while left > 0:
        available = np.where(extra < rem_counts)[0]
        if len(available) == 0:
            break
        order = available[np.argsort(-fractions[available])]
        progressed = False
        for index in order:
            if left <= 0:
                break
            if extra[index] < rem_counts[index]:
                extra[index] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    extra_parts = []
    for domain, amount in zip(rem_domains, extra):
        candidates = remaining[annotations[remaining] == domain]
        if amount:
            extra_parts.append(rng.choice(candidates, size=int(amount), replace=False))
    if extra_parts:
        selected = np.concatenate([selected, *extra_parts])
    if len(selected) < cap:
        remaining = np.setdiff1d(eligible, selected, assume_unique=False)
        if len(remaining):
            selected = np.concatenate([selected, rng.choice(
                remaining, size=min(cap - len(selected), len(remaining)), replace=False)])
    return np.sort(selected[:cap])


def _gene_names(handle):
    return _decode(handle["var/gene_short_name"][:]).astype(str)


def _used_slice_paths():
    paths = []
    for stage in STAGES:
        paths.extend(stage_files(stage, excluded_files=DEFAULT_EXCLUDED_FILES))
    return paths


def _common_genes():
    genes = None
    for path in _used_slice_paths():
        with h5py.File(path, "r") as handle:
            current = set(_gene_names(handle).tolist())
        genes = current if genes is None else genes & current
    with h5py.File(_all_stage_path(), "r") as handle:
        genes &= set(_gene_names(handle).tolist())
    return sorted(genes)


def _read_csr_rows(handle, group_key, rows, output_genes):
    group = handle[group_key]
    n_rows, n_vars = (int(value) for value in group.attrs["shape"])
    rows = np.asarray(rows, dtype=int)
    if np.any(rows < 0) or np.any(rows >= n_rows):
        raise IndexError(f"row outside {group_key} shape {(n_rows, n_vars)}")
    file_genes = _gene_names(handle)
    file_position = {gene: index for index, gene in enumerate(file_genes)}
    missing = [gene for gene in output_genes if gene not in file_position]
    if missing:
        raise ValueError(f"{len(missing)} requested genes absent, e.g. {missing[:5]}")
    column_map = np.full(n_vars, -1, dtype=np.int32)
    for output_index, gene in enumerate(output_genes):
        column_map[file_position[gene]] = output_index
    indptr = group["indptr"][:]
    data_parts = []
    row_parts = []
    column_parts = []
    for output_row, source_row in enumerate(rows):
        start, stop = int(indptr[source_row]), int(indptr[source_row + 1])
        indices = group["indices"][start:stop]
        mapped = column_map[indices]
        keep = mapped >= 0
        if not keep.any():
            continue
        values = group["data"][start:stop][keep].astype(np.float32)
        data_parts.append(values)
        row_parts.append(np.full(len(values), output_row, dtype=np.int32))
        column_parts.append(mapped[keep])
    if not data_parts:
        return sp.csr_matrix((len(rows), len(output_genes)), dtype=np.float32)
    matrix = sp.coo_matrix(
        (np.concatenate(data_parts),
         (np.concatenate(row_parts), np.concatenate(column_parts))),
        shape=(len(rows), len(output_genes)), dtype=np.float32,
    )
    return matrix.tocsr()


def _normalize_log1p(counts, target_sum=1e4):
    counts = counts.tocsr().astype(np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(float(target_sum), totals, out=np.zeros_like(totals),
                      where=totals > 0)
    normalized = sp.diags(scale) @ counts
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def _all_stage_panel_sample(common_genes, domain_names, cells_per_stage, seed,
                            sampling="quota", sample_floor=120):
    rng = np.random.default_rng(seed)
    cache = []
    with h5py.File(_all_stage_path(), "r") as handle:
        stages = _read_categories(handle, "timepoint")
        annotations = _read_categories(handle, "annotation")
        stage_codes = handle["obs/timepoint"][:]
        annotation_codes = handle["obs/annotation"][:]
        annotation_values = annotations[annotation_codes]
        for stage in STAGES:
            stage_code = int(np.where(stages == stage)[0][0])
            eligible = np.where(
                (stage_codes == stage_code)
                & np.isin(annotation_values, np.asarray(domain_names, dtype=object))
            )[0]
            sampler = (_proportional_sample if sampling == "proportional"
                       else _stratified_sample)
            selected = sampler(
                annotation_values, eligible, cells_per_stage, rng,
                floor=sample_floor) if sampling == "proportional" else sampler(
                    annotation_values, eligible, cells_per_stage, rng)
            counts = _read_csr_rows(
                handle, "layers/count", selected, common_genes)
            cache.append({
                "Xn": _normalize_log1p(counts),
                "ann": annotation_values[selected].astype(str),
            })
    return cache


def _select_panel(*, gene_strategy, n_input_genes, expr_prop_top,
                  expr_prop_min, n_marker_genes, force_genes, gene_subset,
                  panel_cells_per_stage, seed, verbose, domain_names=None,
                  sampling="quota", sample_floor=120):
    common_genes = _common_genes()
    domain_names = e16_domain_vocabulary() if domain_names is None else list(domain_names)
    if gene_subset is not None:
        requested = _dedupe_genes(gene_subset)
        genes = [gene for gene in requested if gene in set(common_genes)]
        missing = [gene for gene in requested if gene not in set(common_genes)]
        if not genes:
            raise ValueError("gene_subset matched no common mouse genes")
        return genes, [gene for gene in force_genes or [] if gene in genes], missing
    panel_cache = _all_stage_panel_sample(
        common_genes, domain_names, panel_cells_per_stage, seed,
        sampling=sampling, sample_floor=sample_floor)
    marker_count = n_marker_genes if gene_strategy == "marker_hvg" else 0
    _, genes, present, missing = _select_marker_hvg_panel(
        panel_cache, common_genes, domain_names,
        n_input_genes=n_input_genes,
        expr_prop_top=expr_prop_top,
        expr_prop_min=expr_prop_min,
        n_marker_genes=marker_count,
        force_genes=force_genes,
        verbose=verbose,
    )
    return genes, present, missing


def _cache_signature(**kwargs):
    return json.loads(json.dumps(kwargs, sort_keys=True))


def _stage_cache_paths(stage, variant="backward"):
    root = cache_dir(variant)
    return (
        root / f"{stage}_counts.npz",
        root / f"{stage}_feat.npz",
        root / f"{stage}_meta.npz",
    )


def _extract_stage_sample(stage, genes, domain_names, cap, seed, verbose,
                          sampling="quota", sample_floor=120,
                          cache_variant="backward"):
    rng = np.random.default_rng(seed + STAGES.index(stage))
    payload = _aligned_payload(stage)
    eligible = np.where(np.isin(
        payload["annotations"], np.asarray(domain_names, dtype=object)))[0]
    if sampling == "proportional":
        selected = _proportional_sample(
            payload["annotations"], eligible, cap, rng, floor=sample_floor)
    else:
        selected = _stratified_sample(payload["annotations"], eligible, cap, rng)
    matrices = []
    output_positions = []
    libraries = np.zeros(len(selected), dtype=np.float64)
    selected_slice = payload["slice_index"][selected]
    selected_source_row = payload["source_row"][selected]
    for slice_index, slice_name in enumerate(payload["slice_names"]):
        local_positions = np.where(selected_slice == slice_index)[0]
        if not len(local_positions):
            continue
        rows = selected_source_row[local_positions]
        path = raw_dir() / slice_name
        with h5py.File(path, "r") as handle:
            try:
                matrix = _read_csr_rows(
                    handle, "layers/count", rows, genes)
            except OSError as error:
                raise OSError(
                    f"{path.name}: raw-count block read failed for "
                    f"{len(rows)} sampled rows ({rows.min()}..{rows.max()})"
                ) from error
            matrices.append(matrix)
            libraries[local_positions] = handle["obs/total_counts"][rows]
        output_positions.append(local_positions)
    stacked = sp.vstack(matrices).tocsr()
    order = np.argsort(np.concatenate(output_positions))
    counts = stacked[order]
    feat = _normalize_log1p(counts)
    counts_path, feat_path, meta_path = _stage_cache_paths(stage, cache_variant)
    sp.save_npz(counts_path, counts)
    sp.save_npz(feat_path, feat)
    np.savez_compressed(
        meta_path,
        coords=payload["coords"][selected],
        ann=payload["annotations"][selected].astype(str),
        lib=libraries,
        slice_index=selected_slice.astype(np.uint8),
        source_row=selected_source_row.astype(np.int32),
        slice_names=payload["slice_names"].astype(object),
    )
    if verbose:
        print(f"[mouse-cache] {stage} N={len(selected):,} G={len(genes)}")


def _build_cache(*, genes, domain_names, cache_cells_per_period, seed,
                 panel_signature, verbose, domain_vocab="all_stage",
                 sampling="quota", sample_floor=120, include_cavity=False,
                 cache_variant="backward"):
    manifest_path = cache_dir(cache_variant) / "manifest.json"
    signature_fields = dict(
        genes=genes,
        domain_names=domain_names,
        cache_cells_per_period=int(cache_cells_per_period),
        seed=int(seed),
        excluded_files=sorted(DEFAULT_EXCLUDED_FILES),
    )
    if cache_variant != "backward":
        signature_fields.update(
            domain_vocab=str(domain_vocab),
            sampling=str(sampling),
            sample_floor=int(sample_floor),
            include_cavity=bool(include_cavity),
        )
    signature = _cache_signature(**signature_fields)
    if manifest_path.exists():
        existing = json.load(manifest_path.open())
        paths_exist = all(
            all(path.exists() for path in _stage_cache_paths(stage, cache_variant))
            for stage in STAGES
        )
        if existing.get("signature") == signature and paths_exist:
            if verbose:
                print(f"[mouse-cache] reuse {manifest_path}")
            return existing
    for stage in STAGES:
        _extract_stage_sample(
            stage, genes, domain_names, cache_cells_per_period, seed, verbose,
            sampling=sampling, sample_floor=sample_floor,
            cache_variant=cache_variant)
    manifest = {"signature": signature, "stages": STAGES}
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def _load_stage_cache(stage, variant="backward"):
    counts_path, feat_path, meta_path = _stage_cache_paths(stage, variant)
    meta = np.load(meta_path, allow_pickle=True)
    return {
        "counts": sp.load_npz(counts_path),
        "feat": sp.load_npz(feat_path),
        "coords": meta["coords"].astype(np.float32),
        "ann": meta["ann"].astype(str),
        "lib": meta["lib"].astype(np.float64),
        "slice_index": meta["slice_index"].astype(int),
        "source_row": meta["source_row"].astype(int),
        "slice_names": meta["slice_names"].astype(str),
    }


def _shared_isotropic_normalization(adatas, verbose=True):
    maximum = max(
        float(np.abs(np.asarray(adata.obsm["spatial"])).max())
        for adata in adatas
    )
    maximum = max(maximum, 1e-8)
    minimum = np.full(3, -maximum, dtype=np.float32)
    ranges = np.full(3, 2.0 * maximum, dtype=np.float32)
    output = []
    scaling = []
    for adata in adatas:
        copy = adata.copy()
        copy.obsm["spatial"] = (
            (np.asarray(adata.obsm["spatial"], dtype=np.float32) - minimum)
            / ranges
        ).astype(np.float32)
        copy.uns["spatial_scaling"] = {"mins": minimum, "ranges": ranges}
        output.append(copy)
        scaling.append({"mins": minimum, "ranges": ranges})
    if verbose:
        print(f"[mouse-load] shared isotropic coord scale max_abs={maximum:.4f}")
    return output, scaling


def load_mouse_embryo(
        periods=None, *, time_direction="backward", n_hvg=2000,
        max_cells_per_period=8000, min_domain_cells=50, seed=0,
        gene_subset=None, gene_strategy="marker_hvg", n_input_genes=2000,
        expr_prop_top=6000, expr_prop_min=0.10, n_marker_genes=800,
        force_genes=None, normalize_coords=False, align_domain_cells=False,
        cache_cells_per_period=None, panel_cells_per_stage=1000,
        domain_vocab="all_stage", sampling="quota", sample_floor=120,
        include_cavity=False, verbose=True, **_ignored):
    """Load sampled registered MOSTA volumes in forward ODE time.

    Backward mode orders stages E16.5 to E9.5 and maps age to
    ``tau=(16.5-age)/7``, so the ODE always integrates over an increasing
    normalized time axis while biological age decreases.
    """
    if ad is None or sp is None:
        raise ImportError("anndata and scipy are required")
    if time_direction not in {"backward", "forward"}:
        raise ValueError("time_direction must be 'backward' or 'forward'")
    if domain_vocab not in {"all_stage", "aligned_full", "aligned_union"}:
        raise ValueError(
            "domain_vocab must be 'all_stage', 'aligned_full', or 'aligned_union'")
    if sampling not in {"quota", "proportional"}:
        raise ValueError("sampling must be 'quota' or 'proportional'")
    periods = periods or (
        list(reversed(STAGES)) if time_direction == "backward" else list(STAGES)
    )
    force_genes = _dedupe_genes(force_genes)
    if domain_vocab == "aligned_full":
        domain_names = e16_domain_vocabulary_aligned(
            min_cells=min_domain_cells, include_cavity=include_cavity)
        panel_domain_names = domain_names
    elif domain_vocab == "aligned_union":
        domain_names = aligned_union_domain_vocabulary(
            min_cells=min_domain_cells, include_cavity=include_cavity)
        panel_domain_names = domain_names
    else:
        panel_domain_names = e16_domain_vocabulary(
            include_cavity=include_cavity)
        domain_names = panel_domain_names
        e16_annotations = _aligned_payload("E16.5")["annotations"]
        domain_names = [
            domain for domain in domain_names
            if int(np.sum(e16_annotations == domain)) >= int(min_domain_cells)
        ]
    if not domain_names:
        raise ValueError("no domains remain after min_domain_cells")
    panel_signature = {
        "gene_strategy": gene_strategy,
        "n_input_genes": int(n_input_genes),
        "expr_prop_top": int(expr_prop_top),
        "expr_prop_min": float(expr_prop_min),
        "n_marker_genes": int(n_marker_genes),
        "force_genes": force_genes,
        "gene_subset": _dedupe_genes(gene_subset),
        "panel_cells_per_stage": int(panel_cells_per_stage),
    }
    genes, forced_present, forced_missing = _select_panel(
        gene_strategy=gene_strategy,
        n_input_genes=n_input_genes,
        expr_prop_top=expr_prop_top,
        expr_prop_min=expr_prop_min,
        n_marker_genes=n_marker_genes,
        force_genes=force_genes,
        gene_subset=gene_subset,
        panel_cells_per_stage=panel_cells_per_stage,
        seed=seed,
        verbose=verbose,
        domain_names=panel_domain_names,
        sampling=sampling,
        sample_floor=sample_floor,
    )
    cache_cap = int(cache_cells_per_period or max_cells_per_period or 8000)
    legacy_cache = (
        time_direction == "backward" and domain_vocab == "all_stage"
        and sampling == "quota" and cache_cap == 8000 and not include_cavity)
    if legacy_cache:
        cache_variant = "backward"
    elif domain_vocab == "aligned_union":
        cavity = "_cavity" if include_cavity else ""
        cache_variant = (
            f"{time_direction}_union{cavity}_full{cache_cap // 1000}k")
    else:
        cavity = "_cavity" if include_cavity else ""
        cache_variant = (
            f"{time_direction}{cavity}_full{cache_cap // 1000}k")
    _build_cache(
        genes=genes,
        domain_names=domain_names,
        cache_cells_per_period=cache_cap,
        seed=seed,
        panel_signature=panel_signature,
        verbose=verbose,
        domain_vocab=domain_vocab,
        sampling=sampling,
        sample_floor=sample_floor,
        include_cavity=include_cavity,
        cache_variant=cache_variant,
    )
    cached = {stage: _load_stage_cache(stage, cache_variant) for stage in periods}
    all_libraries = np.concatenate([payload["lib"] for payload in cached.values()])
    global_library_median = float(np.median(all_libraries))
    rng = np.random.default_rng(seed)
    domain_to_int = {domain: index for index, domain in enumerate(domain_names)}
    ages = [STAGE_AGES[stage] for stage in periods]
    if time_direction == "backward":
        times = [(max(ages) - age) / (max(ages) - min(ages)) for age in ages]
    else:
        times = [(age - min(ages)) / (max(ages) - min(ages)) for age in ages]

    adatas = []
    domain_presence = []
    for time_index, (stage, time_value) in enumerate(zip(periods, times)):
        payload = cached[stage]
        eligible = np.arange(len(payload["ann"]))
        if sampling == "proportional":
            selected = _proportional_sample(
                payload["ann"], eligible, max_cells_per_period, rng,
                floor=sample_floor)
        else:
            selected = _stratified_sample(
                payload["ann"], eligible, max_cells_per_period, rng)
        annotations = payload["ann"][selected]
        domains = np.asarray([domain_to_int[name] for name in annotations], dtype=int)
        size_factor = np.clip(
            payload["lib"][selected] / max(global_library_median, 1e-8),
            1e-2, None).astype(np.float32)
        adata = ad.AnnData(X=payload["counts"][selected].astype(np.float32))
        adata.var_names = genes
        adata.obsm["feat"] = payload["feat"][selected].astype(np.float32)
        adata.obsm["spatial"] = payload["coords"][selected].astype(np.float32)
        adata.obs["domain"] = domains
        adata.obs["time"] = float(time_value)
        adata.obs["time_idx"] = int(time_index)
        adata.obs["size_factor"] = size_factor
        adata.obs["period"] = stage
        adata.obs["age"] = float(STAGE_AGES[stage])
        adata.obs["slice"] = [
            payload["slice_names"][index]
            for index in payload["slice_index"][selected]
        ]
        adata.obs["source_row"] = payload["source_row"][selected]
        adata.obs_names = [
            f"{stage}:{slice_name}:{row}"
            for slice_name, row in zip(
                adata.obs["slice"], adata.obs["source_row"])
        ]
        adatas.append(adata)
        present = sorted(set(annotations.tolist()))
        domain_presence.append([
            domain in present for domain in domain_names
        ])
        if verbose:
            print(
                f"[mouse-load] {stage} N={adata.n_obs:,} G={adata.n_vars} "
                f"domains={len(present)} tau={time_value:.3f} "
                f"sf=[{size_factor.min():.2f},{size_factor.max():.2f}]"
            )

    spatial_scaling = None
    if normalize_coords:
        adatas, spatial_scaling = _shared_isotropic_normalization(
            adatas, verbose=verbose)
    if align_domain_cells:
        adatas, domain_alignment = align_domain_cells_to_reference(
            adatas, reference_idx=0, seed=seed, verbose=verbose)
    else:
        domain_alignment = None
    meta = {
        "dataset": "mouse",
        "time_direction": time_direction,
        "time_unit": "embryonic_day",
        "time_points": [float(value) for value in times],
        "time_points_raw": [float(value) for value in ages],
        "period_names": periods,
        "domain_names": domain_names,
        "n_domains": len(domain_names),
        "domain_presence": domain_presence,
        "genes": genes,
        "force_genes": force_genes,
        "forced_genes_present": forced_present,
        "forced_genes_missing": forced_missing,
        "global_library_median": global_library_median,
        "normalize_coords": bool(normalize_coords),
        "align_domain_cells": bool(align_domain_cells),
        "cache_cells_per_period": cache_cap,
        "cache_variant": cache_variant,
        "domain_vocab": domain_vocab,
        "include_cavity": bool(include_cavity),
        "sampling": sampling,
        "sample_floor": int(sample_floor),
        "panel_cells_per_stage": int(panel_cells_per_stage),
        "excluded_files": sorted(DEFAULT_EXCLUDED_FILES),
    }
    if spatial_scaling is not None:
        meta["spatial_scaling"] = spatial_scaling
    if domain_alignment is not None:
        meta["domain_alignment"] = domain_alignment
    return adatas, meta
