"""Remove selected source/domain cells from dense prediction H5AD files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np

from dynast.analysis.temporal_dynamics import dense_time_value
from dynast.data.h5ad_io import SOURCE_OBS_KEY, write_adata


def parse_exclude_before(values):
    rules = []
    for value in values or []:
        domain, separator, cutoff = str(value).rpartition("=")
        if not separator or not domain.strip() or not cutoff.strip():
            raise ValueError(
                "exclude-before rules must use DOMAIN=EMBRYONIC_AGE")
        try:
            cutoff_age = float(cutoff)
        except ValueError as exc:
            raise ValueError(f"invalid exclusion cutoff: {cutoff!r}") from exc
        rules.append((domain.strip(), cutoff_age))
    if not rules:
        raise ValueError("at least one exclude-before rule is required")
    return rules


def parse_exclude_at(values):
    rules = []
    for value in values or []:
        age, separator, domain = str(value).partition("=")
        if not separator or not age.strip() or not domain.strip():
            raise ValueError("exclude-at rules must use EMBRYONIC_AGE=DOMAIN")
        age = age.strip()
        if age.upper().startswith("E"):
            age = age[1:]
        try:
            age = float(age)
        except ValueError as exc:
            raise ValueError(f"invalid exact exclusion age: {age!r}") from exc
        rules.append((age, domain.strip()))
    if not rules:
        raise ValueError("at least one exclude-at rule is required")
    return rules


def _resolve_dense_path(value, dense_dir):
    path = Path(value)
    candidate = Path(dense_dir) / path.name
    if candidate.exists():
        return candidate
    if path.exists():
        return path
    return Path(dense_dir) / path


def _source_counts(values):
    labels, counts = np.unique(np.asarray(values).astype(str), return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts)}


def _exclusion_mask(sources, domains, age, source, rules, exact_rules=None):
    sources = np.asarray(sources).astype(str)
    domains = np.asarray(domains).astype(str)
    excluded = np.zeros(len(sources), dtype=bool)
    for domain, cutoff_age in rules:
        if float(age) < float(cutoff_age):
            excluded |= (sources == str(source)) & (domains == str(domain))
    for target_age, domain in exact_rules or []:
        if np.isclose(float(age), float(target_age), rtol=0.0, atol=1e-8):
            excluded |= (sources == str(source)) & (domains == str(domain))
    return excluded


def _temporary_h5ad_path(path):
    descriptor, value = tempfile.mkstemp(
        prefix=f".{path.stem}.filtering-", suffix=".h5ad", dir=path.parent)
    os.close(descriptor)
    temporary = Path(value)
    temporary.unlink()
    return temporary


def filter_dense_predictions(dense_dir, rules=None, *, exact_rules=None,
                             source="model", apply=False):
    """Filter dense frames and atomically replace them when ``apply`` is true."""
    dense_dir = Path(dense_dir)
    manifest_path = dense_dir / "manifest.json"
    with manifest_path.open() as handle:
        manifest = json.load(handle)

    rules = [(str(domain), float(cutoff)) for domain, cutoff in (rules or [])]
    exact_rules = [
        (float(age), str(domain)) for age, domain in (exact_rules or [])]
    if not rules and not exact_rules:
        raise ValueError("at least one exclusion rule is required")
    staged = []
    backups = []
    replaced = []
    frame_summaries = []
    manifest_temp = None
    try:
        for row in manifest["times"]:
            age = float(dense_time_value(row))
            path = _resolve_dense_path(row["path"], dense_dir)
            frame = ad.read_h5ad(path, backed="r")
            try:
                sources = frame.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
                domains = frame.obs["domain"].astype(str).to_numpy()
                n_obs = int(frame.n_obs)
            finally:
                frame.file.close()
            excluded = _exclusion_mask(
                sources, domains, age, source, rules, exact_rules)
            before_counts = _source_counts(sources)
            after_counts = _source_counts(sources[~excluded])
            for label in before_counts:
                after_counts.setdefault(label, 0)
            removed = int(excluded.sum())
            frame_summary = {
                "time_raw": age,
                "path": str(path),
                "removed_cells": removed,
                "n_cells_before": n_obs,
                "n_cells_after": int(n_obs - removed),
                "n_cells_by_source_before": before_counts,
                "n_cells_by_source_after": after_counts,
            }
            frame_summaries.append(frame_summary)

            if apply and removed:
                frame = ad.read_h5ad(path)
                filtered = frame[~excluded].copy()
                temporary = _temporary_h5ad_path(path)
                try:
                    write_adata(filtered, temporary)
                    check = ad.read_h5ad(temporary, backed="r")
                    try:
                        if int(check.n_obs) != int(filtered.n_obs):
                            raise RuntimeError(
                                f"filtered H5AD validation failed for {path}")
                    finally:
                        check.file.close()
                except Exception:
                    temporary.unlink(missing_ok=True)
                    raise
                staged.append((temporary, path))

        total_removed = int(sum(row["removed_cells"] for row in frame_summaries))
        affected_frames = int(sum(row["removed_cells"] > 0 for row in frame_summaries))
        if apply and total_removed:
            applied_at = datetime.now(timezone.utc).isoformat()
            filter_type = (
                "exclude_domain_before" if rules and not exact_rules else
                "exclude_domain_at" if exact_rules and not rules else
                "exclude_domain_rules")
            filter_record = {
                "type": filter_type,
                "source": str(source),
                "rules": [
                    {"domain": domain, "cutoff_age": cutoff}
                    for domain, cutoff in rules
                ],
                "exact_rules": [
                    {"time_raw": age, "domain": domain}
                    for age, domain in exact_rules
                ],
                "comparison": (
                    "time_raw < cutoff_age" if rules and not exact_rules else
                    "time_raw equals requested age" if exact_rules and not rules else
                    "cutoff and exact-age rules"),
                "removed_cells": total_removed,
                "affected_frames": affected_frames,
                "applied_at": applied_at,
                "shell_clip_note": (
                    "shell_clip remains the pre-filter inference diagnostic"
                ),
            }
            manifest.setdefault("postprocess_filters", []).append(filter_record)
            summaries_by_age = {
                float(item["time_raw"]): item for item in frame_summaries
            }
            for row in manifest["times"]:
                item = summaries_by_age[float(dense_time_value(row))]
                # Keep moved result directories self-contained for downstream
                # readers; the resolved file is the authoritative path.
                row["path"] = item["path"]
                if not item["removed_cells"]:
                    continue
                row["n_cells_by_source"] = item["n_cells_by_source_after"]
                row.setdefault("postprocess_filters", []).append({
                    "source": str(source),
                    "rules": filter_record["rules"],
                    "exact_rules": filter_record["exact_rules"],
                    "removed_cells": item["removed_cells"],
                    "n_cells_before": item["n_cells_before"],
                    "n_cells_after": item["n_cells_after"],
                    "applied_at": applied_at,
                })

            manifest_temp = manifest_path.with_name(".manifest.filtering.json")
            with manifest_temp.open("w") as handle:
                json.dump(manifest, handle, indent=2)
                handle.write("\n")
            for temporary, path in staged:
                backup = _temporary_h5ad_path(path)
                os.replace(path, backup)
                backups.append((backup, path))
                os.replace(temporary, path)
                replaced.append(path)
            os.replace(manifest_temp, manifest_path)
            for backup, _path in backups:
                backup.unlink(missing_ok=True)
            backups.clear()

        return {
            "dense_dir": str(dense_dir),
            "source": str(source),
            "rules": [
                {"domain": domain, "cutoff_age": cutoff}
                for domain, cutoff in rules
            ],
            "exact_rules": [
                {"time_raw": age, "domain": domain}
                for age, domain in exact_rules
            ],
            "apply": bool(apply),
            "total_removed": total_removed,
            "affected_frames": affected_frames,
            "frames": frame_summaries,
        }
    finally:
        if backups:
            for path in replaced:
                path.unlink(missing_ok=True)
            for backup, path in reversed(backups):
                if backup.exists():
                    os.replace(backup, path)
        for temporary, _path in staged:
            temporary.unlink(missing_ok=True)
        if manifest_temp is not None:
            manifest_temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-dir", required=True)
    parser.add_argument(
        "--exclude-before", action="append", default=[],
        metavar="DOMAIN=AGE",
        help="remove matching source/domain cells when time_raw is below AGE")
    parser.add_argument(
        "--exclude-at", action="append", default=[], metavar="AGE=DOMAIN",
        help="remove matching source/domain cells at one exact raw age")
    parser.add_argument("--source", default="model")
    parser.add_argument(
        "--apply", action="store_true",
        help="replace H5AD files and manifest; default is a read-only preview")
    parser.add_argument("--summary", default=None)
    args = parser.parse_args()

    before_rules = (
        parse_exclude_before(args.exclude_before) if args.exclude_before else [])
    exact_rules = parse_exclude_at(args.exclude_at) if args.exclude_at else []
    result = filter_dense_predictions(
        args.dense_dir, before_rules, exact_rules=exact_rules,
        source=args.source, apply=args.apply)
    payload = json.dumps(result, indent=2)
    if args.summary:
        path = Path(args.summary)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
