import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from dynast.data.h5ad_io import write_adata
import dynast.scripts.filter_dense_predictions as filter_module
from dynast.cli.filter_dense_predictions import (
    filter_dense_predictions,
    parse_exclude_at,
    parse_exclude_before,
)


def _write_frame(path: Path, age: float):
    obs = pd.DataFrame({
        "source": pd.Categorical(["model", "model", "baseline", "truth"]),
        "domain": pd.Categorical([
            "Spinal cord", "Brain", "Spinal cord", "Spinal cord"]),
        "time_raw": age,
    }, index=["model_spinal", "model_brain", "baseline_spinal", "truth_spinal"])
    frame = ad.AnnData(
        X=np.arange(12, dtype=np.float32).reshape(4, 3), obs=obs)
    frame.var_names = ["g1", "g2", "g3"]
    frame.obsm["spatial"] = np.arange(12, dtype=np.float32).reshape(4, 3)
    write_adata(frame, path)


def test_filter_dense_predictions_is_preview_then_source_specific_apply(tmp_path: Path):
    early_path = tmp_path / "dense_t010.0.h5ad"
    boundary_path = tmp_path / "dense_t012.5.h5ad"
    _write_frame(early_path, 10.0)
    _write_frame(boundary_path, 12.5)
    manifest = {
        "time_unit": "embryonic_day",
        "times": [
            {"time_raw": 10.0, "path": str(early_path),
             "n_cells_by_source": {"model": 2, "baseline": 1, "truth": 1}},
            {"time_raw": 12.5, "path": str(boundary_path),
             "n_cells_by_source": {"model": 2, "baseline": 1, "truth": 1}},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rules = parse_exclude_before(["Spinal cord=12.5"])

    preview = filter_dense_predictions(tmp_path, rules)
    assert preview["total_removed"] == 1
    assert ad.read_h5ad(early_path).n_obs == 4

    result = filter_dense_predictions(tmp_path, rules, apply=True)
    assert result["total_removed"] == 1
    early = ad.read_h5ad(early_path)
    assert list(early.obs_names) == [
        "model_brain", "baseline_spinal", "truth_spinal"]
    assert ad.read_h5ad(boundary_path).n_obs == 4

    updated = json.loads((tmp_path / "manifest.json").read_text())
    assert updated["times"][0]["n_cells_by_source"] == {
        "baseline": 1, "model": 1, "truth": 1}
    assert updated["times"][1]["n_cells_by_source"]["model"] == 2
    assert updated["postprocess_filters"][0]["removed_cells"] == 1
    assert updated["postprocess_filters"][0]["comparison"] == (
        "time_raw < cutoff_age")

    repeated = filter_dense_predictions(tmp_path, rules, apply=True)
    assert repeated["total_removed"] == 0
    assert len(json.loads(
        (tmp_path / "manifest.json").read_text())["postprocess_filters"]) == 1


def test_filter_dense_predictions_supports_exact_ages(tmp_path: Path):
    ages = [13.0, 13.25, 15.0, 15.25, 15.5]
    paths = []
    for age in ages:
        path = tmp_path / f"dense_t{age}.h5ad"
        _write_frame(path, age)
        paths.append(path)
    manifest = {
        "time_unit": "embryonic_day",
        "times": [
            {"time_raw": age, "path": str(path),
             "n_cells_by_source": {"model": 2, "baseline": 1, "truth": 1}}
            for age, path in zip(ages, paths)
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    exact = parse_exclude_at([
        "E13=Spinal cord", "15=Spinal cord", "E15.25=Spinal cord"])

    result = filter_dense_predictions(
        tmp_path, exact_rules=exact, apply=True)

    assert result["total_removed"] == 3
    assert result["affected_frames"] == 3
    for age, path in zip(ages, paths):
        frame = ad.read_h5ad(path)
        expected = 3 if age in {13.0, 15.0, 15.25} else 4
        assert frame.n_obs == expected
    updated = json.loads((tmp_path / "manifest.json").read_text())
    record = updated["postprocess_filters"][0]
    assert record["type"] == "exclude_domain_at"
    assert [rule["time_raw"] for rule in record["exact_rules"]] == [
        13.0, 15.0, 15.25]
    affected = [
        row for row in updated["times"] if row["time_raw"] in {13.0, 15.0, 15.25}
    ]
    assert all(
        row["postprocess_filters"][0]["exact_rules"] == record["exact_rules"]
        for row in affected
    )


def test_filter_dense_predictions_updates_moved_manifest_paths(tmp_path: Path):
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    path = old_dir / "dense_t013.0.h5ad"
    _write_frame(path, 13.0)
    moved = new_dir / path.name
    path.rename(moved)
    manifest = {
        "time_unit": "embryonic_day",
        "times": [{"time_raw": 13.0, "path": str(path),
                    "n_cells_by_source": {"model": 2}}],
    }
    (new_dir / "manifest.json").write_text(json.dumps(manifest))

    filter_dense_predictions(
        new_dir, exact_rules=parse_exclude_at(["E13=Spinal cord"]), apply=True)

    updated = json.loads((new_dir / "manifest.json").read_text())
    assert updated["times"][0]["path"] == str(moved)
    assert ad.read_h5ad(moved).n_obs == 3


def test_filter_dense_predictions_rolls_back_partial_replacement(
        tmp_path: Path, monkeypatch):
    paths = []
    for age in (13.0, 15.0):
        path = tmp_path / f"dense_t{age}.h5ad"
        _write_frame(path, age)
        paths.append(path)
    manifest = {
        "time_unit": "embryonic_day",
        "times": [
            {"time_raw": age, "path": str(path),
             "n_cells_by_source": {"model": 2, "baseline": 1, "truth": 1}}
            for age, path in zip((13.0, 15.0), paths)
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    real_replace = filter_module.os.replace
    calls = 0

    def fail_during_second_frame(source, destination):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("injected replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr(filter_module.os, "replace", fail_during_second_frame)
    with pytest.raises(OSError, match="injected replacement failure"):
        filter_dense_predictions(
            tmp_path,
            exact_rules=parse_exclude_at([
                "E13=Spinal cord", "E15=Spinal cord"]),
            apply=True,
        )

    assert json.loads(manifest_path.read_text()) == manifest
    assert all(ad.read_h5ad(path).n_obs == 4 for path in paths)
    assert not list(tmp_path.glob(".*.h5ad"))
