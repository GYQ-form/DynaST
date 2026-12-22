from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from reproducibility.fig2_simulation.multiangle_viz import (
    _quantile_limits,
    _shared_timeseries_limits,
    _timeseries_coord_reference,
    _timeseries_expression,
    plot_timeseries_domains,
    plot_timeseries_gene,
)


def _sim_fixture():
    rng = np.random.default_rng(7)
    sim = {"time_points": np.arange(3, dtype=float)}
    domains = np.repeat(np.arange(2), 12)
    for ti in range(3):
        coords = rng.normal(size=(24, 3)).astype(np.float32)
        coords[:, 0] += ti * 0.4
        mu = np.exp(rng.normal(size=(24, 4))).astype(np.float32)
        counts = rng.poisson(mu).astype(np.float32)
        sim[f"coords_{ti}"] = coords
        sim[f"domain_{ti}"] = domains
        sim[f"mu_true_{ti}"] = mu
        sim[f"X_{ti}"] = counts
    return sim


def _assert_png(path: Path):
    assert path.exists()
    with Image.open(path) as image:
        assert image.size[0] > image.size[1]
        assert min(image.info.get("dpi", (0, 0))) >= 299


def test_timeseries_clean_observed_and_domains(tmp_path):
    sim = _sim_fixture()
    tids = [0, 1, 2]
    values = []
    for source in ("clean", "observed"):
        values.extend(_timeseries_expression(
            sim, tids, 1, source=source, target_sum=1e4).values())
    limits = _quantile_limits(values)

    clean = tmp_path / "clean.png"
    observed = tmp_path / "observed.png"
    domains = tmp_path / "domains.png"
    assert plot_timeseries_gene(sim, 1, clean, source="clean", limits=limits)
    assert plot_timeseries_gene(
        sim, 1, observed, source="observed", limits=limits)
    assert plot_timeseries_domains(sim, domains)

    for path in (clean, observed, domains):
        _assert_png(path)


def test_shared_timeseries_scale_uses_all_times_and_sources():
    sim = _sim_fixture()
    tids = [0, 1, 2]
    expected_values = []
    for source in ("clean", "observed"):
        expected_values.extend(_timeseries_expression(
            sim, tids, 1, source=source, target_sum=1e4).values())

    assert _shared_timeseries_limits(
        sim, 1, target_sum=1e4,
    ) == pytest.approx(_quantile_limits(expected_values))
    references = _timeseries_coord_reference(sim)
    assert len(references) == 3
    for ti, coords in enumerate(references):
        np.testing.assert_array_equal(coords, sim[f"coords_{ti}"])


def test_timeseries_expression_rejects_unknown_source():
    with pytest.raises(ValueError, match="unknown time-series source"):
        _timeseries_expression(
            _sim_fixture(), [0], 0, source="model", target_sum=1e4)
