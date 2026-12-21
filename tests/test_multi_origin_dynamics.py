import numpy as np
import h5py
import pytest
import torch

from dynast.data import real_mouse
from dynast.models import ExpressionDecoder
from dynast.models.dynamics import LatentODEFunc, integrate
from dynast.models.flow import VelocityFieldODE, integrate_coords, make_pcw_position
from dynast.cli.dense_inference import (
    _load_mouse_origin_source,
    _decode_expected_batched,
    _nearest_observed_indices,
    _parse_origin_source_cells,
)
from dynast.train.train_dynamics import _local_origin_targets


def test_local_origins_target_both_adjacent_observations():
    assert _local_origin_targets([0, 1, 2, 3]) == {
        0: [1],
        1: [0, 2],
        2: [1, 3],
        3: [2],
    }


def test_nearest_origin_uses_explicit_later_age_tie_break():
    observed = [16.5, 15.5, 14.5]
    targets = [16.25, 16.0, 15.75, 15.5]

    later = _nearest_observed_indices(observed, targets, tie_break="later")
    earlier = _nearest_observed_indices(observed, targets, tie_break="earlier")

    assert later.tolist() == [0, 0, 1, 1]
    assert earlier.tolist() == [0, 1, 1, 1]


def test_origin_source_cell_overrides_parse_repeated_and_comma_values():
    assert _parse_origin_source_cells(["E16.5=300000,E15.5=100000"]) == {
        "E16.5": 300000,
        "E15.5": 100000,
    }
    with pytest.raises(ValueError, match="positive"):
        _parse_origin_source_cells("E16.5=0")
    with pytest.raises(ValueError, match="duplicate"):
        _parse_origin_source_cells(["E16.5=3", "E16.5=4"])


def test_mouse_origin_override_loads_raw_geometry_domains_and_library_size(
        tmp_path, monkeypatch):
    annotations = np.asarray(
        ["Brain", "Heart", "Cavity", "Brain", "Heart", "Brain"],
        dtype=object)
    payload = {
        "coords": np.arange(18, dtype=np.float32).reshape(6, 3),
        "annotations": annotations,
        "slice_index": np.asarray([0, 0, 0, 1, 1, 1]),
        "source_row": np.asarray([0, 1, 2, 0, 1, 2]),
        "slice_names": np.asarray(["slice0.h5", "slice1.h5"], dtype=object),
    }
    for name, values in (("slice0.h5", [10, 20, 30]),
                         ("slice1.h5", [40, 50, 60])):
        with h5py.File(tmp_path / name, "w") as handle:
            handle.create_dataset("obs/total_counts", data=values)
    monkeypatch.setattr(real_mouse, "_aligned_payload", lambda stage: payload)
    monkeypatch.setattr(real_mouse, "raw_dir", lambda: tmp_path)
    meta = {
        "domain_names": ["Brain", "Heart"],
        "period_names": ["E16.5"],
        "normalize_coords": True,
        "spatial_scaling": [{"mins": [-1, -1, -1], "ranges": [2, 2, 2]}],
        "global_library_median": 20.0,
    }
    source = _load_mouse_origin_source(
        "E16.5", 4, meta=meta,
        loader_args={"sampling": "proportional", "sample_floor": 1},
        device="cpu", seed=0)

    eligible = np.flatnonzero(np.isin(annotations, ["Brain", "Heart"]))
    selected = real_mouse._proportional_sample(
        annotations, eligible, 4,
        np.random.default_rng(real_mouse.STAGES.index("E16.5")), floor=1)
    raw_coords = payload["coords"][selected]
    raw_libraries = np.asarray([10, 20, 30, 40, 50, 60])[selected]
    assert len(source.trajectory_ids) == 4
    assert set(source.domain.tolist()) == {0, 1}
    np.testing.assert_allclose(source.coords.numpy(), (raw_coords + 1.0) / 2.0)
    np.testing.assert_allclose(
        source.size_factor.numpy().ravel(), raw_libraries / 20.0)
    assert source.trajectory_ids.tolist() == [
        f"E16.5:{payload['slice_names'][payload['slice_index'][index]]}:"
        f"{payload['source_row'][index]}"
        for index in selected
    ]


def test_batched_dense_decode_matches_single_batch():
    torch.manual_seed(0)
    decoder = ExpressionDecoder(
        d_latent=3, n_genes=5, hidden=4, depth=1,
        likelihood="ZINB", use_dropout_head=False)
    latent = torch.randn(7, 3)
    size_factor = torch.linspace(0.5, 1.5, 7).reshape(-1, 1)

    expected = decoder.expected(decoder(latent, size_factor=size_factor)).numpy()
    actual = _decode_expected_batched(
        decoder, latent, size_factor, batch_index=0, batch_size=2)

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_anchored_latent_and_coordinate_odes_integrate_backward():
    times = np.asarray([0.0, 1.0], dtype=float)
    latent_anchor = make_pcw_position(
        times, np.asarray([[[0.0]], [[1.0]]], dtype=np.float32), device="cpu")
    latent_ode = LatentODEFunc(d_latent=1, coord_dim=1, use_flow=False)
    latent_ode.set_anchor(latent_anchor)
    t_eval = torch.tensor([1.0, 0.5, 0.0])
    z_traj = integrate(latent_ode, torch.tensor([[1.0]]), t_eval)
    torch.testing.assert_close(
        z_traj[:, 0, 0], torch.tensor([1.0, 0.5, 0.0]), atol=1e-5, rtol=1e-5)

    coord_anchor = make_pcw_position(
        times, np.asarray([[[0.0]], [[1.0]]], dtype=np.float32), device="cpu")
    flow = VelocityFieldODE(coord_dim=1)
    domains = torch.tensor([0, 0], dtype=torch.long)
    X_traj = integrate_coords(
        flow, torch.tensor([[1.0], [2.0]]), t_eval,
        dom_ids=domains, anchor_fn=coord_anchor)
    torch.testing.assert_close(
        X_traj[:, :, 0],
        torch.tensor([[1.0, 2.0], [0.5, 1.5], [0.0, 1.0]]),
        atol=1e-5, rtol=1e-5)
