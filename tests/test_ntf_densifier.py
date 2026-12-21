import numpy as np
import torch

from dynast.models.ntf_densifier import (
    NTFDensifyConfig,
    NTFSpatialField,
    densify_point_cloud,
    sample_points_in_distance_shell,
)


def test_ntf_field_forward_shape_and_nonnegative_output():
    config = NTFDensifyConfig(
        hidden=8, depth=1, n_levels=2, features_per_level=2,
        log2_hashmap_size=5, device="cpu",
    )
    field = NTFSpatialField(3, config)
    output = field(torch.rand(7, 3))
    assert output.shape == (7, 3)
    assert torch.isfinite(output).all()
    assert (output >= 0).all()


def test_distance_shell_is_seeded_and_returns_requested_count():
    rng = np.random.default_rng(4)
    coords = rng.normal(size=(80, 3)).astype(np.float32)
    first = sample_points_in_distance_shell(coords, 25, seed=8)
    second = sample_points_in_distance_shell(coords, 25, seed=8)
    np.testing.assert_allclose(first, second)
    assert first.shape == (25, 3)


def test_densify_point_cloud_returns_new_expression_and_nearest_domains():
    rng = np.random.default_rng(9)
    coords = rng.uniform(0, 1, size=(32, 3)).astype(np.float32)
    expression = np.column_stack([
        coords[:, 0] * 4.0,
        coords[:, 1] * 2.0 + coords[:, 2],
    ]).astype(np.float32)
    domains = np.where(coords[:, 0] < 0.5, "left", "right")
    config = NTFDensifyConfig(
        density_factor=1.5, epochs=2, batch_size=16, hidden=8, depth=1,
        n_levels=2, features_per_level=2, log2_hashmap_size=5,
        device="cpu", seed=2,
    )
    new_coords, new_expression, new_domains = densify_point_cloud(
        coords, expression, domains, config=config)
    assert new_coords.shape == (16, 3)
    assert new_expression.shape == (16, 2)
    assert np.isfinite(new_expression).all()
    assert (new_expression >= 0).all()
    assert set(new_domains).issubset({"left", "right"})


def test_zero_generation_is_a_noop():
    coords = np.eye(3, dtype=np.float32)
    coords = np.vstack([coords, np.zeros(3, dtype=np.float32)])
    expression = np.ones((4, 1), dtype=np.float32)
    domains = np.asarray(["a", "b", "c", "a"])
    new_coords, new_expression, new_domains = densify_point_cloud(
        coords, expression, domains,
        config=NTFDensifyConfig(density_factor=1.0, device="cpu"),
    )
    assert new_coords.shape == (0, 3)
    assert new_expression.shape == (0, 1)
    assert new_domains.shape == (0,)
