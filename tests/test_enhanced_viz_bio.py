import numpy as np
import pytest

from dynast.analysis.domain_dynamics import domain_geometry_table
from dynast.viz.app_store import DynaSTStore
from dynast.viz.domain_mesh import (
    build_domain_mesh_fig,
    domain_mesh_frame_traces,
    distfield_mesh,
    filter_domain_points,
    voxel_occupancy_volume,
)
from dynast.viz.multi_gene_overlay import build_multi_gene_overlay_fig
from dynast.viz.shell import add_shell_trace
from dynast.viz.slice_view import build_slices_fig
from dynast.viz.volume_render import build_volume_fig
from dynast.viz.volume_render import voxelize
from dynast.cli import dense_domain_animation
from dynast.scripts import viz_4d_app


def test_voxelize_expression_grid_shape_and_finite():
    rng = np.random.default_rng(0)
    coords = rng.random((50, 3))
    values = rng.poisson(2.0, size=50).astype(float)
    grid, edges = voxelize(coords, values, grid_size=8, smooth_sigma=0)
    assert grid.shape == (8, 8, 8)
    assert len(edges) == 3
    assert np.isfinite(grid).all()
    assert grid.max() > 0


def test_domain_geometry_table_has_centroids_and_volume():
    coords = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [2, 2, 2], [3, 2, 2], [2, 3, 2], [2, 2, 3],
    ], dtype=float)
    domains = np.array(["A"] * 4 + ["B"] * 4)
    table = domain_geometry_table([
        {"period": "t0", "time": 0.0, "coords": coords, "domain": domains},
        {"period": "t1", "time": 1.0, "coords": coords + 1.0, "domain": domains},
    ])
    assert set(table["domain"]) == {"A", "B"}
    assert {"centroid_x", "hull_volume", "vol_hull", "vol_voxel",
            "hull_over_voxel_ratio", "voxel_occupancy"} <= set(table.columns)
    assert np.isfinite(table["centroid_x"]).all()
    assert (table["hull_volume"] > 0).all()
    assert (table["vol_voxel"] > 0).all()


def test_distfield_mesh_and_domain_filter_are_nonempty():
    rng = np.random.default_rng(1)
    coords_a = rng.normal(0.0, 0.08, size=(80, 3))
    coords_b = rng.normal(1.0, 0.08, size=(80, 3))
    coords = np.vstack([coords_a, coords_b])
    domains = np.array(["A"] * len(coords_a) + ["B"] * len(coords_b))
    coords_f, dom_f = filter_domain_points(coords, domains, "A")
    assert coords_f.shape[0] == len(coords_a)
    assert set(dom_f) == {"A"}
    verts, faces = distfield_mesh(coords_f, grid=18)
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0
    vol, occ = voxel_occupancy_volume(coords_f, grid_size=18)
    assert vol > 0
    assert occ > 0


def test_build_figures_and_shell_trace():
    rng = np.random.default_rng(2)
    coords = rng.random((90, 3))
    domains = np.array(["A"] * 45 + ["B"] * 45)
    values = rng.random(90)
    grid, edges = voxelize(coords, values, grid_size=10, smooth_sigma=0)

    vol_fig = build_volume_fig(grid, edges, title="volume")
    assert len(vol_fig.data) == 1

    mesh_fig = build_domain_mesh_fig(
        coords, domains, method="hull", max_points=90, show_points=False)
    assert len(mesh_fig.data) == 2
    assert {tr.legendgroup for tr in mesh_fig.data} == {"A", "B"}

    overlay_fig = build_multi_gene_overlay_fig(
        coords, {"g1": values, "g2": 1 - values}, grid_size=10,
        smooth_sigma=0)
    assert len(overlay_fig.data) >= 1

    slices_fig = build_slices_fig(grid, title="slices")
    assert len(slices_fig.data) == 3

    add_shell_trace(mesh_fig, coords, method="hull", opacity=0.12)
    shell = mesh_fig.data[-1]
    assert shell.name == "Shell"
    assert shell.opacity < 0.4
    assert shell.color == "#888888"


def test_domain_mesh_frame_traces_keep_fixed_slots():
    coords = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [2, 2, 2], [2.1, 2, 2], [2, 2.1, 2],
    ], dtype=float)
    domains = np.array(["A", "A", "A", "A", "B", "B", "B"])
    traces = domain_mesh_frame_traces(
        coords, domains, ["A", "B", "C"], method="hull")
    assert len(traces) == 3
    assert [tr.name for tr in traces] == ["A", "B", "C"]
    assert traces[0].type == "mesh3d"
    assert len(traces[0].x) > 0
    assert len(traces[1].x) == 0
    assert len(traces[2].x) == 0
    assert len({trace.color for trace in traces}) == 3


def test_dense_domain_animation_uses_mesh_traces():
    coords_a = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ], dtype=float)
    coords_b = np.array([
        [2, 2, 2], [3, 2, 2], [2, 3, 2], [2, 2, 3],
    ], dtype=float)
    traces = dense_domain_animation._mesh_traces(
        {"A": coords_a, "B": coords_b}, ["A", "B", "C"],
        method="hull", max_points_per_domain=10)
    assert len(traces) == 3
    assert [tr.name for tr in traces] == ["A", "B", "C"]
    assert all(tr.type == "mesh3d" for tr in traces)
    assert all(getattr(tr, "mode", None) is None for tr in traces)
    assert len(traces[0].x) > 0
    assert len(traces[1].x) > 0
    assert len(traces[2].x) == 0


def test_dynast_store_real_outputs_available():
    try:
        pred = DynaSTStore("pred", result_tag="panel2", max_points=500)
    except FileNotFoundError:
        pytest.skip("Optional local Drosophila LOTO outputs not present")
    assert pred.periods() == ["E14-16h", "E16-18h", "L1", "L2", "L3"]
    assert set(pred.sources("E14-16h")) == {"truth", "model", "baseline"}
    assert set(pred.sources("L2")) == {"truth", "model", "baseline"}
    assert {"CNS", "midgut", "muscle"} <= set(pred.domains())
    for source in ["truth", "model", "baseline"]:
        coords0, dom0, _idx0 = pred.coords_domain(
            "E14-16h", source, ["muscle"], max_points=200)
        assert coords0.shape[1] == 3
        assert coords0.shape[0] <= 200
        assert set(dom0) == {"muscle"}
    truth0, _dom_truth0, _ = pred.coords_domain(
        "E14-16h", "truth", ["muscle"], max_points=0)
    model0, _dom_model0, _ = pred.coords_domain(
        "E14-16h", "model", ["muscle"], max_points=0)
    baseline0, _dom_base0, _ = pred.coords_domain(
        "E14-16h", "baseline", ["muscle"], max_points=0)
    assert np.allclose(truth0, model0)
    assert np.allclose(truth0, baseline0)
    coords, dom, _idx = pred.coords_domain("L2", "model", ["muscle"], max_points=200)
    assert coords.shape[1] == 3
    assert coords.shape[0] <= 200
    assert set(dom) == {"muscle"}
    g = pred.default_genes("L2", n=1)[0]
    expr_truth0 = pred.expr("E14-16h", "truth", g, ["muscle"], max_points=0)
    expr_model0 = pred.expr("E14-16h", "model", g, ["muscle"], max_points=0)
    expr_base0 = pred.expr("E14-16h", "baseline", g, ["muscle"], max_points=0)
    assert np.allclose(expr_truth0, expr_model0)
    assert np.allclose(expr_truth0, expr_base0)
    expr = pred.expr("L2", "model", g, ["muscle"], max_points=200)
    assert expr.shape[0] == coords.shape[0]
    shell_a = pred.shell_coords("L2", cap=300)
    pred.coords_domain("L2", "model", ["muscle"], max_points=200)
    shell_b = pred.shell_coords("L2", cap=300)
    assert shell_a.shape == shell_b.shape
    assert np.allclose(shell_a, shell_b)
    truth_shell = pred.shell_coords("L2", "truth", cap=0)
    model_shell = pred.shell_coords("L2", "model", cap=0)
    baseline_shell = pred.shell_coords("L2", "baseline", cap=0)
    assert not np.allclose(truth_shell, model_shell)
    assert not np.allclose(model_shell, baseline_shell)

    with pytest.raises(ValueError):
        DynaSTStore("aligned", max_points=300)


def test_domain_mesh_tightness_and_time_animation_frames():
    rng = np.random.default_rng(3)
    core = rng.normal(0.0, 0.05, size=(120, 3))
    arm = np.column_stack([
        np.linspace(0.2, 1.0, 80),
        rng.normal(0.0, 0.03, 80),
        rng.normal(0.0, 0.03, 80),
    ])
    coords = np.vstack([core, arm])
    domains = np.array(["A"] * coords.shape[0])
    tight = build_domain_mesh_fig(
        coords, domains, method="distfield", grid=24, show_points=False,
        dist_tol_multiplier=0.8)
    loose = build_domain_mesh_fig(
        coords, domains, method="distfield", grid=24, show_points=False,
        dist_tol_multiplier=2.0)

    def bbox_vol(fig):
        mesh = fig.data[0]
        pts = np.column_stack([mesh.x, mesh.y, mesh.z])
        return float(np.prod(pts.max(axis=0) - pts.min(axis=0)))

    assert bbox_vol(tight) < bbox_vol(loose)

    try:
        pred = DynaSTStore("pred", result_tag="panel2", max_points=500)
    except FileNotFoundError:
        pytest.skip("Optional local Drosophila LOTO outputs not present")
    gene = pred.default_genes("L2", n=1)[0]
    shell = dict(enabled=True, method="hull", opacity=0.12)
    no_shell = dict(enabled=False, method="hull", opacity=0.12)
    fig_model_mesh = viz_4d_app._fig_domain_mesh(
        pred, "L2", "model", ["muscle"], "distfield", 1.1, no_shell)
    fig_baseline_mesh = viz_4d_app._fig_domain_mesh(
        pred, "L2", "baseline", ["muscle"], "distfield", 1.1, no_shell)

    def mesh_bbox(fig):
        pts = []
        for tr in fig.data:
            if tr.type == "mesh3d":
                pts.append(np.column_stack([tr.x, tr.y, tr.z]))
        pts = np.vstack(pts)
        return np.concatenate([pts.min(axis=0), pts.max(axis=0)])

    assert not np.allclose(mesh_bbox(fig_model_mesh), mesh_bbox(fig_baseline_mesh))

    fig_pred = viz_4d_app._fig_time_animation(
        pred, "model", ["muscle"], "domain", gene, 1.5, 0.6, shell,
        "distfield", 1.1)
    assert len(fig_pred.frames) == len(pred.periods())
    assert all(getattr(tr, "mode", None) != "lines+markers+text"
               for tr in fig_pred.data)
    assert "raw coordinates" in fig_pred.layout.title.text
    assert "normalized" not in fig_pred.layout.title.text
    assert "domain mesh" in fig_pred.layout.title.text
    assert {len(f.data) for f in fig_pred.frames} == {2}
    assert all(f.data[0].type == "mesh3d" for f in fig_pred.frames)
    mesh = next(tr for tr in fig_pred.data
                if tr.type == "mesh3d" and len(tr.x) > 0)
    max_abs_coord = max(
        np.nanmax(np.abs(np.asarray(mesh.x, dtype=float))),
        np.nanmax(np.abs(np.asarray(mesh.y, dtype=float))),
        np.nanmax(np.abs(np.asarray(mesh.z, dtype=float))),
    )
    assert max_abs_coord > 1.0

    fig_gene = viz_4d_app._fig_time_animation(
        pred, "model", ["muscle"], "gene", gene, 1.5, 0.6, shell,
        "distfield", 1.1)
    assert len(fig_gene.frames) == len(pred.periods())
    assert "volume" in fig_gene.layout.title.text
    assert {len(f.data) for f in fig_gene.frames} == {2}
    assert all(f.data[0].type == "volume" for f in fig_gene.frames)

    fig_scatter = viz_4d_app._fig_time_scatter_animation(
        pred, "model", ["muscle"], "domain", gene, 1.5, 0.6, shell)
    assert len(fig_scatter.frames) == len(pred.periods())
    assert "scatter animation" in fig_scatter.layout.title.text
    assert "raw coordinates" in fig_scatter.layout.title.text
    scatter = next(tr for tr in fig_scatter.data
                   if getattr(tr, "mode", None) == "markers")
    max_abs_scatter_coord = max(
        np.nanmax(np.abs(np.asarray(scatter.x, dtype=float))),
        np.nanmax(np.abs(np.asarray(scatter.y, dtype=float))),
        np.nanmax(np.abs(np.asarray(scatter.z, dtype=float))),
    )
    assert max_abs_scatter_coord > 1.0
