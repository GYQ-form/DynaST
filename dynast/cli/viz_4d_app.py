"""Integrated 4D Dash viewer for panel2 LOTO prediction h5ads."""
from __future__ import annotations

import argparse

import dash
from dash import Input, Output, State, dcc, html
import numpy as np
import plotly.graph_objects as go

from dynast.viz.app_store import StoreRegistry
from dynast.viz.domain_mesh import build_domain_mesh_fig, domain_mesh_frame_traces
from dynast.viz.multi_gene_overlay import build_multi_gene_overlay_fig
from dynast.viz.shell import add_shell_trace
from dynast.viz.slice_view import build_slices_fig
from dynast.viz.volume_render import build_volume_fig, volume_trace, voxelize


SIDEBAR_STYLE = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "22rem",
    "padding": "1.2rem 1rem", "background-color": "#f8f9fa",
    "overflow-y": "auto", "transition": "margin-left .3s", "z-index": 1000,
    "box-shadow": "2px 0 5px rgba(0,0,0,0.10)",
}
CONTENT_STYLE = {
    "margin-left": "24rem", "margin-right": "1rem", "padding": "1rem",
    "transition": "margin-left .3s",
}
TAB_STYLE = {"height": "42px", "padding": "8px 12px"}


def build_app(registry: StoreRegistry, *, title="4D Viewer",
              base_url="/", shell_method="hull", shell_opacity=0.12):
    app = dash.Dash(
        __name__,
        external_stylesheets=["https://codepen.io/chriddyp/pen/bWLwgP.css"],
        url_base_pathname=base_url,
    )
    store0 = registry.get()
    periods0 = store0.periods()
    source0 = store0.sources(periods0[0])[0]
    genes0 = store0.default_genes(periods0[0])

    app.layout = html.Div([
        html.Div(id="sidebar", style=dict(SIDEBAR_STYLE), children=[
            html.H4("4D Controls"),
            html.Button("Toggle sidebar", id="toggle-sidebar", n_clicks=0,
                        className="button-primary",
                        style={"width": "100%", "margin-bottom": "10px"}),
            html.Label("Timepoint"),
            dcc.Dropdown(id="period", clearable=False,
                         options=[{"label": p, "value": p} for p in periods0],
                         value=periods0[0]),
            html.Div(id="source-wrap", children=[
                html.Br(), html.Label("Source"),
                dcc.Dropdown(id="source", clearable=False,
                             options=[{"label": store0.source_label(s), "value": s}
                                      for s in store0.sources(periods0[0])],
                             value=source0),
            ]),
            html.Br(),
            html.Label("Domain filter"),
            dcc.Checklist(id="domains", value=store0.domains(),
                          options=[{"label": f" {d}", "value": d}
                                   for d in store0.domains()],
                          inputStyle={"margin-right": "4px"}),
            html.Br(),
            html.Label("Color by"),
            dcc.RadioItems(
                id="color-mode", inline=True, value="domain",
                options=[{"label": "Domain", "value": "domain"},
                         {"label": "Gene expression", "value": "gene"}]),
            html.Br(),
            html.Label("Single gene"),
            dcc.Dropdown(id="gene", clearable=False,
                         options=[{"label": g, "value": g} for g in store0.genes()],
                         value=genes0[0] if genes0 else None),
            html.Label("Multi-gene"),
            dcc.Dropdown(id="genes", multi=True,
                         options=[{"label": g, "value": g} for g in store0.genes()],
                         value=genes0[:3]),
            html.Br(),
            html.Label("Shell"),
            dcc.Checklist(id="shell-on",
                          options=[{"label": " Show translucent outer shell", "value": "on"}],
                          value=["on"]),
            dcc.RadioItems(
                id="shell-method", inline=True, value=shell_method,
                options=[{"label": "hull", "value": "hull"},
                         {"label": "distfield", "value": "distfield"}]),
            dcc.Slider(id="shell-opacity", min=0.05, max=0.35, step=0.01,
                       value=float(shell_opacity),
                       marks={0.05: "0.05", 0.2: "0.2", 0.35: "0.35"}),
            html.Br(),
            html.Label("Domain mesh method"),
            dcc.RadioItems(
                id="mesh-method", inline=True, value="distfield",
                options=[{"label": "distfield", "value": "distfield"},
                         {"label": "alpha", "value": "alpha"},
                         {"label": "hull", "value": "hull"}]),
            html.Label("Mesh tightness (dist_tol)"),
            dcc.Slider(id="mesh-tightness", min=0.6, max=2.0, step=0.1,
                       value=1.1,
                       marks={0.6: "tight", 1.1: "1.1", 2.0: "loose"}),
            html.Div("Lower values hug the point cloud tightly; higher values expand smoothly.",
                     style={"font-size": "12px", "color": "#666",
                            "margin-bottom": "8px"}),
            html.Br(),
            html.Label("Point size"),
            dcc.Slider(id="point-size", min=1, max=8, step=0.5, value=2.2,
                       marks={1: "1", 4: "4", 8: "8"}),
            html.Label("Point opacity"),
            dcc.Slider(id="point-opacity", min=0.1, max=1.0, step=0.05,
                       value=0.75, marks={0.1: "0.1", 1.0: "1"}),
            html.Label("Slice z-index"),
            dcc.Slider(id="slice-index", min=0, max=31, step=1, value=16),
            html.Br(),
            dcc.Checklist(id="visual-options",
                          options=[{"label": " Hide axes background", "value": "hide_bg"}],
                          value=[]),
        ]),
        html.Div(id="page-content", style=dict(CONTENT_STYLE), children=[
            html.H3(title, style={"text-align": "center"}),
            dcc.Tabs(id="view-tab", value="scatter", children=[
                dcc.Tab(label="3D Scatter", value="scatter", style=TAB_STYLE),
                dcc.Tab(label="Domain mesh", value="mesh", style=TAB_STYLE),
                dcc.Tab(label="Volume", value="volume", style=TAB_STYLE),
                dcc.Tab(label="Multi-gene overlay", value="multi", style=TAB_STYLE),
                dcc.Tab(label="Orthogonal Slice", value="slice", style=TAB_STYLE),
                dcc.Tab(label="Time Animation", value="time", style=TAB_STYLE),
                dcc.Tab(label="scatter animation", value="time_scatter", style=TAB_STYLE),
            ]),
            dcc.Loading(type="circle",
                        children=dcc.Graph(id="main-graph", style={"height": "84vh"})),
        ]),
    ])
    _register_callbacks(app, registry)
    return app


def _register_callbacks(app, registry: StoreRegistry):
    @app.callback(
        [Output("sidebar", "style"), Output("page-content", "style")],
        Input("toggle-sidebar", "n_clicks"),
        [State("sidebar", "style"), State("page-content", "style")],
    )
    def toggle_sidebar(n, sb, ct):
        if n % 2:
            sb["margin-left"] = "-22rem"
            ct["margin-left"] = "1rem"
        else:
            sb["margin-left"] = "0"
            ct["margin-left"] = "24rem"
        return sb, ct

    @app.callback(
        [Output("source", "options"), Output("source", "value")],
        Input("period", "value"),
    )
    def update_source_controls(period):
        store = registry.get()
        period = period if period in store.periods() else store.periods()[0]
        sources = store.sources(period)
        return ([{"label": store.source_label(s), "value": s}
                 for s in sources], sources[0])

    @app.callback(
        Output("main-graph", "figure"),
        [Input("period", "value"), Input("source", "value"),
         Input("domains", "value"),
         Input("color-mode", "value"), Input("gene", "value"),
         Input("genes", "value"), Input("view-tab", "value"),
         Input("point-size", "value"), Input("point-opacity", "value"),
         Input("shell-on", "value"), Input("shell-method", "value"),
         Input("shell-opacity", "value"), Input("mesh-method", "value"),
         Input("mesh-tightness", "value"),
         Input("slice-index", "value"), Input("visual-options", "value")],
        State("main-graph", "relayoutData"),
    )
    def update_figure(period, source, domains, color_mode, gene, genes,
                      tab, point_size, point_opacity, shell_on, shell_method,
                      shell_opacity, mesh_method, mesh_tightness, slice_index,
                      visual_opts, relayout):
        store = registry.get()
        if period not in store.periods():
            period = store.periods()[0]
        if source not in store.sources(period):
            source = store.sources(period)[0]
        domains = domains or store.domains()
        shell_opts = dict(enabled=("on" in (shell_on or [])),
                          method=shell_method, opacity=shell_opacity)
        if tab == "scatter":
            if color_mode == "gene":
                fig = _fig_scatter_gene(
                    store, period, source, domains, gene, point_size,
                    point_opacity, shell_opts)
            else:
                fig = _fig_scatter_domain(
                    store, period, source, domains, point_size, point_opacity,
                    shell_opts)
        elif tab == "mesh":
            fig = _fig_domain_mesh(
                store, period, source, domains, mesh_method, mesh_tightness,
                shell_opts)
        elif tab == "volume":
            fig = _fig_volume(store, period, source, domains, gene, shell_opts)
        elif tab == "multi":
            fig = _fig_multi_gene(store, period, source, domains, genes, shell_opts)
        elif tab == "slice":
            fig = _fig_slices(store, period, source, domains, gene, slice_index)
        elif tab == "time":
            fig = _fig_time_animation(
                store, source, domains, color_mode, gene, point_size,
                point_opacity, shell_opts, mesh_method, mesh_tightness)
        elif tab == "time_scatter":
            fig = _fig_time_scatter_animation(
                store, source, domains, color_mode, gene, point_size,
                point_opacity, shell_opts)
        else:
            fig = go.Figure()
        _finalize_fig(fig, camera=_camera_from_relayout(relayout),
                      hide_bg=("hide_bg" in (visual_opts or [])))
        return fig


def _camera_from_relayout(relayout):
    return relayout.get("scene.camera") if relayout and "scene.camera" in relayout else None


def _finalize_fig(fig, *, camera=None, hide_bg=False):
    axis = dict(showgrid=not hide_bg, showbackground=not hide_bg,
                showticklabels=not hide_bg, visible=not hide_bg)
    scene = dict(aspectmode="data", xaxis=axis, yaxis=axis, zaxis=axis)
    if camera is not None:
        scene["camera"] = camera
    fig.update_layout(
        scene=scene, margin=dict(l=0, r=0, b=0, t=46),
        paper_bgcolor=("rgba(0,0,0,0)" if hide_bg else "white"),
        legend=dict(itemsizing="constant", yanchor="top", y=0.98,
                    xanchor="left", x=0.01),
    )
    return fig


def _fig_scatter_domain(store, period, source, domains, point_size, point_opacity,
                        shell_opts):
    coords, dom, _idx = store.coords_domain(period, source, domains)
    colors = store.domain_colors()
    fig = go.Figure()
    for d in sorted(np.unique(dom)):
        pts = coords[dom == d]
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
            name=str(d), legendgroup=str(d),
            marker=dict(size=float(point_size), opacity=float(point_opacity),
                        color=colors.get(str(d), "#4c78a8")),
            hoverinfo="name",
        ))
    if shell_opts["enabled"]:
        add_shell_trace(fig, store.shell_coords(period, source),
                        method=shell_opts["method"],
                        opacity=shell_opts["opacity"])
    fig.update_layout(title=f"{period} / {store.source_label(source)} / domain point cloud")
    return fig


def _fig_scatter_gene(store, period, source, domains, gene, point_size,
                      point_opacity, shell_opts):
    coords, _dom, _idx = store.coords_domain(period, source, domains)
    values = store.expr(period, source, gene, domains)
    fig = go.Figure(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2], mode="markers",
        name=str(gene),
        marker=dict(size=float(point_size), opacity=float(point_opacity),
                    color=np.log1p(np.clip(values, 0, None)),
                    colorscale="Viridis", showscale=True,
                    colorbar=dict(title=str(gene), thickness=12)),
        hoverinfo="skip",
    ))
    if shell_opts["enabled"]:
        add_shell_trace(fig, store.shell_coords(period, source),
                        method=shell_opts["method"],
                        opacity=shell_opts["opacity"])
    fig.update_layout(title=f"{period} / {store.source_label(source)} / {gene}")
    return fig


def _fig_domain_mesh(store, period, source, domains, mesh_method, mesh_tightness,
                     shell_opts):
    coords, dom, _idx = store.coords_domain(period, source, domains, max_points=18000)
    tightness = float(mesh_tightness or 1.1)
    fig = build_domain_mesh_fig(
        coords, dom, title=f"{period} / {store.source_label(source)} / domain mesh",
        method=mesh_method, grid=44, max_points=1800, opacity=0.30,
        show_points=True, color_map=store.domain_colors(),
        dist_tol_multiplier=tightness, alpha_multiplier=tightness * 5.0)
    if shell_opts["enabled"]:
        add_shell_trace(fig, store.shell_coords(period, source),
                        method=shell_opts["method"],
                        opacity=shell_opts["opacity"])
    return fig


def _fig_volume(store, period, source, domains, gene, shell_opts):
    coords, _dom, _idx = store.coords_domain(period, source, domains)
    values = store.expr(period, source, gene, domains)
    grid, edges = voxelize(coords, values, grid_size=36, smooth_sigma=1.0)
    fig = build_volume_fig(
        grid, edges, title=f"{period} / {store.source_label(source)} / {gene} volume",
        colorscale="Magma", opacity=0.12, surface_count=16)
    if shell_opts["enabled"]:
        add_shell_trace(fig, store.shell_coords(period, source),
                        method=shell_opts["method"],
                        opacity=min(float(shell_opts["opacity"]), 0.18))
    return fig


def _fig_multi_gene(store, period, source, domains, genes, shell_opts):
    genes = [g for g in (genes or []) if g]
    if not genes:
        return go.Figure().update_layout(title="Please select 2-3 genes")
    coords, _dom, _idx = store.coords_domain(period, source, domains)
    gene_values = {g: store.expr(period, source, g, domains) for g in genes[:4]}
    fig = build_multi_gene_overlay_fig(
        coords, gene_values, grid_size=36, smooth_sigma=1.0,
        title=f"{period} / {store.source_label(source)} / Multi-gene overlay")
    if shell_opts["enabled"]:
        add_shell_trace(fig, store.shell_coords(period, source),
                        method=shell_opts["method"],
                        opacity=shell_opts["opacity"])
    return fig


def _fig_slices(store, period, source, domains, gene, slice_index):
    coords, _dom, _idx = store.coords_domain(period, source, domains)
    values = store.expr(period, source, gene, domains)
    grid, _edges = voxelize(coords, values, grid_size=36, smooth_sigma=1.0)
    return build_slices_fig(
        grid, title=f"{period} / {store.source_label(source)} / {gene} orthogonal slices",
        z_index=slice_index)


def _fig_time_animation(store, source, domains, color_mode, gene, point_size,
                        point_opacity, shell_opts, mesh_method, mesh_tightness):
    # point_size/point_opacity are kept in the signature for callback stability;
    # time animation now renders mesh/volume instead of point clouds.
    periods = store.periods()
    domain_order = sorted(str(d) for d in (domains or store.domains()))
    tightness = float(mesh_tightness or 1.1)
    first_data = []
    frames = []
    for period in periods:
        src = source if source in store.sources(period) else store.sources(period)[0]
        coords, dom, _idx = store.coords_domain(
            period, src, domains, max_points=18000)
        if color_mode == "gene":
            values = store.expr(period, src, gene, domains, max_points=18000)
            grid, edges = voxelize(coords, values, grid_size=36,
                                   smooth_sigma=1.0)
            frame_data = [volume_trace(
                grid, edges, colorscale="Magma", opacity=0.12,
                surface_count=16)]
        else:
            frame_data = list(domain_mesh_frame_traces(
                coords, dom, domain_order, method=mesh_method, grid=36,
                max_points=1500, opacity=0.30, color_map=store.domain_colors(),
                dist_tol_multiplier=tightness,
                alpha_multiplier=tightness * 5.0))
        if shell_opts["enabled"]:
            shell_fig = go.Figure()
            shell_opacity = (min(float(shell_opts["opacity"]), 0.18)
                             if color_mode == "gene"
                             else shell_opts["opacity"])
            add_shell_trace(shell_fig, store.shell_coords(period, src),
                            method=shell_opts["method"],
                            opacity=shell_opacity)
            frame_data.extend(shell_fig.data)
        if not first_data:
            first_data = frame_data
        frames.append(go.Frame(data=frame_data, name=period))
    frame_sizes = {len(f.data) for f in frames}
    if len(frame_sizes) != 1:
        raise RuntimeError(f"time animation frame trace counts differ: {frame_sizes}")
    fig = go.Figure(data=first_data, frames=frames)
    if color_mode == "gene":
        note = f"{gene} volume"
    else:
        note = "domain mesh"
    fig.update_layout(
        title=(f"{store.source_label(source)} Time Animation / {note} / "
               "raw coordinates (scales not comparable across timepoints)"),
        updatemenus=[dict(type="buttons", buttons=[
            dict(label="Play", method="animate",
                 args=[None, {"frame": {"duration": 850, "redraw": True},
                              "fromcurrent": True}]),
        ])],
        sliders=[dict(steps=[
            dict(method="animate", args=[[f.name], {"mode": "immediate"}],
                 label=f.name) for f in frames
        ])],
    )
    return fig


def _fig_time_scatter_animation(store, source, domains, color_mode, gene,
                                point_size, point_opacity, shell_opts):
    periods = store.periods()
    colors = store.domain_colors()
    first_data = []
    frames = []
    for period in periods:
        src = source if source in store.sources(period) else store.sources(period)[0]
        coords, dom, _idx = store.coords_domain(period, src, domains)
        frame_data = []
        if color_mode == "gene":
            values = store.expr(period, src, gene, domains)
            frame_data.append(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="markers", name=str(gene),
                marker=dict(size=float(point_size),
                            opacity=float(point_opacity),
                            color=np.log1p(np.clip(values, 0, None)),
                            colorscale="Viridis", showscale=True),
                hoverinfo="skip",
            ))
        else:
            for d in sorted(np.unique(dom)):
                pts = coords[dom == d]
                frame_data.append(go.Scatter3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                    mode="markers", name=str(d), legendgroup=str(d),
                    marker=dict(size=float(point_size),
                                opacity=float(point_opacity),
                                color=colors.get(str(d), "#4c78a8")),
                    hoverinfo="name",
                ))
        if shell_opts["enabled"]:
            shell_fig = go.Figure()
            add_shell_trace(shell_fig, store.shell_coords(period, src),
                            method=shell_opts["method"],
                            opacity=shell_opts["opacity"])
            frame_data.extend(shell_fig.data)
        if not first_data:
            first_data = frame_data
        frames.append(go.Frame(data=frame_data, name=period))
    fig = go.Figure(data=first_data, frames=frames)
    fig.update_layout(
        title=(f"{store.source_label(source)} scatter animation / raw coordinates，"
               "scales not comparable across timepoints"),
        updatemenus=[dict(type="buttons", buttons=[
            dict(label="Play", method="animate",
                 args=[None, {"frame": {"duration": 850, "redraw": True},
                              "fromcurrent": True}]),
        ])],
        sliders=[dict(steps=[
            dict(method="animate", args=[[f.name], {"mode": "immediate"}],
                 label=f.name) for f in frames
        ])],
    )
    return fig


def main():
    ap = argparse.ArgumentParser(description="Integrated 4D Spatial Transcriptomics Dash viewer")
    ap.add_argument("--result-tag", default="panel2")
    ap.add_argument("--input-root", default=None)
    ap.add_argument("--obsm", default="spatial")
    ap.add_argument("--shell-method", choices=["hull", "distfield"], default="hull")
    ap.add_argument("--shell-opacity", type=float, default=0.12)
    ap.add_argument("--max-points", type=int, default=20000)
    ap.add_argument("--port", type=int, default=8070)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--base-url", default="/")
    ap.add_argument("--title", default="Integrated 4D Spatial Transcriptomics Viewer")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    registry = StoreRegistry(
        result_tag=args.result_tag, input_root=args.input_root,
        obsm_key=args.obsm, max_points=args.max_points)
    app = build_app(
        registry, title=args.title,
        base_url=args.base_url, shell_method=args.shell_method,
        shell_opacity=args.shell_opacity)
    app.run(debug=args.debug, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
