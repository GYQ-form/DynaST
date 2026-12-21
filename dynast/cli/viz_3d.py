"""Interactive 3D viewer for spatial-omics AnnData (h5ad).

Point the viewer at one ``.h5ad`` on the command line.  Two kinds work:

    * result   — a LOTO prediction with three sources stacked along obs and
                 marked by ``obs['source'] in {truth, model, baseline}``.
                 Pick which source to render.
    * raw      — an ordinary spatial-omics AnnData (e.g. the drosophila
                 stereo-seq h5ad): one implicit source, the whole file.

Either way: coords come from ``obsm['spatial']`` (or another --obsm key),
colouring is by a domain/annotation column or by a single gene's expression.
Built on Dash + Plotly.

Old runs that only have ``loto_prediction.npz`` can be converted on the fly
with --npz (uses dynast.data.h5ad_io), or up front with::

    python -m dynast.data.h5ad_io  # see npz_to_h5ad

Run:
    CUDA_VISIBLE_DEVICES= python -m dynast.scripts.viz_3d \
        --h5ad data/real/drosophila/results/<stem>/loto_prediction.h5ad --port 8060
    CUDA_VISIBLE_DEVICES= python -m dynast.scripts.viz_3d \
        --h5ad data/real/drosophila/raw/L1_a_count_normal_stereoseq.h5ad \
        --annotation annotation --port 8060
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
import plotly.express as px

from dynast.data.h5ad_io import SOURCE_OBS_KEY

# Pretty labels for the known result sources; raw files use their own label.
SOURCE_LABELS = {"truth": "Observed", "model": "DynaST", "baseline": "Linear baseline"}
DOMAIN_COL = "domain"
# obs columns we'll auto-pick as the domain/annotation when not given.
_ANNOTATION_CANDIDATES = ("domain", "annotation", "celltype", "cell_type",
                          "region", "cluster", "leiden")


# ----------------------------------------------------------------------------
# Data access — load one AnnData; expose per-source coords + expression.
# ----------------------------------------------------------------------------
def _to_dense_row(X, i: int) -> np.ndarray:
    """One gene column (index i) as a dense 1-D float array, sparse-safe."""
    import scipy.sparse as sp
    col = X[:, i]
    if sp.issparse(col):
        col = col.toarray()
    return np.asarray(col, dtype=float).ravel()


def _stable_color(label: str) -> str:
    """Return a stable hex color for an annotation label."""
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()
    hue = int(digest[:8], 16) % 360
    sat = 0.60 + (int(digest[8:10], 16) % 12) / 100.0
    light = 0.46 + (int(digest[10:12], 16) % 10) / 100.0
    r, g, b = colorsys.hls_to_rgb(hue / 360.0, light, sat)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


class AnnStore:
    """Hold one AnnData; split into sources; slice coords/expression on demand."""

    def __init__(self, h5ad_path: str | None = None, npz_path: str | None = None,
                 obsm_key: str = "spatial", annotation_col: str | None = None):
        import anndata as ad

        if h5ad_path is not None:
            self.path = Path(h5ad_path)
            adata = ad.read_h5ad(self.path)
        elif npz_path is not None:
            from dynast.data.h5ad_io import prediction_arrays_to_adata
            self.path = Path(npz_path)
            npz = np.load(self.path, allow_pickle=True)
            adata = prediction_arrays_to_adata({k: npz[k] for k in npz.files})
        else:
            raise SystemExit("[viz] need --h5ad or --npz")

        self.adata = adata
        self.genes = [str(g) for g in adata.var_names]
        self.gpos = {g: i for i, g in enumerate(self.genes)}

        # coords: obsm[obsm_key], padded to 3-D so 2-D slides still render.
        if obsm_key not in adata.obsm:
            avail = list(adata.obsm.keys())
            raise SystemExit(f"[viz] obsm['{obsm_key}'] not found; have {avail}")
        xyz = np.asarray(adata.obsm[obsm_key], dtype=float)
        if xyz.shape[1] == 2:
            xyz = np.column_stack([xyz, np.zeros(len(xyz))])
        self._xyz = xyz[:, :3]

        # domain / annotation column
        self.domain_col = self._resolve_annotation(annotation_col)
        if self.domain_col is not None:
            self._dom = adata.obs[self.domain_col].astype(str).to_numpy()
            uniq = sorted(pd.unique(self._dom))
            self.domain_color_map = {d: _stable_color(d) for d in uniq}
        else:
            self._dom = np.full(adata.n_obs, "all", dtype=object)
            self.domain_color_map = {"all": "#4C78A8"}

        # sources: split by obs['source'] if present, else one whole-file source
        if SOURCE_OBS_KEY in adata.obs:
            src = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            order = [s for s in SOURCE_LABELS if s in set(src)]
            order += [s for s in pd.unique(src) if s not in order]
            self.sources = order
            self._src_mask = {s: (src == s) for s in self.sources}
            self._single = False
        else:
            self.sources = [self.path.stem]
            self._src_mask = {self.sources[0]: np.ones(adata.n_obs, dtype=bool)}
            self._single = True

        self._df_cache: dict[str, pd.DataFrame] = {}
        ns = {s: int(m.sum()) for s, m in self._src_mask.items()}
        print(f"[viz] {self.path.name}: sources={self.sources} "
              f"G={len(self.genes)} domain_col={self.domain_col} N={ns}")

    def _resolve_annotation(self, requested: str | None):
        obs = self.adata.obs
        if requested is not None:
            if requested in obs:
                return requested
            raise SystemExit(f"[viz] annotation column '{requested}' not in obs; "
                             f"have {list(obs.columns)}")
        for c in _ANNOTATION_CANDIDATES:
            if c in obs:
                return c
        return None

    def source_label(self, s: str) -> str:
        return SOURCE_LABELS.get(s, s)

    def coords_df(self, source: str) -> pd.DataFrame:
        if source not in self._df_cache:
            m = self._src_mask[source]
            df = pd.DataFrame(self._xyz[m], columns=["x", "y", "z"])
            df[DOMAIN_COL] = self._dom[m]
            self._df_cache[source] = df
        return self._df_cache[source]

    def expr(self, source: str, gene: str) -> np.ndarray:
        j = self.gpos.get(gene)
        m = self._src_mask[source]
        if j is None:
            return np.zeros(int(m.sum()), dtype=float)
        return _to_dense_row(self.adata.X, j)[m]


# ----------------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------------
SIDEBAR_STYLE = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "20rem",
    "padding": "2rem 1rem", "background-color": "#f8f9fa", "overflow-y": "auto",
    "transition": "margin-left .5s", "z-index": 1000,
    "box-shadow": "2px 0 5px rgba(0,0,0,0.1)",
}
CONTENT_STYLE = {
    "margin-left": "22rem", "margin-right": "2rem", "padding": "2rem 1rem",
    "transition": "margin-left .5s",
}
GENE_BOX_STYLE = {"padding": "10px", "background-color": "#e9ecef",
                  "border-radius": "5px"}


def build_app(store: "AnnStore", title: str, base_url: str):
    app = dash.Dash(
        __name__,
        external_stylesheets=["https://codepen.io/chriddyp/pen/bWLwgP.css"],
        url_base_pathname=base_url,
    )

    src_opts = [{"label": store.source_label(s), "value": s}
                for s in store.sources]
    # a one-source raw file doesn't need a visible source picker
    src_style = {"display": "none"} if store._single else {}

    app.layout = html.Div([
        html.Div(id="sidebar", style=dict(SIDEBAR_STYLE), children=[
            html.H4("Controls"),
            html.Hr(),
            html.Button("Toggle sidebar", id="toggle-sidebar", n_clicks=0,
                        className="button-primary",
                        style={"width": "100%", "margin-bottom": "10px"}),

            html.Div(style=src_style, children=[
                html.Label("Data source:"),
                dcc.Dropdown(id="source-selector", options=src_opts,
                             value=store.sources[0], clearable=False),
                html.Br(),
            ]),

            html.Label("Display mode:"),
            dcc.Dropdown(
                id="view-selector",
                options=[{"label": "Domain", "value": "categorical"},
                         {"label": "Gene expression", "value": "gene_expression"}],
                value="categorical", clearable=False),
            html.Br(),

            html.Label("Target:"),
            dcc.Dropdown(id="item-selector", clearable=False),

            html.Div(id="gene-specific-controls", children=[
                html.Br(),
                html.Div(style=GENE_BOX_STYLE, children=[
                    html.Strong("Expression filter:"),
                    dcc.Checklist(
                        id="filter-zero",
                        options=[{"label": " Hide zero-expression points",
                                  "value": "hide_zero"}],
                        value=[], style={"margin-top": "6px"}),
                    html.Label("Minimum expression threshold:"),
                    dcc.Input(id="expr-threshold", type="number", value=0.0,
                              step=0.1, style={"width": "100%"}),
                    html.Br(), html.Br(),
                    dcc.Checklist(
                        id="normalize-expr",
                        options=[{"label": " Normalize to 0-1",
                                  "value": "normalize"}],
                        value=[]),
                ]),
            ], style={"display": "none"}),

            html.Br(),
            html.Label("Point size:"),
            dcc.Slider(id="size-slider", min=1, max=10, step=0.5, value=2.5,
                       marks={1: "1", 5: "5", 10: "10"}),
            html.Br(),
            html.Label("Opacity:"),
            dcc.Slider(id="opacity-slider", min=0.1, max=1, step=0.1, value=0.9,
                       marks={0.1: "0.1", 1: "1"}),
            html.Hr(),
            html.Label("Visual options:"),
            dcc.Checklist(
                id="visual-options",
                options=[{"label": " Hide axes background",
                          "value": "hide_bg"}],
                value=[]),
        ]),

        html.Div(id="page-content", style=dict(CONTENT_STYLE), children=[
            html.H2(title, style={"text-align": "center"}),
            dcc.Loading(type="circle",
                        children=dcc.Graph(id="plot", style={"height": "85vh"})),
        ]),
    ])

    _register_callbacks(app, store)
    return app


# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
def _register_callbacks(app, store: "AnnStore"):

    @app.callback(
        [Output("sidebar", "style"), Output("page-content", "style")],
        [Input("toggle-sidebar", "n_clicks")],
        [State("sidebar", "style"), State("page-content", "style")],
    )
    def toggle_sidebar(n, sb, ct):
        if n % 2 == 1:
            sb["margin-left"] = "-20rem"
            ct["margin-left"] = "2rem"
        else:
            sb["margin-left"] = "0"
            ct["margin-left"] = "22rem"
        return sb, ct

    @app.callback(
        [Output("item-selector", "options"),
         Output("item-selector", "value"),
         Output("gene-specific-controls", "style")],
        [Input("view-selector", "value")],
    )
    def update_selector(view_mode):
        if view_mode == "gene_expression":
            opts = [{"label": g, "value": g} for g in store.genes]
            return opts, store.genes[0], {"display": "block"}
        return ([{"label": "Domain", "value": DOMAIN_COL}],
                DOMAIN_COL, {"display": "none"})

    @app.callback(
        Output("plot", "figure"),
        [Input("source-selector", "value"),
         Input("view-selector", "value"),
         Input("item-selector", "value"),
         Input("size-slider", "value"),
         Input("opacity-slider", "value"),
         Input("visual-options", "value"),
         Input("filter-zero", "value"),
         Input("expr-threshold", "value"),
         Input("normalize-expr", "value")],
        [State("plot", "relayoutData")],
    )
    def update_graph(source, view_mode, item, size, opacity, visual_opts,
                     filter_zero, threshold, normalize, relayout):
        if not source or not item:
            return go.Figure()

        camera = (relayout.get("scene.camera")
                  if relayout and "scene.camera" in relayout else None)
        hide_bg = "hide_bg" in (visual_opts or [])
        axis = dict(showgrid=not hide_bg, showbackground=not hide_bg,
                    showticklabels=not hide_bg, visible=not hide_bg)
        scene = dict(aspectmode="data", xaxis=axis, yaxis=axis, zaxis=axis,
                     camera=camera)
        bg = "rgba(0,0,0,0)" if hide_bg else "white"

        df = store.coords_df(source)
        if view_mode == "gene_expression":
            fig, sub = _gene_figure(store, source, df, item, size, opacity,
                                    filter_zero, threshold, normalize)
        else:
            fig, sub = _categorical_figure(
                df, DOMAIN_COL, size, opacity,
                color_map=getattr(store, "domain_color_map", None))

        title = f"[{store.source_label(source)}] {sub}"
        fig.update_layout(
            title=title, scene=scene, margin=dict(l=0, r=0, b=0, t=40),
            paper_bgcolor=bg, showlegend=True,
            legend=dict(font=dict(size=13), itemsizing="constant",
                        yanchor="top", y=0.9, xanchor="left", x=0.05),
        )
        return fig


# ----------------------------------------------------------------------------
# Figure builders
# ----------------------------------------------------------------------------
def _categorical_figure(df, col, size, opacity, color_map=None):
    plot = df.copy()
    plot[col] = plot[col].astype(str)
    fig = px.scatter_3d(
        plot, x="x", y="y", z="z", color=col,
        color_discrete_map=color_map or {},
        category_orders={col: sorted(plot[col].unique())})
    fig.update_traces(marker=dict(size=size, opacity=opacity))
    return fig, "Domain"


def _gene_figure(store, source, df, gene, size, opacity, filter_zero, threshold,
                 normalize=None):
    expr = store.expr(source, gene)
    do_norm = "normalize" in (normalize or [])
    # Normalize against this gene's full per-source range BEFORE filtering, so
    # the 0-1 scale is stable and comparable across views regardless of the
    # hide-zero / threshold filters currently applied.
    if do_norm:
        emax = float(expr.max())
        expr = expr / emax if emax > 0 else expr

    mask = np.ones_like(expr, dtype=bool)
    hide_zero = "hide_zero" in (filter_zero or [])
    if hide_zero:
        mask &= expr > 0
    if threshold and threshold > 0:
        mask &= expr >= threshold
    if mask.sum() == 0:
        return go.Figure(), f"Gene: {gene} (no points pass current filter)"

    dff = df[mask]
    ef = expr[mask]
    cmin, cmax = (0.0, 1.0) if do_norm else (None, None)
    cbar_title = f"{gene}<br>(0-1)" if do_norm else gene
    fig = go.Figure(go.Scatter3d(
        x=dff["x"], y=dff["y"], z=dff["z"], mode="markers", name=gene,
        marker=dict(size=size, opacity=opacity, color=ef, colorscale="Viridis",
                    showscale=True, cmin=cmin, cmax=cmax,
                    colorbar=dict(title=cbar_title, thickness=12, len=0.7)),
        hovertext=[f"{gene}: {v:.3f}" for v in ef], hoverinfo="text"))

    suffix = []
    if hide_zero:
        suffix.append("hide zeros")
    if threshold and threshold > 0:
        suffix.append(f"min >= {threshold}")
    if do_norm:
        suffix.append("scaled 0-1")
    title = f"Gene: {gene}" + (f" ({', '.join(suffix)})" if suffix else "")
    return fig, title


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Interactive 3D viewer for spatial transcriptomics AnnData")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--h5ad", default=None,
                     help="Path to AnnData (.h5ad) file")
    src.add_argument("--npz", default=None,
                     help="Legacy loto_prediction.npz converted to AnnData on load")
    ap.add_argument("--obsm", default="spatial",
                    help="obsm key containing coordinates (default: spatial)")
    ap.add_argument("--annotation", default=None,
                    help="obs column containing domain annotations; auto-detected by default "
                         "(domain/annotation/celltype/...)")
    ap.add_argument("--port", type=int, default=8060)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--base-url", type=str, default="/")
    ap.add_argument("--title", type=str, default="3D Spatial Transcriptomics Viewer")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    store = AnnStore(h5ad_path=args.h5ad, npz_path=args.npz,
                     obsm_key=args.obsm, annotation_col=args.annotation)
    app = build_app(store, args.title, args.base_url)
    app.run(debug=args.debug, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
