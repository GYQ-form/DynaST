"""High-level user-facing API for DynaST.

Provides a compact, scikit-learn / scvi-tools style interface wrapping
DynaST's two-stage architecture:

1. **Stage 1 (Count ZINB-VAE)**: maps raw spatial transcriptomics counts to a
   smooth latent manifold while accounting for library size, overdispersion,
   and technical dropout.
2. **Stage 2 (Domain-conditioned dual Neural ODEs)**: evolves latent
   transcriptional states (``dz/dt = f_theta(z, t, d)``) and 3D/2D spatial
   coordinates (``dX/dt = v_phi(X, t, d)``) jointly via distribution-level
   fused entropic optimal transport—requiring no cell-to-cell correspondence.

Quickstart
----------
>>> import dynast
>>> model = dynast.DynaST(pre_epochs=100, dyn_epochs=200)
>>> model.fit(adatas, time_points=[0, 1, 2, 3, 4], domain_key="domain")
>>> preds = model.predict([1.5, 2.5, 3.5])
>>> model.save("my_dynast_model")
>>> reloaded = dynast.DynaST.load("my_dynast_model")
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from dynast.data.graph import Graph, build_graph
from dynast.eval.loto import evaluate_loto as _evaluate_loto
from dynast.models.decoder import ExpressionDecoder
from dynast.models.dynamics import LatentODEFunc
from dynast.models.encoder import FeedForwardEncoder
from dynast.models.flow import VelocityFieldODE, make_pcw_position, predict_coords
from dynast.train.pretrain import encode_all, pretrain_autoencoder_minibatch
from dynast.train.train_dynamics import aggregate_domains, predict_state, train_dynamics
from dynast.utils.misc import get_device, set_seed


def _to_dense_float32(matrix: Any) -> np.ndarray:
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _normalize_log1p_matrix(values: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    sums = values.sum(axis=1, keepdims=True)
    safe = np.where(sums > 1e-12, sums, 1.0)
    return np.log1p(values * (target_sum / safe)).astype(np.float32)


def _nan_domain_means(values: torch.Tensor, domain: torch.Tensor, n_domains: int) -> np.ndarray:
    agg = aggregate_domains(values, domain, n_domains).detach().cpu().numpy()
    dom_np = domain.detach().cpu().numpy()
    for d in range(n_domains):
        if not np.any(dom_np == d):
            agg[d] = np.nan
    return agg


@dataclass
class DynaSTConfig:
    """Configuration for DynaST training and architecture."""

    d_latent: int = 32
    hidden: int = 256
    depth: int = 2
    dom_emb_dim: int = 8
    decoder: str = "ZINB"
    predict_geometry: bool = True
    state_mode: str = "domain"  # "domain" or "cell"
    domain_ot: bool | None = None
    origin_mode: str = "first"  # "first" or "multi_origin_local"
    anchor_geom: bool = False
    anchor_state: bool = False
    k_neighbors: int = 12
    # Stage 1
    pre_epochs: int = 200
    pre_batch_size: int = 1024
    pre_lr: float = 1e-3
    pre_weight_decay: float = 1e-4
    w_kl: float = 1e-3
    kl_warmup_epochs: int = 100
    # Stage 2
    dyn_epochs: int = 500
    dyn_lr: float = 1e-3
    w_state: float = 100.0
    w_geom: float = 200.0
    w_fused: float = 1.0
    w_kin: float = 1e-3
    w_smooth: float = 1e-2
    loss_n_cap: int | None = 2000
    finetune_encoder: bool = False
    finetune_decoder: bool = True
    seed: int = 0


class DynaST:
    """Generative 4D spatial transcriptomics model.

    Supports both fresh training from a sequence of ``AnnData`` snapshots via
    :meth:`fit` and loading checkpoints saved by either :meth:`save` or the
    legacy ``dynast.cli.run_real`` CLI via :meth:`load`.
    """

    def __init__(self, config: DynaSTConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            self.config = DynaSTConfig(**kwargs)
        else:
            if kwargs:
                merged = asdict(config)
                merged.update(kwargs)
                self.config = DynaSTConfig(**merged)
            else:
                self.config = config

        self.device: torch.device | None = None
        self.encoder: FeedForwardEncoder | None = None
        self.decoder: ExpressionDecoder | None = None
        self.odefunc: LatentODEFunc | None = None
        self.flowfunc: VelocityFieldODE | None = None

        self.genes: list[str] = []
        self.domain_names: list[str] = []
        self.period_names: list[str] = []
        self.time_points_raw: np.ndarray | None = None
        self.time_points_norm: np.ndarray | None = None
        self.n_times: int = 0
        self.coord_dim: int = 3
        self.meta: dict[str, Any] = {}
        self.raw_config: dict[str, Any] = {}
        self.perf: dict[str, Any] = {}

        # Origin snapshots retained for prediction / anchor construction
        self._origin_coords: list[torch.Tensor] = []
        self._origin_domains: list[torch.Tensor] = []
        self._origin_latents: list[torch.Tensor] = []
        self._origin_size_factors: list[torch.Tensor] = []
        self._origin_ids: list[np.ndarray] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _ensure_fitted(self) -> None:
        if self.encoder is None or self.decoder is None or self.odefunc is None:
            raise RuntimeError("Model is not fitted or loaded yet. Call .fit() or .load() first.")

    def _build_networks(
        self,
        *,
        n_genes: int,
        n_times: int,
        coord_dim: int,
        n_domains: int,
        d_latent: int,
        hidden: int = 256,
        depth: int = 2,
        dom_emb_dim: int = 8,
        likelihood: str = "ZINB",
        predict_geometry: bool = True,
        use_batch_emb: bool = False,
        device: torch.device,
    ) -> None:
        self.encoder = FeedForwardEncoder(
            n_genes=n_genes,
            d_latent=d_latent,
            hidden=hidden,
            depth=depth,
            n_time=n_times,
            variational=True,
            use_time_emb=False,
            use_batch_emb=use_batch_emb,
            n_batch=n_times,
            count_input=True,
        ).to(device)
        self.decoder = ExpressionDecoder(
            d_latent=d_latent,
            n_genes=n_genes,
            hidden=hidden,
            depth=depth,
            likelihood=likelihood,
            use_dropout_head=False,
            n_batch=(n_times if use_batch_emb else 0),
            batch_emb_dim=(16 if use_batch_emb else 0),
        ).to(device)
        self.odefunc = LatentODEFunc(
            d_latent=d_latent,
            coord_dim=coord_dim,
            use_flow=False,
            n_domains=n_domains,
            dom_emb_dim=dom_emb_dim,
        ).to(device)
        self.flowfunc = (
            VelocityFieldODE(
                coord_dim=coord_dim,
                n_domains=n_domains,
                dom_emb_dim=dom_emb_dim,
            ).to(device)
            if predict_geometry
            else None
        )

    def _prepare_snapshots(
        self,
        adatas: Sequence[ad.AnnData],
        time_points: Sequence[float] | None,
        *,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        time_key: str | None = None,
        count_layer: str | None = None,
        gene_names: Sequence[str] | None = None,
        domain_vocab: Sequence[str] | None = None,
        k_neighbors: int = 12,
        device: torch.device,
        max_cells: int | None = None,
        seed: int = 0,
    ) -> tuple[list[Graph], np.ndarray, np.ndarray, list[str], list[str], list[np.ndarray]]:
        if len(adatas) < 2:
            raise ValueError("Provide at least 2 temporal AnnData snapshots.")

        if gene_names is None:
            common = list(map(str, adatas[0].var_names))
            for a in adatas[1:]:
                s = set(map(str, a.var_names))
                common = [g for g in common if g in s]
            if not common:
                raise ValueError("No overlapping genes found across snapshots.")
            genes = common
        else:
            genes = [str(g) for g in gene_names]

        if domain_vocab is None:
            dom_set: set[str] = set()
            for a in adatas:
                if domain_key not in a.obs:
                    raise KeyError(f"domain_key {domain_key!r} missing from adata.obs")
                dom_set.update(a.obs[domain_key].astype(str).tolist())
            domains = sorted(dom_set)
        else:
            domains = [str(d) for d in domain_vocab]
        dom_to_idx = {d: i for i, d in enumerate(domains)}

        if time_points is None:
            if time_key is not None:
                raw_t = np.asarray([float(np.median(a.obs[time_key])) for a in adatas], dtype=np.float64)
            else:
                raw_t = np.arange(len(adatas), dtype=np.float64)
        else:
            raw_t = np.asarray(time_points, dtype=np.float64)
        if len(raw_t) != len(adatas):
            raise ValueError("len(time_points) must match len(adatas).")

        t_min, t_max = float(raw_t.min()), float(raw_t.max())
        span = t_max - t_min
        norm_t = (raw_t - t_min) / span if span > 1e-12 else np.zeros_like(raw_t)

        rng = np.random.default_rng(seed)
        graphs: list[Graph] = []
        obs_ids: list[np.ndarray] = []
        for idx, a in enumerate(adatas):
            var_list = list(map(str, a.var_names))
            if var_list == genes:
                sub = a
            else:
                sub = a[:, genes]
            if max_cells is not None and sub.n_obs > max_cells:
                keep = np.sort(rng.choice(sub.n_obs, size=max_cells, replace=False))
                sub = sub[keep]

            X_src = sub.layers[count_layer] if count_layer is not None else sub.X
            X_np = _to_dense_float32(X_src)
            if spatial_key not in sub.obsm:
                raise KeyError(f"spatial_key {spatial_key!r} missing from adata.obsm")
            coords_np = np.asarray(sub.obsm[spatial_key], dtype=np.float32)

            if "size_factor" in sub.obs:
                sf_np = sub.obs["size_factor"].to_numpy(dtype=np.float32)
            else:
                libs = X_np.sum(axis=1)
                pos = libs[libs > 0]
                med = float(np.median(pos)) if len(pos) > 0 else 1.0
                sf_np = np.maximum(libs, 1.0) / max(med, 1.0)

            dom_str = sub.obs[domain_key].astype(str).to_numpy()
            dom_codes = np.asarray([dom_to_idx.get(d, 0) for d in dom_str], dtype=np.int64)

            tmp_obs = pd.DataFrame(
                {"domain": dom_codes, "size_factor": sf_np.astype(np.float32)},
                index=sub.obs_names.astype(str),
            )
            tmp = ad.AnnData(X=X_np, obs=tmp_obs)
            tmp.obsm["spatial"] = coords_np
            g = build_graph(tmp, k=min(k_neighbors, max(1, sub.n_obs - 1)), spatial_key="spatial", device=device)
            g.t_idx = idx
            g.t = float(norm_t[idx])
            graphs.append(g)
            obs_ids.append(np.asarray(sub.obs_names, dtype=str))

        return graphs, raw_t, norm_t, genes, domains, obs_ids

    def _raw_to_norm_time(self, t_values: np.ndarray) -> np.ndarray:
        assert self.time_points_raw is not None and self.time_points_norm is not None
        r_min = float(self.time_points_raw.min())
        r_max = float(self.time_points_raw.max())
        span = r_max - r_min
        if span <= 1e-12:
            return np.zeros_like(t_values, dtype=np.float32)
        return ((t_values - r_min) / span).astype(np.float32)

    def _capture_origins(self, graphs: Sequence[Graph], obs_ids: Sequence[np.ndarray]) -> None:
        assert self.encoder is not None and self.device is not None
        latent_map = encode_all(graphs, self.encoder, device=self.device, use_mu=True)
        self._origin_coords = [g.coords.detach().cpu() for g in graphs]
        self._origin_domains = [g.domain.detach().cpu() for g in graphs]
        self._origin_latents = [latent_map[i].detach().cpu() for i in range(len(graphs))]
        self._origin_size_factors = [
            (
                g.size_factor.detach().cpu()
                if g.size_factor is not None
                else torch.ones((g.coords.shape[0], 1), dtype=torch.float32)
            )
            for g in graphs
        ]
        self._origin_ids = [np.asarray(ids, dtype=str) for ids in obs_ids]

    def _make_anchor_fns(self, device: torch.device):
        assert self.time_points_norm is not None
        n_domains = len(self.domain_names)
        knots_t = np.asarray(self.time_points_norm, dtype=float)
        state_anchor = None
        geom_anchor = None

        if self.raw_config.get("anchor_state", False) or self.config.anchor_state:
            lat_stack = np.stack(
                [_nan_domain_means(z.to(device), d.to(device), n_domains)
                 for z, d in zip(self._origin_latents, self._origin_domains)],
                axis=0,
            )
            state_anchor = make_pcw_position(knots_t, lat_stack, device=device)

        if self.raw_config.get("anchor_geom", False) or self.config.anchor_geom:
            xyz_stack = np.stack(
                [_nan_domain_means(c.to(device), d.to(device), n_domains)
                 for c, d in zip(self._origin_coords, self._origin_domains)],
                axis=0,
            )
            geom_anchor = make_pcw_position(knots_t, xyz_stack, device=device)

        return state_anchor, geom_anchor

    def _decode_latent(
        self,
        z: torch.Tensor,
        size_factor: torch.Tensor,
        *,
        batch_size: int = 2048,
        readout: str = "expected",
    ) -> np.ndarray:
        assert self.decoder is not None
        outs = []
        with torch.no_grad():
            for start in range(0, z.shape[0], batch_size):
                end = min(start + batch_size, z.shape[0])
                dec_out = self.decoder(z[start:end], size_factor=size_factor[start:end])
                if readout == "mu":
                    val = dec_out["mu"]
                else:
                    val = self.decoder.mean(dec_out)
                outs.append(val.detach().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(
        self,
        adatas: Sequence[ad.AnnData],
        time_points: Sequence[float] | None = None,
        *,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        time_key: str | None = None,
        count_layer: str | None = None,
        period_names: Sequence[str] | None = None,
        max_cells: int | None = None,
        device: str | torch.device | None = None,
        verbose: bool = True,
    ) -> "DynaST":
        """Fit Stage 1 (ZINB-VAE) and Stage 2 (dual Neural ODEs) on snapshots."""
        cfg = self.config
        set_seed(cfg.seed)
        self.device = torch.device(device) if device is not None else get_device()

        graphs, raw_t, norm_t, genes, domains, obs_ids = self._prepare_snapshots(
            adatas,
            time_points,
            domain_key=domain_key,
            spatial_key=spatial_key,
            time_key=time_key,
            count_layer=count_layer,
            k_neighbors=cfg.k_neighbors,
            device=self.device,
            max_cells=max_cells,
            seed=cfg.seed,
        )
        self.genes = genes
        self.domain_names = domains
        self.period_names = (
            [str(p) for p in period_names]
            if period_names is not None
            else [f"t{t:g}" for t in raw_t]
        )
        self.time_points_raw = raw_t
        self.time_points_norm = norm_t
        self.n_times = len(graphs)
        self.coord_dim = int(graphs[0].coords.shape[1])

        self._build_networks(
            n_genes=len(genes),
            n_times=self.n_times,
            coord_dim=self.coord_dim,
            n_domains=len(domains),
            d_latent=cfg.d_latent,
            hidden=cfg.hidden,
            depth=cfg.depth,
            dom_emb_dim=cfg.dom_emb_dim,
            likelihood=cfg.decoder,
            predict_geometry=cfg.predict_geometry,
            use_batch_emb=False,
            device=self.device,
        )
        assert self.encoder is not None and self.decoder is not None and self.odefunc is not None

        if verbose:
            print(
                f"[DynaST] Stage 1: training {cfg.decoder}-VAE on "
                f"{sum(g.coords.shape[0] for g in graphs):,} cells x {len(genes)} genes "
                f"({cfg.pre_epochs} epochs, device={self.device})..."
            )
        pretrain_autoencoder_minibatch(
            graphs,
            self.encoder,
            self.decoder,
            epochs=cfg.pre_epochs,
            batch_size=cfg.pre_batch_size,
            lr=cfg.pre_lr,
            weight_decay=cfg.pre_weight_decay,
            lr_schedule="cosine",
            w_kl=cfg.w_kl,
            kl_warmup_epochs=cfg.kl_warmup_epochs,
            device=self.device,
            seed=cfg.seed,
            verbose=verbose,
        )
        latent_states = encode_all(graphs, self.encoder, device=self.device, use_mu=True)

        visible_idx = list(range(len(graphs)))
        if verbose:
            mode_desc = "dual Neural ODEs" if self.flowfunc is not None else "latent Neural ODE"
            print(
                f"[DynaST] Stage 2: training {mode_desc} across {len(domains)} domains "
                f"({cfg.dyn_epochs} epochs, state_mode={cfg.state_mode})..."
            )
        train_dynamics(
            graphs,
            latent_states,
            self.encoder,
            self.decoder,
            self.odefunc,
            self.flowfunc,
            visible_idx=visible_idx,
            n_domains=len(domains),
            time_points=norm_t.tolist(),
            device=self.device,
            epochs=cfg.dyn_epochs,
            lr=cfg.dyn_lr,
            w_state=cfg.w_state,
            w_geom=cfg.w_geom,
            w_fused=cfg.w_fused,
            w_kin=cfg.w_kin,
            w_tv=cfg.w_smooth,
            loss_n_cap=cfg.loss_n_cap,
            finetune_encoder=cfg.finetune_encoder,
            finetune_decoder=cfg.finetune_decoder,
            anchor_state=cfg.anchor_state,
            anchor_geom=cfg.anchor_geom,
            state_mode=cfg.state_mode,
            domain_ot=cfg.domain_ot,
            origin_mode=cfg.origin_mode,
            verbose=verbose,
        )

        self.raw_config = {
            "d_latent": cfg.d_latent,
            "k": cfg.k_neighbors,
            "G": len(genes),
            "T": self.n_times,
            "C": self.coord_dim,
            "n_domains": len(domains),
            "decoder": cfg.decoder,
            "stage1_decoder_name": cfg.decoder,
            "path": "B" if cfg.predict_geometry else "A",
            "scvi_encoder": True,
            "scvi_batch_correction": False,
            "dom_emb_dim": cfg.dom_emb_dim,
            "state_mode": cfg.state_mode,
            "dynamics_origin_mode": cfg.origin_mode,
            "domain_ot": cfg.domain_ot,
            "w_smooth": cfg.w_smooth,
            "anchor_geom": cfg.anchor_geom,
            "anchor_state": cfg.anchor_state,
            "visible_idx": visible_idx,
            "target_idx": None,
            "hidden": cfg.hidden,
            "depth": cfg.depth,
            "domain_key": domain_key,
            "spatial_key": spatial_key,
        }
        self.meta = {
            "genes": genes,
            "domain_names": domains,
            "n_domains": len(domains),
            "period_names": self.period_names,
            "time_points": norm_t.tolist(),
            "time_points_raw": raw_t.tolist(),
        }
        self._capture_origins(graphs, obs_ids)
        return self

    def attach_origins(
        self,
        adatas: Sequence[ad.AnnData],
        *,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        count_layer: str | None = None,
        max_cells: int | None = None,
    ) -> "DynaST":
        """Attach origin ``AnnData`` snapshots to a loaded model for prediction."""
        self._ensure_fitted()
        assert self.device is not None and self.time_points_raw is not None
        graphs, _, _, _, _, obs_ids = self._prepare_snapshots(
            adatas,
            self.time_points_raw.tolist(),
            domain_key=domain_key,
            spatial_key=spatial_key,
            count_layer=count_layer,
            gene_names=self.genes,
            domain_vocab=self.domain_names,
            k_neighbors=int(self.raw_config.get("k", self.config.k_neighbors)),
            device=self.device,
            max_cells=max_cells,
            seed=self.config.seed,
        )
        self._capture_origins(graphs, obs_ids)
        return self

    def _interp_spatial_scaling(self, t_norm: float) -> tuple[np.ndarray, np.ndarray] | None:
        scaling = self.meta.get("spatial_scaling")
        if not scaling or self.time_points_norm is None or len(scaling) != len(self.time_points_norm):
            return None
        tp = np.asarray(self.time_points_norm, dtype=np.float64)
        mins_stack = np.stack([np.asarray(s["mins"], dtype=np.float32) for s in scaling], axis=0)
        rng_stack = np.stack([np.asarray(s["ranges"], dtype=np.float32) for s in scaling], axis=0)
        mins = np.asarray([np.interp(t_norm, tp, mins_stack[:, c]) for c in range(mins_stack.shape[1])], dtype=np.float32)
        ranges = np.asarray([np.interp(t_norm, tp, rng_stack[:, c]) for c in range(rng_stack.shape[1])], dtype=np.float32)
        return mins, ranges

    @torch.no_grad()
    def predict(
        self,
        t_eval: float | Sequence[float],
        *,
        origin: str | int = "nearest",
        origin_adatas: Sequence[ad.AnnData] | None = None,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        max_cells: int | None = None,
        batch_size: int = 2048,
        readout: str = "expected",
        restore_spatial_scaling: bool = True,
        stack: bool = False,
        seed: int = 0,
    ) -> ad.AnnData | list[ad.AnnData]:
        """Query the continuous 4D tissue at arbitrary time point(s) ``t_eval``.

        ``t_eval`` uses the same physical units as ``time_points`` passed to
        :meth:`fit` (e.g. hours AEL, embryonic days, or pseudotime).
        """
        self._ensure_fitted()
        assert self.device is not None and self.odefunc is not None and self.time_points_raw is not None
        assert self.time_points_norm is not None

        if origin_adatas is not None:
            self.attach_origins(
                origin_adatas,
                domain_key=domain_key,
                spatial_key=spatial_key,
                max_cells=max_cells,
            )
        if not self._origin_coords:
            raise RuntimeError(
                "No origin snapshots attached. Pass origin_adatas=[...] or call .attach_origins()."
            )

        scalar_input = np.ndim(t_eval) == 0
        t_raw_arr = np.atleast_1d(np.asarray(t_eval, dtype=np.float64))
        t_norm_arr = self._raw_to_norm_time(t_raw_arr)

        state_mode = str(self.raw_config.get("state_mode", self.config.state_mode))
        if state_mode == "post_aggregate":
            state_mode = "cell"
        n_domains = len(self.domain_names)
        state_anchor, geom_anchor = self._make_anchor_fns(self.device)
        dom_names_arr = np.asarray(self.domain_names, dtype=object)

        rng = np.random.default_rng(seed)
        origin_sub_idx: dict[int, np.ndarray] = {}

        def _get_origin(oi: int):
            if oi not in origin_sub_idx:
                n_total = self._origin_coords[oi].shape[0]
                if max_cells is not None and n_total > max_cells:
                    origin_sub_idx[oi] = np.sort(rng.choice(n_total, size=max_cells, replace=False))
                else:
                    origin_sub_idx[oi] = np.arange(n_total)
            sel = origin_sub_idx[oi]
            coords = self._origin_coords[oi][sel].to(self.device)
            dom = self._origin_domains[oi][sel].to(self.device)
            lat = self._origin_latents[oi][sel].to(self.device)
            sf = self._origin_size_factors[oi][sel].to(self.device)
            ids = self._origin_ids[oi][sel]
            return coords, dom, lat, sf, ids

        # Assign each query time to an origin snapshot
        obs_raw = self.time_points_raw
        chosen_origins: list[int] = []
        for tr in t_raw_arr:
            if isinstance(origin, int):
                chosen_origins.append(origin)
            elif origin == "first":
                chosen_origins.append(0)
            elif origin == "nearest":
                dists = np.abs(obs_raw - tr)
                chosen_origins.append(int(np.argmin(dists)))
            else:
                raise ValueError("origin must be 'nearest', 'first', or an integer snapshot index.")

        # Group queries by origin so ODE integration happens in clean batches
        frames: list[ad.AnnData | None] = [None] * len(t_raw_arr)
        by_origin: dict[int, list[int]] = {}
        for pos, oi in enumerate(chosen_origins):
            by_origin.setdefault(oi, []).append(pos)

        self.odefunc.eval()
        if self.flowfunc is not None:
            self.flowfunc.eval()

        for oi, positions in by_origin.items():
            coords0, dom0, z0_cell, sf0, ids0 = _get_origin(oi)
            t_o = float(self.time_points_norm[oi])

            if state_mode == "domain":
                z_init = aggregate_domains(z0_cell, dom0, n_domains)
                dom_ode = None
            else:
                z_init = z0_cell
                dom_ode = dom0

            pos_arr = np.asarray(positions, dtype=int)
            t_group = t_norm_arr[pos_arr]
            fwd_mask = t_group >= t_o
            bwd_mask = ~fwd_mask

            def _integrate_branch(branch_positions: np.ndarray, branch_times: np.ndarray):
                if len(branch_positions) == 0:
                    return
                order = np.argsort(branch_times) if branch_times[0] >= t_o else np.argsort(-branch_times)
                ordered_pos = branch_positions[order]
                ordered_t = branch_times[order]
                # Prepend origin knot t_o and ensure strict monotonicity in float32
                is_bwd = bool(branch_times[0] < t_o)
                knots = np.concatenate(([t_o], branch_times.astype(np.float64))).astype(np.float32)
                unique_t, inv = np.unique(knots, return_inverse=True)
                if is_bwd:
                    unique_t = unique_t[::-1].copy()
                    inv = (len(unique_t) - 1) - inv
                if len(unique_t) == 1:
                    z_traj = z_init.unsqueeze(0)
                    x_traj = coords0.unsqueeze(0)
                else:
                    t_tensor = torch.as_tensor(unique_t, dtype=torch.float32, device=self.device)
                    z_traj = predict_state(
                        self.odefunc,
                        z_init,
                        t_tensor,
                        device=self.device,
                        anchor_fn=state_anchor,
                        dom_ids=dom_ode,
                    )
                    if self.flowfunc is not None:
                        x_traj = predict_coords(
                            self.flowfunc,
                            coords0,
                            t_tensor,
                            device=self.device,
                            dom_ids=dom0,
                            anchor_fn=geom_anchor,
                        )
                    else:
                        x_traj = coords0.unsqueeze(0).expand(len(unique_t), -1, -1)

                for j, out_idx in enumerate(branch_positions):
                    k = int(inv[j + 1])
                    z_step = z_traj[k][dom0] if state_mode == "domain" else z_traj[k]
                    x_step = x_traj[k].detach().cpu().numpy().astype(np.float32)
                    expr = self._decode_latent(
                        z_step, sf0, batch_size=batch_size, readout=readout
                    )
                    log1p = _normalize_log1p_matrix(expr)
                    dom_np = dom_names_arr[dom0.detach().cpu().numpy()]
                    t_raw_val = float(t_raw_arr[out_idx])
                    t_norm_val = float(t_norm_arr[out_idx])
                    obs_df = pd.DataFrame(
                        {
                            "domain": pd.Categorical(dom_np, categories=self.domain_names),
                            "time": np.full(len(dom_np), t_raw_val, dtype=np.float32),
                            "time_norm": np.full(len(dom_np), t_norm_val, dtype=np.float32),
                            "origin_index": np.full(len(dom_np), oi, dtype=np.int32),
                            "origin_time": np.full(len(dom_np), float(obs_raw[oi]), dtype=np.float32),
                            "cell_id": ids0,
                        }
                    )
                    ad_out = ad.AnnData(
                        X=expr,
                        obs=obs_df,
                        var=pd.DataFrame(index=self.genes),
                        layers={"log1p_norm": log1p},
                    )
                    scaling_pair = self._interp_spatial_scaling(t_norm_val) if restore_spatial_scaling else None
                    if scaling_pair is not None:
                        mins, ranges = scaling_pair
                        ad_out.obsm["spatial_norm"] = x_step
                        ad_out.obsm["spatial"] = (x_step * ranges + mins).astype(np.float32)
                    else:
                        ad_out.obsm["spatial"] = x_step
                    ad_out.obsm["latent_z"] = z_step.detach().cpu().numpy().astype(np.float32)
                    frames[out_idx] = ad_out

            if np.any(fwd_mask):
                _integrate_branch(pos_arr[fwd_mask], t_group[fwd_mask])
            if np.any(bwd_mask):
                _integrate_branch(pos_arr[bwd_mask], t_group[bwd_mask])

        out_frames = [f for f in frames if f is not None]
        if scalar_input:
            return out_frames[0]
        if stack:
            return ad.concat(out_frames, join="outer", index_unique="-")
        return out_frames

    def evaluate_loto(
        self,
        adatas: Sequence[ad.AnnData],
        time_points: Sequence[float] | None = None,
        *,
        target_idx: int,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        count_layer: str | None = None,
        eval_clean_target: bool = False,
        fgw_alpha: float = 0.3,
        svg_topk: int | None = 500,
        return_arrays: bool = False,
        device: str | torch.device | None = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Run a leave-one-time-out (LOTO) evaluation holding out ``target_idx``."""
        cfg = self.config
        set_seed(cfg.seed)
        dev = torch.device(device) if device is not None else get_device()
        graphs, raw_t, norm_t, genes, domains, _ = self._prepare_snapshots(
            adatas,
            time_points,
            domain_key=domain_key,
            spatial_key=spatial_key,
            count_layer=count_layer,
            k_neighbors=cfg.k_neighbors,
            device=dev,
            seed=cfg.seed,
        )
        for i, a in enumerate(adatas):
            if "mu_true" in a.layers:
                mu = _to_dense_float32(a.layers["mu_true"])
                graphs[i].mu_clean = torch.as_tensor(mu, dtype=torch.float32, device=dev)

        visible_idx = [i for i in range(len(graphs)) if i != target_idx]
        vis_graphs = [graphs[i] for i in visible_idx]

        self._build_networks(
            n_genes=len(genes),
            n_times=len(graphs),
            coord_dim=int(graphs[0].coords.shape[1]),
            n_domains=len(domains),
            d_latent=cfg.d_latent,
            hidden=cfg.hidden,
            depth=cfg.depth,
            dom_emb_dim=cfg.dom_emb_dim,
            likelihood=cfg.decoder,
            predict_geometry=cfg.predict_geometry,
            use_batch_emb=False,
            device=dev,
        )
        assert self.encoder is not None and self.decoder is not None and self.odefunc is not None

        pretrain_autoencoder_minibatch(
            vis_graphs,
            self.encoder,
            self.decoder,
            epochs=cfg.pre_epochs,
            batch_size=cfg.pre_batch_size,
            lr=cfg.pre_lr,
            weight_decay=cfg.pre_weight_decay,
            lr_schedule="cosine",
            w_kl=cfg.w_kl,
            kl_warmup_epochs=cfg.kl_warmup_epochs,
            device=dev,
            seed=cfg.seed,
            verbose=verbose,
        )
        latent_states = encode_all(graphs, self.encoder, device=dev, use_mu=True)
        train_dynamics(
            graphs,
            latent_states,
            self.encoder,
            self.decoder,
            self.odefunc,
            self.flowfunc,
            visible_idx=visible_idx,
            n_domains=len(domains),
            time_points=norm_t.tolist(),
            device=dev,
            epochs=cfg.dyn_epochs,
            lr=cfg.dyn_lr,
            w_state=cfg.w_state,
            w_geom=cfg.w_geom,
            w_fused=cfg.w_fused,
            w_kin=cfg.w_kin,
            w_tv=cfg.w_smooth,
            loss_n_cap=cfg.loss_n_cap,
            finetune_encoder=cfg.finetune_encoder,
            finetune_decoder=cfg.finetune_decoder,
            anchor_state=cfg.anchor_state,
            anchor_geom=cfg.anchor_geom,
            state_mode=cfg.state_mode,
            domain_ot=cfg.domain_ot,
            origin_mode=cfg.origin_mode,
            verbose=verbose,
        )
        return _evaluate_loto(
            graphs,
            self.encoder,
            self.decoder,
            self.odefunc,
            self.flowfunc,
            target_idx=target_idx,
            n_domains=len(domains),
            time_points=norm_t.tolist(),
            device=dev,
            fgw_alpha=fgw_alpha,
            svg_topk=svg_topk,
            anchor_state=cfg.anchor_state,
            anchor_geom=cfg.anchor_geom,
            eval_clean_target=eval_clean_target,
            return_arrays=return_arrays,
            state_mode=cfg.state_mode,
            domain_ot=cfg.domain_ot,
        )

    # ------------------------------------------------------------------
    # Serialization (forward + legacy CLI checkpoint compatible)
    # ------------------------------------------------------------------
    def save(self, ckpt_dir: str | Path, *, save_origins: bool = True) -> Path:
        """Save model weights, metadata, and (optionally) origin snapshots."""
        self._ensure_fitted()
        assert self.encoder is not None and self.decoder is not None and self.odefunc is not None
        out = Path(ckpt_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "decoder": self.decoder.state_dict(),
                "odefunc": self.odefunc.state_dict(),
                "flowfunc": None if self.flowfunc is None else self.flowfunc.state_dict(),
                "config": self.raw_config,
            },
            out / "model_checkpoint.pt",
        )
        torch.save({"encoder": self.encoder.state_dict()}, out / "stage1_checkpoint.pt")
        (out / "meta.json").write_text(
            json.dumps({"meta": self.meta, "config": self.raw_config, "perf": self.perf}, indent=2) + "\n",
            encoding="utf-8",
        )
        if save_origins and self._origin_coords:
            torch.save(
                {
                    "coords": self._origin_coords,
                    "domains": self._origin_domains,
                    "latents": self._origin_latents,
                    "size_factors": self._origin_size_factors,
                    "obs_ids": [ids.tolist() for ids in self._origin_ids],
                },
                out / "origins.pt",
            )
        return out

    @classmethod
    def load(
        cls,
        ckpt_dir: str | Path,
        *,
        origin_adatas: Sequence[ad.AnnData] | None = None,
        domain_key: str = "domain",
        spatial_key: str = "spatial",
        max_cells: int | None = None,
        device: str | torch.device | None = None,
    ) -> "DynaST":
        """Load a DynaST checkpoint (new API or legacy ``run_real`` format)."""
        path = Path(ckpt_dir)
        dev = torch.device(device) if device is not None else get_device()
        ckpt = torch.load(path / "model_checkpoint.pt", map_location=dev)
        meta_blob = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        raw_cfg = dict(ckpt.get("config", meta_blob.get("config", {})))
        meta = dict(meta_blob.get("meta", meta_blob))

        likelihood = raw_cfg.get("stage1_decoder_name") or raw_cfg.get("decoder", "ZINB")
        predict_geom = raw_cfg.get("path", "B") == "B" and ckpt.get("flowfunc") is not None
        use_batch = bool(raw_cfg.get("scvi_batch_correction", False))
        hidden = int(raw_cfg.get("hidden", 256))
        depth = int(raw_cfg.get("depth", 2))
        d_latent = int(raw_cfg.get("d_latent", 32))
        dom_emb_dim = int(raw_cfg.get("dom_emb_dim", 8))

        cfg = DynaSTConfig(
            d_latent=d_latent,
            hidden=hidden,
            depth=depth,
            dom_emb_dim=dom_emb_dim,
            decoder=str(likelihood),
            predict_geometry=predict_geom,
            state_mode=str(raw_cfg.get("state_mode", "domain")),
            domain_ot=raw_cfg.get("domain_ot"),
            origin_mode=str(raw_cfg.get("dynamics_origin_mode", "first")),
            anchor_geom=bool(raw_cfg.get("anchor_geom", False)),
            anchor_state=bool(raw_cfg.get("anchor_state", False)),
            k_neighbors=int(raw_cfg.get("k", 12)),
        )
        obj = cls(cfg)
        obj.device = dev
        obj.raw_config = raw_cfg
        obj.meta = meta
        obj.perf = dict(meta_blob.get("perf", {}))
        obj.genes = [str(g) for g in meta.get("genes", [])]
        obj.domain_names = [str(d) for d in meta.get("domain_names", [])]
        obj.period_names = [str(p) for p in meta.get("period_names", [])]
        t_norm = meta.get("time_points", [])
        t_raw = meta.get("time_points_raw", t_norm)
        obj.time_points_norm = np.asarray(t_norm, dtype=np.float64)
        obj.time_points_raw = np.asarray(t_raw, dtype=np.float64)
        obj.n_times = int(raw_cfg.get("T", len(t_norm)))
        obj.coord_dim = int(raw_cfg.get("C", 3))

        obj._build_networks(
            n_genes=int(raw_cfg.get("G", len(obj.genes))),
            n_times=obj.n_times,
            coord_dim=obj.coord_dim,
            n_domains=int(raw_cfg.get("n_domains", len(obj.domain_names))),
            d_latent=d_latent,
            hidden=hidden,
            depth=depth,
            dom_emb_dim=dom_emb_dim,
            likelihood=str(likelihood),
            predict_geometry=predict_geom,
            use_batch_emb=use_batch,
            device=dev,
        )
        assert obj.encoder is not None and obj.decoder is not None and obj.odefunc is not None
        obj.encoder.load_state_dict(ckpt["encoder"])
        obj.decoder.load_state_dict(ckpt["decoder"])
        obj.odefunc.load_state_dict(ckpt["odefunc"])
        if obj.flowfunc is not None and ckpt.get("flowfunc") is not None:
            obj.flowfunc.load_state_dict(ckpt["flowfunc"])
        obj.encoder.eval()
        obj.decoder.eval()
        obj.odefunc.eval()
        if obj.flowfunc is not None:
            obj.flowfunc.eval()

        origins_pt = path / "origins.pt"
        if origins_pt.exists():
            orig = torch.load(origins_pt, map_location="cpu")
            obj._origin_coords = list(orig["coords"])
            obj._origin_domains = list(orig["domains"])
            obj._origin_latents = list(orig["latents"])
            obj._origin_size_factors = list(orig["size_factors"])
            obj._origin_ids = [np.asarray(x, dtype=str) for x in orig["obs_ids"]]
        elif origin_adatas is not None:
            obj.attach_origins(
                origin_adatas,
                domain_key=domain_key,
                spatial_key=spatial_key,
                max_cells=max_cells,
            )
        return obj


__all__ = ["DynaST", "DynaSTConfig"]
