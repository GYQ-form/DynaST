"""Data access layer for the integrated 4D Dash viewer."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from dynast.data.align_drosophila import PERIOD_TIME
from dynast.data.h5ad_io import SOURCE_OBS_KEY
from dynast.utils import data_dir, results_dir
from dynast.viz.domain_mesh import domain_color_map, parse_domains_arg


PRED_SOURCE_LABELS = {"truth": "Observed", "model": "DynaST", "baseline": "Linear baseline"}
KNOWN_GENES = [
    "twi", "sna", "eve", "en", "hb", "Kr", "kni", "gt", "cad",
    "wg", "hh", "dpp", "N", "Dl", "Ser", "ptc", "ci", "arm",
    "tkv", "Mad", "Mef2", "elav", "repo", "srp", "byn", "crb",
    "hth", "br", "Act57B", "Mlc2", "wupA", "apolpp", "TotA", "Sdc",
    "Bacc", "His3.3B", "Cam", "Eno", "Gapdh2", "GlyP", "Nlp",
    "Rm62", "betaTub85D", "Lcp2", "Hsp68",
]


def _dense_col(X, idx):
    col = X[:, idx]
    if hasattr(col, "toarray"):
        col = col.toarray()
    return np.asarray(col, dtype=np.float32).reshape(-1)


def _parse_pred_period(path: Path):
    m = re.search(r"loto_(\d+)_(.+?)_normalized_aligned(?:_.+)?$",
                  path.parent.name)
    if not m:
        raise ValueError(f"cannot parse prediction path: {path}")
    return int(m.group(1)), m.group(2)


class DynaSTStore:
    """Load panel2 LOTO prediction h5ads for period/source/domain/gene queries."""

    def __init__(self, family="pred", *, result_tag="panel2", input_root=None,
                 obsm_key="spatial", max_points=20000, seed=0):
        import anndata as ad

        self.family = str(family)
        self.result_tag = result_tag
        self.obsm_key = obsm_key
        self.max_points = int(max_points)
        self.seed = int(seed)
        self._adata = {}
        self._source_masks = {}
        self._cache = {}
        self._rng = np.random.default_rng(seed)

        if self.family == "pred":
            root = Path(input_root) if input_root else (
                data_dir() / "real" / "drosophila" / "results")
            pattern = f"loto_*_normalized_aligned_{result_tag}/loto_prediction.h5ad"
            paths = sorted(root.glob(pattern), key=lambda p: _parse_pred_period(p)[0])
            if not paths:
                raise FileNotFoundError(f"no prediction h5ad matched {root / pattern}")
            self._period_paths = {}
            self._target_idx = {}
            for path in paths:
                target_idx, period = _parse_pred_period(path)
                self._period_paths[period] = path
                self._target_idx[period] = int(target_idx)
            self._periods = sorted(self._period_paths, key=lambda p: PERIOD_TIME[p])
            for period in self._periods:
                self._adata[period] = ad.read_h5ad(self._period_paths[period])
            self._add_initial_period_if_available()
        else:
            raise ValueError("DynaSTStore supports only family='pred'")

        self._build_indices()

    def _add_initial_period_if_available(self):
        """Add the shared start period as truth/model/baseline copies.

        LOTO predictions only store held-out periods. At the first observed
        period, model and baseline are the common start cloud, so all sources
        should display the same real E14-16h data.
        """
        initial = "E14-16h"
        if initial in self._adata or not self._adata:
            return

        import anndata as ad
        import json
        import pandas as pd
        import scipy.sparse as sp

        root = data_dir() / "real" / "drosophila"
        counts_path = root / "processed" / f"{initial}_counts.npz"
        meta_path = root / "processed" / f"{initial}_meta.npz"
        genes_path = root / "processed" / "intersection.json"
        aligned_path = root / "aligned" / f"{initial}.npz"
        if not (counts_path.exists() and meta_path.exists()
                and genes_path.exists() and aligned_path.exists()):
            return

        ref_period = self._periods[0]
        ref = self._adata[ref_period]
        panel_genes = np.asarray(ref.var_names, dtype=object).astype(str)
        genes = np.asarray(json.load(open(genes_path))["genes"],
                           dtype=object).astype(str)
        gpos = {g: i for i, g in enumerate(genes)}
        missing = [g for g in panel_genes if g not in gpos]
        if missing:
            raise KeyError(
                f"{initial}: {len(missing)} panel genes missing from counts cache")
        col_idx = np.asarray([gpos[g] for g in panel_genes], dtype=int)

        z = np.load(counts_path, allow_pickle=True)
        X_all = sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                              shape=tuple(z["shape"]))
        meta = np.load(meta_path, allow_pickle=True)
        coords_all = np.asarray(np.load(aligned_path, allow_pickle=True)["spatial"],
                                dtype=np.float32)
        domains_all = np.asarray(meta["ann"], dtype=object).astype(str)

        ref_domains = set(ref.obs["domain"].astype(str).unique())
        keep = np.isin(domains_all, np.asarray(sorted(ref_domains), dtype=str))
        X = X_all[keep][:, col_idx].astype(np.float32)
        coords = coords_all[keep]
        domains = domains_all[keep]

        sources = ["truth", "model", "baseline"]
        X_stack = sp.vstack([X, X, X], format="csr")
        obs_index = [
            f"{src}_{i}" for src in sources for i in range(X.shape[0])
        ]
        obs = pd.DataFrame({
            SOURCE_OBS_KEY: pd.Categorical(
                np.repeat(np.asarray(sources, dtype=object), X.shape[0]),
                categories=sources),
            "domain": pd.Categorical(np.tile(domains, len(sources))),
        }, index=obs_index)
        a0 = ad.AnnData(X=X_stack, obs=obs)
        a0.var_names = panel_genes
        a0.obsm[self.obsm_key] = np.vstack([coords, coords, coords]).astype(np.float32)

        self._adata[initial] = a0
        self._period_paths[initial] = None
        self._target_idx[initial] = 0
        self._periods = sorted(self._adata, key=lambda p: PERIOD_TIME[p])

    def _build_indices(self):
        all_domains = set()
        common_genes = None
        for period, adata in self._adata.items():
            if self.obsm_key not in adata.obsm:
                raise KeyError(f"{period}: obsm['{self.obsm_key}'] not found")
            if "domain" in adata.obs:
                all_domains.update(adata.obs["domain"].astype(str).unique())
            genes = set(map(str, adata.var_names))
            common_genes = genes if common_genes is None else common_genes & genes
            src = adata.obs[SOURCE_OBS_KEY].astype(str).to_numpy()
            self._source_masks[period] = {
                s: (src == s)
                for s in ["truth", "model", "baseline"]
                if np.any(src == s)
            }
        self._domains = sorted(all_domains)
        self._genes = sorted(common_genes or [])
        self._color_map = domain_color_map(self._domains)
        self._gpos = {
            p: {str(g): i for i, g in enumerate(a.var_names)}
            for p, a in self._adata.items()
        }

    def periods(self):
        return list(self._periods)

    def sources(self, period):
        return list(self._source_masks[period])

    def source_label(self, source):
        return PRED_SOURCE_LABELS.get(source, source)

    def domains(self):
        return list(self._domains)

    def domain_colors(self):
        return dict(self._color_map)

    def genes(self):
        return list(self._genes)

    def time_of(self, period):
        return float(PERIOD_TIME[period])

    def default_genes(self, period, n=12):
        out = []
        if self.family == "pred":
            try:
                target_idx = self._target_idx[period]
                fp = (results_dir("03-drosophila") / "20260704a-gene-panel"
                      / f"loto_{target_idx}_{period}_lists" / "svg_pred.txt")
                if fp.exists():
                    for line in fp.read_text().splitlines():
                        g = line.strip()
                        if g in self._gpos[period] and g not in out:
                            out.append(g)
            except Exception:
                pass
        for g in KNOWN_GENES:
            if g in self._gpos[period] and g not in out:
                out.append(g)
            if len(out) >= n:
                return out[:n]
        for g in self._genes:
            if g not in out:
                out.append(g)
            if len(out) >= n:
                break
        return out[:n]

    def coords_domain(self, period, source, domains=None, *, max_points=None):
        key = ("coords_domain", period, source, tuple(parse_domains_arg(domains) or []),
               max_points)
        if key in self._cache:
            return self._cache[key]
        adata = self._adata[period]
        src_mask = self._source_masks[period][source]
        dom_all = adata.obs["domain"].astype(str).to_numpy()
        keep = src_mask.copy()
        selected = parse_domains_arg(domains)
        if selected is not None:
            keep &= np.isin(dom_all, np.asarray(selected, dtype=str))
        idx = np.where(keep)[0]
        cap = self.max_points if max_points is None else int(max_points)
        if cap and idx.size > cap:
            idx = self._rng.choice(idx, size=cap, replace=False)
            idx.sort()
        coords = np.asarray(adata.obsm[self.obsm_key], dtype=np.float32)[idx]
        if coords.shape[1] == 2:
            coords = np.column_stack([coords, np.zeros(coords.shape[0])])
        coords = coords[:, :3]
        dom = dom_all[idx].astype(str)
        self._cache[key] = (coords, dom, idx)
        return coords, dom, idx

    def expr(self, period, source, gene, domains=None, *, max_points=None):
        coords, dom, idx = self.coords_domain(
            period, source, domains, max_points=max_points)
        j = self._gpos[period].get(str(gene))
        if j is None:
            values = np.zeros(coords.shape[0], dtype=np.float32)
        else:
            values = _dense_col(self._adata[period].X, j)[idx]
        return values.astype(np.float32)

    def shell_coords(self, period, source=None, *, cap=6000):
        """Whole-period shell reference points for one source.

        The shell is independent of the selected domain subset, but it should
        follow the selected source so truth/model/baseline geometry can be
        compared without a shared outline masking their differences.
        """
        if source not in self._source_masks[period]:
            source = self.sources(period)[0]
        key = ("shell_coords", period, source, int(cap))
        if key in self._cache:
            return self._cache[key]
        adata = self._adata[period]
        idx = np.where(self._source_masks[period][source])[0]
        if cap and idx.size > int(cap):
            idx = self._rng.choice(idx, size=int(cap), replace=False)
            idx.sort()
        coords = np.asarray(adata.obsm[self.obsm_key], dtype=np.float32)[idx]
        if coords.shape[1] == 2:
            coords = np.column_stack([coords, np.zeros(coords.shape[0])])
        coords = coords[:, :3]
        self._cache[key] = coords
        return coords


class StoreRegistry:
    """Lazy cache for the Dash app prediction store."""

    def __init__(self, *, result_tag="panel2", input_root=None, obsm_key="spatial",
                 max_points=20000, seed=0):
        self.kw = dict(result_tag=result_tag, input_root=input_root,
                       obsm_key=obsm_key, max_points=max_points, seed=seed)
        self._stores = {}

    def get(self, family="pred"):
        family = "pred" if family is None else str(family)
        if family not in self._stores:
            self._stores[family] = DynaSTStore(family, **self.kw)
        return self._stores[family]
