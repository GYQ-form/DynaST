"""Compressed ``AnnData`` (``.h5ad``) serialization helpers for 4D trajectories and held-out LOTO predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# npz array keys per source: (coords, expression, domain-index).
_SOURCE_KEYS = {
    "truth":    ("X_true", "x_true", "domain_true"),
    "model":    ("X_pred", "x_hat",  "domain_pred"),
    "baseline": ("X_lin",  "x_lin",  "domain_pred"),
}
_DOMAIN_KEY_CANDIDATES = {
    "truth": ("domain_true", "domain_truth"),
    "model": ("domain_model", "domain_pred"),
    "baseline": ("domain_baseline", "domain_pred"),
}
# obs['source'] value used to mark "this is a raw, single-source file".
SOURCE_OBS_KEY = "source"

# default on-disk compression for every h5ad we write.  gzip keeps these
# (mostly sparse / categorical) files small — without it an h5ad can be several
# times larger than the equivalent compressed npz.
_COMPRESSION = "gzip"
_COMPRESSION_OPTS = 4


def write_adata(adata, path: "str | Path", compression: "str | None" = _COMPRESSION,
                compression_opts=_COMPRESSION_OPTS) -> Path:
    """Write an ``AnnData`` object to ``path`` with gzip compression enabled by default."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression=compression,
                     compression_opts=compression_opts)
    return path


def prediction_arrays_to_adata(arrays: dict):
    """Assemble ``loto_prediction.npz`` arrays (``truth``, ``model``, ``baseline``) into a unified ``AnnData`` annotated via ``obs["source"]``.
    """
    import anndata as ad
    import pandas as pd

    gene_names = arrays.get("gene_names")
    domain_names = arrays.get("domain_names")

    def _domain_key(source: str) -> str | None:
        for key in _DOMAIN_KEY_CANDIDATES[source]:
            if key in arrays:
                return key
        return None

    present = [s for s, (c, e, _d) in _SOURCE_KEYS.items()
               if c in arrays and e in arrays and _domain_key(s) is not None]
    if not present:
        raise ValueError("no usable source arrays (need X_*/x_*/domain_*)")

    n_genes = arrays[_SOURCE_KEYS[present[0]][1]].shape[1]
    if gene_names is None or len(gene_names) != n_genes:
        gene_names = np.array([f"gene{i}" for i in range(n_genes)], dtype=object)
    gene_names = np.asarray(gene_names, dtype=object).astype(str)

    Xs, coords, dom_strs, src_labels = [], [], [], []
    for s in present:
        ck, ek, _dk = _SOURCE_KEYS[s]
        dk = _domain_key(s)
        E = np.asarray(arrays[ek], dtype=np.float32)
        C = np.asarray(arrays[ck], dtype=np.float32)
        di = np.asarray(arrays[dk], dtype=int)
        if C.shape[0] != E.shape[0] or di.shape[0] != E.shape[0]:
            raise ValueError(
                f"source {s!r} has inconsistent lengths: "
                f"{ck}={C.shape[0]}, {ek}={E.shape[0]}, {dk}={di.shape[0]}")
        if domain_names is not None and len(domain_names) > 0:
            dn = np.asarray(domain_names, dtype=object).astype(str)
            di = np.clip(di, 0, len(dn) - 1)
            ds = dn[di]
        else:
            ds = np.array([f"domain{i}" for i in di], dtype=object)
        Xs.append(E)
        coords.append(C)
        dom_strs.append(ds)
        src_labels.append(np.full(E.shape[0], s, dtype=object))

    X = np.concatenate(Xs, axis=0)
    spatial = np.concatenate(coords, axis=0).astype(np.float32)
    obs = pd.DataFrame({
        SOURCE_OBS_KEY: pd.Categorical(np.concatenate(src_labels),
                                       categories=present),
        "domain": pd.Categorical(np.concatenate(dom_strs)),
    })
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = gene_names
    adata.obsm["spatial"] = spatial
    return adata


def npz_to_h5ad(npz_path: str | Path, h5ad_path: str | Path | None = None) -> Path:
    """Convert a saved ``loto_prediction.npz`` archive on disk into a compressed ``.h5ad`` file."""
    npz_path = Path(npz_path)
    if h5ad_path is None:
        h5ad_path = npz_path.with_suffix(".h5ad")
    h5ad_path = Path(h5ad_path)
    npz = np.load(npz_path, allow_pickle=True)
    arrays = {k: npz[k] for k in npz.files}
    adata = prediction_arrays_to_adata(arrays)
    return write_adata(adata, h5ad_path)


def aligned_period_to_adata(period: str, data_root: "Path | None" = None):
    """Construct a registered ``AnnData`` snapshot for ``period`` exposing both aligned ``obsm["spatial"]`` and raw ``obsm["spatial_raw"]`` coordinates.
    """
    import json

    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    if data_root is None:
        from dynast.utils import data_dir
        data_root = data_dir() / "real" / "drosophila"
    data_root = Path(data_root)

    al = np.load(data_root / "aligned" / f"{period}.npz", allow_pickle=True)
    xn = np.load(data_root / "processed" / f"{period}_Xn.npz", allow_pickle=True)
    me = np.load(data_root / "processed" / f"{period}_meta.npz", allow_pickle=True)
    genes = json.load(open(data_root / "processed" / "intersection.json"))["genes"]

    X = sp.csr_matrix((xn["data"], xn["indices"], xn["indptr"]),
                      shape=tuple(xn["shape"]))
    obs = pd.DataFrame({"domain": pd.Categorical([str(a) for a in me["ann"]])})
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = np.asarray(genes, dtype=object).astype(str)
    adata.obsm["spatial"] = np.asarray(al["spatial"], dtype=np.float32)
    adata.obsm["spatial_raw"] = np.asarray(al["spatial_raw"], dtype=np.float32)
    return adata


def save_aligned_h5ad(period: str, data_root: "Path | None" = None,
                      out_path: "str | Path | None" = None) -> Path:
    """Export a single registered developmental period as a self-contained compressed ``.h5ad`` file."""
    if data_root is None:
        from dynast.utils import data_dir
        data_root = data_dir() / "real" / "drosophila"
    data_root = Path(data_root)
    if out_path is None:
        out_path = data_root / "aligned" / f"{period}.h5ad"
    adata = aligned_period_to_adata(period, data_root=data_root)
    return write_adata(adata, out_path)


def save_all_aligned_h5ad(periods=None, data_root: "Path | None" = None):
    """Export all registered developmental periods to individual ``.h5ad`` files and return their paths."""
    import json

    if data_root is None:
        from dynast.utils import data_dir
        data_root = data_dir() / "real" / "drosophila"
    data_root = Path(data_root)
    if periods is None:
        manifest = json.load(open(data_root / "aligned" / "manifest.json"))
        periods = list(manifest["periods"].keys())
    out = []
    for p in periods:
        path = save_aligned_h5ad(p, data_root=data_root)
        print(f"saved {p:>10} -> {path}  ({path.stat().st_size / 1e6:.1f} MB)")
        out.append(path)
    return out


def main():
    """Command-line entry point to export registered periods as compressed ``.h5ad`` files."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Save each registered period as a compressed h5ad file for visualization")
    ap.add_argument("--periods", nargs="*", default=None,
                    help="Period names (e.g. L1 L2); defaults to all periods in manifest")
    ap.add_argument("--data-root", default=None,
                    help="Data root directory (default: data/real/drosophila)")
    args = ap.parse_args()
    save_all_aligned_h5ad(periods=args.periods, data_root=args.data_root)


if __name__ == "__main__":
    main()
