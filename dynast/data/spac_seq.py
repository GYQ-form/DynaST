"""Loader for the SPAC-seq Day4/7/10 Stereo-seq tumour sections.

Layout under ``data/real/SPAC_seq_tumor/raw/<sample>/``::

    transcriptome/<sample>.h5           AnnData, CSR, 20 um bins x 13177 genes
    perturbation/<sample>.guide.h5      AnnData, dense, bins x 34 guides
    cellType/<sample>.annotation.json   {barcode_20um: cell_type}
    cluster/<sample>.cluster.json       {barcode_100um: niche_id 0..11}
    mapping/<sample>.mapping.csv        barcode_20um -> barcode_100um
    hAndE/<sample>_DAPI.tiff            registered DAPI image

Two join hazards, both verified across all six sections and handled here:

1. ``obs`` names carry a ``-<n>`` suffix inconsistently: present in the RNA file
   for some sections and only in the guide file for others. Never join RNA to
   guide on obs names. Coordinates are identical and unique within a section,
   so ``obsm/spatial`` is the reliable key.
2. Niches live on 100 um bins (~20k per section), cell types on 20 um bins
   (~500k). ``mapping.csv`` is the only bridge; it covers 100% of RNA bins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

SAMPLES = ("Day4_rep1", "Day4_rep2", "Day7_rep1", "Day7_rep2",
           "Day10_rep1", "Day10_rep2")
DAYS = (4, 7, 10)
N_NICHES = 12
NTC_GUIDE = "sgnon-targeting"
BIN_PITCH_UM = 20


@dataclass
class SpacSection:
    """One tumour section with expression, guides, and both label levels."""

    sample: str
    day: int
    replicate: str
    counts: sp.csr_matrix          # (n_bins, n_genes) int UMI
    genes: np.ndarray              # (n_genes,)
    coords: np.ndarray             # (n_bins, 2) int, 20 um pitch
    bin_ids: np.ndarray            # (n_bins,) barcode_20um as stored in RNA h5
    cell_type: np.ndarray          # (n_bins,) str
    niche: np.ndarray              # (n_bins,) int, -1 where unassigned
    guides: np.ndarray | None = None        # (n_guides,)
    guide_counts: sp.csr_matrix | None = None   # (n_bins, n_guides), RNA-aligned
    meta: dict = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return self.counts.shape[0]

    @property
    def n_genes(self) -> int:
        return self.counts.shape[1]

    def guide_assignment(self, min_umi: int = 1) -> np.ndarray:
        """Single-guide label per bin; '' if none or ambiguous (multi-guide)."""
        if self.guide_counts is None:
            raise ValueError("guide_counts not loaded")
        G = self.guide_counts >= min_umi
        n_hit = np.asarray(G.sum(axis=1)).ravel()
        out = np.full(self.n_bins, "", dtype=object)
        single = n_hit == 1
        if single.any():
            idx = np.asarray(G[single].argmax(axis=1)).ravel()
            out[single] = self.guides[idx]
        return out


def _read_str(node) -> np.ndarray:
    raw = node[:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in raw])


def _read_X(node) -> sp.csr_matrix:
    if isinstance(node, h5py.Dataset):
        return sp.csr_matrix(node[:])
    shape = tuple(int(v) for v in node.attrs["shape"])
    return sp.csr_matrix(
        (node["data"][:], node["indices"][:], node["indptr"][:]), shape=shape)


def _coord_key(coords: np.ndarray) -> np.ndarray:
    """Pack integer xy into one int64 so it can be used with np.isin/argsort."""
    x = coords[:, 0].astype(np.int64)
    y = coords[:, 1].astype(np.int64)
    return x * np.int64(1 << 32) + y


def load_section(
    raw_dir: str | Path,
    sample: str,
    *,
    with_guides: bool = True,
    with_labels: bool = True,
) -> SpacSection:
    raw_dir = Path(raw_dir)
    sdir = raw_dir / sample
    day = int(sample.split("_")[0].replace("Day", ""))

    with h5py.File(sdir / "transcriptome" / f"{sample}.h5", "r") as f:
        counts = _read_X(f["X"])
        genes = _read_str(f["var/_index"])
        bin_ids = _read_str(f["obs/_index"])
        coords = f["obsm/spatial"][:].astype(np.int64)

    sec = SpacSection(
        sample=sample, day=day, replicate=sample.split("_")[1],
        counts=counts, genes=genes, coords=coords, bin_ids=bin_ids,
        cell_type=np.full(len(bin_ids), "", dtype=object),
        niche=np.full(len(bin_ids), -1, dtype=np.int16),
    )

    if with_labels:
        mapping = pd.read_csv(sdir / "mapping" / f"{sample}.mapping.csv",
                              dtype=str)
        to100 = dict(zip(mapping["barcode_20um"], mapping["barcode_100um"]))

        ann = json.loads(
            (sdir / "cellType" / f"{sample}.annotation.json").read_text())
        sec.cell_type = np.array([ann.get(b, "") for b in bin_ids], dtype=object)

        clu = json.loads(
            (sdir / "cluster" / f"{sample}.cluster.json").read_text())
        sec.niche = np.array(
            [clu.get(to100.get(b, ""), -1) for b in bin_ids], dtype=np.int16)
        sec.meta["bin100_id"] = np.array(
            [to100.get(b, "") for b in bin_ids], dtype=object)

    if with_guides:
        gpath = sdir / "perturbation" / f"{sample}.guide.h5"
        if gpath.exists():
            with h5py.File(gpath, "r") as f:
                G = _read_X(f["X"])
                sec.guides = _read_str(f["var/_index"])
                g_coords = f["obsm/spatial"][:].astype(np.int64)
            # Align guide rows onto RNA rows by coordinate (see module docstring).
            gk, rk = _coord_key(g_coords), _coord_key(coords)
            order = np.argsort(gk)
            pos = np.searchsorted(gk[order], rk)
            pos = np.clip(pos, 0, len(order) - 1)
            row = order[pos]
            hit = gk[row] == rk
            aligned = G[row]
            if not hit.all():
                aligned = aligned.tolil()
                aligned[~hit] = 0
                aligned = aligned.tocsr()
            sec.guide_counts = sp.csr_matrix(aligned)
            sec.meta["guide_coord_hit_frac"] = float(hit.mean())

    return sec


def load_all(raw_dir: str | Path, samples=SAMPLES, **kw) -> list[SpacSection]:
    return [load_section(raw_dir, s, **kw) for s in samples]
