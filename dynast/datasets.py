"""Zenodo-backed tutorial dataset registry and SHA-256 verified downloaders.

Archives are cached locally under ``DYNAST_DATA_DIR`` (defaulting to
``~/.cache/dynast/datasets``) and extracted safely on first access.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Published Zenodo demo dataset record (https://doi.org/10.5281/zenodo.25473831).
ZENODO_RECORD_ID = "25473831"
ZENODO_DOI = f"10.5281/zenodo.{ZENODO_RECORD_ID}"


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable metadata specification for a downloadable DynaST demo archive.

    Parameters
    ----------
    key : str
        Short registry identifier (e.g., ``"simulation"``, ``"drosophila"``).
    archive : str
        Archive filename hosted on Zenodo (``.tar.gz``).
    subdir : str
        Local extraction subdirectory name inside ``cache_dir``.
    sha256 : str
        Expected hexadecimal SHA-256 checksum of the compressed archive.
    approx_size_mb : float
        Approximate download size in megabytes.
    description : str
        Concise summary of the biological system, gene panel, and bundled checkpoints.
    citation : str
        Primary literature citation for the dataset.
    expected_files : tuple[str, ...]
        Relative file paths verified after extraction.

    Attributes
    ----------
    url : str
        Direct Zenodo file-download URL constructed from :attr:`archive`.
    """

    key: str
    archive: str
    subdir: str
    sha256: str
    approx_size_mb: float
    description: str
    citation: str
    expected_files: tuple[str, ...]

    @property
    def url(self) -> str:
        """Direct Zenodo download URL for :attr:`archive`."""
        return (
            f"https://zenodo.org/records/{ZENODO_RECORD_ID}"
            f"/files/{self.archive}?download=1"
        )


REGISTRY: dict[str, DatasetSpec] = {
    "simulation": DatasetSpec(
        key="simulation",
        archive="simulation_twist_demo.tar.gz",
        subdir="simulation_twist_demo",
        sha256="ca85fb609b3ea244cfa1df6cef9c08cb6058299952fe04edaef3c0aaca0b868c",
        approx_size_mb=15.3,
        description=(
            "Synthetic 4D tissue benchmark (axial twist + growth, forced sine "
            "dynamics, ZINB counts) with pretrained backward/interp/extrap checkpoints."
        ),
        citation="Gong et al. (2026), DynaST.",
        expected_files=(
            "sim_ground_truth.npz",
            "checkpoints/backward/model_checkpoint.pt",
            "checkpoints/interp/model_checkpoint.pt",
            "checkpoints/extrap/model_checkpoint.pt",
        ),
    ),
    "drosophila": DatasetSpec(
        key="drosophila",
        archive="drosophila_flysta3d_demo.tar.gz",
        subdir="drosophila_flysta3d_demo",
        sha256="2b9c089a7b54b50bb024e384b8b1d0dca6d8308ff80fa38c4355b41b814bec7b",
        approx_size_mb=43.4,
        description=(
            "Registered 5-stage Flysta3D Drosophila melanogaster atlas "
            "(E14-16h, E16-18h, L1, L2, L3; 1,200 genes) with pretrained DynaST checkpoint."
        ),
        citation=(
            "Wang et al. (2022), Developmental Cell (Flysta3D); "
            "processed subset via DynaST."
        ),
        expected_files=(
            "snapshots/E14-16h.h5ad",
            "snapshots/E16-18h.h5ad",
            "snapshots/L1.h5ad",
            "snapshots/L2.h5ad",
            "snapshots/L3.h5ad",
            "checkpoint/model_checkpoint.pt",
            "checkpoint/meta.json",
        ),
    ),
    "hair_follicle": DatasetSpec(
        key="hair_follicle",
        archive="hair_follicle_3deep_demo.tar.gz",
        subdir="hair_follicle_3deep_demo",
        sha256="f015d6357e43e1117e291dc85f891da459857f06da7068a93634d4d3550954a9",
        approx_size_mb=13.3,
        description=(
            "3DEEP-HybISS neonatal mouse hair follicle organogenesis atlas "
            "(504 WT & Foxn1-KO follicles, 224 genes, S0-S4 anchors & G1-G4 validation gaps) "
            "with pretrained WT/KO checkpoints."
        ),
        citation=(
            "Asami et al., 3DEEP-HybISS (Zenodo 10.5281/zenodo.23959883); "
            "sparse-anchor split via DynaST."
        ),
        expected_files=(
            "hair_follicle_224genes_demo.tsv.gz",
            "checkpoints/WT/stage1.pt",
            "checkpoints/WT/WT_cell/geom_on/stage2.pt",
            "checkpoints/KO/stage1.pt",
            "checkpoints/KO/KO_cell/geom_on/stage2.pt",
        ),
    ),
    "spac_seq": DatasetSpec(
        key="spac_seq",
        archive="spac_seq_tumor_demo.tar.gz",
        subdir="spac_seq_tumor_demo",
        sha256="13cc80ee48172c4859199b494bbbb5847819a87d421486258fec947912ba122c",
        approx_size_mb=31.1,
        description=(
            "SPAC-seq MC38-OVA mouse colorectal tumor CRISPR screen "
            "(Days 4, 7, 10; 2,000 genes, 12 niches, GP1-GP6 NMF loadings, "
            "pathway enrichment, 2,352 guide trajectories, and pretrained checkpoints)."
        ),
        citation=(
            "Zhang et al., SPAC-seq (https://spac.pku-genomics.org/); "
            "processed subset via DynaST."
        ),
        expected_files=(
            "snapshots/Day4.h5ad",
            "snapshots/Day7.h5ad",
            "snapshots/Day10.h5ad",
            "program_loadings_gp1_gp6.csv",
            "pathway_enrichment_gp1_gp6.csv",
            "guide_trajectories_2352.csv.gz",
            "checkpoints/domain_niche/model_checkpoint.pt",
        ),
    ),
}


def _resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
    elif os.environ.get("DYNAST_DATA_DIR"):
        base = Path(os.environ["DYNAST_DATA_DIR"]).expanduser()
    else:
        base = Path.home() / ".cache" / "dynast" / "datasets"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a .tar.gz archive guarding against path traversal."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(dest_resolved, filter="data")
            return
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
        tf.extractall(dest_resolved)


def _download_archive(spec: DatasetSpec, target_archive: Path) -> None:
    if "TODO" in ZENODO_RECORD_ID:
        raise RuntimeError(
            f"Zenodo record ID is not configured yet for dataset {spec.key!r}. "
            f"Place {spec.archive} inside your DYNAST_DATA_DIR directory."
        )
    print(f"[dynast.datasets] Downloading {spec.archive} (~{spec.approx_size_mb:.1f} MB) from Zenodo...")
    tmp_path = target_archive.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                spec.url,
                headers={"User-Agent": "DynaST/0.1.0 (+https://github.com/GYQ-form/DynaST)"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp_path.replace(target_archive)
            return
        except urllib.error.HTTPError as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(
                    f"Failed to download {spec.archive} from Zenodo (HTTP {exc.code}). "
                    f"Verify access to https://doi.org/{ZENODO_DOI} or place "
                    f"{spec.archive} manually in DYNAST_DATA_DIR."
                ) from exc
            last_exc = exc
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            last_exc = exc
        if attempt < 3:
            time.sleep(2.0 * attempt)
    assert last_exc is not None
    raise last_exc


def _fetch(key: str, *, cache_dir: str | Path | None = None, verify_sha256: bool = True) -> Path:
    spec = REGISTRY[key]
    base = _resolve_cache_dir(cache_dir)
    extracted = base / spec.subdir

    if extracted.is_dir() and all((extracted / rel).exists() for rel in spec.expected_files):
        print(f"[dynast.datasets] Using cached dataset: {spec.key}")
        return extracted

    archive = base / spec.archive
    if not archive.exists():
        _download_archive(spec, archive)
    else:
        print(f"[dynast.datasets] Found local archive: {spec.archive}")

    if verify_sha256 and spec.sha256 and not spec.sha256.startswith("TODO"):
        actual = _sha256_file(archive)
        if actual != spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {spec.archive}: expected {spec.sha256[:12]}..., "
                f"got {actual[:12]}... Delete the corrupted file and retry."
            )

    print(f"[dynast.datasets] Extracting {spec.archive}...")
    _safe_extract(archive, base)
    missing = [rel for rel in spec.expected_files if not (extracted / rel).exists()]
    if missing:
        raise RuntimeError(
            f"Dataset {spec.key!r} extracted but expected files are missing: {missing}"
        )
    print(f"[dynast.datasets] Ready: {spec.key}")
    return extracted


def list_datasets() -> pd.DataFrame:
    """Return a summary table of all registered DynaST demo datasets.

    Returns
    -------
    pandas.DataFrame
        Table listing dataset ``key``, ``archive``, ``approx_size_mb``,
        ``zenodo_doi``, and ``description``.
    """
    rows = [
        {
            "key": s.key,
            "archive": s.archive,
            "approx_size_mb": s.approx_size_mb,
            "zenodo_doi": ZENODO_DOI,
            "description": s.description,
        }
        for s in REGISTRY.values()
    ]
    return pd.DataFrame(rows)


def simulation_benchmark(
    cache_dir: str | Path | None = None, *, verify_sha256: bool = True
) -> dict[str, Path]:
    """Download or load the synthetic 4D twist-and-growth benchmark and LOTO checkpoints.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        Custom directory for caching and extracting the archive; defaults to
        ``$DYNAST_DATA_DIR`` or ``~/.cache/dynast/datasets``.
    verify_sha256 : bool, default=True
        Verify the archive SHA-256 checksum prior to extraction.

    Returns
    -------
    dict[str, pathlib.Path]
        Paths to ``"root"``, ``"ground_truth"``, ``"ckpt_backward"``,
        ``"ckpt_interp"``, and ``"ckpt_extrap"``.
    """
    root = _fetch("simulation", cache_dir=cache_dir, verify_sha256=verify_sha256)
    return {
        "root": root,
        "ground_truth": root / "sim_ground_truth.npz",
        "ckpt_backward": root / "checkpoints" / "backward",
        "ckpt_interp": root / "checkpoints" / "interp",
        "ckpt_extrap": root / "checkpoints" / "extrap",
    }


def drosophila_flysta3d(
    cache_dir: str | Path | None = None, *, verify_sha256: bool = True
) -> dict[str, Path]:
    """Download or load the 5-stage registered Flysta3D *Drosophila* dataset and checkpoint.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        Custom directory for caching and extracting the archive; defaults to
        ``$DYNAST_DATA_DIR`` or ``~/.cache/dynast/datasets``.
    verify_sha256 : bool, default=True
        Verify the archive SHA-256 checksum prior to extraction.

    Returns
    -------
    dict[str, Any]
        Dictionary mapping ``"root"``, ``"snapshots"`` (stage-name to ``.h5ad`` path
        mapping), and ``"checkpoint"``.
    """
    root = _fetch("drosophila", cache_dir=cache_dir, verify_sha256=verify_sha256)
    periods = ("E14-16h", "E16-18h", "L1", "L2", "L3")
    return {
        "root": root,
        "snapshots": {p: root / "snapshots" / f"{p}.h5ad" for p in periods},
        "checkpoint": root / "checkpoint",
    }


def hair_follicle_3deep(
    cache_dir: str | Path | None = None, *, verify_sha256: bool = True
) -> dict[str, Path]:
    """Download or load the 224-gene 3DEEP-HybISS mouse hair follicle dataset and WT/KO checkpoints.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        Custom directory for caching and extracting the archive; defaults to
        ``$DYNAST_DATA_DIR`` or ``~/.cache/dynast/datasets``.
    verify_sha256 : bool, default=True
        Verify the archive SHA-256 checksum prior to extraction.

    Returns
    -------
    dict[str, pathlib.Path]
        Paths to ``"root"``, ``"count_table"``, ``"checkpoints"``, ``"wt_stage1"``,
        ``"wt_stage2"``, ``"ko_stage1"``, and ``"ko_stage2"``.
    """
    root = _fetch("hair_follicle", cache_dir=cache_dir, verify_sha256=verify_sha256)
    return {
        "root": root,
        "count_table": root / "hair_follicle_224genes_demo.tsv.gz",
        "checkpoints": root / "checkpoints",
        "wt_stage1": root / "checkpoints" / "WT" / "stage1.pt",
        "wt_stage2": root / "checkpoints" / "WT" / "WT_cell" / "geom_on" / "stage2.pt",
        "ko_stage1": root / "checkpoints" / "KO" / "stage1.pt",
        "ko_stage2": root / "checkpoints" / "KO" / "KO_cell" / "geom_on" / "stage2.pt",
    }


def spac_seq_tumor(
    cache_dir: str | Path | None = None, *, verify_sha256: bool = True
) -> dict[str, Path]:
    """Download or load the longitudinal SPAC-seq MC38-OVA tumor CRISPR screen dataset.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        Custom directory for caching and extracting the archive; defaults to
        ``$DYNAST_DATA_DIR`` or ``~/.cache/dynast/datasets``.
    verify_sha256 : bool, default=True
        Verify the archive SHA-256 checksum prior to extraction.

    Returns
    -------
    dict[str, Any]
        Paths to ``"root"``, ``"snapshots"`` (``Day4``, ``Day7``, ``Day10``),
        ``"program_loadings"``, ``"pathway_enrichment"``, ``"guide_trajectories"``,
        ``"ckpt_domain"``, and ``"ckpt_cell"``.
    """
    root = _fetch("spac_seq", cache_dir=cache_dir, verify_sha256=verify_sha256)
    days = ("Day4", "Day7", "Day10")
    return {
        "root": root,
        "snapshots": {d: root / "snapshots" / f"{d}.h5ad" for d in days},
        "program_loadings": root / "program_loadings_gp1_gp6.csv",
        "pathway_enrichment": root / "pathway_enrichment_gp1_gp6.csv",
        "guide_trajectories": root / "guide_trajectories_2352.csv.gz",
        "ckpt_domain": root / "checkpoints" / "domain_niche",
        "ckpt_cell": root / "checkpoints" / "cell_niche",
    }


__all__ = [
    "ZENODO_RECORD_ID",
    "ZENODO_DOI",
    "DatasetSpec",
    "REGISTRY",
    "list_datasets",
    "simulation_benchmark",
    "drosophila_flysta3d",
    "hair_follicle_3deep",
    "spac_seq_tumor",
]
