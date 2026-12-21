# Changelog

All notable changes to DynaST will be documented in this file.

## [0.1.0] - 2026-12-21

### Added
- Initial public release of **DynaST** accompanying the manuscript
  *"Generative four-dimensional spatial transcriptomics reconstructs continuous
  tissue morphogenesis and microenvironmental dynamics"*.
- High-level Python API (`dynast.DynaST`, `dynast.DynaSTConfig`) supporting
  `fit()`, `predict()`, `evaluate_loto()`, `save()`, and backward-compatible
  `load()`.
- Zenodo-backed demo dataset registry (`dynast.datasets`) with SHA-256
  integrity verification for all four tutorial datasets: synthetic 4D
  benchmark, *Drosophila* Flysta3D, mouse hair follicle 3DEEP-HybISS, and
  tumor CRISPR SPAC-seq.
- Clean CLI entry points: `dynast-sim`, `dynast-train`, `dynast-predict`,
  and `dynast-viewer`.
- Domain analysis subpackages: `dynast.contrib.hair_follicle` and
  `dynast.contrib.spac_seq`.
- Four executed Jupyter tutorials covering synthetic validation, whole-embryo
  metamorphosis, 3D organogenesis, and spatial CRISPR perturbation kinetics.
- Read the Docs documentation site (`docs/` and `.readthedocs.yaml`).
- Paper figure reproduction scripts organized under `reproducibility/`.
