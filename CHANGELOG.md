# Changelog

All notable changes to DynaST will be documented in this file.

## [0.1.0] - 2026-12-22

### Added
- Initial public release of **DynaST** (`pip install dynast-4d`, imported as
  `import dynast`) accompanying the manuscript *"Generative four-dimensional
  spatial transcriptomics reconstructs continuous tissue morphogenesis and
  microenvironmental dynamics"*.
- High-level Python API (`dynast.DynaST`, `dynast.DynaSTConfig`) supporting
  `fit()`, `predict()`, `predict_gene_trajectories()`, `save()`, `load()`,
  and `attach_origins()`.
- Published Zenodo-backed demo dataset registry (`dynast.datasets`,
  DOI: [10.5281/zenodo.25473831](https://doi.org/10.5281/zenodo.25473831))
  with automatic SHA-256 integrity verification for all four tutorial datasets:
  synthetic 4D twist-and-growth benchmark, *Drosophila* Flysta3D, mouse hair
  follicle 3DEEP-HybISS, and tumor CRISPR SPAC-seq.
- Command-line entry points: `dynast-sim`, `dynast-train`, `dynast-predict`,
  and `dynast-viewer`.
- Domain analysis subpackages: `dynast.contrib.hair_follicle` and
  `dynast.contrib.spac_seq`, plus general temporal/spatial analysis modules under
  `dynast.analysis`.
- Four executed step-by-step Jupyter tutorials covering synthetic validation,
  whole-animal metamorphosis, 3D organogenesis, and spatial CRISPR perturbation
  kinetics.
- Read the Docs documentation site (https://dynast-4d.readthedocs.io) with full
  parameter-level API reference.
- Paper figure reproduction scripts organized under `reproducibility/`.
