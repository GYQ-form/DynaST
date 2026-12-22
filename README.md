<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/logo/dynast_logo_dark.svg">
    <img alt="DynaST logo" src="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/logo/dynast_logo_horizontal.svg" width="460">
  </picture>
</p>

<p align="center">
  <strong>Generative four-dimensional spatial transcriptomics from sparse snapshots</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/dynast-4d/"><img src="https://img.shields.io/pypi/v/dynast-4d?color=F59E0B&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://dynast-4d.readthedocs.io"><img src="https://img.shields.io/badge/docs-readthedocs-2563EB?logo=readthedocs&logoColor=white" alt="Documentation"></a>
  <a href="https://github.com/GYQ-form/DynaST/actions/workflows/ci.yml"><img src="https://github.com/GYQ-form/DynaST/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/GYQ-form/DynaST/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-7C3AED" alt="Release v0.1.0"></a>
  <a href="https://github.com/GYQ-form/DynaST/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-16A34A" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <a href="https://doi.org/10.5281/zenodo.25473831"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25473831-0EA5E9" alt="Zenodo Demo Data"></a>
</p>

---

<p align="center">
  <img src="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/fig1_framework.png" alt="DynaST generative 4D spatial transcriptomics framework" width="840">
</p>

**DynaST** (*Dynamic neural analysis of Spatiotemporal Transcriptomics*)
transforms sparse, unpaired 2D or 3D spatial transcriptomics snapshots into
**continuous, queryable 4D (3D space + time) virtual tissues**.

- **Stage 1 — Count-based ZINB-VAE**: maps raw spatial counts onto a smooth
  latent manifold while accounting for library size, overdispersion, and dropout.
- **Stage 2 — Domain-conditioned dual Neural ODEs**: evolves latent
  transcriptional states ($`dz/dt = f_\theta(z, t, d)`$) and physical coordinates
  ($`dX/dt = v_\phi(X, t, d)`$) jointly via **fused entropic optimal transport**,
  requiring **no lineage barcodes or cell-to-cell tracking**.

## Why Continuous 4D Matters

### 1. Temporal Microscope Across Unmeasured Intervals

Uncovers transient inter-instar *Eip71CD* ecdysone surges in *Drosophila*
whole-animal metamorphosis, fetal-liver globin switching (E12.0–E12.5) in mouse
embryos, and an unbroken four-wave transcriptional cascade across withheld
hair-follicle gaps.

<p align="center">
  <img src="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/highlight1_temporal_microscope.gif" alt="Continuous 4D temporal microscope across unmeasured intervals" width="820">
</p>

### 2. Multi-Scale 3D Spatial Maturation Gradients

Resolves 3D organ invagination alongside intra-compartmental superficial-to-deep
differentiation conveyor belts (*Col17a1* → *Krt79* in upper bulge; *Gata3* →
*Krt71*/*Krt27* in inner root sheath) directly in physical micrometer coordinates.

<p align="center">
  <img src="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/highlight2_conveyor_belts.gif" alt="3D hair follicle morphogenesis and axial differentiation conveyor belts" width="840">
</p>

### 3. Kinetic Persistence & Baseline-Subtracted Perturbation Analysis

Separates constitutive mutant baselines from dynamic developmental pathology
($`\Delta\Delta = \Delta_{\text{gap}} - \Delta_{S_0}`$) and reveals how in vivo
immune CRISPR perturbations rewrite multi-day tumor niche persistence clocks.

<p align="center">
  <img src="https://raw.githubusercontent.com/GYQ-form/DynaST/main/docs/_static/highlight3_persistence_clocks.gif" alt="Baseline-subtracted 4D perturbation kinetics and niche persistence clocks" width="820">
</p>

## Installation

Install directly from [PyPI](https://pypi.org/project/dynast-4d/) (package name `dynast-4d`, imported in Python as `import dynast`):

```bash
pip install dynast-4d
```

With optional interactive 4D visualization or paper-reproducibility extras:

```bash
pip install "dynast-4d[viz]"
```

Or install in editable mode from source:

```bash
git clone https://github.com/GYQ-form/DynaST.git
cd DynaST
pip install -e .
```

See the [installation guide](https://dynast-4d.readthedocs.io/en/latest/installation.html) for Conda setup and GPU notes.

## Quickstart

```python
import dynast

# Download a Zenodo-hosted 4D demo dataset (cached & SHA-256 verified automatically)
bundle = dynast.datasets.drosophila_flysta3d()

# Or fit Stage 1 (ZINB-VAE) and Stage 2 (dual Neural ODEs) on your own AnnData snapshots
model = dynast.DynaST(pre_epochs=100, dyn_epochs=200, state_mode="cell")
model.fit(adatas, time_points=[0, 1, 2, 3, 4], domain_key="domain")

# Query arbitrary unobserved continuous time points
frames = model.predict([1.5, 2.5, 3.5], origin="nearest")

# Save and reload checkpoints
model.save("my_dynast_ckpt")
reloaded = dynast.DynaST.load("my_dynast_ckpt")
```

## Command-Line Interface

```bash
dynast-sim --setting corr_sine_twist --mode interp --decoder ZINB --save_checkpoint
dynast-train --dataset drosophila --decoder ZINB --no_loto --save_checkpoint
dynast-predict --checkpoint path/to/ckpt --t_eval "15,18,21,...,96" --out_dir dense_out/
dynast-viewer --help
```

## Tutorials

Interactive step-by-step notebooks backed by published Zenodo demo archives (`dynast.datasets`, DOI: [10.5281/zenodo.25473831](https://doi.org/10.5281/zenodo.25473831)):

| # | Notebook | System | Key Biological Insight |
| --- | --- | --- | --- |
| 1 | [`01_simulation_4d_benchmark.ipynb`](https://github.com/GYQ-form/DynaST/blob/main/tutorials/01_simulation_4d_benchmark.ipynb) | Synthetic 4D twist + growth | Disentangling nonlinear gene regulation from non-affine 3D flow |
| 2 | [`02_drosophila_metamorphosis_4d.ipynb`](https://github.com/GYQ-form/DynaST/blob/main/tutorials/02_drosophila_metamorphosis_4d.ipynb) | *Drosophila* Flysta3D (15–96 h AEL) | Transient *Eip71CD* ecdysone pulses & *Lsp2*/*Lsp1beta* acceleration |
| 3 | [`03_hair_follicle_organogenesis_4d.ipynb`](https://github.com/GYQ-form/DynaST/blob/main/tutorials/03_hair_follicle_organogenesis_4d.ipynb) | Hair follicle 3DEEP-HybISS (WT/KO) | Four-wave cascade, 3D conveyor belts & *Foxn1*-KO 3-stage pathology |
| 4 | [`04_spac_seq_crispr_tumor_4d.ipynb`](https://github.com/GYQ-form/DynaST/blob/main/tutorials/04_spac_seq_crispr_tumor_4d.ipynb) | Tumor CRISPR SPAC-seq (Days 4–10) | Niche immune persistence clocks & 2,352 guide trajectories |

## Documentation & Reproducibility

- **Documentation**: https://dynast-4d.readthedocs.io
- **PyPI package**: https://pypi.org/project/dynast-4d/
- **Paper figure scripts**: [`reproducibility/`](https://github.com/GYQ-form/DynaST/blob/main/reproducibility/README.md)
- **Demo data (Zenodo)**: https://doi.org/10.5281/zenodo.25473831

## Citation

```bibtex
@article{gong2026dynast,
  title   = {Generative four-dimensional spatial transcriptomics reconstructs
             continuous tissue morphogenesis and microenvironmental dynamics},
  author  = {Gong, Yuqiao and Sang, Yuling and Yuan, Xin and Gao, Ruitian
             and Yu, Zhangsheng and Chen, Jinmiao},
  year    = {2026},
  note    = {Manuscript submitted for publication. Code: https://github.com/GYQ-form/DynaST}
}
```

## License

Released under the [MIT License](https://github.com/GYQ-form/DynaST/blob/main/LICENSE). Copyright (c) 2026 Yu & Chen Lab.
