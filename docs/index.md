# DynaST: Generative 4D Spatial Transcriptomics

<div align="center">
  <img src="_static/fig1_framework.png" alt="DynaST generative 4D spatial transcriptomics architecture" width="840">
</div>

**DynaST** (*Dynamic neural analysis of Spatiotemporal Transcriptomics*)
transforms sparse, unpaired spatial transcriptomics snapshots into
**continuous, queryable 4D (3D space + time) virtual tissues**.

By coupling a count-based **ZINB-VAE** with **domain-conditioned dual Neural ODEs**
trained via distribution-level **fused entropic optimal transport**, DynaST
reconstructs coupled 3D tissue morphogenesis and single-cell gene expression
across wide unmeasured temporal intervals—without lineage barcodes or
cell-to-cell tracking.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc
Install in one line via `pip install dynast-4d`, or from source / Conda
with optional visualization extras.
:::

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc
Fit a continuous 4D tissue model and query unseen time points in 10 lines of Python.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc
Four step-by-step notebooks covering synthetic 4D benchmarks, *Drosophila*,
mouse hair follicle organogenesis, and tumor CRISPR screens.
:::

:::{grid-item-card} API Reference
:link: api/index
:link-type: doc
Complete parameter-level documentation for `DynaST`, `dynast.datasets`, models,
losses, training & evaluation routines, downstream analyses, and CLIs.
:::
::::

## Three Classes of 4D Biological Insight

### 1. Temporal Microscope Across Unmeasured Intervals

Recovers transient inter-instar hormonal surges (*Eip71CD* ecdysone pulses in
*Drosophila* 3D whole-animal development), fetal-liver globin switching
(*E12.0–E12.5* in mouse organogenesis), and an unbroken four-wave
transcriptional cascade across withheld hair-follicle developmental gaps.

<div align="center">
  <img src="_static/highlight1_temporal_microscope.gif" alt="Highlight 1: Continuous 4D temporal microscope across unmeasured intervals" width="820">
</div>

### 2. Multi-Scale 3D Spatial Maturation Gradients

Resolves whole-organ downward invagination alongside intra-compartmental
superficial-to-deep 3D differentiation conveyor belts (*Col17a1* $\rightarrow$
*Krt79* in upper bulge and *Gata3* $\rightarrow$ *Krt71*/*Krt27* in inner root
sheath) directly in physical micrometer coordinates.

<div align="center">
  <img src="_static/highlight2_conveyor_belts.gif" alt="Highlight 2: 3D hair follicle morphogenesis and axial differentiation conveyor belts" width="840">
</div>

### 3. Kinetic Persistence & Baseline-Subtracted Perturbations

Separates pre-existing mutant baselines from dynamic developmental pathology
($\Delta\Delta = \Delta_{\mathrm{gap}} - \Delta_{S_0}$ in *Foxn1*-KO hair
follicles) and reveals how in vivo CRISPR immune perturbations rewrite
multi-day tumor niche persistence clocks across 2,352 guide-by-niche-by-program
trajectories.

<div align="center">
  <img src="_static/highlight3_persistence_clocks.gif" alt="Highlight 3: Baseline-subtracted 4D perturbation kinetics and niche persistence clocks" width="820">
</div>

```{toctree}
:maxdepth: 2
:hidden:

installation
quickstart
method
parameters
tutorials/index
api/index
reproducibility
citation
changelog
```
