# DynaST: Generative 4D Spatial Transcriptomics

<div align="center">
  <img src="_static/dynast_4d_preview.gif" alt="DynaST 4D tissue reconstruction preview" width="760">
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
Install DynaST via `pip` or `conda` with optional visualization and
reproducibility extras.
:::

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc
Fit a continuous 4D tissue model and query unseen time points in 10 lines of Python.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc
Four end-to-end notebooks covering synthetic 4D benchmarks, *Drosophila*,
mouse hair follicle organogenesis, and tumor CRISPR screens.
:::

:::{grid-item-card} API Reference
:link: api/index
:link-type: doc
Complete documentation for `DynaST`, `dynast.datasets`, core models,
losses, domain analysis utilities, and CLIs.
:::
::::

## Three Classes of 4D Biological Insight

1. **Temporal microscope across unmeasured intervals** — recover transient
   hormonal surges (*Eip71CD* in *Drosophila*), fetal-liver globin switching
   (*E12.0–E12.5* in mouse), and an unbroken four-wave cascade across withheld
   hair-follicle gaps.
2. **Multi-scale 3D spatial maturation gradients** — resolve whole-embryo
   central-before-peripheral neuronal heterochrony and intra-compartmental
   superficial-to-deep differentiation conveyor belts in true 3D coordinates.
3. **Kinetic persistence & baseline-subtracted perturbations** — distinguish
   pre-existing mutant baselines from dynamic pathology ($\Delta\Delta = \Delta_{\mathrm{gap}} - \Delta_{S_0}$) and
   quantify how immune CRISPR perturbations rewrite multi-day niche persistence.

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
