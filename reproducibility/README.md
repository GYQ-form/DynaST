# Paper Reproduction Scripts

Scripts in this directory reproduce the figures and downstream analyses from
*Generative four-dimensional spatial transcriptomics reconstructs continuous
tissue morphogenesis and microenvironmental dynamics* (Gong et al., 2026).

| Directory | Manuscript Figure | Primary Dataset |
| --- | --- | --- |
| `fig2_simulation/` | Fig. 2 (Synthetic 4D benchmarks) | Generated via `dynast.data.simulate` |
| `fig3_drosophila/` | Fig. 3 (*Drosophila* Flysta3D) | CNGB / Flysta3D |
| `fig4_mouse_embryo/` | Fig. 4 & Extended Data Fig. 1 (Mouse MOSTA) | https://db.cngb.org/stomics/mosta/ |
| `fig5_hair_follicle/` | Fig. 5 (Hair follicle 3DEEP-HybISS) | Zenodo `10.5281/zenodo.23959883` |
| `fig6_spac_seq/` | Fig. 6 (SPAC-seq tumor CRISPR screen) | https://spac.pku-genomics.org/ |

For interactive, self-contained walkthroughs using compact demo archives, see
the four notebooks in [`tutorials/`](../tutorials/).

Note: running full-scale reproduction scripts requires the raw datasets listed
above and setting `DYNAST_DATA_DIR` / `DYNAST_RESULTS_DIR`.
