# Paper Reproduction Scripts

Scripts in this directory reproduce the quantitative analyses and manuscript
figures from *Generative four-dimensional spatial transcriptomics reconstructs
continuous tissue morphogenesis and microenvironmental dynamics* (Gong et al., 2026).

| Directory | Manuscript Figure | Scripts & Scope |
| --- | --- | --- |
| `fig2_simulation/` | Fig. 2 & Supplementary Figs. 1–3 | `loto_static_viz.py`, `multiangle_viz.py`, `latent_trajectory.py`, `plot_corr9_heatmap.py` — synthetic 4D morphogenetic benchmarks |
| `fig3_drosophila/` | Fig. 3 & Supplementary Figs. 4–6 | `bio_insights_geo.py`, `bio_deep_dive.py`, `centroid_drift.py`, `enhanced_viz_bio_insights.py` — *Drosophila* Flysta3D LOTO & inter-instar ecdysone / hexamerin kinetics |
| `fig4_mouse_embryo/` | Fig. 4, Extended Data Fig. 1 & Supplementary Figs. 7–11 | `build_mouse_priors.py`, `mouse_case_study_viz.py`, `mouse_bio_insights.py`, `liver_erythroid_viz.py`, `liver_erythroid_revised_figures.py`, `external_neurotiming_validation.py`, `raw_mouse_2d_slices.py`, `raw_mouse_3d_point_cloud.py` — MOSTA 29-frame 4D mouse organogenesis atlas |
| `fig5_hair_follicle/` | Fig. 5 & Supplementary Figs. 12–16 | `run_hair_follicle.sh`, `run_hair_follicle_story.sh`, `fig5_main_figures.py`, `fig5_supp_figures.py`, `fig5_vector_cartoons.py` — 3DEEP-HybISS sparse-anchor hair follicle organogenesis & *Foxn1*-KO pathology |
| `fig6_spac_seq/` | Fig. 6, Extended Data Fig. 2 & Supplementary Figs. 17–19 | `immune_region_maps.py`, `nmf_weighted_reanalysis.py`, `nmf_reannotation.py`, `guide_cases_plot.py` — SPAC-seq spatial CRISPR screening & niche persistence kinetics |

For self-contained interactive walkthroughs backed by compact Zenodo demo
archives (`dynast.datasets`), see [`tutorials/`](../tutorials/).

Running full-scale reproduction pipelines on the raw datasets uses
`DYNAST_DATA_DIR` and `DYNAST_RESULTS_DIR` to point to local raw data and output
directories.
