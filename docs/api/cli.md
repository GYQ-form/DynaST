# Command-Line Tools

Installing DynaST registers the following console entry points:

| Command | Module | Purpose |
| --- | --- | --- |
| `dynast-sim` | `dynast.cli.run_sim` | Run synthetic 4D benchmarks and LOTO evaluation |
| `dynast-train` | `dynast.cli.run_real` | Train DynaST on real spatial transcriptomics series |
| `dynast-predict` | `dynast.cli.dense_inference` | Generate dense continuous 4D `.h5ad` trajectories |
| `dynast-viewer` | `dynast.cli.viz_4d_app` | Launch the interactive Dash 4D point-cloud viewer |

Each command supports `--help` for full flag documentation.
