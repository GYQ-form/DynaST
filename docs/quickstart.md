# Quickstart

The high-level `dynast.DynaST` API follows a concise `fit` / `predict` / `save` / `load`
workflow operating directly on lists of `AnnData` snapshots.

## 10-Line Python Example

```python
import dynast
from dynast.data.simulate import SimConfig, simulate_4d_st

# 1. Prepare a sequence of spatial snapshots (AnnData with obsm["spatial"] & obs["domain"])
cfg = SimConfig(T=6, n_cells_per_t=600, G=120, n_domains=4, seed=0)
adatas = simulate_4d_st(cfg)

# 2. Fit Stage 1 (ZINB-VAE) and Stage 2 (dual Neural ODEs)
model = dynast.DynaST(pre_epochs=80, dyn_epochs=150, state_mode="cell")
model.fit(adatas, time_points=list(cfg.time_points))

# 3. Query any unseen continuous time point(s)
preds = model.predict([1.5, 2.5, 3.5])

# 4. Save and reload checkpoint
model.save("dynast_checkpoint")
reloaded = dynast.DynaST.load("dynast_checkpoint")
```

## Command-Line Interface

Console entry points are installed automatically:

```bash
dynast-sim --setting corr_sine_twist --mode interp --decoder ZINB --save_checkpoint
dynast-train --dataset drosophila --path B --decoder ZINB --no_loto --save_checkpoint
dynast-predict --checkpoint path/to/ckpt --t_eval "15,18,21,...,96" --out_dir dense_out/
dynast-viewer --help
```

See the [Tutorials](tutorials/index.md) for complete real-data workflows.
