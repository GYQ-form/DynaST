# Hyperparameters & Configuration

## `DynaSTConfig` Defaults

| Parameter | Default | Description |
| --- | --- | --- |
| `d_latent` | `32` | Latent transcriptional embedding dimension |
| `hidden` | `256` | Hidden width of Stage 1 VAE MLP blocks |
| `depth` | `2` | Number of hidden layers in Stage 1 encoder/decoder |
| `dom_emb_dim` | `8` | Learned anatomical-domain / niche embedding dimension |
| `decoder` | `"ZINB"` | Count likelihood (`"ZINB"`, `"NB"`, `"Gaussian"`, `"MSE"`) |
| `predict_geometry` | `True` | Enable 3D/2D coordinate-flow Neural ODE |
| `state_mode` | `"domain"` | `"domain"` (mean-pooled ODE state) or `"cell"` (single-cell ODE) |
| `origin_mode` | `"first"` | `"first"` or `"multi_origin_local"` training integration |
| `anchor_geom` | `False` | Residual reparameterization around piecewise-linear domain centroids |
| `pre_epochs` | `200` | Stage 1 VAE pretraining epochs |
| `pre_batch_size` | `1024` | Stage 1 minibatch size |
| `pre_lr` | `1e-3` | Stage 1 Adam learning rate (cosine decay) |
| `w_kl` | `1e-3` | Stage 1 KL divergence weight |
| `kl_warmup_epochs` | `100` | Linear KL warm-up duration |
| `dyn_epochs` | `500` | Stage 2 dual Neural ODE training epochs |
| `dyn_lr` | `1e-3` | Stage 2 Adam learning rate |
| `w_state` | `100.0` | Domain-aggregated latent state-matching weight |
| `w_geom` | `200.0` | Domain-centroid spatial matching weight |
| `w_fused` | `1.0` | Fused entropic Sinkhorn OT weight |
| `w_kin` | `1e-3` | Coordinate-flow kinetic energy regularization weight |
| `w_smooth` | `1e-2` | Discrete second-difference temporal smoothness penalty |
| `loss_n_cap` | `2000` | Max cells subsampled per cloud for OT loss computation |
| `seed` | `0` | Global random seed |

## Dataset-Specific Manuscript Settings

| Dataset | Stage 1 | Stage 2 | Special Notes |
| --- | --- | --- | --- |
| Simulation (Fig. 2) | 80 ep, `d=32`, ZINB | 120 ep, `state_mode="cell"` | Clean target eval under twist, rotation, pulsation, shear |
| *Drosophila* Flysta3D (Fig. 3) | 200 ep, 1,200 genes | 500 ep, `anchor_geom=True` | Single-origin integration across 15–96 h AEL |
| Mouse MOSTA (Fig. 4) | 200 ep, 2,000 genes | 500 ep, `multi_origin_local` | 29-frame 0.25-day resolution atlas (E9.5–E16.5) |
| Hair follicle 3DEEP-HybISS (Fig. 5) | 200 ep, 224 genes | 500 ep, 8 bidirectional edges | Sparse anchors S0–S4; withheld G1–G4; $\varepsilon = 0.12$ |
| SPAC-seq tumor (Fig. 6) | 200 ep, 2,000 genes | 500 ep, 12 niches | `domain_niche` (~5 min) & `cell_niche` (~23 min) |
