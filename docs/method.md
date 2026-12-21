# Method Overview

DynaST treats each spatial transcriptomics snapshot as an empirical probability
distribution over raw transcriptomic counts $x \in \mathbb{R}_{\ge 0}^G$ and
physical spatial coordinates $s \in \mathbb{R}^C$ ($C \in \{2, 3\}$), observed
at discrete developmental times or pseudotimes $\{t_1, \dots, t_M\}$ without
cell-to-cell correspondence.

## Stage 1: Count-Based ZINB-VAE

Raw count vectors are transformed as $\tilde{x} = \log(1 + x)$ and encoded by a
two-layer feed-forward variational encoder into a compact latent state
$z \sim \mathcal{N}(\mu_z, \operatorname{diag}(\sigma_z^2))$. A matching MLP
decoder outputs gene-specific zero-inflated negative binomial parameters
$(\mu_g, \theta_g, \pi_g)$ scaled by per-cell library size factor $s_i$:

$$
p(x_g \mid z) = \pi_g \delta_0(x_g) + (1 - \pi_g)\,\mathrm{NB}(x_g; \mu_g s_i, \theta_g).
$$

Stage 1 optimizes the evidence lower bound (ELBO) with linear KL warm-up.

## Stage 2: Domain-Conditioned Dual Neural ODEs

With Stage 1 latent states providing a well-conditioned manifold, DynaST learns
two coupled continuous vector fields conditioned on Fourier time encodings and
learned anatomical-domain embeddings $e_d$:

$$
\frac{dz}{dt} = f_\theta(z, t, e_d), \qquad
\frac{ds}{dt} = g_\phi(s, t, e_d).
$$

Decoupling latent transcriptional velocity from physical coordinate flow enables
distinct organ compartments or tumor niches to deform, rotate, expand, and
differentiate at specialized rates inside a single shared-parameter backbone.

## Fused Entropic Optimal Transport Objective

Because snapshots come from destructive assays of different specimens, Stage 2
matches flowed predicted cell clouds against observed target clouds strictly at
the distribution level via fused entropic Sinkhorn optimal transport combining
standardized latent features and scaled coordinates, together with domain
state-matching, centroid-matching, kinetic-energy, and temporal-smoothness
regularizers:

$$
\mathcal{L}_{\text{total}} = \sum_{j=1}^M \left(
  w_{\text{state}} \mathcal{L}_{\text{state}}(t_j)
  + w_{\text{fused}} \mathcal{L}_{\text{fused}}(t_j)
  + w_{\text{geom}} \mathcal{L}_{\text{geom}}(t_j)
  + w_{\text{kin}} \mathcal{L}_{\text{kin}}
  + w_{\text{smooth}} \mathcal{L}_{\text{smooth}}
\right).
$$

## Continuous Query & Multi-Origin Integration

Once trained, DynaST integrates both ODEs forward or backward to any arbitrary
query time $t^*$—using either single-origin integration (`origin="first"`) or
multi-origin nearest-anchor integration (`origin="nearest"`) to minimize
long-horizon drift across wide developmental windows—and decodes expected
expression $(1 - \pi_{ig})\mu_{ig}$ in continuous 3D space.

## Downstream 4D Analysis Primitives

- **Temporal center of mass ($t_{\mathrm{CoM}}$)**: baseline-subtracted mean
  time of gene activity across continuous frames.
- **Intra-compartmental depth quintiles**: equal-count shallow-to-deep ($Z$)
  profiles (`Q1–Q5`) quantifying 3D differentiation conveyor belts.
- **Baseline subtraction ($\Delta\Delta = \Delta_{\mathrm{gap}} - \Delta_{S_0}$)**:
  separating pre-existing mutant offsets from de novo developmental divergence.
- **Half-amplitude persistence windows**: total active duration where a
  normalized trajectory satisfies $\tilde{y}(t) \ge 0.5$.
