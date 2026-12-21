# DEFI: Double Entropy Fit Index for R

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)
[![Pure C99 + Base R](https://img.shields.io/badge/Dependencies-Base%20R%20%2B%20C99-2e7d32.svg)](DESCRIPTION)

`DEFI` is a self-contained R package implementing the Double Entropy Fit Index (https://arxiv.org/abs/2611.23523)
and its soft-partitioning extensions across six applications:

1. **Clustering & Adaptive KL-POVM Refinement**: `defi_cluster()`, `optimize_adaptive_kl_povm_defi()`, `select_scale_soft_defi2()`
2. **Anomaly Detection**: `detect_dim_anomalies_defi()`, `build_mp_denoised_W()`, `build_grassmann_schur_W()`, `defi_participation_ratio()`
3. **Streaming Data & Drift Detection**: `run_stream_defi()`, `defi_stream_ingest()`, `defi_stream_dcs_monitor()`, `classify_stream_transition()`
4. **Tree Methods & Forest Governance**: `fit_defi_tree()`, `fit_defi_rf()`, `defi_feature_modules()`, `defi_forest_beff()`, `compress_forest_defi()`
5. **Time Series & Spatiotemporal Inference**: `defi_neff_renyi2()`, `select_ts_defi()`, `select_spatiotemporal_defi()`, `fit_ar_hmm_defi()`, `fit_hmrf_defi()`
6. **Factor Analysis**: `select_factor_defi()`, `soft_defi_factor_select()`

All DEFI kernels in `src/` are implemented in C99 without external dependencies, and the R interface imports `stats` and `utils` to keep it simple and widely useable. Note, that the paper version uses Rpp and C++, so it might be a bit faster now after the reimplementation.

![DEFI vs. GMM (BIC) across Chainlink, Atom, Target, and GolfBall](man/figures/clustering-fcps-comparison.png)

*Standard GMM (BIC, top) over-splits non-Gaussian manifolds and uniform nulls; two-stage Scale-DEFI + Adaptive KL-POVM (bottom) recovers the cluster geometry and exact null ($K^* = 1$ on `GolfBall`) automatically.*

---

## Installation

Install directly from GitHub using `remotes`:

```r
remotes::install_github("Gabriel-vzh2vs/DEFI-Library")
```

Or from a local checkout:

```r
remotes::install_local("DEFI_Applications/DEFI-Library")
```

Or from the command line:

```bash
R CMD INSTALL DEFI_Applications/DEFI-Library
```

---

## Method Overview

Given a positive-semidefinite affinity or correlation matrix
$\mathbf{W} \in \mathbb{R}^{N \times N}$ with unit diagonal and a
row-stochastic soft membership matrix $\mathbf{U} \in [0, 1]^{N \times K}$,
Soft-DEFI defines the within-community congruence operator
$\tilde{\mathbf{R}}_c^{(q)} = \mathbf{D}_c^{q/2}\mathbf{W}\mathbf{D}_c^{q/2}$
($q = 1$: Quantum POVM; $q = 2$: Quadratic operator). At Rényi order
$\alpha = 2$, spectral collision entropy simplifies to an eigensolver-free
$O(K N^2)$ Frobenius purity ratio:

$$H_2(\tilde{\mathbf{R}}_c^{(q)}) = \log_2\!\left(\frac{\big(\sum_i U_{ic}^q\big)^2}{(\mathbf{u}_c^{\circ q})^\top \mathbf{W}^{\circ 2} (\mathbf{u}_c^{\circ q})}\right).$$

`optimize_adaptive_kl_povm_defi()` refines an initial probabilistic partition
$\mathbf{U}_0$ directly on the simplex using label-free distributional
($g_{\mathrm{PPC}}$ via multiscale RBF MMD$^2$) and geometric
($g_{\mathrm{Graph}}$ via positive-degree thin-SVD Ky Fan spectral excess)
trust gates. Per-node KL-anchor weights
$\eta_i = \eta_{\max}\,g_{\mathrm{PPC}}\,g_{\mathrm{Graph}}\,g_{\mathrm{loc},i}$
preserve near-Bayes calibration when $\mathbf{U}_0$ is well-specified and
release the anchor automatically on non-Gaussian manifolds, while reporting the
disagreement diagnostic $C = |g_{\mathrm{PPC}} - g_{\mathrm{Graph}}|$.

![Two-stage Adaptive KL-POVM mechanism on WingNut and EngyTime](man/figures/clustering-adaptive-kl-povm.png)

*How the trust gates shape the resulting clusters: on non-Gaussian wedges (`WingNut`, top), low $g_{\mathrm{PPC}}$ and $g_{\mathrm{Graph}}$ release the KL anchor ($\bar{\eta} = 0$) so simplex flow corrects all 36 corner points (ARI 0.863 → 1.000). On overlapping Gaussians (`EngyTime`, bottom), $g_{\mathrm{PPC}} = 1$ preserves the anchor and calibrated soft uncertainty ridge $H(T \mid x)$.*

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the mathematical and
module-level architecture.

---

## Quickstart Across All Six Applications

```r
library(DEFI)

# Cluster Example (matrix, data.frame, or tibble) -> DEFI score, tibble & plots
fit <- defi_cluster(iris, max_k = 6L, mode = "povm", refine = TRUE)
fit                          # Prints K*, DEFI score, cluster sizes & KL-POVM gates
fit$defi_score               # Selected Scale-Normalized Soft-DEFI-2-ICL score
fit$clusters                 # Tidy tibble: input data + cluster + confidence + uncertainty + prob_1..K
fit$defi_scores_by_k         # DEFI score profile across candidate K values
summary(fit)                 # Cluster-level summary table
plot(fit, type = "clusters") # ggplot2 (or base) scatter plot (auto-PCA if d > 2)
plot(fit, type = "scores")   # DEFI score curve across K highlighting K*
plot(fit, type = "all")      # Side-by-side clusters and DEFI score profile

# Direct SVD-patched Adaptive KL-POVM refinement on any initial U0
fit_ak <- optimize_adaptive_kl_povm_defi(X = iris[, 1:4], U0 = fit$stage1$z)
fit_ak$diagnostics$conflict_flag

# High-Dimensional & Off-Subspace Anomaly Detection
ad <- detect_dim_anomalies_defi(X_hdlss, K_fixed = 1L)
ad$score_unified

# Bounded-Memory Streaming & Concept Drift
st <- run_stream_defi(X_stream, checkpoint_every = 200L, M_max = 100L)
st$checkpoints

# Zero-CV Decision Trees & Forest Governance
tr <- fit_defi_tree(X_train, y_train, allow_oblique = TRUE)
predict(tr, X_test)

# Time-Series & Spatiotemporal Regime Inference
ts_fit <- select_ts_defi(as.numeric(datasets::Nile), max_k = 4L)
st_fit <- select_spatiotemporal_defi(F_mat, coords, max_k = 5L)

# Robust & Cross-Loading Latent Factor Analysis
fa_fit <- select_factor_defi(X_items, max_m = 6L)
fa_fit$m_povm

# Inspect curated benchmark tables directly inside R
defi_benchmarks("fcps_headline")
```

![Built-in DEFI clustering diagnostic plots on datasets::iris](man/figures/clustering-iris-quickstart.png)

*Built-in `plot(fit, type = ...)` views from `fit <- defi_cluster(iris, max_k = 6L)`: cluster assignments in PCA space ($K^* = 3$, ARI 0.922 vs. GMM-BIC's $K = 2$, ARI 0.568), the Scale-DEFI score profile across $K$, and per-observation soft assignment entropy highlighting the `versicolor`/`virginica` boundary.*

---

## Benchmark Summary

Complete benchmark tables, competitor comparisons, and reproduction commands
are available in [benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md) and
programmatically via `defi_benchmarks()`.

| Application | Method | Headline Result | Key Baseline Comparison |
| :--- | :--- | :--- | :--- |
| FCPS Clustering (13 datasets) | `Scale-DEFI + Adaptive KL-POVM` | **0.9550** Full-11 FCPS Mean (0.996 Med), **0.9543** Grand-13, 0.000 Seed SD | Oracle HDBSCAN 0.8740; GMM ICL 0.6484; BIC 0.5443 |
| Held-Out Trust & Conflict (160 DS) | `optimize_adaptive_kl_povm_defi()` | **0.976** Trust AUC, **0.819** Conflict Failure AUC (81.5% capture) | Cuts accepted mean Brier regret by 62% |
| Anomaly Detection (HDLSS / OOD) | `AD-Soft-DEFI-2-ICL` | **0.9995** ROC / **0.9966** PR (#1/7), 100% HDLSS Null, 0.195 ID MAE | LOF 0.976; OC-SVM 0.833; iForest 0.766 |
| Streaming & Drift Detection | `Stream-Soft-DEFI-2-ICL` | **0.86 µs/pt**, flat **12 KB** RAM, **1.0000** Split-Drift AUC (3.6 ms) | ADWIN 0.511; Hotelling $T^2$ 0.554; Batch 19.1 GB |
| Tree Methods & Governance | `AD-DEFI-Tree` / Path-1 `RF` | **97.8%** Null protection (zero CV), 2-leaf WDBC 0.953, 10–15× RF compression | CTree 94.4%; CART 1SE 80.0%; Breiman RF 9,837 lvs |
| Time Series & Spatiotemporal | `Dep-Soft-DEFI-2-ICL` | **100%** AR(1) Null, **0.950** TS ARI, **1.000** Nile (1898), **0.837** ST ARI | PELT/BOCPD 0% AR(1) Null; Naive i.i.d. DEFI 0.611 ST |
| Factor Analysis | `select_factor_defi()` | **100%** Hit on 40% cross-loadings and contaminated $t_3$/aberrant items | Parallel Analysis 53.8%; EGA 68.8%. |

---

## Repository Structure

```text
DEFI-Library/
├── DESCRIPTION / NAMESPACE / LICENSE.md # Package metadata and exports
├── src/                                 # Compiled C99 computational kernels
│   ├── defi.h                           # Shared constants, Cholesky, RNG & prototypes
│   ├── init.c                           # Native routine registration
│   ├── kernels_core.c                   # Multiscale RBF, Renyi-2 DEFI, LOO, KL-POVM grad
│   ├── kernels_stream.c                 # Micro-clusters, RKHS W2_mc, Macro-GMM EM, D_CS
│   ├── kernels_tree.c                   # Pre-sorted CART, bootstrap U, local DEFI gate
│   └── kernels_dep.c                    # Coupled W_dep, N_eff, HMM FB/Viterbi, Potts HMRF
├── R/                                   # R user interface and roxygen2 documentation
├── man/                                 # Manual pages and README figures (man/figures/)
├── docs/                                # Mathematical and software architecture notes
├── vignettes/                           # Reproducible package vignettes
├── inst/examples/                       # Six standalone runnable example scripts
├── inst/extdata/benchmarks/             # Bundled CSV benchmark tables for defi_benchmarks()
├── benchmarks/                          # BENCHMARKS.md, run_benchmarks.R, figure generator
└── tests/testthat/                      # Unit tests and mathematical identity checks
```

---

## Reproducible Examples & Verification

```bash
# Run all six standalone application examples
Rscript inst/examples/01_fcps_clustering_adaptive_kl_povm.R
Rscript inst/examples/02_anomaly_detection_hdlss_ood.R
Rscript inst/examples/03_streaming_drift_microclusters.R
Rscript inst/examples/04_tree_methods_and_forest_governance.R
Rscript inst/examples/05_spatiotemporal_and_time_series.R
Rscript inst/examples/06_factor_analysis_crossloadings_robust.R

# Run the live benchmark and timing suite
Rscript benchmarks/run_benchmarks.R

# Regenerate the README clustering figures in man/figures/
Rscript benchmarks/generate_readme_figures.R

# Build and check the package
R CMD build . && R CMD check --no-manual DEFI_1.0.0.tar.gz
```
