# Information Sciences (2026) Manuscript Replication Package (`v1.3.0-ins`)

Replication scripts, helper implementations, and full-precision benchmark CSV artifacts for:

> **The Double-Entropy Fit Index (DEFI): A Regularized Information-Theoretic Framework for Partition Selection**  
> Gabriel Lawrence and Daniel Otero-León (*Information Sciences*, 2026, release tag `v1.3.0-ins`).

The primary scoring engine across variable networks (Study 1) and observation clustering (Studies 2--4) uses the positive-semidefinite $t$-step self-tuning Diffusion Gram kernel $\mathbf{K}^{(t)}$ with exact unit diagonal ($k_{\mathrm{loc}} = \min(3, \lfloor P/3 \rfloor), t = 4$ on variable correlation dissimilarity; $k_{\mathrm{loc}} = 10, t = 16$ on observation distances) paired with the 1-step local graph $\mathbf{W}_{\mathrm{loc}}^{(0)}$ at a single fixed weight vector $\boldsymbol{\omega}_0$. Core functions `build_diffusion_gram()`, `eval_hard_defi_diffusion()`, and `select_hard_defi_diffusion()` are exported directly from the root `DEFI` R package (`R/adaptive_kl_povm.R` and `R/clustering_fcps.R`), and the $\mathcal{O}(N r^2 + k N)$ per-candidate (linear in $N$ for fixed rank $r$ after graph and basis construction) reversible spectral factorization resides in `scripts/diffusion_gram_helper.R` (mirrored in `helpers/`).

## Directory Structure

- `scripts/` — Self-contained R replication scripts (execute from this directory: `benchmarks/information_sciences_2026/`).
- `data/` — Full-precision CSV outputs backing all clustering, sensitivity, dimensionality, ablation, anchor-sensitivity, Sobol, and paired-uncertainty tables.
- `figs/` — Regenerated vector PDF figures for the manuscript and Electronic Companion.
- `helpers/` — Supporting R/C++ helper routines (`diffusion_gram_helper.R`, `Soft_DEFI_Models.R`, `Soft_vs_Hard_CMAES_Models.R`, `Makevars`).

## Exact Mapping of Scripts and Data to Manuscript Tables & Figures

| Manuscript Element | Generating Script(s) | Output CSV(s) / Figure(s) |
|---|---|---|
| **Table 5 & Appendix Table G.4** (Study 1a/1b: Combined Population-Analytic 432-condition + Full 432-cell $\times 100$-rep Finite-Sample Monte Carlo DEFI-FA suite, Remark B.1 severed-Laplacian diagnostic, exhaustive Stirling partition lattices up to 700,074 partitions, & C++ microsecond runtime timings) | `scripts/run_modern_study1_factor.R` | `data/study1a_pop_analytic_432.csv`, `data/study1a_mc_432_cells.csv`, `data/study1b_stirling_modern.csv`, `data/study1_runtime_modern.csv` |
| **Table 6, Table 7 & Appendix Table G.2** (Study 2a: Expanded 25-dataset recoverable CVI benchmark — all 9/9 multi-cluster coordinate `FCPS` benchmarks including stratified `EngyTime` and `Hepta`, `mlbench::mlbench.2dnormals` `TwoDNormals`, 3 canonical manifolds, & 12 UCI — across complete unprofiled and matched ICL-profiled pools, unfiltered 28-dataset audit, 24-cell $(k_{\mathrm{loc}}, t)$ sensitivity plateau, global-RBF $\mathbf{W}_{\mathrm{ms}}$ ablation, classical + DBCV, CVNN, 2D Structural Entropy, HDBSCAN, paired bootstrap CIs, Holm, & Westfall--Young $p_{\mathrm{WY}}$) | `scripts/run_expanded_study2b_modern_cvis.R`, `scripts/run_hdbscan_fixed_minpts10.R`, `scripts/run_paired_bootstrap_uncertainty.R`, `scripts/run_benchmark_integrity_audits.R` | `data/expanded_25_same_pool_cvis.csv`, `data/expanded_25_paired_bootstrap.csv`, `data/diffusion_kt_sensitivity.csv`, `data/study2a_unfiltered_28_audit.csv`, `data/same_profiled_pool_cvis.csv`, `data/hdbscan_fixed_minpts10.csv`, `data/hdbscan_dbcv_tuned.csv`, `data/paired_bootstrap_uncertainty.csv` |
| **Table 8** (Study 2b: Direct boundary refinement audit across four regimes under $\mathbf{K}^{(t)}$ and $\mathbf{W}_{\mathrm{diff}}$ acceptance) | `scripts/run_audit_and_modern_hc.R`, `scripts/run_simplex_and_polish_fig.R` | `data/audit_refinement_four_regimes.csv`, `data/simplex_refinement_results.csv` |
| **Table 9 & Appendix Table G.1** (Study 2c: Frozen-weight DEFI-HC across Core-14 and 8 extended benchmarks including `HouseVotes84`, equivalence audit, & pillar decomposition) | `scripts/run_audit_and_modern_hc.R`, `scripts/run_anchor_and_hc_diagnostics.R` | `data/defi_hc_modern_study2c.csv`, `data/defi_hc_modern_tableG1.csv`, `data/audit_criterion_equivalence.csv`, `data/defi_hc_collapse_diagnosis.csv` |
| **Figure 3, Tables 10--11 & Appendix Tables G.3, G.5** (Study 3a/3b: DEFI-DR vs. 11 principled dimensionality estimators across 13 latent-factor + 6 geometric/physical manifolds + 7 UCI, Jacobian rank audit, & 7-manifold unfolding with DEFI-HC/DEFI-GMM) | `scripts/run_modern_study3_dr.R`, `scripts/regenerate_fig3_defi_dr.R`, `scripts/run_benchmark_integrity_audits.R` | `data/study3a_dataset_catalog.csv`, `data/study3a_per_dataset.csv`, `data/study3a_summary_ref19.csv`, `data/study3a_summary_gt16.csv`, `data/study3a_summary_uci7.csv`, `data/study3a_summary_all26.csv`, `data/study3a_physical_jacobian_audit.csv`, `data/study3b_manifold_unfolding.csv`, `data/study3b_target_macro_f1.csv`, `data/fig3_defi_dr_pillars.csv`, `figs/defi_isomap_selection_motif.pdf` |
| **Table 12 & Figure 4** (Study 4a: Grouped criterion ablation, weight-freezing audit, & Diffusion-Gram entropy-component diagnostic) | `scripts/run_revisions_benchmarks.R` | `data/grouped_criterion_ablation.csv`, `data/weight_freezing_audit.csv`, `data/entropy_component_diagnostic.csv`, `figs/fig_entropy_component_diagnostic.pdf` |
| **Table 13** (Study 4a: Stability anchor $Y$ sensitivity audit across 7 configurations in both profiled and unprofiled modes) | `scripts/run_anchor_and_hc_diagnostics.R` | `data/anchor_sensitivity_audit.csv` |
| **Table 14, Figure 2 & Appendix Figure G.1** (Study 4b: Frozen-weight 3D DEFI-CMA-ES homotopy ablation over $(\tilde{K}, \alpha_{\mathrm{loc}}, t)$ & multi-topology QMC Sobol GSA around $\boldsymbol{\omega}_0$) | `scripts/run_frozen_study4b_and_sobol.R` | `data/study4b_frozen_optimizer_ablation.csv`, `data/sobol_frozen_multitopology.csv`, `figs/fig_sobol_ari_master.pdf`, `figs/cmaes_trajectory_twodiamonds.pdf` |

## Quick Verification

From `benchmarks/information_sciences_2026/`:

```bash
Rscript scripts/run_modern_study1_factor.R
Rscript scripts/run_hdbscan_fixed_minpts10.R
Rscript scripts/run_expanded_study2b_modern_cvis.R
Rscript scripts/run_modern_study3_dr.R
Rscript scripts/run_audit_and_modern_hc.R
Rscript scripts/run_revisions_benchmarks.R
Rscript scripts/run_paired_bootstrap_uncertainty.R
Rscript scripts/run_anchor_and_hc_diagnostics.R
Rscript scripts/run_frozen_study4b_and_sobol.R
Rscript scripts/regenerate_fig3_defi_dr.R
Rscript scripts/run_benchmark_integrity_audits.R
```

## Software Environment

- **Primary simulations & benchmarks (Study 2c, Study 3, Study 4a):** R 4.6.1 (`aarch64-apple-darwin25.4.0`), `future.seed = TRUE`, single-threaded BLAS (`RhpcBLASctl` v0.23.42).
- **Modernized Diffusion-Gram Study 1 suite, expanded Study 2--4 benchmarks, 24-cell $(k_{\mathrm{loc}}, t)$ sensitivity grid, updated Study 3b, anchor/HC diagnostics, frozen-weight 3D Diffusion-CMA-ES/Sobol, & paired bootstrap / Holm / Westfall--Young inference:** R 4.6.2 (2026-10-29, `aarch64-apple-darwin25.4.0`), seed `2026` ($B = 10{,}000$, $20{,}000$ permutations).
- **Core packages:** `Rcpp` v1.1.2, `RcppArmadillo` v15.8.0.1, `Matrix` v1.7.4, `RSpectra` v0.16.2, `mclust` v6.1.4, `dbscan` v1.3.0, `cluster` v2.1.8.3, `igraph` v2.3.4, `FCPS` v1.5.0, `mlbench` v2.1.11, `doBy` v4.7.2, `MASS` v7.3.66, `latentFactoR` v0.0.9, `EGAnet` v2.4.1, `psych` v2.6.5, `lavaan` v0.6.21, `sensitivity` v1.31.0, `randtoolbox` v2.0.5, `tidyverse` v2.0.0, `ggplot2` v4.0.5, `patchwork` v1.3.2.
