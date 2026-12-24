# Information Sciences (2026) Manuscript Replication Package (`v1.2.2-ins`)

Replication scripts, helper implementations, and full-precision benchmark CSV artifacts for:

> **The Double-Entropy Fit Index (DEFI): A Regularized Information-Theoretic Framework for Partition Selection**  
> Gabriel Lawrence and Daniel Otero-León (*Information Sciences*, 2026; release tag `v1.2.2-ins`).

## Directory Structure

- `scripts/` — Self-contained R replication scripts (execute from this directory: `benchmarks/information_sciences_2026/`).
- `data/` — Full-precision CSV outputs backing all clustering, dimensionality, ablation, anchor-sensitivity, Sobol, and paired-uncertainty tables.
- `helpers/` — Supporting R/C++ helper routines (`Soft_DEFI_Models.R`, `Soft_vs_Hard_CMAES_Models.R`, `Makevars`).

## Exact Mapping of Scripts and Data to Manuscript Tables & Figures

| Manuscript Element | Generating Script(s) | Output CSV(s) / Figure(s) |
|---|---|---|
| **Table 7 & Table 8** (Study 2a: Expanded 22-dataset matched-pool CVI benchmark with classical + DBCV, CVNN, 2D Structural Entropy, HDBSCAN, & paired bootstrap CIs) | `scripts/run_expanded_study2b_modern_cvis.R`, `scripts/run_hdbscan_fixed_minpts10.R`, `scripts/run_paired_bootstrap_uncertainty.R` | `data/expanded_22_same_pool_cvis.csv`, `data/expanded_22_paired_bootstrap.csv`, `data/same_profiled_pool_cvis.csv`, `data/hdbscan_fixed_minpts10.csv`, `data/hdbscan_dbcv_tuned.csv`, `data/paired_bootstrap_uncertainty.csv` |
| **Table 9** (Study 2b: Direct boundary refinement audit across four regimes) | `scripts/run_audit_and_modern_hc.R`, `scripts/run_simplex_and_polish_fig.R` | `data/audit_refinement_four_regimes.csv`, `data/simplex_refinement_results.csv` |
| **Table 10 & Appendix Table G.1** (Study 2c: Modern frozen-weight DEFI-HC, equivalence audit, & $K=2$ pillar diagnosis) | `scripts/run_audit_and_modern_hc.R`, `scripts/run_anchor_and_hc_diagnostics.R` | `data/defi_hc_modern_study2c.csv`, `data/defi_hc_modern_tableG1.csv`, `data/audit_criterion_equivalence.csv`, `data/defi_hc_collapse_diagnosis.csv` |
| **Figure 3, Tables 11–12 & Appendix Tables G.2, G.4** (Study 3a/3b: DEFI-DR dimensionality, unfolding, & Target Macro-F1) | `scripts/run_modern_study3_dr.R`, `scripts/regenerate_fig3_defi_dr.R` | `data/study3a_per_dataset.csv`, `data/study3a_summary_ref19.csv`, `data/study3a_summary_uci7.csv`, `data/study3b_manifold_unfolding.csv`, `data/study3b_target_macro_f1.csv`, `data/fig3_defi_dr_pillars.csv`, `figs/defi_isomap_selection_motif.pdf` |
| **Table 13 & Figure 4** (Study 4a: Grouped criterion ablation, weight-freezing audit, & entropy-component diagnostic) | `scripts/run_revisions_benchmarks.R` (data), `scripts/run_simplex_and_polish_fig.R` (polished Figure 4) | `data/grouped_criterion_ablation.csv`, `data/weight_freezing_audit.csv`, `data/entropy_component_diagnostic.csv`, `figs/fig_entropy_component_diagnostic.pdf` |
| **Table 14** (Study 4a: Stability anchor $Y$ sensitivity audit across 7 configurations) | `scripts/run_anchor_and_hc_diagnostics.R` | `data/anchor_sensitivity_audit.csv` |
| **Table 15 & Appendix Figure G.1** (Study 4b: Frozen-weight 3D optimizer/homotopy ablation & multi-topology Sobol GSA around $\boldsymbol{\omega}_0$) | `scripts/run_frozen_study4b_and_sobol.R` | `data/study4b_frozen_optimizer_ablation.csv`, `data/sobol_frozen_multitopology.csv`, `figs/fig_sobol_ari_master.pdf`, `figs/cmaes_trajectory_twodiamonds.pdf` |

## Quick Verification

From `benchmarks/information_sciences_2026/`:

```bash
Rscript scripts/run_hdbscan_fixed_minpts10.R
Rscript scripts/run_paired_bootstrap_uncertainty.R
Rscript scripts/run_expanded_study2b_modern_cvis.R
Rscript scripts/run_anchor_and_hc_diagnostics.R
Rscript scripts/run_frozen_study4b_and_sobol.R
Rscript scripts/regenerate_fig3_defi_dr.R
```

## Software Environment

- **Primary simulations & benchmarks (Study 1, Study 2c, Study 3, Study 4a):** R 4.6.1 (`aarch64-apple-darwin25.4.0`), `future.seed = TRUE`, single-threaded BLAS (`RhpcBLASctl` v0.23.42).
- **Expanded 22-dataset modern-CVI benchmark, standardized HDBSCAN baseline, anchor/HC diagnostics, frozen-weight Study 4b/Sobol, & paired bootstrap uncertainty:** R 4.6.2 (2026-10-29, `aarch64-apple-darwin25.4.0`), seed `2026` ($B = 10{,}000$).
- **Core packages:** `Rcpp` v1.1.2, `RcppArmadillo` v15.8.0.1, `mclust` v6.1.4, `dbscan` v1.3.0, `cluster` v2.1.8.3, `igraph` v2.3.4, `FCPS` v1.5.0, `mlbench` v2.1.11, `doBy` v4.7.2, `MASS` v7.3.66, `latentFactoR` v0.0.7, `EGANet` v2.4.1, `psych` v2.6.5, `lavaan` v0.6.21, `sensitivity` v1.31.0, `randtoolbox` v2.0.5, `tidyverse` v2.0.0, `ggplot2` v4.0.5, `patchwork` v1.3.2.
