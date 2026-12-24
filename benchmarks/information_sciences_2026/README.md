# Information Sciences (2026) Manuscript Replication Package

Replication scripts, helper implementations, and benchmark CSV artifacts for:

> **The Double-Entropy Fit Index (DEFI): A Regularized Information-Theoretic Framework for Partition Selection**  
> Gabriel Lawrence and Daniel Otero-León (*Information Sciences*, 2026; release tag `v1.0.0-ins`).

## Directory Structure

- `scripts/` — Self-contained R replication scripts (run from this directory: `benchmarks/information_sciences_2026/`).
- `data/` — Full-precision benchmark CSV outputs backing the manuscript tables and uncertainty analyses.
- `helpers/` — Supporting R/C++ helper routines (`Soft_DEFI_Models.R`, `Soft_vs_Hard_CMAES_Models.R`, `Makevars`).

## Mapping of Scripts and Data to Manuscript Tables

| Manuscript Element | Script | Primary Output CSV(s) |
|---|---|---|
| **Table 7** (Study 2b: Matched ICL-profiled & complete-pool CVI comparison) | `scripts/run_revisions_benchmarks.R`, `scripts/run_hdbscan_fixed_minpts10.R` | `data/same_pool_cvi_and_optimizers.csv`, `data/same_profiled_pool_cvis.csv`, `data/hdbscan_fixed_minpts10.csv`, `data/hdbscan_dbcv_tuned.csv` |
| **Table 8** (Study 2b: Paired dataset-level bootstrap 95% CIs & exact Wilcoxon tests) | `scripts/run_paired_bootstrap_uncertainty.R` | `data/paired_bootstrap_uncertainty.csv` |
| **Table 9** (Study 2b: Direct boundary refinement audit across four regimes) | `scripts/run_audit_and_modern_hc.R`, `scripts/run_simplex_and_polish_fig.R` | `data/audit_refinement_four_regimes.csv`, `data/simplex_refinement_results.csv` |
| **Table 10 & Appendix Table G.1** (Study 2c: Modern frozen-weight DEFI-HC & equivalence audit) | `scripts/run_audit_and_modern_hc.R` | `data/defi_hc_modern_study2c.csv`, `data/defi_hc_modern_tableG1.csv`, `data/audit_criterion_equivalence.csv` |
| **Tables 11–12 & Appendix Tables G.2, G.5** (Study 3a/3b: DEFI-DR dimensionality & unfolding) | `scripts/run_modern_study3_dr.R` | `data/study3a_per_dataset.csv`, `data/study3a_summary_ref19.csv`, `data/study3a_summary_uci7.csv`, `data/study3b_manifold_unfolding.csv` |
| **Table 13 & Figure 4** (Study 4a: Grouped criterion ablation, entropy diagnostic, weight-freezing audit) | `scripts/run_revisions_benchmarks.R` | `data/grouped_criterion_ablation.csv`, `data/entropy_component_diagnostic.csv`, `data/weight_freezing_audit.csv` |

## Quick Verification (Tables 7–8 & Paired Uncertainty)

From `benchmarks/information_sciences_2026/`:

```bash
Rscript scripts/run_hdbscan_fixed_minpts10.R
Rscript scripts/run_paired_bootstrap_uncertainty.R
```

This regenerates `data/hdbscan_fixed_minpts10.csv` (All-14 ARI `0.8180`, Exact-$K$ `57.1%`, MAE($K$) `0.79`) and `data/paired_bootstrap_uncertainty.csv` (`B = 10,000` nonparametric paired bootstrap resamples over datasets, `set.seed(2026)`, exact two-sided Wilcoxon signed-rank $p$-values, and family-wise Holm-adjusted $p$-values).

## Software Environment

- **Primary simulations & benchmarks:** R 4.6.1 (`aarch64-apple-darwin25.4.0`), `future.seed = TRUE`, single-threaded BLAS (`RhpcBLASctl` v0.23.42).
- **Standardized HDBSCAN baseline & paired bootstrap uncertainty:** R 4.6.2 (`aarch64-apple-darwin25.4.0`), `dbscan` v1.3.0, seed `2026` ($B = 10{,}000$).
- **Core packages:** `Rcpp` v1.1.2, `RcppArmadillo` v15.8.0.1, `mclust` v6.1.4, `dbscan` v1.3.0, `cluster` v2.1.8.3, `FCPS` v1.5.0, `mlbench` v2.1.11, `latentFactoR` v0.0.7, `EGANet` v2.4.1, `psych` v2.6.5, `lavaan` v0.6.21, `sensitivity` v1.31.0, `randtoolbox` v2.0.5, `tidyverse` v2.0.0.
