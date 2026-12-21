# DEFI 1.0.0

* Initial release of the `DEFI` R package with compiled C99 kernels and zero
  external C/C++ dependencies.
* **Core Soft-DEFI & Adaptive KL-POVM**: Added `SoftDefi.index()`,
  `optimize_soft_defi_ib()`, and the SVD-patched Global Adaptive KL-POVM
  simplex refinement algorithm `optimize_adaptive_kl_povm_defi()` with PPC-MMD
  and positive-degree Ky Fan trust gates plus conflict-uncertainty diagnostics.
* **FCPS & General Clustering**: Added the deterministic two-stage
  Scale-DEFI + Adaptive KL-POVM pipeline (`defi_cluster()`,
  `select_scale_soft_defi2()`, `build_defi_cluster_cache()`).
* **Anomaly Detection (`AD-Soft-DEFI-2-ICL`)**: Added Marchenko-Pastur optimal
  shrinkage dual kernels (`build_mp_denoised_W()`), Gibbs-Grassmannian local
  tangent kernels (`build_grassmann_schur_W()`), exact dual-Gram Renyi-2
  participation ratios (`defi_participation_ratio()`), and multi-channel
  dimensionality anomaly detection (`detect_dim_anomalies_defi()`).
* **Streaming Data (`Stream-Soft-DEFI-2-ICL`)**: Added bounded-memory damped
  micro-cluster coresets (`defi_stream_ingest()`), RKHS covariance-corrected
  squared kernels, weighted macro-GMM EM, dual-timescale Cauchy-Schwarz drift
  monitoring (`defi_stream_dcs_monitor()`), structural transition
  classification, and end-to-end streaming inference (`run_stream_defi()`).
* **Tree Methods & Forest Governance**: Added OOB-calibrated local
  `AD-Soft-DEFI-2-ICL` trees and forests (`fit_defi_tree()`, `fit_defi_rf()`),
  oblique MP-subspace splits, DEFI-stratified feature modules
  (`defi_feature_modules()`), Breiman-Renyi-2 effective ensemble size
  (`defi_forest_beff()`), and post-hoc forest compression
  (`compress_forest_defi()`).
* **Spatiotemporal & Time Series (`Dep-Soft-DEFI-2-ICL`)**: Added exact
  Bretherton-Renyi-2 effective sample size (`defi_neff_renyi2()`), nuisance-
  calibrated temporal/spatial effective sample size estimators, Bochner-Schur
  coupled kernels, Baum-Welch AR-HMMs with exact Markov chain entropy
  (`fit_ar_hmm_defi()`, `select_ts_defi()`), and Potts HMRF spatiotemporal
  regime selection (`fit_hmrf_defi()`, `select_spatiotemporal_defi()`).
* **Factor Analysis**: Added cross-loading EFA/PCA dimensionality selection
  (`soft_defi_factor_select()`) and robust Spearman-sin copula / Marchenko-Pastur
  null-gated factor selection (`select_factor_defi()`).
