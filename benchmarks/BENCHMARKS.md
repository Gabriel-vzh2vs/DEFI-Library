# DEFI Benchmark Suite & Empirical Reference

This document consolidates the headline benchmark results across all six
applications in the `DEFI` package. Every table below is also bundled inside
the package as CSV data accessible via `DEFI::defi_benchmarks()`, and a live
verification script is provided in [benchmarks/run_benchmarks.R](run_benchmarks.R).

---

## 1. FCPS & General Clustering (`Scale-DEFI + Adaptive KL-POVM`)

Evaluated across all 11 FCPS suites (including full $N = 4{,}002$ `GolfBall`)
plus `Iris` and `Tetragonula` (Grand-13), across a 5-bandwidth sweep
$\sigma_{\mathrm{mult}} \in \{0.5, 0.8, 1.0, 1.2, 1.5\}$ (65 cells).

| Method | Full-11 FCPS Mean (Med) | Grand-13 ARI | 11 Multi-Cluster ARI | 5-BW Grand-13 Mean (Range) | Hit % / MAE($K^*$) | Seed SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Scale-DEFI POVM + Adaptive KL-POVM (q=1)` | **0.9550** (**0.996**) | **0.9543** | **0.9479** | **0.9305** (0.050) | **81.8%** / 0.636 | 0.000 |
| `Scale-Norm Soft-DEFI-2 POVM (q=1)` | 0.9335 (0.974) | 0.9348 | 0.9248 | 0.9215 (0.024) | 81.8% / 0.636 | 0.000 |
| `Scale-Norm Soft-DEFI-2 Quad (q=2)` | 0.9052 (0.974) | 0.9108 | 0.8965 | 0.9119 (**0.004**) | 81.8% / **0.364** | 0.000 |
| `HDBSCAN (Oracle minPts, NN-Assigned)` | 0.8904 (1.000) | 0.8740 | 0.9420 | — | 63.6% / 0.818 | 0.000 |
| `Hard-DEFI-2 (Within-K ICL)` | 0.7203 (0.734) | 0.7021 | 0.7719 | — | 27.3% / 1.455 | 0.000 |
| `Soft-DEFI POVM (CMA-ES, q=1)` | 0.6893 (0.855) | 0.6773 | 0.7482 | — | 47.3% / 1.459 | 0.133 |
| `GMM ICL` | 0.6237 (0.622) | 0.6484 | 0.6754 | 0.6484 | 45.5% / 2.818 | 0.000 |
| `GMM BIC` | 0.5007 (0.489) | 0.5443 | 0.5523 | 0.5443 | 27.3% / 3.909 | 0.000 |

**Held-out trust & conflict validation (160 unseen datasets):**
- Distributional/geometric trust discrimination: **0.976** ROC-AUC (0.999 excluding Crossed-X).
- Conflict uncertainty flag $C = |g_{\mathrm{PPC}} - g_{\mathrm{Graph}}|$: **0.819** failure ROC-AUC (81.5% severe-failure capture; reduces accepted mean Brier regret from 0.0261 to 0.0100).
- Overlapping GMMs (Suite A, 45 runs): `Scale-DEFI Quad + Adaptive KL-POVM` ranks #1 overall (0.692–0.699 ARI, 0.088–0.098 Brier vs. 0.569 BIC / 0.538 ICL).

---

## 2. Anomaly Detection (`AD-Soft-DEFI-2-ICL`)

480 synthetic trials, 5 canonical competitor bake-offs, and 4 real datasets:

| Benchmark | `AD-Soft-DEFI-2-ICL` | Canonical Baselines | Key Takeaway |
| :--- | :---: | :---: | :--- |
| HDLSS Null ($p = 10 \dots 1500$, 100 trials) | **100.0%** exact $K^*=1$ | Hard-DEFI-2: 0.0% | Complete Type-I null protection |
| HDLSS Signal ($p = 10 \dots 1500$, 100 trials) | **100.0%** Hit, **0.998** ARI | Naive Soft-DEFI: 0.598; MPPCA-ICL: 0.301 | Cures distance concentration |
| Mixed Intrinsic Dim (1D+2D+4D UoS) | **0.965** ARI (0.956 UoS) | No-Grassmann: 0.286; DBSCAN: 0.000 | +0.670 ARI on intersecting subspaces |
| OOD & Dimensionality Anomalies (7 detectors) | **0.9995** ROC / **0.9966** PR (#1/7) | MCD: 0.988; LOF: 0.976; OC-SVM: 0.833; iForest: 0.766 | Universal OOD + $K^*$ stability |
| Intrinsic Dim Estimation (45 trials) | **0.195** MAE (#1/7) | TwoNN: 29.98; Levina-Bickel: 18.63 | 0.065 MAE in noisy HDLSS |
| `FCPS::Leukemia` (7,747 genes, $N=554$) | $K^*=3$ (0.940 ARI), Singleton AUC **0.9964** | LOF: 0.5589 Singleton / 0.2829 Rare | Joint subtype + singleton OOD |

---

## 3. Streaming Data (`Stream-Soft-DEFI-2-ICL`)

460 synthetic streams, 5 canonical streaming bake-offs, and 4 real streams:

| Benchmark | `Stream-Soft-DEFI-2-ICL` | Canonical Baselines | Key Takeaway |
| :--- | :---: | :---: | :--- |
| Throughput & Memory Footprint | **0.86 µs/pt**, flat **12 KB** RAM | Batch DEFI: 19.1 GB (1,275× larger) | 59× less entropy bias via RKHS $\overline{\mathbf{W}^{\circ 2}}$ |
| Topology Lifecycle (Birth/Death/Split/Merge) | **100.0%** exact $K^*(t)$, 0.977 ARI | CluStream-BIC: no transition classifier | Classifies all 4 lifecycles |
| Zero-Mean Split Drift Detection | **1.0000** ROC / **0.9997** PR (3.6 ms) | ADWIN: 0.511; Hotelling $T^2$: 0.554; Energy: 0.966 (65 ms) | 18× faster than Energy test |
| Scale Drift (3×) + 5% Outlier Bursts | **100.0%** Hit, **0.996** ARI (#1/8) | DenStream: 65%; CluStream-Sil: 53.3% | Adaptive $\hat{\sigma}(t)$ + novelty guard |
| Streamed FCPS ($M \le 90$) | **4/4** exact $K^*$, **0.933** Mean ARI | CluStream-BIC: 0.680; Hard-DEFI-2: 0.567 | Near-oracle FCPS in 12 KB |

---

## 4. Tree Methods & Forest Governance (`AD-DEFI-Tree / RF`)

| Benchmark | DEFI Tree / Forest Method | Canonical Baselines | Key Takeaway |
| :--- | :---: | :---: | :--- |
| Pure Null ($p = 10, 50, 300$, 90 trials) | **100.0%** Cls / **95.6%** Reg (97.8%) | CTree: 94.4%; CART 1SE: 80.0%; Hard: 5.6% | #1 null protection, zero CV folds |
| 6% Outliers + OOD Test (Single Tree) | Clean **2.56** / OOD **1.05** (1.000 AUC) | CART CV-min: 3.10 / 3.02; CTree: 3.33 / 6.71 | -17% to -31% Clean RMSE |
| Hybrid Oblique MP Tree (`WDBC`, 10 splits) | **0.953** Acc (2.0 leaves) | Axis-Only: 0.924; CART CV-min: 0.935 | 2-leaf tree matches 300-tree RF |
| Path 1: DEFI-Stratified RF (14-DS Bake-Off) | Grand Rank **4.11** / Cls Rank **3.31** (#2) | Breiman RF: 5.18 / 4.94; OOB-Tuned RF: 4.06 Cls | Beats Breiman RF with zero tuning |
| Path 1: Forest Compression (300 to 20 trees) | **10×–15×** smaller (984 leaves) | Full RF: 9,837 leaves (Reg $R^2$: 0.758 vs 0.732) | Matches/beats full RF at 93% compression |
| Anomaly-Protected RF: Boston 8% Gross $Y$-Outliers | Protected **3.54** RMSE ($p = 0.002$) | Breiman RF: 8.42; Huber-Y: 4.56 | -58% RMSE vs RF, -22% vs Huber-Y |

---

## 5. Time Series & Spatiotemporal (`Dep-Soft-DEFI-2-ICL`)

280 synthetic trials, 5 canonical bake-offs, and 4 real datasets:

| Benchmark | `Dep-Soft-DEFI-2-ICL` | Canonical Baselines | Key Takeaway |
| :--- | :---: | :---: | :--- |
| Stationary AR(1) Null ($\phi \in [0, 0.92]$) | **100.0%** exact $K^*=1$ (100 trials) | GMM BIC: 50%; PELT/BOCPD: 0% (10–14 segs) | Eliminates serial false splits |
| Regime-Switching TS (60 trials) | **0.950** ARI, **95.0%** Hit, 0.0120 Brier | AR-HMM ICL: 0.945; GMM BIC: 0.797 | Best accuracy & soft calibration |
| Spatiotemporal & Matérn GRF (60 trials) | **0.837** ARI, **85.0%** Hit | Naive i.i.d. Soft-DEFI: 0.611; SPDE-BIC: 0.664 | +0.226 ARI over i.i.d. DEFI |
| `datasets::Nile` (1871–1970) | **$K^*=2$** (1898 exact, **1.000** ARI) | AR-HMM ICL & GMM BIC: $K=1$ | Exact Aswan Dam break recovery |
| `datasets::quakes` (1,000 Fiji quakes) | **$K^*=3$** (0.761 ARI, $S_{\mathrm{eff}}=63.3$) | Potts HMRF BIC/ICL: $K=6$ (0.493) | Clean 3-zone subduction slab |

---

## 6. Factor Analysis (`select_factor_defi()` / `soft_defi_factor_select()`)

| Benchmark | Soft-DEFI Factor Analysis | Canonical Baselines | Key Takeaway |
| :--- | :---: | :---: | :--- |
| 40% Cross-Loading EFA (25 seeds) | **100.0%** Hit (Quad) / 96.0% (POVM) | Hard-DEFI: 0.0% ($\bar{m}^*=6.36$) | Robust to cross-loadings ($r=0.998$) |
| Pathological Factor Dim (80 trials) | **100.0%** exact $m^*$ Hit (MAE = 0.00) | Parallel Analysis: 53.8%; EGA: 68.8%; MAP: 56.2% | Immune to $t_3$, aberrant rows & doublets |
| Pathological FA Competitor Bake-Off | **100.0%** Hit (MAE = 0.00) | EGA-TMFG: 73.3%; EGA-GLASSO: 53.3%; FA-BIC: 0% | Zero over-extraction under contamination |
| `psych::bfi` & `EGAnet::depression` | BFI $m^*=5$; Dep **$m^*=3$** + 0.9431 Aberrant AUC | Parallel / EGA: over-extracts Depression to $m=4$ | Exact 3-scale recovery + aberrant OOD |
| Online Streaming Factor Dim (60 streams) | **97.5%** Hit (MAE = 0.033, #1/6) | PCA-BIC: 66.7%; Parallel: 37.8%; Kaiser: 33.3% | Tracks factor emergence/collapse under $t_3$ |

---

## Live Reproduction

Run the self-contained verification and timing benchmark on your machine:

```bash
Rscript benchmarks/run_benchmarks.R
```
