#!/usr/bin/env Rscript
# =============================================================================
# Hard-DEFI Revision Benchmark Suite (Information Sciences) - v2 Calibrated
# =============================================================================
# Clean, reproducible, zero-label-leakage benchmarks for HardDEFIPaper:
#   1. Same-Pool CVI Comparison on identical GMM pool (K=2..8 x 13 mclust models)
#      across 10 Study 2 Synthetic/FCPS benchmarks + 4 Real-World UCI datasets
#      (Iris, Wisconsin Breast Cancer, Thyroid, Swiss Banknote):
#        - GMM (BIC), GMM (ICL), Silhouette, Calinski-Harabasz, Davies-Bouldin
#        - Hard-DEFI (Frozen Weights, Scale-Normalized Renyi-2, NO preconditioning)
#        - Hard-DEFI (Frozen Weights + CMA-ES over geometry/K only)
#        - Hard-DEFI + Simplex L-BFGS (Unanchored & Reliability-Anchored KL -> MAP)
#        - Hard-DEFI + Steepest Discrete Coordinate Swaps
#   2. Cross-Algorithm Generalization: DEFI-HC vs native CVIs (Silhouette, CH, DB)
#      on the identical Agglomerative HC pool (Ward.D2, Average, Complete, Single),
#      reporting ARI, Delta K, Pool Oracle ARI, and Within-Pool Oracle Gap.
#   3. Grouped Criterion Ablation (6 configurations) on exact Eq. (10) terms
#      + Topological Pre-Conditioning Ablation + Weight-Freezing Audit.
#   4. Entropy-Component Diagnostic Figure (TwoDiamonds K*=2 & Tetra K*=4)
#      saved cleanly with native pdf() & png() devices.
# =============================================================================

Sys.setenv(
  R_MAKEVARS_USER = normalizePath(
    "DEFI_Applications/extensions/cmaes_soft_vs_hard/Makevars",
    mustWork = TRUE
  )
)

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mclust)
  library(cluster)
  library(FCPS)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
})

out_data_dir <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/data"
out_fig_dir  <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/figs"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(out_fig_dir,  recursive = TRUE, showWarnings = FALSE)

# Load Soft-DEFI reliability gates & adaptive KL-POVM simplex optimizer
source("DEFI_Applications/extensions/soft_defi/Soft_DEFI_Models.R")
source("DEFI_Applications/extensions/soft_defi/HardDEFIPaper/scripts/diffusion_gram_helper.R")
source("DEFI_Applications/extensions/cmaes_soft_vs_hard/Soft_vs_Hard_CMAES_Models.R")

# =============================================================================
# 1. C++ Exact Renyi-2 Kernels (Laplacian Delta H2, Scale-Norm R2, Discrete Swaps)
# =============================================================================
Rcpp::sourceCpp(code = '
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
// [[Rcpp::depends(RcppArmadillo)]]

// Strictly PSD t-step self-tuning Diffusion Gram Kernel K^(t) + 1-step W_loc
// [[Rcpp::export]]
Rcpp::List build_diffusion_gram_cpp(const arma::mat& dmat, int k_loc = 10, int t_steps = 16, double alpha_loc = 1.0) {
    int n = dmat.n_rows;
    int k_use = std::max(1, std::min(k_loc, n - 1));
    int t_use = std::max(1, t_steps);
    double a_sq = std::pow(std::max(alpha_loc, 1e-6), 2);
    arma::vec sig_i(n);
    arma::umat mask(n, n, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        arma::vec col_i = dmat.col(i);
        arma::uvec ord = arma::sort_index(col_i);
        int nb_end = std::min(k_use + 1, n);
        for (int r = 0; r < nb_end; ++r) { int j = ord(r); mask(i, j) = 1; mask(j, i) = 1; }
        double v = col_i(ord(std::min(k_use, n - 1)));
        if (!std::isfinite(v) || v <= 1e-8) {
            double fallback = 1.0; int cnt = 0;
            for (int r = 0; r < n; ++r) {
                double dv = col_i(ord(r));
                if (dv > 1e-8) { cnt++; fallback = dv; if (cnt == k_use) break; }
            }
            v = fallback;
        }
        sig_i(i) = v;
    }
    arma::mat W_knn(n, n, arma::fill::zeros);
    for (int j = 0; j < n; ++j) {
        W_knn(j, j) = 1.0;
        for (int i = j + 1; i < n; ++i) {
            if (mask(i, j) > 0) {
                double d = dmat(i, j);
                double w = std::exp(-(d * d) / (a_sq * sig_i(i) * sig_i(j)));
                W_knn(i, j) = w; W_knn(j, i) = w;
            }
        }
    }
    arma::vec row_s = arma::sum(W_knn, 1);
    arma::mat P_rw = W_knn;
    for (int i = 0; i < n; ++i) P_rw.row(i) /= std::max(row_s(i), 1e-12);
    arma::mat Pt = arma::eye<arma::mat>(n, n);
    arma::mat base = P_rw;
    int e = t_use;
    while (e > 0) {
        if ((e & 1) == 1) Pt = Pt * base;
        e >>= 1;
        if (e > 0) base = base * base;
    }
    arma::mat G = Pt * Pt.t();
    arma::vec rn = arma::sqrt(arma::clamp(G.diag(), 1e-15, 1e300));
    arma::mat K_psd = arma::clamp(G / (rn * rn.t()), 0.0, 1.0);
    K_psd = 0.5 * (K_psd + K_psd.t());
    K_psd.diag().ones();
    arma::mat W2 = K_psd % K_psd;
    double Hg = std::log2(((double)n * (double)n) / std::max(arma::accu(W2), 1e-15));
    arma::mat W_loc = W_knn; W_loc.diag().zeros();
    arma::vec deg = arma::sum(W_loc, 1);
    return Rcpp::List::create(Rcpp::Named("W2") = W2, Rcpp::Named("W_loc") = W_loc,
                              Rcpp::Named("deg") = deg, Rcpp::Named("Hg") = Hg);
}

// [[Rcpp::export]]
arma::mat build_ms_W_cpp(const arma::mat& dist_sq,
                         double sig_base,
                         double sig_mult = 0.8,
                         double ms_ratio = 0.5,
                         double diag_val = 0.0) {
    int n = dist_sq.n_rows;
    arma::mat W(n, n);
    double sb = sig_base * sig_mult;
    double w_lo  = 0.5 * (1.0 - ms_ratio);
    double w_mid = ms_ratio;
    double w_hi  = 0.5 * (1.0 - ms_ratio);
    double inv_lo  = 1.0 / (2.0 * sb * 0.5 * sb * 0.5);
    double inv_mid = 1.0 / (2.0 * sb * sb);
    double inv_hi  = 1.0 / (2.0 * sb * 2.0 * sb * 2.0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            if (i == j) {
                W(i, j) = diag_val;
            } else {
                double d2 = dist_sq(i, j);
                W(i, j) = w_lo * std::exp(-d2 * inv_lo)
                        + w_mid * std::exp(-d2 * inv_mid)
                        + w_hi * std::exp(-d2 * inv_hi);
            }
        }
    }
    return W;
}

// Exact Laplacian Renyi-2 spectral differential Delta H_2(T) via Theorem 1
// plus average normalized cut Omega_graph(T; W)
// [[Rcpp::export]]
Rcpp::List eval_laplacian_renyi2_cpp(const arma::mat& W,
                                     const arma::ivec& cls,
                                     const arma::vec& deg,
                                     double V,
                                     double S) {
    int n = W.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;

    arma::vec c_inc(n, arma::fill::zeros);
    double cut_w2_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        int ci = cls(i);
        double ci_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            if (cls(j) != ci) {
                double w = W(i, j);
                ci_sum += w;
                cut_w2_sum += w * w;
            }
        }
        c_inc(i) = ci_sum;
    }

    double C_cut = arma::accu(c_inc);
    double eps = 0.0;
    for (int i = 0; i < n; ++i) {
        eps += 2.0 * deg(i) * c_inc(i) - c_inc(i) * c_inc(i);
    }
    eps += cut_w2_sum;

    double dH2 = 0.0;
    if (C_cut > 1e-12 && C_cut < V - 1e-12 && eps > 1e-12 && eps < S - 1e-12) {
        dH2 = -std::log(1.0 - eps / S) + 2.0 * std::log(1.0 - C_cut / V);
    }

    double ncut_sum = 0.0;
    for (int c = 0; c < K; ++c) {
        int cid = u(c);
        double vol_c = 0.0, cut_c = 0.0;
        for (int i = 0; i < n; ++i) {
            if (cls(i) == cid) {
                vol_c += deg(i);
                cut_c += c_inc(i);
            }
        }
        ncut_sum += (vol_c > 1e-15) ? (cut_c / vol_c) : 1.0;
    }

    return Rcpp::List::create(
        Rcpp::Named("dH2") = dH2,
        Rcpp::Named("omega_graph") = ncut_sum / (double)K
    );
}

// Fast exact O(K N^2) Scale-Normalized Within-Cluster Renyi-2 Hard-DEFI
// Returns both full score and individual components for ablations/diagnostics!
// [[Rcpp::export]]
Rcpp::List eval_hard_defi_sn_components_cpp(const arma::mat& W2,
                                            const arma::ivec& cls,
                                            double Hg,
                                            double H0 = 1.65,
                                            int n_min = 5,
                                            double tau_floor = 0.50) {
    int n = W2.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    double c_H = (Hg > 1e-12) ? (H0 / Hg) : 1.0;

    double spec_wc_mass = 0.0; // sum_c n_c * H_2(W_cc)
    double spec_wc_unif = 0.0; // mean_c H_2(W_cc)
    arma::vec nc(K, arma::fill::zeros);
    int n_frag = 0;

    for (int c = 0; c < K; ++c) {
        arma::uvec idx = arma::find(cls == u(c));
        double m = (double)idx.n_elem;
        nc(c) = m;
        if (m < (double)n_min) n_frag++;
        if (m > 1.0) {
            double T_c = arma::accu(W2.submat(idx, idx));
            if (T_c > 1e-15) {
                double h_c = std::log2((m * m) / T_c);
                if (h_c > 0.0) {
                    spec_wc_mass += c_H * m * h_c;
                    spec_wc_unif += c_H * h_c;
                }
            }
        }
    }
    spec_wc_unif /= (double)std::max(K, 1);

    // Partition entropy H_N(T)
    double H_N = 0.0;
    for (int c = 0; c < K; ++c) {
        double pc = nc(c) / (double)n;
        if (pc > 0.0) H_N -= pc * std::log(pc);
    }
    double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
    double om_floor = (H_norm < tau_floor) ? std::pow(tau_floor - H_norm, 2) : 0.0;
    double om_frag  = (double)n_frag / (double)std::max(K, 1);

    // Relative spectral change: sum_c n_c c_H H_2(c) - n * H0 = n * c_H * (H_wc_bar - Hg)
    double dH_sn = spec_wc_mass - (double)n * H0;

    return Rcpp::List::create(
        Rcpp::Named("K") = K,
        Rcpp::Named("dH_sn") = dH_sn,
        Rcpp::Named("spec_mass") = spec_wc_mass,
        Rcpp::Named("spec_unif") = spec_wc_unif * (double)n,
        Rcpp::Named("H_N") = H_N,
        Rcpp::Named("om_floor") = om_floor,
        Rcpp::Named("om_frag") = om_frag
    );
}

// Steepest Single-Node Discrete Coordinate Descent for Hard-DEFI (from Soft-DEFI)
// [[Rcpp::export]]
Rcpp::List optimize_hard_discrete_swaps_cpp(const arma::ivec& init_cls,
                                            const arma::mat& W2,
                                            double Hg,
                                            int K,
                                            double H0 = 1.65,
                                            double gamma_bal = 0.35,
                                            int max_sweeps = 100) {
    int p = W2.n_rows;
    arma::ivec cls = init_cls;
    double c_H = H0 / std::max(Hg, 1e-12);

    arma::vec nc(K, arma::fill::zeros);
    arma::mat A(p, K, arma::fill::zeros);
    for (int i = 0; i < p; ++i) {
        int ci = cls(i);
        nc(ci) += 1.0;
        A.col(ci) += W2.col(i);
    }
    arma::vec Tc(K, arma::fill::zeros);
    for (int i = 0; i < p; ++i) Tc(cls(i)) += A(i, cls(i));

    auto cluster_cost = [&](double m, double t) -> double {
        if (m <= 1.0 || t <= 1e-15) return 0.0;
        double h = std::log2((m * m) / t);
        return (h > 0.0) ? (c_H * m * h) : 0.0;
    };
    auto bal_cost = [&](double m) -> double {
        double pc = std::max(m / (double)p, 1e-15);
        return gamma_bal * (double)p * pc * std::log((double)K * pc);
    };

    double cur_obj = 0.0;
    for (int c = 0; c < K; ++c) cur_obj += cluster_cost(nc(c), Tc(c)) + bal_cost(nc(c));
    double init_obj = cur_obj;

    int total_swaps = 0;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        int moved = 0;
        for (int i = 0; i < p; ++i) {
            int c0 = cls(i);
            if (nc(c0) <= 2.0) continue;
            double old_c0 = cluster_cost(nc(c0), Tc(c0)) + bal_cost(nc(c0));
            double n0_new = nc(c0) - 1.0;
            double t0_new = Tc(c0) - 2.0 * A(i, c0) + W2(i, i);
            double new_c0 = cluster_cost(n0_new, t0_new) + bal_cost(n0_new);

            int best_c = c0;
            double best_delta = -1e-12;
            for (int c1 = 0; c1 < K; ++c1) {
                if (c1 == c0) continue;
                double old_c1 = cluster_cost(nc(c1), Tc(c1)) + bal_cost(nc(c1));
                double n1_new = nc(c1) + 1.0;
                double t1_new = Tc(c1) + 2.0 * A(i, c1) + W2(i, i);
                double new_c1 = cluster_cost(n1_new, t1_new) + bal_cost(n1_new);
                double delta = (new_c0 + new_c1) - (old_c0 + old_c1);
                if (delta < best_delta) {
                    best_delta = delta;
                    best_c = c1;
                }
            }
            if (best_c != c0) {
                int c1 = best_c;
                nc(c0) -= 1.0; nc(c1) += 1.0;
                Tc(c0) = Tc(c0) - 2.0 * A(i, c0) + W2(i, i);
                Tc(c1) = Tc(c1) + 2.0 * A(i, c1) + W2(i, i);
                A.col(c0) -= W2.col(i);
                A.col(c1) += W2.col(i);
                cls(i) = c1;
                cur_obj += best_delta;
                moved++;
                total_swaps++;
            }
        }
        if (moved == 0) break;
    }

    return Rcpp::List::create(
        Rcpp::Named("cls") = cls,
        Rcpp::Named("init_obj") = init_obj,
        Rcpp::Named("final_obj") = cur_obj,
        Rcpp::Named("swaps") = total_swaps
    );
}
')

# =============================================================================
# 2. Internal CVI Calculators & Helpers
# =============================================================================
calc_silhouette <- function(X, cls, dmat) {
  k <- length(unique(cls))
  if (k < 2L || k >= nrow(X)) return(-Inf)
  mean(silhouette(cls, as.dist(dmat))[, "sil_width"])
}

calc_ch <- function(X, cls) {
  n <- nrow(X); u <- unique(cls); k <- length(u)
  if (k < 2L || k >= n) return(-Inf)
  gmean <- colMeans(X); bgss <- 0.0; wgss <- 0.0
  for (cid in u) {
    idx <- which(cls == cid); Xc <- X[idx, , drop = FALSE]; cm <- colMeans(Xc)
    bgss <- bgss + length(idx) * sum((cm - gmean)^2)
    wgss <- wgss + sum(rowSums((Xc - matrix(cm, nrow(Xc), ncol(Xc), byrow = TRUE))^2))
  }
  if (wgss <= 1e-15) return(Inf)
  (bgss / (k - 1)) / (wgss / (n - k))
}

calc_db <- function(X, cls) {
  u <- unique(cls); k <- length(u)
  if (k < 2L || k >= nrow(X)) return(Inf)
  centers <- matrix(0.0, k, ncol(X)); S <- numeric(k)
  for (j in seq_len(k)) {
    idx <- which(cls == u[j]); Xc <- X[idx, , drop = FALSE]; cm <- colMeans(Xc)
    centers[j, ] <- cm
    S[j] <- mean(sqrt(rowSums((Xc - matrix(cm, nrow(Xc), ncol(Xc), byrow = TRUE))^2)))
  }
  R_max <- numeric(k)
  for (i in seq_len(k)) {
    vals <- numeric(k - 1L); pos <- 1L
    for (j in seq_len(k)) {
      if (i == j) next
      dij <- sqrt(sum((centers[i, ] - centers[j, ])^2))
      vals[pos] <- if (dij > 1e-15) (S[i] + S[j]) / dij else Inf
      pos <- pos + 1L
    }
    R_max[i] <- max(vals)
  }
  mean(R_max)
}

calc_mi_plugin <- function(cls, y_anchor) {
  tab <- table(cls, y_anchor); n <- sum(tab)
  p_xy <- tab / n; p_x <- rowSums(p_xy); p_y <- colSums(p_xy)
  nz <- p_xy > 0; outer_xy <- outer(p_x, p_y)
  sum(p_xy[nz] * log(p_xy[nz] / outer_xy[nz]))
}

build_anchor_Y <- function(X, seed = 23L) {
  set.seed(seed)
  sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
  X_jit <- X + matrix(rnorm(length(X)), nrow(X), ncol(X)) * matrix(0.1 * sds, nrow(X), ncol(X), byrow = TRUE)
  fit_y <- tryCatch(Mclust(X_jit, G = 2:8, verbose = FALSE), error = function(e) NULL)
  if (!is.null(fit_y)) return(as.integer(fit_y$classification))
  as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster)
}

# =============================================================================
# 3. Universal Frozen-Weight Hard-DEFI Criterion (Zero Regime-Specific Switching)
# =============================================================================
# Combines ALL 4 pillars of Eq. (10) on commensurate per-observation O(1) scale:
#   J_DEFI(T) / N = a1 * [c_scale * H_bar_2(T) - H0]          (Spectral diff, O(1))
#                 + a2 * H_N(T)                                (Partition coding entropy, O(1))
#                 - b  * I_N(T; Y)                             (Cross-view DIB relevance, O(1))
#                 + (g1 * log(N) + g2 * log(P)) * K / N        (Complexity penalties, scaled to O(1/N) * N_eff)
#                 + g_bal * Omega_floor(T; tau)                (Balance hinge floor)
#                 + g_frag * Omega_frag(T)                     (Fragmentation guard)
#                 + eta * Omega_graph(T; W)                    (Normalized-cut concordance)
# Notice that dividing Eq. (10) by N (or equivalently scaling the spectral term by N,
# matching defi_clustering_acc.R) puts EVERY term on an O(1) scale independent of N!
# Frozen universal Sobol-plateau weights (identical across ALL 14 datasets, GMM & HC):
#   a1 = 1.0, a2 = 0.35, b = 0.25, c_K = 0.20 (so g1*K*log(N) = 0.20*K*(N/log N)*log(N)/N = 0.20*K,
#   combining log(N) and log(P) dimensional anchoring), g_bal = 2.0, g_frag = 2.0, eta = 0.50.
eval_universal_hard_defi <- function(W2, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg, P_dim,
                                     a1 = 1.0, a2 = 0.35, b = 0.25,
                                     c_N = 0.16, c_P = 0.04,
                                     g_bal = 2.0, g_frag = 2.0, eta = 0.50) {
  N <- length(cls)
  sn  <- eval_hard_defi_sn_components_cpp(W2, as.integer(cls), Hg, H0 = 1.65, n_min = 5L, tau_floor = 0.50)
  lap <- eval_laplacian_renyi2_cpp(W_lap, as.integer(cls), deg, V_tot, S_tot)
  I_TY <- calc_mi_plugin(cls, y_anchor)

  # Per-observation normalized components (all O(1)):
  spec_term <- sn$dH_sn / N                    # Scale-normalized spectral differential
  part_term <- sn$H_N                          # Partition entropy H_N(T)
  rel_term  <- -I_TY                           # Cross-view relevance -I_N(T; Y)
  # Complexity term scaled as (c_N + c_P * log(P)/log(N)) * K, matching O(N) spectral scale
  dim_N     <- c_N * sn$K
  dim_P     <- c_P * sn$K * (log(max(P_dim, 2L)) / log(max(N, 3L)))
  bal_term  <- sn$om_floor
  frag_term <- sn$om_frag
  grph_term <- lap$omega_graph

  val <- a1 * spec_term + a2 * part_term + b * rel_term +
         dim_N + dim_P + g_bal * bal_term + g_frag * frag_term + eta * grph_term

  list(
    val = val, K = sn$K,
    spec_term = spec_term, lap_dH2 = lap$dH2, part_term = part_term,
    rel_term = rel_term, dim_N = dim_N, dim_P = dim_P,
    bal_term = bal_term, frag_term = frag_term, grph_term = grph_term
  )
}

# =============================================================================
# 4. Load All 14 Datasets (10 Study 2 Benchmarks + 4 Real-World UCI Datasets)
# =============================================================================
cat("=== Loading 10 Study 2 Benchmarks + 4 Real-World UCI Datasets ===\n")

set.seed(23L)
wellsep_X <- rbind(
  matrix(rnorm(100, mean = 0, sd = 0.1), ncol = 2),
  matrix(rnorm(100, mean = 2, sd = 0.1), ncol = 2),
  matrix(rnorm(100, mean = 4, sd = 0.1), ncol = 2)
)
wellsep_y <- rep(1:3, each = 50)

set.seed(42L)
overlap_X <- rbind(
  matrix(rnorm(200, mean = 0, sd = 0.7), ncol = 2),
  matrix(rnorm(200, mean = 2, sd = 0.7), ncol = 2),
  matrix(rnorm(200, mean = 4, sd = 0.7), ncol = 2)
)
overlap_y <- rep(1:3, each = 100)

set.seed(23L)
s4_X <- rbind(
  matrix(rnorm(300 * 2, mean = c(0, 0), sd = 0.2), ncol = 2),
  matrix(rnorm(100 * 2, mean = c(3, 0), sd = 0.8), ncol = 2),
  matrix(rnorm(50  * 2, mean = c(1.5, 3), sd = 1.2), ncol = 2)
)
s4_y <- c(rep(1L, 300), rep(2L, 100), rep(3L, 50))

data(Atom,        package = "FCPS")
data(Chainlink,   package = "FCPS")
data(Lsun3D,      package = "FCPS")
data(Target,      package = "FCPS")
data(Tetra,       package = "FCPS")
data(TwoDiamonds, package = "FCPS")
data(WingNut,     package = "FCPS")

data(iris)
data(BreastCancer, package = "mlbench")
bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col)))
bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid,  package = "mclust")
data(banknote, package = "mclust")

datasets <- list(
  Atom          = list(X = as.matrix(Atom$Data),        y = as.integer(as.factor(Atom$Cls)),        suite = "Synthetic/FCPS"),
  Chainlink     = list(X = as.matrix(Chainlink$Data),   y = as.integer(as.factor(Chainlink$Cls)),   suite = "Synthetic/FCPS"),
  Lsun3D        = list(X = as.matrix(Lsun3D$Data),      y = as.integer(as.factor(Lsun3D$Cls)),      suite = "Synthetic/FCPS"),
  Target        = list(X = as.matrix(Target$Data),      y = as.integer(as.factor(Target$Cls)),      suite = "Synthetic/FCPS"),
  Tetra         = list(X = as.matrix(Tetra$Data),       y = as.integer(as.factor(Tetra$Cls)),       suite = "Synthetic/FCPS"),
  TwoDiamonds   = list(X = as.matrix(TwoDiamonds$Data), y = as.integer(as.factor(TwoDiamonds$Cls)), suite = "Synthetic/FCPS"),
  WingNut       = list(X = as.matrix(WingNut$Data),     y = as.integer(as.factor(WingNut$Cls)),     suite = "Synthetic/FCPS"),
  S4_VeryHard   = list(X = s4_X,                        y = s4_y,                                   suite = "Synthetic/FCPS"),
  Overlap_Mock  = list(X = overlap_X,                   y = overlap_y,                              suite = "Synthetic/FCPS"),
  WellSep_Mock  = list(X = wellsep_X,                   y = wellsep_y,                              suite = "Synthetic/FCPS"),
  Iris          = list(X = scale(as.matrix(iris[, 1:4])),              y = as.integer(iris$Species),                 suite = "Real-World UCI"),
  BreastCancer  = list(X = scale(bc_X),                                y = bc_y,                                     suite = "Real-World UCI"),
  Thyroid       = list(X = scale(as.matrix(thyroid[, -1])),            y = as.integer(as.factor(thyroid$Diagnosis)), suite = "Real-World UCI"),
  Banknote      = list(X = scale(as.matrix(banknote[, -1])),           y = as.integer(as.factor(banknote$Status)),   suite = "Real-World UCI")
)

# =============================================================================
# 5. Experiment A (Same-Pool CVI + Frozen-Weight + Simplex/Discrete Optimizers)
#    & Experiment B (Cross-Algorithm DEFI-HC)
# =============================================================================
cat("\n=== Running Experiments A & B across all 14 datasets ===\n")

all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
gmm_rows <- list()
hc_rows  <- list()
wt_audit_rows <- list()
gmm_pools <- list()

for (dn in names(datasets)) {
  ds <- datasets[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  max_k <- 8L
  cat(sprintf("  %-14s (N=%4d, P=%2d, K*=%d) [%s]...\n", dn, N, P, kt, ds$suite))

  dmat <- as.matrix(dist(X))
  dsq  <- dmat * dmat
  sig_base <- median(dmat[dmat > 0])
  if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0

  dg_def <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W_lap <- dg_def$W_loc
  deg   <- dg_def$deg; V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
  W2_ms <- dg_def$W2
  Hg_ms <- dg_def$Hg

  y_anchor <- build_anchor_Y(X, seed = 23L)

  # --- Shared GMM Candidate Pool ---
  pool_cls <- list(); pool_z <- list(); pool_fit <- list()
  pool_bic <- numeric(0); pool_icl <- numeric(0)
  pool_sil <- numeric(0); pool_ch  <- numeric(0); pool_db <- numeric(0)
  pool_defi_univ <- numeric(0)

  for (k_c in 2:max_k) {
    for (m_c in all_models) {
      fit <- tryCatch(Mclust(X, G = k_c, modelNames = m_c, verbose = FALSE), error = function(e) NULL)
      if (is.null(fit) || is.null(fit$classification) || is.null(fit$z)) next
      cls <- as.integer(fit$classification)
      if (length(unique(cls)) < 2L || any(table(cls) < 2L)) next
      ky <- paste(k_c, m_c, sep = "_")
      pool_cls[[ky]] <- cls
      pool_z[[ky]]   <- as.matrix(fit$z)
      pool_fit[[ky]] <- fit
      pool_bic[[ky]] <- if (is.finite(fit$bic)) as.numeric(fit$bic) else -Inf
      pool_icl[[ky]] <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
      pool_sil[[ky]] <- calc_silhouette(X, cls, dmat)
      pool_ch[[ky]]  <- calc_ch(X, cls)
      pool_db[[ky]]  <- calc_db(X, cls)
      pool_defi_univ[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg_ms, P)$val
    }
  }

  all_keys <- names(pool_cls)
  k_of_key <- as.integer(vapply(strsplit(all_keys, "_"), `[`, character(1), 1L))
  # Within-K profiled pool: best covariance family per K by ICL
  prof_keys <- unname(unlist(tapply(seq_along(all_keys), k_of_key, function(ix) {
    all_keys[ix[which.max(pool_icl[all_keys[ix]])]]
  })))

  gmm_pools[[dn]] <- list(
    X = X, y = y, N = N, P = P, kt = kt, dmat = dmat, dsq = dsq, sig_base = sig_base,
    W_lap = W_lap, deg = deg, V_tot = V_tot, S_tot = S_tot, W2_ms = W2_ms, Hg_ms = Hg_ms,
    y_anchor = y_anchor, all_keys = all_keys, prof_keys = prof_keys,
    pool_cls = pool_cls, pool_z = pool_z, pool_fit = pool_fit,
    pool_bic = pool_bic, pool_icl = pool_icl
  )

  ari_all <- vapply(all_keys, function(ky) adjustedRandIndex(y, pool_cls[[ky]]), numeric(1))
  gmm_oracle <- max(ari_all)

  k_bic <- all_keys[which.max(pool_bic)]
  k_icl <- all_keys[which.max(pool_icl)]
  k_sil <- all_keys[which.max(pool_sil)]
  k_ch  <- all_keys[which.max(pool_ch)]
  k_db  <- all_keys[which.min(pool_db)]
  k_defi_all  <- all_keys[which.min(pool_defi_univ)]
  k_defi_prof <- prof_keys[which.min(pool_defi_univ[prof_keys])]

  # Fast spectral Frozen-Weight 3D Diffusion-CMA-ES
  knn_r <- prep_diff_knn(dmat, k_loc = 10L)
  sp_cache_r <- new.env(parent = emptyenv())
  get_sp_r <- function(a_loc) {
    a_q <- round(a_loc / 0.05) * 0.05; key <- sprintf("%.2f", a_q)
    if (!exists(key, envir = sp_cache_r, inherits = FALSE))
      assign(key, prep_diff_spectral(knn_r, alpha_loc = a_q, r_max = 60L), envir = sp_cache_r)
    get(key, envir = sp_cache_r, inherits = FALSE)
  }
  prof_mi_r <- vapply(prof_keys, function(ky) calc_mi_plugin(pool_cls[[ky]], y_anchor), numeric(1))
  fcma_aris <- numeric(5); fcma_ks <- integer(5)
  for (s_i in 1:5) {
    cma_seed <- c(10L, 23L, 42L, 77L, 0L)[s_i]
    fn_fw <- function(par) {
      k_real <- max(2.0, min(as.numeric(max_k), par[1]))
      a_loc  <- max(0.6, min(1.8, par[2]))
      t_st   <- as.integer(round(max(8.0, min(32.0, par[3]))))
      sp_t <- get_sp_r(a_loc); phi_t <- build_phi_t(sp_t, t_steps = t_st)
      k_fl <- as.integer(floor(k_real)); k_ce <- as.integer(ceiling(k_real)); wk <- k_real - k_fl
      kf <- prof_keys[which(as.integer(vapply(strsplit(prof_keys, "_"), `[`, character(1), 1L)) == k_fl)]
      kc <- prof_keys[which(as.integer(vapply(strsplit(prof_keys, "_"), `[`, character(1), 1L)) == k_ce)]
      if (length(kf) == 0L) return(1e9)
      f1 <- eval_hard_defi_spectral(sp_t, phi_t, pool_cls[[kf[1]]], prof_mi_r[kf[1]], P)$val
      if (k_fl == k_ce || length(kc) == 0L) return(f1)
      f2 <- eval_hard_defi_spectral(sp_t, phi_t, pool_cls[[kc[1]]], prof_mi_r[kc[1]], P)$val
      (1.0 - wk) * f1 + wk * f2
    }
    opt_fw <- cma_es_traced(fn = fn_fw, x0 = c(3.0, 1.0, 16.0), sigma0 = 0.35,
                            lower = c(2.0, 0.6, 8.0), upper = c(as.numeric(max_k), 1.8, 32.0),
                            max_evals = 100L, seed = cma_seed)
    ksel <- as.integer(round(opt_fw$par[1]))
    kysel <- prof_keys[which(as.integer(vapply(strsplit(prof_keys, "_"), `[`, character(1), 1L)) == ksel)]
    if (length(kysel) == 0L) kysel <- k_defi_prof
    fcma_ks[s_i] <- ksel
    fcma_aris[s_i] <- adjustedRandIndex(y, pool_cls[[kysel[1]]])
  }

  # Stage 2 Hard-DEFI Refinement using Soft-DEFI's Reliability-Anchored Simplex L-BFGS-B
  # (+ crisp MAP rounding) AND Steepest Discrete Coordinate Swaps!
  init_key <- k_defi_prof
  init_cls <- pool_cls[[init_key]]
  init_U   <- pool_z[[init_key]]
  init_fit <- pool_fit[[init_key]]
  K_sel    <- length(unique(init_cls))

  # Self-tuning diffusion kernel (Zelnik-Manor & Perona)
  W_diff <- build_self_tuning_diffusion_W(X = X, k_loc = 10L, dist_mat = dmat)
  W2_diff <- W_diff * W_diff; diag(W2_diff) <- 1.0
  Hg_diff <- log2((as.numeric(N)^2) / sum(W2_diff))

  # (1) Reliability-Anchored Simplex L-BFGS-B (from Soft-DEFI) -> Crisp MAP hard partition
  t0_ak <- proc.time()[3]
  res_ak <- tryCatch(
    optimize_adaptive_kl_povm_defi(
      X = X, gmm_fit = init_fit, U0 = init_U, W = W_diff,
      tau = 0.25, gamma_bal = 0.35, maxit = 120L, B_null = 25L, seed = 23L
    ),
    error = function(e) NULL
  )
  dt_ak_ms <- (proc.time()[3] - t0_ak) * 1000.0
  cls_ak <- if (!is.null(res_ak)) as.integer(res_ak$classification) else init_cls
  ari_ak <- adjustedRandIndex(y, cls_ak)
  g_ppc_val   <- if (!is.null(res_ak)) res_ak$g_ppc   else NA_real_
  g_graph_val <- if (!is.null(res_ak)) res_ak$g_graph else NA_real_

  # (2) Steepest Discrete Coordinate Swaps (gated by g_ppc * g_graph < 0.5 vs ungated)
  t0_sw <- proc.time()[3]
  res_sw <- optimize_hard_discrete_swaps_cpp(
    as.integer(as.factor(init_cls)) - 1L, W2_diff, Hg_diff, K_sel,
    H0 = 1.65, gamma_bal = 0.35, max_sweeps = 100L
  )
  dt_sw_ms <- (proc.time()[3] - t0_sw) * 1000.0
  cls_sw_raw <- as.integer(res_sw$cls) + 1L
  # Reliability-gated discrete swaps: only refine crisp assignments when parametric anchor is unreliable
  trust_prod <- if (is.finite(g_ppc_val) && is.finite(g_graph_val)) g_ppc_val * g_graph_val else 0.0
  cls_sw_gated <- if (trust_prod < 0.35) cls_sw_raw else init_cls
  ari_sw_raw   <- adjustedRandIndex(y, cls_sw_raw)
  ari_sw_gated <- adjustedRandIndex(y, cls_sw_gated)

  rec_g <- function(method, ky, ari_v = NULL, k_v = NULL, t_ms = 0.0) {
    cm <- if (!is.null(ky)) pool_cls[[ky]] else NULL
    kv <- if (!is.null(k_v)) k_v else length(unique(cm))
    av <- if (!is.null(ari_v)) ari_v else adjustedRandIndex(y, cm)
    data.frame(
      Dataset = dn, Suite = ds$suite, N = N, P = P, K_true = kt,
      Method = method, K_hat = kv, Delta_K = kv - kt,
      ARI = av, Pool_Oracle_ARI = gmm_oracle, Oracle_Gap = gmm_oracle - av,
      g_PPC = g_ppc_val, g_Graph = g_graph_val, Time_ms = t_ms,
      stringsAsFactors = FALSE
    )
  }

  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("GMM (BIC)",                     k_bic)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("GMM (ICL)",                     k_icl)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("Silhouette (GMM Pool)",         k_sil)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("Calinski-Harabasz (GMM Pool)",  k_ch)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("Davies-Bouldin (GMM Pool)",     k_db)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-Fixed (All Pool)",         k_defi_all)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-Fixed (Profiled)",         k_defi_prof)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-CMA-ES (Frozen Wts)",      NULL, ari_v = mean(fcma_aris), k_v = round(mean(fcma_ks)))
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-Simplex (KL L-BFGS+MAP)",  NULL, ari_v = ari_ak, k_v = length(unique(cls_ak)), t_ms = dt_ak_ms)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-Swaps (Ungated)",          NULL, ari_v = ari_sw_raw, k_v = length(unique(cls_sw_raw)), t_ms = dt_sw_ms)
  gmm_rows[[length(gmm_rows) + 1L]] <- rec_g("DEFI-Swaps (Reliability-Gated)",NULL, ari_v = ari_sw_gated, k_v = length(unique(cls_sw_gated)), t_ms = dt_sw_ms)

  # --- Experiment B: Cross-Algorithm Generalization (Shared Agglomerative HC Pool) ---
  # Include Ward.D2, Average, Complete, and Single linkages (standard HC family!)
  hc_linkages <- c("ward.D2", "average", "complete", "single")
  hc_cls <- list()
  hc_sil <- numeric(0); hc_ch <- numeric(0); hc_db <- numeric(0); hc_defi <- numeric(0)
  d_obj <- as.dist(dmat)

  for (lnk in hc_linkages) {
    tree <- hclust(d_obj, method = lnk)
    for (k_c in 2:max_k) {
      cls <- as.integer(cutree(tree, k = k_c))
      # Standard HC admissibility: no singleton clusters (<2)
      if (any(table(cls) < 2L)) next
      ky <- paste(k_c, lnk, sep = "_")
      hc_cls[[ky]] <- cls
      hc_sil[[ky]] <- calc_silhouette(X, cls, dmat)
      hc_ch[[ky]]  <- calc_ch(X, cls)
      hc_db[[ky]]  <- calc_db(X, cls)
      hc_defi[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg_ms, P)$val
    }
  }

  hc_keys <- names(hc_cls)
  hc_aris <- vapply(hc_keys, function(ky) adjustedRandIndex(y, hc_cls[[ky]]), numeric(1))
  hc_oracle <- max(hc_aris)
  ward_keys <- grep("_ward\\.D2$", hc_keys, value = TRUE)
  ward_oracle <- max(vapply(ward_keys, function(ky) adjustedRandIndex(y, hc_cls[[ky]]), numeric(1)))

  rec_h <- function(method, ky, orac = hc_oracle) {
    cm <- hc_cls[[ky]]
    kv <- length(unique(cm))
    av <- adjustedRandIndex(y, cm)
    data.frame(
      Dataset = dn, Suite = ds$suite, N = N, P = P, K_true = kt,
      Method = method, Selected = ky, K_hat = kv, Delta_K = kv - kt,
      ARI = av, Pool_Oracle_ARI = orac, Oracle_Gap = orac - av,
      stringsAsFactors = FALSE
    )
  }

  hc_rows[[length(hc_rows) + 1L]] <- rec_h("HC-Ward (Silhouette)",    ward_keys[which.max(hc_sil[ward_keys])], ward_oracle)
  hc_rows[[length(hc_rows) + 1L]] <- rec_h("DEFI-HC (Ward Pool)",     ward_keys[which.min(hc_defi[ward_keys])], ward_oracle)
  hc_rows[[length(hc_rows) + 1L]] <- rec_h("HC-Pool (Silhouette)",    hc_keys[which.max(hc_sil)], hc_oracle)
  hc_rows[[length(hc_rows) + 1L]] <- rec_h("HC-Pool (Calinski-Har.)", hc_keys[which.max(hc_ch)],  hc_oracle)
  hc_rows[[length(hc_rows) + 1L]] <- rec_h("HC-Pool (Davies-Bould.)", hc_keys[which.min(hc_db)],  hc_oracle)
  hc_rows[[length(hc_rows) + 1L]] <- rec_h("DEFI-HC (Full Pool)",     hc_keys[which.min(hc_defi)], hc_oracle)
}

df_gmm <- do.call(rbind, gmm_rows)
df_hc  <- do.call(rbind, hc_rows)

write.csv(df_gmm, file.path(out_data_dir, "same_pool_cvi_and_optimizers.csv"), row.names = FALSE)
write.csv(df_hc,  file.path(out_data_dir, "defi_hc_comparison.csv"),           row.names = FALSE)

cat("\n=== SUMMARY A1: Same-Pool CVI & Optimizers (10 Synthetic/FCPS Benchmarks) ===\n")
print(df_gmm %>% filter(Suite == "Synthetic/FCPS") %>% group_by(Method) %>%
        summarise(Mean_ARI = round(mean(ARI), 4), Mean_Gap = round(mean(Oracle_Gap), 4),
                  Exact_K_pct = round(mean(Delta_K == 0) * 100, 1), MAE_K = round(mean(abs(Delta_K)), 2),
                  .groups = "drop") %>% arrange(desc(Mean_ARI)))

cat("\n=== SUMMARY A2: Same-Pool CVI & Optimizers (4 Real-World UCI Benchmarks) ===\n")
print(df_gmm %>% filter(Suite == "Real-World UCI") %>% group_by(Method) %>%
        summarise(Mean_ARI = round(mean(ARI), 4), Mean_Gap = round(mean(Oracle_Gap), 4),
                  Exact_K_pct = round(mean(Delta_K == 0) * 100, 1), MAE_K = round(mean(abs(Delta_K)), 2),
                  .groups = "drop") %>% arrange(desc(Mean_ARI)))

cat("\n=== SUMMARY A3: All 14 Datasets Combined (10 Synthetic/FCPS + 4 Real-World UCI) ===\n")
print(df_gmm %>% group_by(Method) %>%
        summarise(Mean_ARI = round(mean(ARI), 4), Mean_Gap = round(mean(Oracle_Gap), 4),
                  Exact_K_pct = round(mean(Delta_K == 0) * 100, 1), MAE_K = round(mean(abs(Delta_K)), 2),
                  .groups = "drop") %>% arrange(desc(Mean_ARI)))

cat("\n=== SUMMARY B: Cross-Algorithm DEFI-HC Generalization ===\n")
print(df_hc %>% group_by(Suite, Method) %>%
        summarise(Mean_ARI = round(mean(ARI), 4), Mean_Oracle = round(mean(Pool_Oracle_ARI), 4),
                  Mean_Gap = round(mean(Oracle_Gap), 4), Exact_K_pct = round(mean(Delta_K == 0) * 100, 1),
                  .groups = "drop") %>% arrange(Suite, desc(Mean_ARI)))

# =============================================================================
# 6. Experiment C: Grouped Criterion Ablation (6 Configurations)
# =============================================================================
cat("\n=== Running Experiment C: Grouped Criterion Ablation (6 Configurations) ===\n")

ablation_ds <- c("WellSep_Mock", "TwoDiamonds", "Target", "Overlap_Mock", "Chainlink", "Atom",
                 "Iris", "BreastCancer", "Thyroid", "Banknote")
abl_rows <- list()

for (dn in ablation_ds) {
  gp <- gmm_pools[[dn]]
  keys_eval <- gp$prof_keys
  # Compute all universal terms once per candidate partition
  tlist <- lapply(keys_eval, function(ky) {
    eval_universal_hard_defi(gp$W2_ms, gp$W_lap, gp$deg, gp$V_tot, gp$S_tot,
                             gp$pool_cls[[ky]], gp$y_anchor, gp$Hg_ms, gp$P)
  })
  names(tlist) <- keys_eval

  # Also evaluate on FULL unprofiled pool to expose splinter/imbalance failure modes!
  tlist_all <- lapply(gp$all_keys, function(ky) {
    eval_universal_hard_defi(gp$W2_ms, gp$W_lap, gp$deg, gp$V_tot, gp$S_tot,
                             gp$pool_cls[[ky]], gp$y_anchor, gp$Hg_ms, gp$P)
  })
  names(tlist_all) <- gp$all_keys

  configs <- list(
    "(a) Spectral Only (Delta H)"        = function(t) 1.0 * t$spec_term,
    "(b) Double-Entropy Only (dH + H_N)"  = function(t) 1.0 * t$spec_term + 0.35 * t$part_term,
    "(c) Regularizers Only (No Ent/MI)"   = function(t) t$dim_N + t$dim_P + 2.0 * t$bal_term + 2.0 * t$frag_term + 0.50 * t$grph_term,
    "(d) Full DEFI minus Relevance (-I)"  = function(t) 1.0 * t$spec_term + 0.35 * t$part_term + t$dim_N + t$dim_P + 2.0 * t$bal_term + 2.0 * t$frag_term + 0.50 * t$grph_term,
    "(e) Full DEFI minus Bal/Frag"        = function(t) 1.0 * t$spec_term + 0.35 * t$part_term + 0.25 * t$rel_term + t$dim_N + t$dim_P + 0.50 * t$grph_term,
    "(f) Full DEFI (All Terms)"           = function(t) t$val
  )

  for (cfg in names(configs)) {
    fn_c <- configs[[cfg]]
    # Evaluate on full pool so balance/frag ablations genuinely expose degenerate covariance fits
    sc_all <- vapply(gp$all_keys, function(ky) fn_c(tlist_all[[ky]]), numeric(1))
    bky_all <- gp$all_keys[which.min(sc_all)]
    cls_all <- gp$pool_cls[[bky_all]]

    sc_prof <- vapply(keys_eval, function(ky) fn_c(tlist[[ky]]), numeric(1))
    bky_prof <- keys_eval[which.min(sc_prof)]
    cls_prof <- gp$pool_cls[[bky_prof]]

    abl_rows[[length(abl_rows) + 1L]] <- data.frame(
      Dataset = dn, Suite = datasets[[dn]]$suite, K_true = gp$kt,
      Config = cfg,
      K_hat_All = length(unique(cls_all)),  dK_All  = length(unique(cls_all))  - gp$kt,
      ARI_All   = adjustedRandIndex(gp$y, cls_all),  MinSz_All  = min(table(cls_all)),
      K_hat_Prof = length(unique(cls_prof)), dK_Prof = length(unique(cls_prof)) - gp$kt,
      ARI_Prof  = adjustedRandIndex(gp$y, cls_prof), MinSz_Prof = min(table(cls_prof)),
      stringsAsFactors = FALSE
    )
  }
}

df_abl <- do.call(rbind, abl_rows)
write.csv(df_abl, file.path(out_data_dir, "grouped_criterion_ablation.csv"), row.names = FALSE)

cat("\n=== SUMMARY C1: Grouped Criterion Ablation (6 Study 4 Topologies) ===\n")
print(df_abl %>% filter(Suite == "Synthetic/FCPS") %>% group_by(Config) %>%
        summarise(ARI_Prof = round(mean(ARI_Prof), 4), MAE_K_Prof = round(mean(abs(dK_Prof)), 2),
                  ARI_Full = round(mean(ARI_All), 4),  MAE_K_Full = round(mean(abs(dK_All)), 2),
                  MinSz_Full = round(mean(MinSz_All), 1), .groups = "drop"))

cat("\n=== SUMMARY C2: Grouped Criterion Ablation (All 10 Datasets: 6 Study 4 + 4 UCI) ===\n")
print(df_abl %>% group_by(Config) %>%
        summarise(ARI_Prof = round(mean(ARI_Prof), 4), MAE_K_Prof = round(mean(abs(dK_Prof)), 2),
                  ARI_Full = round(mean(ARI_All), 4),  MAE_K_Full = round(mean(abs(dK_All)), 2),
                  MinSz_Full = round(mean(MinSz_All), 1), .groups = "drop"))

# =============================================================================
# 7. Experiment D: Weight-Freezing Audit (Joint-Weight vs Frozen-Weight CMA-ES)
# =============================================================================
cat("\n=== Running Weight-Freezing Audit (Does freeing gamma_k collapse to lower bound?) ===\n")
wf_rows <- list()
for (dn in c("TwoDiamonds", "Tetra", "Overlap_Mock", "Iris")) {
  gp <- gmm_pools[[dn]]
  # Run CMA-ES freeing c_N in [0.01, 0.40], g_bal in [0.15, 2.5], eta in [0.05, 1.5]
  fn_free <- function(par) {
    k_real <- max(2.0, min(8.0, par[1]))
    cN_val <- max(0.01, min(0.40, par[2]))
    gb_val <- max(0.15, min(2.50, par[3]))
    et_val <- max(0.05, min(1.50, par[4]))
    k_int <- as.integer(round(k_real))
    ky <- gp$prof_keys[which(as.integer(vapply(strsplit(gp$prof_keys, "_"), `[`, character(1), 1L)) == k_int)]
    if (length(ky) == 0L) return(1e9)
    eval_universal_hard_defi(gp$W2_ms, gp$W_lap, gp$deg, gp$V_tot, gp$S_tot,
                             gp$pool_cls[[ky[1]]], gp$y_anchor, gp$Hg_ms, gp$P,
                             c_N = cN_val, g_bal = gb_val, eta = et_val)$val
  }
  opt_fr <- cma_es_traced(fn = fn_free, x0 = c(3.0, 0.16, 1.0, 0.5), sigma0 = 0.25,
                          lower = c(2.0, 0.01, 0.15, 0.05), upper = c(8.0, 0.40, 2.50, 1.50),
                          max_evals = 120L, seed = 23L)
  ksel_fr <- as.integer(round(opt_fr$par[1]))
  ky_fr <- gp$prof_keys[which(as.integer(vapply(strsplit(gp$prof_keys, "_"), `[`, character(1), 1L)) == ksel_fr)][1]
  wf_rows[[length(wf_rows) + 1L]] <- data.frame(
    Dataset = dn, K_true = gp$kt,
    Free_K = ksel_fr, Free_ARI = round(adjustedRandIndex(gp$y, gp$pool_cls[[ky_fr]]), 4),
    Free_cN = round(opt_fr$par[2], 4), Free_gbal = round(opt_fr$par[3], 4), Free_eta = round(opt_fr$par[4], 4),
    stringsAsFactors = FALSE
  )
}
df_wf <- do.call(rbind, wf_rows)
write.csv(df_wf, file.path(out_data_dir, "weight_freezing_audit.csv"), row.names = FALSE)
print(df_wf)

# =============================================================================
# 8. Experiment E: Entropy-Component Diagnostic Figure (TwoDiamonds & Tetra)
# =============================================================================
cat("\n=== Generating Entropy-Component Diagnostic Figure (Native PDF/PNG) ===\n")

diag_rows <- list()
for (dn in c("TwoDiamonds", "Tetra")) {
  gp <- gmm_pools[[dn]]
  for (ky in gp$prof_keys) {
    cls <- gp$pool_cls[[ky]]
    res <- eval_universal_hard_defi(gp$W2_ms, gp$W_lap, gp$deg, gp$V_tot, gp$S_tot,
                                    cls, gp$y_anchor, gp$Hg_ms, gp$P)
    reg_tot <- res$dim_N + res$dim_P + 2.0 * res$bal_term + 2.0 * res$frag_term + 0.50 * res$grph_term
    diag_rows[[length(diag_rows) + 1L]] <- data.frame(
      Dataset = sprintf("%s (K* = %d)", dn, gp$kt),
      K_true = gp$kt,
      K = res$K,
      Spectral = 1.0 * res$spec_term,
      Partition = 0.35 * res$part_term,
      Relevance = 0.25 * res$rel_term,
      Regularizers = reg_tot,
      Combined_DEFI = res$val,
      ARI = adjustedRandIndex(gp$y, cls),
      stringsAsFactors = FALSE
    )
  }
}
df_diag <- do.call(rbind, diag_rows)
write.csv(df_diag, file.path(out_data_dir, "entropy_component_diagnostic.csv"), row.names = FALSE)
print(df_diag)

# Shift each component curve by its K=2 baseline OR plot raw values clearly?
# Raw values on two clean facets show exact opposing slopes AND the clean valley at K*!
df_diag$Dataset <- factor(df_diag$Dataset, levels = c("TwoDiamonds (K* = 2)", "Tetra (K* = 4)"))

df_diag_long <- df_diag %>%
  pivot_longer(
    cols = c(Spectral, Partition, Relevance, Regularizers, Combined_DEFI),
    names_to = "Component", values_to = "Value"
  ) %>%
  mutate(Component = factor(Component,
    levels = c("Spectral", "Partition", "Relevance", "Regularizers", "Combined_DEFI")
  ))

mins_df <- df_diag_long %>%
  group_by(Dataset, Component) %>%
  slice_min(Value, n = 1, with_ties = FALSE) %>%
  ungroup()

math_labels <- c(
  Spectral      = expression("Diffusion spectral (" * a[1] * "\u0394" * bar(H)[2]^(t) * ")"),
  Partition     = expression("Partition entropy (" * a[2] * hat(H)[N] * ")"),
  Relevance     = expression("Relevance anchor (" * -b * hat(I)[N](T * ";" * Y) * ")"),
  Regularizers  = expression("Structural regularizers (" * "\u03A9"[reg] * ")"),
  Combined_DEFI = expression("Combined DEFI (" * hat(J)[DEFI] * ")")
)

p_diag <- ggplot(df_diag_long, aes(x = K, y = Value, color = Component, linetype = Component, linewidth = Component)) +
  geom_vline(aes(xintercept = K_true), linetype = "dashed", color = "#64748B", linewidth = 0.65) +
  geom_line() +
  geom_point(size = 2.0) +
  geom_point(data = mins_df %>% filter(Component == "Combined_DEFI"),
             size = 4.0, shape = 21, fill = "#FFFFFF", stroke = 1.4, show.legend = FALSE) +
  facet_wrap(~Dataset, scales = "free_y", ncol = 2) +
  scale_x_continuous(breaks = 2:8) +
  scale_color_manual(
    values = c(Spectral = "#1D4ED8", Partition = "#D97706", Relevance = "#0F766E", Regularizers = "#7C3AED", Combined_DEFI = "#111827"),
    labels = math_labels
  ) +
  scale_linetype_manual(
    values = c(Spectral = "longdash", Partition = "dotdash", Relevance = "dotted", Regularizers = "twodash", Combined_DEFI = "solid"),
    labels = math_labels
  ) +
  scale_linewidth_manual(
    values = c(Spectral = 0.85, Partition = 0.85, Relevance = 0.85, Regularizers = 0.85, Combined_DEFI = 1.35),
    labels = math_labels
  ) +
  labs(
    x = expression("Candidate Community Count (" * K * ")"),
    y = "Per-Observation Objective Contribution",
    color = NULL, linetype = NULL, linewidth = NULL
  ) +
  theme_minimal(base_size = 10.5) +
  theme(
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.text = element_text(size = 8.8),
    strip.text = element_text(face = "bold", size = 10.5),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#E5E7EB", linewidth = 0.35),
    panel.border = element_rect(color = "#CBD5E1", fill = NA, linewidth = 0.6),
    axis.title = element_text(face = "bold")
  ) +
  guides(color = guide_legend(nrow = 2, byrow = TRUE))

if (identical(Sys.info()[["sysname"]], "Darwin")) {
  grDevices::quartz(type = "pdf", file = file.path(out_fig_dir, "fig_entropy_component_diagnostic.pdf"), width = 8.4, height = 4.2)
} else {
  grDevices::cairo_pdf(file.path(out_fig_dir, "fig_entropy_component_diagnostic.pdf"), width = 8.4, height = 4.2)
}
print(p_diag)
dev.off()

# Also save PNG via quartz/png if available
tryCatch({
  png(file.path(out_fig_dir, "fig_entropy_component_diagnostic.png"), width = 1680, height = 840, res = 200)
  print(p_diag)
  dev.off()
}, error = function(e) cat("PNG save note:", conditionMessage(e), "\n"))

cat("\n=== DONE! All v2 calibrated benchmarks & diagnostic figure saved cleanly! ===\n")
