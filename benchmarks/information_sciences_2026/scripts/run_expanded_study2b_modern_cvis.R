#!/usr/bin/env Rscript
# =============================================================================
# Expanded Study 2a: 25-Dataset Matched-Pool & Unprofiled CVI Benchmark
# (Diffusion-Gram Hard-DEFI Primary + Legacy Multiscale W_ms Diagnostic)
# =============================================================================
# Evaluates 13 Synthetic/Nonlinear-Manifold benchmarks + 12 Recoverable Real-World
# UCI/standard datasets (25 datasets total, all clearing Oracle_All >= 0.55)
# on the exact same GMM pool (K = 2..8 x 13 mclust families):
#   - Classical CVIs (Matched Profiled & Complete Pool): BIC, ICL, Silhouette, CH, DB
#   - Modern CVIs (Matched Profiled): DBCV, CVNN (k=10), 2D Structural Entropy H^(2)
#   - Frozen-Weight Diffusion-Gram Hard-DEFI (k = 10, t = 16, strictly PSD):
#       * DEFI-Unprof  (Complete unprofiled GMM pool, 100% likelihood-free)
#       * DEFI-Fixed   (Matched ICL-profiled pool)
#       * DEFI-CMA-ES  (Matched ICL-profiled pool, 20-seed 3D (K, alpha_loc, t) search)
#   - Legacy Global Multiscale Gaussian Affinity Diagnostic (W_ms):
#       * DEFI-Wms-Unprof (Complete unprofiled pool)
#       * DEFI-Wms-Fixed  (Matched ICL-profiled pool)
#   - Cross-paradigm density baselines:
#       * HDBSCAN (minPts = 10, NN-Assigned)
#       * HDBSCAN (DBCV-tuned over minPts in {5, 10, 15, 20, 25, 30})
# Outputs:
#   - data/expanded_25_same_pool_cvis.csv
#   - data/same_profiled_pool_cvis.csv
#   - data/hdbscan_dbcv_tuned.csv
#   - data/diffusion_kt_sensitivity.csv
#   - data/expanded_25_paired_bootstrap.csv (with Holm & Westfall-Young maxT p-values)
# =============================================================================

if (file.exists("helpers/Makevars")) {
  Sys.setenv(R_MAKEVARS_USER = normalizePath("helpers/Makevars"))
} else if (file.exists("../../cmaes_soft_vs_hard/Makevars")) {
  Sys.setenv(R_MAKEVARS_USER = normalizePath("../../cmaes_soft_vs_hard/Makevars"))
}

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mclust)
  library(cluster)
  library(dbscan)
  library(FCPS)
  library(mlbench)
  library(doBy)
  library(MASS)
})

source(if (file.exists("scripts/diffusion_gram_helper.R")) "scripts/diffusion_gram_helper.R" else "helpers/diffusion_gram_helper.R")

# =============================================================================
# 1. Compiled C++ Kernels (Diffusion-Gram, Hard-DEFI, 2D SE, CVNN, Legacy W_ms)
# =============================================================================
Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
#include <vector>

// Strictly PSD t-step self-tuning Diffusion Gram Kernel K^(t) + 1-step W_loc
// [[Rcpp::export]]
Rcpp::List build_diffusion_gram_cpp(const arma::mat& dmat,
                                    int k_loc = 10,
                                    int t_steps = 16,
                                    double alpha_loc = 1.0) {
    int n = dmat.n_rows;
    int k_use = std::max(1, std::min(k_loc, n - 1));
    int t_use = std::max(1, t_steps);
    double a_sq = std::pow(std::max(alpha_loc, 1e-6), 2);

    // Compute local k-th nearest-neighbor scale with duplicate-point guard
    arma::vec sig_i(n);
    arma::umat mask(n, n, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        arma::vec col_i = dmat.col(i);
        arma::uvec ord = arma::sort_index(col_i);
        int nb_end = std::min(k_use + 1, n);
        for (int r = 0; r < nb_end; ++r) {
            int j = ord(r);
            mask(i, j) = 1;
            mask(j, i) = 1;
        }
        double v = col_i(ord(std::min(k_use, n - 1)));
        if (!std::isfinite(v) || v <= 1e-8) {
            double fallback = 1.0;
            int cnt = 0;
            for (int r = 0; r < n; ++r) {
                double dv = col_i(ord(r));
                if (dv > 1e-8) {
                    cnt++;
                    fallback = dv;
                    if (cnt == k_use) break;
                }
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
                W_knn(i, j) = w;
                W_knn(j, i) = w;
            }
        }
    }

    arma::vec row_s = arma::sum(W_knn, 1);
    arma::mat P_rw = W_knn;
    for (int i = 0; i < n; ++i) {
        double rs = std::max(row_s(i), 1e-12);
        P_rw.row(i) /= rs;
    }

    // Binary exponentiation P^t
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
    arma::mat K_psd = G / (rn * rn.t());
    K_psd = arma::clamp(K_psd, 0.0, 1.0);
    K_psd = 0.5 * (K_psd + K_psd.t());
    K_psd.diag().ones();

    arma::mat W2 = K_psd % K_psd;
    double Hg = std::log2(((double)n * (double)n) / std::max(arma::accu(W2), 1e-15));
    arma::mat W_loc = W_knn;
    W_loc.diag().zeros();
    arma::vec deg = arma::sum(W_loc, 1);

    return Rcpp::List::create(
        Rcpp::Named("W2") = W2,
        Rcpp::Named("W_loc") = W_loc,
        Rcpp::Named("deg") = deg,
        Rcpp::Named("Hg") = Hg
    );
}

// Legacy global multiscale Gaussian affinity (diagnostic comparison)
// [[Rcpp::export]]
arma::mat build_ms_W_cpp(const arma::mat& dsq, double sig_base,
                         double sig_mult = 0.8, double ms_ratio = 0.5,
                         double diag_val = 0.0) {
    int n = dsq.n_rows;
    double s1 = sig_base * sig_mult;
    double s0 = s1 * 0.5;
    double s2 = s1 * 2.0;
    double w_mid = ms_ratio;
    double w_end = 0.5 * (1.0 - ms_ratio);
    double inv0 = -0.5 / (s0 * s0);
    double inv1 = -0.5 / (s1 * s1);
    double inv2 = -0.5 / (s2 * s2);
    arma::mat W(n, n, arma::fill::zeros);
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) {
            double d2 = dsq(i, j);
            double v = w_end * std::exp(d2 * inv0)
                     + w_mid * std::exp(d2 * inv1)
                     + w_end * std::exp(d2 * inv2);
            W(i, j) = v;
            W(j, i) = v;
        }
        W(j, j) = diag_val;
    }
    return W;
}

// [[Rcpp::export]]
Rcpp::List eval_hard_defi_fast_cpp(const arma::mat& W2,
                                   const arma::mat& W_lap,
                                   const arma::vec& deg,
                                   const arma::ivec& cls,
                                   double Hg,
                                   double H0 = 1.65,
                                   int n_min = 5,
                                   double tau_floor = 0.50) {
    int n = W2.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    double c_H = (Hg > 1e-12) ? (H0 / Hg) : 1.0;

    double spec_wc_mass = 0.0;
    arma::vec nc(K, arma::fill::zeros);
    int n_frag = 0;

    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < K; ++c) {
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
        }
    }

    arma::vec T_c(K, arma::fill::zeros);
    arma::vec vol_c(K, arma::fill::zeros);
    arma::vec cut_c(K, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        nc(ci) += 1.0;
        vol_c(ci) += deg(i);
        T_c(ci) += W2(i, i);
        for (int j = i + 1; j < n; ++j) {
            int cj = idx_map(j);
            if (ci == cj) {
                T_c(ci) += 2.0 * W2(i, j);
            } else {
                double w = W_lap(i, j);
                cut_c(ci) += w;
                cut_c(cj) += w;
            }
        }
    }

    double ncut_sum = 0.0;
    for (int c = 0; c < K; ++c) {
        double m = nc(c);
        if (m < (double)n_min) n_frag++;
        if (m > 1.0 && T_c(c) > 1e-15) {
            double h_c = std::log2((m * m) / T_c(c));
            if (h_c > 0.0) spec_wc_mass += c_H * m * h_c;
        }
        ncut_sum += (vol_c(c) > 1e-15) ? (cut_c(c) / vol_c(c)) : 1.0;
    }

    double H_N = 0.0;
    for (int c = 0; c < K; ++c) {
        double pc = nc(c) / (double)n;
        if (pc > 0.0) H_N -= pc * std::log(pc);
    }
    double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
    double om_floor = (H_norm < tau_floor) ? std::pow(tau_floor - H_norm, 2) : 0.0;
    double om_frag  = (double)n_frag / (double)std::max(K, 1);
    double dH_sn    = (spec_wc_mass / (double)n) - H0;

    return Rcpp::List::create(
        Rcpp::Named("K") = K,
        Rcpp::Named("dH_sn") = dH_sn,
        Rcpp::Named("H_N") = H_N,
        Rcpp::Named("om_floor") = om_floor,
        Rcpp::Named("om_frag") = om_frag,
        Rcpp::Named("om_graph") = ncut_sum / (double)std::max(K, 1)
    );
}

// 2D Structural Entropy H^(2)(T; W) of Li & Pan (2016)
// [[Rcpp::export]]
double eval_structural_entropy_2d_cpp(const arma::mat& W_lap,
                                      const arma::vec& deg,
                                      double V_tot,
                                      const arma::ivec& cls) {
    if (V_tot <= 1e-15) return 1e9;
    int n = W_lap.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < K; ++c)
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
    arma::vec vol_c(K, arma::fill::zeros), cut_c(K, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        vol_c(ci) += deg(i);
        for (int j = i + 1; j < n; ++j) {
            int cj = idx_map(j);
            if (ci != cj) { double w = W_lap(i, j); cut_c(ci) += w; cut_c(cj) += w; }
        }
    }
    double H2 = 0.0;
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        if (deg(i) > 1e-15 && vol_c(ci) > 1e-15)
            H2 -= (deg(i) / V_tot) * std::log2(deg(i) / vol_c(ci));
    }
    for (int c = 0; c < K; ++c) {
        if (cut_c(c) > 1e-15 && vol_c(c) > 1e-15)
            H2 -= (cut_c(c) / V_tot) * std::log2(vol_c(c) / V_tot);
    }
    return H2;
}

// CVNN raw components (Liu et al., 2013)
// [[Rcpp::export]]
Rcpp::NumericVector eval_cvnn_raw_cpp(const arma::mat& dmat,
                                      const arma::imat& knn_idx,
                                      const arma::ivec& cls) {
    int n = dmat.n_rows;
    int k_nn = knn_idx.n_cols;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < K; ++c)
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
    arma::vec nc(K, arma::fill::zeros), sep_sum(K, arma::fill::zeros), dist_sum(K, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i); nc(ci) += 1.0;
        int q_diff = 0;
        for (int r = 0; r < k_nn; ++r) if (idx_map(knn_idx(i, r)) != ci) q_diff++;
        sep_sum(ci) += (double)q_diff / (double)k_nn;
        for (int j = i + 1; j < n; ++j) if (idx_map(j) == ci) dist_sum(ci) += dmat(i, j);
    }
    double sep_max = 0.0, comp_sum = 0.0;
    for (int c = 0; c < K; ++c) {
        if (nc(c) >= 1.0) sep_max = std::max(sep_max, sep_sum(c) / nc(c));
        if (nc(c) >= 2.0) comp_sum += (2.0 * dist_sum(c)) / (nc(c) * (nc(c) - 1.0));
    }
    return Rcpp::NumericVector::create(Rcpp::Named("Sep") = sep_max, Rcpp::Named("Comp") = comp_sum);
}
')

# =============================================================================
# 2. Internal CVI, DEFI, and 3D Diffusion-CMA-ES Helpers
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

calc_dbcv_safe <- function(X, cls) {
  u <- unique(cls)
  if (length(u) < 2L || any(table(cls) < 2L)) return(-Inf)
  val <- tryCatch(as.numeric(dbscan::dbcv(X, as.integer(as.factor(cls)))$score),
                  error = function(e) NA_real_)
  if (is.finite(val)) val else -Inf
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
  X_jit <- X + matrix(rnorm(length(X)), nrow(X), ncol(X)) *
               matrix(0.1 * sds, nrow(X), ncol(X), byrow = TRUE)
  fit_y <- tryCatch(
    if (ncol(X) > 10L) Mclust(X_jit, G = 2:8, control = emControl(itmax = c(200, 200)), verbose = FALSE)
    else Mclust(X_jit, G = 2:8, verbose = FALSE),
    error = function(e) NULL
  )
  if (!is.null(fit_y)) return(as.integer(fit_y$classification))
  as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster)
}

eval_universal_hard_defi <- function(W2, W_lap, deg, cls, y_anchor, Hg, P_dim,
                                     a1 = 1.0, a2 = 0.35, b = 0.25,
                                     c_N = 0.16, c_P = 0.04,
                                     g_bal = 2.0, g_frag = 2.0, eta = 0.50) {
  N <- length(cls)
  res <- eval_hard_defi_fast_cpp(W2, W_lap, deg, as.integer(cls), Hg,
                                 H0 = 1.65, n_min = 5L, tau_floor = 0.50)
  mi <- calc_mi_plugin(cls, y_anchor)
  dim_term <- (c_N + c_P * log(max(P_dim, 2)) / log(max(N, 3))) * res$K
  a1 * res$dH_sn + a2 * res$H_N - b * mi + dim_term +
    g_bal * res$om_floor + g_frag * res$om_frag + eta * res$om_graph
}

# Frozen-weight 3D Diffusion-CMA-ES over (K_tilde, alpha_loc, t_steps)
# psi in [K_min, K_max] x [0.60, 1.80] x [8, 32], m_0 = default (0.45, 1/3, 1/3)
seeds_20 <- c(10L, 23L, 42L, 77L, 0L, 30L, 13L, 5L, 7L, 43L,
              12L, 40L, 100L, 1L, 3L, 19L, 2L, 4L, 99L, 21L)

run_frozen_diff_cmaes_3d_one <- function(knn_obj, sp_cache, prof_cls, prof_mi, P_dim,
                                         k_vals, budget = 100L, seed = 42L) {
  set.seed(seed)
  k_min <- min(k_vals); k_max <- max(k_vals)
  lo <- c(k_min, 0.60, 8.0)
  hi <- c(k_max, 1.80, 32.0)

  get_sp <- function(a_loc) {
    a_q <- round(a_loc / 0.05) * 0.05
    key <- sprintf("%.2f", a_q)
    if (!exists(key, envir = sp_cache, inherits = FALSE)) {
      assign(key, prep_diff_spectral(knn_obj, alpha_loc = a_q, r_max = 60L), envir = sp_cache)
    }
    get(key, envir = sp_cache, inherits = FALSE)
  }

  eval_pt <- function(th) {
    th <- pmin(pmax(th, lo), hi)
    kt <- th[1]; a_loc <- th[2]; t_st <- as.integer(round(th[3]))
    sp_obj <- get_sp(a_loc)
    phi_obj <- build_phi_t(sp_obj, t_steps = t_st)

    sc_k <- function(kk) {
      cl <- prof_cls[[as.character(kk)]]
      if (is.null(cl)) return(1e9)
      mi <- prof_mi[[as.character(kk)]]
      eval_hard_defi_spectral(sp_obj, phi_obj, cl, mi, P_dim)$val
    }
    k_fl <- max(k_min, min(k_max, as.integer(floor(kt))))
    k_ce <- max(k_min, min(k_max, as.integer(ceiling(kt))))
    wk <- kt - k_fl
    j_fl <- sc_k(k_fl)
    if (k_fl == k_ce || wk < 1e-12) return(list(obj = j_fl, k_dec = k_fl, obj_int = j_fl))
    j_ce <- sc_k(k_ce)
    k_r <- if (wk < 0.5) k_fl else k_ce
    list(obj = (1 - wk) * j_fl + wk * j_ce, k_dec = k_r, obj_int = if (wk < 0.5) j_fl else j_ce)
  }

  d <- 3L; lam <- 8L; mu <- 4L
  wts <- log(mu + 0.5) - log(seq_len(mu)); wts <- wts / sum(wts)
  mu_eff <- 1 / sum(wts^2)
  cc <- (4 + mu_eff / d) / (d + 4 + 2 * mu_eff / d)
  cs <- (mu_eff + 2) / (d + mu_eff + 5)
  c1 <- 2 / ((d + 1.3)^2 + mu_eff)
  cmu <- min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((d + 2)^2 + mu_eff))
  damps <- 1 + 2 * max(0, sqrt((mu_eff - 1) / (d + 1)) - 1) + cs
  chiN <- sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d^2))

  m <- c(0.45, (1.00 - 0.60) / 1.20, (16.0 - 8.0) / 24.0)
  sigma <- 0.28
  C <- diag(d); pc <- rep(0, d); ps <- rep(0, d)
  best_val <- Inf; best_k <- k_min

  n_gen <- max(1L, as.integer(floor(budget / lam)))
  for (g in seq_len(n_gen)) {
    eig <- eigen(0.5 * (C + t(C)), symmetric = TRUE)
    D_vec <- sqrt(pmax(eig$values, 1e-12))
    B_mat <- eig$vectors
    inv_sqrt_C <- B_mat %*% diag(1 / D_vec, d) %*% t(B_mat)

    Z <- matrix(rnorm(d * lam), d, lam)
    Y <- B_mat %*% (D_vec * Z)
    X_pop <- matrix(0, d, lam)
    fvals <- numeric(lam)
    for (j in seq_len(lam)) {
      u_cand <- pmin(pmax(m + sigma * Y[, j], 0), 1)
      X_pop[, j] <- u_cand
      ev <- eval_pt(lo + u_cand * (hi - lo))
      fvals[j] <- ev$obj
      if (ev$obj_int < best_val) { best_val <- ev$obj_int; best_k <- ev$k_dec }
    }
    ord <- order(fvals)
    m_old <- m
    m <- as.vector(X_pop[, ord[seq_len(mu)], drop = FALSE] %*% wts)
    y_w <- (m - m_old) / sigma
    ps <- (1 - cs) * ps + sqrt(cs * (2 - cs) * mu_eff) * as.vector(inv_sqrt_C %*% y_w)
    hsig <- as.numeric(sqrt(sum(ps^2)) / sqrt(1 - (1 - cs)^(2 * g)) < (1.4 + 2 / (d + 1)) * chiN)
    pc <- (1 - cc) * pc + hsig * sqrt(cc * (2 - cc) * mu_eff) * y_w
    artmp <- (X_pop[, ord[seq_len(mu)], drop = FALSE] - m_old) / sigma
    C <- (1 - c1 - cmu) * C +
         c1 * (tcrossprod(pc) + (1 - hsig) * cc * (2 - cc) * C) +
         cmu * (artmp %*% diag(wts, mu) %*% t(artmp))
    sigma <- min(max(sigma * exp((cs / damps) * (sqrt(sum(ps^2)) / chiN - 1)), 1e-4), 1.0)
  }
  list(K_hat = best_k, cls = prof_cls[[as.character(best_k)]], val = best_val)
}

run_frozen_diff_cmaes_3d_20seeds <- function(dmat, prof_cls, y_anchor, y_true, P_dim,
                                             k_vals, k_loc = 10L, budget = 100L) {
  knn_obj <- prep_diff_knn(dmat, k_loc = k_loc)
  sp_cache <- new.env(parent = emptyenv())
  prof_mi <- lapply(prof_cls, function(cl) calc_mi_plugin(cl, y_anchor))
  kt <- length(unique(y_true))
  ks <- integer(length(seeds_20)); aris <- numeric(length(seeds_20))
  for (i in seq_along(seeds_20)) {
    res <- run_frozen_diff_cmaes_3d_one(knn_obj, sp_cache, prof_cls, prof_mi, P_dim,
                                        k_vals, budget = budget, seed = seeds_20[i])
    ks[i]   <- res$K_hat
    aris[i] <- adjustedRandIndex(res$cls, y_true)
  }
  tab_k <- table(ks)
  k_mode <- as.integer(names(tab_k)[which.max(tab_k)])
  list(
    K_hat_mode = k_mode,
    K_hat_mean = mean(ks),
    MAE_K_mean = mean(abs(ks - kt)),
    Exact_K_rate = mean(ks == kt),
    ARI_mean = mean(aris),
    ARI_sd   = sd(aris)
  )
}

# =============================================================================
# 3. Load All 25 Datasets (13 Synthetic/Manifold + 12 Recoverable Real-World UCI)
# =============================================================================
cat("=== Loading 13 Synthetic/Manifold + 12 Recoverable Real-World UCI Datasets ===\n")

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

set.seed(23L)
t1_m <- runif(200, 0, pi); t2_m <- runif(200, 0, pi)
twomoons_X <- rbind(
  cbind(cos(t1_m), sin(t1_m)) + matrix(rnorm(400, 0, 0.08), 200, 2),
  cbind(1 - cos(t2_m), 0.5 - sin(t2_m)) + matrix(rnorm(400, 0, 0.08), 200, 2)
)
twomoons_y <- rep(1:2, each = 200L)

set.seed(23L)
th1_c <- runif(200, 0, 2 * pi); r1_c <- rnorm(200, 1.0, 0.12)
th2_c <- runif(200, 0, 2 * pi); r2_c <- rnorm(200, 3.0, 0.18)
circles_X <- rbind(
  cbind(r1_c * cos(th1_c), r1_c * sin(th1_c)),
  cbind(r2_c * cos(th2_c), r2_c * sin(th2_c))
)
circles_y <- rep(1:2, each = 200L)

set.seed(23L)
u1_s <- matrix(rnorm(600), 200, 3); u1_s <- u1_s / sqrt(rowSums(u1_s^2)) * rnorm(200, 1.0, 0.10)
u2_s <- matrix(rnorm(600), 200, 3); u2_s <- u2_s / sqrt(rowSums(u2_s^2)) * rnorm(200, 3.0, 0.18)
spheres_X <- rbind(u1_s, u2_s)
spheres_y <- rep(1:2, each = 200L)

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

data(wine,         package = "doBy")
data(wdbc,         package = "mclust")
data(diabetes,     package = "mclust")
data(crabs,        package = "MASS")
data(Ionosphere,   package = "mlbench")
data(Zoo,          package = "mlbench")
data(HouseVotes84, package = "mlbench")
data(Satellite,    package = "mlbench")

iono_num <- apply(Ionosphere[, -ncol(Ionosphere)], 2, function(col) as.numeric(as.character(col)))
iono_keep <- apply(iono_num, 2, sd) > 1e-10
iono_X <- scale(iono_num[, iono_keep])
iono_y <- as.integer(as.factor(Ionosphere$Class))

crabs_y <- as.integer(interaction(crabs$sp, crabs$sex))
crabs_X <- scale(as.matrix(crabs[, c("FL", "RW", "CL", "CW", "BD")]))

zoo_num <- sapply(Zoo[, -ncol(Zoo)], function(col) as.numeric(col))
zoo_X <- scale(as.matrix(zoo_num))
zoo_y <- as.integer(as.factor(Zoo$type))

hv_clean <- na.omit(HouseVotes84)
hv_num <- sapply(hv_clean[, -1], function(col) as.numeric(as.factor(col)))
hv_X <- scale(as.matrix(hv_num))
hv_y <- as.integer(as.factor(hv_clean$Class))

set.seed(23L)
sat_y_all <- as.integer(as.factor(Satellite$classes))
sat_idx <- unlist(lapply(split(seq_len(nrow(Satellite)), sat_y_all), function(ii) {
  sample(ii, max(10L, round(length(ii) * 500 / nrow(Satellite))))
}))
sat_X <- scale(as.matrix(Satellite[sat_idx, -ncol(Satellite)]))
sat_y <- sat_y_all[sat_idx]

datasets <- list(
  Atom              = list(X = as.matrix(Atom$Data),        y = as.integer(as.factor(Atom$Cls)),        suite = "Synthetic", core14 = TRUE),
  Chainlink         = list(X = as.matrix(Chainlink$Data),   y = as.integer(as.factor(Chainlink$Cls)),   suite = "Synthetic", core14 = TRUE),
  Lsun3D            = list(X = as.matrix(Lsun3D$Data),      y = as.integer(as.factor(Lsun3D$Cls)),      suite = "Synthetic", core14 = TRUE),
  Target            = list(X = as.matrix(Target$Data),      y = as.integer(as.factor(Target$Cls)),      suite = "Synthetic", core14 = TRUE),
  Tetra             = list(X = as.matrix(Tetra$Data),       y = as.integer(as.factor(Tetra$Cls)),       suite = "Synthetic", core14 = TRUE),
  TwoDiamonds       = list(X = as.matrix(TwoDiamonds$Data), y = as.integer(as.factor(TwoDiamonds$Cls)), suite = "Synthetic", core14 = TRUE),
  WingNut           = list(X = as.matrix(WingNut$Data),     y = as.integer(as.factor(WingNut$Cls)),     suite = "Synthetic", core14 = TRUE),
  S4_VeryHard       = list(X = s4_X,                        y = s4_y,                                   suite = "Synthetic", core14 = TRUE),
  Overlap_Mock      = list(X = overlap_X,                   y = overlap_y,                              suite = "Synthetic", core14 = TRUE),
  WellSep_Mock      = list(X = wellsep_X,                   y = wellsep_y,                              suite = "Synthetic", core14 = TRUE),
  TwoMoons          = list(X = twomoons_X,                  y = twomoons_y,                             suite = "Synthetic", core14 = FALSE),
  ConcentricCircles = list(X = circles_X,                   y = circles_y,                              suite = "Synthetic", core14 = FALSE),
  ConcentricSpheres = list(X = spheres_X,                   y = spheres_y,                              suite = "Synthetic", core14 = FALSE),
  Iris              = list(X = scale(as.matrix(iris[, 1:4])),              y = as.integer(iris$Species),                 suite = "UCI_Core", core14 = TRUE),
  BreastCancer      = list(X = scale(bc_X),                                y = bc_y,                                     suite = "UCI_Core", core14 = TRUE),
  Thyroid           = list(X = scale(as.matrix(thyroid[, -1])),            y = as.integer(as.factor(thyroid$Diagnosis)), suite = "UCI_Core", core14 = TRUE),
  Banknote          = list(X = scale(as.matrix(banknote[, -1])),           y = as.integer(as.factor(banknote$Status)),   suite = "UCI_Core", core14 = TRUE),
  Wine              = list(X = scale(as.matrix(wine[, -1])),               y = as.integer(as.factor(wine$Cult)),         suite = "UCI_Ext",  core14 = FALSE),
  WDBC              = list(X = scale(as.matrix(wdbc[, -(1:2)])),           y = as.integer(as.factor(wdbc$Diagnosis)),    suite = "UCI_Ext",  core14 = FALSE),
  Diabetes          = list(X = scale(as.matrix(diabetes[, -1])),           y = as.integer(as.factor(diabetes$class)),    suite = "UCI_Ext",  core14 = FALSE),
  Crabs             = list(X = crabs_X,                                    y = crabs_y,                                  suite = "UCI_Ext",  core14 = FALSE),
  Ionosphere        = list(X = iono_X,                                     y = iono_y,                                   suite = "UCI_Ext",  core14 = FALSE),
  Zoo               = list(X = zoo_X,                                      y = zoo_y,                                    suite = "UCI_Ext",  core14 = FALSE),
  HouseVotes84      = list(X = hv_X,                                       y = hv_y,                                     suite = "UCI_Ext",  core14 = FALSE),
  Satellite         = list(X = sat_X,                                      y = sat_y,                                    suite = "UCI_Ext",  core14 = FALSE)
)

# =============================================================================
# 4. Run Complete-Pool & Matched ICL-Profiled Evaluations Across All 25 Datasets
# =============================================================================
all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
rows_all <- list()
prof14_rows <- list()
hdb_dbcv_rows <- list()
kt_cache <- list()

# Optional pre-cached pools (empty by default for full end-to-end replication)
pool_cache_file <- Sys.getenv("DEFI_POOL_CACHE", unset = "")
ext_cache <- if (nzchar(pool_cache_file) && file.exists(pool_cache_file)) readRDS(pool_cache_file) else NULL

for (dn in names(datasets)) {
  ds <- datasets[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  cat(sprintf("  [%s] %-17s (N=%4d, P=%2d, K*=%d) ...\n", ds$suite, dn, N, P, kt)); flush.console()

  dmat <- as.matrix(dist(X))
  dsq  <- dmat * dmat
  sig_base <- median(dmat[dmat > 0])
  if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0

  # Primary strictly PSD Diffusion-Gram kernel (k = 10, t = 16, alpha_loc = 1.0)
  dg_def <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)

  # Legacy global multiscale Gaussian affinity (for 2D SE baseline & W_ms diagnostic)
  W_ms_lap <- build_ms_W_cpp(dsq, sig_base, sig_mult = 0.8, ms_ratio = 0.5, diag_val = 0.0)
  deg_ms   <- rowSums(W_ms_lap); V_tot_ms <- sum(deg_ms)
  W_ms_u   <- W_ms_lap; diag(W_ms_u) <- 1.0
  W2_ms    <- W_ms_u * W_ms_u
  Hg_ms    <- log2((as.numeric(N)^2) / sum(W2_ms))

  # k-NN index matrix (0-based for C++) for CVNN (k = 10)
  k_cvnn <- min(10L, N - 1L)
  knn_idx <- matrix(0L, N, k_cvnn)
  for (i in seq_len(N)) {
    ord <- order(dmat[i, ])
    ord <- ord[ord != i]
    knn_idx[i, ] <- as.integer(ord[seq_len(k_cvnn)] - 1L)
  }

  # Use exact pool cache when available & verified bit-identical, else fit Mclust directly
  use_cached <- !is.null(ext_cache) && !is.null(ext_cache[[dn]]) &&
                identical(dim(ext_cache[[dn]]$X), dim(X)) &&
                max(abs(ext_cache[[dn]]$X - X)) < 1e-12 &&
                identical(as.integer(ext_cache[[dn]]$y), as.integer(y))

  y_anchor <- if (use_cached) ext_cache[[dn]]$y_anc else build_anchor_Y(X, seed = 23L)

  pool_cls <- list(); pool_k <- integer(0)
  pool_bic <- numeric(0); pool_icl <- numeric(0)
  pool_sil <- numeric(0); pool_ch  <- numeric(0); pool_db <- numeric(0)
  pool_defi_dg <- numeric(0); pool_defi_ms <- numeric(0); pool_se2d <- numeric(0)

  if (use_cached && !is.null(ext_cache[[dn]]$all_c) && !is.null(ext_cache[[dn]]$all_c[[1]]$bic)) {
    # Full cached metrics available
    for (ky in names(ext_cache[[dn]]$all_c)) {
      o <- ext_cache[[dn]]$all_c[[ky]]
      cls <- o$cls; k_c <- o$K
      pool_cls[[ky]] <- cls; pool_k[[ky]] <- k_c
      pool_bic[[ky]] <- o$bic; pool_icl[[ky]] <- o$icl
      pool_sil[[ky]] <- calc_silhouette(X, cls, dmat)
      pool_ch[[ky]]  <- calc_ch(X, cls)
      pool_db[[ky]]  <- calc_db(X, cls)
      pool_defi_dg[[ky]] <- eval_universal_hard_defi(dg_def$W2, dg_def$W_loc, dg_def$deg, cls, y_anchor, dg_def$Hg, P)
      pool_defi_ms[[ky]] <- eval_universal_hard_defi(W2_ms, W_ms_lap, deg_ms, cls, y_anchor, Hg_ms, P)
      pool_se2d[[ky]]    <- eval_structural_entropy_2d_cpp(W_ms_lap, deg_ms, V_tot_ms, cls)
    }
  } else {
    use_fast_init <- (P > 10L)
    hc_init <- if (use_fast_init) tryCatch(mclust::hc(X, modelName = "VVV"), error = function(e) NULL) else NULL
    init_arg <- if (!is.null(hc_init)) list(hcPairs = hc_init) else NULL

    for (k_c in 2:8) {
      for (m_c in all_models) {
        fit <- tryCatch(
          if (use_fast_init) {
            Mclust(X, G = k_c, modelNames = m_c, initialization = init_arg,
                   control = emControl(itmax = c(200, 200)), verbose = FALSE)
          } else {
            Mclust(X, G = k_c, modelNames = m_c, verbose = FALSE)
          },
          error = function(e) NULL
        )
        if (is.null(fit) || is.null(fit$classification)) next
        cls <- as.integer(fit$classification)
        if (length(unique(cls)) < 2L || any(table(cls) < 2L)) next
        ky <- paste(k_c, m_c, sep = "_")
        pool_cls[[ky]] <- cls
        pool_k[[ky]]   <- k_c
        pool_bic[[ky]] <- if (is.finite(fit$bic)) as.numeric(fit$bic) else -Inf
        pool_icl[[ky]] <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
        pool_sil[[ky]] <- calc_silhouette(X, cls, dmat)
        pool_ch[[ky]]  <- calc_ch(X, cls)
        pool_db[[ky]]  <- calc_db(X, cls)
        pool_defi_dg[[ky]] <- eval_universal_hard_defi(dg_def$W2, dg_def$W_loc, dg_def$deg, cls, y_anchor, dg_def$Hg, P)
        pool_defi_ms[[ky]] <- eval_universal_hard_defi(W2_ms, W_ms_lap, deg_ms, cls, y_anchor, Hg_ms, P)
        pool_se2d[[ky]]    <- eval_structural_entropy_2d_cpp(W_ms_lap, deg_ms, V_tot_ms, cls)
      }
    }
  }

  keys_all <- names(pool_cls)
  ari_all <- vapply(pool_cls, function(cl) adjustedRandIndex(cl, y), numeric(1))
  oracle_all <- max(ari_all)

  # Within-K ICL-profiled pool
  u_ks <- sort(unique(pool_k))
  prof_keys <- character(0); prof_cls <- list()
  for (kk in u_ks) {
    sub_k <- keys_all[pool_k == kk]
    best_ky <- sub_k[which.max(pool_icl[sub_k])]
    prof_keys <- c(prof_keys, best_ky)
    prof_cls[[as.character(kk)]] <- pool_cls[[best_ky]]
  }
  oracle_prof <- max(ari_all[prof_keys])

  # Save compact candidate pool for (k, t) sensitivity sweep below
  kt_cache[[dn]] <- list(dmat = dmat, P = P, kt = kt, suite = ds$suite, core14 = ds$core14,
                         y_anchor = y_anchor, pool_cls = pool_cls, pool_k = pool_k,
                         prof_keys = prof_keys, ari_all = ari_all)

  # Evaluate DBCV and CVNN on matched profiled pool
  prof_dbcv <- vapply(prof_keys, function(ky) calc_dbcv_safe(X, pool_cls[[ky]]), numeric(1))
  cvnn_raw  <- do.call(rbind, lapply(prof_keys, function(ky) eval_cvnn_raw_cpp(dmat, knn_idx, pool_cls[[ky]])))
  sep_max   <- max(cvnn_raw[, "Sep"], na.rm = TRUE);  if (!is.finite(sep_max)  || sep_max  <= 1e-15) sep_max  <- 1.0
  comp_max  <- max(cvnn_raw[, "Comp"], na.rm = TRUE); if (!is.finite(comp_max) || comp_max <= 1e-15) comp_max <- 1.0
  prof_cvnn <- cvnn_raw[, "Sep"] / sep_max + cvnn_raw[, "Comp"] / comp_max
  names(prof_cvnn) <- prof_keys

  # Selectors on MATCHED ICL-PROFILED pool
  k_bic_p  <- prof_keys[which.max(pool_bic[prof_keys])]
  k_icl_p  <- prof_keys[which.max(pool_icl[prof_keys])]
  k_sil_p  <- prof_keys[which.max(pool_sil[prof_keys])]
  k_ch_p   <- prof_keys[which.max(pool_ch[prof_keys])]
  k_db_p   <- prof_keys[which.min(pool_db[prof_keys])]
  k_dbcv_p <- prof_keys[which.max(prof_dbcv)]
  k_cvnn_p <- prof_keys[which.min(prof_cvnn)]
  k_se2d_p <- prof_keys[which.min(pool_se2d[prof_keys])]
  k_defi_p <- prof_keys[which.min(pool_defi_dg[prof_keys])]
  k_wms_p  <- prof_keys[which.min(pool_defi_ms[prof_keys])]

  # Frozen-weight 3D Diffusion-CMA-ES over (K_tilde, alpha_loc, t) on matched profiled pool (20 seeds)
  cma_res <- run_frozen_diff_cmaes_3d_20seeds(dmat, prof_cls, y_anchor, y, P, u_ks, k_loc = 10L, budget = 100L)
  ari_cma <- cma_res$ARI_mean

  # Selectors on COMPLETE UNPROFILED pool
  k_bic_a  <- keys_all[which.max(pool_bic)]
  k_icl_a  <- keys_all[which.max(pool_icl)]
  k_sil_a  <- keys_all[which.max(pool_sil)]
  k_ch_a   <- keys_all[which.max(pool_ch)]
  k_db_a   <- keys_all[which.min(pool_db)]
  k_defi_a <- keys_all[which.min(pool_defi_dg)]
  k_wms_a  <- keys_all[which.min(pool_defi_ms)]

  # Cross-paradigm HDBSCAN
  hdb_run <- function(mp) {
    fit_h <- dbscan::hdbscan(X, minPts = as.integer(mp))
    cl <- as.integer(fit_h$cluster)
    if (all(cl == 0L)) return(list(cls = rep(1L, N), ari = 0.0, khat = 1L, dbcv = -Inf))
    cl_nn <- cl; nz <- which(cl > 0L); z <- which(cl == 0L)
    if (length(z) > 0L) for (i in z) cl_nn[i] <- cl[nz[which.min(dmat[i, nz])]]
    dbcv_sc <- tryCatch(as.numeric(dbscan::dbcv(X, cl)$score), error = function(e) NA_real_)
    if (!is.finite(dbcv_sc)) dbcv_sc <- -Inf
    list(cls = cl_nn, ari = adjustedRandIndex(cl_nn, y), khat = length(unique(cl_nn)), dbcv = dbcv_sc)
  }
  hdb10 <- hdb_run(10L)
  best_hdb <- list(ari = 0.0, khat = 1L, dbcv = -Inf, mp = 10L)
  for (mp in c(5L, 10L, 15L, 20L, 25L, 30L)) {
    hr <- hdb_run(mp)
    if (hr$dbcv > best_hdb$dbcv) best_hdb <- list(ari = hr$ari, khat = hr$khat, dbcv = hr$dbcv, mp = mp)
  }

  add_row <- function(method, pool_type, khat, ari, ari_sd = 0.0, mae_k = abs(khat - kt), ex_k = as.numeric(khat == kt)) {
    data.frame(
      Dataset = dn, Suite = ds$suite, Core14 = ds$core14,
      N = N, P = P, K_true = kt,
      Pool = pool_type, Method = method,
      K_hat = as.integer(khat), Delta_K = as.integer(khat - kt),
      MAE_K_obs = as.numeric(mae_k), Exact_K_obs = as.numeric(ex_k),
      ARI = as.numeric(ari), ARI_SD = as.numeric(ari_sd),
      Oracle_All = oracle_all, Oracle_Prof = oracle_prof,
      stringsAsFactors = FALSE
    )
  }

  rows_all[[length(rows_all)+1]] <- add_row("BIC",             "Profiled", pool_k[k_bic_p],  ari_all[k_bic_p])
  rows_all[[length(rows_all)+1]] <- add_row("ICL",             "Profiled", pool_k[k_icl_p],  ari_all[k_icl_p])
  rows_all[[length(rows_all)+1]] <- add_row("Silhouette",      "Profiled", pool_k[k_sil_p],  ari_all[k_sil_p])
  rows_all[[length(rows_all)+1]] <- add_row("CH",              "Profiled", pool_k[k_ch_p],   ari_all[k_ch_p])
  rows_all[[length(rows_all)+1]] <- add_row("DB",              "Profiled", pool_k[k_db_p],   ari_all[k_db_p])
  rows_all[[length(rows_all)+1]] <- add_row("DBCV",            "Profiled", pool_k[k_dbcv_p], ari_all[k_dbcv_p])
  rows_all[[length(rows_all)+1]] <- add_row("CVNN",            "Profiled", pool_k[k_cvnn_p], ari_all[k_cvnn_p])
  rows_all[[length(rows_all)+1]] <- add_row("StructEnt2D",     "Profiled", pool_k[k_se2d_p], ari_all[k_se2d_p])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Fixed",      "Profiled", pool_k[k_defi_p], ari_all[k_defi_p])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-CMA-ES",     "Profiled", cma_res$K_hat_mode, ari_cma,
                                            ari_sd = cma_res$ARI_sd, mae_k = cma_res$MAE_K_mean,
                                            ex_k = cma_res$Exact_K_rate)
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Wms-Fixed",  "Profiled", pool_k[k_wms_p],  ari_all[k_wms_p])

  rows_all[[length(rows_all)+1]] <- add_row("BIC",             "Complete", pool_k[k_bic_a],  ari_all[k_bic_a])
  rows_all[[length(rows_all)+1]] <- add_row("ICL",             "Complete", pool_k[k_icl_a],  ari_all[k_icl_a])
  rows_all[[length(rows_all)+1]] <- add_row("Silhouette",      "Complete", pool_k[k_sil_a],  ari_all[k_sil_a])
  rows_all[[length(rows_all)+1]] <- add_row("CH",              "Complete", pool_k[k_ch_a],   ari_all[k_ch_a])
  rows_all[[length(rows_all)+1]] <- add_row("DB",              "Complete", pool_k[k_db_a],   ari_all[k_db_a])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Unprof",     "Complete", pool_k[k_defi_a], ari_all[k_defi_a])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Wms-Unprof", "Complete", pool_k[k_wms_a],  ari_all[k_wms_a])

  rows_all[[length(rows_all)+1]] <- add_row("HDBSCAN-10",      "Density", hdb10$khat,    hdb10$ari)
  rows_all[[length(rows_all)+1]] <- add_row("HDBSCAN-DBCV",    "Density", best_hdb$khat, best_hdb$ari)

  if (ds$core14) {
    prof14_rows[[length(prof14_rows)+1]] <- data.frame(
      Dataset = dn, Suite = ifelse(ds$suite == "Synthetic", "Syn", "UCI"),
      BIC_P = ari_all[k_bic_p], ICL_P = ari_all[k_icl_p], Sil_P = ari_all[k_sil_p],
      CH_P  = ari_all[k_ch_p],  DB_P  = ari_all[k_db_p],
      BIC_dk = pool_k[k_bic_p] - kt, ICL_dk = pool_k[k_icl_p] - kt,
      Sil_dk = pool_k[k_sil_p] - kt, CH_dk  = pool_k[k_ch_p] - kt, DB_dk = pool_k[k_db_p] - kt,
      stringsAsFactors = FALSE
    )
    hdb_dbcv_rows[[length(hdb_dbcv_rows)+1]] <- data.frame(
      Dataset = dn, Suite = ifelse(ds$suite == "Synthetic", "Syn", "UCI"),
      K_true = kt, Best_minPts = best_hdb$mp, DBCV = round(best_hdb$dbcv, 4),
      K_hat = best_hdb$khat, Delta_K = best_hdb$khat - kt, ARI = round(best_hdb$ari, 4),
      stringsAsFactors = FALSE
    )
  }
}

df_25 <- do.call(rbind, rows_all)
write.csv(df_25, "data/expanded_25_same_pool_cvis.csv", row.names = FALSE)
write.csv(do.call(rbind, prof14_rows), "data/same_profiled_pool_cvis.csv", row.names = FALSE)
write.csv(do.call(rbind, hdb_dbcv_rows), "data/hdbscan_dbcv_tuned.csv", row.names = FALSE)

# =============================================================================
# 5. (k, t) Diffusion-Gram Sensitivity Plateau Grid (Frozen omega_0)
# =============================================================================
cat("\n=== Computing (k, t) Diffusion-Gram Sensitivity Grid across All 25 Datasets ===\n"); flush.console()
k_vals_grid <- c(7L, 10L, 15L, 20L)
t_vals_grid <- c(4L, 8L, 12L, 16L, 24L, 32L)
nms <- names(kt_cache)
# Precompute MI once per candidate across all 25 datasets
mi_cache_all <- lapply(kt_cache, function(obj) {
  vapply(obj$pool_cls, function(cl) calc_mi_plugin(cl, obj$y_anchor), numeric(1))
})
kt_rows <- list()
for (kk in k_vals_grid) {
  # Build spectral basis ONCE per dataset for this k_loc (reused across all 6 t values!)
  sp_list <- lapply(kt_cache, function(obj) prep_diff_spectral(prep_diff_knn(obj$dmat, k_loc = kk), alpha_loc = 1.0, r_max = 60L))
  for (tt in t_vals_grid) {
    u_ari <- numeric(25); p_ari <- numeric(25); u_exk <- numeric(25); p_exk <- numeric(25)
    u_mae <- numeric(25); p_mae <- numeric(25); syn_f <- logical(25); c14_f <- logical(25)
    for (i in seq_along(nms)) {
      obj <- kt_cache[[nms[i]]]
      syn_f[i] <- obj$suite == "Synthetic"; c14_f[i] <- obj$core14
      sp_o <- sp_list[[i]]; phi_o <- build_phi_t(sp_o, t_steps = tt)
      mi_v <- mi_cache_all[[i]]
      c_nms <- names(obj$pool_cls)
      sc_all <- vapply(c_nms, function(ky) {
        eval_hard_defi_spectral(sp_o, phi_o, obj$pool_cls[[ky]], mi_v[ky], obj$P)$val
      }, numeric(1))
      ku_ky <- c_nms[which.min(sc_all)]
      kp_ky <- obj$prof_keys[which.min(sc_all[obj$prof_keys])]
      u_ari[i] <- obj$ari_all[ku_ky]; p_ari[i] <- obj$ari_all[kp_ky]
      u_exk[i] <- as.numeric(obj$pool_k[ku_ky] == obj$kt); p_exk[i] <- as.numeric(obj$pool_k[kp_ky] == obj$kt)
      u_mae[i] <- abs(obj$pool_k[ku_ky] - obj$kt); p_mae[i] <- abs(obj$pool_k[kp_ky] - obj$kt)
    }
    kt_rows[[length(kt_rows) + 1L]] <- data.frame(
      k_loc = kk, t_steps = tt,
      Unprof_All25 = mean(u_ari), Unprof_Core14 = mean(u_ari[c14_f]),
      Unprof_Syn13 = mean(u_ari[syn_f]), Unprof_UCI12 = mean(u_ari[!syn_f]),
      Unprof_ExK = 100 * mean(u_exk), Unprof_MAE = mean(u_mae),
      Prof_All25 = mean(p_ari), Prof_Core14 = mean(p_ari[c14_f]),
      Prof_Syn13 = mean(p_ari[syn_f]), Prof_UCI12 = mean(p_ari[!syn_f]),
      Prof_ExK = 100 * mean(p_exk), Prof_MAE = mean(p_mae),
      Profiling_Gap = mean(p_ari) - mean(u_ari),
      Core14_Gap = mean(p_ari[c14_f]) - mean(u_ari[c14_f]),
      stringsAsFactors = FALSE
    )
  }
}
kt_df <- do.call(rbind, kt_rows)
write.csv(kt_df, "data/diffusion_kt_sensitivity.csv", row.names = FALSE)
print(kt_df[, c("k_loc","t_steps","Unprof_All25","Unprof_Core14","Unprof_UCI12","Unprof_ExK","Prof_All25","Profiling_Gap","Core14_Gap")],
      digits = 4, row.names = FALSE)

# =============================================================================
# 6. Summary Tables & Paired Inference (Bootstrap + Wilcoxon/Holm + Westfall-Young)
# =============================================================================
exact_wilcoxon_p <- function(d, tol = 1e-12) {
  nz <- d[abs(d) > tol]; m <- length(nz)
  if (m == 0L) return(1.0)
  r <- rank(abs(nz)); W_obs <- sum(r[nz > 0]); W_tot <- sum(r)
  dev_obs <- abs(W_obs - 0.5 * W_tot)
  r2 <- as.integer(round(2 * r)); max_s <- sum(r2)
  counts <- numeric(max_s + 1L); counts[1L] <- 1.0
  for (rk in r2) counts[(rk + 1L):(max_s + 1L)] <- counts[(rk + 1L):(max_s + 1L)] + counts[1L:(max_s + 1L - rk)]
  vals <- (0:max_s) / 2.0
  min(1.0, sum(counts[abs(vals - 0.5 * W_tot) >= dev_obs - 1e-12]) / (2^m))
}

# Studentized step-down Westfall-Young joint sign-flip permutation p-values for a family
run_family_inference <- function(target_vec, comp_mat, labels, suite, family, B_boot = 10000L, P_perm = 20000L) {
  n <- length(target_vec); M <- ncol(comp_mat)
  D_mat <- matrix(target_vec, n, M) - comp_mat
  set.seed(2026)
  boot_means <- matrix(0.0, B_boot, M)
  for (b in seq_len(B_boot)) {
    boot_means[b, ] <- colMeans(D_mat[sample.int(n, n, replace = TRUE), , drop = FALSE])
  }

  # Exact Wilcoxon signed-rank + Holm
  wil_p <- vapply(seq_len(M), function(j) exact_wilcoxon_p(D_mat[, j]), numeric(1))
  holm_p <- p.adjust(wil_p, method = "holm")

  # Joint sign-flip permutation (Westfall-Young step-down maxT on studentized mean)
  set.seed(2026)
  obs_m <- colMeans(D_mat)
  obs_sd <- apply(D_mat, 2, sd)
  obs_t <- ifelse(obs_sd > 1e-12, abs(obs_m / (obs_sd / sqrt(n))), 0.0)
  perm_t <- matrix(0.0, P_perm, M)
  for (p_i in seq_len(P_perm)) {
    Dp <- D_mat * sample(c(-1.0, 1.0), n, replace = TRUE)
    pm <- colMeans(Dp)
    psd <- sqrt(colSums((Dp - matrix(pm, n, M, byrow = TRUE))^2) / (n - 1))
    perm_t[p_i, ] <- ifelse(psd > 1e-12, abs(pm / (psd / sqrt(n))), 0.0)
  }
  perm_raw_p <- vapply(seq_len(M), function(j) (1 + sum(perm_t[, j] >= obs_t[j] - 1e-12)) / (P_perm + 1), numeric(1))
  ord <- order(obs_t, decreasing = TRUE)
  wy_p <- numeric(M)
  for (idx_pos in seq_len(M)) {
    max_rem <- apply(perm_t[, ord[idx_pos:M], drop = FALSE], 1, max)
    p_step <- (1 + sum(max_rem >= obs_t[ord[idx_pos]] - 1e-12)) / (P_perm + 1)
    wy_p[ord[idx_pos]] <- if (idx_pos == 1L) p_step else max(wy_p[ord[idx_pos - 1L]], p_step)
  }

  data.frame(
    Suite = suite, Family = family, Comparison = labels, N_datasets = n,
    Mean_A = mean(target_vec), Mean_B = colMeans(comp_mat), Delta = obs_m,
    CI95_Lo = apply(boot_means, 2, quantile, 0.025, names = FALSE),
    CI95_Hi = apply(boot_means, 2, quantile, 0.975, names = FALSE),
    Wins = colSums(D_mat > 1e-12), Ties = colSums(abs(D_mat) <= 1e-12), Losses = colSums(D_mat < -1e-12),
    Wilcox_p_exact = wil_p, Holm_p_family = holm_p,
    Perm_p_raw = perm_raw_p, WY_p_family = wy_p,
    stringsAsFactors = FALSE
  )
}

cat("\n=== MATCHED ICL-PROFILED POOL SUMMARY (ALL 25 DATASETS) ===\n")
prof_methods <- c("BIC", "ICL", "Silhouette", "CH", "DB", "DBCV", "CVNN", "StructEnt2D", "DEFI-Wms-Fixed", "DEFI-Fixed", "DEFI-CMA-ES")
for (m in prof_methods) {
  sub <- df_25[df_25$Pool == "Profiled" & df_25$Method == m, ]
  syn <- sub[sub$Suite == "Synthetic", ]
  u4  <- sub[sub$Suite == "UCI_Core", ]
  u12 <- sub[sub$Suite %in% c("UCI_Core", "UCI_Ext"), ]
  c14 <- sub[sub$Core14, ]
  cat(sprintf("%-15s | Syn13=%.4f | UCI4=%.4f | UCI12=%.4f | Core14=%.4f | All25=%.4f | ExK25=%4.1f%% | MAEK25=%.2f\n",
      m, mean(syn$ARI), mean(u4$ARI), mean(u12$ARI), mean(c14$ARI), mean(sub$ARI),
      100 * mean(sub$Exact_K_obs), mean(sub$MAE_K_obs)))
}
cat("\n--- Complete Unprofiled Pool & Cross-Paradigm HDBSCAN ---\n")
for (pair in list(c("Complete", "BIC"), c("Complete", "ICL"), c("Complete", "Silhouette"),
                  c("Complete", "CH"), c("Complete", "DB"), c("Complete", "DEFI-Wms-Unprof"),
                  c("Complete", "DEFI-Unprof"), c("Density", "HDBSCAN-10"), c("Density", "HDBSCAN-DBCV"))) {
  sub <- df_25[df_25$Pool == pair[1] & df_25$Method == pair[2], ]
  syn <- sub[sub$Suite == "Synthetic", ]
  u12 <- sub[sub$Suite %in% c("UCI_Core", "UCI_Ext"), ]
  c14 <- sub[sub$Core14, ]
  cat(sprintf("%-15s | Syn13=%.4f | UCI12=%.4f | Core14=%.4f | All25=%.4f | ExK25=%4.1f%% | MAEK25=%.2f\n",
      pair[2], mean(syn$ARI), mean(u12$ARI), mean(c14$ARI), mean(sub$ARI),
      100 * mean(sub$Delta_K == 0L), mean(abs(sub$Delta_K))))
}

ds25 <- names(datasets)
uci12_ds <- ds25[14:25]
get_ari <- function(pool, meth, ds_sub = ds25) {
  sub <- df_25[df_25$Pool == pool & df_25$Method == meth, ]
  sub$ARI[match(ds_sub, sub$Dataset)]
}

comps8 <- c("BIC", "ICL", "Silhouette", "CH", "DB", "DBCV", "CVNN", "StructEnt2D")
comps6_unp <- c("BIC", "ICL", "Silhouette", "CH", "DB", "DEFI-Wms-Unprof")

b_df <- rbind(
  # 1. Unprofiled Diffusion-DEFI vs Complete-Pool comparators (6)
  run_family_inference(
    get_ari("Complete", "DEFI-Unprof"),
    sapply(comps6_unp, function(cc) get_ari("Complete", cc)),
    paste0("DEFI-Unprof vs ", comps6_unp),
    "All 25 (Complete Unprofiled)", "25_Unprof_Complete_6"
  ),
  # 2. Profiled Diffusion-DEFI Fixed vs 8 Matched Profiled CVIs
  run_family_inference(
    get_ari("Profiled", "DEFI-Fixed"),
    sapply(comps8, function(cc) get_ari("Profiled", cc)),
    paste0("DEFI-Fixed vs ", comps8),
    "All 25 (Matched Profiled)", "25_Fixed_8CVI"
  ),
  # 3. Profiled Diffusion-DEFI CMA-ES vs 8 Matched Profiled CVIs
  run_family_inference(
    get_ari("Profiled", "DEFI-CMA-ES"),
    sapply(comps8, function(cc) get_ari("Profiled", cc)),
    paste0("DEFI-CMA-ES vs ", comps8),
    "All 25 (Matched Profiled)", "25_CMAES_8CVI"
  ),
  # 4. Diagnostics: Profiling Gap, Kernel Upgrade (Diffusion vs W_ms), CMA-ES vs Fixed
  run_family_inference(
    get_ari("Profiled", "DEFI-Fixed"),
    cbind(get_ari("Complete", "DEFI-Unprof"), get_ari("Profiled", "DEFI-Wms-Fixed")),
    c("DEFI-Fixed (Profiled vs Unprofiled)", "DEFI-Fixed (Diffusion vs Legacy W_ms)"),
    "All 25 (Diagnostics)", "25_Diag"
  ),
  run_family_inference(
    get_ari("Profiled", "DEFI-CMA-ES"),
    cbind(get_ari("Profiled", "DEFI-Fixed")),
    c("DEFI-CMA-ES vs DEFI-Fixed"),
    "All 25 (Diagnostics)", "25_Diag_CMA"
  ),
  # 5. Cross-Paradigm HDBSCAN
  run_family_inference(
    get_ari("Density", "HDBSCAN-10") * 0 + get_ari("Complete", "DEFI-Unprof"),
    cbind(get_ari("Density", "HDBSCAN-10")),
    c("DEFI-Unprof vs HDBSCAN-10"),
    "All 25 (Cross-Paradigm)", "25_Cross_Unprof"
  ),
  run_family_inference(
    get_ari("Profiled", "DEFI-Fixed"),
    cbind(get_ari("Density", "HDBSCAN-10")),
    c("DEFI-Fixed vs HDBSCAN-10"),
    "All 25 (Cross-Paradigm)", "25_Cross_Prof"
  ),
  # 6. 12 Real UCI only (Matched Profiled & Unprofiled)
  run_family_inference(
    get_ari("Profiled", "DEFI-Fixed", uci12_ds),
    sapply(comps8, function(cc) get_ari("Profiled", cc, uci12_ds)),
    paste0("DEFI-Fixed vs ", comps8),
    "12 Real UCI (Matched Profiled)", "UCI12_Fixed"
  ),
  run_family_inference(
    get_ari("Complete", "DEFI-Unprof", uci12_ds),
    sapply(comps6_unp, function(cc) get_ari("Complete", cc, uci12_ds)),
    paste0("DEFI-Unprof vs ", comps6_unp),
    "12 Real UCI (Complete Unprofiled)", "UCI12_Unprof"
  )
)
write.csv(b_df, "data/expanded_25_paired_bootstrap.csv", row.names = FALSE)

cat("\n=== PAIRED INFERENCE SUMMARY (B = 10,000 boot, P = 20,000 Westfall-Young) ===\n")
for (i in seq_len(nrow(b_df))) {
  r <- b_df[i, ]
  cat(sprintf("%-30s | %-38s | %+.4f | [%+.4f, %+.4f] | %2d/%2d/%2d | pW=%.4f | pH=%.4f | pWY=%.4f\n",
      r$Suite, r$Comparison, r$Delta, r$CI95_Lo, r$CI95_Hi,
      r$Wins, r$Ties, r$Losses, r$Wilcox_p_exact, r$Holm_p_family, r$WY_p_family))
}
