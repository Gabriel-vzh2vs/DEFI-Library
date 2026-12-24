#!/usr/bin/env Rscript
# =============================================================================
# Expanded Study 2b: 22-Dataset Matched-Pool CVI Benchmark + Modern Baselines
# =============================================================================
# Evaluates 10 Synthetic/FCPS benchmarks + 12 Real-World UCI/standard datasets
# (22 datasets total, N in [145, 846], P in [3, 60], K* in {2, 3, 4, 6}) on the
# exact same Gaussian-mixture candidate pool (K = 2..8 x 13 mclust families):
#   - Classical CVIs: BIC, ICL, Silhouette, Calinski-Harabasz (CH), Davies-Bouldin (DB)
#   - Modern CVIs (same matched pool):
#       * DBCV (Moulavi et al., 2014; dbscan::dbcv)
#       * CVNN (Liu et al., 2013, IEEE TKDE; nearest-neighbor non-convex CVI, k=10)
#       * 2D Structural Entropy H^(2) (Li & Pan, 2016, IEEE Trans. Inf. Theory)
#   - Frozen-Weight Hard-DEFI:
#       * DEFI-Fixed (Matched ICL-Profiled, primary criterion-level)
#       * DEFI-CMA-ES (Matched ICL-Profiled, 3D geometry-optimized pipeline)
#       * DEFI-Unprofiled (Complete unprofiled GMM pool)
#   - Cross-paradigm density baselines:
#       * HDBSCAN (minPts = 10, NN-Assigned)
#       * HDBSCAN (DBCV-tuned over minPts in {5, 10, 15, 20, 25, 30})
# Also regenerates data/same_profiled_pool_cvis.csv, data/hdbscan_dbcv_tuned.csv,
# data/expanded_22_same_pool_cvis.csv, and data/expanded_22_paired_bootstrap.csv.
# =============================================================================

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

# =============================================================================
# 1. Compiled C++ Kernels (Hard-DEFI, 2D Structural Entropy, CVNN, Multiscale W)
# =============================================================================
Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>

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

    // Map cluster labels to 0..K-1
    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < K; ++c) {
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
        }
    }

    // Single O(N^2) pass for within-cluster W2 sums & normalized cut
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

// 2D Structural Entropy H^(2)(T; W) of Li & Pan (2016, IEEE Trans. Inf. Theory)
// H^(2)(T) = -sum_c sum_{i in V_c} (d_i / V) log2(d_i / V_c) - sum_c (g_c / V) log2(V_c / V)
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
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < K; ++c) {
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
        }
    }
    arma::vec vol_c(K, arma::fill::zeros);
    arma::vec cut_c(K, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        vol_c(ci) += deg(i);
        for (int j = i + 1; j < n; ++j) {
            int cj = idx_map(j);
            if (ci != cj) {
                double w = W_lap(i, j);
                cut_c(ci) += w;
                cut_c(cj) += w;
            }
        }
    }
    double H2 = 0.0;
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        if (deg(i) > 1e-15 && vol_c(ci) > 1e-15) {
            H2 -= (deg(i) / V_tot) * std::log2(deg(i) / vol_c(ci));
        }
    }
    for (int c = 0; c < K; ++c) {
        if (cut_c(c) > 1e-15 && vol_c(c) > 1e-15) {
            H2 -= (cut_c(c) / V_tot) * std::log2(vol_c(c) / V_tot);
        }
    }
    return H2;
}

// CVNN raw components (Liu et al., 2013, IEEE TKDE):
//   Sep(T)  = max_c [ (1 / n_c) * sum_{i in V_c} (q_i / k_nn) ]
//   Comp(T) = sum_c [ (2 / (n_c * (n_c - 1))) * sum_{i < j in V_c} d(i, j) ]
// [[Rcpp::export]]
Rcpp::NumericVector eval_cvnn_raw_cpp(const arma::mat& dmat,
                                      const arma::imat& knn_idx,
                                      const arma::ivec& cls) {
    int n = dmat.n_rows;
    int k_nn = knn_idx.n_cols;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < K; ++c) {
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
        }
    }
    arma::vec nc(K, arma::fill::zeros);
    arma::vec sep_sum(K, arma::fill::zeros);
    arma::vec dist_sum(K, arma::fill::zeros);

    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        nc(ci) += 1.0;
        int q_diff = 0;
        for (int r = 0; r < k_nn; ++r) {
            int nb = knn_idx(i, r);
            if (idx_map(nb) != ci) q_diff++;
        }
        sep_sum(ci) += (double)q_diff / (double)k_nn;
        for (int j = i + 1; j < n; ++j) {
            if (idx_map(j) == ci) dist_sum(ci) += dmat(i, j);
        }
    }
    double sep_max = 0.0;
    double comp_sum = 0.0;
    for (int c = 0; c < K; ++c) {
        if (nc(c) >= 1.0) {
            double sc = sep_sum(c) / nc(c);
            if (sc > sep_max) sep_max = sc;
        }
        if (nc(c) >= 2.0) {
            comp_sum += (2.0 * dist_sum(c)) / (nc(c) * (nc(c) - 1.0));
        }
    }
    return Rcpp::NumericVector::create(Rcpp::Named("Sep") = sep_max, Rcpp::Named("Comp") = comp_sum);
}
')

# =============================================================================
# 2. Internal CVI & DEFI Helpers (Exact Match to run_revisions_benchmarks.R)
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

# Frozen-weight 3D CMA-ES over (K_tilde, sigma_rel, r_ms) with piecewise-linear homotopy
# Exact same solver specification as Study 4b (scripts/run_frozen_study4b_and_sobol.R):
#   m_0 = (0.45, (0.80 - 0.40)/1.40, 0.50), sigma_0 = 0.28, budget = 100, zero warm start,
#   evaluated across the 20 fixed seeds S = [10, 23, 42, 77, 0, 30, 13, 5, 7, 43, ...].
seeds_20 <- c(10L, 23L, 42L, 77L, 0L, 30L, 13L, 5L, 7L, 43L,
              12L, 40L, 100L, 1L, 3L, 19L, 2L, 4L, 99L, 21L)

run_frozen_cmaes_3d_one <- function(dsq, sig_base, prof_cls, prof_mi, y_anchor, P_dim,
                                    k_vals, budget = 100L, seed = 42L) {
  set.seed(seed)
  k_min <- min(k_vals); k_max <- max(k_vals)
  lo <- c(k_min, 0.40, 0.20)
  hi <- c(k_max, 1.80, 0.80)
  N  <- nrow(dsq)

  eval_pt <- function(th) {
    th <- pmin(pmax(th, lo), hi)
    kt <- th[1]; sm <- th[2]; mr <- th[3]
    W_lap <- build_ms_W_cpp(dsq, sig_base, sig_mult = sm, ms_ratio = mr, diag_val = 0.0)
    deg   <- rowSums(W_lap)
    W_u   <- W_lap; diag(W_u) <- 1.0
    W2    <- W_u * W_u
    Hg    <- log2((as.numeric(N)^2) / sum(W2))

    sc_k <- function(kk) {
      cl <- prof_cls[[as.character(kk)]]
      if (is.null(cl)) return(1e9)
      r <- eval_hard_defi_fast_cpp(W2, W_lap, deg, as.integer(cl), Hg,
                                   H0 = 1.65, n_min = 5L, tau_floor = 0.50)
      mi <- prof_mi[[as.character(kk)]]
      dim_t <- (0.16 + 0.04 * log(max(P_dim, 2)) / log(max(N, 3))) * r$K
      r$dH_sn + 0.35 * r$H_N - 0.25 * mi + dim_t +
        2.0 * r$om_floor + 2.0 * r$om_frag + 0.50 * r$om_graph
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

  m <- c(0.45, (0.80 - 0.40) / 1.40, 0.50)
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

run_frozen_cmaes_3d_20seeds <- function(dsq, sig_base, prof_cls, y_anchor, y_true, P_dim,
                                        k_vals, budget = 100L) {
  prof_mi <- lapply(prof_cls, function(cl) calc_mi_plugin(cl, y_anchor))
  kt <- length(unique(y_true))
  ks <- integer(length(seeds_20)); aris <- numeric(length(seeds_20))
  for (i in seq_along(seeds_20)) {
    res <- run_frozen_cmaes_3d_one(dsq, sig_base, prof_cls, prof_mi, y_anchor, P_dim,
                                   k_vals, budget = budget, seed = seeds_20[i])
    ks[i]   <- res$K_hat
    aris[i] <- adjustedRandIndex(res$cls, y_true)
  }
  # Modal K across 20 seeds + exact 20-seed means of ARI, |Delta_K|, Exact-K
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
# 3. Load All 22 Datasets (10 Synthetic/FCPS + 12 Real-World UCI/Standard)
# =============================================================================
cat("=== Loading 10 Synthetic/FCPS + 12 Real-World UCI/Standard Datasets ===\n")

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

# Core 4 UCI
data(iris)
data(BreastCancer, package = "mlbench")
bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col)))
bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid,  package = "mclust")
data(banknote, package = "mclust")

# Expanded 8 Real-World UCI / Benchmark datasets
data(wine,       package = "doBy")
data(wdbc,       package = "mclust")
data(diabetes,   package = "mclust")
data(crabs,      package = "MASS")
data(Vehicle,    package = "mlbench")
data(Glass,      package = "mlbench")
data(Ionosphere, package = "mlbench")
data(Sonar,      package = "mlbench")

# Clean Ionosphere (drop constant V2 column and factor V1 -> numeric, keeping non-zero variance cols)
iono_num <- apply(Ionosphere[, -ncol(Ionosphere)], 2, function(col) as.numeric(as.character(col)))
iono_keep <- apply(iono_num, 2, sd) > 1e-10
iono_X <- scale(iono_num[, iono_keep])
iono_y <- as.integer(as.factor(Ionosphere$Class))

# Crabs 4-class (species x sex)
crabs_y <- as.integer(interaction(crabs$sp, crabs$sex))
crabs_X <- scale(as.matrix(crabs[, c("FL", "RW", "CL", "CW", "BD")]))

datasets <- list(
  # 10 Synthetic/FCPS
  Atom          = list(X = as.matrix(Atom$Data),        y = as.integer(as.factor(Atom$Cls)),        suite = "Synthetic", core14 = TRUE),
  Chainlink     = list(X = as.matrix(Chainlink$Data),   y = as.integer(as.factor(Chainlink$Cls)),   suite = "Synthetic", core14 = TRUE),
  Lsun3D        = list(X = as.matrix(Lsun3D$Data),      y = as.integer(as.factor(Lsun3D$Cls)),      suite = "Synthetic", core14 = TRUE),
  Target        = list(X = as.matrix(Target$Data),      y = as.integer(as.factor(Target$Cls)),      suite = "Synthetic", core14 = TRUE),
  Tetra         = list(X = as.matrix(Tetra$Data),       y = as.integer(as.factor(Tetra$Cls)),       suite = "Synthetic", core14 = TRUE),
  TwoDiamonds   = list(X = as.matrix(TwoDiamonds$Data), y = as.integer(as.factor(TwoDiamonds$Cls)), suite = "Synthetic", core14 = TRUE),
  WingNut       = list(X = as.matrix(WingNut$Data),     y = as.integer(as.factor(WingNut$Cls)),     suite = "Synthetic", core14 = TRUE),
  S4_VeryHard   = list(X = s4_X,                        y = s4_y,                                   suite = "Synthetic", core14 = TRUE),
  Overlap_Mock  = list(X = overlap_X,                   y = overlap_y,                              suite = "Synthetic", core14 = TRUE),
  WellSep_Mock  = list(X = wellsep_X,                   y = wellsep_y,                              suite = "Synthetic", core14 = TRUE),
  # 4 Core UCI
  Iris          = list(X = scale(as.matrix(iris[, 1:4])),              y = as.integer(iris$Species),                 suite = "UCI_Core", core14 = TRUE),
  BreastCancer  = list(X = scale(bc_X),                                y = bc_y,                                     suite = "UCI_Core", core14 = TRUE),
  Thyroid       = list(X = scale(as.matrix(thyroid[, -1])),            y = as.integer(as.factor(thyroid$Diagnosis)), suite = "UCI_Core", core14 = TRUE),
  Banknote      = list(X = scale(as.matrix(banknote[, -1])),           y = as.integer(as.factor(banknote$Status)),   suite = "UCI_Core", core14 = TRUE),
  # 8 Extended Real-World UCI / Standard Benchmarks
  Wine          = list(X = scale(as.matrix(wine[, -1])),               y = as.integer(as.factor(wine$Cult)),         suite = "UCI_Ext",  core14 = FALSE),
  WDBC          = list(X = scale(as.matrix(wdbc[, -(1:2)])),           y = as.integer(as.factor(wdbc$Diagnosis)),    suite = "UCI_Ext",  core14 = FALSE),
  Diabetes      = list(X = scale(as.matrix(diabetes[, -1])),           y = as.integer(as.factor(diabetes$class)),    suite = "UCI_Ext",  core14 = FALSE),
  Crabs         = list(X = crabs_X,                                    y = crabs_y,                                  suite = "UCI_Ext",  core14 = FALSE),
  Vehicle       = list(X = scale(as.matrix(Vehicle[, -ncol(Vehicle)])),y = as.integer(as.factor(Vehicle$Class)),     suite = "UCI_Ext",  core14 = FALSE),
  Glass         = list(X = scale(as.matrix(Glass[, -ncol(Glass)])),    y = as.integer(as.factor(Glass$Type)),        suite = "UCI_Ext",  core14 = FALSE),
  Ionosphere    = list(X = iono_X,                                     y = iono_y,                                   suite = "UCI_Ext",  core14 = FALSE),
  Sonar         = list(X = scale(as.matrix(Sonar[, -ncol(Sonar)])),    y = as.integer(as.factor(Sonar$Class)),       suite = "UCI_Ext",  core14 = FALSE)
)

# =============================================================================
# 4. Run Matched ICL-Profiled & Complete-Pool Evaluations Across All 22 Datasets
# =============================================================================
all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
rows_all <- list()
prof14_rows <- list()
hdb_dbcv_rows <- list()

for (dn in names(datasets)) {
  ds <- datasets[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  cat(sprintf("  [%s] %-13s (N=%4d, P=%2d, K*=%d) ...\n", ds$suite, dn, N, P, kt))

  dmat <- as.matrix(dist(X))
  dsq  <- dmat * dmat
  sig_base <- median(dmat[dmat > 0])
  if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0

  W_lap <- build_ms_W_cpp(dsq, sig_base, sig_mult = 0.8, ms_ratio = 0.5, diag_val = 0.0)
  deg   <- rowSums(W_lap); V_tot <- sum(deg)
  W_u   <- W_lap; diag(W_u) <- 1.0
  W2_ms <- W_u * W_u
  Hg_ms <- log2((as.numeric(N)^2) / sum(W2_ms))

  # k-NN index matrix (0-based for C++) for CVNN (k = 10)
  k_cvnn <- min(10L, N - 1L)
  knn_idx <- matrix(0L, N, k_cvnn)
  for (i in seq_len(N)) {
    ord <- order(dmat[i, ])
    ord <- ord[ord != i]
    knn_idx[i, ] <- as.integer(ord[seq_len(k_cvnn)] - 1L)
  }

  y_anchor <- build_anchor_Y(X, seed = 23L)

  # Build complete GMM candidate pool (K = 2..8 x 13 mclust families)
  pool_cls <- list(); pool_k <- integer(0)
  pool_bic <- numeric(0); pool_icl <- numeric(0)
  pool_sil <- numeric(0); pool_ch  <- numeric(0); pool_db <- numeric(0)
  pool_defi <- numeric(0); pool_se2d <- numeric(0)

  # Use exact default Mclust on P <= 10 (reproducing Core-14 Table 7 identically);
  # precompute hc initialization & cap EM iterations for high-P (P > 10) stability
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
      pool_defi[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, cls, y_anchor, Hg_ms, P)
      pool_se2d[[ky]] <- eval_structural_entropy_2d_cpp(W_lap, deg, V_tot, cls)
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

  # Evaluate DBCV and CVNN on every candidate in the matched profiled pool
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
  k_defi_p <- prof_keys[which.min(pool_defi[prof_keys])]

  # Frozen-weight 3D CMA-ES on matched profiled pool (20-seed protocol matching Study 4b!)
  cma_res <- run_frozen_cmaes_3d_20seeds(dsq, sig_base, prof_cls, y_anchor, y, P, u_ks, budget = 100L)
  ari_cma <- cma_res$ARI_mean

  # Selectors on COMPLETE UNPROFILED pool
  k_bic_a  <- keys_all[which.max(pool_bic)]
  k_icl_a  <- keys_all[which.max(pool_icl)]
  k_sil_a  <- keys_all[which.max(pool_sil)]
  k_ch_a   <- keys_all[which.max(pool_ch)]
  k_db_a   <- keys_all[which.min(pool_db)]
  k_defi_a <- keys_all[which.min(pool_defi)]

  # Cross-paradigm HDBSCAN (fixed minPts=10, NN-Assigned)
  hdb_run <- function(mp) {
    fit_h <- dbscan::hdbscan(X, minPts = as.integer(mp))
    cl <- as.integer(fit_h$cluster)
    if (all(cl == 0L)) return(list(cls = rep(1L, N), ari = 0.0, khat = 1L, dbcv = -Inf))
    cl_nn <- cl; nz <- which(cl > 0L); z <- which(cl == 0L)
    if (length(z) > 0L) {
      for (i in z) cl_nn[i] <- cl[nz[which.min(dmat[i, nz])]]
    }
    dbcv_sc <- tryCatch(as.numeric(dbscan::dbcv(X, cl)$score), error = function(e) NA_real_)
    if (!is.finite(dbcv_sc)) dbcv_sc <- -Inf
    list(cls = cl_nn, ari = adjustedRandIndex(cl_nn, y), khat = length(unique(cl_nn)), dbcv = dbcv_sc)
  }
  hdb10 <- hdb_run(10L)

  # DBCV-tuned HDBSCAN over minPts in {5, 10, 15, 20, 25, 30}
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

  rows_all[[length(rows_all)+1]] <- add_row("BIC",         "Profiled", pool_k[k_bic_p],  ari_all[k_bic_p])
  rows_all[[length(rows_all)+1]] <- add_row("ICL",         "Profiled", pool_k[k_icl_p],  ari_all[k_icl_p])
  rows_all[[length(rows_all)+1]] <- add_row("Silhouette",  "Profiled", pool_k[k_sil_p],  ari_all[k_sil_p])
  rows_all[[length(rows_all)+1]] <- add_row("CH",          "Profiled", pool_k[k_ch_p],   ari_all[k_ch_p])
  rows_all[[length(rows_all)+1]] <- add_row("DB",          "Profiled", pool_k[k_db_p],   ari_all[k_db_p])
  rows_all[[length(rows_all)+1]] <- add_row("DBCV",        "Profiled", pool_k[k_dbcv_p], ari_all[k_dbcv_p])
  rows_all[[length(rows_all)+1]] <- add_row("CVNN",        "Profiled", pool_k[k_cvnn_p], ari_all[k_cvnn_p])
  rows_all[[length(rows_all)+1]] <- add_row("StructEnt2D", "Profiled", pool_k[k_se2d_p], ari_all[k_se2d_p])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Fixed",  "Profiled", pool_k[k_defi_p], ari_all[k_defi_p])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-CMA-ES", "Profiled", cma_res$K_hat_mode, ari_cma,
                                            ari_sd = cma_res$ARI_sd, mae_k = cma_res$MAE_K_mean,
                                            ex_k = cma_res$Exact_K_rate)

  rows_all[[length(rows_all)+1]] <- add_row("BIC",         "Complete", pool_k[k_bic_a],  ari_all[k_bic_a])
  rows_all[[length(rows_all)+1]] <- add_row("ICL",         "Complete", pool_k[k_icl_a],  ari_all[k_icl_a])
  rows_all[[length(rows_all)+1]] <- add_row("Silhouette",  "Complete", pool_k[k_sil_a],  ari_all[k_sil_a])
  rows_all[[length(rows_all)+1]] <- add_row("CH",          "Complete", pool_k[k_ch_a],   ari_all[k_ch_a])
  rows_all[[length(rows_all)+1]] <- add_row("DB",          "Complete", pool_k[k_db_a],   ari_all[k_db_a])
  rows_all[[length(rows_all)+1]] <- add_row("DEFI-Unprof", "Complete", pool_k[k_defi_a], ari_all[k_defi_a])

  rows_all[[length(rows_all)+1]] <- add_row("HDBSCAN-10",   "Density", hdb10$khat,    hdb10$ari)
  rows_all[[length(rows_all)+1]] <- add_row("HDBSCAN-DBCV", "Density", best_hdb$khat, best_hdb$ari)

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

df_22 <- do.call(rbind, rows_all)
write.csv(df_22, "data/expanded_22_same_pool_cvis.csv", row.names = FALSE)
write.csv(do.call(rbind, prof14_rows), "data/same_profiled_pool_cvis.csv", row.names = FALSE)
write.csv(do.call(rbind, hdb_dbcv_rows), "data/hdbscan_dbcv_tuned.csv", row.names = FALSE)

# =============================================================================
# 5. Summary Tables & Paired Bootstrap Uncertainty (B = 10,000, seed = 2026)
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

set.seed(2026)
B <- 10000L
boot_pair <- function(x, y, label, suite, family, higher_is_better = TRUE) {
  d <- x - y; n <- length(d)
  bm <- replicate(B, mean(d[sample.int(n, n, replace = TRUE)]))
  w <- if (higher_is_better) sum(d > 1e-12) else sum(d < -1e-12)
  l <- if (higher_is_better) sum(d < -1e-12) else sum(d > 1e-12)
  t <- sum(abs(d) <= 1e-12)
  data.frame(
    Suite = suite, Family = family, Comparison = label, N_datasets = n,
    Mean_A = mean(x), Mean_B = mean(y), Delta = mean(d),
    CI95_Lo = as.numeric(quantile(bm, 0.025)), CI95_Hi = as.numeric(quantile(bm, 0.975)),
    Wins = w, Ties = t, Losses = l, Wilcox_p_exact = exact_wilcoxon_p(d),
    stringsAsFactors = FALSE
  )
}

cat("\n=== MATCHED ICL-PROFILED POOL SUMMARY (ALL 22 DATASETS: 10 SYN + 12 REAL UCI) ===\n")
prof_methods <- c("BIC", "ICL", "Silhouette", "CH", "DB", "DBCV", "CVNN", "StructEnt2D", "DEFI-Fixed", "DEFI-CMA-ES")
for (m in prof_methods) {
  sub <- df_22[df_22$Pool == "Profiled" & df_22$Method == m, ]
  syn <- sub[sub$Suite == "Synthetic", ]
  u4  <- sub[sub$Suite == "UCI_Core", ]
  u12 <- sub[sub$Suite %in% c("UCI_Core", "UCI_Ext"), ]
  c14 <- sub[sub$Core14, ]
  cat(sprintf("%-12s | Syn10=%.4f | UCI4=%.4f | UCI12=%.4f | Core14=%.4f | All22=%.4f | ExK22=%4.1f%% | MAEK22=%.2f\n",
      m, mean(syn$ARI), mean(u4$ARI), mean(u12$ARI), mean(c14$ARI), mean(sub$ARI),
      100 * mean(sub$Exact_K_obs), mean(sub$MAE_K_obs)))
}
cat("\n--- Unprofiled DEFI & Cross-Paradigm HDBSCAN ---\n")
for (pair in list(c("Complete", "DEFI-Unprof"), c("Density", "HDBSCAN-10"), c("Density", "HDBSCAN-DBCV"))) {
  sub <- df_22[df_22$Pool == pair[1] & df_22$Method == pair[2], ]
  syn <- sub[sub$Suite == "Synthetic", ]
  u12 <- sub[sub$Suite %in% c("UCI_Core", "UCI_Ext"), ]
  c14 <- sub[sub$Core14, ]
  cat(sprintf("%-12s | Syn10=%.4f | UCI12=%.4f | Core14=%.4f | All22=%.4f | ExK22=%4.1f%% | MAEK22=%.2f\n",
      pair[2], mean(syn$ARI), mean(u12$ARI), mean(c14$ARI), mean(sub$ARI),
      100 * mean(sub$Delta_K == 0L), mean(abs(sub$Delta_K))))
}

# Paired bootstrap over all 22 datasets (8 matched competitors: 5 classical + 3 modern)
ds22 <- names(datasets)
get_ari22 <- function(pool, meth) {
  sub <- df_22[df_22$Pool == pool & df_22$Method == meth, ]
  sub$ARI[match(ds22, sub$Dataset)]
}
comps8 <- c("BIC", "ICL", "Silhouette", "CH", "DB", "DBCV", "CVNN", "StructEnt2D")
b_rows <- list()
for (cc in comps8) {
  b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-Fixed"),  get_ari22("Profiled", cc),
                                          paste0("DEFI-Fixed vs ", cc),  "All 22 (Matched Profiled)", "22_Fixed_8CVI")
}
for (cc in comps8) {
  b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-CMA-ES"), get_ari22("Profiled", cc),
                                          paste0("DEFI-CMA-ES vs ", cc), "All 22 (Matched Profiled)", "22_CMAES_8CVI")
}
b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-Fixed"), get_ari22("Complete", "DEFI-Unprof"),
                                        "DEFI-Fixed (Profiled vs Unprofiled)", "All 22 (Diagnostics)", "22_Diag")
b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-CMA-ES"), get_ari22("Profiled", "DEFI-Fixed"),
                                        "DEFI-CMA-ES vs DEFI-Fixed", "All 22 (Diagnostics)", "22_Diag")
b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-Fixed"), get_ari22("Density", "HDBSCAN-10"),
                                        "DEFI-Fixed vs HDBSCAN-10", "All 22 (Cross-Paradigm)", "22_Cross")
b_rows[[length(b_rows)+1]] <- boot_pair(get_ari22("Profiled", "DEFI-CMA-ES"), get_ari22("Density", "HDBSCAN-10"),
                                        "DEFI-CMA-ES vs HDBSCAN-10", "All 22 (Cross-Paradigm)", "22_Cross")

# Also 12 Real-World UCI only!
uci12_ds <- ds22[11:22]
get_ari12 <- function(pool, meth) {
  sub <- df_22[df_22$Pool == pool & df_22$Method == meth, ]
  sub$ARI[match(uci12_ds, sub$Dataset)]
}
for (cc in comps8) {
  b_rows[[length(b_rows)+1]] <- boot_pair(get_ari12("Profiled", "DEFI-Fixed"), get_ari12("Profiled", cc),
                                          paste0("DEFI-Fixed vs ", cc), "12 Real UCI (Matched Profiled)", "UCI12_Fixed")
}

b_df <- do.call(rbind, b_rows)
b_df$Holm_p_family <- ave(b_df$Wilcox_p_exact, b_df$Family, FUN = function(p) p.adjust(p, method = "holm"))
write.csv(b_df, "data/expanded_22_paired_bootstrap.csv", row.names = FALSE)

cat("\n=== PAIRED BOOTSTRAP OVER ALL 22 DATASETS (B = 10,000, set.seed(2026)) ===\n")
for (i in seq_len(nrow(b_df))) {
  r <- b_df[i, ]
  cat(sprintf("%-30s | %-36s | %+.4f | [%+.4f, %+.4f] | %2d/%2d/%2d | p=%.4f | pH=%.4f\n",
      r$Suite, r$Comparison, r$Delta, r$CI95_Lo, r$CI95_Hi,
      r$Wins, r$Ties, r$Losses, r$Wilcox_p_exact, r$Holm_p_family))
}
