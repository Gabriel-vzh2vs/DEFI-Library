#!/usr/bin/env Rscript
# =============================================================================
# Modern Hard-DEFI + Isomap Study 3a & Study 3b Benchmark Suite
#
# Replaces legacy GA/von-Neumann DEFI-PCA and synthetic UCI fallbacks with:
#   1. Modern frozen-weight Hard-DEFI (exact Renyi-2 trace purity on R_X,
#      DIB partition entropy, cross-view correlation-perturbation anchor,
#      per-variable BIC complexity, balance floor, and normalized cut)
#      coupled with Isomap geodesic MDS + decoupled dual projection (Prop. E.1).
#   2. Study 3a: 26 completely transparent, locally reproducible datasets:
#        - Tier A (16): Controlled ground-truth linear & nonlinear manifolds
#          with mathematically exact intrinsic dimension m* in {2..10}.
#        - Tier B1 (3): Real-world psychometric scales with established
#          published factor dimensionality (Holzinger9, Ability_16, BFI_25).
#        - Tier B2 (7): Genuine real-world UCI datasets loaded locally from
#          installed R packages (zero synthetic fallbacks): Iris, Wine,
#          Vehicle, WDBC, Banknote, Thyroid, Glass.
#   3. Study 3b: Topological unfolding on Atom, Chainlink, Target, and Iris
#      evaluated with fixed-K baselines and modern frozen-weight DEFI-HC/GMM.
# =============================================================================

Sys.setenv(
  R_MAKEVARS_USER = normalizePath(
    "helpers/Makevars",
    mustWork = TRUE
  )
)

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(igraph)
  library(mclust)
  library(cluster)
  library(FCPS)
  library(mlbench)
  library(doBy)
  library(kernlab)
  library(psychTools)
  library(lavaan)
  library(EGAnet)
  library(sparsepca)
  library(robustbase)
  library(dplyr)
})

out_data_dir <- "data"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Shared Modern Hard-DEFI C++ Kernels (Exact Match to Study 2)
# -----------------------------------------------------------------------------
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
Rcpp::List eval_renyi2_cut_and_ncut_cpp(const arma::mat& W,
                                        const arma::vec& deg,
                                        double V_tot,
                                        double S_tot,
                                        const arma::ivec& cls) {
    int n = W.n_rows;
    arma::vec c_inc(n, arma::fill::zeros);
    double C_cut = 0.0;
    double sum_w2_cut = 0.0;
    for (int j = 0; j < n; ++j) {
        int cj = cls(j);
        for (int i = j + 1; i < n; ++i) {
            if (cls(i) != cj) {
                double w = W(i, j);
                c_inc(i) += w;
                c_inc(j) += w;
                C_cut += 2.0 * w;
                sum_w2_cut += 2.0 * w * w;
            }
        }
    }
    double eps = sum_w2_cut;
    for (int i = 0; i < n; ++i) {
        double ci = c_inc(i);
        if (ci > 0.0) eps += 2.0 * deg(i) * ci - ci * ci;
    }
    double dH2 = 0.0;
    if (C_cut > 0.0 && C_cut < V_tot && eps < S_tot) {
        dH2 = -std::log(1.0 - eps / S_tot) + 2.0 * std::log(1.0 - C_cut / V_tot);
    }
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    double ncut_sum = 0.0;
    for (int k = 0; k < K; ++k) {
        int lbl = u(k);
        double vol_k = 0.0, cut_k = 0.0;
        for (int i = 0; i < n; ++i) {
            if (cls(i) == lbl) { vol_k += deg(i); cut_k += c_inc(i); }
        }
        ncut_sum += (vol_k > 1e-12) ? (cut_k / vol_k) : 1.0;
    }
    return Rcpp::List::create(Rcpp::Named("dH2") = dH2,
                              Rcpp::Named("omega_graph") = ncut_sum / (double)K);
}

// [[Rcpp::export]]
Rcpp::List eval_hard_defi_sn_components_cpp(const arma::mat& W2,
                                            const arma::ivec& cls,
                                            double Hg,
                                            double H0 = 1.65,
                                            int n_min = 2,
                                            double tau_floor = 0.50,
                                            bool use_scale_norm = false) {
    int n = W2.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    double c_H = (use_scale_norm && Hg > 1e-12) ? (H0 / Hg) : 1.0;
    double target_g = use_scale_norm ? H0 : Hg;
    double spec_wc_mass = 0.0;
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
                if (h_c > 0.0) spec_wc_mass += c_H * m * h_c;
            }
        }
    }
    double H_N = 0.0;
    for (int c = 0; c < K; ++c) {
        double pc = nc(c) / (double)n;
        if (pc > 0.0) H_N -= pc * std::log(pc);
    }
    double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
    double om_floor = (H_norm < tau_floor) ? std::pow(tau_floor - H_norm, 2) : 0.0;
    double om_frag  = (double)n_frag / (double)std::max(K, 1);
    double dH_sn = spec_wc_mass - (double)n * target_g;
    return Rcpp::List::create(
        Rcpp::Named("K") = K,
        Rcpp::Named("dH_sn") = dH_sn,
        Rcpp::Named("H_N") = H_N,
        Rcpp::Named("om_floor") = om_floor,
        Rcpp::Named("om_frag") = om_frag
    );
}
')

# -----------------------------------------------------------------------------
# 2. Shared Utility & Quality Metrics Functions
# -----------------------------------------------------------------------------
calc_mi <- function(t_cls, y_cls) {
  tab <- table(t_cls, y_cls)
  n <- sum(tab); if (n == 0) return(0.0)
  pxy <- tab / n; px <- rowSums(pxy); py <- colSums(pxy)
  denom <- outer(px, py); mask <- pxy > 0 & denom > 0
  sum(pxy[mask] * log(pxy[mask] / denom[mask]))
}

calc_nmi <- function(a, b) {
  tab <- table(a, b); n <- sum(tab); pxy <- tab / n
  px <- rowSums(pxy); py <- colSums(pxy)
  hx <- -sum(px[px > 0] * log(px[px > 0]))
  hy <- -sum(py[py > 0] * log(py[py > 0]))
  mi <- calc_mi(a, b)
  if (hx + hy <= 1e-12) return(0)
  2 * mi / (hx + hy)
}

build_geodesic_gram <- function(X, k_neighbors = 10L) {
  n <- nrow(X)
  dist_mat <- as.matrix(dist(X))
  knn_graph <- matrix(Inf, n, n); diag(knn_graph) <- 0
  k_use <- min(k_neighbors + 1L, n)
  for (i in seq_len(n)) {
    nn_idx <- order(dist_mat[i, ])[seq_len(k_use)]
    knn_graph[i, nn_idx] <- dist_mat[i, nn_idx]
    knn_graph[nn_idx, i] <- dist_mat[nn_idx, i]
  }
  g <- igraph::graph_from_adjacency_matrix(knn_graph, mode = "undirected", weighted = TRUE)
  d_geo <- igraph::distances(g)
  if (any(is.infinite(d_geo))) {
    fin_max <- max(d_geo[is.finite(d_geo)])
    d_geo[is.infinite(d_geo)] <- fin_max * 2
  }
  H_cent <- diag(n) - matrix(1 / n, n, n)
  B <- -0.5 * H_cent %*% (d_geo^2) %*% H_cent
  eig_b <- eigen(B, symmetric = TRUE)
  list(d_geo = d_geo, eig_b = eig_b, vals_pos = pmax(1e-8, eig_b$values))
}

compute_dr_metrics <- function(data, m, true_dim = NA_integer_,
                               method_scores = NULL, method_loadings = NULL,
                               precomp = NULL) {
  n <- nrow(data); p <- ncol(data)
  if (is.null(m) || is.na(m)) {
    return(data.frame(
      m_hat = NA_integer_, true_m = true_dim, exact_hit = NA,
      signed_err = NA_real_, abs_err = NA_real_, prop_err = NA_real_,
      eff_dim = NA_real_, geo_stress = NA_real_, mae = NA_real_,
      var_explained = NA_real_, frob_norm = NA_real_,
      cor_preservation = NA_real_, cor_rmse = NA_real_, snr = NA_real_,
      bic_baing = NA_real_, bic_cell = NA_real_, aic_cell = NA_real_
    ))
  }
  m <- max(1L, min(as.integer(m), p - 1L))
  data_centered <- precomp$data_centered
  R_data <- precomp$R_data
  eig_vals <- precomp$eig_vals
  eig_vecs <- precomp$eig_vecs
  d_geo <- precomp$d_geo

  if (!is.null(method_scores)) {
    Z_m <- as.matrix(method_scores)
  } else if (!is.null(method_loadings)) {
    Z_m <- data_centered %*% as.matrix(method_loadings)
  } else {
    Z_m <- data_centered %*% eig_vecs[, seq_len(m), drop = FALSE]
  }

  # Kruskal Scale-Optimal Geodesic Stress-1
  d_z <- as.matrix(dist(Z_m))
  denom_z <- sum(d_z^2)
  c_opt <- if (denom_z > 1e-10) max(0, sum(d_geo * d_z) / denom_z) else 1.0
  geo_stress <- sqrt(sum((d_geo - c_opt * d_z)^2) / max(1e-10, sum(d_geo^2)))

  # Consistent rank-m subspace reconstruction metrics
  V_pca <- eig_vecs[, seq_len(m), drop = FALSE]
  data_hat <- data_centered %*% V_pca %*% t(V_pca)
  residuals <- data_centered - data_hat
  mae <- mean(abs(residuals))
  frob_norm <- norm(residuals, type = "F") / max(norm(data_centered, type = "F"), 1e-12)
  rss <- sum(residuals^2)

  pos_eigs <- pmax(eig_vals, 0)
  total_var <- sum(pos_eigs)
  var_explained <- sum(pos_eigs[seq_len(m)]) / max(total_var, 1e-12)

  mse_cell <- max(rss / (n * p), 1e-10)
  bic_cell <- log(mse_cell) + (m / p) * log(n)
  aic_cell <- log(mse_cell) + 2 * (m / p)
  g1 <- ((n + p) / (n * p)) * log((n * p) / (n + p))
  bic_baing <- log(mse_cell) + m * g1

  R_hat <- suppressWarnings(cor(data_hat))
  R_hat[!is.finite(R_hat)] <- 0
  cor_diff <- abs(R_data[upper.tri(R_data)] - R_hat[upper.tri(R_hat)])
  cor_preservation <- 1 - mean(cor_diff)
  cor_rmse <- sqrt(mean(cor_diff^2))

  ev_m <- pos_eigs[seq_len(m)]
  eff_dim <- (sum(ev_m)^2) / max(sum(ev_m^2), 1e-12)
  sig_str <- mean(ev_m)
  noi_str <- if (m < p) mean(pos_eigs[(m + 1L):p]) else 1e-6
  snr <- sig_str / max(noi_str, 1e-6)

  has_ref <- !is.na(true_dim)
  signed_err <- if (has_ref) (m - true_dim) else NA_real_
  abs_err    <- if (has_ref) abs(m - true_dim) else NA_real_
  prop_err   <- if (has_ref && true_dim > 0) abs(m - true_dim) / true_dim else NA_real_
  exact_hit  <- if (has_ref) (m == true_dim) else NA

  data.frame(
    m_hat = m, true_m = true_dim, exact_hit = exact_hit,
    signed_err = signed_err, abs_err = abs_err, prop_err = prop_err,
    eff_dim = eff_dim, geo_stress = geo_stress, mae = mae,
    var_explained = 100 * var_explained, frob_norm = frob_norm,
    cor_preservation = cor_preservation, cor_rmse = cor_rmse, snr = snr,
    bic_baing = bic_baing, bic_cell = bic_cell, aic_cell = aic_cell
  )
}

# -----------------------------------------------------------------------------
# 3. Modern Frozen-Weight Hard-DEFI Isomap (DEFI-DR)
# -----------------------------------------------------------------------------
build_feature_anchor_Y <- function(X, max_m, seed = 23L) {
  set.seed(seed)
  n <- nrow(X); p <- ncol(X)
  sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
  X_jit <- X + matrix(rnorm(n * p), n, p) * matrix(0.1 * sds, n, p, byrow = TRUE)
  R_jit <- cor(X_jit)
  R_jit[!is.finite(R_jit)] <- 0; diag(R_jit) <- 1
  D_feat <- as.dist(sqrt(pmax(1 - abs(R_jit), 0)))
  hc <- hclust(D_feat, method = "ward.D2")
  k_max <- min(max_m, floor(p / 2))
  if (k_max < 2L) return(rep(1L, p))
  best_sil <- -Inf; best_y <- cutree(hc, k = 2L)
  for (k in 2:k_max) {
    cl <- cutree(hc, k = k)
    if (min(table(cl)) < 2L) next
    sil <- mean(silhouette(cl, D_feat)[, "sil_width"])
    if (is.finite(sil) && sil > best_sil) { best_sil <- sil; best_y <- cl }
  }
  as.integer(best_y)
}

run_modern_defi_dr <- function(X, precomp, max_m = NULL, seed = 23L) {
  n <- nrow(X); p <- ncol(X)
  if (is.null(max_m)) max_m <- min(20L, floor(p / 2))
  max_m <- max(2L, min(max_m, p - 1L))

  R_x <- precomp$R_data
  W2 <- R_x^2
  Hg <- log2((p^2) / max(sum(W2), 1e-15))
  W_lap <- abs(R_x); diag(W_lap) <- 0
  deg <- rowSums(W_lap)
  V_tot <- sum(deg)
  S_tot <- sum(deg^2) + sum(W_lap^2)

  # Frozen structural weights omega_0 (matching Study 2 + canonical unit per-variable BIC)
  a1 <- 1.0; a2 <- 0.35; b_rel <- 0.25; g_bic <- 1.0; g_bal <- 2.0; eta <- 0.50

  y_anchor <- build_feature_anchor_Y(X, max_m = max_m, seed = seed)

  # Decoupled dual projection V_full = X^T U_M Lambda_M^{-1/2} (Prop. E.1)
  U_M <- precomp$eig_b$vectors[, seq_len(max_m), drop = FALSE]
  V_full <- crossprod(X, U_M) %*% diag(1 / sqrt(precomp$vals_pos[seq_len(max_m)]), max_m)

  cand_m <- 2:max_m
  scores <- rep(Inf, length(cand_m))
  names(scores) <- as.character(cand_m)

  for (idx in seq_along(cand_m)) {
    m <- cand_m[idx]
    V_m <- V_full[, seq_len(m), drop = FALSE]
    rot <- tryCatch(varimax(V_m)$loadings, error = function(e) V_m)
    s <- apply(abs(unclass(rot)), 1, which.max)
    if (length(unique(s)) < m || min(table(s)) < 2L) next
    sn <- eval_hard_defi_sn_components_cpp(W2, as.integer(s), Hg, H0 = 1.65,
                                           n_min = 2L, tau_floor = 0.50,
                                           use_scale_norm = FALSE)
    rc <- eval_renyi2_cut_and_ncut_cpp(W_lap, deg, V_tot, S_tot, as.integer(s))
    mi <- calc_mi(s, y_anchor)
    scores[idx] <- a1 * (sn$dH_sn / p) +
                   a2 * sn$H_N -
                   b_rel * mi +
                   g_bic * (m * log(p) / p) +
                   g_bal * sn$om_floor +
                   eta * rc$omega_graph
  }
  valid <- which(is.finite(scores))
  m_opt <- if (length(valid) == 0L) min(2L, p) else cand_m[valid[which.min(scores[valid])]]
  Z_opt <- precomp$eig_b$vectors[, seq_len(m_opt), drop = FALSE] %*%
    diag(sqrt(precomp$vals_pos[seq_len(m_opt)]), m_opt)
  list(m = m_opt, scores = Z_opt, obj_curve = scores)
}

# -----------------------------------------------------------------------------
# 4. Competitor Dimensionality Estimators (Strictly Unsupervised)
# -----------------------------------------------------------------------------
run_isomap_baseline <- function(X, precomp) {
  p <- ncol(X)
  vals <- pmax(0, precomp$eig_b$values)
  m <- sum(vals > mean(vals))
  m <- max(1L, min(as.integer(m), p - 1L))
  Z <- precomp$eig_b$vectors[, seq_len(m), drop = FALSE] %*%
    diag(sqrt(precomp$vals_pos[seq_len(m)]), m)
  list(m = m, scores = Z)
}

run_kaiser <- function(X, precomp) {
  m <- sum(precomp$eig_vals > 1.0)
  list(m = max(1L, min(as.integer(m), ncol(X) - 1L)))
}

run_var80 <- function(X, precomp) {
  pos <- pmax(precomp$eig_vals, 0)
  m <- which.max(cumsum(pos) / sum(pos) >= 0.80)
  list(m = max(1L, min(as.integer(m), ncol(X) - 1L)))
}

run_parallel <- function(X, precomp, n_sim = 200L, seed = 23L) {
  set.seed(seed)
  n <- nrow(X); p <- ncol(X)
  eig_rand <- matrix(0, nrow = n_sim, ncol = p)
  for (i in seq_len(n_sim)) {
    eig_rand[i, ] <- eigen(cor(matrix(rnorm(n * p), n, p)), symmetric = TRUE, only.values = TRUE)$values
  }
  m <- sum(precomp$eig_vals > colMeans(eig_rand))
  list(m = max(1L, min(as.integer(m), p - 1L)))
}

run_sparse_pca <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  p <- ncol(X)
  max_k <- min(p - 1L, 20L)
  sp <- tryCatch(
    sparsepca::spca(X, k = max_k, alpha = 1e-3, beta = 1e-3, max_iter = 50, verbose = FALSE),
    error = function(e) NULL
  )
  if (is.null(sp) || is.null(sp$eigenvalues)) return(list(m = NA_integer_))
  ev <- pmax(0, sp$eigenvalues)
  m <- sum(ev > 0.7 * mean(ev))
  m <- max(1L, min(as.integer(m), p - 1L))
  list(m = m, scores = sp$scores[, seq_len(m), drop = FALSE],
       loadings = sp$loadings[, seq_len(m), drop = FALSE])
}

run_kernel_pca <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  p <- ncol(X)
  kpc <- tryCatch(kernlab::kpca(X, kernel = "rbfdot", features = p), error = function(e) NULL)
  if (!is.null(kpc) && length(kpc@eig) > 0) {
    ev <- pmax(kpc@eig, 0)
    m <- which.max(cumsum(ev) / sum(ev) >= 0.80)
    m <- max(1L, min(as.integer(m), p - 1L))
    sc <- kernlab::rotated(kpc)
    if (!is.null(sc) && ncol(sc) >= m) return(list(m = m, scores = sc[, seq_len(m), drop = FALSE]))
    return(list(m = m))
  }
  run_var80(X, precomp)
}

run_robust_pca <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  p <- ncol(X)
  rpc <- tryCatch(robustbase::covMcd(X, nsamp = "deterministic"), error = function(e) NULL)
  if (is.null(rpc)) {
    rpc <- tryCatch(robustbase::covMcd(X), error = function(e) NULL)
  }
  if (is.null(rpc)) return(list(m = NA_integer_))
  ev <- pmax(eigen(cov2cor(rpc$cov), symmetric = TRUE, only.values = TRUE)$values, 0)
  m <- which.max(cumsum(ev) / sum(ev) >= 0.80)
  list(m = max(1L, min(as.integer(m), p - 1L)))
}

run_tefi_ega <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  p <- ncol(X)
  ega_fit <- tryCatch(
    suppressMessages(suppressWarnings(EGAnet::EGA(X, plot.EGA = FALSE, verbose = FALSE))),
    error = function(e) NULL
  )
  if (is.null(ega_fit) || is.null(ega_fit$wc)) return(list(m = NA_integer_))
  m <- length(unique(ega_fit$wc[!is.na(ega_fit$wc)]))
  list(m = max(1L, min(as.integer(m), p - 1L)))
}

run_lda_unsup <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  n <- nrow(X); p <- ncol(X)
  K_km <- min(4L, max(2L, floor(n / 20)))
  y_lab <- kmeans(X, centers = K_km, nstart = 10)$cluster
  mu_global <- colMeans(X)
  classes <- unique(y_lab); K <- length(classes)
  Sb <- matrix(0, p, p); Sw <- matrix(0, p, p)
  for (k in classes) {
    Xk <- X[y_lab == k, , drop = FALSE]; nk <- nrow(Xk)
    if (nk > 1L) {
      diff_k <- matrix(colMeans(Xk) - mu_global, ncol = 1)
      Sb <- Sb + nk * (diff_k %*% t(diff_k))
      Sw <- Sw + cov(Xk) * (nk - 1L)
    }
  }
  vals <- Re(eigen(solve(Sw + diag(1e-4, p)) %*% Sb, only.values = TRUE)$values)
  m <- sum(vals > 1e-4)
  list(m = max(1L, min(as.integer(m), min(max(1L, K - 1L), p - 1L))))
}

run_vae <- function(X, precomp, epochs = 250L, lr = 0.02, beta = 1.0, seed = 23L) {
  set.seed(seed)
  n <- nrow(X); p <- ncol(X)
  max_m <- max(1L, min(p - 1L, 20L))
  if (max_m <= 1L) return(list(m = 1L))
  sv <- svd(X, nu = max_m, nv = max_m)
  W_mu <- sv$v[, seq_len(max_m), drop = FALSE] * 0.5 + matrix(rnorm(p * max_m, sd = 0.02), p, max_m)
  log_var_z <- rep(0, max_m)
  W_dec <- t(W_mu) + matrix(rnorm(max_m * p, sd = 0.02), max_m, p)
  init_noise <- if (p > max_m) mean((sv$d[(max_m + 1L):min(n, p)]^2) / n) else 0.1
  if (!is.finite(init_noise) || init_noise < 1e-4) init_noise <- 0.1
  params <- list(W_mu = W_mu, log_var_z = log_var_z, W_dec = W_dec, log_sig_x = log(init_noise))
  m_mom <- lapply(params, function(z) z * 0)
  v_mom <- lapply(params, function(z) z * 0)
  for (ep in seq_len(epochs)) {
    sig_x2 <- exp(params$log_sig_x)
    mu <- X %*% params$W_mu
    lv <- matrix(params$log_var_z, n, max_m, byrow = TRUE)
    sig_z <- exp(0.5 * lv)
    eps_mat <- matrix(rnorm(n * max_m), n, max_m)
    Z <- mu + sig_z * eps_mat
    diff <- Z %*% params$W_dec - X
    dX_hat <- (1 / (n * sig_x2)) * diff
    dZ <- dX_hat %*% t(params$W_dec)
    grads <- list(
      W_mu = crossprod(X, dZ + (beta / n) * mu),
      log_var_z = colSums(0.5 * dZ * eps_mat * sig_z + (beta / (2 * n)) * (exp(lv) - 1)),
      W_dec = crossprod(Z, dX_hat),
      log_sig_x = max(min(0.5 * p - (0.5 / sig_x2) * sum(diff^2) / n, 10), -10)
    )
    for (nm in names(params)) {
      m_mom[[nm]] <- 0.9 * m_mom[[nm]] + 0.1 * grads[[nm]]
      v_mom[[nm]] <- 0.999 * v_mom[[nm]] + 0.001 * (grads[[nm]]^2)
      params[[nm]] <- params[[nm]] - lr * (m_mom[[nm]] / (1 - 0.9^ep)) /
        (sqrt(v_mom[[nm]] / (1 - 0.999^ep)) + 1e-8)
    }
  }
  mu <- X %*% params$W_mu
  lv <- matrix(params$log_var_z, n, max_m, byrow = TRUE)
  kl <- 0.5 * colMeans(exp(lv) + mu^2 - 1 - lv)
  ord <- order(kl, decreasing = TRUE)
  kl_s <- kl[ord]; mu_s <- mu[, ord, drop = FALSE]
  active <- which(kl_s > 0.15 & kl_s > 0.05 * max(kl_s))
  if (length(active) > 1L) {
    drops <- -diff(kl_s[seq_len(min(length(active) + 1L, length(kl_s)))])
    ratios <- kl_s[seq_along(drops)] / pmax(1e-5, kl_s[seq_along(drops) + 1L])
    kd <- which.max(drops); kr <- which.max(ratios)
    m <- if (ratios[kr] > 2.0 || drops[kd] > 0.3) min(kd, kr) else length(active)
  } else {
    m <- max(1L, length(active))
  }
  m <- max(1L, min(as.integer(m), p - 1L))
  list(m = m, scores = mu_s[, seq_len(m), drop = FALSE])
}

# -----------------------------------------------------------------------------
# 5. Build Transparent 26-Dataset Suite for Study 3a
# -----------------------------------------------------------------------------
make_block_manifold <- function(n, p, k, loading = 0.80, rho_f = 0.22,
                                nl = c("none", "sin", "quad", "cubic", "heavytail"),
                                seed = 1L) {
  set.seed(seed)
  nl <- match.arg(nl)
  Sigma_f <- matrix(rho_f, k, k); diag(Sigma_f) <- 1
  L_f <- chol(Sigma_f)
  if (nl == "heavytail") {
    raw_z <- matrix(rt(n * k, df = 4), n, k) / sqrt(2)
    F_lat <- raw_z %*% L_f
    F_nl  <- F_lat
  } else {
    F_lat <- matrix(rnorm(n * k), n, k) %*% L_f
    F_nl <- switch(nl,
      none  = F_lat,
      sin   = F_lat + 0.35 * sin(1.5 * F_lat),
      quad  = F_lat + 0.20 * (F_lat^2 - 1),
      cubic = tanh(1.2 * F_lat) + 0.25 * F_lat
    )
  }
  grp <- rep(seq_len(k), length.out = p)
  X <- matrix(0, n, p)
  sd_err <- sqrt(max(1 - loading^2, 0.05))
  for (j in seq_len(p)) X[, j] <- loading * F_nl[, grp[j]] + rnorm(n, sd = sd_err)
  scale(X)
}

make_lifted_surface <- function(type = c("swiss", "scurve", "ribbon"),
                                n = 400L, p = 12L, noise = 0.18, seed = 1L) {
  set.seed(seed)
  type <- match.arg(type)
  if (type == "swiss") {
    t_ang <- runif(n, 1.5 * pi, 4.5 * pi); h <- runif(n, 0, 10)
    z1 <- scale(t_ang * cos(t_ang)); z2 <- scale(t_ang * sin(t_ang)); z3 <- scale(h)
  } else if (type == "scurve") {
    t_ang <- runif(n, -1.5 * pi, 1.5 * pi); h <- runif(n, 0, 4)
    z1 <- scale(sin(t_ang)); z2 <- scale(sign(t_ang) * (cos(t_ang) - 1)); z3 <- scale(h)
  } else {
    u <- runif(n, -2, 2); v <- runif(n, -2, 2)
    z1 <- scale(u); z2 <- scale(0.6 * sin(1.5 * u)); z3 <- scale(v)
  }
  X <- matrix(0, n, p); half <- floor(p / 2)
  for (j in seq_len(half)) {
    ang <- (j / half) * pi / 3
    X[, j] <- cos(ang) * z1 + sin(ang) * z2 + rnorm(n, sd = noise)
  }
  for (j in (half + 1L):p) {
    X[, j] <- z3 + 0.15 * sin(z3) + rnorm(n, sd = noise)
  }
  scale(X)
}

make_extrinsic3_scurve <- function(n = 400L, p = 12L, noise = 0.15, seed = 502L) {
  set.seed(seed)
  t_ang <- runif(n, -1.5 * pi, 1.5 * pi); h <- runif(n, 0, 4)
  U <- cbind(scale(sin(t_ang)), scale(sign(t_ang) * (cos(t_ang) - 1)), scale(h))
  Q <- qr.Q(qr(matrix(rnorm(p * 3L), p, 3L)))
  X <- U %*% t(Q) * sqrt(p / 3) + matrix(rnorm(n * p, sd = noise), n, p)
  scale(X)
}

# Load genuine local real-world datasets from installed R packages
data(HolzingerSwineford1939, package = "lavaan")
data(bfi, package = "psychTools")
data(ability, package = "psychTools")
data(wine, package = "doBy")
data(Vehicle, package = "mlbench")
data(wdbc, package = "mclust")
data(banknote, package = "mclust")
data(thyroid, package = "mclust")
data(Glass, package = "mlbench")

prep_real <- function(df) {
  M <- as.matrix(na.omit(df))
  sds <- apply(M, 2, sd)
  scale(M[, is.finite(sds) & sds > 0, drop = FALSE])
}

set.seed(23)
bfi_sub <- prep_real(bfi[, 1:25])[1:500, , drop = FALSE]

study3a_datasets <- list(
  # Tier A: Controlled Ground-Truth Linear, Nonlinear, High-Corr, & Curved Manifolds (16 datasets, exact m*)
  "Linear_K2_P8"        = list(X = make_block_manifold(400, 8,  2, 0.80, 0.20, "none", 101), m = 2L,  tier = "GroundTruth", src = "Synthetic linear factor"),
  "Linear_K3_P12"       = list(X = make_block_manifold(400, 12, 3, 0.80, 0.25, "none", 102), m = 3L,  tier = "GroundTruth", src = "Synthetic linear factor"),
  "Linear_K5_P25"       = list(X = make_block_manifold(400, 25, 5, 0.78, 0.20, "none", 104), m = 5L,  tier = "GroundTruth", src = "Synthetic linear factor"),
  "Linear_K6_P30"       = list(X = make_block_manifold(400, 30, 6, 0.78, 0.25, "none", 105), m = 6L,  tier = "GroundTruth", src = "Synthetic linear factor"),
  "Linear_K8_P40"       = list(X = make_block_manifold(400, 40, 8, 0.80, 0.20, "none", 106), m = 8L,  tier = "GroundTruth", src = "Synthetic linear factor"),
  "Linear_K10_P64"      = list(X = make_block_manifold(500, 64, 10, 0.80, 0.15, "none", 108), m = 10L, tier = "GroundTruth", src = "High-D linear manifold"),
  "NL_Sin_K3_P15"       = list(X = make_block_manifold(400, 15, 3, 0.80, 0.20, "sin", 201),  m = 3L,  tier = "GroundTruth", src = "Nonlinear sin manifold"),
  "NL_Quad_K4_P20"      = list(X = make_block_manifold(400, 20, 4, 0.80, 0.20, "quad", 202), m = 4L,  tier = "GroundTruth", src = "Nonlinear quad manifold"),
  "NL_Tanh_K5_P25"      = list(X = make_block_manifold(400, 25, 5, 0.80, 0.25, "cubic", 203),m = 5L,  tier = "GroundTruth", src = "Nonlinear tanh manifold"),
  "HeavyTail_K4_P20"    = list(X = make_block_manifold(400, 20, 4, 0.80, 0.20, "heavytail", 304), m = 4L, tier = "GroundTruth", src = "Heavy-tailed t4 manifold"),
  "HiCorr_r75_K5_P25"   = list(X = make_block_manifold(400, 25, 5, 0.75, 0.75, "none", 403), m = 5L,  tier = "GroundTruth", src = "High-corr latent (r=0.75)"),
  "WeakLoad_55_K4_P24"  = list(X = make_block_manifold(400, 24, 4, 0.55, 0.35, "none", 405), m = 4L,  tier = "GroundTruth", src = "Weak-loading (lam=0.55)"),
  "WeakHiCorr_K3_P18"   = list(X = make_block_manifold(400, 18, 3, 0.58, 0.65, "none", 406), m = 3L,  tier = "GroundTruth", src = "Weak+corr (lam=0.58,r=0.65)"),
  "SwissRoll_Lifted"    = list(X = make_lifted_surface("swiss",  400, 12, 0.18, 301),        m = 2L,  tier = "GroundTruth", src = "Lifted 2D Swiss Roll"),
  "SCurve3_P12"         = list(X = make_extrinsic3_scurve(400, 12, 0.15, 502),               m = 2L,  tier = "GroundTruth", src = "Extrinsic-3D S-Curve"),
  "Ribbon_Lifted"       = list(X = make_lifted_surface("ribbon", 400, 10, 0.18, 303),        m = 2L,  tier = "GroundTruth", src = "Lifted 2D Ribbon"),
  # Tier B1: Real-World Psychometric Benchmarks with Published Theoretical Dimensionality (3 datasets)
  "HolzingerSwineford9" = list(X = prep_real(HolzingerSwineford1939[, 7:15]),                m = 3L,  tier = "Psychometric", src = "lavaan (real)"),
  "Ability_16"          = list(X = prep_real(ability),                                       m = 4L,  tier = "Psychometric", src = "psychTools (real)"),
  "BFI_25"              = list(X = bfi_sub,                                                  m = 5L,  tier = "Psychometric", src = "psychTools (real)"),
  # Tier B2: Genuine Real-World UCI Benchmarks (7 datasets, unsupervised fidelity/parsimony only)
  "Iris"                = list(X = prep_real(iris[, 1:4]),                                   m = NA_integer_, tier = "UCI_Real", src = "datasets (real UCI)"),
  "Wine"                = list(X = prep_real(wine[, -1]),                                    m = NA_integer_, tier = "UCI_Real", src = "doBy (real UCI)"),
  "Vehicle"             = list(X = prep_real(Vehicle[, -19]),                                m = NA_integer_, tier = "UCI_Real", src = "mlbench (real UCI)"),
  "WDBC"                = list(X = prep_real(wdbc[, -c(1, 2)]),                              m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Banknote"            = list(X = prep_real(banknote[, -1]),                                m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Thyroid"             = list(X = prep_real(thyroid[, -1]),                                 m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Glass"               = list(X = prep_real(Glass[, -10]),                                  m = NA_integer_, tier = "UCI_Real", src = "mlbench (real UCI)")
)

cat(sprintf("=== RUNNING STUDY 3a (%d DATASETS x 11 METHODS) ===\n", length(study3a_datasets)))

methods_list <- list(
  "DEFI-DR"           = function(X, pr) run_modern_defi_dr(X, pr, seed = 23L),
  "Isomap"            = function(X, pr) run_isomap_baseline(X, pr),
  "Kaiser"            = function(X, pr) run_kaiser(X, pr),
  "Parallel Analysis" = function(X, pr) run_parallel(X, pr, n_sim = 200L, seed = 23L),
  "Var >= 80%"        = function(X, pr) run_var80(X, pr),
  "Robust PCA (MCD)"  = function(X, pr) run_robust_pca(X, pr, seed = 23L),
  "Sparse PCA"        = function(X, pr) run_sparse_pca(X, pr, seed = 23L),
  "Kernel PCA (RBF)"  = function(X, pr) run_kernel_pca(X, pr, seed = 23L),
  "LDA"               = function(X, pr) run_lda_unsup(X, pr, seed = 23L),
  "TEFI.vn"           = function(X, pr) run_tefi_ega(X, pr, seed = 23L),
  "VAE"               = function(X, pr) run_vae(X, pr, epochs = 250L, seed = 23L)
)

rows_3a <- list()
catalog_rows <- list()

for (ds_name in names(study3a_datasets)) {
  it <- study3a_datasets[[ds_name]]
  X <- it$X
  n <- nrow(X); p <- ncol(X)
  cat(sprintf("  [%s] %s (N=%d, P=%d, ref=%s)\n",
              it$tier, ds_name, n, p, ifelse(is.na(it$m), "NA", as.character(it$m))))
  catalog_rows[[length(catalog_rows) + 1L]] <- data.frame(
    Dataset = ds_name, Tier = it$tier, Source = it$src,
    N = n, P = p, Reference_m = it$m, stringsAsFactors = FALSE
  )

  # Precompute shared SVD & Isomap Gram matrix once per dataset
  data_centered <- scale(X, center = TRUE, scale = FALSE)
  R_data <- cor(X); R_data[!is.finite(R_data)] <- 0; diag(R_data) <- 1
  eig_R <- eigen(R_data, symmetric = TRUE)
  iso <- build_geodesic_gram(X, k_neighbors = 10L)
  precomp <- list(
    data_centered = data_centered, R_data = R_data,
    eig_vals = eig_R$values, eig_vecs = eig_R$vectors,
    d_geo = iso$d_geo, eig_b = iso$eig_b, vals_pos = iso$vals_pos
  )

  for (m_name in names(methods_list)) {
    res <- tryCatch(methods_list[[m_name]](X, precomp), error = function(e) list(m = NA_integer_))
    met <- compute_dr_metrics(
      X, m = res$m, true_dim = it$m,
      method_scores = res$scores, method_loadings = res$loadings,
      precomp = precomp
    )
    rows_3a[[length(rows_3a) + 1L]] <- cbind(
      data.frame(Dataset = ds_name, Tier = it$tier, N = n, P = p, Method = m_name, stringsAsFactors = FALSE),
      met
    )
  }
}

df_catalog <- bind_rows(catalog_rows)
df_3a <- bind_rows(rows_3a)

summarise_3a <- function(df_sub) {
  df_sub %>%
    group_by(Method) %>%
    summarise(
      n_eval       = sum(!is.na(m_hat)),
      n_ref        = sum(!is.na(true_m) & !is.na(m_hat)),
      exact_hits   = sum(exact_hit, na.rm = TRUE),
      exact_pct    = if (n_ref > 0) 100 * mean(exact_hit, na.rm = TRUE) else NA_real_,
      mean_signed  = if (n_ref > 0) mean(signed_err, na.rm = TRUE) else NA_real_,
      mae_m        = if (n_ref > 0) mean(abs_err, na.rm = TRUE) else NA_real_,
      prop_err     = if (n_ref > 0) mean(prop_err, na.rm = TRUE) else NA_real_,
      mean_m_hat   = mean(m_hat, na.rm = TRUE),
      eff_dim      = mean(eff_dim, na.rm = TRUE),
      geo_stress   = mean(geo_stress, na.rm = TRUE),
      mae_recon    = mean(mae, na.rm = TRUE),
      var_pct      = mean(var_explained, na.rm = TRUE),
      frob_norm    = mean(frob_norm, na.rm = TRUE),
      cor_pres     = mean(cor_preservation, na.rm = TRUE),
      cor_rmse     = mean(cor_rmse, na.rm = TRUE),
      snr          = mean(snr, na.rm = TRUE),
      bic_baing    = mean(bic_baing, na.rm = TRUE),
      bic_cell     = mean(bic_cell, na.rm = TRUE),
      aic_cell     = mean(aic_cell, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(mae_m, geo_stress)
}

sum_ref19 <- summarise_3a(df_3a %>% filter(!is.na(true_m)))
sum_gt16  <- summarise_3a(df_3a %>% filter(Tier == "GroundTruth"))
sum_uci7  <- summarise_3a(df_3a %>% filter(Tier == "UCI_Real")) %>% arrange(geo_stress)
sum_all26 <- summarise_3a(df_3a)

write.csv(df_catalog, file.path(out_data_dir, "study3a_dataset_catalog.csv"), row.names = FALSE)
write.csv(df_3a,      file.path(out_data_dir, "study3a_per_dataset.csv"),     row.names = FALSE)
write.csv(sum_ref19,  file.path(out_data_dir, "study3a_summary_ref19.csv"),   row.names = FALSE)
write.csv(sum_gt16,   file.path(out_data_dir, "study3a_summary_gt16.csv"),    row.names = FALSE)
write.csv(sum_uci7,   file.path(out_data_dir, "study3a_summary_uci7.csv"),    row.names = FALSE)
write.csv(sum_all26,  file.path(out_data_dir, "study3a_summary_all26.csv"),   row.names = FALSE)

cat("\n=== STUDY 3a SUMMARY: 19 REFERENCE DATASETS (16 GROUND-TRUTH + 3 PSYCHOMETRIC) ===\n")
print(as.data.frame(sum_ref19 %>% select(Method, exact_hits, n_ref, mean_signed, mae_m, prop_err, eff_dim, geo_stress, var_pct, frob_norm, cor_pres, bic_baing)), digits = 4, row.names = FALSE)

cat("\n=== STUDY 3a SUMMARY: 16 CONTROLLED GROUND-TRUTH MANIFOLDS ===\n")
print(as.data.frame(sum_gt16 %>% select(Method, exact_hits, n_ref, mean_signed, mae_m, prop_err, geo_stress, var_pct, cor_pres)), digits = 4, row.names = FALSE)

cat("\n=== STUDY 3a SUMMARY: 7 GENUINE REAL-WORLD UCI DATASETS (UNSUPERVISED FIDELITY) ===\n")
print(as.data.frame(sum_uci7 %>% select(Method, mean_m_hat, eff_dim, geo_stress, var_pct, frob_norm, cor_pres, bic_baing)), digits = 4, row.names = FALSE)

# -----------------------------------------------------------------------------
# 6. Study 3b: Topological Unfolding with Modern DEFI-Isomap + Modern DEFI-HC
# -----------------------------------------------------------------------------
cat("\n=== RUNNING STUDY 3b: TOPOLOGICAL UNFOLDING ===\n")

# Exact Modern Frozen-Weight Hard-DEFI Observation-Level Scorer (from Study 2)
build_obs_anchor_Y <- function(X, seed = 23L) {
  set.seed(seed)
  sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
  X_jit <- X + matrix(rnorm(length(X)), nrow(X), ncol(X)) * matrix(0.1 * sds, nrow(X), ncol(X), byrow = TRUE)
  fit_y <- tryCatch(Mclust(X_jit, G = 2:8, verbose = FALSE), error = function(e) NULL)
  if (!is.null(fit_y)) return(as.integer(fit_y$classification))
  as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster)
}

run_modern_defi_hc <- function(X, K_grid = 2:8, linkages = c("ward.D2", "average", "complete", "single")) {
  Xs <- scale(as.matrix(X)); Xs[!is.finite(Xs)] <- 0
  n <- nrow(Xs); p <- ncol(Xs)
  dmat <- as.matrix(dist(Xs))
  dsq <- dmat^2
  pos_d <- dmat[upper.tri(dmat)]
  sig_base <- median(pos_d[pos_d > 0])
  W_ms <- build_ms_W_cpp(dsq, sig_base, sig_mult = 0.8, ms_ratio = 0.5, diag_val = 1.0)
  W2_ms <- W_ms^2
  Hg <- log2((n^2) / max(sum(W2_ms), 1e-15))
  W_lap <- W_ms; diag(W_lap) <- 0
  deg <- rowSums(W_lap); V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
  y_anchor <- build_obs_anchor_Y(Xs, seed = 23L)
  w <- list(a1 = 1.0, a2 = 0.35, b = 0.25, c_N = 0.16, c_P = 0.04, g_bal = 2.0, g_frag = 2.0, eta = 0.50)

  best_val <- Inf; best_cls <- NULL; best_K <- NA_integer_; best_link <- NA_character_
  dd <- as.dist(dmat)
  for (lk in linkages) {
    hc <- hclust(dd, method = lk)
    for (K in K_grid) {
      cls <- cutree(hc, k = K)
      if (min(table(cls)) < 2L) next
      sn <- eval_hard_defi_sn_components_cpp(W2_ms, as.integer(cls), Hg, H0 = 1.65,
                                             n_min = 5L, tau_floor = 0.50, use_scale_norm = TRUE)
      rc <- eval_renyi2_cut_and_ncut_cpp(W_lap, deg, V_tot, S_tot, as.integer(cls))
      mi <- calc_mi(cls, y_anchor)
      val <- w$a1 * (sn$dH_sn / n) + w$a2 * sn$H_N - w$b * mi +
             (w$c_N * K + w$c_P * K * (log(max(p, 2)) / log(max(n, 2)))) +
             w$g_bal * sn$om_floor + w$g_frag * sn$om_frag + w$eta * rc$omega_graph
      if (is.finite(val) && val < best_val) {
        best_val <- val; best_cls <- cls; best_K <- K; best_link <- lk
      }
    }
  }
  list(cls = best_cls, K = best_K, linkage = best_link, val = best_val)
}

run_modern_defi_gmm <- function(X, K_grid = 2:8) {
  Xs <- scale(as.matrix(X)); Xs[!is.finite(Xs)] <- 0
  n <- nrow(Xs); p <- ncol(Xs)
  dmat <- as.matrix(dist(Xs)); dsq <- dmat^2
  pos_d <- dmat[upper.tri(dmat)]; sig_base <- median(pos_d[pos_d > 0])
  W_ms <- build_ms_W_cpp(dsq, sig_base, sig_mult = 0.8, ms_ratio = 0.5, diag_val = 1.0)
  W2_ms <- W_ms^2
  Hg <- log2((n^2) / max(sum(W2_ms), 1e-15))
  W_lap <- W_ms; diag(W_lap) <- 0
  deg <- rowSums(W_lap); V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
  y_anchor <- build_obs_anchor_Y(Xs, seed = 23L)
  w <- list(a1 = 1.0, a2 = 0.35, b = 0.25, c_N = 0.16, c_P = 0.04, g_bal = 2.0, g_frag = 2.0, eta = 0.50)

  best_val <- Inf; best_cls <- NULL; best_K <- NA_integer_
  for (K in K_grid) {
    fit <- tryCatch(Mclust(Xs, G = K, verbose = FALSE), error = function(e) NULL)
    if (is.null(fit)) next
    cls <- as.integer(fit$classification)
    if (length(unique(cls)) < K || min(table(cls)) < 2L) next
    sn <- eval_hard_defi_sn_components_cpp(W2_ms, cls, Hg, H0 = 1.65,
                                           n_min = 5L, tau_floor = 0.50, use_scale_norm = TRUE)
    rc <- eval_renyi2_cut_and_ncut_cpp(W_lap, deg, V_tot, S_tot, cls)
    mi <- calc_mi(cls, y_anchor)
    val <- w$a1 * (sn$dH_sn / n) + w$a2 * sn$H_N - w$b * mi +
           (w$c_N * K + w$c_P * K * (log(max(p, 2)) / log(max(n, 2)))) +
           w$g_bal * sn$om_floor + w$g_frag * sn$om_frag + w$eta * rc$omega_graph
    if (is.finite(val) && val < best_val) {
      best_val <- val; best_cls <- cls; best_K <- K
    }
  }
  list(cls = best_cls, K = best_K, val = best_val)
}

data(Atom, package = "FCPS")
data(Chainlink, package = "FCPS")
data(Target, package = "FCPS")

# Native Euclidean coordinates for FCPS physical manifolds; unit-variance standardized Iris
s3b_specs <- list(
  Atom      = list(X = as.matrix(Atom$Data),         y = Atom$Cls,                 K = 2L),
  Chainlink = list(X = as.matrix(Chainlink$Data),    y = Chainlink$Cls,            K = 2L),
  Target    = list(X = as.matrix(Target$Data),       y = Target$Cls,               K = 6L),
  Iris      = list(X = scale(as.matrix(iris[,1:4])), y = as.integer(iris$Species), K = 3L)
)

rows_3b <- list()
for (nm in names(s3b_specs)) {
  sp <- s3b_specs[[nm]]
  X_raw <- sp$X; y <- sp$y; K <- sp$K
  # Select intrinsic dimension m* via Modern DEFI-DR (for P<=3, floor(P/2)<2 defaults to m*=2)
  R_data <- cor(X_raw); R_data[!is.finite(R_data)] <- 0; diag(R_data) <- 1
  eig_R <- eigen(R_data, symmetric = TRUE)
  iso <- build_geodesic_gram(X_raw, k_neighbors = 10L)
  precomp <- list(data_centered = scale(X_raw, TRUE, FALSE), R_data = R_data,
                  eig_vals = eig_R$values, eig_vecs = eig_R$vectors,
                  d_geo = iso$d_geo, eig_b = iso$eig_b, vals_pos = iso$vals_pos)
  defi_iso <- run_modern_defi_dr(X_raw, precomp, seed = 23L)
  m_star <- defi_iso$m
  Z_iso <- defi_iso$scores

  eval_pair <- function(alg_name, raw_cls, iso_cls, raw_K = K, iso_K = K) {
    ari_r <- adjustedRandIndex(raw_cls, y)
    ari_i <- adjustedRandIndex(iso_cls, y)
    nmi_i <- calc_nmi(iso_cls, y)
    data.frame(
      Dataset = nm, N = nrow(X_raw), P = ncol(X_raw), True_K = K, m_star = m_star,
      Algorithm = alg_name, Raw_K = raw_K, Iso_K = iso_K,
      Raw_ARI = ari_r, Iso_ARI = ari_i, Delta_ARI = ari_i - ari_r, Iso_NMI = nmi_i,
      stringsAsFactors = FALSE
    )
  }

  set.seed(23)
  km_r <- kmeans(X_raw, centers = K, nstart = 25)$cluster
  km_i <- kmeans(Z_iso, centers = K, nstart = 25)$cluster
  hw_r <- cutree(hclust(dist(X_raw), "ward.D2"), k = K)
  hw_i <- cutree(hclust(dist(Z_iso), "ward.D2"), k = K)
  hc_r <- cutree(hclust(dist(X_raw), "complete"), k = K)
  hc_i <- cutree(hclust(dist(Z_iso), "complete"), k = K)
  gm_r <- Mclust(X_raw, G = K, verbose = FALSE)$classification
  gm_i <- Mclust(Z_iso, G = K, verbose = FALSE)$classification
  dhc_r <- run_modern_defi_hc(X_raw)
  dhc_i <- run_modern_defi_hc(Z_iso)
  dgmm_r <- run_modern_defi_gmm(X_raw)
  dgmm_i <- run_modern_defi_gmm(Z_iso)

  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("K-Means (fixed K)",      km_r, km_i)
  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("HC Ward.D2 (fixed K)",   hw_r, hw_i)
  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("HC Complete (fixed K)",  hc_r, hc_i)
  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("GMM (fixed K)",          gm_r, gm_i)
  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("DEFI-HC (unsupervised)", dhc_r$cls, dhc_i$cls, dhc_r$K, dhc_i$K)
  rows_3b[[length(rows_3b) + 1L]] <- eval_pair("DEFI-GMM (unsupervised)",dgmm_r$cls, dgmm_i$cls, dgmm_r$K, dgmm_i$K)
}

df_3b <- bind_rows(rows_3b)
write.csv(df_3b, file.path(out_data_dir, "study3b_manifold_unfolding.csv"), row.names = FALSE)

print(as.data.frame(df_3b %>% mutate(across(c(Raw_ARI, Iso_ARI, Delta_ARI, Iso_NMI), ~round(., 3)))), row.names = FALSE)
cat("\nDone! All Study 3a & 3b CSVs written to:", out_data_dir, "\n")
