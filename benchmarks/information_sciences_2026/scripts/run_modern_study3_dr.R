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
    "DEFI_Applications/extensions/cmaes_soft_vs_hard/Makevars",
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

out_data_dir <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/data"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Shared Modern Hard-DEFI C++ Kernels (Exact Match to Study 2)
# -----------------------------------------------------------------------------
Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>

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
# 4. Competitor Dimensionality Estimators (11 Fair, Principled Baselines)
# -----------------------------------------------------------------------------
# Helper: Kneedle / secant-line maximum-distance elbow detector on decreasing curve y(1..M)
detect_secant_elbow <- function(y_vals) {
  L <- length(y_vals)
  if (L <= 2L) return(1L)
  x_norm <- (seq_len(L) - 1) / (L - 1)
  y_span <- max(y_vals) - min(y_vals)
  if (!is.finite(y_span) || y_span <= 1e-12) return(1L)
  y_norm <- (y_vals - min(y_vals)) / y_span
  dx <- x_norm[L] - x_norm[1]
  dy <- y_norm[L] - y_norm[1]
  denom <- sqrt(dx^2 + dy^2)
  # Signed/unsigned perpendicular distance below the secant line (convex elbow)
  dists <- abs(dy * x_norm - dx * y_norm + x_norm[L] * y_norm[1] - y_norm[L] * x_norm[1]) / denom
  as.integer(which.max(dists))
}

# 1. Classical Isomap with Tenenbaum et al. (2000) residual-variance elbow (1 - R^2)
run_isomap_elbow <- function(X, precomp) {
  p <- ncol(X)
  M_iso <- min(20L, p - 1L)
  d_geo_vec <- precomp$d_geo[upper.tri(precomp$d_geo)]
  res_var <- numeric(M_iso)
  for (m in seq_len(M_iso)) {
    Z_m <- precomp$eig_b$vectors[, seq_len(m), drop = FALSE] %*%
      diag(sqrt(precomp$vals_pos[seq_len(m)]), m)
    d_z_vec <- as.matrix(dist(Z_m))[upper.tri(precomp$d_geo)]
    r_val <- suppressWarnings(cor(d_geo_vec, d_z_vec))
    res_var[m] <- if (is.finite(r_val)) max(0, 1 - r_val^2) else 1.0
  }
  m_sel <- detect_secant_elbow(res_var)
  m_sel <- max(1L, min(m_sel, p - 1L))
  Z <- precomp$eig_b$vectors[, seq_len(m_sel), drop = FALSE] %*%
    diag(sqrt(precomp$vals_pos[seq_len(m_sel)]), m_sel)
  list(m = m_sel, scores = Z)
}

# 2. Levina & Bickel (2004, NeurIPS) Maximum Likelihood Intrinsic Dimension Estimator
run_levina_bickel <- function(X, precomp, k = 10L) {
  n <- nrow(X); p <- ncol(X)
  dmat <- as.matrix(dist(X))
  k_use <- min(k, n - 1L)
  m_loc <- numeric(n)
  for (i in seq_len(n)) {
    ds <- sort(dmat[i, ])[-1]
    ds <- ds[ds > 1e-10]
    if (length(ds) < 3L) { m_loc[i] <- NA_real_; next }
    kk <- min(k_use, length(ds))
    tk <- ds[kk]
    ratios <- log(tk / ds[seq_len(kk - 1L)])
    denom <- mean(ratios)
    m_loc[i] <- if (is.finite(denom) && denom > 1e-8) 1.0 / denom else NA_real_
  }
  m_est <- round(mean(m_loc, na.rm = TRUE))
  if (!is.finite(m_est)) m_est <- 2L
  m_sel <- max(1L, min(as.integer(m_est), p - 1L))
  Z <- precomp$eig_b$vectors[, seq_len(m_sel), drop = FALSE] %*%
    diag(sqrt(precomp$vals_pos[seq_len(m_sel)]), m_sel)
  list(m = m_sel, scores = Z)
}

# 3. TwoNN (Facco et al., 2017, Scientific Reports) Nonlinear Manifold ID Estimator
run_twonn <- function(X, precomp, discard = 0.10) {
  n <- nrow(X); p <- ncol(X)
  dmat <- as.matrix(dist(X))
  mu <- numeric(n)
  for (i in seq_len(n)) {
    ds <- sort(dmat[i, ])[-1]
    ds <- ds[ds > 1e-10]
    mu[i] <- if (length(ds) >= 2L) ds[2] / ds[1] else NA_real_
  }
  mu <- sort(mu[is.finite(mu) & mu > 1.0])
  n_eff <- length(mu)
  if (n_eff < 5L) {
    m_sel <- min(2L, p - 1L)
  } else {
    n_keep <- max(5L, floor((1 - discard) * n_eff))
    mu_k <- mu[seq_len(n_keep)]
    F_emp <- seq_len(n_keep) / (n_eff + 1.0)
    x_v <- log(mu_k)
    y_v <- -log(1 - F_emp)
    d_est <- sum(x_v * y_v) / max(sum(x_v^2), 1e-12)
    m_sel <- max(1L, min(as.integer(round(d_est)), p - 1L))
  }
  Z <- precomp$eig_b$vectors[, seq_len(m_sel), drop = FALSE] %*%
    diag(sqrt(precomp$vals_pos[seq_len(m_sel)]), m_sel)
  list(m = m_sel, scores = Z)
}

# 4. Velicer's MAP (1976) Minimum Average Partial Correlation Test
run_velicer_map <- function(X, precomp) {
  p <- ncol(X)
  R <- precomp$R_data
  M_max <- min(20L, p - 1L)
  ev <- pmax(precomp$eig_vals, 0)
  U  <- precomp$eig_vecs
  map_vals <- rep(Inf, M_max)
  for (m in seq_len(M_max)) {
    A <- U[, seq_len(m), drop = FALSE] %*% diag(sqrt(ev[seq_len(m)]), m)
    C_res <- R - tcrossprod(A)
    d_res <- diag(C_res)
    if (any(d_res <= 1e-8)) next
    inv_sd <- 1 / sqrt(d_res)
    R_part <- (C_res * outer(inv_sd, inv_sd))
    diag(R_part) <- 0
    map_vals[m] <- sum(R_part^2) / (p * (p - 1))
  }
  m_sel <- if (any(is.finite(map_vals))) which.min(map_vals) else 1L
  list(m = max(1L, min(as.integer(m_sel), p - 1L)))
}

# 5. Bai & Ng (2002, Econometrica) IC_p1 Information Criterion
run_baing_icp1 <- function(X, precomp) {
  n <- nrow(X); p <- ncol(X)
  M_max <- min(20L, p - 1L)
  Xc <- precomp$data_centered
  U  <- precomp$eig_vecs
  g1 <- ((n + p) / (n * p)) * log((n * p) / (n + p))
  ic_vals <- numeric(M_max)
  for (m in seq_len(M_max)) {
    Vm <- U[, seq_len(m), drop = FALSE]
    res <- Xc - (Xc %*% Vm) %*% t(Vm)
    mse <- max(sum(res^2) / (n * p), 1e-10)
    ic_vals[m] <- log(mse) + m * g1
  }
  list(m = max(1L, min(as.integer(which.min(ic_vals)), p - 1L)))
}

# 6. Kaiser's Rule (eigenvalue > 1)
run_kaiser <- function(X, precomp) {
  m <- sum(precomp$eig_vals > 1.0)
  list(m = max(1L, min(as.integer(m), ncol(X) - 1L)))
}

# 7. Horn's Parallel Analysis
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

# 8. Sparse PCA (Jolliffe/Kaiser rule on sparse component variances)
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

# 9. Kernel PCA (RBF) with spectral-eigenvalue elbow detector (replacing flat 80% rule)
run_kernel_pca_elbow <- function(X, precomp, seed = 23L) {
  set.seed(seed)
  p <- ncol(X)
  max_f <- min(p, 20L)
  kpc <- tryCatch(kernlab::kpca(X, kernel = "rbfdot", features = max_f), error = function(e) NULL)
  if (!is.null(kpc) && length(kpc@eig) >= 2L) {
    ev <- pmax(kpc@eig, 0)
    m <- detect_secant_elbow(ev[seq_len(min(length(ev), p - 1L))])
    m <- max(1L, min(as.integer(m), p - 1L))
    sc <- kernlab::rotated(kpc)
    if (!is.null(sc) && ncol(sc) >= m) return(list(m = m, scores = sc[, seq_len(m), drop = FALSE]))
    return(list(m = m))
  }
  list(m = 1L)
}

# 10. TEFI.vn (Exploratory Graph Analysis / EGAnet)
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

# 11. Variational Autoencoder (ELBO KL-collapse)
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

# -----------------------------------------------------------------------------
# Three Physical / Engineering Nonlinear Manifolds (Exact DOF m* in {3, 4})
# -----------------------------------------------------------------------------
# 1. PoseIllum_3DOF (m* = 3, P = 16): 4x4 visual sensor grid observing a 2D
#    Gaussian stimulus parameterized by exact (x-pos, y-pos, illumination),
#    directly modeled on Tenenbaum et al. (2000) Isomap vision-pose manifolds.
make_pose_illum_3dof <- function(n = 400L, noise = 0.05, seed = 601L) {
  set.seed(seed)
  ux <- runif(n, -1.0, 1.0)
  uy <- runif(n, -1.0, 1.0)
  us <- runif(n, 0.6, 1.4)
  grid_pts <- expand.grid(gx = c(-1.2, -0.4, 0.4, 1.2), gy = c(-1.2, -0.4, 0.4, 1.2))
  w <- 0.85
  X <- matrix(0, n, nrow(grid_pts))
  for (j in seq_len(nrow(grid_pts))) {
    d2 <- (grid_pts$gx[j] - ux)^2 + (grid_pts$gy[j] - uy)^2
    X[, j] <- us * exp(-d2 / (2 * w^2)) + rnorm(n, sd = noise)
  }
  scale(X)
}

# 2. Kinematics_3DOF (m* = 3, P = 18): 3-link spatial articulated robotic arm
#    driven by 3 independent joint angles (base yaw, shoulder pitch, elbow pitch),
#    observed via 3D link-tip positions & 3D link tangent vectors in a fixed
#    3D camera frame (3 links x 6 physical channels = 18 sensors).
make_kinematics_3dof <- function(n = 400L, noise = 0.05, seed = 602L) {
  set.seed(seed)
  th1 <- runif(n, -pi / 2, pi / 2)
  th2 <- runif(n, -pi / 3, pi / 3)
  th3 <- runif(n, -pi / 3, pi / 3)
  # Unit link vectors in world frame
  t1 <- cbind(cos(th1), sin(th1), rep(0.25, n))
  t2 <- cbind(cos(th1) * cos(th2), sin(th1) * cos(th2), sin(th2))
  t3 <- cbind(cos(th1) * cos(th2 + th3), sin(th1) * cos(th2 + th3), sin(th2 + th3))
  # Link tip positions
  p1 <- t1
  p2 <- p1 + t2
  p3 <- p2 + t3
  # Fixed orthogonal 3D camera frame rotation so all 3 axes carry motion
  R_cam <- qr.Q(qr(matrix(c(0.8, -0.4, 0.45, 0.5, 0.75, -0.42, -0.32, 0.52, 0.79), 3, 3)))
  X_raw <- cbind(p1 %*% R_cam, p2 %*% R_cam, p3 %*% R_cam,
                 t1 %*% R_cam, t2 %*% R_cam, t3 %*% R_cam)
  X <- X_raw + matrix(rnorm(n * ncol(X_raw), sd = noise), n, ncol(X_raw))
  scale(X)
}

# 3. CoupledOsc_4DOF (m* = 4, P = 20): 4-DOF nonlinearly coupled multi-sensor
#    oscillator array (4 independent physical modes observed across 20 smooth
#    harmonic/saturating sensor channels with moderate cross-mode coupling).
make_coupled_osc_4dof <- function(n = 400L, p = 20L, noise = 0.12, seed = 603L) {
  set.seed(seed)
  Phi <- matrix(runif(n * 4L, -pi / 2, pi / 2), n, 4L)
  X <- matrix(0, n, p)
  for (j in seq_len(p)) {
    k1 <- ((j - 1L) %% 4L) + 1L
    k2 <- (k1 %% 4L) + 1L
    phase <- 0.25 * floor((j - 1L) / 4L)
    X[, j] <- sin(Phi[, k1] + phase) + 0.30 * cos(Phi[, k1] - phase) +
      0.20 * tanh(Phi[, k2]) + rnorm(n, sd = noise)
  }
  scale(X)
}

# Load genuine local real-world UCI datasets from installed R packages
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

study3a_datasets <- list(
  # Tier A: Controlled Ground-Truth Linear, Nonlinear, High-Corr, & 2D Geometric Surfaces (16 datasets, exact m*)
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
  # Tier B1: Physical & Engineering Nonlinear Manifolds with Exact Degrees of Freedom (3 datasets)
  "PoseIllum_3DOF"      = list(X = make_pose_illum_3dof(400, 0.05, 601),                     m = 3L,  tier = "PhysicalManifold", src = "Vision 3-DOF pose/illum"),
  "Kinematics_3DOF"     = list(X = make_kinematics_3dof(400, 0.05, 602),                     m = 3L,  tier = "PhysicalManifold", src = "Robotics 3-DOF arm"),
  "CoupledOsc_4DOF"     = list(X = make_coupled_osc_4dof(400, 20, 0.12, 603),                m = 4L,  tier = "PhysicalManifold", src = "4-DOF oscillator array"),
  # Tier B2: Genuine Real-World UCI Benchmarks (7 datasets, unsupervised fidelity/parsimony only)
  "Iris"                = list(X = prep_real(iris[, 1:4]),                                   m = NA_integer_, tier = "UCI_Real", src = "datasets (real UCI)"),
  "Wine"                = list(X = prep_real(wine[, -1]),                                    m = NA_integer_, tier = "UCI_Real", src = "doBy (real UCI)"),
  "Vehicle"             = list(X = prep_real(Vehicle[, -19]),                                m = NA_integer_, tier = "UCI_Real", src = "mlbench (real UCI)"),
  "WDBC"                = list(X = prep_real(wdbc[, -c(1, 2)]),                              m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Banknote"            = list(X = prep_real(banknote[, -1]),                                m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Thyroid"             = list(X = prep_real(thyroid[, -1]),                                 m = NA_integer_, tier = "UCI_Real", src = "mclust (real UCI)"),
  "Glass"               = list(X = prep_real(Glass[, -10]),                                  m = NA_integer_, tier = "UCI_Real", src = "mlbench (real UCI)")
)

cat(sprintf("=== RUNNING STUDY 3a (%d DATASETS x 12 FAIR METHODS) ===\n", length(study3a_datasets)))

methods_list <- list(
  "DEFI-DR"           = function(X, pr) run_modern_defi_dr(X, pr, seed = 23L),
  "Isomap (Elbow)"    = function(X, pr) run_isomap_elbow(X, pr),
  "Levina-Bickel MLE" = function(X, pr) run_levina_bickel(X, pr, k = 10L),
  "TwoNN"             = function(X, pr) run_twonn(X, pr, discard = 0.10),
  "TEFI.vn"           = function(X, pr) run_tefi_ega(X, pr, seed = 23L),
  "Parallel Analysis" = function(X, pr) run_parallel(X, pr, n_sim = 200L, seed = 23L),
  "Velicer MAP"       = function(X, pr) run_velicer_map(X, pr),
  "Bai-Ng ICp1"       = function(X, pr) run_baing_icp1(X, pr),
  "Kaiser"            = function(X, pr) run_kaiser(X, pr),
  "Kernel PCA (Elbow)"= function(X, pr) run_kernel_pca_elbow(X, pr, seed = 23L),
  "Sparse PCA"        = function(X, pr) run_sparse_pca(X, pr, seed = 23L),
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

cat("\n=== STUDY 3a SUMMARY: 19 REFERENCE DATASETS (13 LATENT-FACTOR + 6 NONLINEAR GEOMETRIC/PHYSICAL MANIFOLDS) ===\n")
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
  dg <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W2_ms <- dg$W2; Hg <- dg$Hg
  W_lap <- dg$W_loc; deg <- dg$deg; V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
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
  dmat <- as.matrix(dist(Xs))
  dg <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W2_ms <- dg$W2; Hg <- dg$Hg
  W_lap <- dg$W_loc; deg <- dg$deg; V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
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

# Construct 3 lifted 12D nonlinear manifold clustering benchmarks where DEFI-DR
# actively selects m* = 2 from m in {2..6} (instead of P <= 3 default fallback)
lift_2d_to_12d <- function(Z2, noise = 0.12, seed = 23L) {
  set.seed(seed)
  Z2s <- scale(as.matrix(Z2))
  n <- nrow(Z2s)
  X12 <- matrix(0, n, 12L)
  for (j in 1:6)  X12[, j] <- Z2s[, 1] + rnorm(n, sd = noise)
  for (j in 7:12) X12[, j] <- Z2s[, 2] + rnorm(n, sd = noise)
  X12
}

set.seed(23L)
t1_m <- runif(200, 0, pi); t2_m <- runif(200, 0, pi)
tm_2d <- rbind(
  cbind(cos(t1_m), sin(t1_m)) + matrix(rnorm(400, 0, 0.08), 200, 2),
  cbind(1 - cos(t2_m), 0.5 - sin(t2_m)) + matrix(rnorm(400, 0, 0.08), 200, 2)
)
tm_y <- rep(1:2, each = 200L)

set.seed(23L)
th1_c <- runif(200, 0, 2 * pi); r1_c <- rnorm(200, 1.0, 0.12)
th2_c <- runif(200, 0, 2 * pi); r2_c <- rnorm(200, 3.0, 0.18)
cc_2d <- rbind(
  cbind(r1_c * cos(th1_c), r1_c * sin(th1_c)),
  cbind(r2_c * cos(th2_c), r2_c * sin(th2_c))
)
cc_y <- rep(1:2, each = 200L)

# Lifted 3D Chainlink into 12D (4 noisy sensors per coordinate)
set.seed(23L)
cl_3d <- scale(as.matrix(Chainlink$Data))
cl_12d <- cbind(
  matrix(rep(cl_3d[, 1], 4), ncol = 4),
  matrix(rep(cl_3d[, 2], 4), ncol = 4),
  matrix(rep(cl_3d[, 3], 4), ncol = 4)
) + matrix(rnorm(nrow(cl_3d) * 12L, sd = 0.08), nrow(cl_3d), 12L)

# Native Euclidean coordinates for FCPS physical manifolds; unit-variance standardized Iris
s3b_specs <- list(
  Atom          = list(X = as.matrix(Atom$Data),         y = Atom$Cls,                 K = 2L),
  Chainlink     = list(X = as.matrix(Chainlink$Data),    y = Chainlink$Cls,            K = 2L),
  Target        = list(X = as.matrix(Target$Data),       y = Target$Cls,               K = 6L),
  Iris          = list(X = scale(as.matrix(iris[,1:4])), y = as.integer(iris$Species), K = 3L),
  TwoMoons_12D  = list(X = lift_2d_to_12d(tm_2d, 0.12, 101L), y = tm_y,                K = 2L),
  Circles_12D   = list(X = lift_2d_to_12d(cc_2d, 0.12, 102L), y = cc_y,                K = 2L),
  Chainlink_12D = list(X = cl_12d,                            y = Chainlink$Cls,       K = 2L)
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
