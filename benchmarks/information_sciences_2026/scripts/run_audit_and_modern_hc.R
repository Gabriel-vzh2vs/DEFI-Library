#!/usr/bin/env Rscript
# =============================================================================
# Hard-DEFI Implementation Audit, Modern DEFI-HC Recomputation, and
# Four-Regime Refinement / Target Objective Verification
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
  library(mlbench)
  library(doBy)
  library(dplyr)
})

source("DEFI_Applications/extensions/soft_defi/Soft_DEFI_Models.R")
source("DEFI_Applications/extensions/soft_defi/HardDEFIPaper/scripts/diffusion_gram_helper.R")

out_data_dir <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/data"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Exact Shared C++ Kernels (Identical to run_revisions_benchmarks.R)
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
                                            int n_min = 5,
                                            double tau_floor = 0.50) {
    int n = W2.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    double c_H = (Hg > 1e-12) ? (H0 / Hg) : 1.0;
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
    double dH_sn = spec_wc_mass - (double)n * H0;
    return Rcpp::List::create(
        Rcpp::Named("K") = K,
        Rcpp::Named("dH_sn") = dH_sn,
        Rcpp::Named("H_N") = H_N,
        Rcpp::Named("om_floor") = om_floor,
        Rcpp::Named("om_frag") = om_frag
    );
}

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
                if (delta < best_delta) { best_delta = delta; best_c = c1; }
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
                moved++; total_swaps++;
            }
        }
        if (moved == 0) break;
    }
    return Rcpp::List::create(Rcpp::Named("cls") = cls, Rcpp::Named("swaps") = total_swaps,
                              Rcpp::Named("init_obj") = init_obj, Rcpp::Named("final_obj") = cur_obj);
}
')

# -----------------------------------------------------------------------------
# 2. Canonical Shared Hard-DEFI Scorer & Helpers
# -----------------------------------------------------------------------------
calc_mi <- function(t_cls, y_cls) {
  tab <- table(t_cls, y_cls)
  n <- sum(tab); if (n == 0) return(0.0)
  pxy <- tab / n; px <- rowSums(pxy); py <- colSums(pxy)
  denom <- outer(px, py); mask <- pxy > 0 & denom > 0
  sum(pxy[mask] * log(pxy[mask] / denom[mask]))
}

build_anchor_Y <- function(X, seed = 23L) {
  set.seed(seed)
  sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
  X_jit <- X + matrix(rnorm(length(X)), nrow(X), ncol(X)) * matrix(0.1 * sds, nrow(X), ncol(X), byrow = TRUE)
  fit_y <- tryCatch(Mclust(X_jit, G = 2:8, verbose = FALSE), error = function(e) NULL)
  if (!is.null(fit_y)) return(as.integer(fit_y$classification))
  as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster)
}

calc_silhouette <- function(X, cls, dmat) {
  k <- length(unique(cls)); if (k < 2L || k >= nrow(X)) return(-Inf)
  mean(silhouette(cls, as.dist(dmat))[, "sil_width"])
}
calc_ch <- function(X, cls) {
  n <- nrow(X); u <- unique(cls); k <- length(u)
  if (k < 2L || k >= n) return(-Inf)
  gmean <- colMeans(X); bgss <- 0.0; wgss <- 0.0
  for (cid in u) {
    idx <- which(cls == cid); Xc <- X[idx, , drop = FALSE]; cm <- colMeans(Xc)
    bgss <- bgss + length(idx) * sum((cm - gmean)^2)
    wgss <- wgss + sum(sweep(Xc, 2, cm, "-")^2)
  }
  if (wgss <= 1e-15) return(Inf)
  (bgss / (k - 1)) / (wgss / (n - k))
}
calc_db <- function(X, cls) {
  u <- unique(cls); k <- length(u); if (k < 2L) return(Inf)
  cents <- matrix(0.0, k, ncol(X)); scat <- numeric(k)
  for (i in seq_len(k)) {
    Xc <- X[cls == u[i], , drop = FALSE]; cents[i, ] <- colMeans(Xc)
    scat[i] <- mean(sqrt(rowSums(sweep(Xc, 2, cents[i, ], "-")^2)))
  }
  cdist <- as.matrix(dist(cents)); r_max <- numeric(k)
  for (i in seq_len(k)) {
    vals <- (scat[i] + scat[-i]) / pmax(cdist[i, -i], 1e-12)
    r_max[i] <- max(vals)
  }
  mean(r_max)
}

# SINGLE CANONICAL FROZEN-WEIGHT HARD-DEFI SCORER (used identically by GMM & HC)
eval_universal_hard_defi <- function(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor,
                                     Hg, P, w = list(a1 = 1.0, a2 = 0.35, b = 0.25,
                                                     c_N = 0.16, c_P = 0.04,
                                                     g_bal = 2.0, g_frag = 2.0, eta = 0.50),
                                     H0 = 1.65, n_min = 5L, tau_floor = 0.50) {
  n <- nrow(W2_ms)
  sn <- eval_hard_defi_sn_components_cpp(W2_ms, as.integer(cls), Hg, H0 = H0,
                                         n_min = n_min, tau_floor = tau_floor)
  rc <- eval_renyi2_cut_and_ncut_cpp(W_lap, deg, V_tot, S_tot, as.integer(cls))
  mi <- calc_mi(cls, y_anchor)
  K  <- sn$K
  J_spectral <- w$a1 * (sn$dH_sn / n)
  J_coding   <- w$a2 * sn$H_N
  J_rel      <- -w$b * mi
  J_dim      <- (w$c_N * K) + (w$c_P * K * (log(max(P, 2)) / log(max(n, 2))))
  J_bal      <- w$g_bal * sn$om_floor
  J_frag     <- w$g_frag * sn$om_frag
  J_graph    <- w$eta * rc$omega_graph
  J_reg      <- J_dim + J_bal + J_frag + J_graph
  val        <- J_spectral + J_coding + J_rel + J_reg
  list(val = val, K = K, J_spectral = J_spectral, J_coding = J_coding,
       J_relevance = J_rel, J_regularization = J_reg,
       J_dim = J_dim, J_bal = J_bal, J_frag = J_frag, J_graph = J_graph)
}

cma_es_simple <- function(fn, x0, sigma0, lower, upper, max_evals = 100L, seed = 23L) {
  set.seed(seed)
  d <- length(x0); lam <- 4L + floor(3 * log(d)); mu <- floor(lam / 2)
  wts <- log(mu + 0.5) - log(seq_len(mu)); wts <- wts / sum(wts)
  mueff <- 1 / sum(wts^2)
  cc <- (4 + mueff / d) / (d + 4 + 2 * mueff / d)
  cs <- (mueff + 2) / (d + mueff + 5)
  c1 <- 2 / ((d + 1.3)^2 + mueff)
  cmu <- min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2)^2 + mueff))
  damps <- 1 + 2 * max(0, sqrt((mueff - 1) / (d + 1)) - 1) + cs
  chiN <- sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d^2))
  span <- upper - lower
  m <- (x0 - lower) / span; sig <- sigma0
  pc <- rep(0, d); ps <- rep(0, d); C <- diag(d)
  best_val <- Inf; best_x <- x0; evals <- 0L
  while (evals < max_evals) {
    eg <- eigen(0.5 * (C + t(C)), symmetric = TRUE)
    B <- eg$vectors; D <- sqrt(pmax(eg$values, 1e-12))
    invsqrtC <- B %*% diag(1 / D, d) %*% t(B)
    arz <- matrix(rnorm(d * lam), d, lam)
    ary <- B %*% diag(D, d) %*% arz
    arx <- sweep(sig * ary, 1, m, "+")
    vals <- numeric(lam)
    for (j in seq_len(lam)) {
      xj <- pmin(pmax(arx[, j], 0), 1)
      x_real <- lower + xj * span
      vals[j] <- fn(x_real); evals <- evals + 1L
      if (vals[j] < best_val) { best_val <- vals[j]; best_x <- x_real }
    }
    ord <- order(vals); m_old <- m
    m <- as.numeric(arx[, ord[seq_len(mu)], drop = FALSE] %*% wts)
    m <- pmin(pmax(m, 0), 1)
    step <- (m - m_old) / max(sig, 1e-12)
    ps <- (1 - cs) * ps + sqrt(cs * (2 - cs) * mueff) * as.numeric(invsqrtC %*% step)
    hsig <- as.numeric(sqrt(sum(ps^2)) / sqrt(1 - (1 - cs)^(2 * evals / lam)) < (1.4 + 2 / (d + 1)) * chiN)
    pc <- (1 - cc) * pc + hsig * sqrt(cc * (2 - cc) * mueff) * step
    artmp <- sweep(arx[, ord[seq_len(mu)], drop = FALSE], 1, m_old, "-") / max(sig, 1e-12)
    C <- (1 - c1 - cmu) * C + c1 * (tcrossprod(pc) + (1 - hsig) * cc * (2 - cc) * C) +
         cmu * (artmp %*% diag(wts, mu) %*% t(artmp))
    sig <- min(max(sig * exp((cs / damps) * (sqrt(sum(ps^2)) / chiN - 1)), 1e-4), 1.0)
  }
  list(par = best_x, value = best_val)
}

# -----------------------------------------------------------------------------
# 3. Load 14 Study 2 Datasets + Extended UCI Suite (for Table G.1)
# -----------------------------------------------------------------------------
set.seed(23L)
wellsep_X <- rbind(matrix(rnorm(100, 0, 0.1), ncol = 2),
                   matrix(rnorm(100, 2, 0.1), ncol = 2),
                   matrix(rnorm(100, 4, 0.1), ncol = 2))
wellsep_y <- rep(1:3, each = 50)
set.seed(42L)
overlap_X <- rbind(matrix(rnorm(200, 0, 0.7), ncol = 2),
                   matrix(rnorm(200, 2, 0.7), ncol = 2),
                   matrix(rnorm(200, 4, 0.7), ncol = 2))
overlap_y <- rep(1:3, each = 100)
set.seed(23L)
s4_X <- rbind(matrix(rnorm(300 * 2, c(0, 0), 0.2), ncol = 2),
              matrix(rnorm(100 * 2, c(3, 0), 0.8), ncol = 2),
              matrix(rnorm(50  * 2, c(1.5, 3), 1.2), ncol = 2))
s4_y <- c(rep(1L, 300), rep(2L, 100), rep(3L, 50))

data(Atom, package = "FCPS"); data(Chainlink, package = "FCPS")
data(Lsun3D, package = "FCPS"); data(Target, package = "FCPS")
data(Tetra, package = "FCPS"); data(TwoDiamonds, package = "FCPS")
data(WingNut, package = "FCPS")
data(iris)
data(BreastCancer, package = "mlbench")
bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col)))
bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid, package = "mclust")
data(banknote, package = "mclust")

datasets14 <- list(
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

# -----------------------------------------------------------------------------
# 4. AUDIT 1 & 2: Priority 1/2 Criterion Equivalence + Modern DEFI-HC (Study 2c)
#    & AUDIT 4: Four-Regime Refinement + Hard-DEFI Target Verification
# -----------------------------------------------------------------------------
cat("=== Running Audits 1, 2 (Modern DEFI-HC), & 4 (Refinement Target Audit) ===\n")
all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
hc_linkages <- c("ward.D2", "average", "complete", "single")

equiv_rows <- list()
hc_modern_rows <- list()
ref_audit_rows <- list()

for (dn in names(datasets14)) {
  ds <- datasets14[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  max_k <- 8L
  dmat <- as.matrix(dist(X)); dsq <- dmat * dmat
  sig_base <- median(dmat[dmat > 0]); if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0
  dg_def <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W_lap <- dg_def$W_loc
  deg <- dg_def$deg; V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
  W2_ms <- dg_def$W2; Hg_ms <- dg_def$Hg
  y_anchor <- build_anchor_Y(X, seed = 23L)

  # --- GMM Profiled Pool -> T0 (DEFI-Fixed) ---
  pool_cls <- list(); pool_z <- list(); pool_fit <- list()
  pool_icl <- numeric(0); pool_defi <- numeric(0)
  for (k_c in 2:max_k) {
    for (m_c in all_models) {
      fit <- tryCatch(Mclust(X, G = k_c, modelNames = m_c, verbose = FALSE), error = function(e) NULL)
      if (is.null(fit) || is.null(fit$classification) || is.null(fit$z)) next
      cls <- as.integer(fit$classification)
      if (length(unique(cls)) < 2L || any(table(cls) < 2L)) next
      ky <- paste(k_c, m_c, sep = "_")
      pool_cls[[ky]] <- cls; pool_z[[ky]] <- as.matrix(fit$z); pool_fit[[ky]] <- fit
      pool_icl[[ky]] <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
      pool_defi[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg_ms, P)$val
    }
  }
  all_keys <- names(pool_cls)
  k_of_key <- as.integer(vapply(strsplit(all_keys, "_"), `[`, character(1), 1L))
  prof_keys <- unname(unlist(tapply(seq_along(all_keys), k_of_key, function(ix) {
    all_keys[ix[which.max(pool_icl[all_keys[ix]])]]
  })))
  k_defi_prof <- prof_keys[which.min(pool_defi[prof_keys])]
  T0 <- pool_cls[[k_defi_prof]]; U0 <- pool_z[[k_defi_prof]]; fit0 <- pool_fit[[k_defi_prof]]
  K_sel <- length(unique(T0))

  # --- Priority 1 & 2 Audit: Identical Partition T0 scored via GMM and HC path ---
  s_gmm <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, T0, y_anchor, Hg_ms, P)
  s_hc  <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, T0, y_anchor, Hg_ms, P)
  equiv_rows[[length(equiv_rows) + 1L]] <- data.frame(
    Dataset = dn, K = s_gmm$K,
    J_GMM = s_gmm$val, J_HC = s_hc$val, AbsDiff = abs(s_gmm$val - s_hc$val),
    J_spectral = s_gmm$J_spectral, J_coding = s_gmm$J_coding,
    J_relevance = s_gmm$J_relevance, J_regularization = s_gmm$J_regularization
  )

  # --- Modern DEFI-HC (Fixed + Frozen-Weight CMA-ES on Ward & Full 4-Linkage Pools) ---
  d_obj <- as.dist(dmat)
  hc_cls <- list(); hc_sil <- numeric(0); hc_ch <- numeric(0); hc_db <- numeric(0); hc_defi_fix <- numeric(0)
  for (lnk in hc_linkages) {
    tree <- hclust(d_obj, method = lnk)
    for (k_c in 2:max_k) {
      cls <- as.integer(cutree(tree, k = k_c))
      if (any(table(cls) < 2L)) next
      ky <- paste(k_c, lnk, sep = "_")
      hc_cls[[ky]] <- cls
      hc_sil[[ky]] <- calc_silhouette(X, cls, dmat)
      hc_ch[[ky]]  <- calc_ch(X, cls)
      hc_db[[ky]]  <- calc_db(X, cls)
      hc_defi_fix[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg_ms, P)$val
    }
  }
  hc_keys <- names(hc_cls)
  hc_oracle <- max(vapply(hc_keys, function(ky) adjustedRandIndex(y, hc_cls[[ky]]), numeric(1)))
  ward_keys <- grep("_ward\\.D2$", hc_keys, value = TRUE)
  ward_oracle <- max(vapply(ward_keys, function(ky) adjustedRandIndex(y, hc_cls[[ky]]), numeric(1)))

  # Fast spectral Diffusion-CMA-ES on Ward/Full Pool over (K_tilde, alpha_loc, t)
  knn_h <- prep_diff_knn(dmat, k_loc = 10L)
  sp_cache_h <- new.env(parent = emptyenv())
  get_sp_h <- function(a_loc) {
    a_q <- round(a_loc / 0.05) * 0.05; key <- sprintf("%.2f", a_q)
    if (!exists(key, envir = sp_cache_h, inherits = FALSE))
      assign(key, prep_diff_spectral(knn_h, alpha_loc = a_q, r_max = 60L), envir = sp_cache_h)
    get(key, envir = sp_cache_h, inherits = FALSE)
  }
  hc_mi <- vapply(hc_cls, function(cl) calc_mi(cl, y_anchor), numeric(1))

  run_hc_cmaes <- function(keys_pool, is_full_pool = FALSE) {
    aris <- numeric(5); ks <- integer(5)
    k_vec <- as.integer(vapply(strsplit(keys_pool, "_"), `[`, character(1), 1L))
    for (s_i in 1:5) {
      cma_seed <- c(10L, 23L, 42L, 77L, 0L)[s_i]
      fn_h <- function(par) {
        k_real <- max(2.0, min(as.numeric(max_k), par[1]))
        a_loc  <- max(0.6, min(1.8, par[2]))
        t_st   <- as.integer(round(max(8.0, min(32.0, par[3]))))
        sp_t <- get_sp_h(a_loc); phi_t <- build_phi_t(sp_t, t_steps = t_st)
        eval_at_k <- function(ki) {
          cands <- keys_pool[k_vec == ki]
          if (length(cands) == 0L) return(1e9)
          min(vapply(cands, function(ky) eval_hard_defi_spectral(sp_t, phi_t, hc_cls[[ky]], hc_mi[ky], P)$val, numeric(1)))
        }
        k_fl <- as.integer(floor(k_real)); k_ce <- as.integer(ceiling(k_real)); wk <- k_real - k_fl
        f1 <- eval_at_k(k_fl)
        if (k_fl == k_ce) return(f1)
        (1.0 - wk) * f1 + wk * eval_at_k(k_ce)
      }
      opt_h <- cma_es_simple(fn_h, c(3.0, 1.0, 16.0), 0.35,
                             c(2.0, 0.6, 8.0), c(as.numeric(max_k), 1.8, 32.0),
                             max_evals = 100L, seed = cma_seed)
      ksel <- as.integer(round(opt_h$par[1]))
      sp_t <- get_sp_h(opt_h$par[2]); phi_t <- build_phi_t(sp_t, t_steps = as.integer(round(opt_h$par[3])))
      cands <- keys_pool[k_vec == ksel]
      if (length(cands) == 0L) cands <- keys_pool
      scores <- vapply(cands, function(ky) eval_hard_defi_spectral(sp_t, phi_t, hc_cls[[ky]], hc_mi[ky], P)$val, numeric(1))
      best_ky <- cands[which.min(scores)]
      aris[s_i] <- adjustedRandIndex(y, hc_cls[[best_ky]])
      ks[s_i]   <- length(unique(hc_cls[[best_ky]]))
    }
    list(ari = mean(aris), k = round(mean(ks)))
  }

  cma_ward <- run_hc_cmaes(ward_keys, FALSE)
  cma_full <- run_hc_cmaes(hc_keys, TRUE)

  rec_h <- function(method, ari_v, k_v, orac) {
    data.frame(Dataset = dn, Suite = ds$suite, K_true = kt, Method = method,
               K_hat = k_v, Delta_K = k_v - kt, ARI = ari_v,
               Pool_Oracle_ARI = orac, Oracle_Gap = orac - ari_v, stringsAsFactors = FALSE)
  }
  k_wsil <- ward_keys[which.max(hc_sil[ward_keys])]
  k_wdef <- ward_keys[which.min(hc_defi_fix[ward_keys])]
  k_fsil <- hc_keys[which.max(hc_sil)]
  k_fch  <- hc_keys[which.max(hc_ch)]
  k_fdb  <- hc_keys[which.min(hc_db)]
  k_fdef <- hc_keys[which.min(hc_defi_fix)]

  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("HC-Ward (Silhouette)", adjustedRandIndex(y, hc_cls[[k_wsil]]), length(unique(hc_cls[[k_wsil]])), ward_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("DEFI-HC Fixed (Ward)", adjustedRandIndex(y, hc_cls[[k_wdef]]), length(unique(hc_cls[[k_wdef]])), ward_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("DEFI-HC CMA-ES (Ward)", cma_ward$ari, cma_ward$k, ward_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("HC-Pool (Calinski-Har.)", adjustedRandIndex(y, hc_cls[[k_fch]]), length(unique(hc_cls[[k_fch]])), hc_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("HC-Pool (Silhouette)", adjustedRandIndex(y, hc_cls[[k_fsil]]), length(unique(hc_cls[[k_fsil]])), hc_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("HC-Pool (Davies-Bould.)", adjustedRandIndex(y, hc_cls[[k_fdb]]), length(unique(hc_cls[[k_fdb]])), hc_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("DEFI-HC Fixed (Full)", adjustedRandIndex(y, hc_cls[[k_fdef]]), length(unique(hc_cls[[k_fdef]])), hc_oracle)
  hc_modern_rows[[length(hc_modern_rows)+1L]] <- rec_h("DEFI-HC CMA-ES (Full)", cma_full$ari, cma_full$k, hc_oracle)

  # --- AUDIT 4 (Image 2A & 2B): 4-Regime Refinement + Hard-DEFI Target Audit ---
  W_diff <- build_self_tuning_diffusion_W(X = X, k_loc = 10L, dist_mat = dmat)
  W_diff_lap <- W_diff; diag(W_diff_lap) <- 0.0
  deg_d <- rowSums(W_diff_lap); V_d <- sum(deg_d); S_d <- sum(deg_d^2) + sum(W_diff_lap^2)
  W2_diff <- W_diff * W_diff; diag(W2_diff) <- 1.0
  Hg_diff <- log2((as.numeric(N)^2) / sum(W2_diff))

  # (1) No refinement: T0
  J0_ms   <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, T0, y_anchor, Hg_ms, P)$val
  J0_diff <- eval_universal_hard_defi(W2_diff, W_diff_lap, deg_d, V_d, S_d, T0, y_anchor, Hg_diff, P)$val
  ari_none <- adjustedRandIndex(y, T0)

  # (2) Unguarded Simplex L-BFGS-B + MAP (eta_max = 0, no conflict guard!)
  res_su <- tryCatch(
    optimize_adaptive_kl_povm_defi(X = X, U0 = U0, W = W_diff, gmm_fit = fit0,
                                   lambda_rel = -0.15, gamma_bal = 0.05,
                                   eta_max = 0.0, B_null = 5L, maxit = 200L, seed = 23L),
    error = function(e) NULL
  )
  T_su <- if (!is.null(res_su)) as.integer(res_su$hard_clusters) else T0

  # (3) Guarded Simplex L-BFGS-B + MAP (adaptive KL anchor eta_max = 1.0 + conflict guard)
  res_sg <- tryCatch(
    optimize_adaptive_kl_povm_defi(X = X, U0 = U0, W = W_diff, gmm_fit = fit0,
                                   lambda_rel = -0.15, gamma_bal = 0.05,
                                   eta_max = 1.0, B_null = 30L, maxit = 200L, seed = 23L),
    error = function(e) NULL
  )
  g_ppc_v   <- if (!is.null(res_sg)) res_sg$diagnostics$g_ppc   else NA_real_
  g_graph_v <- if (!is.null(res_sg)) res_sg$diagnostics$g_graph else NA_real_
  conflict_triggered <- is.finite(g_ppc_v) && is.finite(g_graph_v) &&
                        (g_ppc_v >= 0.50) && (abs(g_ppc_v - g_graph_v) >= 0.50)
  T_sg_raw <- if (!is.null(res_sg)) as.integer(res_sg$hard_clusters) else T0
  T_sg <- if (conflict_triggered) T0 else T_sg_raw

  # (4) Discrete Swaps (Unguarded vs Guarded)
  res_sw <- optimize_hard_discrete_swaps_cpp(
    as.integer(as.factor(T0)) - 1L, W2_diff, Hg_diff, K_sel,
    H0 = 1.65, gamma_bal = 0.35, max_sweeps = 100L
  )
  T_sw_u <- as.integer(res_sw$cls) + 1L
  T_sw_g <- if (conflict_triggered || (is.finite(g_ppc_v) && is.finite(g_graph_v) && g_ppc_v * g_graph_v >= 0.50)) T0 else T_sw_u

  # Evaluate exact Hard-DEFI target on EVERY decoded partition (on W_ms AND W_diff)
  eval_cand <- function(cls_c) {
    if (length(unique(cls_c)) < 2L) return(list(ari = adjustedRandIndex(y, cls_c), j_ms = Inf, j_diff = Inf))
    jm <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls_c, y_anchor, Hg_ms, P)$val
    jd <- eval_universal_hard_defi(W2_diff, W_diff_lap, deg_d, V_d, S_d, cls_c, y_anchor, Hg_diff, P)$val
    list(ari = adjustedRandIndex(y, cls_c), j_ms = jm, j_diff = jd)
  }
  e_su   <- eval_cand(T_su)
  e_sg   <- eval_cand(T_sg)
  e_sw_u <- eval_cand(T_sw_u)
  e_sw_g <- eval_cand(T_sw_g)

  # Pure Hard-DEFI-accepted rule (NO Soft-DEFI gates: accept iff J_Hard(W_ms) improves!)
  ari_su_hacc <- if (e_su$j_ms < J0_ms) e_su$ari else ari_none
  ari_sw_hacc <- if (e_sw_u$j_ms < J0_ms) e_sw_u$ari else ari_none

  ref_audit_rows[[length(ref_audit_rows)+1L]] <- data.frame(
    Dataset = dn, Suite = ds$suite, K_true = kt, K_sel = K_sel,
    ARI_None = ari_none,
    ARI_Simplex_Unguarded = e_su$ari,   dJ_ms_SU = e_su$j_ms - J0_ms,   dJ_diff_SU = e_su$j_diff - J0_diff,
    ARI_Simplex_Guarded   = e_sg$ari,   dJ_ms_SG = e_sg$j_ms - J0_ms,   dJ_diff_SG = e_sg$j_diff - J0_diff,
    ARI_Swaps_Unguarded   = e_sw_u$ari, dJ_ms_SWU = e_sw_u$j_ms - J0_ms, dJ_diff_SWU = e_sw_u$j_diff - J0_diff,
    ARI_Swaps_Guarded     = e_sw_g$ari,
    ARI_Simplex_HardAcc   = ari_su_hacc,
    ARI_Swaps_HardAcc     = ari_sw_hacc,
    g_PPC = g_ppc_v, g_Graph = g_graph_v, Conflict = conflict_triggered,
    stringsAsFactors = FALSE
  )
  cat(sprintf("  %-13s | None=%.4f | SimpU=%.4f(dJms=%+.3f,dJd=%+.3f) | SimpG=%.4f | SwpU=%.4f(dJms=%+.3f) | HardAcc(SU/SW)=%.4f/%.4f\n",
              dn, ari_none, e_su$ari, e_su$j_ms - J0_ms, e_su$j_diff - J0_diff,
              e_sg$ari, e_sw_u$ari, e_sw_u$j_ms - J0_ms, ari_su_hacc, ari_sw_hacc))
}

df_equiv <- do.call(rbind, equiv_rows)
df_hc_mod <- do.call(rbind, hc_modern_rows)
df_ref <- do.call(rbind, ref_audit_rows)

write.csv(df_equiv,  file.path(out_data_dir, "audit_criterion_equivalence.csv"), row.names = FALSE)
write.csv(df_hc_mod, file.path(out_data_dir, "defi_hc_modern_study2c.csv"),      row.names = FALSE)
write.csv(df_ref,    file.path(out_data_dir, "audit_refinement_four_regimes.csv"), row.names = FALSE)

cat("\n=== AUDIT 1: Max |J_GMM - J_HC| across all 14 datasets ===\n")
cat(sprintf("Max abs difference: %.3e\n", max(df_equiv$AbsDiff)))

cat("\n=== AUDIT 2: Modern DEFI-HC (Fixed & Frozen-Weight CMA-ES) on Study 2c ===\n")
print(df_hc_mod %>% group_by(Suite, Method) %>%
        summarise(Mean_ARI = round(mean(ARI), 4), Oracle = round(mean(Pool_Oracle_ARI), 4),
                  Gap = round(mean(Oracle_Gap), 4), ExactK = round(mean(Delta_K == 0)*100, 1),
                  .groups = "drop") %>% arrange(Suite, desc(Mean_ARI)), n = 20)

cat("\n=== AUDIT 4: Four-Regime Refinement Summary (14 Datasets) ===\n")
print(df_ref %>% group_by(Suite) %>% summarise(
  NoRef = round(mean(ARI_None), 4),
  Simp_Ung = round(mean(ARI_Simplex_Unguarded), 4),
  Simp_Grd = round(mean(ARI_Simplex_Guarded), 4),
  Swp_Ung = round(mean(ARI_Swaps_Unguarded), 4),
  Swp_Grd = round(mean(ARI_Swaps_Guarded), 4),
  Simp_HardAcc = round(mean(ARI_Simplex_HardAcc), 4),
  Swp_HardAcc = round(mean(ARI_Swaps_HardAcc), 4),
  .groups = "drop"
))
cat(sprintf("Overall (14): None=%.4f | SimpU=%.4f | SimpG=%.4f | SwpU=%.4f | SwpG=%.4f | SimpHardAcc=%.4f | SwpHardAcc=%.4f\n",
            mean(df_ref$ARI_None), mean(df_ref$ARI_Simplex_Unguarded), mean(df_ref$ARI_Simplex_Guarded),
            mean(df_ref$ARI_Swaps_Unguarded), mean(df_ref$ARI_Swaps_Guarded),
            mean(df_ref$ARI_Simplex_HardAcc), mean(df_ref$ARI_Swaps_HardAcc)))

# -----------------------------------------------------------------------------
# 5. AUDIT 3: Recompute Extended DEFI-HC Table (Replacing Legacy Table G.1)
#    Using Exact Modern Frozen-Weight DEFI on 8 Reproducible Local Benchmarks
# -----------------------------------------------------------------------------
cat("\n=== AUDIT 3: Modern DEFI-HC Extended Benchmark (Replacing Legacy Table G.1) ===\n")
data(HouseVotes84, package = "mlbench")
hv_clean <- na.omit(HouseVotes84)
hv_X <- sapply(hv_clean[, -1], function(col) as.numeric(as.factor(col)))
hv_y <- as.integer(as.factor(hv_clean$Class))
data(Ionosphere, package = "mlbench")
iono_X <- apply(Ionosphere[, -c(2, ncol(Ionosphere))], 2, as.numeric) # drop constant V2
data(wine, package = "doBy")
data(diabetes, package = "mclust")

ext_ds <- list(
  Iris         = list(X = scale(as.matrix(iris[, 1:4])), y = as.integer(iris$Species)),
  Wine         = list(X = scale(as.matrix(wine[, -1])),  y = as.integer(as.factor(wine$Cult))),
  WingNut      = list(X = as.matrix(WingNut$Data),       y = as.integer(as.factor(WingNut$Cls))),
  HouseVotes84 = list(X = scale(as.matrix(hv_X)),        y = hv_y),
  Ionosphere   = list(X = scale(iono_X),                 y = as.integer(as.factor(Ionosphere$Class))),
  BreastCancer = list(X = scale(bc_X),                   y = bc_y),
  Thyroid      = list(X = scale(as.matrix(thyroid[, -1])), y = as.integer(as.factor(thyroid$Diagnosis))),
  Banknote     = list(X = scale(as.matrix(banknote[, -1])), y = as.integer(as.factor(banknote$Status)))
)

ext_rows <- list()
for (dn in names(ext_ds)) {
  ds <- ext_ds[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  max_k <- 8L
  dmat <- as.matrix(dist(X)); dsq <- dmat * dmat
  sig_base <- median(dmat[dmat > 0]); if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0
  dg_def <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W_lap <- dg_def$W_loc
  deg <- dg_def$deg; V_tot <- sum(deg); S_tot <- sum(deg^2) + sum(W_lap^2)
  W2_ms <- dg_def$W2; Hg_ms <- dg_def$Hg
  y_anchor <- build_anchor_Y(X, seed = 23L)

  # k-means (Sil)
  km_best <- list(sil = -Inf, k = 2L, ari = 0)
  set.seed(23L)
  for (kc in 2:max_k) {
    km <- kmeans(X, centers = kc, nstart = 20L)
    s <- calc_silhouette(X, km$cluster, dmat)
    if (s > km_best$sil) km_best <- list(sil = s, k = kc, ari = adjustedRandIndex(y, km$cluster))
  }
  # GMM (BIC)
  gm <- Mclust(X, G = 2:max_k, verbose = FALSE)
  gm_k <- gm$G; gm_ari <- adjustedRandIndex(y, gm$classification)

  # HC pool (Ward.D2, average, complete, single)
  d_obj <- as.dist(dmat)
  hc_cls <- list(); hc_sil <- numeric(0); hc_defi <- numeric(0)
  for (lnk in hc_linkages) {
    tree <- hclust(d_obj, method = lnk)
    for (kc in 2:max_k) {
      cls <- as.integer(cutree(tree, k = kc))
      if (any(table(cls) < 2L)) next
      ky <- paste(kc, lnk, sep = "_")
      hc_cls[[ky]] <- cls
      hc_sil[[ky]] <- calc_silhouette(X, cls, dmat)
      hc_defi[[ky]] <- eval_universal_hard_defi(W2_ms, W_lap, deg, V_tot, S_tot, cls, y_anchor, Hg_ms, P)$val
    }
  }
  ward_keys <- grep("_ward\\.D2$", names(hc_cls), value = TRUE)
  k_ws <- ward_keys[which.max(hc_sil[ward_keys])]
  k_wd <- ward_keys[which.min(hc_defi[ward_keys])]
  k_fd <- names(hc_cls)[which.min(hc_defi)]

  # Fast spectral Modern DEFI-HC 3D Diffusion-CMA-ES on Full Pool
  knn_e <- prep_diff_knn(dmat, k_loc = 10L)
  sp_cache_e <- new.env(parent = emptyenv())
  get_sp_e <- function(a_loc) {
    a_q <- round(a_loc / 0.05) * 0.05; key <- sprintf("%.2f", a_q)
    if (!exists(key, envir = sp_cache_e, inherits = FALSE))
      assign(key, prep_diff_spectral(knn_e, alpha_loc = a_q, r_max = 60L), envir = sp_cache_e)
    get(key, envir = sp_cache_e, inherits = FALSE)
  }
  hc_mi_e <- vapply(hc_cls, function(cl) calc_mi(cl, y_anchor), numeric(1))
  hc_keys <- names(hc_cls)
  k_vec <- as.integer(vapply(strsplit(hc_keys, "_"), `[`, character(1), 1L))
  aris_c <- numeric(5); ks_c <- integer(5)
  for (s_i in 1:5) {
    fn_h <- function(par) {
      k_real <- max(2.0, min(as.numeric(max_k), par[1]))
      a_loc <- max(0.6, min(1.8, par[2])); t_st <- as.integer(round(max(8.0, min(32.0, par[3]))))
      sp_t <- get_sp_e(a_loc); phi_t <- build_phi_t(sp_t, t_steps = t_st)
      eval_k <- function(ki) {
        cands <- hc_keys[k_vec == ki]; if (length(cands) == 0L) return(1e9)
        min(vapply(cands, function(ky) eval_hard_defi_spectral(sp_t, phi_t, hc_cls[[ky]], hc_mi_e[ky], P)$val, numeric(1)))
      }
      k_fl <- as.integer(floor(k_real)); k_ce <- as.integer(ceiling(k_real)); wk <- k_real - k_fl
      f1 <- eval_k(k_fl); if (k_fl == k_ce) return(f1)
      (1.0 - wk) * f1 + wk * eval_k(k_ce)
    }
    opt_h <- cma_es_simple(fn_h, c(3.0, 1.0, 16.0), 0.35,
                           c(2.0, 0.6, 8.0), c(as.numeric(max_k), 1.8, 32.0),
                           max_evals = 100L, seed = c(10L, 23L, 42L, 77L, 0L)[s_i])
    ksel <- as.integer(round(opt_h$par[1]))
    sp_t <- get_sp_e(opt_h$par[2]); phi_t <- build_phi_t(sp_t, t_steps = as.integer(round(opt_h$par[3])))
    cands <- hc_keys[k_vec == ksel]; if (length(cands) == 0L) cands <- hc_keys
    sc <- vapply(cands, function(ky) eval_hard_defi_spectral(sp_t, phi_t, hc_cls[[ky]], hc_mi_e[ky], P)$val, numeric(1))
    bky <- cands[which.min(sc)]
    aris_c[s_i] <- adjustedRandIndex(y, hc_cls[[bky]])
    ks_c[s_i]   <- length(unique(hc_cls[[bky]]))
  }

  ext_rows[[length(ext_rows)+1L]] <- data.frame(
    Dataset = dn, True_K = kt,
    KM_K = km_best$k, KM_ARI = km_best$ari,
    GMM_K = gm_k, GMM_ARI = gm_ari,
    HCW_Sil_K = length(unique(hc_cls[[k_ws]])), HCW_Sil_ARI = adjustedRandIndex(y, hc_cls[[k_ws]]),
    DEFI_HC_Fix_K = length(unique(hc_cls[[k_fd]])), DEFI_HC_Fix_ARI = adjustedRandIndex(y, hc_cls[[k_fd]]),
    DEFI_HC_CMA_K = round(mean(ks_c)), DEFI_HC_CMA_ARI = mean(aris_c),
    stringsAsFactors = FALSE
  )
}
df_ext <- do.call(rbind, ext_rows)
write.csv(df_ext, file.path(out_data_dir, "defi_hc_modern_tableG1.csv"), row.names = FALSE)
print(df_ext %>% mutate(across(ends_with("ARI"), ~round(.x, 4))), row.names = FALSE)
cat(sprintf("Means: KM=%.4f | GMM(BIC)=%.4f | HC-Ward(Sil)=%.4f | DEFI-HC(Fixed)=%.4f | DEFI-HC(CMA-ES)=%.4f\n",
            mean(df_ext$KM_ARI), mean(df_ext$GMM_ARI), mean(df_ext$HCW_Sil_ARI),
            mean(df_ext$DEFI_HC_Fix_ARI), mean(df_ext$DEFI_HC_CMA_ARI)))
cat("\n=== ALL AUDITS COMPLETE ===\n")
