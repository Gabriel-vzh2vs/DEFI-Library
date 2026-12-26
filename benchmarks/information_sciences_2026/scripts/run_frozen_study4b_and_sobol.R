#!/usr/bin/env Rscript
# =============================================================================
# Script 3: Frozen-Weight Study 4b Optimizer/Homotopy Ablation,
#           True QMC Multi-Topology Sobol GSA around omega_0 (Figure G.1),
#           and Frozen-Weight 3D CMA-ES Homotopy Trajectory (Figure 2)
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
  library(FCPS)
  library(mlbench)
  library(sensitivity)
  library(randtoolbox)
  library(ggplot2)
  library(patchwork)
})

source(if (file.exists("scripts/diffusion_gram_helper.R")) "scripts/diffusion_gram_helper.R" else "helpers/diffusion_gram_helper.R")

Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>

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
            W(i, j) = v; W(j, i) = v;
        }
        W(j, j) = diag_val;
    }
    return W;
}

// [[Rcpp::export]]
Rcpp::NumericVector eval_defi_terms_cpp(const arma::mat& W2,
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

    arma::ivec idx_map(n);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < K; ++c)
            if (cls(i) == u(c)) { idx_map(i) = c; break; }

    arma::vec nc(K, arma::fill::zeros), T_c(K, arma::fill::zeros);
    arma::vec vol_c(K, arma::fill::zeros), cut_c(K, arma::fill::zeros);
    for (int i = 0; i < n; ++i) {
        int ci = idx_map(i);
        nc(ci) += 1.0; vol_c(ci) += deg(i); T_c(ci) += W2(i, i);
        for (int j = i + 1; j < n; ++j) {
            int cj = idx_map(j);
            if (ci == cj) T_c(ci) += 2.0 * W2(i, j);
            else { double w = W_lap(i, j); cut_c(ci) += w; cut_c(cj) += w; }
        }
    }
    double spec_wc_mass = 0.0, ncut_sum = 0.0;
    int n_frag = 0;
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
    return Rcpp::NumericVector::create(
        Rcpp::Named("K") = (double)K,
        Rcpp::Named("dH_sn") = (spec_wc_mass / (double)n) - H0,
        Rcpp::Named("H_N") = H_N,
        Rcpp::Named("om_floor") = (H_norm < tau_floor) ? std::pow(tau_floor - H_norm, 2) : 0.0,
        Rcpp::Named("om_frag") = (double)n_frag / (double)std::max(K, 1),
        Rcpp::Named("om_graph") = ncut_sum / (double)std::max(K, 1)
    );
}
')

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
  fit_y <- tryCatch(Mclust(X_jit, G = 2:8, verbose = FALSE), error = function(e) NULL)
  if (!is.null(fit_y)) return(as.integer(fit_y$classification))
  as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster)
}

# Load datasets
data(Atom, package="FCPS"); data(Chainlink, package="FCPS"); data(Hepta, package="FCPS"); data(Target, package="FCPS")
data(Tetra, package="FCPS"); data(TwoDiamonds, package="FCPS")
data(thyroid, package="mclust"); data(banknote, package="mclust")
set.seed(42L)
twodn_obj <- mlbench::mlbench.2dnormals(n = 600L, cl = 3L)
twodn_X <- as.matrix(twodn_obj$x); twodn_y <- as.integer(as.factor(twodn_obj$classes))

ds_list <- list(
  Hepta        = list(X=as.matrix(Hepta$Data),       y=as.integer(as.factor(Hepta$Cls))),
  TwoDiamonds  = list(X=as.matrix(TwoDiamonds$Data), y=as.integer(as.factor(TwoDiamonds$Cls))),
  Target       = list(X=as.matrix(Target$Data),      y=as.integer(as.factor(Target$Cls))),
  TwoDNormals  = list(X=twodn_X, y=twodn_y),
  Chainlink    = list(X=as.matrix(Chainlink$Data),   y=as.integer(as.factor(Chainlink$Cls))),
  Atom         = list(X=as.matrix(Atom$Data),        y=as.integer(as.factor(Atom$Cls))),
  Tetra        = list(X=as.matrix(Tetra$Data),       y=as.integer(as.factor(Tetra$Cls))),
  Thyroid      = list(X=scale(as.matrix(thyroid[,-1])),  y=as.integer(as.factor(thyroid$Diagnosis))),
  Banknote     = list(X=scale(as.matrix(banknote[,-1])), y=as.integer(as.factor(banknote$Status)))
)

all_models <- c("EII","VII","EEI","VEI","EVI","VVI","EEE","EVE","VEE","VVE","EEV","VEV","VVV")

pools <- list()
for (dn in names(ds_list)) {
  X <- ds_list[[dn]]$X; y <- ds_list[[dn]]$y; N <- nrow(X); P <- ncol(X)
  dmat <- as.matrix(dist(X)); dsq <- dmat * dmat
  sb <- median(dmat[dmat > 0])
  ya <- build_anchor_Y(X, seed = 23L)
  prof_cls <- list(); prof_bic <- numeric(0); prof_mi <- numeric(0)
  for (kk in 2:8) {
    best_icl <- -Inf; best_c <- NULL; best_b <- -Inf
    for (mc in all_models) {
      fit <- tryCatch(Mclust(X, G = kk, modelNames = mc, verbose = FALSE), error = function(e) NULL)
      if (is.null(fit) || is.null(fit$classification)) next
      cl <- as.integer(fit$classification)
      if (length(unique(cl)) < 2L || any(table(cl) < 2L)) next
      ic <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
      if (is.finite(ic) && ic > best_icl) {
        best_icl <- ic; best_c <- cl
        best_b <- if (is.finite(fit$bic)) as.numeric(fit$bic) else -Inf
      }
    }
    if (!is.null(best_c)) {
      prof_cls[[as.character(kk)]] <- best_c
      prof_bic[[as.character(kk)]] <- best_b
      prof_mi[[as.character(kk)]]  <- calc_mi_plugin(best_c, ya)
    }
  }
  pools[[dn]] <- list(X=X, y=y, N=N, P=P, dmat=dmat, dsq=dsq, sb=sb, ya=ya,
                      knn=prep_diff_knn(dmat, k_loc=10L), sp_cache=new.env(parent=emptyenv()),
                      prof_cls=prof_cls, prof_bic=prof_bic, prof_mi=prof_mi,
                      k_vals=as.integer(names(prof_cls)))
}

# =============================================================================
# PART A: Frozen-Weight Study 4b Optimizer & Homotopy Ablation (20 Seeds)
# =============================================================================
cat("=== PART A: Frozen-Weight Study 4b Optimizer & Homotopy Ablation (20 seeds) ===\n")
seeds_20 <- c(10L, 23L, 42L, 77L, 0L, 30L, 13L, 5L, 7L, 43L,
              12L, 40L, 100L, 1L, 3L, 19L, 2L, 4L, 99L, 21L)

get_pl_sp <- function(pl, a_loc) {
  a_q <- round(a_loc / 0.05) * 0.05; key <- sprintf("%.2f", a_q)
  if (!exists(key, envir = pl$sp_cache, inherits = FALSE))
    assign(key, prep_diff_spectral(pl$knn, alpha_loc = a_q, r_max = 60L), envir = pl$sp_cache)
  get(key, envir = pl$sp_cache, inherits = FALSE)
}

eval_frozen_geom <- function(pl, k_int, a_loc = 1.0, t_st = 16L) {
  cls <- pl$prof_cls[[as.character(k_int)]]
  if (is.null(cls)) return(1e9)
  sp_o <- get_pl_sp(pl, a_loc); phi_o <- build_phi_t(sp_o, t_st)
  eval_hard_defi_spectral(sp_o, phi_o, cls, pl$prof_mi[[as.character(k_int)]], pl$P)$val
}

run_3d_opt <- function(pl, mode = c("random", "cmaes_nosmooth", "cmaes_smooth"),
                       budget = 100L, seed = 42L, trace = FALSE) {
  mode <- match.arg(mode)
  set.seed(seed)
  k_min <- min(pl$k_vals); k_max <- max(pl$k_vals)
  lo <- c(k_min, 0.60, 8.0); hi <- c(k_max, 1.80, 32.0)

  eval_pt <- function(th, smooth_k = TRUE) {
    th <- pmin(pmax(th, lo), hi)
    kt <- th[1]; a_loc <- th[2]; t_st <- as.integer(round(th[3]))
    sp_o <- get_pl_sp(pl, a_loc); phi_o <- build_phi_t(sp_o, t_st)
    sc_k <- function(kk) {
      cl <- pl$prof_cls[[as.character(kk)]]
      if (is.null(cl)) return(1e9)
      eval_hard_defi_spectral(sp_o, phi_o, cl, pl$prof_mi[[as.character(kk)]], pl$P)$val
    }
    if (!smooth_k) {
      k_r <- max(k_min, min(k_max, as.integer(round(kt))))
      return(list(obj = sc_k(k_r), k_dec = k_r, obj_int = sc_k(k_r)))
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

  best_val <- Inf; best_k <- k_min
  if (mode == "random") {
    for (b in seq_len(budget)) {
      u <- runif(3)
      ev <- eval_pt(lo + u * (hi - lo), smooth_k = FALSE)
      if (ev$obj_int < best_val) { best_val <- ev$obj_int; best_k <- ev$k_dec }
    }
    return(list(K_hat = best_k, val = best_val, ARI = adjustedRandIndex(pl$prof_cls[[as.character(best_k)]], pl$y)))
  }

  smooth_flag <- (mode == "cmaes_smooth")
  d <- 3L; lam <- 8L; mu <- 4L
  wts <- log(mu + 0.5) - log(seq_len(mu)); wts <- wts / sum(wts)
  mu_eff <- 1 / sum(wts^2)
  cc <- (4 + mu_eff / d) / (d + 4 + 2 * mu_eff / d)
  cs <- (mu_eff + 2) / (d + mu_eff + 5)
  c1 <- 2 / ((d + 1.3)^2 + mu_eff)
  cmu <- min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((d + 2)^2 + mu_eff))
  damps <- 1 + 2 * max(0, sqrt((mu_eff - 1) / (d + 1)) - 1) + cs
  chiN <- sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d^2))

  m <- c(0.45, (1.00 - 0.60) / 1.20, (16.0 - 8.0) / 24.0); sigma <- 0.28
  C <- diag(d); pc <- rep(0, d); ps <- rep(0, d)
  n_gen <- as.integer(floor(budget / lam))
  hist_list <- list()
  for (g in seq_len(n_gen)) {
    eig <- eigen(0.5 * (C + t(C)), symmetric = TRUE)
    Dv <- sqrt(pmax(eig$values, 1e-12)); Bm <- eig$vectors
    inv_sqrt_C <- Bm %*% diag(1 / Dv, d) %*% t(Bm)
    Z <- matrix(rnorm(d * lam), d, lam); Y <- Bm %*% (Dv * Z)
    Xp <- matrix(0, d, lam); fvals <- numeric(lam); pts_phys <- matrix(0, lam, d)
    for (j in seq_len(lam)) {
      u <- pmin(pmax(m + sigma * Y[, j], 0), 1); Xp[, j] <- u
      th <- lo + u * (hi - lo); pts_phys[j, ] <- th
      ev <- eval_pt(th, smooth_k = smooth_flag)
      fvals[j] <- ev$obj
      if (ev$obj_int < best_val) { best_val <- ev$obj_int; best_k <- ev$k_dec }
    }
    if (trace) {
      hist_list[[g]] <- list(gen = g, mean_phys = lo + m * (hi - lo),
                             sigma = sigma, C = C, lo = lo, hi = hi,
                             pts = pts_phys, best_k = best_k, best_val = best_val)
    }
    ord <- order(fvals); m_old <- m
    m <- as.vector(Xp[, ord[seq_len(mu)], drop = FALSE] %*% wts)
    yw <- (m - m_old) / sigma
    ps <- (1 - cs) * ps + sqrt(cs * (2 - cs) * mu_eff) * as.vector(inv_sqrt_C %*% yw)
    hsig <- as.numeric(sqrt(sum(ps^2)) / sqrt(1 - (1 - cs)^(2 * g)) < (1.4 + 2 / (d + 1)) * chiN)
    pc <- (1 - cc) * pc + hsig * sqrt(cc * (2 - cc) * mu_eff) * yw
    art <- (Xp[, ord[seq_len(mu)], drop = FALSE] - m_old) / sigma
    C <- (1 - c1 - cmu) * C + c1 * (tcrossprod(pc) + (1 - hsig) * cc * (2 - cc) * C) +
         cmu * (art %*% diag(wts, mu) %*% t(art))
    sigma <- min(max(sigma * exp((cs / damps) * (sqrt(sum(ps^2)) / chiN - 1)), 1e-4), 1.0)
  }
  list(K_hat = best_k, val = best_val,
       ARI = adjustedRandIndex(pl$prof_cls[[as.character(best_k)]], pl$y),
       history = hist_list)
}

study4b_ds <- c("Hepta", "TwoDiamonds", "Target", "TwoDNormals", "Chainlink", "Atom", "Thyroid")
s4b_rows <- list()
for (dn in study4b_ds) {
  pl <- pools[[dn]]; kt <- length(unique(pl$y))
  k_bic <- pl$k_vals[which.max(pl$prof_bic)]
  ari_bic <- adjustedRandIndex(pl$prof_cls[[as.character(k_bic)]], pl$y)
  sc_fix <- vapply(pl$k_vals, function(kk) eval_frozen_geom(pl, kk, 1.00, 16L), numeric(1))
  k_fix <- pl$k_vals[which.min(sc_fix)]
  ari_fix <- adjustedRandIndex(pl$prof_cls[[as.character(k_fix)]], pl$y)

  res_rnd <- lapply(seeds_20, function(sd) run_3d_opt(pl, "random", 100L, sd))
  res_nos <- lapply(seeds_20, function(sd) run_3d_opt(pl, "cmaes_nosmooth", 100L, sd))
  res_ful <- lapply(seeds_20, function(sd) run_3d_opt(pl, "cmaes_smooth", 100L, sd))

  s4b_rows[[length(s4b_rows)+1]] <- data.frame(
    Dataset = dn, K_true = kt,
    BIC_ARI = ari_bic, DEFI_Fixed_ARI = ari_fix,
    Random_ARI = mean(vapply(res_rnd, `[[`, numeric(1), "ARI")),
    Random_SD  = sd(vapply(res_rnd, `[[`, numeric(1), "ARI")),
    Random_Obj = mean(vapply(res_rnd, `[[`, numeric(1), "val")),
    NoSmooth_ARI = mean(vapply(res_nos, `[[`, numeric(1), "ARI")),
    NoSmooth_SD  = sd(vapply(res_nos, `[[`, numeric(1), "ARI")),
    NoSmooth_Obj = mean(vapply(res_nos, `[[`, numeric(1), "val")),
    FullCMA_ARI = mean(vapply(res_ful, `[[`, numeric(1), "ARI")),
    FullCMA_SD  = sd(vapply(res_ful, `[[`, numeric(1), "ARI")),
    FullCMA_Obj = mean(vapply(res_ful, `[[`, numeric(1), "val")),
    stringsAsFactors = FALSE
  )
}
s4b_df <- do.call(rbind, s4b_rows)
write.csv(s4b_df, "data/study4b_frozen_optimizer_ablation.csv", row.names = FALSE)
for (i in seq_len(nrow(s4b_df))) {
  r <- s4b_df[i, ]
  cat(sprintf("%-12s | BIC=%.4f | Fix=%.4f | Rnd=%.4f±%.3f | NoS=%.4f±%.3f | Full=%.4f±%.3f\n",
      r$Dataset, r$BIC_ARI, r$DEFI_Fixed_ARI, r$Random_ARI, r$Random_SD,
      r$NoSmooth_ARI, r$NoSmooth_SD, r$FullCMA_ARI, r$FullCMA_SD))
}

# =============================================================================
# PART B: True Sobol QMC Multi-Topology Sensitivity Around Frozen omega_0
# =============================================================================
cat("\n=== PART B: True QMC Sobol GSA (randtoolbox::sobol, N_qmc = 1024, 9,216 evals/dataset) ===\n")
# Four non-degenerate topologies for Sobol variance decomposition + Banknote for plateau check
sobol_ds_all <- c("TwoDiamonds", "Tetra", "TwoDNormals", "Thyroid", "Banknote")
sobol_ds_var <- c("TwoDiamonds", "Tetra", "TwoDNormals", "Thyroid")

# Diffusion local scale grid alpha_loc in [0.60, 1.80] at t = 16
sig_grid <- seq(0.60, 1.80, by = 0.04)
sobol_cache <- list()
for (dn in sobol_ds_all) {
  pl <- pools[[dn]]
  n_s <- length(sig_grid); n_k <- length(pl$k_vals)
  dH_m <- matrix(0, n_s, n_k); HN_m <- matrix(0, n_s, n_k)
  fl_m <- matrix(0, n_s, n_k); fr_m <- matrix(0, n_s, n_k); gr_m <- matrix(0, n_s, n_k)
  mi_v <- numeric(n_k); ari_v <- numeric(n_k)
  for (ki in seq_len(n_k)) {
    kk <- pl$k_vals[ki]; cl <- pl$prof_cls[[as.character(kk)]]
    mi_v[ki]  <- pl$prof_mi[[as.character(kk)]]
    ari_v[ki] <- adjustedRandIndex(cl, pl$y)
  }
  for (si in seq_len(n_s)) {
    sp_o <- prep_diff_spectral(pl$knn, alpha_loc = sig_grid[si], r_max = 60L)
    phi_o <- build_phi_t(sp_o, 16L)
    for (ki in seq_len(n_k)) {
      cl <- pl$prof_cls[[as.character(pl$k_vals[ki])]]
      tr <- eval_hard_defi_spectral(sp_o, phi_o, cl, 0.0, pl$P)
      dH_m[si, ki] <- tr$dH_sn; HN_m[si, ki] <- tr$H_N
      fl_m[si, ki] <- tr$om_floor; fr_m[si, ki] <- tr$om_frag; gr_m[si, ki] <- tr$om_graph
    }
  }
  sobol_cache[[dn]] <- list(k_vals = pl$k_vals, N = pl$N, P = pl$P,
                            dH = dH_m, HN = HN_m, fl = fl_m, fr = fr_m, gr = gr_m,
                            mi = mi_v, ari = ari_v)
}

param_names <- c("a1", "a2", "b", "c_N", "eta", "alpha_loc", "g_bal")
param_def   <- c(1.00, 0.35, 0.25, 0.16, 0.50, 1.00, 2.00)
param_lo    <- c(0.40, 0.05, 0.00, 0.02, 0.10, 0.60, 0.50)
param_hi    <- c(1.60, 0.70, 0.50, 0.35, 1.00, 1.80, 3.50)

eval_sobol_matrix <- function(Xmat, sc) {
  m_rows <- nrow(Xmat)
  out_ari <- numeric(m_rows); out_k <- numeric(m_rows)
  log_ratio <- log(max(sc$P, 2)) / log(max(sc$N, 3))
  k_v <- sc$k_vals
  for (i in seq_len(m_rows)) {
    a1 <- Xmat[i, 1]; a2 <- Xmat[i, 2]; b <- Xmat[i, 3]
    cN <- Xmat[i, 4]; et <- Xmat[i, 5]; sr <- Xmat[i, 6]; gb <- Xmat[i, 7]
    si <- max(1L, min(length(sig_grid), as.integer(round((sr - 0.60) / 0.04)) + 1L))
    j_vec <- a1 * sc$dH[si, ] + a2 * sc$HN[si, ] - b * sc$mi +
             (cN + 0.04 * log_ratio) * k_v + gb * sc$fl[si, ] + 2.0 * sc$fr[si, ] + et * sc$gr[si, ]
    best_idx <- which.min(j_vec)
    out_ari[i] <- sc$ari[best_idx]
    out_k[i]   <- k_v[best_idx]
  }
  list(ARI = out_ari, K_hat = out_k)
}

# True 14-dimensional Sobol QMC sequence (randtoolbox::sobol)
N_sob <- 1024L
Q_raw <- randtoolbox::sobol(n = N_sob, dim = 2L * length(param_names), scrambling = 0L)
X1 <- as.data.frame(sapply(seq_along(param_names), function(j) param_lo[j] + Q_raw[, j] * (param_hi[j] - param_lo[j])))
X2 <- as.data.frame(sapply(seq_along(param_names), function(j) param_lo[j] + Q_raw[, length(param_names) + j] * (param_hi[j] - param_lo[j])))
names(X1) <- param_names; names(X2) <- param_names

sob_rows <- list()
for (dn in sobol_ds_all) {
  sc <- sobol_cache[[dn]]
  set.seed(2026L)
  sb_obj <- soboljansen(model = NULL, X1 = X1, X2 = X2, nboot = 200, conf = 0.95)
  ev <- eval_sobol_matrix(as.matrix(sb_obj$X), sc)

  sb_ari <- sb_obj; tell(sb_ari, ev$ARI)
  sb_k   <- sb_obj; tell(sb_k,   ev$K_hat)

  extract_t <- function(obj, metric_nm) {
    S1 <- obj$S; ST <- obj$T
    st_raw <- ifelse(is.finite(ST$original), ST$original, 0)
    data.frame(
      Dataset = dn, Included_In_Mean = (dn %in% sobol_ds_var),
      Metric = metric_nm, Parameter = param_names,
      S1 = ifelse(is.finite(S1$original), S1$original, 0),
      ST = pmin(1, pmax(0, st_raw)),
      ST_Raw = st_raw,
      ST_Lo = ifelse(is.finite(ST$`min. c.i.`), pmax(0, ST$`min. c.i.`), 0),
      ST_Hi = ifelse(is.finite(ST$`max. c.i.`), pmin(1, pmax(0, ST$`max. c.i.`)), 0),
      Var_Output = var(obj$y),
      stringsAsFactors = FALSE
    )
  }
  sob_rows[[length(sob_rows)+1]] <- extract_t(sb_ari, "ARI")
  sob_rows[[length(sob_rows)+1]] <- extract_t(sb_k,   "K_hat")
}
sob_df <- do.call(rbind, sob_rows)
write.csv(sob_df, "data/sobol_frozen_multitopology.csv", row.names = FALSE)

cat("--- Per-dataset output variance & max raw ST (9,216 QMC evals/dataset) ---\n")
for (dn in sobol_ds_all) {
  s_a <- sob_df[sob_df$Dataset == dn & sob_df$Metric == "ARI", ]
  s_k <- sob_df[sob_df$Dataset == dn & sob_df$Metric == "K_hat", ]
  cat(sprintf("  %-13s (in_mean=%-5s): Var(ARI)=%.5f (max ST=%.3f) | Var(K)=%.4f (max ST=%.3f)\n",
      dn, s_a$Included_In_Mean[1], s_a$Var_Output[1], max(s_a$ST), s_k$Var_Output[1], max(s_k$ST)))
}

cat("\n--- Mean Total-Order Sobol ST across 4 Non-Degenerate Topologies (TwoDiamonds, Tetra, TwoDNormals, Thyroid) ---\n")
sob_nondeg <- sob_df[sob_df$Included_In_Mean, ]
for (mt in c("K_hat", "ARI")) {
  sub <- sob_nondeg[sob_nondeg$Metric == mt, ]
  agg <- aggregate(ST ~ Parameter, data = sub, FUN = mean)
  agg <- agg[order(-agg$ST), ]
  cat("Metric:", mt, "\n")
  print(agg, digits = 3, row.names = FALSE)
}

# Univariate plateau sweeps around actual frozen omega_0 across all 5 datasets
sweep_rows <- list()
for (j in seq_along(param_names)) {
  grid_j <- seq(param_lo[j], param_hi[j], length.out = 31)
  Xmat <- matrix(rep(param_def, each = length(grid_j)), nrow = length(grid_j))
  Xmat[, j] <- grid_j
  for (dn in sobol_ds_all) {
    ev <- eval_sobol_matrix(Xmat, sobol_cache[[dn]])
    sweep_rows[[length(sweep_rows)+1]] <- data.frame(
      Dataset = dn, Parameter = param_names[j], Val = grid_j,
      Default = param_def[j], ARI = ev$ARI, K_hat = ev$K_hat,
      stringsAsFactors = FALSE
    )
  }
}
sw_df <- do.call(rbind, sweep_rows)

# Regenerate Figure G.1 (figs/fig_sobol_ari_master.pdf) with full plotmath typography
p_labels <- c(
  a1 = "a[1]~(Spectral)", a2 = "a[2]~(Coding)", b = "b~(Relevance)",
  c_N = "c[N]~(Complexity)", eta = "eta~(Norm.~Cut)",
  alpha_loc = "alpha[loc]~(Local~Scale)", g_bal = "gamma[bal]~(Balance)"
)
sob_agg <- aggregate(ST ~ Metric + Parameter, data = sob_nondeg, FUN = mean)
sob_agg$MetricLabel <- factor(
  ifelse(sob_agg$Metric == "K_hat", "Khat", "ARI"),
  levels = c("ARI", "Khat")
)
ord_p <- aggregate(ST ~ Parameter, data = sob_nondeg[sob_nondeg$Metric == "K_hat", ], FUN = mean)
ord_p <- ord_p$Parameter[order(ord_p$ST)]
sob_agg$Parameter <- factor(sob_agg$Parameter, levels = ord_p)

p_top <- ggplot(sob_agg, aes(x = ST, y = Parameter, fill = MetricLabel)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.3f", ST)),
            position = position_dodge(width = 0.72), hjust = -0.15, size = 2.8) +
  scale_y_discrete(labels = parse(text = p_labels[levels(sob_agg$Parameter)])) +
  scale_fill_manual(
    values = c(ARI = "#D97706", Khat = "#1D4ED8"),
    labels = c(ARI = "Clustering Accuracy (ARI)",
               Khat = expression("Selected Order (" * widehat(K) * ")"))
  ) +
  coord_cartesian(xlim = c(0, max(sob_agg$ST) * 1.24)) +
  labs(title = expression(bold("(A) Multi-Topology Sobol Total-Order Sensitivity (Mean " * S[T] * " across 4 Non-Degenerate Datasets)")),
       subtitle = expression("Sobol QMC (randtoolbox, " * N[qmc] * " = 1,024; 9,216 evals/dataset) on TwoDiamonds, Tetra, TwoDNormals, & Thyroid"),
       x = expression("Mean Total-Order Sobol Index (" * S[T] * ")"), y = NULL, fill = "Endpoint") +
  theme_minimal(base_size = 9.5) +
  theme(legend.position = "top", panel.grid.minor = element_blank(),
        plot.title = element_text(size = 10.2))

sw_sub <- sw_df[sw_df$Parameter %in% c("c_N", "a1", "a2", "alpha_loc", "eta", "b"), ]
sw_sub$ParamFac <- factor(sw_sub$Parameter,
  levels = c("c_N", "a1", "a2", "alpha_loc", "eta", "b"),
  labels = c("c[N]~'(Complexity, def = 0.16)'",
             "a[1]~'(Spectral, def = 1.00)'",
             "a[2]~'(Coding, def = 0.35)'",
             "alpha[loc]~'(Local Scale, def = 1.00)'",
             "eta~'(Norm. Cut, def = 0.50)'",
             "b~'(Relevance, def = 0.25)'"))

p_bot <- ggplot(sw_sub, aes(x = Val, y = ARI, color = Dataset)) +
  geom_line(linewidth = 0.85, alpha = 0.9) +
  geom_vline(aes(xintercept = Default), linetype = "dotted", color = "black", linewidth = 0.7) +
  facet_wrap(~ ParamFac, scales = "free_x", ncol = 3, labeller = label_parsed) +
  scale_color_manual(values = c(TwoDiamonds = "#1D4ED8", Tetra = "#059669",
                                TwoDNormals = "#D97706", Thyroid = "#DC2626", Banknote = "#7C3AED")) +
  coord_cartesian(ylim = c(0.40, 1.03)) +
  labs(title = expression(bold("(B) Univariate Stability Plateaus Around Frozen Operating Point " * bolditalic(omega)[0] * " (Dotted Vertical Lines)")),
       subtitle = "Banknote is shown for plateau reference (near-constant Var(ARI) = 0.001 across the full box; excluded from Panel A ratio average)",
       x = "Parameter Value", y = "Adjusted Rand Index (ARI)", color = "Dataset") +
  theme_minimal(base_size = 9) +
  theme(legend.position = "bottom",
        legend.box.margin = margin(t = 2, b = 6),
        plot.margin = margin(t = 4, r = 8, b = 14, l = 5.5),
        panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold", size = 8.4),
        plot.title = element_text(size = 10.2))

fig_comb <- p_top / p_bot + plot_layout(heights = c(1.00, 1.38))
pdf("figs/fig_sobol_ari_master.pdf", width = 10.2, height = 7.6)
print(fig_comb)
dev.off()
cat("Regenerated QMC figs/fig_sobol_ari_master.pdf successfully!\n")

# =============================================================================
# PART C: Regenerate Figure 2 (figs/cmaes_trajectory_twodiamonds.pdf)
#         Strictly on Frozen-Weight 3D CMA-ES Domain (b = 100, sigma_rel in [0.40, 1.80])
# =============================================================================
cat("\n=== PART C: Regenerating Figure 2 (Frozen-Weight 3D Diffusion-CMA-ES, b = 100, alpha_loc in [0.60, 1.80]) ===\n")
pl_td <- pools[["TwoDiamonds"]]
tr_res <- run_3d_opt(pl_td, "cmaes_smooth", budget = 100L, seed = 42L, trace = TRUE)

# Evaluate surrogate contour grid over K_tilde in [2, 8] x alpha_loc in [0.60, 1.80] at t = 16
kt_g <- seq(2.0, 8.0, length.out = 61)
sr_g <- seq(0.60, 1.80, length.out = 25)
int_mat <- matrix(0, length(sr_g), length(pl_td$k_vals))
for (si in seq_along(sr_g)) {
  sp_o <- prep_diff_spectral(pl_td$knn, alpha_loc = sr_g[si], r_max = 60L)
  phi_o <- build_phi_t(sp_o, 16L)
  for (ki in seq_along(pl_td$k_vals)) {
    kk <- pl_td$k_vals[ki]; cl <- pl_td$prof_cls[[as.character(kk)]]
    int_mat[si, ki] <- eval_hard_defi_spectral(sp_o, phi_o, cl, pl_td$prof_mi[[as.character(kk)]], pl_td$P)$val
  }
}
grid_df <- expand.grid(kt = kt_g, sr = sr_g)
grid_df$J <- mapply(function(kt, sr) {
  si <- which.min(abs(sr_g - sr))
  k_fl <- max(2L, min(8L, as.integer(floor(kt))))
  k_ce <- max(2L, min(8L, as.integer(ceiling(kt))))
  wk <- kt - k_fl
  (1 - wk) * int_mat[si, k_fl - 1L] + wk * int_mat[si, k_ce - 1L]
}, grid_df$kt, grid_df$sr)

# Pick 3 representative generations (Gen 1, Gen 5, Gen 12)
gens_show <- c(1L, 5L, length(tr_res$history))
make_ellipse <- function(h) {
  # 2D marginal (K_tilde, sigma_rel) covariance ellipse in physical coordinates
  sc_vec <- (h$hi[1:2] - h$lo[1:2])
  Sig_phys <- diag(sc_vec) %*% ((h$sigma^2) * h$C[1:2, 1:2]) %*% diag(sc_vec)
  ev <- eigen(0.5 * (Sig_phys + t(Sig_phys)), symmetric = TRUE)
  ang <- seq(0, 2 * pi, length.out = 100)
  circ <- rbind(cos(ang), sin(ang))
  ell <- t(ev$vectors %*% diag(sqrt(pmax(ev$values, 1e-8)), 2) %*% circ)
  data.frame(kt = pmin(pmax(h$mean_phys[1] + ell[, 1], 2.0), 8.0),
             sr = pmin(pmax(h$mean_phys[2] + ell[, 2], 0.60), 1.80))
}

top_panels <- list(); bot_panels <- list()
cols_cls <- c("#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2", "#BE185D", "#475569")
for (idx in seq_along(gens_show)) {
  g <- gens_show[idx]; h <- tr_res$history[[g]]
  ell_df <- make_ellipse(h)
  pts_g  <- data.frame(kt = h$pts[, 1], sr = h$pts[, 2])
  k_cur  <- max(2L, min(8L, as.integer(round(h$mean_phys[1]))))
  cl_cur <- pl_td$prof_cls[[as.character(k_cur)]]
  ari_cur <- adjustedRandIndex(cl_cur, pl_td$y)

  mean_df <- data.frame(mx = h$mean_phys[1], my = h$mean_phys[2])
  top_panels[[idx]] <- ggplot() +
    geom_raster(data = grid_df, aes(x = kt, y = sr, fill = J), interpolate = TRUE) +
    geom_contour(data = grid_df, aes(x = kt, y = sr, z = J), color = "white", alpha = 0.45, linewidth = 0.3, bins = 10) +
    geom_path(data = ell_df, aes(x = kt, y = sr), color = "#F97316", linetype = "dashed", linewidth = 0.85) +
    geom_point(data = pts_g, aes(x = kt, y = sr), color = "black", fill = "white", shape = 21, size = 1.6) +
    geom_point(data = mean_df, aes(x = mx, y = my), color = "#DC2626", shape = 18, size = 3.2) +
    scale_fill_viridis_c(option = "mako", direction = -1, name = expression(tilde(J)[DEFI])) +
    coord_cartesian(xlim = c(2.0, 8.0), ylim = c(0.60, 1.80)) +
    labs(title = bquote(bold("Gen " * .(g) * ": " * tilde(K) * " = " * .(sprintf("%.2f", h$mean_phys[1])) * ", " * alpha[loc] * " = " * .(sprintf("%.2f", h$mean_phys[2])))),
         x = expression("Relaxed Cluster Count " * tilde(K)),
         y = if (idx == 1L) expression("Local Scale " * alpha[loc]) else NULL) +
    theme_bw(base_size = 8.5) +
    theme(legend.position = if (idx == 3L) "right" else "none",
          panel.grid = element_blank(), plot.title = element_text(size = 8.8))

  df_sc <- data.frame(x1 = pl_td$X[, 1], x2 = pl_td$X[, 2], cl = factor(cl_cur))
  bot_panels[[idx]] <- ggplot(df_sc, aes(x = x1, y = x2, color = cl)) +
    geom_point(size = 0.8, alpha = 0.85) +
    scale_color_manual(values = cols_cls[seq_len(k_cur)], guide = "none") +
    labs(title = sprintf("Decoded GMM (K = %d, ARI = %.3f)", k_cur, ari_cur),
         x = "Feature 1", y = if (idx == 1L) "Feature 2" else NULL) +
    theme_bw(base_size = 8.5) +
    theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 8.8))
}

fig2 <- (top_panels[[1]] | top_panels[[2]] | top_panels[[3]]) /
        (bot_panels[[1]] | bot_panels[[2]] | bot_panels[[3]])
pdf("figs/cmaes_trajectory_twodiamonds.pdf", width = 10.6, height = 5.6)
print(fig2)
dev.off()
cat("Regenerated Figure 2 (figs/cmaes_trajectory_twodiamonds.pdf) within alpha_loc in [0.60, 1.80], b = 100!\n")
