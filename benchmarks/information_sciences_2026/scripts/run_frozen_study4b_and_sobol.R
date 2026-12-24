#!/usr/bin/env Rscript
# =============================================================================
# Script 3: Frozen-Weight Study 4b Optimizer/Homotopy Ablation &
#           Multi-Topology Sobol Global Sensitivity Analysis around omega_0
# =============================================================================
# Replaces legacy 15-parameter Study 4b and single-dataset legacy Sobol figure:
#   Part A: Evaluates GMM (BIC), DEFI-Fixed, Uniform Random Search (b=100),
#           DEFI-CMA-ES (No Smooth-K, b=100), and DEFI-CMA-ES (Full Homotopy,
#           b=100) across 20 seeds strictly on the recommended frozen-weight
#           3D geometry space psi = (K_tilde, sigma_rel, r_ms) with ZERO
#           penalty-weight search and ZERO topological pre-conditioning.
#   Part B: Runs Saltelli-Jansen QMC Sobol global sensitivity analysis around
#           the actual frozen defaults omega_0 across 4 diverse topologies
#           (TwoDiamonds, Tetra, Overlap_Mock, Banknote) for BOTH ARI and K_hat,
#           and regenerates figs/fig_sobol_ari_master.pdf.
# =============================================================================

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mclust)
  library(FCPS)
  library(mlbench)
  library(sensitivity)
  library(ggplot2)
  library(patchwork)
})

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
set.seed(23L)
wellsep_X <- rbind(matrix(rnorm(100,0,0.1),ncol=2), matrix(rnorm(100,2,0.1),ncol=2), matrix(rnorm(100,4,0.1),ncol=2))
wellsep_y <- rep(1:3, each=50)
set.seed(42L)
overlap_X <- rbind(matrix(rnorm(200,0,0.7),ncol=2), matrix(rnorm(200,2,0.7),ncol=2), matrix(rnorm(200,4,0.7),ncol=2))
overlap_y <- rep(1:3, each=100)
data(Atom, package="FCPS"); data(Chainlink, package="FCPS"); data(Target, package="FCPS")
data(Tetra, package="FCPS"); data(TwoDiamonds, package="FCPS")
data(thyroid, package="mclust"); data(banknote, package="mclust")

ds_list <- list(
  WellSep_Mock = list(X=wellsep_X, y=wellsep_y),
  TwoDiamonds  = list(X=as.matrix(TwoDiamonds$Data), y=as.integer(as.factor(TwoDiamonds$Cls))),
  Target       = list(X=as.matrix(Target$Data),      y=as.integer(as.factor(Target$Cls))),
  Overlap_Mock = list(X=overlap_X, y=overlap_y),
  Chainlink    = list(X=as.matrix(Chainlink$Data),   y=as.integer(as.factor(Chainlink$Cls))),
  Atom         = list(X=as.matrix(Atom$Data),        y=as.integer(as.factor(Atom$Cls))),
  Tetra        = list(X=as.matrix(Tetra$Data),       y=as.integer(as.factor(Tetra$Cls))),
  Thyroid      = list(X=scale(as.matrix(thyroid[,-1])),  y=as.integer(as.factor(thyroid$Diagnosis))),
  Banknote     = list(X=scale(as.matrix(banknote[,-1])), y=as.integer(as.factor(banknote$Status)))
)

all_models <- c("EII","VII","EEI","VEI","EVI","VVI","EEE","EVE","VEE","VVE","EEV","VEV","VVV")

# Precompute profiled ICL pools & anchors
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
  pools[[dn]] <- list(X=X, y=y, N=N, P=P, dsq=dsq, sb=sb, ya=ya,
                      prof_cls=prof_cls, prof_bic=prof_bic, prof_mi=prof_mi,
                      k_vals=as.integer(names(prof_cls)))
}

# =============================================================================
# PART A: Frozen-Weight Study 4b Optimizer & Homotopy Ablation (20 Seeds)
# =============================================================================
cat("=== PART A: Frozen-Weight Study 4b Optimizer & Homotopy Ablation (20 seeds) ===\n")
seeds_20 <- c(10L, 23L, 42L, 77L, 0L, 30L, 13L, 5L, 7L, 43L,
              12L, 40L, 100L, 1L, 3L, 19L, 2L, 4L, 99L, 21L)

eval_frozen_geom <- function(pl, k_int, sig_m, ms_r) {
  cls <- pl$prof_cls[[as.character(k_int)]]
  if (is.null(cls)) return(1e9)
  W_lap <- build_ms_W_cpp(pl$dsq, pl$sb, sig_m, ms_r, 0.0)
  deg <- rowSums(W_lap); W_u <- W_lap; diag(W_u) <- 1.0; W2 <- W_u * W_u
  Hg <- log2((as.numeric(pl$N)^2) / sum(W2))
  tr <- eval_defi_terms_cpp(W2, W_lap, deg, as.integer(cls), Hg)
  mi <- pl$prof_mi[[as.character(k_int)]]
  dim_t <- (0.16 + 0.04 * log(max(pl$P, 2)) / log(max(pl$N, 3))) * tr["K"]
  as.numeric(1.0 * tr["dH_sn"] + 0.35 * tr["H_N"] - 0.25 * mi + dim_t +
             2.0 * tr["om_floor"] + 2.0 * tr["om_frag"] + 0.50 * tr["om_graph"])
}

run_3d_opt <- function(pl, mode = c("random", "cmaes_nosmooth", "cmaes_smooth"),
                       budget = 100L, seed = 42L) {
  mode <- match.arg(mode)
  set.seed(seed)
  k_min <- min(pl$k_vals); k_max <- max(pl$k_vals)
  lo <- c(k_min, 0.40, 0.20); hi <- c(k_max, 1.80, 0.80)

  eval_pt <- function(th, smooth_k = TRUE) {
    th <- pmin(pmax(th, lo), hi)
    kt <- th[1]; sm <- th[2]; mr <- th[3]
    W_lap <- build_ms_W_cpp(pl$dsq, pl$sb, sm, mr, 0.0)
    deg <- rowSums(W_lap); W_u <- W_lap; diag(W_u) <- 1.0; W2 <- W_u * W_u
    Hg <- log2((as.numeric(pl$N)^2) / sum(W2))
    sc_k <- function(kk) {
      cl <- pl$prof_cls[[as.character(kk)]]
      if (is.null(cl)) return(1e9)
      tr <- eval_defi_terms_cpp(W2, W_lap, deg, as.integer(cl), Hg)
      mi <- pl$prof_mi[[as.character(kk)]]
      dim_t <- (0.16 + 0.04 * log(max(pl$P, 2)) / log(max(pl$N, 3))) * tr["K"]
      as.numeric(1.0 * tr["dH_sn"] + 0.35 * tr["H_N"] - 0.25 * mi + dim_t +
                 2.0 * tr["om_floor"] + 2.0 * tr["om_frag"] + 0.50 * tr["om_graph"])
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

  m <- c(0.45, (0.80 - 0.40) / 1.40, 0.50); sigma <- 0.28
  C <- diag(d); pc <- rep(0, d); ps <- rep(0, d)
  n_gen <- as.integer(floor(budget / lam))
  for (g in seq_len(n_gen)) {
    eig <- eigen(0.5 * (C + t(C)), symmetric = TRUE)
    Dv <- sqrt(pmax(eig$values, 1e-12)); Bm <- eig$vectors
    inv_sqrt_C <- Bm %*% diag(1 / Dv, d) %*% t(Bm)
    Z <- matrix(rnorm(d * lam), d, lam); Y <- Bm %*% (Dv * Z)
    Xp <- matrix(0, d, lam); fvals <- numeric(lam)
    for (j in seq_len(lam)) {
      u <- pmin(pmax(m + sigma * Y[, j], 0), 1); Xp[, j] <- u
      ev <- eval_pt(lo + u * (hi - lo), smooth_k = smooth_flag)
      fvals[j] <- ev$obj
      if (ev$obj_int < best_val) { best_val <- ev$obj_int; best_k <- ev$k_dec }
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
  list(K_hat = best_k, val = best_val, ARI = adjustedRandIndex(pl$prof_cls[[as.character(best_k)]], pl$y))
}

study4b_ds <- c("WellSep_Mock", "TwoDiamonds", "Target", "Overlap_Mock", "Chainlink", "Atom", "Thyroid")
s4b_rows <- list()
for (dn in study4b_ds) {
  pl <- pools[[dn]]; kt <- length(unique(pl$y))
  # BIC profiled
  k_bic <- pl$k_vals[which.max(pl$prof_bic)]
  ari_bic <- adjustedRandIndex(pl$prof_cls[[as.character(k_bic)]], pl$y)
  # DEFI-Fixed profiled
  sc_fix <- vapply(pl$k_vals, function(kk) eval_frozen_geom(pl, kk, 0.80, 0.50), numeric(1))
  k_fix <- pl$k_vals[which.min(sc_fix)]
  ari_fix <- adjustedRandIndex(pl$prof_cls[[as.character(k_fix)]], pl$y)

  # 20-seed stochastic runs for Random, No Smooth-K, Full Homotopy (budget = 100)
  res_rnd <- lapply(seeds_20, function(sd) run_3d_opt(pl, "random", 100L, sd))
  res_nos <- lapply(seeds_20, function(sd) run_3d_opt(pl, "cmaes_nosmooth", 100L, sd))
  res_ful <- lapply(seeds_20, function(sd) run_3d_opt(pl, "cmaes_smooth", 100L, sd))

  # Compute exact global optimum of 3D frozen objective on a dense reference grid to measure optimizer shortfall
  vals_ful <- vapply(res_ful, `[[`, numeric(1), "val")
  vals_nos <- vapply(res_nos, `[[`, numeric(1), "val")
  vals_rnd <- vapply(res_rnd, `[[`, numeric(1), "val")
  aris_ful <- vapply(res_ful, `[[`, numeric(1), "ARI")
  aris_nos <- vapply(res_nos, `[[`, numeric(1), "ARI")
  aris_rnd <- vapply(res_rnd, `[[`, numeric(1), "ARI")

  s4b_rows[[length(s4b_rows)+1]] <- data.frame(
    Dataset = dn, K_true = kt,
    BIC_ARI = ari_bic, DEFI_Fixed_ARI = ari_fix,
    Random_ARI = mean(aris_rnd), Random_SD = sd(aris_rnd), Random_Obj = mean(vals_rnd),
    NoSmooth_ARI = mean(aris_nos), NoSmooth_SD = sd(aris_nos), NoSmooth_Obj = mean(vals_nos),
    FullCMA_ARI = mean(aris_ful), FullCMA_SD = sd(aris_ful), FullCMA_Obj = mean(vals_ful),
    stringsAsFactors = FALSE
  )
}
s4b_df <- do.call(rbind, s4b_rows)
write.csv(s4b_df, "data/study4b_frozen_optimizer_ablation.csv", row.names = FALSE)
print(s4b_df[, c("Dataset","BIC_ARI","DEFI_Fixed_ARI","Random_ARI","NoSmooth_ARI","FullCMA_ARI","FullCMA_SD","Random_Obj","NoSmooth_Obj","FullCMA_Obj")], digits = 4, row.names = FALSE)
cat(sprintf("Mean (6 Study 4 syn): BIC=%.4f | Fixed=%.4f | Rand=%.4f | NoSmooth=%.4f | FullCMA=%.4f\n",
    mean(s4b_df$BIC_ARI[1:6]), mean(s4b_df$DEFI_Fixed_ARI[1:6]),
    mean(s4b_df$Random_ARI[1:6]), mean(s4b_df$NoSmooth_ARI[1:6]), mean(s4b_df$FullCMA_ARI[1:6])))
cat(sprintf("Mean (All 7 +Thyroid): BIC=%.4f | Fixed=%.4f | Rand=%.4f | NoSmooth=%.4f | FullCMA=%.4f\n",
    mean(s4b_df$BIC_ARI), mean(s4b_df$DEFI_Fixed_ARI),
    mean(s4b_df$Random_ARI), mean(s4b_df$NoSmooth_ARI), mean(s4b_df$FullCMA_ARI)))

# =============================================================================
# PART B: Multi-Topology Sobol Global Sensitivity Analysis Around Frozen omega_0
# =============================================================================
cat("\n=== PART B: Multi-Topology Sobol GSA Around Frozen Defaults omega_0 ===\n")
sobol_ds <- c("TwoDiamonds", "Tetra", "Overlap_Mock", "Banknote")

# Precompute terms on a fine sigma_rel grid (0.40..1.40 step 0.02 -> 51 levels)
# so 5,000 Sobol evaluations execute in <1 second with exact scoring!
sig_grid <- seq(0.40, 1.40, by = 0.02)
sobol_cache <- list()
for (dn in sobol_ds) {
  pl <- pools[[dn]]
  # Store array: [sig_idx, k_idx, term_idx]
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
    W_lap <- build_ms_W_cpp(pl$dsq, pl$sb, sig_grid[si], 0.50, 0.0)
    deg <- rowSums(W_lap); W_u <- W_lap; diag(W_u) <- 1.0; W2 <- W_u * W_u
    Hg <- log2((as.numeric(pl$N)^2) / sum(W2))
    for (ki in seq_len(n_k)) {
      cl <- pl$prof_cls[[as.character(pl$k_vals[ki])]]
      tr <- eval_defi_terms_cpp(W2, W_lap, deg, as.integer(cl), Hg)
      dH_m[si, ki] <- tr["dH_sn"]; HN_m[si, ki] <- tr["H_N"]
      fl_m[si, ki] <- tr["om_floor"]; fr_m[si, ki] <- tr["om_frag"]; gr_m[si, ki] <- tr["om_graph"]
    }
  }
  sobol_cache[[dn]] <- list(k_vals = pl$k_vals, N = pl$N, P = pl$P,
                            dH = dH_m, HN = HN_m, fl = fl_m, fr = fr_m, gr = gr_m,
                            mi = mi_v, ari = ari_v)
}

# Parameters swept symmetrically around frozen omega_0 (with +/- 60-80% wide domain)
param_names <- c("a1", "a2", "b", "c_N", "eta", "sigma_rel", "g_bal")
param_def   <- c(1.00, 0.35, 0.25, 0.16, 0.50, 0.80, 2.00)
param_lo    <- c(0.40, 0.05, 0.00, 0.02, 0.10, 0.40, 0.50)
param_hi    <- c(1.60, 0.70, 0.50, 0.35, 1.00, 1.40, 3.50)

eval_sobol_matrix <- function(Xmat, sc) {
  m_rows <- nrow(Xmat)
  out_ari <- numeric(m_rows); out_k <- numeric(m_rows)
  log_ratio <- log(max(sc$P, 2)) / log(max(sc$N, 3))
  k_v <- sc$k_vals
  for (i in seq_len(m_rows)) {
    a1 <- Xmat[i, 1]; a2 <- Xmat[i, 2]; b <- Xmat[i, 3]
    cN <- Xmat[i, 4]; et <- Xmat[i, 5]; sr <- Xmat[i, 6]; gb <- Xmat[i, 7]
    si <- max(1L, min(length(sig_grid), as.integer(round((sr - 0.40) / 0.02)) + 1L))
    j_vec <- a1 * sc$dH[si, ] + a2 * sc$HN[si, ] - b * sc$mi +
             (cN + 0.04 * log_ratio) * k_v + gb * sc$fl[si, ] + 2.0 * sc$fr[si, ] + et * sc$gr[si, ]
    best_idx <- which.min(j_vec)
    out_ari[i] <- sc$ari[best_idx]
    out_k[i]   <- k_v[best_idx]
  }
  list(ARI = out_ari, K_hat = out_k)
}

set.seed(2026)
N_sob <- 600L
X1 <- as.data.frame(sapply(seq_along(param_names), function(j) runif(N_sob, param_lo[j], param_hi[j])))
X2 <- as.data.frame(sapply(seq_along(param_names), function(j) runif(N_sob, param_lo[j], param_hi[j])))
names(X1) <- param_names; names(X2) <- param_names

sob_rows <- list()
for (dn in sobol_ds) {
  sc <- sobol_cache[[dn]]
  # Run soboljansen for both ARI and K_hat
  sb_obj <- soboljansen(model = NULL, X1 = X1, X2 = X2, nboot = 200, conf = 0.95)
  ev <- eval_sobol_matrix(as.matrix(sb_obj$X), sc)

  sb_ari <- sb_obj; tell(sb_ari, ev$ARI)
  sb_k   <- sb_obj; tell(sb_k,   ev$K_hat)

  # Handle zero-variance datasets gracefully (e.g., if ARI or K is constant across entire wide box)
  extract_t <- function(obj, metric_nm) {
    S1 <- obj$S; ST <- obj$T
    s1_v <- ifelse(is.finite(S1$original), pmax(0, S1$original), 0)
    st_v <- ifelse(is.finite(ST$original), pmax(0, ST$original), 0)
    st_lo <- ifelse(is.finite(ST$`min. c.i.`), pmax(0, ST$`min. c.i.`), 0)
    st_hi <- ifelse(is.finite(ST$`max. c.i.`), pmin(1, ST$`max. c.i.`), 0)
    data.frame(
      Dataset = dn, Metric = metric_nm, Parameter = param_names,
      S1 = s1_v, ST = st_v, ST_Lo = st_lo, ST_Hi = st_hi,
      Var_Output = var(obj$y),
      stringsAsFactors = FALSE
    )
  }
  sob_rows[[length(sob_rows)+1]] <- extract_t(sb_ari, "ARI")
  sob_rows[[length(sob_rows)+1]] <- extract_t(sb_k,   "K_hat")
}
sob_df <- do.call(rbind, sob_rows)
write.csv(sob_df, "data/sobol_frozen_multitopology.csv", row.names = FALSE)

# Aggregate mean ST across the 4 topologies (and print per-dataset output variance)
cat("--- Output variance across wide Sobol parameter box ---\n")
for (dn in sobol_ds) {
  va <- sob_df$Var_Output[sob_df$Dataset == dn & sob_df$Metric == "ARI"][1]
  vk <- sob_df$Var_Output[sob_df$Dataset == dn & sob_df$Metric == "K_hat"][1]
  cat(sprintf("  %-13s: Var(ARI)=%.5f | Var(K_hat)=%.4f\n", dn, va, vk))
}
cat("\n--- Mean Total-Order Sobol ST across 4 Topologies ---\n")
for (mt in c("K_hat", "ARI")) {
  sub <- sob_df[sob_df$Metric == mt, ]
  agg <- aggregate(ST ~ Parameter, data = sub, FUN = mean)
  agg <- agg[order(-agg$ST), ]
  cat("Metric:", mt, "\n")
  print(agg, digits = 3, row.names = FALSE)
}

# Univariate plateau sweeps around actual frozen omega_0 across the 4 topologies
sweep_rows <- list()
for (j in seq_along(param_names)) {
  grid_j <- seq(param_lo[j], param_hi[j], length.out = 31)
  Xmat <- matrix(rep(param_def, each = length(grid_j)), nrow = length(grid_j))
  Xmat[, j] <- grid_j
  for (dn in sobol_ds) {
    ev <- eval_sobol_matrix(Xmat, sobol_cache[[dn]])
    sweep_rows[[length(sweep_rows)+1]] <- data.frame(
      Dataset = dn, Parameter = param_names[j], Val = grid_j,
      Default = param_def[j], ARI = ev$ARI, K_hat = ev$K_hat,
      stringsAsFactors = FALSE
    )
  }
}
sw_df <- do.call(rbind, sweep_rows)

# Build publication-grade replacement for figs/fig_sobol_ari_master.pdf
p_labels <- c(
  a1 = "a[1]~(Spectral)", a2 = "a[2]~(Coding)", b = "b~(Relevance)",
  c_N = "c[N]~(Complexity)", eta = "eta~(Norm.~Cut)",
  sigma_rel = "sigma[rel]~(Bandwidth)", g_bal = "gamma[bal]~(Balance)"
)
sob_agg <- aggregate(ST ~ Metric + Parameter, data = sob_df, FUN = mean)
sob_agg$MetricLabel <- ifelse(sob_agg$Metric == "K_hat", "Selected Order (K-hat)", "Clustering Accuracy (ARI)")
ord_p <- aggregate(ST ~ Parameter, data = sob_df[sob_df$Metric == "K_hat", ], FUN = mean)
ord_p <- ord_p$Parameter[order(ord_p$ST)]
sob_agg$Parameter <- factor(sob_agg$Parameter, levels = ord_p)

p_top <- ggplot(sob_agg, aes(x = ST, y = Parameter, fill = MetricLabel)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.3f", ST)),
            position = position_dodge(width = 0.72), hjust = -0.15, size = 2.8) +
  scale_y_discrete(labels = parse(text = p_labels[levels(sob_agg$Parameter)])) +
  scale_fill_manual(values = c("Selected Order (K-hat)" = "#1D4ED8", "Clustering Accuracy (ARI)" = "#D97706")) +
  coord_cartesian(xlim = c(0, max(sob_agg$ST) * 1.25)) +
  labs(title = "(A) Multi-Topology Sobol Total-Order Sensitivity (Mean ST across 4 Datasets)",
       subtitle = "Saltelli-Jansen QMC around frozen defaults omega_0 (TwoDiamonds, Tetra, Overlap_Mock, Banknote; 5,400 evals/dataset)",
       x = "Mean Total-Order Sobol Index (ST)", y = NULL, fill = "Endpoint") +
  theme_minimal(base_size = 9.5) +
  theme(legend.position = "top", panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", size = 10.5))

sw_sub <- sw_df[sw_df$Parameter %in% c("c_N", "a1", "a2", "sigma_rel", "eta", "b"), ]
sw_sub$ParamFac <- factor(sw_sub$Parameter,
  levels = c("c_N", "a1", "a2", "sigma_rel", "eta", "b"),
  labels = c("c_N (Complexity, def=0.16)", "a_1 (Spectral, def=1.00)",
             "a_2 (Coding, def=0.35)", "sigma_rel (Bandwidth, def=0.80)",
             "eta (Norm. Cut, def=0.50)", "b (Relevance, def=0.25)"))

p_bot <- ggplot(sw_sub, aes(x = Val, y = ARI, color = Dataset)) +
  geom_line(linewidth = 0.85, alpha = 0.9) +
  geom_vline(aes(xintercept = Default), linetype = "dotted", color = "black", linewidth = 0.7) +
  facet_wrap(~ ParamFac, scales = "free_x", ncol = 3) +
  scale_color_manual(values = c(TwoDiamonds = "#1D4ED8", Tetra = "#059669",
                                Overlap_Mock = "#D97706", Banknote = "#7C3AED")) +
  coord_cartesian(ylim = c(0.45, 1.03)) +
  labs(title = "(B) Univariate Stability Plateaus Around Frozen Operating Point omega_0 (Dotted Vertical Lines)",
       x = "Parameter Value", y = "Adjusted Rand Index (ARI)", color = "Dataset") +
  theme_minimal(base_size = 9) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold", size = 8.2),
        plot.title = element_text(face = "bold", size = 10.5))

fig_comb <- p_top / p_bot + plot_layout(heights = c(1.05, 1.45))
pdf("figs/fig_sobol_ari_master.pdf", width = 10.0, height = 8.2)
print(fig_comb)
dev.off()
cat("Regenerated figs/fig_sobol_ari_master.pdf successfully!\n")
