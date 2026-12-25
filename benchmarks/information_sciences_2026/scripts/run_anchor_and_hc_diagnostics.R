#!/usr/bin/env Rscript
# =============================================================================
# Script 2: Stability Anchor Y Sensitivity Audit & DEFI-HC K=2 Collapse Diagnosis
# =============================================================================
# Part A: Evaluates sensitivity of matched-pool DEFI-Fixed across 14 core
#         datasets to alternative anchor generators (Mclust default, Ward.D2+Sil,
#         k-means+Sil, Spectral+Sil), jitter magnitudes (0.05, 0.10, 0.20 sd),
#         and no-anchor (b = 0).
# Part B: Pillar-by-pillar objective decomposition for DEFI-HC across K = 2, 3, 4
#         on the 8 extended Table G.1 datasets to diagnose why DEFI-HC selects
#         K_hat = 2 on all 8 datasets.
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
  library(FCPS)
  library(mlbench)
  library(doBy)
})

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
Rcpp::List eval_hard_defi_parts_cpp(const arma::mat& W2,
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
    return Rcpp::List::create(
        Rcpp::Named("K") = K,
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

eval_defi_decomp <- function(W2, W_lap, deg, cls, y_anchor, Hg, P_dim, b = 0.25) {
  N <- length(cls)
  r <- eval_hard_defi_parts_cpp(W2, W_lap, deg, as.integer(cls), Hg)
  mi <- if (is.null(y_anchor)) 0.0 else calc_mi_plugin(cls, y_anchor)
  j_spec <- 1.0 * r$dH_sn
  j_cod  <- 0.35 * r$H_N
  j_rel  <- -b * mi
  j_dim  <- (0.16 + 0.04 * log(max(P_dim, 2)) / log(max(N, 3))) * r$K
  j_bal  <- 2.0 * r$om_floor + 2.0 * r$om_frag
  j_grp  <- 0.50 * r$om_graph
  list(total = j_spec + j_cod + j_rel + j_dim + j_bal + j_grp,
       j_spec = j_spec, j_cod = j_cod, j_rel = j_rel,
       j_dim = j_dim, j_bal = j_bal, j_grp = j_grp, K = r$K)
}

# Alternative stability anchor generators on jittered X_jit
make_anchor <- function(X, method = "Mclust", jit_sd = 0.10, seed = 23L) {
  set.seed(seed)
  sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
  X_jit <- X + matrix(rnorm(length(X)), nrow(X), ncol(X)) *
               matrix(jit_sd * sds, nrow(X), ncol(X), byrow = TRUE)
  if (method == "None") return(NULL)
  if (method == "Mclust") {
    fit_y <- tryCatch(Mclust(X_jit, G = 2:8, verbose = FALSE), error = function(e) NULL)
    if (!is.null(fit_y)) return(as.integer(fit_y$classification))
    return(as.integer(kmeans(X_jit, centers = 3L, nstart = 10L)$cluster))
  }
  dj <- dist(X_jit)
  if (method == "Ward") {
    hc <- hclust(dj, method = "ward.D2")
    best_s <- -Inf; best_c <- cutree(hc, 2L)
    for (k in 2:8) {
      cl <- cutree(hc, k)
      s <- mean(silhouette(cl, dj)[, "sil_width"])
      if (is.finite(s) && s > best_s) { best_s <- s; best_c <- cl }
    }
    return(as.integer(best_c))
  }
  if (method == "KMeans") {
    best_s <- -Inf; best_c <- NULL
    for (k in 2:8) {
      km <- kmeans(X_jit, centers = k, nstart = 10L, iter.max = 50L)
      s <- mean(silhouette(km$cluster, dj)[, "sil_width"])
      if (is.finite(s) && s > best_s) { best_s <- s; best_c <- km$cluster }
    }
    return(as.integer(best_c))
  }
  if (method == "Spectral") {
    dm <- as.matrix(dj); dsq <- dm * dm
    sb <- median(dm[dm > 0]); if (!is.finite(sb) || sb <= 0) sb <- 1.0
    W <- exp(-dsq / (2 * (0.8 * sb)^2)); diag(W) <- 0
    d_inv_s <- 1 / sqrt(pmax(rowSums(W), 1e-12))
    L_sym <- diag(nrow(X)) - (W * outer(d_inv_s, d_inv_s))
    ev <- eigen(0.5 * (L_sym + t(L_sym)), symmetric = TRUE)
    n <- nrow(X)
    best_s <- -Inf; best_c <- NULL
    for (k in 2:8) {
      U <- ev$vectors[, (n - k + 1L):n, drop = FALSE]
      rn <- sqrt(rowSums(U^2)); rn[rn < 1e-12] <- 1.0
      U <- U / rn
      km <- kmeans(U, centers = k, nstart = 10L, iter.max = 50L)
      s <- mean(silhouette(km$cluster, dj)[, "sil_width"])
      if (is.finite(s) && s > best_s) { best_s <- s; best_c <- km$cluster }
    }
    return(as.integer(best_c))
  }
  stop("Unknown anchor method")
}

# Load 14 core datasets
set.seed(23L)
wellsep_X <- rbind(matrix(rnorm(100,0,0.1),ncol=2), matrix(rnorm(100,2,0.1),ncol=2), matrix(rnorm(100,4,0.1),ncol=2))
wellsep_y <- rep(1:3, each=50)
set.seed(42L)
overlap_X <- rbind(matrix(rnorm(200,0,0.7),ncol=2), matrix(rnorm(200,2,0.7),ncol=2), matrix(rnorm(200,4,0.7),ncol=2))
overlap_y <- rep(1:3, each=100)
set.seed(23L)
s4_X <- rbind(matrix(rnorm(300*2,c(0,0),0.2),ncol=2), matrix(rnorm(100*2,c(3,0),0.8),ncol=2), matrix(rnorm(50*2,c(1.5,3),1.2),ncol=2))
s4_y <- c(rep(1L,300), rep(2L,100), rep(3L,50))
data(Atom, package="FCPS"); data(Chainlink, package="FCPS"); data(Lsun3D, package="FCPS")
data(Target, package="FCPS"); data(Tetra, package="FCPS"); data(TwoDiamonds, package="FCPS"); data(WingNut, package="FCPS")
data(iris); data(BreastCancer, package="mlbench"); bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col))); bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid, package="mclust"); data(banknote, package="mclust")

core14 <- list(
  Atom = list(X=as.matrix(Atom$Data), y=as.integer(as.factor(Atom$Cls)), suite="Syn"),
  Chainlink = list(X=as.matrix(Chainlink$Data), y=as.integer(as.factor(Chainlink$Cls)), suite="Syn"),
  Lsun3D = list(X=as.matrix(Lsun3D$Data), y=as.integer(as.factor(Lsun3D$Cls)), suite="Syn"),
  Target = list(X=as.matrix(Target$Data), y=as.integer(as.factor(Target$Cls)), suite="Syn"),
  Tetra = list(X=as.matrix(Tetra$Data), y=as.integer(as.factor(Tetra$Cls)), suite="Syn"),
  TwoDiamonds = list(X=as.matrix(TwoDiamonds$Data), y=as.integer(as.factor(TwoDiamonds$Cls)), suite="Syn"),
  WingNut = list(X=as.matrix(WingNut$Data), y=as.integer(as.factor(WingNut$Cls)), suite="Syn"),
  S4_VeryHard = list(X=s4_X, y=s4_y, suite="Syn"),
  Overlap_Mock = list(X=overlap_X, y=overlap_y, suite="Syn"),
  WellSep_Mock = list(X=wellsep_X, y=wellsep_y, suite="Syn"),
  Iris = list(X=scale(as.matrix(iris[,1:4])), y=as.integer(iris$Species), suite="UCI"),
  BreastCancer = list(X=scale(bc_X), y=bc_y, suite="UCI"),
  Thyroid = list(X=scale(as.matrix(thyroid[,-1])), y=as.integer(as.factor(thyroid$Diagnosis)), suite="UCI"),
  Banknote = list(X=scale(as.matrix(banknote[,-1])), y=as.integer(as.factor(banknote$Status)), suite="UCI")
)

all_models <- c("EII","VII","EEI","VEI","EVI","VVI","EEE","EVE","VEE","VVE","EEV","VEV","VVV")
configs <- list(
  list(name = "Mclust (jit=0.10, Default)", method = "Mclust",   jit = 0.10, b = 0.25),
  list(name = "Mclust (jit=0.05)",          method = "Mclust",   jit = 0.05, b = 0.25),
  list(name = "Mclust (jit=0.20)",          method = "Mclust",   jit = 0.20, b = 0.25),
  list(name = "Ward.D2 + Sil (jit=0.10)",   method = "Ward",     jit = 0.10, b = 0.25),
  list(name = "K-Means + Sil (jit=0.10)",   method = "KMeans",   jit = 0.10, b = 0.25),
  list(name = "Spectral + Sil (jit=0.10)",  method = "Spectral", jit = 0.10, b = 0.25),
  list(name = "No Anchor (b=0)",            method = "None",     jit = 0.10, b = 0.00)
)

cat("=== PART A: Stability Anchor Y Sensitivity Across 14 Datasets (Diffusion-DEFI Unprofiled & Profiled) ===\n")
anc_rows <- list()
for (dn in names(core14)) {
  ds <- core14[[dn]]; X <- ds$X; y <- ds$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  dmat <- as.matrix(dist(X))
  dg <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W_lap <- dg$W_loc; deg <- dg$deg; W2 <- dg$W2; Hg <- dg$Hg

  # Complete & Profiled ICL pools
  all_cls <- list(); prof_cls <- list()
  for (kk in 2:8) {
    best_icl <- -Inf; best_c <- NULL
    for (mc in all_models) {
      fit <- tryCatch(Mclust(X, G = kk, modelNames = mc, verbose = FALSE), error = function(e) NULL)
      if (is.null(fit) || is.null(fit$classification)) next
      cl <- as.integer(fit$classification)
      if (length(unique(cl)) < 2L || any(table(cl) < 2L)) next
      all_cls[[paste(kk, mc, sep = "_")]] <- cl
      ic <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
      if (is.finite(ic) && ic > best_icl) { best_icl <- ic; best_c <- cl }
    }
    if (!is.null(best_c)) prof_cls[[as.character(kk)]] <- best_c
  }

  for (cfg in configs) {
    ya <- make_anchor(X, cfg$method, cfg$jit, seed = 23L)
    ky_val <- if (is.null(ya)) 0L else length(unique(ya))
    scores_p <- vapply(names(prof_cls), function(kk) {
      eval_defi_decomp(W2, W_lap, deg, prof_cls[[kk]], ya, Hg, P, b = cfg$b)$total
    }, numeric(1))
    k_sel_p <- as.integer(names(prof_cls)[which.min(scores_p)])
    ari_p <- adjustedRandIndex(prof_cls[[as.character(k_sel_p)]], y)

    scores_u <- vapply(names(all_cls), function(ky) {
      eval_defi_decomp(W2, W_lap, deg, all_cls[[ky]], ya, Hg, P, b = cfg$b)$total
    }, numeric(1))
    best_u_ky <- names(all_cls)[which.min(scores_u)]
    k_sel_u <- length(unique(all_cls[[best_u_ky]]))
    ari_u <- adjustedRandIndex(all_cls[[best_u_ky]], y)

    anc_rows[[length(anc_rows)+1]] <- data.frame(
      Dataset = dn, Suite = ds$suite, K_true = kt,
      Anchor_Config = cfg$name, K_Y = ky_val,
      K_hat = k_sel_p, Delta_K = k_sel_p - kt, ARI = ari_p,
      K_hat_Unprof = k_sel_u, Delta_K_Unprof = k_sel_u - kt, ARI_Unprof = ari_u,
      stringsAsFactors = FALSE
    )
  }
}
anc_df <- do.call(rbind, anc_rows)
write.csv(anc_df, "data/anchor_sensitivity_audit.csv", row.names = FALSE)

# Summary across all 14 datasets (both Profiled and Unprofiled)
def_sub <- anc_df[anc_df$Anchor_Config == "Mclust (jit=0.10, Default)", ]
cat("--- Profiled Diffusion-DEFI ---\n")
for (cfg in configs) {
  sub <- anc_df[anc_df$Anchor_Config == cfg$name, ]
  cat(sprintf("%-27s | Syn10=%.4f | UCI4=%.4f | All14=%.4f | ExK=%4.1f%% | MAEK=%.2f | Agree=%2d/14\n",
      cfg$name, mean(sub$ARI[sub$Suite == "Syn"]), mean(sub$ARI[sub$Suite == "UCI"]),
      mean(sub$ARI), 100 * mean(sub$Delta_K == 0L), mean(abs(sub$Delta_K)), sum(sub$K_hat == def_sub$K_hat)))
}
cat("--- Unprofiled Diffusion-DEFI (100% Likelihood-Free) ---\n")
for (cfg in configs) {
  sub <- anc_df[anc_df$Anchor_Config == cfg$name, ]
  cat(sprintf("%-27s | Syn10=%.4f | UCI4=%.4f | All14=%.4f | ExK=%4.1f%% | MAEK=%.2f | Agree=%2d/14\n",
      cfg$name, mean(sub$ARI_Unprof[sub$Suite == "Syn"]), mean(sub$ARI_Unprof[sub$Suite == "UCI"]),
      mean(sub$ARI_Unprof), 100 * mean(sub$Delta_K_Unprof == 0L), mean(abs(sub$Delta_K_Unprof)),
      sum(sub$K_hat_Unprof == def_sub$K_hat_Unprof)))
}

# =============================================================================
# PART B: Pillar Decomposition on Table G.1 Extended 8 Datasets (Diffusion-Gram)
# =============================================================================
cat("\n=== PART B: Diffusion-DEFI-HC Pillar Decomposition on Table G.1 (K = 2 vs 3 vs 4) ===\n")
data(wine, package="doBy"); data(HouseVotes84, package="mlbench"); data(Ionosphere, package="mlbench")
hv_clean <- na.omit(HouseVotes84)
hv_X <- scale(as.matrix(sapply(hv_clean[, -1], function(col) as.numeric(as.factor(col)))))
hv_y <- as.integer(as.factor(hv_clean$Class))
iono_num <- apply(Ionosphere[, -ncol(Ionosphere)], 2, function(col) as.numeric(as.character(col)))
iono_X <- scale(iono_num[, apply(iono_num, 2, sd) > 1e-10])
ext8 <- list(
  Iris         = list(X=scale(as.matrix(iris[,1:4])), y=as.integer(iris$Species)),
  Wine         = list(X=scale(as.matrix(wine[,-1])),  y=as.integer(as.factor(wine$Cult))),
  WingNut      = list(X=as.matrix(WingNut$Data),      y=as.integer(as.factor(WingNut$Cls))),
  HouseVotes84 = list(X=hv_X,                         y=hv_y),
  Ionosphere   = list(X=iono_X, y=as.integer(as.factor(Ionosphere$Class))),
  BreastCancer = list(X=scale(bc_X), y=bc_y),
  Thyroid      = list(X=scale(as.matrix(thyroid[,-1])), y=as.integer(as.factor(thyroid$Diagnosis))),
  Banknote     = list(X=scale(as.matrix(banknote[,-1])), y=as.integer(as.factor(banknote$Status)))
)

diag_rows <- list()
for (dn in names(ext8)) {
  X <- ext8[[dn]]$X; y <- ext8[[dn]]$y; N <- nrow(X); P <- ncol(X); kt <- length(unique(y))
  dmat <- as.matrix(dist(X))
  dg <- build_diffusion_gram_cpp(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0)
  W_lap <- dg$W_loc; deg <- dg$deg; W2 <- dg$W2; Hg <- dg$Hg
  ya <- make_anchor(X, "Mclust", 0.10, seed = 23L)
  hc <- hclust(as.dist(dmat), method = "ward.D2")
  for (kk in 2:4) {
    cl <- cutree(hc, kk)
    if (any(table(cl) < 2L)) next
    dc <- eval_defi_decomp(W2, W_lap, deg, cl, ya, Hg, P)
    diag_rows[[length(diag_rows)+1]] <- data.frame(
      Dataset = dn, N = N, P = P, K_true = kt, K = kk,
      ARI = adjustedRandIndex(cl, y),
      J_total = dc$total, J_spec = dc$j_spec, J_cod = dc$j_cod,
      J_rel = dc$j_rel, J_dim = dc$j_dim, J_bal = dc$j_bal, J_grp = dc$j_grp,
      stringsAsFactors = FALSE
    )
  }
}
diag_df <- do.call(rbind, diag_rows)
write.csv(diag_df, "data/defi_hc_collapse_diagnosis.csv", row.names = FALSE)
for (dn in c("Wine", "Thyroid", "Iris", "HouseVotes84")) {
  sub <- diag_df[diag_df$Dataset == dn, ]
  cat(sprintf("\n-- %s (P=%d, K*=%d) --\n", dn, sub$P[1], sub$K_true[1]))
  print(sub[, c("K","ARI","J_total","J_spec","J_cod","J_rel","J_dim","J_bal","J_grp")], digits = 4, row.names = FALSE)
}
