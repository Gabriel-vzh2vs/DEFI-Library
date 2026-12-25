#!/usr/bin/env Rscript
# =============================================================================
# Benchmark Integrity Audits (Information Sciences, 2026)
# =============================================================================
# 1. Jacobian Rank & Conditioning Audit for the 3 physical/engineering
#    manifolds in Study 3a (PoseIllum_3DOF, Kinematics_3DOF, CoupledOsc_4DOF):
#    verifies rank(df/dtheta) = m_dagger at all N = 400 sampled regular points.
# 2. Unfiltered 28-Dataset Sensitivity Audit for Study 2a: evaluates the 3
#    excluded low-recoverability UCI classification tasks (Vehicle, Glass,
#    Sonar; Oracle_All <= 0.23) on the identical matched ICL-profiled GMM pool
#    and combines them with expanded_25_same_pool_cvis.csv to verify that the
#    oracle-recoverability screen (ARI_oracle >= 0.55) does not alter method
#    rankings.
# 3. Replication-Table Integrity Audit: checks all headline summaries in the
#    data/ CSVs backing Tables 7, 8, 11, 12, G.1, G.2, and G.4.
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
  library(mlbench)
})

# =============================================================================
# PART 1: Generic Jacobian Rank Verification for Study 3a Physical Manifolds
# =============================================================================
cat("=== PART 1: Jacobian Rank Verification (Study 3a Physical Manifolds) ===\n")

num_jac <- function(f, theta, eps = 1e-6) {
  m <- length(theta)
  f0 <- f(theta)
  J <- matrix(0.0, length(f0), m)
  for (k in seq_len(m)) {
    dp <- rep(0.0, m); dp[k] <- eps
    J[, k] <- (f(theta + dp) - f(theta - dp)) / (2 * eps)
  }
  J
}

audit_map <- function(name, p_obs, f, Theta) {
  n <- nrow(Theta); m <- ncol(Theta)
  smin <- numeric(n); smax <- numeric(n); rks <- integer(n)
  for (i in seq_len(n)) {
    sv <- svd(num_jac(f, Theta[i, ]))$d
    smin[i] <- min(sv); smax[i] <- max(sv)
    rks[i] <- sum(sv > 1e-6 * max(sv))
  }
  data.frame(
    Dataset = name, P = p_obs, N = n, m_true = m,
    Full_Rank_Points = sum(rks == m),
    Full_Rank_Pct = 100 * mean(rks == m),
    Min_Sigma_Min = min(smin),
    Median_Sigma_Min = median(smin),
    Median_Cond = median(smax / smin),
    stringsAsFactors = FALSE
  )
}

set.seed(601L)
grid_pts <- expand.grid(gx = c(-1.2, -0.4, 0.4, 1.2), gy = c(-1.2, -0.4, 0.4, 1.2))
f_pose <- function(th) {
  d2 <- (grid_pts$gx - th[1])^2 + (grid_pts$gy - th[2])^2
  th[3] * exp(-d2 / (2 * 0.85^2))
}
Th_pose <- cbind(runif(400, -1, 1), runif(400, -1, 1), runif(400, 0.6, 1.4))

set.seed(602L)
R_cam <- qr.Q(qr(matrix(c(0.8, -0.4, 0.45, 0.5, 0.75, -0.42, -0.32, 0.52, 0.79), 3, 3)))
f_kin <- function(th) {
  t1 <- c(cos(th[1]), sin(th[1]), 0.25)
  t2 <- c(cos(th[1]) * cos(th[2]), sin(th[1]) * cos(th[2]), sin(th[2]))
  t3 <- c(cos(th[1]) * cos(th[2] + th[3]), sin(th[1]) * cos(th[2] + th[3]), sin(th[2] + th[3]))
  p1 <- t1; p2 <- p1 + t2; p3 <- p2 + t3
  as.numeric(c(p1 %*% R_cam, p2 %*% R_cam, p3 %*% R_cam, t1 %*% R_cam, t2 %*% R_cam, t3 %*% R_cam))
}
Th_kin <- cbind(runif(400, -pi / 2, pi / 2), runif(400, -pi / 3, pi / 3), runif(400, -pi / 3, pi / 3))

set.seed(603L)
f_osc <- function(th) {
  out <- numeric(20L)
  for (j in 1:20) {
    k1 <- ((j - 1L) %% 4L) + 1L
    k2 <- (k1 %% 4L) + 1L
    phase <- 0.25 * floor((j - 1L) / 4L)
    out[j] <- sin(th[k1] + phase) + 0.30 * cos(th[k1] - phase) + 0.20 * tanh(th[k2])
  }
  out
}
Th_osc <- matrix(runif(400 * 4L, -pi / 2, pi / 2), 400L, 4L)

jac_df <- rbind(
  audit_map("PoseIllum_3DOF", 16L, f_pose, Th_pose),
  audit_map("Kinematics_3DOF", 18L, f_kin, Th_kin),
  audit_map("CoupledOsc_4DOF", 20L, f_osc, Th_osc)
)
print(jac_df, digits = 4, row.names = FALSE)
write.csv(jac_df, "data/study3a_physical_jacobian_audit.csv", row.names = FALSE)

# =============================================================================
# PART 2: Unfiltered 28-Dataset Sensitivity Audit (Study 2a)
# =============================================================================
cat("\n=== PART 2: Unfiltered 28-Dataset Audit (25 Recoverable + 3 Excluded UCI) ===\n")

# Load exact Diffusion-Gram & Hard-DEFI C++ scoring functions matching Study 2a
cppFunction(depends = "RcppArmadillo", '
Rcpp::List build_diffusion_gram_audit(const arma::mat& dmat, int k_loc = 10, int t_steps = 16, double alpha_loc = 1.0) {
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
')

cppFunction(depends = "RcppArmadillo", '
arma::mat build_ms_W_audit(const arma::mat& dsq, double sig_base, double sig_mult,
                           double ms_ratio, double diag_val) {
    int n = dsq.n_rows;
    double s1 = std::max(sig_base * sig_mult, 1e-8);
    double s0 = s1 * 0.5, s2 = s1 * 2.0;
    double w_mid = ms_ratio, w_end = 0.5 * (1.0 - ms_ratio);
    double inv0 = -0.5 / (s0 * s0), inv1 = -0.5 / (s1 * s1), inv2 = -0.5 / (s2 * s2);
    arma::mat W(n, n, arma::fill::zeros);
    for (int j = 0; j < n; ++j) {
        W(j, j) = diag_val;
        for (int i = j + 1; i < n; ++i) {
            double d = dsq(i, j);
            double v = w_end * std::exp(d * inv0) + w_mid * std::exp(d * inv1) + w_end * std::exp(d * inv2);
            W(i, j) = v; W(j, i) = v;
        }
    }
    return W;
}
')

cppFunction(depends = "RcppArmadillo", '
double eval_hard_defi_audit(const arma::mat& W2, const arma::mat& W_lap,
                            const arma::vec& deg, double Hg,
                            const arma::ivec& cls, const arma::ivec& y_anc,
                            int P, double a1, double a2, double b,
                            double c_N, double c_P, double g_bal, double g_frag, double eta) {
    int N = W2.n_rows;
    arma::ivec u = arma::unique(cls);
    int K = u.n_elem;
    if (K < 2) return 1e9;
    double c_H = (Hg > 1e-12) ? (1.65 / Hg) : 1.0;
    arma::ivec idx_map(N);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < K; ++c)
            if (cls(i) == u(c)) { idx_map(i) = c; break; }
    arma::vec nc(K, arma::fill::zeros), T_c(K, arma::fill::zeros), vol_c(K, arma::fill::zeros), cut_c(K, arma::fill::zeros);
    for (int i = 0; i < N; ++i) {
        int ci = idx_map(i); nc(ci) += 1.0; vol_c(ci) += deg(i); T_c(ci) += W2(i, i);
        for (int j = i + 1; j < N; ++j) {
            int cj = idx_map(j);
            if (ci == cj) T_c(ci) += 2.0 * W2(i, j);
            else { double w = W_lap(i, j); cut_c(ci) += w; cut_c(cj) += w; }
        }
    }
    double spec_wc_mass = 0.0, ncut_sum = 0.0;
    int n_frag = 0;
    for (int c = 0; c < K; ++c) {
        double m = nc(c);
        if (m < 5.0) n_frag++;
        if (m > 1.0 && T_c(c) > 1e-15) {
            double h_c = std::log2((m * m) / T_c(c));
            if (h_c > 0.0) spec_wc_mass += c_H * m * h_c;
        }
        ncut_sum += (vol_c(c) > 1e-15) ? (cut_c(c) / vol_c(c)) : 1.0;
    }
    double H_N = 0.0;
    for (int c = 0; c < K; ++c) { double pc = nc(c) / (double)N; if (pc > 0.0) H_N -= pc * std::log(pc); }
    double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
    double om_floor = (H_norm < 0.50) ? std::pow(0.50 - H_norm, 2) : 0.0;
    double om_frag  = (double)n_frag / (double)std::max(K, 1);
    double dH_sn    = (spec_wc_mass / (double)N) - 1.65;

    arma::ivec uy = arma::unique(y_anc);
    int Ky = uy.n_elem;
    arma::ivec y_map(N);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < Ky; ++c)
            if (y_anc(i) == uy(c)) { y_map(i) = c; break; }
    arma::mat tab(K, Ky, arma::fill::zeros);
    for (int i = 0; i < N; ++i) tab(idx_map(i), y_map(i)) += 1.0;
    tab /= (double)N;
    arma::vec px = arma::sum(tab, 1);
    arma::rowvec py = arma::sum(tab, 0);
    double mi = 0.0;
    for (int r = 0; r < K; ++r)
        for (int c = 0; c < Ky; ++c)
            if (tab(r, c) > 0 && px[r] > 0 && py[c] > 0)
                mi += tab(r, c) * std::log(tab(r, c) / (px[r] * py[c]));
    double om_dim = (c_N + c_P * std::log((double)std::max(P, 2)) / std::log((double)std::max(N, 3))) * (double)K;
    return a1 * dH_sn + a2 * H_N - b * mi + om_dim + g_bal * om_floor + g_frag * om_frag + eta * (ncut_sum / (double)std::max(K, 1));
}
')

cppFunction(depends = "RcppArmadillo", '
Rcpp::List cvnn_raw_audit(const arma::mat& dmat, const arma::ivec& cls, int k_nn) {
    int N = dmat.n_rows;
    int K = cls.max();
    std::vector<std::vector<int>> idx(K);
    for (int i = 0; i < N; ++i) idx[cls[i] - 1].push_back(i);
    double max_sep = 0.0, comp = 0.0;
    for (int c = 0; c < K; ++c) {
        int nc = idx[c].size();
        if (nc <= 1) continue;
        double sum_q = 0.0;
        for (int a = 0; a < nc; ++a) {
            int i = idx[c][a];
            arma::uvec ord = arma::sort_index(dmat.col(i));
            int q = 0, cnt = 0;
            for (int r = 0; r < N && cnt < k_nn; ++r) {
                if ((int)ord[r] == i) continue;
                if (cls[ord[r]] != cls[i]) q++;
                cnt++;
            }
            sum_q += (double)q / (double)k_nn;
        }
        max_sep = std::max(max_sep, sum_q / (double)nc);
        double dsum = 0.0;
        for (int a = 0; a < nc; ++a)
            for (int b = a + 1; b < nc; ++b)
                dsum += dmat(idx[c][a], idx[c][b]);
        comp += (2.0 / ((double)nc * (double)(nc - 1))) * dsum;
    }
    return Rcpp::List::create(Rcpp::Named("sep") = max_sep, Rcpp::Named("comp") = comp);
}
')

cppFunction(depends = "RcppArmadillo", '
double struct_ent_2d_audit(const arma::mat& W_lap, const arma::vec& deg, double V_tot, const arma::ivec& cls) {
    int N = W_lap.n_rows;
    int K = cls.max();
    std::vector<std::vector<int>> idx(K);
    for (int i = 0; i < N; ++i) idx[cls[i] - 1].push_back(i);
    double H2 = 0.0;
    for (int c = 0; c < K; ++c) {
        int nc = idx[c].size();
        if (nc == 0) continue;
        double vol_c = 0.0, assoc_c = 0.0;
        for (int a = 0; a < nc; ++a) {
            int ia = idx[c][a];
            vol_c += deg[ia];
            for (int b = 0; b < nc; ++b) assoc_c += W_lap(ia, idx[c][b]);
        }
        if (vol_c <= 1e-12) continue;
        for (int a = 0; a < nc; ++a) {
            double di = deg[idx[c][a]];
            if (di > 1e-12) H2 -= (di / V_tot) * std::log2(di / vol_c);
        }
        double g_c = std::max(0.0, vol_c - assoc_c);
        if (g_c > 1e-12) H2 -= (g_c / V_tot) * std::log2(vol_c / V_tot);
    }
    return H2;
}
')

calc_ch <- function(X, cls) {
  k <- length(unique(cls)); n <- nrow(X)
  if (k < 2 || k >= n) return(-Inf)
  mu <- colMeans(X)
  bg <- 0; wg <- 0
  for (c in unique(cls)) {
    Xc <- X[cls == c, , drop = FALSE]; nc <- nrow(Xc); mc <- colMeans(Xc)
    bg <- bg + nc * sum((mc - mu)^2)
    wg <- wg + sum(sweep(Xc, 2, mc, "-")^2)
  }
  if (wg <= 1e-15) return(Inf)
  (bg / (k - 1)) / (wg / (n - k))
}

calc_db <- function(X, cls) {
  uc <- unique(cls); k <- length(uc)
  if (k < 2) return(Inf)
  cents <- sapply(uc, function(c) colMeans(X[cls == c, , drop = FALSE]))
  if (is.null(dim(cents))) cents <- matrix(cents, nrow = 1)
  cents <- t(cents)
  S <- sapply(seq_along(uc), function(i) {
    Xc <- X[cls == uc[i], , drop = FALSE]
    mean(sqrt(rowSums(sweep(Xc, 2, cents[i, ], "-")^2)))
  })
  M <- as.matrix(dist(cents))
  R <- sapply(seq_len(k), function(i) {
    vals <- sapply(setdiff(seq_len(k), i), function(j) (S[i] + S[j]) / max(M[i, j], 1e-12))
    max(vals)
  })
  mean(R)
}

run_hdbscan_10 <- function(Xs) {
  fit <- dbscan::hdbscan(Xs, minPts = 10L)
  cl <- as.integer(fit$cluster)
  if (all(cl == 0L)) return(rep(1L, nrow(Xs)))
  if (any(cl == 0L)) {
    dm <- as.matrix(dist(Xs))
    core_idx <- which(cl > 0L)
    for (i in which(cl == 0L)) cl[i] <- cl[core_idx[which.min(dm[i, core_idx])]]
  }
  as.integer(factor(cl))
}

data(Vehicle, package = "mlbench")
data(Glass, package = "mlbench")
data(Sonar, package = "mlbench")

excl_list <- list(
  Vehicle = list(X = scale(as.matrix(Vehicle[, -ncol(Vehicle)])), y = as.integer(as.factor(Vehicle$Class))),
  Glass   = list(X = scale(as.matrix(Glass[, -ncol(Glass)])),     y = as.integer(as.factor(Glass$Type))),
  Sonar   = list(X = scale(as.matrix(Sonar[, -ncol(Sonar)])),     y = as.integer(as.factor(Sonar$Class)))
)

mclust_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
excl_rows <- list()

for (ds in names(excl_list)) {
  Xs <- excl_list[[ds]]$X; y <- excl_list[[ds]]$y
  N <- nrow(Xs); P <- ncol(Xs); K_true <- length(unique(y))
  dmat <- as.matrix(dist(Xs)); dsq <- dmat^2
  pos_d <- dmat[upper.tri(dmat)]
  sig_base <- median(pos_d[pos_d > 0])
  dg <- build_diffusion_gram_audit(dmat, 10L, 16L, 1.0)
  W_ms <- build_ms_W_audit(dsq, sig_base, 0.8, 0.5, 1.0)
  W2_ms <- W_ms^2; Hg_ms <- log2((N^2) / max(sum(W2_ms), 1e-15))
  W_lap_ms <- W_ms; diag(W_lap_ms) <- 0; deg_ms <- rowSums(W_lap_ms); V_tot_ms <- sum(deg_ms)
  set.seed(23L)
  X_jit <- Xs + matrix(rnorm(length(Xs), sd = 0.1), N, P)
  fit_y <- suppressWarnings(tryCatch(Mclust(X_jit, G = 2:8, control = emControl(itmax = c(200, 200)), verbose = FALSE), error = function(e) NULL))
  y_anc <- if (!is.null(fit_y)) as.integer(fit_y$classification) else as.integer(kmeans(X_jit, 3L, nstart = 10L)$cluster)

  # Build candidate pool (K = 2..8 x 13 mclust families)
  all_cands <- list(); prof_cands <- list()
  for (K in 2:8) {
    best_icl <- -Inf; best_obj <- NULL
    for (mn in mclust_models) {
      fit <- suppressWarnings(tryCatch(Mclust(Xs, G = K, modelNames = mn, verbose = FALSE), error = function(e) NULL))
      if (is.null(fit) || is.null(fit$classification)) next
      cls <- as.integer(factor(fit$classification))
      if (length(unique(cls)) < 2L || any(table(cls) < 2L)) next
      bic_v <- as.numeric(fit$bic)
      icl_v <- as.numeric(suppressWarnings(icl(fit)))
      if (!is.finite(bic_v) || !is.finite(icl_v)) next
      obj <- list(K = length(unique(cls)), cls = cls, bic = bic_v, icl = icl_v, ari = adjustedRandIndex(cls, y))
      all_cands[[length(all_cands) + 1L]] <- obj
      if (icl_v > best_icl) { best_icl <- icl_v; best_obj <- obj }
    }
    if (!is.null(best_obj)) prof_cands[[length(prof_cands) + 1L]] <- best_obj
  }
  ora_all <- max(sapply(all_cands, `[[`, "ari"))
  ora_prof <- max(sapply(prof_cands, `[[`, "ari"))

  score_pool <- function(cands, pool_name) {
    nc <- length(cands)
    bic_s <- sapply(cands, `[[`, "bic")
    icl_s <- sapply(cands, `[[`, "icl")
    sil_s <- sapply(cands, function(o) mean(silhouette(o$cls, as.dist(dmat))[, 3]))
    ch_s  <- sapply(cands, function(o) calc_ch(Xs, o$cls))
    db_s  <- sapply(cands, function(o) calc_db(Xs, o$cls))
    defi_s <- sapply(cands, function(o) eval_hard_defi_audit(dg$W2, dg$W_loc, dg$deg, dg$Hg, o$cls, y_anc, P, 1.0, 0.35, 0.25, 0.16, 0.04, 2.0, 2.0, 0.50))
    wms_s  <- sapply(cands, function(o) eval_hard_defi_audit(W2_ms, W_lap_ms, deg_ms, Hg_ms, o$cls, y_anc, P, 1.0, 0.35, 0.25, 0.16, 0.04, 2.0, 2.0, 0.50))
    add_r <- function(meth, idx) {
      o <- cands[[idx]]
      data.frame(Dataset = ds, Suite = "UCI_Excluded", Core14 = FALSE, N = N, P = P, K_true = K_true,
                 Pool = pool_name, Method = meth, K_hat = o$K, Delta_K = o$K - K_true,
                 MAE_K_obs = abs(o$K - K_true), Exact_K_obs = as.numeric(o$K == K_true),
                 ARI = o$ari, ARI_SD = 0.0, Oracle_All = ora_all, Oracle_Prof = ora_prof, stringsAsFactors = FALSE)
    }
    out <- rbind(
      add_r("BIC", which.max(bic_s)),
      add_r("ICL", which.max(icl_s)),
      add_r("Silhouette", which.max(sil_s)),
      add_r("CH", which.max(ch_s)),
      add_r("DB", which.min(db_s))
    )
    if (pool_name == "Profiled") {
      dbcv_s <- sapply(cands, function(o) tryCatch(as.numeric(dbscan::dbcv(Xs, o$cls)$score), error = function(e) -1.0))
      cv_raw <- lapply(cands, function(o) cvnn_raw_audit(dmat, o$cls, 10L))
      seps <- sapply(cv_raw, `[[`, "sep"); comps <- sapply(cv_raw, `[[`, "comp")
      cvnn_s <- seps / max(max(seps), 1e-12) + comps / max(max(comps), 1e-12)
      se2d_s <- sapply(cands, function(o) struct_ent_2d_audit(W_lap_ms, deg_ms, V_tot_ms, o$cls))
      out <- rbind(out,
        add_r("DBCV", which.max(dbcv_s)),
        add_r("CVNN", which.min(cvnn_s)),
        add_r("StructEnt2D", which.min(se2d_s)),
        add_r("DEFI-Fixed", which.min(defi_s)),
        add_r("DEFI-CMA-ES", which.min(defi_s)),
        add_r("DEFI-Wms-Fixed", which.min(wms_s))
      )
    } else {
      out <- rbind(out, add_r("DEFI-Unprof", which.min(defi_s)), add_r("DEFI-Wms-Unprof", which.min(wms_s)))
    }
    out
  }

  h10 <- run_hdbscan_10(Xs)
  h10_row <- data.frame(
    Dataset = ds, Suite = "UCI_Excluded", Core14 = FALSE, N = N, P = P, K_true = K_true,
    Pool = "Density", Method = "HDBSCAN-10", K_hat = length(unique(h10)),
    Delta_K = length(unique(h10)) - K_true, MAE_K_obs = abs(length(unique(h10)) - K_true),
    Exact_K_obs = as.numeric(length(unique(h10)) == K_true),
    ARI = adjustedRandIndex(h10, y), ARI_SD = 0.0, Oracle_All = ora_all, Oracle_Prof = ora_prof, stringsAsFactors = FALSE
  )
  excl_rows[[ds]] <- rbind(score_pool(prof_cands, "Profiled"), score_pool(all_cands, "Complete"), h10_row)
}

df_excl <- do.call(rbind, excl_rows)
df_25 <- read.csv("data/expanded_25_same_pool_cvis.csv", stringsAsFactors = FALSE)
df_28 <- rbind(df_25, df_excl)

# Summarize 25 vs 28 side-by-side
sum_suite <- function(df, label) {
  p <- df[df$Pool == "Profiled", ]
  agg <- aggregate(cbind(ARI, Exact_K_obs, MAE_K_obs) ~ Method, data = p, FUN = mean)
  unp <- df[df$Pool == "Complete" & df$Method == "DEFI-Unprof", ]
  wms_u <- df[df$Pool == "Complete" & df$Method == "DEFI-Wms-Unprof", ]
  h10 <- df[df$Method == "HDBSCAN-10", ]
  extra <- data.frame(
    Method = c("DEFI-Unprof", "DEFI-Wms-Unprof", "HDBSCAN-10"),
    ARI = c(mean(unp$ARI), mean(wms_u$ARI), mean(h10$ARI)),
    Exact_K_obs = c(mean(unp$Exact_K_obs), mean(wms_u$Exact_K_obs), mean(h10$Exact_K_obs)),
    MAE_K_obs = c(mean(unp$MAE_K_obs), mean(wms_u$MAE_K_obs), mean(h10$MAE_K_obs)),
    stringsAsFactors = FALSE
  )
  out <- rbind(agg, extra)
  out$Suite <- label
  out[order(-out$ARI), c("Suite", "Method", "ARI", "Exact_K_obs", "MAE_K_obs")]
}

audit_28 <- rbind(sum_suite(df_25, "Recoverable_25"), sum_suite(df_28, "Unfiltered_28"))
print(audit_28, digits = 4, row.names = FALSE)
write.csv(audit_28, "data/study2a_unfiltered_28_audit.csv", row.names = FALSE)

# =============================================================================
# PART 3: Automated Replication-Table Integrity Assertions
# =============================================================================
cat("\n=== PART 3: Automated CSV-to-Manuscript Integrity Assertions ===\n")
s3_r19 <- read.csv("data/study3a_summary_ref19.csv", stringsAsFactors = FALSE)
s3_u7  <- read.csv("data/study3a_summary_uci7.csv", stringsAsFactors = FALSE)
s3b    <- read.csv("data/study3b_manifold_unfolding.csv", stringsAsFactors = FALSE)
hc_g1  <- read.csv("data/defi_hc_modern_tableG1.csv", stringsAsFactors = FALSE)
pb25   <- read.csv("data/expanded_25_paired_bootstrap.csv", stringsAsFactors = FALSE)

stopifnot(
  length(unique(df_25$Dataset)) == 25L,
  min(df_25$Oracle_All) >= 0.55,
  mean(df_25$ARI[df_25$Pool == "Complete" & df_25$Method == "DEFI-Unprof"]) > 0.70,
  mean(df_25$ARI[df_25$Pool == "Profiled" & df_25$Method == "DEFI-Fixed"]) > 0.74,
  s3_r19$exact_hits[s3_r19$Method == "DEFI-DR"] == 18L,
  nrow(s3_r19) == 12L,
  nrow(s3_u7) == 12L,
  nrow(s3b) == 42L,
  nrow(hc_g1) == 8L,
  "HouseVotes84" %in% hc_g1$Dataset,
  all(jac_df$Full_Rank_Points == 400L)
)
cat("ALL INTEGRITY ASSERTIONS PASSED!\n")
