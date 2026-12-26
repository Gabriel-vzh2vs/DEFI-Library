#!/usr/bin/env Rscript
# =============================================================================
# Paired Bootstrap Uncertainty Analysis Over Datasets (Sampling Unit = Dataset)
# =============================================================================
# Computes nonparametric paired bootstrap 95% percentile CIs (B = 10,000,
# set.seed(2026)), direction-aware paired win/tie/loss counts (Wins = A better,
# Losses = B better), exact two-sided Wilcoxon signed-rank p-values (exact
# enumeration over all 2^m sign assignments on m <= 20 non-zero pairs), and
# family-wise Holm-adjusted p-values across Studies 2b, 2c, and 3a.
# =============================================================================

set.seed(2026)

B <- 10000L

# Exact two-sided Wilcoxon signed-rank p-value on non-zero differences
# Handles tied non-zero absolute magnitudes exactly via enumeration when m <= 20.
exact_wilcoxon_signed_rank_p <- function(d, tol = 1e-12) {
  nz <- d[abs(d) > tol]
  m <- length(nz)
  if (m == 0L) return(1.0)
  r <- rank(abs(nz))
  W_obs <- sum(r[nz > 0])
  W_tot <- sum(r)
  # Distance from symmetry center W_tot / 2 (two-sided)
  dev_obs <- abs(W_obs - 0.5 * W_tot)

  if (m <= 20L) {
    # Exact distribution of W = sum_{j=1}^m s_j r_j, s_j in {0, 1}
    # Dynamic programming via exact integer counts on 2*r (half-integer ranks -> integers)
    r2 <- as.integer(round(2 * r))
    max_s <- sum(r2)
    counts <- numeric(max_s + 1L)
    counts[1L] <- 1.0
    for (rk in r2) {
      counts[(rk + 1L):(max_s + 1L)] <- counts[(rk + 1L):(max_s + 1L)] + counts[1L:(max_s + 1L - rk)]
    }
    vals <- (0:max_s) / 2.0
    devs <- abs(vals - 0.5 * W_tot)
    p_exact <- sum(counts[devs >= dev_obs - 1e-12]) / (2^m)
    return(min(1.0, p_exact))
  }
  as.numeric(suppressWarnings(wilcox.test(nz, mu = 0, exact = FALSE)$p.value))
}

paired_boot_summary <- function(x, y, label, suite, metric, family,
                                higher_is_better = TRUE, B = 10000L, tol = 1e-12) {
  d <- x - y
  n <- length(d)
  mean_x <- mean(x)
  mean_y <- mean(y)
  delta  <- mean(d)

  # Nonparametric paired bootstrap resampling dataset indices with replacement
  boot_means <- numeric(B)
  for (b in seq_len(B)) {
    idx <- sample.int(n, size = n, replace = TRUE)
    boot_means[b] <- mean(d[idx])
  }
  ci_lo <- as.numeric(quantile(boot_means, probs = 0.025, names = FALSE))
  ci_hi <- as.numeric(quantile(boot_means, probs = 0.975, names = FALSE))
  boot_se <- sd(boot_means)

  # Direction-aware Win/Tie/Loss counts (Wins = A better than B)
  if (higher_is_better) {
    wins   <- sum(d > tol)
    losses <- sum(d < -tol)
  } else {
    wins   <- sum(d < -tol)
    losses <- sum(d > tol)
  }
  ties <- sum(abs(d) <= tol)

  p_wilcox <- exact_wilcoxon_signed_rank_p(d, tol = tol)

  data.frame(
    Suite            = suite,
    Family           = family,
    Metric           = metric,
    Higher_Is_Better = higher_is_better,
    Comparison       = label,
    N_datasets       = n,
    Mean_A           = mean_x,
    Mean_B           = mean_y,
    Delta            = delta,
    Boot_SE          = boot_se,
    CI95_Lo          = ci_lo,
    CI95_Hi          = ci_hi,
    Wins             = wins,
    Ties             = ties,
    Losses           = losses,
    Wilcox_p_exact   = p_wilcox,
    stringsAsFactors = FALSE
  )
}

# -----------------------------------------------------------------------------
# 1. Load Study 2b Data (14 Datasets: 10 Synthetic + 4 UCI)
# -----------------------------------------------------------------------------
sp_all   <- read.csv("data/same_pool_cvi_and_optimizers.csv", stringsAsFactors = FALSE)
sp_prof  <- read.csv("data/same_profiled_pool_cvis.csv", stringsAsFactors = FALSE)
hdb10_df <- read.csv("data/hdbscan_fixed_minpts10.csv", stringsAsFactors = FALSE)
hdb_df   <- read.csv("data/hdbscan_dbcv_tuned.csv", stringsAsFactors = FALSE)
ref_df   <- read.csv("data/audit_refinement_four_regimes.csv", stringsAsFactors = FALSE)

datasets_14 <- sp_prof$Dataset
stopifnot(length(datasets_14) == 14L)

get_vec <- function(df, method_name, col_name = "ARI") {
  sub <- df[df$Method == method_name, ]
  sub <- sub[match(datasets_14, sub$Dataset), ]
  stopifnot(all(sub$Dataset == datasets_14))
  sub[[col_name]]
}

# Profiled-pool ARIs (all 14 datasets on identical within-K ICL-profiled pool)
# Pull 20-seed 3D Diffusion-CMA-ES from expanded_25_same_pool_cvis.csv for full consistency
exp25 <- read.csv("data/expanded_25_same_pool_cvis.csv", stringsAsFactors = FALSE)
get_exp14 <- function(pool_nm, meth_nm, col_nm = "ARI") {
  sub <- exp25[exp25$Pool == pool_nm & exp25$Method == meth_nm, ]
  sub <- sub[match(datasets_14, sub$Dataset), ]
  stopifnot(all(sub$Dataset == datasets_14))
  sub[[col_nm]]
}
defi_fix_prof    <- get_exp14("Profiled", "DEFI-Fixed",  "ARI")
defi_cma_prof    <- get_exp14("Profiled", "DEFI-CMA-ES", "ARI")
defi_fix_all     <- get_exp14("Complete", "DEFI-Unprof", "ARI")

defi_fix_prof_dk <- abs(get_exp14("Profiled", "DEFI-Fixed",  "Delta_K"))
defi_cma_prof_dk <- abs(get_exp14("Profiled", "DEFI-CMA-ES", "Delta_K"))
defi_fix_all_dk  <- abs(get_exp14("Complete", "DEFI-Unprof", "Delta_K"))

# Complete-pool classical CVIs
bic_all <- get_vec(sp_all, "GMM (BIC)", "ARI")
icl_all <- get_vec(sp_all, "GMM (ICL)", "ARI")
sil_all <- get_vec(sp_all, "Silhouette (GMM Pool)", "ARI")
ch_all  <- get_vec(sp_all, "Calinski-Harabasz (GMM Pool)", "ARI")
db_all  <- get_vec(sp_all, "Davies-Bouldin (GMM Pool)", "ARI")

# Matched ICL-profiled classical CVIs
bic_p <- sp_prof$BIC_P
icl_p <- sp_prof$ICL_P
sil_p <- sp_prof$Sil_P
ch_p  <- sp_prof$CH_P
db_p  <- sp_prof$DB_P

bic_p_dk <- abs(sp_prof$BIC_dk)
icl_p_dk <- abs(sp_prof$ICL_dk)
sil_p_dk <- abs(sp_prof$Sil_dk)
ch_p_dk  <- abs(sp_prof$CH_dk)
db_p_dk  <- abs(sp_prof$DB_dk)

# Standardized HDBSCAN (minPts=10, NN-Assigned) and DBCV-tuned from raw CSVs
hdb10_ari    <- hdb10_df$ARI[match(datasets_14, hdb10_df$Dataset)]
hdb_dbcv_ari <- hdb_df$ARI[match(datasets_14, hdb_df$Dataset)]
stopifnot(!any(is.na(hdb10_ari)), !any(is.na(hdb_dbcv_ari)))

rows <- list()

# Study 2b: Matched ICL-Profiled Pool (14 datasets) - DEFI-Fixed vs CVIs (ARI, higher = better)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, sil_p, "DEFI-Fixed vs Silhouette (Profiled)", "Study 2b (14, Matched Profiled)", "ARI", "2b_Fixed_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, ch_p,  "DEFI-Fixed vs CH (Profiled)",         "Study 2b (14, Matched Profiled)", "ARI", "2b_Fixed_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, icl_p, "DEFI-Fixed vs ICL (Profiled)",        "Study 2b (14, Matched Profiled)", "ARI", "2b_Fixed_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, db_p,  "DEFI-Fixed vs DB (Profiled)",         "Study 2b (14, Matched Profiled)", "ARI", "2b_Fixed_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, bic_p, "DEFI-Fixed vs BIC (Profiled)",        "Study 2b (14, Matched Profiled)", "ARI", "2b_Fixed_Profiled_ARI", TRUE, B)

# Study 2b: Matched ICL-Profiled Pool (14 datasets) - DEFI-CMA-ES vs CVIs (ARI, higher = better)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, sil_p, "DEFI-CMA-ES vs Silhouette (Profiled)", "Study 2b (14, Matched Profiled)", "ARI", "2b_CMAES_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, ch_p,  "DEFI-CMA-ES vs CH (Profiled)",         "Study 2b (14, Matched Profiled)", "ARI", "2b_CMAES_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, icl_p, "DEFI-CMA-ES vs ICL (Profiled)",        "Study 2b (14, Matched Profiled)", "ARI", "2b_CMAES_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, db_p,  "DEFI-CMA-ES vs DB (Profiled)",         "Study 2b (14, Matched Profiled)", "ARI", "2b_CMAES_Profiled_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, bic_p, "DEFI-CMA-ES vs BIC (Profiled)",        "Study 2b (14, Matched Profiled)", "ARI", "2b_CMAES_Profiled_ARI", TRUE, B)

# Study 2b: Matched ICL-Profiled Pool - MAE(K) differences (DEFI - competitor, negative = DEFI better)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof_dk, sil_p_dk, "DEFI-Fixed vs Silhouette (Profiled)", "Study 2b (14, Matched Profiled)", "MAE(K)", "2b_Fixed_Profiled_MAEK", FALSE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof_dk, ch_p_dk,  "DEFI-Fixed vs CH (Profiled)",         "Study 2b (14, Matched Profiled)", "MAE(K)", "2b_Fixed_Profiled_MAEK", FALSE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof_dk, icl_p_dk, "DEFI-Fixed vs ICL (Profiled)",        "Study 2b (14, Matched Profiled)", "MAE(K)", "2b_Fixed_Profiled_MAEK", FALSE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof_dk, db_p_dk,  "DEFI-Fixed vs DB (Profiled)",         "Study 2b (14, Matched Profiled)", "MAE(K)", "2b_Fixed_Profiled_MAEK", FALSE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof_dk, bic_p_dk, "DEFI-Fixed vs BIC (Profiled)",        "Study 2b (14, Matched Profiled)", "MAE(K)", "2b_Fixed_Profiled_MAEK", FALSE, B)

# Study 2b: Profiling effect & CMA-ES geometry effect
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, defi_fix_all, "DEFI-Fixed (Profiled vs Unprofiled)", "Study 2b (14, Profiling Effect)", "ARI", "2b_Diagnostics", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, defi_fix_prof, "DEFI-CMA-ES vs DEFI-Fixed (Profiled)", "Study 2b (14, Geometry Search)", "ARI", "2b_Diagnostics", TRUE, B)

# Study 2b: Complete Unprofiled Pool (14 datasets) - DEFI-Unprofiled vs Unprofiled CVIs
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_all, sil_all, "DEFI-Unprofiled vs Silhouette (Complete)", "Study 2b (14, Complete Unprofiled)", "ARI", "2b_Complete_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_all, ch_all,  "DEFI-Unprofiled vs CH (Complete)",         "Study 2b (14, Complete Unprofiled)", "ARI", "2b_Complete_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_all, icl_all, "DEFI-Unprofiled vs ICL (Complete)",        "Study 2b (14, Complete Unprofiled)", "ARI", "2b_Complete_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_all, db_all,  "DEFI-Unprofiled vs DB (Complete)",         "Study 2b (14, Complete Unprofiled)", "ARI", "2b_Complete_ARI", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_all, bic_all, "DEFI-Unprofiled vs BIC (Complete)",        "Study 2b (14, Complete Unprofiled)", "ARI", "2b_Complete_ARI", TRUE, B)

# Study 2b: Cross-Paradigm HDBSCAN (14 datasets)
rows[[length(rows)+1]] <- paired_boot_summary(defi_fix_prof, hdb10_ari,    "DEFI-Fixed vs HDBSCAN (minPts=10)",   "Study 2b (14, Cross-Paradigm)", "ARI", "2b_CrossParadigm", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, hdb10_ari,    "DEFI-CMA-ES vs HDBSCAN (minPts=10)",  "Study 2b (14, Cross-Paradigm)", "ARI", "2b_CrossParadigm", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(defi_cma_prof, hdb_dbcv_ari, "DEFI-CMA-ES vs HDBSCAN (DBCV-tuned)", "Study 2b (14, Cross-Paradigm)", "ARI", "2b_CrossParadigm", TRUE, B)

# Study 2b: Refinement Audit (14 datasets)
ref_df <- ref_df[match(datasets_14, ref_df$Dataset), ]
sw_diff_acc <- ifelse(ref_df$dJ_diff_SWU < 0, ref_df$ARI_Swaps_Unguarded, ref_df$ARI_None)
sx_diff_acc <- ifelse(ref_df$dJ_diff_SU  < 0, ref_df$ARI_Simplex_Unguarded, ref_df$ARI_None)
rows[[length(rows)+1]] <- paired_boot_summary(sw_diff_acc, ref_df$ARI_None, "Hard-DEFI Swaps (W_diff) vs T0",   "Study 2b (14, Refinement)", "ARI", "2b_Refinement", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(sx_diff_acc, ref_df$ARI_None, "Hard-DEFI Simplex (W_diff) vs T0", "Study 2b (14, Refinement)", "ARI", "2b_Refinement", TRUE, B)

# -----------------------------------------------------------------------------
# 2. Study 2c: DEFI-HC (10 Synthetic, 14 Overall)
# -----------------------------------------------------------------------------
hc_df <- read.csv("data/defi_hc_modern_study2c.csv", stringsAsFactors = FALSE)
get_hc <- function(method_name, ds = datasets_14) {
  sub <- hc_df[hc_df$Method == method_name, ]
  sub <- sub[match(ds, sub$Dataset), ]
  stopifnot(all(sub$Dataset == ds))
  sub$ARI
}

syn_ds <- datasets_14[1:10]
rows[[length(rows)+1]] <- paired_boot_summary(get_hc("DEFI-HC Fixed (Ward)", syn_ds), get_hc("HC-Ward (Silhouette)", syn_ds), "DEFI-HC (Ward) vs Silhouette", "Study 2c (10 Syn, HC)", "ARI", "2c_HC", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(get_hc("DEFI-HC Fixed (Full)", syn_ds), get_hc("HC-Pool (Calinski-Har.)", syn_ds), "DEFI-HC (Full) vs CH", "Study 2c (10 Syn, HC)", "ARI", "2c_HC", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(get_hc("DEFI-HC Fixed (Full)", syn_ds), get_hc("HC-Pool (Silhouette)", syn_ds), "DEFI-HC (Full) vs Silhouette", "Study 2c (10 Syn, HC)", "ARI", "2c_HC", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(get_hc("DEFI-HC Fixed (Full)", datasets_14), get_hc("HC-Pool (Calinski-Har.)", datasets_14), "DEFI-HC (Full) vs CH", "Study 2c (14 All, HC)", "ARI", "2c_HC", TRUE, B)
rows[[length(rows)+1]] <- paired_boot_summary(get_hc("DEFI-HC Fixed (Full)", datasets_14), get_hc("HC-Pool (Silhouette)", datasets_14), "DEFI-HC (Full) vs Silhouette", "Study 2c (14 All, HC)", "ARI", "2c_HC", TRUE, B)

# -----------------------------------------------------------------------------
# 3. Study 3a: Reference Benchmarks (19) and Real-World UCI (7) [lower = better]
# -----------------------------------------------------------------------------
s3 <- read.csv("data/study3a_per_dataset.csv", stringsAsFactors = FALSE)
s3_ref <- s3[!is.na(s3$true_m), ]
s3_uci <- s3[s3$Tier == "UCI_Real", ]
ref_ds <- unique(s3_ref$Dataset)
uci_s3_ds <- unique(s3_uci$Dataset)

get_s3 <- function(df, method_name, ds, col) {
  sub <- df[df$Method == method_name, ]
  sub <- sub[match(ds, sub$Dataset), ]
  stopifnot(all(sub$Dataset == ds))
  sub[[col]]
}

for (comp in c("TEFI.vn", "Isomap (Elbow)", "Kaiser", "Parallel Analysis", "Velicer MAP", "Sparse PCA", "VAE")) {
  rows[[length(rows)+1]] <- paired_boot_summary(
    get_s3(s3_ref, "DEFI-DR", ref_ds, "abs_err"),
    get_s3(s3_ref, comp,      ref_ds, "abs_err"),
    paste0("DEFI-DR vs ", comp),
    "Study 3a (19 Ref)", "|Delta m|", "3a_Ref_AbsErr", FALSE, B
  )
  rows[[length(rows)+1]] <- paired_boot_summary(
    get_s3(s3_ref, "DEFI-DR", ref_ds, "geo_stress"),
    get_s3(s3_ref, comp,      ref_ds, "geo_stress"),
    paste0("DEFI-DR vs ", comp),
    "Study 3a (19 Ref)", "Geo. Stress", "3a_Ref_Stress", FALSE, B
  )
}
for (comp in c("TEFI.vn", "Isomap (Elbow)", "Kaiser", "Parallel Analysis", "Velicer MAP", "Sparse PCA", "VAE")) {
  rows[[length(rows)+1]] <- paired_boot_summary(
    get_s3(s3_uci, "DEFI-DR", uci_s3_ds, "geo_stress"),
    get_s3(s3_uci, comp,      uci_s3_ds, "geo_stress"),
    paste0("DEFI-DR vs ", comp),
    "Study 3a (7 UCI)", "Geo. Stress", "3a_UCI_Stress", FALSE, B
  )
}

res <- do.call(rbind, rows)

# Holm-Bonferroni adjusted p-values within each comparison family
res$Holm_p_family <- ave(res$Wilcox_p_exact, res$Family, FUN = function(p) p.adjust(p, method = "holm"))

# Exact 2-solver Westfall-Young step-down joint sign-flip permutation p-value (P = 20,000, seed 2026)
# for the 2-solver Hard-DEFI refinement family (Swaps & Simplex vs T0 on Core-14)
res$WY_p_family <- NA_real_
D_ref <- cbind(sw_diff_acc - ref_df$ARI_None, sx_diff_acc - ref_df$ARI_None)
n_ref <- nrow(D_ref); M_ref <- ncol(D_ref); P_perm <- 20000L
set.seed(2026)
obs_m_r <- colMeans(D_ref); obs_sd_r <- apply(D_ref, 2, sd)
obs_t_r <- ifelse(obs_sd_r > 1e-12, abs(obs_m_r / (obs_sd_r / sqrt(n_ref))), 0.0)
perm_t_r <- matrix(0.0, P_perm, M_ref)
for (p_i in seq_len(P_perm)) {
  Dp <- D_ref * sample(c(-1.0, 1.0), n_ref, replace = TRUE)
  pm <- colMeans(Dp)
  psd <- sqrt(colSums((Dp - matrix(pm, n_ref, M_ref, byrow = TRUE))^2) / (n_ref - 1))
  perm_t_r[p_i, ] <- ifelse(psd > 1e-12, abs(pm / (psd / sqrt(n_ref))), 0.0)
}
ord_r <- order(obs_t_r, decreasing = TRUE)
wy_ref <- numeric(M_ref)
for (idx_pos in seq_len(M_ref)) {
  max_rem <- apply(perm_t_r[, ord_r[idx_pos:M_ref], drop = FALSE], 1, max)
  p_step <- (1 + sum(max_rem >= obs_t_r[ord_r[idx_pos]] - 1e-12)) / (P_perm + 1)
  wy_ref[ord_r[idx_pos]] <- if (idx_pos == 1L) p_step else max(wy_ref[ord_r[idx_pos - 1L]], p_step)
}
ref_rows_idx <- which(res$Family == "2b_Refinement")
if (length(ref_rows_idx) == 2L) res$WY_p_family[ref_rows_idx] <- wy_ref

write.csv(res, "data/paired_bootstrap_uncertainty.csv", row.names = FALSE)

cat("\n=== EXACT 4-DECIMAL TABLE OUTPUT (B = 10,000, set.seed(2026)) ===\n")
for (i in seq_len(nrow(res))) {
  r <- res[i, ]
  cat(sprintf("%-34s | %-11s | %-41s | %+.4f | [%+.4f, %+.4f] | %2d/%2d/%2d | p=%.4f | p_H=%.4f\n",
      r$Suite, r$Metric, r$Comparison, r$Delta, r$CI95_Lo, r$CI95_Hi,
      r$Wins, r$Ties, r$Losses, r$Wilcox_p_exact, r$Holm_p_family))
}
