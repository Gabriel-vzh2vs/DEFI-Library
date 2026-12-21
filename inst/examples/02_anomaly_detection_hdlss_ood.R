# ==============================================================================
# Example 02: High-Dimensional & Off-Subspace Anomaly Detection (AD-Soft-DEFI)
# ==============================================================================
# Demonstrates:
#   1. Marchenko-Pastur dual-Gram optimal shrinkage (`build_mp_denoised_W()`)
#      restoring pairwise distance contrast in HDLSS (p = 200 >> N = 120).
#   2. Exact dual-Gram Renyi-2 Participation Ratio (`defi_participation_ratio()`).
#   3. Multi-channel dimensionality & OOD anomaly detection
#      (`detect_dim_anomalies_defi()`).
# ==============================================================================

library(DEFI)

cat("=== Example 02: HDLSS & Off-Subspace Dimensionality Anomaly Detection ===\n")
set.seed(2026)

N_in <- 110L
N_out <- 10L
p <- 200L
d_true <- 3L

# Low-dimensional 3D manifold embedded in R^200 + isotropic noise
B <- qr.Q(qr(matrix(rnorm(p * d_true), p, d_true)))
Z <- matrix(rnorm(N_in * d_true, 0, 2.5), N_in, d_true)
X_in <- Z %*% t(B) + matrix(rnorm(N_in * p, 0, 0.25), N_in, p)

# Off-subspace OOD anomalies with elevated perpendicular energy
X_out <- matrix(rnorm(N_out * p, 0, 0.9), N_out, p)
X <- rbind(X_in, X_out)
is_anom <- c(rep(0L, N_in), rep(1L, N_out))

mp <- build_mp_denoised_W(X_in, auto_mp = TRUE)
cat(sprintf(
    "MP Dual Shrinkage (p = %d, N = %d): spikes = %d | dist CV raw = %.4f -> MP = %.4f\n",
    p, N_in, mp$n_spikes, mp$dist_cv_raw, mp$dist_cv_mp
))

ad <- detect_dim_anomalies_defi(X, K_fixed = 1L, seed = 42L)
print(ad)
cat(sprintf(
    "OOD Detection Performance: ROC-AUC = %.4f | PR-AUC = %.4f\n",
    defi_roc_auc(ad$score_unified, is_anom),
    defi_pr_auc(ad$score_unified, is_anom)
))
