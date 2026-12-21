# ==============================================================================
# Example 05: Time-Series & Spatiotemporal Regime Inference (Dep-Soft-DEFI)
# ==============================================================================
# Demonstrates:
#   1. Exact Kronecker factorization of Bretherton/Renyi-2 N_eff(C_S (x) C_T).
#   2. Regime-switching recovery on `datasets::Nile` (1898 Aswan Dam break).
#   3. Type-I null protection on a strongly autocorrelated stationary AR(1).
#   4. Spatiotemporal Potts-HMRF regime selection on a 3-zone spatial field.
# ==============================================================================

library(DEFI)

cat("=== Example 05: Dep-Soft-DEFI-2-ICL Time Series & Spatiotemporal ===\n")

# 1. Exact Kronecker Factorization
C_S <- 0.7^abs(outer(1:10, 1:10, "-"))
C_T <- 0.85^abs(outer(1:12, 1:12, "-"))
nS <- defi_neff_renyi2(C_S)$N_eff_renyi2
nT <- defi_neff_renyi2(C_T)$N_eff_renyi2
nST <- defi_neff_renyi2(kronecker(C_S, C_T))$N_eff_renyi2
cat(sprintf("Kronecker N_eff check: S_eff*T_eff = %.6f | N_eff(C_S x C_T) = %.6f | diff = %.2e\n",
            nS * nT, nST, abs(nST - nS * nT)))

# 2. Classic Nile River Flow (1871-1970)
fit_nile <- select_ts_defi(as.numeric(datasets::Nile), max_k = 4L, seed = 42L)
print(fit_nile)
chg_yr <- 1870L + which(diff(fit_nile$classification) != 0L)
cat(sprintf("Nile detected regime transition year(s): %s (Aswan Dam: 1898)\n",
            paste(chg_yr, collapse = ", ")))

# 3. Stationary AR(1) Null (phi = 0.85, K_true = 1)
set.seed(42)
y_ar1 <- as.numeric(arima.sim(list(ar = 0.85), n = 180L))
fit_ar1 <- select_ts_defi(y_ar1, max_k = 4L, seed = 42L)
cat(sprintf("Stationary AR(1) Null (phi=0.85): T_eff = %.1f | Selected K* = %d (expected 1)\n",
            fit_ar1$T_eff, fit_ar1$K))

# 4. Spatiotemporal 3-Zone Spatial Field (10 x 10 grid)
set.seed(15)
grid <- as.matrix(expand.grid(x = seq(0, 1, length.out = 10L),
                              y = seq(0, 1, length.out = 10L)))
z_true <- ifelse(grid[, 1] < 0.35, 1L, ifelse(grid[, 2] < 0.5, 2L, 3L))
means_z <- rbind(c(-2.5, 0.0), c(2.0, -2.0), c(2.0, 2.5))
F_mat <- means_z[z_true, ] + matrix(rnorm(200, 0, 0.45), 100L, 2L)

fit_st <- select_spatiotemporal_defi(F_mat, grid, max_k = 5L, seed = 15L)
print(fit_st)
cat(sprintf("Spatiotemporal 3-Zone Field: K_hat = %d | ARI = %.4f\n",
            fit_st$K, defi_ari(fit_st$classification, z_true)))
