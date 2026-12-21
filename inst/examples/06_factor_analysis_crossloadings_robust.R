# ==============================================================================
# Example 06: Latent Factor Analysis (Cross-Loadings, Heavy Tails & MP Null)
# ==============================================================================
# Demonstrates:
#   1. Zero-factor Marchenko-Pastur null gating (m* = 0 on isotropic noise).
#   2. Cross-loading EFA dimensionality recovery (`soft_defi_factor_select()`).
#   3. Robust `select_factor_defi()` under Student-t3 tails + 5% aberrant rows.
# ==============================================================================

library(DEFI)

cat("=== Example 06: Soft-DEFI Latent Factor Analysis ===\n")
set.seed(2026)

# 1. Pure Zero-Factor Null (m_true = 0)
X_null <- matrix(rnorm(250 * 15), 250, 15)
f_null <- select_factor_defi(X_null, max_m = 5L)
cat(sprintf("Zero-Factor Null (p=15, N=250): m*_POVM = %d (MP null = %s)\n",
            f_null$m_povm, f_null$m0_null_triggered))

# 2. 3-Factor Model with 40% Cross-Loadings
n <- 300L
p <- 15L
L <- matrix(0.0, p, 3L)
L[1:5, 1] <- 0.78
L[6:10, 2] <- 0.78
L[11:15, 3] <- 0.78
L[c(1, 2, 6, 7, 11, 12), c(2, 3, 1, 3, 1, 2)] <- 0.35

F_sc <- matrix(rnorm(n * 3L), n, 3L)
X_cl <- F_sc %*% t(L) + matrix(rnorm(n * p, 0, 0.45), n, p)
f_cl <- soft_defi_factor_select(cor(X_cl), max_factors = 5L, q = 2.0)
cat(sprintf("40%% Cross-Loading EFA (m_true=3): Soft-DEFI m* = %d | Hard-DEFI m* = %d\n",
            f_cl$optimal_m_soft, f_cl$optimal_m_hard))

# 3. Heavy-Tailed Student-t3 Errors + 5% Aberrant Respondents
L0 <- matrix(0.0, p, 3L)
L0[1:5, 1] <- 0.78; L0[6:10, 2] <- 0.78; L0[11:15, 3] <- 0.78
X_t3 <- F_sc %*% t(L0) + matrix(rt(n * p, df = 3) * 0.35, n, p)
X_t3[1:15, ] <- matrix(rnorm(15 * p, 0, 6.0), 15, p)
f_rob <- select_factor_defi(X_t3, max_m = 5L, cor_method = "spearman_sin")
print(f_rob)
