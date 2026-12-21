test_that("select_factor_defi recovers m*=0 null, 3-factor cross-loadings, and heavy-tailed t3 data", {
    set.seed(2026)

    # 1. Zero-factor isotropic noise -> exact MP null m* = 0
    X_null <- matrix(rnorm(250 * 15), 250, 15)
    f_null <- select_factor_defi(X_null, max_m = 5L)
    expect_s3_class(f_null, "defi_factor")
    expect_equal(f_null$m_povm, 0L)
    expect_true(f_null$m0_null_triggered)

    # 2. 3-factor model with 40% cross-loadings
    n <- 300L; p <- 15L
    L <- matrix(0.0, p, 3L)
    L[1:5, 1] <- 0.78; L[6:10, 2] <- 0.78; L[11:15, 3] <- 0.78
    L[c(1, 2, 6, 7, 11, 12), c(2, 3, 1, 3, 1, 2)] <- 0.35
    F_sc <- matrix(rnorm(n * 3L), n, 3L)
    X_cl <- F_sc %*% t(L) + matrix(rnorm(n * p, 0, 0.45), n, p)
    f_cl <- soft_defi_factor_select(cor(X_cl), max_factors = 5L, q = 2.0)
    expect_equal(f_cl$optimal_m_soft, 3L)

    # 3. Heavy-tailed Student-t3 + 5% aberrant rows (simple structure + cross-loaded)
    L0 <- matrix(0.0, p, 3L)
    L0[1:5, 1] <- 0.78; L0[6:10, 2] <- 0.78; L0[11:15, 3] <- 0.78
    E_t3 <- matrix(rt(n * p, df = 3) * 0.35, n, p)
    X_t3 <- F_sc %*% t(L0) + E_t3
    X_t3[1:15, ] <- matrix(rnorm(15 * p, 0, 6.0), 15, p)
    f_rob <- select_factor_defi(X_t3, max_m = 5L, cor_method = "spearman_sin")
    expect_equal(f_rob$m_povm, 3L)
    expect_equal(f_rob$m_quad, 3L)

    X_t3_cl <- F_sc %*% t(L) + E_t3
    X_t3_cl[1:15, ] <- matrix(rnorm(15 * p, 0, 6.0), 15, p)
    f_rob_cl <- select_factor_defi(X_t3_cl, max_m = 5L, cor_method = "spearman_sin")
    expect_equal(f_rob_cl$m_quad, 3L)
})
