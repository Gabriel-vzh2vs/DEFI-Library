test_that("Stream-Soft-DEFI-2-ICL maintains bounded memory, detects drift, and tracks K*(t)", {
    set.seed(101)
    # Regime 1 (t=1..200): K=2 clusters; Regime 2 (t=201..400): K=3 via Birth
    c1 <- cbind(rnorm(100, -3, 0.4), rnorm(100, 0, 0.4))
    c2 <- cbind(rnorm(100,  3, 0.4), rnorm(100, 0, 0.4))
    X1 <- rbind(c1, c2)[sample(200L), ]

    c3 <- cbind(rnorm(70, -3, 0.4), rnorm(70, 0, 0.4))
    c4 <- cbind(rnorm(70,  3, 0.4), rnorm(70, 0, 0.4))
    c5 <- cbind(rnorm(60,  0, 0.4), rnorm(60, 4.5, 0.4))
    X2 <- rbind(c3, c4, c5)[sample(200L), ]

    X <- rbind(X1, X2)
    res <- run_stream_defi(X, checkpoints = c(200L, 400L), M_max = 60L,
                           K_grid = 1:5, dcs_R = 64L, seed = 42L)
    expect_s3_class(res, "defi_stream")
    expect_lte(length(res$final_state$w), 60L)
    expect_equal(res$checkpoints$K_povm[1], 2L)
    expect_equal(res$checkpoints$K_povm[2], 3L)
})

test_that("AD-DEFI-Tree rejects pure null noise and fits clean signal + forest governance", {
    set.seed(7)
    # Pure null classification: should stay at 1 leaf (stump)
    X_null <- matrix(rnorm(120 * 8), 120, 8)
    y_null <- factor(sample(c("A", "B"), 120, replace = TRUE))
    tr_null <- fit_defi_tree(X_null, y_null, B_boot = 20L, seed = 7L)
    expect_s3_class(tr_null, "defi_tree")
    expect_equal(tr_null$n_leaves, 1L)

    # Clear signal regression
    X_sig <- matrix(rnorm(140 * 4), 140, 4)
    y_sig <- ifelse(X_sig[, 1] > 0, 3.0, -3.0) + rnorm(140, 0, 0.4)
    tr_sig <- fit_defi_tree(X_sig, y_sig, B_boot = 15L, seed = 7L)
    expect_gte(tr_sig$n_leaves, 2L)
    preds <- predict(tr_sig, X_sig)
    expect_lt(sqrt(mean((preds - y_sig)^2)), 1.0)

    # Forest B_eff^(2) & compression
    rf <- fit_defi_rf(X_sig, y_sig, n_trees = 12L, B_boot = 10L, seed = 7L)
    expect_s3_class(rf, "defi_rf")
    pmat <- vapply(rf$trees, function(tr) predict(tr, X_sig), numeric(nrow(X_sig)))
    beff <- defi_forest_beff(pmat)
    expect_gte(beff$B_eff, 1.0)
    expect_lte(beff$B_eff, 12.0 + 1e-9)
    comp <- compress_forest_defi(pmat, K_target = 4L)
    expect_lte(comp$K_compressed, 4L)
})

test_that("Dep-Soft-DEFI-2-ICL satisfies Kronecker N_eff identity and detects Nile shift", {
    # Exact Kronecker factorization: N_eff(C_S (x) C_T) = S_eff * T_eff
    C_S <- 0.6^abs(outer(1:8, 1:8, "-"))
    C_T <- 0.8^abs(outer(1:10, 1:10, "-"))
    nS <- defi_neff_renyi2(C_S)$N_eff_renyi2
    nT <- defi_neff_renyi2(C_T)$N_eff_renyi2
    nST <- defi_neff_renyi2(kronecker(C_S, C_T))$N_eff_renyi2
    expect_equal(nST, nS * nT, tolerance = 1e-11)

    # Classic Nile regime shift (1898 Aswan Dam) -> K* = 2
    fit_nile <- select_ts_defi(as.numeric(datasets::Nile), max_k = 4L, seed = 42L)
    expect_s3_class(fit_nile, "defi_ts")
    expect_equal(fit_nile$K, 2L)

    # Stationary AR(1) null -> K* = 1
    set.seed(55)
    y_ar <- as.numeric(arima.sim(list(ar = 0.80), n = 160L))
    fit_ar <- select_ts_defi(y_ar, max_k = 4L, seed = 55L)
    expect_equal(fit_ar$K, 1L)

    # Spatiotemporal 2-zone field -> K* = 2
    set.seed(5)
    g <- expand.grid(x = seq(0, 1, length.out = 8), y = seq(0, 1, length.out = 8))
    z <- ifelse(g$x < 0.5, 1L, 2L)
    Fm <- cbind(ifelse(z == 1L, -2.5, 2.5) + rnorm(64, 0, 0.35), rnorm(64, 0, 0.35))
    fit_st <- select_spatiotemporal_defi(Fm, as.matrix(g), max_k = 4L, seed = 5L)
    expect_s3_class(fit_st, "defi_spatiotemporal")
    expect_equal(fit_st$K, 2L)
    expect_gt(defi_ari(fit_st$classification, z), 0.90)
})
