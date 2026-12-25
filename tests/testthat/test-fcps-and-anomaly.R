test_that("defi_cluster recovers exact K* and high ARI on well-separated & FCPS data", {
    set.seed(42)
    X <- rbind(
        matrix(rnorm(80, 0, 0.35), 40, 2),
        matrix(rnorm(80, 4, 0.35), 40, 2),
        cbind(rnorm(40, 0, 0.35), rnorm(40, 4, 0.35))
    )
    y <- rep(1:3, each = 40L)
    fit <- defi_cluster(X, max_k = 5L, B_null = 15L, maxit = 80L, seed = 42L)
    expect_s3_class(fit, "defi_cluster")
    expect_equal(fit$K, 3L)
    expect_gt(defi_ari(fit$classification, y), 0.95)

    # Check bundled benchmark tables load cleanly
    b_all <- defi_benchmarks("all")
    expect_equal(length(b_all), 7L)
    expect_true("FCPS11_Mean_ARI" %in% names(b_all$fcps_headline))
    expect_true("factor_analysis" %in% names(b_all))
})

test_that("defi_cluster accepts user data.frame, returns DEFI score, tibble, and plots", {
    fit_iris <- defi_cluster(datasets::iris, max_k = 5L, B_null = 15L, maxit = 80L, seed = 42L)
    expect_s3_class(fit_iris, "defi_cluster")
    expect_true(is.numeric(fit_iris$defi_score) && is.finite(fit_iris$defi_score))
    expect_equal(fit_iris$K, 3L)
    expect_gt(defi_ari(fit_iris$classification, datasets::iris$Species), 0.85)

    # Tidy cluster output (tibble when installed, data.frame otherwise)
    tbl <- as_defi_tibble(fit_iris)
    expect_s3_class(tbl, "data.frame")
    expect_equal(nrow(tbl), nrow(datasets::iris))
    expect_true(all(c("Species", "cluster", "confidence", "uncertainty", "prob_1") %in% names(tbl)))
    expect_equal(attr(tbl, "defi_score"), fit_iris$defi_score)
    expect_true(all(c("K", "model", "defi_score", "selected") %in% names(fit_iris$defi_scores_by_k)))

    # Base graphics rendering (to temp file so no stray Rplots.pdf)
    tf <- tempfile(fileext = ".pdf")
    grDevices::pdf(tf)
    on.exit({ grDevices::dev.off(); unlink(tf) }, add = TRUE)
    expect_invisible(plot(fit_iris, type = "clusters", engine = "base"))
    expect_invisible(plot(fit_iris, type = "scores", engine = "base"))
    expect_invisible(plot(fit_iris, type = "uncertainty", engine = "base"))
    expect_invisible(plot(fit_iris, type = "all", engine = "base"))

    # ggplot2 rendering when available
    if (requireNamespace("ggplot2", quietly = TRUE)) {
        expect_s3_class(plot(fit_iris, type = "clusters", engine = "ggplot2"), "ggplot")
        expect_s3_class(plot(fit_iris, type = "scores", engine = "ggplot2"), "ggplot")
        expect_s3_class(plot(fit_iris, type = "uncertainty", engine = "ggplot2"), "ggplot")
    }
})

test_that("defi_cluster conflict abstention guards against PPC-pass / graph-collapse regressions", {
    # Multi-scale overlapping Gaussian mixture (S4_VeryHard geometry)
    set.seed(23L)
    X_s4 <- rbind(
        matrix(rnorm(300L * 2L, mean = c(0, 0), sd = 0.2), ncol = 2L),
        matrix(rnorm(100L * 2L, mean = c(3, 0), sd = 0.8), ncol = 2L),
        matrix(rnorm(50L  * 2L, mean = c(1.5, 3), sd = 1.2), ncol = 2L)
    )
    y_s4 <- c(rep(1L, 300L), rep(2L, 100L), rep(3L, 50L))

    fit_safe <- defi_cluster(X_s4, max_k = 5L, B_null = 20L, maxit = 120L,
                             conflict_abstain = TRUE, seed = 42L)
    fit_raw  <- defi_cluster(X_s4, max_k = 5L, B_null = 20L, maxit = 120L,
                             conflict_abstain = FALSE, seed = 42L)

    expect_true(fit_safe$stage2_abstained)
    expect_equal(fit_safe$stage2_reason, "abstained_graph_conflict")
    expect_equal(fit_safe$classification, fit_safe$stage1$classification)
    expect_gt(defi_ari(fit_safe$classification, y_s4), 0.70)
    expect_gt(defi_ari(fit_safe$classification, y_s4),
              defi_ari(fit_raw$classification, y_s4) + 0.20)
    expect_false(fit_raw$stage2_abstained)
})

test_that("AD-Soft-DEFI-2-ICL recovers participation ratio and off-subspace OOD anomalies", {
    set.seed(19)
    # 2D linear subspace embedded in R^20 + 6 off-subspace outliers
    Z <- matrix(rnorm(180), 90, 2)
    B <- qr.Q(qr(matrix(rnorm(40), 20, 2)))
    X_in <- Z %*% t(B) + matrix(rnorm(90 * 20, 0, 0.04), 90, 20)
    X_out <- matrix(rnorm(6 * 20, 0, 1.5), 6, 20)
    X <- rbind(X_in, X_out)
    y_anom <- c(rep(0L, 90L), rep(1L, 6L))

    pr <- defi_participation_ratio(X_in)
    expect_true(abs(pr - 2.0) < 0.35)

    ad <- detect_dim_anomalies_defi(X, K_fixed = 1L, seed = 19L)
    expect_s3_class(ad, "defi_anomaly")
    expect_gt(defi_roc_auc(ad$score_unified, y_anom), 0.98)
})

test_that("build_diffusion_gram and unprofiled Diffusion-DEFI solve concentric shells without ICL profiling", {
    set.seed(23L)
    u1 <- matrix(rnorm(600L), 200L, 3L)
    u1 <- u1 / sqrt(rowSums(u1^2)) * rnorm(200L, 1.0, 0.08)
    u2 <- matrix(rnorm(600L), 200L, 3L)
    u2 <- u2 / sqrt(rowSums(u2^2)) * rnorm(200L, 4.0, 0.12)
    X_sph <- rbind(u1, u2)
    y_sph <- rep(1:2, each = 200L)

    dg <- build_diffusion_gram(X_sph, k_loc = 10L, t_steps = 16L)
    # Strict PSD, exact unit diagonal, bounded [0, 1], exact zero cross-component leakage
    expect_equal(diag(dg$K), rep(1.0, 400L))
    expect_gte(min(dg$K), 0.0)
    expect_lte(max(dg$K), 1.0)
    expect_gte(min(eigen(dg$K, symmetric = TRUE, only.values = TRUE)$values), -1e-10)
    expect_equal(max(dg$K[1:200, 201:400]), 0.0)

    # Strictly unprofiled Hard-DEFI selects concentric shell over hyperplane EII
    cache_all <- build_defi_cluster_cache(X_sph, max_k = 4L, stabilized = FALSE,
                                          adaptive = FALSE, seed = 23L)
    res_hard <- select_hard_defi_diffusion(X_sph, cache = cache_all,
                                           profile_cov = FALSE, seed = 23L)
    expect_equal(res_hard$K, 2L)
    expect_gt(defi_ari(res_hard$classification, y_sph), 0.98)

    # Unprofiled Soft-DEFI with affinity = "diffusion" also ranks concentric K=2
    # strictly ahead of isotropic hyperplane cuts (EII/EEE)
    res_soft <- select_scale_soft_defi2(cache_all, mode = "povm",
                                        profile_cov = FALSE, affinity = "diffusion",
                                        k_loc = 10L, t_steps = 16L)
    k2_scores <- res_soft$scores[grepl("^2_", names(res_soft$scores))]
    best_k2_key <- names(k2_scores)[which.min(k2_scores)]
    expect_gt(defi_ari(cache_all$hard_cache[[best_k2_key]], y_sph), 0.98)
})
