test_that("SoftDefi.index matches crisp partition and analytic Hellmann-Feynman gradient", {
    set.seed(1)
    X <- rbind(matrix(rnorm(30, 0, 0.35), 15, 2),
               matrix(rnorm(30, 3, 0.35), 15, 2))
    d2 <- pairwise_dist_sq(X)
    W <- build_multiscale_W(d2, median(sqrt(d2[upper.tri(d2)])), diag_val = 1.0)
    cls <- rep(1:2, each = 15L)

    s_vec <- SoftDefi.index(W, cls, alpha = 2.0, q = 1.0, weighting = "uniform")
    s_mat <- SoftDefi.index(W, hard_to_membership(cls), alpha = 2.0, q = 2.0,
                            weighting = "uniform")
    expect_equal(s_vec[[1]], s_mat[[1]], tolerance = 1e-12)

    # Finite-difference check on C99 Adaptive KL-POVM analytic logit gradient
    Z <- matrix(rnorm(60), 30, 2)
    U0 <- softmax_rows(matrix(rnorm(60), 30, 2))
    logU0 <- log(pmax(U0, 1e-6))
    W2 <- W * W
    Hg <- log2((30^2) / sum(W2))
    eta <- runif(30, 0.1, 1.0)
    eg <- adaptive_kl_povm_obj_and_grad(Z, logU0, W2, Hg, eta, lambda_eff = -0.15)

    eps <- 1e-6
    max_err <- 0.0
    for (i in c(1L, 10L, 25L)) {
        for (c_idx in 1:2) {
            Zp <- Z; Zp[i, c_idx] <- Zp[i, c_idx] + eps
            Zm <- Z; Zm[i, c_idx] <- Zm[i, c_idx] - eps
            fd <- (adaptive_kl_povm_obj_and_grad(Zp, logU0, W2, Hg, eta, -0.15)$value -
                   adaptive_kl_povm_obj_and_grad(Zm, logU0, W2, Hg, eta, -0.15)$value) / (2 * eps)
            max_err <- max(max_err, abs(fd - eg$grad[i, c_idx]))
        }
    }
    expect_lt(max_err, 1e-5)
})

test_that("optimize_adaptive_kl_povm_defi trusts well-specified GMM and releases on ring+core", {
    set.seed(12)
    # Well-specified 2-Gaussian mixture
    Xg <- rbind(matrix(rnorm(120, 0, 0.5), 60, 2),
                matrix(rnorm(120, 3.5, 0.5), 60, 2))
    d1 <- rowSums(Xg^2)
    d2 <- rowSums(sweep(Xg, 2, c(3.5, 3.5), "-")^2)
    U0_g <- softmax_rows(cbind(-0.5 * d1 / 0.25, -0.5 * d2 / 0.25))
    fit_g <- optimize_adaptive_kl_povm_defi(X = Xg, U0 = U0_g, B_null = 20L, maxit = 100L)
    expect_gt(fit_g$mean_eta, 0.4)
    expect_gt(defi_ari(fit_g$hard_clusters, rep(1:2, each = 60L)), 0.95)

    # Non-Gaussian concentric ring + core -> automatic anchor release & near-perfect recovery
    th <- seq(0, 2 * pi, length.out = 90L)[-90L]
    X_ring <- cbind(2.2 * cos(th), 2.2 * sin(th)) + matrix(rnorm(178, 0, 0.12), 89, 2)
    X_core <- matrix(rnorm(120, 0, 0.22), 60, 2)
    Xm <- rbind(X_ring, X_core)
    ym <- c(rep(1L, 89L), rep(2L, 60L))
    # Initialize with noisy radial/GMM-like posterior (analogous to Stage-1 VVV)
    rad <- sqrt(rowSums(Xm^2))
    U0_m <- softmax_rows(cbind(1.5 * (rad - 1.2), -1.5 * (rad - 1.2)) +
                         matrix(rnorm(nrow(Xm) * 2L, 0, 0.4), nrow(Xm), 2L))
    fit_m <- optimize_adaptive_kl_povm_defi(X = Xm, U0 = U0_m, B_null = 20L, maxit = 120L)
    expect_lt(fit_m$mean_eta, 0.25)
    expect_gt(defi_ari(fit_m$hard_clusters, ym), 0.95)
})
