# ==============================================================================
# spatiotemporal.R -- Dependent & Spatiotemporal Soft-DEFI-2-ICL
# (Dep-Soft-DEFI-2-ICL).
#
# Architectural Narrative:
#   §1. Exact Bretherton / Renyi-2 Effective Sample Size N_eff(C) = 2^{H_2(C)}
#       with exact Kronecker factorization N_eff(C_S (x) C_T) = S_eff * T_eff,
#       plus Bochner-Schur coupled temporal/spatial kernel builder.
#   §2. Nuisance-calibrated temporal T_eff and spatial S_eff estimators.
#   §3. Regime-Switching Time Series: Baum-Welch Gaussian & AR(1)-HMM EM with
#       exact Markov chain posterior entropy H(S_{1:T} | Y_{1:T}) in C99,
#       and `select_ts_defi()` (eliminates spurious splits on stationary AR(1)).
#   §4. Spatiotemporal Fields: FPCA+AR1 feature extraction, damped mean-field
#       Potts HMRF-EM in C99, emission-anchored spatial ICL entropy, and
#       `select_spatiotemporal_defi()`.
# ==============================================================================

# §1. Bretherton-Renyi-2 N_eff & Bochner-Schur Coupled Kernels -----------------

#' Exact Bretherton / Renyi-2 Effective Sample Size (C99)
#'
#' Computes \eqn{N_{\mathrm{eff}}(C) = (\mathrm{Tr}\,C)^2 / \|C\|_F^2 = 2^{H_2(C)}}
#' and the Bartlett/Kish lower bound. Satisfies the exact Kronecker identity
#' \eqn{N_{\mathrm{eff}}(C_S \otimes C_T) = S_{\mathrm{eff}} \cdot T_{\mathrm{eff}}}.
#'
#' @param C_mat Symmetric correlation matrix (\eqn{N \times N}) with unit diagonal.
#' @return List with \code{N}, \code{N_eff_renyi2}, \code{N_eff_bartlett},
#'   \code{H2_C}, \code{eta_renyi2}, and \code{eta_bartlett}.
#' @export
#' @examples
#' C_t <- 0.8^abs(outer(1:50, 1:50, "-"))
#' defi_neff_renyi2(C_t)$N_eff_renyi2
defi_neff_renyi2 <- function(C_mat) {
    C_mat <- as.matrix(C_mat)
    storage.mode(C_mat) <- "double"
    .Call(C_renyi2_neff, C_mat)
}

#' Build Bochner-Schur Coupled Dependent Kernel (C99)
#'
#' Forms \eqn{W_{\mathrm{dep}} = W_{\mathrm{feat}} \circ ((1 - \omega)\mathbf{1}\mathbf{1}^\top + \omega K_{\mathrm{dep}}) \succeq 0}
#' (or its Schur-squared form), preserving exact \eqn{O(K N^2)} Renyi-2 entropy.
#'
#' @param dist_sq_feat Squared feature distance matrix (\eqn{N \times N}).
#' @param dist_dep Temporal or spatial distance matrix (\eqn{N \times N}).
#' @param sigma_base Baseline median feature distance.
#' @param sigma_mult Multiscale feature bandwidth multiplier.
#' @param ms_ratio Middle-scale mixture weight.
#' @param omega_dep Dependence coupling weight in \code{[0, 1]}.
#' @param ell_dep Dependence lengthscale (\eqn{\ell > 0}).
#' @param kernel Dependence kernel: \code{"ou"} (Ornstein-Uhlenbeck),
#'   \code{"matern32"} (Matern-3/2), or \code{"rbf"}.
#' @param return_squared Logical; return \eqn{W_{\mathrm{dep}}^{\circ 2}}.
#' @return Symmetric positive-semidefinite \eqn{N \times N} matrix.
#' @export
build_coupled_dep_W <- function(dist_sq_feat, dist_dep, sigma_base,
                                sigma_mult = 0.8, ms_ratio = 0.5,
                                omega_dep = 0.15, ell_dep = 1.0,
                                kernel = c("ou", "matern32", "rbf"),
                                return_squared = TRUE) {
    kernel <- match.arg(kernel)
    dtype <- switch(kernel, ou = 1L, matern32 = 2L, rbf = 3L)
    dist_sq_feat <- as.matrix(dist_sq_feat)
    dist_dep <- as.matrix(dist_dep)
    storage.mode(dist_sq_feat) <- "double"
    storage.mode(dist_dep) <- "double"
    .Call(C_build_coupled_dep_W, dist_sq_feat, dist_dep, as.double(sigma_base),
          as.double(sigma_mult), as.double(ms_ratio), as.double(omega_dep),
          as.double(ell_dep), dtype, as.logical(return_squared))
}

# §2. Nuisance-Calibrated Temporal & Spatial N_eff Estimators ------------------

#' Estimate Nuisance-Calibrated Temporal Effective Sample Size \eqn{T_{\mathrm{eff}}}
#'
#' Distinguishes genuine within-regime AR(1) serial correlation from multimodal
#' regime level shifts via a density-valley multimodality test, returning
#' \eqn{T_{\mathrm{eff}} = 2^{H_2(C_T(\hat{\phi}_{\mathrm{eff}}))}}.
#'
#' @param Y Time-series matrix (\eqn{T \times d}) or numeric vector of length \eqn{T}.
#' @param mode \code{"nuisance"} (default) or \code{"global"}.
#' @return List with \code{N_eff_renyi2}, \code{phi_eff}, \code{phi_global}, and \code{C_mat}.
#' @export
estimate_temporal_neff <- function(Y, mode = c("nuisance", "global")) {
    mode <- match.arg(mode)
    Y <- as.matrix(Y)
    T_len <- nrow(Y)
    d <- ncol(Y)
    if (T_len < 6L) {
        C <- diag(T_len)
        res <- defi_neff_renyi2(C)
        res$phi_global <- 0.0
        res$phi_eff <- 0.0
        res$C_mat <- C
        return(res)
    }

    phi_g <- mean(vapply(seq_len(d), function(j) {
        y <- Y[, j]
        if (sd(y) < 1e-12) return(0.0)
        ac <- suppressWarnings(cor(y[-T_len], y[-1L]))
        if (is.finite(ac)) ac else 0.0
    }, numeric(1)))
    phi_global <- max(0.0, min(0.95, phi_g))
    phi_eff <- phi_global

    if (mode == "nuisance") {
        Y_std <- scale(Y)
        Y_std[!is.finite(Y_std)] <- 0.0
        km2 <- tryCatch(kmeans(Y_std, centers = 2L, nstart = 10L), error = function(e) NULL)
        if (!is.null(km2) && min(km2$size) >= max(5L, round(0.08 * T_len))) {
            v_dir <- km2$centers[1L, ] - km2$centers[2L, ]
            vn <- sqrt(sum(v_dir^2))
            if (vn > 1e-8) {
                proj <- as.numeric(Y_std %*% (v_dir / vn))
                p1 <- proj[km2$cluster == 1L]
                p2 <- proj[km2$cluster == 2L]
                dens <- density(proj, n = 128L)
                mid <- 0.5 * (mean(p1) + mean(p2))
                mid_val <- approx(dens$x, dens$y, xout = mid)$y
                pk1 <- max(dens$y[dens$x <= mid], na.rm = TRUE)
                pk2 <- max(dens$y[dens$x >= mid], na.rm = TRUE)
                valley <- mid_val / (min(pk1, pk2) + 1e-12)
                w_multi <- max(0.0, min(1.0, (0.88 - valley) / 0.35))
                if (w_multi > 0.05) {
                    cl <- km2$cluster
                    sp <- which(cl[-T_len] == cl[-1L])
                    if (length(sp) >= max(10L, round(0.4 * T_len))) {
                        res_y <- Y_std - km2$centers[cl, , drop = FALSE]
                        phi_w <- mean(vapply(seq_len(d), function(j) {
                            r1 <- res_y[sp, j]
                            r2 <- res_y[sp + 1L, j]
                            if (sd(r1) < 1e-10 || sd(r2) < 1e-10) return(0.0)
                            ac <- suppressWarnings(cor(r1, r2))
                            if (is.finite(ac)) ac else 0.0
                        }, numeric(1)))
                        phi_eff <- (1.0 - w_multi) * phi_global + w_multi * max(0.0, min(0.95, phi_w))
                    }
                }
            }
        }
    }

    C_T <- phi_eff^abs(outer(seq_len(T_len), seq_len(T_len), "-"))
    res <- defi_neff_renyi2(C_T)
    res$phi_global <- phi_global
    res$phi_eff <- phi_eff
    res$C_mat <- C_T
    res
}

#' Estimate Nuisance-Calibrated Spatial Effective Sample Size \eqn{S_{\mathrm{eff}}}
#'
#' Fits an isotropic Matern-3/2 spatial correlation range \eqn{\hat{\ell}} to
#' lag-binned empirical covariances and returns \eqn{S_{\mathrm{eff}} = 2^{H_2(C_S)}}.
#'
#' @param F_mat Site feature matrix (\eqn{S \times d_f}).
#' @param coords Spatial coordinates (\eqn{S \times 2} or \eqn{S \times d_s}).
#' @param mode \code{"nuisance"} (default) or \code{"global"}.
#' @return List with \code{N_eff_renyi2}, \code{ell_hat}, \code{C_mat}, and \code{med_dist}.
#' @export
estimate_spatial_neff <- function(F_mat, coords, mode = c("nuisance", "global")) {
    mode <- match.arg(mode)
    F_mat <- as.matrix(F_mat)
    coords <- as.matrix(coords)
    S <- nrow(F_mat)
    dist_s <- sqrt(pmax(pairwise_dist_sq(coords), 0.0))
    med_s <- median(dist_s[dist_s > 0.0])
    if (!is.finite(med_s) || med_s <= 0.0)
        med_s <- 1.0
    F_std <- scale(F_mat)
    F_std[!is.finite(F_std)] <- 0.0

    fit_ell <- function(Z) {
        Zc <- scale(Z)
        Zc[!is.finite(Zc)] <- 0.0
        ec <- tcrossprod(Zc) / max(1L, ncol(Zc))
        d_max <- as.numeric(quantile(dist_s[upper.tri(dist_s)], 0.65))
        ut <- which(upper.tri(dist_s) & dist_s <= d_max)
        dv <- dist_s[ut]
        cv <- ec[ut]
        bins <- cut(dv, breaks = seq(0.0, d_max, length.out = 11L), include.lowest = TRUE)
        db <- as.numeric(tapply(dv, bins, mean))
        cb <- as.numeric(tapply(cv, bins, mean))
        ok <- is.finite(db) & is.finite(cb)
        db <- db[ok]
        cb <- cb[ok]
        if (length(db) < 3L || max(cb[seq_len(min(2L, length(cb)))]) <= 0.05)
            return(list(ell = 0.0, rho_nn = max(0.0, cb[1L])))
        opt <- optimize(function(ell) {
            r <- sqrt(3.0) * db / ell
            sum((cb - (1.0 + r) * exp(-r))^2)
        }, interval = c(1e-3 * med_s, 3.0 * med_s))
        list(ell = if (cb[1L] > 0.12) opt$minimum else 0.0, rho_nn = cb[1L])
    }

    g_fit <- fit_ell(F_std)
    ell_hat <- g_fit$ell
    if (mode == "nuisance" && S >= 25L && ell_hat > 0.0) {
        km2 <- tryCatch(kmeans(F_std, centers = 2L, nstart = 10L), error = function(e) NULL)
        if (!is.null(km2) && min(km2$size) >= max(5L, round(0.08 * S))) {
            v_dir <- km2$centers[1L, ] - km2$centers[2L, ]
            vn <- sqrt(sum(v_dir^2))
            if (vn > 1e-8) {
                proj <- as.numeric(F_std %*% (v_dir / vn))
                dens <- density(proj, n = 128L)
                mid <- 0.5 * (mean(proj[km2$cluster == 1L]) + mean(proj[km2$cluster == 2L]))
                mv <- approx(dens$x, dens$y, xout = mid)$y
                val <- mv / (min(max(dens$y[dens$x <= mid], na.rm = TRUE),
                                 max(dens$y[dens$x >= mid], na.rm = TRUE)) + 1e-12)
                w_m <- max(0.0, min(1.0, (0.85 - val) / 0.35))
                if (w_m > 0.05) {
                    r_fit <- fit_ell(F_std - km2$centers[km2$cluster, , drop = FALSE])
                    ell_hat <- (1.0 - w_m) * g_fit$ell + w_m * r_fit$ell
                }
            }
        }
    }

    C_S <- if (ell_hat <= 1e-8) {
        diag(S)
    } else {
        r <- sqrt(3.0) * dist_s / ell_hat
        M <- (1.0 + r) * exp(-r)
        diag(M) <- 1.0
        M
    }
    res <- defi_neff_renyi2(C_S)
    res$ell_hat <- ell_hat
    res$med_dist <- med_s
    res$C_mat <- C_S
    res
}

# §3. Regime-Switching Time Series (Baum-Welch AR-HMM & Dep-Soft-DEFI-2-ICL) ---

dmvnorm_log_c <- function(X, mu, Sigma, ridge = 1e-5) {
    X <- as.matrix(X)
    d <- ncol(X)
    Sig <- 0.5 * (as.matrix(Sigma) + t(as.matrix(Sigma))) + diag(ridge, d)
    ev <- eigen(Sig, symmetric = TRUE)
    vals <- pmax(ev$values, 1e-6)
    ld <- sum(log(vals))
    invS <- ev$vectors %*% ((1.0 / vals) * t(ev$vectors))
    Xc <- sweep(X, 2L, mu, "-")
    -0.5 * (d * log(2.0 * pi) + ld + rowSums((Xc %*% invS) * Xc))
}

#' Fit a Gaussian or Markov-Switching AR(1)-HMM via Baum-Welch EM (C99)
#'
#' Runs exact log-space Forward-Backward in C99 (\code{C_hmm_forward_backward})
#' returning smoothed posteriors, exact Markov chain conditional entropy
#' \eqn{H(S_{1:T} \mid Y_{1:T})}, Viterbi path, BIC, and Markov-ICL.
#'
#' @param Y Numeric matrix (\eqn{T \times d}) or vector (length \eqn{T}).
#' @param K Number of hidden regimes (\eqn{K \ge 1}).
#' @param model_type \code{"ar1_full"}, \code{"ar1_diag"}, \code{"gauss_full"}, or \code{"gauss_diag"}.
#' @param n_starts Number of EM restarts.
#' @param max_iter Maximum EM iterations.
#' @param tol Relative log-likelihood convergence tolerance.
#' @param seed RNG seed.
#' @return List with \code{U}, \code{viterbi}, \code{loglik}, \code{H_markov},
#'   \code{H_marginal_sum}, \code{bic}, \code{icl_markov}, and \code{A}.
#' @export
fit_ar_hmm_defi <- function(Y, K = 2L,
                            model_type = c("ar1_full", "ar1_diag", "gauss_full", "gauss_diag"),
                            n_starts = 4L, max_iter = 80L, tol = 1e-6, seed = 42L) {
    model_type <- match.arg(model_type)
    Y <- as.matrix(Y)
    storage.mode(Y) <- "double"
    T_len <- nrow(Y)
    d <- ncol(Y)
    is_ar1 <- startsWith(model_type, "ar1")
    is_full <- endsWith(model_type, "full")

    n_par_k <- d + (if (is_ar1) d else 0L) + (if (is_full) d * (d + 1L) / 2L else d)
    n_par <- K * n_par_k + (K - 1L) + K * (K - 1L)

    if (K == 1L) {
        if (is_ar1 && T_len >= 3L) {
            Y_cur <- Y[-1L, , drop = FALSE]
            Y_lag <- Y[-T_len, , drop = FALSE]
            phi <- vapply(seq_len(d), function(j) {
                v <- stats::var(Y_lag[, j])
                if (!is.finite(v) || v < 1e-12) 0.0 else
                    max(-0.95, min(0.95, cov(Y_lag[, j], Y_cur[, j]) / v))
            }, numeric(1))
            mu0 <- colMeans(Y_cur - sweep(Y_lag, 2L, phi, "*"))
            res <- Y_cur - sweep(Y_lag, 2L, phi, "*")
            Sig <- cov(res)
            if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
            ll <- dmvnorm_log_c(Y[1L, , drop = FALSE], colMeans(Y), cov(Y)) +
                  sum(dmvnorm_log_c(res, mu0, Sig))
        } else {
            Sig <- cov(Y)
            if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
            ll <- sum(dmvnorm_log_c(Y, colMeans(Y), Sig))
        }
        bic <- 2.0 * ll - n_par * log(T_len)
        return(list(K = 1L, model_type = model_type, U = matrix(1.0, T_len, 1L),
                    viterbi = rep(1L, T_len), loglik = ll, H_markov = 0.0,
                    H_marginal_sum = 0.0, bic = bic, icl_markov = bic,
                    A = matrix(1.0, 1L, 1L)))
    }

    Y_std <- scale(Y)
    Y_std[!is.finite(Y_std)] <- 0.0
    set.seed(seed)
    best <- NULL
    best_ll <- -Inf

    for (st in seq_len(n_starts)) {
        cl0 <- if (st == 1L) {
            tryCatch(kmeans(Y_std, centers = K, nstart = 15L)$cluster,
                     error = function(e) sample.int(K, T_len, replace = TRUE))
        } else {
            tryCatch(kmeans(Y_std + matrix(rnorm(length(Y_std), 0, 0.25), T_len, d),
                            centers = K, nstart = 5L)$cluster,
                     error = function(e) sample.int(K, T_len, replace = TRUE))
        }
        gamma <- hard_to_membership(cl0, K = K)
        gamma <- 0.85 * gamma + 0.15 / K
        pi_v <- rep(1.0 / K, K)
        A <- matrix(0.1 / (K - 1.0), K, K)
        diag(A) <- 0.9
        prev_ll <- -Inf
        fb <- NULL

        for (it in seq_len(max_iter)) {
            lemit <- matrix(0.0, T_len, K)
            for (k in seq_len(K)) {
                wk <- pmax(gamma[, k], 1e-8)
                if (is_ar1 && T_len >= 3L) {
                    w2 <- wk[-1L]
                    sw2 <- sum(w2)
                    Yc <- Y[-1L, , drop = FALSE]
                    Yl <- Y[-T_len, , drop = FALSE]
                    phi_k <- numeric(d)
                    mu_k <- numeric(d)
                    res <- matrix(0.0, T_len - 1L, d)
                    for (j in seq_len(d)) {
                        my <- sum(w2 * Yc[, j]) / sw2
                        ml <- sum(w2 * Yl[, j]) / sw2
                        vl <- sum(w2 * (Yl[, j] - ml)^2)
                        ph <- if (vl > 1e-10) sum(w2 * (Yl[, j] - ml) * (Yc[, j] - my)) / vl else 0.0
                        phi_k[j] <- max(-0.92, min(0.92, ph))
                        mu_k[j] <- my - phi_k[j] * ml
                        res[, j] <- Yc[, j] - mu_k[j] - phi_k[j] * Yl[, j]
                    }
                    Sig <- crossprod(res * sqrt(w2)) / sw2
                    if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
                    lemit[1L, k] <- dmvnorm_log_c(Y[1L, , drop = FALSE],
                                                  mu_k / pmax(1.0 - phi_k, 0.1), Sig)
                    lemit[-1L, k] <- dmvnorm_log_c(res, rep(0.0, d), Sig)
                } else {
                    sw <- sum(wk)
                    mu_k <- as.numeric(crossprod(wk, Y)) / sw
                    Yc <- sweep(Y, 2L, mu_k, "-")
                    Sig <- crossprod(Yc * sqrt(wk)) / sw
                    if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
                    lemit[, k] <- dmvnorm_log_c(Y, mu_k, Sig)
                }
            }
            fb <- .Call(C_hmm_forward_backward, lemit, log(pmax(pi_v, 1e-12)),
                        log(pmax(A, 1e-12)))
            gamma <- fb$gamma
            pi_v <- pmax(gamma[1L, ], 1e-6)
            pi_v <- pi_v / sum(pi_v)
            A <- fb$xi_sum + 1e-3
            A <- A / rowSums(A)
            if (is.finite(fb$loglik) && abs(fb$loglik - prev_ll) < tol * (1.0 + abs(fb$loglik)))
                break
            prev_ll <- fb$loglik
        }

        if (!is.null(fb) && is.finite(fb$loglik) && min(colSums(gamma)) >= 2.0 && fb$loglik > best_ll) {
            best_ll <- fb$loglik
            bic <- 2.0 * fb$loglik - n_par * log(T_len)
            best <- list(K = K, model_type = model_type, U = gamma,
                         viterbi = fb$viterbi, loglik = fb$loglik,
                         H_markov = fb$H_markov, H_marginal_sum = fb$H_marginal_sum,
                         bic = bic, icl_markov = bic - 2.0 * fb$H_markov, A = A)
        }
    }
    best
}

#' Dependence-Calibrated Time-Series Regime Selection (`Dep-Soft-DEFI-2-ICL`)
#'
#' Estimates \eqn{T_{\mathrm{eff}}} via \code{\link{estimate_temporal_neff}},
#' fits candidate Gaussian and AR(1)-HMMs across \eqn{K \in 1:\mathrm{max\_k}},
#' profiles emission structure within \eqn{K} via Markov-ICL, and selects
#' \eqn{K^*} via the Bochner-Schur Ornstein-Uhlenbeck \code{Dep-Soft-DEFI-2-ICL}
#' criterion.
#'
#' @param Y Numeric time-series matrix (\eqn{T \times d}) or vector (length \eqn{T}).
#' @param max_k Maximum candidate regime count (default \code{5L}).
#' @param mode \code{"povm"} (\eqn{q = 1}) or \code{"quad"} (\eqn{q = 2}).
#' @param omega_t Temporal Bochner-Schur coupling weight (default \code{0.15}).
#' @param sigma_mult Feature multiscale bandwidth multiplier (default \code{0.8}).
#' @param seed RNG seed.
#' @return Object of class \code{"defi_ts"} with \code{K}, \code{model},
#'   \code{T_eff}, \code{classification}, \code{U}, and \code{scores}.
#' @export
#' @examples
#' fit <- select_ts_defi(as.numeric(datasets::Nile), max_k = 4L)
#' fit
select_ts_defi <- function(Y, max_k = 5L, mode = c("povm", "quad"),
                           omega_t = 0.15, sigma_mult = 0.8, seed = 42L) {
    mode <- match.arg(mode)
    t0 <- proc.time()[["elapsed"]]
    Y <- as.matrix(Y)
    T_len <- nrow(Y)
    d <- ncol(Y)
    Y_std <- scale(Y)
    Y_std[!is.finite(Y_std)] <- 0.0

    neff_info <- estimate_temporal_neff(Y, mode = "nuisance")
    T_eff <- neff_info$N_eff_renyi2
    eta_t <- T_eff / T_len

    d2_f <- pairwise_dist_sq(Y_std)
    sig_base <- median(sqrt(pmax(d2_f[upper.tri(d2_f)], 0.0)))
    if (!is.finite(sig_base) || sig_base <= 1e-12)
        sig_base <- 1.0
    dist_t <- abs(outer(seq_len(T_len), seq_len(T_len), "-"))
    ell_t <- max(1.0, -1.0 / log(max(neff_info$phi_eff, 0.25)))
    W2 <- build_coupled_dep_W(d2_f, dist_t, sig_base, sigma_mult = sigma_mult,
                              omega_dep = omega_t, ell_dep = ell_t,
                              kernel = "ou", return_squared = TRUE)

    mtypes <- if (d == 1L) c("ar1_full", "gauss_full") else c("ar1_full", "ar1_diag", "gauss_full")
    prof_fits <- list()
    for (kc in seq_len(max_k)) {
        best_k <- NULL
        for (mt in mtypes) {
            f <- tryCatch(fit_ar_hmm_defi(Y, K = kc, model_type = mt, seed = seed + 17L * kc),
                          error = function(e) NULL)
            if (!is.null(f) && (is.null(best_k) || f$icl_markov > best_k$icl_markov))
                best_k <- f
        }
        if (!is.null(best_k))
            prof_fits[[sprintf("%d_%s", kc, best_k$model_type)]] <- best_k
    }

    q_use <- if (mode == "quad") 2.0 else 1.0
    scores <- vapply(prof_fits, function(f) {
        ev <- .Call(C_soft_defi_renyi2, W2, f$U, as.double(T_eff), as.double(q_use),
                    1.0, -1.0, 0.35, 2L, 1L, 2.0, 1L, FALSE, 1.65,
                    -1.0, as.double(eta_t * f$H_markov), -1L, 0.0)
        ev$fit
    }, numeric(1))

    best_idx <- which.min(scores)
    best <- prof_fits[[best_idx]]

    structure(list(
        K = best$K, model = best$model_type, key = names(prof_fits)[best_idx],
        T_eff = T_eff, phi_eff = neff_info$phi_eff,
        classification = max.col(best$U, ties.method = "first"),
        viterbi = best$viterbi, U = best$U, scores = scores,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_ts")
}

#' @export
print.defi_ts <- function(x, ...) {
    cat(sprintf("Dep-Soft-DEFI-2-ICL Time-Series (T = %d, T_eff = %.1f, K* = %d [%s])\n",
                nrow(x$U), x$T_eff, x$K, x$model))
    invisible(x)
}

# §4. Spatiotemporal Fields (Potts HMRF-EM & ST-Soft-DEFI-2-ICL) ---------------

build_spatial_nbr <- function(coords, k_nn = 6L) {
    coords <- as.matrix(coords)
    S <- nrow(coords)
    dm <- sqrt(pmax(pairwise_dist_sq(coords), 0.0))
    W_nbr <- matrix(0.0, S, S)
    for (i in seq_len(S)) {
        nbrs <- order(dm[i, ])[2:min(S, k_nn + 1L)]
        ds <- dm[i, nbrs]
        sig <- max(1e-8, median(ds))
        w <- exp(-ds / sig)
        W_nbr[i, nbrs] <- w / sum(w)
    }
    W_nbr
}

#' Fit a Spatially-Regularized Potts HMRF via Mean-Field EM (C99)
#'
#' @param F_mat Site feature matrix (\eqn{S \times d_f}).
#' @param W_nbr Row-normalized spatial neighbor weight matrix (\eqn{S \times S}).
#' @param K Number of spatial regimes (\eqn{K \ge 1}).
#' @param beta Potts spatial interaction strength (\eqn{\beta \ge 0}).
#' @param cov_type \code{"full"} or \code{"diag"}.
#' @param n_starts Number of EM restarts.
#' @param max_iter Maximum EM iterations.
#' @param seed RNG seed.
#' @return List with \code{U}, \code{U_emit}, \code{classification},
#'   \code{pseudo_loglik}, \code{H_marginal_sum}, \code{H_emit_sum}, \code{bic}, \code{icl}.
#' @export
fit_hmrf_defi <- function(F_mat, W_nbr, K = 2L, beta = 0.8,
                          cov_type = c("full", "diag"), n_starts = 3L,
                          max_iter = 45L, seed = 42L) {
    cov_type <- match.arg(cov_type)
    F_mat <- as.matrix(F_mat)
    S <- nrow(F_mat)
    d <- ncol(F_mat)
    is_full <- (cov_type == "full")
    n_par <- K * (if (is_full) (d + d * (d + 1L) / 2L) else 2L * d) +
             (K - 1L) + if (beta > 0 && K > 1L) 1L else 0L

    if (K == 1L) {
        Sig <- cov(F_mat)
        if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
        ll <- sum(dmvnorm_log_c(F_mat, colMeans(F_mat), Sig))
        bic <- 2.0 * ll - n_par * log(S)
        return(list(K = 1L, beta = beta, cov_type = cov_type,
                    U = matrix(1.0, S, 1L), classification = rep(1L, S),
                    pseudo_loglik = ll, H_marginal_sum = 0.0, H_emit_sum = 0.0,
                    bic = bic, icl = bic))
    }

    F_std <- scale(F_mat)
    F_std[!is.finite(F_std)] <- 0.0
    set.seed(seed)
    best <- NULL
    best_ll <- -Inf

    for (st in seq_len(n_starts)) {
        cl0 <- if (st == 1L) {
            tryCatch(kmeans(F_std, centers = K, nstart = 15L)$cluster,
                     error = function(e) sample.int(K, S, replace = TRUE))
        } else {
            tryCatch(kmeans(F_std + matrix(rnorm(length(F_std), 0, 0.3), S, d),
                            centers = K, nstart = 5L)$cluster,
                     error = function(e) sample.int(K, S, replace = TRUE))
        }
        U <- 0.85 * hard_to_membership(cl0, K = K) + 0.15 / K
        prev_ll <- -Inf
        es <- NULL
        lemit <- matrix(0.0, S, K)
        pi_k <- rep(1.0 / K, K)

        for (it in seq_len(max_iter)) {
            pi_k <- pmax(colMeans(U), 1e-6)
            pi_k <- pi_k / sum(pi_k)
            for (k in seq_len(K)) {
                wk <- pmax(U[, k], 1e-8)
                sw <- sum(wk)
                mu_k <- as.numeric(crossprod(wk, F_mat)) / sw
                Fc <- sweep(F_mat, 2L, mu_k, "-")
                Sig <- crossprod(Fc * sqrt(wk)) / sw
                if (!is_full) Sig <- diag(pmax(diag(Sig), 1e-5), nrow = d)
                lemit[, k] <- dmvnorm_log_c(F_mat, mu_k, Sig)
            }
            es <- .Call(C_hmrf_potts_estep, lemit, log(pi_k), U, W_nbr,
                        as.double(beta), if (beta > 0) 12L else 1L,
                        if (beta > 0) 0.65 else 1.0)
            U <- es$U
            if (is.finite(es$pseudo_loglik) &&
                abs(es$pseudo_loglik - prev_ll) < 1e-5 * (1.0 + abs(es$pseudo_loglik)))
                break
            prev_ll <- es$pseudo_loglik
        }

        if (!is.null(es) && is.finite(es$pseudo_loglik) &&
            min(colSums(U)) >= 2.0 && es$pseudo_loglik > best_ll) {
            best_ll <- es$pseudo_loglik
            U_emit <- softmax_rows(sweep(lemit, 2L, log(pi_k), "+"))
            H_em <- -sum(U_emit[U_emit > 1e-15] * log(U_emit[U_emit > 1e-15]))
            bic <- 2.0 * es$pseudo_loglik - n_par * log(S)
            best <- list(K = K, beta = beta, cov_type = cov_type, U = U,
                         U_emit = U_emit, classification = max.col(U, ties.method = "first"),
                         pseudo_loglik = es$pseudo_loglik,
                         H_marginal_sum = es$H_marginal_sum, H_emit_sum = H_em,
                         bic = bic, icl = bic - 2.0 * es$H_marginal_sum)
        }
    }
    best
}

#' Spatiotemporal Regime Selection (`ST-Soft-DEFI-2-ICL`)
#'
#' Estimates nuisance-calibrated spatial effective sample size \eqn{S_{\mathrm{eff}}},
#' profiles candidate Potts HMRF models within \eqn{K}, and selects \eqn{K^*}
#' using the Bochner-Schur Matern-3/2 kernel and emission-anchored spatial ICL
#' entropy (preventing Potts \eqn{\beta > 0} over-sharpening on unimodal fields).
#'
#' @param F_mat Site feature matrix (\eqn{S \times d_f}) or spatiotemporal field
#'   (\eqn{S \times T}); when \code{extract_fpca = TRUE}, leading FPCA + AR(1)
#'   summaries are extracted automatically.
#' @param coords Spatial coordinates (\eqn{S \times 2} or \eqn{S \times d_s}).
#' @param max_k Maximum candidate spatial regimes (default \code{5L}).
#' @param mode \code{"povm"} (\eqn{q = 1}) or \code{"quad"} (\eqn{q = 2}).
#' @param omega_s Spatial Bochner-Schur coupling weight (default \code{0.15}).
#' @param betas Candidate Potts interaction strengths.
#' @param k_nn Spatial neighbor count for Potts HMRF.
#' @param extract_fpca Logical; extract FPCA + AR(1) features from an \eqn{S \times T} matrix.
#' @param seed RNG seed.
#' @return Object of class \code{"defi_spatiotemporal"} with \code{K}, \code{model},
#'   \code{S_eff}, \code{ell_hat}, \code{classification}, \code{U}, and \code{scores}.
#' @export
#' @examples
#' set.seed(5)
#' g <- expand.grid(x = seq(0, 1, length.out = 8), y = seq(0, 1, length.out = 8))
#' z <- ifelse(g$x < 0.5, 1, 2)
#' F_mat <- cbind(ifelse(z == 1, -2, 2) + rnorm(64, 0, 0.4), rnorm(64, 0, 0.4))
#' fit <- select_spatiotemporal_defi(F_mat, as.matrix(g), max_k = 4L)
#' fit
select_spatiotemporal_defi <- function(F_mat, coords, max_k = 5L,
                                       mode = c("povm", "quad"), omega_s = 0.15,
                                       betas = c(0.0, 0.8, 1.6), k_nn = 6L,
                                       extract_fpca = FALSE, seed = 42L) {
    mode <- match.arg(mode)
    t0 <- proc.time()[["elapsed"]]
    F_mat <- as.matrix(F_mat)
    coords <- as.matrix(coords)

    if (isTRUE(extract_fpca) && ncol(F_mat) >= 8L) {
        sv <- svd(scale(F_mat, center = TRUE, scale = FALSE))
        nc <- min(3L, ncol(sv$u))
        pcs <- sweep(sv$u[, seq_len(nc), drop = FALSE], 2L, sv$d[seq_len(nc)], "*")
        ar1 <- apply(F_mat, 1L, function(y) {
            if (sd(y) < 1e-10) 0.0 else cor(y[-length(y)], y[-1L])
        })
        F_mat <- cbind(pcs, ar1 = ar1, sd = apply(F_mat, 1L, sd))
    }

    S <- nrow(F_mat)
    F_std <- scale(F_mat)
    F_std[!is.finite(F_std)] <- 0.0
    d2_f <- pairwise_dist_sq(F_std)
    sig_base <- median(sqrt(pmax(d2_f[upper.tri(d2_f)], 0.0)))
    if (!is.finite(sig_base) || sig_base <= 1e-12)
        sig_base <- 1.0
    dist_s <- sqrt(pmax(pairwise_dist_sq(coords), 0.0))
    med_s <- median(dist_s[dist_s > 0.0])
    W_nbr <- build_spatial_nbr(coords, k_nn = k_nn)

    neff_s <- estimate_spatial_neff(F_std, coords, mode = "nuisance")
    S_eff <- neff_s$N_eff_renyi2
    ell_use <- max(0.20 * med_s, neff_s$ell_hat)
    W2 <- build_coupled_dep_W(d2_f, dist_s, sig_base, sigma_mult = 0.8,
                              omega_dep = omega_s, ell_dep = ell_use,
                              kernel = "matern32", return_squared = TRUE)

    prof_fits <- list()
    ctypes <- if (ncol(F_std) == 1L) "full" else c("full", "diag")
    for (kc in seq_len(max_k)) {
        b_list <- if (kc == 1L) 0.0 else betas
        best_k <- NULL
        for (ct in ctypes) {
            for (bv in b_list) {
                f <- tryCatch(fit_hmrf_defi(F_std, W_nbr, K = kc, beta = bv,
                                            cov_type = ct, seed = seed + 19L * kc),
                              error = function(e) NULL)
                if (!is.null(f) && (is.null(best_k) || f$icl > best_k$icl))
                    best_k <- f
            }
        }
        if (!is.null(best_k))
            prof_fits[[sprintf("%d_%s_b%.1f", kc, best_k$cov_type, best_k$beta)]] <- best_k
    }

    q_use <- if (mode == "quad") 2.0 else 1.0
    scores <- vapply(prof_fits, function(f) {
        h_cond <- S_eff * max(f$H_marginal_sum / S, f$H_emit_sum / S)
        ev <- .Call(C_soft_defi_renyi2, W2, f$U, as.double(S_eff), as.double(q_use),
                    1.0, -1.0, 0.35, 2L, 1L, 2.0, 1L, FALSE, 1.65,
                    -1.0, as.double(h_cond), -1L, 0.0)
        ev$fit
    }, numeric(1))

    best_idx <- which.min(scores)
    best <- prof_fits[[best_idx]]

    structure(list(
        K = best$K, model = sprintf("%s_b%.1f", best$cov_type, best$beta),
        key = names(prof_fits)[best_idx],
        S_eff = S_eff, ell_hat = neff_s$ell_hat,
        classification = best$classification, U = best$U, scores = scores,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_spatiotemporal")
}

#' @export
print.defi_spatiotemporal <- function(x, ...) {
    cat(sprintf("ST-Soft-DEFI-2-ICL Spatiotemporal (S = %d, S_eff = %.1f, K* = %d [%s])\n",
                nrow(x$U), x$S_eff, x$K, x$model))
    invisible(x)
}
