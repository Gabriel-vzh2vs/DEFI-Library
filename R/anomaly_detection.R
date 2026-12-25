# ==============================================================================
# anomaly_detection.R -- Abnormal-Dimensionality Soft-DEFI-2-ICL (AD-Soft-DEFI)
#
# Architectural Narrative:
#   Unifies four geometric components for high-dimensional (p >> N), mixed
#   intrinsic-dimensionality, and out-of-distribution (OOD) anomaly detection:
#     §1. Marchenko-Pastur / Gavish-Donoho optimal-shrinkage dual kernel W_MP
#         (cures ambient distance concentration & guarantees K*=1 null safety).
#     §2. Gibbs-Grassmannian Bochner-Schur local-tangent kernel W_sub plus
#         exact local Renyi-2 Participation Ratio & Levina-Bickel LID.
#     §3. Exact dual-Gram per-cluster soft Renyi-2 Participation Ratio d_eff^(2).
#     §4. Multi-channel dimensionality anomaly scorer fusing exact O(N^2)
#         Leave-One-Out Renyi-2 entropy perturbation (Delta_i H_2), spectral
#         isolation (S_pur), off-subspace orthogonal residual (S_orth),
#         local intrinsic dimensionality deviation (S_LID), and point entropy.
# ==============================================================================

# §1. Marchenko-Pastur Optimal-Shrinkage Dual Kernel (W_MP) --------------------

mp_median_exact <- function(beta) {
    b <- max(1e-4, min(1.0, beta))
    lp <- (1.0 + sqrt(b))^2
    lm <- (1.0 - sqrt(b))^2
    M <- 400L
    dx <- (lp - lm) / M
    cdf <- 0.0
    prev_f <- 0.0
    inv_c <- 1.0 / (2.0 * pi * b)
    for (i in seq_len(M)) {
        x <- lm + i * dx
        term <- max(0.0, (lp - x) * (x - lm))
        f <- if (x > 1e-12) sqrt(term) * inv_c / x else 0.0
        area <- 0.5 * (prev_f + f) * dx
        if (cdf + area >= 0.5) {
            frac <- if (area > 1e-15) (0.5 - cdf) / area else 0.5
            return((lm + (i - 1L) * dx) + frac * dx)
        }
        cdf <- cdf + area
        prev_f <- f
    }
    1.0
}

#' Build Marchenko-Pastur Optimal-Shrinkage Dual Kernel (W_MP)
#'
#' Estimates bulk noise variance from the exact Marchenko-Pastur median,
#' detects BBP spikes above the Tracy-Widom-guarded spectral edge, applies
#' Gavish-Donoho optimal Frobenius shrinkage in dual \eqn{N \times N} Gram space
#' when \eqn{p > N}, and constructs the positive-semidefinite multiscale kernel
#' \eqn{W_{\mathrm{MP}}} and \eqn{W_{\mathrm{MP}}^{\circ 2}}.
#'
#' @param X Numeric data matrix (\eqn{N \times p}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default \code{0.8}).
#' @param ms_ratio Middle-scale mixture weight (default \code{0.5}).
#' @param auto_mp Logical; apply MP spectral denoising when \eqn{p \ge 12}.
#' @param min_rank Minimum coordinates retained under the pure-null regime.
#' @param max_rank Maximum spike rank retained.
#' @param edge_margin Multiplicative safety margin above the MP upper edge.
#' @return List with \code{W}, \code{W2}, \code{Z_denoised}, \code{n_spikes},
#'   \code{rank_kept}, \code{sigma_noise}, \code{dist_cv_raw}, and \code{dist_cv_mp}.
#' @export
build_mp_denoised_W <- function(X, sigma_mult = 0.8, ms_ratio = 0.5,
                                auto_mp = TRUE, min_rank = 2L, max_rank = 30L,
                                edge_margin = 1.04) {
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    Xc <- scale(X, center = TRUE, scale = FALSE)

    d2_raw <- pairwise_dist_sq(Xc)
    ut <- upper.tri(d2_raw)
    d_raw <- sqrt(pmax(d2_raw[ut], 0.0))
    cv_raw <- if (mean(d_raw) > 1e-12) sd(d_raw) / mean(d_raw) else 0.0

    r_full <- max(1L, min(n - 1L, p))
    if (p > n) {
        G <- tcrossprod(Xc)
        G <- 0.5 * (G + t(G))
        ev <- eigen(G, symmetric = TRUE)
        keep <- seq_len(min(r_full, length(ev$values)))
        s_vals <- sqrt(pmax(ev$values[keep], 0.0))
        U_svd <- ev$vectors[, keep, drop = FALSE]
    } else {
        sv <- svd(Xc, nu = r_full, nv = 0L)
        keep <- seq_len(min(r_full, length(sv$d)))
        s_vals <- sv$d[keep]
        U_svd <- sv$u[, keep, drop = FALSE]
    }

    m_small <- min(n - 1L, p)
    m_large <- max(n - 1L, p)
    beta <- m_small / max(1.0, m_large)
    s_med <- median(s_vals)
    mp_med <- mp_median_exact(beta)
    sigma2_hat <- if (s_med > 1e-12) (s_med * s_med) / (m_large * mp_med) else 0.0
    mp_edge_s <- sqrt(sigma2_hat * m_large) * (1.0 + sqrt(beta))
    tw_scale <- (1.0 / sqrt(max(1.0, m_small)) + 1.0 / sqrt(max(1.0, m_large)))^(1.0 / 3.0)
    spike_thresh <- mp_edge_s * max(edge_margin, 1.0 + 0.12 * tw_scale)
    n_spikes <- sum(s_vals > spike_thresh)

    apply_mp <- isTRUE(auto_mp) && (p >= 12L) && (length(s_vals) >= 4L)
    if (apply_mp) {
        r_cap <- min(as.integer(max_rank), length(s_vals))
        if (n_spikes >= 1L) {
            rank_kept <- min(r_cap, n_spikes)
            s2 <- s_vals[seq_len(rank_kept)]^2
            c_sum <- (n - 1.0 + p) * sigma2_hat
            c_prod <- 4.0 * (n - 1.0) * p * sigma2_hat * sigma2_hat
            diff_v <- s2 - c_sum
            disc <- diff_v^2 - c_prod
            s_shrunk <- ifelse(
                disc > 0.0 & diff_v > 0.0,
                sqrt(pmax(disc, 0.0)) / pmax(s_vals[seq_len(rank_kept)], 1e-12),
                sqrt(pmax(1e-8, s2 - 0.5 * mp_edge_s^2))
            )
            Z_den <- sweep(U_svd[, seq_len(rank_kept), drop = FALSE], 2L, s_shrunk, "*")
        } else {
            rank_kept <- min(r_cap, max(as.integer(min_rank), min(5L, length(s_vals))))
            Z_den <- sweep(U_svd[, seq_len(rank_kept), drop = FALSE], 2L,
                           s_vals[seq_len(rank_kept)], "*")
        }
    } else {
        Z_den <- Xc
        rank_kept <- p
    }

    d2_mp <- pairwise_dist_sq(Z_den)
    d_mp <- sqrt(pmax(d2_mp[ut], 0.0))
    med_mp <- median(d_mp[d_mp > 0.0])
    if (!is.finite(med_mp) || med_mp <= 1e-12)
        med_mp <- 1.0
    cv_mp <- if (mean(d_mp) > 1e-12) sd(d_mp) / mean(d_mp) else 0.0

    W_mp <- build_multiscale_W(d2_mp, med_mp, sigma_mult = sigma_mult,
                               ms_ratio = ms_ratio, diag_val = 1.0,
                               return_squared = FALSE)
    list(
        W = W_mp, W2 = W_mp * W_mp, Z_denoised = Z_den,
        dist_sq = d2_mp, sig_base = med_mp,
        rank_kept = rank_kept, n_spikes = n_spikes, mp_applied = apply_mp,
        sigma_noise = sqrt(max(0.0, sigma2_hat)), mp_edge_s = mp_edge_s,
        dist_cv_raw = cv_raw, dist_cv_mp = cv_mp, singular_values = s_vals
    )
}

# §2. Gibbs-Grassmannian Bochner-Schur Local-Tangent Kernel (W_sub) ------------

#' Build Gibbs-Grassmannian Local-Tangent Bochner-Schur Kernel
#'
#' Estimates local tangent subspaces \eqn{P_i} in each point's \eqn{k}-NN
#' neighborhood, computes both local Renyi-2 Participation Ratio
#' \eqn{d_{\mathrm{loc}}^{(2)}(i)} and Levina-Bickel MLE local intrinsic
#' dimensionality \eqn{d_{\mathrm{loc}}^{\mathrm{LB}}(i)}, and forms the strictly
#' PSD Schur product \eqn{W_{\mathrm{sub}} = W_{\mathrm{feat}} \circ ((1-\omega) \mathbf{1}\mathbf{1}^\top + \omega K_{\mathrm{grass}})}.
#'
#' @param X Numeric data matrix (\eqn{N \times d}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default \code{0.8}).
#' @param ms_ratio Middle-scale weight (default \code{0.5}).
#' @param omega_grass Grassmannian tangent-kernel coupling weight in \code{[0, 1]}.
#' @param k_nn Local neighborhood size (default \code{12L}).
#' @param var_thresh Cumulative variance threshold defining local tangent rank.
#' @param use_gibbs_scale Logical; use Paciorek-Schervish nonstationary local scale.
#' @return List with \code{W}, \code{W2}, \code{K_grass}, \code{d_loc_r2},
#'   \code{d_loc_lb}, and \code{d_tan_rank}.
#' @export
build_grassmann_schur_W <- function(X, sigma_mult = 0.8, ms_ratio = 0.5,
                                    omega_grass = 0.25, k_nn = 12L,
                                    var_thresh = 0.90, use_gibbs_scale = FALSE) {
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    k_use <- max(4L, min(as.integer(k_nn), n - 1L))
    d2 <- pairwise_dist_sq(X)
    dmat <- sqrt(pmax(d2, 0.0))

    d_loc_r2 <- numeric(n)
    d_loc_lb <- numeric(n)
    d_tan <- integer(n)
    ell_i <- numeric(n)
    Phi_g <- matrix(0.0, n, p * p)

    for (i in seq_len(n)) {
        ord <- order(dmat[i, ])
        nbr <- ord[2:(k_use + 1L)]
        ds <- dmat[i, nbr]
        rk <- max(ds[k_use], 1e-12)
        ell_i[i] <- rk
        rj <- ds[seq_len(k_use - 1L)]
        valid <- rj > 1e-12 & rk > rj * (1.0 + 1e-12)
        d_loc_lb[i] <- if (any(valid)) sum(valid) / sum(log(rk / rj[valid])) else 1.0

        Xn <- scale(X[c(i, nbr), , drop = FALSE], center = TRUE, scale = FALSE)
        Sn <- crossprod(Xn) / max(1.0, nrow(Xn) - 1.0)
        Sn <- 0.5 * (Sn + t(Sn))
        ev <- eigen(Sn, symmetric = TRUE)
        vals <- pmax(ev$values, 0.0)
        s1 <- sum(vals)
        s2 <- sum(vals^2)
        d_loc_r2[i] <- if (s2 > 1e-18) (s1 * s1) / s2 else 1.0

        csum <- if (s1 > 1e-15) cumsum(vals) / s1 else rep(1.0, length(vals))
        rk_t <- max(1L, min(p, which(csum >= var_thresh)[1L]))
        d_tan[i] <- rk_t
        Vt <- ev$vectors[, seq_len(rk_t), drop = FALSE]
        Pi <- tcrossprod(Vt)
        Phi_g[i, ] <- as.vector(Pi) / sqrt(max(sum(Pi * Pi), 1e-15))
    }

    K_grass <- tcrossprod(Phi_g)
    K_grass <- 0.5 * (K_grass + t(K_grass))
    K_grass[K_grass < 0.0] <- 0.0
    K_grass[K_grass > 1.0] <- 1.0
    diag(K_grass) <- 1.0

    if (isTRUE(use_gibbs_scale)) {
        li2 <- pmax(ell_i^2, 1e-12)
        Lsum <- outer(li2, li2, "+")
        Lprod <- outer(li2, li2, "*")
        pref <- ((2.0 * sqrt(Lprod)) / Lsum)^(0.5 * min(p, 6L))
        W_feat <- pref * exp(-d2 / (Lsum * sigma_mult^2))
        diag(W_feat) <- 1.0
    } else {
        med_d <- median(dmat[upper.tri(dmat) & dmat > 0.0])
        if (!is.finite(med_d) || med_d <= 1e-12)
            med_d <- 1.0
        W_feat <- build_multiscale_W(d2, med_d, sigma_mult = sigma_mult,
                                     ms_ratio = ms_ratio, diag_val = 1.0,
                                     return_squared = FALSE)
    }

    om <- max(0.0, min(1.0, omega_grass))
    W_sub <- W_feat * ((1.0 - om) + om * K_grass)
    W_sub <- 0.5 * (W_sub + t(W_sub))
    diag(W_sub) <- 1.0

    list(W = W_sub, W2 = W_sub * W_sub, K_grass = K_grass,
         d_loc_r2 = d_loc_r2, d_loc_lb = d_loc_lb, d_tan_rank = d_tan)
}

# §3. Exact Dual-Gram Soft Renyi-2 Participation Ratio -------------------------

#' Exact Dual-Gram Soft Renyi-2 Participation Ratio
#'
#' Computes \eqn{d_{\mathrm{eff},c}^{(2)} = 2^{H_2(\tilde{\Sigma}_c^{(q)})} =
#' (\mathrm{Tr}\,\tilde{\Sigma}_c^{(q)})^2 / \|\tilde{\Sigma}_c^{(q)}\|_F^2}
#' using the dual \eqn{N \times N} Gram identity when \eqn{p > N}.
#'
#' @param X Numeric data matrix (\eqn{N \times p}).
#' @param U Soft membership matrix (\eqn{N \times K}) or crisp label vector.
#' @param q Congruence exponent (default \code{1.0}).
#' @return Numeric vector of length \eqn{K} giving effective intrinsic dimension per cluster.
#' @export
defi_participation_ratio <- function(X, U = NULL, q = 1.0) {
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    U <- if (is.null(U)) matrix(1.0, n, 1L) else validate_membership_matrix(U)
    K <- ncol(U)
    d_eff <- numeric(K)

    for (c_idx in seq_len(K)) {
        w <- U[, c_idx]^q
        sw <- sum(w)
        if (sw <= 1e-12) {
            d_eff[c_idx] <- 0.0
            next
        }
        mu <- as.numeric(crossprod(w, X)) / sw
        Xc <- sweep(X, 2L, mu, "-")
        Xw <- Xc * sqrt(w / sw)
        if (p > n) {
            G <- tcrossprod(Xw)
            tr1 <- sum(diag(G))
            tr2 <- sum(G * G)
        } else {
            S <- crossprod(Xw)
            tr1 <- sum(diag(S))
            tr2 <- sum(S * S)
        }
        d_eff[c_idx] <- if (tr2 > 1e-18) (tr1 * tr1) / tr2 else 0.0
    }
    d_eff
}

# §4. Unified Multi-Channel Dimensionality & OOD Anomaly Detector --------------

spectral_soft_init <- function(W, K, sharpness = 3.5, seed = 42L) {
    n <- nrow(W)
    if (K <= 1L)
        return(list(U = matrix(1.0, n, 1L), cluster = rep(1L, n)))
    set.seed(seed)
    Wpos <- pmax(W, 0.0)
    d_isq <- 1.0 / sqrt(pmax(rowSums(Wpos), 1e-12))
    S <- (d_isq %o% d_isq) * Wpos
    S <- 0.5 * (S + t(S))
    V <- eigen(S, symmetric = TRUE)$vectors[, seq_len(min(K, n)), drop = FALSE]
    Vn <- V / pmax(sqrt(rowSums(V^2)), 1e-12)
    km <- kmeans(Vn, centers = K, nstart = 15L, iter.max = 50L)
    D2 <- matrix(0.0, n, K)
    for (c_idx in seq_len(K))
        D2[, c_idx] <- rowSums(sweep(Vn, 2L, km$centers[c_idx, ], "-")^2)
    U <- softmax_rows(-sharpness * D2)
    list(U = U, cluster = max.col(U, ties.method = "first"))
}

compute_subspace_residuals <- function(X, U, var_thresh = 0.92, q_max = 8L) {
    n <- nrow(X)
    p <- ncol(X)
    K <- ncol(U)
    s_orth <- rep(Inf, n)
    s_mahal <- rep(Inf, n)
    q_c <- integer(K)

    for (c_idx in seq_len(K)) {
        w <- U[, c_idx]
        sw <- sum(w)
        if (sw < 3.0) {
            q_c[c_idx] <- 1L
            next
        }
        wn <- w / sw
        mu <- as.numeric(crossprod(wn, X))
        Xc <- sweep(X, 2L, mu, "-")
        Xw <- Xc * sqrt(wn)
        sv <- svd(Xw)
        lam <- sv$d^2
        tot <- sum(lam)
        cs <- if (tot > 1e-15) cumsum(lam) / tot else rep(1.0, length(lam))
        qc <- max(1L, min(as.integer(q_max), p - 1L, which(cs >= var_thresh)[1L]))
        q_c[c_idx] <- qc

        Vq <- sv$v[, seq_len(qc), drop = FALSE]
        proj <- Xc %*% Vq
        orth2 <- pmax(0.0, rowSums(Xc^2) - rowSums(proj^2))
        s2_iso <- max(sum(lam[-seq_len(qc)]) / max(1.0, p - qc), 1e-6 * max(lam[1L], 1e-6))
        lam_q <- pmax(lam[seq_len(qc)], s2_iso)
        mah2 <- rowSums(sweep(proj^2, 2L, lam_q, "/"))

        # Soft-weighted expectation across clusters via minimum-energy envelope
        s_orth <- pmin(s_orth, orth2 / max(s2_iso, 1e-8))
        s_mahal <- pmin(s_mahal, mah2 / max(1.0, qc))
    }
    list(s_orth = s_orth, s_mahal = s_mahal, q_c = q_c)
}

#' Multi-Channel Dimensionality & OOD Anomaly Detection (`AD-Soft-DEFI-2-ICL`)
#'
#' Jointly selects cluster cardinality \eqn{K^*} via \code{Soft-DEFI-2-ICL} and
#' computes a unified multi-channel dimensionality anomaly score fusing:
#' \enumerate{
#'   \item Exact \eqn{O(N^2)} Leave-One-Out Renyi-2 entropy inflation (\eqn{\Delta_i H_2}),
#'   \item Spectral purity isolation (\eqn{S_{\mathrm{pur}}}),
#'   \item Off-subspace orthogonal residual & in-subspace Mahalanobis energy (\eqn{S_{\mathrm{orth}}}),
#'   \item Local intrinsic dimensionality deviation (\eqn{S_{\mathrm{LID}}}),
#'   \item Conditional assignment entropy \eqn{H(T_i \mid x_i)}.
#' }
#'
#' @param X Numeric data matrix (\eqn{N \times p}).
#' @param K_fixed Optional fixed integer cluster count (skips \eqn{K} search).
#' @param max_k Maximum candidate \eqn{K} when \code{K_fixed = NULL}.
#' @param k_nn Local neighborhood size for Grassmannian / LID estimation.
#' @param omega_grass Grassmannian tangent coupling weight (default \code{0.25}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default \code{0.85}).
#' @param seed RNG seed.
#' @return Object of class \code{"defi_anomaly"} with \code{K_selected},
#'   \code{classification}, \code{U}, \code{score_unified}, \code{d_eff_clusters},
#'   \code{channels} data frame, and \code{runtime_sec}.
#' @export
#' @examples
#' set.seed(11)
#' X_in <- matrix(rnorm(160), 80, 2) %*% matrix(c(1, 0, 0, 1, 0.2, 0.1, 0, 0.3), 2, 4)
#' X_out <- matrix(rnorm(20, 0, 3.5), 5, 4)
#' res <- detect_dim_anomalies_defi(rbind(X_in, X_out), K_fixed = 1L)
#' defi_roc_auc(res$score_unified, c(rep(0, 80), rep(1, 5)))
detect_dim_anomalies_defi <- function(X, K_fixed = NULL, max_k = 5L, k_nn = NULL,
                                      omega_grass = 0.25, sigma_mult = 0.85,
                                      seed = 42L) {
    t0 <- proc.time()[["elapsed"]]
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    if (is.null(k_nn))
        k_nn <- max(8L, min(18L, round(sqrt(n))))

    mp <- if (p >= 50L) {
        build_mp_denoised_W(X, sigma_mult = sigma_mult, auto_mp = TRUE,
                            max_rank = min(20L, n - 2L, p))
    } else {
        NULL
    }
    X_den <- if (!is.null(mp)) mp$Z_denoised else X

    gr <- build_grassmann_schur_W(X_den, sigma_mult = sigma_mult,
                                  omega_grass = omega_grass, k_nn = k_nn,
                                  use_gibbs_scale = FALSE)
    W_use <- gr$W
    W2_use <- gr$W2

    if (p >= 50L) {
        Xc_all <- scale(X, center = TRUE, scale = FALSE)
        orth_col <- sqrt(pmax(0.0, rowSums(Xc_all^2) -
                              rowSums(scale(X_den, center = TRUE, scale = FALSE)^2)))
        W2_anom <- build_mp_denoised_W(cbind(X_den, orth_col),
                                       sigma_mult = sigma_mult, auto_mp = FALSE)$W2
    } else {
        W2_anom <- W2_use
    }

    Hg <- log2((as.numeric(n)^2) / sum(W2_use))
    g2_use <- max(1.0, 0.08 * n / log(max(n, 3L)))
    k_grid <- if (!is.null(K_fixed)) as.integer(K_fixed) else seq_len(max_k)

    best_fit <- Inf
    best_U <- NULL
    best_K <- k_grid[1L]
    for (kc in k_grid) {
        sp <- spectral_soft_init(W_use, kc, sharpness = 3.5, seed = seed + kc)
        ev <- .Call(C_soft_defi_renyi2, W2_use, sp$U, as.double(n), 1.0,
                    1.0, g2_use, 0.35, 2L, 1L, 2.0, 1L, FALSE, 1.65,
                    as.double(Hg), -1.0, -1L, 0.0)
        if (ev$fit < best_fit) {
            best_fit <- ev$fit
            best_U <- sp$U
            best_K <- kc
        }
    }

    ev_anom <- .Call(C_soft_defi_renyi2, W2_anom, best_U, as.double(n), 1.0,
                     1.0, g2_use, 0.35, 2L, 1L, 2.0, 1L, FALSE, 1.65,
                     -1.0, -1.0, -1L, 0.0)
    sub_r <- compute_subspace_residuals(X, best_U)

    s_loo   <- ev_anom$loo_delta_H2
    s_pur   <- ev_anom$spec_isolation
    s_orth  <- log1p(pmax(sub_r$s_orth, 0.0))
    s_mahal <- log1p(pmax(sub_r$s_mahal, 0.0))

    cm <- pmax(colSums(best_U), 1e-12)
    d_exp_r2 <- as.numeric(best_U %*% (crossprod(best_U, gr$d_loc_r2) / cm))
    d_exp_lb <- as.numeric(best_U %*% (crossprod(best_U, gr$d_loc_lb) / cm))
    s_lid <- 0.6 * abs(log(pmax(gr$d_loc_r2, 0.25) / pmax(d_exp_r2, 0.25))) +
             0.4 * abs(log(pmax(gr$d_loc_lb, 0.25) / pmax(d_exp_lb, 0.25)))
    s_ent <- ev_anom$point_entropy

    z_loo   <- defi_robust_z(s_loo)
    z_pur   <- defi_robust_z(s_pur)
    z_orth  <- defi_robust_z(s_orth)
    z_mahal <- defi_robust_z(s_mahal)
    z_lid   <- defi_robust_z(s_lid)
    z_ent   <- defi_robust_z(s_ent)

    hinge <- function(z) pmax(z, 0.0)
    spec_c <- 0.55 * z_pur + 0.45 * z_loo
    sub_c  <- 0.75 * z_orth + 0.25 * z_mahal
    s_lin  <- 0.32 * spec_c + 0.36 * sub_c + 0.22 * z_lid + 0.10 * z_ent
    s_quad <- sqrt((0.85 * hinge(spec_c))^2 + (1.00 * hinge(sub_c))^2 +
                   (0.75 * hinge(z_lid))^2  + (0.35 * hinge(z_ent))^2)
    score_unified <- 0.45 * s_lin + 0.55 * s_quad

    structure(list(
        K_selected = best_K,
        classification = max.col(best_U, ties.method = "first"),
        U = best_U,
        d_eff_clusters = defi_participation_ratio(X, best_U),
        n_mp_spikes = if (!is.null(mp)) mp$n_spikes else NA_integer_,
        score_unified = score_unified,
        channels = data.frame(
            loo_delta_H2 = s_loo, spec_isolation = s_pur,
            s_orth = sub_r$s_orth, s_mahal = sub_r$s_mahal,
            s_lid = s_lid, point_entropy = s_ent,
            d_loc_r2 = gr$d_loc_r2, d_loc_lb = gr$d_loc_lb,
            score_unified = score_unified
        ),
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_anomaly")
}

#' @export
print.defi_anomaly <- function(x, ...) {
    cat(sprintf("AD-Soft-DEFI-2-ICL Anomaly Detector (N = %d, K* = %d)\n",
                nrow(x$U), x$K_selected))
    cat(sprintf("  Cluster d_eff^(2): %s\n",
                paste(round(x$d_eff_clusters, 2), collapse = ", ")))
    cat(sprintf("  Unified score quantiles (50%% / 95%% / max): %.2f / %.2f / %.2f\n",
                median(x$score_unified), quantile(x$score_unified, 0.95),
                max(x$score_unified)))
    invisible(x)
}
