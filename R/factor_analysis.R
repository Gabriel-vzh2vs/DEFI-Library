# ==============================================================================
# factor_analysis.R -- Soft-DEFI Latent Factor & PCA Dimensionality Selection.
#
# Architectural Summary:
#   Provides two complementary latent-dimensionality selectors for factor
#   analysis and psychometrics:
#     §1. `soft_defi_factor_select()` -- Cross-loading EFA/PCA selection from
#         a correlation matrix R using varimax-rotated communality shares
#         U_{ic} = |Lambda_{ic}|^r / sum_{c'} |Lambda_{ic'}|^r.
#     §2. `select_factor_defi()` -- Robust Soft-DEFI-2-ICL factor selection
#         directly from raw item data X using Spearman-sin copula correlation
#         R_rob, exact Marchenko-Pastur + Tracy-Widom m* = 0 null gating, a
#         minimum effective-item identifiability barrier (rejecting 2-item
#         residual doublets), and exact O(m p^2) C99 Renyi-2 Soft-DEFI-2-ICL
#         on R_rob^{o2}.
# ==============================================================================

# §1. Cross-Loading Factor / PCA Selection from a Correlation Matrix -----------

#' Soft-DEFI Cross-Loading Factor Dimensionality Selection
#'
#' Maps varimax-rotated principal loadings from a correlation matrix \eqn{R}
#' into communality-share soft memberships
#' \eqn{U_{ic} \propto |\Lambda_{ic}|^r} and selects the optimal latent factor
#' count \eqn{m^*} via \code{\link{SoftDefi.index}}.
#'
#' @param R Symmetric feature correlation matrix (\eqn{p \times p}).
#' @param max_factors Maximum candidate factor count.
#' @param r Loading power exponent (default \code{2.0}, communality shares).
#' @param alpha Renyi order (default \code{1.0}).
#' @param q Operator exponent (default \code{1.0}; \code{2.0} for Quadratic).
#' @param weighting \code{"mass"} or \code{"uniform"}.
#' @param gamma1,gamma2 Hybrid and structural penalty weights.
#' @param n_sample Sample size for BIC penalty (defaults to \eqn{p}).
#' @return List with \code{optimal_m_soft}, \code{optimal_m_hard},
#'   \code{results}, \code{U_opt}, and \code{U_all}.
#' @export
#' @examples
#' set.seed(1)
#' F_sc <- matrix(rnorm(600), 200, 3)
#' L <- matrix(0, 12, 3)
#' L[1:4, 1] <- 0.8; L[5:8, 2] <- 0.8; L[9:12, 3] <- 0.8
#' L[c(1, 5, 9), c(2, 3, 1)] <- 0.35
#' X <- F_sc %*% t(L) + matrix(rnorm(2400, 0, 0.5), 200, 12)
#' soft_defi_factor_select(cor(X), max_factors = 5L)$optimal_m_soft
soft_defi_factor_select <- function(
    R, max_factors = NULL, r = 2.0, alpha = 1.0, q = 1.0,
    weighting = "mass", gamma1 = 0.5, gamma2 = 0.5, n_sample = NULL
) {
    R <- as.matrix(R)
    p <- ncol(R)
    if (is.null(max_factors))
        max_factors <- min(8L, p - 1L)
    if (is.null(n_sample))
        n_sample <- p

    eig <- eigen(R, symmetric = TRUE)
    evals <- pmax(eig$values, 0.0)
    evecs <- eig$vectors
    U_list <- vector("list", max_factors)
    rows <- vector("list", max_factors)

    for (m in seq_len(max_factors)) {
        L_raw <- sweep(evecs[, seq_len(m), drop = FALSE], 2L, sqrt(evals[seq_len(m)]), "*")
        L_rot <- if (m >= 2L) {
            tryCatch(unclass(varimax(L_raw)$loadings), error = function(e) L_raw)
        } else {
            L_raw
        }
        L_abs <- abs(L_rot)
        U_m <- L_abs^r
        rs <- rowSums(U_m)
        if (any(rs <= 1e-12))
            U_m[rs <= 1e-12, ] <- 1.0 / m
        U_m <- U_m / rowSums(U_m)
        U_list[[m]] <- U_m

        sd_fit <- SoftDefi.index(R, U_m, method = "spectral", alpha = alpha, q = q,
                                 weighting = weighting, n_sample = n_sample,
                                 penalty = "hybrid", gamma1 = gamma1, gamma2 = gamma2,
                                 return_components = TRUE)
        hd_fit <- SoftDefi.index(R, max.col(L_abs, ties.method = "first"),
                                 method = "spectral", alpha = alpha, q = 1.0,
                                 weighting = "uniform", n_sample = n_sample,
                                 penalty = "hybrid", gamma1 = gamma1, gamma2 = gamma2,
                                 return_components = TRUE)
        rows[[m]] <- data.frame(
            m = m,
            soft_defi = sd_fit$Components$fit_total,
            hard_defi = hd_fit$Components$fit_total,
            H_cond = sd_fit$Components$conditional_membership_entropy,
            I_XT = sd_fit$Components$mutual_information_XT
        )
    }

    res_df <- do.call(rbind, rows)
    opt_soft <- res_df$m[which.min(res_df$soft_defi)]
    list(
        optimal_m_soft = opt_soft,
        optimal_m_hard = res_df$m[which.min(res_df$hard_defi)],
        results = res_df,
        U_opt = U_list[[opt_soft]],
        U_all = U_list
    )
}

# §2. Robust Soft-DEFI-2-ICL Factor Dimensionality Selection -------------------

#' Robust Latent Factor Dimensionality Selection (`Soft-DEFI-2-ICL`)
#'
#' Estimates latent factor count \eqn{m^* \in \{0, 1, \dots, \mathrm{max\_m}\}}
#' directly from an observation-by-item matrix \eqn{X} using:
#' \enumerate{
#'   \item Robust Spearman-sin copula correlation \eqn{R_{\mathrm{rob}}}
#'     (resistant to heavy-tailed Student-\eqn{t} distributions and aberrant rows),
#'   \item Exact Marchenko-Pastur + Tracy-Widom zero-factor (\eqn{m^* = 0}) null gate,
#'   \item Minimum effective-item identifiability barrier rejecting spurious
#'     2-item residual doublets,
#'   \item Sign-invariant \eqn{O(m p^2)} Renyi-2 \code{Soft-DEFI-2-ICL} on
#'     \eqn{R_{\mathrm{rob}}^{\circ 2}} executed in C99.
#' }
#'
#' @param X Numeric observation-by-item data matrix (\eqn{N \times p}).
#' @param max_m Maximum candidate factor count (default \code{7L}).
#' @param cor_method \code{"spearman_sin"} (default, robust) or \code{"pearson"}.
#' @param load_power Power exponent applied to absolute varimax loadings when
#'   forming soft item-factor memberships (default \code{4.0}).
#' @param min_eff_items Minimum effective items per factor to pass the
#'   identifiability barrier (default \code{2.4}).
#' @param gamma2_fac Optional structural penalty override.
#' @param gamma_ent_fac Classification-entropy ICL weight (default \code{0.35}).
#' @param allow_m0 Logical; enable exact Marchenko-Pastur \eqn{m^* = 0} null gating.
#' @return Object of class \code{"defi_factor"} containing \code{m_povm},
#'   \code{m_quad}, \code{m_hard}, \code{m0_null_triggered}, \code{lambda_max},
#'   \code{mp_thresh}, \code{d_eff_corr}, \code{R}, \code{scores},
#'   \code{U_povm}, \code{hard_povm}, \code{loadings_povm}, and \code{runtime_sec}.
#' @export
#' @examples
#' set.seed(42)
#' F_sc <- matrix(rnorm(600), 200, 3)
#' L <- matrix(0, 15, 3)
#' L[1:5, 1] <- 0.78; L[6:10, 2] <- 0.78; L[11:15, 3] <- 0.78
#' X <- F_sc %*% t(L) + matrix(rnorm(3000, 0, 0.55), 200, 15)
#' fit <- select_factor_defi(X, max_m = 5L)
#' fit
select_factor_defi <- function(
    X, max_m = 7L, cor_method = c("spearman_sin", "pearson"),
    load_power = 4.0, min_eff_items = 2.4, gamma2_fac = NULL,
    gamma_ent_fac = 0.35, allow_m0 = TRUE
) {
    t0 <- proc.time()[["elapsed"]]
    cor_method <- match.arg(cor_method)
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)

    R <- defi_robust_cor(X, method = cor_method)
    R2 <- R * R
    storage.mode(R2) <- "double"

    ev_R <- eigen(R, symmetric = TRUE)
    eigs <- pmax(ev_R$values, 0.0)
    V_R <- ev_R$vectors

    gamma_mp <- p / max(n, 2L)
    lam_mp <- (1.0 + sqrt(gamma_mp))^2
    tw_margin <- (1.0 + sqrt(gamma_mp)) *
                 ((1.0 / sqrt(max(n, 2L))) + (1.0 / sqrt(max(p, 2L))))^(1.0 / 3.0)
    mp_thresh <- lam_mp + tw_margin

    Hg <- log2((as.numeric(p)^2) / max(sum(R2), 1e-15))
    g2_use <- if (!is.null(gamma2_fac)) {
        as.numeric(gamma2_fac)
    } else {
        max(0.50, 0.09 * p / log(max(p, 3L)))
    }

    m_cap <- max(1L, min(as.integer(max_m), floor(p / 3L)))
    rows <- vector("list", m_cap)
    U_list <- list()

    for (mc in seq_len(m_cap)) {
        if (mc == 1L) {
            L <- matrix(V_R[, 1L] * sqrt(eigs[1L]), ncol = 1L)
            U <- matrix(1.0, p, 1L)
            hard_cls <- rep(1L, p)
            min_nc <- as.numeric(p)
        } else {
            L_raw <- sweep(V_R[, seq_len(mc), drop = FALSE], 2L,
                           sqrt(eigs[seq_len(mc)]), "*")
            L_rot <- tryCatch(
                unclass(varimax(L_raw, normalize = TRUE)$loadings)[, seq_len(mc), drop = FALSE],
                error = function(e) L_raw
            )
            L <- as.matrix(L_rot)
            W_load <- abs(L)^load_power
            rs <- rowSums(W_load)
            U <- sweep(W_load, 1L, pmax(rs, 1e-12), "/")
            if (any(rs < 1e-12))
                U[rs < 1e-12, ] <- 1.0 / mc
            hard_cls <- max.col(U, ties.method = "first")
            min_nc <- min(colSums(U))
        }

        valid_m <- (mc == 1L) || (min_nc >= min_eff_items && length(unique(hard_cls)) == mc)
        r_povm <- .Call(C_soft_defi_renyi2, R2, U, as.double(p), 1.0, 1.0,
                        g2_use, 0.50, 2L, 1L, as.double(gamma_ent_fac), 1L,
                        FALSE, 1.65, as.double(Hg), -1.0, -1L, 0.0)
        r_quad <- .Call(C_soft_defi_renyi2, R2, U, as.double(p), 2.0, 1.0,
                        g2_use, 0.50, 2L, 1L, as.double(gamma_ent_fac), 1L,
                        FALSE, 1.65, as.double(Hg), -1.0, -1L, 0.0)
        Uh <- hard_to_membership(hard_cls)
        r_hard <- .Call(C_soft_defi_renyi2, R2, Uh, as.double(p), 1.0, 1.0,
                        g2_use, 0.50, 2L, 0L, 0.0, 1L, FALSE, 1.65,
                        as.double(Hg), -1.0, -1L, 0.0)

        pen_inv <- if (valid_m) 0.0 else 1e6
        rows[[mc]] <- data.frame(
            m = mc, Valid = valid_m, Min_Eff_Items = min_nc,
            POVM_Fit = r_povm$fit + pen_inv,
            Quad_Fit = r_quad$fit + pen_inv,
            Hard_Fit = r_hard$fit + pen_inv,
            Sys_Ent = r_povm$sys_ent,
            ICL_Pen = r_povm$icl_pen,
            H_Marg = r_povm$H_marg,
            stringsAsFactors = FALSE
        )
        U_list[[as.character(mc)]] <- list(U = U, hard = hard_cls, L = L)
    }

    df_sc <- do.call(rbind, rows)
    m0_null <- isTRUE(allow_m0) && (eigs[1L] <= mp_thresh)

    if (m0_null) {
        m_povm <- 0L
        m_quad <- 0L
        m_hard <- 0L
    } else {
        m_povm <- as.integer(df_sc$m[which.min(df_sc$POVM_Fit)])
        m_quad <- as.integer(df_sc$m[which.min(df_sc$Quad_Fit)])
        m_hard <- as.integer(df_sc$m[which.min(df_sc$Hard_Fit)])
    }

    structure(list(
        m_povm = m_povm,
        m_quad = m_quad,
        m_hard = m_hard,
        m0_null_triggered = m0_null,
        lambda_max = eigs[1L],
        mp_thresh = mp_thresh,
        d_eff_corr = (p * p) / max(sum(R2), 1e-15),
        R = R,
        scores = df_sc,
        U_povm = if (m_povm >= 1L) U_list[[as.character(m_povm)]]$U else NULL,
        hard_povm = if (m_povm >= 1L) U_list[[as.character(m_povm)]]$hard else rep(0L, p),
        loadings_povm = if (m_povm >= 1L) U_list[[as.character(m_povm)]]$L else NULL,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_factor")
}

#' @export
print.defi_factor <- function(x, ...) {
    cat(sprintf("Soft-DEFI-2-ICL Factor Analysis (p = %d, d_eff = %.2f)\n",
                ncol(x$R), x$d_eff_corr))
    cat(sprintf("  Selected m* : POVM = %d | Quad = %d | Hard = %d (MP null = %s)\n",
                x$m_povm, x$m_quad, x$m_hard,
                if (x$m0_null_triggered) "triggered" else "no"))
    cat(sprintf("  Leading eig : lambda_1 = %.3f (MP threshold = %.3f)\n",
                x$lambda_max, x$mp_thresh))
    invisible(x)
}
