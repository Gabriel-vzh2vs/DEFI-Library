# ==============================================================================
# soft_defi_core.R -- Operator-theoretic Soft-DEFI, Hellmann-Feynman gradients,
# Quantum Holevo / Information Bottleneck diagnostics, direct IB optimizer,
# and cross-loading factor dimensionality selection.
#
# Mathematical Foundation:
#   Given a symmetric similarity/correlation matrix R (p x p) and a soft
#   membership matrix U in [0, 1]^{p x K}, define the diagonal congruence
#   operator for community c:
#       R_c(U) = D_c^{q/2} R D_c^{q/2},   D_c = diag(U_{.c}).
#   - For crisp binary U, R_c(U) has the exact same nonzero spectrum as the
#     hard submatrix R[idx_c, idx_c], yielding exact Hard-DEFI equivalence.
#   - For q = 1, K_c = D_c^{1/2} defines a Quantum POVM (sum_c K_c^T K_c = I_p)
#     whose Kraus channel attenuates off-diagonal coherence by the
#     Bhattacharyya coefficient G_{ij}(U) = sum_c sqrt(U_{ic} U_{jc}).
#   - Differentiating the Renyi-alpha spectral entropy via Hellmann-Feynman
#     gives the exact nonsingular log-membership gradient:
#       d H_alpha(R_c) / d ln(U_{ic}) = q * sum_{m: lam_m > 0} g_m lam_m V_{im}^2.
# ==============================================================================

# §1. Density Matrix & Soft Spectral / Laplacian / Gaussian Entropies ----------

#' Project a Symmetric Matrix to a PSD Unit-Trace Density Matrix
#'
#' @param S Symmetric numeric matrix (\eqn{p \times p}).
#' @return Positive-semidefinite matrix with trace 1.
#' @export
soft_to_density <- function(S) {
    ev <- eigen(S, symmetric = TRUE)
    vals <- pmax(ev$values, 0.0)
    s <- sum(vals)
    if (s <= 1e-15)
        return(S * 0.0)
    (ev$vectors %*% (vals * t(ev$vectors))) / s
}

#' Soft Spectral Renyi Entropy and Analytic Hellmann-Feynman Gradient
#'
#' Evaluates \eqn{H_\alpha(\mathrm{to\_density}(D_c^{q/2} R D_c^{q/2}))} and,
#' when \code{compute_grad = TRUE}, its exact derivative with respect to
#' \eqn{\ln u_i}.
#'
#' @param R Symmetric similarity or correlation matrix (\eqn{p \times p}).
#' @param u Nonnegative membership vector of length \eqn{p}.
#' @param alpha Renyi order (\code{1.0} yields von Neumann / Shannon bits).
#' @param q Membership congruence exponent (\code{1}: POVM; \code{2}: Quadratic).
#' @param compute_grad Logical; compute analytic gradient \code{dH_dlnu}.
#' @param eig_tol Eigenvalue positivity cutoff (default \code{1e-12}).
#' @return List with \code{H}, \code{dH_dlnu}, \code{trace_pos}, and \code{eff_rank}.
#' @export
calc_soft_spectral_renyi <- function(R, u, alpha = 1.0, q = 1.0,
                                     compute_grad = FALSE, eig_tol = 1e-12) {
    p_dim <- nrow(R)
    active <- which(u > 1e-15)
    if (length(active) == 0L)
        return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim),
                    trace_pos = 0.0, eff_rank = 0.0))

    w_act <- u[active]^(0.5 * q)
    A_act <- (w_act %o% w_act) * R[active, active, drop = FALSE]
    A_act <- 0.5 * (A_act + t(A_act))

    if (length(active) == 1L) {
        val1 <- max(A_act[1L, 1L], 0.0)
        return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim),
                    trace_pos = val1,
                    eff_rank = if (val1 > eig_tol) 1.0 else 0.0))
    }

    ev <- eigen(A_act, symmetric = TRUE, only.values = !compute_grad)
    pos <- ev$values > eig_tol
    if (!any(pos))
        return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim),
                    trace_pos = 0.0, eff_rank = 0.0))

    lam <- ev$values[pos]
    S <- sum(lam)
    probs <- lam / S

    if (abs(alpha - 1.0) < 1e-5) {
        H <- -sum(probs * log2(probs))
        if (compute_grad)
            g <- (-log2(probs) - H) / S
    } else {
        Z_a <- sum(probs^alpha)
        H <- (1.0 / (1.0 - alpha)) * log2(Z_a)
        if (compute_grad)
            g <- (alpha / ((1.0 - alpha) * S * log(2.0))) *
                 ((probs^(alpha - 1.0)) / Z_a - 1.0)
    }

    dH_dlnu <- NULL
    if (compute_grad) {
        V <- ev$vectors[, pos, drop = FALSE]
        dH_dlnu <- numeric(p_dim)
        dH_dlnu[active] <- q * as.vector((V^2) %*% (g * lam))
    }
    list(H = H, dH_dlnu = dH_dlnu, trace_pos = S, eff_rank = 2^H)
}

#' Soft Laplacian Renyi Entropy
#'
#' @param R Symmetric similarity matrix (\eqn{p \times p}).
#' @param u Nonnegative membership vector of length \eqn{p}.
#' @param alpha Renyi order (default \code{1.0}).
#' @param q Congruence exponent (default \code{1.0}).
#' @return Scalar entropy in bits.
#' @export
calc_soft_laplacian_renyi <- function(R, u, alpha = 1.0, q = 1.0) {
    active <- which(u > 1e-15)
    if (length(active) < 2L)
        return(0.0)
    w_act <- u[active]^(0.5 * q)
    W_act <- abs(R[active, active, drop = FALSE])
    diag(W_act) <- 0.0
    W_soft <- (w_act %o% w_act) * W_act
    L_soft <- -W_soft
    diag(L_soft) <- -rowSums(L_soft)
    L_soft <- 0.5 * (L_soft + t(L_soft))
    evals <- eigen(L_soft, symmetric = TRUE, only.values = TRUE)$values
    evals <- evals[evals > 1e-10]
    if (length(evals) == 0L)
        return(0.0)
    probs <- evals / sum(evals)
    if (abs(alpha - 1.0) < 1e-5) {
        -sum(probs * log2(probs))
    } else {
        (1.0 / (1.0 - alpha)) * log2(sum(probs^alpha))
    }
}

#' Soft Gaussian Spectral Entropy
#'
#' @param R Symmetric similarity matrix (\eqn{p \times p}).
#' @param u Nonnegative membership vector of length \eqn{p}.
#' @param alpha Unused; retained for API symmetry.
#' @param q Congruence exponent (default \code{1.0}).
#' @return Scalar Gaussian spectral log-determinant entropy.
#' @export
calc_soft_gaussian_entropy <- function(R, u, alpha = 1.0, q = 1.0) {
    active <- which(u > 1e-15)
    if (length(active) < 2L)
        return(0.0)
    w_act <- u[active]^(0.5 * q)
    A_act <- (w_act %o% w_act) * R[active, active, drop = FALSE]
    A_act <- 0.5 * (A_act + t(A_act))
    evals <- eigen(A_act, symmetric = TRUE, only.values = TRUE)$values
    evals <- evals[evals > 1e-10]
    if (length(evals) == 0L)
        return(0.0)
    0.5 * sum(log(evals))
}

# §2. Quantum Holevo Information & Information Bottleneck Diagnostics ----------

#' Compute Quantum Holevo Information and IB Diagnostics
#'
#' Evaluates classical Information Bottleneck rates (\eqn{H(T)}, \eqn{H(T \mid X)},
#' \eqn{I(X; T)}), Fuzzy Partition Coefficient, and the Quantum POVM Holevo
#' information \eqn{\chi(U; \rho) = H(\mathcal{E}_U(\rho)) - \sum_c p_c H(\rho_c)}.
#'
#' @param R Symmetric similarity/correlation matrix (\eqn{p \times p}).
#' @param U Row-stochastic membership matrix (\eqn{p \times K}).
#' @param alpha Renyi order (default \code{1.0} for exact von Neumann Holevo bound).
#' @return Named list of quantum and classical IB quantities.
#' @export
compute_soft_ib_diagnostics <- function(R, U, alpha = 1.0) {
    U <- validate_membership_matrix(U, normalize = TRUE)
    p <- nrow(U)
    K <- ncol(U)

    n_eff <- colSums(U)
    P_c <- n_eff / p
    P_pos <- P_c[P_c > 1e-15]
    H_T_nats <- -sum(P_pos * log(P_pos))
    U_pos <- U[U > 1e-15]
    H_cond_nats <- -sum(U_pos * log(U_pos)) / p
    I_XT_nats <- max(0.0, H_T_nats - H_cond_nats)

    rho <- soft_to_density(R)
    H_rho <- calc_soft_spectral_renyi(rho, rep(1.0, p), alpha = alpha, q = 1.0)$H
    G_bc <- tcrossprod(sqrt(U))
    E_rho <- 0.5 * (G_bc * rho + t(G_bc * rho))
    H_E_rho <- calc_soft_spectral_renyi(E_rho, rep(1.0, p), alpha = alpha, q = 1.0)$H

    p_rho_c <- numeric(K)
    H_rho_c <- numeric(K)
    for (c_idx in seq_len(K)) {
        res_c <- calc_soft_spectral_renyi(rho, U[, c_idx], alpha = alpha, q = 1.0)
        p_rho_c[c_idx] <- res_c$trace_pos
        H_rho_c[c_idx] <- res_c$H
    }
    if (sum(p_rho_c) > 1e-15)
        p_rho_c <- p_rho_c / sum(p_rho_c)
    cond_H_rho <- sum(p_rho_c * H_rho_c)

    list(
        H_T_nats = H_T_nats,
        H_T_bits = H_T_nats / log(2.0),
        H_T_given_X_nats = H_cond_nats,
        H_T_given_X_bits = H_cond_nats / log(2.0),
        I_XT_nats = I_XT_nats,
        I_XT_bits = I_XT_nats / log(2.0),
        fpc = mean(rowSums(U^2)),
        crispness = if (K > 1L) 1.0 - (H_cond_nats / log(K)) else 1.0,
        K_perplexity = exp(H_T_nats),
        H_rho = H_rho,
        H_E_rho = H_E_rho,
        cond_H_rho = cond_H_rho,
        holevo_chi = max(0.0, H_E_rho - cond_H_rho),
        spectral_gain = H_rho - cond_H_rho,
        decoherence_cost = max(0.0, H_E_rho - H_rho),
        effective_sizes = n_eff,
        cluster_proportions = P_c
    )
}

# §3. SoftDefi.index(): Unified Soft-Partition Double Entropy Fit Index --------

#' Soft-Partition Double Entropy Fit Index (Soft-DEFI)
#'
#' Evaluates the operator-theoretic Soft-DEFI objective on an arbitrary
#' row-stochastic membership matrix \eqn{U \in [0, 1]^{p \times K}} or hard
#' partition vector. Reduces identically to Hard-DEFI on binary partitions when
#' \code{weighting = "uniform"}, \code{k_mode = "active"}, and \code{tau = 0}.
#'
#' @param correlation_matrix Symmetric correlation, covariance, or affinity matrix (\eqn{p \times p}).
#' @param U Soft membership matrix (\eqn{p \times K}) or hard partition vector.
#' @param method Entropy estimator: \code{"spectral"}, \code{"laplacian"}, or \code{"gaussian"}.
#' @param alpha Renyi order (default \code{1.0}; \code{2.0} gives exact collision entropy).
#' @param q Operator exponent (\code{1.0}: exact POVM; \code{2.0}: Quadratic).
#' @param weighting Within-cluster aggregation: \code{"mass"} or \code{"uniform"}.
#' @param k_mode Effective cluster count: \code{"active"} or \code{"perplexity"}.
#' @param tau Information Bottleneck temperature (\eqn{\tau \ge 0}).
#' @param n_sample Effective sample size for BIC term (defaults to \eqn{p}).
#' @param penalty Objective branch: \code{"hybrid"}, \code{"tefi"}, \code{"bic-structural"}, \code{"bic"}, or \code{"aic"}.
#' @param gamma1 Hybrid weight between BIC (\code{1}) and TEFI (\code{0}).
#' @param gamma2 Structural dimensionality penalty weight.
#' @param gamma_bal Balance penalty weight.
#' @param balance Balance mode: \code{"none"}, \code{"uniform"}, or \code{"entropy-floor"}.
#' @param min_balance_entropy Floor for normalized size entropy \eqn{H(T) / \ln K}.
#' @param structural_penalty_all Apply \code{gamma2} and balance penalty across all penalty modes.
#' @param min_eff_size Minimum effective cluster mass threshold.
#' @param compute_ib Logical; compute full Quantum Holevo diagnostics.
#' @param return_components Logical; return full component breakdown list.
#' @param verbose Logical; print a one-line fit summary.
#' @return A one-row data frame of fit metrics (or list with \code{Fit} and \code{Components}).
#' @export
#' @examples
#' set.seed(1)
#' X <- rbind(matrix(rnorm(30, 0, 0.3), 15, 2), matrix(rnorm(30, 3, 0.3), 15, 2))
#' W <- build_multiscale_W(pairwise_dist_sq(X), median(dist(X)))
#' SoftDefi.index(W, rep(1:2, each = 15), alpha = 2, q = 1)
SoftDefi.index <- function(
    correlation_matrix, U,
    method = c("spectral", "laplacian", "gaussian"),
    alpha = 1.0, q = 1.0,
    weighting = c("mass", "uniform"),
    k_mode = c("active", "perplexity"),
    tau = 0.0, n_sample = NULL,
    penalty = c("hybrid", "tefi", "bic-structural", "bic", "aic"),
    gamma1 = 0.5, gamma2 = 0.0, gamma_bal = 0.0,
    balance = c("none", "uniform", "entropy-floor"),
    min_balance_entropy = 0.8, structural_penalty_all = FALSE,
    min_eff_size = 1e-6, compute_ib = FALSE,
    return_components = FALSE, verbose = FALSE
) {
    method    <- match.arg(method)
    weighting <- match.arg(weighting)
    k_mode    <- match.arg(k_mode)
    penalty   <- match.arg(penalty)
    balance   <- match.arg(balance)

    R <- as.matrix(correlation_matrix)
    if (nrow(R) != ncol(R))
        stop("`correlation_matrix` must be square.")

    if (is.vector(U) || is.factor(U)) {
        if (length(U) != ncol(R))
            stop("Length of `U` must match nrow(correlation_matrix).")
        if (anyNA(U)) {
            keep <- !is.na(U)
            R <- R[keep, keep, drop = FALSE]
            U <- U[keep]
        }
        if (ncol(R) == 0L)
            return(list(Fit = NA_real_))
        U <- hard_to_membership(U)
    } else {
        U <- validate_membership_matrix(U, normalize = TRUE)
        if (nrow(U) != ncol(R))
            stop("`nrow(U)` must equal `ncol(correlation_matrix)`.")
    }

    p <- ncol(R)
    K_nom <- ncol(U)
    n_eff <- colSums(U)
    active_cols <- which(n_eff > min_eff_size)
    if (length(active_cols) == 0L)
        return(list(Fit = NA_real_))

    U_act <- U[, active_cols, drop = FALSE]
    U_act <- U_act / rowSums(U_act)
    n_eff_act <- colSums(U_act)
    P_c <- n_eff_act / sum(n_eff_act)
    K_act <- length(active_cols)

    P_pos <- P_c[P_c > 1e-15]
    H_size <- -sum(P_pos * log(P_pos))
    U_pos <- U_act[U_act > 1e-15]
    H_cond <- -sum(U_pos * log(U_pos)) / p
    I_XT <- max(0.0, H_size - H_cond)
    K_eff <- if (k_mode == "active") as.numeric(K_act) else exp(H_size)

    ones_p <- rep(1.0, p)
    H_global <- switch(
        method,
        spectral  = calc_soft_spectral_renyi(R, ones_p, alpha = alpha, q = 1.0)$H,
        laplacian = calc_soft_laplacian_renyi(R, ones_p, alpha = alpha, q = 1.0),
        gaussian  = calc_soft_gaussian_entropy(R, ones_p, alpha = alpha, q = 1.0)
    )
    H_wc <- vapply(seq_len(K_act), FUN.VALUE = numeric(1), FUN = function(c_idx) {
        u_c <- U_act[, c_idx]
        switch(
            method,
            spectral  = calc_soft_spectral_renyi(R, u_c, alpha = alpha, q = q)$H,
            laplacian = calc_soft_laplacian_renyi(R, u_c, alpha = alpha, q = q),
            gaussian  = calc_soft_gaussian_entropy(R, u_c, alpha = alpha, q = q)
        )
    })

    mean_H_wc <- if (weighting == "mass") sum(P_c * H_wc) else mean(H_wc)
    total_correlation <- mean_H_wc * K_eff - H_global
    system_entropy <- mean_H_wc * p

    kl_uniform <- max(0.0, log(K_act) - H_size)
    balance_kl <- if (balance == "none") {
        0.0
    } else if (balance == "uniform") {
        kl_uniform
    } else {
        norm_ent <- if (K_act > 1L) H_size / log(K_act) else 1.0
        max(0.0, min_balance_entropy - norm_ent)^2
    }
    balance_penalty <- gamma_bal * balance_kl
    dimensional_penalty <- gamma2 * K_eff * log(p)
    extra_penalty <- dimensional_penalty + balance_penalty

    if (is.null(n_sample))
        n_sample <- p
    fit_base <- switch(
        penalty,
        tefi             = (mean_H_wc - H_global) + (total_correlation * sqrt(K_eff)),
        `bic-structural` = system_entropy + (K_eff * log(p)),
        bic              = system_entropy + (K_eff * log(n_sample)),
        aic              = system_entropy + (2.0 * K_eff),
        hybrid           = {
            w <- max(0.0, min(1.0, gamma1))
            w * (system_entropy + K_eff * log(n_sample)) +
                (1.0 - w) * ((mean_H_wc - H_global) + total_correlation * sqrt(K_eff))
        }
    )

    fit_defi0 <- if (structural_penalty_all || penalty == "hybrid") {
        fit_base + extra_penalty
    } else {
        fit_base
    }
    ib_entropy_term <- -tau * p * H_cond
    fit_val <- fit_defi0 + ib_entropy_term

    res <- data.frame(
        Fit = fit_val, Total.Correlation = total_correlation,
        Average.Entropy = mean_H_wc, H_Cond = H_cond, I_XT = I_XT,
        check.names = FALSE
    )
    names(res)[1L] <- paste0("soft.", method, ".Ren", alpha, ".q", q, ".", penalty)

    ib_diag <- if (compute_ib) compute_soft_ib_diagnostics(R, U_act, alpha = alpha) else NULL
    components <- list(
        fit_total = fit_val, fit_defi0 = fit_defi0, fit_base = fit_base,
        ib_entropy_term = ib_entropy_term, dimensional_penalty = dimensional_penalty,
        balance_penalty = balance_penalty, balance_kl = balance_kl,
        cluster_size_entropy = H_size, conditional_membership_entropy = H_cond,
        mutual_information_XT = I_XT, fpc = mean(rowSums(U_act^2)),
        crispness = if (K_act > 1L) 1.0 - (H_cond / log(K_act)) else 1.0,
        effective_sizes = n_eff_act, community_proportions = P_c,
        K_nominal = K_nom, K_active = K_act, K_effective = K_eff,
        number_variables = p, global_entropy = H_global,
        within_community_entropies = H_wc, system_entropy = system_entropy,
        total_correlation = total_correlation, ib_diagnostics = ib_diag
    )
    attr(res, "SoftDEFI.components") <- components

    if (verbose) {
        cat(sprintf(
            "Soft-DEFI = %.4f (DEFI_0 = %.4f) | K_act = %d (K_eff = %.2f) | H(T|X) = %.3f | I(X;T) = %.3f\n",
            fit_val, fit_defi0, K_act, K_eff, H_cond, I_XT
        ))
    }
    if (return_components) list(Fit = res, Components = components) else res
}

# §4. Direct Analytic-Gradient Soft-DEFI-IB Optimizer --------------------------

#' Soft-DEFI-IB Objective and Exact Analytic Logit Gradient
#'
#' @param Z Logit matrix (\eqn{p \times K}).
#' @param R Symmetric affinity or correlation matrix (\eqn{p \times p}).
#' @param H_global Precomputed global spectral entropy.
#' @param alpha Renyi order (default \code{1.0}).
#' @param q Operator exponent (default \code{2.0} for smooth interior optima).
#' @param weighting \code{"mass"} or \code{"uniform"}.
#' @param tau Information Bottleneck temperature (\eqn{\tau \ge 0}).
#' @param gamma1 Hybrid weight.
#' @param gamma2 Structural penalty weight.
#' @param gamma_bal Balance penalty weight.
#' @param n_sample Sample size for BIC term (defaults to \eqn{p}).
#' @return List with \code{value}, \code{grad}, \code{U}, \code{H_wc}, \code{mean_H}, \code{H_cond}.
#' @export
soft_defi_ib_obj_and_grad <- function(
    Z, R, H_global, alpha = 1.0, q = 2.0,
    weighting = c("mass", "uniform"), tau = 0.3,
    gamma1 = 0.5, gamma2 = 0.0, gamma_bal = 0.5, n_sample = NULL
) {
    weighting <- match.arg(weighting)
    p <- nrow(R)
    K <- ncol(Z)
    if (is.null(n_sample))
        n_sample <- p

    U <- softmax_rows(Z)
    U_safe <- pmax(U, 1e-15)
    P_c <- colSums(U) / p
    P_safe <- pmax(P_c, 1e-15)

    H_wc <- numeric(K)
    dH_dlnu <- matrix(0.0, p, K)
    for (c_idx in seq_len(K)) {
        res_c <- calc_soft_spectral_renyi(R, U[, c_idx], alpha = alpha, q = q,
                                          compute_grad = TRUE)
        H_wc[c_idx] <- res_c$H
        dH_dlnu[, c_idx] <- res_c$dH_dlnu
    }
    mean_H <- if (weighting == "mass") sum(P_c * H_wc) else mean(H_wc)

    w <- max(0.0, min(1.0, gamma1))
    c_meanH <- w * p + (1.0 - w) * (1.0 + K * sqrt(K))
    base_val <- w * (p * mean_H + K * log(n_sample)) +
        (1.0 - w) * ((mean_H - H_global) + (K * mean_H - H_global) * sqrt(K)) +
        gamma2 * K * log(p)
    bal_kl <- max(0.0, log(K) + sum(P_c * log(P_safe)))
    H_cond <- -sum(U * log(U_safe)) / p
    val <- base_val + gamma_bal * p * bal_kl - tau * p * H_cond

    M_meanH <- if (weighting == "mass") {
        sweep(U, 2L, H_wc / p, "*") + sweep(dH_dlnu, 2L, P_c, "*")
    } else {
        dH_dlnu / K
    }
    M_tot <- c_meanH * M_meanH +
             gamma_bal * sweep(U, 2L, log(P_safe) + 1.0, "*") +
             tau * U * (log(U_safe) + 1.0)
    grad_Z <- M_tot - U * rowSums(M_tot)

    list(value = val, grad = as.vector(grad_Z), U = U, H_wc = H_wc,
         mean_H = mean_H, H_cond = H_cond, bal_kl = bal_kl)
}

init_soft_defi_logits <- function(R, K, scale = 0.8, seed = NULL) {
    if (!is.null(seed))
        set.seed(seed)
    p <- nrow(R)
    if (K == 1L)
        return(matrix(0.0, p, 1L))
    W <- pmax(R, 0.0)
    d <- rowSums(W)
    d_isq <- ifelse(d > 1e-10, 1.0 / sqrt(d), 0.0)
    S_norm <- (d_isq %o% d_isq) * W
    S_norm <- 0.5 * (S_norm + t(S_norm))
    V <- eigen(S_norm, symmetric = TRUE)$vectors[, seq_len(min(K, p)), drop = FALSE]
    V_norm <- V / pmax(sqrt(rowSums(V^2)), 1e-12)
    km <- tryCatch(
        kmeans(V_norm, centers = K, nstart = 20L, iter.max = 50L),
        error = function(e) list(cluster = sample(seq_len(K), p, replace = TRUE),
                                 centers = V_norm[seq_len(K), , drop = FALSE])
    )
    Z <- matrix(0.0, p, K)
    for (c_idx in seq_len(K)) {
        diff_c <- sweep(V_norm, 2L, km$centers[c_idx, ], "-")
        Z[, c_idx] <- -rowSums(diff_c^2)
    }
    z_sd <- sd(as.vector(Z))
    if (is.finite(z_sd) && z_sd > 1e-8)
        Z <- (Z / z_sd) * scale
    Z
}

#' Optimize Soft-DEFI-IB Soft Partition via Analytic-Gradient BFGS / Annealing
#'
#' Directly learns a calibrated soft membership matrix \eqn{U \in [0, 1]^{p \times K}}
#' minimizing the Soft-DEFI Information Bottleneck free energy.
#'
#' @param R Symmetric similarity/correlation matrix (\eqn{p \times p}).
#' @param K Number of communities.
#' @param tau Target IB temperature (default \code{0.25}).
#' @param alpha Renyi order (default \code{1.0}; use \code{2.0} with \code{q = 1}).
#' @param q Operator exponent (default \code{2.0}).
#' @param weighting \code{"mass"} or \code{"uniform"}.
#' @param gamma1,gamma2,gamma_bal Objective penalty weights.
#' @param anneal Logical; run deterministic annealing schedule down to \code{tau}.
#' @param anneal_steps Number of annealing stages.
#' @param n_starts Number of restarts.
#' @param maxit Maximum BFGS iterations per stage.
#' @param Z_init Optional initial logit matrix (\eqn{p \times K}).
#' @param seed RNG seed.
#' @return List containing \code{U}, \code{Z}, \code{hard_clusters}, \code{free_energy},
#'   \code{soft_defi0}, \code{ib_diagnostics}, \code{trajectory}, and \code{convergence}.
#' @export
optimize_soft_defi_ib <- function(
    R, K, tau = 0.25, alpha = 1.0, q = 2.0,
    weighting = c("mass", "uniform"), gamma1 = 0.5, gamma2 = 0.0,
    gamma_bal = 0.25, anneal = FALSE, anneal_steps = 5L,
    n_starts = 3L, maxit = 200L, Z_init = NULL, seed = 42L
) {
    weighting <- match.arg(weighting)
    R <- as.matrix(R)
    p <- nrow(R)

    if (K == 1L) {
        U1 <- matrix(1.0, p, 1L)
        sd_res <- SoftDefi.index(
            R, U1, method = "spectral", alpha = alpha, q = q,
            weighting = weighting, tau = tau, gamma1 = gamma1,
            gamma2 = gamma2, gamma_bal = gamma_bal,
            balance = if (gamma_bal > 0) "uniform" else "none",
            compute_ib = TRUE, return_components = TRUE
        )
        return(list(
            U = U1, hard_clusters = rep(1L, p),
            free_energy = sd_res$Components$fit_total,
            soft_defi0 = sd_res$Components$fit_defi0,
            ib_diagnostics = sd_res$Components$ib_diagnostics,
            convergence = 0L
        ))
    }

    H_global <- calc_soft_spectral_renyi(R, rep(1.0, p), alpha = alpha, q = 1.0)$H

    run_stage <- function(Z0, tau_cur, stage_maxit) {
        cache <- new.env(parent = emptyenv())
        cache$z <- NULL
        cache$res <- NULL
        eval_c <- function(zv) {
            if (is.null(cache$z) || !identical(zv, cache$z)) {
                cache$z <- zv
                cache$res <- soft_defi_ib_obj_and_grad(
                    matrix(zv, p, K), R, H_global, alpha = alpha, q = q,
                    weighting = weighting, tau = tau_cur,
                    gamma1 = gamma1, gamma2 = gamma2, gamma_bal = gamma_bal
                )
            }
            cache$res
        }
        opt <- optim(
            par = as.vector(Z0),
            fn = function(z) eval_c(z)$value,
            gr = function(z) eval_c(z)$grad,
            method = "BFGS",
            control = list(maxit = stage_maxit, reltol = 1e-9)
        )
        list(Z = matrix(opt$par, p, K), value = opt$value, convergence = opt$convergence)
    }

    set.seed(seed)
    best_val <- Inf
    best_Z <- NULL
    best_conv <- 1L
    best_traj <- NULL
    n_runs <- if (!is.null(Z_init)) 1L else max(1L, as.integer(n_starts))

    for (r_idx in seq_len(n_runs)) {
        Z_cur <- if (!is.null(Z_init)) {
            Z_init
        } else if (r_idx == 1L) {
            init_soft_defi_logits(R, K, scale = 0.8, seed = seed + r_idx)
        } else {
            init_soft_defi_logits(R, K, scale = 0.5, seed = seed + 100L * r_idx) +
                matrix(rnorm(p * K, 0.0, 0.35), p, K)
        }

        traj <- NULL
        if (anneal && anneal_steps > 1L) {
            tau_high <- max(tau * 4.0, 1.0)
            t_sched <- exp(seq(log(tau_high), log(max(tau, 1e-3)), length.out = anneal_steps))
            if (tau == 0.0)
                t_sched[length(t_sched)] <- 0.0
            rows <- vector("list", length(t_sched))
            for (st in seq_along(t_sched)) {
                rs <- run_stage(Z_cur, t_sched[st], max(60L, as.integer(maxit / 2L)))
                Z_cur <- rs$Z
                ib_st <- compute_soft_ib_diagnostics(R, softmax_rows(Z_cur), alpha = alpha)
                rows[[st]] <- data.frame(
                    step = st, tau = t_sched[st], free_energy = rs$value,
                    H_cond = ib_st$H_T_given_X_nats, I_XT = ib_st$I_XT_nats,
                    holevo_chi = ib_st$holevo_chi
                )
            }
            traj <- do.call(rbind, rows)
        }
        fin <- run_stage(Z_cur, tau, maxit)
        if (fin$value < best_val) {
            best_val <- fin$value
            best_Z <- fin$Z
            best_conv <- fin$convergence
            best_traj <- traj
        }
    }

    U_opt <- softmax_rows(best_Z)
    colnames(U_opt) <- paste0("C", seq_len(K))
    ib_diag <- compute_soft_ib_diagnostics(R, U_opt, alpha = alpha)
    sd0 <- SoftDefi.index(
        R, U_opt, method = "spectral", alpha = alpha, q = q,
        weighting = weighting, tau = 0.0, gamma1 = gamma1, gamma2 = gamma2,
        gamma_bal = gamma_bal * p,
        balance = if (gamma_bal > 0) "uniform" else "none",
        return_components = TRUE
    )
    list(
        U = U_opt, Z = best_Z,
        hard_clusters = max.col(U_opt, ties.method = "first"),
        free_energy = best_val, soft_defi0 = sd0$Components$fit_defi0,
        ib_diagnostics = ib_diag, trajectory = best_traj,
        convergence = best_conv
    )
}

