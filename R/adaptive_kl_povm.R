# ==============================================================================
# adaptive_kl_povm.R -- SVD-Patched Global Adaptive (PPC-MMD + Graph-Laplacian)
# KL-Anchored POVM Soft-DEFI Simplex Refinement.
#
# Architectural Narrative:
#   Given an initial probabilistic membership matrix U_0 (e.g., from Stage-1
#   Scale-Norm Soft-DEFI-2 or a fitted GMM), optimize_adaptive_kl_povm_defi()
#   refines U on the probability simplex Delta_{K-1}^p while automatically
#   deciding -- without labels -- how strongly to trust U_0 via multiplicative
#   per-node anchor weights:
#       eta_i = eta_max * g_PPC * g_Graph * g_loc_i.
#   1. g_PPC   : Multiscale RBF MMD^2 posterior predictive check comparing X
#                against parametric bootstrap draws from the GMM.
#   2. g_Graph : Positive-degree subgraph thin-SVD rank-r_+ Ky Fan spectral
#                excess with completeness veto I[r_+ == K].
#   3. g_loc_i : Local random-walk Laplacian residual on V_+ (neutral 1 on
#                isolated vertices).
#   4. Conflict uncertainty flag C = |g_PPC - g_Graph| detects blame ambiguity
#      between distributional misspecification and affinity-graph mismatch.
#   5. Inner L-BFGS-B simplex objective & analytic gradient execute in C99
#      via C_adaptive_kl_povm_eg().
# ==============================================================================

# §1. PSD Self-Tuning k-NN Diffusion Affinity Matrix ------------------

#' Build PSD Self-Tuning k-NN Diffusion Affinity Matrix
#'
#' Constructs a local-density-adapted symmetric k-NN affinity \eqn{A}, forms
#' \eqn{P = D_A^{-1/2} A D_A^{-1/2}}, squares it to \eqn{K = P^2 \succeq 0},
#' and normalizes to unit diagonal \eqn{W_{ij} = K_{ij} / \sqrt{K_{ii} K_{jj}}}.
#'
#' @param X Optional data matrix (\eqn{n \times d}); ignored if \code{dist_mat} is provided.
#' @param k_loc Local neighborhood scale index (default \code{10L}).
#' @param dist_mat Optional precomputed \eqn{n \times n} distance matrix.
#' @return Symmetric PSD affinity matrix \eqn{W} with exact unit diagonal.
#' @export
build_self_tuning_diffusion_W <- function(X = NULL, k_loc = 10L, dist_mat = NULL) {
    if (is.null(dist_mat)) {
        if (is.null(X))
            stop("Either `X` or `dist_mat` must be provided.")
        dist_mat <- sqrt(pmax(pairwise_dist_sq(as.matrix(X)), 0.0))
    } else {
        dist_mat <- as.matrix(dist_mat)
    }
    N <- nrow(dist_mat)
    if (N <= 1L)
        return(matrix(1.0, N, N))
    k_use <- max(1L, min(as.integer(k_loc), N - 1L))
    pos_d <- dist_mat[dist_mat > 0.0]
    sig_floor <- if (length(pos_d) > 0L) 1e-6 * median(pos_d) else 1e-6
    sig_i <- pmax(apply(dist_mat, 1L, function(r) sort(r)[min(N, k_use + 1L)]), sig_floor)

    A <- exp(-(dist_mat^2) / (2.0 * outer(sig_i, sig_i)))
    mask <- matrix(0.0, N, N)
    k_nb <- min(N - 1L, 2L * k_use)
    for (i in seq_len(N))
        mask[i, order(dist_mat[i, ])[seq_len(k_nb + 1L)]] <- 1.0
    A <- A * ((mask + t(mask)) > 0.0)
    d <- sqrt(pmax(rowSums(A), 1e-12))
    P <- A / outer(d, d)
    Kmat <- P %*% P
    dg <- sqrt(pmax(diag(Kmat), 1e-12))
    W <- Kmat / outer(dg, dg)
    W <- 0.5 * (W + t(W))
    diag(W) <- 1.0
    W
}

#' Build Positive-Semidefinite Multi-Step Self-Tuning Diffusion Gram Kernel
#'
#' Constructs a symmetric self-tuning \eqn{k}-nearest-neighbor local affinity
#' graph \eqn{W_{\mathrm{loc}}} with positive self-loops (\eqn{W_{ii} = 1}) and
#' local scales \eqn{\sigma_i = d_{(k)}(x_i)} (Zelnik-Manor & Perona, 2004),
#' forms the lazy row-stochastic Markov transition matrix
#' \eqn{P = D_{\mathrm{loc}}^{-1} W_{\mathrm{loc}}}, propagates \eqn{t}
#' diffusion steps to obtain \eqn{P^t}, and computes the cosine-normalized
#' diffusion Gram kernel
#' \deqn{K^{(t)}_{ij} = \frac{\langle P^t_{i\cdot}, P^t_{j\cdot}\rangle}{\|P^t_{i\cdot}\|_2 \|P^t_{j\cdot}\|_2} \in [0, 1].}
#' Because \eqn{K^{(t)} = \Phi_t \Phi_t^\top} is an exact Gram matrix with unit
#' diagonal, every cluster block state \eqn{\rho_c^{(t)} = K^{(t)}_{cc} / n_c}
#' is positive semidefinite with exact unit diagonal without eigenvalue clipping, has exact zero
#' cross-component leakage across disconnected manifolds for every \eqn{t \ge 1},
#' and converges to conditional Renyi-2 entropy \eqn{H_2(T^\star \mid T)} in the
#' metastable component limit.
#'
#' @param X Optional numeric data matrix (\eqn{n \times d}); ignored if
#'   \code{dist_mat} is provided.
#' @param k_loc Number of local nearest neighbors (default \code{10L}).
#' @param t_steps Positive integer diffusion horizon \eqn{t} (default \code{16L}).
#' @param alpha_loc Positive local bandwidth multiplier scaling
#'   \eqn{\sigma_i \sigma_j} by \eqn{\alpha_{\mathrm{loc}}^2} (default \code{1.0}).
#' @param dist_mat Optional precomputed symmetric \eqn{n \times n} Euclidean
#'   distance matrix.
#' @return A list containing:
#' \describe{
#'   \item{K}{Positive-semidefinite unit-diagonal diffusion Gram matrix \eqn{K^{(t)}}.}
#'   \item{W2}{Elementwise squared matrix \eqn{(K^{(t)})^{\circ 2}}.}
#'   \item{W_loc}{Zero-diagonal 1-step symmetric self-tuning \eqn{k}-NN affinity
#'     graph for normalized-cut evaluation \eqn{\Omega_{\mathrm{graph}}}.}
#'   \item{deg}{Degree vector (row sums of \code{W_loc}).}
#'   \item{H_global}{Global Renyi-2 kernel entropy \eqn{\log_2(N^2 / \sum_{i,j} (K^{(t)}_{ij})^2)}.}
#'   \item{k_loc, t_steps, alpha_loc}{Parameter metadata.}
#' }
#' @export
build_diffusion_gram <- function(X = NULL, k_loc = 10L, t_steps = 16L,
                                 alpha_loc = 1.0, dist_mat = NULL) {
    if (is.null(dist_mat)) {
        if (is.null(X))
            stop("Either `X` or `dist_mat` must be provided.")
        dist_mat <- sqrt(pmax(pairwise_dist_sq(as.matrix(X)), 0.0))
    } else {
        dist_mat <- as.matrix(dist_mat)
    }
    N <- nrow(dist_mat)
    if (N <= 1L) {
        return(list(
            K = matrix(1.0, N, N), W2 = matrix(1.0, N, N),
            W_loc = matrix(0.0, N, N), deg = rep(0.0, N),
            H_global = 0.0, k_loc = as.integer(k_loc),
            t_steps = as.integer(t_steps), alpha_loc = as.numeric(alpha_loc)
        ))
    }
    k_use <- max(1L, min(as.integer(k_loc), N - 1L))
    t_use <- max(1L, as.integer(t_steps))
    a_sq <- max(as.numeric(alpha_loc), 1e-6)^2

    # Local k-th nearest-neighbor scale with duplicate-point fallback
    sig_i <- apply(dist_mat, 1L, function(r) {
        sr <- sort(r)
        v <- sr[min(k_use + 1L, N)]
        if (!is.finite(v) || v <= 1e-8) {
            pos <- sr[sr > 1e-8]
            v <- if (length(pos) > 0L) pos[min(k_use, length(pos))] else 1.0
        }
        v
    })

    W_st <- exp(-(dist_mat^2) / (a_sq * outer(sig_i, sig_i)))
    mask <- matrix(FALSE, N, N)
    for (i in seq_len(N)) {
        nn <- order(dist_mat[i, ])[seq_len(min(k_use + 1L, N))]
        mask[i, nn] <- TRUE
        mask[nn, i] <- TRUE
    }
    W_knn <- W_st * mask
    diag(W_knn) <- 1.0
    P_rw <- W_knn / pmax(rowSums(W_knn), 1e-12)

    # Exact binary exponentiation P^t
    Pt <- diag(N)
    base <- P_rw
    e <- t_use
    while (e > 0L) {
        if (bitwAnd(e, 1L) == 1L)
            Pt <- Pt %*% base
        e <- bitwShiftR(e, 1L)
        if (e > 0L)
            base <- base %*% base
    }

    G <- tcrossprod(Pt)
    rn <- sqrt(pmax(diag(G), 1e-15))
    K_psd <- pmin(pmax(G / outer(rn, rn), 0.0), 1.0)
    K_psd <- 0.5 * (K_psd + t(K_psd))
    diag(K_psd) <- 1.0

    W2 <- K_psd * K_psd
    Hg <- log2((as.numeric(N) * as.numeric(N)) / max(sum(W2), 1e-15))
    W_loc <- W_knn
    diag(W_loc) <- 0.0
    deg <- rowSums(W_loc)

    list(
        K = K_psd,
        W2 = W2,
        W_loc = W_loc,
        deg = deg,
        H_global = Hg,
        k_loc = k_use,
        t_steps = t_use,
        alpha_loc = as.numeric(alpha_loc)
    )
}

# §2. Multiscale Characteristic RBF MMD^2 & Posterior Predictive Gate (g_PPC) --

#' Unbiased Multiscale RBF MMD^2 Between Two Sample Matrices
#'
#' @param A Numeric matrix (\eqn{n \times d}).
#' @param B Numeric matrix (\eqn{m \times d}).
#' @param sigmas Positive numeric vector of RBF bandwidths.
#' @param precomp_yy Optional precomputed \eqn{\mathbb{E}[k(B, B')]} term.
#' @return Scalar unbiased multiscale \eqn{\widehat{\mathrm{MMD}}^2}.
#' @export
calc_multiscale_rbf_mmd2 <- function(A, B, sigmas, precomp_yy = NULL) {
    A <- as.matrix(A)
    B <- as.matrix(B)
    n <- nrow(A)
    m <- nrow(B)
    ns <- length(sigmas)
    aa <- rowSums(A * A)
    bb <- rowSums(B * B)
    Dxx <- matrix(pmax(0.0, outer(aa, aa, "+") - 2.0 * tcrossprod(A)), n, n)
    Dxy <- matrix(pmax(0.0, outer(aa, bb, "+") - 2.0 * tcrossprod(A, B)), n, m)

    Kxx <- matrix(0.0, n, n)
    Kxy <- matrix(0.0, n, m)
    for (s in sigmas) {
        c2 <- 1.0 / (2.0 * s * s)
        Kxx <- Kxx + exp(-Dxx * c2)
        Kxy <- Kxy + exp(-Dxy * c2)
    }
    Kxx <- Kxx / ns
    Kxy <- Kxy / ns
    diag(Kxx) <- 0.0
    term_xx <- sum(Kxx) / (n * (n - 1.0))
    term_xy <- mean(Kxy)

    if (is.null(precomp_yy)) {
        Dyy <- matrix(pmax(0.0, outer(bb, bb, "+") - 2.0 * tcrossprod(B)), m, m)
        Kyy <- matrix(0.0, m, m)
        for (s in sigmas)
            Kyy <- Kyy + exp(-Dyy / (2.0 * s * s))
        Kyy <- Kyy / ns
        diag(Kyy) <- 0.0
        term_yy <- sum(Kyy) / (m * (m - 1.0))
    } else {
        term_yy <- precomp_yy
    }
    term_xx + term_yy - 2.0 * term_xy
}

sample_from_gmm_params <- function(gmm_fit, n_sim) {
    if (!is.null(gmm_fit$parameters)) {
        pro    <- as.numeric(gmm_fit$parameters$pro)
        means  <- as.matrix(gmm_fit$parameters$mean)
        sigmas <- gmm_fit$parameters$variance$sigma
    } else {
        pro    <- as.numeric(gmm_fit$pro)
        means  <- as.matrix(gmm_fit$mean)
        sigmas <- gmm_fit$sigma
    }
    K <- length(pro)
    d <- nrow(means)
    pro <- pmax(pro, 0.0)
    pro <- pro / sum(pro)
    z <- sample.int(K, n_sim, replace = TRUE, prob = pro)
    Y <- matrix(0.0, n_sim, d)

    for (c_idx in seq_len(K)) {
        ix <- which(z == c_idx)
        if (length(ix) == 0L)
            next
        Sig <- if (length(dim(sigmas)) == 3L) sigmas[, , c_idx] else as.matrix(sigmas[[c_idx]])
        Sig <- 0.5 * (Sig + t(Sig))
        ev <- eigen(Sig, symmetric = TRUE)
        vals <- pmax(ev$values, 1e-10)
        L_fac <- ev$vectors %*% diag(sqrt(vals), nrow = d)
        Z_std <- matrix(rnorm(length(ix) * d), length(ix), d)
        Y[ix, ] <- sweep(Z_std %*% t(L_fac), 2L, means[, c_idx], "+")
    }
    Y
}

#' Posterior Predictive Multiscale RBF MMD^2 Distributional Trust Gate
#'
#' Computes \eqn{g_{\mathrm{PPC}} = \exp(-\tfrac{1}{2} \max(0, z_{\mathrm{MMD}})^2)}
#' via parametric bootstrap draws from \code{gmm_fit}.
#'
#' @param X Observed data matrix (\eqn{N \times d}).
#' @param gmm_fit Fitted \code{Mclust} object or list with \code{pro}, \code{mean}, \code{sigma}.
#' @param B_null Number of parametric-bootstrap null replicates (default \code{40L}).
#' @param scales Bandwidth multipliers relative to median distance.
#' @param seed Optional RNG seed.
#' @return List with \code{mmd2}, \code{z_mmd}, \code{p_mmd}, \code{g_ppc}, and \code{sigmas}.
#' @export
compute_ppc_mmd_trust_gate <- function(X, gmm_fit, B_null = 40L,
                                       scales = c(0.15, 0.30, 0.60), seed = 42L) {
    if (!is.null(seed))
        set.seed(seed)
    X <- as.matrix(X)
    N <- nrow(X)
    d_x <- sqrt(pmax(pairwise_dist_sq(X), 0.0))
    pos_d <- d_x[upper.tri(d_x)]
    sig_med <- median(pos_d[pos_d > 0.0])
    if (!is.finite(sig_med) || sig_med <= 1e-12)
        sig_med <- 1.0
    sigs <- scales * sig_med

    Y_obs <- sample_from_gmm_params(gmm_fit, 3L * N)
    m <- nrow(Y_obs)
    bb <- rowSums(Y_obs * Y_obs)
    Dyy <- matrix(pmax(0.0, outer(bb, bb, "+") - 2.0 * tcrossprod(Y_obs)), m, m)
    Kyy <- matrix(0.0, m, m)
    for (s in sigs)
        Kyy <- Kyy + exp(-Dyy / (2.0 * s * s))
    Kyy <- Kyy / length(sigs)
    diag(Kyy) <- 0.0
    term_yy <- sum(Kyy) / (m * (m - 1.0))

    mmd_obs <- calc_multiscale_rbf_mmd2(X, Y_obs, sigs, precomp_yy = term_yy)
    null_v <- numeric(B_null)
    for (b in seq_len(B_null)) {
        Xb <- sample_from_gmm_params(gmm_fit, N)
        null_v[b] <- calc_multiscale_rbf_mmd2(Xb, Y_obs, sigs, precomp_yy = term_yy)
    }
    z_mmd <- (mmd_obs - mean(null_v)) / max(sd(null_v), 1e-12)
    p_mmd <- (1.0 + sum(null_v >= mmd_obs)) / (B_null + 1.0)
    list(mmd2 = mmd_obs, z_mmd = z_mmd, p_mmd = p_mmd,
         g_ppc = exp(-0.5 * max(0.0, z_mmd)^2), sigmas = sigs)
}

# §3. SVD-Patched Positive-Degree Ky Fan Graph-Spectral Gate (g_Graph, g_loc) --

#' SVD-Patched Graph-Spectral and Local Laplacian Consistency Gate
#'
#' Restricts the normalized Laplacian \eqn{L_{\mathrm{sym},+}} to the
#' positive-degree subgraph \eqn{V_+}, extracts the exact thin-SVD rank-\eqn{r_+}
#' basis \eqn{Q_{r_+}} of \eqn{D_+^{1/2} U_{0,+}}, enforces the rank-completeness
#' veto \eqn{\mathbb{I}[r_+ = K]}, and computes local random-walk residuals.
#'
#' @param W Symmetric nonnegative affinity matrix (\eqn{N \times N}).
#' @param U0 Initial row-stochastic membership matrix (\eqn{N \times K}).
#' @param delta0 Spectral excess decay scale (default \code{0.12}).
#' @param rank_tol Relative singular value threshold for numerical rank.
#' @param deg_tol Positive-degree threshold defining \eqn{V_+}.
#' @return List with \code{rank}, \code{n_pos}, \code{n_isolated}, \code{exc_rel},
#'   \code{g_graph}, \code{g_loc}, and \code{r_loc}.
#' @export
compute_svd_graph_consistency_gate <- function(W, U0, delta0 = 0.12,
                                               rank_tol = 1e-8, deg_tol = 1e-12) {
    W <- as.matrix(W)
    U0 <- validate_membership_matrix(U0, normalize = TRUE)
    N <- nrow(W)
    K <- ncol(U0)
    W0 <- W
    diag(W0) <- 0.0
    d_all <- rowSums(W0)
    pos_idx <- which(d_all > deg_tol)
    n_pos <- length(pos_idx)
    n_iso <- N - n_pos

    if (n_pos <= 1L) {
        return(list(rank = NA_integer_, n_pos = n_pos, n_isolated = n_iso,
                    exc_rel = 0.0, g_graph = 1.0, g_loc = rep(1.0, N),
                    r_loc = rep(NA_real_, N)))
    }

    Wp <- W0[pos_idx, pos_idx, drop = FALSE]
    dp <- d_all[pos_idx]
    Up <- U0[pos_idx, , drop = FALSE]
    d_isq <- 1.0 / sqrt(dp)
    L_sym <- diag(n_pos) - (d_isq * Wp) * rep(d_isq, each = n_pos)
    L_sym <- 0.5 * (L_sym + t(L_sym))
    eigs <- sort(eigen(L_sym, symmetric = TRUE, only.values = TRUE)$values)

    sv <- svd(sqrt(dp) * Up)
    r <- sum(sv$d > rank_tol * max(sv$d[1L], 1e-12))
    if (r < 1L) {
        return(list(rank = 0L, n_pos = n_pos, n_isolated = n_iso,
                    exc_rel = Inf, g_graph = 0.0, g_loc = rep(1.0, N),
                    r_loc = rep(NA_real_, N)))
    }
    Qr <- sv$u[, seq_len(r), drop = FALSE]
    E_opt <- sum(eigs[seq_len(r)])
    E_U0 <- sum(Qr * (L_sym %*% Qr))
    m_gap <- min(r, n_pos - r)
    denom <- if (m_gap > 0L) sum(eigs[(r + 1L):(r + m_gap)]) - sum(eigs[seq_len(m_gap)]) else 1.0
    exc_rel <- max(0.0, E_U0 - E_opt) / max(denom, 1e-6)
    g_graph <- if (r < K) 0.0 else exp(-(exc_rel / delta0)^2)

    r_loc <- rep(NA_real_, N)
    g_loc <- rep(1.0, N)
    U_bar_p <- (Wp %*% Up) / dp
    r_pos <- rowSums((Up - U_bar_p)^2)
    r_loc[pos_idx] <- r_pos
    r_med <- median(r_pos)
    r_mad <- max(mad(r_pos, constant = 1.4826), 1e-3)
    g_loc[pos_idx] <- exp(-pmax(0.0, r_pos - (r_med + 2.5 * r_mad)) / 0.10)

    list(rank = r, n_pos = n_pos, n_isolated = n_iso,
         exc_rel = exc_rel, g_graph = g_graph, g_loc = g_loc, r_loc = r_loc)
}

# §4. C99-Accelerated KL-POVM Objective, Gradient & Simplex Optimizer ----------

#' Exact Objective and Analytic Logit Gradient for Adaptive KL-POVM (C99)
#'
#' @param Z Unconstrained logit matrix (\eqn{p \times K}).
#' @param logU0 Matrix of log initial memberships \eqn{\ln U_0}.
#' @param W2 Elementwise-squared affinity matrix \eqn{W^{\circ 2}}.
#' @param Hg Global Renyi-2 collision entropy \eqn{\log_2(p^2 / \sum W^{\circ 2})}.
#' @param eta_eff_vec Per-node effective KL-anchor weights (length \eqn{p}).
#' @param lambda_eff Effective conditional entropy weight.
#' @param H0 Reference scale-normalization constant (default \code{1.65}).
#' @param gamma_bal Cluster-balance KL weight (default \code{0.05}).
#' @return List with \code{value}, \code{defi_val}, \code{kl_u0}, \code{H_cond}, and \code{grad}.
#' @export
adaptive_kl_povm_obj_and_grad <- function(Z, logU0, W2, Hg, eta_eff_vec,
                                          lambda_eff = 0.0, H0 = 1.65,
                                          gamma_bal = 0.05) {
    Z <- as.matrix(Z)
    storage.mode(Z) <- "double"
    storage.mode(logU0) <- "double"
    storage.mode(W2) <- "double"
    .Call(C_adaptive_kl_povm_eg, Z, logU0, W2, as.double(Hg),
          as.double(eta_eff_vec), as.double(lambda_eff),
          as.double(H0), as.double(gamma_bal))
}

#' SVD-Patched Global Adaptive (PPC + Graph-Laplacian) KL-Anchored POVM DEFI
#'
#' Refines an initial probabilistic membership matrix \eqn{U_0} directly on the
#' probability simplex \eqn{\Delta_{K-1}^p} with automatic label-free trust
#' weights \eqn{\eta_i = \eta_{\max} g_{\mathrm{PPC}} g_{\mathrm{Graph}} g_{\mathrm{loc},i}}.
#' Preserves near-Bayes calibration on well-specified mixtures while releasing
#' the anchor automatically on non-Gaussian manifolds, and reports an explicit
#' disagreement uncertainty flag \eqn{C = |g_{\mathrm{PPC}} - g_{\mathrm{Graph}}|}.
#'
#' @param X Optional observed data matrix (\eqn{N \times d}).
#' @param U0 Initial soft membership matrix (\eqn{N \times K}); defaults to \code{gmm_fit$z}.
#' @param W Optional symmetric affinity matrix (\eqn{N \times N}) with unit diagonal.
#' @param gmm_fit Optional fitted \code{Mclust} object or GMM parameter list.
#' @param k_loc Local neighborhood scale if building \code{W} automatically.
#' @param lambda_rel Relative conditional entropy weight (default \code{-0.15}).
#' @param gamma_bal Cluster-balance KL weight (default \code{0.05}).
#' @param eta_max Maximum relative KL-anchor strength (default \code{1.0}).
#' @param delta0 Spectral excess decay scale (default \code{0.12}).
#' @param B_null Parametric bootstrap replicates for \code{g_PPC} (default \code{40L}).
#' @param H0 Reference scale-normalization constant (default \code{1.65}).
#' @param conflict_tol Threshold on \eqn{C = |g_{\mathrm{PPC}} - g_{\mathrm{Graph}}|}
#'   triggering \code{"inconclusive_high_conflict"} (default \code{0.50}).
#' @param maxit Maximum L-BFGS-B iterations (default \code{250L}).
#' @param seed RNG seed for posterior predictive bootstrap.
#' @return An object of class \code{"defi_adaptive_kl"} containing refined \code{U},
#'   \code{hard_clusters}, \code{eta_vec}, \code{mean_eta}, \code{objective},
#'   \code{diagnostics}, \code{convergence}, and \code{params}.
#' @export
#' @examples
#' set.seed(7)
#' th <- seq(0, 2 * pi, length.out = 60)
#' X <- rbind(cbind(cos(th), sin(th)) + rnorm(120, 0, 0.08),
#'            matrix(rnorm(80, 0, 0.2), 40, 2))
#' km <- kmeans(X, 2, nstart = 10)
#' U0 <- 0.85 * hard_to_membership(km$cluster) + 0.075
#' fit <- optimize_adaptive_kl_povm_defi(X = X, U0 = U0, B_null = 15L, maxit = 80L)
#' fit$diagnostics$conflict_flag
optimize_adaptive_kl_povm_defi <- function(
    X = NULL, U0 = NULL, W = NULL, gmm_fit = NULL,
    k_loc = 10L, lambda_rel = -0.15, gamma_bal = 0.05,
    eta_max = 1.0, delta0 = 0.12, B_null = 40L, H0 = 1.65,
    conflict_tol = 0.50, maxit = 250L, seed = 42L
) {
    if (is.null(U0)) {
        if (!is.null(gmm_fit) && !is.null(gmm_fit$z)) {
            U0 <- gmm_fit$z
        } else {
            stop("Provide either `U0` or a `gmm_fit` containing `$z`.")
        }
    }
    U0 <- validate_membership_matrix(U0, normalize = TRUE)
    p <- nrow(U0)
    K <- ncol(U0)

    if (K == 1L) {
        return(structure(list(
            U = matrix(1.0, p, 1L),
            hard_clusters = rep(1L, p),
            eta_vec = rep(NA_real_, p),
            mean_eta = NA_real_,
            objective = NA_real_,
            diagnostics = list(
                mmd2 = NA_real_, z_mmd = NA_real_, p_mmd = NA_real_, g_ppc = 1.0,
                rank = 1L, n_pos = p, n_isolated = 0L, exc_rel = 0.0,
                g_graph = 1.0, g_loc = rep(1.0, p),
                conflict_score = 0.0, conflict_signed = 0.0,
                evidence_status = "conclusive", conflict_flag = "trivial_k1",
                kl_to_u0 = 0.0, H_cond = 0.0, s_defi = NA_real_
            ),
            convergence = 0L,
            params = list(K = 1L, lambda_rel = lambda_rel, gamma_bal = gamma_bal,
                          eta_max = eta_max, delta0 = delta0, B_null = B_null,
                          H0 = H0, conflict_tol = conflict_tol)
        ), class = "defi_adaptive_kl"))
    }

    if (is.null(W)) {
        if (is.null(X))
            stop("Provide either affinity matrix `W` or data matrix `X`.")
        W <- build_self_tuning_diffusion_W(X, k_loc = k_loc)
    } else {
        W <- as.matrix(W)
    }
    W2 <- W * W
    storage.mode(W2) <- "double"
    Hg <- log2((as.numeric(p)^2) / max(sum(W2), 1e-15))

    # 1. Distributional Adequacy Gate (g_PPC)
    if (!is.null(X)) {
        X <- as.matrix(X)
        gmm_use <- gmm_fit
        if (is.null(gmm_use)) {
            d <- ncol(X)
            pro_e <- pmax(colMeans(U0), 1e-8)
            pro_e <- pro_e / sum(pro_e)
            mu_e <- matrix(0.0, d, K)
            sig_e <- array(0.0, dim = c(d, d, K))
            for (c_idx in seq_len(K)) {
                wc <- U0[, c_idx]
                sw <- sum(wc)
                if (sw <= 1e-8) {
                    mu_e[, c_idx] <- colMeans(X)
                    sig_e[, , c_idx] <- diag(d) * 1e-2
                } else {
                    wc <- wc / sw
                    mc <- as.numeric(crossprod(wc, X))
                    mu_e[, c_idx] <- mc
                    Xc <- sweep(X, 2L, mc, "-")
                    Sc <- crossprod(Xc * sqrt(wc))
                    sig_e[, , c_idx] <- 0.5 * (Sc + t(Sc)) + diag(1e-6, d)
                }
            }
            gmm_use <- list(pro = pro_e, mean = mu_e, sigma = sig_e)
        }
        d_ppc <- compute_ppc_mmd_trust_gate(X, gmm_use, B_null = B_null, seed = seed)
    } else {
        d_ppc <- list(mmd2 = NA_real_, z_mmd = NA_real_, p_mmd = NA_real_,
                      g_ppc = 1.0, sigmas = NULL)
    }

    # 2. SVD-Patched Graph-Spectral & Local Residual Gate (g_Graph, g_loc)
    d_gr <- compute_svd_graph_consistency_gate(W, U0, delta0 = delta0)

    # 3. Multiplicative Per-Node Adaptive Trust Weights & Conflict Flag
    eta_vec <- eta_max * d_ppc$g_ppc * d_gr$g_graph * d_gr$g_loc
    ppc_pass <- (d_ppc$g_ppc >= 0.5)
    gr_pass <- (d_gr$g_graph >= 0.5)
    conflict_flag <- if (ppc_pass && gr_pass) {
        "agreement_trust"
    } else if (!ppc_pass && !gr_pass) {
        "agreement_release"
    } else if (!ppc_pass && gr_pass) {
        "conflict_ppc_fail_graph_pass"
    } else {
        "conflict_ppc_pass_graph_fail_kernel_check"
    }
    if (is.null(X)) {
        conflict_score <- NA_real_
        conflict_signed <- NA_real_
        evidence_status <- "affinity_only_no_ppc"
    } else {
        conflict_score <- abs(d_ppc$g_ppc - d_gr$g_graph)
        conflict_signed <- d_ppc$g_ppc - d_gr$g_graph
        evidence_status <- if (conflict_score >= conflict_tol) {
            "inconclusive_high_conflict"
        } else {
            "conclusive"
        }
    }

    # 4. Optimize Per-Node KL-Anchored POVM Soft-DEFI-2 on Simplex via L-BFGS-B
    U0_s <- matrix(pmax(U0, 1e-6), p, K)
    U0_s <- U0_s / rowSums(U0_s)
    logU0 <- log(U0_s)
    Z0 <- logU0 - rowMeans(logU0)

    base_eg <- adaptive_kl_povm_obj_and_grad(Z0, logU0, W2, Hg, rep(0.0, p),
                                             0.0, H0, gamma_bal)
    s_defi <- max(abs(base_eg$defi_val) / p, 0.5)
    lam_eff <- lambda_rel * s_defi
    eta_eff_vec <- eta_vec * s_defi

    cache <- new.env(parent = emptyenv())
    cache$z <- NULL
    cache$res <- NULL
    eval_c <- function(par) {
        if (is.null(cache$z) || !identical(par, cache$z)) {
            cache$z <- par
            cache$res <- adaptive_kl_povm_obj_and_grad(
                matrix(par, p, K), logU0, W2, Hg, eta_eff_vec,
                lam_eff, H0, gamma_bal
            )
        }
        cache$res
    }

    opt <- optim(
        par = as.vector(Z0),
        fn = function(par) eval_c(par)$value,
        gr = function(par) as.vector(eval_c(par)$grad),
        method = "L-BFGS-B", lower = -12.0, upper = 12.0,
        control = list(maxit = maxit, factr = 1e4, lmm = 10L)
    )

    Z_opt <- matrix(opt$par, p, K)
    U_opt <- softmax_rows(Z_opt)
    colnames(U_opt) <- paste0("C", seq_len(K))
    fin_eg <- adaptive_kl_povm_obj_and_grad(Z_opt, logU0, W2, Hg, eta_eff_vec,
                                            lam_eff, H0, gamma_bal)

    structure(list(
        U = U_opt,
        Z = Z_opt,
        hard_clusters = max.col(U_opt, ties.method = "first"),
        eta_vec = eta_vec,
        mean_eta = mean(eta_vec),
        objective = fin_eg$value,
        diagnostics = list(
            mmd2 = d_ppc$mmd2, z_mmd = d_ppc$z_mmd, p_mmd = d_ppc$p_mmd,
            g_ppc = d_ppc$g_ppc, rank = d_gr$rank, n_pos = d_gr$n_pos,
            n_isolated = d_gr$n_isolated, exc_rel = d_gr$exc_rel,
            g_graph = d_gr$g_graph, g_loc = d_gr$g_loc,
            conflict_score = conflict_score, conflict_signed = conflict_signed,
            evidence_status = evidence_status, conflict_flag = conflict_flag,
            kl_to_u0 = fin_eg$kl_u0, H_cond = fin_eg$H_cond, s_defi = s_defi
        ),
        convergence = opt$convergence,
        params = list(K = K, k_loc = k_loc, lambda_rel = lambda_rel,
                      gamma_bal = gamma_bal, eta_max = eta_max, delta0 = delta0,
                      B_null = B_null, H0 = H0, conflict_tol = conflict_tol)
    ), class = "defi_adaptive_kl")
}

#' @export
print.defi_adaptive_kl <- function(x, ...) {
    d <- x$diagnostics
    cat(sprintf(
        "Adaptive KL-POVM Soft-DEFI (N = %d, K = %d)\n",
        nrow(x$U), ncol(x$U)
    ))
    cat(sprintf(
        "  Trust gates : g_PPC = %.3f | g_Graph = %.3f | mean(eta) = %.3f\n",
        d$g_ppc, d$g_graph, if (is.na(x$mean_eta)) 0.0 else x$mean_eta
    ))
    cat(sprintf(
        "  Evidence    : %s (%s, C = %s) | KL(U || U0) = %.4f\n",
        d$evidence_status, d$conflict_flag,
        if (is.na(d$conflict_score)) "NA" else sprintf("%.3f", d$conflict_score),
        d$kl_to_u0
    ))
    invisible(x)
}
