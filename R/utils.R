# ==============================================================================
# utils.R -- Foundational numerical, membership, and evaluation utilities.
#
# Every function operates on plain numeric matrices and vectors using base R.
# ==============================================================================

# §1. Simplex & Membership Matrix Primitives -----------------------------------

#' Row-Wise Numerically Stable Softmax
#'
#' Maps an unconstrained logit matrix \eqn{Z \in \mathbb{R}^{n \times K}} onto
#' the row-stochastic probability simplex \eqn{\Delta_{K-1}^n}.
#'
#' @param Z Numeric matrix (\eqn{n \times K}) of unconstrained logits.
#' @return Numeric row-stochastic matrix \eqn{U} with rows summing to 1.
#' @export
#' @examples
#' Z <- matrix(c(2, 0, -1, 1), nrow = 2)
#' softmax_rows(Z)
softmax_rows <- function(Z) {
    Z <- as.matrix(Z)
    rmax <- apply(Z, 1L, max)
    E <- exp(sweep(Z, 1L, rmax, "-"))
    E / rowSums(E)
}

#' Convert a Hard Partition Vector to a Binary Membership Matrix
#'
#' @param structure Integer, character, or factor cluster-label vector of length \eqn{n}.
#' @param K Optional fixed number of columns (useful when integer labels lie in \code{1:K}).
#' @return Binary membership matrix \eqn{U \in \{0, 1\}^{n \times K}}.
#' @export
#' @examples
#' hard_to_membership(c(1, 1, 2, 3, 2))
hard_to_membership <- function(structure, K = NULL) {
    n <- length(structure)
    if (!is.null(K) && is.numeric(structure)) {
        K <- as.integer(K)
        U <- matrix(0.0, nrow = n, ncol = K)
        ok <- !is.na(structure) & structure >= 1L & structure <= K
        U[cbind(which(ok), as.integer(structure[ok]))] <- 1.0
        colnames(U) <- paste0("C", seq_len(K))
        return(U)
    }
    labels <- unique(structure)
    idx <- match(structure, labels)
    K <- length(labels)
    U <- matrix(0.0, nrow = n, ncol = K)
    U[cbind(seq_len(n), idx)] <- 1.0
    colnames(U) <- paste0("C", labels)
    U
}

#' Validate and Normalize a Soft Membership Matrix
#'
#' Verifies finiteness, nonnegativity, and strictly positive row sums, then
#' optionally normalizes rows to sum to 1. Accepts a crisp label vector as input.
#'
#' @param U Numeric matrix (\eqn{n \times K}) or crisp partition vector.
#' @param normalize Logical; if \code{TRUE}, normalize rows to unit sum.
#' @return Validated double-precision row-stochastic matrix \eqn{U}.
#' @export
validate_membership_matrix <- function(U, normalize = TRUE) {
    if (is.vector(U) || is.factor(U))
        return(hard_to_membership(U))
    U <- as.matrix(U)
    storage.mode(U) <- "double"
    if (nrow(U) < 1L || ncol(U) < 1L)
        stop("`U` must have at least one row and one column.")
    if (anyNA(U) || any(!is.finite(U)))
        stop("`U` must contain only finite, non-missing values.")
    if (any(U < -1e-12))
        stop("`U` must contain nonnegative entries.")
    U[U < 0.0] <- 0.0
    rs <- rowSums(U)
    if (any(rs <= 0.0))
        stop("Every row of `U` must have strictly positive total membership.")
    if (normalize) {
        U <- U / rs
    } else if (max(abs(rs - 1.0)) > 1e-8) {
        stop("Rows of `U` must sum to 1 when `normalize = FALSE`.")
    }
    U
}

# §2. Distance, Kernel & Robust Scaling Helpers --------------------------------

#' Exact Pairwise Squared Euclidean Distance Matrix (C99)
#'
#' @param X Numeric data matrix (\eqn{n \times p}).
#' @return Symmetric \eqn{n \times n} squared Euclidean distance matrix.
#' @export
#' @examples
#' pairwise_dist_sq(matrix(rnorm(20), 10, 2))
pairwise_dist_sq <- function(X) {
    X <- as.matrix(X)
    storage.mode(X) <- "double"
    .Call(C_pairwise_dist_sq, X)
}

#' Multiscale Bochner-PSD Gaussian Affinity Kernel (C99)
#'
#' Constructs the strictly positive-definite three-scale Gaussian kernel
#' \eqn{W = w_{\mathrm{lo}} K_{0.5 s} + w_{\mathrm{mid}} K_{s} + w_{\mathrm{hi}} K_{2 s}}
#' (or its Schur-squared form \eqn{W^{\circ 2}}) directly in C99.
#'
#' @param dist_sq Symmetric \eqn{n \times n} squared distance matrix.
#' @param sigma_base Baseline median pairwise distance.
#' @param sigma_mult Bandwidth multiplier (default \code{0.8}).
#' @param ms_ratio Middle-scale mixture weight in \code{[0, 1]} (default \code{0.5}).
#' @param diag_val Diagonal value (default \code{1.0} for PSD correlation/kernel).
#' @param return_squared Logical; if \code{TRUE}, return elementwise \eqn{W^{\circ 2}}.
#' @return Symmetric \eqn{n \times n} kernel matrix.
#' @export
build_multiscale_W <- function(dist_sq, sigma_base, sigma_mult = 0.8,
                               ms_ratio = 0.5, diag_val = 1.0,
                               return_squared = FALSE) {
    dist_sq <- as.matrix(dist_sq)
    storage.mode(dist_sq) <- "double"
    .Call(C_build_multiscale_W, dist_sq, as.double(sigma_base),
          as.double(sigma_mult), as.double(ms_ratio),
          as.double(diag_val), as.logical(return_squared))
}

#' Robust MAD Z-Score Standardization
#'
#' Centers a vector by its median and scales by its normal-consistent MAD,
#' falling back gracefully to standard deviation when MAD vanishes.
#'
#' @param x Numeric vector.
#' @return Standardized numeric vector of the same length.
#' @export
defi_robust_z <- function(x) {
    med <- median(x, na.rm = TRUE)
    m <- mad(x, center = med, constant = 1.4826, na.rm = TRUE)
    if (!is.finite(m) || m < 1e-8) {
        s <- sd(x, na.rm = TRUE)
        m <- if (is.finite(s) && s > 1e-8) s else 1.0
    }
    (x - med) / m
}

#' Robust Spearman-Sin Copula Correlation Matrix
#'
#' Applies the exact Gaussian-copula rank transformation
#' \eqn{R_{ij} = 2 \sin(\frac{\pi}{6} \rho^{\mathrm{Spearman}}_{ij})},
#' followed by positive-semidefinite eigenvalue clipping for resistance to
#' heavy-tailed (e.g., Student-\eqn{t_3}) and aberrant observations.
#'
#' @param X Numeric data matrix (\eqn{n \times p}).
#' @param method Either \code{"spearman_sin"} (default) or \code{"pearson"}.
#' @return Symmetric PSD \eqn{p \times p} correlation matrix with unit diagonal.
#' @export
defi_robust_cor <- function(X, method = c("spearman_sin", "pearson")) {
    method <- match.arg(method)
    X <- as.matrix(X)
    p <- ncol(X)
    if (method == "spearman_sin") {
        R_sp <- suppressWarnings(cor(X, method = "spearman"))
        R_sp[!is.finite(R_sp)] <- 0.0
        R <- 2.0 * sin((pi / 6.0) * R_sp)
    } else {
        R <- suppressWarnings(cor(X, method = "pearson"))
        R[!is.finite(R)] <- 0.0
    }
    R <- 0.5 * (R + t(R))
    diag(R) <- 1.0
    ev <- eigen(R, symmetric = TRUE)
    if (min(ev$values) < 0.0) {
        vals <- pmax(ev$values, 1e-6)
        R <- ev$vectors %*% (vals * t(ev$vectors))
        d <- sqrt(pmax(diag(R), 1e-12))
        R <- R / outer(d, d)
        R <- 0.5 * (R + t(R))
        diag(R) <- 1.0
    }
    R
}

# §3. Clustering, Calibration & Detection Evaluation Metrics -------------------

#' Adjusted Rand Index (Hubert & Arabie 1985)
#'
#' Self-contained base-R implementation requiring no external packages.
#'
#' @param x,y Partition label vectors of equal length.
#' @return Scalar Adjusted Rand Index in \eqn{[-1, 1]}.
#' @export
#' @examples
#' defi_ari(c(1, 1, 2, 2, 3, 3), c(2, 2, 1, 1, 3, 3))
defi_ari <- function(x, y) {
    n <- length(x)
    if (n <= 1L)
        return(1.0)
    tab <- table(x, y)
    if (nrow(tab) == 1L && ncol(tab) == 1L)
        return(1.0)
    choose2 <- function(v) sum(v * (v - 1.0) / 2.0)
    s_ij <- choose2(tab)
    s_i  <- choose2(rowSums(tab))
    s_j  <- choose2(colSums(tab))
    tot  <- n * (n - 1.0) / 2.0
    exp_idx <- (s_i * s_j) / tot
    max_idx <- 0.5 * (s_i + s_j)
    denom <- max_idx - exp_idx
    if (abs(denom) < 1e-12)
        return(if (abs(s_ij - exp_idx) < 1e-12) 1.0 else 0.0)
    (s_ij - exp_idx) / denom
}

#' V-Measure (Harmonic Mean of Homogeneity and Completeness)
#'
#' @param truth Ground-truth cluster labels.
#' @param pred Predicted cluster labels.
#' @return Scalar V-measure in \eqn{[0, 1]}.
#' @export
defi_v_measure <- function(truth, pred) {
    tab <- table(truth, pred)
    n <- sum(tab)
    p_ij <- tab / n
    p_i <- rowSums(p_ij)
    p_j <- colSums(p_ij)
    H_c <- -sum(p_i[p_i > 0] * log(p_i[p_i > 0]))
    H_k <- -sum(p_j[p_j > 0] * log(p_j[p_j > 0]))
    H_ck <- 0.0
    for (j in seq_along(p_j)) {
        if (p_j[j] > 0) {
            cp <- p_ij[, j]
            cp <- cp[cp > 0]
            H_ck <- H_ck - sum(cp * log(cp / p_j[j]))
        }
    }
    H_kc <- 0.0
    for (i in seq_along(p_i)) {
        if (p_i[i] > 0) {
            rp <- p_ij[i, ]
            rp <- rp[rp > 0]
            H_kc <- H_kc - sum(rp * log(rp / p_i[i]))
        }
    }
    hom <- if (H_c > 0) 1.0 - H_ck / H_c else 1.0
    com <- if (H_k > 0) 1.0 - H_kc / H_k else 1.0
    if (hom + com <= 0) 0.0 else 2.0 * hom * com / (hom + com)
}

#' Soft Brier Score Against Reference Posteriors (Permutation-Invariant)
#'
#' Finds the exact optimal column alignment for \eqn{K \le 6} (or greedy
#' soft-overlap collapse when \eqn{\hat{K} \neq K_{\mathrm{true}}}).
#'
#' @param U_hat Estimated soft membership matrix (\eqn{n \times \hat{K}}).
#' @param U_true Reference Bayes posterior matrix (\eqn{n \times K}).
#' @return Mean squared posterior error \eqn{\frac{1}{n}\sum_i \|u_i - u_i^*\|_2^2}.
#' @export
defi_soft_brier <- function(U_hat, U_true) {
    U_hat <- as.matrix(U_hat)
    U_true <- as.matrix(U_true)
    K_h <- ncol(U_hat)
    K_t <- ncol(U_true)
    if (K_h == K_t && K_t <= 6L) {
        gen_perms <- function(v) {
            if (length(v) == 1L)
                return(matrix(v, 1L, 1L))
            out <- NULL
            for (i in seq_along(v))
                out <- rbind(out, cbind(v[i], gen_perms(v[-i])))
            out
        }
        perms <- gen_perms(seq_len(K_t))
        errs <- apply(perms, 1L, function(pr) {
            mean(rowSums((U_hat[, pr, drop = FALSE] - U_true)^2))
        })
        return(min(errs))
    }
    U_map <- matrix(0.0, nrow(U_true), K_t)
    for (ch in seq_len(K_h)) {
        tgt <- which.max(colSums(U_hat[, ch] * U_true))
        U_map[, tgt] <- U_map[, tgt] + U_hat[, ch]
    }
    mean(rowSums((U_map - U_true)^2))
}

#' Area Under the ROC Curve (Exact Rank-Sum Formula)
#'
#' @param scores Continuous anomaly or prediction scores (higher = positive).
#' @param labels Binary ground-truth indicator (\code{1}/\code{TRUE} = positive).
#' @return Scalar ROC-AUC in \eqn{[0, 1]}.
#' @export
defi_roc_auc <- function(scores, labels) {
    y <- as.integer(labels != 0)
    n1 <- sum(y == 1L)
    n0 <- sum(y == 0L)
    if (n1 == 0L || n0 == 0L)
        return(NA_real_)
    r <- rank(scores, ties.method = "average")
    (sum(r[y == 1L]) - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)
}

#' Area Under the Precision-Recall Curve (Average Precision)
#'
#' @param scores Continuous anomaly or prediction scores (higher = positive).
#' @param labels Binary ground-truth indicator (\code{1}/\code{TRUE} = positive).
#' @return Scalar PR-AUC in \eqn{[0, 1]}.
#' @export
defi_pr_auc <- function(scores, labels) {
    y <- as.integer(labels != 0)
    n1 <- sum(y == 1L)
    if (n1 == 0L)
        return(NA_real_)
    ord <- order(scores, decreasing = TRUE)
    ys <- y[ord]
    tp <- cumsum(ys)
    prec <- tp / seq_along(ys)
    sum(prec[ys == 1L]) / n1
}
