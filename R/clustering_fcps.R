# ==============================================================================
# clustering_fcps.R -- Deterministic Scale-Norm Soft-DEFI-2-ICL, Two-Stage
# `Scale-DEFI + Adaptive KL-POVM` Clustering, Tidy Tibble Output, and Plotting.
#
# Architectural Summary:
#   Stage 1 (`build_defi_cluster_cache` + `select_scale_soft_defi2`):
#     Evaluates candidate GMM partitions across K in 1..max_k using the exact
#     O(K N^2) eigensolver-free Renyi-2 C99 kernel (`C_soft_defi_renyi2`), with:
#       - Within-K ICL covariance profiling m*(K) = argmax_m ICL(K, m),
#       - Global-entropy scale normalization (H0 / H_global) cancelling the
#         sigma^-2 kernel collapse across a 3x bandwidth sweep,
#       - Order-matched Renyi-2 classification entropy penalty (ent_order = 2L),
#       - Density-gated K = 1 null test (exact recovery on uniform GolfBall).
#   Stage 2 (`defi_cluster(..., refine = TRUE)`):
#     Applies `optimize_adaptive_kl_povm_defi()` on top of Stage-1 U_0,
#     returning the DEFI score, score profile across K, a tidy tibble of
#     cluster assignments and soft probabilities, and plotting methods.
# ==============================================================================

# Internal helper: coerce data.frame to tibble when tibble is installed.
to_tidy_tbl <- function(df) {
    if (requireNamespace("tibble", quietly = TRUE))
        tibble::as_tibble(df)
    else
        df
}

# Internal helper: validate and extract numeric feature matrix from user data.
extract_user_matrix <- function(data, cols = NULL, scale_data = FALSE) {
    if (is.data.frame(data)) {
        orig_df <- as.data.frame(data, stringsAsFactors = FALSE)
        if (!is.null(cols)) {
            sub_df <- orig_df[, cols, drop = FALSE]
            if (!all(vapply(sub_df, is.numeric, logical(1))))
                stop("All columns selected via `cols` must be numeric.")
            feat_names <- colnames(sub_df)
        } else {
            num_mask <- vapply(orig_df, is.numeric, logical(1))
            if (!any(num_mask))
                stop("`X` contains no numeric columns to cluster.")
            sub_df <- orig_df[, num_mask, drop = FALSE]
            feat_names <- colnames(sub_df)
        }
        X <- as.matrix(sub_df)
    } else {
        X <- as.matrix(data)
        if (!is.numeric(X))
            stop("`X` must be a numeric matrix, data.frame, or tibble.")
        if (is.null(colnames(X)))
            colnames(X) <- paste0("V", seq_len(ncol(X)))
        feat_names <- colnames(X)
        orig_df <- as.data.frame(X, stringsAsFactors = FALSE)
    }
    storage.mode(X) <- "double"
    if (nrow(X) < 3L || ncol(X) < 1L)
        stop("`X` must have at least 3 rows and 1 numeric feature.")
    if (anyNA(X) || any(!is.finite(X)))
        stop("`X` contains missing or non-finite values; impute or omit them first.")
    if (isTRUE(scale_data)) {
        X <- scale(X)
        X[!is.finite(X)] <- 0.0
    }
    list(X = X, orig_df = orig_df, feature_names = feat_names)
}

# §1. Candidate Mixture Cache Builder (mclust or Built-In C99 GMM Fallback) ----

#' Build a Shared Candidate Mixture Cache for Scale-Norm Soft-DEFI-2
#'
#' Fits candidate Gaussian mixture models for \eqn{K \in \{2, \dots, \mathrm{max\_k}\}}
#' using \pkg{mclust} when installed (or the package's built-in C99 EM solver
#' otherwise) and precomputes exact pairwise distances and adaptive density
#' regime diagnostics.
#'
#' @param data Numeric data matrix (\eqn{N \times d}) or data.frame.
#' @param max_k Maximum number of clusters to consider (default \code{8L}).
#' @param dataset_name Optional label used for diagnostic metadata.
#' @param stabilized Logical; restrict to variable-volume models on standard regimes.
#' @param adaptive Logical; enable k-NN density-contrast regime detection.
#' @param use_mclust Logical; use \pkg{mclust} when available (default \code{TRUE}).
#' @param seed RNG seed used when falling back to the built-in C99 GMM solver.
#' @return A list cache consumed by \code{\link{select_scale_soft_defi2}}.
#' @export
build_defi_cluster_cache <- function(data, max_k = 8L, dataset_name = "Dataset",
                                     stabilized = TRUE, adaptive = TRUE,
                                     use_mclust = TRUE, seed = 42L) {
    data <- as.matrix(data)
    storage.mode(data) <- "double"
    N <- nrow(data)
    D <- ncol(data)
    max_k <- max(2L, min(as.integer(max_k), floor(N / 3L)))
    all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI",
                    "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
    var_vol_models <- c("VII", "VEI", "VVI", "VEE", "VVE", "VEV", "VVV")

    dist_sq <- pairwise_dist_sq(data)
    dist_mat <- sqrt(pmax(dist_sq, 0.0))
    sig_base <- median(dist_mat[dist_mat > 0.0])
    if (!is.finite(sig_base) || sig_base <= 0.0)
        sig_base <- 1.0

    has_mc <- isTRUE(use_mclust) && requireNamespace("mclust", quietly = TRUE)
    run_mclust <- function(d, G, modelNames = NULL, x = NULL) {
        eval(call("Mclust", data = d, G = G, modelNames = modelNames,
                  x = x, verbose = FALSE), envir = asNamespace("mclust"))
    }

    if (adaptive && N >= 20L) {
        k_nn <- max(3L, round(0.02 * N))
        knn_dist <- apply(dist_mat, 1L, function(r) sort(r)[min(N, k_nn + 1L)])
        knn_dens <- 1.0 / (knn_dist^D + 1e-10)
        knn_ratio <- as.numeric(quantile(knn_dens, 0.95) / quantile(knn_dens, 0.05))

        bic_k <- 2L
        bic_mod <- "VVV"
        if (has_mc) {
            qb <- tryCatch(run_mclust(data, G = seq_len(min(8L, max_k))),
                           error = function(e) NULL)
            if (!is.null(qb)) {
                bic_k <- qb$G
                bic_mod <- qb$modelName
            }
        }
        is_eqv  <- (N >= 700L && substr(bic_mod, 1L, 1L) == "E" &&
                    is.finite(knn_ratio) && knn_ratio < 15.0)
        is_asym <- !is_eqv && ((knn_ratio > 20.0 && N >= 500L) ||
                               (N >= 700L && bic_k >= 7L))
        if (is_asym) {
            models_to_use <- var_vol_models
            upper_g2 <- max(2.0, round(0.4 * N / log(max(N, 3L)), 1))
            init_g2 <- upper_g2 * 0.75
        } else if (is_eqv) {
            models_to_use <- all_models
            upper_g2 <- 2.0
            init_g2 <- 1.0
        } else {
            models_to_use <- if (stabilized) var_vol_models else all_models
            upper_g2 <- max(2.0, round(0.2 * N / log(max(N, 3L)), 1))
            init_g2 <- 1.0
        }
    } else {
        knn_ratio <- NA_real_
        models_to_use <- if (stabilized) var_vol_models else all_models
        upper_g2 <- max(2.0, round(0.4 * N / log(max(N, 3L)), 1))
        init_g2 <- min(2.0, upper_g2 * 0.5)
    }

    hard_cache <- list()
    soft_cache <- list()
    gmm_cache  <- list()
    bic_cache  <- numeric(0)
    icl_cache  <- numeric(0)

    if (has_mc) {
        bic_all <- tryCatch(
            mclust::mclustBIC(data, G = 2:max_k, modelNames = models_to_use, verbose = FALSE),
            error = function(e) NULL
        )
        for (k_c in 2:max_k) {
            for (m_c in models_to_use) {
                fit <- tryCatch(
                    run_mclust(data, G = k_c, modelNames = m_c, x = bic_all),
                    error = function(e) NULL
                )
                if (is.null(fit) || is.null(fit$classification) || is.null(fit$z))
                    next
                if (any(table(fit$classification) < 2L))
                    next
                key <- paste(k_c, m_c, sep = "_")
                hard_cache[[key]] <- as.integer(fit$classification)
                soft_cache[[key]] <- as.matrix(fit$z)
                gmm_cache[[key]]  <- fit
                bic_cache[[key]]  <- if (is.finite(fit$bic)) as.numeric(fit$bic) else -Inf
                icl_cache[[key]]  <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
            }
        }
    }
    if (length(soft_cache) == 0L) {
        cov_map <- c(EII = 1L, VII = 2L, EEI = 3L, VVI = 4L, EEE = 5L, VVV = 6L)
        S0 <- array(0.0, dim = c(D, D, N))
        w1 <- rep(1.0, N)
        for (k_c in 2:max_k) {
            for (nm in names(cov_map)) {
                fit <- .Call(C_weighted_mc_gmm_em, data, S0, w1, w1,
                             as.integer(k_c), cov_map[[nm]], 80L, 1e-5,
                             NULL, 1e-4, as.integer(seed + 37L * k_c + cov_map[[nm]]))
                if (!isTRUE(fit$converged) && !is.finite(fit$icl))
                    next
                cls <- max.col(fit$U, ties.method = "first")
                if (length(unique(cls)) < k_c || any(table(cls) < 2L))
                    next
                key <- paste(k_c, nm, sep = "_")
                hard_cache[[key]] <- as.integer(cls)
                soft_cache[[key]] <- fit$U
                gmm_cache[[key]]  <- list(
                    pro = fit$pi, mean = t(fit$means), sigma = fit$covs, z = fit$U
                )
                bic_cache[[key]] <- fit$bic
                icl_cache[[key]] <- fit$icl
            }
        }
    }

    list(
        data = data, N_data = N, D_data = D, max_k = max_k,
        dist_mat = dist_mat, dist_sq = dist_sq, sig_base = sig_base,
        knn_ratio = knn_ratio, models_to_use = models_to_use,
        upper_g2 = upper_g2, init_g2 = init_g2,
        hard_cache = hard_cache, soft_cache = soft_cache,
        gmm_cache = gmm_cache, bic_cache = bic_cache, icl_cache = icl_cache
    )
}

# §2. Stage-1 Selector: Scale-Norm Soft-DEFI-2-ICL -----------------------------

#' Deterministic Scale-Normalized Soft-DEFI-2-ICL Model Selector
#'
#' Profiles covariance models within each \eqn{K} via ICL and selects \eqn{K^*}
#' minimizing the eigensolver-free \eqn{O(K N^2)} Scale-Normalized Renyi-2
#' Soft-DEFI-2-ICL objective in C99.
#'
#' @param cache Candidate cache from \code{\link{build_defi_cluster_cache}}.
#' @param mode One of \code{"povm"} (\eqn{q = 1}), \code{"quad"} (\eqn{q = 2}),
#'   or \code{"hard"} (crisp matched baseline).
#' @param q Optional explicit congruence exponent override.
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default \code{0.8}).
#' @param ms_ratio Middle-scale kernel weight (default \code{0.5}).
#' @param gamma1,gamma_ent,gamma_bal Objective penalty weights.
#' @param profile_cov Logical; select best covariance model per \eqn{K} via ICL.
#' @param allow_k1 Logical; test \eqn{K = 1} null on uniform-density manifolds.
#' @param scale_norm Logical; divide spectral entropy by \eqn{H_{\mathrm{global}}(\sigma)}.
#' @param ent_order Integer \code{2L} (order-matched Renyi-2) or \code{1L} (Shannon).
#' @param H0 Reference scale-normalization entropy (default \code{1.65}).
#' @return List with selected \code{K}, \code{model}, \code{key}, \code{fit},
#'   \code{classification}, \code{z}, \code{gmm_fit}, \code{scores},
#'   \code{W2}, \code{H_global}, and \code{runtime_sec}.
#' @export
select_scale_soft_defi2 <- function(
    cache, mode = c("povm", "quad", "hard"), q = NULL,
    sigma_mult = 0.8, ms_ratio = 0.5, gamma1 = 1.0,
    gamma_ent = 2.0, gamma_bal = 0.35, profile_cov = TRUE,
    allow_k1 = TRUE, scale_norm = TRUE, ent_order = 2L, H0 = 1.65,
    affinity = c("multiscale", "diffusion"), k_loc = 10L, t_steps = 16L,
    alpha_loc = 1.0
) {
    mode <- match.arg(mode)
    affinity <- match.arg(affinity)
    t0 <- proc.time()[["elapsed"]]
    N <- cache$N_data
    all_keys <- names(cache$soft_cache)
    if (length(all_keys) == 0L)
        stop("No valid candidate mixture models in cache.")

    if (isTRUE(profile_cov)) {
        k_vals <- as.integer(vapply(strsplit(all_keys, "_"), `[`, character(1), 1L))
        keys <- unname(unlist(tapply(seq_along(all_keys), k_vals, function(ix) {
            all_keys[ix[which.max(cache$icl_cache[all_keys[ix]])]]
        })))
    } else {
        keys <- all_keys
    }

    q_use <- if (!is.null(q)) as.numeric(q) else if (mode == "quad") 2.0 else 1.0
    is_hard <- (mode == "hard")

    if (affinity == "diffusion") {
        dg <- build_diffusion_gram(dist_mat = cache$dist_mat, k_loc = k_loc,
                                   t_steps = t_steps, alpha_loc = alpha_loc)
        W2 <- dg$W2
        Hg <- dg$H_global
    } else {
        W2 <- build_multiscale_W(cache$dist_sq, cache$sig_base,
                                 sigma_mult = sigma_mult, ms_ratio = ms_ratio,
                                 diag_val = 1.0, return_squared = TRUE)
        Hg <- log2((as.numeric(N) * as.numeric(N)) / sum(W2))
    }

    is_large_asym <- (cache$init_g2 > 5.0 && N >= 500L)
    g2_use <- if (is_large_asym) cache$init_g2 else max(1.0, 0.08 * N / log(max(N, 3L)))

    eval_one <- function(U_mat) {
        storage.mode(U_mat) <- "double"
        .Call(
            C_soft_defi_renyi2, W2, U_mat, as.double(N),
            if (is_hard) 1.0 else q_use, as.double(gamma1), as.double(g2_use),
            as.double(gamma_bal), 2L, if (is_hard) 0L else 1L,
            if (is_hard) 0.0 else as.double(gamma_ent),
            as.integer(ent_order), as.logical(scale_norm), as.double(H0),
            as.double(Hg), -1.0, -1L, 0.0
        )
    }

    scores <- numeric(length(keys))
    names(scores) <- keys
    for (j in seq_along(keys)) {
        ky <- keys[j]
        U_cand <- if (is_hard) hard_to_membership(cache$hard_cache[[ky]]) else cache$soft_cache[[ky]]
        scores[j] <- eval_one(U_cand)$fit
    }

    if (isTRUE(allow_k1) && !is.null(cache$dist_mat)) {
        k_nn <- max(3L, round(0.02 * N))
        kd <- apply(cache$dist_mat, 1L, function(r) sort(r)[min(N, k_nn + 1L)])
        dens <- 1.0 / (kd^cache$D_data + 1e-10)
        knn_ratio <- as.numeric(quantile(dens, 0.95) / quantile(dens, 0.05))
        if (is.finite(knn_ratio) && knn_ratio < 5.0) {
            sc1 <- eval_one(matrix(1.0, nrow = N, ncol = 1L))$fit
            scores <- c("1_NULL" = sc1, scores)
        }
    }

    best_key <- names(scores)[which.min(scores)]
    parts <- strsplit(best_key, "_")[[1L]]
    best_k <- as.integer(parts[1L])
    z_out <- if (best_k == 1L) matrix(1.0, N, 1L) else cache$soft_cache[[best_key]]
    best_eval <- eval_one(if (is_hard) hard_to_membership(if (best_k == 1L) rep(1L, N) else cache$hard_cache[[best_key]]) else z_out)

    list(
        mode = mode, q = q_use, gamma2 = g2_use,
        K = best_k, model = parts[2L], key = best_key,
        fit = min(scores),
        classification = if (best_k == 1L) rep(1L, N) else cache$hard_cache[[best_key]],
        z = z_out,
        gmm_fit = if (best_k == 1L) NULL else cache$gmm_cache[[best_key]],
        scores = scores,
        W2 = W2,
        H_global = Hg,
        H_wc = best_eval$H_wc,
        eval_fn = eval_one,
        runtime_sec = proc.time()[["elapsed"]] - t0
    )
}

# §3. End-to-End Clustering with User Data, DEFI Score, Tibble & Plotting ------

#' Cluster User Data with Two-Stage Scale-DEFI + Adaptive KL-POVM
#'
#' Accepts a numeric \code{matrix}, \code{data.frame}, or \code{tibble} directly,
#' selects the optimal cluster count \eqn{K^*} via Scale-Normalized
#' \code{Soft-DEFI-2-ICL}, optionally refines soft memberships via
#' \code{\link{optimize_adaptive_kl_povm_defi}}, and returns the DEFI score,
#' candidate DEFI score profile across \eqn{K}, a tidy tibble of cluster
#' assignments and soft probabilities, and cluster summaries ready for
#' \code{\link{plot.defi_cluster}}.
#'
#' @param X Numeric matrix, \code{data.frame}, or \code{tibble}. Non-numeric
#'   columns in a \code{data.frame} are automatically excluded from clustering
#'   (unless \code{cols} is specified) while being preserved in \code{$clusters}.
#' @param cols Optional character or integer vector specifying which numeric
#'   columns of \code{X} to cluster.
#' @param scale_data Logical; standardize numeric features to zero mean and unit
#'   variance before clustering (default \code{FALSE}).
#' @param max_k Maximum candidate cluster count (default \code{8L}).
#' @param mode Stage-1 operator: \code{"povm"} (\eqn{q = 1}, default) or
#'   \code{"quad"} (\eqn{q = 2}).
#' @param refine Logical; run Stage-2 \code{\link{optimize_adaptive_kl_povm_defi}}
#'   (default \code{TRUE}).
#' @param conflict_abstain Logical; retain the Stage-1 partition when Stage-2
#'   diagnostics detect a distributional-pass / graph-collapse conflict
#'   (\eqn{g_{\mathrm{PPC}} - g_{\mathrm{Graph}} \ge \mathrm{conflict\_thresh}}
#'   and \eqn{g_{\mathrm{Graph}} < 0.05}, default \code{TRUE}).
#' @param conflict_thresh Minimum distributional-minus-graph excess
#'   \eqn{g_{\mathrm{PPC}} - g_{\mathrm{Graph}}} required to trigger Stage-2
#'   conflict abstention (default \code{0.35}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default \code{0.8}).
#' @param allow_k1 Logical; enable density-gated \eqn{K = 1} null test.
#' @param k_loc Local neighborhood scale for the Stage-2 self-tuning diffusion graph.
#' @param B_null Parametric bootstrap replicates for Stage-2 \code{g_PPC}.
#' @param maxit Maximum Stage-2 L-BFGS-B iterations.
#' @param seed RNG seed.
#' @return Object of class \code{"defi_cluster"} containing:
#' \describe{
#'   \item{K}{Selected number of clusters \eqn{K^*}.}
#'   \item{model}{Selected covariance structure.}
#'   \item{defi_score}{Scale-Normalized Soft-DEFI-2-ICL score of the selected partition
#'     (lower is better).}
#'   \item{stage1_defi_score}{Stage-1 Scale-DEFI score prior to Stage-2 refinement.}
#'   \item{defi_scores_by_k}{Tidy tibble of candidate \code{K}, \code{model},
#'     \code{defi_score}, and \code{selected} indicator.}
#'   \item{classification}{Integer vector of cluster assignments.}
#'   \item{U}{Row-stochastic soft membership matrix (\eqn{N \times K^*}).}
#'   \item{clusters}{Tidy tibble (or data.frame) pairing the user's input data
#'     with \code{cluster}, \code{confidence}, \code{uncertainty}, and per-cluster
#'     probabilities \code{prob_1..prob_K}.}
#'   \item{summary_table}{Tidy tibble summarizing each cluster's size, soft mass,
#'     mean confidence, and within-cluster Renyi-2 entropy.}
#'   \item{stage1, stage2}{Detailed Stage-1 and Stage-2 fit objects.}
#'   \item{stage2_abstained}{Logical indicating whether Stage-2 refinement was
#'     abstained due to a distributional-pass / graph-collapse conflict.}
#'   \item{stage2_reason}{Character status (\code{"applied"},
#'     \code{"abstained_graph_conflict"}, \code{"not_requested"}, or
#'     \code{"k1_null"}).}
#' }
#' @export
#' @examples
#' fit <- defi_cluster(iris, max_k = 5L, B_null = 15L, maxit = 80L)
#' fit
#' fit$defi_score
#' head(fit$clusters)
#' \donttest{plot(fit)}
defi_cluster <- function(X, cols = NULL, scale_data = FALSE, max_k = 8L,
                         mode = c("povm", "quad"), refine = TRUE,
                         conflict_abstain = TRUE, conflict_thresh = 0.35,
                         sigma_mult = 0.8, allow_k1 = TRUE, k_loc = 10L,
                         B_null = 40L, maxit = 250L, seed = 42L,
                         affinity = c("multiscale", "diffusion"),
                         t_steps = 16L, profile_cov = TRUE) {
    mode <- match.arg(mode)
    affinity <- match.arg(affinity)
    t0 <- proc.time()[["elapsed"]]
    inp <- extract_user_matrix(X, cols = cols, scale_data = scale_data)
    X_mat <- inp$X

    cache <- build_defi_cluster_cache(X_mat, max_k = max_k, seed = seed)
    s1 <- select_scale_soft_defi2(cache, mode = mode, sigma_mult = sigma_mult,
                                  allow_k1 = allow_k1, scale_norm = TRUE,
                                  ent_order = 2L, affinity = affinity,
                                  k_loc = k_loc, t_steps = t_steps,
                                  profile_cov = profile_cov)

    s2 <- NULL
    stage2_abstained <- FALSE
    stage2_reason <- if (!isTRUE(refine)) "not_requested" else "k1_null"
    if (isTRUE(refine) && s1$K > 1L) {
        W_diff <- build_self_tuning_diffusion_W(dist_mat = cache$dist_mat, k_loc = k_loc)
        s2 <- optimize_adaptive_kl_povm_defi(
            X = X_mat, U0 = s1$z, W = W_diff, gmm_fit = s1$gmm_fit,
            k_loc = k_loc, B_null = B_null, maxit = maxit, seed = seed
        )
        d_s2 <- s2$diagnostics
        abstain_now <- isTRUE(conflict_abstain) &&
            is.finite(d_s2$g_ppc) && is.finite(d_s2$g_graph) &&
            ((d_s2$g_ppc - d_s2$g_graph) >= conflict_thresh) &&
            (d_s2$g_graph < 0.05)

        if (abstain_now) {
            stage2_abstained <- TRUE
            stage2_reason <- "abstained_graph_conflict"
            cls_out <- s1$classification
            U_out <- s1$z
            defi_score_final <- s1$fit
            H_wc_final <- s1$H_wc
        } else {
            stage2_reason <- "applied"
            cls_out <- s2$hard_clusters
            U_out <- s2$U
            final_eval <- s1$eval_fn(U_out)
            defi_score_final <- final_eval$fit
            H_wc_final <- final_eval$H_wc
        }
    } else {
        cls_out <- s1$classification
        U_out <- s1$z
        defi_score_final <- s1$fit
        H_wc_final <- s1$H_wc
    }

    # Build tidy candidate DEFI score table across K
    sc_names <- names(s1$scores)
    sp_parts <- strsplit(sc_names, "_")
    scores_df <- data.frame(
        K = as.integer(vapply(sp_parts, `[`, character(1), 1L)),
        model = vapply(sp_parts, `[`, character(1), 2L),
        defi_score = as.numeric(s1$scores),
        selected = sc_names == s1$key,
        stringsAsFactors = FALSE
    )
    scores_df <- scores_df[order(scores_df$K), , drop = FALSE]
    rownames(scores_df) <- NULL

    # Build tidy observation-level cluster tibble
    U_safe <- pmax(U_out, 1e-15)
    conf <- apply(U_out, 1L, max)
    uncert <- -rowSums(U_out * log(U_safe))
    prob_df <- as.data.frame(U_out)
    colnames(prob_df) <- paste0("prob_", seq_len(ncol(U_out)))

    clusters_df <- cbind(
        inp$orig_df,
        data.frame(
            cluster = factor(cls_out, levels = seq_len(ncol(U_out))),
            confidence = conf,
            uncertainty = uncert,
            stringsAsFactors = FALSE
        ),
        prob_df
    )
    rownames(clusters_df) <- NULL

    # Build tidy cluster-level summary table
    K_fin <- ncol(U_out)
    sz_tab <- tabulate(cls_out, nbins = K_fin)
    mean_conf <- vapply(seq_len(K_fin), function(k) {
        ix <- which(cls_out == k)
        if (length(ix) > 0L) mean(conf[ix]) else NA_real_
    }, numeric(1))
    h_vec <- if (length(H_wc_final) == K_fin) as.numeric(H_wc_final) else rep(NA_real_, K_fin)
    sum_df <- data.frame(
        cluster = factor(seq_len(K_fin), levels = seq_len(K_fin)),
        n = as.integer(sz_tab),
        soft_mass = as.numeric(colSums(U_out)),
        proportion = as.numeric(colMeans(U_out)),
        mean_confidence = mean_conf,
        within_renyi2_entropy = h_vec,
        stringsAsFactors = FALSE
    )

    # Strip closure from stage1 before returning so serialized objects stay lean
    s1$eval_fn <- NULL

    structure(list(
        K = s1$K,
        model = s1$model,
        defi_score = defi_score_final,
        stage1_defi_score = s1$fit,
        defi_scores_by_k = to_tidy_tbl(scores_df),
        classification = cls_out,
        U = U_out,
        clusters = to_tidy_tbl(clusters_df),
        summary_table = to_tidy_tbl(sum_df),
        data = X_mat,
        orig_data = inp$orig_df,
        feature_names = inp$feature_names,
        stage1 = s1,
        stage2 = s2,
        stage2_abstained = stage2_abstained,
        stage2_reason = stage2_reason,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_cluster")
}

#' Extract a Tidy Tibble of Cluster Assignments and Soft Probabilities
#'
#' Returns a \pkg{tibble} (when installed; otherwise a \code{data.frame}) with
#' observation cluster assignments, assignment confidence, assignment
#' uncertainty, optional original data columns, and optional per-cluster soft
#' probabilities. The DEFI score is attached as attribute \code{"defi_score"}.
#'
#' @param x A \code{"defi_cluster"} object from \code{\link{defi_cluster}}.
#' @param include_data Logical; include the user's input columns (default \code{TRUE}).
#' @param include_probs Logical; include per-cluster soft probabilities \code{prob_1..prob_K}.
#' @return A \code{tibble} (or \code{data.frame}) with one row per observation.
#' @export
#' @examples
#' fit <- defi_cluster(iris, max_k = 4L, B_null = 15L, maxit = 60L)
#' as_defi_tibble(fit)
as_defi_tibble <- function(x, include_data = TRUE, include_probs = TRUE) {
    if (!inherits(x, "defi_cluster"))
        stop("`x` must be a `defi_cluster` object.")
    U_out <- x$U
    conf <- apply(U_out, 1L, max)
    uncert <- -rowSums(U_out * log(pmax(U_out, 1e-15)))
    core <- data.frame(
        id = seq_len(nrow(U_out)),
        cluster = factor(x$classification, levels = seq_len(ncol(U_out))),
        confidence = conf,
        uncertainty = uncert,
        stringsAsFactors = FALSE
    )
    parts <- list()
    if (isTRUE(include_data))
        parts[[length(parts) + 1L]] <- x$orig_data
    parts[[length(parts) + 1L]] <- core
    if (isTRUE(include_probs)) {
        pd <- as.data.frame(U_out)
        colnames(pd) <- paste0("prob_", seq_len(ncol(U_out)))
        parts[[length(parts) + 1L]] <- pd
    }
    out <- do.call(cbind, parts)
    rownames(out) <- NULL
    out <- to_tidy_tbl(out)
    attr(out, "defi_score") <- x$defi_score
    attr(out, "K") <- x$K
    out
}

#' @export
as.data.frame.defi_cluster <- function(x, row.names = NULL, optional = FALSE, ...) {
    df <- as.data.frame(x$clusters, stringsAsFactors = FALSE)
    if (!is.null(row.names))
        rownames(df) <- row.names
    df
}

#' @export
summary.defi_cluster <- function(object, ...) {
    cat(sprintf("DEFI Clustering Summary (N = %d, d = %d, K* = %d, model = %s)\n",
                nrow(object$U), ncol(object$data), object$K, object$model))
    cat(sprintf("  DEFI Score (final)  : %.3f (Stage-1: %.3f)\n",
                object$defi_score, object$stage1_defi_score))
    if (!is.null(object$stage2)) {
        d <- object$stage2$diagnostics
        ab_tag <- if (isTRUE(object$stage2_abstained)) " [abstained: Stage-1 retained]" else ""
        cat(sprintf("  Adaptive KL-POVM    : g_PPC = %.3f | g_Graph = %.3f | mean(eta) = %.3f | %s%s\n",
                    d$g_ppc, d$g_graph, object$stage2$mean_eta, d$conflict_flag, ab_tag))
    }
    cat("\nCluster Breakdown:\n")
    print(object$summary_table)
    cat("\nDEFI Score Profile Across K:\n")
    print(object$defi_scores_by_k)
    invisible(object$summary_table)
}

#' @export
print.defi_cluster <- function(x, ...) {
    cat(sprintf("DEFI Two-Stage Clustering (N = %d, K* = %d, model = %s)\n",
                length(x$classification), x$K, x$model))
    cat(sprintf("  DEFI score    : %.3f (Stage-1: %.3f)\n",
                x$defi_score, x$stage1_defi_score))
    cat("  Cluster sizes :", paste(table(x$classification), collapse = ", "), "\n")
    if (!is.null(x$stage2)) {
        d <- x$stage2$diagnostics
        ab_tag <- if (isTRUE(x$stage2_abstained)) " [abstained: Stage-1 retained]" else ""
        cat(sprintf("  KL-POVM gates : g_PPC = %.3f | g_Graph = %.3f | mean(eta) = %.3f | %s%s\n",
                    d$g_ppc, d$g_graph, x$stage2$mean_eta, d$conflict_flag, ab_tag))
    }
    cat(sprintf("  Elapsed       : %.3f s  (use `$clusters` for tibble, `plot()` for graphics)\n",
                x$runtime_sec))
    invisible(x)
}

# §4. Graphical Output for DEFI Clustering Objects -----------------------------

compute_2d_coords <- function(X, dims = c(1L, 2L), use_pca = NULL) {
    d <- ncol(X)
    if (d == 1L) {
        return(list(x = X[, 1L], y = seq_len(nrow(X)),
                    xlab = colnames(X)[1L], ylab = "Observation Index",
                    is_pca = FALSE))
    }
    do_pca <- if (is.null(use_pca)) (d > 2L) else isTRUE(use_pca)
    if (do_pca) {
        pc <- prcomp(X, center = TRUE, scale. = FALSE)
        v_exp <- (pc$sdev^2) / max(sum(pc$sdev^2), 1e-12)
        return(list(
            x = pc$x[, 1L], y = pc$x[, 2L],
            xlab = sprintf("PC1 (%.1f%% var)", 100.0 * v_exp[1L]),
            ylab = sprintf("PC2 (%.1f%% var)", 100.0 * v_exp[2L]),
            is_pca = TRUE
        ))
    }
    d1 <- max(1L, min(d, as.integer(dims[1L])))
    d2 <- max(1L, min(d, as.integer(dims[2L])))
    list(x = X[, d1], y = X[, d2],
         xlab = colnames(X)[d1], ylab = colnames(X)[d2],
         is_pca = FALSE)
}

#' Plot DEFI Clustering Results and DEFI Score Profile
#'
#' Visualizes a \code{"defi_cluster"} fit using \pkg{ggplot2} when installed
#' (returning a customizable \code{ggplot} object for single-panel views) or
#' base R \pkg{graphics}. Automatically projects data with more than 2 features
#' onto the leading two principal components.
#'
#' @param x A \code{"defi_cluster"} object returned by \code{\link{defi_cluster}}.
#' @param type One of \code{"clusters"} (2D scatter colored by cluster),
#'   \code{"scores"} (DEFI score profile across candidate \eqn{K}),
#'   \code{"uncertainty"} (2D scatter colored by per-point assignment entropy),
#'   or \code{"all"} (side-by-side clusters and DEFI score profile).
#' @param dims Length-2 integer vector of feature indices to plot when
#'   \code{use_pca = FALSE} (default \code{c(1L, 2L)}).
#' @param use_pca Logical or \code{NULL}; if \code{NULL} (default), uses PCA
#'   automatically when \code{ncol(x$data) > 2}.
#' @param engine \code{"auto"} (uses \pkg{ggplot2} when available for single
#'   panels), \code{"ggplot2"}, or \code{"base"}.
#' @param ... Additional arguments passed to base \code{plot()}.
#' @return A \code{ggplot} object when using \pkg{ggplot2}, or \code{invisible(x)}
#'   when using base graphics.
#' @export
#' @examples
#' fit <- defi_cluster(iris, max_k = 4L, B_null = 15L, maxit = 60L)
#' plot(fit, type = "clusters", engine = "base")
#' plot(fit, type = "scores", engine = "base")
plot.defi_cluster <- function(x, type = c("clusters", "scores", "uncertainty", "all"),
                              dims = c(1L, 2L), use_pca = NULL,
                              engine = c("auto", "ggplot2", "base"), ...) {
    type <- match.arg(type)
    engine <- match.arg(engine)
    has_gg <- requireNamespace("ggplot2", quietly = TRUE)
    if (engine == "ggplot2" && !has_gg)
        stop("Package `ggplot2` is not installed; use `engine = \"base\"`.")
    use_gg <- (engine == "ggplot2") || (engine == "auto" && has_gg && type != "all")

    coords <- compute_2d_coords(x$data, dims = dims, use_pca = use_pca)
    conf <- apply(x$U, 1L, max)
    uncert <- -rowSums(x$U * log(pmax(x$U, 1e-15)))
    sc_df <- as.data.frame(x$defi_scores_by_k)

    sub_txt <- sprintf("K* = %d (%s) | DEFI = %.2f", x$K, x$model, x$defi_score)
    if (!is.null(x$stage2)) {
        ab_tag <- if (isTRUE(x$stage2_abstained)) " [abstained]" else ""
        sub_txt <- sprintf("%s | g_PPC = %.2f, g_Graph = %.2f%s",
                           sub_txt, x$stage2$diagnostics$g_ppc,
                           x$stage2$diagnostics$g_graph, ab_tag)
    }

    if (use_gg && type != "all") {
        px <- py <- cluster <- confidence <- uncertainty <- K <- defi_score <- NULL
        if (type == "clusters") {
            df_p <- data.frame(
                px = coords$x, py = coords$y,
                cluster = factor(x$classification),
                confidence = conf
            )
            p <- ggplot2::ggplot(df_p, ggplot2::aes(x = px, y = py, color = cluster, alpha = confidence)) +
                ggplot2::geom_point(size = 2.0) +
                ggplot2::scale_alpha_continuous(range = c(0.45, 0.95), guide = "none") +
                ggplot2::labs(
                    title = "DEFI Cluster Assignments",
                    subtitle = sub_txt,
                    x = coords$xlab, y = coords$ylab, color = "Cluster"
                ) +
                ggplot2::theme_minimal(base_size = 12)
            return(p)
        }
        if (type == "uncertainty") {
            df_p <- data.frame(px = coords$x, py = coords$y, uncertainty = uncert)
            p <- ggplot2::ggplot(df_p, ggplot2::aes(x = px, y = py, color = uncertainty)) +
                ggplot2::geom_point(size = 2.0) +
                ggplot2::scale_color_viridis_c(option = "plasma") +
                ggplot2::labs(
                    title = "DEFI Soft Assignment Uncertainty H(T | x)",
                    subtitle = sub_txt,
                    x = coords$xlab, y = coords$ylab, color = "Entropy\n(nats)"
                ) +
                ggplot2::theme_minimal(base_size = 12)
            return(p)
        }
        if (type == "scores") {
            p <- ggplot2::ggplot(sc_df, ggplot2::aes(x = K, y = defi_score)) +
                ggplot2::geom_line(linewidth = 0.9, color = "#2c3e50") +
                ggplot2::geom_point(size = 2.8, color = "#2c3e50") +
                ggplot2::geom_point(
                    data = sc_df[sc_df$selected, , drop = FALSE],
                    color = "#c0392b", size = 4.2
                ) +
                ggplot2::scale_x_continuous(breaks = sc_df$K) +
                ggplot2::labs(
                    title = "DEFI Score Profile Across Candidate K",
                    subtitle = sprintf("Selected K* = %d (%s) | Lower DEFI is better",
                                       x$K, x$model),
                    x = "Number of Clusters (K)", y = "Scale-Norm Soft-DEFI-2-ICL"
                ) +
                ggplot2::theme_minimal(base_size = 12)
            return(p)
        }
    }

    # Base graphics backend (supports single panels and 2-panel `type = "all"`)
    pal <- hcl.colors(max(2L, x$K), palette = "Dark 3")
    draw_clusters <- function() {
        plot(coords$x, coords$y, col = pal[x$classification], pch = 19, cex = 0.9,
             xlab = coords$xlab, ylab = coords$ylab,
             main = sprintf("DEFI Clusters (K* = %d, DEFI = %.1f)", x$K, x$defi_score), ...)
        grid(col = "gray88")
        legend("topright", legend = paste("Cluster", seq_len(x$K)),
               col = pal[seq_len(x$K)], pch = 19, bty = "n", cex = 0.85)
    }
    draw_scores <- function() {
        plot(sc_df$K, sc_df$defi_score, type = "b", pch = 19, lwd = 2,
             col = "#2c3e50", xlab = "Number of Clusters (K)",
             ylab = "Scale-Norm Soft-DEFI-2-ICL",
             main = sprintf("DEFI Score Profile (Selected K* = %d)", x$K),
             xaxt = "n", ...)
        graphics::axis(1L, at = sc_df$K)
        grid(col = "gray88")
        sel_r <- sc_df[sc_df$selected, , drop = FALSE]
        points(sel_r$K, sel_r$defi_score, pch = 19, cex = 1.6, col = "#c0392b")
        abline(v = sel_r$K, lty = 2, col = "#c0392b")
    }
    draw_uncertainty <- function() {
        bins <- if (diff(range(uncert)) < 1e-12) {
            rep(1L, length(uncert))
        } else {
            cut(uncert, breaks = 10L, labels = FALSE)
        }
        u_pal <- hcl.colors(10L, palette = "Inferno")
        plot(coords$x, coords$y, col = u_pal[bins], pch = 19, cex = 0.9,
             xlab = coords$xlab, ylab = coords$ylab,
             main = "DEFI Assignment Uncertainty H(T | x)", ...)
        grid(col = "gray88")
    }

    if (type == "all") {
        op <- par(mfrow = c(1L, 2L))
        on.exit(par(op), add = TRUE)
        draw_clusters()
        draw_scores()
    } else if (type == "clusters") {
        draw_clusters()
    } else if (type == "scores") {
        draw_scores()
    } else {
        draw_uncertainty()
    }
    invisible(x)
}

# §4. Likelihood-Free Frozen-Weight Hard-DEFI Diffusion-Gram Selection ---------

#' Evaluate Frozen-Weight Hard-DEFI Criterion on a Diffusion-Gram Graph
#'
#' Computes the exact eigensolver-free scale-normalized Renyi-2 Hard-DEFI
#' objective for a crisp partition \code{cls} using a precomputed
#' \code{\link{build_diffusion_gram}} object \code{dg} and frozen structural
#' weights \eqn{\omega_0 = (a_1=1.0, a_2=0.35, b=0.25, c_N=0.16, c_P=0.04,
#' \gamma_{\mathrm{bal}}=2.0, \gamma_{\mathrm{frag}}=2.0, \eta=0.50)}.
#'
#' @param dg Output list from \code{\link{build_diffusion_gram}}.
#' @param cls Integer or factor crisp cluster assignments of length \eqn{N}.
#' @param P_dim Ambient feature dimension \eqn{P}.
#' @param y_anchor Optional stability anchor partition vector of length \eqn{N};
#'   if \code{NULL}, mutual information is omitted (\eqn{b = 0}).
#' @param a1,a2,b,c_N,c_P,g_bal,g_frag,eta Frozen structural weights.
#' @param H0 Reference global Renyi-2 entropy constant (default \code{1.65}).
#' @param n_min Minimum cluster cardinality guard (default \code{5L}).
#' @param tau_floor Normalized size-entropy balance floor (default \code{0.50}).
#' @return A list with scalar \code{score} (lower is better) and pillar
#'   components \code{K}, \code{dH_sn}, \code{H_N}, \code{mi}, \code{om_dim},
#'   \code{om_floor}, \code{om_frag}, and \code{om_graph}.
#' @export
eval_hard_defi_diffusion <- function(dg, cls, P_dim, y_anchor = NULL,
                                     a1 = 1.0, a2 = 0.35, b = 0.25,
                                     c_N = 0.16, c_P = 0.04,
                                     g_bal = 2.0, g_frag = 2.0, eta = 0.50,
                                     H0 = 1.65, n_min = 5L, tau_floor = 0.50) {
    cls_int <- as.integer(as.factor(cls))
    N <- length(cls_int)
    K <- max(cls_int)
    if (K < 2L || N < 2L)
        return(list(score = 1e9, K = K))
    nc <- tabulate(cls_int, nbins = K)
    if (any(nc < 2L))
        return(list(score = 1e9, K = K))

    U_bin <- matrix(0.0, nrow = N, ncol = K)
    U_bin[cbind(seq_len(N), cls_int)] <- 1.0

    # Exact O(N^2) block Frobenius purity & 1-step local normalized cut via BLAS
    T_c <- colSums(U_bin * (dg$W2 %*% U_bin))
    c_H <- if (dg$H_global > 1e-12) (H0 / dg$H_global) else 1.0
    h_c <- pmax(0.0, log2((nc * nc) / pmax(T_c, 1e-15)))
    dH_sn <- (c_H * sum(nc * h_c) / N) - H0

    pc <- nc / N
    H_N <- -sum(pc[pc > 0] * log(pc[pc > 0]))
    H_norm <- H_N / log(K)
    om_floor <- if (H_norm < tau_floor) (tau_floor - H_norm)^2 else 0.0
    om_frag <- mean(nc < n_min)

    vol_c <- as.numeric(crossprod(U_bin, dg$deg))
    assoc_c <- colSums(U_bin * (dg$W_loc %*% U_bin))
    cut_c <- pmax(0.0, vol_c - assoc_c)
    om_graph <- mean(ifelse(vol_c > 1e-15, cut_c / vol_c, 1.0))

    mi <- 0.0
    if (!is.null(y_anchor) && b != 0.0) {
        tab <- table(cls_int, as.integer(as.factor(y_anchor)))
        p_xy <- tab / N
        p_x <- rowSums(p_xy)
        p_y <- colSums(p_xy)
        nz <- p_xy > 0
        mi <- sum(p_xy[nz] * log(p_xy[nz] / outer(p_x, p_y)[nz]))
    }

    om_dim <- (c_N + c_P * log(max(as.numeric(P_dim), 2.0)) / log(max(as.numeric(N), 3.0))) * K
    score <- a1 * dH_sn + a2 * H_N - b * mi + om_dim +
        g_bal * om_floor + g_frag * om_frag + eta * om_graph

    list(
        score = score, K = K, dH_sn = dH_sn, H_N = H_N, mi = mi,
        om_dim = om_dim, om_floor = om_floor, om_frag = om_frag, om_graph = om_graph
    )
}

#' Unprofiled Frozen-Weight Hard-DEFI Selection with Diffusion-Gram Kernel
#'
#' Performs strictly likelihood-free crisp partition selection across a complete
#' candidate pool (e.g., all \pkg{mclust} covariance families from
#' \code{\link{build_defi_cluster_cache}}, or a user-supplied list of crisp
#' partitions) using the positive-semidefinite \eqn{t}-step self-tuning diffusion Gram
#' kernel \code{\link{build_diffusion_gram}}. Unlike global Euclidean RBF
#' affinities, the diffusion Gram kernel does not require within-\eqn{K} ICL
#' covariance profiling (\code{profile_cov = FALSE} by default).
#'
#' @param X Numeric data matrix (\eqn{N \times P}).
#' @param cache Optional candidate cache from \code{\link{build_defi_cluster_cache}}
#'   (with \code{stabilized = FALSE} to include all 13 covariance families).
#'   Ignored when \code{candidates} is provided.
#' @param candidates Optional named list of integer/factor crisp partitions of
#'   length \eqn{N}.
#' @param max_k Maximum candidate cluster count when building a GMM cache
#'   internally (default \code{8L}).
#' @param k_loc Local nearest-neighbor scale for \code{\link{build_diffusion_gram}}
#'   (default \code{10L}).
#' @param t_steps Diffusion horizon \eqn{t} (default \code{16L}).
#' @param alpha_loc Local bandwidth multiplier (default \code{1.0}).
#' @param profile_cov Logical; restrict to within-\eqn{K} ICL-profiled models
#'   (default \code{FALSE}, strictly likelihood-free).
#' @param use_anchor Logical; construct jittered stability anchor \eqn{Y}
#'   (default \code{TRUE}).
#' @param seed RNG seed for stability anchor jitter (default \code{23L}).
#' @return A list with \code{K}, \code{key}, \code{classification},
#'   \code{score}, \code{scores}, \code{diffusion_gram}, and \code{anchor}.
#' @export
select_hard_defi_diffusion <- function(X, cache = NULL, candidates = NULL,
                                       max_k = 8L, k_loc = 10L, t_steps = 16L,
                                       alpha_loc = 1.0, profile_cov = FALSE,
                                       use_anchor = TRUE, seed = 23L) {
    X_mat <- as.matrix(X)
    storage.mode(X_mat) <- "double"
    N <- nrow(X_mat)
    P_dim <- ncol(X_mat)
    dist_mat <- sqrt(pmax(pairwise_dist_sq(X_mat), 0.0))
    dg <- build_diffusion_gram(dist_mat = dist_mat, k_loc = k_loc,
                               t_steps = t_steps, alpha_loc = alpha_loc)

    y_anchor <- NULL
    if (isTRUE(use_anchor)) {
        set.seed(seed)
        sds <- apply(X_mat, 2L, sd)
        sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
        X_jit <- X_mat + matrix(rnorm(length(X_mat)), N, P_dim) *
            matrix(0.1 * sds, N, P_dim, byrow = TRUE)
        if (requireNamespace("mclust", quietly = TRUE)) {
            fit_y <- tryCatch(
                mclust::Mclust(X_jit, G = 2:min(max_k, N - 1L), verbose = FALSE),
                error = function(e) NULL
            )
            if (!is.null(fit_y) && !is.null(fit_y$classification))
                y_anchor <- as.integer(fit_y$classification)
        }
        if (is.null(y_anchor))
            y_anchor <- as.integer(kmeans(X_jit, centers = min(3L, N - 1L), nstart = 10L)$cluster)
    }

    if (is.null(candidates)) {
        if (is.null(cache)) {
            cache <- build_defi_cluster_cache(X_mat, max_k = max_k,
                                              stabilized = FALSE, adaptive = FALSE,
                                              seed = seed)
        }
        all_keys <- names(cache$hard_cache)
        if (isTRUE(profile_cov)) {
            k_vals <- as.integer(vapply(strsplit(all_keys, "_"), `[`, character(1), 1L))
            keys <- unname(unlist(tapply(seq_along(all_keys), k_vals, function(ix) {
                all_keys[ix[which.max(cache$icl_cache[all_keys[ix]])]]
            })))
        } else {
            keys <- all_keys
        }
        candidates <- cache$hard_cache[keys]
    }
    if (length(candidates) == 0L)
        stop("No valid candidate partitions available.")
    if (is.null(names(candidates)))
        names(candidates) <- paste0("cand_", seq_along(candidates))

    scores <- vapply(candidates, function(cl) {
        eval_hard_defi_diffusion(dg, cl, P_dim = P_dim, y_anchor = y_anchor)$score
    }, numeric(1))

    best_idx <- which.min(scores)
    best_cls <- as.integer(as.factor(candidates[[best_idx]]))

    list(
        K = length(unique(best_cls)),
        key = names(candidates)[best_idx],
        classification = best_cls,
        score = as.numeric(scores[best_idx]),
        scores = scores,
        diffusion_gram = dg,
        anchor = y_anchor
    )
}
