# ==============================================================================
# tree_methods.R -- AD-Soft-DEFI-2-ICL Decision Trees, Random Forests,
# and Forest Governance (Stratified mtry, B_eff^(2), and Archetype Compression).
#
# Architectural Narrative:
#   §1. Path 2 (Full Build): Local OOB-calibrated AD-Soft-DEFI-2-ICL decision
#       trees (`fit_defi_tree`) and forests (`fit_defi_rf`) using C99 kernels
#       (`C_node_split_bootstrap`, `C_eval_local_defi_split`) with exact
#       Gini <-> Renyi-2 identity, zero cross-validation folds, optional
#       hybrid oblique MP-subspace splits, and root anomaly protection.
#   §2. Path 1 (Forest Governance): Unsupervised DEFI feature modules and
#       inverse-redundancy `mtry` weights (`defi_feature_modules`), exact
#       Breiman-Renyi-2 effective ensemble size (`defi_forest_beff`), and
#       post-hoc functional-deviation forest compression (`compress_forest_defi`).
# ==============================================================================

# §1. Path 2: Local AD-Soft-DEFI-2-ICL Decision Trees & Forests ----------------

find_oblique_mp_split <- function(X, y_num, y_int, is_cls, n_classes, w,
                                  feat_cand, W2_opt, B_boot, min_leaf,
                                  max_rank = 6L, ridge = 0.15, seed = 42L) {
    Xs <- X[, feat_cand, drop = FALSE]
    n <- nrow(Xs)
    m <- ncol(Xs)
    if (m < 2L || n < max(16L, 2L * min_leaf))
        return(list(found = FALSE))

    wn <- w / max(sum(w), 1e-12)
    mu <- as.numeric(crossprod(wn, Xs))
    Xc <- sweep(Xs, 2L, mu, "-")
    sds <- sqrt(pmax(as.numeric(crossprod(wn, Xc^2)), 1e-12))
    Z <- sweep(Xc, 2L, sds, "/")

    sv <- svd(Z * sqrt(wn))
    rk <- max(1L, min(as.integer(max_rank), length(sv$d), sum(sv$d > 1e-6)))
    Vr <- sv$v[, seq_len(rk), drop = FALSE]
    Ur <- Z %*% Vr

    # Ridge-regularized LDA / OLS projection inside the leading MP subspace
    y_tar <- if (is_cls) {
        if (n_classes == 2L) as.numeric(y_int) else as.numeric(y_int - mean(y_int))
    } else {
        y_num - sum(wn * y_num)
    }
    G <- crossprod(Ur * sqrt(wn)) + ridge * diag(rk)
    beta_r <- tryCatch(as.numeric(solve(G, crossprod(Ur, wn * y_tar))),
                       error = function(e) rep(0.0, rk))
    if (sum(beta_r^2) < 1e-12)
        return(list(found = FALSE))
    w_proj_sub <- as.numeric(Vr %*% beta_r) / sds
    w_proj_sub <- w_proj_sub / sqrt(max(sum(w_proj_sub^2), 1e-12))

    proj_full <- numeric(ncol(X))
    proj_full[feat_cand] <- w_proj_sub
    z_1d <- matrix(as.numeric(X %*% proj_full), ncol = 1L)
    storage.mode(z_1d) <- "double"

    sp <- .Call(C_node_split_bootstrap, z_1d, as.double(y_num), as.integer(y_int),
                as.logical(is_cls), as.integer(n_classes), as.double(w), 1L,
                W2_opt, as.integer(B_boot), as.integer(min_leaf), as.integer(seed))
    if (!isTRUE(sp$found))
        return(list(found = FALSE))

    # Effective ridge degrees of freedom in the subspace
    d2 <- sv$d[seq_len(rk)]^2
    df_eff <- max(1.0, sum(d2 / (d2 + ridge)))
    sp$proj_vec <- proj_full
    sp$df_eff <- df_eff
    sp
}

#' Fit a Local `AD-Soft-DEFI-2-ICL` Decision Tree
#'
#' Recursively partitions nodes using an OOB-calibrated local \eqn{K = 1} vs.
#' \eqn{K = 2} \code{AD-Soft-DEFI-2-ICL} split gate without pruning grids or
#' cross-validation folds. Supports both classification (via the exact
#' \eqn{O(n_t C)} Gini \eqn{\leftrightarrow H_2} identity) and regression,
#' optional hybrid oblique MP-subspace splits, and robust anomaly downweighting.
#'
#' @param X Numeric predictor matrix (\eqn{N \times p}).
#' @param y Numeric response vector (regression) or factor/integer labels (classification).
#' @param task \code{"auto"}, \code{"regression"}, or \code{"classification"}.
#' @param mode \code{"povm"} (\eqn{q = 1}), \code{"quad"} (\eqn{q = 2}), or \code{"hard"}.
#' @param B_boot Bootstrap replicates for soft routing \eqn{U^{(j^*)}} and OOB calibration.
#' @param gamma2,gamma_ent,gamma_bal Local DEFI structural, ICL, and balance weights.
#' @param ad_protect Logical; downweight severe regression outliers inside nodes.
#' @param allow_oblique Logical; allow hybrid oblique MP-subspace splits.
#' @param mtry Number of candidate features per node (defaults to \eqn{p}).
#' @param feat_weights Optional feature sampling weights (e.g., from \code{\link{defi_feature_modules}}).
#' @param min_leaf Minimum observations per leaf (default \code{5L}).
#' @param max_depth Maximum tree depth guard (default \code{10L}).
#' @param sigma_mult Multiscale regression target kernel bandwidth multiplier.
#' @param sample_weights Optional observation weights.
#' @param seed RNG seed.
#' @return Object of class \code{"defi_tree"} with \code{root}, \code{nodes}
#'   summary data frame, \code{n_leaves}, and \code{runtime_sec}.
#' @export
#' @examples
#' set.seed(3)
#' X <- matrix(rnorm(300), 100, 3)
#' y <- ifelse(X[, 1] > 0, 2, -2) + rnorm(100, 0, 0.3)
#' tr <- fit_defi_tree(X, y, B_boot = 15L)
#' tr
fit_defi_tree <- function(
    X, y, task = c("auto", "regression", "classification"),
    mode = c("povm", "quad", "hard"), B_boot = 25L,
    gamma2 = 0.5, gamma_ent = 0.10, gamma_bal = 0.35,
    ad_protect = TRUE, allow_oblique = FALSE,
    mtry = NULL, feat_weights = NULL, min_leaf = 5L,
    max_depth = 10L, sigma_mult = 0.8, sample_weights = NULL, seed = 42L
) {
    t0 <- proc.time()[["elapsed"]]
    task <- match.arg(task)
    mode <- match.arg(mode)
    X <- as.matrix(X)
    storage.mode(X) <- "double"
    n <- nrow(X)
    p <- ncol(X)

    is_cls <- if (task == "auto") {
        is.factor(y) || is.character(y) || (is.integer(y) && length(unique(y)) <= 10L)
    } else {
        task == "classification"
    }

    if (is_cls) {
        y_fac <- as.factor(y)
        class_levels <- levels(y_fac)
        n_classes <- length(class_levels)
        y_int <- as.integer(y_fac) - 1L
        y_num <- as.numeric(y_int)
    } else {
        class_levels <- NULL
        n_classes <- 0L
        y_int <- integer(n)
        y_num <- as.numeric(y)
    }

    q_use <- if (mode == "quad") 2.0 else 1.0
    g_ent_use <- if (mode == "hard") 0.0 else gamma_ent
    B_use <- if (mode == "hard") 0L else as.integer(B_boot)
    mtry_use <- if (is.null(mtry)) p else max(1L, min(p, as.integer(mtry)))
    fw <- if (!is.null(feat_weights)) {
        v <- pmax(as.numeric(feat_weights), 1e-8)
        v / sum(v)
    } else {
        NULL
    }
    w_base <- if (is.null(sample_weights)) rep(1.0, n) else as.numeric(sample_weights)

    set.seed(seed)
    node_counter <- 0L
    node_log <- list()
    empty_W2 <- matrix(0.0, 0L, 0L)

    make_leaf <- function(idx, depth, reason, delta_fit_val = NA_real_) {
        node_counter <<- node_counter + 1L
        nid <- node_counter
        wn <- w_base[idx]
        sw <- max(sum(wn), 1e-12)
        if (is_cls) {
            probs <- numeric(n_classes)
            yi <- y_int[idx]
            for (k in seq_len(n_classes))
                probs[k] <- sum(wn[yi == (k - 1L)])
            probs <- probs / sw
            pred <- class_levels[which.max(probs)]
        } else {
            probs <- NULL
            pred <- sum(wn * y_num[idx]) / sw
        }
        node_log[[nid]] <<- data.frame(
            node_id = nid, depth = depth, is_leaf = TRUE, n_node = length(idx),
            split_type = "leaf", split_feat = NA_integer_, split_thresh = NA_real_,
            delta_fit = delta_fit_val, stop_reason = reason, stringsAsFactors = FALSE
        )
        list(node_id = nid, is_leaf = TRUE, depth = depth, n_node = length(idx),
             pred = pred, probs = probs, stop_reason = reason)
    }

    build_node <- function(idx, depth, nseed) {
        n_t <- length(idx)
        wn <- w_base[idx]
        sw <- sum(wn)
        n_eff_t <- if (sum(wn^2) > 1e-18) (sw^2) / sum(wn^2) else 0.0

        if (depth >= max_depth)
            return(make_leaf(idx, depth, "max_depth"))
        if (n_t < 2L * min_leaf || n_eff_t < max(2.0 * min_leaf, 6.0))
            return(make_leaf(idx, depth, "min_leaf"))
        if (is_cls && length(unique(y_int[idx])) <= 1L)
            return(make_leaf(idx, depth, "pure_node"))
        if (!is_cls && sd(y_num[idx]) < 1e-10)
            return(make_leaf(idx, depth, "const_y"))

        X_sub <- X[idx, , drop = FALSE]
        y_ns <- y_num[idx]
        y_is <- y_int[idx]
        wn_eval <- wn
        if (!is_cls && isTRUE(ad_protect) && n_t >= 12L) {
            ym <- median(y_ns)
            ymd <- mad(y_ns, center = ym, constant = 1.4826)
            if (is.finite(ymd) && ymd > 1e-8) {
                zy <- abs(y_ns - ym) / ymd
                if (any(zy > 4.5))
                    wn_eval <- pmax(0.02 * wn, wn * ifelse(zy > 4.5, 1.0 / (1.0 + exp(1.5 * (zy - 5.0))), 1.0))
            }
        }

        W2_opt <- if (is_cls) {
            empty_W2
        } else {
            ky <- .Call(C_build_y_kernel_reg, as.double(y_ns), as.double(sigma_mult), 0.5)
            if (isTRUE(ky$is_const))
                return(make_leaf(idx, depth, "const_y"))
            ky$W2
        }

        feat_cand <- if (mtry_use >= p) {
            seq_len(p)
        } else if (!is.null(fw)) {
            sort(sample.int(p, mtry_use, replace = FALSE, prob = fw))
        } else {
            sort(sample.int(p, mtry_use, replace = FALSE))
        }

        sp_ax <- .Call(C_node_split_bootstrap, X_sub, as.double(y_ns), as.integer(y_is),
                       as.logical(is_cls), as.integer(n_classes), as.double(wn_eval),
                       as.integer(feat_cand), W2_opt, B_use, as.integer(min_leaf),
                       as.integer(nseed))
        ev_ax <- if (isTRUE(sp_ax$found)) {
            .Call(C_eval_local_defi_split, sp_ax$U, as.double(wn_eval), as.logical(is_cls),
                  as.integer(y_is), as.integer(n_classes), W2_opt, as.double(q_use),
                  as.double(gamma2), as.double(g_ent_use), as.double(gamma_bal), 2L,
                  if (mode == "hard") -1e9 else as.double(sp_ax$mean_oob_drop),
                  if (mode == "hard") -1.0 else as.double(sp_ax$hard_drop_full), 1.0)
        } else {
            NULL
        }

        sp <- sp_ax
        ev <- ev_ax
        chosen_type <- "axis"
        if (isTRUE(allow_oblique) && length(feat_cand) >= 2L) {
            sp_ob <- find_oblique_mp_split(X_sub, y_ns, y_is, is_cls, n_classes, wn_eval,
                                           feat_cand, W2_opt, B_use, min_leaf, seed = nseed + 19L)
            if (isTRUE(sp_ob$found)) {
                ev_ob <- .Call(C_eval_local_defi_split, sp_ob$U, as.double(wn_eval),
                               as.logical(is_cls), as.integer(y_is), as.integer(n_classes),
                               W2_opt, as.double(q_use), as.double(gamma2),
                               as.double(g_ent_use), as.double(gamma_bal), 2L,
                               if (mode == "hard") -1e9 else as.double(sp_ob$mean_oob_drop),
                               if (mode == "hard") -1.0 else as.double(sp_ob$hard_drop_full),
                               as.double(sp_ob$df_eff))
                d_ax <- if (!is.null(ev_ax)) ev_ax$delta_fit else Inf
                if (is.finite(ev_ob$delta_fit) && ev_ob$delta_fit < d_ax) {
                    sp <- sp_ob
                    ev <- ev_ob
                    chosen_type <- "oblique_mp"
                }
            }
        }

        if (is.null(ev) || !isTRUE(sp$found))
            return(make_leaf(idx, depth, "no_valid_split"))
        if (!isTRUE(ev$accept))
            return(make_leaf(idx, depth, "defi_gated", delta_fit_val = ev$delta_fit))

        node_counter <<- node_counter + 1L
        nid <- node_counter
        sf_val <- if (chosen_type == "axis") as.integer(sp$feat_col) else NA_integer_
        node_log[[nid]] <<- data.frame(
            node_id = nid, depth = depth, is_leaf = FALSE, n_node = n_t,
            split_type = chosen_type, split_feat = sf_val, split_thresh = sp$thresh,
            delta_fit = ev$delta_fit, stop_reason = "split_accepted",
            stringsAsFactors = FALSE
        )

        left_mask <- sp$full_left == 1L
        ns <- abs(as.integer(nseed)) %% 50000000L
        list(
            node_id = nid, is_leaf = FALSE, depth = depth, n_node = n_t,
            split_type = chosen_type, split_feat = sf_val,
            proj_vec = if (chosen_type == "oblique_mp") sp$proj_vec else NULL,
            split_thresh = sp$thresh,
            left  = build_node(idx[left_mask],  depth + 1L, ns * 31L + 7L),
            right = build_node(idx[!left_mask], depth + 1L, ns * 31L + 13L)
        )
    }

    root <- build_node(seq_len(n), 0L, as.integer(seed))
    df_nodes <- do.call(rbind, node_log)

    structure(list(
        root = root, is_cls = is_cls, class_levels = class_levels,
        n_classes = n_classes, mode = mode, allow_oblique = allow_oblique,
        nodes = df_nodes, n_leaves = sum(df_nodes$is_leaf),
        max_depth_reached = max(df_nodes$depth),
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_tree")
}

#' Predict from a Fitted `defi_tree`
#'
#' @param object A \code{"defi_tree"} object.
#' @param newdata Numeric predictor matrix (\eqn{N_{\mathrm{new}} \times p}).
#' @param type \code{"response"} (class/mean) or \code{"prob"} (class probabilities).
#' @param ... Unused.
#' @return Vector of predictions or matrix of class probabilities.
#' @export
predict.defi_tree <- function(object, newdata, type = c("response", "prob"), ...) {
    type <- match.arg(type)
    X <- as.matrix(newdata)
    n <- nrow(X)

    walk <- function(node, x) {
        while (!isTRUE(node$is_leaf)) {
            val <- if (node$split_type == "oblique_mp") {
                sum(x * node$proj_vec)
            } else {
                x[node$split_feat]
            }
            node <- if (val <= node$split_thresh) node$left else node$right
        }
        node
    }

    if (object$is_cls) {
        P <- matrix(0.0, n, object$n_classes)
        colnames(P) <- object$class_levels
        for (i in seq_len(n))
            P[i, ] <- walk(object$root, X[i, ])$probs
        if (type == "prob") return(P)
        factor(object$class_levels[max.col(P, ties.method = "first")],
               levels = object$class_levels)
    } else {
        out <- numeric(n)
        for (i in seq_len(n))
            out[i] <- walk(object$root, X[i, ])$pred
        out
    }
}

#' @export
print.defi_tree <- function(x, ...) {
    cat(sprintf("AD-Soft-DEFI-2-ICL Tree (%s, mode = %s, leaves = %d, depth = %d)\n",
                if (x$is_cls) "classification" else "regression",
                x$mode, x$n_leaves, x$max_depth_reached))
    invisible(x)
}

#' Fit an `AD-DEFI-RF` Random Forest Ensemble
#'
#' Fits \code{n_trees} bootstrap-bagged \code{\link{fit_defi_tree}} learners,
#' optionally using unsupervised DEFI-stratified feature weights from
#' \code{\link{defi_feature_modules}} and hybrid oblique MP-subspace splits.
#'
#' @param X Numeric predictor matrix (\eqn{N \times p}).
#' @param y Response vector.
#' @param n_trees Number of trees in the forest (default \code{25L}).
#' @param mtry Candidate features per split (defaults to \eqn{\lfloor\sqrt{p}\rfloor}
#'   for classification or \eqn{\lfloor p/3\rfloor} for regression).
#' @param stratified_mtry Logical; weight feature draws inversely by spectral redundancy.
#' @param allow_oblique Logical; enable hybrid oblique MP-subspace splits.
#' @param B_boot Node-level bootstrap replicates for soft routing.
#' @param seed RNG seed.
#' @param ... Additional arguments passed to \code{\link{fit_defi_tree}}.
#' @return Object of class \code{"defi_rf"}.
#' @export
fit_defi_rf <- function(X, y, n_trees = 25L, mtry = NULL, stratified_mtry = FALSE,
                        allow_oblique = FALSE, B_boot = 15L, seed = 42L, ...) {
    t0 <- proc.time()[["elapsed"]]
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    is_cls <- is.factor(y) || is.character(y) || (is.integer(y) && length(unique(y)) <= 10L)
    if (is.null(mtry))
        mtry <- if (is_cls) max(1L, floor(sqrt(p))) else max(1L, floor(p / 3L))

    fw <- if (isTRUE(stratified_mtry) && p >= 3L) {
        defi_feature_modules(X, seed = seed)$feat_weights
    } else {
        NULL
    }

    set.seed(seed)
    trees <- vector("list", n_trees)
    for (b in seq_len(n_trees)) {
        bag <- sample.int(n, n, replace = TRUE)
        trees[[b]] <- fit_defi_tree(
            X[bag, , drop = FALSE], y[bag],
            task = if (is_cls) "classification" else "regression",
            B_boot = B_boot, mtry = mtry, feat_weights = fw,
            allow_oblique = allow_oblique, seed = seed + 1009L * b, ...
        )
    }

    structure(list(
        trees = trees, is_cls = is_cls,
        class_levels = trees[[1L]]$class_levels,
        n_classes = trees[[1L]]$n_classes,
        mean_leaves = mean(vapply(trees, function(tr) tr$n_leaves, numeric(1))),
        feat_weights = fw,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_rf")
}

#' Predict from a Fitted `defi_rf` Ensemble
#'
#' @param object A \code{"defi_rf"} object.
#' @param newdata Numeric predictor matrix.
#' @param type \code{"response"} or \code{"prob"}.
#' @param ... Unused.
#' @return Ensemble predictions or averaged class probability matrix.
#' @export
predict.defi_rf <- function(object, newdata, type = c("response", "prob"), ...) {
    type <- match.arg(type)
    B <- length(object$trees)
    X <- as.matrix(newdata)
    if (object$is_cls) {
        P <- matrix(0.0, nrow(X), object$n_classes)
        for (b in seq_len(B))
            P <- P + predict.defi_tree(object$trees[[b]], X, type = "prob")
        P <- P / B
        colnames(P) <- object$class_levels
        if (type == "prob") return(P)
        factor(object$class_levels[max.col(P, ties.method = "first")],
               levels = object$class_levels)
    } else {
        M <- vapply(object$trees, function(tr) predict.defi_tree(tr, X), numeric(nrow(X)))
        rowMeans(M)
    }
}

#' @export
print.defi_rf <- function(x, ...) {
    cat(sprintf("AD-DEFI-RF Ensemble (%d trees, %s, mean leaves = %.2f)\n",
                length(x$trees), if (x$is_cls) "classification" else "regression",
                x$mean_leaves))
    invisible(x)
}

# §2. Path 1: Forest Governance (Stratified mtry, B_eff^(2), Compression) ------

#' Unsupervised DEFI Feature Modules & Inverse-Redundancy `mtry` Weights
#'
#' Computes robust Spearman-sin correlation \eqn{R_{\mathrm{rob}}}, applies
#' exact Marchenko-Pastur \eqn{m^* = 0} null gating, discovers soft feature
#' modules via \code{Soft-DEFI-2-ICL} on \eqn{R_{\mathrm{rob}}^{\circ 2}}, and
#' returns inverse-redundancy feature sampling weights
#' \eqn{w_j \propto 1 / (R_{\mathrm{rob}}^{\circ 2} \mathbf{1})_j}.
#'
#' @param X Numeric feature matrix (\eqn{N \times p}).
#' @param max_m Maximum candidate module count.
#' @param q Congruence exponent (default \code{1.0}).
#' @param gamma_ent ICL entropy weight.
#' @param seed RNG seed.
#' @return List with \code{m_star}, \code{n_mp_spikes}, \code{d_eff_feat},
#'   \code{feat_weights}, \code{mtry_suggested}, and \code{module_id}.
#' @export
defi_feature_modules <- function(X, max_m = 12L, q = 1.0, gamma_ent = 1.5, seed = 42L) {
    X <- as.matrix(X)
    n <- nrow(X)
    p <- ncol(X)
    R_rob <- defi_robust_cor(X, method = "spearman_sin")
    W2 <- R_rob * R_rob
    storage.mode(W2) <- "double"

    ev <- eigen(R_rob, symmetric = TRUE, only.values = TRUE)$values
    mp_edge <- (1.0 + sqrt(p / max(n - 1.0, 1.0)))^2
    tw_guard <- 1.0 + 0.20 * (1.0 / sqrt(min(n, p)) + 1.0 / sqrt(max(n, p)))^(1.0 / 3.0)
    n_sp <- sum(ev > mp_edge * max(1.05, tw_guard))
    d_eff <- (p * p) / max(sum(W2), 1e-12)

    if (n_sp == 0L || p <= 2L) {
        return(list(m_star = 0L, n_mp_spikes = n_sp, d_eff_feat = d_eff,
                    feat_weights = rep(1.0 / p, p),
                    mtry_suggested = max(1L, floor(sqrt(p))),
                    module_id = rep(1L, p)))
    }

    m_cap <- max(2L, min(as.integer(max_m), p - 1L, max(n_sp + 4L, 6L)))
    fits <- numeric(m_cap)
    cls_list <- vector("list", m_cap)
    for (m in seq_len(m_cap)) {
        sp <- spectral_soft_init(W2, m, sharpness = 3.5, seed = seed + 13L * m)
        ev_m <- .Call(C_soft_defi_renyi2, W2, sp$U, as.double(p), as.double(q),
                      1.0, 0.5, 0.35, 2L, 1L, as.double(gamma_ent), 1L, FALSE,
                      1.65, -1.0, -1.0, -1L, 0.0)
        fits[m] <- ev_m$fit
        cls_list[[m]] <- sp$cluster
    }
    m_star <- which.min(fits)
    w_feat <- 1.0 / pmax(rowSums(W2), 1.0)
    w_feat <- w_feat / sum(w_feat)

    list(m_star = m_star, n_mp_spikes = n_sp, d_eff_feat = d_eff,
         feat_weights = w_feat,
         mtry_suggested = max(2L, min(p, max(round(sqrt(p)), 2L * m_star))),
         module_id = cls_list[[m_star]])
}

#' Exact Breiman-Renyi-2 Effective Ensemble Size \eqn{B_{\mathrm{eff}}^{(2)}}
#'
#' Computes \eqn{B_{\mathrm{eff}}^{(2)} = (\mathrm{Tr}\,R_{\mathrm{trees}})^2 /
#' \|R_{\mathrm{trees}}\|_F^2 = B / (1 + (B - 1)\overline{\rho^2})} from an
#' \eqn{N \times B} matrix of individual tree predictions.
#'
#' @param pred_mat Numeric matrix (\eqn{N \times B}) of tree predictions.
#' @param steps Optional integer vector of prefix ensemble sizes for a saturation curve.
#' @return List with \code{B}, \code{B_eff}, \code{B_eff_asymp}, \code{mean_rho},
#'   \code{mean_rho2}, and optional \code{trajectory} data frame.
#' @export
defi_forest_beff <- function(pred_mat, steps = NULL) {
    pred_mat <- as.matrix(pred_mat)
    B <- ncol(pred_mat)
    sds <- apply(pred_mat, 2L, sd)
    valid <- which(is.finite(sds) & sds > 1e-12)
    R_t <- diag(B)
    if (length(valid) >= 2L) {
        Rv <- suppressWarnings(cor(pred_mat[, valid, drop = FALSE]))
        Rv[!is.finite(Rv)] <- 0.0
        Rv <- 0.5 * (Rv + t(Rv))
        diag(Rv) <- 1.0
        R_t[valid, valid] <- Rv
    }
    R2 <- R_t * R_t
    B_eff <- (B * B) / max(sum(R2), 1e-12)
    m_rho <- if (B > 1L) (sum(R_t) - B) / (B * (B - 1.0)) else 0.0
    m_rho2 <- if (B > 1L) (sum(R2) - B) / (B * (B - 1.0)) else 0.0

    traj <- NULL
    if (!is.null(steps)) {
        steps <- sort(unique(pmin(B, pmax(2L, as.integer(steps)))))
        bv <- vapply(steps, function(b) (b * b) / max(sum(R2[seq_len(b), seq_len(b)]), 1e-12), numeric(1))
        traj <- data.frame(B = steps, B_eff = bv)
    }
    list(B = B, B_eff = B_eff,
         B_eff_asymp = if (m_rho2 > 1e-12) 1.0 / m_rho2 else as.numeric(B),
         mean_rho = m_rho, mean_rho2 = m_rho2, trajectory = traj)
}

#' Post-Hoc Soft-DEFI-2 Forest Compression in Krogh-Vedelsby Deviation Space
#'
#' Clusters \eqn{B} individual tree prediction vectors via \code{Soft-DEFI-2-ICL}
#' on the unit-sphere functional deviation kernel \eqn{D_b = f_b - \bar{f}} and
#' selects \eqn{K} diverse archetype trees with cluster-mass weights.
#'
#' @param pred_mat Numeric matrix (\eqn{N \times B}) of tree predictions on training/OOB data.
#' @param tree_err Optional numeric vector of length \eqn{B} giving per-tree OOB error
#'   (lower is better) to pick the best medoid inside each archetype.
#' @param K_target Optional target compressed forest size (otherwise chosen automatically).
#' @param max_k Maximum candidate archetype count when \code{K_target = NULL}.
#' @param seed RNG seed.
#' @return List with \code{selected_trees}, \code{weights}, \code{K_compressed},
#'   \code{B_eff}, and \code{loo_diversity}.
#' @export
compress_forest_defi <- function(pred_mat, tree_err = NULL, K_target = NULL,
                                 max_k = 20L, seed = 42L) {
    pred_mat <- as.matrix(pred_mat)
    B <- ncol(pred_mat)
    beff <- defi_forest_beff(pred_mat)
    dev <- sweep(pred_mat, 1L, rowMeans(pred_mat), "-")
    dn <- pmax(sqrt(colSums(dev^2)), 1e-12)
    du <- sweep(dev, 2L, dn, "/")
    Cos <- crossprod(du)
    Cos <- 0.5 * (Cos + t(Cos))
    diag(Cos) <- 1.0
    D2 <- 2.0 * (1.0 - Cos)
    D2[D2 < 0.0] <- 0.0
    med_d <- median(sqrt(D2[upper.tri(D2)]))
    if (!is.finite(med_d) || med_d < 1e-8)
        med_d <- 1.0
    W2 <- build_multiscale_W(D2, med_d, sigma_mult = 0.85, diag_val = 1.0,
                             return_squared = TRUE)

    k_grid <- if (!is.null(K_target)) {
        as.integer(min(B, max(2L, K_target)))
    } else {
        seq(min(4L, B), min(as.integer(max_k), B - 1L), by = 2L)
    }

    best_fit <- Inf
    best_U <- NULL
    best_ev <- NULL
    best_K <- k_grid[1L]
    for (kc in k_grid) {
        sp <- spectral_soft_init(W2, kc, sharpness = 4.0, seed = seed + 17L * kc)
        ev <- .Call(C_soft_defi_renyi2, W2, sp$U, as.double(B), 1.0,
                    1.0, 0.5, 0.35, 2L, 1L, 1.5, 1L, FALSE, 1.65,
                    -1.0, -1.0, -1L, 0.0)
        if (ev$fit < best_fit) {
            best_fit <- ev$fit
            best_U <- sp$U
            best_ev <- ev
            best_K <- kc
        }
    }

    cls <- max.col(best_U, ties.method = "first")
    sel <- integer(0)
    wts <- numeric(0)
    for (c_idx in seq_len(best_K)) {
        mem <- which(cls == c_idx)
        if (length(mem) == 0L)
            next
        pick <- if (!is.null(tree_err)) {
            mem[which.min(tree_err[mem])]
        } else {
            mem[which.max(best_U[mem, c_idx])]
        }
        sel <- c(sel, pick)
        wts <- c(wts, sum(best_U[, c_idx]))
    }
    wts <- wts / sum(wts)

    list(selected_trees = sel, weights = wts, K_compressed = length(sel),
         B_eff = beff$B_eff, loo_diversity = best_ev$loo_delta_H2)
}
