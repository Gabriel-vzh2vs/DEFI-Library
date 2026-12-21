# ==============================================================================
# streaming.R -- Stream-Soft-DEFI-2-ICL: Bounded-Memory Micro-Clusters,
# Covariance-Corrected RKHS Squared Kernels, O(D) Cauchy-Schwarz Drift
# Monitoring, and Soft-Transport Structural Lifecycle Classification.
#
# Architectural Narrative:
#   §1. Stratified Orthogonal Random Fourier Features (ORF) & D_CS drift monitor
#   §2. Bounded-memory damped micro-cluster ingestion (C99, O(M p) / point)
#   §3. RKHS covariance-corrected Stream-Soft-DEFI-2-ICL model selection
#   §4. Soft-transport structural lifecycle classifier (Birth/Death/Split/Merge)
#   §5. End-to-end chronological stream engine `run_stream_defi()`
# ==============================================================================

# §1. Stratified ORF-RFF Sketch & Dual-Timescale D_CS Drift Monitor ------------

build_orf_omega <- function(p, R = 128L, sigma_base = 1.0, sigma_mult = 0.8,
                            ms_ratio = 0.5, seed = 42L) {
    set.seed(seed)
    s_base <- max(sigma_base * sigma_mult, 1e-9)
    wa <- c(0.5 * (1.0 - ms_ratio), ms_ratio, 0.5 * (1.0 - ms_ratio))
    sa2 <- (s_base * c(0.5, 1.0, 2.0))^2

    pab <- as.numeric(outer(wa, wa))
    sab <- sqrt(as.numeric(outer(sa2, sa2) / outer(sa2, sa2, "+")))

    exact <- pab * R
    counts <- floor(exact)
    rem <- R - sum(counts)
    if (rem > 0L) {
        ord <- order(exact - counts, decreasing = TRUE)
        counts[ord[seq_len(rem)]] <- counts[ord[seq_len(rem)]] + 1L
    }

    Omega <- matrix(0.0, R, p)
    cur <- 1L
    for (s_idx in seq_along(counts)) {
        n_need <- counts[s_idx]
        if (n_need <= 0L)
            next
        inv_s <- 1.0 / sab[s_idx]
        while (n_need > 0L) {
            take <- min(n_need, p)
            G <- matrix(rnorm(p * p), p, p)
            qr_g <- qr(G)
            Q <- qr.Q(qr_g)
            Rmat <- qr.R(qr_g)
            sgn <- ifelse(diag(Rmat) < 0.0, -1.0, 1.0)
            Q <- sweep(Q, 2L, sgn, "*")
            for (i in seq_len(take)) {
                rad <- sqrt(sum(rnorm(p)^2))
                Omega[cur, ] <- (rad * inv_s) * Q[i, ]
                cur <- cur + 1L
            }
            n_need <- n_need - take
        }
    }
    Omega
}

#' Dual-Timescale O(D) Renyi-2 Cauchy-Schwarz Drift Monitor
#'
#' Detects abrupt, gradual, and zero-mean variance/multimodal split shifts in
#' \eqn{O(D)} per observation using stratified Orthogonal Random Features
#' approximating the multiscale \eqn{W^2} RKHS inner product.
#'
#' @param X Chronological data matrix (\eqn{T \times p}).
#' @param R Number of ORF frequency pairs (feature dimension \eqn{D = 2R}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier.
#' @param ms_ratio Middle-scale mixture weight.
#' @param lambda_fast Fast forgetting factor (default \code{0.96}).
#' @param lambda_slow Slow forgetting factor (default \code{0.995}).
#' @param warmup Number of initial warmup observations for baseline calibration.
#' @param z_thresh MAD threshold multiplier for alarms.
#' @param dcs_floor Minimum absolute \eqn{D_{\mathrm{CS}}} floor (bits).
#' @param confirm_len Consecutive steps above threshold required to confirm drift.
#' @param cooldown Minimum steps between consecutive alarms.
#' @param reset_slow Logical; sync slow sketch to fast sketch upon confirmed alarm.
#' @param seed RNG seed for ORF frequencies.
#' @return List with \code{dcs}, \code{mmd2}, \code{H2_fast}, \code{threshold},
#'   \code{alarm}, and \code{alarm_times}.
#' @export
defi_stream_dcs_monitor <- function(X, R = 128L, sigma_mult = 0.8, ms_ratio = 0.5,
                                    lambda_fast = 0.96, lambda_slow = 0.995,
                                    warmup = 120L, z_thresh = 6.0,
                                    dcs_floor = 0.08, confirm_len = 6L,
                                    cooldown = 80L, reset_slow = TRUE, seed = 42L) {
    X <- as.matrix(X)
    storage.mode(X) <- "double"
    n_warm <- min(max(as.integer(warmup), 40L), nrow(X))
    sig_w <- median(dist(X[seq_len(n_warm), , drop = FALSE]))
    if (!is.finite(sig_w) || sig_w <= 1e-8)
        sig_w <- 1.0
    Omega <- build_orf_omega(ncol(X), R = as.integer(R), sigma_base = sig_w,
                             sigma_mult = sigma_mult, ms_ratio = ms_ratio, seed = seed)
    Phi <- .Call(C_eval_orf_features, X, Omega)
    .Call(C_stream_dcs_monitor, Phi, as.double(lambda_fast), as.double(lambda_slow),
          as.integer(min(warmup, floor(nrow(X) / 2L))), as.double(z_thresh),
          as.double(dcs_floor), as.integer(confirm_len), as.integer(cooldown),
          as.logical(reset_slow))
}

# §2. Bounded-Memory Damped Micro-Cluster Coreset Engine -----------------------

#' Ingest a Data Chunk into the Bounded-Memory Micro-Cluster Coreset (C99)
#'
#' Maintains at most \code{M_max} additive Clustering Feature micro-clusters
#' under lazy exponential decay \eqn{\lambda}, returning updated state and
#' per-point novelty scores.
#'
#' @param X_chunk Numeric matrix (\eqn{n \times p}) of arriving observations.
#' @param state Existing micro-cluster state list, or \code{NULL} to initialize.
#' @param lambda Exponential forgetting factor in \eqn{(0, 1]} (default \code{0.994}).
#' @param M_max Maximum number of retained micro-clusters (default \code{120L}).
#' @param shock_factor Multiplicative weight decay shock applied at drift alarms.
#' @return Updated micro-cluster state list with \code{mu}, \code{cov}, \code{w},
#'   \code{w2}, \code{v_iso}, \code{novelty}, and \code{assigned_mc}.
#' @export
defi_stream_ingest <- function(X_chunk, state = NULL, lambda = 0.994,
                               M_max = 120L, shock_factor = 1.0) {
    X_chunk <- as.matrix(X_chunk)
    storage.mode(X_chunk) <- "double"
    .Call(C_mc_ingest_chunk, X_chunk, state, as.double(lambda),
          as.integer(M_max), 2.0, 0.30, 0.16, 0.05, as.double(shock_factor))
}

identify_core_mcs <- function(st, min_w = 1.2) {
    w <- as.numeric(st$w)
    M <- length(w)
    if (M <= 6L)
        return(list(core_idx = seq_len(M), outlier_idx = integer(0)))
    thr <- min(min_w, max(0.5, 0.004 * sum(w)))
    core <- which(w >= thr)
    if (length(core) < 4L)
        core <- order(w, decreasing = TRUE)[seq_len(min(M, 6L))]
    list(core_idx = sort(core), outlier_idx = setdiff(seq_len(M), core))
}

# §3. Covariance-Corrected RKHS Stream-Soft-DEFI-2-ICL Selector ----------------

#' Select K*(t) on a Micro-Cluster Coreset via Stream-Soft-DEFI-2-ICL
#'
#' Builds the exact covariance-corrected RKHS squared kernel
#' \eqn{\overline{\mathbf{W}^{\circ 2}}}, fits weighted macro-GMMs
#' (\code{EII}--\code{VVV}) incorporating exact micro-cluster internal scatter,
#' and selects \eqn{K^*(t)} by minimizing \code{Stream-Soft-DEFI-2-ICL}.
#'
#' @param st Micro-cluster state from \code{\link{defi_stream_ingest}}.
#' @param K_grid Candidate cluster counts (default \code{1:6}).
#' @param cov_types Integer covariance codes (\code{1=EII..6=VVV}).
#' @param sigma_mult Multiscale kernel bandwidth multiplier.
#' @param use_cov_corr Logical; enable exact RKHS covariance correction.
#' @param filter_outliers Logical; exclude low-mass outlier micro-clusters.
#' @param prev_model Optional previous macro-GMM for warm-starting EM.
#' @param n_restarts Number of EM restarts per \eqn{(K, \mathrm{cov})}.
#' @param seed RNG seed.
#' @return List with \code{K_povm}, \code{K_quad}, \code{model_povm},
#'   \code{scores}, \code{N_eff}, \code{sigma_base}, and \code{core_idx}.
#' @export
defi_stream_select_k <- function(st, K_grid = 1:6, cov_types = c(1L, 2L, 4L, 5L, 6L),
                                 sigma_mult = 0.8, use_cov_corr = TRUE,
                                 filter_outliers = TRUE, prev_model = NULL,
                                 n_restarts = 2L, seed = 42L) {
    filt <- if (isTRUE(filter_outliers)) identify_core_mcs(st) else {
        list(core_idx = seq_len(length(st$w)), outlier_idx = integer(0))
    }
    cidx <- filt$core_idx
    mu_c <- st$mu[cidx, , drop = FALSE]
    w_c  <- as.numeric(st$w[cidx])
    w2_c <- as.numeric(st$w2[cidx])
    v_c  <- as.numeric(st$v_iso[cidx])
    cov_c <- st$cov[, , cidx, drop = FALSE]
    M_core <- nrow(mu_c)
    p <- ncol(mu_c)

    sig_base <- .Call(C_weighted_median_dist, mu_c, w_c)
    W2_mc <- .Call(C_build_rkhs_mc_W2, mu_c, v_c, w_c, w2_c,
                   as.double(sig_base), as.double(sigma_mult), 0.5,
                   as.logical(use_cov_corr))
    W1 <- sum(w_c)
    N_eff <- max(2.0, (W1 * W1) / max(sum(w2_c), 1e-15))
    H_glob <- max(0.0, log2((W1 * W1) / max(as.numeric(crossprod(w_c, W2_mc %*% w_c)), 1e-15)))

    K_valid <- K_grid[K_grid >= 1L & K_grid <= max(1L, floor(M_core / 2L))]
    if (length(K_valid) == 0L)
        K_valid <- 1L
    cov_names <- c("EII", "VII", "EEI", "VVI", "EEE", "VVV")
    cov_use <- if (p > 6L && M_core < 60L) setdiff(cov_types, 6L) else cov_types
    if (length(cov_use) == 0L)
        cov_use <- c(1L, 2L, 4L)

    best_by_K <- list()
    rows <- list()
    for (K in K_valid) {
        best_em <- NULL
        best_icl <- -Inf
        best_ct <- cov_use[1L]
        for (ct in cov_use) {
            if (ct == 6L && K > 1L && (M_core / K) < (p + 2L))
                next
            best_r <- NULL
            n_r <- if (K == 1L) 1L else max(1L, as.integer(n_restarts))
            for (r in seq_len(n_r)) {
                ic <- if (r == 1L && K > 1L && !is.null(prev_model) &&
                          nrow(prev_model$means) == K && ncol(prev_model$means) == p) {
                    prev_model$means
                } else {
                    NULL
                }
                fit_r <- .Call(C_weighted_mc_gmm_em, mu_c, cov_c, w_c, w2_c,
                               as.integer(K), as.integer(ct), 70L, 1e-5, ic,
                               1e-4, as.integer(seed + 100L * K + 13L * ct + 7L * r))
                if (is.finite(fit_r$icl) && (is.null(best_r) || fit_r$loglik > best_r$loglik))
                    best_r <- fit_r
            }
            if (!is.null(best_r) && best_r$icl > best_icl) {
                best_icl <- best_r$icl
                best_em <- best_r
                best_ct <- ct
            }
        }
        if (is.null(best_em))
            next
        ev_p <- .Call(C_stream_soft_defi2_icl, W2_mc, best_em$U, w_c, w2_c,
                      1.0, 1.0, -1.0, 0.35, 2L, 1L, 2.0, -1.0, as.double(H_glob))
        ev_q <- .Call(C_stream_soft_defi2_icl, W2_mc, best_em$U, w_c, w2_c,
                      2.0, 1.0, -1.0, 0.35, 2L, 1L, 2.0, -1.0, as.double(H_glob))
        best_em$cov_name <- cov_names[best_ct]
        best_em$K <- K
        best_by_K[[as.character(K)]] <- best_em
        rows[[length(rows) + 1L]] <- data.frame(
            K = K, Model = cov_names[best_ct],
            POVM_Fit = ev_p$fit, Quad_Fit = ev_q$fit,
            Macro_BIC = best_em$bic, Macro_ICL = best_em$icl,
            stringsAsFactors = FALSE
        )
    }

    df_sc <- do.call(rbind, rows)
    K_povm <- as.integer(df_sc$K[which.min(df_sc$POVM_Fit)])
    K_quad <- as.integer(df_sc$K[which.min(df_sc$Quad_Fit)])

    list(
        K_povm = K_povm, K_quad = K_quad,
        model_povm = best_by_K[[as.character(K_povm)]],
        model_quad = best_by_K[[as.character(K_quad)]],
        scores = df_sc, sigma_base = sig_base, N_eff = N_eff,
        H_global = H_glob, M_total = length(st$w), M_core = M_core,
        core_idx = cidx, outlier_idx = filt$outlier_idx
    )
}

# §4. Soft-Transport Structural Transition Classifier --------------------------

#' Classify Cluster Topology Transitions Between Stream Checkpoints
#'
#' Computes the weighted soft transport matrix
#' \eqn{T_{ab} = \sum_m \tilde{w}_m U_{\mathrm{prev}}(m, a) U_{\mathrm{cur}}(m, b)}
#' to classify each checkpoint as \code{"Init"}, \code{"Stationary"},
#' \code{"Gradual_Drift"}, \code{"Abrupt_Shift"}, \code{"Birth"}, \code{"Death"},
#' \code{"Split"}, or \code{"Merge"}.
#'
#' @param prev_model Previous macro-GMM model (or \code{NULL}).
#' @param cur_model Current macro-GMM model.
#' @param mu_core Core micro-cluster centroids (\eqn{M_{\mathrm{core}} \times p}).
#' @param w_core Core micro-cluster weights.
#' @param dcs_recent Peak recent Cauchy-Schwarz drift divergence.
#' @param drift_alarm Logical; whether a drift alarm fired in the interval.
#' @param sigma_scale Current adaptive bandwidth scale.
#' @return List with \code{event}, \code{K_prev}, \code{K_cur}, \code{transport},
#'   and \code{centroid_shift}.
#' @export
classify_stream_transition <- function(prev_model, cur_model, mu_core, w_core,
                                       dcs_recent = 0.0, drift_alarm = FALSE,
                                       sigma_scale = 1.0) {
    if (is.null(prev_model) || is.null(cur_model)) {
        return(list(event = "Init", K_prev = NA_integer_, K_cur = cur_model$K,
                    transport = NULL, centroid_shift = 0.0))
    }
    K_p <- nrow(prev_model$means)
    K_c <- nrow(cur_model$means)
    U_p <- .Call(C_predict_gmm_soft, mu_core, prev_model$pi, prev_model$means, prev_model$covs)
    U_c <- .Call(C_predict_gmm_soft, mu_core, cur_model$pi, cur_model$means, cur_model$covs)

    wn <- w_core / max(sum(w_core), 1e-12)
    T_mat <- crossprod(U_p * wn, U_c)
    rs <- rowSums(T_mat)
    cs <- colSums(T_mat)
    T_row <- sweep(T_mat, 1L, pmax(rs, 1e-12), "/")
    T_col <- sweep(T_mat, 2L, pmax(cs, 1e-12), "/")

    D_all <- as.matrix(dist(rbind(prev_model$means, cur_model$means)))
    D_cr <- D_all[seq_len(K_p), K_p + seq_len(K_c), drop = FALSE]
    shift <- mean(apply(D_cr, 2L, min)) / max(sigma_scale, 1e-6)

    min_mahal <- numeric(K_c)
    for (b in seq_len(K_c)) {
        db <- numeric(K_p)
        for (a in seq_len(K_p)) {
            d <- as.numeric(cur_model$means[b, ] - prev_model$means[a, ])
            invS <- tryCatch(solve(prev_model$covs[, , a] + diag(1e-5, ncol(mu_core))),
                             error = function(e) diag(1.0 / max(sigma_scale^2, 1e-4), ncol(mu_core)))
            db[a] <- sqrt(max(0.0, as.numeric(t(d) %*% invS %*% d)))
        }
        min_mahal[b] <- min(db)
    }

    event <- if (K_c > K_p) {
        if (max(min_mahal) >= 4.2) "Birth"
        else if (any(apply(T_row, 1L, function(r) sum(r >= 0.25) >= 2L))) "Split"
        else "Birth"
    } else if (K_c < K_p) {
        dead <- any(rs < 0.04)
        mrg  <- any(apply(T_col, 2L, function(v) sum(v >= 0.25) >= 2L))
        if (dead && !mrg) "Death"
        else if (mrg && !dead) "Merge"
        else if (max(apply(D_cr, 1L, min)) / max(sigma_scale, 1e-6) > 0.75) "Death"
        else "Merge"
    } else {
        if (isTRUE(drift_alarm) || shift > 0.50) "Abrupt_Shift"
        else if (shift > 0.16 || dcs_recent > 0.10) "Gradual_Drift"
        else "Stationary"
    }

    list(event = event, K_prev = K_p, K_cur = K_c,
         transport = T_mat, centroid_shift = shift)
}

# §5. End-to-End Chronological Stream Engine -----------------------------------

#' Run Stream-Soft-DEFI-2-ICL End-to-End on a Chronological Data Stream
#'
#' Combines the \eqn{O(D)} ORF Cauchy-Schwarz drift monitor, adaptive forgetting
#' shocks, bounded-memory damped micro-cluster coresets, RKHS covariance-corrected
#' \code{Stream-Soft-DEFI-2-ICL}, soft-transport lifecycle classification, and
#' online per-point novelty scoring.
#'
#' @param X Chronological numeric data matrix (\eqn{T \times p}).
#' @param checkpoints Optional integer vector of evaluation timestamps.
#' @param checkpoint_every Evaluation interval when \code{checkpoints = NULL}.
#' @param lambda Exponential forgetting factor (default \code{0.994}).
#' @param M_max Maximum retained micro-clusters (default \code{100L}).
#' @param K_grid Candidate cluster counts (default \code{1:6}).
#' @param enable_drift_shock Logical; apply forgetting shock on confirmed drift alarms.
#' @param shock_factor Weight multiplier applied on confirmed drift alarms.
#' @param dcs_R Number of ORF frequency pairs for drift monitoring.
#' @param seed RNG seed.
#' @return Object of class \code{"defi_stream"} containing \code{checkpoints}
#'   summary table, \code{drift} monitor trace, \code{pred_povm}, \code{novelty},
#'   and \code{final_state}.
#' @export
#' @examples
#' set.seed(9)
#' X1 <- rbind(matrix(rnorm(200, 0, 0.4), 100, 2), matrix(rnorm(200, 3.5, 0.4), 100, 2))
#' X2 <- rbind(X1, matrix(rnorm(200, c(-3.5, 3.5), 0.4), 100, 2, byrow = TRUE))
#' res <- run_stream_defi(X2, checkpoints = c(150L, 300L), M_max = 60L, K_grid = 1:4)
#' res
run_stream_defi <- function(X, checkpoints = NULL, checkpoint_every = 150L,
                            lambda = 0.994, M_max = 100L, K_grid = 1:6,
                            enable_drift_shock = TRUE, shock_factor = 0.30,
                            dcs_R = 96L, seed = 42L) {
    t0 <- proc.time()[["elapsed"]]
    X <- as.matrix(X)
    storage.mode(X) <- "double"
    T_len <- nrow(X)

    if (is.null(checkpoints)) {
        checkpoints <- seq(from = min(as.integer(checkpoint_every), T_len),
                           to = T_len, by = as.integer(checkpoint_every))
        if (tail(checkpoints, 1L) != T_len)
            checkpoints <- c(checkpoints, T_len)
    }
    checkpoints <- sort(unique(as.integer(checkpoints[checkpoints >= 10L & checkpoints <= T_len])))

    drift <- defi_stream_dcs_monitor(X, R = dcs_R, warmup = min(120L, floor(T_len / 3L)),
                                     seed = seed + 777L)
    alarms <- as.integer(drift$alarm_times)

    st <- NULL
    prev_mod <- NULL
    prev_cp <- 0L
    cp_rows <- vector("list", length(checkpoints))
    novelty <- numeric(T_len)
    pred_povm <- integer(T_len)

    for (idx in seq_along(checkpoints)) {
        cp <- checkpoints[idx]
        al_seg <- alarms[alarms > prev_cp & alarms <= cp]
        had_al <- length(al_seg) > 0L

        if (isTRUE(enable_drift_shock) && had_al) {
            cur <- prev_cp
            for (at in al_seg) {
                if (at > cur) {
                    st <- defi_stream_ingest(X[(cur + 1L):at, , drop = FALSE],
                                             state = st, lambda = lambda, M_max = M_max)
                    novelty[(cur + 1L):at] <- st$novelty
                    cur <- at
                }
                if (cur < cp) {
                    st <- defi_stream_ingest(X[(cur + 1L):cp, , drop = FALSE],
                                             state = st, lambda = lambda, M_max = M_max,
                                             shock_factor = shock_factor)
                    novelty[(cur + 1L):cp] <- st$novelty
                    cur <- cp
                    break
                }
            }
            if (cur < cp) {
                st <- defi_stream_ingest(X[(cur + 1L):cp, , drop = FALSE],
                                         state = st, lambda = lambda, M_max = M_max)
                novelty[(cur + 1L):cp] <- st$novelty
            }
        } else {
            st <- defi_stream_ingest(X[(prev_cp + 1L):cp, , drop = FALSE],
                                     state = st, lambda = lambda, M_max = M_max)
            novelty[(prev_cp + 1L):cp] <- st$novelty
        }

        sel <- defi_stream_select_k(st, K_grid = K_grid, prev_model = prev_mod,
                                    seed = seed + 31L * idx)
        dcs_rec <- max(drift$dcs[(prev_cp + 1L):cp])
        tr <- classify_stream_transition(
            prev_mod, sel$model_povm, st$mu[sel$core_idx, , drop = FALSE],
            st$w[sel$core_idx], dcs_recent = dcs_rec, drift_alarm = had_al,
            sigma_scale = sel$sigma_base
        )

        seg_X <- X[(prev_cp + 1L):cp, , drop = FALSE]
        U_seg <- .Call(C_predict_gmm_soft, seg_X, sel$model_povm$pi,
                       sel$model_povm$means, sel$model_povm$covs)
        pred_povm[(prev_cp + 1L):cp] <- max.col(U_seg, ties.method = "first")

        cp_rows[[idx]] <- data.frame(
            t = cp, K_povm = sel$K_povm, K_quad = sel$K_quad,
            Model = sel$model_povm$cov_name, N_eff = sel$N_eff,
            M_core = sel$M_core, Sigma_t = sel$sigma_base,
            D_CS_max = dcs_rec, Drift_Alarm = as.integer(had_al),
            Event = tr$event, stringsAsFactors = FALSE
        )
        prev_mod <- sel$model_povm
        prev_cp <- cp
    }

    structure(list(
        checkpoints = do.call(rbind, cp_rows),
        drift = drift,
        pred_povm = pred_povm,
        novelty = novelty,
        final_state = st,
        runtime_sec = proc.time()[["elapsed"]] - t0
    ), class = "defi_stream")
}

#' @export
print.defi_stream <- function(x, ...) {
    cat(sprintf("Stream-Soft-DEFI-2-ICL (T = %d, M_final = %d, alarms = %d)\n",
                length(x$pred_povm), length(x$final_state$w),
                length(x$drift$alarm_times)))
    print(x$checkpoints, row.names = FALSE)
    invisible(x)
}
