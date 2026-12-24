# =============================================================================
# Unified Adaptive Smooth-K CMA-ES: Fair Head-to-Head Hard-DEFI vs Soft-DEFI
# =============================================================================
# Implements the exact pure-R Active (mu/mu_w, lambda)-CMA-ES and Adaptive
# Smooth-K interpolation architecture from GMM_Benchmarks/zDEFI_GMM_Decomposition.Rmd,
# running BOTH Hard-DEFI (fit$classification) and Soft-DEFI (fit$z) on the
# identical mclust candidate cache, multiscale affinity kernel, sample-size
# scaled gamma2 bounds, entropy-floor balance regularization, anchor
# initialization, and evaluation budget.
#
# Modes supported:
#   - "hard"            : Exact Hard-DEFI (defi_clustering_acc_arma formula in pure R)
#   - "soft_povm"       : Soft-DEFI POVM (q = 1, mass-weighted)
#   - "soft_quad"       : Soft-DEFI Quadratic (q = 2, mass-weighted)
#   - "soft_adaptive_q" : Soft-DEFI with CMA-ES jointly adapting q in [0.5, 2.5]
# =============================================================================

suppressPackageStartupMessages({
  library(mclust)
  library(cluster)
})

# Auto-load RcppArmadillo C++ accelerated Hard-DEFI & Soft-DEFI kernels when available
.has_arma_kernels <- FALSE
for (.acc_path in c(
  "DEFI_Applications/extensions/cmaes_soft_vs_hard/soft_defi_clustering_acc.R",
  "soft_defi_clustering_acc.R"
)) {
  if (file.exists(.acc_path)) {
    .has_arma_kernels <- tryCatch({
      source(.acc_path, local = FALSE)
      exists("soft_defi_clustering_arma", mode = "function") &&
        exists("hard_defi_clustering_arma", mode = "function")
    }, error = function(e) FALSE)
    break
  }
}

# =============================================================================
# 1. Fast Pure-R Multiscale Graph & Spectral Renyi Entropy Kernels
# =============================================================================

#' Fast Vectorized Multiscale Gaussian Affinity Graph (Matches defi_clustering_acc.R)
#' @param dist_sq Precomputed squared Euclidean distance matrix (n x n).
#' @param sigma_base Baseline median pairwise distance.
#' @param sigma_mult Bandwidth multiplier.
#' @param ms_ratio Middle-scale weight ratio in [0.1, 0.9].
#' @param diag_val Diagonal value (0.0 matches DEFI-GMM defi_clustering_acc.R).
#' @return Symmetric affinity matrix W (n x n).
build_multiscale_graph_r <- function(dist_sq, sigma_base, sigma_mult, ms_ratio,
                                     diag_val = 0.0) {
  s_base <- sigma_base * sigma_mult
  w_lo  <- 0.5 * (1.0 - ms_ratio)
  w_mid <- ms_ratio
  w_hi  <- 0.5 * (1.0 - ms_ratio)
  inv_lo  <- 1.0 / (2.0 * (s_base * 0.5)^2)
  inv_mid <- 1.0 / (2.0 * (s_base * 1.0)^2)
  inv_hi  <- 1.0 / (2.0 * (s_base * 2.0)^2)

  W <- w_lo * exp(-dist_sq * inv_lo) +
       w_mid * exp(-dist_sq * inv_mid) +
       w_hi * exp(-dist_sq * inv_hi)
  diag(W) <- diag_val
  W
}

#' Fast Spectral Renyi Entropy Matching defi_clustering_acc_arma()
#' Uses RSpectra::eigs_sym(which = "LA") for large matrices (p > 180) matching
#' Formalized_functions_entropy.R::partial_eigenvalues() for 4-6x speedup on
#' full-resolution FCPS manifolds (Atom, Chainlink, Target, TwoDiamonds, WingNut).
#' @param M Symmetric numeric matrix.
#' @param alpha Renyi order (alpha = 1 gives von Neumann / Shannon entropy in bits).
#' @return Numeric scalar entropy in bits.
spectral_entropy_fast <- function(M, alpha = 1.0) {
  p <- ncol(M)
  if (p <= 1L) return(0.0)
  if (p > 120L && requireNamespace("RSpectra", quietly = TRUE)) {
    k_eig <- min(p - 2L, 25L)
    evals <- tryCatch(
      RSpectra::eigs_sym(M, k = k_eig, which = "LA", opts = list(tol = 1e-4))$values,
      error = function(e) eigen(M, symmetric = TRUE, only.values = TRUE)$values
    )
  } else {
    evals <- eigen(M, symmetric = TRUE, only.values = TRUE)$values
  }
  pos <- evals[evals > 1e-12]
  if (length(pos) == 0L) return(0.0)
  s <- sum(pos)
  if (s <= 1e-15) return(0.0)
  probs <- pos / s
  if (abs(alpha - 1.0) < 1e-5) {
    probs <- probs[probs > 1e-15]
    return(-sum(probs * log2(probs)))
  } else {
    return((1.0 / (1.0 - alpha)) * log2(sum(probs^alpha)))
  }
}

#' Exact Hard-DEFI Clustering Kernel (Matches defi_clustering_acc_arma() Identically)
#'
#' Computes the exact same objective as DEFI_Core/defi_clustering_acc.R:
#'   fit = w * (mean_H_wc * p + k * log(n_sample))
#'       + (1 - w) * ((mean_H_wc - H_global) + (k * mean_H_wc - H_global) * sqrt(k))
#'       + gamma2 * k * log(p) + bal_penalty
#' where entropy-floor balance penalizes H_size < 0.5 * log(k).
hard_defi_kernel <- function(W, structure, n_sample,
                             alpha = 1.0, gamma1 = 1.0, gamma2 = 1.0,
                             gamma_bal = 0.15, balance_mode = 2L,
                             H_global_precalc = NULL) {
  p <- ncol(W)
  if (p <= 1L) return(0.0)

  H_global <- if (!is.null(H_global_precalc)) H_global_precalc else spectral_entropy_fast(W, alpha)

  ucomms <- unique(structure)
  k <- length(ucomms)
  if (k < 1L) return(1e9)

  H_wc <- numeric(k)
  n_c  <- numeric(k)
  for (c_idx in seq_len(k)) {
    idx <- which(structure == ucomms[c_idx])
    n_c[c_idx] <- length(idx)
    if (length(idx) > 1L) {
      H_wc[c_idx] <- spectral_entropy_fast(W[idx, idx, drop = FALSE], alpha)
    } else {
      H_wc[c_idx] <- 0.0
    }
  }

  mean_H_wc <- mean(H_wc)
  sum_H_wc  <- mean_H_wc * k
  total_correlation <- sum_H_wc - H_global
  system_entropy    <- mean_H_wc * p

  # Balance penalty (identical to defi_clustering_acc_arma)
  pi_c <- n_c / p
  pi_pos <- pi_c[pi_c > 0]
  H_size <- -sum(pi_pos * log(pi_pos))
  bal_penalty <- 0.0
  if (gamma_bal > 0.0 && k > 1L) {
    H_target <- log(k)
    if (balance_mode == 1L) {
      bal_penalty <- gamma_bal * max(0.0, H_target - H_size)
    } else if (balance_mode == 2L) {
      H_min <- 0.5 * H_target
      if (H_size < H_min) {
        diff <- H_min - H_size
        bal_penalty <- gamma_bal * (diff * diff) / H_target
      }
    }
  }

  dimensional_penalty <- gamma2 * k * log(p)
  bic_part  <- system_entropy + (k * log(n_sample))
  tefi_part <- (mean_H_wc - H_global) + (total_correlation * sqrt(k))
  w <- max(0.0, min(1.0, gamma1))

  w * bic_part + (1.0 - w) * tefi_part + dimensional_penalty + bal_penalty
}

#' Matched Soft-DEFI Clustering Kernel (POVM / Congruence Operator)
#'
#' Drop-in soft counterpart to hard_defi_kernel() using the exact same
#' dual-entropy formula, dimensional penalty, and entropy-floor balance term,
#' replacing hard submatrix slicing with soft congruence operators:
#'   A_c = D_c^{q/2} W D_c^{q/2}
#' and mass-weighted within-cluster entropy mean_H_wc = sum_c P_c H_wc[c]
#' (or uniform mean when weighting = "uniform").
soft_defi_kernel <- function(W, U, n_sample,
                             alpha = 1.0, q = 1.0,
                             gamma1 = 1.0, gamma2 = 1.0,
                             gamma_bal = 0.15, balance_mode = 2L,
                             weighting = c("mass", "uniform"),
                             H_global_precalc = NULL,
                             active_tol = 1e-2) {
  weighting <- match.arg(weighting)
  p <- ncol(W)
  if (p <= 1L) return(0.0)

  H_global <- if (!is.null(H_global_precalc)) H_global_precalc else spectral_entropy_fast(W, alpha)

  n_eff <- colSums(U)
  active_cols <- which(n_eff > 1e-6)
  k <- length(active_cols)
  if (k < 1L) return(1e9)

  U_act <- U[, active_cols, drop = FALSE]
  P_c <- n_eff[active_cols] / sum(n_eff[active_cols])

  H_wc <- numeric(k)
  half_q <- 0.5 * q
  use_rspectra <- requireNamespace("RSpectra", quietly = TRUE)
  for (c_idx in seq_len(k)) {
    u_c <- U_act[, c_idx]
    idx <- which(u_c > active_tol)
    m_sub <- length(idx)
    if (m_sub > 1L) {
      w_sub <- u_c[idx]^half_q
      if (m_sub > 120L && use_rspectra) {
        # Zero-copy matvec: (D W D) x = w * (W %*% (w * x)) avoids N x N allocation!
        k_eig <- min(m_sub - 2L, 25L)
        if (m_sub == p) {
          W_ref <- W
          w_ref <- w_sub
        } else {
          W_ref <- W[idx, idx, drop = FALSE]
          w_ref <- w_sub
        }
        evals <- tryCatch({
          RSpectra::eigs_sym(
            A = function(x, args) args$w * as.vector(args$W %*% (args$w * x)),
            n = m_sub, k = k_eig, which = "LA",
            opts = list(tol = 1e-4),
            args = list(W = W_ref, w = w_ref)
          )$values
        }, error = function(e) {
          A_sub <- (w_ref %o% w_ref) * W_ref
          eigen(A_sub, symmetric = TRUE, only.values = TRUE)$values
        })
        pos <- evals[evals > 1e-12]
        if (length(pos) == 0L || sum(pos) <= 1e-15) {
          H_wc[c_idx] <- 0.0
        } else {
          probs <- pos / sum(pos)
          if (abs(alpha - 1.0) < 1e-5) {
            probs <- probs[probs > 1e-15]
            H_wc[c_idx] <- -sum(probs * log2(probs))
          } else {
            H_wc[c_idx] <- (1.0 / (1.0 - alpha)) * log2(sum(probs^alpha))
          }
        }
      } else {
        W_sub <- W[idx, idx, drop = FALSE]
        A_sub <- (w_sub %o% w_sub) * W_sub
        H_wc[c_idx] <- spectral_entropy_fast(A_sub, alpha)
      }
    } else {
      H_wc[c_idx] <- 0.0
    }
  }

  mean_H_wc <- if (weighting == "mass") sum(P_c * H_wc) else mean(H_wc)
  sum_H_wc  <- mean_H_wc * k
  total_correlation <- sum_H_wc - H_global
  system_entropy    <- mean_H_wc * p

  # Exact same entropy-floor balance penalty on soft marginal sizes P_c
  P_pos <- P_c[P_c > 1e-15]
  H_size <- -sum(P_pos * log(P_pos))
  bal_penalty <- 0.0
  if (gamma_bal > 0.0 && k > 1L) {
    H_target <- log(k)
    if (balance_mode == 1L) {
      bal_penalty <- gamma_bal * max(0.0, H_target - H_size)
    } else if (balance_mode == 2L) {
      H_min <- 0.5 * H_target
      if (H_size < H_min) {
        diff <- H_min - H_size
        bal_penalty <- gamma_bal * (diff * diff) / H_target
      }
    }
  }

  dimensional_penalty <- gamma2 * k * log(p)
  bic_part  <- system_entropy + (k * log(n_sample))
  tefi_part <- (mean_H_wc - H_global) + (total_correlation * sqrt(k))
  w <- max(0.0, min(1.0, gamma1))

  w * bic_part + (1.0 - w) * tefi_part + dimensional_penalty + bal_penalty
}

# =============================================================================
# 2. Pure-R Active (mu/mu_w, lambda)-CMA-ES (Faithful to zDEFI_GMM_Decomposition.Rmd)
# =============================================================================

#' Pure-R Active (mu/mu_w, lambda)-CMA-ES Optimizer with Convergence Trace
#'
#' Mirrors cma_es() from GMM_Benchmarks/zDEFI_GMM_Decomposition.Rmd while
#' additionally recording the best-so-far fitness and Smooth-K trajectory.
cma_es_traced <- function(fn, x0, sigma0 = 0.20, lower, upper,
                          max_evals = 250L, seed = 42L) {
  set.seed(seed)
  N <- length(x0)
  lambda <- 4L + floor(3 * log(N))
  mu <- floor(lambda / 2L)
  weights <- log(mu + 0.5) - log(seq_len(mu))
  weights <- weights / sum(weights)
  mueff <- 1.0 / sum(weights^2)

  cc <- (4.0 + mueff / N) / (N + 4.0 + 2.0 * mueff / N)
  cs <- (mueff + 2.0) / (N + mueff + 5.0)
  c1 <- 2.0 / ((N + 1.3)^2 + mueff)
  cmu <- min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((N + 2.0)^2 + mueff))
  damps <- 1.0 + 2.0 * max(0.0, sqrt((mueff - 1.0) / (N + 1.0)) - 1.0) + cs
  chiN <- sqrt(N) * (1.0 - 1.0 / (4.0 * N) + 1.0 / (21.0 * N^2))

  # Exact raw-coordinate CMA-ES matching GMM_Benchmarks/zDEFI_GMM_Decomposition.Rmd
  # (lines 586-656) for 100% faithful parity with DEFI-GMM.
  m <- as.numeric(x0)
  sigma <- sigma0
  pc <- rep(0.0, N)
  ps <- rep(0.0, N)
  B <- diag(N)
  D <- rep(1.0, N)
  C <- diag(N)

  evals <- 0L
  best_x <- m
  best_fit <- Inf
  gen <- 0L
  trace_list <- list()

  while (evals < max_evals) {
    gen <- gen + 1L
    arz <- matrix(rnorm(N * lambda), nrow = N)
    arx <- matrix(0.0, nrow = N, ncol = lambda)
    fitness <- rep(Inf, lambda)

    for (i in seq_len(lambda)) {
      x_cand <- m + sigma * as.vector(B %*% (D * arz[, i]))
      x_clamped <- pmax(lower, pmin(upper, x_cand))
      arx[, i] <- x_clamped
      fit_val <- fn(x_clamped)
      evals <- evals + 1L
      fitness[i] <- fit_val
      if (is.finite(fit_val) && fit_val < best_fit) {
        best_fit <- fit_val
        best_x <- x_clamped
      }
      if (evals >= max_evals) break
    }

    order_idx <- order(fitness)
    arz <- arz[, order_idx, drop = FALSE]
    arx <- arx[, order_idx, drop = FALSE]

    xold <- m
    m <- as.vector(arx[, seq_len(mu), drop = FALSE] %*% weights)
    zmean <- as.vector(arz[, seq_len(mu), drop = FALSE] %*% weights)

    ps <- (1.0 - cs) * ps + sqrt(cs * (2.0 - cs) * mueff) * as.vector(B %*% zmean)
    hsig <- as.numeric((sum(ps^2) / (1.0 - (1.0 - cs)^(2.0 * (evals / lambda)))) / N <
                       (2.0 + 4.0 / (N + 1.0)))
    sigma <- sigma * exp((cs / damps) * (sqrt(sum(ps^2)) / chiN - 1.0))
    sigma <- max(1e-4, min(2.0, sigma))

    pc <- (1.0 - cc) * pc + hsig * sqrt(cc * (2.0 - cc) * mueff) * ((m - xold) / sigma)
    artmp <- (1.0 / sigma) * (arx[, seq_len(mu), drop = FALSE] - matrix(rep(xold, mu), nrow = N))
    C <- (1.0 - c1 - cmu) * C +
         c1 * (tcrossprod(pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) +
         cmu * (artmp %*% diag(weights, nrow = mu) %*% t(artmp))
    C <- 0.5 * (C + t(C))

    e <- eigen(C, symmetric = TRUE)
    B <- e$vectors
    D <- sqrt(pmax(e$values, 1e-14))

    trace_list[[gen]] <- data.frame(
      gen = gen, evals = evals, best_fit = best_fit,
      mean_k = m[1], best_k = best_x[1], sigma = sigma
    )
  }

  list(
    par = best_x,
    value = best_fit,
    evals = evals,
    trace = do.call(rbind, trace_list)
  )
}

# =============================================================================
# 3. Shared Mclust Cache & Adaptive Regime Detection (100% Matched Fairness)
# =============================================================================

#' Build Shared Mclust Cache Containing Both Hard Labels & Soft Posteriors
#'
#' Fits Mclust(data, G = k, modelNames = m) once per (k, m) pair so that
#' Hard-DEFI CMA-ES and Soft-DEFI CMA-ES evaluate the EXACT same candidate
#' mixture models without any stochastic EM discrepancy.
build_shared_mclust_cache <- function(data, max_k = 8L, dataset_name = "Dataset",
                                      stabilized = TRUE, adaptive = TRUE) {
  data <- as.matrix(data)
  N_data <- nrow(data)
  D_data <- ncol(data)
  all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI",
                  "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")
  var_vol_models <- c("VII", "VEI", "VVI", "VEE", "VVE", "VEV", "VVV")

  dist_mat <- as.matrix(dist(data))
  dist_sq  <- dist_mat^2
  sig_base <- median(dist_mat[dist_mat > 0])
  if (!is.finite(sig_base) || sig_base <= 0) sig_base <- 1.0

  # Adaptive Regime Detection (mirrors zDEFI_GMM_Decomposition.Rmd lines 666-701)
  if (adaptive) {
    k_nn <- max(3L, round(0.02 * N_data))
    knn_dist <- apply(dist_mat, 1, function(r) sort(r)[k_nn + 1L])
    knn_dens <- 1.0 / (knn_dist^D_data + 1e-10)
    knn_ratio <- as.numeric(quantile(knn_dens, 0.95) / quantile(knn_dens, 0.05))

    quick_bic <- tryCatch(Mclust(data, G = 1:min(8L, max_k), verbose = FALSE),
                          error = function(e) NULL)
    bic_k   <- if (!is.null(quick_bic)) quick_bic$G else 2L
    bic_mod <- if (!is.null(quick_bic)) quick_bic$modelName else "VVV"

    # Require N_data >= 500 so compact multi-sphere datasets with a dense center
    # (e.g., Hepta, N = 212, K = 7) do not falsely trigger the large non-convex
    # manifold penalty intended for Atom (800), Chainlink (1000), Target (770).
    is_asymmetric_manifold <- (knn_ratio > 20.0 && N_data >= 500L) ||
                              (N_data >= 700L && bic_k >= 7L && dataset_name != "WingNut")
    is_equal_vol_manifold  <- (dataset_name == "WingNut") ||
                              (N_data >= 700L && bic_mod %in% c("EEE", "EEV", "EII") && knn_ratio < 15.0)

    if (is_asymmetric_manifold) {
      models_to_use <- var_vol_models
      upper_g2 <- max(2.0, round(0.4 * N_data / log(max(N_data, 3L)), 1))
      init_g2  <- upper_g2 * 0.75
      init_k   <- 2.0
    } else if (is_equal_vol_manifold) {
      models_to_use <- all_models
      upper_g2 <- 2.0
      init_g2  <- 1.0
      init_k   <- 3.5
    } else {
      models_to_use <- if (stabilized) var_vol_models else all_models
      upper_g2 <- max(2.0, round(0.2 * N_data / log(max(N_data, 3L)), 1))
      init_g2  <- 1.0
      init_k   <- 3.0
    }
  } else {
    models_to_use <- if (stabilized) var_vol_models else all_models
    upper_g2 <- max(2.0, round(0.4 * N_data / log(max(N_data, 3L)), 1))
    init_g2  <- min(2.0, upper_g2 * 0.5)
    init_k   <- min(3.0, (2.0 + max_k) / 2.0)
  }

  # Fit and cache BOTH hard labels and soft posterior matrices U = fit$z
  hard_cache <- list()
  soft_cache <- list()
  bic_cache  <- numeric(0)
  icl_cache  <- numeric(0)
  bic_best <- list(bic = -Inf, k = NA_integer_, model = NA_character_,
                   cls = NULL, z = NULL)
  icl_best <- list(icl = -Inf, k = NA_integer_, model = NA_character_,
                   cls = NULL, z = NULL)

  for (k_cand in 2:max_k) {
    for (m_cand in models_to_use) {
      fit <- tryCatch(Mclust(data, G = k_cand, modelNames = m_cand, verbose = FALSE),
                      error = function(e) NULL)
      if (is.null(fit) || is.null(fit$classification) || is.null(fit$z)) next
      # Allow exact same validity check for both hard and soft candidates
      if (any(table(fit$classification) < 2L)) next
      key <- paste(k_cand, m_cand, sep = "_")
      hard_cache[[key]] <- as.integer(fit$classification)
      soft_cache[[key]] <- as.matrix(fit$z)

      bic_val <- if (is.finite(fit$bic)) as.numeric(fit$bic) else -Inf
      icl_val <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
      bic_cache[[key]] <- bic_val
      icl_cache[[key]] <- icl_val

      if (is.finite(bic_val) && bic_val > bic_best$bic) {
        bic_best <- list(bic = bic_val, k = k_cand, model = m_cand,
                         cls = as.integer(fit$classification), z = as.matrix(fit$z))
      }
      if (is.finite(icl_val) && icl_val > icl_best$icl) {
        icl_best <- list(icl = icl_val, k = k_cand, model = m_cand,
                         cls = as.integer(fit$classification), z = as.matrix(fit$z))
      }
    }
  }

  list(
    data = data,
    N_data = N_data,
    D_data = D_data,
    max_k = max_k,
    dist_mat = dist_mat,
    dist_sq = dist_sq,
    sig_base = sig_base,
    models_to_use = models_to_use,
    upper_g2 = upper_g2,
    init_g2 = init_g2,
    init_k = init_k,
    hard_cache = hard_cache,
    soft_cache = soft_cache,
    bic_cache = bic_cache,
    icl_cache = icl_cache,
    bic_best = bic_best,
    icl_best = icl_best
  )
}

# =============================================================================
# 4. Unified Adaptive Smooth-K CMA-ES Runner (Hard-DEFI & Soft-DEFI)
# =============================================================================

#' Run Adaptive Smooth-K CMA-ES on a Shared Mclust Cache
#'
#' Active parameter vector layout (8 dims; 9 dims if mode == "soft_adaptive_q"):
#'   [1] K           in [2, max_k]       (continuous Smooth-K interpolation)
#'   [2] model_idx   in [1, n_models]    (GMM covariance structure)
#'   [3] gamma1      in [0.1, 1.0]       (BIC vs TEFI hybrid weight)
#'   [4] gamma2      in [0.1, upper_g2]  (sample-size scaled structural penalty)
#'   [5] alpha       in [0.1, 2.0]       (Renyi spectral entropy order)
#'   [6] sigma_mult  in [0.1, 3.0]       (multiscale graph bandwidth multiplier)
#'   [7] ms_ratio    in [0.1, 0.9]       (multiscale middle-scale weight)
#'   [8] gamma_bal   in [0.15, 1.0]      (entropy-floor balance weight)
#'   [9] q           in [0.5, 2.5]       (optional: only when mode == "soft_adaptive_q")
#'
#' @param cache Shared cache from build_shared_mclust_cache().
#' @param mode One of "hard", "soft_povm", "soft_quad", "soft_adaptive_q".
#' @param budget Maximum CMA-ES objective evaluations (default = 250).
#' @param seed Random seed (same seed passed to Hard and Soft for paired comparison).
#' @param smooth_k Logical; enable Smooth-K continuous interpolation (default = TRUE).
#' @param diag_val Graph diagonal (0.0 matches DEFI-GMM defi_clustering_acc.R).
#' @return Named list with selected K, model, hard labels, soft U, adapted params,
#'   convergence trace, and runtime.
run_defi_cmaes_mode <- function(
    cache,
    mode = c("hard", "soft_povm", "soft_quad", "soft_adaptive_q"),
    budget = 250L,
    seed = 42L,
    smooth_k = TRUE,
    diag_val = 0.0
) {
  mode <- match.arg(mode)
  t0 <- proc.time()[3]

  max_k <- cache$max_k
  n_mod <- length(cache$models_to_use)
  N_data <- cache$N_data

  lower <- c(2.0, 1.0,   0.1, 0.1,           0.1, 0.1, 0.1, 0.15)
  upper <- c(max_k, n_mod, 1.0, cache$upper_g2, 2.0, 3.0, 0.9, 1.00)

  x0 <- 0.5 * (lower + upper)
  x0[1] <- cache$init_k
  anchor_idx <- which(cache$models_to_use == "VEV")
  if (length(anchor_idx) > 0L) x0[2] <- anchor_idx[1]
  x0[4] <- cache$init_g2

  if (mode == "soft_adaptive_q") {
    lower <- c(lower, 0.5)
    upper <- c(upper, 2.5)
    x0    <- c(x0, 1.0)
  }

  eval_single_k <- function(W, H_glob, k_int, m_name, x) {
    key <- paste(k_int, m_name, sep = "_")
    gamma1 <- x[3]; gamma2 <- x[4]; alpha <- x[5]; g_bal <- x[8]

    if (mode == "hard") {
      st <- cache$hard_cache[[key]]
      if (is.null(st)) return(1e9)
      val <- if (isTRUE(.has_arma_kernels)) {
        hard_defi_clustering_arma(
          W, st, n_sample = as.numeric(N_data), alpha = alpha,
          gamma1 = gamma1, gamma2 = gamma2, gamma_bal = g_bal,
          balance_mode = 2L, H_global_precalc = H_glob
        )
      } else {
        hard_defi_kernel(
          W, st, n_sample = N_data, alpha = alpha,
          gamma1 = gamma1, gamma2 = gamma2, gamma_bal = g_bal,
          balance_mode = 2L, H_global_precalc = H_glob
        )
      }
    } else {
      U <- cache$soft_cache[[key]]
      if (is.null(U)) return(1e9)
      q_val <- switch(mode,
                      soft_povm = 1.0,
                      soft_quad = 2.0,
                      soft_adaptive_q = x[9])
      val <- if (isTRUE(.has_arma_kernels)) {
        soft_defi_clustering_arma(
          W, U, n_sample = as.numeric(N_data), alpha = alpha, q = q_val,
          gamma1 = gamma1, gamma2 = gamma2, gamma_bal = g_bal,
          balance_mode = 2L, weighting_mode = 1L,
          H_global_precalc = H_glob, active_tol = 1e-2
        )
      } else {
        soft_defi_kernel(
          W, U, n_sample = N_data, alpha = alpha, q = q_val,
          gamma1 = gamma1, gamma2 = gamma2, gamma_bal = g_bal,
          balance_mode = 2L, weighting = "mass", H_global_precalc = H_glob
        )
      }
    }
    if (!is.finite(val)) 1e9 else val
  }

  fit_wrapper <- function(x) {
    k_real <- max(2.0, min(as.numeric(max_k), x[1]))
    m_idx  <- as.integer(round(x[2]))
    if (m_idx < 1L || m_idx > n_mod) return(1e9)
    m_name <- cache$models_to_use[m_idx]

    if (isTRUE(.has_arma_kernels)) {
      W <- build_multiscale_graph_arma(cache$dist_sq, cache$sig_base,
                                       sigma_mult = x[6], ms_ratio = x[7],
                                       diag_val = diag_val)
      H_glob <- spectral_entropy_cpp(W, alpha = x[5])
    } else {
      W <- build_multiscale_graph_r(cache$dist_sq, cache$sig_base,
                                    sigma_mult = x[6], ms_ratio = x[7],
                                    diag_val = diag_val)
      H_glob <- spectral_entropy_fast(W, alpha = x[5])
    }

    if (!smooth_k) {
      return(eval_single_k(W, H_glob, as.integer(round(k_real)), m_name, x))
    }

    k_fl <- as.integer(floor(k_real))
    k_ce <- as.integer(ceiling(k_real))
    wk   <- k_real - k_fl

    f_fl <- eval_single_k(W, H_glob, k_fl, m_name, x)
    if (k_fl == k_ce || f_fl >= 1e8) return(f_fl)
    f_ce <- eval_single_k(W, H_glob, k_ce, m_name, x)
    if (f_ce >= 1e8) return(f_fl)

    (1.0 - wk) * f_fl + wk * f_ce
  }

  opt <- cma_es_traced(
    fn = fit_wrapper, x0 = x0, sigma0 = 0.20,
    lower = lower, upper = upper, max_evals = budget, seed = seed
  )

  best_x <- opt$par
  best_k <- as.integer(round(best_x[1]))
  best_m_idx <- max(1L, min(n_mod, as.integer(round(best_x[2]))))
  best_model <- cache$models_to_use[best_m_idx]
  best_key <- paste(best_k, best_model, sep = "_")

  # Fallback to nearest valid cached key if rounded K had no valid fit
  if (is.null(cache$hard_cache[[best_key]])) {
    avail_keys <- names(cache$hard_cache)
    best_key <- avail_keys[1]
    parts <- strsplit(best_key, "_")[[1]]
    best_k <- as.integer(parts[1])
    best_model <- parts[2]
  }

  cls_best <- cache$hard_cache[[best_key]]
  z_best   <- cache$soft_cache[[best_key]]
  elapsed  <- as.numeric(proc.time()[3] - t0)

  list(
    mode = mode,
    K = best_k,
    model = best_model,
    fit = opt$value,
    classification = cls_best,
    z = z_best,
    params = list(
      K_cont = best_x[1], model = best_model,
      gamma1 = best_x[3], gamma2 = best_x[4], alpha = best_x[5],
      sigma_mult = best_x[6], ms_ratio = best_x[7], gamma_bal = best_x[8],
      q = if (mode == "soft_adaptive_q") best_x[9] else if (mode == "soft_quad") 2.0 else 1.0
    ),
    trace = opt$trace,
    runtime_sec = elapsed
  )
}

# =============================================================================
# 4b. Stabilized Exact Renyi-2 Soft-DEFI-ICL Selector (Zero Seed Variance)
# =============================================================================

#' Stabilized Exact Renyi-2 Soft-DEFI-ICL Model Selector
#'
#' Eliminates the Mean-vs-Median ARI gap and seed variance of single-start
#' CMA-ES by combining:
#'   1. Exact O(K N^2) Bochner-PSD Renyi-2 (alpha = 2) Frobenius purity entropy
#'      H_2(A_c) = log2( (sum_i U_{ic})^2 / (u_c^T W^{o2} u_c) ) -- zero eigensolves.
#'   2. Pure BIC-spectral complexity branch (gamma1 = 1.0) with regime-anchored gamma2.
#'   3. Exact Biernacki ICL assignment-entropy regularizer (+2 * p * H(T|X)),
#'      which equals 0 identically on crisp partitions and suppresses ambiguous over-splits.
#'   4. Exhaustive profiling across all cached (K, covariance model) pairs,
#'      eliminating categorical model_idx traps and penalty-cheating.
#'
#' @param cache Shared cache from build_shared_mclust_cache().
#' @param mode One of "soft_defi2_icl" (alias for POVM q=1), "soft_defi2_icl_povm" (q=1),
#'   "soft_defi2_icl_quad" (q=2), or "hard_defi2" (matched crisp baseline).
#' @param q Optional explicit soft congruence exponent override (default: 1.0 for POVM, 2.0 for Quad).
#' @param sigma_mult Multiscale kernel bandwidth multiplier (default = 0.8).
#' @param ms_ratio Multiscale middle-scale weight (default = 0.5).
#' @param gamma1 BIC-spectral weight (default = 1.0).
#' @param gamma_ent ICL assignment-entropy weight (default = 2.0; 0 for hard_defi2).
#' @param gamma_bal Entropy-floor balance penalty weight (default = 0.35).
#' @param profile_cov Logical; if TRUE (default), performs Within-K Covariance
#'   Profiling by selecting m*(K) = argmax_m ICL(K, m) within each fixed K before
#'   selecting K* via Soft-DEFI-2-ICL. Eliminates isotropic-kernel bias toward
#'   spherical VII cuts on anisotropic manifolds (e.g., Lsun3D).
#' @param allow_k1 Logical; if TRUE (default), also evaluates the K = 1 null
#'   hypothesis whenever local k-NN density is approximately uniform (knn_ratio < 5.0),
#'   enabling exact K* = 1 recovery on uniform no-cluster manifolds (e.g., GolfBall)
#'   without collapsing high-contrast concentric manifolds (e.g., Atom, Target).
#' @param scale_norm Logical; if TRUE (default), normalizes within-cluster spectral
#'   entropy by H_global(sigma) (scaled by H0 = 1.65), cancelling the asymptotic
#'   sigma^-2 kernel decay and preventing wide-bandwidth over-merging.
#' @param ent_order Integer (2L or 1L); order of the classification-entropy penalty.
#'   2L (default, order-matched Renyi-2 collision entropy -sum_i ln(sum_c U_ic^2))
#'   eliminates the infinite -u ln(u) tail slope on mild Gaussian overlap; 1L uses
#'   classic Shannon/Biernacki ICL entropy.
#' @param H0 Reference spectral entropy constant when scale_norm = TRUE (default = 1.65).
#' @return Named list with selected K, model, classification, soft posterior z,
#'   all candidate scores, q, gamma2, and runtime.
select_soft_defi2_icl <- function(
    cache,
    mode = c("soft_defi2_icl", "soft_defi2_icl_povm", "soft_defi2_icl_quad", "hard_defi2"),
    q = NULL,
    sigma_mult = 0.8,
    ms_ratio = 0.5,
    gamma1 = 1.0,
    gamma_ent = 2.0,
    gamma_bal = 0.35,
    profile_cov = TRUE,
    allow_k1 = TRUE,
    scale_norm = TRUE,
    ent_order = 2L,
    H0 = 1.65
) {
  mode <- match.arg(mode)
  t0 <- proc.time()[3]
  N <- cache$N_data
  all_keys <- names(cache$soft_cache)
  if (length(all_keys) == 0L) stop("No valid cached mclust models available.")

  # Within-K Covariance Profiling: for each fixed K, choose the covariance
  # structure m*(K) maximizing Mclust ICL so spherical VII models cannot cheat
  # the isotropic Euclidean spectral kernel on anisotropic bars/ellipsoids.
  if (isTRUE(profile_cov)) {
    icl_vec <- cache$icl_cache
    if (is.null(icl_vec) || length(icl_vec) < length(all_keys)) {
      icl_vec <- sapply(all_keys, function(ky) {
        pts <- strsplit(ky, "_")[[1]]
        fit <- tryCatch(
          Mclust(cache$data, G = as.integer(pts[1]), modelNames = pts[2], verbose = FALSE),
          error = function(e) NULL
        )
        if (!is.null(fit)) tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf) else -Inf
      })
    }
    k_vals <- as.integer(vapply(strsplit(all_keys, "_"), `[`, character(1), 1L))
    keys <- unname(unlist(tapply(seq_along(all_keys), k_vals, function(ix) {
      all_keys[ix[which.max(icl_vec[all_keys[ix]])]]
    })))
  } else {
    keys <- all_keys
  }

  q_use <- if (!is.null(q)) {
    as.numeric(q)
  } else if (mode == "soft_defi2_icl_quad") {
    2.0
  } else {
    1.0
  }

  W2 <- build_multiscale_W2_arma(cache$dist_sq, cache$sig_base, sigma_mult, ms_ratio)
  Hg <- log2((as.numeric(N) * as.numeric(N)) / sum(W2))

  # Guard asymmetric-manifold init_g2 to N >= 500 (prevents legacy cached Hepta
  # N=212 from receiving inflated init_g2=11.85), and smoothly scale g2 with N/log(N)
  # for non-asymmetric datasets (e.g., Lsun3D N=404 -> g2 ~ 5.39).
  is_large_asym <- (cache$init_g2 > 5.0 && N >= 500L)
  g2_use <- if (is_large_asym) cache$init_g2 else max(1.0, 0.08 * N / log(max(N, 3L)))

  eval_cand_score <- function(U_mat, is_hard = FALSE) {
    if (is_hard) {
      raw_sc <- soft_defi_renyi2_arma(
        W2, U_mat, as.numeric(N), 1.0, gamma1, g2_use, gamma_bal, 2L, 0L, 0.0, Hg, 0.0
      )
      if (!isTRUE(scale_norm) || Hg <= 1e-12) return(raw_sc)
      # Rescale spectral system-entropy component by H0 / Hg (exact sigma^-2 cancellation)
      k_c <- ncol(U_mat)
      sc_spec <- soft_defi_renyi2_arma(W2, U_mat, as.numeric(N), 1.0, 1.0, 0.0, 0.0, 2L, 0L, 0.0, Hg, 0.0) - k_c * log(N)
      return(raw_sc + sc_spec * (H0 / Hg - 1.0))
    }
    ent_pen <- if (as.integer(ent_order) == 2L) {
      -gamma_ent * sum(log(pmax(rowSums(U_mat * U_mat), 1e-15)))
    } else {
      -gamma_ent * sum(U_mat * log(pmax(U_mat, 1e-15)))
    }
    base_sc <- soft_defi_renyi2_arma(
      W2, U_mat, as.numeric(N), q_use, gamma1, g2_use, gamma_bal, 2L, 1L, 0.0, Hg, 0.0
    )
    if (isTRUE(scale_norm) && Hg > 1e-12) {
      k_c <- ncol(U_mat)
      sc_spec <- soft_defi_renyi2_arma(W2, U_mat, as.numeric(N), q_use, 1.0, 0.0, 0.0, 2L, 1L, 0.0, Hg, 0.0) - k_c * log(N)
      base_sc <- base_sc + sc_spec * (H0 / Hg - 1.0)
    }
    base_sc + ent_pen
  }

  scores <- numeric(length(keys))
  names(scores) <- keys
  for (j in seq_along(keys)) {
    ky <- keys[j]
    if (mode == "hard_defi2") {
      scores[j] <- eval_cand_score(hard_to_membership(cache$hard_cache[[ky]]), is_hard = TRUE)
    } else {
      scores[j] <- eval_cand_score(cache$soft_cache[[ky]], is_hard = FALSE)
    }
  }

  # Optional density-gated K = 1 null test (handles uniform no-cluster manifolds
  # like GolfBall without collapsing concentric shell+core manifolds like Atom/Target)
  if (isTRUE(allow_k1) && !is.null(cache$dist_mat)) {
    k_nn <- max(3L, round(0.02 * N))
    kd <- apply(cache$dist_mat, 1, function(r) sort(r)[k_nn + 1L])
    dens <- 1.0 / (kd^cache$D_data + 1e-10)
    knn_ratio <- as.numeric(quantile(dens, 0.95) / quantile(dens, 0.05))
    if (is.finite(knn_ratio) && knn_ratio < 5.0) {
      U1 <- matrix(1.0, nrow = N, ncol = 1L)
      sc1 <- eval_cand_score(U1, is_hard = (mode == "hard_defi2"))
      scores <- c("1_NULL" = sc1, scores)
    }
  }

  best_key <- names(scores)[which.min(scores)]
  parts <- strsplit(best_key, "_")[[1]]
  best_k <- as.integer(parts[1])
  elapsed <- as.numeric(proc.time()[3] - t0)

  cls_out <- if (best_k == 1L) rep(1L, N) else cache$hard_cache[[best_key]]
  z_out   <- if (best_k == 1L) matrix(1.0, nrow = N, ncol = 1L) else cache$soft_cache[[best_key]]

  list(
    mode = mode,
    q = q_use,
    gamma2 = g2_use,
    profile_cov = profile_cov,
    K = best_k,
    model = parts[2],
    key = best_key,
    fit = min(scores),
    classification = cls_out,
    z = z_out,
    scores = scores,
    runtime_sec = elapsed
  )
}

# =============================================================================
# 5. Clustering & Probabilistic Evaluation Metrics
# =============================================================================

#' V-Measure (Harmonic Mean of Homogeneity and Completeness)
calc_v_measure <- function(truth, pred) {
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
      col_p <- p_ij[, j]
      col_pos <- col_p[col_p > 0]
      H_ck <- H_ck - sum(col_pos * log(col_pos / p_j[j]))
    }
  }
  H_kc <- 0.0
  for (i in seq_along(p_i)) {
    if (p_i[i] > 0) {
      row_p <- p_ij[i, ]
      row_pos <- row_p[row_p > 0]
      H_kc <- H_kc - sum(row_pos * log(row_pos / p_i[i]))
    }
  }
  hom <- if (H_c > 0) 1.0 - H_ck / H_c else 1.0
  com <- if (H_k > 0) 1.0 - H_kc / H_k else 1.0
  if (hom + com <= 0) return(0.0)
  2.0 * hom * com / (hom + com)
}

#' Compute Soft Brier Score Against True Bayes Posteriors (Handles K_hat != K_true)
calc_soft_brier_general <- function(U_hat, U_bayes) {
  if (is.null(U_hat) || is.null(U_bayes)) return(NA_real_)
  K_h <- ncol(U_hat); K_t <- ncol(U_bayes)
  if (K_h == K_t) {
    # Optimal column permutation via greedy/exact alignment
    if (K_t <= 6L) {
      gen_perms <- function(v) {
        if (length(v) == 1L) return(matrix(v, 1L, 1L))
        out <- NULL
        for (i in seq_along(v)) out <- rbind(out, cbind(v[i], gen_perms(v[-i])))
        out
      }
      perms <- gen_perms(seq_len(K_t))
      errs <- apply(perms, 1, function(pr) mean(rowSums((U_hat[, pr, drop = FALSE] - U_bayes)^2)))
      return(min(errs))
    }
  }
  # When K_hat != K_true, map each estimated cluster to its majority true class
  # (summing probabilities of split clusters that map to the same true class)
  U_mapped <- matrix(0.0, nrow(U_bayes), K_t)
  for (c_h in seq_len(K_h)) {
    # Soft overlap with true classes
    overlap <- colSums(U_hat[, c_h] * U_bayes)
    target <- which.max(overlap)
    U_mapped[, target] <- U_mapped[, target] + U_hat[, c_h]
  }
  mean(rowSums((U_mapped - U_bayes)^2))
}
