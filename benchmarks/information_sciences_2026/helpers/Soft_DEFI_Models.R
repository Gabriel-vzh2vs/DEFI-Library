# =============================================================================
# Soft-DEFI: Soft-Partitioning & Information Bottleneck Extensions of DEFI
# =============================================================================
# Extends the Double Entropy Fit Index (DEFI) from hard partitions
# (Deterministic Information Bottleneck limit, U in {0, 1}^{p x K}) to smooth,
# probabilistic / fuzzy partitions (General Information Bottleneck,
# U in [0, 1]^{p x K}, rowSums(U) = 1).
#
# Core Mathematical Contributions:
#   1. Operator-Theoretic Soft Sub-Operators (POVM / Kraus & Quadratic):
#        R_c(U) = D_c^{q/2} R D_c^{q/2},   D_c = diag(U_{.c})
#      - Preserves symmetry and positive semidefiniteness (congruence transform)
#      - For q = 1, K_c = D_c^{1/2} forms an exact Quantum POVM:
#        sum_c K_c^T K_c = I_p, with Kraus channel E_U(rho) = BC(U) o rho
#      - Reduces IDENTICALLY to Hard-DEFI (to machine precision ~1e-15) when
#        U is crisp (binary) for ALL methods (spectral, laplacian, gaussian),
#        ALL penalties, ALL Renyi orders alpha, and ALL exponents q > 0.
#   2. Closed-Form Hellmann-Feynman Analytic Gradients:
#        d H_alpha(R_c) / d ln(U_{ic}) = q * sum_{m: lam_m > 0} g_m lam_m V_{im}^2
#      - Exact, nonsingular at U_{ic} -> 0, O(1) extra cost beyond eigensolve.
#   3. Boundary Singularity & Phase Transition Resolution:
#      - Identifies the log-singularity cusp at (alpha = 1, q = 1) causing
#        first-order hard/melt transitions, and proves smooth calibrated
#        interior soft partitions for q > 1 (e.g. q = 2) or alpha > 1 (e.g. alpha = 2).
#   4. Soft-DEFI Information Bottleneck (Soft-DEFI-IB) Free Energy & Annealing:
#        F(U; tau) = Soft-DEFI_0(R, U) - tau * p * H(T | X)
#      - Directly optimizes soft membership matrices U via analytic-gradient
#        BFGS / Deterministic Annealing and traces the Information Plane
#        (I(X; T) vs Quantum Holevo Information chi(U; rho)).
#   5. Application Wrappers:
#      - Soft-DEFI GMM & Fuzzy C-Means model selection
#      - Soft-DEFI Cross-Loading Factor/PCA selection
#      - Soft-DEFI Mixed-Membership SBM community recovery
#   6. SVD-Patched Global Adaptive (PPC + Graph-Laplacian) KL-Anchored POVM:
#      - `optimize_adaptive_kl_povm_defi()` refines probabilistic initializations
#        U_0 on the simplex with automatic per-node trust weights
#        eta_i = eta_max * g_PPC * g_Graph * g_loc_i using:
#          (a) Multiscale RBF MMD^2 posterior predictive checking (g_PPC)
#          (b) Positive-degree subgraph V_+ thin-SVD rank-r_+ Ky Fan spectral
#              excess with rank-completeness veto I[r_+ == K] (g_Graph)
#          (c) Local random-walk Laplacian residual with neutral isolated gate
#              g_loc_i = 1 for isolated nodes (d_i <= deg_tol)
# =============================================================================

suppressPackageStartupMessages({
  library(stats)
})

# =============================================================================
# 1. Core Linear Algebra & Probability Helpers
# =============================================================================

#' Row-wise Numerically Stable Softmax
#' @param Z Numeric matrix (p x K) of unconstrained logits.
#' @return Row-stochastic membership matrix U (p x K) with rows summing to 1.
softmax_rows <- function(Z) {
  Z <- as.matrix(Z)
  row_max <- apply(Z, 1, max)
  E <- exp(sweep(Z, 1, row_max, "-"))
  E / rowSums(E)
}

#' Convert a Hard Partition Vector to a Binary Membership Matrix U
#' @param structure Integer or character vector of length p.
#' @return Binary membership matrix U (p x K) with columns ordered by unique labels.
hard_to_membership <- function(structure) {
  labels <- unique(structure)
  idx <- match(structure, labels)
  p <- length(structure)
  K <- length(labels)
  U <- matrix(0.0, nrow = p, ncol = K)
  U[cbind(seq_len(p), idx)] <- 1.0
  colnames(U) <- paste0("C", labels)
  U
}

#' Validate and Normalize a Soft Membership Matrix U
#' @param U Numeric matrix (p x K) of nonnegative memberships.
#' @param normalize Logical; if TRUE, normalize rows to sum to 1.
#' @return Validated row-stochastic matrix U.
validate_membership_matrix <- function(U, normalize = TRUE) {
  if (is.vector(U) || is.factor(U)) {
    return(hard_to_membership(U))
  }
  U <- as.matrix(U)
  storage.mode(U) <- "double"
  if (nrow(U) < 1L || ncol(U) < 1L) {
    stop("`U` must have at least one row and one column.")
  }
  if (anyNA(U) || any(!is.finite(U))) {
    stop("`U` must contain only finite, non-missing values.")
  }
  if (any(U < -1e-12)) {
    stop("`U` must contain nonnegative entries.")
  }
  U[U < 0] <- 0.0
  rs <- rowSums(U)
  if (any(rs <= 0)) {
    stop("Every row of `U` must have strictly positive total membership.")
  }
  if (normalize) {
    U <- U / rs
  } else if (max(abs(rs - 1.0)) > 1e-8) {
    stop("Rows of `U` must sum to 1 when `normalize = FALSE`.")
  }
  U
}

#' Convert Symmetric Matrix to Positive Semidefinite Density Matrix
#' @param S Symmetric numeric matrix.
#' @return PSD matrix with unit trace.
soft_to_density <- function(S) {
  ev <- eigen(S, symmetric = TRUE)
  vals <- pmax(ev$values, 0.0)
  s <- sum(vals)
  if (s <= 1e-15) return(S * 0.0)
  Spos <- ev$vectors %*% diag(vals, nrow = length(vals)) %*% t(ev$vectors)
  Spos / s
}

#' Build Multi-Scale or Dense Gaussian Affinity Graph
#' @param X Data matrix (n x d).
#' @param sigma_mult Bandwidth multiplier relative to median pairwise distance.
#' @param diag_val Diagonal value (1.0 for kernel/correlation, 0.0 for adjacency).
#' @return Symmetric affinity matrix (n x n).
build_soft_affinity_graph <- function(X, sigma_mult = 1.0, diag_val = 1.0) {
  d_mat <- as.matrix(dist(X))
  med_d <- median(d_mat[d_mat > 0])
  if (!is.finite(med_d) || med_d <= 0) med_d <- 1.0
  sigma <- med_d * sigma_mult
  W <- exp(-(d_mat^2) / (2 * sigma^2))
  diag(W) <- diag_val
  W
}

# =============================================================================
# 2. Soft Spectral, Laplacian, and Gaussian Entropy Estimators (+ Gradients)
# =============================================================================

#' Soft Spectral Renyi Entropy and Analytic Log-Membership Gradient
#'
#' Computes H_alpha(to_density(D_c^{q/2} R D_c^{q/2})) and its exact derivative
#' d H_alpha / d ln(u_i) = q * (G_c A_c)_{ii} via the Hellmann-Feynman theorem.
#'
#' @param R Symmetric similarity/correlation matrix (p x p).
#' @param u Nonnegative membership vector of length p for a single cluster.
#' @param alpha Renyi order (alpha = 1 yields von Neumann / Shannon entropy in bits).
#' @param q Membership weighting exponent (q = 1: exact POVM; q = 2: quadratic/FCM).
#' @param compute_grad Logical; whether to compute analytic gradient dH/dln(u).
#' @param eig_tol Threshold below which eigenvalues are treated as zero.
#' @return List with elements `H`, `dH_dlnu` (if requested), `trace_pos`, `eff_rank`.
calc_soft_spectral_renyi <- function(R, u, alpha = 1.0, q = 1.0,
                                     compute_grad = FALSE, eig_tol = 1e-12) {
  p_dim <- nrow(R)
  active <- which(u > 1e-15)
  if (length(active) == 0L) {
    return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim), trace_pos = 0.0, eff_rank = 0.0))
  }

  # Restrict to active support for exact speedup without changing nonzero eigenvalues
  w_act <- u[active]^(q / 2.0)
  R_act <- R[active, active, drop = FALSE]
  A_act <- (w_act %o% w_act) * R_act
  # Enforce exact symmetry against floating-point rounding
  A_act <- 0.5 * (A_act + t(A_act))

  if (length(active) == 1L) {
    val1 <- max(A_act[1, 1], 0.0)
    return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim),
                trace_pos = val1, eff_rank = if (val1 > eig_tol) 1.0 else 0.0))
  }

  ev <- eigen(A_act, symmetric = TRUE, only.values = !compute_grad)
  vals <- ev$values
  pos <- vals > eig_tol
  if (!any(pos)) {
    return(list(H = 0.0, dH_dlnu = rep(0.0, p_dim), trace_pos = 0.0, eff_rank = 0.0))
  }

  lam <- vals[pos]
  S <- sum(lam)
  probs <- lam / S

  if (abs(alpha - 1.0) < 1e-5) {
    H <- -sum(probs * log2(probs))
    if (compute_grad) {
      g <- (-log2(probs) - H) / S
    }
  } else {
    Z_a <- sum(probs^alpha)
    H <- (1.0 / (1.0 - alpha)) * log2(Z_a)
    if (compute_grad) {
      g <- (alpha / ((1.0 - alpha) * S * log(2.0))) * ((probs^(alpha - 1.0)) / Z_a - 1.0)
    }
  }

  dH_dlnu <- NULL
  if (compute_grad) {
    V <- ev$vectors[, pos, drop = FALSE]
    dH_dlnu <- numeric(p_dim)
    # Exact Hellmann-Feynman formula: (G_c A_c)_{ii} = sum_m g_m * lam_m * V_{im}^2
    dH_dlnu[active] <- q * as.vector((V^2) %*% (g * lam))
  }

  list(
    H = H,
    dH_dlnu = dH_dlnu,
    trace_pos = S,
    eff_rank = 2^H
  )
}

#' Soft Laplacian Renyi Entropy
#'
#' Constructs the soft-weighted subgraph W_c = D_c^{q/2} |R_off| D_c^{q/2},
#' computes its unnormalized graph Laplacian L_c = diag(W_c 1) - W_c, and
#' evaluates the Renyi entropy of the normalized positive Laplacian spectrum.
#' Reduces identically to hard-partition calc_laplacian_renyi() when u is binary.
#'
#' @param R Symmetric matrix (p x p).
#' @param u Nonnegative membership vector of length p.
#' @param alpha Renyi order (default = 1).
#' @param q Weighting exponent (default = 1).
#' @return Numeric scalar entropy in bits.
calc_soft_laplacian_renyi <- function(R, u, alpha = 1.0, q = 1.0) {
  active <- which(u > 1e-15)
  if (length(active) < 2L) return(0.0)
  w_act <- u[active]^(q / 2.0)
  W_act <- abs(R[active, active, drop = FALSE])
  diag(W_act) <- 0.0
  W_soft <- (w_act %o% w_act) * W_act
  L_soft <- -W_soft
  diag(L_soft) <- -rowSums(L_soft)
  L_soft <- 0.5 * (L_soft + t(L_soft))
  evals <- eigen(L_soft, symmetric = TRUE, only.values = TRUE)$values
  evals <- evals[evals > 1e-10]
  if (length(evals) == 0L) return(0.0)
  probs <- evals / sum(evals)
  if (abs(alpha - 1.0) < 1e-5) {
    -sum(probs * log2(probs))
  } else {
    (1.0 / (1.0 - alpha)) * log2(sum(probs^alpha))
  }
}

#' Soft Gaussian Spectral Entropy
#'
#' Evaluates 0.5 * sum(log(lambda_pos(D_c^{q/2} R D_c^{q/2}))).
#' Reduces identically to hard-partition calc_gaussian_entropy() when u is binary.
#'
#' @param R Symmetric matrix (p x p).
#' @param u Nonnegative membership vector of length p.
#' @param alpha Unused (retained for signature consistency).
#' @param q Weighting exponent (default = 1).
#' @return Numeric scalar.
calc_soft_gaussian_entropy <- function(R, u, alpha = 1.0, q = 1.0) {
  active <- which(u > 1e-15)
  if (length(active) < 2L) return(0.0)
  w_act <- u[active]^(q / 2.0)
  A_act <- (w_act %o% w_act) * R[active, active, drop = FALSE]
  A_act <- 0.5 * (A_act + t(A_act))
  evals <- eigen(A_act, symmetric = TRUE, only.values = TRUE)$values
  evals <- evals[evals > 1e-10]
  if (length(evals) == 0L) return(0.0)
  0.5 * sum(log(evals))
}

# =============================================================================
# 3. Quantum Holevo Information & Information Bottleneck Diagnostics
# =============================================================================

#' Compute Quantum Holevo Information & IB Diagnostics for a Soft Partition
#'
#' For density matrix rho = to_density(R) and soft partition U (p x K):
#'   - Bhattacharyya / Quantum Fidelity coherence matrix:
#'       G_ij(U) = sum_c sqrt(U_{ic} U_{jc})
#'   - Kraus Pinching Channel output:
#'       E_U(rho) = sum_c K_c rho K_c = G(U) o rho
#'   - Holevo Information:
#'       chi(U; rho) = H_vn(E_U(rho)) - sum_c p_c^{(rho)} H_vn(rho_c) >= 0
#'   - Classical Information Bottleneck rates (in nats and bits):
#'       H(T), H(T|X), I(X; T) = H(T) - H(T|X)
#'
#' @param R Symmetric similarity/correlation matrix (p x p).
#' @param U Row-stochastic soft membership matrix (p x K).
#' @param alpha Renyi order (default = 1 for exact von Neumann Holevo bound).
#' @return Named list of quantum and classical IB diagnostics.
compute_soft_ib_diagnostics <- function(R, U, alpha = 1.0) {
  U <- validate_membership_matrix(U, normalize = TRUE)
  p <- nrow(U)
  K <- ncol(U)

  # Classical IB quantities (nats and bits)
  n_eff <- colSums(U)
  P_c <- n_eff / p
  P_pos <- P_c[P_c > 1e-15]
  H_T_nats <- -sum(P_pos * log(P_pos))
  H_T_bits <- H_T_nats / log(2.0)

  U_pos <- U[U > 1e-15]
  H_T_given_X_nats <- -sum(U_pos * log(U_pos)) / p
  H_T_given_X_bits <- H_T_given_X_nats / log(2.0)

  I_XT_nats <- max(0.0, H_T_nats - H_T_given_X_nats)
  I_XT_bits <- I_XT_nats / log(2.0)

  # Fuzzy Partition Coefficient (Bezdek PC) in [1/K, 1]
  fpc <- mean(rowSums(U^2))
  # Normalized Crispness (0 = uniform, 1 = completely hard)
  crispness <- if (K > 1L) 1.0 - (H_T_given_X_nats / log(K)) else 1.0

  # Quantum POVM / Holevo diagnostics
  rho <- soft_to_density(R)
  H_rho <- calc_soft_spectral_renyi(rho, rep(1.0, p), alpha = alpha, q = 1.0)$H

  # Bhattacharyya coherence matrix G = sqrt(U) %*% t(sqrt(U))
  sqrt_U <- sqrt(U)
  G_bc <- tcrossprod(sqrt_U)
  E_rho <- G_bc * rho
  E_rho <- 0.5 * (E_rho + t(E_rho))
  H_E_rho <- calc_soft_spectral_renyi(E_rho, rep(1.0, p), alpha = alpha, q = 1.0)$H

  # Post-measurement conditional probabilities and entropies
  p_rho_c <- numeric(K)
  H_rho_c <- numeric(K)
  for (c in seq_len(K)) {
    res_c <- calc_soft_spectral_renyi(rho, U[, c], alpha = alpha, q = 1.0)
    p_rho_c[c] <- res_c$trace_pos
    H_rho_c[c] <- res_c$H
  }
  if (sum(p_rho_c) > 1e-15) {
    p_rho_c <- p_rho_c / sum(p_rho_c)
  }
  cond_H_rho <- sum(p_rho_c * H_rho_c)
  holevo_chi <- max(0.0, H_E_rho - cond_H_rho)
  spectral_gain <- H_rho - cond_H_rho
  decoherence_cost <- max(0.0, H_E_rho - H_rho)

  list(
    H_T_nats = H_T_nats,
    H_T_bits = H_T_bits,
    H_T_given_X_nats = H_T_given_X_nats,
    H_T_given_X_bits = H_T_given_X_bits,
    I_XT_nats = I_XT_nats,
    I_XT_bits = I_XT_bits,
    fpc = fpc,
    crispness = crispness,
    K_perplexity = exp(H_T_nats),
    H_rho = H_rho,
    H_E_rho = H_E_rho,
    cond_H_rho = cond_H_rho,
    holevo_chi = holevo_chi,
    spectral_gain = spectral_gain,
    decoherence_cost = decoherence_cost,
    effective_sizes = n_eff,
    cluster_proportions = P_c
  )
}

# =============================================================================
# 4. SoftDefi.index(): Unified Soft-Partition Double Entropy Fit Index
# =============================================================================

#' Soft-Partition Double Entropy Fit Index (Soft-DEFI)
#'
#' Generalizes Defi.index() to arbitrary row-stochastic soft membership matrices
#' U in [0, 1]^{p x K}. Reduces identically to Hard-DEFI when U is crisp (0/1),
#' weighting = "uniform", k_mode = "active", and tau = 0.
#'
#' @param correlation_matrix Symmetric correlation, covariance, or affinity matrix (p x p).
#' @param U Soft membership matrix (p x K) with rowSums(U) = 1, OR a hard partition vector.
#' @param method Entropy estimator: "spectral" (default), "laplacian", or "gaussian".
#' @param alpha Renyi entropy order (default = 1.0; use alpha = 2.0 for smooth POVM).
#' @param q Membership operator exponent (q = 1: exact POVM; q = 2: quadratic/FCM).
#' @param weighting Within-cluster entropy aggregation:
#'   "mass" (recommended for soft partitions: sum_c P_c H_wc_c; smooth as clusters vanish)
#'   or "uniform" (exact Hard-DEFI convention: mean(H_wc)).
#' @param k_mode Effective cluster count definition:
#'   "active" (number of communities with effective size > min_eff_size; exact Hard-DEFI match)
#'   or "perplexity" (exp(H(T)), Hill number of order 1).
#' @param tau Information Bottleneck temperature (tau >= 0). When tau > 0, subtracts
#'   tau * p * H(T|X) (Helmholtz Free Energy). Set tau = 0 for pure evaluation.
#' @param n_sample Effective sample size for BIC complexity penalty (default = p).
#' @param penalty Objective type: "hybrid", "tefi", "bic-structural", "bic", "aic".
#' @param gamma1 Hybrid weight between BIC (1) and TEFI (0) (default = 0.5).
#' @param gamma2 Structural dimensionality penalty weight K * log(p) (default = 0.0).
#' @param gamma_bal Balance penalty weight (default = 0.0).
#' @param balance Balance penalty mode: "none", "uniform", "entropy-floor".
#' @param min_balance_entropy Floor for normalized size entropy H(T)/log(K).
#' @param structural_penalty_all Logical; apply gamma2 and balance penalty to all penalties.
#' @param min_eff_size Threshold below which a cluster is considered empty (default = 1e-6).
#' @param compute_ib Logical; compute full quantum Holevo & IB diagnostics (default = FALSE).
#' @param return_components Logical; return full component breakdown.
#' @param verbose Logical; print fit summary.
#' @return Data frame matching Defi.index() convention (or list if return_components = TRUE).
SoftDefi.index <- function(
    correlation_matrix,
    U,
    method = c("spectral", "laplacian", "gaussian"),
    alpha = 1.0,
    q = 1.0,
    weighting = c("mass", "uniform"),
    k_mode = c("active", "perplexity"),
    tau = 0.0,
    n_sample = NULL,
    penalty = c("hybrid", "tefi", "bic-structural", "bic", "aic"),
    gamma1 = 0.5,
    gamma2 = 0.0,
    gamma_bal = 0.0,
    balance = c("none", "uniform", "entropy-floor"),
    min_balance_entropy = 0.8,
    structural_penalty_all = FALSE,
    min_eff_size = 1e-6,
    compute_ib = FALSE,
    return_components = FALSE,
    verbose = FALSE
) {
  method    <- match.arg(method)
  weighting <- match.arg(weighting)
  k_mode    <- match.arg(k_mode)
  penalty   <- match.arg(penalty)
  balance   <- match.arg(balance)

  R <- as.matrix(correlation_matrix)
  if (nrow(R) != ncol(R)) stop("`correlation_matrix` must be square.")

  # Handle hard vector with potential NAs identically to Formalized_functions_entropy.R
  if (is.vector(U) || is.factor(U)) {
    if (length(U) != ncol(R)) stop("Length of `U` must match nrow(correlation_matrix).")
    if (anyNA(U)) {
      keep <- !is.na(U)
      R <- R[keep, keep, drop = FALSE]
      U <- U[keep]
    }
    if (ncol(R) == 0L) return(list(Fit = NA_real_))
    U <- hard_to_membership(U)
  } else {
    U <- validate_membership_matrix(U, normalize = TRUE)
    if (nrow(U) != ncol(R)) {
      stop("`nrow(U)` must equal `ncol(correlation_matrix)`.")
    }
  }

  p <- ncol(R)
  K_nom <- ncol(U)

  # Effective cluster sizes & marginal proportions
  n_eff <- colSums(U)
  active_cols <- which(n_eff > min_eff_size)
  if (length(active_cols) == 0L) return(list(Fit = NA_real_))

  U_act <- U[, active_cols, drop = FALSE]
  # Re-normalize rows slightly if dropped zero-mass columns had numerical epsilon
  U_act <- U_act / rowSums(U_act)
  n_eff_act <- colSums(U_act)
  P_c <- n_eff_act / sum(n_eff_act)
  K_act <- length(active_cols)

  # Classical IB entropies (nats)
  P_pos <- P_c[P_c > 1e-15]
  H_size <- -sum(P_pos * log(P_pos))
  U_pos <- U_act[U_act > 1e-15]
  H_cond <- -sum(U_pos * log(U_pos)) / p
  I_XT   <- max(0.0, H_size - H_cond)

  K_eff <- if (k_mode == "active") as.numeric(K_act) else exp(H_size)

  # Global entropy
  ones_p <- rep(1.0, p)
  H_global <- switch(
    method,
    spectral  = calc_soft_spectral_renyi(R, ones_p, alpha = alpha, q = 1.0)$H,
    laplacian = calc_soft_laplacian_renyi(R, ones_p, alpha = alpha, q = 1.0),
    gaussian  = calc_soft_gaussian_entropy(R, ones_p, alpha = alpha, q = 1.0)
  )

  # Within-community soft entropies
  H_wc <- vapply(seq_len(K_act), FUN.VALUE = numeric(1), FUN = function(c_idx) {
    u_c <- U_act[, c_idx]
    switch(
      method,
      spectral  = calc_soft_spectral_renyi(R, u_c, alpha = alpha, q = q)$H,
      laplacian = calc_soft_laplacian_renyi(R, u_c, alpha = alpha, q = q),
      gaussian  = calc_soft_gaussian_entropy(R, u_c, alpha = alpha, q = q)
    )
  })

  # Aggregation across communities
  mean_H_wc <- if (weighting == "mass") sum(P_c * H_wc) else mean(H_wc)
  sum_H_wc          <- mean_H_wc * K_eff
  total_correlation <- sum_H_wc - H_global
  system_entropy    <- mean_H_wc * p

  # Balance penalty
  kl_uniform <- max(0.0, log(K_act) - H_size)
  if (balance == "none") {
    balance_kl <- 0.0
  } else if (balance == "uniform") {
    balance_kl <- kl_uniform
  } else if (balance == "entropy-floor") {
    norm_ent <- if (K_act > 1L) H_size / log(K_act) else 1.0
    balance_kl <- max(0.0, min_balance_entropy - norm_ent)^2
  }
  balance_penalty <- gamma_bal * balance_kl

  # Structural dimensionality penalty
  dimensional_penalty <- gamma2 * K_eff * log(p)
  extra_penalty <- dimensional_penalty + balance_penalty

  # Base DEFI objective
  if (is.null(n_sample)) n_sample <- p
  if (penalty == "tefi") {
    fit_base <- (mean_H_wc - H_global) + (total_correlation * sqrt(K_eff))
  } else if (penalty == "bic-structural") {
    fit_base <- system_entropy + (K_eff * log(p))
  } else if (penalty == "bic") {
    fit_base <- system_entropy + (K_eff * log(n_sample))
  } else if (penalty == "aic") {
    fit_base <- system_entropy + (2.0 * K_eff)
  } else if (penalty == "hybrid") {
    bic_part  <- system_entropy + (K_eff * log(n_sample))
    tefi_part <- (mean_H_wc - H_global) + (total_correlation * sqrt(K_eff))
    w <- max(0.0, min(1.0, gamma1))
    fit_base <- w * bic_part + (1.0 - w) * tefi_part
  }

  # Apply structural + IB temperature free-energy term
  fit_defi0 <- if (structural_penalty_all || penalty == "hybrid") {
    fit_base + extra_penalty
  } else {
    fit_base
  }
  ib_entropy_term <- -tau * p * H_cond
  fit_val <- fit_defi0 + ib_entropy_term

  fit_name <- paste0("soft.", method, ".Ren", alpha, ".q", q, ".", penalty)
  res <- data.frame(
    Fit = fit_val,
    Total.Correlation = total_correlation,
    Average.Entropy = mean_H_wc,
    H_Cond = H_cond,
    I_XT = I_XT,
    check.names = FALSE
  )
  names(res)[1] <- fit_name

  ib_diag <- if (compute_ib) compute_soft_ib_diagnostics(R, U_act, alpha = alpha) else NULL

  components <- list(
    fit_total = fit_val,
    fit_defi0 = fit_defi0,
    fit_base = fit_base,
    ib_entropy_term = ib_entropy_term,
    dimensional_penalty = dimensional_penalty,
    balance_penalty = balance_penalty,
    balance_kl = balance_kl,
    cluster_size_entropy = H_size,
    conditional_membership_entropy = H_cond,
    mutual_information_XT = I_XT,
    fpc = mean(rowSums(U_act^2)),
    crispness = if (K_act > 1L) 1.0 - (H_cond / log(K_act)) else 1.0,
    effective_sizes = n_eff_act,
    community_proportions = P_c,
    K_nominal = K_nom,
    K_active = K_act,
    K_effective = K_eff,
    number_variables = p,
    global_entropy = H_global,
    within_community_entropies = H_wc,
    system_entropy = system_entropy,
    total_correlation = total_correlation,
    ib_diagnostics = ib_diag
  )
  attr(res, "SoftDEFI.components") <- components

  if (verbose) {
    cat(sprintf(
      "Soft-DEFI = %.4f (DEFI_0 = %.4f) | K_act = %d (K_eff = %.2f) | H(T|X) = %.3f | I(X;T) = %.3f\n",
      fit_val, fit_defi0, K_act, K_eff, H_cond, I_XT
    ))
  }

  if (return_components) {
    return(list(Fit = res, Components = components))
  }
  res
}

# =============================================================================
# 5. Direct Analytic-Gradient Soft-DEFI-IB Optimizer & Deterministic Annealing
# =============================================================================

#' Evaluate Soft-DEFI-IB Objective and Exact Analytic Gradient w.r.t. Logits Z
#'
#' Minimizes the Helmholtz Free Energy:
#'   F(U; tau) = Soft-DEFI_0(R, U) + gamma_bal_scale * KL(P || Unif) - tau * p * H(T|X)
#' using the closed-form Hellmann-Feynman gradient w.r.t. Z (where U = softmax(Z)).
#'
#' @param Z Logit matrix (p x K).
#' @param R Symmetric similarity/correlation matrix (p x p).
#' @param H_global Precomputed global spectral entropy H_alpha(R).
#' @param alpha Renyi order (default = 1.0).
#' @param q Membership weighting exponent (default = 2.0 for smooth interior optimum).
#' @param weighting "mass" (default, smooth) or "uniform".
#' @param tau IB temperature parameter (tau >= 0).
#' @param gamma1 BIC/TEFI hybrid weight (default = 0.5).
#' @param gamma2 Structural penalty weight (constant for fixed K).
#' @param gamma_bal Balance penalty weight (scaled by p for scale invariance).
#' @param n_sample Sample size for BIC term (default = p).
#' @return List with scalar `value`, vector `grad`, and matrix `U`.
soft_defi_ib_obj_and_grad <- function(
    Z, R, H_global,
    alpha = 1.0, q = 2.0,
    weighting = c("mass", "uniform"),
    tau = 0.3,
    gamma1 = 0.5, gamma2 = 0.0, gamma_bal = 0.5,
    n_sample = NULL
) {
  weighting <- match.arg(weighting)
  p <- nrow(R)
  K <- ncol(Z)
  if (is.null(n_sample)) n_sample <- p

  U <- softmax_rows(Z)
  U_safe <- pmax(U, 1e-15)
  n_c <- colSums(U)
  P_c <- n_c / p
  P_safe <- pmax(P_c, 1e-15)

  H_wc <- numeric(K)
  dH_dlnu <- matrix(0.0, p, K)
  for (c_idx in seq_len(K)) {
    res_c <- calc_soft_spectral_renyi(R, U[, c_idx], alpha = alpha, q = q, compute_grad = TRUE)
    H_wc[c_idx] <- res_c$H
    dH_dlnu[, c_idx] <- res_c$dH_dlnu
  }

  mean_H <- if (weighting == "mass") sum(P_c * H_wc) else mean(H_wc)

  # Coefficient of mean_H in base hybrid DEFI objective
  w <- max(0.0, min(1.0, gamma1))
  c_meanH <- w * p + (1.0 - w) * (1.0 + K * sqrt(K))
  bic_part <- p * mean_H + K * log(n_sample)
  tefi_part <- (mean_H - H_global) + (K * mean_H - H_global) * sqrt(K)
  base_val <- w * bic_part + (1.0 - w) * tefi_part + gamma2 * K * log(p)

  # Balance KL(P || Unif) scaled by p so balance force scales with system entropy
  bal_kl <- max(0.0, log(K) + sum(P_c * log(P_safe)))
  bal_val <- gamma_bal * p * bal_kl

  # IB conditional membership entropy term: -tau * p * H(T|X) = +tau * sum U log U
  H_cond <- -sum(U * log(U_safe)) / p
  ent_val <- -tau * p * H_cond

  val <- base_val + bal_val + ent_val

  # Exact gradient via chain rule through softmax:
  # If dL/dZ_ij = sum_c M_ic * (delta_cj - U_ij) = M_ij - U_ij * sum_c M_ic
  if (weighting == "mass") {
    # d(sum_c P_c H_c)/dZ_ij:
    #   From P_c: (H_c / p) * U_ic * (delta_cj - U_ij)
    #   From H_c: P_c * (dH_c/dlnU_ic) * (delta_cj - U_ij)
    M_meanH <- sweep(U, 2, H_wc / p, `*`) + sweep(dH_dlnu, 2, P_c, `*`)
  } else {
    M_meanH <- dH_dlnu / K
  }

  M_bal <- gamma_bal * sweep(U, 2, log(P_safe) + 1.0, `*`)
  M_ent <- tau * U * (log(U_safe) + 1.0)

  M_tot <- c_meanH * M_meanH + M_bal + M_ent
  grad_Z <- M_tot - U * rowSums(M_tot)

  list(value = val, grad = as.vector(grad_Z), U = U, H_wc = H_wc,
       mean_H = mean_H, H_cond = H_cond, bal_kl = bal_kl)
}

#' Spectral Initialization for Soft-DEFI-IB Logits
#' @param R Symmetric affinity/correlation matrix (p x p).
#' @param K Number of clusters.
#' @param scale Initial logit sharpness.
#' @param seed Optional RNG seed.
#' @return Initial logit matrix Z (p x K).
init_soft_defi_logits <- function(R, K, scale = 0.8, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  p <- nrow(R)
  if (K == 1L) return(matrix(0.0, p, 1L))
  # Normalized affinity eigenvectors (Ng-Jordan-Weiss style)
  W <- pmax(R, 0.0)
  d <- rowSums(W)
  d_inv_sqrt <- ifelse(d > 1e-10, 1.0 / sqrt(d), 0.0)
  S_norm <- (d_inv_sqrt %o% d_inv_sqrt) * W
  S_norm <- 0.5 * (S_norm + t(S_norm))
  eig <- eigen(S_norm, symmetric = TRUE)
  V <- eig$vectors[, seq_len(min(K, p)), drop = FALSE]
  rn <- sqrt(rowSums(V^2))
  V_norm <- V / pmax(rn, 1e-12)

  km <- tryCatch(
    kmeans(V_norm, centers = K, nstart = 20, iter.max = 50),
    error = function(e) list(cluster = sample(seq_len(K), p, replace = TRUE))
  )
  # Soft initialization proportional to negative squared distance to spectral centroids
  centers <- km$centers
  Z <- matrix(0.0, p, K)
  for (c_idx in seq_len(K)) {
    diff_c <- sweep(V_norm, 2, centers[c_idx, ], "-")
    Z[, c_idx] <- -rowSums(diff_c^2)
  }
  # Standardize row spread
  z_sd <- sd(as.vector(Z))
  if (is.finite(z_sd) && z_sd > 1e-8) {
    Z <- (Z / z_sd) * scale
  }
  Z
}

#' Optimize Soft-DEFI-IB Membership Matrix U via Analytic-Gradient BFGS / Annealing
#'
#' Directly discovers a soft partition U in [0, 1]^{p x K} minimizing the
#' Soft-DEFI Information Bottleneck free energy. Supports multi-start and
#' Deterministic Annealing (cooling from high temperature down to `tau`).
#'
#' @param R Symmetric similarity/correlation matrix (p x p).
#' @param K Number of communities.
#' @param tau Target IB temperature (default = 0.25).
#' @param alpha Renyi order (default = 1.0).
#' @param q Operator exponent (default = 2.0 for smooth calibrated soft assignments;
#'   for q = 1.0, recommend alpha = 2.0 to avoid boundary log-singularity).
#' @param weighting "mass" (default) or "uniform".
#' @param gamma1 BIC/TEFI hybrid weight (default = 0.5).
#' @param gamma2 Structural penalty weight (default = 0.0).
#' @param gamma_bal Balance penalty weight (default = 0.25).
#' @param anneal Logical; if TRUE, run Deterministic Annealing schedule down to `tau`.
#' @param anneal_steps Number of temperature steps when `anneal = TRUE`.
#' @param n_starts Number of random/spectral restarts (default = 3).
#' @param maxit Maximum BFGS iterations per stage.
#' @param Z_init Optional initial logit matrix (p x K).
#' @param seed Random seed for reproducibility.
#' @return List containing optimal `U`, `hard_clusters`, `free_energy`, `soft_defi0`,
#'   `ib_diagnostics`, `trajectory` (if annealed), and `convergence`.
optimize_soft_defi_ib <- function(
    R, K,
    tau = 0.25,
    alpha = 1.0,
    q = 2.0,
    weighting = c("mass", "uniform"),
    gamma1 = 0.5,
    gamma2 = 0.0,
    gamma_bal = 0.25,
    anneal = FALSE,
    anneal_steps = 5L,
    n_starts = 3L,
    maxit = 200L,
    Z_init = NULL,
    seed = 42L
) {
  weighting <- match.arg(weighting)
  R <- as.matrix(R)
  p <- nrow(R)

  if (K == 1L) {
    U1 <- matrix(1.0, p, 1L)
    sd_res <- SoftDefi.index(R, U1, method = "spectral", alpha = alpha, q = q,
                             weighting = weighting, tau = tau, gamma1 = gamma1,
                             gamma2 = gamma2, gamma_bal = gamma_bal,
                             balance = if (gamma_bal > 0) "uniform" else "none",
                             compute_ib = TRUE, return_components = TRUE)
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
    eval_cached <- function(z_vec) {
      if (is.null(cache$z) || !identical(z_vec, cache$z)) {
        cache$z <- z_vec
        cache$res <- soft_defi_ib_obj_and_grad(
          matrix(z_vec, p, K), R, H_global,
          alpha = alpha, q = q, weighting = weighting,
          tau = tau_cur, gamma1 = gamma1, gamma2 = gamma2, gamma_bal = gamma_bal
        )
      }
      cache$res
    }
    opt <- optim(
      par = as.vector(Z0),
      fn = function(z) eval_cached(z)$value,
      gr = function(z) eval_cached(z)$grad,
      method = "BFGS",
      control = list(maxit = stage_maxit, reltol = 1e-9)
    )
    list(Z = matrix(opt$par, p, K), value = opt$value, convergence = opt$convergence)
  }

  best_val <- Inf
  best_Z <- NULL
  best_conv <- 1L
  best_traj <- NULL

  set.seed(seed)
  n_runs <- if (!is.null(Z_init)) 1L else max(1L, as.integer(n_starts))

  for (r_idx in seq_len(n_runs)) {
    if (!is.null(Z_init)) {
      Z_cur <- Z_init
    } else if (r_idx == 1L) {
      Z_cur <- init_soft_defi_logits(R, K, scale = 0.8, seed = seed + r_idx)
    } else {
      Z_cur <- init_soft_defi_logits(R, K, scale = 0.5, seed = seed + 100L * r_idx) +
        matrix(rnorm(p * K, 0, 0.35), p, K)
    }

    traj <- NULL
    if (anneal && anneal_steps > 1L) {
      tau_high <- max(tau * 4.0, 1.0)
      tau_sched <- exp(seq(log(tau_high), log(max(tau, 1e-3)), length.out = anneal_steps))
      if (tau == 0) tau_sched[length(tau_sched)] <- 0.0
      traj <- data.frame(
        step = integer(), tau = numeric(), free_energy = numeric(),
        H_cond = numeric(), I_XT = numeric(), holevo_chi = numeric()
      )
      for (st in seq_along(tau_sched)) {
        res_st <- run_stage(Z_cur, tau_sched[st], stage_maxit = max(60L, as.integer(maxit / 2)))
        Z_cur <- res_st$Z
        U_st <- softmax_rows(Z_cur)
        ib_st <- compute_soft_ib_diagnostics(R, U_st, alpha = alpha)
        traj <- rbind(traj, data.frame(
          step = st, tau = tau_sched[st], free_energy = res_st$value,
          H_cond = ib_st$H_T_given_X_nats, I_XT = ib_st$I_XT_nats,
          holevo_chi = ib_st$holevo_chi
        ))
      }
      final_res <- run_stage(Z_cur, tau, stage_maxit = maxit)
    } else {
      final_res <- run_stage(Z_cur, tau, stage_maxit = maxit)
    }

    if (final_res$value < best_val) {
      best_val <- final_res$value
      best_Z <- final_res$Z
      best_conv <- final_res$convergence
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
    U = U_opt,
    Z = best_Z,
    hard_clusters = max.col(U_opt, ties.method = "first"),
    free_energy = best_val,
    soft_defi0 = sd0$Components$fit_defi0,
    ib_diagnostics = ib_diag,
    trajectory = best_traj,
    convergence = best_conv,
    params = list(K = K, tau = tau, alpha = alpha, q = q,
                  weighting = weighting, gamma1 = gamma1,
                  gamma2 = gamma2, gamma_bal = gamma_bal)
  )
}

# =============================================================================
# 6. Application Wrappers: GMM, FCM, Cross-Loading Factor Analysis, MM-SBM
# =============================================================================

#' Soft-DEFI Factor / PCA Dimensionality Selection with Cross-Loadings
#'
#' Unlike hard `defi_pca_select()` which assigns each variable exclusively to
#' its maximum-loading component (`which.max`), `soft_defi_factor_select()`
#' maps rotated loadings Lambda into a continuous soft membership matrix
#'   U_{ic} = |Lambda_{ic}|^r / sum_{c'} |Lambda_{ic'}|^r
#' (communality-proportion memberships when r = 2) and evaluates Soft-DEFI.
#'
#' @param R Feature correlation matrix (p x p).
#' @param max_factors Maximum candidate factor count m.
#' @param r Loading power exponent for soft membership construction (default = 2).
#' @param alpha Renyi order (default = 1.0).
#' @param q Soft-DEFI operator exponent (default = 1.0).
#' @param weighting "mass" (default) or "uniform".
#' @param gamma1 BIC/TEFI hybrid weight (default = 0.5).
#' @param gamma2 Structural dimensionality penalty weight (default = 0.5).
#' @param n_sample Sample size for BIC penalty (default = ncol(R)).
#' @return List with `optimal_m_soft`, `optimal_m_hard`, `results` data frame,
#'   and optimal soft membership matrix `U_opt`.
soft_defi_factor_select <- function(
    R, max_factors = NULL,
    r = 2.0, alpha = 1.0, q = 1.0,
    weighting = "mass",
    gamma1 = 0.5, gamma2 = 0.5,
    n_sample = NULL
) {
  R <- as.matrix(R)
  p <- ncol(R)
  if (is.null(max_factors)) max_factors <- min(8L, p - 1L)
  if (is.null(n_sample)) n_sample <- p

  eig <- eigen(R, symmetric = TRUE)
  evals <- pmax(eig$values, 0.0)
  evecs <- eig$vectors

  res_df <- data.frame(
    m = integer(),
    soft_defi = numeric(),
    hard_defi = numeric(),
    H_cond = numeric(),
    I_XT = numeric(),
    stringsAsFactors = FALSE
  )
  U_list <- list()

  for (m in seq_len(max_factors)) {
    # Scaled principal component loadings: V_m * diag(sqrt(lambda_m))
    L_raw <- sweep(evecs[, seq_len(m), drop = FALSE], 2, sqrt(evals[seq_len(m)]), `*`)
    if (m >= 2L) {
      L_rot <- tryCatch(unclass(varimax(L_raw)$loadings), error = function(e) L_raw)
    } else {
      L_rot <- L_raw
    }
    L_abs <- abs(L_rot)
    # Soft membership proportional to |loading|^r (communality share when r = 2)
    U_m <- (L_abs^r)
    rs <- rowSums(U_m)
    zero_r <- rs <= 1e-12
    if (any(zero_r)) U_m[zero_r, ] <- 1.0 / m
    U_m <- U_m / rowSums(U_m)
    U_list[[m]] <- U_m

    s_hard <- max.col(L_abs, ties.method = "first")

    sd_fit <- SoftDefi.index(
      R, U_m, method = "spectral", alpha = alpha, q = q,
      weighting = weighting, tau = 0.0, n_sample = n_sample,
      penalty = "hybrid", gamma1 = gamma1, gamma2 = gamma2,
      return_components = TRUE
    )
    hd_fit <- SoftDefi.index(
      R, s_hard, method = "spectral", alpha = alpha, q = 1.0,
      weighting = "uniform", tau = 0.0, n_sample = n_sample,
      penalty = "hybrid", gamma1 = gamma1, gamma2 = gamma2,
      return_components = TRUE
    )

    res_df <- rbind(res_df, data.frame(
      m = m,
      soft_defi = sd_fit$Components$fit_total,
      hard_defi = hd_fit$Components$fit_total,
      H_cond = sd_fit$Components$conditional_membership_entropy,
      I_XT = sd_fit$Components$mutual_information_XT,
      stringsAsFactors = FALSE
    ))
  }

  opt_soft <- res_df$m[which.min(res_df$soft_defi)]
  opt_hard <- res_df$m[which.min(res_df$hard_defi)]

  list(
    optimal_m_soft = opt_soft,
    optimal_m_hard = opt_hard,
    results = res_df,
    U_opt = U_list[[opt_soft]],
    U_all = U_list
  )
}

#' Align Columns of Estimated Soft Membership Matrix U_hat to Ground Truth U_true
#'
#' Finds the optimal column permutation minimizing Frobenius distance ||U_hat[, perm] - U_true||_F.
#'
#' @param U_hat Estimated membership matrix (p x K).
#' @param U_true Ground-truth membership matrix (p x K).
#' @return List with aligned `U_aligned`, `perm`, `rmse`, `mae`, `brier_score`, `cor`.
align_soft_memberships <- function(U_hat, U_true) {
  U_hat <- as.matrix(U_hat)
  U_true <- as.matrix(U_true)
  K <- ncol(U_true)
  if (ncol(U_hat) != K) stop("Column counts of U_hat and U_true must match.")

  # Generate all permutations for K <= 7 (exact) or greedy matching for larger K
  if (K <= 7L) {
    gen_perms <- function(v) {
      if (length(v) == 1L) return(matrix(v, 1L, 1L))
      out <- NULL
      for (i in seq_along(v)) {
        sub <- gen_perms(v[-i])
        out <- rbind(out, cbind(v[i], sub))
      }
      out
    }
    perms <- gen_perms(seq_len(K))
    errs <- apply(perms, 1, function(pr) sum((U_hat[, pr, drop = FALSE] - U_true)^2))
    best_perm <- perms[which.min(errs), ]
  } else {
    # Greedy matching
    avail <- seq_len(K)
    best_perm <- integer(K)
    for (c_idx in seq_len(K)) {
      d <- vapply(avail, function(j) sum((U_hat[, j] - U_true[, c_idx])^2), numeric(1))
      pick <- avail[which.min(d)]
      best_perm[c_idx] <- pick
      avail <- setdiff(avail, pick)
    }
  }

  U_al <- U_hat[, best_perm, drop = FALSE]
  diff_m <- U_al - U_true
  list(
    U_aligned = U_al,
    perm = best_perm,
    rmse = sqrt(mean(diff_m^2)),
    mae = mean(abs(diff_m)),
    brier_score = mean(rowSums(diff_m^2)),
    cor = suppressWarnings(cor(as.vector(U_al), as.vector(U_true)))
  )
}

#' Compute Exact Bayes Posterior Probabilities for a Gaussian Mixture
#' @param X Data matrix (n x d).
#' @param means Matrix (K x d) of true component means.
#' @param sds Numeric vector of length K (isotropic SDs) or list of covariance matrices.
#' @param weights Mixing proportions (length K, summing to 1).
#' @return Exact Bayes posterior responsibility matrix (n x K).
compute_gaussian_bayes_posteriors <- function(X, means, sds, weights = NULL) {
  n <- nrow(X)
  d <- ncol(X)
  K <- nrow(means)
  if (is.null(weights)) weights <- rep(1.0 / K, K)

  log_dens <- matrix(0.0, n, K)
  for (c_idx in seq_len(K)) {
    mu <- means[c_idx, ]
    diff_x <- sweep(X, 2, mu, "-")
    if (is.list(sds)) {
      Sig <- sds[[c_idx]]
      Sig_inv <- solve(Sig)
      log_det <- as.numeric(determinant(Sig, logarithm = TRUE)$modulus)
      quad <- rowSums((diff_x %*% Sig_inv) * diff_x)
      log_dens[, c_idx] <- log(weights[c_idx]) - 0.5 * (d * log(2 * pi) + log_det + quad)
    } else {
      sd_c <- sds[c_idx]
      quad <- rowSums(diff_x^2) / (sd_c^2)
      log_dens[, c_idx] <- log(weights[c_idx]) - 0.5 * (d * log(2 * pi * sd_c^2) + quad)
    }
  }
  softmax_rows(log_dens)
}

#' Xie-Beni Fuzzy Validity Index (for FCM Benchmarking)
#' @param X Data matrix (n x d).
#' @param U Soft membership matrix (n x K).
#' @param centers Cluster centers (K x d).
#' @param m Fuzzifier exponent (default = 2).
#' @return Scalar Xie-Beni index (lower is better).
calc_xie_beni <- function(X, U, centers, m = 2.0) {
  n <- nrow(X)
  K <- nrow(centers)
  if (K < 2L) return(Inf)
  num <- 0.0
  for (c_idx in seq_len(K)) {
    d2 <- rowSums(sweep(X, 2, centers[c_idx, ], "-")^2)
    num <- num + sum((U[, c_idx]^m) * d2)
  }
  c_dist2 <- as.matrix(dist(centers))^2
  diag(c_dist2) <- Inf
  min_sep <- min(c_dist2)
  if (min_sep <= 1e-12) return(Inf)
  num / (n * min_sep)
}

# =============================================================================
# 7. SVD-Patched Global Adaptive (PPC + Graph-Laplacian) KL-Anchored POVM DEFI
# =============================================================================

#' Build Strictly PSD Self-Tuning k-NN Diffusion Affinity Matrix W
#'
#' Constructs a local-density-adapted symmetric k-NN affinity matrix A, normalizes
#' P = D_A^{-1/2} A D_A^{-1/2}, squares it to K = P^2 (strictly PSD), and scales
#' to unit diagonal W_{ij} = K_{ij} / sqrt(K_{ii} K_{jj}). Includes a positive
#' scale floor so exact duplicate clusters (>= k_loc identical points) never
#' produce 0/0 NaNs.
#'
#' @param X Optional data matrix (n x d); ignored if `dist_mat` is supplied.
#' @param k_loc Local neighborhood scale index (default = 10L).
#' @param dist_mat Optional precomputed pairwise Euclidean distance matrix (n x n).
#' @return Symmetric strictly PSD affinity matrix W (n x n) with unit diagonal.
build_self_tuning_diffusion_W <- function(X = NULL, k_loc = 10L, dist_mat = NULL) {
  if (is.null(dist_mat)) {
    if (is.null(X)) stop("Either `X` or `dist_mat` must be provided.")
    dist_mat <- as.matrix(dist(as.matrix(X)))
  } else {
    dist_mat <- as.matrix(dist_mat)
  }
  N <- nrow(dist_mat)
  if (N <= 1L) return(matrix(1.0, N, N))
  k_use <- max(1L, min(as.integer(k_loc), N - 1L))
  pos_d <- dist_mat[dist_mat > 0]
  sig_floor <- if (length(pos_d) > 0L) 1e-6 * median(pos_d) else 1e-6
  sig_i <- pmax(apply(dist_mat, 1, function(r) sort(r)[min(N, k_use + 1L)]), sig_floor)
  A <- exp(-(dist_mat^2) / (2.0 * outer(sig_i, sig_i)))
  mask <- matrix(0.0, N, N)
  k_nb <- min(N - 1L, 2L * k_use)
  for (i in seq_len(N)) mask[i, order(dist_mat[i, ])[seq_len(k_nb + 1L)]] <- 1.0
  A <- A * ((mask + t(mask)) > 0)
  d <- sqrt(pmax(rowSums(A), 1e-12))
  P <- A / outer(d, d)
  Kmat <- P %*% P
  dg <- sqrt(pmax(diag(Kmat), 1e-12))
  W <- Kmat / outer(dg, dg)
  W <- 0.5 * (W + t(W))
  diag(W) <- 1.0
  W
}

#' Unbiased Multiscale Characteristic RBF MMD^2 Between Two Sample Matrices
#'
#' @param A Numeric matrix (n x d).
#' @param B Numeric matrix (m x d).
#' @param sigmas Positive numeric vector of RBF bandwidths.
#' @param precomp_yy Optional precomputed E[k(B, B')] term to avoid recomputation
#'   across parametric-bootstrap draws against the same reference sample B.
#' @return Scalar unbiased multiscale MMD^2 estimate.
calc_multiscale_rbf_mmd2 <- function(A, B, sigmas, precomp_yy = NULL) {
  A <- as.matrix(A); B <- as.matrix(B)
  n <- nrow(A); m <- nrow(B); ns <- length(sigmas)
  aa <- rowSums(A * A); bb <- rowSums(B * B)
  Dxx <- matrix(pmax(0.0, outer(aa, aa, "+") - 2.0 * tcrossprod(A)), n, n)
  Dxy <- matrix(pmax(0.0, outer(aa, bb, "+") - 2.0 * tcrossprod(A, B)), n, m)
  Kxx <- matrix(0.0, n, n); Kxy <- matrix(0.0, n, m)
  for (s in sigmas) {
    c2 <- 1.0 / (2.0 * s * s)
    Kxx <- Kxx + exp(-Dxx * c2)
    Kxy <- Kxy + exp(-Dxy * c2)
  }
  Kxx <- Kxx / ns; Kxy <- Kxy / ns
  diag(Kxx) <- 0.0
  term_xx <- sum(Kxx) / (n * (n - 1.0))
  term_xy <- mean(Kxy)

  if (is.null(precomp_yy)) {
    Dyy <- matrix(pmax(0.0, outer(bb, bb, "+") - 2.0 * tcrossprod(B)), m, m)
    Kyy <- matrix(0.0, m, m)
    for (s in sigmas) Kyy <- Kyy + exp(-Dyy / (2.0 * s * s))
    Kyy <- Kyy / ns; diag(Kyy) <- 0.0
    term_yy <- sum(Kyy) / (m * (m - 1.0))
  } else {
    term_yy <- precomp_yy
  }
  term_xx + term_yy - 2.0 * term_xy
}

#' Sample Synthetic Observations from a Fitted Gaussian Mixture
#'
#' Accepts either an `mclust::Mclust` object or a list with `pro` (length K),
#' `mean` (d x K matrix), and `sigma` (d x d x K array).
#'
#' @param gmm_fit Fitted `Mclust` object or parameter list.
#' @param n_sim Number of synthetic samples to draw.
#' @return Numeric matrix (n_sim x d).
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
  pro <- pmax(pro, 0.0); pro <- pro / sum(pro)
  z <- sample.int(K, n_sim, replace = TRUE, prob = pro)
  Y <- matrix(0.0, n_sim, d)
  for (c_idx in seq_len(K)) {
    ix <- which(z == c_idx)
    if (length(ix) == 0L) next
    Sig <- if (length(dim(sigmas)) == 3L) sigmas[, , c_idx] else as.matrix(sigmas[[c_idx]])
    Sig <- 0.5 * (Sig + t(Sig))
    # Cholesky with tiny eigen-floor safeguard for near-singular components
    ev <- eigen(Sig, symmetric = TRUE)
    vals <- pmax(ev$values, 1e-10)
    L_fac <- ev$vectors %*% diag(sqrt(vals), nrow = d)
    Z_std <- matrix(rnorm(length(ix) * d), length(ix), d)
    Y[ix, ] <- sweep(Z_std %*% t(L_fac), 2, means[, c_idx], "+")
  }
  Y
}

#' Posterior Predictive Multiscale RBF MMD^2 Distributional Trust Gate (g_PPC)
#'
#' Compares observed data X against posterior predictive draws from the fitted
#' GMM via unbiased 3-scale RBF MMD^2 standardized against B_null parametric
#' bootstrap draws, returning the tuning-free half-Gaussian trust gate:
#'   g_PPC = exp(-0.5 * max(0, z_MMD)^2).
#'
#' @param X Observed data matrix (N x d).
#' @param gmm_fit Fitted `Mclust` object or GMM parameter list (`pro`, `mean`, `sigma`).
#' @param B_null Number of parametric-bootstrap null replicates (default = 40L).
#' @param scales Bandwidth multipliers relative to median pairwise distance
#'   (default = `c(0.15, 0.30, 0.60)`).
#' @param seed Optional RNG seed for reproducibility.
#' @return List with `mmd2`, `z_mmd`, `p_mmd`, `g_ppc`, and `sigmas`.
compute_ppc_mmd_trust_gate <- function(X, gmm_fit, B_null = 40L,
                                       scales = c(0.15, 0.30, 0.60), seed = 42L) {
  if (!is.null(seed)) set.seed(seed)
  X <- as.matrix(X)
  N <- nrow(X)
  d_x <- as.matrix(dist(X))
  pos_d <- d_x[upper.tri(d_x)]
  sig_med <- median(pos_d[pos_d > 0])
  if (!is.finite(sig_med) || sig_med <= 1e-12) sig_med <- 1.0
  sigs <- scales * sig_med

  Y_obs <- sample_from_gmm_params(gmm_fit, 3L * N)
  m <- nrow(Y_obs); bb <- rowSums(Y_obs * Y_obs)
  Dyy <- matrix(pmax(0.0, outer(bb, bb, "+") - 2.0 * tcrossprod(Y_obs)), m, m)
  Kyy <- matrix(0.0, m, m)
  for (s in sigs) Kyy <- Kyy + exp(-Dyy / (2.0 * s * s))
  Kyy <- Kyy / length(sigs); diag(Kyy) <- 0.0
  term_yy <- sum(Kyy) / (m * (m - 1.0))

  mmd_obs <- calc_multiscale_rbf_mmd2(X, Y_obs, sigs, precomp_yy = term_yy)
  null_v <- numeric(B_null)
  for (b in seq_len(B_null)) {
    Xb <- sample_from_gmm_params(gmm_fit, N)
    null_v[b] <- calc_multiscale_rbf_mmd2(Xb, Y_obs, sigs, precomp_yy = term_yy)
  }
  z_mmd <- (mmd_obs - mean(null_v)) / max(sd(null_v), 1e-12)
  p_mmd <- (1.0 + sum(null_v >= mmd_obs)) / (B_null + 1.0)
  g_ppc <- exp(-0.5 * max(0.0, z_mmd)^2)
  list(mmd2 = mmd_obs, z_mmd = z_mmd, p_mmd = p_mmd, g_ppc = g_ppc, sigmas = sigs)
}

#' SVD-Patched Graph-Spectral & Local Laplacian Consistency Gate (g_Graph, g_loc)
#'
#' Evaluates whether initial membership matrix U_0 aligns with the affinity graph W:
#'   1. Restricts the symmetric normalized Laplacian L_sym,+ strictly to the
#'      positive-degree subgraph V_+ = {i : d_i > deg_tol}.
#'      2. Extracts the exact thin-SVD rank-r_+ orthonormal basis Q_{r_+} of
#'         D_+^{1/2} U_{0,+} and evaluates the exact Ky Fan spectral excess:
#'           Delta_spec_rel = (Tr(Q_{r_+}^T L_sym,+ Q_{r_+}) - sum_{k=1}^{r_+} lam_k) /
#'                            max(D_spec, 1e-6),
#'         where D_spec = sum_{j=1}^{m} (lam_{r_+ + j} - lam_j) with m = min(r_+, N_+ - r_+)
#'         (universally nonnegative; equals sum_{k=r_++1}^{2r_+} lam_k - E_opt when 2r_+ <= N_+
#'         and exact Ky Fan range E_max - E_opt when r_+ < N_+ < 2r_+),
#'         with an explicit rank-completeness veto I[r_+ == K] so rank-collapsed
#'         initializations (e.g., uniform U_0 with r_+ = 1) cannot score high trust.
#'   3. Computes node-wise local random-walk Laplacian residuals r_i = ||u_i - bar_u_i||_2^2
#'      strictly on V_+ and assigns a neutral local gate g_loc_i = 1 to isolated nodes.
#'
#' @param W Symmetric nonnegative affinity matrix (N x N).
#' @param U0 Initial row-stochastic membership matrix (N x K).
#' @param delta0 Spectral excess decay scale (default = 0.12).
#' @param rank_tol Relative singular value threshold for numerical rank r_+ (default = 1e-8).
#' @param deg_tol Positive-degree cutoff defining V_+ (default = 1e-12).
#' @return List with `rank`, `n_pos`, `n_isolated`, `exc_rel`, `g_graph`, `g_loc`, `r_loc`.
compute_svd_graph_consistency_gate <- function(W, U0, delta0 = 0.12,
                                               rank_tol = 1e-8, deg_tol = 1e-12) {
  W <- as.matrix(W)
  U0 <- validate_membership_matrix(U0, normalize = TRUE)
  N <- nrow(W); K <- ncol(U0)
  W0 <- W; diag(W0) <- 0.0
  d_all <- rowSums(W0)
  pos_idx <- which(d_all > deg_tol)
  n_pos <- length(pos_idx)
  n_iso <- N - n_pos

  # Neutral convention when graph has no positive-degree edges (<= 1 active node)
  if (n_pos <= 1L) {
    return(list(rank = NA_integer_, n_pos = n_pos, n_isolated = n_iso,
                exc_rel = 0.0, g_graph = 1.0, g_loc = rep(1.0, N), r_loc = rep(NA_real_, N)))
  }

  Wp <- W0[pos_idx, pos_idx, drop = FALSE]
  dp <- d_all[pos_idx]
  Up <- U0[pos_idx, , drop = FALSE]
  d_isq <- 1.0 / sqrt(dp)
  L_sym <- diag(n_pos) - (d_isq * Wp) * rep(d_isq, each = n_pos)
  L_sym <- 0.5 * (L_sym + t(L_sym))
  eigs <- sort(eigen(L_sym, symmetric = TRUE, only.values = TRUE)$values)

  DU <- sqrt(dp) * Up
  sv <- svd(DU)
  r <- sum(sv$d > rank_tol * max(sv$d[1], 1e-12))
  if (r < 1L) {
    return(list(rank = 0L, n_pos = n_pos, n_isolated = n_iso,
                exc_rel = Inf, g_graph = 0.0, g_loc = rep(1.0, N), r_loc = rep(NA_real_, N)))
  }
  Qr <- sv$u[, seq_len(r), drop = FALSE]
  E_opt <- sum(eigs[seq_len(r)])
  E_U0  <- sum(Qr * (L_sym %*% Qr))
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

#' Exact Objective & Analytic Logit Gradient for Per-Node KL-Anchored POVM Soft-DEFI-2
#'
#' Evaluates:
#'   J_eta(U) = (H0 / Hg) * sum_c n_c H_2^{POVM}(c; U)
#'              + gamma_bal * p * KL(bar_u || 1/K)
#'              + lambda_eff * sum_i H_1(u_i)
#'              + sum_i eta_eff_i * KL(u_i || u_{0,i})
#' and its exact C^inf gradient w.r.t. softmax logits Z using vectorized BLAS ops.
#'
#' @param Z Unconstrained logit matrix (p x K).
#' @param logU0 Matrix (p x K) of log initial memberships log(u_{0,ic}).
#' @param W2 Elementwise-squared affinity matrix W %o% W (p x p).
#' @param Hg Global Renyi-2 collision entropy log2(p^2 / sum(W2)).
#' @param eta_eff_vec Per-node effective KL-anchor weights (length p).
#' @param lambda_eff Effective conditional entropy weight (negative encourages softness).
#' @param H0 Reference scale-normalization constant (default = 1.65).
#' @param gamma_bal Cluster-balance KL weight (default = 0.05).
#' @return List with `value`, `defi_val`, `kl_u0`, `H_cond`, and `grad` (p x K matrix).
adaptive_kl_povm_obj_and_grad <- function(Z, logU0, W2, Hg, eta_eff_vec,
                                          lambda_eff = 0.0, H0 = 1.65, gamma_bal = 0.05) {
  p <- nrow(Z); K <- ncol(Z)
  U <- softmax_rows(Z)
  c_H <- if (Hg > 1e-12) H0 / Hg else 1.0
  inv_ln2 <- 1.0 / log(2.0)

  n_c <- colSums(U)
  P_c <- n_c / p
  P_safe <- pmax(P_c, 1e-15)

  W2U <- W2 %*% U
  T_c <- colSums(U * W2U)
  valid <- (n_c > 1e-12) & (T_c > 1e-15)
  H_c <- numeric(K)
  dH_dlnU <- matrix(0.0, p, K)
  if (any(valid)) {
    v_raw <- log2((n_c[valid]^2) / T_c[valid])
    H_c[valid] <- pmax(0.0, v_raw)
    coef <- 2.0 * inv_ln2
    dH_dlnU[, valid] <- coef * (
      sweep(U[, valid, drop = FALSE], 2, n_c[valid], "/") -
      sweep(U[, valid, drop = FALSE] * W2U[, valid, drop = FALSE], 2, T_c[valid], "/")
    )
  }

  U_safe <- pmax(U, 1e-15)
  lnU <- log(U_safe)
  spec_val  <- c_H * sum(n_c * H_c)
  bal_val   <- gamma_bal * p * sum(P_c * log(K * P_safe))
  hcond_val <- -sum(U * lnU)
  kl_mat    <- U * (lnU - logU0)
  kl_w_val  <- sum(eta_eff_vec * rowSums(kl_mat))
  kl_raw    <- sum(kl_mat) / p

  M <- c_H * (sweep(U, 2, H_c, "*") + sweep(dH_dlnU, 2, n_c, "*")) +
       gamma_bal * sweep(U, 2, log(P_safe) + 1.0, "*") -
       lambda_eff * U * (lnU + 1.0) +
       (eta_eff_vec * U) * (lnU - logU0 + 1.0)
  grad <- M - U * rowSums(M)

  list(
    value    = spec_val + bal_val + lambda_eff * hcond_val + kl_w_val,
    defi_val = spec_val + bal_val,
    kl_u0    = kl_raw,
    H_cond   = hcond_val / p,
    grad     = grad
  )
}

#' SVD-Patched Global Adaptive (PPC + Graph-Laplacian) KL-Anchored POVM Soft-DEFI
#'
#' Refines an initial probabilistic membership matrix U_0 directly on the simplex
#' Delta_{K-1}^p while automatically determining (without labels) whether U_0
#' should be trusted:
#'   eta_i = eta_max * g_PPC * g_Graph * g_loc_i.
#' Preserves near-Bayes calibration when U_0 is well-specified and consistent
#' with the affinity graph, and releases the KL anchor automatically under
#' distributional or geometric misspecification.
#'
#' Also reports an explicit disagreement uncertainty flag:
#'   - `conflict_score  = |g_PPC - g_Graph|` (continuous disagreement in `[0, 1]`)
#'   - `conflict_signed = g_PPC - g_Graph`
#'   - `evidence_status`: `"conclusive"` when `conflict_score < conflict_tol`,
#'     `"inconclusive_high_conflict"` when `conflict_score >= conflict_tol` (flagging
#'     high blame ambiguity where unsupervised evidence cannot safely distinguish
#'     graph misspecification from GMM misspecification), or `"affinity_only_no_ppc"`
#'     when `X` is NULL.
#'   - `conflict_flag`: directional quadrant label (`"agreement_trust"`,
#'     `"agreement_release"`, `"conflict_ppc_fail_graph_pass"`,
#'     `"conflict_ppc_pass_graph_fail_kernel_check"`).
#'
#' @param X Optional observed data matrix (N x d). Required if `W` is NULL or
#'   to evaluate posterior predictive MMD^2 (`g_PPC`). If NULL (affinity-only
#'   input such as correlation networks), `g_PPC` defaults to neutral 1.0 and
#'   `evidence_status` is set to `"affinity_only_no_ppc"`.
#' @param U0 Initial soft membership matrix (N x K). If NULL and `gmm_fit` is
#'   provided, uses `gmm_fit$z`.
#' @param W Optional symmetric affinity matrix (N x N) with unit diagonal. If
#'   NULL, built automatically via `build_self_tuning_diffusion_W(X, k_loc)`.
#' @param gmm_fit Optional fitted `mclust::Mclust` object or GMM parameter list
#'   (`pro`, `mean`, `sigma`) for posterior predictive checking. If NULL and `X`
#'   is supplied, component moments (weighted means & covariances) are estimated
#'   directly from `(X, U0)` so `g_PPC` remains available without requiring `mclust`.
#' @param k_loc Local neighborhood scale if building `W` (default = 10L).
#' @param lambda_rel Relative conditional entropy weight (default = -0.15).
#' @param gamma_bal Cluster-balance KL weight (default = 0.05; low value preserves
#'   imbalanced rare clusters).
#' @param eta_max Maximum relative KL-anchor strength (default = 1.0).
#' @param delta0 Spectral Dirichlet excess scale (default = 0.12).
#' @param B_null Parametric bootstrap replicates for `g_PPC` (default = 40L).
#' @param H0 Reference scale-normalization constant (default = 1.65).
#' @param conflict_tol Threshold on `C = |g_PPC - g_Graph|` above which
#'   `evidence_status` flags `"inconclusive_high_conflict"` (default = 0.50;
#'   `0.65` gives higher automatic coverage at comparable severe-failure recall).
#' @param maxit Maximum L-BFGS-B iterations (default = 250L).
#' @param seed RNG seed for posterior predictive bootstrap (default = 42L).
#' @return List with refined `U`, `hard_clusters`, `eta_vec`, `mean_eta`,
#'   `diagnostics` (g_ppc, z_mmd, p_mmd, rank, n_pos, n_isolated, exc_rel,
#'   g_graph, g_loc, conflict_score, conflict_signed, evidence_status,
#'   conflict_flag, kl_to_u0, H_cond, s_defi), `convergence`, and `params`.
optimize_adaptive_kl_povm_defi <- function(
    X = NULL,
    U0 = NULL,
    W = NULL,
    gmm_fit = NULL,
    k_loc = 10L,
    lambda_rel = -0.15,
    gamma_bal = 0.05,
    eta_max = 1.0,
    delta0 = 0.12,
    B_null = 40L,
    H0 = 1.65,
    conflict_tol = 0.50,
    maxit = 250L,
    seed = 42L
) {
  if (is.null(U0)) {
    if (!is.null(gmm_fit) && !is.null(gmm_fit$z)) {
      U0 <- gmm_fit$z
    } else {
      stop("Provide either `U0` or a `gmm_fit` containing `$z`.")
    }
  }
  U0 <- validate_membership_matrix(U0, normalize = TRUE)
  p <- nrow(U0); K <- ncol(U0)

  if (K == 1L) {
    return(list(
      U = matrix(1.0, p, 1L),
      hard_clusters = rep(1L, p),
      eta_vec = rep(NA_real_, p),
      mean_eta = NA_real_,
      diagnostics = list(
        z_mmd = NA_real_, p_mmd = NA_real_, g_ppc = 1.0,
        rank = 1L, n_pos = p, n_isolated = 0L, exc_rel = 0.0,
        g_graph = 1.0, g_loc = rep(1.0, p),
        conflict_score = 0.0, conflict_signed = 0.0,
        evidence_status = "conclusive",
        conflict_flag = "trivial_k1", kl_to_u0 = 0.0, H_cond = 0.0, s_defi = NA_real_
      ),
      convergence = 0L,
      params = list(K = 1L, lambda_rel = lambda_rel, gamma_bal = gamma_bal,
                    eta_max = eta_max, delta0 = delta0, B_null = B_null, H0 = H0,
                    conflict_tol = conflict_tol)
    ))
  }

  if (is.null(W)) {
    if (is.null(X)) stop("Provide either affinity matrix `W` or data matrix `X`.")
    W <- build_self_tuning_diffusion_W(X, k_loc = k_loc)
  } else {
    W <- as.matrix(W)
  }
  W2 <- W * W
  Hg <- log2((as.numeric(p)^2) / max(sum(W2), 1e-15))

  # 1. Distributional Adequacy Gate (g_PPC)
  if (!is.null(X)) {
    X <- as.matrix(X)
    gmm_use <- gmm_fit
    if (is.null(gmm_use)) {
      # Estimate Gaussian component moments directly from (X, U0) if gmm_fit not passed
      d <- ncol(X)
      pro_e <- pmax(colMeans(U0), 1e-8); pro_e <- pro_e / sum(pro_e)
      mu_e  <- matrix(0.0, d, K)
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
          Xc <- sweep(X, 2, mc, "-")
          Sc <- crossprod(Xc * sqrt(wc))
          Sc <- 0.5 * (Sc + t(Sc)) + diag(1e-6, d)
          sig_e[, , c_idx] <- Sc
        }
      }
      gmm_use <- list(pro = pro_e, mean = mu_e, sigma = sig_e)
    }
    d_ppc <- compute_ppc_mmd_trust_gate(X, gmm_use, B_null = B_null, seed = seed)
  } else {
    d_ppc <- list(mmd2 = NA_real_, z_mmd = NA_real_, p_mmd = NA_real_, g_ppc = 1.0, sigmas = NULL)
  }

  # 2. SVD-Patched Graph-Spectral & Local Residual Gate (g_Graph, g_loc)
  d_gr <- compute_svd_graph_consistency_gate(W, U0, delta0 = delta0)

  # 3. Multiplicative Per-Node Adaptive Trust Weights & Diagnostic Uncertainty Flag
  eta_vec <- eta_max * d_ppc$g_ppc * d_gr$g_graph * d_gr$g_loc
  ppc_pass <- (d_ppc$g_ppc >= 0.5)
  gr_pass  <- (d_gr$g_graph >= 0.5)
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
    conflict_score  <- NA_real_
    conflict_signed <- NA_real_
    evidence_status <- "affinity_only_no_ppc"
  } else {
    conflict_score  <- abs(d_ppc$g_ppc - d_gr$g_graph)
    conflict_signed <- d_ppc$g_ppc - d_gr$g_graph
    evidence_status <- if (conflict_score >= conflict_tol) "inconclusive_high_conflict" else "conclusive"
  }

  # 4. Optimize Per-Node KL-Anchored POVM Soft-DEFI-2 on Simplex via L-BFGS-B
  U0_s <- matrix(pmax(U0, 1e-6), p, K)
  U0_s <- U0_s / rowSums(U0_s)
  logU0 <- log(U0_s)
  Z0 <- logU0 - rowMeans(logU0)

  base_eg <- adaptive_kl_povm_obj_and_grad(Z0, logU0, W2, Hg, rep(0.0, p), 0.0, H0, gamma_bal)
  s_defi <- max(abs(base_eg$defi_val) / p, 0.5)
  lam_eff <- lambda_rel * s_defi
  eta_eff_vec <- eta_vec * s_defi

  cache <- new.env(parent = emptyenv())
  cache$z <- NULL; cache$res <- NULL
  eval_cached <- function(par) {
    if (is.null(cache$z) || !identical(par, cache$z)) {
      cache$z <- par
      cache$res <- adaptive_kl_povm_obj_and_grad(
        matrix(par, p, K), logU0, W2, Hg, eta_eff_vec, lam_eff, H0, gamma_bal
      )
    }
    cache$res
  }

  opt <- optim(
    par = as.vector(Z0),
    fn  = function(par) eval_cached(par)$value,
    gr  = function(par) as.vector(eval_cached(par)$grad),
    method = "L-BFGS-B", lower = -12.0, upper = 12.0,
    control = list(maxit = maxit, factr = 1e4, lmm = 10L)
  )

  Z_opt <- matrix(opt$par, p, K)
  U_opt <- softmax_rows(Z_opt)
  colnames(U_opt) <- paste0("C", seq_len(K))
  fin_eg <- adaptive_kl_povm_obj_and_grad(Z_opt, logU0, W2, Hg, eta_eff_vec, lam_eff, H0, gamma_bal)

  list(
    U = U_opt,
    Z = Z_opt,
    hard_clusters = max.col(U_opt, ties.method = "first"),
    eta_vec = eta_vec,
    mean_eta = mean(eta_vec),
    objective = fin_eg$value,
    diagnostics = list(
      mmd2 = d_ppc$mmd2, z_mmd = d_ppc$z_mmd, p_mmd = d_ppc$p_mmd, g_ppc = d_ppc$g_ppc,
      rank = d_gr$rank, n_pos = d_gr$n_pos, n_isolated = d_gr$n_isolated,
      exc_rel = d_gr$exc_rel, g_graph = d_gr$g_graph, g_loc = d_gr$g_loc,
      conflict_score = conflict_score, conflict_signed = conflict_signed,
      evidence_status = evidence_status, conflict_flag = conflict_flag,
      kl_to_u0 = fin_eg$kl_u0, H_cond = fin_eg$H_cond, s_defi = s_defi
    ),
    convergence = opt$convergence,
    params = list(K = K, k_loc = k_loc, lambda_rel = lambda_rel, gamma_bal = gamma_bal,
                  eta_max = eta_max, delta0 = delta0, B_null = B_null, H0 = H0,
                  conflict_tol = conflict_tol)
  )
}
