# =============================================================================
# Shared Positive-Semidefinite Self-Tuning Diffusion-Gram Helper (Hard-DEFI, 2026)
# =============================================================================
# Provides:
#   1. build_diffusion_gram_exact() : Exact binary-exponentiation K^(t) + W_loc
#   2. prep_diff_knn()              : One-time symmetric k-NN edge & scale cache
#   3. prep_diff_spectral()         : Reversible sparse eigendecomposition (RSpectra)
#   4. eval_defi_from_spectral()    : O(N r^2) linear-time exact Frobenius Renyi-2
#                                     Hard-DEFI scoring at any diffusion horizon t
# =============================================================================

suppressPackageStartupMessages({
  library(Matrix)
  library(RSpectra)
})

# Precompute symmetric k-NN mask and self-tuning local scales sigma_i ONCE per dataset
prep_diff_knn <- function(dmat, k_loc = 10L) {
  N <- nrow(dmat)
  k_use <- max(1L, min(as.integer(k_loc), N - 1L))
  sig_i <- numeric(N)
  ii_list <- vector("list", N)
  jj_list <- vector("list", N)
  for (i in seq_len(N)) {
    ord <- order(dmat[i, ])
    nb <- ord[seq_len(min(k_use + 1L, N))]
    ii_list[[i]] <- rep.int(i, length(nb))
    jj_list[[i]] <- nb
    v <- dmat[i, ord[min(k_use + 1L, N)]]
    if (!is.finite(v) || v <= 1e-8) {
      sv <- dmat[i, ord]
      pos <- sv[sv > 1e-8]
      v <- if (length(pos) > 0L) pos[min(k_use, length(pos))] else 1.0
    }
    sig_i[i] <- v
  }
  # Symmetrize k-NN graph (unique unordered pairs + diagonal)
  raw_i <- unlist(ii_list, use.names = FALSE)
  raw_j <- unlist(jj_list, use.names = FALSE)
  ei <- c(raw_i, raw_j)
  ej <- c(raw_j, raw_i)
  keep <- ei != ej
  key <- ei[keep] + (ej[keep] - 1L) * N
  u_idx <- !duplicated(key)
  edge_i <- ei[keep][u_idx]
  edge_j <- ej[keep][u_idx]
  d2_scaled <- (dmat[cbind(edge_i, edge_j)]^2) / (sig_i[edge_i] * sig_i[edge_j])
  list(N = N, k_loc = k_use, sig_i = sig_i,
       edge_i = edge_i, edge_j = edge_j, d2_scaled = d2_scaled)
}

# Build sparse local graph W_loc & reversible spectral basis for a given alpha_loc
# Exact for N <= 90 via full eigen(); top-r (r = min(60, N-2)) via RSpectra for N > 90
prep_diff_spectral <- function(knn_obj, alpha_loc = 1.0, r_max = 60L) {
  N <- knn_obj$N
  a_sq <- max(as.numeric(alpha_loc), 1e-6)^2
  w_off <- exp(-knn_obj$d2_scaled / a_sq)

  # Sparse symmetric W_loc (zero diagonal) & W_knn (unit diagonal)
  W_loc_sp <- sparseMatrix(i = knn_obj$edge_i, j = knn_obj$edge_j, x = w_off, dims = c(N, N))
  deg_loc <- as.numeric(Matrix::rowSums(W_loc_sp))
  W_knn_sp <- W_loc_sp + Diagonal(n = N, x = 1.0)
  d_tot <- deg_loc + 1.0
  dih <- 1.0 / sqrt(pmax(d_tot, 1e-12))
  S_sp <- Diagonal(x = dih) %*% W_knn_sp %*% Diagonal(x = dih)

  if (N <= (r_max + 20L)) {
    S_dense <- as.matrix(S_sp)
    ev <- eigen(0.5 * (S_dense + t(S_dense)), symmetric = TRUE)
    vals <- ev$values
    vecs <- ev$vectors
  } else {
    r_use <- min(as.integer(r_max), N - 2L)
    ev <- tryCatch(
      RSpectra::eigs_sym(S_sp, k = r_use, which = "LM", opts = list(tol = 1e-7)),
      error = function(e) {
        S_dense <- as.matrix(S_sp)
        eigen(0.5 * (S_dense + t(S_dense)), symmetric = TRUE)
      }
    )
    vals <- ev$values
    vecs <- ev$vectors
  }

  # Precompute M^{1/2} where M = U^T D U (r x r) and U_scaled = D^{-1/2} U
  U_sc <- dih * vecs
  M <- crossprod(vecs, d_tot * vecs)
  eM <- eigen(0.5 * (M + t(M)), symmetric = TRUE)
  M_half <- eM$vectors %*% (sqrt(pmax(eM$values, 0.0)) * t(eM$vectors))

  list(
    N = N, alpha_loc = alpha_loc,
    W_loc_sp = W_loc_sp, deg_loc = deg_loc,
    edge_i = knn_obj$edge_i, edge_j = knn_obj$edge_j, w_off = w_off,
    vals = vals, U_sc = U_sc, M_half = M_half
  )
}

# Form row-normalized diffusion coordinates Phi_t (N x r) at horizon t_steps in ~1 ms
build_phi_t <- function(sp_obj, t_steps = 16L) {
  t_use <- max(1L, as.integer(round(t_steps)))
  lam_t <- sp_obj$vals^t_use
  Phi <- sp_obj$U_sc %*% (lam_t * sp_obj$M_half)
  rn <- sqrt(pmax(rowSums(Phi * Phi), 1e-15))
  Phi_n <- Phi / rn
  G_all <- crossprod(Phi_n)
  Hg <- log2((as.numeric(sp_obj$N)^2) / max(sum(G_all * G_all), 1e-15))
  list(Phi = Phi_n, Hg = Hg)
}

# Exact O(N r^2 + k N) Hard-DEFI evaluation from Phi_t + sparse W_loc
eval_hard_defi_spectral <- function(sp_obj, phi_obj, cls, mi_val, P_dim,
                                    a1 = 1.0, a2 = 0.35, b = 0.25,
                                    c_N = 0.16, c_P = 0.04,
                                    g_bal = 2.0, g_frag = 2.0, eta = 0.50,
                                    H0 = 1.65, n_min = 5L, tau_floor = 0.50) {
  N <- sp_obj$N
  cls_i <- as.integer(as.factor(cls))
  K <- max(cls_i)
  if (K < 2L) return(list(val = 1e9, K = K))
  nc <- tabulate(cls_i, nbins = K)
  if (any(nc < 2L)) return(list(val = 1e9, K = K))

  Phi <- phi_obj$Phi
  Hg  <- phi_obj$Hg
  c_H <- if (Hg > 1e-12) (H0 / Hg) else 1.0

  # O(N r^2) within-cluster Frobenius Renyi-2 purity: ||Phi_c^T Phi_c||_F^2
  spec_wc_mass <- 0.0
  for (c_id in seq_len(K)) {
    m <- nc[c_id]
    if (m > 1L) {
      Pc <- Phi[cls_i == c_id, , drop = FALSE]
      Gc <- crossprod(Pc)
      Tc <- sum(Gc * Gc)
      if (Tc > 1e-15) {
        h_c <- log2((m * m) / Tc)
        if (h_c > 0.0) spec_wc_mass <- spec_wc_mass + c_H * m * h_c
      }
    }
  }
  dH_sn <- (spec_wc_mass / N) - H0

  pc <- nc / N
  H_N <- -sum(pc[pc > 0] * log(pc[pc > 0]))
  H_norm <- H_N / log(K)
  om_floor <- if (H_norm < tau_floor) (tau_floor - H_norm)^2 else 0.0
  om_frag <- mean(nc < n_min)

  # O(k N) sparse 1-step local normalized cut
  vol_c <- numeric(K)
  for (c_id in seq_len(K)) vol_c[c_id] <- sum(sp_obj$deg_loc[cls_i == c_id])
  cut_mask <- cls_i[sp_obj$edge_i] != cls_i[sp_obj$edge_j]
  cut_c <- numeric(K)
  if (any(cut_mask)) {
    ci_cut <- cls_i[sp_obj$edge_i[cut_mask]]
    w_cut  <- sp_obj$w_off[cut_mask]
    # Because edge_i/edge_j contains both (u,v) and (v,u), summing by edge_i gives exact cut_c!
    cut_c <- as.numeric(rowsum(w_cut, factor(ci_cut, levels = seq_len(K)), reorder = FALSE))
    cut_c[is.na(cut_c)] <- 0.0
  }
  om_graph <- mean(ifelse(vol_c > 1e-15, cut_c / vol_c, 1.0))

  dim_t <- (c_N + c_P * log(max(P_dim, 2)) / log(max(N, 3))) * K
  val <- a1 * dH_sn + a2 * H_N - b * mi_val + dim_t +
         g_bal * om_floor + g_frag * om_frag + eta * om_graph

  list(val = val, K = K, dH_sn = dH_sn, H_N = H_N, mi = mi_val,
       om_dim = dim_t, om_floor = om_floor, om_frag = om_frag, om_graph = om_graph)
}

# Exact dense binary-exponentiation build (identical to DEFI::build_diffusion_gram)
build_diffusion_gram_exact <- function(dmat, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0) {
  knn <- prep_diff_knn(dmat, k_loc = k_loc)
  N <- knn$N
  a_sq <- max(as.numeric(alpha_loc), 1e-6)^2
  w_off <- exp(-knn$d2_scaled / a_sq)
  W_loc <- matrix(0.0, N, N)
  W_loc[cbind(knn$edge_i, knn$edge_j)] <- w_off
  W_knn <- W_loc; diag(W_knn) <- 1.0
  P_rw <- W_knn / pmax(rowSums(W_knn), 1e-12)
  Pt <- diag(N); base <- P_rw; e <- max(1L, as.integer(round(t_steps)))
  while (e > 0L) {
    if (bitwAnd(e, 1L) == 1L) Pt <- Pt %*% base
    e <- bitwShiftR(e, 1L)
    if (e > 0L) base <- base %*% base
  }
  G <- tcrossprod(Pt)
  rn <- sqrt(pmax(diag(G), 1e-15))
  K_psd <- pmin(pmax(G / outer(rn, rn), 0.0), 1.0)
  K_psd <- 0.5 * (K_psd + t(K_psd)); diag(K_psd) <- 1.0
  W2 <- K_psd * K_psd
  Hg <- log2((as.numeric(N)^2) / max(sum(W2), 1e-15))
  deg <- rowSums(W_loc)
  list(K = K_psd, W2 = W2, W_loc = W_loc, deg = deg, Hg = Hg)
}
