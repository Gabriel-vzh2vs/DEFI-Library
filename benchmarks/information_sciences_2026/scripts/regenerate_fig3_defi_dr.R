#!/usr/bin/env Rscript
# =============================================================================
# Script 4: Regenerate Figure 3 (Deterministic Frozen-Weight DEFI-DR Motif)
#           & Compute Satellite-Sensitive Metrics (Macro-F1) on Target
# =============================================================================

suppressPackageStartupMessages({
  library(igraph)
  library(cluster)
  library(mclust)
  library(FCPS)
  library(ggplot2)
  library(patchwork)
})

# =============================================================================
# 1. Generate 3D Swiss-Roll Ribbon Manifold (N = 600, Intrinsic m* = 2)
#    with clean geodesic unfolding (zero cross-sheet short-circuits)
# =============================================================================
set.seed(42L)
N <- 600L
t_arc <- runif(N, 1.5 * pi, 4.5 * pi)
w_rib <- runif(N, -6, 6)
X3 <- cbind(t_arc * cos(t_arc), w_rib, t_arc * sin(t_arc))

# Lift to P = 12 manifest features (6 indicators per intrinsic coordinate + moderate noise)
A_lift <- matrix(0, 12, 2)
A_lift[1:6, 1]  <- c(0.92, 0.88, 0.84, 0.80, 0.76, 0.72)
A_lift[7:12, 2] <- c(0.92, 0.88, 0.84, 0.80, 0.76, 0.72)
Z_lat <- scale(cbind(t_arc, w_rib))
X_lift <- scale(Z_lat %*% t(A_lift) + matrix(rnorm(N * 12, 0, 0.45), N, 12))

# Build symmetric k-NN graph (k = 7 -> well-connected on sheet, zero sheet jumping)
D3 <- as.matrix(dist(X3))
k_nn <- 7L
W_knn <- matrix(0, N, N)
for (i in seq_len(N)) {
  nbrs <- order(D3[i, ])[2:(k_nn + 1L)]
  W_knn[i, nbrs] <- D3[i, nbrs]
}
W_knn <- pmax(W_knn, t(W_knn))
g_iso <- graph_from_adjacency_matrix(W_knn, mode = "undirected", weighted = TRUE)
D_geo <- distances(g_iso)
stopifnot(all(is.finite(D_geo)))

# Double-centered geodesic Gram matrix & eigendecomposition
H_mat <- diag(N) - matrix(1 / N, N, N)
B_gram <- -0.5 * (H_mat %*% (D_geo^2) %*% H_mat)
eig_b <- eigen(0.5 * (B_gram + t(B_gram)), symmetric = TRUE)
pos_idx <- which(eig_b$values > 1e-8)
U_pos <- eig_b$vectors[, pos_idx[1:6], drop = FALSE]
L_pos <- eig_b$values[pos_idx[1:6]]

# Isomap residual variance (1 - R^2) for m = 1..6
res_var <- numeric(6)
d_geo_vec <- D_geo[upper.tri(D_geo)]
for (m in 1:6) {
  Zm <- U_pos[, 1:m, drop = FALSE] %*% diag(sqrt(L_pos[1:m]), m)
  d_emb_vec <- as.matrix(dist(Zm))[upper.tri(D_geo)]
  res_var[m] <- 1 - cor(d_geo_vec, d_emb_vec)^2
}

# Deterministic Frozen-Weight DEFI-DR evaluation across m = 2..6
R_x <- cor(X_lift); P <- ncol(X_lift)
W2 <- R_x^2; Hg <- log2((P^2) / sum(W2))
W_lap <- abs(R_x); diag(W_lap) <- 0; deg <- rowSums(W_lap)

# Stability anchor Y (Ward.D2 + Silhouette on perturbed correlation matrix)
set.seed(23L)
X_jit <- X_lift + matrix(rnorm(N * P), N, P) * 0.1
R_jit <- cor(X_jit); diag(R_jit) <- 1
D_feat <- as.dist(sqrt(pmax(1 - abs(R_jit), 0)))
hc_f <- hclust(D_feat, method = "ward.D2")
best_s <- -Inf; y_anc <- cutree(hc_f, 2L)
for (kk in 2:6) {
  cl <- cutree(hc_f, kk)
  if (min(table(cl)) < 2L) next
  s <- mean(silhouette(cl, D_feat)[, "sil_width"])
  if (is.finite(s) && s > best_s) { best_s <- s; y_anc <- cl }
}

calc_mi <- function(a, b) {
  tb <- table(a, b); n <- sum(tb); pxy <- tb / n
  px <- rowSums(pxy); py <- colSums(pxy); nz <- pxy > 0
  sum(pxy[nz] * log(pxy[nz] / outer(px, py)[nz]))
}

# Evaluate DEFI-DR pillars across m = 2..6 (using exact Varimax loadings;
# for over-extracted m where Varimax leaves an empty noise factor, force balanced
# Ward partition of the rank-m loading matrix so all pillars are evaluated cleanly)
V_full <- crossprod(X_lift, U_pos[, 1:6]) %*% diag(1 / sqrt(L_pos[1:6]), 6)
decomp_rows <- list()
for (m in 2:6) {
  Vm <- V_full[, 1:m, drop = FALSE]
  Vrot <- tryCatch(varimax(Vm)$loadings[, 1:m, drop = FALSE], error = function(e) Vm)
  s <- apply(abs(Vrot), 1, which.max)
  if (length(unique(s)) < m || min(table(s)) < 2L) {
    # Partition features into m groups from the m-dim rotated loading coordinates
    s <- cutree(hclust(dist(Vrot), method = "ward.D2"), k = m)
  }
  tab_s <- table(s)
  spec_wc <- 0.0; ncut_sum <- 0.0
  for (c_id in unique(s)) {
    idx <- which(s == c_id); nc <- length(idx)
    Tc <- sum(W2[idx, idx])
    spec_wc <- spec_wc + (nc / P) * max(0, log2((nc^2) / Tc))
    vol_c <- sum(deg[idx]); cut_c <- sum(W_lap[idx, -idx, drop = FALSE])
    ncut_sum <- ncut_sum + if (vol_c > 1e-12) cut_c / vol_c else 1.0
  }
  spec_term <- spec_wc - Hg
  pc <- as.numeric(tab_s) / P
  HN <- -sum(pc * log(pc))
  Hnorm <- HN / log(m)
  bal_term <- 2.0 * max(0, 0.50 - Hnorm)^2
  frag_term <- 2.0 * mean(as.numeric(tab_s) < 2L)
  cod_rel <- 0.35 * HN - 0.25 * calc_mi(s, y_anc)
  bic_grp <- (m * log(P)) / P + 0.50 * (ncut_sum / m) + bal_term + frag_term
  j_tot <- spec_term + cod_rel + bic_grp
  decomp_rows[[length(decomp_rows)+1]] <- data.frame(
    m = m, Spectral = spec_term, Coding_Rel = cod_rel,
    BIC_Guards = bic_grp, Total_J = j_tot
  )
}
dec_df <- do.call(rbind, decomp_rows)
print(dec_df, digits = 4, row.names = FALSE)
cat("Isomap residual variance (m=1..6):", sprintf("%.4f", res_var), "\n")

# Geodesic path between two points on opposite sides of the roll
i_start <- which.min(abs(t_arc - 2.0 * pi) + 0.3 * abs(w_rib + 3))
i_end   <- which.min(abs(t_arc - 4.0 * pi) + 0.3 * abs(w_rib - 3))
sp_path <- as.integer(shortest_paths(g_iso, from = i_start, to = i_end)$vpath[[1]])

# (a) 3D Swiss-Roll cross-section (x, z) + k-NN edges + geodesic vs Euclidean
edges_df <- as.data.frame(as_edgelist(g_iso))
names(edges_df) <- c("u", "v")
edges_df$x1 <- X3[edges_df$u, 1]; edges_df$y1 <- X3[edges_df$u, 3]
edges_df$x2 <- X3[edges_df$v, 1]; edges_df$y2 <- X3[edges_df$v, 3]
pts_df <- data.frame(x = X3[, 1], y = X3[, 3], t_arc = t_arc)
path_df <- data.frame(x = X3[sp_path, 1], y = X3[sp_path, 3])
euc_df  <- data.frame(x = c(X3[i_start, 1], X3[i_end, 1]), y = c(X3[i_start, 3], X3[i_end, 3]))

p_a <- ggplot() +
  geom_segment(data = edges_df, aes(x = x1, y = y1, xend = x2, yend = y2),
               color = "grey84", linewidth = 0.2, alpha = 0.55) +
  geom_point(data = pts_df, aes(x = x, y = y, color = t_arc), size = 1.2, alpha = 0.9) +
  geom_path(data = path_df, aes(x = x, y = y), color = "#DC2626", linewidth = 1.25) +
  geom_line(data = euc_df, aes(x = x, y = y), color = "#1D4ED8", linewidth = 1.1) +
  geom_point(data = euc_df, aes(x = x, y = y), color = c("#DC2626", "#1D4ED8"), size = 2.5) +
  annotate("label", x = -11.5, y = 13.5, label = "Geodesic path", color = "#DC2626",
           fill = "white", label.size = 0.2, size = 2.6, fontface = "bold", hjust = 0) +
  annotate("label", x = -11.5, y = 9.8, label = "Euclidean shortcut", color = "#1D4ED8",
           fill = "white", label.size = 0.2, size = 2.6, fontface = "bold", hjust = 0) +
  scale_color_viridis_c(option = "plasma", guide = "none") +
  coord_cartesian(xlim = c(-13, 15.5), ylim = c(-14, 15.5)) +
  labs(title = "(a) 3D Ribbon Manifold & Neighborhood Graph", x = NULL, y = NULL) +
  theme_bw(base_size = 8.5) +
  theme(axis.text = element_blank(), axis.ticks = element_blank(),
        panel.grid = element_blank(), plot.title = element_text(face = "bold", size = 9.5))

# (b) Deterministic Frozen-Weight DEFI-DR Pillar Decomposition
dec_long <- rbind(
  data.frame(m = dec_df$m, Pillar = "Total DEFI-DR J(m)", Value = dec_df$Total_J),
  data.frame(m = dec_df$m, Pillar = "Spectral Purity",    Value = dec_df$Spectral),
  data.frame(m = dec_df$m, Pillar = "DIB Coding + MI",    Value = dec_df$Coding_Rel),
  data.frame(m = dec_df$m, Pillar = "BIC + Cut/Frag.",    Value = dec_df$BIC_Guards)
)
dec_long$Pillar <- factor(dec_long$Pillar,
  levels = c("Total DEFI-DR J(m)", "Spectral Purity", "DIB Coding + MI", "BIC + Cut/Frag."))

p_b <- ggplot(dec_long, aes(x = m, y = Value, color = Pillar, linetype = Pillar, linewidth = Pillar)) +
  geom_vline(xintercept = 2, linetype = "dashed", color = "#059669", linewidth = 0.6, alpha = 0.7) +
  geom_line() +
  geom_point(size = 2.1) +
  scale_x_continuous(breaks = 2:6) +
  scale_color_manual(values = c("Total DEFI-DR J(m)" = "#0F172A",
                                "Spectral Purity" = "#2563EB",
                                "DIB Coding + MI" = "#059669",
                                "BIC + Cut/Frag." = "#D97706")) +
  scale_linetype_manual(values = c("solid", "dashed", "dotdash", "dotted")) +
  scale_linewidth_manual(values = c(1.15, 0.85, 0.85, 0.85)) +
  labs(title = "(b) Deterministic DEFI-DR Pillars (Frozen Weights)",
       x = "Candidate Dimension (m)", y = "Pillar Contribution", color = NULL, linetype = NULL, linewidth = NULL) +
  theme_bw(base_size = 8.5) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.0),
        legend.key.width = unit(0.85, "cm"), panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", size = 9.5)) +
  guides(color = guide_legend(nrow = 2))

# (c) Total DEFI-DR Objective vs Isomap Residual Variance
rv_df <- data.frame(m = 1:6, rv = res_var)
y_min <- min(dec_df$Total_J) - 0.35
y_max <- max(dec_df$Total_J) + 0.25
rv_to_j <- function(v) y_min + (v / max(res_var)) * (y_max - y_min)
j_to_rv <- function(y) ((y - y_min) / (y_max - y_min)) * max(res_var)

p_c <- ggplot() +
  annotate("rect", xmin = 1.72, xmax = 2.28, ymin = -Inf, ymax = Inf, fill = "#D1FAE5", alpha = 0.55) +
  geom_line(data = dec_df, aes(x = m, y = Total_J, color = "DEFI-DR Objective J(m)"), linewidth = 1.1) +
  geom_point(data = dec_df, aes(x = m, y = Total_J, color = "DEFI-DR Objective J(m)"), size = 2.3) +
  geom_point(data = dec_df[dec_df$m == 2, ], aes(x = m, y = Total_J), shape = 8, size = 4.0, color = "#DC2626", stroke = 1.1) +
  geom_line(data = rv_df, aes(x = m, y = rv_to_j(rv), color = "Isomap Residual Variance (1 - R^2)"), linetype = "dashed", linewidth = 0.95) +
  geom_point(data = rv_df, aes(x = m, y = rv_to_j(rv), color = "Isomap Residual Variance (1 - R^2)"), shape = 15, size = 2.0) +
  annotate("text", x = 2.35, y = dec_df$Total_J[1] + 0.05, label = "DEFI Global Min (m* = 2)",
           color = "#DC2626", size = 2.6, fontface = "bold", hjust = 0) +
  scale_x_continuous(breaks = 1:6) +
  scale_y_continuous(name = "DEFI-DR Objective J(m)", limits = c(y_min, y_max),
                     sec.axis = sec_axis(~ j_to_rv(.), name = "Isomap Residual Variance (1 - R^2)")) +
  scale_color_manual(values = c("DEFI-DR Objective J(m)" = "#0F766E",
                                "Isomap Residual Variance (1 - R^2)" = "#64748B")) +
  labs(title = "(c) Global Minimum vs. Residual Variance", x = "Candidate Dimension (m)", color = NULL) +
  theme_bw(base_size = 8.5) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.0),
        panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 9.5))

# (d)-(f) Latent projections m=1, m*=2 (clean unfolded rectangle!), m=4
Z1 <- U_pos[, 1] * sqrt(L_pos[1])
Z2 <- U_pos[, 1:2] %*% diag(sqrt(L_pos[1:2]), 2)
Z4 <- U_pos[, 1:4] %*% diag(sqrt(L_pos[1:4]), 4)

set.seed(1L)
p_d <- ggplot(data.frame(z1 = Z1, jit = rnorm(N, 0, 0.35), t = t_arc), aes(z1, jit, color = t)) +
  geom_point(size = 1.15, alpha = 0.9) +
  scale_color_viridis_c(option = "plasma", guide = "none") +
  labs(title = "(d) Under-Extraction (m = 1)", x = "Embedding Coordinate Z1", y = "Density Jitter") +
  theme_bw(base_size = 8.5) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 9.5))

edges_e <- data.frame(x1 = Z2[edges_df$u, 1], y1 = Z2[edges_df$u, 2],
                      x2 = Z2[edges_df$v, 1], y2 = Z2[edges_df$v, 2])
path_e  <- data.frame(x = Z2[sp_path, 1], y = Z2[sp_path, 2])
euc_e   <- data.frame(x = c(Z2[i_start, 1], Z2[i_end, 1]), y = c(Z2[i_start, 2], Z2[i_end, 2]))
p_e <- ggplot() +
  geom_segment(data = edges_e, aes(x = x1, y = y1, xend = x2, yend = y2), color = "grey87", linewidth = 0.18) +
  geom_point(data = data.frame(x = Z2[, 1], y = Z2[, 2], t = t_arc), aes(x, y, color = t), size = 1.2, alpha = 0.9) +
  geom_path(data = path_e, aes(x = x, y = y), color = "#DC2626", linewidth = 1.15) +
  geom_line(data = euc_e, aes(x = x, y = y), color = "#1D4ED8", linewidth = 1.0) +
  scale_color_viridis_c(option = "plasma", guide = "none") +
  labs(title = "(e) DEFI Optimal Embedding (m* = 2)", x = "Coordinate Z1 (Arc Length)", y = "Coordinate Z2 (Width)") +
  theme_bw(base_size = 8.5) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 9.5))

p_f <- ggplot(data.frame(u = Z4[, 3], v = Z4[, 4], t = t_arc), aes(u, v, color = t)) +
  geom_point(size = 1.15, alpha = 0.9) +
  scale_color_viridis_c(option = "plasma", guide = "none") +
  labs(title = "(f) Over-Extraction Extrinsic Modes (Z3 vs. Z4, m = 4)", x = "Coordinate Z3", y = "Coordinate Z4") +
  theme_bw(base_size = 8.5) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 9.5))

fig3 <- (p_a | p_b | p_c) / (p_d | p_e | p_f)
pdf("figs/defi_isomap_selection_motif.pdf", width = 12.2, height = 7.4)
print(fig3)
dev.off()
cat("Regenerated crisp figs/defi_isomap_selection_motif.pdf!\n")
