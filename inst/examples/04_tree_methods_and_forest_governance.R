# ==============================================================================
# Example 04: AD-Soft-DEFI-2-ICL Decision Trees, Oblique MP Splits & Governance
# ==============================================================================
# Demonstrates:
#   1. Zero-CV pure-null protection (stump recovery on pure Gaussian noise).
#   2. Hybrid Oblique MP-Subspace Tree on a rotated linear boundary.
#   3. Path-1 Forest Governance: DEFI-stratified feature weights, Breiman-Renyi-2
#      effective ensemble size B_eff^(2), and post-hoc forest compression.
# ==============================================================================

library(DEFI)

cat("=== Example 04: AD-DEFI Tree Methods & Forest Governance ===\n")
set.seed(77)

# 1. Pure Null Rejection Check
X_null <- matrix(rnorm(160 * 10), 160, 10)
y_null <- factor(sample(c("Neg", "Pos"), 160, replace = TRUE))
tr_null <- fit_defi_tree(X_null, y_null, B_boot = 25L, seed = 77L)
cat(sprintf("Pure-Null Classification Tree leaves: %d (expected 1)\n", tr_null$n_leaves))

# 2. Rotated Hyperplane: Axis-Only vs. Hybrid Oblique MP-Subspace Tree
n <- 240L
p <- 12L
X_rot <- matrix(rnorm(n * p), n, p)
lin <- (X_rot[, 1] + X_rot[, 2] - X_rot[, 3] + X_rot[, 4]) / 2.0
y_rot <- factor(ifelse(lin + rnorm(n, 0, 0.35) > 0, "Class1", "Class0"))
tr_idx <- seq_len(160L)
te_idx <- 161:240

tr_ax <- fit_defi_tree(X_rot[tr_idx, ], y_rot[tr_idx], allow_oblique = FALSE, seed = 77L)
tr_ob <- fit_defi_tree(X_rot[tr_idx, ], y_rot[tr_idx], allow_oblique = TRUE,  seed = 77L)
acc_ax <- mean(predict(tr_ax, X_rot[te_idx, ]) == y_rot[te_idx])
acc_ob <- mean(predict(tr_ob, X_rot[te_idx, ]) == y_rot[te_idx])
cat(sprintf("Rotated Hyperplane | Axis Tree: Acc=%.3f (%d lvs) | Oblique MP: Acc=%.3f (%d lvs)\n",
            acc_ax, tr_ax$n_leaves, acc_ob, tr_ob$n_leaves))

# 3. Forest Governance: DEFI Feature Modules + B_eff^(2) + Compression
X_col <- cbind(X_rot[, 1:4],
               matrix(rep(X_rot[, 5], 8), n, 8) + matrix(rnorm(n * 8, 0, 0.15), n, 8))
fm <- defi_feature_modules(X_col, seed = 77L)
cat(sprintf("Collinear Features (p=%d): d_eff=%.2f | signal weight=%.3f vs redundant block=%.3f\n",
            ncol(X_col), fm$d_eff_feat, mean(fm$feat_weights[1:4]), mean(fm$feat_weights[5:12])))

y_reg <- 2.0 * X_rot[, 1] - 1.5 * X_rot[, 2] + rnorm(n, 0, 0.5)
rf <- fit_defi_rf(X_rot[tr_idx, ], y_reg[tr_idx], n_trees = 24L,
                  stratified_mtry = FALSE, B_boot = 12L, seed = 77L)
p_tr <- vapply(rf$trees, function(t) predict(t, X_rot[tr_idx, ]), numeric(length(tr_idx)))
p_te <- vapply(rf$trees, function(t) predict(t, X_rot[te_idx, ]), numeric(length(te_idx)))
comp <- compress_forest_defi(p_tr, K_target = 6L, seed = 77L)
rmse_full <- sqrt(mean((rowMeans(p_te) - y_reg[te_idx])^2))
rmse_comp <- sqrt(mean((as.numeric(p_te[, comp$selected_trees] %*% comp$weights) - y_reg[te_idx])^2))
cat(sprintf("Forest Compression (24 -> %d trees, B_eff = %.2f): Full RMSE = %.3f | Compressed RMSE = %.3f\n",
            comp$K_compressed, comp$B_eff, rmse_full, rmse_comp))
