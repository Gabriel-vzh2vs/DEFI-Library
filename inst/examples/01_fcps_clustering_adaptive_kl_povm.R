# ==============================================================================
# Example 01: FCPS Clustering & Two-Stage Scale-DEFI + Adaptive KL-POVM
# ==============================================================================
# Demonstrates:
#   1. Two-stage `defi_cluster()` (Stage-1 Scale-Norm Soft-DEFI-2 POVM +
#      Stage-2 `optimize_adaptive_kl_povm_defi()`) on FCPS Atom & Chainlink
#      (or synthetic concentric rings if FCPS is not installed).
#   2. Automatic anchor trust vs. release diagnostics (g_PPC, g_Graph, C).
# ==============================================================================

library(DEFI)

cat("=== Example 01: FCPS Clustering & Adaptive KL-POVM ===\n")

if (requireNamespace("FCPS", quietly = TRUE)) {
    env <- new.env(parent = emptyenv())
    data("Atom", package = "FCPS", envir = env)
    X <- as.matrix(env$Atom$Data)
    y <- as.integer(as.factor(env$Atom$Cls))
    ds_name <- "FCPS::Atom"
} else {
    set.seed(42)
    th <- seq(0, 2 * pi, length.out = 180L)[-180L]
    X <- rbind(cbind(2.5 * cos(th), 2.5 * sin(th)) + matrix(rnorm(358, 0, 0.15), 179, 2),
               matrix(rnorm(240, 0, 0.25), 120, 2))
    y <- c(rep(1L, 179L), rep(2L, 120L))
    ds_name <- "Synthetic Ring+Core"
}

fit <- defi_cluster(X, max_k = 6L, mode = "povm", refine = TRUE, seed = 42L)
print(fit)

cat(sprintf(
    "\nDataset: %s | K_true = %d | K_hat = %d | DEFI = %.2f | Stage-1 ARI = %.4f | Stage-2 ARI = %.4f\n",
    ds_name, length(unique(y)), fit$K, fit$defi_score,
    defi_ari(fit$stage1$classification, y),
    defi_ari(fit$classification, y)
))

cat("\nTidy cluster assignments (first 6 rows):\n")
print(head(fit$clusters))

cat("\nDEFI score profile across candidate K:\n")
print(fit$defi_scores_by_k)

# Example on user data.frame (iris) with graphical output
fit_iris <- defi_cluster(datasets::iris, max_k = 5L, B_null = 20L, seed = 42L)
cat(sprintf("\niris: K* = %d | DEFI = %.2f | ARI vs Species = %.4f\n",
            fit_iris$K, fit_iris$defi_score,
            defi_ari(fit_iris$classification, datasets::iris$Species)))
if (interactive()) {
    print(plot(fit_iris, type = "clusters"))
}
