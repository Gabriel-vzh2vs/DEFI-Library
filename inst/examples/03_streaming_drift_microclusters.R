# ==============================================================================
# Example 03: Streaming Clustering, Drift Detection & Structural Lifecycles
# ==============================================================================
# Demonstrates `run_stream_defi()` across a 600-point non-stationary stream:
#   - Phase 1 (t = 1..200):   2 stationary clusters
#   - Phase 2 (t = 201..400): Cluster Birth (K = 2 -> 3)
#   - Phase 3 (t = 401..600): Abrupt centroid shift + 3% outlier bursts
# ==============================================================================

library(DEFI)

cat("=== Example 03: Stream-Soft-DEFI-2-ICL & D_CS Drift Monitoring ===\n")
set.seed(123)

gen_mix <- function(centers, n_per, sd = 0.40) {
    K <- nrow(centers)
    X <- do.call(rbind, lapply(seq_len(K), function(k) {
        cbind(rnorm(n_per, centers[k, 1], sd), rnorm(n_per, centers[k, 2], sd))
    }))
    X[sample(nrow(X)), , drop = FALSE]
}

X1 <- gen_mix(rbind(c(-3, 0), c(3, 0)), n_per = 100L)
X2 <- gen_mix(rbind(c(-3, 0), c(3, 0), c(0, 4.5)), n_per = 67L)[1:200, ]
X3 <- gen_mix(rbind(c(-3, -3), c(3, -3), c(0, 2.5)), n_per = 67L)[1:200, ]
# Inject 3% outlier bursts in Phase 3
out_ix <- sample(200L, 6L)
X3[out_ix, ] <- matrix(rnorm(12, 0, 8.0), 6L, 2L)

X_stream <- rbind(X1, X2, X3)
res <- run_stream_defi(X_stream, checkpoints = c(200L, 400L, 600L),
                       M_max = 80L, K_grid = 1:5, seed = 42L)
print(res)
cat(sprintf("Drift alarm timestamps: %s\n",
            paste(res$drift$alarm_times, collapse = ", ")))
