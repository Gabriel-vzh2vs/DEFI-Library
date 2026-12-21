# ==============================================================================
# benchmarks/run_benchmarks.R -- Reproducible Live Verification & Timing Suite
# ==============================================================================
# Runs live end-to-end benchmarks across all six DEFI applications using the
# compiled C99 + base-R `DEFI` package and prints an easy-to-read report.
# ==============================================================================

library(DEFI)

cat("======================================================================\n")
cat(" DEFI Package Live Reproducible Benchmark & Verification Suite\n")
cat("======================================================================\n\n")

rows <- list()
add_row <- function(app, task, metric, value, elapsed_sec) {
    rows[[length(rows) + 1L]] <<- data.frame(
        Application = app, Task = task, Metric = metric,
        Result = value, Time_s = round(elapsed_sec, 3),
        stringsAsFactors = FALSE
    )
}

# ------------------------------------------------------------------------------
# 1. FCPS Clustering (Scale-DEFI POVM + Adaptive KL-POVM)
# ------------------------------------------------------------------------------
if (requireNamespace("FCPS", quietly = TRUE)) {
    for (dn in c("Atom", "Hepta", "Tetra", "WingNut")) {
        env <- new.env(parent = emptyenv())
        data(list = dn, package = "FCPS", envir = env)
        obj <- get(dn, envir = env)
        X <- as.matrix(obj$Data)
        y <- as.integer(as.factor(obj$Cls))
        kt <- length(unique(y))

        t0 <- proc.time()[["elapsed"]]
        fit <- defi_cluster(X, max_k = max(kt + 2L, 6L), mode = "povm",
                            refine = TRUE, B_null = 25L, maxit = 180L, seed = 42L)
        dt <- proc.time()[["elapsed"]] - t0
        ari1 <- defi_ari(fit$stage1$classification, y)
        ari2 <- defi_ari(fit$classification, y)
        add_row("1. FCPS Clustering", sprintf("FCPS::%s (N=%d, K=%d)", dn, nrow(X), kt),
                "K_hat | S1->S2 ARI",
                sprintf("K=%d | %.3f -> %.3f", fit$K, ari1, ari2), dt)
    }
} else {
    set.seed(42)
    th <- seq(0, 2 * pi, length.out = 120L)[-120L]
    X <- rbind(cbind(2.4 * cos(th), 2.4 * sin(th)) + matrix(rnorm(238, 0, 0.12), 119, 2),
               matrix(rnorm(160, 0, 0.22), 80, 2))
    y <- c(rep(1L, 119L), rep(2L, 80L))
    t0 <- proc.time()[["elapsed"]]
    fit <- defi_cluster(X, max_k = 5L, mode = "povm", refine = TRUE, B_null = 20L, seed = 42L)
    dt <- proc.time()[["elapsed"]] - t0
    add_row("1. FCPS Clustering", "Ring+Core Manifold (N=199, K=2)", "K_hat | S1->S2 ARI",
            sprintf("K=%d | %.3f -> %.3f", fit$K,
                    defi_ari(fit$stage1$classification, y), defi_ari(fit$classification, y)), dt)
}

# ------------------------------------------------------------------------------
# 2. High-Dimensional Anomaly Detection (AD-Soft-DEFI-2-ICL)
# ------------------------------------------------------------------------------
set.seed(2026)
N_in <- 120L; N_out <- 10L; p <- 250L
B <- qr.Q(qr(matrix(rnorm(p * 3L), p, 3L)))
X_in <- matrix(rnorm(N_in * 3L, 0, 2.5), N_in, 3L) %*% t(B) +
        matrix(rnorm(N_in * p, 0, 0.25), N_in, p)
X_out <- matrix(rnorm(N_out * p, 0, 0.9), N_out, p)
y_anom <- c(rep(0L, N_in), rep(1L, N_out))

t0 <- proc.time()[["elapsed"]]
ad <- detect_dim_anomalies_defi(rbind(X_in, X_out), K_fixed = 1L, seed = 42L)
dt <- proc.time()[["elapsed"]] - t0
add_row("2. Anomaly Detection", "HDLSS Off-Subspace (N=130, p=250)",
        "ROC-AUC / PR-AUC",
        sprintf("%.4f / %.4f", defi_roc_auc(ad$score_unified, y_anom),
                defi_pr_auc(ad$score_unified, y_anom)), dt)

# ------------------------------------------------------------------------------
# 3. Streaming Data & Drift Detection (Stream-Soft-DEFI-2-ICL)
# ------------------------------------------------------------------------------
set.seed(101)
X1 <- rbind(cbind(rnorm(120, -3, 0.4), rnorm(120, 0, 0.4)),
            cbind(rnorm(120,  3, 0.4), rnorm(120, 0, 0.4)))[sample(240L), ]
X2 <- rbind(cbind(rnorm(80, -3, 0.4), rnorm(80, 0, 0.4)),
            cbind(rnorm(80,  3, 0.4), rnorm(80, 0, 0.4)),
            cbind(rnorm(80,  0, 0.4), rnorm(80, 4.5, 0.4)))[sample(240L), ]
t0 <- proc.time()[["elapsed"]]
st <- run_stream_defi(rbind(X1, X2), checkpoints = c(240L, 480L),
                      M_max = 80L, K_grid = 1:5, seed = 42L)
dt <- proc.time()[["elapsed"]] - t0
add_row("3. Streaming Data", "Birth Lifecycle Stream (T=480, K: 2->3)",
        "K*(t) | M_final",
        sprintf("%d -> %d | M=%d", st$checkpoints$K_povm[1],
                st$checkpoints$K_povm[2], length(st$final_state$w)), dt)

# ------------------------------------------------------------------------------
# 4. Tree Methods & Forest Governance (AD-DEFI-Tree / RF)
# ------------------------------------------------------------------------------
set.seed(77)
X_n <- matrix(rnorm(160 * 10), 160, 10)
y_n <- factor(sample(c("A", "B"), 160, replace = TRUE))
t0 <- proc.time()[["elapsed"]]
tr_null <- fit_defi_tree(X_n, y_n, B_boot = 25L, seed = 77L)
dt_n <- proc.time()[["elapsed"]] - t0
add_row("4. Tree Methods", "Pure Null Noise (N=160, p=10)", "Leaves (expected 1)",
        sprintf("%d leaves", tr_null$n_leaves), dt_n)

X_r <- matrix(rnorm(240 * 12), 240, 12)
lin <- (X_r[, 1] + X_r[, 2] - X_r[, 3] + X_r[, 4]) / 2.0
y_r <- factor(ifelse(lin + rnorm(240, 0, 0.35) > 0, "C1", "C0"))
t0 <- proc.time()[["elapsed"]]
tr_ob <- fit_defi_tree(X_r[1:160, ], y_r[1:160], allow_oblique = TRUE, B_boot = 20L, seed = 77L)
dt_o <- proc.time()[["elapsed"]] - t0
acc_o <- mean(predict(tr_ob, X_r[161:240, ]) == y_r[161:240])
add_row("4. Tree Methods", "Rotated 4D Hyperplane (Oblique MP)", "Test Acc | Leaves",
        sprintf("%.3f | %d lvs", acc_o, tr_ob$n_leaves), dt_o)

# ------------------------------------------------------------------------------
# 5. Time Series & Spatiotemporal (Dep-Soft-DEFI-2-ICL)
# ------------------------------------------------------------------------------
t0 <- proc.time()[["elapsed"]]
fn <- select_ts_defi(as.numeric(datasets::Nile), max_k = 4L, seed = 42L)
dt_ts <- proc.time()[["elapsed"]] - t0
chg <- 1870L + which(diff(fn$classification) != 0L)
add_row("5. Spatiotemporal", "datasets::Nile (T=100, 1871-1970)", "K* | Break Year",
        sprintf("K=%d | %s (T_eff=%.1f)", fn$K, paste(chg, collapse = ","), fn$T_eff), dt_ts)

set.seed(15)
grid <- as.matrix(expand.grid(x = seq(0, 1, length.out = 10L),
                              y = seq(0, 1, length.out = 10L)))
z_t <- ifelse(grid[, 1] < 0.35, 1L, ifelse(grid[, 2] < 0.5, 2L, 3L))
Fm <- rbind(c(-2.5, 0), c(2, -2), c(2, 2.5))[z_t, ] + matrix(rnorm(200, 0, 0.45), 100L, 2L)
t0 <- proc.time()[["elapsed"]]
fst <- select_spatiotemporal_defi(Fm, grid, max_k = 5L, seed = 15L)
dt_st <- proc.time()[["elapsed"]] - t0
add_row("5. Spatiotemporal", "3-Zone Spatial Field (S=100)", "K* | ARI",
        sprintf("K=%d | ARI=%.4f (S_eff=%.1f)", fst$K,
                defi_ari(fst$classification, z_t), fst$S_eff), dt_st)

# ------------------------------------------------------------------------------
# 6. Factor Analysis (Cross-Loadings, Heavy Tails & MP Null)
# ------------------------------------------------------------------------------
set.seed(2026)
L_fa <- matrix(0.0, 15L, 3L)
L_fa[1:5, 1] <- 0.78; L_fa[6:10, 2] <- 0.78; L_fa[11:15, 3] <- 0.78
F_fa <- matrix(rnorm(300L * 3L), 300L, 3L)
X_fa <- F_fa %*% t(L_fa) + matrix(rt(300L * 15L, df = 3) * 0.35, 300L, 15L)
X_fa[1:15, ] <- matrix(rnorm(15L * 15L, 0, 6.0), 15L, 15L)
t0 <- proc.time()[["elapsed"]]
fa_rob <- select_factor_defi(X_fa, max_m = 5L)
fa_null <- select_factor_defi(matrix(rnorm(250L * 15L), 250L, 15L), max_m = 5L)
dt_fa <- proc.time()[["elapsed"]] - t0
add_row("6. Factor Analysis", "t3+Aberrant (m=3) & Null (m=0)", "m*_sig | m*_null",
        sprintf("m*=%d | m*=%d", fa_rob$m_povm, fa_null$m_povm), dt_fa)

# ------------------------------------------------------------------------------
# 7. C99 Kernel Throughput Benchmark
# ------------------------------------------------------------------------------
set.seed(1)
n_b <- 400L
Xb <- matrix(rnorm(n_b * 4L), n_b, 4L)
d2b <- pairwise_dist_sq(Xb)
W2b <- build_multiscale_W(d2b, median(sqrt(d2b[upper.tri(d2b)])), return_squared = TRUE)
Ub <- softmax_rows(matrix(rnorm(n_b * 4L), n_b, 4L))
Zb <- matrix(rnorm(n_b * 4L), n_b, 4L)
t0 <- proc.time()[["elapsed"]]
for (r in seq_len(20L)) {
    adaptive_kl_povm_obj_and_grad(Zb, log(pmax(Ub, 1e-6)), W2b, 4.0, rep(0.5, n_b))
}
dt_c <- (proc.time()[["elapsed"]] - t0) / 20.0
add_row("7. C99 Engine", "Adaptive KL-POVM Obj+Grad (N=400, K=4)", "Latency / eval",
        sprintf("%.2f ms", dt_c * 1000.0), dt_c)

tbl <- do.call(rbind, rows)
print(tbl, row.names = FALSE, right = FALSE)
cat("\nAll live DEFI benchmark checks completed.\n")
