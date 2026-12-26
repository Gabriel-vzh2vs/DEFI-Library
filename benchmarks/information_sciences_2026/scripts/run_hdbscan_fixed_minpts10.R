#!/usr/bin/env Rscript
# =============================================================================
# Standardized HDBSCAN (minPts = 10, NN-Assigned) Benchmark Across 14 Datasets
# =============================================================================
# Generates full-precision HDBSCAN baseline metrics across the 10 Synthetic/FCPS
# and 4 Real-World UCI datasets used in Study 2b (identical dataset loader to
# scripts/run_revisions_benchmarks.R). Noise points (cluster == 0) are assigned
# to their nearest clustered neighbor (1-NN); an all-noise output (Thyroid) is
# treated as a single trivial cluster with K_hat = 1 and ARI = 0.0.
# =============================================================================

suppressPackageStartupMessages({
  library(dbscan)
  library(mclust)
  library(FCPS)
  library(mlbench)
})

data(Atom,        package = "FCPS")
data(Chainlink,   package = "FCPS")
data(EngyTime,    package = "FCPS")
data(Hepta,       package = "FCPS")
data(Lsun3D,      package = "FCPS")
data(Target,      package = "FCPS")
data(Tetra,       package = "FCPS")
data(TwoDiamonds, package = "FCPS")
data(WingNut,     package = "FCPS")

set.seed(23L)
engy_y_all <- as.integer(as.factor(EngyTime$Cls))
engy_idx <- unlist(lapply(split(seq_len(nrow(EngyTime$Data)), engy_y_all), function(ii) {
  sample(ii, 400L)
}))
engy_X <- as.matrix(EngyTime$Data[engy_idx, ])
engy_y <- engy_y_all[engy_idx]

set.seed(42L)
twodn_obj <- mlbench::mlbench.2dnormals(n = 600L, cl = 3L)
twodn_X <- as.matrix(twodn_obj$x)
twodn_y <- as.integer(as.factor(twodn_obj$classes))

data(iris)
data(BreastCancer, package = "mlbench")
bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col)))
bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid,  package = "mclust")
data(banknote, package = "mclust")

datasets <- list(
  Atom         = list(X = as.matrix(Atom$Data),        y = as.integer(as.factor(Atom$Cls)),        suite = "Synthetic/FCPS"),
  Chainlink    = list(X = as.matrix(Chainlink$Data),   y = as.integer(as.factor(Chainlink$Cls)),   suite = "Synthetic/FCPS"),
  Lsun3D       = list(X = as.matrix(Lsun3D$Data),      y = as.integer(as.factor(Lsun3D$Cls)),      suite = "Synthetic/FCPS"),
  Target       = list(X = as.matrix(Target$Data),      y = as.integer(as.factor(Target$Cls)),      suite = "Synthetic/FCPS"),
  Tetra        = list(X = as.matrix(Tetra$Data),       y = as.integer(as.factor(Tetra$Cls)),       suite = "Synthetic/FCPS"),
  TwoDiamonds  = list(X = as.matrix(TwoDiamonds$Data), y = as.integer(as.factor(TwoDiamonds$Cls)), suite = "Synthetic/FCPS"),
  WingNut      = list(X = as.matrix(WingNut$Data),     y = as.integer(as.factor(WingNut$Cls)),     suite = "Synthetic/FCPS"),
  EngyTime     = list(X = engy_X,                      y = engy_y,                                 suite = "Synthetic/FCPS"),
  TwoDNormals  = list(X = twodn_X,                     y = twodn_y,                                suite = "Synthetic/FCPS"),
  Hepta        = list(X = as.matrix(Hepta$Data),       y = as.integer(as.factor(Hepta$Cls)),       suite = "Synthetic/FCPS"),
  Iris         = list(X = scale(as.matrix(iris[, 1:4])),    y = as.integer(iris$Species),                 suite = "Real-World UCI"),
  BreastCancer = list(X = scale(bc_X),                      y = bc_y,                                     suite = "Real-World UCI"),
  Thyroid      = list(X = scale(as.matrix(thyroid[, -1])),  y = as.integer(as.factor(thyroid$Diagnosis)), suite = "Real-World UCI"),
  Banknote     = list(X = scale(as.matrix(banknote[, -1])), y = as.integer(as.factor(banknote$Status)),   suite = "Real-World UCI")
)

out <- do.call(rbind, lapply(names(datasets), function(dn) {
  X <- datasets[[dn]]$X
  y <- datasets[[dn]]$y
  kt <- length(unique(y))
  fit <- dbscan::hdbscan(X, minPts = 10L)
  cl <- as.integer(fit$cluster)
  if (all(cl == 0L)) {
    cl_nn <- rep(1L, length(cl))
    ari <- 0.0
    khat <- 1L
  } else {
    cl_nn <- cl
    nz <- which(cl > 0L)
    z  <- which(cl == 0L)
    if (length(z) > 0L) {
      dmat <- as.matrix(dist(X))
      for (i in z) {
        cl_nn[i] <- cl[nz[which.min(dmat[i, nz])]]
      }
    }
    ari <- mclust::adjustedRandIndex(cl_nn, y)
    khat <- length(unique(cl_nn))
  }
  data.frame(
    Dataset = dn,
    Suite   = datasets[[dn]]$suite,
    K_true  = kt,
    minPts  = 10L,
    K_hat   = khat,
    Delta_K = khat - kt,
    ARI     = ari,
    stringsAsFactors = FALSE
  )
}))

write.csv(out, "data/hdbscan_fixed_minpts10.csv", row.names = FALSE)
cat(sprintf("Saved data/hdbscan_fixed_minpts10.csv: All14 ARI=%.4f, Exact-K=%.1f%%, MAE(K)=%.2f\n",
            mean(out$ARI), 100 * mean(out$Delta_K == 0L), mean(abs(out$Delta_K))))
