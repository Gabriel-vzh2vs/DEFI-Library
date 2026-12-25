#!/usr/bin/env Rscript
# =============================================================================
# Hard-DEFI Simplex L-BFGS-B (+ Crisp MAP) & Reliability-Gated Discrete Swaps
# + Publication-Grade Math-Label Polish for fig_entropy_component_diagnostic.pdf
# =============================================================================

Sys.setenv(
  R_MAKEVARS_USER = normalizePath(
    "DEFI_Applications/extensions/cmaes_soft_vs_hard/Makevars",
    mustWork = TRUE
  )
)

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mclust)
  library(FCPS)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

out_data_dir <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/data"
out_fig_dir  <- "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/figs"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(out_fig_dir,  recursive = TRUE, showWarnings = FALSE)

source("DEFI_Applications/extensions/soft_defi/Soft_DEFI_Models.R")

Rcpp::sourceCpp(code = '
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
// [[Rcpp::depends(RcppArmadillo)]]

// [[Rcpp::export]]
Rcpp::List optimize_hard_discrete_swaps_cpp(const arma::ivec& init_cls,
                                            const arma::mat& W2,
                                            double Hg,
                                            int K,
                                            double H0 = 1.65,
                                            double gamma_bal = 0.35,
                                            int max_sweeps = 100) {
    int p = W2.n_rows;
    arma::ivec cls = init_cls;
    double c_H = H0 / std::max(Hg, 1e-12);

    arma::vec nc(K, arma::fill::zeros);
    arma::mat A(p, K, arma::fill::zeros);
    for (int i = 0; i < p; ++i) {
        int ci = cls(i);
        nc(ci) += 1.0;
        A.col(ci) += W2.col(i);
    }
    arma::vec Tc(K, arma::fill::zeros);
    for (int i = 0; i < p; ++i) Tc(cls(i)) += A(i, cls(i));

    auto cluster_cost = [&](double m, double t) -> double {
        if (m <= 1.0 || t <= 1e-15) return 0.0;
        double h = std::log2((m * m) / t);
        return (h > 0.0) ? (c_H * m * h) : 0.0;
    };
    auto bal_cost = [&](double m) -> double {
        double pc = std::max(m / (double)p, 1e-15);
        return gamma_bal * (double)p * pc * std::log((double)K * pc);
    };

    double cur_obj = 0.0;
    for (int c = 0; c < K; ++c) cur_obj += cluster_cost(nc(c), Tc(c)) + bal_cost(nc(c));
    double init_obj = cur_obj;

    int total_swaps = 0;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        int moved = 0;
        for (int i = 0; i < p; ++i) {
            int c0 = cls(i);
            if (nc(c0) <= 2.0) continue;
            double old_c0 = cluster_cost(nc(c0), Tc(c0)) + bal_cost(nc(c0));
            double n0_new = nc(c0) - 1.0;
            double t0_new = Tc(c0) - 2.0 * A(i, c0) + W2(i, i);
            double new_c0 = cluster_cost(n0_new, t0_new) + bal_cost(n0_new);

            int best_c = c0;
            double best_delta = -1e-12;
            for (int c1 = 0; c1 < K; ++c1) {
                if (c1 == c0) continue;
                double old_c1 = cluster_cost(nc(c1), Tc(c1)) + bal_cost(nc(c1));
                double n1_new = nc(c1) + 1.0;
                double t1_new = Tc(c1) + 2.0 * A(i, c1) + W2(i, i);
                double new_c1 = cluster_cost(n1_new, t1_new) + bal_cost(n1_new);
                double delta = (new_c0 + new_c1) - (old_c0 + old_c1);
                if (delta < best_delta) {
                    best_delta = delta;
                    best_c = c1;
                }
            }
            if (best_c != c0) {
                int c1 = best_c;
                nc(c0) -= 1.0; nc(c1) += 1.0;
                Tc(c0) = Tc(c0) - 2.0 * A(i, c0) + W2(i, i);
                Tc(c1) = Tc(c1) + 2.0 * A(i, c1) + W2(i, i);
                A.col(c0) -= W2.col(i);
                A.col(c1) += W2.col(i);
                cls(i) = c1;
                cur_obj += best_delta;
                moved++;
                total_swaps++;
            }
        }
        if (moved == 0) break;
    }

    return Rcpp::List::create(
        Rcpp::Named("cls") = cls,
        Rcpp::Named("init_obj") = init_obj,
        Rcpp::Named("final_obj") = cur_obj,
        Rcpp::Named("swaps") = total_swaps
    );
}
')

# Load all 14 datasets identically
set.seed(23L)
wellsep_X <- rbind(
  matrix(rnorm(100, mean = 0, sd = 0.1), ncol = 2),
  matrix(rnorm(100, mean = 2, sd = 0.1), ncol = 2),
  matrix(rnorm(100, mean = 4, sd = 0.1), ncol = 2)
)
wellsep_y <- rep(1:3, each = 50)

set.seed(42L)
overlap_X <- rbind(
  matrix(rnorm(200, mean = 0, sd = 0.7), ncol = 2),
  matrix(rnorm(200, mean = 2, sd = 0.7), ncol = 2),
  matrix(rnorm(200, mean = 4, sd = 0.7), ncol = 2)
)
overlap_y <- rep(1:3, each = 100)

set.seed(23L)
s4_X <- rbind(
  matrix(rnorm(300 * 2, mean = c(0, 0), sd = 0.2), ncol = 2),
  matrix(rnorm(100 * 2, mean = c(3, 0), sd = 0.8), ncol = 2),
  matrix(rnorm(50  * 2, mean = c(1.5, 3), sd = 1.2), ncol = 2)
)
s4_y <- c(rep(1L, 300), rep(2L, 100), rep(3L, 50))

data(Atom,        package = "FCPS")
data(Chainlink,   package = "FCPS")
data(Lsun3D,      package = "FCPS")
data(Target,      package = "FCPS")
data(Tetra,       package = "FCPS")
data(TwoDiamonds, package = "FCPS")
data(WingNut,     package = "FCPS")

data(iris)
data(BreastCancer, package = "mlbench")
bc_clean <- na.omit(BreastCancer)
bc_X <- apply(bc_clean[, 2:10], 2, function(col) as.numeric(as.character(col)))
bc_y <- as.integer(as.factor(bc_clean$Class))
data(thyroid,  package = "mclust")
data(banknote, package = "mclust")

datasets <- list(
  Atom          = list(X = as.matrix(Atom$Data),        y = as.integer(as.factor(Atom$Cls)),        suite = "Synthetic/FCPS"),
  Chainlink     = list(X = as.matrix(Chainlink$Data),   y = as.integer(as.factor(Chainlink$Cls)),   suite = "Synthetic/FCPS"),
  Lsun3D        = list(X = as.matrix(Lsun3D$Data),      y = as.integer(as.factor(Lsun3D$Cls)),      suite = "Synthetic/FCPS"),
  Target        = list(X = as.matrix(Target$Data),      y = as.integer(as.factor(Target$Cls)),      suite = "Synthetic/FCPS"),
  Tetra         = list(X = as.matrix(Tetra$Data),       y = as.integer(as.factor(Tetra$Cls)),       suite = "Synthetic/FCPS"),
  TwoDiamonds   = list(X = as.matrix(TwoDiamonds$Data), y = as.integer(as.factor(TwoDiamonds$Cls)), suite = "Synthetic/FCPS"),
  WingNut       = list(X = as.matrix(WingNut$Data),     y = as.integer(as.factor(WingNut$Cls)),     suite = "Synthetic/FCPS"),
  S4_VeryHard   = list(X = s4_X,                        y = s4_y,                                   suite = "Synthetic/FCPS"),
  Overlap_Mock  = list(X = overlap_X,                   y = overlap_y,                              suite = "Synthetic/FCPS"),
  WellSep_Mock  = list(X = wellsep_X,                   y = wellsep_y,                              suite = "Synthetic/FCPS"),
  Iris          = list(X = scale(as.matrix(iris[, 1:4])),              y = as.integer(iris$Species),                 suite = "Real-World UCI"),
  BreastCancer  = list(X = scale(bc_X),                                y = bc_y,                                     suite = "Real-World UCI"),
  Thyroid       = list(X = scale(as.matrix(thyroid[, -1])),            y = as.integer(as.factor(thyroid$Diagnosis)), suite = "Real-World UCI"),
  Banknote      = list(X = scale(as.matrix(banknote[, -1])),           y = as.integer(as.factor(banknote$Status)),   suite = "Real-World UCI")
)

# Read K_hat chosen by DEFI-Fixed (Profiled) from previous CSV so initialization is 100% matched
df_prev <- read.csv(file.path(out_data_dir, "same_pool_cvi_and_optimizers.csv"), stringsAsFactors = FALSE)
df_init <- df_prev %>% filter(Method == "DEFI-Fixed (Profiled)")
all_models <- c("EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "EVE", "VEE", "VVE", "EEV", "VEV", "VVV")

rows_out <- list()
for (i in seq_len(nrow(df_init))) {
  dn <- df_init$Dataset[i]
  K_sel <- as.integer(df_init$K_hat[i])
  ds <- datasets[[dn]]
  X <- ds$X; y <- ds$y; N <- nrow(X)

  # Recover best-ICL covariance model at K_sel (identical to profiled Stage 1 selection)
  best_icl <- -Inf; best_fit <- NULL
  for (m_c in all_models) {
    fit <- tryCatch(Mclust(X, G = K_sel, modelNames = m_c, verbose = FALSE), error = function(e) NULL)
    if (is.null(fit) || is.null(fit$classification) || any(table(fit$classification) < 2L)) next
    iv <- tryCatch(as.numeric(mclust::icl(fit)), error = function(e) -Inf)
    if (is.finite(iv) && iv > best_icl) { best_icl <- iv; best_fit <- fit }
  }
  init_cls <- as.integer(best_fit$classification)
  init_U   <- as.matrix(best_fit$z)
  init_ari <- adjustedRandIndex(y, init_cls)

  dmat <- as.matrix(dist(X))
  W_diff <- build_self_tuning_diffusion_W(X = X, k_loc = 10L, dist_mat = dmat)
  W2_diff <- W_diff * W_diff; diag(W2_diff) <- 1.0
  Hg_diff <- log2((as.numeric(N)^2) / sum(W2_diff))

  # 1. Reliability-Anchored Simplex L-BFGS-B (from Soft-DEFI) -> Crisp MAP
  t0 <- proc.time()[3]
  res_ak <- optimize_adaptive_kl_povm_defi(
    X = X, U0 = init_U, W = W_diff, gmm_fit = best_fit,
    k_loc = 10L, lambda_rel = -0.15, gamma_bal = 0.05,
    eta_max = 1.0, delta0 = 0.12, B_null = 30L, maxit = 180L, seed = 23L
  )
  dt_ak <- (proc.time()[3] - t0) * 1000.0
  ari_ak <- adjustedRandIndex(y, res_ak$hard_clusters)
  g_ppc   <- res_ak$diagnostics$g_ppc
  g_graph <- res_ak$diagnostics$g_graph
  mean_eta <- res_ak$mean_eta

  # 2. Steepest Discrete Coordinate Swaps (Ungated vs Reliability-Gated)
  t1 <- proc.time()[3]
  res_sw <- optimize_hard_discrete_swaps_cpp(
    as.integer(as.factor(init_cls)) - 1L, W2_diff, Hg_diff, K_sel,
    H0 = 1.65, gamma_bal = 0.35, max_sweeps = 100L
  )
  dt_sw <- (proc.time()[3] - t1) * 1000.0
  cls_sw <- as.integer(res_sw$cls) + 1L
  ari_sw_raw <- adjustedRandIndex(y, cls_sw)
  # Gate discrete swaps when both distributional & graph gates confirm parametric reliability (g_ppc * g_graph >= 0.25)
  cls_sw_gated <- if (g_ppc * g_graph < 0.25) cls_sw else init_cls
  ari_sw_gated <- adjustedRandIndex(y, cls_sw_gated)

  rows_out[[i]] <- data.frame(
    Dataset = dn, Suite = ds$suite, K_true = length(unique(y)), K_sel = K_sel,
    Init_ARI = init_ari,
    Simplex_KL_MAP_ARI = ari_ak,
    Delta_Simplex = ari_ak - init_ari,
    Swaps_Gated_ARI = ari_sw_gated,
    Swaps_Ungated_ARI = ari_sw_raw,
    g_PPC = round(g_ppc, 3), g_Graph = round(g_graph, 3), Mean_Eta = round(mean_eta, 3),
    Swaps_Count = res_sw$swaps, Time_Simplex_ms = round(dt_ak, 1), Time_Swaps_ms = round(dt_sw, 2),
    stringsAsFactors = FALSE
  )
  cat(sprintf("  %-14s | Init=%.4f | Simplex-KL=%.4f (%+.4f) | Gated-Swaps=%.4f | g_PPC=%.3f g_Gr=%.3f (%.0f ms / %.1f ms)\n",
              dn, init_ari, ari_ak, ari_ak - init_ari, ari_sw_gated, g_ppc, g_graph, dt_ak, dt_sw))
}

df_simp <- do.call(rbind, rows_out)
write.csv(df_simp, file.path(out_data_dir, "simplex_refinement_results.csv"), row.names = FALSE)

cat("\n=== SIMPLEX & DISCRETE-SWAP REFINEMENT SUMMARY ===\n")
print(df_simp %>% group_by(Suite) %>% summarise(
  Init_DEFI_Fixed   = round(mean(Init_ARI), 4),
  Simplex_KL_LBFGS  = round(mean(Simplex_KL_MAP_ARI), 4),
  Swaps_Gated       = round(mean(Swaps_Gated_ARI), 4),
  Swaps_Ungated     = round(mean(Swaps_Ungated_ARI), 4),
  .groups = "drop"
))
cat(sprintf("Overall (14 datasets): Init=%.4f | Simplex-KL+MAP=%.4f | Gated-Swaps=%.4f\n",
            mean(df_simp$Init_ARI), mean(df_simp$Simplex_KL_MAP_ARI), mean(df_simp$Swaps_Gated_ARI)))

# =============================================================================
# Polish fig_entropy_component_diagnostic.pdf with crisp math typography
# =============================================================================
df_diag <- read.csv(file.path(out_data_dir, "entropy_component_diagnostic.csv"), stringsAsFactors = FALSE)
df_diag$Dataset <- factor(df_diag$Dataset, levels = c("TwoDiamonds (K* = 2)", "Tetra (K* = 4)"))

df_diag_long <- df_diag %>%
  pivot_longer(
    cols = c(Spectral, Partition, Relevance, Regularizers, Combined_DEFI),
    names_to = "Component", values_to = "Value"
  ) %>%
  mutate(Component = factor(Component,
    levels = c("Spectral", "Partition", "Relevance", "Regularizers", "Combined_DEFI")
  ))

mins_df <- df_diag_long %>%
  group_by(Dataset, Component) %>%
  slice_min(Value, n = 1, with_ties = FALSE) %>%
  ungroup()

math_labels <- c(
  Spectral      = expression("Spectral diff. (" * a[1] * Delta * H[2] * ")"),
  Partition     = expression("Partition entropy (" * a[2] * hat(H)[N] * ")"),
  Relevance     = expression("Relevance anchor (" * -b * hat(I)[N](T * ";" * Y) * ")"),
  Regularizers  = expression("Structural regularizers (" * Omega[reg] * ")"),
  Combined_DEFI = expression("Combined DEFI (" * hat(J)[DEFI] * ")")
)

p_diag <- ggplot(df_diag_long, aes(x = K, y = Value, color = Component, linetype = Component, linewidth = Component)) +
  geom_vline(aes(xintercept = K_true), linetype = "dashed", color = "#64748B", linewidth = 0.65) +
  geom_line() +
  geom_point(size = 2.0) +
  geom_point(data = mins_df %>% filter(Component == "Combined_DEFI"),
             size = 4.0, shape = 21, fill = "#FFFFFF", stroke = 1.4, show.legend = FALSE) +
  facet_wrap(~Dataset, scales = "free_y", ncol = 2) +
  scale_x_continuous(breaks = 2:8) +
  scale_color_manual(
    values = c(Spectral = "#1D4ED8", Partition = "#D97706", Relevance = "#0F766E", Regularizers = "#7C3AED", Combined_DEFI = "#111827"),
    labels = math_labels
  ) +
  scale_linetype_manual(
    values = c(Spectral = "longdash", Partition = "dotdash", Relevance = "dotted", Regularizers = "twodash", Combined_DEFI = "solid"),
    labels = math_labels
  ) +
  scale_linewidth_manual(
    values = c(Spectral = 0.85, Partition = 0.85, Relevance = 0.85, Regularizers = 0.85, Combined_DEFI = 1.35),
    labels = math_labels
  ) +
  labs(
    x = expression("Candidate Community Count (" * K * ")"),
    y = "Per-Observation Objective Contribution",
    color = NULL, linetype = NULL, linewidth = NULL
  ) +
  theme_minimal(base_size = 10.5) +
  theme(
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.text = element_text(size = 8.8),
    strip.text = element_text(face = "bold", size = 10.5),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#E5E7EB", linewidth = 0.35),
    panel.border = element_rect(color = "#CBD5E1", fill = NA, linewidth = 0.6),
    axis.title = element_text(face = "bold")
  ) +
  guides(color = guide_legend(nrow = 2, byrow = TRUE))

pdf(file.path(out_fig_dir, "fig_entropy_component_diagnostic.pdf"), width = 8.4, height = 4.2)
print(p_diag)
dev.off()

tryCatch({
  png(file.path(out_fig_dir, "fig_entropy_component_diagnostic.png"), width = 1680, height = 840, res = 200)
  print(p_diag)
  dev.off()
}, error = function(e) NULL)

cat("Done!\n")
