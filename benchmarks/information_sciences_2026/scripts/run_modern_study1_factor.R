#!/usr/bin/env Rscript
# =============================================================================
# Modern Study 1 Benchmark Suite (Information Sciences)
# =============================================================================
# Unified frozen-weight Diffusion-Gram Hard-DEFI (Eq. 11) on variable networks:
#   - Dissimilarity: D_var = sqrt(max(1 - |R_X|, 0)), diag = 0
#   - Self-tuning t-step Diffusion Gram kernel K^(t) + 1-step W_loc^(0)
#     with small-P variable defaults k_loc = min(3, floor(P/3)), t = 4, alpha_loc = 1.0
#   - Exact universal frozen weights omega_0 identical to Studies 2-4:
#       a1 = 1.0, a2 = 0.35, b = 0.25 (finite samples) / 0 (pop.-analytic),
#       c_var = 1.0 (K*log(P)/P), g_bal = 2.0 (tau = 0.50),
#       g_frag = 2.0 (n_min = 2), eta = 0.50
#
# Executes all four Study 1 components reproducibly:
#   1. Study 1a Population-Analytic: Full 432-condition 4x4x3x3x3 grid
#      (9 methods + diagnostic Severed-Laplacian Eq. 11 check confirming Remark 1)
#   2. Study 1a Finite-Sample Monte Carlo: Full 432-condition grid (R = 100 reps/cell,
#      N = 2000; 43,200 datasets), reporting both the 3-level core grid (243 cells)
#      and the full 4-level grid (432 cells including r = 0.9, lambda = 0.30)
#   3. Study 1b Exhaustive Stirling Partition Lattice: P in {6, 8, 12}
#      (186 / 2,794 / 700,074 total partitions; R = 100 reps each = 300 runs)
#      logging exact match, objective gap, and partition ARI
#   4. Compiled C++ Microsecond Runtime Benchmark (200 repeats, P = 20, N = 2000)
# =============================================================================

if (file.exists("helpers/Makevars")) {
  Sys.setenv(R_MAKEVARS_USER = normalizePath("helpers/Makevars"))
} else if (file.exists("../../cmaes_soft_vs_hard/Makevars")) {
  Sys.setenv(R_MAKEVARS_USER = normalizePath("../../cmaes_soft_vs_hard/Makevars"))
} else if (file.exists("DEFI_Applications/extensions/cmaes_soft_vs_hard/Makevars")) {
  Sys.setenv(R_MAKEVARS_USER = normalizePath("DEFI_Applications/extensions/cmaes_soft_vs_hard/Makevars"))
}

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(parallel)
  library(EGAnet)
  library(psych)
  library(cluster)
  library(mclust)
})

out_data_dir <- if (dir.exists("data")) "data" else "DEFI_Applications/extensions/soft_defi/HardDEFIPaper/data"
dir.create(out_data_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Compiled C++ Kernels (Diffusion-Gram DEFI-FA, Severed-Laplacian Diagnostic,
#    Exact Bit-Identical TEFI.vn, Lap.-BIC, Analytic SEM, & Stirling Enumerator)
# -----------------------------------------------------------------------------
Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <functional>

// Build self-tuning t-step PSD Diffusion Gram kernel K^(t) on D_var = sqrt(1 - |R|)
// [[Rcpp::export]]
Rcpp::List build_var_dg_cpp(const arma::mat& R_in, int k_loc = 3, int t_steps = 4, double alpha_loc = 1.0) {
    int p = R_in.n_rows;
    arma::mat dmat(p, p, arma::fill::zeros);
    for (int j = 0; j < p; ++j) {
        for (int i = j + 1; i < p; ++i) {
            double rabs = std::min(1.0, std::abs(R_in(i, j)));
            double d = std::sqrt(std::max(0.0, 1.0 - rabs));
            dmat(i, j) = d;
            dmat(j, i) = d;
        }
    }
    int k_use = std::max(1, std::min(k_loc, p - 1));
    double a_sq = std::pow(std::max(alpha_loc, 1e-6), 2);
    arma::vec sig_i(p);
    arma::umat mask(p, p, arma::fill::zeros);
    for (int i = 0; i < p; ++i) {
        arma::vec col_i = dmat.col(i);
        arma::uvec ord = arma::sort_index(col_i);
        int nb_end = std::min(k_use + 1, p);
        for (int r = 0; r < nb_end; ++r) {
            int j = ord(r);
            mask(i, j) = 1;
            mask(j, i) = 1;
        }
        double v = col_i(ord(std::min(k_use, p - 1)));
        if (!std::isfinite(v) || v <= 1e-8) {
            double fb = 1.0; int cnt = 0;
            for (int r = 0; r < p; ++r) {
                if (col_i(ord(r)) > 1e-8) { cnt++; fb = col_i(ord(r)); if (cnt == k_use) break; }
            }
            v = fb;
        }
        sig_i(i) = v;
    }
    arma::mat W_knn(p, p, arma::fill::zeros);
    for (int j = 0; j < p; ++j) {
        W_knn(j, j) = 1.0;
        for (int i = j + 1; i < p; ++i) {
            if (mask(i, j) > 0) {
                double d = dmat(i, j);
                double w = std::exp(-(d * d) / (a_sq * sig_i(i) * sig_i(j)));
                W_knn(i, j) = w;
                W_knn(j, i) = w;
            }
        }
    }
    arma::vec rs = arma::sum(W_knn, 1);
    arma::mat P_rw = W_knn;
    for (int i = 0; i < p; ++i) P_rw.row(i) /= std::max(rs(i), 1e-12);
    arma::mat Pt = arma::eye<arma::mat>(p, p);
    arma::mat base = P_rw;
    int e = std::max(1, t_steps);
    while (e > 0) {
        if ((e & 1) == 1) Pt = Pt * base;
        e >>= 1;
        if (e > 0) base = base * base;
    }
    arma::mat G = Pt * Pt.t();
    arma::vec rn = arma::sqrt(arma::clamp(G.diag(), 1e-15, 1e300));
    arma::mat K_psd = arma::clamp(G / (rn * rn.t()), 0.0, 1.0);
    K_psd = 0.5 * (K_psd + K_psd.t());
    K_psd.diag().ones();
    arma::mat W2 = K_psd % K_psd;
    double Hg = std::log2(((double)p * (double)p) / std::max(arma::accu(W2), 1e-15));
    arma::mat W_loc = W_knn;
    W_loc.diag().zeros();
    arma::vec deg = arma::sum(W_loc, 1);
    return Rcpp::List::create(Rcpp::Named("W2") = W2, Rcpp::Named("W_loc") = W_loc,
                              Rcpp::Named("deg") = deg, Rcpp::Named("Hg") = Hg);
}

// Single-candidate Diffusion-Gram Eq. (11) score on variable partition s
// [[Rcpp::export]]
double score_var_dg_one_cpp(const arma::mat& W2, const arma::mat& W_loc, const arma::vec& deg,
                            double Hg, const arma::ivec& s, const arma::ivec& y_anc,
                            double b_rel = 0.25) {
    int p = W2.n_rows;
    arma::ivec u = arma::unique(s);
    int K = u.n_elem;
    if (K < 2) return 1e9;
    double c_H = (Hg > 1e-12) ? (1.65 / Hg) : 1.0;

    arma::ivec idx_map(p);
    for (int i = 0; i < p; ++i)
        for (int c = 0; c < K; ++c)
            if (s(i) == u(c)) { idx_map(i) = c; break; }

    arma::vec nc(K, arma::fill::zeros), Tc(K, arma::fill::zeros);
    arma::vec vol_c(K, arma::fill::zeros), cut_c(K, arma::fill::zeros);
    for (int i = 0; i < p; ++i) {
        int ci = idx_map(i);
        nc(ci) += 1.0; vol_c(ci) += deg(i); Tc(ci) += W2(i, i);
        for (int j = i + 1; j < p; ++j) {
            int cj = idx_map(j);
            if (ci == cj) Tc(ci) += 2.0 * W2(i, j);
            else { double w = W_loc(i, j); cut_c(ci) += w; cut_c(cj) += w; }
        }
    }
    double spec_wc = 0.0, ncut_sum = 0.0, H_N = 0.0;
    int n_frag = 0;
    for (int c = 0; c < K; ++c) {
        double m = nc(c);
        if (m < 2.0) n_frag++;
        if (m > 1.0 && Tc(c) > 1e-15) {
            double hc = std::log2((m * m) / Tc(c));
            if (hc > 0.0) spec_wc += c_H * m * hc;
        }
        ncut_sum += (vol_c(c) > 1e-15) ? (cut_c(c) / vol_c(c)) : 1.0;
        double pc = m / (double)p;
        if (pc > 0.0) H_N -= pc * std::log(pc);
    }
    double dH_sn = (spec_wc / (double)p) - 1.65;
    double H_norm = H_N / std::log((double)K);
    double om_floor = (H_norm < 0.50) ? std::pow(0.50 - H_norm, 2) : 0.0;
    double om_frag = (double)n_frag / (double)K;
    double om_graph = ncut_sum / (double)K;

    double mi = 0.0;
    if (b_rel > 0.0 && y_anc.n_elem == (arma::uword)p) {
        arma::ivec uy = arma::unique(y_anc);
        int Ky = uy.n_elem;
        arma::mat tab(K, Ky, arma::fill::zeros);
        arma::vec py(Ky, arma::fill::zeros);
        for (int i = 0; i < p; ++i) {
            int yi = 0;
            for (int y = 0; y < Ky; ++y) if (y_anc(i) == uy(y)) { yi = y; break; }
            tab(idx_map(i), yi) += 1.0 / (double)p;
            py(yi) += 1.0 / (double)p;
        }
        for (int c = 0; c < K; ++c) {
            double pc = nc(c) / (double)p;
            for (int y = 0; y < Ky; ++y) {
                double pxy = tab(c, y);
                if (pxy > 0.0 && pc > 0.0 && py(y) > 0.0) mi += pxy * std::log(pxy / (pc * py(y)));
            }
        }
    }
    return 1.0 * dH_sn + 0.35 * H_N - b_rel * mi + ((double)K * std::log((double)p) / (double)p) +
           2.0 * om_floor + 2.0 * om_frag + 0.50 * om_graph;
}

// Diagnostic: Severed-Laplacian Eq. (11) on dense |R_X| (Theorem 1 / Remark 1 verification)
// [[Rcpp::export]]
double score_severed_lap_eq11_cpp(const arma::mat& R_in, const arma::ivec& s) {
    int p = R_in.n_rows;
    arma::mat W = arma::abs(R_in); W.diag().zeros();
    arma::vec deg = arma::sum(W, 1);
    double V = arma::accu(deg);
    double S = arma::accu(deg % deg) + arma::accu(W % W);
    arma::vec c_inc(p, arma::fill::zeros);
    double C_cut = 0.0, sum_w2 = 0.0;
    for (int j = 0; j < p; ++j) {
        int cj = s(j);
        for (int i = j + 1; i < p; ++i) {
            if (s(i) != cj) {
                double w = W(i, j);
                c_inc(i) += w; c_inc(j) += w;
                C_cut += 2.0 * w; sum_w2 += 2.0 * w * w;
            }
        }
    }
    double eps = sum_w2;
    for (int i = 0; i < p; ++i) if (c_inc(i) > 0.0) eps += 2.0 * deg(i) * c_inc(i) - c_inc(i) * c_inc(i);
    double dH2 = (C_cut > 0.0 && C_cut < V && eps < S) ? (-std::log(1.0 - eps / S) + 2.0 * std::log(1.0 - C_cut / V)) : 0.0;
    arma::ivec u = arma::unique(s); int K = u.n_elem;
    double ncut = 0.0, H_N = 0.0; int n_frag = 0;
    for (int c = 0; c < K; ++c) {
        double m = 0.0, vc = 0.0, cc = 0.0;
        for (int i = 0; i < p; ++i) if (s(i) == u(c)) { m += 1.0; vc += deg(i); cc += c_inc(i); }
        if (m < 2.0) n_frag++;
        ncut += (vc > 1e-12) ? (cc / vc) : 1.0;
        double pc = m / (double)p; if (pc > 0.0) H_N -= pc * std::log(pc);
    }
    double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
    double om_floor = (H_norm < 0.50) ? std::pow(0.50 - H_norm, 2) : 0.0;
    return 1.0 * dH2 + 0.35 * H_N + ((double)K * std::log((double)p) / (double)p) +
           2.0 * om_floor + 2.0 * ((double)n_frag / std::max(K, 1)) + 0.50 * (ncut / std::max(K, 1));
}

// Bit-identical to EGAnet::tefi(R, structure)$VN.Entropy.Fit (verified diff < 5e-14)
// [[Rcpp::export]]
double tefi_vn_exact_cpp(const arma::mat& R_in, const arma::ivec& s) {
    const double inv_log_base = 1.0 / std::log(2.718282);
    auto mat_ent = [&](const arma::mat& M) -> double {
        int m = M.n_cols;
        if (m <= 0) return 0.0;
        double inv_m = 1.0 / (double)m;
        double h = 0.0;
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < m; ++i) {
                double d = M(i, j) * inv_m;
                if (d > 0.0) h -= d * std::log(d) * inv_log_base;
            }
        }
        return h;
    };
    arma::mat Ra = arma::abs(R_in);
    double H_vn = mat_ent(Ra);
    arma::ivec u = arma::unique(s);
    int K = u.n_elem;
    double sum_H = 0.0;
    for (int c = 0; c < K; ++c) {
        arma::uvec idx = arma::find(s == u(c));
        sum_H += mat_ent(Ra.submat(idx, idx));
    }
    double mean_H = sum_H / (double)K;
    return (mean_H - H_vn) + (H_vn - sum_H) * std::sqrt((double)K);
}

// Bit-identical to Defi.index(method="laplacian", alpha=1, penalty="bic") baseline
// [[Rcpp::export]]
double lap_bic_exact_cpp(const arma::mat& R_in, const arma::ivec& s, double n_sample) {
    int p = R_in.n_cols;
    arma::ivec u = arma::unique(s);
    int K = u.n_elem;
    double sum_H = 0.0;
    for (int c = 0; c < K; ++c) {
        arma::uvec idx = arma::find(s == u(c));
        if (idx.n_elem > 1) {
            arma::mat W = arma::abs(R_in.submat(idx, idx));
            W.diag().zeros();
            arma::mat L = -W;
            L.diag() = arma::sum(W, 1);
            arma::vec ev;
            arma::eig_sym(ev, L);
            double sv = 0.0;
            for (arma::uword i = 0; i < ev.n_elem; ++i) if (ev(i) > 1e-10) sv += ev(i);
            if (sv > 1e-15) {
                double h = 0.0;
                for (arma::uword i = 0; i < ev.n_elem; ++i) {
                    if (ev(i) > 1e-10) {
                        double pr = ev(i) / sv;
                        if (pr > 1e-15) h -= pr * std::log2(pr);
                    }
                }
                sum_H += h;
            }
        }
    }
    return (sum_H / (double)K) * (double)p + (double)K * std::log(n_sample);
}

// Analytic PCA-implied SEM fit indices (CFI, TLI, RMSEA, SRMR) matching ZFactorAnalysisv3
// [[Rcpp::export]]
Rcpp::NumericVector sem_fit_k_cpp(const arma::mat& L, const arma::mat& S, double n_obs) {
    int p = S.n_rows;
    int k = L.n_cols;
    arma::mat R = L * L.t();
    arma::vec uniq = arma::clamp(1.0 - R.diag(), 1e-5, 1.0);
    R.diag() += uniq;
    // cov2cor
    arma::vec sd_r = arma::sqrt(arma::clamp(R.diag(), 1e-15, 1e300));
    R = R / (sd_r * sd_r.t());
    R.diag().ones();

    double logdetR = 0.0, signR = 0.0, logdetS = 0.0, signS = 0.0;
    arma::log_det(logdetR, signR, R);
    arma::log_det(logdetS, signS, S);
    if (signR <= 0.0 || signS <= 0.0 || !std::isfinite(logdetR) || !std::isfinite(logdetS)) {
        return Rcpp::NumericVector::create(NA_REAL, NA_REAL, NA_REAL, NA_REAL);
    }
    arma::mat Rinv;
    if (!arma::inv_sympd(Rinv, 0.5 * (R + R.t()))) {
        return Rcpp::NumericVector::create(NA_REAL, NA_REAL, NA_REAL, NA_REAL);
    }
    double tr_SRinv = arma::accu(S % Rinv);
    double baseline_df = 0.5 * (double)p * ((double)p - 1.0);
    double baseline_chisq = n_obs * (-logdetS);
    double df_k = std::max(std::floor(0.5 * (std::pow((double)(p - k), 2) - (double)(p + k))), 1.0);
    double chisq = n_obs * (logdetR + tr_SRinv - logdetS - (double)p);
    double chi_max = std::max(chisq - df_k, 0.0);
    double base_chi_max = std::max(baseline_chisq - baseline_df, 1e-12);
    double cfi = 1.0 - (chi_max / base_chi_max);
    double tli = ((baseline_chisq / baseline_df) - (chisq / df_k)) / std::max((baseline_chisq / baseline_df) - 1.0, 1e-12);
    double rmsea = std::sqrt(std::max(chi_max / (n_obs * df_k), 0.0));
    double ssq = 0.0; int cnt = 0;
    for (int j = 0; j < p; ++j) for (int i = j + 1; i < p; ++i) { double d = R(i, j) - S(i, j); ssq += d * d; cnt++; }
    double srmr = std::sqrt(ssq / std::max(cnt, 1));
    return Rcpp::NumericVector::create(cfi, tli, rmsea, srmr);
}

// Fast C++ exhaustive Stirling enumerator for Study 1b (up to 700,074 partitions)
// [[Rcpp::export]]
Rcpp::List enumerate_stirling_defi_cpp(const arma::mat& W2, const arma::mat& W_loc, const arma::vec& deg,
                                       double Hg, const arma::ivec& y_anc, const arma::ivec& true_s,
                                       int K_min = 2, int K_max = 4, bool require_min2 = true, double b_rel = 0.25) {
    int p = W2.n_rows;
    double c_H = (Hg > 1e-12) ? (1.65 / Hg) : 1.0;
    double logp_over_p = std::log((double)p) / (double)p;
    int ky_max = (y_anc.n_elem == (arma::uword)p) ? y_anc.max() : 0;
    arma::vec py(std::max(ky_max, 1), arma::fill::zeros);
    if (ky_max > 0) for (int i = 0; i < p; ++i) py(y_anc(i) - 1) += 1.0 / (double)p;

    std::vector<int> s(p, 0), best_s(p, 0);
    double best_val = 1e30;
    long long n_total = 0, n_admissible = 0;
    double nc[8], Tc[8], vol_c[8], cut_c[8], tab[8][8];

    auto eval_vec = [&](const std::vector<int>& sv, int K) -> double {
        for (int c = 0; c < K; ++c) { nc[c] = 0.0; Tc[c] = 0.0; vol_c[c] = 0.0; cut_c[c] = 0.0; }
        for (int i = 0; i < p; ++i) nc[sv[i]] += 1.0;
        int n_frag = 0;
        for (int c = 0; c < K; ++c) if (nc[c] < 2.0) n_frag++;
        for (int i = 0; i < p; ++i) {
            int ci = sv[i]; vol_c[ci] += deg(i); Tc[ci] += W2(i, i);
            for (int j = i + 1; j < p; ++j) {
                int cj = sv[j];
                if (ci == cj) Tc[ci] += 2.0 * W2(i, j);
                else { double w = W_loc(i, j); cut_c[ci] += w; cut_c[cj] += w; }
            }
        }
        double spec_wc = 0.0, ncut_sum = 0.0, H_N = 0.0;
        for (int c = 0; c < K; ++c) {
            double m = nc[c];
            if (m > 1.0 && Tc[c] > 1e-15) {
                double hc = std::log2((m * m) / Tc[c]);
                if (hc > 0.0) spec_wc += c_H * m * hc;
            }
            ncut_sum += (vol_c[c] > 1e-15) ? (cut_c[c] / vol_c[c]) : 1.0;
            double pc = m / (double)p; if (pc > 0.0) H_N -= pc * std::log(pc);
        }
        double dH_sn = (spec_wc / (double)p) - 1.65;
        double H_norm = (K > 1) ? (H_N / std::log((double)K)) : 1.0;
        double om_floor = (H_norm < 0.50) ? std::pow(0.50 - H_norm, 2) : 0.0;
        double mi = 0.0;
        if (b_rel > 0.0 && ky_max > 0) {
            for (int c = 0; c < K; ++c) for (int y = 0; y < ky_max; ++y) tab[c][y] = 0.0;
            for (int i = 0; i < p; ++i) tab[sv[i]][y_anc(i) - 1] += 1.0 / (double)p;
            for (int c = 0; c < K; ++c) {
                double pc = nc[c] / (double)p;
                for (int y = 0; y < ky_max; ++y) {
                    double pxy = tab[c][y];
                    if (pxy > 0.0 && pc > 0.0 && py(y) > 0.0) mi += pxy * std::log(pxy / (pc * py(y)));
                }
            }
        }
        return 1.0 * dH_sn + 0.35 * H_N - b_rel * mi + (double)K * logp_over_p +
               2.0 * om_floor + 2.0 * ((double)n_frag / (double)K) + 0.50 * (ncut_sum / (double)K);
    };

    std::vector<int> ts_v(p);
    int K_true = 0;
    for (int i = 0; i < p; ++i) { ts_v[i] = true_s(i) - 1; K_true = std::max(K_true, true_s(i)); }
    double true_val = eval_vec(ts_v, K_true);

    std::function<void(int, int)> dfs = [&](int pos, int max_used) {
        if (pos == p) {
            int K = max_used + 1;
            if (K >= K_min && K <= K_max) {
                n_total++;
                if (require_min2) {
                    for (int c = 0; c < K; ++c) nc[c] = 0.0;
                    for (int i = 0; i < p; ++i) nc[s[i]] += 1.0;
                    for (int c = 0; c < K; ++c) if (nc[c] < 2.0) return;
                }
                n_admissible++;
                double v = eval_vec(s, K);
                if (v < best_val) { best_val = v; best_s = s; }
            }
            return;
        }
        int limit = std::min(max_used + 1, K_max - 1);
        for (int v = 0; v <= limit; ++v) {
            s[pos] = v;
            dfs(pos + 1, std::max(max_used, v));
        }
    };
    s[0] = 0;
    dfs(1, 0);

    arma::ivec out_s(p);
    for (int i = 0; i < p; ++i) out_s(i) = best_s[i] + 1;
    return Rcpp::List::create(Rcpp::Named("best_s") = out_s, Rcpp::Named("best_val") = best_val,
                              Rcpp::Named("true_val") = true_val, Rcpp::Named("obj_gap") = true_val - best_val,
                              Rcpp::Named("n_total") = (double)n_total, Rcpp::Named("n_admissible") = (double)n_admissible);
}

// Fast C++ 7-candidate DEFI-FA sweep timing kernel (DG construction + 7 candidate evaluations)
// [[Rcpp::export]]
int defi_fa_sweep_fast_cpp(const arma::mat& R_in, const arma::imat& cand_S, int k_loc = 3, int t_steps = 4) {
    Rcpp::List dg = build_var_dg_cpp(R_in, k_loc, t_steps, 1.0);
    arma::mat W2 = dg["W2"];
    arma::mat W_loc = dg["W_loc"];
    arma::vec deg = dg["deg"];
    double Hg = dg["Hg"];
    arma::ivec empty_y;
    int nc = cand_S.n_cols;
    double best_v = 1e30; int best_i = 0;
    for (int j = 0; j < nc; ++j) {
        double v = score_var_dg_one_cpp(W2, W_loc, deg, Hg, cand_S.col(j), empty_y, 0.0);
        if (v < best_v) { best_v = v; best_i = j; }
    }
    return best_i;
}
')

# -----------------------------------------------------------------------------
# 2. Shared Data Generator & Precomputed Parallel Analysis 95th-Percentile Null
# -----------------------------------------------------------------------------
# Exact PSD factor correlation matrix (4 factors x 5 items = 20).
# cross_sd = 0 gives exact simple structure (strictly PSD for all lam, rho <= 0.90);
# cross_sd = 0.05 draws realistic mean-zero N(0, 0.05^2) cross-loadings per replicate.
make_factor_chol <- function(lam, rho, K = 4L, vars = 5L, cross_sd = 0.0) {
  p <- K * vars
  L <- if (cross_sd > 0.0) matrix(rnorm(p * K, 0.0, cross_sd), p, K) else matrix(0.0, p, K)
  for (f in seq_len(K)) L[((f - 1L) * vars + 1L):(f * vars), f] <- lam
  Phi <- matrix(rho, K, K); diag(Phi) <- 1.0
  Sig <- L %*% Phi %*% t(L)
  max_c <- max(diag(Sig))
  if (max_c >= 0.95) {
    L <- L * sqrt(0.95 / max_c)
    Sig <- L %*% Phi %*% t(L)
  }
  diag(Sig) <- 1.0
  Sig <- 0.5 * (Sig + t(Sig))
  ev_s <- eigen(Sig, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev_s) <= 1e-6) {
    # Rescale off-diagonals mildly only if random cross-loadings broke PD
    Sig <- 0.98 * Sig + 0.02 * diag(p)
  }
  chol(Sig)
}

# Jones-Pewsey sinh-arcsinh skew & kurtosis distortion + optional discretization
# skew_lvl in {-2, 0, 2} -> eps in {-0.55, 0, +0.55}
# kurt_lvl in {-2 (Light), 0 (Meso), 2 (Heavy)} -> delta in {1.8, 1.0, 0.55}
transform_data <- function(Z_base, L_chol, skew_lvl, kurt_lvl, cat_lvl) {
  X <- Z_base %*% L_chol
  eps_s <- if (skew_lvl == 0) 0.0 else if (skew_lvl > 0) 0.55 else -0.55
  del_k <- if (kurt_lvl == 0) 1.0 else if (kurt_lvl > 0) 0.55 else 1.80
  if (eps_s != 0.0 || del_k != 1.0) {
    X <- sinh(del_k * (asinh(X) + eps_s))
  }
  if (is.finite(cat_lvl)) {
    k_c <- as.integer(cat_lvl)
    probs <- seq(1 / k_c, 1 - 1 / k_c, length.out = k_c - 1L)
    for (j in seq_len(ncol(X))) {
      qs <- quantile(X[, j], probs = probs, names = FALSE)
      X[, j] <- findInterval(X[, j], qs) + 1.0
    }
  }
  X
}

build_feat_anchor_Y <- function(R_jit, max_k = 8L) {
  p <- ncol(R_jit)
  Df <- as.dist(sqrt(pmax(1 - abs(R_jit), 0)))
  hc <- hclust(Df, method = "ward.D2")
  k_hi <- min(max_k, floor(p / 2))
  bs <- -Inf; by <- cutree(hc, k = 2L)
  for (k in 2:k_hi) {
    cl <- cutree(hc, k = k)
    if (min(table(cl)) < 2L) next
    sv <- mean(silhouette(cl, Df)[, "sil_width"])
    if (is.finite(sv) && sv > bs) { bs <- sv; by <- cl }
  }
  as.integer(by)
}

smc_eigenvalues <- function(R) {
  R <- 0.5 * (R + t(R)); diag(R) <- 1.0
  Ri <- tryCatch(solve(R), error = function(e) solve(R + diag(1e-6, ncol(R))))
  smc <- pmax(pmin(1.0 - 1.0 / pmax(diag(Ri), 1e-12), 1.0), 0.0)
  R_red <- R; diag(R_red) <- smc
  eigen(R_red, symmetric = TRUE, only.values = TRUE)$values
}

first_crossing_pa <- function(ev, null_ev) {
  idx <- which(ev <= null_ev)
  if (length(idx) == 0L) length(ev) else as.integer(idx[1L] - 1L)
}

# Precompute 95th percentile null eigenvalues for Common-Factor (SMC) and PCA Parallel Analysis (N = 2000, P = 20, B = 500)
set.seed(23L)
pa_pc_mat <- matrix(0.0, 500L, 20L)
pa_fa_mat <- matrix(0.0, 500L, 20L)
for (b in seq_len(500L)) {
  Rb <- cor(matrix(rnorm(2000L * 20L), 2000L, 20L))
  pa_pc_mat[b, ] <- eigen(Rb, symmetric = TRUE, only.values = TRUE)$values
  pa_fa_mat[b, ] <- smc_eigenvalues(Rb)
}
pa_pc_null_95 <- apply(pa_pc_mat, 2, quantile, probs = 0.95, names = FALSE)
pa_fa_null_95 <- apply(pa_fa_mat, 2, quantile, probs = 0.95, names = FALSE)

eval_all9_on_R <- function(R, n_obs = 2000L, R_jit = NULL, b_rel = 0.0, run_diag_lap = FALSE) {
  p <- ncol(R)
  R <- 0.5 * (R + t(R)); diag(R) <- 1.0
  ev <- eigen(R, symmetric = TRUE)
  vals <- pmax(ev$values, 0.0)

  # Unconstrained baselines (exact first-crossing common-factor SMC PA matching psych::fa.parallel)
  k_kaiser <- sum(vals > 1.0)
  k_pa     <- first_crossing_pa(smc_eigenvalues(R), pa_fa_null_95)
  k_pa_pc  <- first_crossing_pa(vals, pa_pc_null_95)
  k_tmfg   <- tryCatch(
    as.integer(EGAnet::EGA(R, n = n_obs, model = "TMFG", plot.EGA = FALSE, verbose = FALSE)$n.dim),
    error = function(e) NA_integer_
  )

  # Build Diffusion-Gram on variable dissimilarity (k_loc = 3, t = 4)
  k_loc <- min(3L, as.integer(floor(p / 3L)))
  dg <- build_var_dg_cpp(R, k_loc = k_loc, t_steps = 4L, alpha_loc = 1.0)
  y_anc <- if (b_rel > 0.0 && !is.null(R_jit)) build_feat_anchor_Y(R_jit, max_k = 8L) else integer(0)

  ks <- 2:8
  s_defi <- rep(Inf, length(ks))
  s_tefi <- rep(Inf, length(ks))
  s_lapb <- rep(Inf, length(ks))
  s_dlap <- rep(Inf, length(ks))
  s_cfi  <- rep(-Inf, length(ks))
  s_tli  <- rep(-Inf, length(ks))
  s_rmsea <- rep(Inf, length(ks))
  s_srmr <- rep(Inf, length(ks))

  for (i in seq_along(ks)) {
    k <- ks[i]
    Lk <- ev$vectors[, seq_len(k), drop = FALSE] %*% diag(sqrt(vals[seq_len(k)]), nrow = k)
    rot <- tryCatch(unclass(stats::varimax(Lk)$loadings), error = function(e) Lk)
    loads <- rot[, order(colSums(rot^2), decreasing = TRUE), drop = FALSE]
    st <- as.integer(apply(abs(loads), 1, which.max))
    if (length(unique(st)) == k && min(table(st)) >= 2L) {
      s_defi[i] <- score_var_dg_one_cpp(dg$W2, dg$W_loc, dg$deg, dg$Hg, st, y_anc, b_rel = b_rel)
      s_tefi[i] <- tefi_vn_exact_cpp(R, st)
      s_lapb[i] <- lap_bic_exact_cpp(R, st, n_obs)
      if (run_diag_lap) s_dlap[i] <- score_severed_lap_eq11_cpp(R, st)
    }
    sem <- sem_fit_k_cpp(loads, R, n_obs)
    if (is.finite(sem[1])) s_cfi[i]   <- sem[1]
    if (is.finite(sem[2])) s_tli[i]   <- sem[2]
    if (is.finite(sem[3])) s_rmsea[i] <- sem[3]
    if (is.finite(sem[4])) s_srmr[i]  <- sem[4]
  }
  k_defi  <- ks[which.min(s_defi)]
  k_tefi  <- ks[which.min(s_tefi)]
  k_lapb  <- ks[which.min(s_lapb)]
  k_dlap  <- if (run_diag_lap) ks[which.min(s_dlap)] else NA_integer_
  k_cfi   <- if (any(is.finite(s_cfi))) ks[which.max(s_cfi)] else NA_integer_
  k_tli   <- if (any(is.finite(s_tli))) ks[which.max(s_tli)] else NA_integer_
  k_rmsea <- if (any(is.finite(s_rmsea))) ks[which.min(s_rmsea)] else NA_integer_
  k_srmr  <- if (any(is.finite(s_srmr))) ks[which.min(s_srmr)] else NA_integer_

  c(k_defi = k_defi, k_tmfg = k_tmfg, k_pa = k_pa, k_pa_pc = k_pa_pc, k_kaiser = k_kaiser,
    k_tefi = k_tefi, k_lapb = k_lapb, k_cfi = k_cfi, k_tli = k_tli,
    k_rmsea = k_rmsea, k_srmr = k_srmr, k_dlap = k_dlap)
}

# -----------------------------------------------------------------------------
# 3. PART 1: Study 1a Population-Analytic Full 432-Condition Grid (N_asymp=50,000)
# -----------------------------------------------------------------------------
cat("=== PART 1: Study 1a Population-Analytic (432 conditions, N_asymp = 50,000) ===\n")
t_p1 <- proc.time()[["elapsed"]]
grid432 <- expand.grid(
  correlations = c(0.3, 0.5, 0.7, 0.9),
  loadings = c(0.30, 0.50, 0.70, 0.90),
  variable_categories = c(2, 5, Inf),
  skewness = c(-2, 0, 2),
  kurtosis = c(-2, 0, 2)
)
grid432$Scale <- ifelse(grid432$variable_categories == 2, "Binary",
                 ifelse(grid432$variable_categories == 5, "Ordinal (5-pt)", "Continuous"))
grid432$Kurt_Label <- ifelse(grid432$kurtosis == -2, "Light",
                      ifelse(grid432$kurtosis == 0, "Mesokurtic", "Heavy"))

# Common-random-numbers asymptotic standard normal draw (50,000 x 20) for zero MC jitter
set.seed(23L)
Z_asymp <- matrix(rnorm(50000L * 20L), 50000L, 20L)

# Pre-cache 16 exact simple-structure population Cholesky factors (strictly PSD for all lam, rho <= 0.90)
chol_cache <- list()
for (lam in c(0.30, 0.50, 0.70, 0.90)) {
  for (rho in c(0.3, 0.5, 0.7, 0.9)) {
    chol_cache[[paste(lam, rho, sep = "_")]] <- make_factor_chol(lam, rho, cross_sd = 0.0)
  }
}

n_cores <- min(12L, max(1L, parallel::detectCores() - 2L))
pa_res_list <- parallel::mclapply(seq_len(nrow(grid432)), function(i) {
  g <- grid432[i, ]
  Lc <- chol_cache[[paste(g$loadings, g$correlations, sep = "_")]]
  X_a <- transform_data(Z_asymp, Lc, g$skewness, g$kurtosis, g$variable_categories)
  R_a <- cor(X_a)
  res <- eval_all9_on_R(R_a, n_obs = 2000L, R_jit = NULL, b_rel = 0.0, run_diag_lap = TRUE)
  c(cond_id = i, res)
}, mc.cores = n_cores)

pa_mat <- do.call(rbind, pa_res_list)
pa_df <- cbind(grid432, as.data.frame(pa_mat[, -1, drop = FALSE]))
# Exact recovery indicators (K* = 4)
meth_cols <- c("k_defi", "k_tmfg", "k_pa", "k_pa_pc", "k_kaiser", "k_tefi", "k_lapb", "k_cfi", "k_tli", "k_rmsea", "k_srmr", "k_dlap")
for (mc in meth_cols) pa_df[[sub("^k_", "acc_", mc)]] <- as.integer(!is.na(pa_df[[mc]]) & pa_df[[mc]] == 4L)
pa_df$delta_k_defi <- pa_df$k_defi - 4L
write.csv(pa_df, file.path(out_data_dir, "study1a_pop_analytic_432.csv"), row.names = FALSE)

cat(sprintf("Part 1 completed in %.1fs\n", proc.time()[["elapsed"]] - t_p1))
print_marginals <- function(df, title) {
  acc_cols <- c("acc_defi", "acc_tmfg", "acc_pa", "acc_pa_pc", "acc_kaiser", "acc_tefi", "acc_lapb", "acc_cfi", "acc_tli", "acc_rmsea", "acc_srmr")
  cat("\n---", title, sprintf("(n=%d) ---\n", nrow(df)))
  ov <- round(100 * colMeans(df[, acc_cols], na.rm = TRUE), 1)
  cat("Overall (%):", paste(sprintf("%s=%.1f", sub("acc_", "", acc_cols), ov), collapse = " | "), "\n")
  if ("acc_dlap" %in% names(df)) cat(sprintf("Diagnostic Severed-Laplacian Eq.11 (Remark 1): %.1f%%\n", 100 * mean(df$acc_dlap, na.rm = TRUE)))
  cat(sprintf("DEFI-FA mean Delta_K = %+.3f (exact = %.1f/%d)\n", mean(df$delta_k_defi), sum(df$acc_defi), nrow(df)))
  for (ax in c("correlations", "loadings", "Scale", "skewness", "Kurt_Label")) {
    agg <- aggregate(df[, acc_cols], by = list(Level = df[[ax]]), FUN = function(z) round(100 * mean(z, na.rm = TRUE), 1))
    cat("By", ax, ":\n"); print(agg, row.names = FALSE)
  }
}
print_marginals(pa_df, "Study 1a Population-Analytic (432 conditions)")

# -----------------------------------------------------------------------------
# 4. PART 2: Study 1a Finite-Sample Monte Carlo (Full 432 conditions x R = 100!)
# -----------------------------------------------------------------------------
cat("\n=== PART 2: Study 1a Finite-Sample Monte Carlo (432 conds x R = 100 = 43,200 runs, N = 2000) ===\n")
t_p2 <- proc.time()[["elapsed"]]
R_mc <- 100L
mc_cell_list <- parallel::mclapply(seq_len(nrow(grid432)), function(i) {
  g <- grid432[i, ]
  set.seed(230000L + i * 1000L)
  acc_sums <- numeric(11L)
  names(acc_sums) <- c("defi", "tmfg", "pa", "pa_pc", "kaiser", "tefi", "lapb", "cfi", "tli", "rmsea", "srmr")
  dk_sum <- 0.0
  for (rep_i in seq_len(R_mc)) {
    # Draw fresh mean-zero N(0, 0.05^2) cross-loadings per finite-sample replicate
    Lc_r <- make_factor_chol(g$loadings, g$correlations, cross_sd = 0.05)
    Z_r <- matrix(rnorm(2000L * 20L), 2000L, 20L)
    X_r <- transform_data(Z_r, Lc_r, g$skewness, g$kurtosis, g$variable_categories)
    R_r <- cor(X_r)
    sds <- apply(X_r, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
    X_j <- X_r + matrix(rnorm(2000L * 20L), 2000L, 20L) * matrix(0.1 * sds, 2000L, 20L, byrow = TRUE)
    R_j <- cor(X_j)
    res <- eval_all9_on_R(R_r, n_obs = 2000L, R_jit = R_j, b_rel = 0.25, run_diag_lap = FALSE)
    ks_v <- res[c("k_defi", "k_tmfg", "k_pa", "k_pa_pc", "k_kaiser", "k_tefi", "k_lapb", "k_cfi", "k_tli", "k_rmsea", "k_srmr")]
    acc_sums <- acc_sums + as.numeric(!is.na(ks_v) & ks_v == 4L)
    dk_sum <- dk_sum + (res["k_defi"] - 4.0)
  }
  c(acc_sums / R_mc, delta_k_defi = dk_sum / R_mc)
}, mc.cores = n_cores)

mc_mat <- do.call(rbind, mc_cell_list)
colnames(mc_mat)[1:11] <- paste0("acc_", colnames(mc_mat)[1:11])
mc_df <- cbind(grid432, as.data.frame(mc_mat))
write.csv(mc_df, file.path(out_data_dir, "study1a_mc_432_cells.csv"), row.names = FALSE)
cat(sprintf("Part 2 completed in %.1fs\n", proc.time()[["elapsed"]] - t_p2))

mc_core <- mc_df[mc_df$correlations <= 0.7 & mc_df$loadings >= 0.50, ]
print_marginals(mc_core, "Study 1a Finite-Sample MC: 3-Level Core Grid (243 cells x 100 reps)")
print_marginals(mc_df,   "Study 1a Finite-Sample MC: Full 432-Cell Grid (432 cells x 100 reps)")

# -----------------------------------------------------------------------------
# 5. PART 3: Study 1b Exhaustive Stirling Lattice (P in {6, 8, 12}, R = 100 each)
# -----------------------------------------------------------------------------
cat("\n=== PART 3: Study 1b Exhaustive Stirling Lattice Enumeration (P = 6, 8, 12 x R = 100) ===\n")
t_p3 <- proc.time()[["elapsed"]]
stirling_cfgs <- list(
  list(P = 6L,  K0 = 2L, vars = 3L, K_max = 4L, k_loc = 2L),
  list(P = 8L,  K0 = 2L, vars = 4L, K_max = 4L, k_loc = 2L),
  list(P = 12L, K0 = 3L, vars = 4L, K_max = 4L, k_loc = 3L)
)
same_part <- function(a, b) all(match(a, unique(a)) == match(b, unique(b)))

s1b_rows <- list()
for (cfg in stirling_cfgs) {
  ts <- rep(seq_len(cfg$K0), each = cfg$vars)
  runs <- parallel::mclapply(1:100, function(r) {
    set.seed(50000L + cfg$P * 1000L + r)
    # Match exact Study 1b latentFactoR generator (loadings U[0.60, 0.80], r = 0.70, cross = 0, N = 1000)
    sim <- latentFactoR::simulate_factors(
      factors = cfg$K0, variables = cfg$vars, loadings = 0.70,
      cross_loadings = 0.0, correlations = 0.70, sample_size = 1000L
    )
    X <- as.matrix(sim$data)
    R <- cor(X)
    dg <- build_var_dg_cpp(R, k_loc = cfg$k_loc, t_steps = 4L, alpha_loc = 1.0)
    sds <- apply(X, 2, sd); sds[!is.finite(sds) | sds <= 1e-10] <- 1.0
    Xj <- X + matrix(rnorm(1000L * cfg$P), 1000L, cfg$P) * matrix(0.1 * sds, 1000L, cfg$P, byrow = TRUE)
    ya <- build_feat_anchor_Y(cor(Xj), max_k = cfg$K_max)

    # Exhaustively score ALL 186 / 2,794 / 700,074 Stirling partitions (require_min2 = FALSE,
    # relying purely on DEFI's own structural fragmentation & balance penalties!)
    r25 <- enumerate_stirling_defi_cpp(dg$W2, dg$W_loc, dg$deg, dg$Hg, as.integer(ya), as.integer(ts), 2L, cfg$K_max, FALSE, 0.25)
    r00 <- enumerate_stirling_defi_cpp(dg$W2, dg$W_loc, dg$deg, dg$Hg, integer(0),     as.integer(ts), 2L, cfg$K_max, FALSE, 0.0)
    data.frame(
      P = cfg$P, K0 = cfg$K0, rep = r,
      n_total = r25$n_total, n_admissible = r25$n_admissible,
      exact_b25 = as.integer(same_part(r25$best_s, ts)),
      ari_b25   = adjustedRandIndex(r25$best_s, ts),
      gap_b25   = r25$obj_gap,
      exact_b00 = as.integer(same_part(r00$best_s, ts)),
      ari_b00   = adjustedRandIndex(r00$best_s, ts),
      gap_b00   = r00$obj_gap
    )
  }, mc.cores = n_cores)
  df_p <- do.call(rbind, runs)
  s1b_rows[[length(s1b_rows) + 1L]] <- df_p
  miss25 <- df_p[df_p$exact_b25 == 0L, ]
  cat(sprintf("  P=%2d (total=%7.0f, adm=%6.0f): b=0.25 Exact=%5.1f%% (ARI=%.4f, miss_gap=%.4f, miss_ARI=%.4f) | b=0 Exact=%5.1f%% (ARI=%.4f)\n",
              cfg$P, df_p$n_total[1], df_p$n_admissible[1],
              100 * mean(df_p$exact_b25), mean(df_p$ari_b25),
              if (nrow(miss25) > 0) mean(miss25$gap_b25) else 0.0,
              if (nrow(miss25) > 0) mean(miss25$ari_b25) else 1.0,
              100 * mean(df_p$exact_b00), mean(df_p$ari_b00)))
}
s1b_all <- do.call(rbind, s1b_rows)
write.csv(s1b_all, file.path(out_data_dir, "study1b_stirling_modern.csv"), row.names = FALSE)
cat(sprintf("Overall Study 1b (300 runs): b=0.25 Exact=%.1f%% (ARI=%.4f) | b=0 Exact=%.1f%% (ARI=%.4f) [%.1fs]\n",
            100 * mean(s1b_all$exact_b25), mean(s1b_all$ari_b25),
            100 * mean(s1b_all$exact_b00), mean(s1b_all$ari_b00),
            proc.time()[["elapsed"]] - t_p3))

# -----------------------------------------------------------------------------
# 6. PART 4: Microsecond Runtime Benchmark (P = 20, N = 2000, 200 repeats)
# -----------------------------------------------------------------------------
cat("\n=== PART 4: Runtime Benchmark (P = 20, N = 2000, 200 repeats) ===\n")
set.seed(23L)
Lc_t <- make_factor_chol(0.70, 0.50)
X_t <- matrix(rnorm(2000L * 20L), 2000L, 20L) %*% Lc_t
R_t <- cor(X_t)
ev_t <- eigen(R_t, symmetric = TRUE); vals_t <- pmax(ev_t$values, 0)
cand_S <- matrix(0L, 20L, 7L)
loads_l <- list()
for (i in 1:7) {
  k <- i + 1L
  Lk <- ev_t$vectors[, 1:k, drop = FALSE] %*% diag(sqrt(vals_t[1:k]), nrow = k)
  rot <- unclass(stats::varimax(Lk)$loadings)
  loads_l[[i]] <- rot
  cand_S[, i] <- as.integer(apply(abs(rot), 1, which.max))
}
dg_t <- build_var_dg_cpp(R_t, 3L, 4L, 1.0)
empty_y <- integer(0)

bench_us <- function(expr, reps = 200L) {
  # Warmup
  force(expr)
  ts <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    eval(substitute(expr))
    ts[i] <- (proc.time()[["elapsed"]] - t0) * 1e6
  }
  median(ts)
}
# Batch micro-operations so timer resolution (microseconds) is exact
bench_batch_us <- function(fn, n_inner = 200L, n_outer = 25L) {
  fn()
  ts <- numeric(n_outer)
  for (o in seq_len(n_outer)) {
    t0 <- proc.time()[["elapsed"]]
    for (i in seq_len(n_inner)) fn()
    ts[o] <- (proc.time()[["elapsed"]] - t0) * 1e6 / n_inner
  }
  median(ts)
}

us_defi_one   <- bench_batch_us(function() score_var_dg_one_cpp(dg_t$W2, dg_t$W_loc, dg_t$deg, dg_t$Hg, cand_S[, 3], empty_y, 0.0), 20000L, 25L)
us_defi_sweep <- bench_batch_us(function() defi_fa_sweep_fast_cpp(R_t, cand_S, 3L, 4L), 5000L, 25L)
us_kaiser     <- bench_batch_us(function() sum(eigen(R_t, symmetric = TRUE, only.values = TRUE)$values > 1.0), 5000L, 25L)
us_tefi_cpp   <- bench_batch_us(function() for (j in 1:7) tefi_vn_exact_cpp(R_t, cand_S[, j]), 5000L, 25L)
us_sem_cpp    <- bench_batch_us(function() for (j in 1:7) sem_fit_k_cpp(loads_l[[j]], R_t, 2000), 2000L, 25L)
us_tefi_ega   <- bench_batch_us(function() for (j in 1:7) EGAnet::tefi(R_t, structure = cand_S[, j], verbose = FALSE), 50L, 15L)
us_tmfg       <- bench_batch_us(function() EGAnet::EGA(R_t, n = 2000L, model = "TMFG", plot.EGA = FALSE, verbose = FALSE), 20L, 15L)
us_pa_psych   <- bench_batch_us(function() suppressMessages(suppressWarnings(psych::fa.parallel(R_t, n.obs = 2000L, plot = FALSE))), 2L, 7L)

rt_df <- data.frame(
  Method = c("DEFI-FA Single Eval (C++)", "DEFI-FA Full 7-K Sweep (C++)", "Kaiser Eigenvalues",
             "TEFI.vn 7-K Sweep (C++)", "Analytic SEM 7-K Sweep (C++)", "TEFI.vn 7-K Sweep (EGAnet)",
             "EGA-TMFG", "Parallel Analysis (psych)"),
  Median_us = c(us_defi_one, us_defi_sweep, us_kaiser, us_tefi_cpp, us_sem_cpp, us_tefi_ega, us_tmfg, us_pa_psych)
)
write.csv(rt_df, file.path(out_data_dir, "study1_runtime_modern.csv"), row.names = FALSE)
print(rt_df, digits = 3, row.names = FALSE)
cat("\n=== ALL MODERN STUDY 1 BENCHMARKS COMPLETE ===\n")
