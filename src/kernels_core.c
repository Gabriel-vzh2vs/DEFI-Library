/*
 * kernels_core.c -- Core eigensolver-free O(K N^2) Renyi-2 Soft-DEFI-2-ICL,
 * multiscale Bochner-PSD kernels, exact leave-one-out entropy perturbation,
 * and analytic-gradient Adaptive KL-POVM objective evaluation.
 *
 * Mathematical Summary:
 *   For any PSD affinity matrix W with diag(W) = 1 and soft membership matrix
 *   U in [0, 1]^{p x K}, the congruence operator A_c = D_c^{q/2} W D_c^{q/2}
 *   is PSD. Its Renyi-2 collision entropy reduces identically to:
 *
 *       T_{1,c} = Tr(A_c)   = sum_i u_{ic}^q,
 *       T_{2,c} = Tr(A_c^2) = (u_c^q)^T W^{o2} (u_c^q),
 *       H_2(A_c) = log_2( T_{1,c}^2 / T_{2,c} ).
 *
 *   This eliminates the O(K N^3) eigensolve while preserving machine-precision
 *   parity (~1e-15) and yielding exact O(N^2) leave-one-out anomaly scores
 *   Delta_i H_2 and exact C^inf logit gradients for simplex refinement.
 */

#include "defi.h"

/*
 * §1. Pairwise Squared Euclidean Distance Matrix
 *
 * Computes D2[i, j] = ||X[i, ] - X[j, ]||_2^2 in O(N^2 p) with strict symmetry
 * and zero diagonal, avoiding the subtraction-cancellation drift of Gram expansion.
 */
SEXP
C_pairwise_dist_sq(SEXP s_X)
{
    int n, p, i, j, d;
    const double *X;
    SEXP s_out;
    double *D2;

    n = nrows(s_X);
    p = ncols(s_X);
    X = REAL(s_X);

    PROTECT(s_out = allocMatrix(REALSXP, n, n));
    D2 = REAL(s_out);

    for (i = 0; i < n; i++) {
        MAT(D2, i, i, n) = 0.0;
        for (j = i + 1; j < n; j++) {
            double s = 0.0;
            for (d = 0; d < p; d++) {
                double diff = MAT(X, i, d, n) - MAT(X, j, d, n);
                s += diff * diff;
            }
            MAT(D2, i, j, n) = s;
            MAT(D2, j, i, n) = s;
        }
    }

    UNPROTECT(1);
    return s_out;
}

/*
 * §2. Multiscale Bochner-PSD Gaussian Kernel Builder (W or W^{o2})
 *
 * Combines three dyadic Gaussian scales (0.5 s, 1.0 s, 2.0 s) with weights
 * ((1 - r)/2, r, (1 - r)/2). By Bochner's theorem every convex mixture of
 * Gaussian kernels is strictly positive definite, and by Schur's product
 * theorem W^{o2} is strictly positive definite with unit diagonal.
 */
SEXP
C_build_multiscale_W(SEXP s_d2, SEXP s_sig_base, SEXP s_sig_mult,
                     SEXP s_ms_ratio, SEXP s_diag_val, SEXP s_ret_sq)
{
    int n, i, j, ret_sq;
    const double *d2;
    double s_base, ms_ratio, diag_val;
    double w_lo, w_mid, w_hi, inv_lo, inv_mid, inv_hi;
    SEXP s_out;
    double *W;

    n = nrows(s_d2);
    d2 = REAL(s_d2);
    s_base = asReal(s_sig_base) * asReal(s_sig_mult);
    if (s_base <= 1e-12)
        s_base = 1.0;
    ms_ratio = asReal(s_ms_ratio);
    diag_val = asReal(s_diag_val);
    ret_sq = asLogical(s_ret_sq);

    w_lo  = 0.5 * (1.0 - ms_ratio);
    w_mid = ms_ratio;
    w_hi  = 0.5 * (1.0 - ms_ratio);

    inv_lo  = 1.0 / (2.0 * (0.5 * s_base) * (0.5 * s_base));
    inv_mid = 1.0 / (2.0 * s_base * s_base);
    inv_hi  = 1.0 / (2.0 * (2.0 * s_base) * (2.0 * s_base));

    PROTECT(s_out = allocMatrix(REALSXP, n, n));
    W = REAL(s_out);

    for (j = 0; j < n; j++) {
        MAT(W, j, j, n) = ret_sq ? (diag_val * diag_val) : diag_val;
        for (i = j + 1; i < n; i++) {
            double dv = MAT(d2, i, j, n);
            double w = w_lo  * exp(-dv * inv_lo)
                     + w_mid * exp(-dv * inv_mid)
                     + w_hi  * exp(-dv * inv_hi);
            double v = ret_sq ? (w * w) : w;
            MAT(W, i, j, n) = v;
            MAT(W, j, i, n) = v;
        }
    }

    UNPROTECT(1);
    return s_out;
}

/*
 * §3. Unified O(K N^2) Renyi-2 Soft-DEFI-2-ICL + Scale-Norm + LOO Anomaly Kernel
 *
 * Serves all five DEFI domains:
 *   - Standard & Scale-Normalized Soft-DEFI-2-ICL (ent_order = 1 or 2)
 *   - Exact O(N^2) Leave-One-Out Renyi-2 entropy perturbation (Delta_i H_2)
 *   - Spectral purity isolation S_pur(i) = -log_2(v_i / avg_aff)
 *   - Optional background noise component (`noise_col >= 0`, 0-based)
 *   - Optional dependence-calibrated effective sample size (`n_eff`) and
 *     exact conditional entropy override (`H_cond_pre`)
 */
SEXP
C_soft_defi_renyi2(SEXP s_W2, SEXP s_U, SEXP s_n_eff, SEXP s_q,
                   SEXP s_g1, SEXP s_g2, SEXP s_gbal, SEXP s_bal_mode,
                   SEXP s_wt_mode, SEXP s_gent, SEXP s_ent_ord,
                   SEXP s_scale_norm, SEXP s_H0, SEXP s_Hglob_pre,
                   SEXP s_Hcond_pre, SEXP s_noise_col, SEXP s_noise_mult)
{
    int n, K_nom, i, j, c, k_sig;
    int bal_mode, wt_mode, ent_ord, scale_norm, noise_col, has_noise;
    double n_eff_in, n_eff, q, g1, g2, g2_use, gbal, gent, H0;
    double Hglob_pre, Hcond_pre, noise_mult;
    double H_global, sig_mass, noise_mass, pi_noise;
    double mean_H_sig, mean_H, mean_H_scaled, sys_ent, tot_corr;
    double H_size, bal_pen, H_marg, H_cond_tot, w, bic_pen, dim_pen, icl_pen;
    double tefi_part, fit_val, k_eff_pen, c_scale;
    const double *W2, *U;
    double *col_sums, *Uq, *W2Uq, *tr1, *tr2, *n_c, *P_sig, *H_wc, *avg_aff;
    int *sig_cols;
    SEXP s_res, s_names, s_Hwc, s_loo, s_iso, s_pent;
    double *loo_p, *iso_p, *pent_p, *Hwc_out;

    n = nrows(s_W2);
    K_nom = ncols(s_U);
    W2 = REAL(s_W2);
    U  = REAL(s_U);

    n_eff_in   = asReal(s_n_eff);
    q          = asReal(s_q);
    g1         = asReal(s_g1);
    g2         = asReal(s_g2);
    gbal       = asReal(s_gbal);
    bal_mode   = asInteger(s_bal_mode);
    wt_mode    = asInteger(s_wt_mode);
    gent       = asReal(s_gent);
    ent_ord    = asInteger(s_ent_ord);
    scale_norm = asLogical(s_scale_norm);
    H0         = asReal(s_H0);
    Hglob_pre  = asReal(s_Hglob_pre);
    Hcond_pre  = asReal(s_Hcond_pre);
    noise_col  = asInteger(s_noise_col);
    noise_mult = asReal(s_noise_mult);

    n_eff = (n_eff_in > 0.0) ? defi_clamp(n_eff_in, 2.0, (double)n) : (double)n;

    /* Compute global Renyi-2 collision entropy if not supplied. */
    if (Hglob_pre >= 0.0) {
        H_global = Hglob_pre;
    } else {
        double sum_w2 = 0.0;
        size_t nn = (size_t)n * (size_t)n;
        size_t idx;
        for (idx = 0; idx < nn; idx++)
            sum_w2 += W2[idx];
        H_global = (sum_w2 > DEFI_EPS)
                 ? defi_max(0.0, log2(((double)n * (double)n) / sum_w2))
                 : 0.0;
    }

    col_sums = (double *)R_alloc((size_t)K_nom, sizeof(double));
    sig_cols = (int *)R_alloc((size_t)K_nom, sizeof(int));
    k_sig = 0;
    for (c = 0; c < K_nom; c++) {
        double cs = 0.0;
        for (i = 0; i < n; i++)
            cs += MAT(U, i, c, n);
        col_sums[c] = cs;
        if (c != noise_col && cs > 1e-6)
            sig_cols[k_sig++] = c;
    }

    has_noise = (noise_col >= 0 && noise_col < K_nom && col_sums[noise_col] > 1e-6);
    noise_mass = has_noise ? col_sums[noise_col] : 0.0;
    pi_noise = noise_mass / (double)n;

    /* Guard degenerate empty partitions. */
    if (n <= 1 || k_sig < 1) {
        PROTECT(s_res = allocVector(VECSXP, 1));
        PROTECT(s_names = allocVector(STRSXP, 1));
        SET_VECTOR_ELT(s_res, 0, ScalarReal(1e9));
        SET_STRING_ELT(s_names, 0, mkChar("fit"));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    n_c     = (double *)R_alloc((size_t)k_sig, sizeof(double));
    P_sig   = (double *)R_alloc((size_t)k_sig, sizeof(double));
    tr1     = (double *)R_alloc((size_t)k_sig, sizeof(double));
    tr2     = (double *)R_alloc((size_t)k_sig, sizeof(double));
    H_wc    = (double *)R_alloc((size_t)k_sig, sizeof(double));
    avg_aff = (double *)R_alloc((size_t)k_sig, sizeof(double));
    Uq      = (double *)R_alloc((size_t)n * (size_t)k_sig, sizeof(double));
    W2Uq    = (double *)R_alloc((size_t)n * (size_t)k_sig, sizeof(double));

    sig_mass = 0.0;
    for (c = 0; c < k_sig; c++) {
        n_c[c] = col_sums[sig_cols[c]];
        sig_mass += n_c[c];
    }
    for (c = 0; c < k_sig; c++)
        P_sig[c] = n_c[c] / sig_mass;

    /* Form Uq = U_sig^{o q} and its column sums Tr(A_c) = T_{1,c}. */
    for (c = 0; c < k_sig; c++) {
        int col = sig_cols[c];
        double t1 = 0.0;
        int is_q1 = (fabs(q - 1.0) < 1e-9);
        for (i = 0; i < n; i++) {
            double u = MAT(U, i, col, n);
            double v = is_q1 ? u : pow(u, q);
            MAT(Uq, i, c, n) = v;
            t1 += v;
        }
        tr1[c] = t1;
    }

    /* Compute W2Uq = W2 %*% Uq in column-major cache-friendly order. */
    memset(W2Uq, 0, (size_t)n * (size_t)k_sig * sizeof(double));
    for (c = 0; c < k_sig; c++) {
        double *out_c = W2Uq + (size_t)c * (size_t)n;
        const double *u_c = Uq + (size_t)c * (size_t)n;
        for (j = 0; j < n; j++) {
            double uj = u_c[j];
            if (uj > DEFI_EPS) {
                const double *w_col = W2 + (size_t)j * (size_t)n;
                for (i = 0; i < n; i++)
                    out_c[i] += w_col[i] * uj;
            }
        }
    }

    /* Within-community Renyi-2 entropies H_2(A_c) = log2(T1^2 / T2). */
    for (c = 0; c < k_sig; c++) {
        double t2 = 0.0;
        for (i = 0; i < n; i++)
            t2 += MAT(Uq, i, c, n) * MAT(W2Uq, i, c, n);
        tr2[c] = t2;
        if (tr1[c] > 1e-12 && t2 > DEFI_EPS) {
            double h = log2((tr1[c] * tr1[c]) / t2);
            H_wc[c] = (h > 0.0) ? h : 0.0;
            avg_aff[c] = t2 / tr1[c];
        } else {
            H_wc[c] = 0.0;
            avg_aff[c] = 1.0;
        }
    }

    /*
     * Allocate output vectors and compute exact O(N^2) Leave-One-Out
     * Renyi-2 entropy perturbation Delta_i H_2 and spectral isolation S_pur.
     */
    PROTECT(s_Hwc  = allocVector(REALSXP, k_sig));
    PROTECT(s_loo  = allocVector(REALSXP, n));
    PROTECT(s_iso  = allocVector(REALSXP, n));
    PROTECT(s_pent = allocVector(REALSXP, n));
    Hwc_out = REAL(s_Hwc);
    loo_p   = REAL(s_loo);
    iso_p   = REAL(s_iso);
    pent_p  = REAL(s_pent);
    for (c = 0; c < k_sig; c++)
        Hwc_out[c] = H_wc[c];

    H_marg = 0.0;
    for (i = 0; i < n; i++) {
        double hi = 0.0, s2 = 0.0;
        double w_tot = 0.0, d_acc = 0.0, a_acc = 0.0;

        for (c = 0; c < K_nom; c++) {
            double u = MAT(U, i, c, n);
            if (u > DEFI_EPS) {
                hi -= u * log(u);
                s2 += u * u;
            }
        }
        /* Pointwise classification entropy (Shannon or order-matched Renyi-2). */
        pent_p[i] = (ent_ord == 2) ? (-log(defi_max(s2, DEFI_EPS))) : hi;
        H_marg += pent_p[i];

        for (c = 0; c < k_sig; c++) {
            double uic = MAT(U, i, sig_cols[c], n);
            if (uic <= 1e-12)
                continue;
            double a_i = MAT(Uq, i, c, n);
            double v_i = MAT(W2Uq, i, c, n);
            double t1_m = tr1[c] - a_i;
            double t2_m = tr2[c] - 2.0 * a_i * v_i + a_i * a_i;
            double d_h2 = 0.0;
            if (t1_m > 1e-12 && t2_m > DEFI_EPS) {
                double h_m = log2((t1_m * t1_m) / t2_m);
                if (h_m < 0.0)
                    h_m = 0.0;
                d_h2 = H_wc[c] - h_m;
            }
            d_acc += uic * d_h2;
            a_acc += uic * ((avg_aff[c] > DEFI_EPS) ? (v_i / avg_aff[c]) : 0.0);
            w_tot += uic;
        }

        if (w_tot > 1e-6) {
            loo_p[i] = d_acc / w_tot;
            iso_p[i] = -log2(defi_max(1e-12, a_acc / w_tot));
        } else {
            /* Noise-assigned point: hypothetical insertion into nearest cluster. */
            int best_c = 0;
            double best_rel = -1.0;
            for (c = 0; c < k_sig; c++) {
                double rel = (avg_aff[c] > DEFI_EPS)
                           ? (MAT(W2Uq, i, c, n) / avg_aff[c]) : 0.0;
                if (rel > best_rel) {
                    best_rel = rel;
                    best_c = c;
                }
            }
            double t1_p = tr1[best_c] + 1.0;
            double t2_p = tr2[best_c] + 2.0 * MAT(W2Uq, i, best_c, n) + 1.0;
            double h_p = (t2_p > DEFI_EPS)
                       ? defi_max(0.0, log2((t1_p * t1_p) / t2_p)) : H_wc[best_c];
            loo_p[i] = h_p - H_wc[best_c];
            iso_p[i] = -log2(defi_max(1e-12, best_rel));
        }
    }
    H_marg /= (double)n;

    /* Aggregate within-community entropy & optional global scale normalization. */
    mean_H_sig = 0.0;
    if (wt_mode == 1) {
        for (c = 0; c < k_sig; c++)
            mean_H_sig += P_sig[c] * H_wc[c];
    } else {
        for (c = 0; c < k_sig; c++)
            mean_H_sig += H_wc[c];
        mean_H_sig /= (double)k_sig;
    }

    mean_H = has_noise
           ? ((1.0 - pi_noise) * mean_H_sig + pi_noise * H_global)
           : mean_H_sig;
    c_scale = (scale_norm && H_global > 1e-12) ? (H0 / H_global) : 1.0;
    mean_H_scaled = c_scale * mean_H;
    sys_ent = mean_H_scaled * n_eff;
    tot_corr = mean_H * (double)k_sig - H_global;

    g2_use = (g2 >= 0.0) ? g2
           : defi_max(1.0, 0.08 * n_eff / log(defi_max(n_eff, 3.0)));

    /* Cluster-size balance penalty (uniform KL or entropy-floor quadratic). */
    H_size = 0.0;
    for (c = 0; c < k_sig; c++) {
        if (P_sig[c] > DEFI_EPS)
            H_size -= P_sig[c] * log(P_sig[c]);
    }
    bal_pen = 0.0;
    if (gbal > 0.0 && k_sig > 1) {
        double Ht = log((double)k_sig);
        if (bal_mode == 1) {
            bal_pen = gbal * defi_max(0.0, Ht - H_size);
        } else if (bal_mode == 2 && H_size < 0.5 * Ht) {
            double diff = 0.5 * Ht - H_size;
            bal_pen = gbal * (diff * diff) / Ht;
        }
    }

    H_cond_tot = (Hcond_pre >= 0.0) ? Hcond_pre : (n_eff * H_marg);
    w = defi_clamp(g1, 0.0, 1.0);
    k_eff_pen = (double)k_sig + (has_noise ? noise_mult : 0.0);
    bic_pen = k_eff_pen * log(n_eff);
    dim_pen = g2_use * (double)k_sig * log(n_eff);
    icl_pen = (gent > 0.0) ? (gent * w * H_cond_tot) : 0.0;
    tefi_part = (mean_H - H_global) + tot_corr * sqrt((double)k_sig);

    fit_val = w * (sys_ent + bic_pen) + (1.0 - w) * tefi_part
            + dim_pen + bal_pen + icl_pen;

    /* Pack structured return list. */
    {
        const char *nms[] = {
            "fit", "sys_ent", "bic_pen", "dim_pen", "bal_pen", "icl_pen",
            "mean_H", "H_global", "H_wc", "H_marg", "K_active", "N_eff",
            "gamma2", "loo_delta_H2", "spec_isolation", "point_entropy"
        };
        int n_el = 16;
        PROTECT(s_res = allocVector(VECSXP, n_el));
        PROTECT(s_names = allocVector(STRSXP, n_el));
        for (i = 0; i < n_el; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res,  0, ScalarReal(fit_val));
        SET_VECTOR_ELT(s_res,  1, ScalarReal(sys_ent));
        SET_VECTOR_ELT(s_res,  2, ScalarReal(bic_pen));
        SET_VECTOR_ELT(s_res,  3, ScalarReal(dim_pen));
        SET_VECTOR_ELT(s_res,  4, ScalarReal(bal_pen));
        SET_VECTOR_ELT(s_res,  5, ScalarReal(icl_pen));
        SET_VECTOR_ELT(s_res,  6, ScalarReal(mean_H));
        SET_VECTOR_ELT(s_res,  7, ScalarReal(H_global));
        SET_VECTOR_ELT(s_res,  8, s_Hwc);
        SET_VECTOR_ELT(s_res,  9, ScalarReal(H_marg));
        SET_VECTOR_ELT(s_res, 10, ScalarInteger(k_sig));
        SET_VECTOR_ELT(s_res, 11, ScalarReal(n_eff));
        SET_VECTOR_ELT(s_res, 12, ScalarReal(g2_use));
        SET_VECTOR_ELT(s_res, 13, s_loo);
        SET_VECTOR_ELT(s_res, 14, s_iso);
        SET_VECTOR_ELT(s_res, 15, s_pent);
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(6);
    return s_res;
}

/*
 * §4. Exact Objective & C^inf Logit Gradient for Adaptive KL-POVM Soft-DEFI-2
 *
 * Evaluates the per-node KL-anchored Scale-Normalized POVM objective:
 *
 *   J_eta(U) = (H0 / Hg) * sum_c n_c H_2^{POVM}(c; U)
 *              + gamma_bal * p * KL(bar_u || 1/K)
 *              + lambda_eff * sum_i H_1(u_i)
 *              + sum_i eta_eff_i * KL(u_i || u_{0,i})
 *
 * and its exact gradient dJ / dZ where U = softmax_rows(Z).
 */
SEXP
C_adaptive_kl_povm_eg(SEXP s_Z, SEXP s_logU0, SEXP s_W2, SEXP s_Hg,
                      SEXP s_eta_eff, SEXP s_lam_eff, SEXP s_H0, SEXP s_gbal)
{
    int p, K, i, j, c;
    const double *Z, *logU0, *W2, *eta;
    double Hg, lam_eff, H0, gbal, c_H, coef;
    double *U, *lnU, *W2U, *n_c, *P_c, *T_c, *H_c, *M, *grad;
    double spec_val, bal_val, hcond_val, kl_w_val, kl_raw;
    SEXP s_grad, s_res, s_names;

    p = nrows(s_Z);
    K = ncols(s_Z);
    Z = REAL(s_Z);
    logU0 = REAL(s_logU0);
    W2 = REAL(s_W2);
    eta = REAL(s_eta_eff);
    Hg = asReal(s_Hg);
    lam_eff = asReal(s_lam_eff);
    H0 = asReal(s_H0);
    gbal = asReal(s_gbal);

    c_H = (Hg > 1e-12) ? (H0 / Hg) : 1.0;
    coef = 2.0 * DEFI_INV_LN2;

    U   = (double *)R_alloc((size_t)p * (size_t)K, sizeof(double));
    lnU = (double *)R_alloc((size_t)p * (size_t)K, sizeof(double));
    W2U = (double *)R_alloc((size_t)p * (size_t)K, sizeof(double));
    M   = (double *)R_alloc((size_t)p * (size_t)K, sizeof(double));
    n_c = (double *)R_alloc((size_t)K, sizeof(double));
    P_c = (double *)R_alloc((size_t)K, sizeof(double));
    T_c = (double *)R_alloc((size_t)K, sizeof(double));
    H_c = (double *)R_alloc((size_t)K, sizeof(double));

    /* Row-wise stable softmax U = softmax(Z) and column masses n_c. */
    memset(n_c, 0, (size_t)K * sizeof(double));
    for (i = 0; i < p; i++) {
        double rmax = MAT(Z, i, 0, p);
        double s = 0.0;
        for (c = 1; c < K; c++) {
            double v = MAT(Z, i, c, p);
            if (v > rmax)
                rmax = v;
        }
        for (c = 0; c < K; c++) {
            double e = exp(MAT(Z, i, c, p) - rmax);
            MAT(U, i, c, p) = e;
            s += e;
        }
        for (c = 0; c < K; c++) {
            double u = MAT(U, i, c, p) / s;
            MAT(U, i, c, p) = u;
            MAT(lnU, i, c, p) = log(defi_max(u, DEFI_EPS));
            n_c[c] += u;
        }
    }

    for (c = 0; c < K; c++)
        P_c[c] = n_c[c] / (double)p;

    /* Matrix product W2U = W2 %*% U. */
    memset(W2U, 0, (size_t)p * (size_t)K * sizeof(double));
    for (c = 0; c < K; c++) {
        double *out_c = W2U + (size_t)c * (size_t)p;
        const double *u_c = U + (size_t)c * (size_t)p;
        for (j = 0; j < p; j++) {
            double uj = u_c[j];
            if (uj > DEFI_EPS) {
                const double *w_col = W2 + (size_t)j * (size_t)p;
                for (i = 0; i < p; i++)
                    out_c[i] += w_col[i] * uj;
            }
        }
    }

    spec_val = 0.0;
    bal_val  = 0.0;
    for (c = 0; c < K; c++) {
        double tc = 0.0;
        for (i = 0; i < p; i++)
            tc += MAT(U, i, c, p) * MAT(W2U, i, c, p);
        T_c[c] = tc;
        if (n_c[c] > 1e-12 && tc > DEFI_EPS) {
            double v = log2((n_c[c] * n_c[c]) / tc);
            H_c[c] = (v > 0.0) ? v : 0.0;
        } else {
            H_c[c] = 0.0;
        }
        spec_val += n_c[c] * H_c[c];
        bal_val  += P_c[c] * log((double)K * defi_max(P_c[c], DEFI_EPS));
    }
    spec_val *= c_H;
    bal_val  *= gbal * (double)p;

    /* Accumulate entropy, KL anchor, and pre-softmax Jacobian factor M. */
    hcond_val = 0.0;
    kl_w_val  = 0.0;
    kl_raw    = 0.0;
    for (c = 0; c < K; c++) {
        int valid = (n_c[c] > 1e-12 && T_c[c] > DEFI_EPS);
        double inv_nc = valid ? (1.0 / n_c[c]) : 0.0;
        double inv_tc = valid ? (1.0 / T_c[c]) : 0.0;
        double log_pc1 = log(defi_max(P_c[c], DEFI_EPS)) + 1.0;

        for (i = 0; i < p; i++) {
            double u = MAT(U, i, c, p);
            double lnu = MAT(lnU, i, c, p);
            double lnu0 = MAT(logU0, i, c, p);
            double dh_dlnu = 0.0;
            double kl_ic = u * (lnu - lnu0);

            hcond_val -= u * lnu;
            kl_raw    += kl_ic;
            kl_w_val  += eta[i] * kl_ic;

            if (valid)
                dh_dlnu = coef * (u * inv_nc - (u * MAT(W2U, i, c, p)) * inv_tc);

            MAT(M, i, c, p) = c_H * (u * H_c[c] + n_c[c] * dh_dlnu)
                            + gbal * u * log_pc1
                            - lam_eff * u * (lnu + 1.0)
                            + eta[i] * u * (lnu - lnu0 + 1.0);
        }
    }
    kl_raw /= (double)p;

    /* Softmax chain rule: grad[i, c] = M[i, c] - U[i, c] * sum_k M[i, k]. */
    PROTECT(s_grad = allocMatrix(REALSXP, p, K));
    grad = REAL(s_grad);
    for (i = 0; i < p; i++) {
        double rsum = 0.0;
        for (c = 0; c < K; c++)
            rsum += MAT(M, i, c, p);
        for (c = 0; c < K; c++)
            MAT(grad, i, c, p) = MAT(M, i, c, p) - MAT(U, i, c, p) * rsum;
    }

    {
        const char *nms[] = {"value", "defi_val", "kl_u0", "H_cond", "grad"};
        PROTECT(s_res = allocVector(VECSXP, 5));
        PROTECT(s_names = allocVector(STRSXP, 5));
        for (i = 0; i < 5; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, ScalarReal(spec_val + bal_val
                                            + lam_eff * hcond_val + kl_w_val));
        SET_VECTOR_ELT(s_res, 1, ScalarReal(spec_val + bal_val));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(kl_raw));
        SET_VECTOR_ELT(s_res, 3, ScalarReal(hcond_val / (double)p));
        SET_VECTOR_ELT(s_res, 4, s_grad);
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(3);
    return s_res;
}
