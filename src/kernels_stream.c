/*
 * kernels_stream.c -- Bounded-memory streaming DEFI C kernels.
 *
 * Implements the computational engine of Stream-Soft-DEFI-2-ICL:
 *   §1. Weighted median pairwise distance (adaptive bandwidth sigma(t))
 *   §2. Exact covariance-corrected RKHS micro-cluster squared kernel (W2_mc)
 *   §3. Time-decayed Kish-weighted Stream-Soft-DEFI-2-ICL objective
 *   §4. Stratified Orthogonal Random Fourier Feature (ORF) projection
 *   §5. Dual-timescale O(D) Cauchy-Schwarz (D_CS) & MMD^2 drift monitor
 *   §6. Bounded-memory damped micro-cluster coreset engine (lazy decay + CF merge)
 *   §7. Exact sufficient-statistic weighted macro-GMM EM (EII..VVV) & soft predict
 */

#include "defi.h"

typedef struct {
    double dist;
    double wt;
} dw_pair_t;

static int
cmp_dw_pair(const void *a, const void *b)
{
    double da = ((const dw_pair_t *)a)->dist;
    double db = ((const dw_pair_t *)b)->dist;
    return (da > db) - (da < db);
}

/*
 * §1. Weighted Median Pairwise Distance
 */
SEXP
C_weighted_median_dist(SEXP s_mu, SEXP s_w)
{
    int m, p, i, j, d;
    size_t npairs, cnt = 0, k;
    const double *mu, *w;
    dw_pair_t *pairs;
    double tot_pw = 0.0, half, cum = 0.0, ans = 1.0;

    m = nrows(s_mu);
    p = ncols(s_mu);
    if (m <= 1)
        return ScalarReal(1.0);

    mu = REAL(s_mu);
    w  = REAL(s_w);
    npairs = (size_t)m * (size_t)(m - 1) / 2;
    pairs = (dw_pair_t *)R_alloc(npairs, sizeof(dw_pair_t));

    for (i = 0; i < m - 1; i++) {
        for (j = i + 1; j < m; j++) {
            double s = 0.0, pw = w[i] * w[j];
            if (pw <= 0.0)
                continue;
            for (d = 0; d < p; d++) {
                double diff = MAT(mu, i, d, m) - MAT(mu, j, d, m);
                s += diff * diff;
            }
            if (s > 1e-24) {
                pairs[cnt].dist = sqrt(s);
                pairs[cnt].wt = pw;
                tot_pw += pw;
                cnt++;
            }
        }
    }

    if (cnt == 0 || tot_pw <= DEFI_EPS)
        return ScalarReal(1.0);

    qsort(pairs, cnt, sizeof(dw_pair_t), cmp_dw_pair);
    half = 0.5 * tot_pw;
    ans = defi_max(pairs[cnt - 1].dist, 1e-6);
    for (k = 0; k < cnt; k++) {
        cum += pairs[k].wt;
        if (cum >= half) {
            ans = defi_max(pairs[k].dist, 1e-6);
            break;
        }
    }
    return ScalarReal(ans);
}

/*
 * §2. Exact Covariance-Corrected RKHS Micro-Cluster Squared Kernel (W2_mc)
 *
 * For micro-clusters modeled as Gaussian clouds N(mu_m, v_m I_p), the expected
 * multiscale squared RBF kernel is a strictly PD Hilbert-space Gram matrix:
 *   kappa_s(m, l) = (1 + (v_m + v_l)/s^2)^{-p/2} exp(-||mu_m - mu_l||^2 / (2(s^2 + v_m + v_l))).
 * On the diagonal, self-pair mass fraction rho_m = w2_m / w_m^2 retains value 1.
 */
SEXP
C_build_rkhs_mc_W2(SEXP s_mu, SEXP s_v_iso, SEXP s_w, SEXP s_w2,
                   SEXP s_sig_base, SEXP s_sig_mult, SEXP s_ms_ratio,
                   SEXP s_cov_corr)
{
    int m, p, i, j, d, a, b, r, cov_corr;
    const double *mu, *v_iso, *w, *w2;
    double s_base, ms_ratio, half_p;
    double wa[3], sa2[3], pab[9], sab2[9];
    SEXP s_out;
    double *W2;

    m = nrows(s_mu);
    p = ncols(s_mu);
    mu = REAL(s_mu);
    v_iso = REAL(s_v_iso);
    w = REAL(s_w);
    w2 = REAL(s_w2);
    s_base = defi_max(asReal(s_sig_base) * asReal(s_sig_mult), 1e-9);
    ms_ratio = asReal(s_ms_ratio);
    cov_corr = asLogical(s_cov_corr);

    wa[0] = 0.5 * (1.0 - ms_ratio);
    wa[1] = ms_ratio;
    wa[2] = 0.5 * (1.0 - ms_ratio);
    sa2[0] = (0.5 * s_base) * (0.5 * s_base);
    sa2[1] = s_base * s_base;
    sa2[2] = (2.0 * s_base) * (2.0 * s_base);

    r = 0;
    for (a = 0; a < 3; a++) {
        for (b = 0; b < 3; b++) {
            pab[r]  = wa[a] * wa[b];
            sab2[r] = (sa2[a] * sa2[b]) / (sa2[a] + sa2[b]);
            r++;
        }
    }
    half_p = 0.5 * (double)p;

    PROTECT(s_out = allocMatrix(REALSXP, m, m));
    W2 = REAL(s_out);

    for (i = 0; i < m; i++) {
        double vi = cov_corr ? defi_max(0.0, v_iso[i]) : 0.0;
        if (cov_corr && vi > 1e-14 && w[i] > DEFI_EPS) {
            double rho = defi_clamp(w2[i] / (w[i] * w[i]), 0.0, 1.0);
            double k_self = 0.0;
            for (r = 0; r < 9; r++)
                k_self += pab[r] * pow(1.0 + (2.0 * vi) / sab2[r], -half_p);
            MAT(W2, i, i, m) = rho + (1.0 - rho) * k_self;
        } else {
            MAT(W2, i, i, m) = 1.0;
        }

        for (j = i + 1; j < m; j++) {
            double d2 = 0.0, vj = cov_corr ? defi_max(0.0, v_iso[j]) : 0.0;
            double v_sum = vi + vj, val = 0.0;
            for (d = 0; d < p; d++) {
                double diff = MAT(mu, i, d, m) - MAT(mu, j, d, m);
                d2 += diff * diff;
            }
            if (v_sum <= 1e-14) {
                double wij = wa[0] * exp(-d2 / (2.0 * sa2[0]))
                           + wa[1] * exp(-d2 / (2.0 * sa2[1]))
                           + wa[2] * exp(-d2 / (2.0 * sa2[2]));
                val = wij * wij;
            } else {
                for (r = 0; r < 9; r++) {
                    double det = pow(1.0 + v_sum / sab2[r], -half_p);
                    val += pab[r] * det * exp(-d2 / (2.0 * (sab2[r] + v_sum)));
                }
            }
            MAT(W2, i, j, m) = val;
            MAT(W2, j, i, m) = val;
        }
    }

    UNPROTECT(1);
    return s_out;
}

/*
 * §3. Time-Decayed / Weighted Stream-Soft-DEFI-2-ICL Kernel (O(K M^2))
 *
 * Reduces identically to static Soft-DEFI-2-ICL when w = 1, w2 = 1.
 */
SEXP
C_stream_soft_defi2_icl(SEXP s_W2, SEXP s_U, SEXP s_w, SEXP s_w2,
                        SEXP s_q, SEXP s_g1, SEXP s_g2, SEXP s_gbal,
                        SEXP s_bal_mode, SEXP s_wt_mode, SEXP s_gent,
                        SEXP s_neff_ov, SEXP s_Hglob_pre)
{
    int m, K_nom, i, j, c, k = 0;
    int bal_mode, wt_mode;
    const double *W2, *U, *w, *w2;
    double q, g1, g2, g2_use, gbal, gent, neff_ov, Hglob_pre;
    double W1 = 0.0, W2_sum = 0.0, neff_use, H_global;
    double *M_all, *M_c, *P_c, *A, *W2A, *tr1, *tr2, *H_wc;
    int *act;
    double tot_mass = 0.0, mean_H = 0.0, tot_corr, sys_ent;
    double H_size = 0.0, bal_pen = 0.0, H_cond_w = 0.0, H_marg, H_cond_tot;
    double wg1, bic_pen, dim_pen, icl_pen, tefi_part, fit_val;
    SEXP s_res, s_names, s_Hwc;

    m = nrows(s_W2);
    K_nom = ncols(s_U);
    W2 = REAL(s_W2);
    U  = REAL(s_U);
    w  = REAL(s_w);
    w2 = REAL(s_w2);

    q         = asReal(s_q);
    g1        = asReal(s_g1);
    g2        = asReal(s_g2);
    gbal      = asReal(s_gbal);
    bal_mode  = asInteger(s_bal_mode);
    wt_mode   = asInteger(s_wt_mode);
    gent      = asReal(s_gent);
    neff_ov   = asReal(s_neff_ov);
    Hglob_pre = asReal(s_Hglob_pre);

    for (i = 0; i < m; i++) {
        W1 += w[i];
        W2_sum += w2[i];
    }
    if (m <= 1 || K_nom < 1 || W1 <= 1e-12 || W2_sum <= DEFI_EPS) {
        PROTECT(s_res = allocVector(VECSXP, 2));
        PROTECT(s_names = allocVector(STRSXP, 2));
        SET_STRING_ELT(s_names, 0, mkChar("fit"));
        SET_STRING_ELT(s_names, 1, mkChar("K_active"));
        SET_VECTOR_ELT(s_res, 0, ScalarReal(1e9));
        SET_VECTOR_ELT(s_res, 1, ScalarInteger(0));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    neff_use = (neff_ov > 0.0) ? defi_max(2.0, neff_ov)
                               : defi_max(2.0, (W1 * W1) / W2_sum);

    if (Hglob_pre >= 0.0) {
        H_global = Hglob_pre;
    } else {
        double denom_g = 0.0;
        for (j = 0; j < m; j++) {
            double s = 0.0;
            const double *wcol = W2 + (size_t)j * (size_t)m;
            for (i = 0; i < m; i++)
                s += wcol[i] * w[i];
            denom_g += w[j] * s;
        }
        double rat = (denom_g > DEFI_EPS) ? ((W1 * W1) / denom_g) : 1.0;
        H_global = (rat > 1.0) ? log2(rat) : 0.0;
    }

    M_all = (double *)R_alloc((size_t)K_nom, sizeof(double));
    act   = (int *)R_alloc((size_t)K_nom, sizeof(int));
    for (c = 0; c < K_nom; c++) {
        double s = 0.0;
        for (i = 0; i < m; i++)
            s += w[i] * MAT(U, i, c, m);
        M_all[c] = s;
        if (s > 1e-6 * W1)
            act[k++] = c;
    }

    if (k < 1) {
        PROTECT(s_res = allocVector(VECSXP, 2));
        PROTECT(s_names = allocVector(STRSXP, 2));
        SET_STRING_ELT(s_names, 0, mkChar("fit"));
        SET_STRING_ELT(s_names, 1, mkChar("K_active"));
        SET_VECTOR_ELT(s_res, 0, ScalarReal(1e9));
        SET_VECTOR_ELT(s_res, 1, ScalarInteger(0));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    M_c  = (double *)R_alloc((size_t)k, sizeof(double));
    P_c  = (double *)R_alloc((size_t)k, sizeof(double));
    tr1  = (double *)R_alloc((size_t)k, sizeof(double));
    tr2  = (double *)R_alloc((size_t)k, sizeof(double));
    H_wc = (double *)R_alloc((size_t)k, sizeof(double));
    A    = (double *)R_alloc((size_t)m * (size_t)k, sizeof(double));
    W2A  = (double *)R_alloc((size_t)m * (size_t)k, sizeof(double));

    for (c = 0; c < k; c++) {
        M_c[c] = M_all[act[c]];
        tot_mass += M_c[c];
    }
    for (c = 0; c < k; c++)
        P_c[c] = M_c[c] / tot_mass;

    for (c = 0; c < k; c++) {
        int col = act[c];
        int is_q1 = (fabs(q - 1.0) < 1e-9);
        double t1 = 0.0;
        for (i = 0; i < m; i++) {
            double u = MAT(U, i, col, m);
            double a = w[i] * (is_q1 ? u : pow(u, q));
            MAT(A, i, c, m) = a;
            t1 += a;
        }
        tr1[c] = t1;
    }

    memset(W2A, 0, (size_t)m * (size_t)k * sizeof(double));
    for (c = 0; c < k; c++) {
        double *oc = W2A + (size_t)c * (size_t)m;
        const double *ac = A + (size_t)c * (size_t)m;
        for (j = 0; j < m; j++) {
            double aj = ac[j];
            if (aj > DEFI_EPS) {
                const double *wc = W2 + (size_t)j * (size_t)m;
                for (i = 0; i < m; i++)
                    oc[i] += wc[i] * aj;
            }
        }
    }

    for (c = 0; c < k; c++) {
        double t2 = 0.0;
        for (i = 0; i < m; i++)
            t2 += MAT(A, i, c, m) * MAT(W2A, i, c, m);
        tr2[c] = t2;
        if (tr1[c] > 1e-12 && t2 > DEFI_EPS) {
            double h = log2((tr1[c] * tr1[c]) / t2);
            H_wc[c] = (h > 0.0) ? h : 0.0;
        } else {
            H_wc[c] = 0.0;
        }
    }

    if (wt_mode == 1) {
        for (c = 0; c < k; c++)
            mean_H += P_c[c] * H_wc[c];
    } else {
        for (c = 0; c < k; c++)
            mean_H += H_wc[c];
        mean_H /= (double)k;
    }

    tot_corr = mean_H * (double)k - H_global;
    sys_ent  = mean_H * neff_use;
    g2_use   = (g2 >= 0.0) ? g2
             : defi_max(1.0, 0.08 * neff_use / log(defi_max(neff_use, 3.0)));

    for (c = 0; c < k; c++) {
        if (P_c[c] > DEFI_EPS)
            H_size -= P_c[c] * log(P_c[c]);
    }
    if (gbal > 0.0 && k > 1) {
        double Ht = log((double)k);
        if (bal_mode == 1) {
            bal_pen = gbal * defi_max(0.0, Ht - H_size);
        } else if (bal_mode == 2 && H_size < 0.5 * Ht) {
            double diff = 0.5 * Ht - H_size;
            bal_pen = gbal * (diff * diff) / Ht;
        }
    }

    for (i = 0; i < m; i++) {
        double hi = 0.0;
        for (c = 0; c < k; c++) {
            double u = MAT(U, i, act[c], m);
            if (u > DEFI_EPS)
                hi -= u * log(u);
        }
        H_cond_w += w[i] * hi;
    }
    H_marg = H_cond_w / W1;
    H_cond_tot = neff_use * H_marg;

    wg1 = defi_clamp(g1, 0.0, 1.0);
    bic_pen = (double)k * log(neff_use);
    dim_pen = g2_use * (double)k * log(neff_use);
    icl_pen = (gent > 0.0) ? (gent * wg1 * H_cond_tot) : 0.0;
    tefi_part = (mean_H - H_global) + tot_corr * sqrt((double)k);
    fit_val = wg1 * (sys_ent + bic_pen) + (1.0 - wg1) * tefi_part
            + dim_pen + bal_pen + icl_pen;

    PROTECT(s_Hwc = allocVector(REALSXP, k));
    for (c = 0; c < k; c++)
        REAL(s_Hwc)[c] = H_wc[c];

    {
        const char *nms[] = {
            "fit", "K_active", "W1", "W2_sum", "N_eff", "H_global",
            "mean_H_wc", "H_wc", "sys_ent", "bic_pen", "dim_pen",
            "icl_pen", "bal_pen", "H_marg", "gamma2"
        };
        PROTECT(s_res = allocVector(VECSXP, 15));
        PROTECT(s_names = allocVector(STRSXP, 15));
        for (i = 0; i < 15; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res,  0, ScalarReal(fit_val));
        SET_VECTOR_ELT(s_res,  1, ScalarInteger(k));
        SET_VECTOR_ELT(s_res,  2, ScalarReal(W1));
        SET_VECTOR_ELT(s_res,  3, ScalarReal(W2_sum));
        SET_VECTOR_ELT(s_res,  4, ScalarReal(neff_use));
        SET_VECTOR_ELT(s_res,  5, ScalarReal(H_global));
        SET_VECTOR_ELT(s_res,  6, ScalarReal(mean_H));
        SET_VECTOR_ELT(s_res,  7, s_Hwc);
        SET_VECTOR_ELT(s_res,  8, ScalarReal(sys_ent));
        SET_VECTOR_ELT(s_res,  9, ScalarReal(bic_pen));
        SET_VECTOR_ELT(s_res, 10, ScalarReal(dim_pen));
        SET_VECTOR_ELT(s_res, 11, ScalarReal(icl_pen));
        SET_VECTOR_ELT(s_res, 12, ScalarReal(bal_pen));
        SET_VECTOR_ELT(s_res, 13, ScalarReal(H_marg));
        SET_VECTOR_ELT(s_res, 14, ScalarReal(g2_use));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(3);
    return s_res;
}

/*
 * §4. Stratified Orthogonal Random Fourier Features (ORF) Projection
 *
 * Maps X (n x p) through frequency matrix Omega (R x p) into Phi (n x 2R)
 * satisfying ||Phi[i, ]||_2^2 = 1 and E[Phi(x)^T Phi(y)] = W^2(x, y).
 */
SEXP
C_eval_orf_features(SEXP s_X, SEXP s_Omega)
{
    int n, p, R, i, r, d;
    const double *X, *Om;
    double scale;
    SEXP s_Phi;
    double *Phi;

    n = nrows(s_X);
    p = ncols(s_X);
    R = nrows(s_Omega);
    X = REAL(s_X);
    Om = REAL(s_Omega);
    scale = 1.0 / sqrt((double)R);

    PROTECT(s_Phi = allocMatrix(REALSXP, n, 2 * R));
    Phi = REAL(s_Phi);

    for (r = 0; r < R; r++) {
        for (i = 0; i < n; i++) {
            double v = 0.0;
            for (d = 0; d < p; d++)
                v += MAT(X, i, d, n) * MAT(Om, r, d, R);
            MAT(Phi, i, r, n)     = scale * cos(v);
            MAT(Phi, i, r + R, n) = scale * sin(v);
        }
    }

    UNPROTECT(1);
    return s_Phi;
}

/*
 * §5. Dual-Timescale O(D) Renyi-2 Cauchy-Schwarz (D_CS) Drift Monitor
 *
 * Maintains fast (lam_fast) and slow (lam_slow) ORF sketches z_fast, z_slow
 * and computes D_CS(t) = -log_2(<z_fast, z_slow> / (||z_fast|| ||z_slow||)).
 */
SEXP
C_stream_dcs_monitor(SEXP s_Phi, SEXP s_lf, SEXP s_ls, SEXP s_warm,
                     SEXP s_zthr, SEXP s_floor, SEXP s_conf,
                     SEXP s_cool, SEXP s_reset)
{
    int T, D, warmup, conf_len, cooldown, reset_slow;
    int t, j, warm_start, n_base = 0, calibrated = 0, consec = 0;
    int last_alarm, n_alarms = 0;
    const double *Phi;
    double lf, ls, zthr, floor_v, wf = 0.0, ws = 0.0;
    double base_med = 0.01, base_mad = 0.005;
    double *zf, *zs, *base_vals, *devs;
    int *alarm_buf;
    SEXP s_dcs, s_mmd2, s_h2f, s_thr, s_alm, s_atimes, s_res, s_names;
    double *dcs_p, *mmd_p, *h2f_p, *thr_p;
    int *alm_p;

    T = nrows(s_Phi);
    D = ncols(s_Phi);
    Phi = REAL(s_Phi);
    lf = asReal(s_lf);
    ls = asReal(s_ls);
    warmup = asInteger(s_warm);
    zthr = asReal(s_zthr);
    floor_v = asReal(s_floor);
    conf_len = asInteger(s_conf);
    cooldown = asInteger(s_cool);
    reset_slow = asLogical(s_reset);

    zf = (double *)R_alloc((size_t)D, sizeof(double));
    zs = (double *)R_alloc((size_t)D, sizeof(double));
    memset(zf, 0, (size_t)D * sizeof(double));
    memset(zs, 0, (size_t)D * sizeof(double));

    base_vals = (double *)R_alloc((size_t)(warmup > 0 ? warmup : 1), sizeof(double));
    devs      = (double *)R_alloc((size_t)(warmup > 0 ? warmup : 1), sizeof(double));
    alarm_buf = (int *)R_alloc((size_t)(T > 0 ? T : 1), sizeof(int));

    PROTECT(s_dcs  = allocVector(REALSXP, T));
    PROTECT(s_mmd2 = allocVector(REALSXP, T));
    PROTECT(s_h2f  = allocVector(REALSXP, T));
    PROTECT(s_thr  = allocVector(REALSXP, T));
    PROTECT(s_alm  = allocVector(INTSXP, T));
    dcs_p = REAL(s_dcs);
    mmd_p = REAL(s_mmd2);
    h2f_p = REAL(s_h2f);
    thr_p = REAL(s_thr);
    alm_p = INTEGER(s_alm);
    memset(alm_p, 0, (size_t)T * sizeof(int));

    warm_start = (warmup / 2 < 50) ? (warmup / 2) : 50;
    last_alarm = -cooldown - 10;

    for (t = 0; t < T; t++) {
        double nf2 = 0.0, ns2 = 0.0, dot_fs = 0.0, mmd2 = 0.0;
        double cos_th, dcs, rat_f, thr;

        wf = lf * wf + 1.0;
        ws = ls * ws + 1.0;
        for (j = 0; j < D; j++) {
            double phi_tj = MAT(Phi, t, j, T);
            zf[j] = lf * zf[j] + phi_tj;
            zs[j] = ls * zs[j] + phi_tj;
            nf2 += zf[j] * zf[j];
            ns2 += zs[j] * zs[j];
            dot_fs += zf[j] * zs[j];
            double dm = (zf[j] / defi_max(wf, 1e-12))
                      - (zs[j] / defi_max(ws, 1e-12));
            mmd2 += dm * dm;
        }
        cos_th = defi_clamp(dot_fs / sqrt(defi_max(nf2, 1e-18) * defi_max(ns2, 1e-18)),
                            1e-12, 1.0);
        dcs = defi_max(0.0, -log2(cos_th));
        dcs_p[t] = dcs;
        mmd_p[t] = mmd2;
        rat_f = (wf * wf) / defi_max(nf2, 1e-18);
        h2f_p[t] = (rat_f > 1.0) ? log2(rat_f) : 0.0;

        if (t >= warm_start && t < warmup)
            base_vals[n_base++] = dcs;

        if (!calibrated && t == warmup - 1 && n_base > 0) {
            qsort(base_vals, (size_t)n_base, sizeof(double), defi_cmp_double);
            base_med = base_vals[n_base / 2];
            for (j = 0; j < n_base; j++)
                devs[j] = fabs(base_vals[j] - base_med);
            qsort(devs, (size_t)n_base, sizeof(double), defi_cmp_double);
            base_mad = defi_max(1.4826 * devs[n_base / 2], 1e-4);
            calibrated = 1;
        }

        thr = defi_max(floor_v, base_med + zthr * base_mad);
        thr_p[t] = thr;

        if (calibrated && (t - last_alarm) > cooldown) {
            if (dcs > thr) {
                consec++;
                if (consec >= conf_len) {
                    alm_p[t] = 1;
                    alarm_buf[n_alarms++] = t + 1;
                    last_alarm = t;
                    consec = 0;
                    if (reset_slow) {
                        memcpy(zs, zf, (size_t)D * sizeof(double));
                        ws = wf;
                    }
                }
            } else {
                consec = 0;
            }
        }
    }

    PROTECT(s_atimes = allocVector(INTSXP, n_alarms));
    for (j = 0; j < n_alarms; j++)
        INTEGER(s_atimes)[j] = alarm_buf[j];

    {
        const char *nms[] = {
            "dcs", "mmd2", "H2_fast", "threshold", "alarm",
            "alarm_times", "base_med", "base_mad"
        };
        PROTECT(s_res = allocVector(VECSXP, 8));
        PROTECT(s_names = allocVector(STRSXP, 8));
        for (j = 0; j < 8; j++)
            SET_STRING_ELT(s_names, j, mkChar(nms[j]));
        SET_VECTOR_ELT(s_res, 0, s_dcs);
        SET_VECTOR_ELT(s_res, 1, s_mmd2);
        SET_VECTOR_ELT(s_res, 2, s_h2f);
        SET_VECTOR_ELT(s_res, 3, s_thr);
        SET_VECTOR_ELT(s_res, 4, s_alm);
        SET_VECTOR_ELT(s_res, 5, s_atimes);
        SET_VECTOR_ELT(s_res, 6, ScalarReal(base_med));
        SET_VECTOR_ELT(s_res, 7, ScalarReal(base_mad));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(8);
    return s_res;
}

/*
 * §6. Bounded-Memory Damped Micro-Cluster Coreset Engine (O(M p) per point)
 *
 * Each micro-cluster stores exact additive Clustering Features:
 *   (w_m, w2_m, LS_m in R^p, SS_m in R^{p x p}, t_last_m).
 * Lazy exponential decay rescales every 100 points and at chunk exit; when
 * M > M_max, stale outliers are pruned and closest pairs are merged via exact
 * CF addition, conserving W_1, W_2, N_eff, LS, and SS.
 */
static SEXP
list_get_el(SEXP list, const char *name)
{
    SEXP nms = getAttrib(list, R_NamesSymbol);
    int i, n = length(list);
    for (i = 0; i < n; i++) {
        if (strcmp(CHAR(STRING_ELT(nms, i)), name) == 0)
            return VECTOR_ELT(list, i);
    }
    return R_NilValue;
}

static void
mc_flush_lazy(int *lazy_steps, double lambda, int M, int p,
              double *w_v, double *w2_v, double *LS, double *SS)
{
    int m, k, pp = p * p;
    double f1, f2;

    if (*lazy_steps <= 0 || lambda >= 1.0)
        return;
    f1 = pow(lambda, (double)(*lazy_steps));
    f2 = f1 * f1;
    for (m = 0; m < M; m++) {
        w_v[m]  *= f1;
        w2_v[m] *= f2;
        for (k = 0; k < p; k++)
            LS[m * p + k] *= f1;
        for (k = 0; k < pp; k++)
            SS[(size_t)m * (size_t)pp + (size_t)k] *= f1;
    }
    *lazy_steps = 0;
}

SEXP
C_mc_ingest_chunk(SEXP s_X, SEXP s_state, SEXP s_lam, SEXP s_Mmax,
                  SEXP s_rmult, SEXP s_rcap, SEXP s_rinit,
                  SEXP s_prune, SEXP s_shock)
{
    int n_new, p, M_max, cap, M = 0, pp, i, j, d, m, lazy = 0, t_global = 0;
    const double *X;
    double lam, rmult, rcap, rinit, prune_w, shock, run_w1 = 0.0;
    double *w_v, *w2_v, *LS, *SS, *run_LS, *run_SSd, *x_row, *mu_tmp;
    int *age;
    SEXP s_nov, s_ass, s_wo, s_w2o, s_LSo, s_SSo, s_muo, s_covo, s_viso, s_ageo;
    SEXP s_rLS, s_rSSd, s_dim3, s_res, s_names;
    double *nov_p;
    int *ass_p;

    n_new = nrows(s_X);
    p = ncols(s_X);
    pp = p * p;
    X = REAL(s_X);

    lam     = asReal(s_lam);
    M_max   = asInteger(s_Mmax);
    rmult   = asReal(s_rmult);
    rcap    = asReal(s_rcap);
    rinit   = asReal(s_rinit);
    prune_w = asReal(s_prune);
    shock   = asReal(s_shock);

    cap = M_max + 4;
    w_v     = (double *)R_alloc((size_t)cap, sizeof(double));
    w2_v    = (double *)R_alloc((size_t)cap, sizeof(double));
    LS      = (double *)R_alloc((size_t)cap * (size_t)p, sizeof(double));
    SS      = (double *)R_alloc((size_t)cap * (size_t)pp, sizeof(double));
    age     = (int *)R_alloc((size_t)cap, sizeof(int));
    run_LS  = (double *)R_alloc((size_t)p, sizeof(double));
    run_SSd = (double *)R_alloc((size_t)p, sizeof(double));
    x_row   = (double *)R_alloc((size_t)p, sizeof(double));
    mu_tmp  = (double *)R_alloc((size_t)p, sizeof(double));
    memset(run_LS,  0, (size_t)p * sizeof(double));
    memset(run_SSd, 0, (size_t)p * sizeof(double));

    if (!isNull(s_state)) {
        SEXP sw  = list_get_el(s_state, "w");
        SEXP sw2 = list_get_el(s_state, "w2");
        SEXP sLS = list_get_el(s_state, "LS");
        SEXP sSS = list_get_el(s_state, "SS");
        SEXP sag = list_get_el(s_state, "t_last");
        int M0 = length(sw);
        if (M0 > M_max)
            M0 = M_max;
        M = M0;
        for (m = 0; m < M0; m++) {
            w_v[m]  = REAL(sw)[m] * shock;
            w2_v[m] = REAL(sw2)[m] * shock * shock;
            age[m]  = INTEGER(sag)[m];
            for (d = 0; d < p; d++)
                LS[m * p + d] = MAT(REAL(sLS), m, d, length(sw)) * shock;
            for (d = 0; d < pp; d++)
                SS[(size_t)m * (size_t)pp + (size_t)d] =
                    REAL(sSS)[(size_t)m * (size_t)pp + (size_t)d] * shock;
        }
        t_global = asInteger(list_get_el(s_state, "t_global"));
        run_w1   = asReal(list_get_el(s_state, "run_w1")) * shock;
        {
            const double *rls = REAL(list_get_el(s_state, "run_LS"));
            const double *rss = REAL(list_get_el(s_state, "run_SS_diag"));
            for (d = 0; d < p; d++) {
                run_LS[d]  = rls[d] * shock;
                run_SSd[d] = rss[d] * shock;
            }
        }
    }

    PROTECT(s_nov = allocVector(REALSXP, n_new));
    PROTECT(s_ass = allocVector(INTSXP, n_new));
    nov_p = REAL(s_nov);
    ass_p = INTEGER(s_ass);

    for (i = 0; i < n_new; i++) {
        double g_var_sum = 0.0, g_scale, cur_s, inv_s, inv_s2;
        int best_m = 0, has_core = 0;
        double best_d2 = 1e30, best_cd2 = 1e30, best_crad, best_d;
        double r_cap_v, r_init_v, r_max;

        t_global++;
        run_w1 = lam * run_w1 + 1.0;
        for (d = 0; d < p; d++) {
            double xv = MAT(X, i, d, n_new);
            x_row[d] = xv;
            run_LS[d]  = lam * run_LS[d] + xv;
            run_SSd[d] = lam * run_SSd[d] + xv * xv;
            double gm = run_LS[d] / defi_max(run_w1, 1e-12);
            double gv = defi_clamp((run_SSd[d] / defi_max(run_w1, 1e-12)) - gm * gm,
                                   1e-6, 1e12);
            g_var_sum += gv;
        }
        g_scale = sqrt(g_var_sum);
        if (run_w1 < 5.0 || g_scale < 1e-4)
            g_scale = 1.0;

        if (lam < 1.0 && M > 0) {
            lazy++;
            if (lazy >= 100)
                mc_flush_lazy(&lazy, lam, M, p, w_v, w2_v, LS, SS);
        }
        cur_s  = (lam < 1.0 && lazy > 0) ? pow(lam, (double)lazy) : 1.0;
        inv_s  = 1.0 / cur_s;
        inv_s2 = inv_s * inv_s;

        if (M == 0) {
            w_v[0] = inv_s;
            w2_v[0] = inv_s2;
            age[0] = t_global;
            for (d = 0; d < p; d++)
                LS[d] = inv_s * x_row[d];
            for (j = 0; j < p; j++)
                for (d = 0; d < p; d++)
                    SS[d + j * p] = inv_s * x_row[d] * x_row[j];
            M = 1;
            nov_p[i] = 0.0;
            ass_p[i] = 1;
            continue;
        }

        best_crad = 0.5 * g_scale;
        for (m = 0; m < M; m++) {
            double inv_wm = 1.0 / defi_max(w_v[m], DEFI_EPS);
            double d2 = 0.0;
            for (d = 0; d < p; d++) {
                double mu_d = LS[m * p + d] * inv_wm;
                double diff = x_row[d] - mu_d;
                mu_tmp[d] = mu_d;
                d2 += diff * diff;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_m = m;
            }
            if (w_v[m] * cur_s >= 1.5 && d2 < best_cd2) {
                double tr_s = 0.0;
                const double *ssm = SS + (size_t)m * (size_t)pp;
                for (d = 0; d < p; d++)
                    tr_s += ssm[d + d * p] * inv_wm - mu_tmp[d] * mu_tmp[d];
                best_cd2 = d2;
                best_crad = defi_max(sqrt(defi_max(tr_s, 1e-8)), 0.08 * g_scale);
                has_core = 1;
            }
        }

        best_d = sqrt(best_d2);
        nov_p[i] = has_core ? (sqrt(best_cd2) / defi_max(best_crad, 1e-6))
                            : (best_d / defi_max(g_scale, 1e-6));

        r_cap_v  = rcap * g_scale;
        r_init_v = rinit * g_scale;
        r_max    = r_init_v;
        if (w_v[best_m] * cur_s > 1.8) {
            double inv_wb = 1.0 / w_v[best_m];
            double tr_s = 0.0;
            const double *ssb = SS + (size_t)best_m * (size_t)pp;
            for (d = 0; d < p; d++) {
                double mb = LS[best_m * p + d] * inv_wb;
                tr_s += ssb[d + d * p] * inv_wb - mb * mb;
            }
            r_max = defi_min(r_cap_v,
                             defi_max(r_init_v * 0.65, rmult * sqrt(defi_max(tr_s, 0.0))));
        }

        if (best_d <= r_max) {
            double *ssb = SS + (size_t)best_m * (size_t)pp;
            w_v[best_m]  += inv_s;
            w2_v[best_m] += inv_s2;
            for (d = 0; d < p; d++)
                LS[best_m * p + d] += inv_s * x_row[d];
            for (j = 0; j < p; j++)
                for (d = 0; d < p; d++)
                    ssb[d + j * p] += inv_s * x_row[d] * x_row[j];
            age[best_m] = t_global;
            ass_p[i] = best_m + 1;
        } else {
            double *ssn = SS + (size_t)M * (size_t)pp;
            w_v[M]  = inv_s;
            w2_v[M] = inv_s2;
            for (d = 0; d < p; d++)
                LS[M * p + d] = inv_s * x_row[d];
            for (j = 0; j < p; j++)
                for (d = 0; d < p; d++)
                    ssn[d + j * p] = inv_s * x_row[d] * x_row[j];
            age[M] = t_global;
            M++;
            ass_p[i] = M;
        }

        if (M > M_max) {
            mc_flush_lazy(&lazy, lam, M, p, w_v, w2_v, LS, SS);

            /* Step A: Prune decayed or stale singleton outliers. */
            if (lam < 1.0) {
                double tot_w = 0.0, w_thr;
                int dst = 0;
                for (m = 0; m < M; m++)
                    tot_w += w_v[m];
                w_thr = defi_max(prune_w, 0.0015 * tot_w);
                for (m = 0; m < M; m++) {
                    int stale = (w_v[m] < 0.85 && (t_global - age[m]) > 40);
                    if (w_v[m] >= w_thr && !stale) {
                        if (dst != m) {
                            w_v[dst]  = w_v[m];
                            w2_v[dst] = w2_v[m];
                            age[dst]  = age[m];
                            memcpy(LS + dst * p, LS + m * p, (size_t)p * sizeof(double));
                            memcpy(SS + (size_t)dst * (size_t)pp,
                                   SS + (size_t)m * (size_t)pp,
                                   (size_t)pp * sizeof(double));
                        }
                        dst++;
                    }
                }
                M = dst;
            }

            /* Step B: Merge closest pair via exact CF additivity. */
            while (M > M_max) {
                int a, b, ma = 0, mb = 1;
                double min_d2 = 1e30;
                for (a = 0; a < M - 1; a++) {
                    double iwa = 1.0 / defi_max(w_v[a], DEFI_EPS);
                    for (b = a + 1; b < M; b++) {
                        double iwb = 1.0 / defi_max(w_v[b], DEFI_EPS);
                        double d2 = 0.0;
                        for (d = 0; d < p; d++) {
                            double diff = LS[a * p + d] * iwa - LS[b * p + d] * iwb;
                            d2 += diff * diff;
                        }
                        if (d2 < min_d2) {
                            min_d2 = d2;
                            ma = a;
                            mb = b;
                        }
                    }
                }
                w_v[ma]  += w_v[mb];
                w2_v[ma] += w2_v[mb];
                if (age[mb] > age[ma])
                    age[ma] = age[mb];
                for (d = 0; d < p; d++)
                    LS[ma * p + d] += LS[mb * p + d];
                for (d = 0; d < pp; d++)
                    SS[(size_t)ma * (size_t)pp + (size_t)d] +=
                        SS[(size_t)mb * (size_t)pp + (size_t)d];

                /* Swap last micro-cluster into slot mb. */
                M--;
                if (mb < M) {
                    w_v[mb]  = w_v[M];
                    w2_v[mb] = w2_v[M];
                    age[mb]  = age[M];
                    memcpy(LS + mb * p, LS + M * p, (size_t)p * sizeof(double));
                    memcpy(SS + (size_t)mb * (size_t)pp,
                           SS + (size_t)M * (size_t)pp,
                           (size_t)pp * sizeof(double));
                }
            }
        }
    }

    mc_flush_lazy(&lazy, lam, M, p, w_v, w2_v, LS, SS);

    /* Pack final micro-cluster state into R list. */
    PROTECT(s_wo   = allocVector(REALSXP, M));
    PROTECT(s_w2o  = allocVector(REALSXP, M));
    PROTECT(s_LSo  = allocMatrix(REALSXP, M, p));
    PROTECT(s_muo  = allocMatrix(REALSXP, M, p));
    PROTECT(s_viso = allocVector(REALSXP, M));
    PROTECT(s_ageo = allocVector(INTSXP, M));
    PROTECT(s_dim3 = allocVector(INTSXP, 3));
    INTEGER(s_dim3)[0] = p;
    INTEGER(s_dim3)[1] = p;
    INTEGER(s_dim3)[2] = M;
    PROTECT(s_SSo  = allocArray(REALSXP, s_dim3));
    PROTECT(s_covo = allocArray(REALSXP, s_dim3));
    PROTECT(s_rLS  = allocVector(REALSXP, p));
    PROTECT(s_rSSd = allocVector(REALSXP, p));

    for (d = 0; d < p; d++) {
        REAL(s_rLS)[d]  = run_LS[d];
        REAL(s_rSSd)[d] = run_SSd[d];
    }

    for (m = 0; m < M; m++) {
        double inv_wm = 1.0 / defi_max(w_v[m], DEFI_EPS);
        double tr = 0.0;
        const double *ssm = SS + (size_t)m * (size_t)pp;
        double *sso = REAL(s_SSo) + (size_t)m * (size_t)pp;
        double *cvo = REAL(s_covo) + (size_t)m * (size_t)pp;

        REAL(s_wo)[m]  = w_v[m];
        REAL(s_w2o)[m] = w2_v[m];
        INTEGER(s_ageo)[m] = age[m];
        for (d = 0; d < p; d++) {
            MAT(REAL(s_LSo), m, d, M) = LS[m * p + d];
            mu_tmp[d] = LS[m * p + d] * inv_wm;
            MAT(REAL(s_muo), m, d, M) = mu_tmp[d];
        }
        memcpy(sso, ssm, (size_t)pp * sizeof(double));
        for (j = 0; j < p; j++) {
            for (d = 0; d < p; d++) {
                double v = 0.5 * ((ssm[d + j * p] + ssm[j + d * p]) * inv_wm)
                         - mu_tmp[d] * mu_tmp[j];
                if (d == j && v < 0.0)
                    v = 0.0;
                cvo[d + j * p] = v;
            }
            tr += cvo[j + j * p];
        }
        REAL(s_viso)[m] = defi_max(0.0, tr / (double)p);
    }

    {
        const char *nms[] = {
            "w", "w2", "LS", "SS", "mu", "cov", "v_iso", "t_last",
            "t_global", "run_w1", "run_LS", "run_SS_diag",
            "novelty", "assigned_mc"
        };
        PROTECT(s_res = allocVector(VECSXP, 14));
        PROTECT(s_names = allocVector(STRSXP, 14));
        for (i = 0; i < 14; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res,  0, s_wo);
        SET_VECTOR_ELT(s_res,  1, s_w2o);
        SET_VECTOR_ELT(s_res,  2, s_LSo);
        SET_VECTOR_ELT(s_res,  3, s_SSo);
        SET_VECTOR_ELT(s_res,  4, s_muo);
        SET_VECTOR_ELT(s_res,  5, s_covo);
        SET_VECTOR_ELT(s_res,  6, s_viso);
        SET_VECTOR_ELT(s_res,  7, s_ageo);
        SET_VECTOR_ELT(s_res,  8, ScalarInteger(t_global));
        SET_VECTOR_ELT(s_res,  9, ScalarReal(run_w1));
        SET_VECTOR_ELT(s_res, 10, s_rLS);
        SET_VECTOR_ELT(s_res, 11, s_rSSd);
        SET_VECTOR_ELT(s_res, 12, s_nov);
        SET_VECTOR_ELT(s_res, 13, s_ass);
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(15);
    return s_res;
}

/*
 * §7. Exact Sufficient-Statistic Weighted Macro-GMM EM & Soft Prediction
 *
 * Supports cov_type in {1=EII, 2=VII, 3=EEI, 4=VVI, 5=EEE, 6=VVV}, incorporating
 * exact micro-cluster internal scatter S_inner in both E- and M-steps.
 */
static int
gmm_count_params(int K, int p, int ctype)
{
    int mean_p = K * p + (K - 1), cov_p;
    if (ctype == 1)      cov_p = 1;
    else if (ctype == 2) cov_p = K;
    else if (ctype == 3) cov_p = p;
    else if (ctype == 4) cov_p = K * p;
    else if (ctype == 5) cov_p = p * (p + 1) / 2;
    else                 cov_p = K * p * (p + 1) / 2;
    return mean_p + cov_p;
}

static void
constrain_cov(double *covs, const double *pooled, const double *Nk,
              int K, int p, int ctype, double ridge)
{
    int c, i, j, pp = p * p;

    if (ctype == 1) {
        double tr = 0.0, v;
        for (i = 0; i < p; i++)
            tr += pooled[i + i * p];
        v = defi_max(tr / (double)p, ridge);
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            memset(Sc, 0, (size_t)pp * sizeof(double));
            for (i = 0; i < p; i++)
                Sc[i + i * p] = v;
        }
    } else if (ctype == 2) {
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            double tr = 0.0, v;
            for (i = 0; i < p; i++)
                tr += Sc[i + i * p];
            v = defi_max(tr / (double)p, ridge);
            memset(Sc, 0, (size_t)pp * sizeof(double));
            for (i = 0; i < p; i++)
                Sc[i + i * p] = v;
        }
    } else if (ctype == 3) {
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            memset(Sc, 0, (size_t)pp * sizeof(double));
            for (i = 0; i < p; i++)
                Sc[i + i * p] = defi_clamp(pooled[i + i * p], ridge, 1e12);
        }
    } else if (ctype == 4) {
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            for (j = 0; j < p; j++) {
                for (i = 0; i < p; i++) {
                    if (i != j)
                        Sc[i + j * p] = 0.0;
                    else
                        Sc[i + i * p] = defi_clamp(Sc[i + i * p], ridge, 1e12);
                }
            }
        }
    } else if (ctype == 5) {
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            for (j = 0; j < p; j++)
                for (i = 0; i < p; i++)
                    Sc[i + j * p] = 0.5 * (pooled[i + j * p] + pooled[j + i * p])
                                  + ((i == j) ? ridge : 0.0);
        }
    } else {
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            double sh = (Nk && Nk[c] < (double)(p + 2)) ? 0.15 : 0.0;
            for (j = 0; j < p; j++) {
                for (i = j; i < p; i++) {
                    double v = (1.0 - sh) * 0.5 * (Sc[i + j * p] + Sc[j + i * p])
                             + sh * 0.5 * (pooled[i + j * p] + pooled[j + i * p])
                             + ((i == j) ? ridge : 0.0);
                    Sc[i + j * p] = v;
                    Sc[j + i * p] = v;
                }
            }
        }
    }
}

SEXP
C_weighted_mc_gmm_em(SEXP s_mu, SEXP s_S, SEXP s_w, SEXP s_w2,
                     SEXP s_K, SEXP s_ctype, SEXP s_maxit, SEXP s_tol,
                     SEXP s_init, SEXP s_ridge, SEXP s_seed)
{
    int M, p, pp, K, ctype, maxit, seed, m, i, j, c, it, conv = 0, npar;
    const double *mu, *S_in, *w, *w2;
    double tol, ridge_frac, W1 = 0.0, W2s = 0.0, neff, pi_const, ridge;
    double *g_mean, *g_cov, *pooled, *L_buf, *invS, *dvec, *log_resp, *Nk;
    double *pi_c, *means, *covs, *U;
    double prev_ll = -1e30, cur_ll = -1e30, H_cond_w = 0.0, H_marg, sc_eff, bic, icl;
    SEXP s_U, s_pi, s_means, s_covs, s_dim3, s_res, s_names;

    M = nrows(s_mu);
    p = ncols(s_mu);
    pp = p * p;
    K = asInteger(s_K);
    ctype = asInteger(s_ctype);
    maxit = asInteger(s_maxit);
    tol = asReal(s_tol);
    ridge_frac = asReal(s_ridge);
    seed = asInteger(s_seed);

    mu   = REAL(s_mu);
    S_in = REAL(s_S);
    w    = REAL(s_w);
    w2   = REAL(s_w2);

    for (m = 0; m < M; m++) {
        W1 += w[m];
        W2s += w2[m];
    }
    neff = defi_max(2.0, (W1 * W1) / defi_max(W2s, DEFI_EPS));
    pi_const = -0.5 * (double)p * log(2.0 * DEFI_PI);

    g_mean   = (double *)R_alloc((size_t)p, sizeof(double));
    g_cov    = (double *)R_alloc((size_t)pp, sizeof(double));
    pooled   = (double *)R_alloc((size_t)pp, sizeof(double));
    L_buf    = (double *)R_alloc((size_t)pp, sizeof(double));
    invS     = (double *)R_alloc((size_t)pp, sizeof(double));
    dvec     = (double *)R_alloc((size_t)p, sizeof(double));
    Nk       = (double *)R_alloc((size_t)K, sizeof(double));
    log_resp = (double *)R_alloc((size_t)M * (size_t)K, sizeof(double));

    memset(g_mean, 0, (size_t)p * sizeof(double));
    memset(g_cov,  0, (size_t)pp * sizeof(double));
    for (m = 0; m < M; m++) {
        for (i = 0; i < p; i++)
            g_mean[i] += w[m] * MAT(mu, m, i, M);
    }
    for (i = 0; i < p; i++)
        g_mean[i] /= defi_max(W1, DEFI_EPS);

    for (m = 0; m < M; m++) {
        const double *Sm = S_in + (size_t)m * (size_t)pp;
        for (i = 0; i < p; i++)
            dvec[i] = MAT(mu, m, i, M) - g_mean[i];
        for (j = 0; j < p; j++)
            for (i = 0; i < p; i++)
                g_cov[i + j * p] += w[m] * (Sm[i + j * p] + dvec[i] * dvec[j]);
    }
    for (i = 0; i < pp; i++)
        g_cov[i] /= defi_max(W1, DEFI_EPS);

    {
        double tr = 0.0;
        for (i = 0; i < p; i++)
            tr += g_cov[i + i * p];
        ridge = ridge_frac * defi_max(tr / (double)p, 1e-6);
    }

    if (K > M) {
        PROTECT(s_res = allocVector(VECSXP, 3));
        PROTECT(s_names = allocVector(STRSXP, 3));
        SET_STRING_ELT(s_names, 0, mkChar("converged"));
        SET_STRING_ELT(s_names, 1, mkChar("bic"));
        SET_STRING_ELT(s_names, 2, mkChar("icl"));
        SET_VECTOR_ELT(s_res, 0, ScalarLogical(0));
        SET_VECTOR_ELT(s_res, 1, ScalarReal(-1e15));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(-1e15));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    PROTECT(s_U     = allocMatrix(REALSXP, M, K));
    PROTECT(s_pi    = allocVector(REALSXP, K));
    PROTECT(s_means = allocMatrix(REALSXP, K, p));
    PROTECT(s_dim3  = allocVector(INTSXP, 3));
    INTEGER(s_dim3)[0] = p;
    INTEGER(s_dim3)[1] = p;
    INTEGER(s_dim3)[2] = K;
    PROTECT(s_covs  = allocArray(REALSXP, s_dim3));

    U     = REAL(s_U);
    pi_c  = REAL(s_pi);
    means = REAL(s_means);
    covs  = REAL(s_covs);

    /* Closed-form K == 1. */
    if (K == 1) {
        double ld = 0.0, ll = 0.0;
        pi_c[0] = 1.0;
        for (i = 0; i < p; i++)
            MAT(means, 0, i, 1) = g_mean[i];
        memcpy(covs, g_cov, (size_t)pp * sizeof(double));
        constrain_cov(covs, g_cov, NULL, 1, p, ctype, ridge);
        defi_chol_inv_logdet(covs, p, L_buf, invS, &ld);
        for (m = 0; m < M; m++) {
            const double *Sm = S_in + (size_t)m * (size_t)pp;
            double quad = 0.0, tr_in = 0.0;
            MAT(U, m, 0, M) = 1.0;
            for (i = 0; i < p; i++)
                dvec[i] = MAT(mu, m, i, M) - g_mean[i];
            for (j = 0; j < p; j++) {
                double s = 0.0;
                for (i = 0; i < p; i++) {
                    s += invS[i + j * p] * dvec[i];
                    tr_in += invS[i + j * p] * Sm[i + j * p];
                }
                quad += dvec[j] * s;
            }
            ll += w[m] * (pi_const - 0.5 * ld - 0.5 * (quad + tr_in));
        }
        npar = gmm_count_params(1, p, ctype);
        sc_eff = neff / defi_max(W1, DEFI_EPS);
        bic = 2.0 * sc_eff * ll - (double)npar * log(neff);
        cur_ll = ll;
        icl = bic;
        H_marg = 0.0;
        conv = 1;
        goto pack_gmm;
    }

    /* Initialize centers via user init or weighted k-means++. */
    if (!isNull(s_init) && nrows(s_init) == K && ncols(s_init) == p) {
        memcpy(means, REAL(s_init), (size_t)K * (size_t)p * sizeof(double));
    } else {
        defi_rng_t rng;
        double *min_d2 = (double *)R_alloc((size_t)M, sizeof(double));
        double u_r, cum;
        int pick = 0;

        defi_rng_seed(&rng, (uint64_t)(seed > 0 ? seed : 42));
        u_r = defi_rng_unif(&rng) * W1;
        cum = 0.0;
        for (m = 0; m < M; m++) {
            cum += w[m];
            if (cum >= u_r) {
                pick = m;
                break;
            }
        }
        for (i = 0; i < p; i++)
            MAT(means, 0, i, K) = MAT(mu, pick, i, M);
        for (m = 0; m < M; m++)
            min_d2[m] = 1e30;

        for (c = 1; c < K; c++) {
            double sprob = 0.0;
            for (m = 0; m < M; m++) {
                double d2 = 0.0;
                for (i = 0; i < p; i++) {
                    double diff = MAT(mu, m, i, M) - MAT(means, c - 1, i, K);
                    d2 += diff * diff;
                }
                if (d2 < min_d2[m])
                    min_d2[m] = d2;
                sprob += w[m] * min_d2[m];
            }
            if (sprob <= DEFI_EPS) {
                pick = c % M;
            } else {
                u_r = defi_rng_unif(&rng) * sprob;
                cum = 0.0;
                pick = M - 1;
                for (m = 0; m < M; m++) {
                    cum += w[m] * min_d2[m];
                    if (cum >= u_r) {
                        pick = m;
                        break;
                    }
                }
            }
            for (i = 0; i < p; i++)
                MAT(means, c, i, K) = MAT(mu, pick, i, M);
        }
    }

    for (c = 0; c < K; c++) {
        double *Sc = covs + (size_t)c * (size_t)pp;
        pi_c[c] = 1.0 / (double)K;
        for (j = 0; j < p; j++)
            for (i = 0; i < p; i++)
                Sc[i + j * p] = 0.5 * g_cov[i + j * p] + ((i == j) ? ridge : 0.0);
    }

    for (it = 0; it < maxit; it++) {
        int ok = 1;
        /* E-step */
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            double ld = 0.0, lpi = log(defi_max(pi_c[c], 1e-12));
            if (!defi_chol_inv_logdet(Sc, p, L_buf, invS, &ld)) {
                for (i = 0; i < p; i++)
                    Sc[i + i * p] += 10.0 * ridge;
                if (!defi_chol_inv_logdet(Sc, p, L_buf, invS, &ld)) {
                    for (i = 0; i < p; i++)
                        Sc[i + i * p] += 100.0 * ridge;
                    if (!defi_chol_inv_logdet(Sc, p, L_buf, invS, &ld)) {
                        ok = 0;
                        break;
                    }
                }
            }
            for (m = 0; m < M; m++) {
                const double *Sm = S_in + (size_t)m * (size_t)pp;
                double quad = 0.0, tr_in = 0.0;
                for (i = 0; i < p; i++)
                    dvec[i] = MAT(mu, m, i, M) - MAT(means, c, i, K);
                for (j = 0; j < p; j++) {
                    double s = 0.0;
                    for (i = 0; i < p; i++) {
                        s += invS[i + j * p] * dvec[i];
                        tr_in += invS[i + j * p] * Sm[i + j * p];
                    }
                    quad += dvec[j] * s;
                }
                MAT(log_resp, m, c, M) = lpi + pi_const - 0.5 * ld
                                       - 0.5 * (quad + tr_in);
            }
        }
        if (!ok)
            break;

        cur_ll = 0.0;
        for (m = 0; m < M; m++) {
            double rmax = MAT(log_resp, m, 0, M), sexp = 0.0;
            for (c = 1; c < K; c++) {
                double v = MAT(log_resp, m, c, M);
                if (v > rmax)
                    rmax = v;
            }
            for (c = 0; c < K; c++) {
                double e = exp(MAT(log_resp, m, c, M) - rmax);
                MAT(U, m, c, M) = e;
                sexp += e;
            }
            if (sexp <= 1e-300) {
                for (c = 0; c < K; c++)
                    MAT(U, m, c, M) = 1.0 / (double)K;
            } else {
                for (c = 0; c < K; c++)
                    MAT(U, m, c, M) /= sexp;
            }
            cur_ll += w[m] * (rmax + log(defi_max(sexp, 1e-300)));
        }

        if (it > 2 && fabs(cur_ll - prev_ll) < tol * (1.0 + fabs(prev_ll))) {
            conv = 1;
            break;
        }
        prev_ll = cur_ll;

        /* M-step */
        {
            double pi_sum = 0.0, min_mass = 1e-4 * W1;
            for (c = 0; c < K; c++) {
                double nk = 0.0;
                for (m = 0; m < M; m++)
                    nk += w[m] * MAT(U, m, c, M);
                Nk[c] = nk;
                pi_c[c] = defi_max(nk, min_mass) / W1;
                pi_sum += pi_c[c];
            }
            for (c = 0; c < K; c++)
                pi_c[c] /= pi_sum;
        }

        memset(pooled, 0, (size_t)pp * sizeof(double));
        for (c = 0; c < K; c++) {
            double *Sc = covs + (size_t)c * (size_t)pp;
            if (Nk[c] > 1e-8) {
                for (i = 0; i < p; i++) {
                    double s = 0.0;
                    for (m = 0; m < M; m++)
                        s += w[m] * MAT(U, m, c, M) * MAT(mu, m, i, M);
                    MAT(means, c, i, K) = s / Nk[c];
                }
            }
            memset(Sc, 0, (size_t)pp * sizeof(double));
            for (m = 0; m < M; m++) {
                double wmc = w[m] * MAT(U, m, c, M);
                if (wmc > 1e-14) {
                    const double *Sm = S_in + (size_t)m * (size_t)pp;
                    for (i = 0; i < p; i++)
                        dvec[i] = MAT(mu, m, i, M) - MAT(means, c, i, K);
                    for (j = 0; j < p; j++)
                        for (i = 0; i < p; i++)
                            Sc[i + j * p] += wmc * (Sm[i + j * p] + dvec[i] * dvec[j]);
                }
            }
            for (i = 0; i < pp; i++)
                pooled[i] += Sc[i];
            if (Nk[c] > 1e-8) {
                for (i = 0; i < pp; i++)
                    Sc[i] /= Nk[c];
            } else {
                memcpy(Sc, g_cov, (size_t)pp * sizeof(double));
            }
        }
        for (i = 0; i < pp; i++)
            pooled[i] /= defi_max(W1, DEFI_EPS);

        constrain_cov(covs, pooled, Nk, K, p, ctype, ridge);
    }

    for (m = 0; m < M; m++) {
        double hm = 0.0;
        for (c = 0; c < K; c++) {
            double u = MAT(U, m, c, M);
            if (u > DEFI_EPS)
                hm -= u * log(u);
        }
        H_cond_w += w[m] * hm;
    }
    H_marg = H_cond_w / defi_max(W1, DEFI_EPS);
    npar = gmm_count_params(K, p, ctype);
    sc_eff = neff / defi_max(W1, DEFI_EPS);
    bic = 2.0 * sc_eff * cur_ll - (double)npar * log(neff);
    icl = bic - 2.0 * neff * H_marg;

pack_gmm:
    {
        const char *nms[] = {
            "U", "pi", "means", "covs", "loglik", "n_params",
            "bic", "icl", "H_marg", "converged"
        };
        PROTECT(s_res = allocVector(VECSXP, 10));
        PROTECT(s_names = allocVector(STRSXP, 10));
        for (i = 0; i < 10; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, s_U);
        SET_VECTOR_ELT(s_res, 1, s_pi);
        SET_VECTOR_ELT(s_res, 2, s_means);
        SET_VECTOR_ELT(s_res, 3, s_covs);
        SET_VECTOR_ELT(s_res, 4, ScalarReal(cur_ll));
        SET_VECTOR_ELT(s_res, 5, ScalarInteger(npar));
        SET_VECTOR_ELT(s_res, 6, ScalarReal(bic));
        SET_VECTOR_ELT(s_res, 7, ScalarReal(icl));
        SET_VECTOR_ELT(s_res, 8, ScalarReal(H_marg));
        SET_VECTOR_ELT(s_res, 9, ScalarLogical(conv));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(7);
    return s_res;
}

/*
 * Evaluate soft Gaussian mixture posterior responsibilities U (n x K).
 */
SEXP
C_predict_gmm_soft(SEXP s_X, SEXP s_pi, SEXP s_means, SEXP s_covs)
{
    int n, p, pp, K, i, j, c, m;
    const double *X, *pi_c, *means, *covs;
    double pi_const;
    double *Sc, *L_buf, *invS, *dvec, *lr;
    SEXP s_U;
    double *U;

    n = nrows(s_X);
    p = ncols(s_X);
    pp = p * p;
    K = nrows(s_means);
    X = REAL(s_X);
    pi_c = REAL(s_pi);
    means = REAL(s_means);
    covs = REAL(s_covs);
    pi_const = -0.5 * (double)p * log(2.0 * DEFI_PI);

    PROTECT(s_U = allocMatrix(REALSXP, n, K));
    U = REAL(s_U);
    if (K == 1) {
        for (i = 0; i < n; i++)
            U[i] = 1.0;
        UNPROTECT(1);
        return s_U;
    }

    Sc    = (double *)R_alloc((size_t)pp, sizeof(double));
    L_buf = (double *)R_alloc((size_t)pp, sizeof(double));
    invS  = (double *)R_alloc((size_t)pp, sizeof(double));
    dvec  = (double *)R_alloc((size_t)p, sizeof(double));
    lr    = (double *)R_alloc((size_t)n * (size_t)K, sizeof(double));

    for (c = 0; c < K; c++) {
        const double *S_src = covs + (size_t)c * (size_t)pp;
        double ld = 0.0, lpi = log(defi_max(pi_c[c], 1e-12));
        for (j = 0; j < p; j++)
            for (i = 0; i < p; i++)
                Sc[i + j * p] = 0.5 * (S_src[i + j * p] + S_src[j + i * p]);
        if (!defi_chol_inv_logdet(Sc, p, L_buf, invS, &ld)) {
            for (i = 0; i < p; i++)
                Sc[i + i * p] += 1e-4;
            defi_chol_inv_logdet(Sc, p, L_buf, invS, &ld);
        }
        for (m = 0; m < n; m++) {
            double quad = 0.0;
            for (i = 0; i < p; i++)
                dvec[i] = MAT(X, m, i, n) - MAT(means, c, i, K);
            for (j = 0; j < p; j++) {
                double s = 0.0;
                for (i = 0; i < p; i++)
                    s += invS[i + j * p] * dvec[i];
                quad += dvec[j] * s;
            }
            MAT(lr, m, c, n) = lpi + pi_const - 0.5 * ld - 0.5 * quad;
        }
    }

    for (m = 0; m < n; m++) {
        double rmax = MAT(lr, m, 0, n), sexp = 0.0;
        for (c = 1; c < K; c++) {
            double v = MAT(lr, m, c, n);
            if (v > rmax)
                rmax = v;
        }
        for (c = 0; c < K; c++) {
            double e = exp(MAT(lr, m, c, n) - rmax);
            MAT(U, m, c, n) = e;
            sexp += e;
        }
        for (c = 0; c < K; c++)
            MAT(U, m, c, n) = (sexp > 1e-300) ? (MAT(U, m, c, n) / sexp)
                                              : (1.0 / (double)K);
    }

    UNPROTECT(1);
    return s_U;
}
