/*
 * kernels_tree.c -- Local AD-Soft-DEFI-2-ICL decision-tree C kernels.
 *
 * Implements:
 *   §1. 1D multiscale Bochner-PSD regression target kernel (W_Y, W_Y^{o2})
 *   §2. Pre-sorted CART split search + feature-conditioned bootstrap soft
 *       routing U^{(j*)} + OOB Renyi-2 optimism calibration
 *   §3. Local K = 1 vs. K = 2 AD-Soft-DEFI-2-ICL split gate with exact
 *       classification Gini <-> Renyi-2 spectral collision entropy identity:
 *         H_2(R_{Y,c}^{(q)}) = -log_2(1 - Gini(p_c))  in O(n_t C).
 */

#include "defi.h"

/* §1. Multiscale 1D Regression Target Kernel W_Y and W_Y^{o2}. */

SEXP
C_build_y_kernel_reg(SEXP s_y, SEXP s_sig_mult, SEXP s_ms_ratio)
{
    int n, i, j, is_const = 0;
    const double *y;
    double sig_mult, ms_ratio, *ys, med_d, s_base;
    double w_lo, w_mid, w_hi, inv_lo, inv_mid, inv_hi;
    SEXP s_W, s_W2, s_res, s_names;
    double *W, *W2;

    n = length(s_y);
    y = REAL(s_y);
    sig_mult = asReal(s_sig_mult);
    ms_ratio = asReal(s_ms_ratio);

    ys = (double *)R_alloc((size_t)n, sizeof(double));
    memcpy(ys, y, (size_t)n * sizeof(double));
    qsort(ys, (size_t)n, sizeof(double), defi_cmp_double);

    /* Robust IQR/MAD scale estimate for median pairwise |y_i - y_j|. */
    if (n <= 1 || (ys[n - 1] - ys[0]) < 1e-12) {
        is_const = 1;
        med_d = 1.0;
    } else {
        double iqr = ys[(3 * n) / 4] - ys[n / 4];
        med_d = (iqr > 1e-10) ? (0.7413 * iqr) : (0.5 * (ys[n - 1] - ys[0]));
        if (med_d < 1e-10)
            med_d = 1.0;
    }

    s_base = defi_max(med_d * sig_mult, 1e-8);
    w_lo  = 0.5 * (1.0 - ms_ratio);
    w_mid = ms_ratio;
    w_hi  = 0.5 * (1.0 - ms_ratio);
    inv_lo  = 1.0 / (2.0 * (0.5 * s_base) * (0.5 * s_base));
    inv_mid = 1.0 / (2.0 * s_base * s_base);
    inv_hi  = 1.0 / (2.0 * (2.0 * s_base) * (2.0 * s_base));

    PROTECT(s_W  = allocMatrix(REALSXP, n, n));
    PROTECT(s_W2 = allocMatrix(REALSXP, n, n));
    W  = REAL(s_W);
    W2 = REAL(s_W2);

    for (j = 0; j < n; j++) {
        MAT(W,  j, j, n) = 1.0;
        MAT(W2, j, j, n) = 1.0;
        for (i = j + 1; i < n; i++) {
            double d = y[i] - y[j], d2 = d * d;
            double w = w_lo  * exp(-d2 * inv_lo)
                     + w_mid * exp(-d2 * inv_mid)
                     + w_hi  * exp(-d2 * inv_hi);
            MAT(W,  i, j, n) = w;
            MAT(W,  j, i, n) = w;
            MAT(W2, i, j, n) = w * w;
            MAT(W2, j, i, n) = w * w;
        }
    }

    {
        const char *nms[] = {"W", "W2", "sig_base", "is_const"};
        PROTECT(s_res = allocVector(VECSXP, 4));
        PROTECT(s_names = allocVector(STRSXP, 4));
        for (i = 0; i < 4; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, s_W);
        SET_VECTOR_ELT(s_res, 1, s_W2);
        SET_VECTOR_ELT(s_res, 2, ScalarReal(med_d));
        SET_VECTOR_ELT(s_res, 3, ScalarLogical(is_const));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(4);
    return s_res;
}

/* §2. Pre-Sorted CART Search & Feature-Conditioned Bootstrap Soft Routing. */

typedef struct {
    int found;
    int feat_col;
    int feat_pos;
    double thresh;
    double gain;
} split_res_t;

typedef struct {
    double val;
    int idx;
} val_idx_t;

static int
cmp_val_idx(const void *a, const void *b)
{
    const val_idx_t *pa = (const val_idx_t *)a;
    const val_idx_t *pb = (const val_idx_t *)b;
    if (pa->val < pb->val) return -1;
    if (pa->val > pb->val) return  1;
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

static split_res_t
best_split_reg_col(const double *xcol, const double *y, const double *w,
                   const int *ord, int n, int col, int pos, int min_leaf)
{
    split_res_t out = {0, col, pos, 0.0, 0.0};
    double Wtot = 0.0, Sy = 0.0, wL = 0.0, syL = 0.0, base_s;
    int i, nL = 0, n_pos = 0;

    for (i = 0; i < n; i++) {
        int id = ord[i];
        if (w[id] > 1e-12) {
            Wtot += w[id];
            Sy += w[id] * y[id];
            n_pos++;
        }
    }
    if (Wtot <= 1e-12 || n_pos < 2 * min_leaf)
        return out;
    base_s = (Sy * Sy) / Wtot;

    for (i = 0; i < n - 1; i++) {
        int id = ord[i], nxt = ord[i + 1];
        if (w[id] > 1e-12) {
            wL += w[id];
            syL += w[id] * y[id];
            nL++;
        }
        if (xcol[id] == xcol[nxt])
            continue;
        if (nL < min_leaf || (n_pos - nL) < min_leaf)
            continue;
        {
            double wR = Wtot - wL;
            if (wL > 1e-12 && wR > 1e-12) {
                double syR = Sy - syL;
                double gain = (syL * syL) / wL + (syR * syR) / wR - base_s;
                if (gain > out.gain + 1e-12) {
                    out.found = 1;
                    out.gain = gain;
                    out.thresh = 0.5 * (xcol[id] + xcol[nxt]);
                }
            }
        }
    }
    return out;
}

static split_res_t
best_split_cls_col(const double *xcol, const int *yi, int ncls, const double *w,
                   const int *ord, int n, int col, int pos, int min_leaf,
                   double *c_tot, double *c_L)
{
    split_res_t out = {0, col, pos, 0.0, 0.0};
    double Wtot = 0.0, wL = 0.0, base_g = 0.0;
    int i, k, nL = 0, n_pos = 0;

    memset(c_tot, 0, (size_t)ncls * sizeof(double));
    memset(c_L,   0, (size_t)ncls * sizeof(double));
    for (i = 0; i < n; i++) {
        int id = ord[i], cl = yi[id];
        if (w[id] > 1e-12) {
            Wtot += w[id];
            if (cl >= 0 && cl < ncls)
                c_tot[cl] += w[id];
            n_pos++;
        }
    }
    if (Wtot <= 1e-12 || n_pos < 2 * min_leaf)
        return out;
    for (k = 0; k < ncls; k++)
        base_g += (c_tot[k] * c_tot[k]) / Wtot;

    for (i = 0; i < n - 1; i++) {
        int id = ord[i], nxt = ord[i + 1], cl = yi[id];
        if (w[id] > 1e-12) {
            wL += w[id];
            if (cl >= 0 && cl < ncls)
                c_L[cl] += w[id];
            nL++;
        }
        if (xcol[id] == xcol[nxt])
            continue;
        if (nL < min_leaf || (n_pos - nL) < min_leaf)
            continue;
        {
            double wR = Wtot - wL;
            if (wL > 1e-12 && wR > 1e-12) {
                double sL = 0.0, sR = 0.0, gain;
                for (k = 0; k < ncls; k++) {
                    double r = c_tot[k] - c_L[k];
                    sL += c_L[k] * c_L[k];
                    sR += r * r;
                }
                gain = sL / wL + sR / wR - base_g;
                if (gain > out.gain + 1e-12) {
                    out.found = 1;
                    out.gain = gain;
                    out.thresh = 0.5 * (xcol[id] + xcol[nxt]);
                }
            }
        }
    }
    return out;
}

static double
cls_renyi2_drop_c(const int *yi, int ncls, const double *w, const int *zL,
                  int n, double *cg, double *cL, double *cR)
{
    int i, k;
    double wt = 0.0, wL = 0.0, wR = 0.0, t2g = 0.0, t2L = 0.0, t2R = 0.0;
    double Hg, HL, HR;

    memset(cg, 0, (size_t)ncls * sizeof(double));
    memset(cL, 0, (size_t)ncls * sizeof(double));
    memset(cR, 0, (size_t)ncls * sizeof(double));
    for (i = 0; i < n; i++) {
        double wi = w[i];
        int cl = yi[i];
        if (wi <= 1e-12 || cl < 0 || cl >= ncls)
            continue;
        wt += wi;
        cg[cl] += wi;
        if (zL[i]) { wL += wi; cL[cl] += wi; }
        else       { wR += wi; cR[cl] += wi; }
    }
    if (wt <= 1e-12 || wL <= 1e-12 || wR <= 1e-12)
        return 0.0;
    for (k = 0; k < ncls; k++) {
        t2g += cg[k] * cg[k];
        t2L += cL[k] * cL[k];
        t2R += cR[k] * cR[k];
    }
    Hg = (t2g > 1e-18) ? defi_max(0.0, log2((wt * wt) / t2g)) : 0.0;
    HL = (t2L > 1e-18) ? defi_max(0.0, log2((wL * wL) / t2L)) : 0.0;
    HR = (t2R > 1e-18) ? defi_max(0.0, log2((wR * wR) / t2R)) : 0.0;
    return Hg - ((wL / wt) * HL + (wR / wt) * HR);
}

static double
mat_renyi2_drop_c(const double *W2, const double *w, const int *zL, int n)
{
    int i, j;
    double wt = 0.0, wL = 0.0, wR = 0.0;
    double t2g = 0.0, t2L = 0.0, t2R = 0.0, Hg, HL, HR;

    for (i = 0; i < n; i++) {
        wt += w[i];
        if (zL[i]) wL += w[i];
        else       wR += w[i];
    }
    if (wt <= 1e-12 || wL <= 1e-12 || wR <= 1e-12)
        return 0.0;

    for (j = 0; j < n; j++) {
        double wj = w[j];
        if (wj <= 1e-12)
            continue;
        const double *wcol = W2 + (size_t)j * (size_t)n;
        double sg = 0.0, sL = 0.0, sR = 0.0;
        for (i = 0; i < n; i++) {
            double wi = w[i];
            if (wi <= 1e-12)
                continue;
            double v = wcol[i] * wi;
            sg += v;
            if (zL[i]) sL += v;
            else       sR += v;
        }
        t2g += wj * sg;
        if (zL[j]) t2L += wj * sL;
        else       t2R += wj * sR;
    }
    Hg = (t2g > 1e-18) ? defi_max(0.0, log2((wt * wt) / t2g)) : 0.0;
    HL = (t2L > 1e-18) ? defi_max(0.0, log2((wL * wL) / t2L)) : 0.0;
    HR = (t2R > 1e-18) ? defi_max(0.0, log2((wR * wR) / t2R)) : 0.0;
    return Hg - ((wL / wt) * HL + (wR / wt) * HR);
}

SEXP
C_node_split_bootstrap(SEXP s_X, SEXP s_ynum, SEXP s_yint, SEXP s_iscls,
                       SEXP s_ncls, SEXP s_w, SEXP s_fidx, SEXP s_W2opt,
                       SEXP s_Bboot, SEXP s_minleaf, SEXP s_seed)
{
    int n, m, is_cls, ncls, B_boot, min_leaf, seed, f, i, b;
    const double *X, *ynum, *w, *W2opt;
    const int *yint, *fidx_1;
    int *fidx, *orders, *zL, *full_left;
    val_idx_t *vi_buf;
    double *c1, *c2, *c3, *w_boot, *w_oob, *u_left;
    split_res_t best = {0, 0, 0, 0.0, 0.0};
    int use_mat, valid_b = 0, same_f = 0;
    double hard_drop = 0.0, mean_in = 0.0, mean_oob = 0.0, opt_bias = 0.0;
    SEXP s_fl, s_U, s_res, s_names;

    n = nrows(s_X);
    m = length(s_fidx);
    is_cls = asLogical(s_iscls);
    ncls = asInteger(s_ncls);
    B_boot = asInteger(s_Bboot);
    min_leaf = asInteger(s_minleaf);
    seed = asInteger(s_seed);

    X = REAL(s_X);
    ynum = REAL(s_ynum);
    yint = INTEGER(s_yint);
    w = REAL(s_w);
    fidx_1 = INTEGER(s_fidx);
    W2opt = REAL(s_W2opt);
    use_mat = (nrows(s_W2opt) == n);

    fidx   = (int *)R_alloc((size_t)m, sizeof(int));
    orders = (int *)R_alloc((size_t)m * (size_t)n, sizeof(int));
    vi_buf = (val_idx_t *)R_alloc((size_t)n, sizeof(val_idx_t));
    zL     = (int *)R_alloc((size_t)n, sizeof(int));
    w_boot = (double *)R_alloc((size_t)n, sizeof(double));
    w_oob  = (double *)R_alloc((size_t)n, sizeof(double));
    u_left = (double *)R_alloc((size_t)n, sizeof(double));
    c1     = (double *)R_alloc((size_t)(ncls > 1 ? ncls : 2), sizeof(double));
    c2     = (double *)R_alloc((size_t)(ncls > 1 ? ncls : 2), sizeof(double));
    c3     = (double *)R_alloc((size_t)(ncls > 1 ? ncls : 2), sizeof(double));

    for (f = 0; f < m; f++) {
        int col = fidx_1[f] - 1;
        const double *xc = X + (size_t)col * (size_t)n;
        fidx[f] = col;
        for (i = 0; i < n; i++) {
            vi_buf[i].val = xc[i];
            vi_buf[i].idx = i;
        }
        qsort(vi_buf, (size_t)n, sizeof(val_idx_t), cmp_val_idx);
        for (i = 0; i < n; i++)
            orders[(size_t)f * (size_t)n + (size_t)i] = vi_buf[i].idx;
    }

    for (f = 0; f < m; f++) {
        const double *xc = X + (size_t)fidx[f] * (size_t)n;
        const int *ord = orders + (size_t)f * (size_t)n;
        split_res_t cand = is_cls
            ? best_split_cls_col(xc, yint, ncls, w, ord, n, fidx[f], f, min_leaf, c1, c2)
            : best_split_reg_col(xc, ynum, w, ord, n, fidx[f], f, min_leaf);
        if (cand.found && (!best.found || cand.gain > best.gain + 1e-12))
            best = cand;
    }

    if (!best.found) {
        const char *nms[] = {"found", "feat_col", "thresh", "gain"};
        PROTECT(s_res = allocVector(VECSXP, 4));
        PROTECT(s_names = allocVector(STRSXP, 4));
        for (i = 0; i < 4; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, ScalarLogical(0));
        SET_VECTOR_ELT(s_res, 1, ScalarInteger(NA_INTEGER));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(NA_REAL));
        SET_VECTOR_ELT(s_res, 3, ScalarReal(0.0));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    PROTECT(s_fl = allocVector(INTSXP, n));
    PROTECT(s_U  = allocMatrix(REALSXP, n, 2));
    full_left = INTEGER(s_fl);
    {
        const double *xbest = X + (size_t)best.feat_col * (size_t)n;
        for (i = 0; i < n; i++)
            full_left[i] = (xbest[i] <= best.thresh) ? 1 : 0;
    }

    if (use_mat)
        hard_drop = mat_renyi2_drop_c(W2opt, w, full_left, n);
    else if (is_cls)
        hard_drop = cls_renyi2_drop_c(yint, ncls, w, full_left, n, c1, c2, c3);

    memset(u_left, 0, (size_t)n * sizeof(double));
    if (B_boot <= 0) {
        for (i = 0; i < n; i++)
            u_left[i] = (double)full_left[i];
        valid_b = 1;
        same_f = 1;
    } else {
        defi_rng_t rng;
        int b_min = (min_leaf - 1 > 2) ? (min_leaf - 1) : 2;
        const double *xbest = X + (size_t)best.feat_col * (size_t)n;
        const int *ord_best = orders + (size_t)best.feat_pos * (size_t)n;

        defi_rng_seed(&rng, (uint64_t)(seed > 0 ? seed : 42) * 6364136223846793005ULL
                            + (uint64_t)n * 1442695040888963407ULL + 17ULL);

        for (b = 0; b < B_boot; b++) {
            int n_oob = 0;
            split_res_t sp_c, sp_a = {0, 0, 0, 0.0, 0.0};

            memset(w_boot, 0, (size_t)n * sizeof(double));
            for (i = 0; i < n; i++) {
                int draw = defi_rng_int(&rng, n);
                w_boot[draw] += w[draw];
            }
            for (i = 0; i < n; i++) {
                if (w_boot[i] <= 1e-12 && w[i] > 1e-12) {
                    w_oob[i] = w[i];
                    n_oob++;
                } else {
                    w_oob[i] = 0.0;
                }
            }

            /* (A) Feature-conditioned threshold bootstrap on best.feat_col. */
            sp_c = is_cls
                ? best_split_cls_col(xbest, yint, ncls, w_boot, ord_best, n,
                                     best.feat_col, best.feat_pos, b_min, c1, c2)
                : best_split_reg_col(xbest, ynum, w_boot, ord_best, n,
                                     best.feat_col, best.feat_pos, b_min);
            if (!sp_c.found) {
                for (i = 0; i < n; i++)
                    u_left[i] += 0.5;
            } else {
                for (i = 0; i < n; i++)
                    u_left[i] += (xbest[i] <= sp_c.thresh) ? 1.0 : 0.0;
            }

            /* (B) Unrestricted full-search split on in-bag for OOB calibration. */
            for (f = 0; f < m; f++) {
                const double *xc = X + (size_t)fidx[f] * (size_t)n;
                const int *ord = orders + (size_t)f * (size_t)n;
                split_res_t cand = is_cls
                    ? best_split_cls_col(xc, yint, ncls, w_boot, ord, n, fidx[f], f, b_min, c1, c2)
                    : best_split_reg_col(xc, ynum, w_boot, ord, n, fidx[f], f, b_min);
                if (cand.found && (!sp_a.found || cand.gain > sp_a.gain + 1e-12))
                    sp_a = cand;
            }
            if (!sp_a.found || n_oob < 4)
                continue;
            valid_b++;
            if (sp_a.feat_col == best.feat_col)
                same_f++;
            {
                const double *xa = X + (size_t)sp_a.feat_col * (size_t)n;
                for (i = 0; i < n; i++)
                    zL[i] = (xa[i] <= sp_a.thresh) ? 1 : 0;
            }
            if (use_mat) {
                mean_in  += mat_renyi2_drop_c(W2opt, w_boot, zL, n);
                mean_oob += mat_renyi2_drop_c(W2opt, w_oob,  zL, n);
            } else {
                mean_in  += cls_renyi2_drop_c(yint, ncls, w_boot, zL, n, c1, c2, c3);
                mean_oob += cls_renyi2_drop_c(yint, ncls, w_oob,  zL, n, c1, c2, c3);
            }
        }
        for (i = 0; i < n; i++)
            u_left[i] /= (double)B_boot;
        if (valid_b > 0) {
            mean_in  /= (double)valid_b;
            mean_oob /= (double)valid_b;
        }
        opt_bias = defi_max(0.0, mean_in - mean_oob);
    }

    for (i = 0; i < n; i++) {
        MAT(REAL(s_U), i, 0, n) = u_left[i];
        MAT(REAL(s_U), i, 1, n) = 1.0 - u_left[i];
    }

    {
        const char *nms[] = {
            "found", "feat_col", "thresh", "gain", "full_left", "U",
            "feat_stability", "valid_boots", "mean_inbag_drop",
            "mean_oob_drop", "hard_drop_full", "optimism_bias"
        };
        PROTECT(s_res = allocVector(VECSXP, 12));
        PROTECT(s_names = allocVector(STRSXP, 12));
        for (i = 0; i < 12; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res,  0, ScalarLogical(1));
        SET_VECTOR_ELT(s_res,  1, ScalarInteger(best.feat_col + 1));
        SET_VECTOR_ELT(s_res,  2, ScalarReal(best.thresh));
        SET_VECTOR_ELT(s_res,  3, ScalarReal(best.gain));
        SET_VECTOR_ELT(s_res,  4, s_fl);
        SET_VECTOR_ELT(s_res,  5, s_U);
        SET_VECTOR_ELT(s_res,  6, ScalarReal(B_boot > 0 ? (double)same_f / (double)B_boot : 1.0));
        SET_VECTOR_ELT(s_res,  7, ScalarInteger(valid_b));
        SET_VECTOR_ELT(s_res,  8, ScalarReal(mean_in));
        SET_VECTOR_ELT(s_res,  9, ScalarReal(mean_oob));
        SET_VECTOR_ELT(s_res, 10, ScalarReal(hard_drop));
        SET_VECTOR_ELT(s_res, 11, ScalarReal(opt_bias));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(4);
    return s_res;
}

/*
 * §3. Local K = 1 vs. K = 2 AD-Soft-DEFI-2-ICL Split Gate
 *
 * Accepts the split iff delta_fit = fit_k2 - fit_k1 < 0.
 */
SEXP
C_eval_local_defi_split(SEXP s_U, SEXP s_w, SEXP s_iscls, SEXP s_yint,
                        SEXP s_ncls, SEXP s_W2opt, SEXP s_q, SEXP s_g2,
                        SEXP s_gent, SEXP s_gbal, SEXP s_bal_mode,
                        SEXP s_oob_drop, SEXP s_hdrop_ref, SEXP s_df)
{
    int n, K, is_cls, ncls, bal_mode, use_fast_cls, i, j, c, k, k_act = 0;
    const double *U, *w, *W2opt;
    const int *yint;
    double q, g2, g2_use, gent, gbal, oob_drop, hdrop_ref, df_split;
    double sw1 = 0.0, sw2 = 0.0, n_eff, H_k1 = 0.0, mean_H_k2 = 0.0;
    double H_cond_bits = 0.0, bal_pen = 0.0, log2_neff, pen_k1, pen_k2, icl_pen;
    double raw_drop, eff_drop, kappa_q = 1.0, fit_k1, fit_k2, delta_fit;
    double *H_wc, *mass_c, *P, *a_vec;
    SEXP s_res, s_names;

    n = nrows(s_U);
    K = ncols(s_U);
    U = REAL(s_U);
    w = REAL(s_w);
    is_cls = asLogical(s_iscls);
    yint = INTEGER(s_yint);
    ncls = asInteger(s_ncls);
    W2opt = REAL(s_W2opt);
    q = asReal(s_q);
    g2 = asReal(s_g2);
    gent = asReal(s_gent);
    gbal = asReal(s_gbal);
    bal_mode = asInteger(s_bal_mode);
    oob_drop = asReal(s_oob_drop);
    hdrop_ref = asReal(s_hdrop_ref);
    df_split = defi_max(1.0, asReal(s_df));

    for (i = 0; i < n; i++) {
        sw1 += w[i];
        sw2 += w[i] * w[i];
    }
    if (n <= 2 || K < 2 || sw1 <= 1e-12 || sw2 <= 1e-18) {
        const char *nms[] = {"accept", "delta_fit", "H_cond", "entropy_drop", "n_eff"};
        PROTECT(s_res = allocVector(VECSXP, 5));
        PROTECT(s_names = allocVector(STRSXP, 5));
        for (i = 0; i < 5; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, ScalarLogical(0));
        SET_VECTOR_ELT(s_res, 1, ScalarReal(1e9));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(0.0));
        SET_VECTOR_ELT(s_res, 3, ScalarReal(0.0));
        SET_VECTOR_ELT(s_res, 4, ScalarReal(0.0));
        setAttrib(s_res, R_NamesSymbol, s_names);
        UNPROTECT(2);
        return s_res;
    }

    n_eff = defi_max(2.0, (sw1 * sw1) / sw2);
    use_fast_cls = (is_cls && nrows(s_W2opt) == 0);
    H_wc   = (double *)R_alloc((size_t)K, sizeof(double));
    mass_c = (double *)R_alloc((size_t)K, sizeof(double));
    P      = (double *)R_alloc((size_t)K, sizeof(double));
    a_vec  = (double *)R_alloc((size_t)n, sizeof(double));
    memset(H_wc,   0, (size_t)K * sizeof(double));
    memset(mass_c, 0, (size_t)K * sizeof(double));

    if (use_fast_cls) {
        double *cg = (double *)R_alloc((size_t)ncls, sizeof(double));
        double *cc = (double *)R_alloc((size_t)ncls, sizeof(double));
        double t2g = 0.0;
        memset(cg, 0, (size_t)ncls * sizeof(double));
        for (i = 0; i < n; i++) {
            int cl = yint[i];
            if (cl >= 0 && cl < ncls)
                cg[cl] += w[i];
        }
        for (k = 0; k < ncls; k++)
            t2g += cg[k] * cg[k];
        if (t2g > 1e-18)
            H_k1 = defi_max(0.0, log2((sw1 * sw1) / t2g));

        for (c = 0; c < K; c++) {
            double t1c = 0.0, t2c = 0.0, mc = 0.0;
            int is_q1 = (fabs(q - 1.0) < 1e-9);
            memset(cc, 0, (size_t)ncls * sizeof(double));
            for (i = 0; i < n; i++) {
                double u = MAT(U, i, c, n);
                double ai = w[i] * (is_q1 ? u : pow(u, q));
                int cl = yint[i];
                mc += w[i] * u;
                t1c += ai;
                if (cl >= 0 && cl < ncls)
                    cc[cl] += ai;
            }
            mass_c[c] = mc;
            for (k = 0; k < ncls; k++)
                t2c += cc[k] * cc[k];
            if (t1c > 1e-12 && t2c > 1e-18)
                H_wc[c] = defi_max(0.0, log2((t1c * t1c) / t2c));
        }
    } else {
        double t2g = 0.0;
        for (j = 0; j < n; j++) {
            double s = 0.0;
            const double *wc = W2opt + (size_t)j * (size_t)n;
            for (i = 0; i < n; i++)
                s += wc[i] * w[i];
            t2g += w[j] * s;
        }
        if (t2g > 1e-18)
            H_k1 = defi_max(0.0, log2((sw1 * sw1) / t2g));

        for (c = 0; c < K; c++) {
            int is_q1 = (fabs(q - 1.0) < 1e-9);
            double t1c = 0.0, t2c = 0.0, mc = 0.0;
            for (i = 0; i < n; i++) {
                double u = MAT(U, i, c, n);
                double ai = w[i] * (is_q1 ? u : pow(u, q));
                mc += w[i] * u;
                a_vec[i] = ai;
                t1c += ai;
            }
            mass_c[c] = mc;
            if (t1c > 1e-12) {
                for (j = 0; j < n; j++) {
                    double aj = a_vec[j];
                    if (aj > DEFI_EPS) {
                        double s = 0.0;
                        const double *wc = W2opt + (size_t)j * (size_t)n;
                        for (i = 0; i < n; i++)
                            s += wc[i] * a_vec[i];
                        t2c += aj * s;
                    }
                }
                if (t2c > 1e-18)
                    H_wc[c] = defi_max(0.0, log2((t1c * t1c) / t2c));
            }
        }
    }

    {
        double msum = 0.0;
        for (c = 0; c < K; c++) {
            if (mass_c[c] > 1e-8 * sw1)
                k_act++;
            msum += mass_c[c];
        }
        if (k_act < 2 || msum <= 1e-12) {
            const char *nms[] = {"accept", "delta_fit", "H_cond", "entropy_drop", "n_eff"};
            PROTECT(s_res = allocVector(VECSXP, 5));
            PROTECT(s_names = allocVector(STRSXP, 5));
            for (i = 0; i < 5; i++)
                SET_STRING_ELT(s_names, i, mkChar(nms[i]));
            SET_VECTOR_ELT(s_res, 0, ScalarLogical(0));
            SET_VECTOR_ELT(s_res, 1, ScalarReal(1e9));
            SET_VECTOR_ELT(s_res, 2, ScalarReal(0.0));
            SET_VECTOR_ELT(s_res, 3, ScalarReal(0.0));
            SET_VECTOR_ELT(s_res, 4, ScalarReal(n_eff));
            setAttrib(s_res, R_NamesSymbol, s_names);
            UNPROTECT(2);
            return s_res;
        }
        for (c = 0; c < K; c++) {
            P[c] = mass_c[c] / msum;
            mean_H_k2 += P[c] * H_wc[c];
        }
    }

    for (i = 0; i < n; i++) {
        double hi = 0.0;
        for (c = 0; c < K; c++) {
            double u = MAT(U, i, c, n);
            if (u > DEFI_EPS)
                hi -= u * log(u);
        }
        H_cond_bits += (w[i] / sw1) * (hi * DEFI_INV_LN2);
    }

    g2_use = (g2 >= 0.0) ? g2
           : defi_max(1.0, 0.08 * n_eff / log(defi_max(n_eff, 3.0)));
    log2_neff = log2(n_eff);

    if (gbal > 0.0) {
        double H_size = 0.0, Ht = log((double)K);
        for (c = 0; c < K; c++)
            if (P[c] > DEFI_EPS)
                H_size -= P[c] * log(P[c]);
        if (bal_mode == 1) {
            bal_pen = gbal * n_eff * defi_max(0.0, Ht - H_size);
        } else if (bal_mode == 2 && H_size < 0.5 * Ht) {
            double d = 0.5 * Ht - H_size;
            bal_pen = gbal * sqrt(n_eff) * (d * d) / Ht;
        }
    }

    pen_k1 = 0.5 * (1.0 + g2_use) * log2_neff;
    pen_k2 = pen_k1 + 0.5 * (1.0 + g2_use) * df_split * log2_neff;
    icl_pen = (gent > 0.0) ? (gent * n_eff * H_cond_bits) : 0.0;

    raw_drop = H_k1 - mean_H_k2;
    eff_drop = raw_drop;
    if (oob_drop > -1e8) {
        if (hdrop_ref > 1e-8)
            kappa_q = defi_clamp(raw_drop / hdrop_ref, 0.0, 1.0);
        eff_drop = defi_min(raw_drop, kappa_q * oob_drop);
    }

    fit_k1 = n_eff * H_k1 + pen_k1;
    fit_k2 = n_eff * (H_k1 - eff_drop) + pen_k2 + icl_pen + bal_pen;
    delta_fit = fit_k2 - fit_k1;

    {
        const char *nms[] = {
            "accept", "fit_k1", "fit_k2", "delta_fit", "H_k1",
            "mean_H_k2", "entropy_drop_raw", "entropy_drop",
            "kappa_q", "oob_drop", "H_cond", "icl_pen",
            "dim_pen_delta", "bal_pen", "n_eff"
        };
        PROTECT(s_res = allocVector(VECSXP, 15));
        PROTECT(s_names = allocVector(STRSXP, 15));
        for (i = 0; i < 15; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res,  0, ScalarLogical(delta_fit < 0.0));
        SET_VECTOR_ELT(s_res,  1, ScalarReal(fit_k1));
        SET_VECTOR_ELT(s_res,  2, ScalarReal(fit_k2));
        SET_VECTOR_ELT(s_res,  3, ScalarReal(delta_fit));
        SET_VECTOR_ELT(s_res,  4, ScalarReal(H_k1));
        SET_VECTOR_ELT(s_res,  5, ScalarReal(mean_H_k2));
        SET_VECTOR_ELT(s_res,  6, ScalarReal(raw_drop));
        SET_VECTOR_ELT(s_res,  7, ScalarReal(eff_drop));
        SET_VECTOR_ELT(s_res,  8, ScalarReal(kappa_q));
        SET_VECTOR_ELT(s_res,  9, ScalarReal(oob_drop));
        SET_VECTOR_ELT(s_res, 10, ScalarReal(H_cond_bits));
        SET_VECTOR_ELT(s_res, 11, ScalarReal(icl_pen));
        SET_VECTOR_ELT(s_res, 12, ScalarReal(pen_k2 - pen_k1));
        SET_VECTOR_ELT(s_res, 13, ScalarReal(bal_pen));
        SET_VECTOR_ELT(s_res, 14, ScalarReal(n_eff));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(2);
    return s_res;
}
