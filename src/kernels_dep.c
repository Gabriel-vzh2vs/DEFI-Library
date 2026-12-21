/*
 * kernels_dep.c -- Dependent, Time-Series, and Spatiotemporal DEFI C kernels.
 *
 * Implements:
 *   §1. Bochner-Schur coupled feature-temporal / feature-spatial kernels
 *   §2. Exact Bretherton / Renyi-2 effective sample size N_eff(C)
 *   §3. Log-space Baum-Welch Forward-Backward HMM + exact Markov chain entropy
 *       H(S_{1:T} | Y_{1:T}) + Viterbi decoding
 *   §4. Damped synchronous mean-field Potts HMRF spatial E-step
 */

#include "defi.h"

/*
 * §1. Bochner-Schur Coupled Dependent Kernel (W_dep or W_dep^{o2})
 *
 *   M_dep = (1 - omega) * 1 1^T + omega * K_dep  (PSD, unit diagonal)
 *   W_dep = W_feat o M_dep                       (PSD by Schur's theorem)
 *
 * dep_type: 1 = Ornstein-Uhlenbeck (Matern-1/2), 2 = Matern-3/2, 3 = RBF.
 */
SEXP
C_build_coupled_dep_W(SEXP s_d2f, SEXP s_dd, SEXP s_sig_base,
                      SEXP s_sig_mult, SEXP s_ms_ratio, SEXP s_omega,
                      SEXP s_ell, SEXP s_dtype, SEXP s_ret_sq)
{
    int n, i, j, dtype, ret_sq;
    const double *d2f, *dd;
    double s_base, ms_ratio, om, ell;
    double w_lo, w_mid, w_hi, inv_lo, inv_mid, inv_hi;
    SEXP s_out;
    double *out;

    n = nrows(s_d2f);
    d2f = REAL(s_d2f);
    dd  = REAL(s_dd);
    s_base = asReal(s_sig_base) * asReal(s_sig_mult);
    if (s_base <= 1e-12)
        s_base = 1.0;
    ms_ratio = asReal(s_ms_ratio);
    om = defi_clamp(asReal(s_omega), 0.0, 1.0);
    ell = asReal(s_ell);
    if (ell <= 1e-12)
        ell = 1.0;
    dtype = asInteger(s_dtype);
    ret_sq = asLogical(s_ret_sq);

    w_lo  = 0.5 * (1.0 - ms_ratio);
    w_mid = ms_ratio;
    w_hi  = 0.5 * (1.0 - ms_ratio);
    inv_lo  = 1.0 / (2.0 * (0.5 * s_base) * (0.5 * s_base));
    inv_mid = 1.0 / (2.0 * s_base * s_base);
    inv_hi  = 1.0 / (2.0 * (2.0 * s_base) * (2.0 * s_base));

    PROTECT(s_out = allocMatrix(REALSXP, n, n));
    out = REAL(s_out);

    for (j = 0; j < n; j++) {
        MAT(out, j, j, n) = 1.0;
        for (i = j + 1; i < n; i++) {
            double dv = MAT(d2f, i, j, n);
            double wf = w_lo  * exp(-dv * inv_lo)
                      + w_mid * exp(-dv * inv_mid)
                      + w_hi  * exp(-dv * inv_hi);
            double wt = wf;
            if (om > 0.0) {
                double d = MAT(dd, i, j, n);
                double kd;
                if (dtype == 1) {
                    kd = exp(-d / ell);
                } else if (dtype == 2) {
                    double r = DEFI_SQRT3 * d / ell;
                    kd = (1.0 + r) * exp(-r);
                } else {
                    double r = d / ell;
                    kd = exp(-0.5 * r * r);
                }
                wt = wf * ((1.0 - om) + om * kd);
            }
            double v = ret_sq ? (wt * wt) : wt;
            MAT(out, i, j, n) = v;
            MAT(out, j, i, n) = v;
        }
    }

    UNPROTECT(1);
    return s_out;
}

/*
 * §2. Bretherton / Renyi-2 Effective Sample Size Identity
 *
 *   N_eff_renyi2   = (Tr C)^2 / ||C||_F^2 = 2^{H_2(C)}
 *   N_eff_bartlett = N^2 / sum_{i,j} C_{ij}
 *
 * Factorizes identically under Kronecker products C_S (x) C_T.
 */
SEXP
C_renyi2_neff(SEXP s_C)
{
    int n, i, j;
    const double *C;
    double tr1 = 0.0, frob2 = 0.0, sum_all = 0.0;
    double neff_r2, neff_bart, h2_c;
    SEXP s_res, s_names;

    n = nrows(s_C);
    C = REAL(s_C);

    for (j = 0; j < n; j++) {
        tr1 += MAT(C, j, j, n);
        for (i = 0; i < n; i++) {
            double v = MAT(C, i, j, n);
            frob2 += v * v;
            sum_all += v;
        }
    }

    neff_r2   = (frob2 > DEFI_EPS) ? defi_clamp((tr1 * tr1) / frob2, 1.0, (double)n)
                                   : (double)n;
    h2_c      = log2(neff_r2);
    neff_bart = (sum_all > DEFI_EPS)
              ? defi_clamp(((double)n * (double)n) / sum_all, 1.0, (double)n)
              : (double)n;

    {
        const char *nms[] = {
            "N", "N_eff_renyi2", "N_eff_bartlett",
            "H2_C", "eta_renyi2", "eta_bartlett"
        };
        PROTECT(s_res = allocVector(VECSXP, 6));
        PROTECT(s_names = allocVector(STRSXP, 6));
        for (i = 0; i < 6; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, ScalarReal((double)n));
        SET_VECTOR_ELT(s_res, 1, ScalarReal(neff_r2));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(neff_bart));
        SET_VECTOR_ELT(s_res, 3, ScalarReal(h2_c));
        SET_VECTOR_ELT(s_res, 4, ScalarReal(neff_r2 / (double)n));
        SET_VECTOR_ELT(s_res, 5, ScalarReal(neff_bart / (double)n));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(2);
    return s_res;
}

/*
 * §3. Log-Space HMM Forward-Backward, Exact Markov Chain Entropy & Viterbi
 *
 * Computes smoothed posteriors gamma(t, k), transition counts xi_sum(j, k),
 * exact sequence log-likelihood, exact Markov chain conditional entropy
 *   H(S_{1:T} | Y_{1:T}) = H(S_1 | Y) + sum_{t=2}^T H(S_t | S_{t-1}, Y),
 * marginal entropy sum, and Viterbi MAP path (1-indexed).
 */
SEXP
C_hmm_forward_backward(SEXP s_lemit, SEXP s_lpi, SEXP s_lA)
{
    int T, K, t, j, k;
    const double *lemit, *lpi, *lA;
    double *lalpha, *lbeta, *tmp, *lxi, *delta;
    int *psi;
    double loglik, H_marg_sum, H_markov;
    SEXP s_gamma, s_xi, s_vit, s_res, s_names;
    double *gamma, *xi_sum;
    int *vit;

    T = nrows(s_lemit);
    K = ncols(s_lemit);
    lemit = REAL(s_lemit);
    lpi   = REAL(s_lpi);
    lA    = REAL(s_lA);

    lalpha = (double *)R_alloc((size_t)T * (size_t)K, sizeof(double));
    lbeta  = (double *)R_alloc((size_t)T * (size_t)K, sizeof(double));
    delta  = (double *)R_alloc((size_t)T * (size_t)K, sizeof(double));
    psi    = (int *)R_alloc((size_t)T * (size_t)K, sizeof(int));
    tmp    = (double *)R_alloc((size_t)K, sizeof(double));
    lxi    = (double *)R_alloc((size_t)K * (size_t)K, sizeof(double));

    /* Forward pass. */
    for (k = 0; k < K; k++)
        MAT(lalpha, 0, k, T) = lpi[k] + MAT(lemit, 0, k, T);

    for (t = 1; t < T; t++) {
        for (k = 0; k < K; k++) {
            for (j = 0; j < K; j++)
                tmp[j] = MAT(lalpha, t - 1, j, T) + MAT(lA, j, k, K);
            MAT(lalpha, t, k, T) = defi_logsumexp(tmp, K) + MAT(lemit, t, k, T);
        }
    }
    for (k = 0; k < K; k++)
        tmp[k] = MAT(lalpha, T - 1, k, T);
    loglik = defi_logsumexp(tmp, K);

    /* Backward pass. */
    for (k = 0; k < K; k++)
        MAT(lbeta, T - 1, k, T) = 0.0;
    for (t = T - 2; t >= 0; t--) {
        for (j = 0; j < K; j++) {
            for (k = 0; k < K; k++)
                tmp[k] = MAT(lA, j, k, K) + MAT(lemit, t + 1, k, T)
                       + MAT(lbeta, t + 1, k, T);
            MAT(lbeta, t, j, T) = defi_logsumexp(tmp, K);
        }
    }

    /* Smoothed state posteriors gamma(t, k). */
    PROTECT(s_gamma = allocMatrix(REALSXP, T, K));
    PROTECT(s_xi    = allocMatrix(REALSXP, K, K));
    PROTECT(s_vit   = allocVector(INTSXP, T));
    gamma  = REAL(s_gamma);
    xi_sum = REAL(s_xi);
    vit    = INTEGER(s_vit);
    memset(xi_sum, 0, (size_t)K * (size_t)K * sizeof(double));

    H_marg_sum = 0.0;
    for (t = 0; t < T; t++) {
        double lse;
        for (k = 0; k < K; k++)
            tmp[k] = MAT(lalpha, t, k, T) + MAT(lbeta, t, k, T);
        lse = defi_logsumexp(tmp, K);
        for (k = 0; k < K; k++) {
            double g = exp(tmp[k] - lse);
            MAT(gamma, t, k, T) = g;
            if (g > DEFI_EPS)
                H_marg_sum -= g * log(g);
        }
    }

    /* Exact Markov chain entropy H(S_{1:T} | Y_{1:T}) and xi_sum. */
    H_markov = 0.0;
    for (k = 0; k < K; k++) {
        double g0 = MAT(gamma, 0, k, T);
        if (g0 > DEFI_EPS)
            H_markov -= g0 * log(g0);
    }

    for (t = 0; t < T - 1; t++) {
        double max_lx = -1e300, nsum = 0.0, lnorm;
        for (j = 0; j < K; j++) {
            for (k = 0; k < K; k++) {
                double lx = MAT(lalpha, t, j, T) + MAT(lA, j, k, K)
                          + MAT(lemit, t + 1, k, T) + MAT(lbeta, t + 1, k, T);
                MAT(lxi, j, k, K) = lx;
                if (lx > max_lx)
                    max_lx = lx;
            }
        }
        for (j = 0; j < K; j++)
            for (k = 0; k < K; k++)
                nsum += exp(MAT(lxi, j, k, K) - max_lx);
        lnorm = max_lx + log(nsum);

        for (j = 0; j < K; j++) {
            double gj = MAT(gamma, t, j, T);
            for (k = 0; k < K; k++) {
                double xijk = exp(MAT(lxi, j, k, K) - lnorm);
                MAT(xi_sum, j, k, K) += xijk;
                if (xijk > DEFI_EPS && gj > DEFI_EPS) {
                    double cp = defi_min(1.0, xijk / gj);
                    if (cp > DEFI_EPS)
                        H_markov -= xijk * log(cp);
                }
            }
        }
    }

    /* Viterbi decoding. */
    for (k = 0; k < K; k++) {
        MAT(delta, 0, k, T) = lpi[k] + MAT(lemit, 0, k, T);
        MAT(psi, 0, k, T) = 0;
    }
    for (t = 1; t < T; t++) {
        for (k = 0; k < K; k++) {
            double best_v = -1e300;
            int best_j = 0;
            for (j = 0; j < K; j++) {
                double v = MAT(delta, t - 1, j, T) + MAT(lA, j, k, K);
                if (v > best_v) {
                    best_v = v;
                    best_j = j;
                }
            }
            MAT(delta, t, k, T) = best_v + MAT(lemit, t, k, T);
            MAT(psi, t, k, T) = best_j;
        }
    }
    {
        int last_s = 0;
        double best_last = MAT(delta, T - 1, 0, T);
        for (k = 1; k < K; k++) {
            if (MAT(delta, T - 1, k, T) > best_last) {
                best_last = MAT(delta, T - 1, k, T);
                last_s = k;
            }
        }
        vit[T - 1] = last_s + 1;
        for (t = T - 2; t >= 0; t--) {
            last_s = MAT(psi, t + 1, last_s, T);
            vit[t] = last_s + 1;
        }
    }

    {
        const char *nms[] = {
            "gamma", "xi_sum", "loglik", "H_markov",
            "H_marginal_sum", "viterbi"
        };
        PROTECT(s_res = allocVector(VECSXP, 6));
        PROTECT(s_names = allocVector(STRSXP, 6));
        for (k = 0; k < 6; k++)
            SET_STRING_ELT(s_names, k, mkChar(nms[k]));
        SET_VECTOR_ELT(s_res, 0, s_gamma);
        SET_VECTOR_ELT(s_res, 1, s_xi);
        SET_VECTOR_ELT(s_res, 2, ScalarReal(loglik));
        SET_VECTOR_ELT(s_res, 3, ScalarReal(defi_max(0.0, H_markov)));
        SET_VECTOR_ELT(s_res, 4, ScalarReal(defi_max(0.0, H_marg_sum)));
        SET_VECTOR_ELT(s_res, 5, s_vit);
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(5);
    return s_res;
}

/*
 * §4. Mean-Field Potts HMRF Spatial E-Step (Damped Synchronous Updates)
 *
 * Iterates log U_{ik} <- log pi_k + log_emit_{ik} + beta * (W_nbr U)_{ik} - log Z_i
 * with damping factor `damp` to guarantee smooth fixed-point convergence.
 */
SEXP
C_hmrf_potts_estep(SEXP s_lemit, SEXP s_lpi, SEXP s_Uinit, SEXP s_Wnbr,
                   SEXP s_beta, SEXP s_niter, SEXP s_damp)
{
    int S, K, niter, it, i, j, k;
    const double *lemit, *lpi, *Wnbr;
    double beta, damp, pseudo_ll, H_ent;
    double *U, *Unew, *nbr, *lr, *lr_p;
    SEXP s_Uout, s_res, s_names;

    S = nrows(s_lemit);
    K = ncols(s_lemit);
    lemit = REAL(s_lemit);
    lpi   = REAL(s_lpi);
    Wnbr  = REAL(s_Wnbr);
    beta  = asReal(s_beta);
    niter = asInteger(s_niter);
    damp  = asReal(s_damp);

    PROTECT(s_Uout = allocMatrix(REALSXP, S, K));
    U = REAL(s_Uout);
    memcpy(U, REAL(s_Uinit), (size_t)S * (size_t)K * sizeof(double));

    Unew = (double *)R_alloc((size_t)S * (size_t)K, sizeof(double));
    nbr  = (double *)R_alloc((size_t)S * (size_t)K, sizeof(double));
    lr   = (double *)R_alloc((size_t)K, sizeof(double));
    lr_p = (double *)R_alloc((size_t)K, sizeof(double));

    for (it = 0; it < niter; it++) {
        double max_diff = 0.0;
        /* nbr = W_nbr %*% U. */
        memset(nbr, 0, (size_t)S * (size_t)K * sizeof(double));
        for (k = 0; k < K; k++) {
            double *nk = nbr + (size_t)k * (size_t)S;
            const double *uk = U + (size_t)k * (size_t)S;
            for (j = 0; j < S; j++) {
                double uj = uk[j];
                if (uj > DEFI_EPS) {
                    const double *wcol = Wnbr + (size_t)j * (size_t)S;
                    for (i = 0; i < S; i++)
                        nk[i] += wcol[i] * uj;
                }
            }
        }
        for (i = 0; i < S; i++) {
            double lse;
            for (k = 0; k < K; k++)
                lr[k] = lpi[k] + MAT(lemit, i, k, S) + beta * MAT(nbr, i, k, S);
            lse = defi_logsumexp(lr, K);
            for (k = 0; k < K; k++) {
                double u_upd = exp(lr[k] - lse);
                double u_mix = damp * u_upd + (1.0 - damp) * MAT(U, i, k, S);
                double diff = fabs(u_mix - MAT(U, i, k, S));
                if (diff > max_diff)
                    max_diff = diff;
                MAT(Unew, i, k, S) = u_mix;
            }
        }
        memcpy(U, Unew, (size_t)S * (size_t)K * sizeof(double));
        if (max_diff < 1e-6)
            break;
    }

    /* Variational pseudo-log-likelihood and marginal assignment entropy. */
    memset(nbr, 0, (size_t)S * (size_t)K * sizeof(double));
    for (k = 0; k < K; k++) {
        double *nk = nbr + (size_t)k * (size_t)S;
        const double *uk = U + (size_t)k * (size_t)S;
        for (j = 0; j < S; j++) {
            double uj = uk[j];
            if (uj > DEFI_EPS) {
                const double *wcol = Wnbr + (size_t)j * (size_t)S;
                for (i = 0; i < S; i++)
                    nk[i] += wcol[i] * uj;
            }
        }
    }

    pseudo_ll = 0.0;
    H_ent = 0.0;
    for (i = 0; i < S; i++) {
        double lse_p;
        for (k = 0; k < K; k++)
            lr_p[k] = lpi[k] + beta * MAT(nbr, i, k, S);
        lse_p = defi_logsumexp(lr_p, K);
        for (k = 0; k < K; k++) {
            double u = MAT(U, i, k, S);
            lr[k] = (lr_p[k] - lse_p) + MAT(lemit, i, k, S);
            if (u > DEFI_EPS)
                H_ent -= u * log(u);
        }
        pseudo_ll += defi_logsumexp(lr, K);
    }

    {
        const char *nms[] = {"U", "pseudo_loglik", "H_marginal_sum"};
        PROTECT(s_res = allocVector(VECSXP, 3));
        PROTECT(s_names = allocVector(STRSXP, 3));
        for (i = 0; i < 3; i++)
            SET_STRING_ELT(s_names, i, mkChar(nms[i]));
        SET_VECTOR_ELT(s_res, 0, s_Uout);
        SET_VECTOR_ELT(s_res, 1, ScalarReal(pseudo_ll));
        SET_VECTOR_ELT(s_res, 2, ScalarReal(defi_max(0.0, H_ent)));
        setAttrib(s_res, R_NamesSymbol, s_names);
    }

    UNPROTECT(3);
    return s_res;
}
