/*
 * defi.h -- Shared constants, linear-algebra primitives, and C entry points
 * for the DEFI (Double Entropy Fit Index) R package.
 *
 * Architecture:
 *   Pure ISO C99 using only R's C API and standard <math.h>. Zero external
 *   C/C++ libraries are required, guaranteeing portability across platforms.
 */

#ifndef DEFI_H
#define DEFI_H

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* §1. Fundamental numerical constants. */

#define DEFI_PI      3.14159265358979323846
#define DEFI_LN2     0.69314718055994530942
#define DEFI_INV_LN2 1.44269504088896340736
#define DEFI_SQRT3   1.73205080756887729353
#define DEFI_EPS     1e-15

/* Column-major matrix indexing matching R's internal storage layout. */
#define MAT(a, i, j, nrow) ((a)[(size_t)(i) + (size_t)(j) * (size_t)(nrow)])

/* §2. Small inline numerical utilities. */

static inline double
defi_min(double a, double b)
{
    return (a < b) ? a : b;
}

static inline double
defi_max(double a, double b)
{
    return (a > b) ? a : b;
}

static inline double
defi_clamp(double x, double lo, double hi)
{
    if (x < lo)
        return lo;
    if (x > hi)
        return hi;
    return x;
}

/*
 * defi_logsumexp -- Numerically stable log(sum_i exp(v[i])).
 * Shifts by the maximum element so overflow never occurs.
 */
static inline double
defi_logsumexp(const double *v, int n)
{
    double m, s;
    int i;

    m = v[0];
    for (i = 1; i < n; i++) {
        if (v[i] > m)
            m = v[i];
    }
    if (!R_FINITE(m))
        return -1e300;
    s = 0.0;
    for (i = 0; i < n; i++)
        s += exp(v[i] - m);
    return m + log(s);
}

/*
 * §3. Deterministic xorshift64* PRNG for internal bootstrap & k-means++.
 * Keeps C-level resampling fast, re-entrant, and platform-identical.
 */
typedef struct {
    uint64_t s;
} defi_rng_t;

static inline void
defi_rng_seed(defi_rng_t *r, uint64_t seed)
{
    r->s = seed ? seed : 0x9e3779b97f4a7c15ULL;
}

static inline uint64_t
defi_rng_u64(defi_rng_t *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}

static inline int
defi_rng_int(defi_rng_t *r, int n)
{
    return (int)(defi_rng_u64(r) % (uint64_t)n);
}

static inline double
defi_rng_unif(defi_rng_t *r)
{
    return (double)(defi_rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

/*
 * §4. Compact Cholesky primitives for p x p symmetric positive-definite matrices.
 *
 * Given a p x p column-major symmetric matrix A, defi_chol_factor() computes
 * the lower-triangular Cholesky factor L (A = L L^T) in place. Returns 1 on
 * success and 0 if A is not numerically positive definite.
 */
static inline int
defi_chol_factor(double *L, int p)
{
    int i, j, k;
    double sum, diag;

    for (j = 0; j < p; j++) {
        sum = MAT(L, j, j, p);
        for (k = 0; k < j; k++) {
            double v = MAT(L, j, k, p);
            sum -= v * v;
        }
        if (sum <= 1e-15 || !R_FINITE(sum))
            return 0;
        diag = sqrt(sum);
        MAT(L, j, j, p) = diag;
        for (i = 0; i < j; i++)
            MAT(L, i, j, p) = 0.0;
        for (i = j + 1; i < p; i++) {
            sum = MAT(L, i, j, p);
            for (k = 0; k < j; k++)
                sum -= MAT(L, i, k, p) * MAT(L, j, k, p);
            MAT(L, i, j, p) = sum / diag;
        }
    }
    return 1;
}

/*
 * defi_chol_inv_logdet -- Computes both log|A| and A^{-1} from A using
 * Cholesky factorization. A is not modified; L_buf and inv_out are p x p.
 * Returns 1 on success, 0 if A is singular.
 */
static inline int
defi_chol_inv_logdet(const double *A, int p, double *L_buf,
                     double *inv_out, double *logdet_out)
{
    int i, j, k;
    double ld, sum;

    memcpy(L_buf, A, (size_t)p * (size_t)p * sizeof(double));
    if (!defi_chol_factor(L_buf, p))
        return 0;

    ld = 0.0;
    for (i = 0; i < p; i++)
        ld += log(MAT(L_buf, i, i, p));
    *logdet_out = 2.0 * ld;

    /* Invert lower-triangular L into inv_out (temporarily holds L^{-1}). */
    memset(inv_out, 0, (size_t)p * (size_t)p * sizeof(double));
    for (j = 0; j < p; j++) {
        MAT(inv_out, j, j, p) = 1.0 / MAT(L_buf, j, j, p);
        for (i = j + 1; i < p; i++) {
            sum = 0.0;
            for (k = j; k < i; k++)
                sum += MAT(L_buf, i, k, p) * MAT(inv_out, k, j, p);
            MAT(inv_out, i, j, p) = -sum / MAT(L_buf, i, i, p);
        }
    }

    /* Form A^{-1} = (L^{-1})^T L^{-1} into L_buf, then copy to inv_out. */
    for (j = 0; j < p; j++) {
        for (i = j; i < p; i++) {
            sum = 0.0;
            for (k = i; k < p; k++)
                sum += MAT(inv_out, k, i, p) * MAT(inv_out, k, j, p);
            MAT(L_buf, i, j, p) = sum;
            MAT(L_buf, j, i, p) = sum;
        }
    }
    memcpy(inv_out, L_buf, (size_t)p * (size_t)p * sizeof(double));
    return 1;
}

/*
 * qsort comparator for ascending doubles (used in median & MAD helpers).
 */
static inline int
defi_cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* §5. Prototypes for all registered .Call() routines. */

/* kernels_core.c */
SEXP C_pairwise_dist_sq(SEXP s_X);
SEXP C_build_multiscale_W(SEXP s_d2, SEXP s_sig_base, SEXP s_sig_mult,
                          SEXP s_ms_ratio, SEXP s_diag_val, SEXP s_ret_sq);
SEXP C_soft_defi_renyi2(SEXP s_W2, SEXP s_U, SEXP s_n_eff, SEXP s_q,
                        SEXP s_g1, SEXP s_g2, SEXP s_gbal, SEXP s_bal_mode,
                        SEXP s_wt_mode, SEXP s_gent, SEXP s_ent_ord,
                        SEXP s_scale_norm, SEXP s_H0, SEXP s_Hglob_pre,
                        SEXP s_Hcond_pre, SEXP s_noise_col, SEXP s_noise_mult);
SEXP C_adaptive_kl_povm_eg(SEXP s_Z, SEXP s_logU0, SEXP s_W2, SEXP s_Hg,
                           SEXP s_eta_eff, SEXP s_lam_eff, SEXP s_H0,
                           SEXP s_gbal);

/* kernels_stream.c */
SEXP C_weighted_median_dist(SEXP s_mu, SEXP s_w);
SEXP C_build_rkhs_mc_W2(SEXP s_mu, SEXP s_v_iso, SEXP s_w, SEXP s_w2,
                        SEXP s_sig_base, SEXP s_sig_mult, SEXP s_ms_ratio,
                        SEXP s_cov_corr);
SEXP C_stream_soft_defi2_icl(SEXP s_W2, SEXP s_U, SEXP s_w, SEXP s_w2,
                             SEXP s_q, SEXP s_g1, SEXP s_g2, SEXP s_gbal,
                             SEXP s_bal_mode, SEXP s_wt_mode, SEXP s_gent,
                             SEXP s_neff_ov, SEXP s_Hglob_pre);
SEXP C_eval_orf_features(SEXP s_X, SEXP s_Omega);
SEXP C_stream_dcs_monitor(SEXP s_Phi, SEXP s_lf, SEXP s_ls, SEXP s_warm,
                          SEXP s_zthr, SEXP s_floor, SEXP s_conf,
                          SEXP s_cool, SEXP s_reset);
SEXP C_mc_ingest_chunk(SEXP s_X, SEXP s_state, SEXP s_lam, SEXP s_Mmax,
                       SEXP s_rmult, SEXP s_rcap, SEXP s_rinit,
                       SEXP s_prune, SEXP s_shock);
SEXP C_weighted_mc_gmm_em(SEXP s_mu, SEXP s_S, SEXP s_w, SEXP s_w2,
                          SEXP s_K, SEXP s_ctype, SEXP s_maxit, SEXP s_tol,
                          SEXP s_init, SEXP s_ridge, SEXP s_seed);
SEXP C_predict_gmm_soft(SEXP s_X, SEXP s_pi, SEXP s_means, SEXP s_covs);

/* kernels_tree.c */
SEXP C_build_y_kernel_reg(SEXP s_y, SEXP s_sig_mult, SEXP s_ms_ratio);
SEXP C_node_split_bootstrap(SEXP s_X, SEXP s_ynum, SEXP s_yint, SEXP s_iscls,
                            SEXP s_ncls, SEXP s_w, SEXP s_fidx, SEXP s_W2opt,
                            SEXP s_Bboot, SEXP s_minleaf, SEXP s_seed);
SEXP C_eval_local_defi_split(SEXP s_U, SEXP s_w, SEXP s_iscls, SEXP s_yint,
                             SEXP s_ncls, SEXP s_W2opt, SEXP s_q, SEXP s_g2,
                             SEXP s_gent, SEXP s_gbal, SEXP s_bal_mode,
                             SEXP s_oob_drop, SEXP s_hdrop_ref, SEXP s_df);

/* kernels_dep.c */
SEXP C_build_coupled_dep_W(SEXP s_d2f, SEXP s_dd, SEXP s_sig_base,
                           SEXP s_sig_mult, SEXP s_ms_ratio, SEXP s_omega,
                           SEXP s_ell, SEXP s_dtype, SEXP s_ret_sq);
SEXP C_renyi2_neff(SEXP s_C);
SEXP C_hmm_forward_backward(SEXP s_lemit, SEXP s_lpi, SEXP s_lA);
SEXP C_hmrf_potts_estep(SEXP s_lemit, SEXP s_lpi, SEXP s_Uinit, SEXP s_Wnbr,
                        SEXP s_beta, SEXP s_niter, SEXP s_damp);

#endif /* DEFI_H */
