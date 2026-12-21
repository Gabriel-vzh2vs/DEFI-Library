/*
 * init.c -- Native C routine registration for the DEFI R package.
 *
 * Registers every .Call() entry point explicitly with argument counts and
 * disables dynamic symbol lookup (CRAN best practice).
 */

#include "defi.h"

static const R_CallMethodDef CallEntries[] = {
    /* kernels_core.c */
    {"C_pairwise_dist_sq",      (DL_FUNC) &C_pairwise_dist_sq,       1},
    {"C_build_multiscale_W",    (DL_FUNC) &C_build_multiscale_W,     6},
    {"C_soft_defi_renyi2",      (DL_FUNC) &C_soft_defi_renyi2,      17},
    {"C_adaptive_kl_povm_eg",   (DL_FUNC) &C_adaptive_kl_povm_eg,    8},

    /* kernels_stream.c */
    {"C_weighted_median_dist",  (DL_FUNC) &C_weighted_median_dist,   2},
    {"C_build_rkhs_mc_W2",      (DL_FUNC) &C_build_rkhs_mc_W2,       8},
    {"C_stream_soft_defi2_icl", (DL_FUNC) &C_stream_soft_defi2_icl, 13},
    {"C_eval_orf_features",     (DL_FUNC) &C_eval_orf_features,      2},
    {"C_stream_dcs_monitor",    (DL_FUNC) &C_stream_dcs_monitor,     9},
    {"C_mc_ingest_chunk",       (DL_FUNC) &C_mc_ingest_chunk,        9},
    {"C_weighted_mc_gmm_em",    (DL_FUNC) &C_weighted_mc_gmm_em,    11},
    {"C_predict_gmm_soft",      (DL_FUNC) &C_predict_gmm_soft,       4},

    /* kernels_tree.c */
    {"C_build_y_kernel_reg",    (DL_FUNC) &C_build_y_kernel_reg,     3},
    {"C_node_split_bootstrap",  (DL_FUNC) &C_node_split_bootstrap,  11},
    {"C_eval_local_defi_split", (DL_FUNC) &C_eval_local_defi_split, 14},

    /* kernels_dep.c */
    {"C_build_coupled_dep_W",   (DL_FUNC) &C_build_coupled_dep_W,    9},
    {"C_renyi2_neff",           (DL_FUNC) &C_renyi2_neff,            1},
    {"C_hmm_forward_backward",  (DL_FUNC) &C_hmm_forward_backward,   3},
    {"C_hmrf_potts_estep",      (DL_FUNC) &C_hmrf_potts_estep,       7},

    {NULL, NULL, 0}
};

void
R_init_DEFI(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
