\name{select_hard_defi_diffusion}
\alias{select_hard_defi_diffusion}
\alias{eval_hard_defi_diffusion}
\title{Unprofiled Frozen-Weight Hard-DEFI Selection with Diffusion-Gram Kernel}
\usage{
eval_hard_defi_diffusion(dg, cls, P_dim, y_anchor = NULL,
  a1 = 1.0, a2 = 0.35, b = 0.25, c_N = 0.16, c_P = 0.04,
  g_bal = 2.0, g_frag = 2.0, eta = 0.50, H0 = 1.65,
  n_min = 5L, tau_floor = 0.50)

select_hard_defi_diffusion(X, cache = NULL, candidates = NULL,
  max_k = 8L, k_loc = 10L, t_steps = 16L, alpha_loc = 1.0,
  profile_cov = FALSE, use_anchor = TRUE, seed = 23L)
}
\arguments{
\item{dg}{Output list from \code{\link{build_diffusion_gram}}.}
\item{cls}{Integer or factor crisp cluster assignments of length \eqn{N}.}
\item{P_dim}{Ambient feature dimension \eqn{P}.}
\item{y_anchor}{Optional stability anchor partition vector of length \eqn{N}.}
\item{a1, a2, b, c_N, c_P, g_bal, g_frag, eta}{Frozen structural weights.}
\item{H0, n_min, tau_floor}{Scale reference, minimum cardinality guard, and balance floor.}
\item{X}{Numeric data matrix (\eqn{N \times P}).}
\item{cache}{Optional candidate cache from \code{\link{build_defi_cluster_cache}}.}
\item{candidates}{Optional named list of crisp partitions.}
\item{max_k}{Maximum candidate cluster count (default \code{8L}).}
\item{k_loc}{Local nearest-neighbor scale (default \code{10L}).}
\item{t_steps}{Diffusion horizon \eqn{t} (default \code{16L}).}
\item{alpha_loc}{Local bandwidth multiplier (default \code{1.0}).}
\item{profile_cov}{Logical; restrict to within-\eqn{K} ICL-profiled candidates (default \code{FALSE}).}
\item{use_anchor}{Logical; construct jittered stability anchor (default \code{TRUE}).}
\item{seed}{RNG seed (default \code{23L}).}
}
\value{
\code{eval_hard_defi_diffusion} returns a list with scalar \code{score} and pillar terms. \code{select_hard_defi_diffusion} returns selected \code{K}, \code{key}, \code{classification}, \code{score}, \code{scores}, \code{diffusion_gram}, and \code{anchor}.
}
\description{
Performs strictly likelihood-free frozen-weight Hard-DEFI crisp partition selection using the positive-semidefinite unit-diagonal \eqn{t}-step self-tuning diffusion Gram kernel \code{\link{build_diffusion_gram}}, eliminating dependence on within-\eqn{K} ICL covariance profiling.
}
