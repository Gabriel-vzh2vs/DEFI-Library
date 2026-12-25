\name{build_diffusion_gram}
\alias{build_diffusion_gram}
\title{Build Positive-Semidefinite Multi-Step Self-Tuning Diffusion Gram Kernel}
\usage{
build_diffusion_gram(X = NULL, k_loc = 10L, t_steps = 16L,
  alpha_loc = 1.0, dist_mat = NULL)
}
\arguments{
\item{X}{Optional numeric data matrix (\eqn{n \times d}); ignored if \code{dist_mat} is provided.}
\item{k_loc}{Number of local nearest neighbors (default \code{10L}).}
\item{t_steps}{Positive integer diffusion horizon \eqn{t} (default \code{16L}).}
\item{alpha_loc}{Positive local bandwidth multiplier scaling \eqn{\sigma_i \sigma_j} by \eqn{\alpha_{\mathrm{loc}}^2} (default \code{1.0}).}
\item{dist_mat}{Optional precomputed symmetric \eqn{n \times n} Euclidean distance matrix.}
}
\value{
A list containing positive-semidefinite unit-diagonal \code{K}, elementwise squared \code{W2}, zero-diagonal 1-step local affinity \code{W_loc}, degree vector \code{deg}, global Renyi-2 entropy \code{H_global}, and parameter metadata.
}
\description{
Constructs a symmetric self-tuning \eqn{k}-nearest-neighbor local affinity graph \eqn{W_{\mathrm{loc}}} with positive self-loops, propagates the lazy Markov transition matrix \eqn{t} steps, and returns the cosine-normalized diffusion Gram kernel \eqn{K^{(t)} = \Phi_t \Phi_t^\top}.
}
