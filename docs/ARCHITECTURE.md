# DEFI Architecture & Mathematical Foundations

More information can be found on the DEFI paper: https://arxiv.org/abs/2611.23523 (paper will be updated once accepted into a journal)

## 1. Core Mathematical Formulation

The Double Entropy Fit Index (DEFI) evaluates a candidate soft membership
matrix $\mathbf{U} \in [0, 1]^{N \times K}$ ($\sum_{c=1}^K U_{ic} = 1$) on a
symmetric similarity, correlation, or affinity matrix
$\mathbf{W} \in \mathbb{R}^{N \times N}$ by balancing within-community
spectral entropy against structural complexity and assignment uncertainty.

Given diagonal membership matrices $\mathbf{D}_c = \mathrm{diag}(U_{1c}, \dots, U_{Nc})$,
Soft-DEFI constructs the positive-semidefinite congruence operator:

$$\tilde{\mathbf{R}}_c^{(q)}(\mathbf{U}) = \mathbf{D}_c^{q/2}\,\mathbf{W}\,\mathbf{D}_c^{q/2}.$$

Two operator exponents are central to the package:

- **$q = 1$ POVM **: $\mathbf{K}_c = \mathbf{D}_c^{1/2}$
  satisfies $\sum_{c=1}^K \mathbf{K}_c^\top \mathbf{K}_c = \mathbf{I}_N$,
  attenuating off-diagonal coherence by the Bhattacharyya coefficient
  $G_{ij}(\mathbf{U}) = \sum_c \sqrt{U_{ic} U_{jc}}$.
- **$q = 2$ Quadratic**: Removes the $O(\ln U_{ic})$
  boundary cusp of $(\alpha = 1, q = 1)$ so direct Information Bottleneck
  optimization admits calibrated interior soft solutions.

### Eigensolver-Free $O(K N^2)$ Rényi-2 Identity

Whenever $\mathbf{W} \succeq 0$ has unit diagonal (guaranteed for convex
mixtures of Gaussian, Matérn, Ornstein-Uhlenbeck, Grassmannian, and squared
correlation kernels by Bochner's and Schur's theorems), the congruence operator
$\tilde{\mathbf{R}}_c^{(q)}$ is PSD and its Rényi-2 collision entropy reduces
to Frobenius purity:

$$T_{1,c} = \mathrm{Tr}(\tilde{\mathbf{R}}_c^{(q)}) = \sum_{i=1}^N U_{ic}^q, \qquad
  T_{2,c} = \mathrm{Tr}\!\left((\tilde{\mathbf{R}}_c^{(q)})^2\right) = (\mathbf{u}_c^{\circ q})^\top \mathbf{W}^{\circ 2} (\mathbf{u}_c^{\circ q}),$$

$$H_2(\tilde{\mathbf{R}}_c^{(q)}) = \log_2\!\left(\frac{T_{1,c}^2}{T_{2,c}}\right).$$

Implemented in `src/kernels_core.c::C_soft_defi_renyi2()`, this identity
eliminates the $O(K N^3)$ eigendecomposition and provides:

1. Global scale normalization ($H_0 / H_{\mathrm{global}}$) cancelling
   $\sigma^{-2}$ bandwidth collapse across a $3\times$ kernel sweep.
2. Exact $O(N^2)$ leave-one-out anomaly perturbations $\Delta_i H_2$ from the
   already-computed vector $\mathbf{v}_c = \mathbf{W}^{\circ 2}\mathbf{u}_c^{\circ q}$.
3. Exact $C^\infty$ analytic logit gradients for simplex refinement in
   `src/kernels_core.c::C_adaptive_kl_povm_eg()`.

---

## 2. Module Map Across the Six Applications

| Application | Mathematical Core | C99 Kernel (`src/`) | R Module (`R/`) |
| :--- | :--- | :--- | :--- |
| Core Soft-DEFI & Adaptive KL-POVM | POVM/Quad congruence, Hellmann-Feynman gradients, PPC-MMD + SVD Ky Fan gating | `kernels_core.c` | `soft_defi_core.R`, `adaptive_kl_povm.R` |
| FCPS & General Clustering | Within-$K$ ICL covariance profiling + Stage-2 simplex refinement | `kernels_core.c`, `kernels_stream.c` | `clustering_fcps.R` |
| Anomaly Detection | Marchenko-Pastur dual shrinkage $\mathbf{W}_{\mathrm{MP}}$, Gibbs-Grassmann $\mathbf{W}_{\mathrm{sub}}$, LOO $\Delta_i H_2$ | `kernels_core.c` | `anomaly_detection.R` |
| Streaming Data | Kish $N_{\mathrm{eff}}(t)$, RKHS $\overline{\mathbf{W}^{\circ 2}}$, lazy CF micro-clusters, $O(D)$ ORF $D_{\mathrm{CS}}$ | `kernels_stream.c` | `streaming.R` |
| Tree Methods & Forest Governance | Exact Gini $\leftrightarrow H_2$, OOB-calibrated split gate, oblique MP splits, Breiman-Rényi-2 $B_{\mathrm{eff}}^{(2)}$ | `kernels_tree.c`, `kernels_core.c` | `tree_methods.R` |
| Spatiotemporal & Time Series | Bretherton $N_{\mathrm{eff}}(\mathbf{C})$ Kronecker law, Bochner-Schur $\mathbf{W}_{\mathrm{dep}}$, Baum-Welch + Potts HMRF | `kernels_dep.c`, `kernels_core.c` | `spatiotemporal.R` |
| Factor Analysis | Spearman-sin copula $\mathbf{R}_{\mathrm{rob}}$, MP $m^* = 0$ null gate, varimax communality shares, doublet barrier | `kernels_core.c` | `factor_analysis.R` |

---

## 3. Adaptive KL-POVM Refinement (`optimize_adaptive_kl_povm_defi()`)

`optimize_adaptive_kl_povm_defi()` combines three label-free adequacy checks
into per-node KL-anchor weights
$\eta_i = \eta_{\max}\,g_{\mathrm{PPC}}\,g_{\mathrm{Graph}}\,g_{\mathrm{loc},i}$:

1. **Distributional gate ($g_{\mathrm{PPC}}$)**: Unbiased 3-scale RBF
   $\widehat{\mathrm{MMD}}^2$ between observed $\mathbf{X}$ and parametric
   bootstrap draws from the fitted mixture yields
   $g_{\mathrm{PPC}} = \exp(-\tfrac{1}{2}\max(0, z_{\mathrm{MMD}})^2)$.
2. **SVD-patched graph gate ($g_{\mathrm{Graph}}$)**: Restricts the symmetric
   normalized Laplacian $\mathbf{L}_{\mathrm{sym},+}$ to positive-degree nodes
   $V_+$, extracts the thin-SVD rank-$r_+$ basis $\mathbf{Q}_{r_+}$ of
   $\mathbf{D}_+^{1/2}\mathbf{U}_{0,+}$, and enforces the rank-completeness
   veto $\mathbb{I}[r_+ = K]$ so rank-collapsed initializations cannot score
   high trust.
3. **Conflict uncertainty flag ($C = |g_{\mathrm{PPC}} - g_{\mathrm{Graph}}|$)**:
   Flags `"inconclusive_high_conflict"` when distributional and geometric
   evidence disagree ($C \ge 0.50$).
4. **C99 simplex optimization**: L-BFGS-B optimizes unconstrained logits
   $\mathbf{Z} \in [-12, 12]^{N \times K}$ via `C_adaptive_kl_povm_eg()`,
   releasing the KL anchor on non-Gaussian manifolds (`Atom`, `Chainlink`,
   `WingNut`) while preserving Bayes calibration on Gaussian mixtures (`Tetra`,
   `Hepta`, overlapping GMMs).
