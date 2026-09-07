# Revised SFO filters: specification, guarantees, and limits

This note specifies the canonical implementation in `sfo/`. The default is a **dyadic bank of physical radial Hankel eigenfilters, augmented by a small number of odd translated Gaussian filters**. Its total filter budget, including the odd filters, is 16 or 20 in the prepared configurations. It implements the construction in §7 of [the theory research report](../../SFO_theory_research.md), with explicit numerical discretization and coefficient conditioning.

This is a defensible theory-aligned candidate, not a theorem that this architecture is the best neural operator. Competitiveness on the nonlinear benchmarks remains an experimental question. The radial-only and original-layer comparisons use the same clean training pipeline. A broad single-interval Hankel bank remains an explicit `bank_mode="global"` option, but is not the default: numerical capacity checks exposed poor coefficient conditioning on the periodic problem. The default keeps the better-controlled dyadic template.

## 1. Exact mathematical bank

Let spatial dimension \(d\in\{1,2,3\}\), \(\nu=d/2\), and
\[
\mathcal H_\nu=L^2((0,\infty),y^{\nu-1}dy),\qquad
f_r(y)=\frac{(2r)^{\nu/2}}{\sqrt{\Gamma(\nu)}}e^{-ry},\quad r\in[1/2,3/2].
\]
Each \(f_r\) has norm one. Define the positive trace-class covariance
\[
H_\nu=\int_{1/2}^{3/2}f_r\otimes f_r\,\frac{dr}{r\log3}.
\]
Its integral kernel is the Hankel kernel
\[
h_\nu(y+z)=\frac{2^\nu}{\Gamma(\nu)\log3}
\int_{1/2}^{3/2}r^{\nu-1}e^{-r(y+z)}dr.
\]
The argument is squared radius, not a spatial grid index. Let \(\phi_\ell\) be its eigenfunctions in decreasing eigenvalue order and \(P_L\) their orthogonal projection.

For a prescribed **physical** Gaussian rate interval \([s_{\min},s_{\max}]\), put
\[
J=\max(1,\lceil\log_2(s_{\max}/s_{\min})\rceil),\qquad a_j=s_{\min}2^j.
\]
The radial filters are
\[
\psi_{j\ell}(x)=a_j^{d/2}e^{-a_j|x|^2/2}\phi_\ell(a_j|x|^2),
\quad 0\le j<J,\quad 0\le\ell<L_j.
\]
The last band may extend past the declared maximum rate. **All bands are represented**. The implementation rejects a rank budget too small to assign one mode per band; it does not silently omit scales.

The budget rule is explicit. With total budget \(K\) and \(p=2\) directional filters per axis, the radial budget is \(K_r=K-pd\). Give every band \(\lfloor K_r/J\rfloor\) modes, then give the remaining modes to the finest bands. This allocation is an engineering choice, not a proven optimal allocation. In the paper configurations it produces mostly one or two modes per band. The asymptotic approximation theorem does **not** certify that these particular small budgets have negligible error.

## 2. Uniform approximation theorem, with proof

**Theorem.** Define \(\delta_L=\sup_{r\in[1/2,3/2]}\|(I-P_L)f_r\|_{\mathcal H_\nu}\). Every mass-one Gaussian
\[
g_s(x)=(s/\pi)^{d/2}e^{-s|x|^2},\quad s\in[s_{\min},s_{\max}],
\]
has an approximant in the radial bank satisfying
\[
\|g_s-\widetilde g_s\|_1\le (4/3)^{d/4}\delta_{L_j}
\]
when \(s\in[a_j,2a_j]\). Consequently its convolution operator has the same error bound on every \(L^p\), \(1\le p\le\infty\). In particular, increasing the number of modes per band gives logarithmic accuracy dependence, uniformly over physical scales and independently of spatial discretization.

Here is a self-contained, conservative exponential estimate. With
\(D=\sqrt\nu\log3/2\),
\[
\delta_L\le\min\{1,[288\max(1,D)]^{1/3}(3/4)^{2L/3}\}.
\]
The sharper bounds in §5 of the research report also apply; the constants above suffice to prove the logarithmic filter-count statement.

**Proof.** Gamma integration gives \(\|f_r\|=1\). Approximate \(f_r\) in the common space spanned by \(y^je^{-y}\), \(0\le j<L\), by expanding \(e^{(1-r)y}\). The norm of the \(j\)-th term is
\[
r^{\nu/2}\frac{\sqrt{\Gamma(2j+\nu)/\Gamma(\nu)}}{2^j j!}|1-r|^j.
\]
For \(0<\nu\le2\), the rising product \((\nu)_{2j}\le(2)_{2j}\), and
\(\binom{2j}{j}\le4^j\). Therefore this norm is at most
\((3/2)\sqrt{2j+1}\,2^{-j}\le(3/2)(j+1)2^{-j}\).
The tail is at most \(3(L+2)2^{-L}\le6(3/4)^L\). Absolute convergence of these norm bounds justifies the Hilbert-space expansion.

For any rank-\(L\) projection \(Q\), its average squared residual is
\(\operatorname{tr}H_\nu-\operatorname{tr}(QH_\nu)\).
Writing \(b_i=\|Q\phi_i\|^2\), we have \(0\le b_i\le1\), \(\sum_i b_i\le L\), and \(\operatorname{tr}(QH_\nu)=\sum_i\lambda_i b_i\le\sum_{i\le L}\lambda_i\). The last inequality follows by moving any weight above index \(L\) to unoccupied weight below it, which cannot decrease the sum. Thus \(P_L\) minimizes average squared residual, and its tail \(\tau_L\le36(3/4)^{2L}\).

Parameterize \(r=\frac12 3^u\), \(u\in[0,1]\). Differentiation gives
\(\partial_{\log r}f_r=(\nu/2-ry)f_r\). Under the probability density \(|f_r(y)|^2y^{\nu-1}\), \(ry\) has mean \(\nu/2\) and variance \(\nu/4\), so \(\|\partial_u f_r\|=D\). The residual norm \(e(u)=\|(I-P_L)f_r\|\) is \(D\)-Lipschitz and bounded by one. If its maximum is \(M\), it is at least \(M/2\) on a one-sided interval of length at least \(M/[2\max(1,D)]\). Therefore
\(\tau_L=\int_0^1e(u)^2du\ge M^3/[8\max(1,D)]\), proving the stated estimate.

For the physical kernel, write \(t=s/a_j\in[1,2]\), \(r=t-1/2\), \(y=a_j|x|^2\). Then
\[
g_s(x)=a_j^\nu\frac{t^\nu\sqrt{\Gamma(\nu)}}{\pi^\nu(2r)^{\nu/2}}e^{-y/2}f_r(y).
\]
Replace \(f_r\) by \(P_{L_j}f_r\). Polar coordinates give
\[
\int_{\mathbb R^d}F(a_j|x|^2)dx
=\frac{\pi^\nu}{\Gamma(\nu)a_j^\nu}\int_0^\infty F(y)y^{\nu-1}dy.
\]
Cauchy–Schwarz with the taper \(e^{-y/2}\) bounds the error by
\((t^2/(2t-1))^{\nu/2}\|(I-P_{L_j})f_r\|\).
The maximum of this factor on \([1,2]\) is \((4/3)^{\nu/2}\). Finally Young's convolution inequality gives the operator bound: directly, Minkowski's integral inequality bounds \(\|k*u\|_p\) by \(\int|k(z)|\|u(\cdot-z)\|_p dz=\|k\|_1\|u\|_p\), including the endpoint cases. ∎

**Relevance.** The heat solution map is exactly convolution by \(g_{1/(4\kappa t)}\) for \(t>0\). Positive heat mixtures give screened elliptic and fractional resolvents, as proved in the research report. Small-amplitude semilinear diffusion has a quantified connection there. This theorem does not cover nonlinear compressible or incompressible turbulent evolution, variable-coefficient diffusion in general, arbitrary anisotropy, or the complete deep network.

**What “optimal” means here.** Eigenfilters are optimal for the stated **average Hilbert-space projection objective and prior**, by the proof above. That is not minimax operator-norm optimality, optimal training conditioning, or optimal neural-operator test error. The explicit polynomial comparison dictionary in the research report can attain the same approximation order without eigendecomposition. Spectral filtering's practical advantage still needs ablation evidence.

## 3. Actual numerical realization

The code uses positive Gauss–Legendre quadrature in \(u=\log(2r)/\log3\), with nodes \(u_i\) and weights \(w_i>0\), \(\sum_iw_i=1\). Its dual Gram matrix is
\[
A_{ij}=\sqrt{w_iw_j}\left(\frac{2\sqrt{r_ir_j}}{r_i+r_j}\right)^\nu.
\]
For \(Av_\ell=\lambda_\ell v_\ell\), the quadrature eigenfunction is
\[
\phi_\ell^{Q}(y)=\sum_i\frac{\sqrt{w_i}v_{i\ell}}{\sqrt{\lambda_\ell}}f_{r_i}(y).
\]
Indeed, applying \(\sum_i w_i f_{r_i}\otimes f_{r_i}\) verifies the eigen-equation, while the Gram identity verifies unit norm and orthogonality. Eigenvalues below the declared numerical floor are rejected. Signs are fixed by the analytic value at radial coordinate zero (with a fallback for a numerically zero anchor). The physical kernel is a signed Gaussian mixture:
\[
\psi^Q_{j\ell}=\sum_i b_{\ell i}\,g_{a_j(r_i+1/2)},\quad
b_{\ell i}=\frac{\sqrt{w_i}v_{i\ell}}{\sqrt{\lambda_\ell}}
\frac{\pi^\nu(2r_i)^{\nu/2}}{\sqrt{\Gamma(\nu)}(r_i+1/2)^\nu}.
\]
This formula is used directly; no interpolation of grid eigenvectors occurs.

Each filter is divided by a **fixed positive numerical estimate of its continuous \(L^1\) norm** to condition learned coefficients. The integral is evaluated in log squared-radius, not on a training grid. This rescaling preserves the span exactly. Its reported quadrature error is an estimate, not an interval-arithmetic proof. Regardless of that estimate, the actual stored mixture has the rigorous bound \(\|\psi\|_1\le\sum_i|b_i|\), using its stored coefficients. These upper bounds are recorded. A normalization estimate is never used as a purported proof of positivity, mass conservation, or contractivity of the learned layer.

**A rigorous quadrature-to-continuum bridge.** This is useful if certified bounds are later desired. Let \(P_Q\) be the exact projection onto the leading quadrature eigenfunctions, with quadrature tail \(\tau_Q\). Define \(c_i=\sum_{j\le i}w_j\), \(c_0=0\), and
\[
W=\sum_i\int_{c_{i-1}}^{c_i}|u-u_i|du.
\]
Couple each interval's uniform mass to its node. Since \(\|(I-P_Q)f_{r(u)}\|^2\) is \(2D\)-Lipschitz, its true average residual is at most \(\tau_Q+2DW\). The preceding maximum-versus-average proof gives
\[
\sup_u\|(I-P_Q)f_{r(u)}\|
\le\min\{1,[8\max(1,D)(\tau_Q+2DW)]^{1/3}\}.
\]
This proves a quadrature-aware theorem in exact arithmetic; it does not identify \(\tau_Q\) with the continuum eigenvalue tail. Certified finite-precision claims would additionally need validated eigenspace/residual bounds. The present implementation checks quadrature convergence numerically (64 versus 192 nodes); **it does not claim a certified floating-point \(\epsilon\) for the deployed bank**.

## 4. Directional augmentation

For each axis, two scales inside the declared range are fixed before training. At rate \(s\), displacement \(b=s^{-1/2}\), use
\[
q_{s,j}(x)=\tfrac12[g_s(x-be_j)-g_s(x+be_j)].
\]
Its Fourier multiplier is \(-i\sin(b\xi_j)e^{-|\xi|^2/(4s)}\). It is a real odd filter with zero mass and \(L^1\) norm at most one.

**Proof.** Translation multiplies a Fourier transform by \(e^{-ib\xi_j}\); subtract the opposite translation. Realness, oddness, and zero integral follow by reflection and change of variables. The triangle inequality gives the \(L^1\) bound. Moreover, if \(\|g_s-\widetilde g_s\|_1\le\epsilon\), applying the same difference of translations gives error at most \(\epsilon\), since translation preserves \(L^1\). ∎

The code evaluates these Gaussian differences analytically, not through an approximate derivative. They permit orientation-sensitive interactions that an exclusively even radial bank cannot represent. Two scales per axis do not span all translations, anisotropic kernels, or transport propagators. Pure advection remains outside the uniform continuum diffusion theorem. This is a modest, justified expressivity extension, not a new transport theorem.

## 5. Discretization and boundary handling

For cell width vector \(h\), piecewise-constant extension \(E_h\), and cell averaging \(E_h^*\), the implemented ideal discretization is
\[
T_h=E_h^*C_\psi E_h,\quad
w_h[k]=\int\psi(z)\prod_j(1-|z_j/h_j-k_j|)_+dz.
\]
The discrete convolution includes these weights; there is no missing power of \(h\).

**Proof.** Average \(\int\psi(x-y)u(y)dy\) over an output cell and split the integral into input cells. The overlap length of two displaced cells in each coordinate is \(h_j(1-|z_j/h_j-k_j|)_+\). Dividing by the output cell volume gives the formula. In the weighted sequence norm \(\|u\|_h^2=\prod_j h_j\sum_k|u_k|^2\), \(E_h\) is an isometry and \(E_h^*\) a contraction. Hence a continuous \(L^2\)-operator error \(\epsilon\) gives the same discrete error for every resolution. For nested grids, replication \(R\) and averaging \(A\) satisfy \(T_c=AT_fR\), because \(E_c=E_fR\) and \(E_c^*=AE_f^*\). ∎

For a one-dimensional shifted Gaussian, the weight is a second difference of
\[
F(z)=\tfrac12z\,\operatorname{erf}(\sqrt{s}z)+\frac{e^{-sz^2}}{2\sqrt{\pi s}},\qquad F''=g_s:
\quad w[k]=[F((k+1)h-b)-2F(kh-b)+F((k-1)h-b)]/h.
\]
This is used for zero extension. Gaussian separability allows the multidimensional weights to be formed without a tensor eigenfunction restriction.

For a periodic axis of length \(\ell\) and \(N\) cells, the exact multiplier is
\[
\sum_{m\in\mathbb Z}\widehat\psi(2\pi(n+mN)/\ell)\operatorname{sinc}^2(n/N+m).
\]
It follows by applying the cell-overlap formula to each Fourier harmonic and folding harmonics with the same sampled phase. For each normalized Gaussian, truncating to \(|m|\le A\) has absolute error at most
\(\exp[-\pi^2(N/\ell)^2(A+1/2)^2/s]\): omitted frequencies have this Gaussian bound and the nonnegative sinc-squared alias weights sum to one. The identity for those weights follows from Parseval for the Fourier coefficients of one normalized cell indicator. The code chooses the cutoff using this bound and the mixture coefficient absolute sum. Products across dimensions are bounded by telescoping, and Hermitian symmetry is restored within that tolerance. Zero-extension second differences also have ordinary floating-point roundoff; the tests compare them with independent integration.

Available computational extensions are periodic, zero, even, and odd. Nonperiodic axes use a doubled FFT domain and crop the result. Zero extension uses finite linear convolution weights, not a circular wrap. Even/odd extensions reflect **cell values**, without duplicating endpoint nodes. For an even radial scalar kernel these implement the usual homogeneous Neumann/Dirichlet image construction on a box. Directional filters and nonlinear hidden features do not automatically satisfy those scalar physical boundary conditions. In particular, diffusion–sorption's mixed nonlinear boundary conditions are **not** enforced by selecting zero extension; positional information and the learned network must model them.

Stored dataset values may be point samples rather than true cell averages. The code uses the Galerkin kernel discretization on those arrays; applying the exact continuum transfer theorem to that dataset additionally requires a sampling/reconstruction error estimate. Passing the nested-grid test is not proof of zero-shot PDE prediction accuracy.

[NODAL_SAMPLING_CONSISTENCY.md](NODAL_SAMPLING_CONSISTENCY.md) supplies such an estimate for Lipschitz fields, including the endpoint-including coordinates found in the original Allen–Cahn and Cahn–Hilliard files. It proves first-order consistency for the basic convolution under explicit kernel and field bounds. It does not turn nodal data into exact cell averages or prove a trained-network transfer rate.

## 6. Architecture and cost

Only the linear convolution is covered by these filter theorems. The implemented deep model retains four residual blocks, channel LayerNorm, a width-doubling pointwise GELU MLP, and joint trajectory output. Lifting is pointwise in every dimension; the old 2D driver used an undocumented 5x5 lifting convolution. The group normalization in the old lift is retained. Time and variable channels use an explicit time-major ordering.

For latent width \(C\), total filter count \(K\), batch \(B\), and FFT grid volume \(P\), mixing costs \(O(BKC^2P)\), plus \(O(BCP\log P)\) for transforms. Each block has \(KC^2\) learned convolution parameters, not \(K^dC^2\). One forward and one inverse FFT are used per block. Checkpointed filter chunks limit retained filter activations at the cost of recomputation during backward. Nonperiodic extensions enlarge the FFT volume; profiling includes that enlargement. All layers share one spectrum cache.

The saved state contains the fixed Gaussian-mixture descriptions and their physical domain, not just coefficients or grid-specific eigenvectors. Changing resolution recomputes integration of the same kernels. It does not re-diagonalize a different grid matrix. Both float32 and float64 are supported; silently casting a float64 input to float32 is prohibited.

**Publication assessment.** The relevant contribution is a coherent, physically scaled, multidimensional filter construction with operator approximation and discretization statements that actually match the layer. POD optimality, Young's inequality, reflection formulas, and coefficient rescaling are standard tools. Odd translated filters are also a standard construction. The implementation work itself is not a new theorem, and no empirical advantage or novelty priority is established here. The strongest new-paper claim should remain restricted to the proven diffusion/mixture classes; the harder fluid benchmarks test empirical generality beyond those classes.
