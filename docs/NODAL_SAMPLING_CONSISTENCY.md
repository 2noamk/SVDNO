# Applying the cell convolution to nodal PDE data

The Allen–Cahn and Cahn–Hilliard files on DELLA contain endpoint-including point samples. The implemented filter matrix is based on cell averages. These are different discretizations, but the discrepancy admits the following quantitative consistency bound. This is a supporting numerical-analysis argument, not a new spectral approximation theorem or a guarantee for the trained deep model.

## Setup

Let \(\Omega=\prod_{a=1}^d[0,L_a]\), with \(N_a\ge2\), \(h_a=L_a/N_a\), and \(H=(\sum_a h_a^2)^{1/2}\). Cell \(Q_i\) is the product of intervals \([i_a h_a,(i_a+1)h_a]\), interpreted up to measure-zero overlaps. The endpoint-including sampling nodes are
\[
z_{i,a}=\frac{i_a L_a}{N_a-1},\qquad 0\le i_a<N_a.
\]
Translations of the box and its nodes do not change the argument. Define \(S_Nu=(u(z_i))_i\), the piecewise-constant reconstruction \(E_Nv=v_i\) on \(Q_i\), and the cell-average map \((P_Nf)_i=|Q_i|^{-1}\int_{Q_i}f\). For vector-valued arrays use
\[
\|v\|_h=\left(\prod_a h_a\sum_i\|v_i\|_2^2\right)^{1/2}.
\]

Let the basic channel-mixing filter operator be
\[
Tu=\sum_{k=1}^K\Theta_k(\psi_k*u),\qquad
M_0=\sum_k\|\Theta_k\|_{2\to2}\|\psi_k\|_{L^1}.
\]
For the periodic case, convolution and kernel norms are on the rectangular torus. For the zero-extension case, extend the input by zero outside \(\Omega\), convolve on \(\mathbb R^d\), and restrict the output to \(\Omega\); kernel norms are on \(\mathbb R^d\). In either case write
\[
A_N=P_NTE_N
\]
for the ideal cell-based matrix. Section 5 of [FILTER_THEORY.md](FILTER_THEORY.md) proves that its entries are precisely the integrated tent weights used by the filter discretization. This statement concerns that ideal matrix before finite-precision and Fourier-alias truncation errors.

## Proposition: endpoint samples converge to the same convolution

Suppose \(u:\Omega\to\mathbb R^n\) is Lipschitz, with constant \(L_u\) measured in Euclidean input distance and Euclidean output norm.

1. If \(u\) is Lipschitz on the torus with the same constant, then
\[
\boxed{\|A_NS_Nu-S_NTu\|_h
\le 2|\Omega|^{1/2}M_0L_uH.}
\tag{1}
\]
2. For zero extension, suppose each kernel is continuously differentiable and
\[
M_1=\sum_k\|\Theta_k\|_{2\to2}
\int_{\mathbb R^d}\|\nabla\psi_k(z)\|_2\,dz<\infty.
\]
Then, without requiring \(u\) to vanish on the boundary,
\[
\boxed{\|A_NS_Nu-S_NTu\|_h
\le |\Omega|^{1/2}(M_0L_u+M_1\|u\|_\infty)H.}
\tag{2}
\]

**Proof.** The center of cell \(Q_i\) has coordinate \(c_{i,a}=(i_a+1/2)h_a\). Direct subtraction gives
\[
z_{i,a}-c_{i,a}
=\frac{L_a[i_a-(N_a-1)/2]}{N_a(N_a-1)},
\qquad |z_{i,a}-c_{i,a}|\le h_a/2.
\]
For any \(x\in Q_i\), therefore \(|x_a-z_{i,a}|\le h_a\) and \(\|x-z_i\|_2\le H\). Consequently
\[
\|E_NS_Nu-u\|_\infty\le L_uH.
\tag{3}
\]
This also holds after both fields are extended by zero: their difference is zero outside the box. For periodic extension, apply it on one period. The ordinary triangle inequality under the convolution integral gives
\[
\|Tf\|_\infty\le M_0\|f\|_\infty.
\tag{4}
\]
Cell averaging cannot increase this supremum norm, so (3)–(4) bound every component vector of
\(P_NT(E_NS_Nu-u)\) by \(M_0L_uH\).

In the periodic case, translation invariance and the Lipschitz property of \(u\) give, for all \(x,y\),
\[
\|Tu(x)-Tu(y)\|_2
\le\sum_k\|\Theta_k\|\int|\psi_k(z)|
\|u(x-z)-u(y-z)\|_2\,dz
\le M_0L_u\|x-y\|_2.
\]
The torus distance is no greater than the Euclidean distance used in this bound. Averaging \(Tu(x)-Tu(z_i)\) over \(Q_i\) now gives
\(\|(P_NTu)_i-Tu(z_i)\|_2\le M_0L_uH\).
Adding the two errors bounds each output vector by \(2M_0L_uH\).

For zero extension, write \(\widetilde u\) for the bounded, zero-extended input. The fundamental theorem of calculus, followed by the triangle inequality and Tonelli's theorem for the nonnegative integrand, gives
\[
\|\psi_k(\cdot+a)-\psi_k\|_1
\le\int_0^1\int |a|\|\nabla\psi_k(z+ta)\|_2\,dz\,dt
=|a|\|\nabla\psi_k\|_1.
\]
Rewriting an output translation as a kernel translation therefore yields
\[
\|T\widetilde u(x+a)-T\widetilde u(x)\|_2
\le M_1\|u\|_\infty|a|.
\]
Thus the cell-average versus nodal-output error is at most \(M_1\|u\|_\infty H\). Add the input reconstruction error \(M_0L_uH\). Finally, a pointwise array bound \(b\) implies \(\|v\|_h\le b|\Omega|^{1/2}\), since the cells partition the box. This proves both claims. ∎

The second argument also works for a smooth periodic kernel and an input that is Lipschitz on the closed box but has mismatched opposite faces; use periodic kernel norms and periodic extension. It then uses \(M_1\|u\|_\infty\), rather than assuming a globally Lipschitz periodic input.

## Constants for the stored Gaussian mixtures

For a normalized Gaussian \(g_s(z)=(s/\pi)^{d/2}e^{-s|z|^2}\),
\[
\|g_s\|_1=1,\qquad
\int\|\nabla g_s(z)\|_2dz
=2s\,\mathbb E|Z|
\le2s(\mathbb E|Z|^2)^{1/2}
=\sqrt{2ds},
\]
where \(Z\) has density \(g_s\), so \(\mathbb E|Z|^2=d/(2s)\). The inequality is Cauchy–Schwarz. Translation preserves both integrals. Thus a stored finite mixture \(\psi_k=\sum_q b_{kq}g_{s_{kq}}(\cdot-a_{kq})\) satisfies
\[
\|\psi_k\|_1\le\sum_q|b_{kq}|,\qquad
\|\nabla\psi_k\|_1\le\sum_q|b_{kq}|\sqrt{2ds_{kq}}.
\]
The triangle inequality proves these bounds for signed mixtures and directional filters as well. Periodization cannot increase either norm: integrate the absolute sum over one period and bound it by the sum of the absolute integrals, which tiles \(\mathbb R^d\). These are rigorous bounds in terms of the actual stored mixture and learned matrices; no estimated filter normalization is treated as an exact norm.

If a numerical matrix \(\widetilde A_N\) additionally has a certified weighted operator-norm error \(\|\widetilde A_N-A_N\|_{h\to h}\le\eta_N\), add \(\eta_N\|S_Nu\|_h\) to either displayed bound, by the triangle inequality. This does not certify floating-point error in the current implementation; it states what extra estimate is needed.

## Meaning for the paper and existing PDE files

For a fixed physical bank, fixed channel matrices, and a family of fields with bounded Lipschitz constants, (1) gives first-order consistency as the grid is refined, despite the endpoint-including input convention. Smooth periodic Allen–Cahn or Cahn–Hilliard fields satisfy its input hypothesis whenever a spatial Lipschitz bound is available. No unproved uniform regularity claim about all trajectories in the supplied files is needed or made. Equation (2) gives a corresponding statement for the zero-extended convolution on a bounded Lipschitz field; it does not establish that zero extension models diffusion–sorption's physical boundary condition.

The exact nested-cell identity still concerns cell arrays. It is not an exact identity between nodal samples of PDE solutions at two resolutions. Moreover, constants can deteriorate for sharper filters, large learned matrix norms, or fields with increasing spatial gradients. This proposition alone does not control the full deep model, prove a relative-error rate when the target norm may approach zero, or establish zero-shot prediction accuracy.

**Publication assessment:** a standard stability-plus-reconstruction proof. It is useful for stating the actual data-to-theory relationship accurately; it should be supporting material, not the paper's headline theoretical novelty.
