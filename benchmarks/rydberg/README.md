# Rydberg arrays: tests of quantum Gaussian and dressed states

Only the conditional XY oscillator model and its overlap/propagation kernels are integrated into GaussianX. The other results are research prototypes.

## Open dipolar square: ideal spin squeezing

[Bornet et al., Nature 621 (2023), arXiv:2303.08053v2](https://arxiv.org/abs/2303.08053v2), Eq. 1, Figs. 2, 3 and A2. Start in the uniform +x product (global z rotation from the paper). Open square, all bonds, $K_{ij}=2\pi(0.25\,\mathrm{MHz})(a/r_{ij})^3$, zero diagonal, $a=15$ micrometers. With times in microseconds, $H=-\sum_{i\ne j}K_{ij}S_i^+S_j^-$. The Wineland ratio is $\xi_R^2=V/M^2$, where $M=2|\langle J_x\rangle|/N$ and $V$ is the smaller eigenvalue of the collective y,z covariance in units of $N/4$.

Run one size from the root (benchmarks extra):

~~~sh
.venv/bin/python benchmarks/rydberg/bornet_2023/run.py --side 3
.venv/bin/python benchmarks/rydberg/bornet_2023/run.py --side 6 --variant no_f
~~~

Default variant full. Set side to 2, 3, 4, 6, 8 or 10. Times 0 through 0.600 µs every 0.005 µs. No fitted interaction scale. [Grid optima with run IDs](bornet_2023/optima.csv) · [all curves](bornet_2023/curves.csv) · [extracted markers](bornet_2023/fig_A2_markers.csv). Marker digits record extraction coordinates, not uncertainties. Optimum measurement times are from Fig. 3d, not ideal simulation times.

| N | Our grid optimum (dB) | Ideal Jastrow tVMC, A2 | Corrected experiment | Raw experiment |
|---:|---:|---:|---:|---:|
|4|−2.938|−2.85|−1.49|−1.03|
|9|−3.958|−3.84|−2.20|−1.60|
|16|−4.995|−4.82|−2.98|−2.20|
|36|−6.926|−6.71|−3.86|−2.87|
|64|−8.669|−8.39|−4.50|−3.27|
|100|−10.132|−9.83|−4.87|−3.50|

Experimental bars ±0.30 dB. The ideal tVMC points are not exact data. At N=36 the article prose gives −2.7 dB raw; we used plotted fits. The 100-atom optimum changes by 0.00075 dB on doubling the sampling interval. This does not test the wavefunction error. Local CPU cold CLI including compilation: about 3 s (9 spins) and 35 s (100 spins). With 36 sites and 41 samples x64 warm, shared-step propagation took 0.307 s versus 0.383 s at arbitrary times, agreeing to about $3.1\times10^{-14}$.

### Construction

At fixed up count k, $m=k-N/2$, represent the degrees of freedom other than the collective spin by $N-1$ bosons. Number $d$ indexes total spin $j=N/2-d$. Coherently superpose the branches with exact amplitudes $\sqrt{\binom Nk/2^N}$. Each evolves from vacuum with

$$H_k^G=e+f^T(b^\dagger+b)+b^\dagger A b+(b^{\dagger T}B b^\dagger+\mathrm{h.c.})/2.$$

Let $Q$ have orthonormal columns perpendicular to the constant vector, $r=K\mathbf1$, $c=\mathbf1^Tr$, $X=Q^TKQ$, $R=Q^T\mathrm{diag}(r)Q$, $w=k(N-k)/[N(N-1)]$, $a_k=2(k-1)(N-k-1)/[(N-2)(N-3)]$. For N at least four and interior k:

$$\begin{aligned}
e&=-cw, &f&=\frac{2k-N}{N-2}\sqrt w\ Q^Tr,\\
A&=-X+a_k(2R+X)+c(w-a_k/2)I,\\
B&=\sqrt{2wa_k}\left[X+\frac{2R-cI/(N-1)}{N-2}\right].
\end{aligned}$$

Act on the uniform state of k-subsets. On a configuration S the row sum is $-\sum_{i\in S}r_i+2\sum_{i<j\in S}K_{ij}$. Separate the constant, centered site and row-sum-free pair components. For the latter subtract $h_i+h_j$ off diagonal, $h_i=(r_i-c/[2(N-1)])/(N-2)$. Orthogonalizing on the uniform slice gives the vacuum, single and pair sources. Sandwiching the exchange between centered single-site functions gives $eI+A$. Tests independently construct all subsets for N=3 through 8. Uniform couplings have $f=B=0$, so one recovers finite-spin one-axis twisting. For an open square $f$ is in general nonzero and odd under $m\mapsto-m$. At 36 sites dropping f gives −7.69 dB and dropping B gives −7.60 dB versus −6.93 dB jointly and −8.81 dB for the bare rotor. These shifts are not additive.

Propagation includes the continuous phase of the complex Gaussian vacuum amplitude. Use the coefficient of $z^d$ in $\langle g_{k+s}|z^{\hat n}|g_k\rangle$ for $s=0,1,2$ and spin ladders $\sqrt{(N-k-d)(k+1-d)}$. After dropping $d>\min(k,N-k,D)$, renormalize within each k. Summing incoherent probabilities destroys transverse polarization. This is a quadratic extension matched to low-lying spin blocks, not exact Gaussian TDVP in the physical spin space.

APIs: gaussianx.models.conditional_xy (params, trajectory, trajectory_grid); gaussianx.gaussian.boson_branch (vacuum_branch, vacuum_grid); gaussianx.gaussian.overlap_number (number_overlaps, bargmann_parameters); gaussianx.vqs.bargmann (boson_ket_from_branch). Use x64. No oscillator cutoff in propagation. D is the readout cutoff. Dense number-overlap recurrence costs $O(D N^3+D^2)$ per branch pair and time.

### Limitations and extensions

The physical multiplicity is $\binom Nd-\binom N{d-1}$, not $\binom{N+d-2}d$. Remove repeated sites and project the square-free component into the kernel of collective lowering at its lowest weight. At N=36 and 0.375 µs, the oscillator number tail is 0.0226% but total forbidden population is approximately 12.9% (projection through d=9 plus a tail estimate). Projecting only at readout makes squeezing about −7.37 dB, farther from ideal tVMC. A modified pair equation also tested had unacceptable norm drift at N=100 and was not integrated.

[Physical projected variational checks](projected_metrics.csv): multiply disjoint spin-flip monomials then project to the lowering kernel. Parametrize the ket by the exponential in this algebra. G retains singles and pairs; T adds unrestricted connected triples. Labels 34, 44 and 64 keep four independent directions at each connected order from three through the first digit, extracted from the short-time logarithm through sixth order. For $G_0=H_k-e$, $B_l=G_0^l|0\rangle/l!$, the leading connected triple is $[B_2]_3-[B_1]_1\star[B_1]_2$. Evolve the complex coordinates by projecting the Schrödinger derivative onto the tangent span, retaining all relative phases. Full spin ED at 16 sites gives −4.04508 dB at 0.400 µs, versus −4.30858 (G), −4.13333 (34), −4.04856 (64). The 64 case uses up to 37 complex coordinates **per sector**. This excludes the cost of constructing the basis. At 25 sites the compressed degree-six calculation is about 0.045 dB from ED; a linear reduced-space control is competitive. The 36-site reference in this file **is itself truncated at d=6**, not ED. See prior [spin-shell](https://arxiv.org/abs/2006.00723), [rotor](https://arxiv.org/abs/2303.00380) and [irrep distillation](https://arxiv.org/abs/2606.02283) work.

[Pulse and readout sensitivity](bornet_2023/six_by_six_pulse_check.csv): g = original Gaussian reconstruction, pair variant = exploratory pair correction, neither is exact at 36 sites. The short signed analysis pulse, preparation vacancies and detection errors are distinct. At 0.30 µs the latter calculation predicts normalized spin length 0.739 vs 0.735 measured, but variance 0.219 vs 0.300. This is **not** a quantitative reproduction of the raw signal. The ideal CLI does not simulate the apparatus.

## Further research tests

- [Manovitz et al., Fig. 3](https://arxiv.org/abs/2407.03249). Seeded Rydberg domain. At $\Omega/2\pi=6$ MHz, $R_b/a=1.12$, soft interactions through squared distances 1, 2, 4, a product spinor dressed by one commuting two-site ZZ layer and arbitrary output rotations was evolved by energy-constrained McLachlan projection including moving-frame terms. The 15×15 MPS map RMS error at 0.19 µs is 0.162 at detuning ratio 1.5 and 0.101 at 2. On the 16×16 experiment at 1.5 and 0.20 µs the center staggered polarization has the wrong sign (+0.448 vs approximately −0.373). Preparation and interaction cutoff matter. On an open 3×4 crop, the exact state at $\Omega t=4$ violates a necessary constraint: some axis on each spin must leave every other spin's conditional Bloch length unchanged between outcomes. Indeed, the conditional kets differ by local rotations only. This argument requires a product reference and one common interaction axis per site. The transverse data needed for this test are not in the published images.
- [Chen et al.](https://arxiv.org/abs/2602.02251). Domain-wall quench, open chain, full dipolar exchange including Jordan–Wigner strings. For half-chain up-count K use $V=4\mathrm{Var}(K)$, $P=(-1)^{L/2}\langle(-1)^K\rangle$. Files: [14 exact](chain14_exact.csv), [14 predictions](chain14_predictions.csv), [18 exact](chain18_exact.csv), [18 predictions](chain18_predictions.csv). U4 is a fourth-order co-moving singles/doubles unitary projected to 278 determinants. Mean total variation over $Jt=0.25:0.25:5$ is 0.002887 at 14 and 0.001302 at 18. The 18-site predictions were checked afterward by an independent 48,620-dimensional Chebyshev propagation. The 14-site hf13 baseline gives 0.037581. These are ideal dynamics, not experimental probabilities. Holding the active space fixed does not guarantee fixed error at larger L.
- [Bornet et al., 114-site kagome](https://arxiv.org/abs/2602.14323), [Zenodo data](https://doi.org/10.5281/zenodo.18638413). An Abrikosov Slater determinant with the finite-array flux and single-occupancy projection gives $C_{\sqrt3a}=0.01937(77)$ while the unprojected Wick value is −0.00995. Fully assembled 3-µs subsets of the broader archives give 0.02578(128) for X and 0.00010(147) for Z. The combination $C_{\sqrt3a}+0.08C_a$ changes sign, which a common SU(2)-invariant state and independent, site-uniform gain in each basis cannot do in expectation. Exploratory diagnostic, not exclusion of spin liquids.

Only the Bornet ideal CLI above is supported as a project benchmark.
