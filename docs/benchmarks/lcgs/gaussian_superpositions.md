# Linear Combinations and Mixtures of Gaussian States (LCGS)

<div class="bench-meta" markdown="1">
**Papers:** E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313); S. Boutin and B. Bauer, *Quantum impurity models using superpositions of fermionic Gaussian states: Practical methods and applications*, Phys. Rev. Research **3**, 033188 (2021), [arXiv:2105.01088](https://arxiv.org/abs/2105.01088); R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Multireference symmetry-projected variational approaches for ground state properties of the one-dimensional and two-dimensional Hubbard model*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567); J. E. Bourassa, N. Quesada, I. Tzitrin, A. Száva, T. Isacsson, J. Izaac, K. K. Sabapathy, G. Dauphinais, and I. Dhand, *Fast simulation of bosonic qubits via Gaussian functions in phase space*, PRX Quantum **2**, 040315 (2021), [arXiv:2103.05530](https://arxiv.org/abs/2103.05530); J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational Multi-Gaussian Phase-Space Bosonic Dynamics via Automatic Differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).

**gaussianx modules:** `gaussianx.gaussian.transition`, `gaussianx.vqs.gaussian_sum`, `gaussianx.operator.contraction`, `gaussianx.observable.entanglement`, `gaussianx.minimizers`, `gaussianx.driver`, `gaussianx.experiment` · **Benchmark scripts:** [benchmarks/lcgs_fermion](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_fermion), [benchmarks/lcgs_impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_impurity), [benchmarks/lcgs_boson](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_boson)
</div>

These cross-paper diagnostic summaries benchmark deterministic superpositions (`GaussianSum`), symmetry-projected states (`SymmetryProjectedState`), and canonical mixtures (`GaussianMixture`) of fermionic and bosonic Gaussian states against exact Fock-space diagonalization (ED) and published exact ground-state energies. Every run is managed through `gaussianx.experiment` with content-addressed parameter hashes.

For **complete 1-to-1 figure-by-figure and table-by-table reproductions** of all five LCGS papers, visit their dedicated benchmark pages:

| Paper | Coverage (Numerical 1-to-1) | Dedicated Page |
|---|---|---|
| Cruz, Cirac & Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313)) | 14 / 14 figures (3 diagrams excluded) | [2D $t\text{--}V$ Beyond Mean-Field](cruz_2026_beyond_mf.md) |
| Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria ([arXiv:1408.2567](https://arxiv.org/abs/1408.2567)) | 8 / 8 physics figures + 2 / 2 tables (1 HPC plot excluded) | [2D Hubbard Symmetry-Projected FED](rodriguez_guzman_2014_fed.md) |
| Boutin & Bauer ([arXiv:2105.01088](https://arxiv.org/abs/2105.01088)) | 7 / 7 figures (0 schematics) | [SIAM & 2CK Impurity LCGS](boutin_bauer_2021_impurity.md) |
| Bourassa et al. ([arXiv:2103.05530](https://arxiv.org/abs/2103.05530)) | 12 / 12 figures + 1 / 1 table (6 schematics, 2 formula tables excluded) | [Bosonic Qubits in Phase Space](bourassa_2021_bosonic.md) |
| Tosca, Carnazza, Giacomelli & Ciuti ([arXiv:2507.14076](https://arxiv.org/abs/2507.14076)) | 6 / 6 figures (2 schematics excluded) | [Bosonic Multi-Gaussian Lindblad VMG](tosca_2025_vmg.md) |

## Fermionic superpositions, exact variance, and repulsive 2D Hubbard

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 1 &amp; arXiv:1408.2567 Figs. 2–3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 1](../../assets/benchmarks/lcgs/orig_2611_fig1_variance.webp)](../../assets/benchmarks/lcgs/orig_2611_fig1_variance.webp)
[![Published 1408.2567 Fig. 2](../../assets/benchmarks/lcgs/orig_1408_fig2_hubbard4x4.webp)](../../assets/benchmarks/lcgs/orig_1408_fig2_hubbard4x4.webp)
[![Published 1408.2567 Fig. 3](../../assets/benchmarks/lcgs/orig_1408_fig3_corr_energy.webp)](../../assets/benchmarks/lcgs/orig_1408_fig3_corr_energy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (t–V chain &amp; 2D Hubbard)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fermionic LCGS](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 1):** (a) Energy variance before and after the minimization flow for $V/J = 1$ on $L = 4$ ($N = 16$). (b) Optimized variance density vs. shifted mean energy density $(E - E_{G0})/N$ for linear sizes $L = 4, 6, 8, 10$ ($N = 16, 36, 64, 100$); dots show individual Gaussian states and solid curves show the minimum variance per energy bin.

**Original caption (arXiv:1408.2567 Figs. 2 & 3):** Fig. 2: Relative energy errors on a half-filled $4 \times 4$ Hubbard lattice at $U/t = 2, 4, 8, 12, 16$ comparing GHF-FED ($n = 10$, red diamonds), single-reference projected SR (blue diamonds), and CPS-Pfaffian VMC (black diamonds). Fig. 3: Percentage of correlation energy $\kappa$ recovered by GHF-FED as a function of $1/n$ on half-filled $6 \times 6$ (red) and $8 \times 8$ (blue) lattices at $U = 4t$.

**gaussianx reproduction & limits:**

- **Setup:**
    - *1D $t\text{--}V$ chain (panels a, b):* Half-filled periodic spinless chain ($L = 8, 10$; Luttinger liquid $V/t = 1.5$ and gapped CDW $V/t = 2.5$) with `SlaterKet` superpositions ($M = 1, 2, 4, 8$) grown by `greedy_fed` and refined by Golub–Pereyra `varpro`, plus zero-Fock-basis `operator.contraction.energy_variance` (verified to $10^{-15}$ against dense Fock ED through rank-1..4 orthogonal pairs).
    - *Canonical mixtures (panel c):* Finite-temperature `GaussianMixture` free energies $F_{\mathrm{vN}}(T)$ and $F_2(T)$ across $T/t \in [0.2, 2.0]$ at $L = 8, V/t = 1.5$.
    - *2D repulsive Hubbard (panel d):* Half-filled periodic $2\times 4$ (exact Lanczos ED) and $4\times 4$ (published ED) clusters at $U/t = 4, 8$ using unprojected and $\hat{P}_{\mathbf{k}=0}$ `project_translation` VAP `SpinSlater` superpositions ($M \le 8$), plus GPU full space-group and spin-flip projection ($T_{\mathbf{r}} \times D_4 \times \mathbb{Z}_2$, $|G| = 256$, `project_symmetry` VAP) at $M = 16$.
- **Agreement:**
    - *1D $t\text{--}V$:* At $L = 8, V/t = 2.5$, increasing $M = 1 \to 8$ lowers per-site energy error from $9.98 \times 10^{-3}\,t$ to $1.40 \times 10^{-6}\,t$ and variance from $4.85 \times 10^{-2}\,t^2$ to $1.27 \times 10^{-5}\,t^2$; at $L = 10, V/t = 1.5$, energy error drops from $2.63 \times 10^{-2}\,t$ to $2.83 \times 10^{-4}\,t$.
    - *Canonical mixtures:* Every mixture satisfies $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$.
    - *2D Hubbard ($U/t = 4$, $\hat{P}_{\mathbf{k}=0}$ VAP, $M = 8$):* Recovers $94.8\%$ of correlation energy on $2\times 4$ ($E/N = -0.73824\,t$ vs. ED $-0.74428\,t$, UHF $-0.62843\,t$) and $67.3\%$ on $4\times 4$ ($E/N = -0.82978\,t$ vs. published ED $-0.85137\,t$, UHF $-0.78541\,t$).
    - *2D Hubbard ($4\times 4$, $|G| = 256$ VAP, $M = 16$):* Raises correlation-energy recovery to $92.65\%$ at $U/t = 4$ ($E/N = -0.84652\,t$, within $0.57\%$ of ED, $\mathrm{Var}(H)/N = 0.0426\,t^2$) and $77.27\%$ at $U/t = 8$ ($E/N = -0.51397\,t$, $\mathrm{Var}(H)/N = 0.0344\,t^2$) with zero sign problem.
- **Limits & errata:** In the canonical mixture (panel c), the rank bound $S(\rho) \le \ln M$ limits high-temperature entropy recovery for fixed $M = 8$ ($T/t \gtrsim 1.5$). On 2D Hubbard clusters (panel d), gaussianx benchmarks $2\times 4$ and $4\times 4$ lattices with `SpinSlater` superpositions, whereas published Fig. 3 also reports $6\times 6$ and $8\times 8$ GHF-FED extrapolations.

</div>
</div>

## Quantum impurities: Boutin–Bauer optimization, Rényi-2 entropy, and two-channel Kondo

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Figs. 1, 5 &amp; 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 1](../../assets/benchmarks/lcgs/orig_2105_fig1_siam_var.webp)](../../assets/benchmarks/lcgs/orig_2105_fig1_siam_var.webp)
[![Published 2105.01088 Fig. 5](../../assets/benchmarks/lcgs/orig_2105_fig5_renyi2.webp)](../../assets/benchmarks/lcgs/orig_2105_fig5_renyi2.webp)
[![Published 2105.01088 Fig. 6](../../assets/benchmarks/lcgs/orig_2105_fig6_2ck.webp)](../../assets/benchmarks/lcgs/orig_2105_fig6_2ck.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (SIAM &amp; symmetric 2CK)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Boutin-Bauer Impurity](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 1):** (a) Convergence of Hamiltonian variance $\delta_H^2$ with ansatz rank $R$ and iterations $n$ per Gaussian state for $L = 500$ particle–hole symmetric SIAM ($U = t = 1$, $U/\Gamma = 5$). (b) Linear extrapolation of $E_0$ vs. $\delta_H^2$ for $\delta_H^2 < 2 \times 10^{-5}$ yielding $E^* = -635.3490861 \pm 4 \times 10^{-7}$.

**Original caption (arXiv:2105.01088 Fig. 5):** (a) Raw Rényi-2 entropy $S_2(l)$ with (blue disks) and without (orange crosses) the impurity ($L = 400$, $\Gamma = 1/12$, $R = 8$) and uniform polynomial fits (solid curves). (b) Impurity entropy $S_{\mathrm{imp}}(l, L)/\ln 2$ across couplings. (c) Scaling collapse of $S_{\mathrm{imp}}$ vs. $l/\xi_K$.

**Original caption (arXiv:2105.01088 Fig. 6):** Uniform spin–spin correlation $K_U(r)$ on a symmetric log axis for $L = 200$ half-filled 2CK ($t = 1/2$, $R \ge 25$), showing a sign change near $g \sim 0.7$ at the intermediate-coupling fixed point.

**gaussianx reproduction & limits:**

- **Setup:** Evaluates `minimize_gaussian_sum(..., strategy="boutin_bauer")`, division-free spin-exchange contractions (`operator.fermion_spin_exchange_word`, `observable.spin_spin_correlations`), and exact two-copy SWAP Rényi-2 entropy (`observable.gaussian_sum_renyi2_entropy`) on particle–hole symmetric SIAM and symmetric 2CK (arXiv:2105.01088):
    - *Panels (a, b):* $L = 16$ SIAM comparing `boutin_bauer` vs. `greedy_fed` + `varpro` ($U/\Gamma = 5$), screening cloud $\Sigma(x)$, and impurity Rényi-2 entropy $S_{\mathrm{imp}}(l) = S_{2,U}^{\mathrm{SIAM}}(l) - S_{2,U}^{(0)}(l)$ across $U/\Gamma \in \{5, 10, 20\}$ ($M = 8$).
    - *Panels (c, d):* Symmetric 2CK uniform correlator $K_U(r)$ across $g = J/(4t) \in [0.25, 1.5]$ ($2L = 16, M = 12$) and exact 6-site Fock ED ($\dim = 400$) rank convergence.
- **Agreement:**
    - *$L = 16$ SIAM & Rényi-2 entropy:* `boutin_bauer` ($M = 8, U/\Gamma = 5$) reaches $\delta_H^2 = 5.89 \times 10^{-6}$ and $\Sigma(L-1) = 3.67 \times 10^{-7}$ ($95\times$ lower variance than `greedy_fed` + `varpro`, $\delta_H^2 = 5.57 \times 10^{-4}$). $S_{\mathrm{imp}}(l=1)$ rises monotonically ($0.3935 \to 0.5352 \to 0.6151$ nats toward $\ln 2 \approx 0.6931$).
    - *Exact 6-site ED:* Energy error $E_M - E_{\mathrm{ED}}$ drops to $2.98 \times 10^{-7}$ (SIAM, $M = 12$) and $5.49 \times 10^{-6}$ (2CK, $M = 16$).
    - *Symmetric 2CK fixed point:* $K_U(r)$ changes sign across $g^* \approx 0.70$ at every bath size: $2L = 16$ ($M = 12$), GPU $2L = 60$ ($M = 24$: $K_U(3) = +0.0305, +0.0097, -0.0024, -0.0131, -0.0217$), and GPU $2L = 100$ ($M = 24$: $K_U(3) = +0.0288, +0.0096, -0.0023, -0.0128, -0.0212$ for $g = 0.25, 0.5, 0.7, 1.0, 1.5$).
    - *Large-bath SIAM (GPU):* $L = 60$ ($M = 16$) reaches $\delta_H^2 = 4.81 \times 10^{-5}$ ($U/\Gamma = 5$, $S_{\mathrm{imp}}(1) = 0.4611$ nats) and $\delta_H^2 = 3.70 \times 10^{-5}$ ($U/\Gamma = 10$, $S_{\mathrm{imp}}(1) = 0.6301$ nats); $L = 100$ ($U/\Gamma = 5, M = 8$) reaches $E_{\mathrm{total}} = -126.0563692$, $\delta_H^2 = 1.00 \times 10^{-4}$, and $\Sigma(L-1) = 2.23 \times 10^{-5}$.
- **Limits & errata:** At $L = 100$ SIAM, branch-expansion rotations must be restricted to an impurity-localized 16-site window to prevent bath-overlap collapse. Plotted bath sizes reach $L = 100$ (SIAM) and $2L = 100$ (2CK) on GPU, smaller than the $L = 400\text{–}500$ and $L = 200$ chains in arXiv:2105.01088 Figs. 1, 5, and 6.

</div>
</div>

## Bosonic multi-Gaussian AD-TDVP: cat revivals and Bose–Hubbard tunneling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 9 &amp; arXiv:2507.14076 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 9](../../assets/benchmarks/lcgs/orig_2103_fig9_cat_wigner.webp)](../../assets/benchmarks/lcgs/orig_2103_fig9_cat_wigner.webp)
[![Published 2507.14076 Fig. 3](../../assets/benchmarks/lcgs/orig_2507_fig3_kerr_tdvp.webp)](../../assets/benchmarks/lcgs/orig_2507_fig3_kerr_tdvp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Kerr revival &amp; Bose–Hubbard dimer)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Bosonic Multi-Gaussian TDVP](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 9):** Wigner functions for (a) GKP ($\varepsilon = 0.1$), (b) cat ($\alpha = 2$), and (c) single-photon states built from linear combinations of Gaussians in phase space.

**Original caption (arXiv:2507.14076 Fig. 3):** Variational multi-Gaussian (VMG, $N_G = 12$) vs. exact Fock ($\Lambda_b = 100$) open-system bosonic dynamics ($U/\gamma = 0.2, \Delta/\gamma = 0.1, \eta = 0, G/\gamma = 0.3 + 0.3i$): (a) boson number $\langle\hat{a}^\dagger\hat{a}\rangle$, (b) parity $\langle\hat{\Pi}\rangle$, and (c) exponential reduction of relative parity error across $N_G = 6, 12, 24$.

**gaussianx reproduction & limits:**

- **Setup:** Exact automatic-differentiation multi-Gaussian TDVP (`driver.RealTime(..., integrator="gl4")`) evolves coherent and pure squeezed `BosonKet` superpositions (`GaussianSum`) with blockwise projective $(g, \omega)$, smooth strictly skew-symmetric Tikhonov Kähler regularization ($\mathrm{d}E/\mathrm{d}t \equiv 0$), and Schrödinger ray-gauge fixing. Left panels evolve a single-mode Kerr oscillator ($H = \omega\hat{n} + \frac{K}{2}\hat{n}(\hat{n}-1)$ with $\omega = 1.0$, $K = 0.5$, $|\Psi(0)\rangle = |\alpha_0 = 1.2\rangle$) over a full revival period $t \in [0, 4\pi]$ against exact Fock ED ($n_{\max} = 30$). Right panels evolve a two-mode Bose–Hubbard dimer ($J = 1.0$, $U = 0.8$, $|\Psi(0)\rangle = |1.2, 0\rangle$) over $Jt \in [0, 10]$ against exact 2-mode Fock ED ($n_{\max} = 12$, Hilbert dimension $144$).
- **Agreement:**
    - *Kerr oscillator:* Single-coherent evolution ($M = 1$) misses collapse, the $t = 2\pi$ cat state, and the $t = 4\pi$ revival ($\min F = 0.00396$); $M = 6$ coherent branches track exact Fock ED across the full cycle with $\min F(t) = 0.99949$, $F(4\pi) = 0.99982$, $\max|\Delta\langle\hat{x}\rangle| = 0.0181$, and GL4 energy drift $7.38 \times 10^{-10}$.
    - *Bose–Hubbard dimer:* Single-Gaussian mean-field ($M = 1$) misses tunneling collapse ($\min F = 0.06397$), whereas $M = 4$ squeezed branches reach $\min F = 0.90694$ ($F(10) = 0.90911$, symplectic purity defect $5.55 \times 10^{-16}$, energy drift $6.52 \times 10^{-8}$) and $M = 8$ coherent branches reach $\min F = 0.93701$ ($F(10) = 0.94057$, energy drift $3.71 \times 10^{-7}$).
- **Limits & errata:** Regularization $\lambda_{\mathrm{reg}} = 10^{-6}$ prevents singular metric inversions when branches coalesce, introducing a small finite-projection bias on long-time dimer phases that decreases monotonically with $M$. Unlike the dissipative Lindblad dynamics in arXiv:2507.14076 Fig. 3, these benchmarks test closed-system Hamiltonian evolution.

</div>
</div>
