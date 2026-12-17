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
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Fermionic LCGS vs Exact Diagonalization (arXiv:2611.19313 &amp; 1408.2567)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fermionic LCGS](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Systems and methods:** Panels (a, b) study the half-filled periodic 1D spinless $t\text{--}V$ chain ($L = 8, 10$, $V/t = 1.5$ in the Luttinger liquid phase and $V/t = 2.5$ in the gapped charge-density-wave phase) using `SlaterKet` superpositions ($M = 1, 2, 4, 8$) grown by incremental `greedy_fed` and refined by Golub–Pereyra `varpro`, with zero-Fock-basis analytical energy variance $\operatorname{Var}(H)/L$ (`operator.contraction.energy_variance`, verified against dense Fock ED to $10^{-15}$ through rank-1 to rank-4 orthogonal determinant pairs). Panel (c) evaluates canonical finite-temperature `GaussianMixture` free energies $F_{\mathrm{vN}}(T)$ and $F_2(T)$ across $T/t \in [0.2, 2.0]$ at $L = 8, V/t = 1.5$. Panel (d) evaluates half-filled periodic 2D repulsive Hubbard clusters ($2\times 4$ exact Lanczos ED and $4\times 4$ published ED anchors at $U/t = 4, 8$) using unprojected and $\mathbf{k} = 0$ translation-projected (`project_translation` VAP) `SpinSlater` superpositions up to $M = 8$.

**Quantitative results and limits:** On the $L = 8$ $t\text{--}V$ chain at $V/t = 2.5$, increasing the superposition rank from $M = 1$ to $M = 8$ lowers the per-site energy error from $9.98 \times 10^{-3}\,t$ to $1.40 \times 10^{-6}\,t$ and the per-site energy variance from $4.85 \times 10^{-2}\,t^2$ to $1.27 \times 10^{-5}\,t^2$; at $L = 10, V/t = 1.5$, the error drops from $2.63 \times 10^{-2}\,t$ to $2.83 \times 10^{-4}\,t$. In the canonical ensemble, every mixture obeys $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$, while the rank bound $S(\rho) \le \ln M$ limits high-temperature entropy recovery for fixed $M = 8$ ($T/t \gtrsim 1.5$). On the repulsive 2D Hubbard model at $U/t = 4$ with $\hat{P}_{\mathbf{k}=0}$ VAP at $M = 8$, `GaussianSum` recovers $94.8\%$ of the correlation energy on $2\times 4$ ($E/N = -0.73824\,t$ vs ED $-0.74428\,t$, UHF $-0.62843\,t$) and $67.3\%$ on $4\times 4$ ($E/N = -0.82978\,t$ vs published ED $-0.85137\,t$, UHF $-0.78541\,t$). Extending to full space-group and spin-flip projection ($T_{\mathbf{r}} \times D_4 \times \mathbb{Z}_2$, $|G| = 256$, `project_symmetry` VAP on GPU) at $M = 16$ raises $4\times 4$ correlation-energy recovery to $92.65\%$ at $U/t = 4$ ($E/N = -0.84652\,t$, within $0.57\%$ of exact ED, $\operatorname{Var}(H)/N = 0.0426\,t^2$) and $77.27\%$ at $U/t = 8$ ($E/N = -0.51397\,t$, $\operatorname{Var}(H)/N = 0.0344\,t^2$) with zero sign problem.

</div>
</div>

## Quantum impurities: Boutin–Bauer optimization, Rényi-2 entropy, and two-channel Kondo

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — SIAM &amp; Symmetric 2CK via Boutin–Bauer LCGS (arXiv:2105.01088)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Boutin-Bauer Impurity](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Systems and methods:** Benchmarks the amplitude-preconditioned Riemannian LCGS solver (`minimize_gaussian_sum(..., strategy="boutin_bauer")`), division-free spin-exchange contractions (`operator.fermion_spin_exchange_word`, `observable.spin_spin_correlations`), and exact two-copy fermionic SWAP Rényi-2 entropy (`observable.gaussian_sum_renyi2_entropy`) on the particle–hole symmetric Single-Impurity Anderson Model (SIAM) and symmetric Two-Channel Kondo (2CK) model (`arXiv:2105.01088`). Panel (a) compares `boutin_bauer` against `greedy_fed` + `varpro` on $L = 16$ SIAM ($U/\Gamma = 5$) and plots the integrated Kondo screening cloud $\Sigma(x) \to 0$. Panel (b) evaluates the uniform-filtered impurity Rényi-2 entropy $S_{\mathrm{imp}}(l) = S_{2,U}^{\mathrm{SIAM}}(l) - S_{2,U}^{(0)}(l)$ across $U/\Gamma \in \{5, 10, 20\}$ ($M = 8$). Panel (c) tracks the uniform spin–spin correlation $K_U(r)$ on $2L = 16$ symmetric 2CK ($M = 12$) across $g = J/(4t) \in [0.25, 1.5]$. Panel (d) checks exponential rank convergence against exact 6-site Fock ED ($\dim = 400$).

**Quantitative results and limits:** On $L = 16$ SIAM ($U/\Gamma = 5, M = 8$), `boutin_bauer` reaches exact variance $\delta_H^2 = 5.89 \times 10^{-6}$ and screening residual $\Sigma(L-1) = 3.67 \times 10^{-7}$ ($95\times$ lower variance than `greedy_fed` + `varpro`, $\delta_H^2 = 5.57 \times 10^{-4}$). The impurity Rényi-2 entropy $S_{\mathrm{imp}}(l=1)$ increases monotonically with $U/\Gamma$ ($0.3935 \to 0.5352 \to 0.6151$ nats toward the $\ln 2 \approx 0.6931$ Kondo-singlet bound). On 6-site ED, the energy error $E_M - E_{\mathrm{ED}}$ drops to $2.98 \times 10^{-7}$ (SIAM, $M = 12$) and $5.49 \times 10^{-6}$ (2CK, $M = 16$). On symmetric 2CK, the uniform spin–spin correlator $K_U(r)$ reverses sign across the non-Fermi-liquid fixed point near $g^* \approx 0.70$ at every bath length tested: $2L = 16$ ($M = 12$), GPU $2L = 60$ ($M = 24$: $K_U(3) = +0.0305, +0.0097, -0.0024, -0.0131, -0.0217$), and GPU $2L = 100$ ($M = 24$: $K_U(3) = +0.0288, +0.0096, -0.0023, -0.0128, -0.0212$ for $g = 0.25, 0.5, 0.7, 1.0, 1.5$); this establishes a size-independent fixed-point crossing on 100 sites. For large-bath SIAM on GPU, $L = 60$ ($M = 16$) reaches $\delta_H^2 = 4.81 \times 10^{-5}$ ($U/\Gamma = 5$, $S_{\mathrm{imp}}(1) = 0.4611$ nats) and $\delta_H^2 = 3.70 \times 10^{-5}$ ($U/\Gamma = 10$, $S_{\mathrm{imp}}(1) = 0.6301$ nats); at $L = 100$ ($U/\Gamma = 5, M = 8$), restricting branch-expansion rotations to an impurity-localized 16-site window avoids bath-overlap collapse and reaches $E_{\mathrm{total}} = -126.0563692$, $\delta_H^2 = 1.00 \times 10^{-4}$, and $\Sigma(L-1) = 2.23 \times 10^{-5}$.

</div>
</div>

## Bosonic multi-Gaussian AD-TDVP: cat revivals and Bose–Hubbard tunneling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Bosonic Multi-Gaussian AD-TDVP vs Fock ED (arXiv:2103.05530 &amp; 2507.14076)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Bosonic Multi-Gaussian TDVP](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Systems and methods:** Exact automatic-differentiation multi-Gaussian TDVP (`driver.RealTime(..., integrator="gl4")`) for coherent and pure squeezed `BosonKet` superpositions (`GaussianSum`), using blockwise projective $(g, \omega)$, smooth strictly skew-symmetric Tikhonov Kähler regularization ($\mathrm{d}E/\mathrm{d}t \equiv 0$), and Schrödinger ray-gauge fixing. Left panels evolve a single-mode Kerr oscillator ($H = \omega\hat{n} + \frac{K}{2}\hat{n}(\hat{n}-1)$ with $\omega = 1.0$, $K = 0.5$, $|\Psi(0)\rangle = |\alpha_0 = 1.2\rangle$) over a full revival period $t \in [0, 4\pi]$ against exact Fock ED ($n_{\max} = 30$). Right panels evolve a two-mode Bose–Hubbard dimer ($J = 1.0$, $U = 0.8$, $|\Psi(0)\rangle = |1.2, 0\rangle$) over $Jt \in [0, 10]$ against exact 2-mode Fock ED ($n_{\max} = 12$, Hilbert dimension $144$).

**Quantitative results and limits:** For the Kerr oscillator, a single coherent state ($M = 1$) fails to capture collapse, the $t = 2\pi$ cat state, or the $t = 4\pi$ revival ($\min F = 0.00396$); $M = 6$ coherent branches track exact Fock ED across the full cycle with $\min F(t) = 0.99949$, $F(4\pi) = 0.99982$, $\max|\Delta\langle\hat{x}\rangle| = 0.0181$, and GL4 energy drift $7.38 \times 10^{-10}$. For the Bose–Hubbard dimer, single-Gaussian mean-field ($M = 1$) misses tunneling collapse ($\min F = 0.06397$), whereas $M = 4$ squeezed branches reach $\min F = 0.90694$ ($F(10) = 0.90911$, symplectic purity defect $5.55 \times 10^{-16}$, energy drift $6.52 \times 10^{-8}$) and $M = 8$ coherent branches reach $\min F = 0.93701$ ($F(10) = 0.94057$, energy drift $3.71 \times 10^{-7}$). Regularization $\lambda_{\mathrm{reg}} = 10^{-6}$ prevents singular metric inversions when branches coalesce, introducing a small finite-projection bias on long-time dimer phases that decreases monotonically with $M$.

</div>
</div>
