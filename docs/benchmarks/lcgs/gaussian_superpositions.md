# Linear Combinations and Mixtures of Gaussian States (LCGS)

<div class="bench-meta" markdown="1">
**Papers:** E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313); R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Multireference symmetry-projected variational approaches for ground state properties of the one-dimensional and two-dimensional Hubbard model*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567); J. E. Bourassa, N. Quesada, I. Tzitrin, A. Száva, T. Isacsson, J. Izaac, K. K. Sabapathy, G. Dauphinais, and I. Dhand, *Fast simulation of bosonic qubits via Gaussian functions in phase space*, PRX Quantum **2**, 040315 (2021), [arXiv:2103.05530](https://arxiv.org/abs/2103.05530); J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational Multi-Gaussian Phase-Space Bosonic Dynamics via Automatic Differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).

**FlowNGS modules:** `flowngs.gaussian.transition`, `flowngs.vqs.gaussian_sum`, `flowngs.operator.contraction`, `flowngs.minimizers`, `flowngs.driver`, `flowngs.experiment` · **Benchmark scripts:** [benchmarks/lcgs_fermion](https://github.com/LionSR/FlowNGS/tree/main/benchmarks/lcgs_fermion), [benchmarks/lcgs_boson](https://github.com/LionSR/FlowNGS/tree/main/benchmarks/lcgs_boson)
</div>

These benchmarks evaluate deterministic superpositions (`GaussianSum`), symmetry-projected states (`SymmetryProjectedState`), and canonical mixtures (`GaussianMixture`) of fermionic and bosonic Gaussian states against exact Fock-space diagonalization (ED) and published exact ground-state energies. Every run is managed through `flowngs.experiment` with content-addressed parameter hashes.

## Fermionic superpositions, exact variance, and repulsive 2D Hubbard

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">FlowNGS — Fermionic LCGS vs Exact Diagonalization (arXiv:2611.19313 &amp; 1408.2567)</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Fermionic LCGS](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Systems and methods:** Panels (a, b) study the half-filled periodic 1D spinless $t\text{--}V$ chain ($L = 8, 10$, $V/t = 1.5$ in the Luttinger liquid phase and $V/t = 2.5$ in the gapped charge-density-wave phase) using `SlaterKet` superpositions ($M = 1, 2, 4, 8$) grown by incremental `greedy_fed` and refined by Golub–Pereyra `varpro`, with zero-Fock-basis analytical energy variance $\operatorname{Var}(H)/L$ (`operator.contraction.energy_variance`, verified against dense Fock ED to $10^{-15}$ through rank-1 to rank-4 orthogonal determinant pairs). Panel (c) evaluates canonical finite-temperature `GaussianMixture` free energies $F_{\mathrm{vN}}(T)$ and $F_2(T)$ across $T/t \in [0.2, 2.0]$ at $L = 8, V/t = 1.5$. Panel (d) evaluates half-filled periodic 2D repulsive Hubbard clusters ($2\times 4$ exact Lanczos ED and $4\times 4$ published ED anchors at $U/t = 4, 8$) using unprojected and $\mathbf{k} = 0$ translation-projected (`project_translation` VAP) `SpinSlater` superpositions up to $M = 8$.

**Quantitative results and limits:** On the $L = 8$ $t\text{--}V$ chain at $V/t = 2.5$, increasing the superposition rank from $M = 1$ to $M = 8$ lowers the per-site energy error from $9.98 \times 10^{-3}\,t$ to $1.40 \times 10^{-6}\,t$ and the per-site energy variance from $4.85 \times 10^{-2}\,t^2$ to $1.27 \times 10^{-5}\,t^2$; at $L = 10, V/t = 1.5$, the error drops from $2.63 \times 10^{-2}\,t$ to $2.83 \times 10^{-4}\,t$. In the canonical ensemble, every mixture obeys $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$, while the rank bound $S(\rho) \le \ln M$ limits high-temperature entropy recovery for fixed $M = 8$ ($T/t \gtrsim 1.5$). On the repulsive 2D Hubbard model at $U/t = 4$ with $\hat{P}_{\mathbf{k}=0}$ VAP at $M = 8$, `GaussianSum` recovers $94.8\%$ of the correlation energy on $2\times 4$ ($E/N = -0.73824\,t$ vs ED $-0.74428\,t$, UHF $-0.62843\,t$) and $67.3\%$ on $4\times 4$ ($E/N = -0.82978\,t$ vs published ED $-0.85137\,t$, UHF $-0.78541\,t$) without Monte Carlo sign problems; higher-$M$ and full spin/point-group projection ($SU(2) \times C_4$) are needed to exceed $85\%$ correlation recovery on $4\times 4$ at strong coupling $U/t = 8$.

</div>
</div>

## Bosonic multi-Gaussian AD-TDVP: cat revivals and Bose–Hubbard tunneling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">FlowNGS — Bosonic Multi-Gaussian AD-TDVP vs Fock ED (arXiv:2103.05530 &amp; 2507.14076)</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Bosonic Multi-Gaussian TDVP](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Systems and methods:** Exact automatic-differentiation multi-Gaussian TDVP (`driver.RealTime(..., integrator="gl4")`) for coherent and pure squeezed `BosonKet` superpositions (`GaussianSum`), using blockwise projective $(g, \omega)$, smooth strictly skew-symmetric Tikhonov Kähler regularization ($\mathrm{d}E/\mathrm{d}t \equiv 0$), and Schrödinger ray-gauge fixing. Left panels evolve a single-mode Kerr oscillator ($H = \omega\hat{n} + \frac{K}{2}\hat{n}(\hat{n}-1)$ with $\omega = 1.0$, $K = 0.5$, $|\Psi(0)\rangle = |\alpha_0 = 1.2\rangle$) over a full revival period $t \in [0, 4\pi]$ against exact Fock ED ($n_{\max} = 30$). Right panels evolve a two-mode Bose–Hubbard dimer ($J = 1.0$, $U = 0.8$, $|\Psi(0)\rangle = |1.2, 0\rangle$) over $Jt \in [0, 10]$ against exact 2-mode Fock ED ($n_{\max} = 12$, Hilbert dimension $144$).

**Quantitative results and limits:** For the Kerr oscillator, a single coherent state ($M = 1$) fails to capture collapse, the $t = 2\pi$ cat state, or the $t = 4\pi$ revival ($\min F = 0.00396$); $M = 6$ coherent branches track exact Fock ED across the full cycle with $\min F(t) = 0.99949$, $F(4\pi) = 0.99982$, $\max|\Delta\langle\hat{x}\rangle| = 0.0181$, and GL4 energy drift $7.38 \times 10^{-10}$. For the Bose–Hubbard dimer, single-Gaussian mean-field ($M = 1$) misses tunneling collapse ($\min F = 0.06397$), whereas $M = 4$ squeezed branches reach $\min F = 0.90694$ ($F(10) = 0.90911$, symplectic purity defect $5.55 \times 10^{-16}$, energy drift $6.52 \times 10^{-8}$) and $M = 8$ coherent branches reach $\min F = 0.93701$ ($F(10) = 0.94057$, energy drift $3.71 \times 10^{-7}$). Regularization $\lambda_{\mathrm{reg}} = 10^{-6}$ prevents singular metric inversions when branches coalesce, introducing a small finite-projection bias on long-time dimer phases that decreases monotonically with $M$.

</div>
</div>
