# Gaussian superpositions and mixtures { #linear-combinations-and-mixtures-of-gaussian-states-lcgs }

<!-- illustration: superposition -->

Five studies use Gaussian superpositions or mixtures. Three additional examples below compare the solvers with exact diagonalization.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Papers, methods and code</summary>

**Papers:** E. Cruz, J. I. Cirac, and D. S. Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313)); R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria ([arXiv:1408.2567](https://arxiv.org/abs/1408.2567)); S. Boutin and B. Bauer ([arXiv:2105.01088](https://arxiv.org/abs/2105.01088)); J. E. Bourassa et al. ([arXiv:2103.05530](https://arxiv.org/abs/2103.05530)); J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti ([arXiv:2507.14076](https://arxiv.org/abs/2507.14076)).

**gaussianx modules:** `gaussianx.gaussian.transition`, `gaussianx.gaussian.wigner`, `gaussianx.vqs.gaussian_sum`, `gaussianx.vqs.wigner_sum`, `gaussianx.operator.contraction`, `gaussianx.observable.entanglement`, `gaussianx.models.{tv_beyond_mf,hubbard_fed,wigner_vmg}` · **Benchmark scripts:** [benchmarks/lcgs_fermion](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_fermion), [benchmarks/lcgs_impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_impurity), [benchmarks/lcgs_boson](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lcgs_boson)

**Compute:** Single CPU workstation (float64) & GPU (float64) · CPU diagnostic suites: 128.3 s fermionic $t\text{--}V$ / 2D Hubbard (96 runs), ~60 s Boutin–Bauer impurity (26 runs), 185.9 s bosonic GL4 AD-TDVP (8 runs) · GPU scaling suites: 1,122.5 s (18.7 min) for $4 \times 4$ Hubbard $|G| = 256$ VAP ($M \le 16$) and 14,853 s (4 h 8 m) for $L \le 100$ SIAM / $2L \le 100$ 2CK.

</details>

</div>

---

## Paper comparisons { #dedicated-1-to-1-paper-reproductions }

<div class="doc-gallery grid-3" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Cruz-Cirac-Wild 2611.19313](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig2_obs_entropy.webp)](cruz_2026_beyond_mf.md)

</div>
<div class="doc-card-body" markdown="1">

[**Interacting fermions**](cruz_2026_beyond_mf.md) · [Cruz et al.](https://arxiv.org/abs/2611.19313)

<span class="scope">Reduced sampling and basis</span>

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Rodríguez-Guzmán 1408.2567](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig2_4x4_err.webp)](rodriguez_guzman_2014_fed.md)

</div>
<div class="doc-card-body" markdown="1">

[**Symmetry projection**](rodriguez_guzman_2014_fed.md) · [Rodríguez-Guzmán et al.](https://arxiv.org/abs/1408.2567)

<span class="scope">Fewer determinants</span>

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Boutin & Bauer 2105.01088](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig5_entropy.webp)](boutin_bauer_2021_impurity.md)

</div>
<div class="doc-card-body" markdown="1">

[**Screening clouds**](boutin_bauer_2021_impurity.md) · [Boutin & Bauer](https://arxiv.org/abs/2105.01088)

<span class="scope">Smaller systems</span>

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Bourassa et al. 2103.05530](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig9.webp)](bourassa_2021_bosonic.md)

</div>
<div class="doc-card-body" markdown="1">

[**Bosonic qubits**](bourassa_2021_bosonic.md) · [Bourassa et al.](https://arxiv.org/abs/2103.05530)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Tosca et al. 2507.14076](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig2_wigner.webp)](tosca_2025_vmg.md)

</div>
<div class="doc-card-body" markdown="1">

[**Lossy cavities**](tosca_2025_vmg.md) · [Tosca et al.](https://arxiv.org/abs/2507.14076)

<span class="scope">Smaller lattices and basis</span>

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Cross-Paper Exact-ED Verification](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](#cross-paper-diagnostics-against-exact-fock-diagonalization)

</div>
<div class="doc-card-body" markdown="1">

**Cross-Paper Exact-ED Diagnostics (3 suites):** Independent Fock-ED checks of fermionic `GaussianSum`/`GaussianMixture`, Boutin–Bauer SIAM/2CK, and closed-system bosonic AD-TDVP. [Jump to diagnostics](#cross-paper-diagnostics-against-exact-fock-diagonalization)

</div>
</div>
</div>

---

## Cross-Paper Diagnostics Against Exact Fock Diagonalization

These three examples test the solvers against exact Fock-space diagonalization (ED).

### 1. Fermionic Superpositions, Exact Variance, and Repulsive 2D Hubbard

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Fermionic LCGS Diagnostics vs. Exact Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fermionic LCGS Diagnostics](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)](../../assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

- **Setup:** Panel (a) tests half-filled periodic 1D spinless $t\text{--}V$ chains ($L = 8, 10$; $V/t = 1.5, 2.5$). We grow `SlaterKet` superpositions of rank $M = 1\text{–}8$ with `greedy_fed` + `varpro` and evaluate `energy_variance` without a Fock basis. Panel (b) computes canonical free energies $F_{\mathrm{vN}}(T)$ and $F_2(T)$ from `GaussianMixture` at $L = 8, V/t = 1.5$. Panels (c, d) compare unprojected and $\hat{P}_{\mathbf{k}=0}$ translation-projected (`project_translation`) VAP `SpinSlater` superpositions on half-filled periodic $2\times 4$ and $4\times 4$ repulsive 2D Hubbard clusters ($U/t = 4, 8$).
- **Verification:** On $L = 8, V/t = 2.5$, raising the rank from $M = 1$ to $8$ cuts the per-site energy error from $9.98\times 10^{-3}\,t$ to $1.40\times 10^{-6}\,t$. The energy variance drops from $4.85\times 10^{-2}\,t^2$ to $1.27\times 10^{-5}\,t^2$. Every canonical mixture satisfies $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$. On the $2\times 4$ Hubbard cluster ($U/t = 4$), $\hat{P}_{\mathbf{k}=0}$ VAP at $M = 8$ recovers $94.8\%$ of the correlation energy. On $4\times 4$, GPU full-symmetry projection ($T_{\mathbf{r}}\times D_4\times\mathbb{Z}_2$, $|G| = 256$, $M = 16$) recovers $92.65\%$ at $U/t = 4$ and $77.27\%$ at $U/t = 8$.
- **Scope & limits:** A fixed rank $M = 8$ caps the mixture entropy at $S(\rho) \le \ln M$ for $T/t \gtrsim 1.5$. Full $\mathrm{SU}(2)\times T_{\mathbf{r}}\times D_4$ UHF/GHF-FED benchmarks up to $6\times 6$ appear on [Rodríguez-Guzmán et al. (1408.2567)](rodriguez_guzman_2014_fed.md). For 2D $t\text{--}V$ Krylov, `iGasampling`, and `rGasampling` benchmarks, see [Cruz, Cirac & Wild (2611.19313)](cruz_2026_beyond_mf.md).

</div>
</div>

### 2. Quantum Impurities: Boutin–Bauer Optimization, Rényi-2 Entropy, and 2CK

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — SIAM &amp; Symmetric 2CK Impurity Diagnostics vs. Exact Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Boutin-Bauer Impurity Diagnostics](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)](../../assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

- **Setup:** We test `minimize_gaussian_sum(..., strategy="boutin_bauer")`, the division-free `fermion_spin_exchange_word`, and the two-copy SWAP entropy `gaussian_sum_renyi2_entropy`. Test systems are the particle–hole symmetric SIAM ($L = 16, U/\Gamma \in \{5, 10, 20\}$), the symmetric 2CK model ($2L = 16, M = 12, g \in [0.25, 1.5]$), and exact 6-site Fock ED ($\dim = 400$).
- **Verification:** On the $L = 16$ SIAM ($U/\Gamma = 5, M = 8$), `boutin_bauer` reaches variance $\delta_H^2 = 5.89\times 10^{-6}$ ($95\times$ lower than `greedy_fed` + `varpro`) and screening residual $\Sigma(L-1) = 3.67\times 10^{-7}$. The impurity Rényi-2 entropy $S_{\mathrm{imp}}(1)$ rises toward $\ln 2$ across the three couplings ($0.3935 \to 0.5352 \to 0.6151$ nats). Against 6-site ED, the energy error drops to $2.98\times 10^{-7}$ for SIAM ($M = 12$) and $5.49\times 10^{-6}$ for 2CK ($M = 16$). In the symmetric 2CK model, the uniform spin correlation $K_U(r)$ changes sign near $g^* \approx 0.70$ at every tested bath size ($2L = 16, 60, 100$).
- **Scope & limits:** All 7 reproduced figures of Boutin & Bauer—including DMRG baselines, Kondo cloud collapse, and finite-size scaling—appear on [Boutin & Bauer (2105.01088)](boutin_bauer_2021_impurity.md).

</div>
</div>

### 3. Bosonic Multi-Gaussian AD-TDVP: Cat Revivals and Bose–Hubbard Tunneling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Closed-System Bosonic Multi-Gaussian AD-TDVP vs. Exact Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Bosonic Multi-Gaussian TDVP Diagnostics](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](../../assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

- **Setup:** We run closed-system AD-TDVP (`driver.RealTime(..., integrator="gl4")`) on coherent and squeezed `BosonKet` superpositions (`GaussianSum`). Skew-symmetric Tikhonov Kähler regularization preserves energy identically ($\mathrm{d}E/\mathrm{d}t \equiv 0$). Benchmarks cover a single-mode Kerr revival ($\alpha_0 = 1.2, K = 0.5, t \in [0, 4\pi]$, ED $n_{\max} = 30$) and a two-mode Bose–Hubbard dimer ($J = 1, U = 0.8, Jt \in [0, 10]$, ED $n_{\max} = 12$).
- **Verification:** In the Kerr oscillator, $M = 6$ coherent branches track the collapse, the $t = 2\pi$ cat state, and the $t = 4\pi$ revival. Minimum fidelity is $\min F(t) = 0.99949$ (vs. $\min F = 0.00396$ at $M = 1$), with GL4 energy drift $7.38\times 10^{-10}$. In the Bose–Hubbard dimer, $M = 4$ squeezed branches reach $\min F = 0.90694$ with symplectic purity defect $5.55\times 10^{-16}$. At $M = 8$, coherent branches reach $\min F = 0.93701$.
- **Scope & limits:** Regularization at $\lambda_{\mathrm{reg}} = 10^{-6}$ prevents singular metric inversions when branches coalesce. This adds a small long-time phase bias in the dimer that shrinks as $M$ grows. Full reproductions of bosonic phase-space qubits and open-system Lindblad VMG appear on [Bourassa et al. (2103.05530)](bourassa_2021_bosonic.md) and [Tosca et al. (2507.14076)](tosca_2025_vmg.md).

</div>
</div>
