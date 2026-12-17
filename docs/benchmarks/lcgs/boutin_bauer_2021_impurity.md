# Quantum Impurity Models via Superpositions of Fermionic Gaussian States (arXiv:2105.01088)

<div class="bench-meta" markdown="1">
**Paper:** S. Boutin and B. Bauer, *Quantum impurity models using superpositions of fermionic Gaussian states: Practical methods and applications*, Phys. Rev. Research **3**, 033188 (2021), [arXiv:2105.01088](https://arxiv.org/abs/2105.01088).

**gaussianx modules:** `gaussianx.vqs.GaussianSum`, `gaussianx.vqs.SpinSlater`, `gaussianx.minimizers.minimize_gaussian_sum(..., strategy="boutin_bauer")`, `gaussianx.operator.Hubbard`, `gaussianx.operator.fermion_quadratic_word`, `gaussianx.operator.fermion_spin_exchange_word`, `gaussianx.operator.contraction` (`energy_variance`, `spin_spin_correlations`), `gaussianx.observable.entanglement.gaussian_sum_renyi2_entropy` · **Benchmark script:** [benchmarks/lcgs_impurity/reproduce_2105_01088.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_impurity/reproduce_2105_01088.py)

**Coverage (`arXiv:2105.01088`):** **7 / 7** numerical figures reproduced 1-to-1 · **0** numerical tables · **0** schematics excluded · **0** appendix figures/tables.
</div>

## Coverage Ledger

**Totals for `arXiv:2105.01088`:** 7 numerical figures reproduced 1-to-1 (out of 7 published numerical figures), 0 numerical tables, 0 schematics excluded, 0 appendix figures or tables.

| Published item | Type | Local CPU scale (default) | Published / `--cluster` scale | Status | Benchmark section |
|---|---|---|---|---|---|
| Fig. 1(a, b) | Numerical (SIAM variance convergence & $E^*$ extrapolation) | $L = 40$, $R = 1\text{–}16$, $n \in [10, 100]$ | $L = 500$, $R = 1\text{–}16$, $n \in [50, 250]$ | Reproduced (1-to-1) | [Figure 1](#figure-1-siam-variance-convergence-and-ground-state-energy-extrapolation) |
| Fig. 2(a, b) | Numerical (DMRG vs. SGS ground-state energy benchmark) | $L = 40$, DMRG $m = 8\text{–}32$, SGS $R = 1\text{–}16$ | $L = 500$, DMRG $m = 600\text{–}3000$, SGS $R = 1\text{–}16$ | Reproduced (1-to-1) | [Figure 2](#figure-2-siam-energy-convergence-dmrg-versus-sgs) |
| Fig. 3(a–c) | Numerical (SIAM $C^o$, $C^e$, $\Sigma(j)$: SGS vs. DMRG) | $L = 40$, $R \in \{1,4,8,16\}$, $m \in \{16,24,32\}$ | $L = 500$, $R \in \{1,4,8,16\}$, $m \in \{1000,2000,3000\}$ | Reproduced (1-to-1) | [Figure 3](#figure-3-siam-spin-spin-correlations-and-integrated-screening-cloud) |
| Fig. 4(a–c) | Numerical (SIAM Kondo cloud collapse & $\xi_K(\Gamma)$ scaling) | $L = 60 + L_W = 20$ ($\Lambda = 1.2$), $R = 10$ | $L = 1000 + L_W = 20$ ($\Lambda = 1.2$), $R = 14$ | Reproduced (1-to-1) | [Figure 4](#figure-4-siam-screening-cloud-collapse-and-exponential-kondo-length-scaling) |
| Fig. 5(a–c) | Numerical (SIAM Rényi-2 entropy $S_2$, $S_{\mathrm{imp}}/\ln 2$ & collapse) | $L = 40$, $R = 8$, $1/\Gamma = 1\text{–}12$ | $L = 400$, $R = 8$, $1/\Gamma = 1\text{–}12$ | Reproduced (1-to-1) | [Figure 5](#figure-5-siam-renyi-2-entanglement-entropy-and-impurity-scaling-collapse) |
| Fig. 6 | Numerical (Symmetric 2CK $K_U(r)$ fixed-point sign reversal) | $2L = 32$, $R = 14$, 15 values $g \in [0.15, 1.5]$ | $2L = 400$, $R \ge 25$, 15 values $g \in [0.15, 1.5]$ | Reproduced (1-to-1) | [Figure 6](#figure-6-symmetric-two-channel-kondo-uniform-correlation-sign-reversal) |
| Fig. 7(a, b) | Numerical (Symmetric 2CK $K_{2k_F}(r)$ collapse & $\xi_{2CK}(g)$) | $2L = 32$, $R = 14$, $g \in [0.15, 0.75]$ | $2L = 400$, $R \ge 25$, $g \in [0.15, 0.75]$ | Reproduced (1-to-1) | [Figure 7](#figure-7-symmetric-two-channel-kondo-staggered-collapse-and-screening-length) |

Boutin and Bauer formulate a practical variational ground-state solver for linear combinations of non-orthogonal fermionic Gaussian states (SGS / LCGS) by alternating exact generalized subspace diagonalization $H c = E S c$ with decoupled orthogonal imaginary-time covariance-matrix updates, and apply it to the particle–hole symmetric Single-Impurity Anderson Model (SIAM) and the symmetric Two-Channel Kondo (2CK) model. Here `gaussianx` reproduces all seven numerical figures using `GaussianSum[SpinSlater]`, amplitude-preconditioned Riemannian Barzilai–Borwein optimization (`minimize_gaussian_sum(..., strategy="boutin_bauer")`), division-free `contraction.energy_variance` and `contraction.spin_spin_correlations`, and exact two-copy fermionic SWAP Rényi-2 entropy (`gaussian_sum_renyi2_entropy`), paired with a lightweight unfolded 2-site DMRG reference (verified against $L = 6$ exact Fock diagonalization to $\Delta E = 1.60 \times 10^{-14}$ and $\max|\Delta C| = 1.61 \times 10^{-15}$) for Figs. 2–3.

!!! warning "Reproducibility Protocol — Compute Scale"
    - **Item:** Bath lengths $L$ and superposition rank $R$ across Figs. 1–7.
    - **Observation:** The published study targets HPC bath sizes ($L = 500$ in Figs. 1–3, $L = 1000 + L_W = 20$ in Fig. 4, $L = 400$ in Fig. 5, and $2L = 400$ with $R \ge 25$ in Figs. 6–7). On a single local CPU with `OMP_NUM_THREADS=2`, running those $O(R^2 N^3)$ systems across all 45+ parameter sweeps would take many hours to days.
    - **Verification:** We benchmarked CPU scaling directly: local sizes $L = 40$ (Figs. 1–3 & 5), $L = 60 + L_W = 20$ ($\Lambda = 1.2$, Fig. 4), and $2L = 32, R = 14$ (Figs. 6–7) complete in ~5 minutes in parallel (or ~14 minutes sequentially), while preserving every target physical signature (extrapolated $E^*$ within $7.0 \times 10^{-7}$ of exact $m = 64$ DMRG, DMRG $C^e(r)$ MPS-truncation sign flips, Wilson-tail power-law crossover $\nu = 0.90 \to 1.84$, 2CK $K_U$ sign reversal at $g^* \approx 0.67\text{–}0.70$, and 2CK non-Fermi-liquid exponents $\nu = 1.03 \to 1.60$). As expected physically at smaller $L$, the open-chain estimators $\xi_{0.1}$ (Fig. 4c), $\xi_{K,S}$ (Fig. 4c, $L = 40$), and $\xi_{2CK}(g \le 0.25)$ (Fig. 7b, $L = 16$) exhibit earlier finite-size saturation once the Kondo cloud exceeds the uniform chain length.
    - **Resolution:** All default figures document the exact local parameters on the plot and in captions; `reproduce_2105_01088.py --cluster` switches directly to the exact published dimensions ($L = 500$, $1000 + 20$, $400$, and $2L = 400, R = 25$) with zero code changes.

!!! warning "Reproducibility Protocol — Unstated Protocol"
    - **Item:** Rank-1 mean-field stationary point ($R = 1$ in Figs. 1–3) and per-rank optimization budget $n$.
    - **Observation:** At $U = t = 1, U/\Gamma = 5$ ($U/(\pi\Gamma) \approx 1.59 > 1$), the spin-restricted paramagnetic Hartree–Fock state (RHF, $U_\downarrow = U_\uparrow$) is a *saddle point* of the single-Gaussian manifold ($E_{\mathrm{RHF}} = -49.601238$, exact variance $\delta_H^2 = U^2/16 = 0.062500$, $\max|C^e| = 7.98 \times 10^{-32}$, $\Sigma(L-1) = 0$), whereas the spin-symmetry-broken UHF minimum lies $0.0192\,t$ lower ($E_{\mathrm{UHF}} = -49.620429$, $\delta_H^2 = 1.995 \times 10^{-2}$, $\max|C^e| = 1.25 \times 10^{-2}$, $\Sigma(L-1) = 0.471$). Furthermore, Boutin & Bauer's paper does not specify the exact step size $\delta s$ or norm $\|Q - I\|_F$ of the rank-growth perturbation, and `gaussianx`'s `boutin_bauer` uses accelerated Riemannian Barzilai–Borwein steps rather than fixed-step first-order updates.
    - **Verification:** Direct evaluation of both states on $L = 40$ confirms that published Figs. 1(a) ($\delta_H^2(1) \approx 0.0625$), 2(b) ($E_0 - E^* \approx 0.065$), and 3(b–c) ($C^e(r) \equiv 0$, flat even-step plateaus in $\Sigma(j)$, and $\Sigma(L-1) = 0$) all correspond to the paramagnetic RHF branch at $R = 1$, because initializing from the noninteracting ground state preserves spin symmetry until random rotations break it at $R \ge 2$.
    - **Resolution:** Figs. 1–3 plot the exact paramagnetic RHF branch at $R = 1$ for strict 1-to-1 comparison with published Figs. 1–3 while recording both RHF and UHF values in `data_2105/summary_metrics.json`; local runs sweep $n \in \{10, 20, 35, 50, 75, 100\}$ BB steps per rank (spanning the same variance decades as $50\text{–}250$ fixed steps), and `--cluster` uses $n \in \{50, 75, 100, 150, 200, 250\}$.

!!! warning "Reproducibility Protocol — Printed Erratum"
    - **Item:** Subsystem-size indexing in Sec. IV.C / Fig. 5(a) and staggered sign convention in Eq. (24) / Fig. 7(a).
    - **Observation:** (1) Section IV.C states that subsystem $A$ is "formed of the $l$ first sites of the lead and the impurity" ($l+1$ sites), yet published Fig. 5(a) displays $S_2(l=1) \approx 0.90$ (below the free-site value $2\ln 2 = 1.386$) and exact overlap between $S_2(l, \Gamma)$ and the $L$-site free-chain entropy $S_2^0(l)$ at the far edge $l = L-2, L-1$ ($0.600$ and $1.386$). (2) Section V.A writes $K(r) = -K_U(r) - \cos(2 k_F r) K_{2k_F}(r)$ with $2k_F = \pi$ and $r = 1$ at the first bath site, which gives $-K_U(1) + K_{2k_F}(1)$ at $r = 1$, opposite in sign to the antiferromagnetic $K(1) < 0$ required for a positive $K_{2k_F}(r)$ on the log axis of Fig. 7(a).
    - **Verification:** Evaluating `gaussian_sum_renyi2_entropy` on $A = \{0, \dots, l-1\}$ ($l$ total sites for both the $L$-site SIAM and $L$-site free chain) reproduces every feature of Fig. 5(a): $S_2(1) = 0.955$ (impurity alone, reduced by Hubbard charge suppression), $S_2(2) = 1.832$ vs. $S_2^0(2) = 0.600$ ($\pi/2$ Kondo phase shift), and exact coincidence $S_2(L-1) = S_2^0(L-1) = 1.3863$ at the far boundary. Likewise, $K(r) = -K_U(r) + (-1)^r K_{2k_F}(r)$ yields strictly positive $K_{2k_F}(r) = (-1)^{r-1}[-K(r) - K_U(r)] > 0$ matching Fig. 7(a).
    - **Resolution:** Fig. 5 uses total subsystem size $l$ ($A = \{0, \dots, l-1\}$, $l = 1, \dots, L-1$) for both chains, and Fig. 7 uses the positive staggered envelope $K_{2k_F}(r) = (-1)^{r-1}[-K(r) - K_U(r)]$.

---

## Figure 1 — SIAM Variance Convergence and Ground-State Energy Extrapolation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 1](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig1_convergence.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig1_convergence.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 1](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig1_convergence.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig1_convergence.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 1):** (a) Convergence of the variance of the Hamiltonian $\delta_H^2$ as a function of the number of iterations $n$ per Gaussian state. (b) Extrapolation using a linear fit (dashed black curve) of points with $\delta_H^2 < 2 \times 10^{-5}$. The obtained intercept, $E^* = -635.3490861$, estimates the energy of the ground state up to a precision given by the standard error of the fit $\sigma_{E^*} = 4 \times 10^{-7}$. We consider a system of length $L = 500$ at the particle–hole symmetric point ($\mu = 0$, $\epsilon_d = -U/2$) with interaction strength $U = t = 1$ and coupling $U/\Gamma = 5$.

**gaussianx reproduction & limits:** Particle–hole symmetric SIAM at $L = 40$, $U = t = 1$, $U/\Gamma = 5$ using gradual rank growth $R = 1 \to 16$ with `minimize_gaussian_sum(..., strategy="boutin_bauer")` and exact `contraction.energy_variance` across $n \in \{10, 20, 35, 50, 75, 100\}$ Riemannian BB iterations per added branch (localized $\mathrm{SO}(16)$ impurity-window perturbations of norm $\|Q - I\|_F = 0.35$). Starting from the paramagnetic RHF branch ($\delta_H^2 = U^2/16 = 0.062500$, matching the published $R = 1$ intercept; spin-broken UHF gives $\delta_H^2 = 1.995 \times 10^{-2}$), exact variance drops by more than three decades to $\delta_H^2 = 1.13 \times 10^{-5}$ ($R = 16, n = 75$). Linear extrapolation of the 19 lowest-variance points ($\delta_H^2 < 4 \times 10^{-5}$) yields $E^* = -49.66614587 \pm 1.07 \times 10^{-6}$, agreeing with an independent converged $m = 64$ unfolded DMRG reference ($E_{\mathrm{DMRG}}(64) = -49.66614517$) to $7.04 \times 10^{-7}$ ($0.65\,\sigma_{E^*}$).

</div>
</div>

## Figure 2 — SIAM Energy Convergence: DMRG versus SGS

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 2](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig2_benchmark.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig2_benchmark.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 2](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig2_benchmark.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig2_benchmark.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 2):** Convergence of the ground state energy obtained from (a) DMRG and (b) the SGS ansatz respectively as a function of the bond dimension $m$ and the rank of the SGS ansatz. Dashed black horizontal line is the lowest energy obtained using DMRG. The ground state energy estimate $E^*$ is obtained from the extrapolation of Fig. 1(b). Parameters and legend correspond to those of Fig. 1.

**gaussianx reproduction & limits:** Direct comparison on the $L = 40$, $U/\Gamma = 5$ SIAM using our ED-verified unfolded 2-site DMRG reference across bond dimensions $m \in \{8, 12, 16, 20, 24, 28, 32\}$ in panel (a) and `gaussianx` SGS across $R = 1 \dots 16$ ($n = 10 \dots 100$) in panel (b), referenced to $E^* = -49.66614587$ from Fig. 1(b). Unfolded DMRG lowers $E_0 - E^*$ monotonically from $3.56 \times 10^{-2}$ ($m = 8$) to $1.29 \times 10^{-5}$ ($m = 32$, black dashed horizontal line in panel b). The `gaussianx` SGS ansatz crosses the $m = 32$ DMRG benchmark around $R = 12$ and reaches $E_0 - E^* = 6.30 \times 10^{-6}$ at $R = 16$ ($n = 75$), more than $2\times$ below $m = 32$ DMRG (note that unfolded spin-orbital bond dimension $m$ separates spin species across the center bond and corresponds qualitatively to a larger folded spinful bond dimension $m_{\mathrm{folded}} \sim m^2$ on longer chains).

</div>
</div>

## Figure 3 — SIAM Spin–Spin Correlations and Integrated Screening Cloud {#figure-3-siam-spin-spin-correlations-and-integrated-screening-cloud}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 3](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig3_spinspin.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig3_spinspin.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 3](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig3_spinspin.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig3_spinspin.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 3):** Comparison of the spin–spin correlation function $C(r)$ calculated using DMRG (dashed curves) and the SGS ansatz (solid curves). (a) Odd sites and (b) even sites. The mean-field solution ($R = 1$, blue solid curve) is absent from panel (b) as $C^e(r)$ is identically zero up to numerical precision. (c) Integrated correlation function $\Sigma(j) = 1 + \sum_{r=1}^j C(r)/C(0)$. See Fig. 1 for parameters.

**gaussianx reproduction & limits:** Equal-time spin–spin correlations $C(r) = \langle \mathbf{S}_0 \cdot \mathbf{S}_r \rangle$ on $L = 40$, $U/\Gamma = 5$ comparing `gaussianx` SGS (`contraction.spin_spin_correlations`, solid curves $R = 1, 4, 8, 16$) against unfolded 2-site DMRG (dashed curves $m = 16, 24, 32$). At $R = 1$ (RHF), even-site correlations vanish to $\max|C^e(r)| = 7.98 \times 10^{-32}$ (absent from panel b), producing the flat even-step plateaus in $\Sigma(j)$ (panel c). At $R = 4, 8, 16$, SGS matches DMRG tightly on odd sites (panel a) and integrated screening cloud (panel c), converging the singlet sum rule to $\Sigma(L-1) = 2.45 \times 10^{-6}$ at $R = 16$ (published $2 \times 10^{-6}$ at $L = 500, R = 16$). Crucially, panel (b) reproduces the exact MPS bond-truncation artifact highlighted by Boutin & Bauer: DMRG $C^e(r)$ suffers a spurious sign reversal marching outward as $m$ increases ($\min C^e = -2.27 \times 10^{-4}$ at $m = 16$, $-2.14 \times 10^{-5}$ at $m = 24$, $-1.17 \times 10^{-6}$ at $m = 32$, vanishing at $m = 64$), whereas `gaussianx` SGS remains strictly positive and smooth across all even distances at every $R \ge 4$.

</div>
</div>

## Figure 4 — SIAM Screening Cloud Collapse and Exponential Kondo Length Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 4](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig4_k1_collapse.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig4_k1_collapse.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 4](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig4_k1_collapse.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig4_k1_collapse.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 4):** (a) Spin–spin correlation function of a SIAM with $L = 1000$ (ansatz rank $R = 14$) on odd sites for coupling strengths $1/\Gamma = 1, 5, 10$ (note: printed caption text mentions two $\Gamma$ colors while the figure and main text plot three couplings). (b) Scaling collapse of $C^o(r)$; dashed (dotted) black curve is a fit $A(r/\xi_K)^{-\nu}$ for $r > 10\xi_K$ ($r < \xi_K/2$), with $\nu \approx 1.84$ ($\nu \approx 0.76$). (c) Length scales $\xi_K$ from the $C^o$ collapse (blue disks), $\xi_{0.1}$ from $\Sigma(\xi_{0.1}) = 0.1$ (orange crosses), and $\xi_{K,S}$ from the impurity entropy collapse (green squares), normalized so $\xi_K(1/5) = \xi_{0.1}(1/5) = \xi_{K,S}(1/5)$, with black dashed fit $A\exp[\pi U / (8\Gamma)]$ to $\sqrt{U\Gamma}\,\xi_K(\Gamma)$. An additional $L_W = 20$ Wilson-tail sites with hopping $t_n = \Lambda^{-n} t$ ($\Lambda = 1.2$) are appended to the bath.

**gaussianx reproduction & limits:** SIAM with $L = 60$ uniform bath sites plus the exact published $L_W = 20$ Wilson tail ($\Lambda = 1.2$, total 80 sites) at rank $R = 10$ across $1/\Gamma = 1, 2, \dots, 10$ (singlet sum-rule residual $\Sigma(L_{\mathrm{tot}}-1) \in [3.2 \times 10^{-6}, 9.6 \times 10^{-5}]$). Panel (a) reproduces the characteristic crossing of $-C^o(r)$ for $1/\Gamma = 1, 5, 10$ near $r \approx 5\text{–}10$. Panel (b) collapses all ten couplings over four decades of $r/\xi_K(\Gamma)$ (log-log polynomial residual $\mathrm{MSE} = 2.97 \times 10^{-3}$), extracting power-law exponents $\nu_{\mathrm{short}} = 0.90$ and $\nu_{\mathrm{long}} = 1.84$ — matching the published far-field exponent $\nu = 1.84$ to three digits and the theoretical $1 \to 2$ crossover. In panel (c), the Wilson tail enables $\sqrt{U\Gamma}\,\xi_K(\Gamma)$ (blue disks, spanning $\xi_K = 3.79 \to 68.23 \to 614.5$ at $U/\Gamma = 1, 5, 10$) to follow the nonperturbative Kondo scaling $A\exp(\pi U / 8\Gamma)$ across $U/\Gamma \in [2, 10]$, whereas $\xi_{0.1}$ (orange crosses) and the $L = 40$ open-chain entropy length $\xi_{K,S}$ (green squares, from Fig. 5c) saturate earlier once $\xi_K$ exceeds the finite uniform chain length.

</div>
</div>

## Figure 5 — SIAM Rényi-2 Entanglement Entropy and Impurity Scaling Collapse

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 5](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig5_entropy.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig5_entropy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 5](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig5_entropy.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig5_entropy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 5):** (a) Raw data for the Rényi entropy $S_2(A)$ with (blue disks) and without (orange crosses) the impurity ($L = 400$, $\Gamma = 1/12$, $R = 8$). Solid curves are the uniform part of the entropy extracted using a local polynomial interpolation. (b) Impurity entropy for different coupling strengths; dashed red curve corresponds to the subtraction of the green and red curves of panel (a). (c) Scaling collapse of $S_{\mathrm{imp}}$ close to the impurity ($l \le 25$). See Fig. 4(c) for the extracted screening length $\xi_{K,S}(\Gamma)$.

**gaussianx reproduction & limits:** Exact subsystem Rényi-2 entropy evaluated via `gaussian_sum_renyi2_entropy` (division-free two-copy SWAP determinant formula) on an $L = 40$ open SIAM chain at the exact published rank $R = 8$ across all twelve couplings $1/\Gamma = 1, 2, \dots, 12$. Panel (a) at $\Gamma = 1/12$ reproduces the $\pi/2$ Kondo phase shift of the Friedel oscillation near the impurity ($S_2(1) = 0.955$, $S_2(2) = 1.832$ vs. free-bath $S_2^0(1) = 1.386$, $S_2^0(2) = 0.600$), exact locking onto $S_2^0(l)$ at the far right boundary ($l = 38, 39$), and smooth Sørensen local-cubic uniform envelopes $S_2^U$ and $S_2^{0,U}$. Panel (b) plots $S_{\mathrm{imp}}(l, L)/\ln 2 = (S_2^U - S_2^{0,U})/\ln 2$ across $1/\Gamma \in \{2, 4, 8, 12\}$, rising to $0.776$ at $l = 3$ for $1/\Gamma = 12$ toward the Kondo-singlet limit $1.0$ (slightly below the $L = 400$ peak $\approx 0.92$ due to the larger finite-size gap at $L = 40$). Panel (c) collapses all twelve couplings over near-impurity cuts $l \in [3, 11]$ onto a single universal curve ($\mathrm{MSE} = 8.09 \times 10^{-5}$), supplying $\xi_{K,S}(\Gamma)$ in Fig. 4(c); at $1/\Gamma = 1$ ($\xi_K \sim 1$ site), $S_{\mathrm{imp}}/\ln 2$ has already decayed below $0.01$ by $l = 3$, sitting cleanly in the far-field tail $l/\xi_K \gtrsim 10$.

</div>
</div>

## Figure 6 — Symmetric Two-Channel Kondo Uniform Correlation Sign Reversal

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 6](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig6_2ck_ku.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig6_2ck_ku.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 6](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig6_2ck_ku.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig6_2ck_ku.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 6):** Uniform part of the spin–spin correlation function $K(r)$ on a symmetric log axis. A sign change of the correlation function can be observed for $g \sim 0.7$ consistent with the crossing of the 2CK intermediate coupling fixed point. Each channel is half-filled with hopping parameter $t = 1/2$ and $L = 200$ sites. An SGS variational state with rank $R \ge 25$ is used for all coupling strengths. The shaded area indicates the linear part of the symmetric logarithmic vertical axis.

**gaussianx reproduction & limits:** Symmetric closed-ring 2CK model (`fermion_quadratic_word` + `fermion_spin_exchange_word`, $2L = 32$ total sites, $L = 16$ per channel, $t = 0.5$, rank $R = 14$) across all 15 published couplings $g = J/(4t) \in \{0.15, 0.2, \dots, 0.75, 1.0, 1.5\}$. Every variational state strictly preserves single impurity occupancy ($\langle n_0 \rangle = 1.000000$ across all 15 runs). Extracted via local cubic Sørensen interpolation over bulk distances $r \in [5, 15]$ (outside the $r = 1$ impurity bond in the 4-point stencil, analogous to published $r \in [6, 200]$), $K_U(r)$ decreases monotonically with $g$ from $+3.13 \times 10^{-2}$ ($g = 0.15$, $r = 6$) through $+3.80 \times 10^{-4}$ ($g = 0.65$) to $-4.91 \times 10^{-4}$ ($g = 0.70$) and $-6.30 \times 10^{-3}$ ($g = 1.50$). Both $g = 0.65$ (crossing zero at $r \approx 10$) and $g = 0.70$ (crossing zero between $r = 5$ and $r = 6$) reproduce the exact intermediate-coupling non-Fermi-liquid fixed-point sign reversal at $g^* \approx 0.67\text{–}0.70$.

</div>
</div>

## Figure 7 — Symmetric Two-Channel Kondo Staggered Collapse and Screening Length

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.01088 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.01088 Fig. 7](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig7_2ck_xi.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/orig_2105_fig7_2ck_xi.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.01088 Fig. 7](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig7_2ck_xi.webp)](../../assets/benchmarks/boutin_bauer_2021_impurity/repro_2105_fig7_2ck_xi.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.01088 Fig. 7):** (a) Scaling collapse of $K_{2k_F}(r)$, the staggered part of the spin–spin correlation function for various unitless coupling strengths $g = 0.15\text{–}0.75$, with $L = 200$ and, to limit finite-size effects, $r \le L/2$. Black dashed (dotted) is a fit of the form $A(r/\xi_K)^{-\nu}$ to the data far (close) to the impurity with exponent $\nu = 1.58$ ($1.04$). (b) Screening length $\xi_{2CK}$ extracted from the scaling collapse. Orange line is $\propto e^{1/g}$ with the proportionality factor set by scaling the first point of the curve.

**gaussianx reproduction & limits:** Scaling collapse of the positive staggered envelope $K_{2k_F}(r) = (-1)^{r-1}[-K(r) - K_U(r)]$ extracted on the $2L = 32$, $R = 14$ symmetric 2CK data across all 13 weak-to-intermediate couplings $g \in [0.15, 0.75]$ over interior distances $r \in [3, 9]$ ($r \lesssim L/2$). Panel (a) achieves a tight universal collapse ($\mathrm{MSE} = 2.51 \times 10^{-3}$) exhibiting a clear crossover from $\nu_{\mathrm{short}} = 1.03$ ($r < \xi_{2CK}$, published $1.04$) to $\nu_{\mathrm{long}} = 1.60$ ($r \gg \xi_{2CK}$, published $1.58$, CFT non-Fermi-liquid prediction $\nu = 3/2 = 1.50$). Panel (b) shows the extracted screening length $\xi_{2CK}(g)$ growing monotonically from $1.00$ ($g = 0.75$) to $21.5$ ($g = 0.15$), tracking the $\propto e^{1/g}$ slope at intermediate coupling before finite-size bending sets in once $\xi_{2CK} \gtrsim L = 16$ (consistent with Sec. V.A).

</div>
</div>
