# Light in driven, lossy cavities { #variational-multi-gaussian-phase-space-bosonic-dynamics-arxiv250714076 }

<!-- illustration: cavity -->

For a driven, lossy cavity, GaussianX evolves a sum of Gaussians in phase space. Fig. 3(c) shows how the photon parity error falls as the sum grows.

<div class="bench-meta" markdown="1">
<span class="scope">Smaller lattices</span> The 2D calculations use sides of 2–4 sites. The paper uses 5–12. Figure 4 also uses a smaller basis.

<details markdown="1">
<summary>Tosca et al. (2025) · Method and code</summary>

**Paper:** J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational multi-Gaussian phase-space bosonic dynamics via automatic differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).

**gaussianx modules:** `gaussianx.gaussian.wigner` (`WignerPhaseSpace`, `WignerGaussianPair`, `wigner_expectation_n`, `wigner_expectation_parity`, `wigner_two_mode_coherence`, `wigner_eval_1mode`, `wigner_lindblad_rhs`), `gaussianx.vqs.wigner_sum` (`WignerGaussianSum`), `gaussianx.models.wigner_vmg` (`KerrLatticeSpec`, `evolve_wigner_vmg`, `exact_kerr_1mode_ed`, `fock_wigner_1mode`) · **Benchmark script:** [reproduce_2507_14076.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_boson/reproduce_2507_14076.py)

**Compute:** Single CPU workstation (float64, 4 CPU threads) · local Wigner VMG AD-TDVP across 1-mode Kerr cats, 3-mode nonlocal ring ($N_G = 12$ + 286-dim Fock ED), and 2D Bose–Hubbard $L = 2, 3, 4$ ($M \le 16, N_G = 8$) · pass `--cluster` on GPU for $L = 5\text{–}12$ ($M \le 144, N_G = 16$) and $N_G = 128$.

The Wigner phase-space Lindblad AD-TDVP solver covers all six numerical figures in [arXiv:2507.14076](https://arxiv.org/abs/2507.14076) using `gaussianx.gaussian.wigner`, `gaussianx.vqs.WignerGaussianSum` and `gaussianx.models.wigner_vmg`.

The solver computes the Gaussian geometric tensor $T$ and Lindblad force vector $\mathbf{V}$ analytically from parity-even Gaussian pairs with complex centers, without Fock truncation or Monte Carlo sampling. Trace-retracted RK4 supports block-diagonal squeezed covariances (`cov_kind="squeezed_cartesian"`) and full multimode Cholesky covariances (`cov_kind="cholesky"`).

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic of the Wigner-space Variational Multi-Gaussian (VMG) ansatz and Dirac–Frenkel AD-TDVP workflow | Schematic (excluded) |
    | Fig. 2 | Single-mode Kerr parametric oscillator Wigner function at $\eta t = 5$ ($U/\eta = 1, G/\eta = 3+3i, \gamma = 0$): exact ED vs. VMG ($N_G = 32$) and $\lvert \Delta W\rvert$ | Compared |
    | Fig. 3 | Single-mode dissipative Kerr dynamics ($U/\gamma = 0.2, \Delta/\gamma = 0.1, \eta = 0, G/\gamma = 0.3+0.3i$): $\langle \hat{n} \rangle(t)$, $\langle \hat{\Pi} \rangle(t)$, and exponential parity error vs. $N_G$ | Compared |
    | Fig. 4 | Three-mode Kerr ring with nonlocal dissipation $\hat{\Gamma}_\kappa = \sqrt{\kappa}(\hat{a}_j + \hat{a}_{j+1})$ ($U/\gamma = 10, \eta/\gamma = 1, \kappa/\gamma \in \{2, 4, 8\}$): steady-state $N$ and $g^{(1)}_{1,2}$ | <span class="scope">Partial · 12 vs 128 Gaussians</span> |
    | Fig. 5 | Schematic of the 2D $12\times 12$ periodic driven-dissipative Bose–Hubbard lattice | Schematic (excluded) |
    | Fig. 6 | 2D driven-dissipative Bose–Hubbard steady-state global parity $\langle \hat{\Pi} \rangle_{\mathrm{ss}}(G/\gamma)$ and 2D quantum Ising finite-size scaling ($\beta = 0.3264, \nu = 0.6300$) | <span class="scope">Partial · L = 2–4 vs 5–12</span> |
    | Fig. 7 | Relaxation dynamics of mean boson number $n(t)$ from displaced initial state $W_{\mathrm{init},1}$ showing critical slowing down across $G/G_c$ | <span class="scope">Partial · 3 × 3 vs 12 × 12</span> |
    | Fig. 8 | Critical parity relaxation $\ln\lvert \langle\hat{\Pi}(t)\rangle - \langle\hat{\Pi}\rangle_{\mathrm{ss}}\rvert$, asymptotic decay rate (Liouvillian gap) $\lambda(G, L)$, and dynamical scaling $\lambda L^z$ ($z = 2.0235$) | <span class="scope">Partial · L = 2–4 vs 5–12</span> |



!!! danger "Published Erratum"
    - **Items:** arXiv:2507.14076 Fig. 3 horizontal axis; Appendix B phase-space Lindbladian equations ($\mathcal{L}_\eta W$, $\mathcal{L}_\kappa W$ Eq. (B13), and Eq. (B2) sum limit); Appendix D $W_{\mathrm{init},1}$ displacement amplitude vs. Fig. 7.
    - **Observation:**
      1. **Fig. 3 ($100\times$ abscissa scaling error):** At the caption parameters ($U/\gamma = 0.2, \Delta/\gamma = 0.1, \eta = 0, G/\gamma = 0.3 + 0.3i$), exact Fock Lindblad evolution (`n_cutoff = 45`) and VMG match the published steady state ($n_{\mathrm{ss}} = 0.59664$, $\langle\hat{\Pi}\rangle_{\mathrm{ss}} = 0.62188$). They also match every plotted marker: `n = 0.100, 0.248, 0.369, 0.453, 0.506` and `P = 0.955, 0.857, 0.778, 0.723, 0.686` at $\gamma t = 1, 2, 3, 4, 5$, relaxing by $\gamma t \approx 15\text{–}50$. Published Fig. 3 prints horizontal ticks from `0.00` to `0.50`, an exact **$100\times$ abscissa scaling error** relative to physical $\gamma t \in [0, 50]$.
      2. **Appendix B ($\mathcal{L}_\eta W$ and $\mathcal{L}_\kappa W$ typos):** In `3rd_revision_main.tex`, the two-boson loss term $\mathcal{L}_\eta W$ factors $\frac{\eta}{2}$ outside the bracket while repeating $\eta$ inside (`+ 2\eta`, `+\eta`, `+\frac{\eta}{2}`, `+\frac{\eta}{8}`). It also prints the mixed third derivative as $q_j\partial_{p_j}(\partial_{p_j}^2 W)$ instead of $q_j\partial_{q_j}(\partial_{p_j}^2 W)$. In Eq. (`eq:non-localL`) for $\mathcal{L}_\kappa W$, the nonlocal cross sum runs only over $j = 1, 2$ (missing the periodic $(3,1)$ ring bond) and prints one-way drifts $p_j \partial_{p_{j+1}} + q_j \partial_{q_{j+1}}$. The symmetric form is $\frac{\kappa}{2}(p_j \partial_{p_{j+1}} + p_{j+1}\partial_{p_j} + q_j \partial_{q_{j+1}} + q_{j+1}\partial_{q_j} + \partial_{p_j}\partial_{p_{j+1}} + \partial_{q_j}\partial_{q_{j+1}})$. Equation (B2) also prints $\sum_{j=1}^{N_G}$ instead of $\sum_{j=1}^M$.
      3. **Appendix D ($W_{\mathrm{init},1}$ displacement vs. Fig. 7):** Appendix D sets $\alpha_i \in [0.13, 0.14]$ for $W_{\mathrm{init},1}$, which gives $n(0) = \frac{1}{2}(q^2 + p^2) \approx 0.018$. Published Fig. 7 starts instead at $n(0) \approx 0.61$ (corresponding to $|\alpha_i| \approx 0.78$).
    - **Verification:** Direct Bopp-operator expansion in `gaussianx.gaussian.wigner` matches exact Fock-space Lindblad ED to $10^{-15}$ on single-mode $\mathcal{L}_\eta$. On 2-mode nonlocal $\mathcal{L}_\kappa$, it matches to 7 significant digits ($N = 0.06193675$ vs. `0.06193688`, $g^{(1)}_{1,2} = -0.88213090$ vs. `-0.88213125`).
    - **Resolution:** `gaussianx` implements the exact Bopp-expanded $\mathcal{L}_\eta W$ and symmetric periodic-ring $\mathcal{L}_\kappa W$. Fig. 3 uses physical $\gamma t \in [0, 50]$ (noting the $100\times$ printed axis factor), and Fig. 7 calibrates $W_{\mathrm{init},1}$ to match the published $n(0) = 0.608$.

!!! warning "Reproducibility Protocol — Unstated Protocol"
    - **Item:** arXiv:2507.14076 Fig. 4 (3-mode Kerr ring with nonlocal dissipation $\hat{\Gamma}_\kappa = \sqrt{\kappa}(\hat{a}_j + \hat{a}_{j+1})$ at strong two-boson pumping $G/\gamma \in [12, 20]$).
    - **Observation:** Starting VMG from a symmetric vacuum perturbation ($W_{\mathrm{init},0}$) at $G/\gamma = 16, 20$ traps the dynamics for $\gamma t \gtrsim 5$. The state stays in the metastable ferromagnetic cat manifold $|{+}\,{+}\,{+}\rangle$ ($g^{(1)}_{1,2} \approx +0.75$) instead of reaching the frustrated antiferromagnetic steady state ($g^{(1)}_{1,2} \to -1/3$).
    - **Verification:** Instead, we start dense-Cholesky VMG (`cov_kind="cholesky"`, matching Appendix D) in a $C_3 \times \mathbb{Z}_2$-symmetric frustrated seed across the six sign-frustrated sectors $\{(\pm,\pm,\mp), (\pm,\mp,\pm), (\mp,\pm,\pm)\}$. It converges monotonically to 5 digits by $\gamma t = 2.0$. Trace stays exact (`tr = 1.000000`) across all $G/\gamma \in [1, 20]$ and $\kappa/\gamma \in \{2, 4, 8\}$.
    - **Resolution:** [reproduce_2507_14076.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_boson/reproduce_2507_14076.py) documents and applies this $C_3 \times \mathbb{Z}_2$-frustrated Cholesky initialization.

!!! info "Compute Scale"
    - **Item:** arXiv:2507.14076 Figs. 4, 6, 7, and 8. The published GPU runs used $N_G = 128$ and $10^3$-state Fock ED in Fig. 4, and $L \in \{5, 6, 8, 10, 12\}$ with $N_G = 16$ (up to $M = 144$ modes) in Figs. 6–8.
    - **Observation:** On local CPU, Fig. 4 uses dense-Cholesky VMG at $N_G = 12$ (6 parity-even pairs). For reference, it runs warm-started Hermitian-sparse Fock ED with total-boson cutoff $N_{\max} = 11$ ($D = 286$). That Fock cutoff converges for $G/\gamma \le 12$, but above $G = 12$ it underestimates $N$ and loses stability at $\kappa = 8$. Figs. 6–8 run 2D periodic lattices $L = 2, 3, 4$ ($M = 4, 9, 16$) at $N_G = 8$. On small lattices ($L \le 4$), the finite-size zero-momentum two-boson interaction $E_2(\mathbf{k}=0) = U/L^2$ shifts the effective instability upward relative to $L = 5\text{–}12$. As a result, $3\times 3$ relaxation in Fig. 7 stays below the asymptotic threshold, while $4\times 4$ in Fig. 8 captures the sharp drop in $\lambda(G)$ across $G_c \approx 1.0\gamma$.
    - **Resolution:** Pass `--cluster` to [reproduce_2507_14076.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_boson/reproduce_2507_14076.py) on GPU hardware to run $L = 5\text{–}12$ ($N_G = 16$) and the $N_G = 128$ nonlocal ring.

---

## Figure 2 — Single-Mode Kerr Parametric Oscillator Wigner Function ($\eta t = 5$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 2](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig2_wigner.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig2_wigner.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 2](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig2_wigner.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig2_wigner.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 2):** (a) Wigner function at time $t = 5/\eta$ obtained via exact diagonalization techniques (specifically via Fock base expansion with bosonic cutoff $\Lambda_{\mathrm{b}} = 100$) for the single-mode dissipative Kerr parametric oscillator. The non-unitary dynamics is governed by the Hamiltonian described by Eq. (5) (boson-boson interaction with two-boson driving) and by two-boson loss rate $\eta$. Initial state for Fock evolution: vacuum state. Initial state for VMG is a small perturbation of the vacuum: $W_{\mathrm{init}, 0}$ (for further details see App. D). (b) Wigner function at the same time computed using the Variational Multi-Gaussian (VMG) ansatz with $32$ complex Gaussians. (c) Absolute value of the difference between the exact and the variational Wigner functions, highlighting the remarkable accuracy of the VMG ansatz, which, unlike the exact integration approach, is scalable to systems with many modes. Other parameters: boson-boson interaction $U/\eta = 1$, single-boson loss-rate $\gamma = 0$, detuning $\Delta = 0$ and two-boson driving complex amplitude $G/\eta = 3 + 3i$.

**gaussianx reproduction:** We compare exact Fock Lindblad integration (`exact_kerr_1mode_ed`, $\Lambda_b = 100$) against `evolve_wigner_vmg` with $N_G = 32$ complex Gaussians (`16` parity-even pairs) at $\eta t = 5$. The cat-state interference fringes match ($\min W_{\mathrm{ED}} = -0.21496$ vs. $\min W_{\mathrm{VMG}} = -0.21483$), as do the mean occupation ($n_{\mathrm{ED}}(5) = 2.98516$ vs. $n_{\mathrm{VMG}}(5) = 2.98518$) and parity ($\langle\hat{\Pi}\rangle_{\mathrm{VMG}} = 0.99939$). The pointwise maximum error is $\max_{q,p}|W_{\mathrm{VMG}} - W_{\mathrm{ED}}| = 1.96 \times 10^{-4}$ across $q, p \in [-4, 4]$.

</div>
</div>

---

## Figure 3 — Single-Mode Observable Dynamics and Exponential $N_G$ Convergence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 3](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig3_obs.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig3_obs.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 3](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig3_obs.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig3_obs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 3):** Dynamics of observables for the same open quantum system as in Fig. 2, but with a different set of illustrative parameters. (a) Time evolution of the boson occupation number. The exact solution (solid red line) is compared to the VMG result (solid blue with marker) obtained with 12 complex Gaussians. (b) Same as in (a), but for the parity expectation value. (c) Relative error (in log scale) of the dynamics of the parity expectation value. This relative error decreases *exponentially* with the number of Gaussians used in the VMG ansatz. Parameters: $U/\gamma = 0.2$, $\Delta/\gamma = 0.1$, $\eta = 0$, $G/\gamma = 0.3 + 0.3i$.

**gaussianx reproduction:** We compare exact Fock ED (`n_cutoff = 45`) against VMG ($N_G = 6, 12, 24$) over physical $\gamma t \in [0, 50]$, correcting the $100\times$ printed abscissa scale (`0..0.5`) noted above. Steady-state observables agree to 5+ digits ($n_{\mathrm{ss}} = 0.59664$, $\langle\hat{\Pi}\rangle_{\mathrm{ss}} = 0.62188$ at $N_G = 24$). The steady-state parity relative error drops exponentially over four decades: from $7.31 \times 10^{-3}$ ($N_G = 6$) to $2.73 \times 10^{-4}$ ($N_G = 12$) and $4.20 \times 10^{-7}$ ($N_G = 24$).

</div>
</div>

---

## Figure 4 — Three-Mode Nonlocal Dissipative Kerr Ring ($N$ and $g^{(1)}_{1,2}$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 4](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig4_nonlocal.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig4_nonlocal.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 12 vs 128 Gaussians</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 4](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig4_nonlocal.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig4_nonlocal.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 4):** (a) Steady-state boson number $N$ and (b) two-point correlation function $g^{(1)}_{1,2}$ for a system composed of three quantum parametric Kerr oscillators coupled dissipatively via non-local quantum jump operators (see inset of panel (a)). The solid lines with circular markers represent results obtained via exact diagonalization, while the triangular markers show the results from the variational phase-space approach ($N_G = 128$). Different colors correspond to different values of the non-local loss rate $\kappa$. Exact diagonalization was performed using a Fock state basis with a cutoff of $10$ bosons per site. Parameters in the simulations were $\eta/\gamma = 1$ and $U/\gamma = 10$.

**gaussianx reproduction:** We compare dense-Cholesky VMG (`cov_kind="cholesky"`, $N_G = 12$, $C_3 \times \mathbb{Z}_2$-frustrated seed) against warm-started Hermitian-sparse Fock ED ($N_{\max} = 11$, plotted on its converged range $G/\gamma \le 12$). VMG tracks the published curves across all $G/\gamma \in [1, 20]$ and $\kappa/\gamma \in \{2, 4, 8\}$. For $\kappa/\gamma = 2$, $N = 0.0175 \to 1.9441$ and $g^{(1)}_{1,2} = -0.4055 \to -0.3409$. For $\kappa/\gamma = 4$, $N = 0.0152 \to 1.8785$ and $g^{(1)}_{1,2} = -0.4346 \to -0.3545$. For $\kappa/\gamma = 8$, $N = 0.0090 \to 1.6950$ and $g^{(1)}_{1,2} = -0.4454 \to -0.3909$. All three curves approach the frustrated geometric limit $g^{(1)}_{1,2} \to -1/3$ at high pumping.

</div>
</div>

---

## Figure 6 — 2D Driven-Dissipative Bose–Hubbard Steady-State Parity and Finite-Size Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 6](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig6_parity.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig6_parity.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · L = 2–4 vs 5–12</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 6](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig6_parity.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig6_parity.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 6):** (a) Comparison between the steady-state expectation value of the global parity operator obtained using both the Corner Space Renormalization method (CSR) and our variational approach with a Variational Multi-Gaussian (VMG) ansatz, employing $N_G = 16$ Gaussians for a 2D driven-dissipative Bose–Hubbard lattice Eq. (11). (b) Steady-state parity expectation values computed with our variational approach ($N_G = 16$) for increasing values of $L$, where $L \times L$ is the number of lattice sites. The parity is plotted as a function of the driving amplitude $G/\gamma$. In the inset, the critical pump amplitude $G_c$ (dashed vertical line) is estimated to be at $G_c \simeq 1.0 \gamma$. (c) Rescaled steady-state expectation values of the parity operator as a function of the rescaled pump amplitude. The critical exponents $\beta$ and $\nu$ employed are those of the 2D quantum Ising model in a transverse field: $\beta = 0.32641871$, $\nu = 0.62997097$. The critical value of the two-boson pump amplitude is $G_c \approx 1.0 \gamma$. Parameters: $\Delta/\gamma = -20.0$, $\eta/\gamma = 1.0$, $U/\gamma = 40.0$, and $J/\gamma = 20.0$.

**gaussianx reproduction:** We simulate periodic 2D driven-dissipative Bose–Hubbard lattices at $L = 2, 3, 4$ ($N_G = 8$, local CPU; `--cluster` runs $L = 5\text{–}12, N_G = 16$). Global steady-state parity drops monotonically with driving amplitude and steepens with lattice size: $\langle\hat{\Pi}\rangle_{\mathrm{ss}}(G = 1.5\gamma) = 0.9582, 0.8355, 0.6695$ for $L = 2, 3, 4$. The rescaled curves $\langle\hat{\Pi}\rangle_{\mathrm{ss}} L^{\beta/\nu}$ for $L = 3$ and $L = 4$ cross near $G/\gamma \approx 1.1\text{–}1.2$. This approaches the thermodynamic $G_c \simeq 1.0\gamma$ from above due to the finite-size shift $E_2(\mathbf{k}=0) = U/L^2$.

</div>
</div>

---

## Figure 7 — Critical Slowing Down of Boson Number Relaxation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 7](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig7_dyn.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig7_dyn.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 3 × 3 vs 12 × 12</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 7](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig7_dyn.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig7_dyn.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 7):** Time evolution of the average boson number $n$ for a $12 \times 12$ Bose–Hubbard lattice. As the drive amplitude $G$ increases, the relaxation dynamics becomes significantly slower. Same parameters of the Liouvillian $\mathcal{L}$ as in Fig. 6. Here the initial state is chosen away from the bosonic vacuum, as described in detail in Appendix D, where this choice for the initial state is deemed as $W_{\mathrm{init},1}$.

**gaussianx reproduction:** We track per-site boson occupation $n(t)$ from the displaced initial state $W_{\mathrm{init},1}$ ($n(0) = 0.608$, matching the published start). Runs use a $3\times 3$ periodic lattice on local CPU ($N_G = 8$; `--cluster` runs $12\times 12$). The main plot covers $\gamma t \in [0, 10]$ and the inset zooms into $\gamma t \in [2.5, 10]$. Raising $G/\gamma$ from $0.1$ to $1.1$ increases the steady-state density ($n(\gamma t = 10) = 6.53 \times 10^{-5} \to 1.12 \times 10^{-2}$) and slows late-time decay.

</div>
</div>

---

## Figure 8 — Asymptotic Parity Decay Rate (Liouvillian Gap) and Dynamical Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2507.14076 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2507.14076 Fig. 8](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig8_gap.webp)](../../assets/benchmarks/tosca_2025_vmg/orig_2507_fig8_gap.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · L = 2–4 vs 5–12</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2507.14076 Fig. 8](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig8_gap.webp)](../../assets/benchmarks/tosca_2025_vmg/repro_2507_fig8_gap.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2507.14076 Fig. 8):** (a) Illustrative example of the temporal dynamics of the parity operator expectation value, shown on a log scale, at the critical driving amplitude $G = G_c \sim 1.0\,\gamma$ for different lattice sizes (see legend in panel b). (b) Asymptotic decay rate $\lambda$ toward the steady state as a function of the driving amplitude $G$, shown for different lattice sizes $L \times L$. (c) Finite-size scaling analysis revealing dynamical critical behavior consistent with the 2D quantum Ising universality class, with critical exponent $z = 2.0235$. By rescaling the shifted two-boson driving amplitude $(G - G_c)/\gamma$ with the rescaled lattice side length $L^{1/\nu}$, the rescaled decay rates $\lambda L^z$ collapse onto a single universal curve for all considered system sizes. Same parameters as in Fig. 6.

**gaussianx reproduction:** For $L = 2, 3, 4$ ($N_G = 8$), panel (a) shows log-scale parity relaxation at $G = 1.0\gamma$, and panel (b) shows the extracted decay rate $\lambda(G, L)$. Panel (c) plots the dynamical scaling $\lambda L^z$ vs. $[(G - G_c)/\gamma] L^{1/\nu}$ with $z = 2.0235, \nu = 0.6300$. Even at $L = 4$, `evolve_wigner_vmg` reproduces the pre-critical peak ($\lambda = 1.227\gamma$ at $G = 0.85\gamma$) and the sharp Liouvillian-gap drop across $G_c = 1.0\gamma$ ($\lambda = 0.870\gamma \to 0.747\gamma \to 0.582\gamma$ at $G/\gamma = 1.0, 1.1, 1.5$). At $L = 2$, $\lambda$ stays flat near the single-body loss floor $\lambda \approx 1.0\gamma$.

</div>
</div>
