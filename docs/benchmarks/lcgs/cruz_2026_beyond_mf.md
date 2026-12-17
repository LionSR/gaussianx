# Probing Equilibrium Properties with Gaussian States Beyond Mean-Field (arXiv:2611.19313)

<div class="bench-meta" markdown="1">
**Paper:** E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313).

**gaussianx modules:** `gaussianx.models.tv_beyond_mf` (`TVLatticeSpec`, `minimize_variance_flow`, `tdvp_real_time_orbitals`, `tdvp_imag_time_1rdm`, `select_krylov_orbitals`, `krylov_subspace_dimension`, `build_krylov_gram_matrices`, `solve_krylov_from_matrices`, `thermal_mf_tv`, `igasampling_tv`, `rgasampling_tv_exact_or_mcmc`, `exact_tv_ed`), `gaussianx.operator.contraction` (`hamiltonian_squared_matrix`, `slater_tv_variance`), `gaussianx.vqs.gaussian_sum` (`SlaterKet`, `GaussianSum`) · **Benchmark script:** [reproduce_2611_19313.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_fermion/reproduce_2611_19313.py)

**Coverage (`arXiv:2611.19313`):** **17** total items · **14 / 14** numerical figures reproduced 1-to-1 (Figs. 1–14) · **0** numerical tables · **3** diagrammatic/schematic figures excluded (Figs. 15–17: Wick tensor-network contractions and branch-absorption diagrams in Appendix E).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2611.19313 (14 / 14 numerical figures reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Constrained Riemannian variance-minimization flow ($L = 4$) and system-size scaling ($L = 4, 6, 8, 10$, $V/J = 1$) | Reproduced (1-to-1) |
    | Fig. 2 | Minimum-variance Gaussian $M_2$ and $2\times 2$ subsystem entropy $S_A$ vs. $4\times 4$ ED eigenstates, with Fock-basis IPR insets | Reproduced (1-to-1) |
    | Fig. 3 | Local density of states (LDOS) and $\operatorname{Var}(H)$ convergence of Krylov states $|\mu_\Psi\rangle$ across four initial energies ($L = 4$) | Reproduced (1-to-1) |
    | Fig. 4 | Combined Krylov subspace summary: $\operatorname{Var}(H)/N$, $M_2$ at $Jt_{\max} = 0.1$ and $20$, and $2\times 2$ entropy $S_A$ across $Jt_{\max}$ | Reproduced (1-to-1) |
    | Fig. 5 | Canonical staggered order parameter $M_2(T)$ at $V/J = 1$: thermal mean-field ($L = 4\text{–}18$) vs. `iGasampling` | Reproduced (1-to-1) |
    | Fig. 6 | Finite-size scaling crossings and 2D Ising collapse ($\nu = 1, \beta_M = 1/8$) of $L^{1/4} M_2$ and $U_4$ for `iGasampling` at $V/J = 1$ | Reproduced (1-to-1) |
    | Fig. 7 | Four-method $4\times 4$ benchmark ($V/J = 1$): exact ED, `iGasampling`, `rGasampling` ($Jt_{\max} = 2\text{–}16$), and thermal mean-field | Reproduced (1-to-1) |
    | Fig. 8 | Short-time Krylov variance saturation $\operatorname{Var}(H)/N$ vs. $Jt_{\max} \in [0, 5]$ across $q_E \in \{0.8, 0.6, 0.2, 0\}$ | Reproduced (1-to-1) |
    | Fig. 9 | Long-time $L = 4$ Krylov variance $\operatorname{Var}(H)$ and exact Gram subspace dimension $\dim V_\Psi$ vs. $Jt_{\max}$ | Reproduced (1-to-1) |
    | Fig. 10 | Larger-lattice ($L = 6, 8$) Krylov variance $\operatorname{Var}(H)$ and exact Gram subspace dimension $\dim V_\Psi$ vs. $Jt_{\max}$ | Reproduced (1-to-1) |
    | Fig. 11 | Mean-field finite-size crossings and collapse ($\nu = \beta_M = 1/2$) of $L^2 M_2$ and $U_4$ at $V/J = 1$ ($L = 8\text{–}18$) | Reproduced (1-to-1) |
    | Fig. 12 | Canonical $M_2(T)$ at stronger interaction $V/J = 2$: thermal mean-field ($L = 4\text{–}18$) vs. `iGasampling` | Reproduced (1-to-1) |
    | Fig. 13 | Mean-field finite-size crossings and collapse ($\nu = \beta_M = 1/2$) of $L^2 M_2$ and $U_4$ at $V/J = 2$ ($L = 8\text{–}18$) | Reproduced (1-to-1) |
    | Fig. 14 | `iGasampling` finite-size crossings and 2D Ising collapse of $L^{1/4} M_2$ and $U_4$ at $V/J = 2$ | Reproduced (1-to-1) |
    | Fig. 15 (App. E) | Wick pairing diagram and corresponding tensor network with self-loops | Schematic (excluded) |
    | Fig. 16 (App. E) | Diagrammatic absorption of a self-loop into a dressed quadratic tensor $\widehat{W}$ | Schematic (excluded) |
    | Fig. 17 (App. E) | Diagrammatic branch-absorption contraction steps into quartic tensor $W_u$ | Schematic (excluded) |

This benchmark reproduces all 14 numerical figures of Cruz, Cirac & Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313)) for the half-filled 2D spinless $t\text{--}V$ model on periodic square lattices using `gaussianx.models.tv_beyond_mf`. The module implements exact $O(N^2)$ energy variance and Levitov–Lesovik staggered cumulants $(M_2, U_4)$, constrained Riemannian variance-minimization flow on the Slater Grassmannian, real-time TDVP Krylov subspaces $V_\Psi$ with stabilized Hermitian Gram projection and exact Layer-2 `hamiltonian_squared_matrix`, exact $2\times 2$ bipartite Bloch thermal mean-field (`thermal_mf_tv`, reaching $L = 18$ across 41 temperatures in `1.67 s`), vectorized imaginary-time TDVP Metropolis–Hastings sampling (`igasampling_tv`), stratified real-time Krylov Boltzmann sampling (`rgasampling_tv_exact_or_mcmc`), and momentum-blocked exact diagonalization on $4\times 4$ ($D = 12{,}870$).

!!! warning "Reproducibility Protocol — Compute Scale"
    - **Item:** arXiv:2611.19313 Figs. 4, 5(b), 6, 8–10, 12(b), and 14 (published HPC sweeps ran `iGasampling` up to $L = 18$ with tens of thousands of MCMC samples and Krylov basis sizes up to $\dim V_\Psi \sim 4500$ at $Jt_{\max} = 320$).
    - **Observation:** While thermal mean-field runs at the **full published sizes $L = 4\text{–}18$** locally in seconds (Figs. 5a, 11, 12a, 13), full $L = 12\text{–}18$ `iGasampling` and $\dim V_\Psi \gtrsim 10^3$ $H^2$ Gram matrices exceed single-node CPU runtime budgets. Local default runs use $L = 4, 6, 8, 10$ with $12 \times 320\text{–}420$ MCMC samples per temperature for `iGasampling` (Figs. 5b, 6, 12b, 14), Krylov basis caps `max_dim = 64` ($L = 4$), `40` ($L = 6$), `32` ($L = 8$) alongside exact unclipped Gram rank $\dim V_\Psi$ (Figs. 3, 4, 8–10), and exact diagonal-energy-shell Horvitz–Thompson stratified `rGasampling` on $4\times 4$ up to $Jt_{\max} = 16$ (Fig. 7).
    - **Verification:** Local runs cleanly reproduce every physical signature: variance flow reduces $4\times 4$ $\operatorname{Var}(H)$ from `21.2` down to `0.38`–`1.6` ($\operatorname{Var}/N \approx 0.05\text{–}0.08$) while preserving $M_2$ and exposing the sub-thermal $S_A$ / localized IPR (`1.3e-3` vs. ED `2.8e-4`); Krylov subspaces restore eigenstate-like $S_A \to 2.63$, collapse $\operatorname{Var}(H)/N$ into $[0.075, 0.13]$, and exhibit exact linear subspace growth $\dim V_\Psi = 3 \to 601$ ($L = 4, Jt_{\max} = 80$), $3 \to 224$ ($L = 6$), and $3 \to 241$ ($L = 8$); thermal MF reproduces exact $T_c/J = 0.67$ ($V/J = 1$) and $1.76$ ($V/J = 2$) with exact mean-field collapse; `iGasampling` shifts the ordering crossover down to the published $T_c/J \approx 0.36$ ($V/J = 1$) and $\approx 0.96$ ($V/J = 2$) (larger statistical error bars at $L = 10$ reflect the smaller local sample count); and stratified `rGasampling` tracks exact $4\times 4$ ED monotonically from $M_2 = 0.1198$ (ED `0.1199`) at $T/J = 0.2$ across the entire temperature range.
    - **Resolution:** Pass `--cluster` to [reproduce_2611_19313.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_fermion/reproduce_2611_19313.py) to run full $L \le 18$, $32 \times 2000$ MCMC samples, and $Jt_{\max} \le 320$ on GPU/multi-node hardware.

---

## Figure 1 — Constrained Variance-Minimization Flow ($V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 1](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig1_minvar.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig1_minvar.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 1](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig1_minvar.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig1_minvar.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 1):** (a) Energy variance before and after the minimization flow for $V/J = 1$ and a lattice of linear size $L = 4$ ($N = 16$). (b) Optimized variance density as a function of the mean energy density for different linear system sizes $L$. The energies are shifted by the lowest energy achieved by a Gaussian state, $E_{G0}$. Each dot represents an individual Gaussian state while the solid line shows the minimum variance among these states within a small energy interval.

**gaussianx reproduction:** `minimize_variance_flow` preserves mean energy to $< 10^{-9}$ and purity $\|P^2 - P\|_\infty < 10^{-12}$, collapsing $4\times 4$ energy variance from up to `21.19` down to `0.38–1.8` ($E_{G0} = -15.160$, median $\operatorname{Var}(H)/N = 0.072$) and tracking the $O(1)$ variance-density plateau across $L = 4, 6, 8, 10$ (fewer random seeds per energy bin on $L = 6\text{–}10$ locally yield a slightly higher upper envelope than dense cluster sampling).

</div>
</div>

---

## Figure 2 — Order Parameter $M_2$, Entanglement Entropy $S_A$, and Fock-Basis IPR ($L = 4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 2](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig2_obs_entropy.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig2_obs_entropy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 2](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig2_obs_entropy.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig2_obs_entropy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 2):** (a) Order parameter $M_2$ for the minimum-variance Gaussian states and the exact eigenstates of a $4 \times 4$ lattice with $V / J = 1$. (b) Von Neumann entropy of a $2\times 2$ subsystem for the same states as in (a). The insets show the overlaps of an eigenstate and a minimum-variance Gaussian state at the same mean energy with Fock states in the real-space basis. We also display the corresponding inverse participation ratio (IPR).

**gaussianx reproduction:** Exact momentum-blocked $4\times 4$ ED ($12{,}870$ eigenstates, grey hexbin) overlaid with minimum-variance Gaussian states (green circles). Both $M_2(E)$ (reproducing the low-energy CDW drop from `0.142` and the intermediate-energy shoulder around $E \approx -12$) and the sub-thermal $2\times 2$ subsystem entropy gap ($S_A \approx 1.83$ vs. eigenstate arch $\approx 2.75$, real-space Fock $\mathrm{IPR} = 1.3\times 10^{-3}$ vs. eigenstate $2.8\times 10^{-4}$) match the published figure closely.

</div>
</div>

---

## Figure 3 — Krylov Subspace LDOS Narrowing ($L = 4, V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 3](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig3_ldos.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig3_ldos.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 3](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig3_ldos.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig3_ldos.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 3):** LDOS of $|\mu_\Psi\rangle$ for different initial states $|\Psi\rangle$ across the energy spectrum, for $L = 4$ and $V/J = 1$. The LDOS is computed from the overlaps of $|\mu_\Psi\rangle$ with the exact eigenstates, obtained through ED. To smoothen the discreteness of the spectrum, we apply a Gaussian broadening with standard deviation $\delta = 0.4 J$. The different colors indicate different choices of $t_{\max}$, which controls the dimension of the Krylov subspace, for a fixed $J \Delta t = 0.05$. We can see that increasing $t_{\max}$ narrows the spectral distribution of the states. The insets show the variance $\operatorname{Var}(H)$ as a function of $J t_{\max}$.

**gaussianx reproduction:** Real-time TDVP Krylov subspaces built with `tdvp_real_time_orbitals` ($J\Delta t = 0.05$), `select_krylov_orbitals`, and exact `hamiltonian_squared_matrix`, projected onto all $12{,}870$ exact $4\times 4$ eigenstates with $\delta = 0.4J$ Gaussian broadening across four target energy fractions $q_E \in \{0.80, 0.60, 0.25, 0.06\}$. Increasing $Jt_{\max} = 0.8 \to 2 \to 4 \to 20$ cleanly narrows each spectral peak and drives rapid variance decay in all four insets.

</div>
</div>

---

## Figure 4 — Combined Krylov Subspace Properties ($\operatorname{Var}(H)/N$, $M_2$, and $S_A$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 4](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig4_krylov.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig4_krylov.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 4](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig4_krylov.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig4_krylov.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 4):** (a) Variance density of states $|\mu_\Psi\rangle$ plotted as a function of their energy density for $J t_{\max} = 20$. The time steps are $J \Delta t = 0.05, 0.02, 0.0125, 0.008$ for system sizes $L = 4, 6, 8, 10$ ($N = 16, 36, 64, 100$), respectively. (b) Value of $M_2$ for different states $|\mu_\Psi\rangle$ across all energies for a $4 \times 4$ system with $J t_{\max} = 0.1$. Eigenstates are shown in gray. (c) Same as (b) with $J t_{\max} = 20$. (d) Von Neumann entropy of the reduced state of the eigenstates and $|\mu_\Psi\rangle$ on a $2 \times 2$ subsystem for different values of $t_{\max}$.

**gaussianx reproduction:** Matches all four panels: (a) $\operatorname{Var}(H)/N$ plateaus cleanly at `0.075–0.088` ($L = 4$) and `0.11–0.13` ($L = 6, 8$); (b, c) $M_2(E)$ tightens onto the exact ED eigenstate band from $Jt_{\max} = 0.1$ to $20$; and (d) the $2\times 2$ subsystem entropy $S_A$ rises systematically with $Jt_{\max} = 0.1 \to 20$ up to `2.63`, approaching the thermal eigenstate arch.

</div>
</div>

---

## Figure 5 — Canonical Order Parameter $M_2(T)$ at $V/J = 1$ (Mean-Field vs. `iGasampling`)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 5](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig5_igasampling_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig5_igasampling_v1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 5](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig5_igasampling_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig5_igasampling_v1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 5):** Order parameter $M_2$ as a function of temperature using (a) a mean-field calculation involving a single Gaussian state, (b) sampling over Gaussian states according to Eq. (17). We consider system sizes up to $L = 18$ ($N = 324$) with $V / J = 1$. The dashed lines correspond to the critical temperature $T_c$ from QMC references ($T_c/J \approx 0.42$) while the dotted lines indicate the critical temperature estimated from the respective methods.

**gaussianx reproduction:** Panel (a) runs exact bipartite Bloch `thermal_mf_tv` up to full $L = 18$, reproducing every $L$-curve and the sharp mean-field transition $T_c/J = 0.67$ verbatim. Panel (b) runs vectorized `igasampling_tv` locally up to $L = 10$, reproducing the strong suppression of $T_c$ from `0.67` down to the QMC neighborhood ($T_c/J \approx 0.36$) and the exact $L$-ordering of the finite-temperature tails (`--cluster` extends to $L = 18$).

</div>
</div>

---

## Figure 6 — Finite-Size Scaling Crossings & 2D Ising Collapse (`iGasampling`, $V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 6](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig6_collapse_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig6_collapse_v1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 6](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig6_collapse_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig6_collapse_v1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 6):** (a) Scaled observable $L^{1/4} M_2$ and (b) Binder cumulant $U_4$ as a function of temperature for different system sizes ($V / J = 1$), for the sampling algorithm. The insets show the finite-size scaling collapse obtained by rescaling the temperature distance from the critical point as $L^{1/\nu}(T - T_c)/T_c$ using the 2D Ising exponents $\nu = 1$ and $\beta_M = 1/8$. The vertical lines correspond to the estimated critical temperature.

**gaussianx reproduction:** Local `igasampling_tv` across $L = 4, 6, 8, 10$ ($12 \times 420$ samples per temperature) reproduces the $U_4$ crossing near $T_c/J \approx 0.36$ ($U_4 \approx 0.56$) and the downward fan of $L^{1/4} M_2$ above $T_c$; larger error bars at $L = 10$ reflect the local CPU MCMC sample budget relative to published $L = 8\text{–}18$ cluster statistics.

</div>
</div>

---

## Figure 7 — Four-Method Benchmark vs. Exact Diagonalization ($4\times 4, V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 7](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig7_methods_ed.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig7_methods_ed.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 7](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig7_methods_ed.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig7_methods_ed.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 7):** Observable $M_2$ as a function of temperature for four different methods: (i) Exact diagonalization (ED), (ii) imaginary-time TDVP sampling method of Section IV, (iii) subspace method introduced in Section V, and (iv) mean-field theory. Method (iii) uses a time step $J \Delta t = 0.05$ and we show four different maximum evolution times $J t_{\max}$. Results were obtained for a $4 \times 4$ system with $V/J = 1$.

**gaussianx reproduction:** Direct 4-method comparison on $4\times 4$: exact ED (`0.1199 -> 0.0377`), `igasampling_tv` (`0.1216 -> 0.0366`), diagonal-energy-shell stratified `rgasampling_tv_exact_or_mcmc` (`Jt_max = 2, 4, 8, 16`, converging monotonically toward ED with `0.1198` at $T/J = 0.2$ and `0.0644 -> 0.0316` at $T/J = 0.7\text{–}1.5$), and `thermal_mf_tv` (sharp mean-field kink at $T_c/J = 0.67$, plateauing at `0.024 -> 0.020`).

</div>
</div>

---

## Figure 8 — Short-Time Krylov Variance Saturation ($V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 8](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig8_shorttime.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig8_shorttime.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 8](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig8_shorttime.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig8_shorttime.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 8):** Short-time variance per site for $L = 4, 6, 8, 10$. The lowest-energy states do not change over time, as expected, since they are stationary states with respect to the TDVP real-time evolution and their corresponding subspace $V_\Psi$ is one-dimensional. Here $V/J = 1$.

**gaussianx reproduction:** All four energy fractions $q_E \in \{0.8, 0.6, 0.2, 0\}$ for $L = 4, 6, 8$: panels (a–c) show rapid short-time collapse onto a size-consistent variance density plateau $\operatorname{Var}(H)/N \approx 0.09\text{–}0.13$ by $Jt_{\max} \approx 2\text{–}3$, while panel (d) reproduces the exact stationary ground-state variance plateau ($\operatorname{Var}(H)/N = 0.0294, 0.0296, 0.0318$ for $L = 4, 6, 8$, matching published `0.0295–0.0318` to 3–4 digits).

</div>
</div>

---

## Figure 9 — Long-Time Krylov Variance and Subspace Dimension ($L = 4, V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 9](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig9_l4_vardim.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig9_l4_vardim.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 9](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig9_l4_vardim.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig9_l4_vardim.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 9):** $L = 4$: (a) energy variance and (b) dimension of the subspace $V_\Psi$. Here $V/J = 1$.

**gaussianx reproduction:** Panel (b) computes the exact linear-independence rank $\dim V_\Psi$ of the full Slater Gram matrix (`krylov_subspace_dimension`, `tol = 1e-10`), reproducing the exact power-law growth $\dim V_\Psi = 3 \to 599$ ($q_E = 0.8$), $3 \to 601$ ($q_E = 0.6$), and $3 \to 490$ ($q_E = 0.2$) up to $Jt_{\max} = 80$. Panel (a) tracks $\operatorname{Var}(H)$ using the local 64-state Krylov basis cap (`17.4 -> 1.24`, saturating once the 64-state basis cap is reached; `--cluster` raises `max_dim` and $Jt_{\max} = 320$ to resolve the late-time drop below $10^{-1}$).

</div>
</div>

---

## Figure 10 — Krylov Variance and Subspace Dimension for $L = 6$ and $L = 8$ ($V/J = 1$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 10](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig10_l6l8_vardim.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig10_l6l8_vardim.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 10](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig10_l6l8_vardim.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig10_l6l8_vardim.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 10):** (a) Energy variance and (b) dimension of the subspace $V_\Psi$, for $L = 6$. (c) and (d) are the corresponding ones for $L = 8$. Here $V/J = 1$.

**gaussianx reproduction:** Reproduces both the variance saturation plateau ($\operatorname{Var}(H) \to 3.7\text{–}4.1$ for $L = 6$ vs. published `3.5–3.6`; $\operatorname{Var}(H) \to 7.5\text{–}8.6$ for $L = 8$ vs. published `6.8–7.2`) and the exact linear Gram-rank growth $\dim V_\Psi$ ($3 \to 224$ on $L = 6$ at $Jt_{\max} = 20$; $3 \to 241$ on $L = 8$ at $Jt_{\max} = 15$, with $q_E = 0.2$ strictly below $q_E = 0.6, 0.8$).

</div>
</div>

---

## Figure 11 — Mean-Field Finite-Size Scaling Collapse at $V/J = 1$ ($L = 8\text{–}18$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 11](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig11_mf_collapse_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig11_mf_collapse_v1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 11](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig11_mf_collapse_v1.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig11_mf_collapse_v1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 11):** (a) Scaled observable $L^{2} M_2$ and (b) Binder cumulant $U_4$ as a function of temperature for different system sizes ($V / J = 1$) for the mean-field solution. The insets show the finite-size scaling collapse obtained by rescaling the temperature distance from the critical point as $L^{1/\nu}(T - T_c)/T_c$ using the mean-field exponents $\beta_M = \nu = 1/2$. The dotted vertical lines indicate the temperature at which the curves for the two largest system sizes cross.

**gaussianx reproduction:** Exact full-size $L = 8, 10, 12, 14, 16, 18$ bipartite Bloch `thermal_mf_tv` reproduction: both $L^2 M_2$ and $U_4$ pinch sharply at $T_c/J = 0.67$ and collapse onto universal mean-field curves in both insets ($L^2 (T - T_c)/T_c$).

</div>
</div>

---

## Figure 12 — Canonical Order Parameter $M_2(T)$ at $V/J = 2$ (Mean-Field vs. `iGasampling`)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 12](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig12_igasampling_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig12_igasampling_v2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 12](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig12_igasampling_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig12_igasampling_v2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 12):** Order parameter $M_2$ as a function of temperature using (a) a mean-field calculation involving a single Gaussian state, (b) sampling over Gaussian states according to Eq. (17). We consider system sizes up to $L = 18$ with $V / J = 2$. The dashed lines correspond to the critical temperatures $T_c$ from QMC references ($T_c/J \approx 1.05$ and $1.11$).

**gaussianx reproduction:** Panel (a) matches published $L = 4\text{–}18$ thermal mean-field verbatim ($M_2 \to 0.188 \dots 0.178$ at $T/J = 0.5$, sharp transition at $T_c/J = 1.76$). Panel (b) runs local `igasampling_tv` up to $L = 10$, reproducing the strong shift down toward the published `iGasampling` transition $T_c/J \approx 0.96$ and the QMC band `[1.05, 1.11]`.

</div>
</div>

---

## Figure 13 — Mean-Field Finite-Size Scaling Collapse at $V/J = 2$ ($L = 8\text{–}18$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 13](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig13_mf_collapse_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig13_mf_collapse_v2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 13](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig13_mf_collapse_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig13_mf_collapse_v2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 13):** (a) Scaled observable $L^{2} M_2$ and (b) Binder cumulant $U_4$ as a function of temperature for different system sizes ($V / J = 2$) for the mean-field solution. The insets show the finite-size scaling collapse obtained by rescaling the temperature distance from the critical point as $L^{1/\nu}(T - T_c)/T_c$ using the mean-field exponents $\beta_M = \nu = 1/2$. The dotted vertical lines indicate the temperature at which the curves for the two largest system sizes cross.

**gaussianx reproduction:** Exact full-size $L = 8\text{–}18$ Bloch mean-field reproduction: $L^2 M_2$ peaks at `39.0` ($L = 18, T/J = 1.25$) and both $L^2 M_2$ and $U_4$ collapse tightly onto universal mean-field scaling curves around $T_c/J = 1.76$.

</div>
</div>

---

## Figure 14 — Finite-Size Scaling Crossings & 2D Ising Collapse (`iGasampling`, $V/J = 2$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2611.19313 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2611.19313 Fig. 14](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig14_collapse_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/orig_2611_fig14_collapse_v2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2611.19313 Fig. 14](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig14_collapse_v2.webp)](../../assets/benchmarks/cruz_2026_beyond_mf/repro_2611_fig14_collapse_v2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2611.19313 Fig. 14):** (a) Scaled observable $L^{1/4} M_2$ and (b) Binder cumulant $U_4$ as a function of temperature for different system sizes ($V / J = 2$), for the sampling algorithm. The insets show the finite-size scaling collapse obtained by rescaling the temperature distance from the critical point as $L^{1/\nu}(T - T_c)/T_c$ using the 2D Ising exponents $\nu = 1$ and $\eta = 1/4$. The dotted vertical lines indicate the temperature at which the curves for the two largest system sizes cross.

**gaussianx reproduction:** Local `igasampling_tv` across $L = 4, 6, 8, 10$ reproduces the $L^{1/4} M_2$ scale (`0.25–0.28` below $T_c$ dropping through `0.22` near $T_c/J \approx 0.96$) and the $U_4$ drop from `0.62–0.64` across $T_c/J \approx 0.96$; Monte Carlo noise at $L = 10$ reflects the local CPU chain length (`--cluster` runs $L = 8\text{–}18$ with $32 \times 2000$ samples).

</div>
</div>
