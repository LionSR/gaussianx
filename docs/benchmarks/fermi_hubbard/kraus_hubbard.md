# 2D Fermi–Hubbard: Gaussian, Quartet (FSBS₄), and Dissipative TDVP (arXiv:1005.5284, 1305.4577 & 1206.3102)

<div class="bench-meta" markdown="1">
**Papers:** C. V. Kraus and J. I. Cirac, *Generalized Hartree–Fock theory for interacting fermions in lattices: numerical methods*, New J. Phys. **12**, 113004 (2010), [arXiv:1005.5284](https://arxiv.org/abs/1005.5284); C. V. Kraus, M. Lewenstein, and J. I. Cirac, *Ground states of fermionic lattice Hamiltonians with permutation symmetry*, Phys. Rev. A **88**, 022335 (2013), [arXiv:1305.4577](https://arxiv.org/abs/1305.4577); C. V. Kraus and T. J. Osborne, *Time-dependent variational principle for dissipative dynamics*, Phys. Rev. A **86**, 062115 (2012), [arXiv:1206.3102](https://arxiv.org/abs/1206.3102).

**gaussianx modules:** `gaussianx.vqs.FermionGaussian`, `gaussianx.vqs.QuartetGaussian`, `gaussianx.gaussian.lindblad`, `gaussianx.observable.pairing`, `gaussianx.minimizers.fermion_gibbs_fixed_point`, `gaussianx.models.kraus_hubbard` · **Benchmark scripts:** [benchmarks/kraus_hubbard](https://github.com/LionSR/gaussianx/tree/main/benchmarks/kraus_hubbard)
</div>

This benchmark reproduces three Kraus–Cirac–Osborne studies of the pure spin-$1/2$ Fermi–Hubbard model across three distinct variational regimes: closed-system fermionic Gaussian states (gHFT) on $10\times 10$ homogeneous, thermal, trapped, and ramped lattices (`1005.5284`), deterministic beyond-Gaussian quartet-rotated states (`QuartetGaussian` / $\mathrm{FSBS}_4$) breaking the gHFT no-pairing barrier on the doped repulsive $10\times 10$ Hubbard model (`1305.4577`), and open-system mixed-state Lindblad TDVP under spin-flip decoherence (`1206.3102`).

## arXiv:1005.5284 Fig. 2 — Half-filled 10×10 ground-state energy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1005_fig2_half_filling_gs.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig2_half_filling_gs.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 2 Half-Filling GS](../../assets/benchmarks/kraus_hubbard/repro_1005_fig2_half_filling_gs.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig2_half_filling_gs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 2):** Ground state energy of the translationally invariant Hubbard model (c.f. Eq. (27)) for an interaction strength $u \in [-10, 10]$ at half-filling, i.e., $\mu = 0$. The blue line shows the exact gHF ground state energy, $E_{\mathrm{exact}}$, obtained from Ref. [11], while the triangles correspond to the energy obtained via imaginary time evolution, $E_{\mathrm{imag}}$.

**gaussianx reproduction & limits:**

- **Setup:** Full $10\times 10$ periodic spin-$1/2$ Hubbard lattice at half-filling ($\mu = 0$) solved across $u \in [-10, +10]$ with `minimizers.fermion_cayley_bb_jit`, compared directly against the exact two-parameter Bach–Lieb–Solovej gHFT solution (`exact_homogeneous_ghft_2d`).
- **Agreement:** Half-filled ground-state energies match exact gHFT to **`3.95e-16`** maximum relative error across both attractive and repulsive regimes (improving on the paper's `2e-8`), exhibiting the exact particle–hole symmetry $E_0(-u) = E_0(+u)$.
- **Limits & errata:** No paper discrepancies affect Fig. 2.

</div>
</div>

## arXiv:1005.5284 Fig. 3 — Doped attractive 10×10 ground-state energy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced vs exact gHFT (Eq. 27 shifted convention)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 3 Doped Attractive](../../assets/benchmarks/kraus_hubbard/repro_1005_fig3_doped_attractive.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig3_doped_attractive.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx reproduction & limits:**

- **Setup:** Full $10\times 10$ periodic attractive Hubbard lattice solved across shifted chemical potential $\mu/t \in [0, 4]$ at $u \in \{-2, -6, -10\}$ using `minimizers.fermion_cayley_bb_jit` in the shifted Eq. (27) interaction convention $u\sum_x (n_{x\uparrow} - \tfrac12)(n_{x\downarrow} - \tfrac12) + \mu\sum_{x,\sigma} n_{x\sigma}$, compared directly against `exact_homogeneous_ghft_2d`.
- **Agreement:** Doped attractive ground-state energies match exact gHFT to **`3.09e-10`** maximum relative error across all $(u, \mu)$ points, saturating to the empty-band constant $uN/4 \in \{-50, -150, -250\}$ once the band empties.
- **Convention note:** Published Fig. 3 plots the unshifted chemical potential branch $\mu_{\mathrm{paper}} = \mu - u/2 \in [0, 5]$ down to the doubly occupied limit $E \approx uN + uN/4$, related to the shifted Eq. (27) branch plotted here by exact particle–hole symmetry.

</div>
</div>

## arXiv:1005.5284 Fig. 4 — Finite-temperature half-filled free energy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 4](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4_free_energy.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4_free_energy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 4 Free Energy](../../assets/benchmarks/kraus_hubbard/repro_1005_fig4_free_energy.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig4_free_energy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 4):** Free energy of the translationally invariant Hubbard model in the temperature range $\beta \in [0.4, 1.6]$ for $u = -1, \ldots, -10$ at half-filling; lines depict the exact gHFT solution and triangles/diamonds show the fixed-point iteration.

**gaussianx reproduction & limits:**

- **Setup:** Full $10\times 10$ periodic attractive Hubbard lattice solved across $\beta t \in [0.4, 1.6]$ for $u \in \{-2, -4, -6, -8, -10\}$ at half-filling using `minimizers.fermion_gibbs_fixed_point`, compared against `exact_homogeneous_ghft_2d`.
- **Agreement:** Finite-temperature Helmholtz free energies match exact gHFT to **`1.92e-15`** maximum relative error across all couplings and temperatures.
- **Convention note:** Published Fig. 4 omits the constant $+uN/4$ term of $u(n_\uparrow-\tfrac12)(n_\downarrow-\tfrac12)$, placing $u=-10$ above $u=-1$ near $F \approx -40$; plotting $F(\beta) - uN/4$ recovers the exact published vertical range `[-400, 0]`.

</div>
</div>

## arXiv:1005.5284 Fig. 5 — Thermal pairing transition and critical exponent

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 5](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5_pairing_T.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5_pairing_T.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 5 Pairing Transition](../../assets/benchmarks/kraus_hubbard/repro_1005_fig5_pairing_T.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig5_pairing_T.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 5):** Temperature dependence of the basis-independent pairing $P = \frac{2}{M}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$ for $u = -5, \ldots, -10$ at half-filling; circles mark the analytical transition points $\beta_c$.

**gaussianx reproduction & limits:**

- **Setup:** Fine temperature scans via `minimizers.fermion_gibbs_fixed_point` evaluate the basis-independent pairing measure $P(\beta)$ on the half-filled $10\times 10$ lattice for $u \in \{-4, -6, -8, -10\}$, overlaid with exact critical inverse temperatures $\beta_c$ (open circles) and power-law fits $P = a(T_c - T)^\gamma$.
- **Agreement:** Pairing transitions occur at $\beta_c = 1.35$ ($u = -4$, $\gamma = 0.88$), $\beta_c = 0.769$ ($u = -6$, fitted exponent $\gamma = 0.901$ vs. Table I `0.90`), $\beta_c = 0.54$ ($u = -8$, $\gamma = 0.91$), and $\beta_c = 0.422$ ($u = -10$, $\gamma = 0.913$), matching the published transition points and critical behavior.
- **Limits & errata:** Curves show four representative couplings ($u = -4, -6, -8, -10$) across the full transition window; no paper discrepancies affect Fig. 5.

</div>
</div>

## arXiv:1005.5284 Figs. 8–9 — Repulsive momentum distribution and local moment

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 8](../../assets/benchmarks/kraus_hubbard/orig_1005_fig8_nk.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig8_nk.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 8 Momentum Distribution](../../assets/benchmarks/kraus_hubbard/repro_1005_fig8_nk.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig8_nk.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 8):** Momentum distribution $n(k)$ of the ground state of the repulsive Hubbard model with an interaction ranging from $u = 1, \ldots, 10$ at half-filling. While the Fermi surface is sharp for a weak coupling, we find a broadening with increasing $u$. (Compare with the QMC result, Fig. 1a of Ref. [13].)

**gaussianx reproduction & limits:**

- **Setup:** Repulsive half-filled $10\times 10$ gHFT ground states at $u \in \{1, 2, 4, 6, 10\}$ are evaluated along the full Brillouin-zone path $(0,0) \to (\pi,\pi) \to (\pi,0) \to (0,0)$, together with the on-site local moment $C(0,0) = \langle(n_{x\uparrow} - n_{x\downarrow})^2\rangle$ (published Fig. 9).
- **Agreement:** gaussianx reproduces the sharp weak-coupling Fermi step at $u = 1$ ($n(0,0) \to 1$, $n(\pi,0) = 1/2$, $C(0,0) = 0.53$), progressive broadening across the Fermi surface with increasing $u$, and suppression of double occupancy up to $C(0,0) = 0.93$ at $u = 10$.
- **Limits & errata:** Five representative couplings $u \in \{1, 2, 4, 6, 10\}$ are plotted for legibility; no paper discrepancies affect Figs. 8–9.

</div>
</div>

## arXiv:1005.5284 Figs. 13–14 — Finite-temperature AFM order and absence of a Mott pseudogap

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 14](../../assets/benchmarks/kraus_hubbard/orig_1005_fig14_afm_mott.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig14_afm_mott.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 14 AFM and Mott](../../assets/benchmarks/kraus_hubbard/repro_1005_fig14_afm_mott.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig14_afm_mott.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 14):** Value of the antiferromagnetic order parameter $A_{1,2} = A(1)$ (c.f. Eq. (29)) of nearest-neighbors (solid purple line) and order parameter for the Mott phase, $O_M = \langle(n_x)^2\rangle - \langle n_x\rangle^2$ (dash-dotted blue line), for the repulsive Hubbard model with interaction strength $u = 25, 50, 75, 100$ as a function of the inverse temperature, $\beta \in [0, 0.4]$. We find an absence of the Mott-gap.

**gaussianx reproduction & limits:**

- **Setup:** Finite-temperature Gibbs fixed-point sweeps evaluate nearest-neighbor AFM correlation $A(1) = \langle n_{x\uparrow} n_{(x+\hat{e})\downarrow}\rangle$ (solid) and Mott charge fluctuation $O_M = \langle n_x^2\rangle - \langle n_x\rangle^2$ (dashed) on the half-filled $10\times 10$ repulsive Hubbard lattice at $u = 10$ (published Fig. 13) and $u = 25$ (published Fig. 14, top-left panel).
- **Agreement:** At both $u = 10$ and $u = 25$, Mott charge suppression ($O_M$ dropping below $0.5$) and AFM ordering ($A(1)$ rising above $0.25$) set in at the exact same critical inverse temperature $\beta_c \propto 1/u$, confirming the absence of a Mott pseudogap within fermionic Gaussian mean-field theory.
- **Limits & errata:** Published Fig. 14's caption misprints "attractive" where the text and plotted curves are for the repulsive Hubbard model $u > 0$.

</div>
</div>

## arXiv:1005.5284 Fig. 16 — Harmonically trapped attractive 10×10 density profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 16</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 16](../../assets/benchmarks/kraus_hubbard/orig_1005_fig16_trap_density.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig16_trap_density.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 16 Trap Density](../../assets/benchmarks/kraus_hubbard/repro_1005_fig16_trap_density.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig16_trap_density.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 16):** Density profiles for the ground state ($T = 0$) for the four different trapping potentials $V_t = 0.01, 0.05, 0.1, 0.25$ at half-filling (i.e., one particle at the center of the trap) and $u = -5$.

**gaussianx reproduction & limits:**

- **Setup:** Open-boundary $10\times 10$ attractive Hubbard ground states ($u = -5$, center half-filling $\mu = -u/2 = 2.5$ in the unshifted Eq. (30) Hamiltonian) solved with `minimizers.fermion_cayley_bb_jit` across all four harmonic confinements $V_t \in \{0.01, 0.05, 0.1, 0.25\}$.
- **Agreement:** All four 2D density profiles match the published confinement progression from the boundary-limited dome at $V_t = 0.01$ ($N_{\mathrm{tot}} = 82.8$) to the sharply localized central cloud at $V_t = 0.25$ ($N_{\mathrm{tot}} = 8.9$). In addition, a reversible harmonic-trap squeeze $V_t = 0.1 \to 0.25 \to 0.1$ at $u = -6, \mu = 3, T_f = 100$ (`dt = 0.04`, published Fig. 23) swings $E: -7.760 \to +0.693 \to -7.757$ (`|E(2T) - E(0)| = 2.90e-3`).
- **Limits & errata:** 2D heatmaps replace the 3D surface mesh of published Fig. 16 for exact quantitative site-by-site readability; no paper discrepancies affect Fig. 16.

</div>
</div>

## arXiv:1005.5284 Figs. 21–22 — Real-time BEC–BCS interaction ramp

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 21</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 21](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21_bec_bcs_ramp.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21_bec_bcs_ramp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Fig. 21 + Fig. 22 inset)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 21 BEC-BCS Ramp](../../assets/benchmarks/kraus_hubbard/repro_1005_fig21_bec_bcs_ramp.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig21_bec_bcs_ramp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 21):** BEC–BCS crossover for the translationally invariant $10\times 10$ Hubbard model at half-filling. Starting from the ground state at $u = -7$, a linear ramp to $u = 7$ is performed with ramping times $T_f = 1, 10, 100$ and compared against the instantaneous ground-state energy $E_0(u)$ (black triangles). Adiabaticity holds for $u < 0$ at $T_f = 100$ but breaks down once $u = 0$ is crossed.

**gaussianx reproduction & limits:**

- **Setup:** Real-time RK4 TDVP (`evolve_ghft_ramp`) integrates linear interaction ramps $u = -7 \to +7$ ($T_f = 1, 10, 100$, main panel) and $u = -2 \to +2$ ($T_f = 5, 20, 50$, inset corresponding to published Fig. 22) on the periodic half-filled $10\times 10$ Hubbard lattice.
- **Agreement:** The $T_f = 100$ ramp tracks the instantaneous ground-state energy $E_0(u)$ adiabatically across all $u < 0$, then locks onto the metastable paired continuation near $E \approx -158$ for $u > 0$ while pairing per particle $P/N \approx 0.18\text{–}0.24$ survives into the repulsive regime (inset, Fig. 22).
- **Limits & errata:** No paper discrepancies affect Figs. 21–22.

</div>
</div>

## arXiv:1305.4577 Fig. 2 — Beyond-Gaussian quartet ($\mathrm{FSBS}_4$) correlations at $(U, \mu) = (6, -1.5)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1305.4577 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1305.4577 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2_correlations.webp)](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2_correlations.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1305.4577 Fig. 2 Correlations](../../assets/benchmarks/kraus_hubbard/repro_1305_fig2_correlations.webp)](../../assets/benchmarks/kraus_hubbard/repro_1305_fig2_correlations.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1305.4577 Fig. 2):** Numerical results of various correlation functions for $(U, \mu) = (6, -1.5)$ on a $10\times 10$ periodic lattice: (a) equal-time spin–spin correlation $C(\mathbf{y})$, (b) magnetic structure factor $S(\mathbf{k})$ showing a sharp peak at $(\pi, \pi)$, and (c) antiferromagnetic order parameter $A(\mathbf{y}) = \langle n_{\mathbf{x}\uparrow} n_{(\mathbf{x}+\mathbf{y})\downarrow}\rangle$.

**gaussianx reproduction & limits:**

- **Setup:** Deterministic `QuartetGaussian` ($\mathrm{FSBS}_4$: $U_O \prod_{n=1}^{50}(\cos\beta_n + \sin\beta_n a^\dagger_{n,0} a^\dagger_{n,1} a^\dagger_{n,2} a^\dagger_{n,3})|\Omega\rangle$) initialized from `QuartetGaussian.dimer_tiling` at matched filling $N = 98$ and optimized via unified Layer-3 `minimizers.minimize(..., solver="riemannian_bb")` on $\mathrm{O}(400) \times \mathbb{R}^{50}$ (`2200` steps vs. the paper's `~50,000` first-order steps).
- **Agreement:** At $(U, \mu) = (6, -1.5)$, `gaussianx` reaches $E_{\mathrm{FSBS}_4} = -209.6849$ at matched $N = 98$ (improving on published `-209.3691`) with certified pairing $\mathcal{M} = 1.206$ (published `1.1`) alongside long-range antiferromagnetic correlations ($C(0,0) = 0.8415$) and a sharp $(\pi, \pi)$ structure-factor peak $S(\pi, \pi) = 60.0$.
- **Convention note:** Panel (c) evaluates $A(\mathbf{y})$ from a single origin site `(0,0)` on the minority-$\uparrow$ sublattice, giving the exact Néel alternation at scaled amplitude.

</div>
</div>

## arXiv:1305.4577 Table I — Quartet energy lowering and certified pairing witness $\mathcal{M}(\rho) > 1$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced Table I summary</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1305.4577 Table I Summary](../../assets/benchmarks/kraus_hubbard/repro_1305_table1_energy_pairing.webp)](../../assets/benchmarks/kraus_hubbard/repro_1305_table1_energy_pairing.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx reproduction & limits:**

- **Setup:** All three Table I parameter points $(U, \mu) \in \{(3, -0.5), (5, -1.0), (6, -1.5)\}$ on the $10\times 10$ periodic repulsive Hubbard lattice are optimized with `QuartetGaussian` (`riemannian_bb`, `2200` steps) in both matched-filling and grand-canonical sectors, and pairing is certified via `observable.pairing_witness` ($\mathcal{M}(\rho) > 1$, passive optimization over $\mathrm{U}(200)$ in $O(m \cdot 8^4)$ time).
- **Agreement:** `gaussianx` lowers the variational energy strictly below gHFT at all three Table I points and certifies pairing $\mathcal{M}(\rho) > 1$: $(3, -0.5)$ reaches $E_{\mathrm{FSBS}_4} = -155.0204$ (improving on published `-155.0148`) with $\mathcal{M} = 1.197$ (published `1.2`); $(5, -1.0)$ reaches $-171.5219$ (`-4.68` below gHFT) with $\mathcal{M} = 1.253$ (published `1.3`); $(6, -1.5)$ reaches $-209.6849$ at matched $N = 98$ (improving on published `-209.3691`) and $-210.7706$ grand-canonically ($N = 100$) with $\mathcal{M} = 1.206$ (published `1.1`).
- **Convention note:** Table I of `1305.4577` evaluates the unshifted interaction $U\sum_x n_{x\uparrow} n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ (despite the shifted form printed in Eq. 16), matching $N = 74$ and $E_{\mathrm{gHFT}} = -152.4284$ at $(3, -0.5)$ to all 7 printed digits.

</div>
</div>

## arXiv:1206.3102 Fig. 2 — Mixed-state dissipative Lindblad TDVP on the 1D Hubbard model

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1206.3102 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1206.3102 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1206_fig2_dissipative.webp)](../../assets/benchmarks/kraus_hubbard/orig_1206_fig2_dissipative.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Fig. 2a–d)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1206.3102 Dissipative TDVP](../../assets/benchmarks/kraus_hubbard/repro_fig4_dissipative_tdvp_1206_3102.webp)](../../assets/benchmarks/kraus_hubbard/repro_fig4_dissipative_tdvp_1206_3102.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1206.3102 Fig. 2):** (a) Antiferromagnetic order in the ground state $\rho_0$ of the 1D $L = 4$ PBC Hubbard model ($u = 4, \mu = -2, J = 1$) vs. ferromagnetic spin-polarized steady state $\rho_s$ under local spin-flip dissipation $j_x = a^\dagger_{x\uparrow} a_{x\downarrow}$ ($\kappa = 1$). (b) Hilbert–Schmidt covariance distance $d\Gamma(t) = \|\Gamma_{\rho_G(t)} - \Gamma_{\rho(t)}\|_2$ and state distance $d\rho(t) = \|\rho_G(t) - \rho(t)\|_2$. (c) Purity $p_\rho = \mathrm{tr}[\rho^2]$ for exact (solid) and Gaussified (dashed) evolution. (d) Spin-up and spin-down particle numbers $N_\uparrow, N_\downarrow$.

**gaussianx reproduction & limits:**

- **Setup:** Exact $2^8 = 256$-dimensional Lindblad master-equation evolution over $t \in [0, 400]$ compared directly against Gaussified FGS TDVP (`gaussianx.gaussian.lindblad.quadratic_jump_dissipator_rhs` + `evolve_dissipative_fgs`) initialized from the pure gHFT AF ground state, with exact Fock density reconstruction `fock_gaussian_density_matrix` for $d\rho(t)$.
- **Agreement:** Theorem 1 ($\alpha$-metric independence across $\alpha \in \{0.0, 0.25, 0.5\}$) is verified on $L = 2$ to **`2.11e-15`**. On $L = 4$, exact AF correlations $[0.0718, 0.3705, 0.1871, 0.3705]$ relax to the pure FM steady state $[1, 1, 1, 1]$; both exact and FGS trajectories converge to $N_\uparrow \to 4, N_\downarrow \to 0, p_\rho \to 1$ (`dGamma: 3.35 -> 0.031`, `drho: 1.07 -> 0.022`, `p_FGS: 1.00 -> 0.067 -> 0.963`, `N_up_FGS(400) = 3.991`).
- **Mechanism:** Because Wick factorization replaces the strongly anticorrelated exact rate $\langle n_\downarrow(1 - n_\uparrow)\rangle$ with $n_\downarrow(1 - n_\uparrow) = n_\downarrow^2$, the Gaussified purity and spin polarization follow an algebraic $1/(2 + \kappa t)$ approach rather than the rapid exponential relaxation of the exact interacting dynamics, reproducing the exact short- and long-time shapes of panels (b–d).

</div>
</div>
