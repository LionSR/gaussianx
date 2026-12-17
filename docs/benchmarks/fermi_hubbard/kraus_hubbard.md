# 2D Fermi–Hubbard: Gaussian, Quartet (FSBS₄), and Dissipative TDVP (arXiv:1005.5284, 1305.4577 & 1206.3102)

<div class="bench-meta" markdown="1">
**Papers:** C. V. Kraus and J. I. Cirac, *Generalized Hartree–Fock theory for interacting fermions in lattices: numerical methods*, New J. Phys. **12**, 113004 (2010), [arXiv:1005.5284](https://arxiv.org/abs/1005.5284); C. V. Kraus, M. Lewenstein, and J. I. Cirac, *Ground states of fermionic lattice Hamiltonians with permutation symmetry*, Phys. Rev. A **88**, 022335 (2013), [arXiv:1305.4577](https://arxiv.org/abs/1305.4577); C. V. Kraus and T. J. Osborne, *Time-dependent variational principle for dissipative dynamics*, Phys. Rev. A **86**, 062115 (2012), [arXiv:1206.3102](https://arxiv.org/abs/1206.3102).

**gaussianx modules:** `gaussianx.vqs.FermionGaussian`, `gaussianx.vqs.QuartetGaussian`, `gaussianx.gaussian.lindblad`, `gaussianx.observable.pairing`, `gaussianx.minimizers.fermion_gibbs_fixed_point`, `gaussianx.models.kraus_hubbard` · **Benchmark scripts:** [benchmarks/kraus_hubbard](https://github.com/LionSR/gaussianx/tree/main/benchmarks/kraus_hubbard)
</div>

This benchmark reproduces three Kraus–Cirac–Osborne studies of the pure spin-$1/2$ Fermi–Hubbard model across three distinct variational regimes: closed-system fermionic Gaussian states (gHFT) on $10\times 10$ homogeneous, thermal, trapped, and ramped lattices (`1005.5284`), deterministic beyond-Gaussian quartet-rotated states (`QuartetGaussian` / $\mathrm{FSBS}_4$) breaking the gHFT no-pairing barrier on the doped repulsive $10\times 10$ Hubbard model (`1305.4577`), and open-system mixed-state Lindblad TDVP under spin-flip decoherence (`1206.3102`).

## arXiv:1005.5284 Figs. 2–5 — Homogeneous 10×10 ground states, thermal free energy, and pairing transition

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Figs. 4 &amp; 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 4](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4_free_energy.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4_free_energy.webp)
[![Published 1005.5284 Fig. 5](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5_pairing_T.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5_pairing_T.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Figs. 2–5)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Homogeneous Ground and Thermal](../../assets/benchmarks/kraus_hubbard/repro_fig1_homogeneous_1005_5284.webp)](../../assets/benchmarks/kraus_hubbard/repro_fig1_homogeneous_1005_5284.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:1005.5284 Figs. 4 & 5):** Fig. 4: Free energy of the translationally invariant Hubbard model in the temperature range $\beta \in [0.4, 1.6]$ for $u = -1, \ldots, -10$ at half-filling; lines depict the exact gHFT solution and triangles/diamonds show the fixed-point iteration. Fig. 5: Temperature dependence of the basis-independent pairing $P = \frac{2}{M}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$ for $u = -5, \ldots, -10$ at half-filling; circles mark the analytical transition points $\beta_c$.

**gaussianx reproduction & limits:**

- **Setup:** Full $10\times 10$ periodic spin-$1/2$ Hubbard lattice solved with `minimizers.fermion_cayley_bb_jit` ($T = 0$) and `minimizers.fermion_gibbs_fixed_point` ($T > 0$), compared directly against the exact two-parameter Bach–Lieb–Solovej solution (`exact_homogeneous_ghft_2d`).
- **Agreement:** Half-filled ground-state energies ($u \in [-10, +10]$) match exact gHFT to **`3.95e-16`** relative error (improving on the paper's `2e-8`), doped attractive curves ($u = -2, -6, -10$) match to **`3.09e-10`**, and finite-temperature free energies match to **`1.92e-15`**. Pairing transitions occur at $\beta_c = 0.769$ ($u = -6$, fitted exponent $\gamma = 0.901$ vs. Table I `0.90`) and $\beta_c = 0.422$ ($u = -10$, $\gamma = 0.913$).
- **Convention note:** Published Fig. 4 omits the constant $+uN/4$ term of $u(n_\uparrow-\tfrac12)(n_\downarrow-\tfrac12)$, placing $u=-10$ above $u=-1$ near $F \approx -40$; plotting $F(\beta) - uN/4$ recovers the exact published vertical range `[-400, 0]`.

</div>
</div>

## arXiv:1005.5284 Figs. 8–9, 13–14, 16, 21–22 — Repulsive correlations, harmonic traps, and BEC–BCS ramps

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 21</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 21](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21_bec_bcs_ramp.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21_bec_bcs_ramp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Repulsive, Trap &amp; Ramps)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Repulsive Trap and Ramps](../../assets/benchmarks/kraus_hubbard/repro_fig2_repulsive_trap_ramps_1005_5284.webp)](../../assets/benchmarks/kraus_hubbard/repro_fig2_repulsive_trap_ramps_1005_5284.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 21):** BEC–BCS crossover for the translationally invariant $10\times 10$ Hubbard model at half-filling. Starting from the ground state at $u = -7$, a linear ramp to $u = 7$ is performed with ramping times $T_f = 1, 10, 100$ and compared against the instantaneous ground-state energy $E_0(u)$ (black triangles). Adiabaticity holds for $u < 0$ at $T_f = 100$ but breaks down once $u = 0$ is crossed.

**gaussianx reproduction & limits:**

- **Setup:** Repulsive half-filled momentum distributions $n(k,k)$ and local moments $C(0,0)$ for $u \in [1, 10]$; finite-$T$ AFM correlation $A(1)$ and Mott number fluctuation $O_M$ ($u = 10, 25$); open $10\times 10$ harmonically trapped density profiles ($u = -5$, $V_t \in \{0.01, 0.05, 0.1, 0.25\}$); and real-time RK4 TDVP (`evolve_ghft_ramp`) for linear interaction ramps $u = -7 \to +7$ ($T_f = 1, 10, 100$) and $u = -2 \to +2$ (inset).
- **Agreement:** The $T_f = 100$ ramp tracks $E_0(u)$ adiabatically across all $u < 0$, then locks onto the unpaired-to-paired continuation near $E \approx -158$ for $u > 0$ while pairing per particle $P/N \approx 0.18\text{–}0.24$ survives into the repulsive side (inset, Fig. 22). A reversible harmonic-trap squeeze $V_t = 0.1 \to 0.25 \to 0.1$ at $u = -6, \mu = 3, T_f = 100$ (`dt = 0.04`) swings $E: -7.760 \to +0.693 \to -7.757$ (`|E(2T) - E(0)| = 2.90e-3`).
- **Limits:** Within gHFT, Mott charge suppression $O_M$ and AFM ordering $A(1)$ vanish at the same critical temperature (panel b), confirming the absence of a Mott pseudogap in Gaussian mean-field theory.

</div>
</div>

## arXiv:1305.4577 Table I & Fig. 2 — Beyond-Gaussian quartet ansatz ($\mathrm{FSBS}_4$) on doped repulsive 2D Hubbard

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1305.4577 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1305.4577 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2_correlations.webp)](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2_correlations.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Fig. 2 &amp; Table I)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1305.4577 FSBS4 Repulsive Hubbard](../../assets/benchmarks/kraus_hubbard/repro_fig3_fsbs4_repulsive_1305_4577.webp)](../../assets/benchmarks/kraus_hubbard/repro_fig3_fsbs4_repulsive_1305_4577.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1305.4577 Fig. 2):** Numerical results of various correlation functions for $(U, \mu) = (6, -1.5)$ on a $10\times 10$ periodic lattice: (a) equal-time spin–spin correlation $C(\mathbf{y})$, (b) magnetic structure factor $S(\mathbf{k})$ showing a sharp peak at $(\pi, \pi)$, and (c) antiferromagnetic order parameter $A(\mathbf{y}) = \langle n_{\mathbf{x}\uparrow} n_{(\mathbf{x}+\mathbf{y})\downarrow}\rangle$.

**gaussianx reproduction & limits:**

- **Setup:** Deterministic `QuartetGaussian` ($\mathrm{FSBS}_4$: $U_O \prod_{n=1}^{50}(\cos\beta_n + \sin\beta_n a^\dagger_{n,0} a^\dagger_{n,1} a^\dagger_{n,2} a^\dagger_{n,3})|\Omega\rangle$) initialized from `QuartetGaussian.dimer_tiling` and optimized via unified Layer-3 `minimizers.minimize(..., solver="riemannian_bb")` on $\mathrm{O}(400) \times \mathbb{R}^{50}$ (`2200` steps vs. the paper's `~50,000` first-order steps). Pairing is certified via `observable.pairing_witness` ($\mathcal{M}(\rho) > 1$, passive optimization over $\mathrm{U}(200)$ in $O(m \cdot 8^4)$ time).
- **Agreement:** On $10\times 10$, `gaussianx` lowers the variational energy strictly below gHFT at all three Table I points and certifies pairing $\mathcal{M}(\rho) > 1$ alongside antiferromagnetic order: $(3, -0.5)$ reaches $E_{\mathrm{FSBS}_4} = -155.0204$ (improving on published `-155.0148`) with $\mathcal{M} = 1.197$ (published `1.2`); $(5, -1.0)$ reaches $-171.5219$ (`-4.68` below gHFT) with $\mathcal{M} = 1.253$ (published `1.3`); $(6, -1.5)$ reaches $-209.6849$ at matched $N = 98$ (improving on published `-209.3691`) and $-210.7706$ grand-canonically ($N=100$) with $\mathcal{M} = 1.206$ (published `1.1`) and a sharp $(\pi, \pi)$ peak $S(\pi, \pi) = 60.0$.
- **Convention note:** Table I of `1305.4577` evaluates the unshifted interaction $U\sum_x n_{x\uparrow} n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ (despite the shifted form printed in Eq. 16), matching $N = 74$ and $E_{\mathrm{gHFT}} = -152.4284$ at $(3, -0.5)$ to all 7 printed digits. Panel (c) evaluates $A(\mathbf{y})$ from a single origin site `(0,0)` on the minority-$\uparrow$ sublattice, giving the exact Néel alternation at scaled amplitude.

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
