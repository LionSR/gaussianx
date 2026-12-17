# 1D and 2D Lee–Low–Pines Fermi Polarons (arXiv:2008.02416, 2209.10998)

<div class="bench-meta" markdown="1">
**Paper:** P. E. Dolgirev, Y.-F. Qu, M. B. Zvonarev, T. Shi & E. Demler, *Emergence of a sharp quantum collective mode in a one-dimensional Fermi polaron*, Phys. Rev. X **11**, 041015 (2021), [arXiv:2008.02416](https://arxiv.org/abs/2008.02416); Y.-F. Qu, P. E. Dolgirev, E. Demler & T. Shi, *Efficient variational approach to the Fermi polaron problem in two dimensions, both in and out of equilibrium*, [arXiv:2209.10998](https://arxiv.org/abs/2209.10998).

**gaussianx modules:** `gaussianx.models.fermi_polaron` (`FermiPolaron1D`, `FermiPolaron2DRadial`, `FermiPolaron2DCartesian`), `gaussianx.gaussian.fermions`, `gaussianx.observable.spectra` · **Benchmark scripts:** [benchmarks/fermi_polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/fermi_polaron)
</div>

A mobile impurity of mass $M$ (or $m_{\mathrm{imp}}$) coupled via contact attraction or repulsion to a spin-polarized Fermi sea maps, after the Lee–Low–Pines canonical transformation at fixed total momentum $\mathbf{Q}$ (or $\mathbf{K}_0$), onto an effective fermionic Hamiltonian with quartic momentum-recoil interactions. In the impurity rest frame, fermionic Slater-determinant Gaussian states already constitute non-Gaussian correlated wavefunctions in the laboratory frame. gaussianx solves 1D rings (`FermiPolaron1D`), 2D angular-momentum radial channels (`FermiPolaron2DRadial`), and 2D finite-momentum Cartesian disks (`FermiPolaron2DCartesian`) via Grassmannian Riemannian conjugate gradient descent, exact linearized RPA (`rpa_collective_modes_1d`, verified to $< 10^{-12}$ against `tangent.linearize`), and implicit-midpoint Woodbury real-time propagators.

## Figure 1 — 1D Repulsive Magnon Dispersion and RPA Collective Mode

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig1_repulsive_rpa.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig1_repulsive_rpa.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 1):** (a) Polaron energy–momentum relation—the magnon branch—for equal masses $M = m$ and the plasmon branch of the host Fermi sea, indicating the plasmon–magnon excitation energy $\omega_{\mathrm{pm}}$ at $k_F$. The variational NGS approach reproduces the exact Bethe ansatz result (solid line, McGuire 1965; Gamayun et al. 2019) at $\Lambda = 10 k_F$. (b) Density of states (DOS) of collective excitations as a function of frequency $\omega$ and total momentum $Q$ ($t_F = 1/E_F$). (c, d) Cuts of the DOS at $Q = 0$ and $Q = k_F$, with the dashed line indicating the sharp collective mode $\omega_{k_F}$. (e) Collective mode $\omega_{k_F}$ versus mass ratio $M/m$ compared against $\omega_{\mathrm{pm}}$ from (a) ($\gamma = 5$, $N = 51$, $\Lambda = 5 k_F$).

**gaussianx reproduction & limits:**

- **Setup:** The repulsive 1D Lee–Low–Pines Fermi polaron dispersion ($\gamma = +5$, $M = m$) is computed in `FermiPolaron1D` at $N = 51, 101$ and $\Lambda = 10 k_F$ (panel a), and the linearized RPA excitation spectrum (`rpa_collective_modes_1d`) is evaluated at $\gamma = 5$, $N = 51$, and $\Lambda = 5 k_F$ (panels b–c).
- **Agreement:** At $N = 101$, the variational repulsive magnon peak matches the exact McGuire Bethe ansatz to $0.6\%$ ($0.4304$ vs. $0.4278$), reproducing the smooth repulsive maximum at $Q = k_F$. The RPA peak at $M = m$ sits at $\omega_{k_F} t_F = 0.720$ against printed $\approx 0.71$ and increases monotonically from $0.525$ ($M/m = 0.50$) to $0.865$ ($M/m = 2.25$).
- **Limits & errata:** On a finite odd-$N$ ring, the $Q = 2k_F$ excitation carries an exact finite-size kinetic offset of $4E_F/N$ ($0.0784$ at $N = 51$, $0.0396$ at $N = 101$). Panel (b) overlays the $Q = 0$ and $Q = Q^* \approx k_F$ RPA DOS cuts directly rather than rendering the full 2D $(Q, \omega)$ color map of published panel (b).

</div>
</div>

## Figure 2 — 1D Attractive Magnon Dispersion and Cusp

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig4_attr_dispersion.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig4_attr_dispersion.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 4):** Polaron energy–momentum relation for attractive coupling $\gamma < 0$ ($\Lambda = 10 k_F$), compared against the exact Bethe ansatz result (McGuire 1966; Gamayun et al. 2019).

**gaussianx reproduction & limits:**

- **Setup:** Evaluated in `FermiPolaron1D` at $\gamma = -5$, $M = m$, $N = 51, 101$, and $\Lambda = 10 k_F$ by sweeping both forward from $Q = 0$ and backward from the shifted Fermi sea at $Q = 2k_F$, taking the lower-energy variational branch at each momentum.
- **Agreement:** At $N = 101$, the variational magnon cusp matches the exact McGuire Bethe ansatz to $1.0\%$ ($0.8420$ vs. $0.8339$), accurately reproducing the sharp first-order attractive cusp at $Q = k_F$.
- **Limits & errata:** As in the repulsive branch, shifting the finite odd-$N$ Fermi sea by one momentum quantum yields an exact $4E_F/N$ offset at $Q = 2k_F$ ($0.0784$ at $N = 51$, $0.0396$ at $N = 101$) that converges linearly in $1/N$ to the $2k_F$-periodic Bethe ansatz curve.

</div>
</div>

## Figure 3 — 1D Impurity–Fermion Pair Correlator $G_2(x)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig5_g2.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig5_g2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 5):** Comparison of the two-point static correlation function $G_2(x)$: solid (red) curves correspond to the non-Gaussian variational approach; dashed (black) lines represent the Bethe ansatz analytical results (McGuire 1965, 1966) for both repulsion (left) and attraction (right) at $\Lambda = 15 k_F$ and $N = 51$.

**gaussianx reproduction & limits:**

- **Setup:** Static two-point correlators `pair_correlator_1d` run in `FermiPolaron1D` at $M = m$, $N = 51$, and $\Lambda = 15 k_F$ for repulsive ($\gamma = +10$, panel a) and attractive ($\gamma = -10$, panel b) interactions.
- **Agreement:** Contact pair correlations match at $G_2(0) = 0.1136$ ($\gamma = +10, Q = 0$), $1.3\times 10^{-4}$ ($\gamma = +10, Q = k_F$, near-node at the impurity position), and $4.2151$ ($\gamma = -10, Q = 0$), reproducing both the strong depletion dip with Friedel oscillations under repulsion and the bound attraction peak.
- **Limits & errata:** Plots show the variational NGS curves directly across $x k_F \in [0, 2\pi]$ without overlaying the analytical Bethe ansatz curves.

</div>
</div>

## Figure 4 — 1D Lab-Frame Impurity Momentum Distribution $n_k(Q)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig6_nk.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig6_nk.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 6):** Comparison of the impurity momentum distribution function $n_k(Q)$: solid (red) curves correspond to variational simulations; dashed black lines are Bethe ansatz results (Gamayun et al. 2019) at $\Lambda = 15 k_F$ and $N = 51$.

**gaussianx reproduction & limits:**

- **Setup:** Evaluated in `FermiPolaron1D` via the exact $O(N^3)$ Sylvester-determinant lab-frame transformation (`momentum_distribution_1d`) at $N = 51$, $\Lambda = 15 k_F$, $M = m$ for $\gamma = +10$ (panel a) and $\gamma = -10$ (panel b) at $Q = 0$ and $Q = 0.8 k_F$.
- **Agreement:** Every distribution satisfies exact normalization $\sum_k n_k = 1.000000$ and the exact momentum-recoil sum rule $\langle k \rangle/k_F = (Q - P_f)/k_F$: $0.1413$ at $\gamma = +10, Q = 0.8 k_F$ (reproducing the sharp asymmetric edges at $k = +0.8 k_F$ and $-1.2 k_F$) and $0.5736$ at $\gamma = -10, Q = 0.8 k_F$.
- **Limits & errata:** Finite-$N$ discrete momentum quantization slightly rounds the divergent power-law peak at $k = Q$; the analytical Bethe ansatz curves are not overlaid.

</div>
</div>

## Figure 5 — 1D Anderson Orthogonality Catastrophe

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 8](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 8](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig8_residue.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig8_residue.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 8):** Quasiparticle residue as a function of system size $L$ at constant fermion density for $\gamma = 5$ and $\Lambda = 5 k_F$ (left panel of the published excerpt).

**gaussianx reproduction & limits:**

- **Setup:** Ground-state quasiparticle residue $R_0 = |\langle \mathrm{FS} | \Psi_0 \rangle|^2$ computed in `FermiPolaron1D` at $\gamma = 5$, $\Lambda = 5 k_F$, $Q = 0$ for $N \in \{25, 51, 101, 201\}$ ($L \in \{50, 102, 202, 402\}$) comparing a mobile impurity ($M = m$) against a static impurity ($M = \infty$).
- **Agreement:** Log–log orthogonality-catastrophe fits $R_0 \propto L^{-\alpha}$ yield $\alpha(M = m) = 0.1049 < \alpha(M = \infty) = 0.1250$, matching the published finite-mass recoil reduction of the orthogonality exponent.
- **Limits & errata:** The published page crop also includes Fig. 7 ($E_0/E_F$ and $m_{\mathrm{eff}}/m$ vs. $\gamma$) on the right; the gaussianx panel specifically reproduces the orthogonality-catastrophe scaling of Fig. 8.

</div>
</div>

## Figure 6 — 1D Real-Time Ramsey Contrast and RF Absorption Spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig3_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig3_ramsey.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 3):** (a, b) Cold-atom setups preparing $|\mathrm{FS}\rangle \otimes |0, \downarrow\rangle$ and transferring the impurity into the interacting state $|Q, \uparrow\rangle$ via rf or two-photon Raman transitions. (c–f) Dynamical overlap $\mathcal{S}(t)$ and impurity absorption spectra $\mathcal{A}_\omega$ for $Q = 0$ (c, e) and $Q = k_F$ (d, f) ($\gamma = 5$, $\Lambda = 5 k_F$, $N = 251$), with zero frequency aligned to ground-state oscillations; at $Q = k_F$, $|\mathcal{S}(t)|$ switches from rapid decay for $t \lesssim 10 t_F$ to slow dynamics and $\mathcal{A}_\omega$ acquires a double-peak structure near the ground-state frequency and the collective mode $\omega_{k_F} = \omega_{\mathrm{pm}}$.

**gaussianx reproduction & limits:**

- **Setup:** Real-time equal-mass 1D quench in `FermiPolaron1D` (`evolve_1d_ramsey`, implicit-midpoint Woodbury propagator) at $\gamma = 5$, $\Lambda = 5 k_F$, $N = 101$, $T = 63\,t_F$, and broadening $\eta = 0.045\,E_F$.
- **Agreement:** Unitarity is conserved to $\le 5.0\times 10^{-13}$ and energy to $\le 1.1\times 10^{-5}$. At $Q = 0$ (panels a–b), $R_0 = 0.6613$ with a single sharp RF peak at $(\omega - \omega_{\mathrm{GS}})t_F = +0.005$; at $Q = k_F$ (panels c–d), $R_{k_F} = 1.09\times 10^{-2}$, $|\mathcal{S}(t)|$ collapses rapidly for $t \lesssim 10 t_F$, and the spectrum shifts to a broadened peak at $0.510$ alongside $\omega_{\mathrm{pm}} t_F = 0.586$ with a lower-edge shoulder near $0.20$.
- **Limits & errata:** Real-time Ramsey/RF runs use $N = 101$ and $T = 63\,t_F$ (published Fig. 3 uses $N = 251$ and $T = 140\,t_F$), so the shorter time window slightly rounds the narrow lower cusp at $Q = k_F$.

</div>
</div>

## Figure 7 — 2D Equal-Mass Polaron-to-Molecule Crossing

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig2_crossing.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig2_crossing.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 2):** Comparison to existing methods. (a) Energies of polaronic and molecular states versus $(k_F a_{\mathrm{2D}})^{-1}$ for equal masses $m_{\mathrm{imp}} = m_{\mathrm{b}}$ ($k_\Lambda = 20 k_F$, $\delta_p = k_F/40$, $n_\Lambda = 8$), compared against diffusion Monte Carlo (Vlietinck et al.) and Chevy-ansatz calculations with one and two particle–hole excitations (Parish & Levinsen 2013); the NGS transition lies near $(k_F a_{\mathrm{2D}})^{-1} = 2.2$. (b, c) Schematics of the polaronic ($\mathbf{K}_0 = (0, 0)$) and molecular ($\mathbf{K}_0 = (k_F, 0)$) states.

**gaussianx reproduction & limits:**

- **Setup:** Equal-mass radial angular-momentum channels solved in `FermiPolaron2DRadial` ($m_{\mathrm{imp}} = m_b$, $k_\Lambda = 20 k_F$, $n_\Lambda = 8$, $\delta_p = k_F/20$ with $\delta_p = k_F/40$ convergence checks) for polaronic ($N_f$) and molecular ($N_f + 1$) particle-number sectors.
- **Agreement:** The polaron energy reaches its minimum $-0.7260\,E_F$ at $(k_F a_{\mathrm{2D}})^{-1} = 0.65$ (printed $-0.72\,E_F$), crosses the molecular branch at $x_c = 2.232$, $E = -0.352\,E_F$ at $\delta_p = k_F/40$ (printed $x_c \approx 2.2$, $-0.35\,E_F$; $x_c = 2.162$ at $\delta_p = k_F/20$), and reaches $-0.4957\,E_F$ on the molecular branch at $x = 4.0$ (printed $-0.496\,E_F$).
- **Limits & errata:** Eq. (13) of arXiv:2209.10998 prints a positive sign on the inter-channel recoil exchange term, whereas the exact energy functional Eq. (22) and `jax.grad` confirm the minus sign $-\frac{1}{2m_{\mathrm{imp}}}$.

</div>
</div>

## Figure 8 — 2D Quasiparticle and Molecular Residues

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig3_residues.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig3_residues.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 3):** Various residues and their convergence with UV cutoff $k_\Lambda$ and momentum spacing $\delta_p$, with solid lines denoting extrapolation to $k_\Lambda \to \infty$, $\delta_p \to 0$ (parameters as in Fig. 2).

**gaussianx reproduction & limits:**

- **Setup:** Evaluated from the equal-mass `FermiPolaron2DRadial` ground states ($k_\Lambda = 20 k_F$, $n_\Lambda = 8$, $\delta_p = k_F/40$) via `residue_radial` and `molecular_wavefunction_radial` for polaronic $\mathcal{Z}$, molecular-branch $\mathcal{Z}_{\mathrm{mol}}$ (panel a), bare molecular overlap $\mathcal{Z}_B$ at $(k_F a_X)^{-1} = 4$, and Yosida overlap $\mathcal{Z}_M$ (panel b).
- **Agreement:** Matches published residues quantitatively across the transition: $\mathcal{Z}: 0.924 \to 0.474 \to 0.215 \to 0.066$, $\mathcal{Z}_B: 0.349 \to 0.845$, and $\mathcal{Z}_M: 0.762 \to 0.846$.
- **Limits & errata:** Curves are shown at fixed $(k_\Lambda = 20 k_F, \delta_p = k_F/40)$ without performing the $k_\Lambda \to \infty, \delta_p \to 0$ continuum extrapolation overlaid in published Fig. 3.

</div>
</div>

## Figure 9 — 2D Heavy-Impurity Polaron-to-Molecule Momentum Jump

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig1_heavy.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig1_heavy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 1):** Polaron-to-molecule phase transition within non-Gaussian variational states for $m_{\mathrm{imp}} = 5 m_{\mathrm{b}}$, $k_\Lambda = 5 k_F$, $\delta_p = k_F/8$. (a) Polaron dispersion shifting its minimum from $K_0 = 0$ to $K_0 = k_F$ as $(k_F a_{\mathrm{2D}})^{-1}$ increases; (b) predicted first-order transition near $(k_F a_{\mathrm{2D}})^{-1} = 1.37$; (c) quasiparticle residue $\mathcal{Z}$ remaining finite at $K_0 = 0$ while staying near zero at $K_0 = k_F$.

**gaussianx reproduction & limits:**

- **Setup:** Finite-momentum heavy-impurity calculations run in `FermiPolaron2DCartesian` ($m_{\mathrm{imp}} = 5 m_b$, $k_\Lambda = 8 k_F$, $\delta_p = k_F/10$) across $(k_F a_{\mathrm{2D}})^{-1} \in \{1.20, 1.35, 1.45, 1.55, 1.70\}$ and $K_0/k_F \in [0, 1.5]$.
- **Agreement:** The polaron dispersion develops a competing minimum at $K_0 = k_F$ (panel a) that crosses below $E(0)$ at $x_c = 1.551$ (panel b), where the global minimum jumps discontinuously from $K_0 = 0$ to $K_0 = k_F$ while the quasiparticle residue $\mathcal{Z}(K_0 = 0)$ stays finite ($0.302 \to 0.186$) and $\mathcal{Z}(K_0 = k_F) < 0.01$ remains near zero (panel c).
- **Limits & errata:** The heavy-impurity crossing $x_c = 1.551$ lies above the printed $1.37$ because the Cartesian disk uses $k_\Lambda = 8 k_F$ and $\delta_p = k_F/10$ (published Fig. 1 uses $k_\Lambda = 5 k_F$, $\delta_p = k_F/8$).

</div>
</div>

## Figure 10 — 2D Polaronic Ramsey Interferometry and Absorption Spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig5_pol_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig5_pol_ramsey.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 5):** Polaronic spectral properties. Left and right panels correspond to the polaronic ground state $(k_F a_{\mathrm{2D}})^{-1} = 1$ and the molecular ground state $(k_F a_{\mathrm{2D}})^{-1} = 4$, respectively. Panels (c) and (f) display the evolution of the real-space density $\delta\rho(r, t) = \rho(r, t) - \rho(r, 0)$ in units of $k_F^2$ ($m_{\mathrm{imp}} = m_{\mathrm{b}}$, $k_\Lambda = 20 k_F$, $\delta_p = k_F/40$, $n_\Lambda = 8$).

**gaussianx reproduction & limits:**

- **Setup:** Real-time equal-mass 2D polaronic Ramsey spectroscopy ($k_\Lambda = 20 k_F$, $\delta_p = k_F/20$, $n_\Lambda = 6$, $T E_F = 18.0$, broadening $\eta = 0.20\,E_F$) integrated with the coupled Woodbury midpoint propagator (`evolve_2d_radial_ramsey`) in the exact static two-body eigenbasis.
- **Agreement:** Unitarity holds to $\le 6.9\times 10^{-13}$ and energy drift remains $\le 1.2\times 10^{-5}$ despite the stiff UV kinetic scale $k_\Lambda^2/(2m_r) = 800\,E_F$. Panels (a–b) reproduce the attractive ($-2.62\,E_F$) and repulsive ($+1.75\,E_F$) polaron peaks at $x = 1$ ($|S(T)| = 0.526$); panels (c–d) reproduce the simultaneous molecular ($-32.3\,E_F$), attractive polaron ($-30.85\,E_F$), and repulsive polaron ($+1.73\,E_F$) resonances at $x = 4$ ($|S(T)| = 0.705$).
- **Limits & errata:** Published Fig. 5 uses finer radial resolution ($\delta_p = k_F/40$, $n_\Lambda = 8$); the real-space density heatmaps $\delta\rho(r, t)$ of published panels (c, f) are omitted in the compact reproduction.

</div>
</div>

## Figure 11 — 2D Molecular RF Spectroscopy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig6_mol_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig6_mol_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 6):** Same as Fig. 5, showing molecular spectral properties with initial dimer scattering length $(k_F a_X)^{-1} = 4$.

**gaussianx reproduction & limits:**

- **Setup:** Real-time equal-mass 2D molecular RF spectroscopy initialized in $|\bar\Psi_B\rangle$ with $(k_F a_X)^{-1} = 4$ ($k_\Lambda = 20 k_F$, $\delta_p = k_F/20$, $n_\Lambda = 6$, $T E_F = 18.0$, broadening $\eta = 0.20\,E_F$) using the coupled Woodbury midpoint propagator (`evolve_2d_radial_ramsey`).
- **Agreement:** Unitarity holds to $\le 6.9\times 10^{-13}$ and energy drift remains $\le 1.4\times 10^{-4}$ across both quenches. Panels (a–b) reproduce the molecular peak at $-1.88\,E_F$ with broad positive continuum tail at $x = 1$ ($|S_B(T)| = 0.364$), while panels (c–d) reproduce the high-contrast coherent oscillation at $-32.30\,E_F$ ($|S_B(T)| = 0.831$) at $x = 4$.
- **Limits & errata:** Published Fig. 6 uses finer radial resolution ($\delta_p = k_F/40$, $n_\Lambda = 8$); the real-space density heatmaps of published panels (c, f) are omitted in the compact reproduction.

</div>
</div>
