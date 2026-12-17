# 1D and 2D Lee–Low–Pines Fermi Polarons (arXiv:2008.02416, 2209.10998)

<div class="bench-meta" markdown="1">
**Paper:** P. E. Dolgirev, Y.-F. Qu, M. B. Zvonarev, T. Shi & E. Demler, *Emergence of a sharp quantum collective mode in a one-dimensional Fermi polaron*, Phys. Rev. X **11**, 041015 (2021), [arXiv:2008.02416](https://arxiv.org/abs/2008.02416); Y.-F. Qu, P. E. Dolgirev, E. Demler & T. Shi, *Efficient variational approach to the Fermi polaron problem in two dimensions, both in and out of equilibrium*, [arXiv:2209.10998](https://arxiv.org/abs/2209.10998).

**gaussianx modules:** `gaussianx.models.fermi_polaron` (`FermiPolaron1D`, `FermiPolaron2DRadial`, `FermiPolaron2DCartesian`), `gaussianx.gaussian.fermions`, `gaussianx.observable.spectra` · **Benchmark scripts:** [benchmarks/fermi_polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/fermi_polaron)
</div>

A mobile impurity of mass $M$ (or $m_{\mathrm{imp}}$) coupled via contact attraction or repulsion to a spin-polarized Fermi sea maps, after the Lee–Low–Pines canonical transformation at fixed total momentum $\mathbf{Q}$ (or $\mathbf{K}_0$), onto an effective fermionic Hamiltonian with quartic momentum-recoil interactions. In the impurity rest frame, fermionic Slater-determinant Gaussian states already constitute non-Gaussian correlated wavefunctions in the laboratory frame. gaussianx solves 1D rings (`FermiPolaron1D`), 2D angular-momentum radial channels (`FermiPolaron2DRadial`), and 2D finite-momentum Cartesian disks (`FermiPolaron2DCartesian`) via Grassmannian Riemannian conjugate gradient descent, exact linearized RPA (`rpa_collective_modes_1d`, verified to $< 10^{-12}$ against `tangent.linearize`), and implicit-midpoint Woodbury real-time propagators.

## Figure 1 — 1D Magnon Dispersion, McGuire Bethe Ansatz, and RPA Collective Mode

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Figs. 1 &amp; 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)
[![Published 2008.02416 Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig1_1d_dispersion_and_rpa.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig1_1d_dispersion_and_rpa.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 1):** (a) Polaron energy–momentum relation—the magnon branch—for equal masses $M = m$ and the plasmon branch of the host Fermi sea, indicating the plasmon–magnon excitation energy $\omega_{\mathrm{pm}}$ at $k_F$. The variational NGS approach reproduces the exact Bethe ansatz result (solid line, McGuire 1965; Gamayun et al. 2019) at $\Lambda = 10 k_F$. (b) Density of states (DOS) of collective excitations as a function of frequency $\omega$ and total momentum $Q$ ($t_F = 1/E_F$). (c, d) Cuts of the DOS at $Q = 0$ and $Q = k_F$, with the dashed line indicating the sharp collective mode $\omega_{k_F}$. (e) Collective mode $\omega_{k_F}$ versus mass ratio $M/m$ compared against $\omega_{\mathrm{pm}}$ from (a) ($\gamma = 5$, $N = 51$, $\Lambda = 5 k_F$).

**Original caption (arXiv:2008.02416 Fig. 4):** Polaron energy–momentum relation for attractive coupling $\gamma < 0$ ($\Lambda = 10 k_F$), compared against the exact Bethe ansatz result (McGuire 1966; Gamayun et al. 2019).

**gaussianx reproduction & limits:**

- **Setup:** The 1D Lee–Low–Pines Fermi polaron dispersion is computed in `FermiPolaron1D` at $N = 51, 101$ and $\Lambda = 10 k_F$ (panel a), and the linearized RPA excitation spectrum (`rpa_collective_modes_1d`) is evaluated at $\gamma = 5$, $N = 51$, and $\Lambda = 5 k_F$ (panels b–c).
- **Agreement:** At $N = 101$, the variational magnon peak matches the exact McGuire Bethe ansatz to $0.6\%$ for $\gamma = +5$ ($0.4304$ vs. $0.4278$) and $1.0\%$ for $\gamma = -5$ ($0.8420$ vs. $0.8339$), reproducing the smooth repulsive maximum and sharp attractive cusp at $Q = k_F$. The RPA peak at $M = m$ sits at $\omega_{k_F} t_F = 0.720$ against printed $\approx 0.71$ and increases monotonically from $0.525$ ($M/m = 0.50$) to $0.865$ ($M/m = 2.25$).
- **Limits & errata:** On a finite odd-$N$ ring, the $Q = 2k_F$ excitation carries an exact finite-size kinetic offset of $4E_F/N$ ($0.0784$ at $N = 51$, $0.0396$ at $N = 101$).

</div>
</div>

## Figure 2 — 1D Pair Correlations, Momentum Distribution, Orthogonality Catastrophe, and Ramsey/RF Spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Figs. 5, 6, 8 &amp; 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)
[![Published 2008.02416 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)
[![Published 2008.02416 Fig. 8](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)
[![Published 2008.02416 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig2_1d_correlations_and_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig2_1d_correlations_and_ramsey.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 5):** Comparison of the two-point static correlation function $G_2(x)$: solid (red) curves correspond to the non-Gaussian variational approach; dashed (black) lines represent the Bethe ansatz analytical results (McGuire 1965, 1966) for both repulsion (left) and attraction (right) at $\Lambda = 15 k_F$ and $N = 51$.

**Original caption (arXiv:2008.02416 Fig. 6):** Comparison of the impurity momentum distribution function $n_k(Q)$: solid (red) curves correspond to variational simulations; dashed black lines are Bethe ansatz results (Gamayun et al. 2019) at $\Lambda = 15 k_F$ and $N = 51$.

**Original caption (arXiv:2008.02416 Fig. 8):** Quasiparticle residue as a function of system size $L$ at constant fermion density for $\gamma = 5$ and $\Lambda = 5 k_F$.

**Original caption (arXiv:2008.02416 Fig. 3):** (a, b) Cold-atom setups preparing $|\mathrm{FS}\rangle \otimes |0, \downarrow\rangle$ and transferring the impurity into the interacting state $|Q, \uparrow\rangle$ via rf or two-photon Raman transitions. (c–f) Dynamical overlap $\mathcal{S}(t)$ and impurity absorption spectra $\mathcal{A}_\omega$ for $Q = 0$ (c, e) and $Q = k_F$ (d, f) ($\gamma = 5$, $\Lambda = 5 k_F$, $N = 251$), with zero frequency aligned to ground-state oscillations; at $Q = k_F$, $|\mathcal{S}(t)|$ switches from rapid decay for $t \lesssim 10 t_F$ to slow dynamics and $\mathcal{A}_\omega$ acquires a double-peak structure near the ground-state frequency and the collective mode $\omega_{k_F} = \omega_{\mathrm{pm}}$.

**gaussianx reproduction & limits:**

- **Setup:** Static and dynamical equal-mass 1D probes run in `FermiPolaron1D` at $N = 51$ for $G_2$ and $n_k$, $N \in \{25, 51, 101, 201\}$ for the residue $R_0$, and $N = 101$ ($T = 63\,t_F$, $\eta = 0.045\,E_F$) with the implicit-midpoint Woodbury propagator for Ramsey/RF spectra.
- **Agreement:** Contact pair correlations match at $G_2(0) = 0.1136$ ($+10, 0$), $1.3\times 10^{-4}$ ($+10, k_F$, near-node), and $4.2151$ ($-10, 0$). The Sylvester-determinant $n_k(Q)$ satisfies $\sum_k n_k = 1.000000$ and $\langle k \rangle/k_F = (Q - P_f)/k_F = 0.1413$ at $Q = 0.8 k_F$, reproducing the sharp asymmetric edges at $k = +0.8 k_F$ and $-1.2 k_F$. Orthogonality-catastrophe fits yield $\alpha(M = m) = 0.1049 < \alpha(M = \infty) = 0.1250$. In panels (d–f), unitarity is conserved to $\le 5.0\times 10^{-13}$ and energy to $\le 1.1\times 10^{-5}$; at $Q = 0$, $R_0 = 0.6613$ with a single sharp RF peak at $(\omega - \omega_{\mathrm{GS}})t_F = +0.005$, while at $Q = k_F$, $R_{k_F} = 1.09\times 10^{-2}$ and the spectrum shifts to a broadened peak at $0.510$ alongside $\omega_{\mathrm{pm}} t_F = 0.586$ with a lower-edge shoulder near $0.20$.
- **Limits & errata:** Real-time Ramsey/RF runs use $N = 101$ and $T = 63\,t_F$ (published Fig. 3 uses $N = 251$ and $T = 140\,t_F$), so the shorter time window slightly rounds the narrow lower cusp at $Q = k_F$.

</div>
</div>

## Figure 3 — 2D Polaron-to-Molecule Crossing, Residues, and Heavy-Impurity Momentum Jump

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Figs. 2, 3 &amp; 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)
[![Published 2209.10998 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)
[![Published 2209.10998 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig3_2d_polaron_molecule.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig3_2d_polaron_molecule.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 2):** Comparison to existing methods. (a) Energies of polaronic and molecular states versus $(k_F a_{\mathrm{2D}})^{-1}$ for equal masses $m_{\mathrm{imp}} = m_{\mathrm{b}}$ ($k_\Lambda = 20 k_F$, $\delta_p = k_F/40$, $n_\Lambda = 8$), compared against diffusion Monte Carlo (Vlietinck et al.) and Chevy-ansatz calculations with one and two particle–hole excitations (Parish & Levinsen 2013); the NGS transition lies near $(k_F a_{\mathrm{2D}})^{-1} = 2.2$. (b, c) Schematics of the polaronic ($\mathbf{K}_0 = (0, 0)$) and molecular ($\mathbf{K}_0 = (k_F, 0)$) states.

**Original caption (arXiv:2209.10998 Fig. 3):** Various residues and their convergence with UV cutoff $k_\Lambda$ and momentum spacing $\delta_p$, with solid lines denoting extrapolation to $k_\Lambda \to \infty$, $\delta_p \to 0$ (parameters as in Fig. 2).

**Original caption (arXiv:2209.10998 Fig. 1):** Polaron-to-molecule phase transition within non-Gaussian variational states for $m_{\mathrm{imp}} = 5 m_{\mathrm{b}}$, $k_\Lambda = 5 k_F$, $\delta_p = k_F/8$. (a) Polaron dispersion shifting its minimum from $K_0 = 0$ to $K_0 = k_F$ as $(k_F a_{\mathrm{2D}})^{-1}$ increases; (b) predicted first-order transition near $(k_F a_{\mathrm{2D}})^{-1} = 1.37$; (c) quasiparticle residue $\mathcal{Z}$ remaining finite at $K_0 = 0$ while staying near zero at $K_0 = k_F$.

**gaussianx reproduction & limits:**

- **Setup:** Equal-mass calculations use `FermiPolaron2DRadial` ($k_\Lambda = 20 k_F$, $n_\Lambda = 8$, $\delta_p = k_F/20$ with $\delta_p = k_F/40$ checks, panels a–b), and the heavy-impurity transition uses `FermiPolaron2DCartesian` ($m_{\mathrm{imp}} = 5 m_b$, $k_\Lambda = 8 k_F$, $\delta_p = k_F/10$, panel c).
- **Agreement:** In panel (a), the polaron energy reaches its minimum $-0.7260\,E_F$ at $(k_F a_{\mathrm{2D}})^{-1} = 0.65$ (printed $-0.72\,E_F$), crosses the molecular branch at $x_c = 2.232$, $E = -0.352\,E_F$ at $\delta_p = k_F/40$ (printed $x_c \approx 2.2$, $-0.35\,E_F$; $x_c = 2.162$ at $\delta_p = k_F/20$), and reaches $-0.4957\,E_F$ on the molecular branch at $x = 4.0$ (printed $-0.496\,E_F$). Panel (b) matches published residues quantitatively ($\mathcal{Z}: 0.924 \to 0.474 \to 0.215 \to 0.066$, $\mathcal{Z}_B: 0.349 \to 0.845$, $\mathcal{Z}_M: 0.762 \to 0.846$). In panel (c), the global minimum jumps discontinuously from $K_0 = 0$ to $K_0 = k_F$ at $x_c = 1.551$.
- **Limits & errata:** In panel (c), the heavy-impurity crossing $x_c = 1.551$ lies above the printed $1.37$ because the Cartesian disk uses $k_\Lambda = 8 k_F$ and $\delta_p = k_F/10$ (published Fig. 1 uses $k_\Lambda = 5 k_F$, $\delta_p = k_F/8$). Eq. (13) of arXiv:2209.10998 prints a positive sign on the inter-channel recoil exchange term, whereas the exact energy functional Eq. (22) and `jax.grad` confirm the minus sign $-\frac{1}{2m_{\mathrm{imp}}}$.

</div>
</div>

## Figure 4 — 2D Polaronic Ramsey and Molecular RF Spectroscopy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Figs. 5 &amp; 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)
[![Published 2209.10998 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig4_2d_ramsey_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_fig4_2d_ramsey_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 5):** Polaronic spectral properties. Left and right panels correspond to the polaronic ground state $(k_F a_{\mathrm{2D}})^{-1} = 1$ and the molecular ground state $(k_F a_{\mathrm{2D}})^{-1} = 4$, respectively. Panels (c) and (f) display the evolution of the real-space density $\delta\rho(r, t) = \rho(r, t) - \rho(r, 0)$ in units of $k_F^2$ ($m_{\mathrm{imp}} = m_{\mathrm{b}}$, $k_\Lambda = 20 k_F$, $\delta_p = k_F/40$, $n_\Lambda = 8$).

**Original caption (arXiv:2209.10998 Fig. 6):** Same as Fig. 5, showing molecular spectral properties with initial dimer scattering length $(k_F a_X)^{-1} = 4$.

**gaussianx reproduction & limits:**

- **Setup:** Real-time equal-mass 2D spectroscopy ($k_\Lambda = 20 k_F$, $\delta_p = k_F/20$, $n_\Lambda = 6$, $T E_F = 18.0$, broadening $\eta = 0.20\,E_F$) is integrated with the coupled Woodbury midpoint propagator in the exact static two-body eigenbasis.
- **Agreement:** Across all four trajectories, unitarity holds to $\le 6.9\times 10^{-13}$ and energy drift remains $\le 1.4\times 10^{-4}$ despite the stiff UV kinetic scale $k_\Lambda^2/(2m_r) = 800\,E_F$. Polaronic Ramsey (panels a–d) reproduces the attractive ($-2.62\,E_F$) and repulsive ($+1.75\,E_F$) peaks at $x = 1$ ($|S(T)| = 0.526$) as well as the simultaneous molecular ($-32.3\,E_F$), attractive polaron ($-30.85\,E_F$), and repulsive polaron ($+1.73\,E_F$) resonances at $x = 4$ ($|S(T)| = 0.705$). Molecular RF (panels e–h) reproduces the molecular peak at $-1.88\,E_F$ with broad positive tail at $x = 1$ ($|S_B(T)| = 0.364$) and the high-contrast coherent oscillation at $-32.30\,E_F$ ($|S_B(T)| = 0.831$) at $x = 4$.
- **Limits & errata:** Published Figs. 5 and 6 use finer radial resolution ($\delta_p = k_F/40$, $n_\Lambda = 8$); the real-space density heatmaps of published panels (c, f) are omitted in the compact reproduction.

</div>
</div>
