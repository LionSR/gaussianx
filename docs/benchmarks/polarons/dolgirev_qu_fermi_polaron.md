# Fermi polarons in one and two dimensions { #1d-and-2d-leelowpines-fermi-polarons-arxiv200802416-220910998 }

<!-- illustration: fermi-polaron -->

<div class="bench-meta" markdown="1">
<span class="scope">Smaller system</span> In the 1D Ramsey calculation (Fig. 3), the bath has 151 fermions here and 251 in the paper.

<details markdown="1">
<summary>Dolgirev et al. (2021) and Qu et al. (2022) · Methods and code</summary>

**Papers:** P. E. Dolgirev, Y.-F. Qu, M. B. Zvonarev, T. Shi & E. Demler, *Emergence of a sharp quantum collective mode in a one-dimensional Fermi polaron*, Phys. Rev. X **11**, 041015 (2021), [arXiv:2008.02416](https://arxiv.org/abs/2008.02416); Y.-F. Qu, P. E. Dolgirev, E. Demler & T. Shi, *Efficient variational approach to the Fermi polaron problem in two dimensions, both in and out of equilibrium*, [arXiv:2209.10998](https://arxiv.org/abs/2209.10998).

**gaussianx modules:** `gaussianx.models.fermi_polaron` (`FermiPolaron1D`, `FermiPolaron2DRadial`, `FermiPolaron2DCartesian`), `gaussianx.gaussian.fermions`, `gaussianx.observable.spectra` · **Benchmark scripts:** [benchmarks/fermi_polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/fermi_polaron)

**Compute:** Single CPU workstation (float64) & 1× NVIDIA V100 GPU (float64) · 1D benchmarks (`2008.02416`, $N \le 201$): 218.9 s (104.8 s + 114.1 s) on CPU · 2D benchmarks (`2209.10998`): 175.4 s on CPU ($\delta_p = k_F/20$) and 7 m 52 s on 1× V100 GPU at full resolution (radial $\delta_p = k_F/40$, Cartesian $k_\Lambda = 8 k_F, \delta_p = k_F/10$).

</details>

</div>

## Coverage Summary

| Paper | Total Figures (Tables) | Numerical Figures | Schematics | Compared |
|:--|:--:|:--:|:--:|:--:|
| **arXiv:2008.02416** (PRX **11**, 041015) | 10 (0 tables) | 10 (Figs. 1–10; Fig. 3a–b schematic) | 0 pure schematics | **10 / 10** |
| **arXiv:2209.10998** | 7 (0 tables) | 6 (Figs. 1, 2a, 3, 5, 6, 7; Fig. 2b–c schematic) | 1 (Fig. 4) | **6 / 6** |

### Figure-by-Figure Status

| Paper | Figure | Type | Status | Reproduction Summary |
|:--|:--|:--|:--|:--|
| `2008.02416` | [Fig. 1](#2008-fig1) | Numerical | Compared | 5 panels: repulsive $\gamma=+5$ magnon/plasmon dispersion ($N=51,101$ vs. BA), 2D RPA DOS $\nu(\omega,Q)$, $Q=0$ & $Q^*$ cuts ($\omega_{k_F}t_F = 0.720$), and mass-ratio scan $M/m \in [0.5, 2.25]$. |
| `2008.02416` | [Fig. 2](#2008-fig2) | Numerical | Compared | Soft quench $\gamma = 6 \to 5$ at $Q^* \approx 1.06 k_F$: $\delta G_2(x,t)$ dipole map and $x_0 k_F = -1.5$ oscillation $(-0.647, +0.545)\times 10^{-2}$ with Fourier peak at $\omega_{k_F}$. |
| `2008.02416` | [Fig. 3](#2008-fig3) | Mixed (a–b schematic, c–f numerical) | <span class="scope">Partial · 151 vs 251 fermions</span> | Ramsey $\mathcal{S}(t)$ and RF $\mathcal{A}_\omega$ at $N=151$, $T=140\,t_F$ for $Q=0$ ($R_0 = 0.6336$) and $Q=k_F$ ($R_{k_F} = 7.81\times 10^{-3}$), resolving the double-peak cusp + collective peak at $\omega_{\mathrm{pm}}$. |
| `2008.02416` | [Fig. 4](#2008-fig4) | Numerical | Compared | Attractive $\gamma = -5$ dispersion ($N=51,101$, $\Lambda=10k_F$) vs. exact McGuire BA cusp ($0.8420$ vs. $0.8339$ at $Q=k_F$). |
| `2008.02416` | [Fig. 5](#2008-fig5) | Numerical | Compared | Static pair correlator $G_2(x)$ for $\gamma = +10$ ($Q=0, k_F$) and $\gamma = -10$ ($Q=0$) at $N=51, \Lambda=15k_F$ with exact Hellmann–Feynman BA $G_2(0)$. |
| `2008.02416` | [Fig. 6](#2008-fig6) | Numerical | Compared | Sylvester-determinant impurity momentum distribution $n_k(Q)$ for $\gamma = \pm 10$, $Q = 0, 0.8 k_F$ ($\sum_k n_k = 1.000000$). |
| `2008.02416` | [Fig. 7](#2008-fig7) | Numerical | Compared | Quantum flutter $P_{\mathrm{imp}}(t)$ ($\gamma=10, N=51$) and host-gas $\Delta n_k(t)$ at $t = 5 t_F$ and $25 t_F$ ($\gamma=5, N=31, Q=1.35k_F$). |
| `2008.02416` | [Fig. 8](#2008-fig8) | Numerical | Compared | All 3 panels: orthogonality catastrophe $\log R$ vs. $\log L$ ($\alpha(M=m)=0.1050 < \alpha(M=\infty)=0.1250$), plus $E_0/E_F$ and $m_{\mathrm{eff}}/m$ vs. $\gamma \in [-10,10]$ ($\Lambda=5,10k_F$ vs. BA). |
| `2008.02416` | [Fig. 9](#2008-fig9) | Numerical | Compared | 6-panel 2D RPA DOS maps and $Q=0, Q^*$ cuts for light ($M=0.5m$, $\omega_{k_F}t_F = 0.535$) and heavy ($M=2m$, $\omega_{k_F}t_F = 0.835$) impurities. |
| `2008.02416` | [Fig. 10](#2008-fig10) | Numerical | Compared | 2D collective-mode DOS map $\nu_\omega(Q^* \approx k_F)$ vs. $(M/m, \omega t_F)$ across $M/m \in [0.5, 2.0]$. |
| `2209.10998` | [Fig. 1](#2209-fig1) | Numerical | Compared | Heavy impurity $m_{\mathrm{imp}} = 5 m_b$ on exact paper Cartesian grid ($k_\Lambda = 5k_F, \delta_p = k_F/8$, 5013 modes): first-order jump $K_0 = 0 \to k_F$ at $x_c = 1.375$ (paper: $1.37$). |
| `2209.10998` | [Fig. 2](#2209-fig2) | Mixed (a numerical, b–c schematic) | Compared (a) | Equal-mass radial polaron vs. molecule energy on exact grid ($k_\Lambda = 20k_F, \delta_p = k_F/40, n_\Lambda=8$): polaron min $-0.7260\,E_F$, crossing $x_c = 2.232$ (paper: $\approx 2.2$). |
| `2209.10998` | [Fig. 3](#2209-fig3) | Numerical | Compared | Residues $\mathcal{Z}$ (molecular & polaronic inset), $\mathcal{Z}_B$, and Yosida $\mathcal{Z}_M$ across all 3 grids $(k_\Lambda/k_F, k_F/\delta_p) \in \{(40,20),(20,40),(40,40)\}$ + continuum extrapolation. |
| `2209.10998` | Fig. 4 | Schematic | Excluded (schematic) | Conceptual diagram of the polaronic Ramsey and molecular RF experimental protocols. |
| `2209.10998` | [Fig. 5](#2209-fig5) | Numerical | Compared | 3×2 polaronic Ramsey $S(t)$, $\mathcal{A}(\omega)$, and real-space density heatmaps $\delta\rho(r,t)$ at $(k_F a_{\mathrm{2D}})^{-1} = 1$ ($\max\delta\rho = 2.90\,k_F^2$) and $4$ ($\max\delta\rho = 1.70\,k_F^2$). |
| `2209.10998` | [Fig. 6](#2209-fig6) | Numerical | Compared | 3×2 molecular RF $S_B(t)$, $\mathcal{A}_B(\omega)$, and real-space density heatmaps $\delta\rho(r,t)$ at $x = 1$ ($\min\delta\rho = -12.45\,k_F^2$) and $4$ ($\min\delta\rho = -0.404\,k_F^2$). |
| `2209.10998` | [Fig. 7](#2209-fig7) | Numerical | Compared | 2D radial $K_0=0$ collective-mode RPA DOS $\nu(\omega)$ for $g=0$ and $(k_F a_{\mathrm{2D}})^{-1} = 1, 4$, confirming smooth collapse onto the free continuum peaking at $\omega/E_F \approx 3.4$. |

A mobile impurity of mass $M$ (or $m_{\mathrm{imp}}$) interacts through contact attraction or repulsion with a spin-polarized Fermi sea. At fixed total momentum $\mathbf{Q}$ (or $\mathbf{K}_0$), the Lee–Low–Pines canonical transformation maps this system to an effective fermionic Hamiltonian with quartic momentum-recoil interactions. In the impurity rest frame, fermionic Slater-determinant Gaussian states already represent non-Gaussian correlated wavefunctions in the laboratory frame.

gaussianx supports 1D rings (`FermiPolaron1D`), 2D radial angular-momentum channels (`FermiPolaron2DRadial`), and 2D Cartesian disks at finite momentum (`FermiPolaron2DCartesian`). It finds ground states by Riemannian conjugate gradient descent on the Grassmannian manifold. Excitations use exact linearized RPA (verified to $< 10^{-12}$ against `tangent.linearize`), and real-time dynamics use implicit-midpoint Woodbury propagators.

!!! warning "Reproducibility Protocol — 1D RPA Collective Mode $\omega_{k_F}$ vs. $\omega_{\mathrm{pm}}$ Offset & Finite-$N$ Momentum Shift (`arXiv:2008.02416`)"
    - **$\omega_{k_F}$ vs. $\omega_{\mathrm{pm}}$ in Fig. 1(e):** Exact linearized Hartree–Fock RPA (`rpa_collective_modes_1d`, verified to $< 10^{-12}$ against `tangent.linearize`) runs at $\gamma = 5, N = 51, \Lambda = 5k_F$. Across $M/m \in [0.5, 2.25]$, the collective peak sits at $\omega_{k_F} t_F = 0.535, 0.640, 0.690\text{–}0.720, 0.740, 0.785, 0.815, 0.835, 0.860$. These values closely track the red RPA squares in published Figs. 1(b), 1(d), 1(e), 9, and 10. By contrast, the plasmon–magnon difference $\omega_{\mathrm{pm}} = E_p(k_F) - E_m(k_F) = 1.0 - E_m(k_F)$ equals $0.407, 0.498, 0.567, 0.620, 0.662, 0.695, 0.722, 0.745$. This matches published Fig. 1(a) ($\approx 0.56$) and the dashed vertical $\omega_{\mathrm{pm}}$ line in published Fig. 3(f) ($\approx 0.57$). Yet it sits systematically $\approx 0.13\,E_F$ below the linearized RPA peak across all $M/m$. The offset persists at $N = 101$ ($\omega_{k_F} = 0.705$ vs. $\omega_{\mathrm{pm}} = 0.586$). In published Fig. 1(e), grey diamonds labeled $\omega_{\mathrm{pm}}$ sit right on the RPA squares near $0.55\text{–}0.90$. Our Fig. 1(e) plots both exact curves.
    - **Finite-$N$ zero-group-velocity point $Q^*$ (Figs. 1b–e, 2, 9, 10):** On a finite odd-$N$ ring ($N = 51$), the magnon maximum $Q^*$ where $P_f(Q^*) = Q^*$ shifts by $O(1/N)$ to $Q^* \approx 1.03\text{–}1.06\,k_F$. At literal $Q = k_F$, the difference $Q - P_f$ has the opposite sign. We evaluate the RPA cuts and the Fig. 2 soft quench ($\gamma = 6 \to 5$) at $Q^*$. This reproduces the sharp RPA peak and the exact dipole sign and amplitude of Fig. 2.
    - **External comparison curves & finite-$N$ spectroscopy:** In `2008.02416`, external Bethe-ansatz curves for $G_2(x)$ (Fig. 5), $n_k(Q)$ (Fig. 6), and quantum flutter (Fig. 7) are literature reference overlays, not NGS outputs. The same holds for external DMC and Chevy-ansatz curves in `2209.10998` Fig. 2(a). Exact McGuire BA curves and points are still computed analytically in Figs. 1a, 4, 5, and 8. In Fig. 3(c–f), we use $N = 151$ instead of published $N = 251$. Both share the same $T = 140\,t_F$ window, well below the finite-size revival time $\pi N / 2 \approx 237\,t_F$.

!!! danger "Published Erratum — 2D Recoil Sign Typo & Discretization Conventions (`arXiv:2209.10998`)"
    - **Published equation typo:** Eq. (13) of `arXiv:2209.10998` prints a `+` sign on the inter-channel recoil exchange term. Both the exact energy functional Eq. (22) and `jax.grad` confirm the minus sign $-\frac{1}{2 m_{\mathrm{imp}}}$ that gaussianx implements.
    - **Molecular-branch Fermi-level reference & Cartesian cutoff:** In the radial $N_f + 1$ molecular sector (Fig. 2a), we subtract the discrete added Fermi-surface bin energy $\varepsilon_{N_F} = p_{N_F}^2 / (2 m_b)$ rather than continuum $E_F$. This removes a finite-$\delta_p$ offset of $\Delta x_c \approx 0.08$ at $\delta_p = k_F/20$ and gives $x_c = 2.232$ on the exact Fig. 2(a) grid ($\delta_p = k_F/40$). In Fig. 1, gaussianx uses a circular momentum disk $|\mathbf{k}| \le 5 k_F$ (`5013` modes, `N_F = 197`). This reproduces the heavy-impurity transition $x_c = 1.375$ (paper: $1.37$) and $(E_{k_F} - E_0)/E_F \in [-0.0148, +0.0380]$, with a $\approx 0.02$ shift in $\mathcal{Z}(0)$ relative to a square cutoff box.

---

## arXiv:2008.02416 — 1D Fermi Polaron & Sharp Quantum Collective Mode

### Fig. 1 — Repulsive Magnon Dispersion, 2D RPA DOS, and Collective-Mode Mass Scaling {#2008-fig1}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig1_main.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig1_main.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig1_main.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 1):** (a) Polaron energy–momentum relation—the magnon branch—for equal masses $M = m$ and the plasmon branch of the host Fermi sea, indicating the plasmon–magnon excitation energy $\omega_{\mathrm{pm}}$ at $k_F$. The variational NGS approach reproduces the exact Bethe ansatz result (solid line, McGuire 1965; Gamayun et al. 2019) at $\Lambda = 10 k_F$. (b) Density of states (DOS) of collective excitations as a function of frequency $\omega$ and total momentum $Q$ ($t_F = 1/E_F$). (c, d) Cuts of the DOS at $Q = 0$ and $Q = k_F$, with the dashed line indicating the sharp collective mode $\omega_{k_F}$. (e) Collective mode $\omega_{k_F}$ versus mass ratio $M/m$ compared against $\omega_{\mathrm{pm}}$ from (a) ($\gamma = 5$, $N = 51$, $\Lambda = 5 k_F$).

**gaussianx reproduction:** In (a), NGS matches exact McGuire BA to $0.6\%$ at $N = 101$ ($E_m(k_F) = 0.4304\,E_F$ vs. BA $0.4278\,E_F$; $0.4473\,E_F$ at $N = 51$). It also matches the finite-ring kinetic shift $4E_F/N$ at $Q = 2k_F$ ($0.0781$ at $N = 51$, $0.0395$ at $N = 101$). Panels (b–d) reproduce the V-shaped 2D RPA collective branch, the smooth $Q = 0$ continuum, and the sharp peak at $\omega_{k_F} t_F = 0.720$ near $Q^* = 1.036 k_F$. Panel (e) plots both the exact RPA peak $\omega_{k_F}$ ($0.535 \to 0.860$) and the dispersion gap $\omega_{\mathrm{pm}} = E_p - E_m$ ($0.407 \to 0.745$). They show the $\sim 0.13\,E_F$ offset noted above.

</div>
</div>

### Fig. 2 — Real-Time Soft Quench $\delta G_2(x, t)$ Dipole Oscillation {#2008-fig2}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig2_soft_quench.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig2_soft_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig2_soft_quench.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig2_soft_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 2):** Real-time dynamics of the two-point correlation function $\delta G_2(x, t) = G_2(x, t) - G_2(x, 0)$ following a soft interaction quench from $\gamma = 6$ to $\gamma = 5$ at total momentum $Q = k_F$ ($M = m$, $N = 51$, $\Lambda = 5 k_F$). (a) Spatiotemporal dipole oscillation of the fermion cloud around the impurity. (b) Time trace along the cut $x_0 k_F = -1.5$ and its Fourier transform (inset), peaking at the collective-mode frequency $\omega_{k_F}$.

**gaussianx reproduction:** We start from the converged $\gamma = 6$ ground state and evolve under $H_{\gamma=5}$ at $Q = 1.06 k_F \approx Q^*$. Unitary Woodbury midpoint steps ($\Delta t = 0.05\,t_F$, 500 steps) reproduce the parity-odd dipole wave in space and time ($\delta G_2 \in [-6.61, +6.62]\times 10^{-3}$). Panel (b) matches the $x_0 k_F = -1.5$ trace lobe for lobe ($\delta G_2 \times 10^2 \in [-0.647, +0.545]$). Its Fourier peak sits directly at $\omega_{k_F} / 2\pi$.

</div>
</div>

### Fig. 3(c–f) — Ramsey Interferometry $\mathcal{S}(t)$ and RF Absorption Spectra $\mathcal{A}_\omega$ {#2008-fig3}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig3_ramsey.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 151 vs 251 fermions</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 3(c-f)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig3_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig3_ramsey.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 3):** (a, b) Experimental cold-atom schematics preparing $|\mathrm{FS}\rangle \otimes |0, \downarrow\rangle$ and transferring the impurity into $|Q, \uparrow\rangle$. (c–f) Dynamical overlap $\mathcal{S}(t)$ and impurity absorption spectra $\mathcal{A}_\omega$ for $Q = 0$ (c, e) and $Q = k_F$ (d, f) ($\gamma = 5$, $\Lambda = 5 k_F$, $N = 251$, $T = 140 t_F$), with zero frequency aligned to ground-state oscillations.

**gaussianx reproduction:** `evolve_1d_ramsey` integrates to $T = 140\,t_F$ ($N = 151$, $\Delta t = 0.05\,t_F$, 2800 Woodbury steps). It conserves unitarity to $\le 8.5\times 10^{-13}$ and energy to $\le 4.3\times 10^{-4}$. At $Q = 0$, the residue is $R_0 = 0.6336$ and the spectrum $\mathcal{A}_\omega$ shows one sharp quasiparticle resonance at $\omega = 0$. At $Q = k_F$, $|\mathcal{S}(t)|$ drops rapidly over $t \lesssim 10 t_F$ onto a slowly decaying tail ($R_{k_F} = 7.81\times 10^{-3}$). Here $\mathcal{A}_\omega$ resolves both published peaks. A sharp lower threshold cusp sits near $\omega t_F \approx 0.18$ (height $1.01$). The broad collective resonance peaks at $\omega_{\mathrm{pm}} t_F = 0.59$ (height $1.13$).

</div>
</div>

### Fig. 4 — Attractive Polaron Dispersion ($\gamma = -5$) {#2008-fig4}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig4_attr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 4](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig4_attr.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig4_attr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 4):** Polaron energy–momentum relation for attractive coupling $\gamma = -5$ ($\Lambda = 10 k_F$), compared against the exact Bethe ansatz result (McGuire 1966; Gamayun et al. 2019).

**gaussianx reproduction:** `solve_1d_polaron` ($N = 51, 101$, $\Lambda = 10 k_F$) uses bidirectional continuation across the $Q = k_F$ branch crossing. It reproduces the sharp attractive cusp at $Q = k_F$. We find $E_m(k_F) = 0.8415\,E_F$ ($N = 51$) and $0.8420\,E_F$ ($N = 101$), within $1.0\%$ of exact McGuire BA ($0.8339\,E_F$). At $Q = 2k_F$, it matches the $O(1/N)$ finite-size offset ($0.0782$ at $N = 51$, $0.0396$ at $N = 101$).

</div>
</div>

### Fig. 5 — Static Impurity–Fermion Pair Correlator $G_2(x)$ ($\gamma = \pm 10$) {#2008-fig5}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig5_g2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig5_g2.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig5_g2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 5):** Comparison of the two-point static correlation function $G_2(x)$: solid (red) curves correspond to the non-Gaussian variational approach; dashed (black) lines represent Bethe ansatz results (McGuire 1965, 1966) for repulsion ($\gamma = 10$, left) and attraction ($\gamma = -10$, right) at $\Lambda = 15 k_F$ and $N = 51$.

**gaussianx reproduction:** `pair_correlator_1d` ($N = 51, \Lambda = 15 k_F$) reproduces the Friedel oscillations and all three contact regimes. At $\gamma = +10, Q = 0$, the contact value is $G_2(0) = 0.1136$ (exact Hellmann–Feynman BA: $0.1072$). At $\gamma = +10, Q = k_F$, contact drops to a near-node $G_2(0) = 1.31\times 10^{-4}$. At $\gamma = -10, Q = 0$, strong attractive bunching gives $G_2(0) = 4.215$ (BA: $5.107$), matching the printed finite-$\Lambda$ NGS peak ($\approx 4.2$).

</div>
</div>

### Fig. 6 — Laboratory-Frame Impurity Momentum Distribution $n_k(Q)$ ($\gamma = \pm 10$) {#2008-fig6}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig6_nk.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig6_nk.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig6_nk.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 6):** Comparison of the impurity momentum distribution function $n_k(Q)$: solid (red) curves correspond to variational simulations; dashed black lines are Bethe ansatz results (Gamayun et al. 2019) at $\Lambda = 15 k_F$ and $N = 51$ for $\gamma = 10$ (left) and $\gamma = -10$ (right).

**gaussianx reproduction:** `momentum_distribution_1d` uses an $O(N^3)$ Sylvester-determinant FFT. Across all four curves, it preserves exact probability normalization ($\sum_k n_k = 1.000000000000$) and the momentum sum rules. At $Q = 0.8 k_F$, the mean momentum is $\langle k\rangle / k_F = 0.1413$ for $\gamma = +10$ and $0.5736$ for $\gamma = -10$. For $\gamma = +10$, it reproduces the sharp asymmetric power-law edges at $k = +0.8 k_F$ and $-1.2 k_F$. For $\gamma = -10$, it reproduces the narrow symmetric peaks.

</div>
</div>

### Fig. 7 — Out-of-Equilibrium Quantum Flutter Dynamics {#2008-fig7}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 7](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig7_dynamics.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig7_dynamics.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 7](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig7_dynamics.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig7_dynamics.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 7):** Comparison of out-of-equilibrium dynamics after injecting a mobile impurity with initial momentum $P_{\mathrm{imp}}(0) = Q$ into a noninteracting Fermi sea. (a) Impurity momentum $P_{\mathrm{imp}}(t)$ for $\gamma = 10$, $M = m$, $Q/k_F \in \{1.0, 1.25, 1.6\}$ ($N = 51$, $\Lambda = 10 k_F$; solid lines NGS, dashed lines BA). (b, c) Change in host-gas momentum distribution $(n_k(t) - n_k(0))_{\mathrm{gas}} \times L / 2\pi$ at $t = 5 t_F$ and $t = 25 t_F$ for $\gamma = 5$, $N = 31$, $\Lambda = 10 k_F$, $Q = 1.35 k_F$.

**gaussianx reproduction:** Unitary Woodbury midpoint propagation reproduces the quantum flutter in panel (a). The overshoot minima $P_{\mathrm{imp}}/k_F = 0.157, 0.111, 0.023$ occur near $t \approx 2.3\text{–}3.5\,t_F$. By $t = 20\,t_F$, the momentum settles onto a nonzero asymptotic plateau of $0.14\text{–}0.18\,k_F$. In panels (b, c), the host-gas momentum shifts span $[-0.90, +1.42]$ at $t = 5\,t_F$ and $[-2.52, +2.12]$ at $t = 25\,t_F$. They match the published blue NGS markers point by point.

</div>
</div>

### Fig. 8 — Orthogonality Catastrophe, Ground-State Energy, and Effective Mass {#2008-fig8}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 8](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig8_residue.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 8](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig8_residue.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig8_residue.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 8):** Left: Quasiparticle residue $R$ as a function of system size $L$ at constant density for $\gamma = 5$ and $\Lambda = 5 k_F$ ($M = m$ vs. static $M = \infty$). Right: Ground-state energy $E_0 / E_F$ (top) and effective mass $m_{\mathrm{eff}} / m$ (bottom) versus $\gamma \in [-10, 10]$ for variational NGS ($\Lambda = 5 k_F, 10 k_F$, $N = 51$) compared against exact Bethe ansatz.

**gaussianx reproduction:** All three panels match published Fig. 8. On the left, power-law fits across $N \in \{25, 51, 101, 201\}$ give Anderson orthogonality exponents $\alpha(M = m) = 0.1050 < \alpha(M = \infty) = 0.1250$. On the right, raising the cutoff $\Lambda$ from $5 k_F$ to $10 k_F$ deepens $E_0(\gamma = -10)/E_F$ from $-4.231$ to $-4.906$ (toward BA $-5.818$). At $\gamma = +10$, we get $E_0(+10)/E_F = 0.783$ (BA $0.751$). The effective mass $m_{\mathrm{eff}}/m$ approaches the BA curve from both sides. We find $1.362$ (BA $1.399$) at $\gamma = -10$ and $1.893$ (BA $1.815$) at $\gamma = +10$.

</div>
</div>

### Fig. 9 — 2D Collective-Mode DOS Maps for $M = 0.5m$ and $M = 2m$ {#2008-fig9}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 9](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig9_dos_masses.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig9_dos_masses.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 9](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig9_dos_masses.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig9_dos_masses.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 9):** Density of states of collective excitations for a light impurity $M = 0.5m$ (a–c) and a heavy impurity $M = 2m$ (d–f), showing full $(\omega, Q)$ maps and cuts at $Q = 0$ and $Q = k_F$ ($\gamma = 5$, $N = 51$, $\Lambda = 5 k_F$).

**gaussianx reproduction:** Linearized RPA DOS maps (`rpa_collective_modes_1d`) match all six panels of published Fig. 9. For the light impurity ($M = 0.5m$), they capture the bright low-frequency arch at $\omega_{k_F} t_F = 0.535$ and the secondary shoulder near $0.75$. For the heavy impurity ($M = 2m$), they capture the sharper, higher-frequency collective resonance at $\omega_{k_F} t_F = 0.835$.

</div>
</div>

### Fig. 10 — Collective-Mode DOS vs. Impurity Mass Ratio $M/m$ {#2008-fig10}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2008.02416 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2008.02416 Fig. 10](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig10_dos_mass_map.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2008_fig10_dos_mass_map.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2008.02416 Fig. 10](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig10_dos_mass_map.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2008_fig10_dos_mass_map.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2008.02416 Fig. 10):** Density of states $\nu_\omega(Q = k_F)$ as a function of mass ratio $M/m \in [0.5, 2.0]$ and excitation frequency $\omega t_F$ ($\gamma = 5$, $N = 51$, $\Lambda = 5 k_F$), demonstrating persistence of the sharp collective mode away from the integrable equal-mass point $M = m$.

**gaussianx reproduction:** Warm-continued RPA sweeps at $Q^*$ cover 21 mass ratios in $[0.5, 2.0]$. They reproduce the continuous, bright collective-mode ridge. Its frequency rises monotonically from $\omega t_F \approx 0.55$ at $M/m = 0.5$, through $0.69$ at $M/m = 1.0$, to $0.84$ at $M/m = 2.0$.

</div>
</div>

---

## arXiv:2209.10998 — 2D Fermi Polaron in and out of Equilibrium

### Fig. 1 — Heavy-Impurity Polaron-to-Molecule Momentum Jump ($m_{\mathrm{imp}} = 5 m_b$) {#2209-fig1}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig1_heavy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 1](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig1_heavy.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig1_heavy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 1):** Polaron-to-molecule phase transition within non-Gaussian variational states for $m_{\mathrm{imp}} = 5 m_b$, $k_\Lambda = 5 k_F$, $\delta_p = k_F / 8$. (a) Polaron dispersion shifting its global minimum from $K_0 = 0$ to $K_0 = k_F$ as $(k_F a_{\mathrm{2D}})^{-1}$ increases; (b) predicted first-order transition near $(k_F a_{\mathrm{2D}})^{-1} = 1.37$; (c) quasiparticle residue $\mathcal{Z}$ remaining finite at $K_0 = 0$ while staying near zero at $K_0 = k_F$.

**gaussianx reproduction:** `FermiPolaron2DCartesian.box` uses the exact paper grid resolution ($k_\Lambda = 5 k_F, \delta_p = k_F / 8$, 5013 modes, $N_F = 197$). It compares all five dispersion curves in (a). In (b), the linear energy difference $(E_{k_F} - E_0)/E_F$ runs from $+3.795\times 10^{-2}$ ($x = 1.1$) to $-1.483\times 10^{-2}$ ($x = 1.5$). The first-order crossing occurs at $(k_F a_{\mathrm{2D}})^{-1}_c = 1.375$ (paper: $1.37$). Panel (c) matches the residue contrast: $\mathcal{Z}(0)$ drops from $0.314$ to $0.209$, while $\mathcal{Z}(k_F)$ stays near zero ($0.0115 \to 0.0066$).

</div>
</div>

### Fig. 2(a) — Equal-Mass 2D Polaron vs. Molecule Ground-State Energy Crossing {#2209-fig2}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 2](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig2_crossing.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared (a)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 2(a)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig2_crossing.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig2_crossing.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 2):** Comparison to existing methods. (a) Energies of polaronic and molecular states versus $(k_F a_{\mathrm{2D}})^{-1}$ for equal masses $m_{\mathrm{imp}} = m_b$ ($k_\Lambda = 20 k_F$, $\delta_p = k_F / 40$, $n_\Lambda = 8$), compared against diffusion Monte Carlo (Vlietinck et al.) and Chevy-ansatz calculations (Parish & Levinsen 2013); the NGS transition lies near $(k_F a_{\mathrm{2D}})^{-1} = 2.2$. (b, c) Conceptual schematics of polaronic and molecular states.

**gaussianx reproduction:** `FermiPolaron2DRadial` runs on the exact paper grid ($k_\Lambda = 20 k_F$, $\delta_p = k_F / 40$, $n_\Lambda = 8$). The polaronic branch hits a minimum of $-0.7260\,E_F$ at $x = 0.65$ (printed $-0.72\,E_F$). The polaron–molecule crossing sits at $(k_F a_{\mathrm{2D}})^{-1}_c = 2.232$ and $(E - E_{\mathrm{FS}} + E_B)/E_F = -0.3519$ (printed $\approx 2.2, -0.35$). At $x = 4.0$, the molecular energy is $-0.4957\,E_F$ (printed $-0.496\,E_F$).

</div>
</div>

### Fig. 3 — Quasiparticle and Molecular Residues: Grid Convergence & Continuum Extrapolation {#2209-fig3}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig3_residues.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 3](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig3_residues.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig3_residues.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 3):** Various residues and their convergence with UV cutoff $k_\Lambda$ and momentum spacing $\delta_p$, with solid lines denoting extrapolation to $k_\Lambda \to \infty$, $\delta_p \to 0$ ($m_{\mathrm{imp}} = m_b$, $n_\Lambda = 8$). (a) Molecular residue $\mathcal{Z}$ (and polaronic $\mathcal{Z}$ inset); (b) molecular overlap $\mathcal{Z}_B$ (and Yosida molecular residue $\mathcal{Z}_M$ inset).

**gaussianx reproduction:** We solve on all three paper grids $(k_\Lambda/k_F, k_F/\delta_p) \in \{(40, 20), (20, 40), (40, 40)\}$ and apply bilinear Richardson continuum extrapolation ($k_\Lambda \to \infty, \delta_p \to 0$). The continuum residues match every curve and inset at $x = 1, 2, 4$. Molecular $\mathcal{Z}$ vanishes rapidly ($0.045 \to 0.006 \to 0.0006$), while polaronic $\mathcal{Z}$ decays smoothly ($0.458 \to 0.208 \to 0.062$). Meanwhile, the molecular overlaps grow: $\mathcal{Z}_B = 0.317 \to 0.606 \to 0.830$ and $\mathcal{Z}_M = 0.714 \to 0.763 \to 0.832$.

</div>
</div>

### Fig. 5 — 2D Polaronic Ramsey Spectroscopy and Real-Space Density Dynamics $\delta\rho(r, t)$ {#2209-fig5}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig5_pol_ramsey.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 5](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig5_pol_ramsey.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig5_pol_ramsey.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 5):** Polaronic spectral properties. Left (a–c) and right (d–f) panels correspond to the polaronic ground state $(k_F a_{\mathrm{2D}})^{-1} = 1$ and the molecular ground state $(k_F a_{\mathrm{2D}})^{-1} = 4$, respectively. Panels (c) and (f) display the evolution of the real-space density $\delta\rho(r, t) = \rho(r, t) - \rho(r, 0)$ in units of $k_F^2$ ($m_{\mathrm{imp}} = m_b$, $k_\Lambda = 20 k_F$, $n_\Lambda = 8$).

**gaussianx reproduction:** `evolve_2d_radial_ramsey` ($k_\Lambda = 20 k_F, \delta_p = k_F / 20, n_\Lambda = 8, T E_F = 25$) conserves unitarity to $\le 9.6\times 10^{-13}$ and energy to $\le 2.3\times 10^{-5}$. At $x = 1$, we find $|S(T)| = 0.513$, with $\mathcal{A}(\omega)$ peaks at the attractive ($-2.63\,E_F$) and repulsive ($+1.80\,E_F$) polarons. The real-space fermion pileup in (c) reaches $\max\delta\rho = 2.90\,k_F^2$ (published $[0, 3]$ color scale). At $x = 4$, $|S(T)| = 0.726$ and $\mathcal{A}(\omega)$ resolves all three peaks: molecule ($-32.27\,E_F$), attractive polaron ($-30.87\,E_F$), and repulsive polaron ($+1.70\,E_F$). Rapid coherent beating in (f) reaches $\max\delta\rho = 1.70\,k_F^2$ (published $[0, 2]$).

</div>
</div>

### Fig. 6 — 2D Molecular RF Spectroscopy and Real-Space Density Dynamics $\delta\rho(r, t)$ {#2209-fig6}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig6_mol_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 6](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig6_mol_rf.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig6_mol_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 6):** Same as Fig. 5, showing molecular spectral properties starting from an initial tightly bound dimer with $(k_F a_X)^{-1} = 4$ ($m_{\mathrm{imp}} = m_b$, $k_\Lambda = 20 k_F$, $n_\Lambda = 8$).

**gaussianx reproduction:** We initialize `evolve_2d_radial_ramsey` in `molecular_wavefunction_radial(kind="B", inv_kFa_X=4.0)`. Evolution conserves unitarity to $\le 9.7\times 10^{-13}$ and energy to $\le 2.1\times 10^{-4}$. At $x = 1$, $|S_B(T)| = 0.351$, and $\mathcal{A}_B(\omega)$ peaks at $-1.88\,E_F$ with a broad positive continuum tail. Rapid dimer expansion depletes short-range density in (c) to $\min\delta\rho = -12.45\,k_F^2$ (published $[-12, 0]$ scale). At $x = 4$, $|S_B(T)| = 0.830$ oscillates coherently at $-32.30\,E_F$. Panel (f) shows weak density relaxation to $\min\delta\rho = -0.404\,k_F^2$ (published $[-0.5, 0]$).

</div>
</div>

### Fig. 7 — 2D Collective-Mode Density of States $\nu(\omega)$ at $K_0 = 0$ {#2209-fig7}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2209.10998 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2209.10998 Fig. 7](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig7_cm_dos.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/orig_2209_fig7_cm_dos.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2209.10998 Fig. 7](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig7_cm_dos.webp)](../../assets/benchmarks/dolgirev_qu_fermi_polaron/repro_2209_fig7_cm_dos.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2209.10998 Fig. 7):** Density of states $\nu(\omega)$ of collective excitations at $K_0 = 0$ for the noninteracting case $g = 0$ (solid black), the polaronic ground state $(k_F a_{\mathrm{2D}})^{-1} = 1$ (dashed yellow), and the molecular ground state $(k_F a_{\mathrm{2D}})^{-1} = 4$ (dotted teal), using $k_F = 10 \delta_p$, $k_\Lambda = 10 k_F$, $n_\Lambda = 10$.

**gaussianx reproduction:** We solve the exact 2D radial $K_0 = 0$ RPA problem in even and odd angular-momentum sectors. Diagonalization uses Cholesky symmetric reduction (Eqs. 28–31 of `2209.10998`). All three curves collapse onto the smooth free-fermion continuum. Their peaks sit at $\omega / E_F = 3.40, 3.35, 3.50$. Unlike 1D (`arXiv:2008.02416` Fig. 1), no sharp discrete collective peak appears.

</div>
</div>
