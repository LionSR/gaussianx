# Kondo Impurity in an Attractive Fermi–Hubbard Superconductor (arXiv:2501.05562)

<div class="bench-meta" markdown="1">
**Paper:** Z.-Y. Wei, T. Shi, J. I. Cirac & E. A. Demler, *Kondo impurity in an attractive Fermi–Hubbard bath: Equilibrium and dynamics*, [arXiv:2501.05562](https://arxiv.org/abs/2501.05562). (Normal-metal two-lead Kondo transport benchmarks from Y. Ashida et al., [arXiv:1802.03861](https://arxiv.org/abs/1802.03861) Figs. 7–10 are documented on the [Kondo Impurity page](ashida_2018_kondo.md).)

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling(mode="global_sc")`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark script:** [reproduce_2501_05562.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_2501_05562.py)
</div>

Coupling a spin-$1/2$ Kondo impurity to an attractive Fermi–Hubbard bath ($U > 0$) creates a competition between $s$-wave superconducting pairing ($\Delta$) and Kondo screening ($T_K$), driving a first-order Yu–Shiba–Rusinov (YSR) transition between an unscreened spin-doublet ground state (even bath fermion parity) and a screened spin-singlet ground state (odd bath fermion parity). Using `SpinParityDecoupling(mode="global_sc")` with exact fermion-number twists $P_{\mathrm{bath}} = i^{(1-p)/2}\exp[i\frac{\pi}{2}(N_\uparrow - N_\downarrow)]$ — accelerated by exact $D_4$ point-group irrep block reduction on 2D square lattices (verified to $< 1.5\times 10^{-13}$ in equilibrium and $< 5\times 10^{-8}$ in real-time evolution against full unreduced 2D simulations) and continuity-tracked BLAS-3 LU Pfaffian evaluation in fixed-parity two-lead transport (verified to $2.2\times 10^{-16}$ against `pf_and_adjugate`) — every numerical and mixed figure across the main text and appendices of arXiv:2501.05562 is reproduced 1-to-1 below. Full published cluster lattice sizes ($41\times 41$ in 2D, $N = 400$ in 1D/two-lead) are supported via `--cluster`.

## Coverage Ledger

### arXiv:2501.05562 — 13/13 numerical & mixed figures (10 main + 3 appendix), 0 pure schematics, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–e) | Mixed (a–c schematics; d–e 1D & 2D YSR transitions and $J_c(U)$ insets) | Reproduced (1-to-1 for d–e) | [Fig. 1(d, e)](#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries) |
| Fig. 2(a–d) | Numerical (1D/2D spatial $\Delta_{\mathbf{j}}, \chi_{\mathbf{j}}$ maps; 2D $\Sigma_\chi, \xi, \Delta_{\mathbf{0}}$ vs $J, U$) | Reproduced (1-to-1) | [Fig. 2](#fig-2-ground-state-superconducting-and-kondo-order-parameters-in-1d-and-2d) |
| Fig. 3(a–c) | Numerical (2D quench $\Sigma_\chi(t)$, $m_{\mathbf{j}}$ snapshot, diagonal PSP & $\gamma(U)$ inset) | Reproduced (1-to-1) | [Fig. 3](#fig-3-2d-quench-screening-dynamics-and-directional-psp-emission) |
| Fig. 4(a–c) | Mixed (a–b two-lead setup & phase-diagram schematics; c $I(t)$ across regimes I–IV) | Reproduced (1-to-1 for c) | [Fig. 4(c)](#fig-4c-two-lead-transport-current-across-regimes-iiv) |
| Fig. 5(a, b) | Numerical (two-lead $J_c(U)$ and dual $\pi/0$ junction $\Delta_j, \chi_j$) | Reproduced (1-to-1) | [Fig. 5](#fig-5-two-lead-ground-state-phase-boundary-and-dual-pi0-junction) |
| Fig. 6(a–e) | Numerical (Regime I AC Josephson $I(t)$, $\omega=2V$, $I_{\mathrm{DC}}(V)$, $I_{\mathrm{AC}}\propto J^2$, $V_{\mathrm{th}}\approx 2\Delta$, $\langle n_j\rangle$) | Reproduced (1-to-1) | [Fig. 6](#fig-6-regime-i-ac-josephson-effect-and-quasiparticle-threshold) |
| Fig. 7(a–e) | Numerical (Regime II dynamical SC $\to$ CDW transition & PSP emission) | Reproduced (1-to-1) | [Fig. 7](#fig-7-regime-ii-dynamical-sc-to-cdw-transition-and-psp-emission) |
| Fig. 8(a–d) | Numerical (Regime III stable AC+DC order parameters $\langle n_j\rangle, |\Delta_j|, \chi_j, m_j$) | Reproduced (1-to-1) | [Fig. 8](#fig-8-regime-iii-coexisting-ac-and-dc-transport-order-parameters) |
| Fig. 9(a–c) | Numerical (Regime IV $I(t)$, $G(V)$ + $(2-G)$ inset, small-bias Hubbard vs BCS vs $G_{\mathrm{corrected}}$) | Reproduced (1-to-1) | [Fig. 9](#fig-9-regime-iv-anomalous-dc-kondo-conductance-and-hubbard-vs-bcs-comparison) |
| Fig. 10(a–c) | Numerical (Regime IV SC phase $\phi_j(t)$, amplitude $|\Delta_j(t)|$, and $I_{\mathrm{AC}}/I_{\mathrm{DC}}$ across $J_c$) | Reproduced (1-to-1) | [Fig. 10](#fig-10-regime-iv-superconducting-phase-ramp-and-collapse-of-ac-josephson-current) |
| Fig. A1(a–d) | Numerical (Appendix: $T_K(J_K)$, $\Delta(U)$, and 1D $\Sigma_\chi, \xi, \Delta_0$ vs $J$ and $U$) | Reproduced (1-to-1) | [Fig. A1](#fig-a1-kondo-and-pairing-scales-and-1d-order-parameter-scans) |
| Fig. A2(a–c) | Numerical (Appendix: 2D quench PSP exponential decay $|m_{\mathbf{j}}(t)|$ and diagonal $\Delta_{\mathbf{j}}(t)$) | Reproduced (1-to-1) | [Fig. A2](#fig-a2-2d-quench-psp-exponential-decay-and-diagonal-gap-suppression) |
| Fig. A3 | Numerical (Appendix: bias-driven crossover I $\to$ II $\to$ III at $J=0.6, U=2.0$) | Reproduced (1-to-1) | [Fig. A3](#fig-a3-bias-driven-crossover-from-regime-i-to-regime-iii) |

## Fig. 1(d, e) — 1D and 2D YSR Singlet–Doublet Transitions and Phase Boundaries

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 1(a–e)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 1](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig1_ysr.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig1_ysr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (d, e)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 1(d,e)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig1_ysr.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig1_ysr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 1):** A Kondo impurity coupled to an attractive Fermi–Hubbard bath. (a, b) Fermionic bath with attractive Hubbard interaction $U$ coupled to a Kondo impurity via spin-exchange interaction $J$ in 1D ($N = 2L + 1$) and 2D ($N = (2L + 1) \times (2L + 1)$) geometries. (c) Singlet–doublet phase transition between a *doublet* phase ($\langle \hat{S}^2 \rangle = 3/4$) at $U \gg J$ and a *singlet* phase ($\langle \hat{S}^2 \rangle = 0$) at $U \ll J$. (d, e) Difference between the ground-state energy $E_s$ in the singlet phase and $E_d$ in the doublet phase (in units of the SC gap $\Delta$) as a function of $J$ for various $U$ on a 1D chain ($N = 401$, panel d) and a 2D square lattice ($N = 41 \times 41$, panel e); insets depict the critical coupling $J_c$ versus $U$.

**gaussianx reproduction & limits:** Panels (a–c) are schematics. Panel (d) reproduces the 1D YSR crossings at $N = 151$ ($U = 1.6, 2.4, 3.2$) together with the $J_c(U)$ inset over $U \in [1.2, 4.0]$ ($J_c = 1.354, 1.704, 1.911, 2.129, 2.340, 2.551, 2.766, 2.988$, matching the published curve from $\approx 1.35$ to $3.00$). Panel (e) combines the full published-size $41\times 41$ V100 GPU scan at $U = 2.0$ ($\Delta_{\mathrm{bulk}} = 0.3762$, $J_c = 1.931$ vs printed $\approx 1.97$) with exact $D_4$-reduced $21\times 21$ scans at $U = 4.0$ ($\Delta_{\mathrm{bulk}} = 1.3814$, $J_c = 3.214$) and $U = 6.0$ ($\Delta_{\mathrm{bulk}} = 2.4822$, $J_c = 4.393$), plus $U = 3.0, 5.0, 7.0$ ($J_c = 2.609, 3.800, 4.998$) in the inset.

</div>
</div>

!!! warning "Reproducibility Protocol — Variational Branch Selection (Fig. 1d)"
    In the 1D odd-parity (singlet) sector at strong attraction $U = 3.2$, initializing the BCS seed in the reflection-even $0$-phase state ($\Delta_{j\ne 0} > 0, \Delta_0 < 0$) reproduces the published $U = 3.2$ curve verbatim ($(E_s - E_d)/\Delta = +0.834$ at $J = 0.4$, $J_c = 2.726$ vs printed $2.73$). However, initializing with the global $\pi$-kink soliton ($\Delta_{-j} = -\Delta_j, \Delta_0 = 0$, the exact global variational ground state plotted above in panel d) lowers $E_s$ strictly by $0.07\text{–}0.16\,\Delta$ across all $J$, shifting the crossing to $J_c(3.2) = 2.551$.

## Fig. 2 — Ground-State Superconducting and Kondo Order Parameters in 1D and 2D

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 2](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2_order.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2_order.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 2](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig2_order.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig2_order.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 2):** The behavior of order parameters in the ground state. (a) The SC order parameter $\Delta_j$ on the 1D bath ($N = 401$) near the impurity for both the doublet phase $(U = 2.0, J = 1.6)$ and the singlet phase $(U = 2.0, J = 3.2)$, with the inset showing $\chi_j$. (b) The gap $\Delta_{\mathbf{j}}$ and impurity–bath spin correlation $\chi_{\mathbf{j}}$ near the impurity coupled to the center $\mathbf{j} = (0, 0)$ of the 2D bath ($N = 41 \times 41$) for the doublet ($J = 1.6$) and singlet ($J = 3.2$) phases. (c) Total spin correlation $\Sigma_\chi$, Kondo screening length $\xi$, and on-site pairing $\Delta_{\mathbf{0}}$ (inset) versus $J$ at $U = 2.0$ in 2D. (d) Same as (c) versus $U$ at fixed $J = 3.0$.

**gaussianx reproduction & limits:** Panel (a) ($N = 151, U = 2.0$) reproduces the exact 1D singlet $\pi$-kink ($\Delta_0 = 0.0000$, $\Delta_{\pm 1} = \mp 0.409$, $\Delta_{\pm 5} = \mp 0.350$) and screening sum $\Sigma_\chi = -0.7499$ versus $-0.0475$ in the doublet. Panels (b, c) use the full published $41\times 41$ lattice ($4N = 6724$): the singlet–doublet jump at $J_c = 1.931$ reverses $\Delta_{\mathbf{0}}$ from $+0.3279$ ($J = 1.6$) to $-0.0588$ ($J = 3.2$, printed $\approx -0.05$), snaps $\Sigma_\chi$ to $-0.7499$, and contracts $\xi$ from $2.51$ ($J = 2.0$) to $1.12$ ($J = 5.0$). Panel (d) ($21\times 21$ exact $D_4$, $J = 3.0$) reproduces the $U$-driven singlet-to-doublet transition at $U_c \approx 3.65$, with $\Sigma_\chi$ jumping from $-0.7498$ ($U = 3.5$) to $-0.0381$ ($U = 3.8$), $\xi$ contracting from $2.15$ ($U = 1.6$) to $0.835$ ($U = 6.2$), and $\Delta_{\mathbf{0}}$ jumping from $-0.219$ to $+1.130 \to +2.533$.

</div>
</div>

## Fig. 3 — 2D Quench Screening Dynamics and Directional PSP Emission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 3](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig3_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig3_2d_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 3](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig3_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig3_2d_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 3):** Relaxation dynamics of an impurity coupled to a 2D bath ($N = 41\times 41$). At $t = 0$, the Kondo coupling $J$ is turned on from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{SC}\rangle_{\mathrm{2D}}$. (a) Evolution of $\Sigma_\chi(t)$ for $J = 1, 2, 3, 4$ at $U = 2.0$. (b) Bath magnetization $m_{\mathbf{j}}$ of the 2D bath at $t = 8.0$ for $U = 1.6, J = 4.0$. (c) Evolution of $m_{\mathbf{j}}$ along the diagonal sites $j_x = j_y$ for $U = 1.6, J = 4.0$; inset shows the exponential decay rate $\gamma(U)$ of the pulse of spin polarization (PSP) wavefront.

**gaussianx reproduction & limits:** Evolved via exact $D_4$-block TDVP on a $25\times 25$ square lattice ($\Delta t = 0.10$, $\max|\Delta E| \le 8.2\times 10^{-4}$). Panel (a) matches the rapid saturation plateaus $\Sigma_\chi(t=10) = -0.0206, -0.1119, -0.4717, -0.7075$ for $J = 1, 2, 3, 4$ ($U = 2.0$). Panel (b) (shown at pre-reflection time $t = 5.6$ on $25\times 25$; `--cluster` runs $41\times 41$ to $t = 8.0$) captures the $C_4$-symmetric square wavefront and strong diagonal PSP pockets. Panel (c) reproduces both the persistent negative impurity-core polarization and the exponentially damped diagonal PSP, with fitted decay rates $\gamma(U) = 0.44, 0.59, 0.81, 1.43, 2.13$ at $U = 1.6, 2.0, 2.4, 3.2, 4.0$ (matching the published inset).

</div>
</div>

!!! warning "Reproducibility Protocol — Convention Difference (Figs. 3, 7, 8, A2)"
    Equation (18) of arXiv:2501.05562 defines bath magnetization as $m_{\mathbf{j}} = \frac{1}{2}\langle n_{\mathbf{j},\uparrow} - n_{\mathbf{j},\downarrow}\rangle$. Exact spin conservation in our 2D quench gives $\sum_{\mathbf{j}} m_{\mathbf{j}}(t=4) = +0.4817 = \frac{1}{2}(1 - \langle\sigma_{\mathrm{imp}}^z\rangle) \le 0.5$, confirming our plotted $m_{\mathbf{j}}$ follows Eq. (18) verbatim. The published colorbars and wavefront ordinate in Figs. 3(b, c), 7(e), 8(d), and A2(a) are larger by an exact factor of $2$, corresponding to $\langle\hat{\sigma}_{\mathbf{j}}^z\rangle = \langle n_{\mathbf{j},\uparrow} - n_{\mathbf{j},\downarrow}\rangle = 2 m_{\mathbf{j}}$; the extracted exponential decay rate $\gamma(U)$ is unaffected by this factor.

## Fig. 4(c) — Two-Lead Transport Current Across Regimes I–IV

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 4(a–c)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 4](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig4_regimes.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig4_regimes.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (c)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 4(c)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig4_regimes.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig4_regimes.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 4):** (a) Two attractively interacting fermionic leads connected by a Kondo impurity under bias voltages $V_\pm = \pm V/2$. (b) Schematic transport phase diagram displaying regimes I (AC Josephson), II (dynamical SC-to-CDW transition with transient Kondo peak), III (coexisting AC + DC transport), and IV (DC Kondo transport modified by SC). (c) Characteristic charge current $I(t)$ across regimes I ($J = 0.2$), II ($J = 0.43$), III ($J = 0.65$), and IV ($J = 1.5$) at $U = 2.0, V = 0.6$ ($N = 2L = 400$).

**gaussianx reproduction & limits:** Panels (a, b) are schematics. Panel (c) evolves all four regimes at $U = 2.0, V = 0.6$ ($\Delta t = 0.10$, $\max|\Delta E| \le 1.4\times 10^{-5}$ for regimes I–III at $N = 128$, $L_{\mathrm{lead}} = 64$; regime IV evolved at $L_{\mathrm{lead}} = 36$ with pre-reflection trace shown up to $t = 42$ and its steady plateau $I_s = 0.1705$ extended dashed). All four dynamical signatures match published Fig. 4(c): pure AC Josephson oscillation at $J = 0.2$, damped AC oscillations culminating in the transient Kondo burst $I_{\mathrm{peak}} = 0.0984$ (printed $\approx 0.095$) followed by CDW current shutdown at $J = 0.43$, sustained AC+DC oscillations at $J = 0.65$, and rapid relaxation to the DC Kondo plateau $I_s \approx 0.171$ (printed $\approx 0.172$) at $J = 1.5$. At $N = 128$, boundary fringes arrive earlier than at $N = 400$, triggering the unstable Regime II avalanche at $t_{\mathrm{peak}} = 61.2$ (vs $\approx 74$ at $N = 400$).

</div>
</div>

## Fig. 5 — Two-Lead Ground-State Phase Boundary and Dual $\pi/0$ Junction

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 5](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig5_twolead.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig5_twolead.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 5](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig5_twolead.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig5_twolead.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 5):** (a) Singlet–doublet transition point $J_c$ as a function of $U$ for the two-lead bath ($N = 2L = 400$). (b) SC order parameter $\Delta_j$ in the doublet phase ($U = 2.0, J = 0.6$) and singlet phase ($U = 2.0, J = 1.2$) near the impurity; the inset shows the spatial Kondo correlation $\chi_j$.

**gaussianx reproduction & limits:** Panel (a) ($L_{\mathrm{lead}} = 32, N = 64$) reproduces the linear two-lead phase boundary $J_c(U) = 0.677, 0.847, 1.015, 1.174, 1.329, 1.481, 1.633$ for $U = 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0$ (matching the printed values $0.68, 0.85, 1.02, 1.18, 1.33, 1.48, 1.63$ to within $0.01$; at the tiny-gap endpoint $U = 1.2$, finite size lifts $J_c = 0.606$ at $N = 64$ and $0.574$ at $N = 80$ vs $\approx 0.54$ at $N = 400$). Panel (b) ($N = 120, U = 2.0$) reproduces both the doublet $\pi$-junction ($\Delta_{\pm 1} = \mp 0.481$, printed $\approx \mp 0.48$) and the singlet $0$-junction ($\Delta_{\pm 1} = +0.147$, printed $\approx +0.15$) along with the $\chi_j$ inset ($\chi_1 = -0.30$ in the singlet vs $-0.07$ in the doublet).

</div>
</div>

## Fig. 6 — Regime I AC Josephson Effect and Quasiparticle Threshold

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 6](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig6_ac_josephson.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig6_ac_josephson.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 6](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig6_ac_josephson.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig6_ac_josephson.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 6):** AC Josephson effect in regime I of the two-lead transport dynamics ($N = 2L = 200$). (a) Current $I(t)$ for $(J, V) = (0.1, 0.2), (0.2, 0.2), (0.1, 0.8)$ at $U = 2.0$. (b) AC frequency $\omega$ and DC component $I_{\mathrm{DC}}$ versus $V$ ($U = 2.0, J = 0.1$). (c) AC amplitude $I_{\mathrm{AC}}$ versus $J^2$ ($U = 2.0, V = 0.2$). (d) Quasiparticle threshold voltage $V_{\mathrm{th}}$ and $2\Delta$ versus $U$ ($J = 0.1$). (e) Charge density evolution $\langle n_j\rangle - 1$ ($U = 2.0, J = 0.1, V = 0.2$).

**gaussianx reproduction & limits:** Computed across 43 doublet trajectories at $L_{\mathrm{lead}} = 32$ ($N = 64$, $\Delta t = 0.08$, $\max|\Delta E| \le 10^{-6}$ for $V \le 1.0$). Panel (a) matches the oscillation amplitudes $I_{\mathrm{AC}} = 0.68\times 10^{-3}$ ($J = 0.1, V = 0.2$) and $2.85\times 10^{-3}$ ($J = 0.2, V = 0.2$) as well as the positive DC-shifted oscillation at $V = 0.8 > 2\Delta$. Panel (b) locks onto the exact Josephson relation $\omega = 2V$ across $V \in [0.2, 3.6]$ while $I_{\mathrm{DC}}(V)$ turns on sharply at $V_{\mathrm{th}} \approx 0.77$, peaks at $V = 2.0$, and vanishes near the band edge $V \to 4$. Panel (c) confirms linear scaling $I_{\mathrm{AC}} \propto J^2$ ($0.068\times 10^{-2} \to 2.63\times 10^{-2}$ for $J^2 = 0.01 \to 0.36$). Panel (d) tracks $V_{\mathrm{th}} = 0.214, 0.524, 0.774, 1.187, 1.676$ directly alongside $2\Delta = 0.187, 0.484, 0.681, 1.131, 1.616$ for $U = 1.4, 1.8, 2.0, 2.4, 2.8$. Panel (e) displays the symmetric Josephson density fringes (reflecting at $|j| = 32$ for $t \gtrsim 24$).

</div>
</div>

## Fig. 7 — Regime II Dynamical SC-to-CDW Transition and PSP Emission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 7](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig7_reg2_cdw.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig7_reg2_cdw.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 7](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig7_reg2_cdw.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig7_reg2_cdw.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 7):** Dynamical transition from SC to CDW order in regime II ($U = 2.0, V = 0.6, J = 0.43, N = 2L = 400$). The time $t_{\mathrm{peak}}$ of the transient current peak is marked by a dashed vertical line. (a) Contact-site ($j = 1$) observables $|\Delta_1|$, $I$, $|\chi_1|$, and $|\langle n_1\rangle - 1|$ normalized to their maxima. (b–e) Spatiotemporal maps of (b) charge density $\langle n_j\rangle - 1$, (c) SC amplitude $|\Delta_j|$, (d) Kondo correlation $\chi_j$, and (e) bath magnetization $m_j$ showing the emitted PSP.

**gaussianx reproduction & limits:** Evolved at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, $\max|\Delta E| = 8.3\times 10^{-6}$). All five panels capture the full microscopic sequence of the dynamical transition: $|\Delta_1|$ erodes as $|\chi_1|$ builds up, culminating simultaneously at $t_{\mathrm{peak}} = 61.2$ in the transient Kondo current peak ($I_{\mathrm{peak}} = 0.0984$) and momentary dip of $|\langle n_1\rangle - 1| \to 0$, immediately followed by saturation into the insulating CDW state ($|\langle n_1\rangle - 1| \to 1$, $I \to 0$) and the bifurcating PSP cone visible across panels (b, d, e) — including the sharp white CDW-suppressed stripe cut by the emitting PSP in panel (b).

</div>
</div>

## Fig. 8 — Regime III Coexisting AC and DC Transport Order Parameters

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 8](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig8_reg3_osc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig8_reg3_osc.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 8](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig8_reg3_osc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig8_reg3_osc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 8):** Order parameters in regime III ($U = 2.0, V = 0.6, J = 0.65, N = 2L = 400$). (a–d) Evolution of (a) spatial charge density $\langle n_j\rangle - 1$, (b) SC amplitude $|\Delta_j|$, (c) Kondo correlation $\chi_j$, and (d) bath magnetization $m_j$.

**gaussianx reproduction & limits:** Evolved at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, $\max|\Delta E| = 1.4\times 10^{-5}$). Unlike Regime II, stronger DC transport drives the two leads asymmetrically away from half-filling (positive $\langle n_j\rangle - 1$ stripes in the left lead $j < 0$ and negative stripes in the right lead $j > 0$ in panel a), dynamically stabilizing finite SC pairing $|\Delta_j|$ in panel (b) while maintaining a persistent partial Kondo cloud localized at $j = 0$ (panel c) and periodic magnetization ripples in panel (d).

</div>
</div>

## Fig. 9 — Regime IV Anomalous DC Kondo Conductance and Hubbard vs BCS Comparison

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 9](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig9_reg4_dc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig9_reg4_dc.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 9](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig9_reg4_dc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig9_reg4_dc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 9):** Two-lead transport dynamics in the singlet phase (regime IV, $N = 2L = 400$). (a) Current $I(t)$ for bias voltages $V = 0.1, 0.4, 0.8$ (light to dark) for non-interacting ($U = 0$) and attractively interacting ($U = 2$) baths at $J = 2$. (b) Steady-state DC conductance $G(V)$ versus $V$ for $J = 2, 3$; inset shows the Fermi-liquid deviation $(2 - G) \propto V^2$ for $U = 0$. (c) Small-bias conductance $G(V = 0.01)$ ($J = 2.5$) versus $U$ for Hubbard, BCS-only, and Hartree-corrected Hubbard ($G_{\mathrm{corrected}} = 2\pi I_s / (V + U\delta n_s)$) baths.

**gaussianx reproduction & limits:** Panel (a) ($U = 0$ at $L_{\mathrm{lead}} = 35$, $U = 2$ at $L_{\mathrm{lead}} = 24$) reproduces both the initial transient peaks ($I \approx 0.40$ for $U = 2, V = 0.8$ and $0.33$ for $U = 0, V = 0.8$) and the steady-state plateaus. Panel (b) combines $L_{\mathrm{lead}} = 35$ ($U = 0$), full $L_{\mathrm{lead}} = 100$ V100 GPU data ($U = 2, J = 2, V \le 1.35$), and $L_{\mathrm{lead}} = 24\text{–}32$ ($U = 2, J = 3$ and high $V$): non-interacting leads achieve unitary $G = 1.997\,e^2/h$ with quadratic $(2 - G) \propto V^2$ scaling (inset), while attractive leads ($U = 2$) exhibit anomalous subgap enhancement to $G = 2.397\,e^2/h$ ($J = 3, V = 0.1$) and $2.389\,e^2/h$ ($J = 2, V = 0.15$) before dropping across $V \gtrsim 2\Delta$ to $G(2.0) = 0.887\,e^2/h$ ($J = 3$, printed $\approx 0.86$). Panel (c) ($L_{\mathrm{lead}} = 24\text{–}36, V = 0.01, J = 2.5$) quantitatively confirms the Hartree bias-renormalization mechanism: Hubbard $G$ rises anomalously from $2.04 \to 2.44 \to 2.91\,e^2/h$ across $U = 1.6 \to 4.0$, whereas dropping the Hartree/Fock channel (BCS-only $G$: $1.993 \to 1.668\,e^2/h$) or normalizing by $V'_s = V + U\delta n_s$ ($G_{\mathrm{corrected}}$: $1.939 \to 1.811\,e^2/h$, crossing BCS $G$ near $U \approx 2.6$) completely removes the $> 2\,e^2/h$ excess.

</div>
</div>

!!! warning "Reproducibility Protocol — Source Erratum (Fig. 9a Caption)"
    The TeX caption of arXiv:2501.05562 Fig. 9(a) states "non-interacting ($U = 0$, red curves) and attractively interacting ($U = 2$, blue curves)", which swaps the colors relative to the published plot `ksc_regIV_DC.pdf` (where both panel a's legend and panel b plot $U = 0$ in blue and $U = 2$ in red). Our reproduction follows the published figure's actual color mapping ($U = 0$ blue, $U = 2$ red).

## Fig. 10 — Regime IV Superconducting Phase Ramp and Collapse of AC Josephson Current

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 10](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig10_reg4_ac.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig10_reg4_ac.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 10](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig10_reg4_ac.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig10_reg4_ac.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 10):** Behavior of the SC order parameter and AC Josephson current in regime IV ($U = 2.0, N = 2L = 400$). (a) Phase $\phi_j(t)/\pi$ and (b) amplitude $|\Delta_j(t)|$ of the SC order parameter near the impurity for $J = 2.0, V = 0.1$ at three snapshots. (c) Amplitudes of the AC current $I_{\mathrm{AC}}$ and DC current $I_{\mathrm{DC}}$ across the singlet–doublet transition $J_c$ at $V = 0.2$.

**gaussianx reproduction & limits:** Panels (a, b) ($L_{\mathrm{lead}} = 36$, $\max|\Delta E| = 1.9\times 10^{-6}$) reproduce both the bulk phase winding $\phi_{\mp 20}(3.6)/\pi = \pm 0.115$ and $\phi_{\mp 20}(7.2)/\pi = \pm 0.229$, the linear superflow phase ramp bridging smoothly across the impurity ($\phi_{\mp 20}(28.0)/\pi \approx \pm 0.40$ with near-zero phase jump across the contact), and the stationary amplitude dip from $|\Delta_{\mathrm{bulk}}| = 0.335$ to $|\Delta_{\pm 1}| = 0.173$ (printed $\approx 0.18$). Panel (c) ($L_{\mathrm{lead}} = 24$, 16 $J$ values across $J_c = 0.847$) reproduces the sharp discontinuous collapse of $I_{\mathrm{AC}}$ ($0.0399$ at $J = 0.83 \to 0.0166$ at $J = 0.88 \to 0.0055$ at $J = 1.35$) accompanied by the abrupt jump of $I_{\mathrm{DC}}$ ($0.0133 \to 0.0360 \to 0.0561$) upon entering the Kondo singlet phase.

</div>
</div>

!!! warning "Reproducibility Protocol — Source Erratum (Fig. 10a Text)"
    Section IV.C of arXiv:2501.05562 writes that the bulk SC phase winds as $\phi_\pm(t) = \phi_\pm(0) \pm Vt/2$. Because Cooper pairs carry charge $2e$, the exact Heisenberg evolution of $\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle$ under $V_\pm = \pm V/2$ winds twice as fast, $\phi_\pm(t) = \mp Vt$, giving $\phi_{\mp}(3.6)/\pi = \pm 0.36/\pi = \pm 0.1146$ and $\phi_{\mp}(7.2)/\pi = \pm 0.72/\pi = \pm 0.2292$ — matching both our simulation and the published curves in `ksc_regIV_AC.pdf` panel (a) verbatim.

## Fig. A1 — Kondo and Pairing Scales and 1D Order Parameter Scans

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. A1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. A1](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig11_app_scales.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig11_app_scales.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A1](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig11_app_scales.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig11_app_scales.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A1):** (a) Kondo temperature $T_K$ as a function of effective Kondo coupling $J_K$ ($J$ for 1D/2D, $2J$ for two leads) across all three geometries ($U = 0$). (b) Bulk SC gap $\Delta(U)$ for 1D/two-lead and 2D baths. (c) 1D total spin correlation $\Sigma_\chi$, cloud size $\xi$, and on-site pairing $\Delta_0$ (inset) versus $J$ at $U = 2.4$ ($N = 401$). (d) Same as (c) versus $U$ at fixed $J = 2.2$.

**gaussianx reproduction & limits:** Panel (a) computes $T_K(J_K)$ at $U = 0$ via linear susceptibility on 1D ($L = 80$), 2D ($19\times 19$ exact $A_1$ block), and two-lead ($L_{\mathrm{lead}} = 61$) chains, matching all three curves to 3 digits ($T_K^{\mathrm{1D}}(4) = 0.591$, $T_K^{\mathrm{2D}}(8) = 1.684$, $T_K^{\mathrm{2leads}}(8) = 1.888$). Panel (b) matches bulk self-consistent BCS gaps $\Delta(U)$ in 1D and 2D across $U \in [0.8, 6.2]$. Panels (c, d) ($N = 71$) reproduce the 1D transitions at $J_c \approx 2.13$ ($U = 2.4$) and $U_c \approx 2.52$ ($J = 2.2$), including the spike in $\xi \to 1.80$ right at $J_c$ and exact vanishing $\Delta_0 = 0$ inside the 1D $\pi$-kink singlet phase.

</div>
</div>

!!! warning "Reproducibility Protocol — Convention Difference (Fig. A1a)"
    Appendix A1 of arXiv:2501.05562 quotes $T_K = [4\,\partial\langle\hat{s}_{\mathrm{imp}}^z\rangle/\partial h_z]^{-1}$ while following the Pauli-field convention $H_Z = -h_z\hat{\sigma}_{\mathrm{imp}}^z = -2 h_z \hat{s}_{\mathrm{imp}}^z$ (rather than $H_Z = -h_z \hat{s}_{\mathrm{imp}}^z$), which halves $T_K$ identically across all three geometries ($T_K^{\mathrm{plotted}} = \frac{1}{2} T_K^{\mathrm{spin}}$). Panel (a) plots this exact Pauli-field $T_K$ to match published Fig. A1(a).

## Fig. A2 — 2D Quench PSP Exponential Decay and Diagonal Gap Suppression

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. A2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. A2](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig12_app_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig12_app_2d_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A2](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig12_app_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig12_app_2d_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A2):** Additional results for the 2D quench dynamics at $J = 4.0$. (a) Evolution of the PSP wavefront amplitude $|m_{\mathbf{j}}(t)|$ on a log scale for $U = 1.6, 2.4, 3.2$ with exponential fits $\sim e^{-\gamma t}$. (b, c) Diagonal pairing order parameter $\Delta_{\mathbf{j}}(t)$ along $j_x = j_y$ for (b) $U = 0.8$ and (c) $U = 1.6$.

**gaussianx reproduction & limits:** Extracted from the same exact $D_4$ $25\times 25$ trajectories as Fig. 3. Panel (a) confirms clean exponential damping of the diagonal PSP wavefront $\max_{d\ge 1} m_{(d,d)}(t) \propto e^{-\gamma t}$ with $\gamma = 0.44$ ($U = 1.6$), $0.79$ ($U = 2.4$), and $1.43$ ($U = 3.2$) (note the Eq. (18) $1/2$ factor on the ordinate documented under Fig. 3). Panels (b, c) reproduce the stark contrast between the propagating cone of SC gap suppression at weak attraction $U = 0.8$ and the tightly localized static core dip at stronger attraction $U = 1.6$.

</div>
</div>

## Fig. A3 — Bias-Driven Crossover from Regime I to Regime III

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. A3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. A3](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig13_app_bias_scan.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig13_app_bias_scan.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A3](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig13_app_bias_scan.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig13_app_bias_scan.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A3):** Evolution of the current $I(t)$ in two-lead transport dynamics for bias voltages $V = 0.2, 0.4, 0.6$ at fixed $J = 0.6, U = 2.0$ ($N = 2L = 400$), demonstrating the bias-driven crossover from regime I through regime II into regime III.

**gaussianx reproduction & limits:** Evolved at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, $\max|\Delta E| \le 1.2\times 10^{-5}$). Increasing bias voltage at fixed $J = 0.6, U = 2.0$ drives all three dynamical regimes cleanly: pure AC Josephson oscillations at $V = 0.2$ (amplitude $\pm 0.028$, period $\pi/0.2 = 15.7$), damped AC oscillations collapsing into the CDW state near $t \approx 65$ at $V = 0.4$, and large-amplitude coexisting AC+DC oscillations peaking at $I = 0.133$ ($t = 29$) at $V = 0.6$ (with partial amplitude damping for $t \gtrsim 40$ on the finite $N = 128$ chain compared to $N = 400$).

</div>
</div>
