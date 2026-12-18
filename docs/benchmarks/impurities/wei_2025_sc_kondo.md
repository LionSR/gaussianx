# A Kondo impurity between superconductors { #kondo-impurity-in-an-attractive-fermihubbard-superconductor-arxiv250105562 }

<!-- illustration: josephson -->

Superconducting pairing competes with screening of the impurity spin. The transition occurs where the energies of the screened singlet and unscreened doublet cross.

<div class="bench-meta" markdown="1">
<span class="scope">Mixed sizes</span> Some panels use the published 41 × 41 lattice. Others use smaller baths or shorter leads. Separate large runs are listed under compute details.

<details markdown="1">
<summary>Wei, Shi et al. (2025) · Method and code</summary>

**Paper:** Z.-Y. Wei, T. Shi, J. I. Cirac & E. A. Demler, *Kondo impurity in an attractive Fermi–Hubbard bath: Equilibrium and dynamics*, [arXiv:2501.05562](https://arxiv.org/abs/2501.05562). (Normal-metal two-lead Kondo transport benchmarks from Y. Ashida et al., [arXiv:1802.03861](https://arxiv.org/abs/1802.03861) Figs. 7–10 are documented on the [Kondo Impurity page](ashida_2018_kondo.md).)

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling(mode="global_sc")`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark script:** [reproduce_2501_05562.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_2501_05562.py)

A spin-$1/2$ impurity couples to an attractive Fermi–Hubbard bath ($U > 0$). The competition between $s$-wave pairing ($\Delta$) and Kondo screening ($T_K$) drives a first-order Yu–Shiba–Rusinov (YSR) transition. The doublet has even bath parity and the singlet has odd bath parity.

`SpinParityDecoupling(mode="global_sc")` uses the exact fermion-number twist $P_{\mathrm{bath}} = i^{(1-p)/2}\exp[i\frac{\pi}{2}(N_\uparrow - N_\downarrow)]$ for bath parity $p$. On square lattices, exact block reduction under the $D_4$ point group agrees with unreduced 2D simulations to $< 1.5\times 10^{-13}$ in equilibrium and $< 5\times 10^{-8}$ in real time. For fixed-parity transport between two leads, a BLAS-3 LU Pfaffian routine tracks sign continuity and matches `pf_and_adjugate` to $2.2\times 10^{-16}$.

**Compute:** CPU node (float64), 1× NVIDIA V100 GPU (float64) & 3× GPUs (float64) · 1D $N = 151$ & two-lead $L_{\mathrm{lead}} = 60$ equilibrium in 458.6 s on a CPU node (~86 s local) · full $41 \times 41$ 2D SC-Kondo ($4N = 6{,}724$) in 6,782.3 s (1 h 53 m) on 1× V100 GPU · full $L_{\mathrm{lead}} = 100$ two-lead transport suite in ~1.5 h on 3× GPUs (pass `--cluster` for full $N = 400$ / $41 \times 41$).

</details>

</div>

## Coverage Ledger

### arXiv:2501.05562 — 13/13 numerical & mixed figures (10 main + 3 appendix), 0 pure schematics, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–e) | Mixed (a–c schematics; d–e 1D & 2D YSR transitions and $J_c(U)$ insets) | <span class="scope">Partial · 151 sites, 21 × 21 and 41 × 41</span> | [Fig. 1(d, e)](#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries) |
| Fig. 2(a–d) | Numerical (1D/2D spatial $\Delta_{\mathbf{j}}, \chi_{\mathbf{j}}$ maps; 2D $\Sigma_\chi, \xi, \Delta_{\mathbf{0}}$ vs $J, U$) | <span class="scope">Partial · 151 sites, 21 × 21 and 41 × 41</span> | [Fig. 2](#fig-2-ground-state-superconducting-and-kondo-order-parameters-in-1d-and-2d) |
| Fig. 3(a–c) | Numerical (2D quench $\Sigma_\chi(t)$, $m_{\mathbf{j}}$ snapshot, diagonal PSP & $\gamma(U)$ inset) | <span class="scope">Partial · 25 × 25 dynamics</span> | [Fig. 3](#fig-3-2d-quench-screening-dynamics-and-directional-psp-emission) |
| Fig. 4(a–c) | Mixed (a–b two-lead setup & phase-diagram schematics; c $I(t)$ across regimes I–IV) | <span class="scope">Partial · 36–64 sites per lead</span> | [Fig. 4(c)](#fig-4c-two-lead-transport-current-across-regimes-iiv) |
| Fig. 5(a, b) | Numerical (two-lead $J_c(U)$ and dual $\pi/0$ junction $\Delta_j, \chi_j$) | <span class="scope">Partial · 32 sites per lead</span> | [Fig. 5](#fig-5-two-lead-ground-state-phase-boundary-and-dual-pi0-junction) |
| Fig. 6(a–e) | Numerical (Regime I AC Josephson $I(t)$, $\omega=2V$, $I_{\mathrm{DC}}(V)$, $I_{\mathrm{AC}}\propto J^2$, $V_{\mathrm{th}}\approx 2\Delta$, $\langle n_j\rangle$) | <span class="scope">Partial · 32 sites per lead</span> | [Fig. 6](#fig-6-regime-i-ac-josephson-effect-and-quasiparticle-threshold) |
| Fig. 7(a–e) | Numerical (Regime II dynamical SC $\to$ CDW transition & PSP emission) | <span class="scope">Partial · 64 sites per lead</span> | [Fig. 7](#fig-7-regime-ii-dynamical-sc-to-cdw-transition-and-psp-emission) |
| Fig. 8(a–d) | Numerical (Regime III stable AC+DC order parameters $\langle n_j\rangle, \lvert \Delta_j\rvert, \chi_j, m_j$) | <span class="scope">Partial · 64 sites per lead</span> | [Fig. 8](#fig-8-regime-iii-coexisting-ac-and-dc-transport-order-parameters) |
| Fig. 9(a–c) | Numerical (Regime IV $I(t)$, $G(V)$ + $(2-G)$ inset, small-bias Hubbard vs BCS vs $G_{\mathrm{corrected}}$) | <span class="scope">Partial · 24–35 sites per lead</span> | [Fig. 9](#fig-9-regime-iv-anomalous-dc-kondo-conductance-and-hubbard-vs-bcs-comparison) |
| Fig. 10(a–c) | Numerical (Regime IV SC phase $\phi_j(t)$, amplitude $\lvert \Delta_j(t)\rvert$, and $I_{\mathrm{AC}}/I_{\mathrm{DC}}$ across $J_c$) | <span class="scope">Partial · 36 sites per lead</span> | [Fig. 10](#fig-10-regime-iv-superconducting-phase-ramp-and-collapse-of-ac-josephson-current) |
| Fig. A1(a–d) | Numerical (Appendix: $T_K(J_K)$, $\Delta(U)$, and 1D $\Sigma_\chi, \xi, \Delta_0$ vs $J$ and $U$) | <span class="scope">Partial · smaller baths and leads</span> | [Fig. A1](#fig-a1-kondo-and-pairing-scales-and-1d-order-parameter-scans) |
| Fig. A2(a–c) | Numerical (Appendix: 2D quench PSP exponential decay $\lvert m_{\mathbf{j}}(t)\rvert$ and diagonal $\Delta_{\mathbf{j}}(t)$) | <span class="scope">Partial · 25 × 25 dynamics</span> | [Fig. A2](#fig-a2-2d-quench-psp-exponential-decay-and-diagonal-gap-suppression) |
| Fig. A3 | Numerical (Appendix: bias-driven crossover I $\to$ II $\to$ III at $J=0.6, U=2.0$) | <span class="scope">Partial · 64 sites per lead</span> | [Fig. A3](#fig-a3-bias-driven-crossover-from-regime-i-to-regime-iii) |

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 151 sites, 21 × 21 and 41 × 41</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 1(d,e)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig1_ysr.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig1_ysr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 1):** A Kondo impurity coupled to an attractive Fermi–Hubbard bath. (a, b) Fermionic bath with attractive Hubbard interaction $U$ coupled to a Kondo impurity via spin-exchange interaction $J$ in 1D ($N = 2L + 1$) and 2D ($N = (2L + 1) \times (2L + 1)$) geometries. (c) Singlet–doublet phase transition between a *doublet* phase ($\langle \hat{S}^2 \rangle = 3/4$) at $U \gg J$ and a *singlet* phase ($\langle \hat{S}^2 \rangle = 0$) at $U \ll J$. (d, e) Difference between the ground-state energy $E_s$ in the singlet phase and $E_d$ in the doublet phase (in units of the SC gap $\Delta$) as a function of $J$ for various $U$ on a 1D chain ($N = 401$, panel d) and a 2D square lattice ($N = 41 \times 41$, panel e); insets depict the critical coupling $J_c$ versus $U$.

**gaussianx reproduction & limits:** Panels (a–c) are schematics. Panel (d) reproduces the 1D YSR crossings at $N = 151$ for $U = 1.6, 2.4, 3.2$. Over $U \in [1.2, 4.0]$, the inset finds $J_c = 1.354, 1.704, 1.911, 2.129, 2.340, 2.551, 2.766, 2.988$ (published: $\approx 1.35$ to $3.00$). Panel (e) uses the published $41\times 41$ lattice at $U = 2.0$ ($\Delta_{\mathrm{bulk}} = 0.3762$, $J_c = 1.931$ versus printed $\approx 1.97$). For $U = 4.0$ ($\Delta_{\mathrm{bulk}} = 1.3814$, $J_c = 3.214$) and $U = 6.0$ ($\Delta_{\mathrm{bulk}} = 2.4822$, $J_c = 4.393$), it uses exact $D_4$-reduced $21\times 21$ lattices. The inset adds $U = 3.0, 5.0, 7.0$ with $J_c = 2.609, 3.800, 4.998$.

</div>
</div>

!!! warning "Reproducibility Protocol — Variational Branch Selection (Fig. 1d)"
    In the 1D odd-parity (singlet) sector at strong attraction $U = 3.2$, a reflection-even $0$-phase BCS seed ($\Delta_{j\ne 0} > 0$, $\Delta_0 < 0$) matches the published curve. That branch gives $(E_s - E_d)/\Delta = +0.834$ at $J = 0.4$ and $J_c = 2.726$ (printed $2.73$). Starting from a global $\pi$-kink soliton ($\Delta_{-j} = -\Delta_j$, $\Delta_0 = 0$) reaches the exact global variational ground state. That state, plotted in panel (d), lowers $E_s$ by $0.07\text{–}0.16\,\Delta$ across all $J$ and shifts the crossing to $J_c(3.2) = 2.551$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 151 sites, 21 × 21 and 41 × 41</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 2](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig2_order.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig2_order.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 2):** The behavior of order parameters in the ground state. (a) The SC order parameter $\Delta_j$ on the 1D bath ($N = 401$) near the impurity for both the doublet phase $(U = 2.0, J = 1.6)$ and the singlet phase $(U = 2.0, J = 3.2)$, with the inset showing $\chi_j$. (b) The gap $\Delta_{\mathbf{j}}$ and impurity–bath spin correlation $\chi_{\mathbf{j}}$ near the impurity coupled to the center $\mathbf{j} = (0, 0)$ of the 2D bath ($N = 41 \times 41$) for the doublet ($J = 1.6$) and singlet ($J = 3.2$) phases. (c) Total spin correlation $\Sigma_\chi$, Kondo screening length $\xi$, and on-site pairing $\Delta_{\mathbf{0}}$ (inset) versus $J$ at $U = 2.0$ in 2D. (d) Same as (c) versus $U$ at fixed $J = 3.0$.

**gaussianx reproduction & limits:** Panel (a) ($N = 151$, $U = 2.0$) reproduces the 1D singlet $\pi$-kink ($\Delta_0 = 0.0000$, $\Delta_{\pm 1} = \mp 0.409$, $\Delta_{\pm 5} = \mp 0.350$). The screening sum is $\Sigma_\chi = -0.7499$ in the singlet versus $-0.0475$ in the doublet. Panels (b, c) use the published $41\times 41$ lattice ($4N = 6724$). Across the transition at $J_c = 1.931$, the on-site gap $\Delta_{\mathbf{0}}$ flips from $+0.3279$ ($J = 1.6$) to $-0.0588$ ($J = 3.2$, printed $\approx -0.05$). Meanwhile, $\Sigma_\chi$ snaps to $-0.7499$, and the screening length $\xi$ shrinks from $2.51$ ($J = 2.0$) to $1.12$ ($J = 5.0$). Panel (d) ($21\times 21$, exact $D_4$, $J = 3.0$) reproduces the $U$-driven transition at $U_c \approx 3.65$. There $\Sigma_\chi$ jumps from $-0.7498$ ($U = 3.5$) to $-0.0381$ ($U = 3.8$), while $\xi$ shrinks from $2.15$ ($U = 1.6$) to $0.835$ ($U = 6.2$). Across the same transition, $\Delta_{\mathbf{0}}$ jumps from $-0.219$ to $+1.130$ and reaches $+2.533$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 25 × 25 dynamics</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 3](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig3_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig3_2d_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 3):** Relaxation dynamics of an impurity coupled to a 2D bath ($N = 41\times 41$). At $t = 0$, the Kondo coupling $J$ is turned on from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{SC}\rangle_{\mathrm{2D}}$. (a) Evolution of $\Sigma_\chi(t)$ for $J = 1, 2, 3, 4$ at $U = 2.0$. (b) Bath magnetization $m_{\mathbf{j}}$ of the 2D bath at $t = 8.0$ for $U = 1.6, J = 4.0$. (c) Evolution of $m_{\mathbf{j}}$ along the diagonal sites $j_x = j_y$ for $U = 1.6, J = 4.0$; inset shows the exponential decay rate $\gamma(U)$ of the pulse of spin polarization (PSP) wavefront.

**gaussianx reproduction & limits:** We evolve the 2D quench with exact $D_4$-block TDVP on a $25\times 25$ square lattice ($\Delta t = 0.10$, energy drift $\max|\Delta E| \le 8.2\times 10^{-4}$). Panel (a) matches the saturation plateaus at $U = 2.0$: $\Sigma_\chi(t=10) = -0.0206, -0.1119, -0.4717, -0.7075$ for $J = 1, 2, 3, 4$. Panel (b) is shown before reflection at $t = 5.6$ (`--cluster` runs $41\times 41$ to $t = 8.0$). It reproduces the $C_4$-symmetric square wavefront and strong diagonal PSP pockets. Panel (c) reproduces the persistent negative core polarization and the exponentially damped diagonal PSP. Fitted decay rates are $\gamma(U) = 0.44, 0.59, 0.81, 1.43, 2.13$ at $U = 1.6, 2.0, 2.4, 3.2, 4.0$, in agreement with the published inset.

</div>
</div>

!!! warning "Reproducibility Protocol — Convention Difference (Figs. 3, 7, 8, A2)"
    Equation (18) of arXiv:2501.05562 defines the bath magnetization as $m_{\mathbf{j}} = \frac{1}{2}\langle n_{\mathbf{j},\uparrow} - n_{\mathbf{j},\downarrow}\rangle$. Exact spin conservation in our 2D quench gives $\sum_{\mathbf{j}} m_{\mathbf{j}}(t=4) = +0.4817 = \frac{1}{2}(1 - \langle\sigma_{\mathrm{imp}}^z\rangle) \le 0.5$. This confirms that our plotted $m_{\mathbf{j}}$ follows Eq. (18). The published colorbars and vertical axes in Figs. 3(b, c), 7(e), 8(d), and A2(a) are larger by an exact factor of $2$. They instead plot $\langle\hat{\sigma}_{\mathbf{j}}^z\rangle = \langle n_{\mathbf{j},\uparrow} - n_{\mathbf{j},\downarrow}\rangle = 2 m_{\mathbf{j}}$. This factor of $2$ does not change the fitted exponential decay rate $\gamma(U)$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 36–64 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 4(c)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig4_regimes.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig4_regimes.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 4):** (a) Two attractively interacting fermionic leads connected by a Kondo impurity under bias voltages $V_\pm = \pm V/2$. (b) Schematic transport phase diagram displaying regimes I (AC Josephson), II (dynamical SC-to-CDW transition with transient Kondo peak), III (coexisting AC + DC transport), and IV (DC Kondo transport modified by SC). (c) Characteristic charge current $I(t)$ across regimes I ($J = 0.2$), II ($J = 0.43$), III ($J = 0.65$), and IV ($J = 1.5$) at $U = 2.0, V = 0.6$ ($N = 2L = 400$).

**gaussianx reproduction & limits:** Panels (a, b) are schematics. Panel (c) evolves all four regimes at $U = 2.0$, $V = 0.6$, and time step $\Delta t = 0.10$. Regimes I–III use $N = 128$ ($L_{\mathrm{lead}} = 64$, energy drift $\max|\Delta E| \le 1.4\times 10^{-5}$). Regime IV uses $L_{\mathrm{lead}} = 36$, with the pre-reflection trace plotted to $t = 42$ and its steady plateau $I_s = 0.1705$ extended as a dashed line. All four signatures match published Fig. 4(c). At $J = 0.2$, the current shows pure AC Josephson oscillations. At $J = 0.43$, damped AC oscillations trigger a Kondo burst of $I_{\mathrm{peak}} = 0.0984$ (printed $\approx 0.095$) before CDW order stops the current. At $J = 0.65$, AC and DC transport coexist. At $J = 1.5$, the current relaxes rapidly to the DC Kondo plateau $I_s \approx 0.171$ (printed $\approx 0.172$). On $N = 128$, boundary fringes return earlier than on $N = 400$. They trigger the unstable Regime II avalanche at $t_{\mathrm{peak}} = 61.2$, compared with $\approx 74$ at $N = 400$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 5](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig5_twolead.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig5_twolead.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 5):** (a) Singlet–doublet transition point $J_c$ as a function of $U$ for the two-lead bath ($N = 2L = 400$). (b) SC order parameter $\Delta_j$ in the doublet phase ($U = 2.0, J = 0.6$) and singlet phase ($U = 2.0, J = 1.2$) near the impurity; the inset shows the spatial Kondo correlation $\chi_j$.

**gaussianx reproduction & limits:** Panel (a) ($L_{\mathrm{lead}} = 32$, $N = 64$) reproduces the linear two-lead phase boundary over $U = 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0$. The critical couplings are $J_c(U) = 0.677, 0.847, 1.015, 1.174, 1.329, 1.481, 1.633$, within $0.01$ of the printed values ($0.68, 0.85, 1.02, 1.18, 1.33, 1.48, 1.63$). At the small-gap endpoint $U = 1.2$, finite size lifts $J_c$ to $0.606$ ($N = 64$) and $0.574$ ($N = 80$), versus $\approx 0.54$ at $N = 400$. Panel (b) ($N = 120$, $U = 2.0$) reproduces the doublet $\pi$-junction ($\Delta_{\pm 1} = \mp 0.481$, printed $\approx \mp 0.48$) and the singlet $0$-junction ($\Delta_{\pm 1} = +0.147$, printed $\approx +0.15$). Its inset matches the spin correlation $\chi_1 = -0.30$ in the singlet versus $-0.07$ in the doublet.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 6](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig6_ac_josephson.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig6_ac_josephson.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 6):** AC Josephson effect in regime I of the two-lead transport dynamics ($N = 2L = 200$). (a) Current $I(t)$ for $(J, V) = (0.1, 0.2), (0.2, 0.2), (0.1, 0.8)$ at $U = 2.0$. (b) AC frequency $\omega$ and DC component $I_{\mathrm{DC}}$ versus $V$ ($U = 2.0, J = 0.1$). (c) AC amplitude $I_{\mathrm{AC}}$ versus $J^2$ ($U = 2.0, V = 0.2$). (d) Quasiparticle threshold voltage $V_{\mathrm{th}}$ and $2\Delta$ versus $U$ ($J = 0.1$). (e) Charge density evolution $\langle n_j\rangle - 1$ ($U = 2.0, J = 0.1, V = 0.2$).

**gaussianx reproduction & limits:** We compute 43 doublet trajectories at $L_{\mathrm{lead}} = 32$ ($N = 64$, $\Delta t = 0.08$, energy drift $\max|\Delta E| \le 10^{-6}$ for $V \le 1.0$). Panel (a) matches the amplitudes $I_{\mathrm{AC}} = 0.68\times 10^{-3}$ ($J = 0.1$, $V = 0.2$) and $2.85\times 10^{-3}$ ($J = 0.2$, $V = 0.2$), plus the positive DC shift at $V = 0.8 > 2\Delta$. In panel (b), the AC frequency obeys the exact Josephson relation $\omega = 2V$ over $V \in [0.2, 3.6]$. Meanwhile, $I_{\mathrm{DC}}(V)$ turns on sharply at $V_{\mathrm{th}} \approx 0.77$, peaks at $V = 2.0$, and vanishes near the band edge $V \to 4$. Panel (c) confirms $I_{\mathrm{AC}} \propto J^2$, rising from $0.068\times 10^{-2}$ to $2.63\times 10^{-2}$ for $J^2 = 0.01$ to $0.36$. Panel (d) gives $V_{\mathrm{th}} = 0.214, 0.524, 0.774, 1.187, 1.676$ alongside $2\Delta = 0.187, 0.484, 0.681, 1.131, 1.616$ for $U = 1.4, 1.8, 2.0, 2.4, 2.8$. Panel (e) shows symmetric Josephson density fringes, which reflect at $|j| = 32$ for $t \gtrsim 24$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 64 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 7](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig7_reg2_cdw.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig7_reg2_cdw.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 7):** Dynamical transition from SC to CDW order in regime II ($U = 2.0, V = 0.6, J = 0.43, N = 2L = 400$). The time $t_{\mathrm{peak}}$ of the transient current peak is marked by a dashed vertical line. (a) Contact-site ($j = 1$) observables $|\Delta_1|$, $I$, $|\chi_1|$, and $|\langle n_1\rangle - 1|$ normalized to their maxima. (b–e) Spatiotemporal maps of (b) charge density $\langle n_j\rangle - 1$, (c) SC amplitude $|\Delta_j|$, (d) Kondo correlation $\chi_j$, and (e) bath magnetization $m_j$ showing the emitted PSP.

**gaussianx reproduction & limits:** We evolve the junction at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, energy drift $\max|\Delta E| = 8.3\times 10^{-6}$). All five panels reproduce the full sequence of the dynamical transition. First, pairing $|\Delta_1|$ weakens as Kondo correlation $|\chi_1|$ grows. At $t_{\mathrm{peak}} = 61.2$, the current reaches its transient Kondo peak ($I_{\mathrm{peak}} = 0.0984$) while the charge imbalance $|\langle n_1\rangle - 1|$ dips to zero. Right after $t_{\mathrm{peak}}$, the junction locks into an insulating CDW state ($|\langle n_1\rangle - 1| \to 1$, $I \to 0$). A bifurcating PSP cone then spreads outward in panels (b, d, e). In panel (b), this outgoing PSP cuts a sharp white stripe of suppressed CDW order.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 64 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 8](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig8_reg3_osc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig8_reg3_osc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 8):** Order parameters in regime III ($U = 2.0, V = 0.6, J = 0.65, N = 2L = 400$). (a–d) Evolution of (a) spatial charge density $\langle n_j\rangle - 1$, (b) SC amplitude $|\Delta_j|$, (c) Kondo correlation $\chi_j$, and (d) bath magnetization $m_j$.

**gaussianx reproduction & limits:** We evolve the junction at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, energy drift $\max|\Delta E| = 1.4\times 10^{-5}$). Unlike in Regime II, stronger DC transport pushes the two leads asymmetrically away from half-filling. Panel (a) shows positive $\langle n_j\rangle - 1$ stripes in the left lead ($j < 0$) and negative stripes in the right lead ($j > 0$). This density imbalance stabilizes finite superconducting pairing $|\Delta_j|$ in panel (b). At the same time, a partial Kondo cloud remains localized at $j = 0$ (panel c), and periodic magnetization ripples appear in panel (d).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 24–35 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 9](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig9_reg4_dc.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig9_reg4_dc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 9):** Two-lead transport dynamics in the singlet phase (regime IV, $N = 2L = 400$). (a) Current $I(t)$ for bias voltages $V = 0.1, 0.4, 0.8$ (light to dark) for non-interacting ($U = 0$) and attractively interacting ($U = 2$) baths at $J = 2$. (b) Steady-state DC conductance $G(V)$ versus $V$ for $J = 2, 3$; inset shows the Fermi-liquid deviation $(2 - G) \propto V^2$ for $U = 0$. (c) Small-bias conductance $G(V = 0.01)$ ($J = 2.5$) versus $U$ for Hubbard, BCS-only, and Hartree-corrected Hubbard ($G_{\mathrm{corrected}} = 2\pi I_s / (V + U\delta n_s)$) baths.

**gaussianx reproduction & limits:** Panel (a) uses $L_{\mathrm{lead}} = 35$ for $U = 0$ and $L_{\mathrm{lead}} = 24$ for $U = 2$. It reproduces the steady plateaus and the initial peaks at $V = 0.8$ ($I \approx 0.40$ for $U = 2$, $0.33$ for $U = 0$). Panel (b) combines $L_{\mathrm{lead}} = 35$ ($U = 0$), $L_{\mathrm{lead}} = 100$ ($U = 2$, $J = 2$, $V \le 1.35$), and $L_{\mathrm{lead}} = 24\text{–}32$ ($U = 2$, $J = 3$ and higher $V$). Non-interacting leads reach unitary conductance $G = 1.997\,e^2/h$ with quadratic scaling $(2 - G) \propto V^2$ (inset). Attractive leads ($U = 2$) show subgap enhancement to $G = 2.397\,e^2/h$ ($J = 3$, $V = 0.1$) and $2.389\,e^2/h$ ($J = 2$, $V = 0.15$). Above $V \gtrsim 2\Delta$, $G$ drops to $G(2.0) = 0.887\,e^2/h$ for $J = 3$ (printed $\approx 0.86$). Panel (c) ($L_{\mathrm{lead}} = 24\text{–}36$, $V = 0.01$, $J = 2.5$) confirms the Hartree bias-renormalization mechanism. As $U$ increases from $1.6$ to $4.0$, Hubbard conductance rises from $2.04$ through $2.44$ to $2.91\,e^2/h$. Dropping the Hartree/Fock channel (BCS-only $G$: $1.993 \to 1.668\,e^2/h$) removes the $> 2\,e^2/h$ excess. Dividing by the effective bias $V'_s = V + U\delta n_s$ also removes the excess. In that case, $G_{\mathrm{corrected}}$ falls from $1.939$ to $1.811\,e^2/h$ and crosses the BCS curve near $U \approx 2.6$.

</div>
</div>

!!! danger "Published Erratum (Fig. 9a Caption)"
    The TeX caption of arXiv:2501.05562 Fig. 9(a) writes "non-interacting ($U = 0$, red curves) and attractively interacting ($U = 2$, blue curves)". That swaps the colors used in the published plot `ksc_regIV_DC.pdf`. Both panel (a)'s legend and panel (b) draw $U = 0$ in blue and $U = 2$ in red. Our reproduction uses the colors in the published figure ($U = 0$ blue, $U = 2$ red).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 36 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. 10](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig10_reg4_ac.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig10_reg4_ac.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 10):** Behavior of the SC order parameter and AC Josephson current in regime IV ($U = 2.0, N = 2L = 400$). (a) Phase $\phi_j(t)/\pi$ and (b) amplitude $|\Delta_j(t)|$ of the SC order parameter near the impurity for $J = 2.0, V = 0.1$ at three snapshots. (c) Amplitudes of the AC current $I_{\mathrm{AC}}$ and DC current $I_{\mathrm{DC}}$ across the singlet–doublet transition $J_c$ at $V = 0.2$.

**gaussianx reproduction & limits:** Panels (a, b) ($L_{\mathrm{lead}} = 36$, energy drift $\max|\Delta E| = 1.9\times 10^{-6}$) reproduce the bulk phase winding: $\phi_{\mp 20}(3.6)/\pi = \pm 0.115$ and $\phi_{\mp 20}(7.2)/\pi = \pm 0.229$. By $t = 28.0$, a linear superflow phase ramp bridges the impurity smoothly ($\phi_{\mp 20}(28.0)/\pi \approx \pm 0.40$) with almost no phase jump across the contact. In panel (b), the pairing amplitude dips from $|\Delta_{\mathrm{bulk}}| = 0.335$ to $|\Delta_{\pm 1}| = 0.173$ (printed $\approx 0.18$). Panel (c) scans 16 values of $J$ across $J_c = 0.847$ at $L_{\mathrm{lead}} = 24$. Entering the Kondo singlet phase causes a sharp drop in $I_{\mathrm{AC}}$ ($0.0399$ at $J = 0.83$, $0.0166$ at $J = 0.88$, $0.0055$ at $J = 1.35$). At the same boundary, $I_{\mathrm{DC}}$ jumps abruptly ($0.0133 \to 0.0360 \to 0.0561$).

</div>
</div>

!!! danger "Published Erratum (Fig. 10a Text)"
    Section IV.C of arXiv:2501.05562 states that the bulk superconducting phase winds as $\phi_\pm(t) = \phi_\pm(0) \pm Vt/2$. Because Cooper pairs carry charge $2e$, the exact Heisenberg evolution of $\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle$ under $V_\pm = \pm V/2$ winds twice as fast: $\phi_\pm(t) = \mp Vt$. This gives $\phi_{\mp}(3.6)/\pi = \pm 0.36/\pi = \pm 0.1146$ and $\phi_{\mp}(7.2)/\pi = \pm 0.72/\pi = \pm 0.2292$. Both values match our simulation and the published curves in `ksc_regIV_AC.pdf` panel (a).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · smaller baths and leads</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A1](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig11_app_scales.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig11_app_scales.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A1):** (a) Kondo temperature $T_K$ as a function of effective Kondo coupling $J_K$ ($J$ for 1D/2D, $2J$ for two leads) across all three geometries ($U = 0$). (b) Bulk SC gap $\Delta(U)$ for 1D/two-lead and 2D baths. (c) 1D total spin correlation $\Sigma_\chi$, cloud size $\xi$, and on-site pairing $\Delta_0$ (inset) versus $J$ at $U = 2.4$ ($N = 401$). (d) Same as (c) versus $U$ at fixed $J = 2.2$.

**gaussianx reproduction & limits:** Panel (a) computes $T_K(J_K)$ at $U = 0$ from linear susceptibility in 1D ($L = 80$), 2D ($19\times 19$ exact $A_1$ block), and two leads ($L_{\mathrm{lead}} = 61$). All three curves match the published results to 3 digits: $T_K^{\mathrm{1D}}(4) = 0.591$, $T_K^{\mathrm{2D}}(8) = 1.684$, and $T_K^{\mathrm{2leads}}(8) = 1.888$. Panel (b) matches the bulk self-consistent BCS gap $\Delta(U)$ in 1D and 2D over $U \in [0.8, 6.2]$. Panels (c, d) ($N = 71$) reproduce the 1D transitions at $J_c \approx 2.13$ ($U = 2.4$) and $U_c \approx 2.52$ ($J = 2.2$). They also reproduce the spike in screening length $\xi \to 1.80$ at $J_c$ and the exact zero $\Delta_0 = 0$ in the 1D $\pi$-kink singlet phase.

</div>
</div>

!!! warning "Reproducibility Protocol — Convention Difference (Fig. A1a)"
    Appendix A1 of arXiv:2501.05562 writes $T_K = [4\,\partial\langle\hat{s}_{\mathrm{imp}}^z\rangle/\partial h_z]^{-1}$ while using the Pauli-field Zeeman term $H_Z = -h_z\hat{\sigma}_{\mathrm{imp}}^z = -2 h_z \hat{s}_{\mathrm{imp}}^z$ instead of $H_Z = -h_z \hat{s}_{\mathrm{imp}}^z$. That convention halves $T_K$ across all three geometries ($T_K^{\mathrm{plotted}} = \frac{1}{2} T_K^{\mathrm{spin}}$). Panel (a) uses this Pauli-field convention to match published Fig. A1(a).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 25 × 25 dynamics</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A2](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig12_app_2d_quench.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig12_app_2d_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A2):** Additional results for the 2D quench dynamics at $J = 4.0$. (a) Evolution of the PSP wavefront amplitude $|m_{\mathbf{j}}(t)|$ on a log scale for $U = 1.6, 2.4, 3.2$ with exponential fits $\sim e^{-\gamma t}$. (b, c) Diagonal pairing order parameter $\Delta_{\mathbf{j}}(t)$ along $j_x = j_y$ for (b) $U = 0.8$ and (c) $U = 1.6$.

**gaussianx reproduction & limits:** These curves come from the exact $D_4$ $25\times 25$ trajectories of Fig. 3. Panel (a) confirms exponential decay of the diagonal PSP wavefront, $\max_{d\ge 1} m_{(d,d)}(t) \propto e^{-\gamma t}$. The fitted rates are $\gamma = 0.44$ ($U = 1.6$), $0.79$ ($U = 2.4$), and $1.43$ ($U = 3.2$). As noted under Fig. 3, the vertical axis carries the Eq. (18) factor of $1/2$. Panels (b, c) contrast the two attraction regimes. At weak attraction ($U = 0.8$), gap suppression spreads along a propagating cone. At stronger attraction ($U = 1.6$), it stays locked in a static core dip.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 64 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2501.05562 Fig. A3](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig13_app_bias_scan.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_2501_fig13_app_bias_scan.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. A3):** Evolution of the current $I(t)$ in two-lead transport dynamics for bias voltages $V = 0.2, 0.4, 0.6$ at fixed $J = 0.6, U = 2.0$ ($N = 2L = 400$), demonstrating the bias-driven crossover from regime I through regime II into regime III.

**gaussianx reproduction & limits:** We evolve the junction at $L_{\mathrm{lead}} = 64$ ($N = 128$, $\Delta t = 0.10$, energy drift $\max|\Delta E| \le 1.2\times 10^{-5}$). Raising the bias voltage at fixed $J = 0.6$ and $U = 2.0$ steps through all three regimes. At $V = 0.2$, the current shows pure AC Josephson oscillations (amplitude $\pm 0.028$, period $\pi/0.2 = 15.7$). At $V = 0.4$, damped AC oscillations collapse into the CDW state near $t \approx 65$. At $V = 0.6$, large AC+DC oscillations peak at $I = 0.133$ ($t = 29$). On the finite $N = 128$ chain, their amplitude damps partially for $t \gtrsim 40$ compared with $N = 400$.

</div>
</div>
