# Kondo Impurity in an Attractive Fermi–Hubbard Superconductor (arXiv:2501.05562)

<div class="bench-meta" markdown="1">
**Paper:** Z.-Y. Wei, T. Shi, J. I. Cirac & E. A. Demler, *Kondo impurity in an attractive Fermi–Hubbard bath: Equilibrium and dynamics*, [arXiv:2501.05562](https://arxiv.org/abs/2501.05562); two-lead normal-metal transport comparisons also reference Y. Ashida et al., Phys. Rev. B **98**, 024103 (2018), [arXiv:1802.03861](https://arxiv.org/abs/1802.03861) Figs. 7–10.

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling(mode="global_sc")`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [benchmarks/parity_impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/parity_impurity)
</div>

Coupling a spin-$1/2$ Kondo impurity to an attractive Fermi–Hubbard bath ($U > 0$) creates a competition between $s$-wave superconducting pairing ($\Delta$) and Kondo screening ($T_K$), driving a first-order Yu–Shiba–Rusinov (YSR) transition between an unscreened spin-doublet ground state (even bath fermion parity) and a screened spin-singlet ground state (odd bath fermion parity). gaussianx applies `SpinParityDecoupling(mode="global_sc")` with simultaneous evaluation of the $\pm\frac{\pi}{2}(N_\uparrow - N_\downarrow)$ fermion twists, treating 1D chains, 2D square lattices, and two-lead Josephson junctions within a single parity-projected paired Gaussian manifold.

## Figure 1 — 1D and 2D Yu–Shiba–Rusinov Singlet–Doublet Transition

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 1](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig1_ysr.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig1_ysr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1D and 2D YSR Transition](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig1_ysr_1d_2d.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig1_ysr_1d_2d.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 1):** A Kondo impurity coupled to an attractive Fermi–Hubbard bath. (a, b) Fermionic bath with attractive Hubbard interaction $U$ coupled to a Kondo impurity via spin-exchange interaction $J$ in 1D ($N = 2L + 1$) and 2D ($N = (2L + 1) \times (2L + 1)$) geometries. (c) Singlet–doublet phase transition between a *doublet* phase ($\langle \hat{S}^2 \rangle = 3/4$) at $U \gg J$ and a *singlet* phase ($\langle \hat{S}^2 \rangle = 0$) at $U \ll J$. (d, e) Difference between the ground-state energy $E_s$ in the singlet phase and $E_d$ in the doublet phase (in units of the SC gap $\Delta$) as a function of $J$ for various $U$ on a 1D chain ($N = 401$, panel d) and a 2D square lattice ($N = 41 \times 41$, panel e); insets depict the critical coupling $J_c$ versus $U$.

**gaussianx reproduction & limits:**

- **Setup:** Equilibrium YSR transitions are computed with `SpinParityDecoupling(mode="global_sc")` at half-filling ($\mu = -U/2$) on a 1D chain ($N = 151$ sites, panel a) and at the published $41 \times 41$ 2D square lattice size ($N = 1681$ sites, $4N = 6724$ Nambu–Majorana dimension, $U = 2.0$, $\Delta_{\mathrm{bulk}} = 0.37615$, panel b, solved on an NVIDIA V100 GPU in $6782\,\mathrm{s}$).
- **Agreement:** In 1D (panel a), critical couplings $J_c = 1.704, 1.911, 2.129$ at $U = 1.6, 2.0, 2.4$ match the printed transition curve ($\approx 1.80, 1.90, 2.15$). In 2D (panel b, $U = 2.0$), the singlet–doublet crossing occurs at $J_c = 1.9314$ against the printed $41 \times 41$ value ($\approx 1.97$).
- **Limits & errata:** At $U = 1.6$ in 1D, the published $N = 401$ chain has a slightly larger superconducting gap than $N = 151$, explaining the small offset in $J_c$. At strong coupling $U = 3.2$, initializing the odd-parity sector in the reflection-even $0$-phase state ($\Delta_{j\ne 0} > 0, \Delta_0 < 0$) reproduces the printed curve ($(E_s - E_d)/\Delta = +0.834$ at $J = 0.4$, $J_c = 2.726$ vs. printed $2.73$), whereas the global $\pi$-kink soliton singlet plotted in panel (a) achieves strictly lower variational energy by $0.07\text{–}0.16\,\Delta$ across all $J$, shifting the variational crossing to $J_c(3.2) = 2.551$. In 2D, because the $4N = 6724$ dense Nambu–Majorana solve takes $6782\,\mathrm{s}$ on a single NVIDIA V100 GPU, panel (b) focuses on the $U = 2.0$ slice (where $J_c = 1.9314$ sits slightly below the printed $\approx 1.97$ estimate) and omits the multi-$U$ curves and $J_c(U)$ inset of Fig. 1(e).

</div>
</div>

## Figure 2 — 1D Superconducting Pairing Profile and Global π-Phase Shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 2(a)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 2a](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2a_1d_order.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2a_1d_order.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1D SC Pairing and Pi-Shift](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig2_1d_order_pishift.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig2_1d_order_pishift.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 2a):** The SC order parameter $\Delta_j$ on the 1D bath ($N = 401$) near the impurity for both the doublet phase $(U = 2.0, J = 1.6)$ and the singlet phase $(U = 2.0, J = 3.2)$, where the impurity site ($j = 0$) is marked by the dashed vertical line. The inset shows the spatial distribution of the impurity–bath spin correlation $\chi_j$.

**gaussianx reproduction & limits:**

- **Setup:** 1D attractive Fermi–Hubbard chain ($N = 151$ sites, half-filling $\mu = -U/2$, $U = 2.0$) solved in the even-parity doublet ($J = 1.6$) and odd-parity singlet ($J = 3.2$) sectors using `SpinParityDecoupling(mode="global_sc")`.
- **Agreement:** The 1D singlet exhibits the self-consistent global $\pi$-shift ($\Delta_0 = 0.0000$, $\Delta_{\mp 5} = \pm 0.350$) and satisfies the Kondo screening sum rule ($\Sigma_\chi = -0.7499$), compared with uniform positive pairing and partial screening ($\Sigma_\chi = -0.0475$) in the doublet, closely matching both the $\Delta_j$ profile and the $\chi_j$ inset of Fig. 2(a).
- **Limits & errata:** Solved on $N = 151$ sites rather than the published $N = 401$ chain; local pairing amplitudes and Friedel oscillations near the impurity are already converged at $N = 151$.

</div>
</div>

## Figure 3 — Two-Lead Equilibrium Dual π/0 Superconducting Junction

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

[![gaussianx Two-Lead Dual SC Junction](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig3_twolead_dual_junction.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig3_twolead_dual_junction.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 5):** (a) The singlet–doublet transition point $J_c$ as a function of $U$ for the two-lead bath with system size $N = 2L = 400$. (b) The SC order parameter $\Delta_j$ in the doublet phase $(U = 2.0, J = 0.6)$ and the singlet phase $(U = 2.0, J = 1.2)$ near the impurity location $j = 0$ (indicated by the dashed vertical line). The inset shows the spatial distribution of the impurity–bath spin correlation $\chi_j$.

**gaussianx reproduction & limits:**

- **Setup:** Two-lead superconducting junction ($L_{\mathrm{lead}} = 60$, $N = 120$ sites, $U = 2.0$, half-filling $\mu = -U/2$) comparing both $0$-junction and $\pi$-junction initializations variationally in the doublet ($J = 0.6$) and singlet ($J = 1.2$) sectors with `SpinParityDecoupling(mode="global_sc")`.
- **Agreement:** In panel (a), the doublet stabilizes the $\pi$-junction ($\Delta_{\pm 1} = \mp 0.481$, published $\approx \mp 0.48$) while the singlet stabilizes the $0$-junction ($\Delta_{\pm 1} = +0.147$, published $\approx +0.15$). Panel (b) resolves the spatial decay of the impurity–lead spin correlation $\chi_j$ corresponding to the inset of Fig. 5(b).
- **Limits & errata:** Solved at $N = 120$ ($L_{\mathrm{lead}} = 60$) compared with $N = 400$ in the paper; the reproduction covers the dual-junction pairing and spin-correlation profiles of Fig. 5(b) at $U = 2.0$ and omits the multi-$U$ transition curve $J_c(U)$ of Fig. 5(a).

</div>
</div>

## Figure 4 — 2D Screening Sum Rule, Cloud Size, and On-Site Pairing

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 2(c)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 2c](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2c_2d_screening.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2c_2d_screening.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2D Screening Sum Rule and Cloud Size](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig4_2d_screening_cloud.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig4_2d_screening_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 2c–d):** Fig. 2(c): Sum of the impurity–bath spin correlation $\Sigma_\chi = \sum_{\mathbf{j}} \chi_{\mathbf{j}}$ and size of the (partial) Kondo cloud $\xi$ as a function of $J$ for the 2D bath ($N = 41 \times 41$) at $U = 2.0$; the vertical line marks the singlet–doublet transition, and the inset shows the SC order parameter $\Delta_{\mathbf{0}}$ at the impurity site $\mathbf{0} = (0, 0)$. Fig. 2(d) (not shown): Same as (c) as a function of $U$ at fixed $J = 3.0$.

**gaussianx reproduction & limits:**

- **Setup:** Full $41 \times 41$ attractive Fermi–Hubbard square lattice ($N = 1681$ sites, $4N = 6724$ Nambu–Majorana dimension, $U = 2.0$, $\Delta_{\mathrm{bulk}} = 0.37615$) solved on an NVIDIA V100 GPU in $6782\,\mathrm{s}$ across $J \in [0.4, 5.0]$.
- **Agreement:** Across the transition at $J_c = 1.9314$ (printed $41 \times 41$ value $\approx 1.97$), the on-site pairing (inset) jumps from $\Delta_{(0,0)} = +0.3279$ ($J = 1.6$) to $-0.0588$ ($J = 3.2$, printed $\approx -0.05$), the Kondo screening sum rule jumps from $\Sigma_\chi = -0.0427$ ($S^2 = 0.751$) in the doublet to $\Sigma_\chi = -0.7499$ ($\max|\Sigma_\chi + 3/4| = 2.5 \times 10^{-4}$, $S^2 = 0.0003$) in the singlet, and the cloud radius decays smoothly from $\xi = 2.51$ ($J = 2.0$) to $1.12$ ($J = 5.0$).
- **Limits & errata:** At $U = 2.0$, $J_c = 1.9314$ sits slightly below the printed $41 \times 41$ estimate ($\approx 1.97$). Because the $4N = 6724$ dense Nambu–Majorana solve takes $6782\,\mathrm{s}$ on a single NVIDIA V100 GPU, the reproduction focuses on the $U = 2.0$ slice of Fig. 2(c) and omits the fixed-$J = 3.0$ sweep versus $U$ of published Fig. 2(d).

</div>
</div>

## Figure 5 — 2D Local Pairing Texture and Spin Correlation Cloud

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2501.05562 Fig. 2(b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2501.05562 Fig. 2b](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2b_2d_maps.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_2501_fig2b_2d_maps.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2D Pairing and Spin Maps](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig5_2d_maps.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig5_2d_maps.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 2b):** The gap and impurity–bath spin correlation near the Kondo impurity coupled to the center $\mathbf{j} = (0, 0)$ of the 2D bath ($N = 41 \times 41$) for both the doublet phase $(U = 2.0, J = 1.6)$ and the singlet phase $(U = 2.0, J = 3.2)$.

**gaussianx reproduction & limits:**

- **Setup:** Central $7 \times 7$ spatial maps around $\mathbf{j} = (0, 0)$ extracted from the $41 \times 41$ ground states ($U = 2.0$, $\Delta_{\mathrm{bulk}} = 0.37615$) at $J = 1.6$ (doublet) and $J = 3.2$ (singlet).
- **Agreement:** The doublet exhibits modest on-site pairing suppression ($\Delta_{(0,0)} = +0.3279$) and weak antiferromagnetic screening ($\Sigma_\chi = -0.0427$, $S^2 = 0.751$) with weak positive nearest-neighbor $\chi_{\mathbf{j}}$, whereas the singlet exhibits the local $\pi$-phase sign reversal ($\Delta_{(0,0)} = -0.0588$, printed $\approx -0.05$) and a strongly localized screening cloud saturating $\Sigma_\chi = -0.7499$ ($S^2 = 0.0003$).
- **Limits & errata:** Matches the published $41 \times 41$ lattice size and $(U, J)$ parameters directly; Doublet $\Delta_{\mathbf{j}}$ uses a positive-only warm scale $[0.325, 0.378]$ while Singlet $\Delta_{\mathbf{j}}$ uses a zero-centered diverging scale so the local sign flip at $(0, 0)$ stands out unambiguously.

</div>
</div>

## Figure 6 — Two-Lead Normal-Metal Kondo Quench and Ballistic Reflection

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 7](../../assets/benchmarks/wei_2025_sc_kondo/orig_1802_fig7_trans1.webp)](../../assets/benchmarks/wei_2025_sc_kondo/orig_1802_fig7_trans1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Two-Lead Normal Quench and Fronts](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig6_normal_quench_fronts.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig6_normal_quench_fronts.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 7):** Out-of-equilibrium dynamics in the two-lead Kondo model. (a) Time evolutions of the current $I(t)$ (black solid curve, in units of $e t_{\mathrm{h}}/h$) and the impurity magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$ (blue chain curve). After the quench of the chemical potentials and Kondo coupling at $t = 0$, the current reaches a steady plateau while magnetization decays to zero; the current flips sign when the reflected density wave returns to the impurity. (b, c) Spatiotemporal dynamics of the impurity–bath spin correlation $\chi_l^z(t)$ and the relative density changes in the left and right leads ($j = 0.4$, $V_{\mathrm{L}} = -V_{\mathrm{R}} = 0.25\,t_{\mathrm{h}}$, $L = 100$ per lead).

**gaussianx reproduction & limits:**

- **Setup:** Real-time finite-bias normal-metal quench ($U = 0$, $J = 2.0$, bias $\pm V/2$ with $V = 0.60$) at the published two-lead length $L_{\mathrm{lead}} = 100$ ($N = 200$ sites, $\Delta t = 0.08\,t_h^{-1}$, pre-reflection steady-state window $t \in [34, 84]\,t_h^{-1}$, reflection time $t_{\mathrm{ref}} \approx L_{\mathrm{lead}} = 100$).
- **Agreement:** In panel (a), the current locks onto the unitary conductance plateau $G = 1.998\,e^2/h$ while $\langle\sigma_{\mathrm{imp}}^z(t)\rangle \to 0.000$ before reversing sharply at $t_{\mathrm{ref}} \approx 100$ when the ballistic density fronts of panel (c) reflect from the open lead boundaries and return to the impurity, accompanied by the localized spin cloud in panel (b).
- **Limits & errata:** Simulated at $(J = 2.0, V = 0.60)$ to $t = 155\,t_h^{-1}$ (compared with $j = 0.4$, $V_{\mathrm{L}} = -V_{\mathrm{R}} = 0.25\,t_{\mathrm{h}}$ to $t = 200\,t_h^{-1}$ in published Fig. 7) to align directly with the two-lead superconducting transport suite below.

</div>
</div>

## Figure 7 — Superconducting AC/DC Josephson Regimes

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

[![gaussianx SC AC/DC Josephson Regimes](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig7_sc_josephson.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig7_sc_josephson.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 6):** The AC Josephson effect in regime I of the two-lead transport dynamics ($N = 2L = 200$). (a) Current $I(t)$ for various Kondo couplings $J$ and bias voltages $V$ at $U = 2.0$. (b) Frequency $\omega$ of the AC component and DC amplitude $I_{\mathrm{DC}}$ as functions of $V$ ($U = 2.0$, $J = 0.1$). (c) AC amplitude $I_{\mathrm{AC}}$ versus $J^2$ ($U = 2.0$, $V = 0.2$). (d) Threshold voltage $V_{\mathrm{th}}$ and $2\Delta$ versus $U$ ($J = 0.1$). (e) Charge density evolution $\langle n_j \rangle$ ($U = 2.0$, $J = 0.1$, $V = 0.2$).

**gaussianx reproduction & limits:**

- **Setup:** Real-time superconducting transport at $L_{\mathrm{lead}} = 100$ ($N = 200$ sites, $U = 2.0$, $\Delta_{\mathrm{bulk}} = 0.3404$, bias $\pm V/2$ with $V = 0.60$, $\omega_J = 2V = 1.20$, $\Delta t = 0.08\,t_h^{-1}$, steady-state window $t \in [34, 84]\,t_h^{-1}$), sharded across three cluster GPUs.
- **Agreement:** In panels (a–b), Regime I ($J = 0.25$) oscillates at the AC Josephson frequency $\omega_{\mathrm{I}} = 1.179 \approx 2V = 1.200$ with $I_{\mathrm{DC}} = +3.5 \times 10^{-4}$, Regime III ($J = 0.65$) shows coexisting DC ($I_{\mathrm{DC}} = 0.0282$) and shifted AC oscillation ($\omega_{\mathrm{III}} = 0.863$), and Regime IV ($J = 2.0$) sustains strong DC Kondo transport matching the normal-metal equilibrium reference ($\max|\Delta E| \le 1.0 \times 10^{-5}$ in Josephson traces).
- **Limits & errata:** Compares real-time Josephson regimes and Fourier frequency extraction at fixed $(U = 2.0, V = 0.60)$ on $L_{\mathrm{lead}} = 100$; the multi-voltage, $J^2$, and $U$-threshold sweeps and charge-density map of published Fig. 6(b–e) are omitted.

</div>
</div>

## Figure 8 — Singlet-Phase DC Conductance Across Normal and Superconducting Leads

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

[![gaussianx Singlet DC Conductance](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig8_singlet_dc_conductance.webp)](../../assets/benchmarks/wei_2025_sc_kondo/repro_fig8_singlet_dc_conductance.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2501.05562 Fig. 9):** Two-lead transport dynamics in the singlet phase (regime IV, $N = 2L = 400$). (a) Current $I(t)$ for bias voltages $V = 0.1, 0.4, 0.8$ (light to dark) for both non-interacting ($U = 0$, red) and attractively interacting ($U = 2$, blue) baths at $J = 2$. (b) Steady-state DC conductance $G(V)$ versus $V$; inset shows the deviation from $2e^2/h$. (c) Small-bias conductance $G(V = 0.01)$ in the singlet phase ($J = 2.5$) versus $U$ for Hubbard, BCS, and chemical-potential-corrected Hubbard baths.

**gaussianx reproduction & limits:**

- **Setup:** Real-time finite-bias singlet transport ($J = 2.0$, $L_{\mathrm{lead}} = 100$, $N = 200$ sites, $\Delta t = 0.08\,t_h^{-1}$, pre-reflection steady-state window $t \in [34, 84]\,t_h^{-1}$) across the $2 \times 2$ lead-type ($U = 0$ vs. $U = 2.0$, $\Delta_{\mathrm{bulk}} = 0.3404$) $\times$ preparation-protocol (Prep A disconnected quench vs. Prep B equilibrium leads) matrix over $V \in [0.15, 1.35]$.
- **Agreement:** In panel (a), equilibrium-prepared $I(t)$ traces at $V = 0.15, 0.45, 0.80$ reproduce the transient overshoots and steady-state crossing between $U = 0$ and $U = 2$ leads. In panel (b), normal leads ($U = 0$) reproduce near-unitary chord conductance $G = 1.985\text{–}1.998\,e^2/h$ (Prep A) and $1.939\text{–}2.001\,e^2/h$ (Prep B, $\max|\Delta N| \le 2.3 \times 10^{-13}$). In panel (c), superconducting leads ($U = 2.0$) display Andreev subgap enhancement above $2\,e^2/h$ ($G_{\mathrm{diff}}$ peaking at $2.586\,e^2/h$ near $V \approx 2\Delta$ in Prep A; $G_{\mathrm{chord}} = 2.389\,e^2/h$ at $V = 0.15$ in Prep B) followed by a sharp drop above $2\Delta$ as in Fig. 9(b).
- **Limits & errata:** Finite lead length $L_{\mathrm{lead}} = 100$ ($N = 200$, half the $N = 400$ length of published Fig. 9) restricts the reflection-free steady-state window to $t \in [34, 84]\,t_h^{-1}$ before boundary-reflected waves return at $t_{\mathrm{ref}} \approx 100$; the small-bias $U$-sweep of published Fig. 9(c) is omitted.

</div>
</div>
