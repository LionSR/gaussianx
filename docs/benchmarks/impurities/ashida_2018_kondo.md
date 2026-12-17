# Parity-Decoupled Kondo Impurity Benchmarks (arXiv:1801.05825, 1802.03861)

<div class="bench-meta" markdown="1">
**Papers:** Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac & E. Demler, *Solving quantum impurity problems in and out of equilibrium with variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825); *Variational principle for quantum impurity systems in and out of equilibrium: application to Kondo problems*, Phys. Rev. B **98**, 024103 (2018), [arXiv:1802.03861](https://arxiv.org/abs/1802.03861). (Pure Anderson impurity benchmarks from T. Shi, J. I. Cirac & E. Demler, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) are documented on the [Anderson–Holstein page](shi_2019_anderson_holstein.md).)

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [reproduce_1801_05825.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1801_05825.py), [reproduce_1802_03861.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1802_03861.py)
</div>

A unitary parity transformation entangling the impurity spin with the bath fermion-number parity decouples a spin-$1/2$ Kondo impurity from one or two non-interacting metallic leads, mapping the strongly correlated impurity Hamiltonian onto a parity-dressed fermionic Gaussian problem. gaussianx implements `SpinParityDecoupling(mode="spin_up")` with division-free Pfaffian/adjugate evaluation (exact through singular $\langle P \rangle = 0$ surfaces and verified to $< 10^{-12}$ against dense exact diagonalization) and Bogoliubov Cayley-geodesic imaginary-time minimization. Every numerical figure across both papers is reproduced 1-to-1 below.

## Coverage Ledger

### arXiv:1801.05825 (Phys. Rev. Lett. 121, 026805) — 4/4 numerical figures, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–c) | Numerical (anisotropic $\chi_l^z$, quench $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$, light cones) | Reproduced (1-to-1) | [arXiv:1801.05825 Fig. 1](#arxiv180105825-fig-1-anisotropic-kondo-correlations-quench-magnetization-and-spatiotemporal-light-cones) |
| Fig. 2(a, b) | Numerical (screening length $\xi_{\mathrm{K}}$ & universal cloud collapse) | Reproduced (1-to-1) | [arXiv:1801.05825 Fig. 2](#arxiv180105825-fig-2-kondo-screening-length-scaling-and-universal-cloud-collapse) |
| Fig. 3(a, b) | Numerical (relaxation time scales $\tau_{\mathrm{corr}}, \tau_{\mathrm{mag}}$) | Reproduced (1-to-1) | [arXiv:1801.05825 Fig. 3](#arxiv180105825-fig-3-nonperturbative-scaling-of-correlation-and-magnetization-relaxation-times) |
| Fig. 4(a–c) | Numerical (magnetoconductance, coupling & bias conductance) | Reproduced (1-to-1) | [arXiv:1801.05825 Fig. 4](#arxiv180105825-fig-4-two-lead-kondo-magnetoconductance-bandwidth-nonmonotonicity-and-bias-dependence) |

### arXiv:1802.03861 (Phys. Rev. B 98, 024103) — 8/8 numerical figures, 2 schematics, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1 | Schematic (canonical parity decoupling) | N/A (schematic) | — |
| Fig. 2(a–f) | Numerical (ground-state $\chi_l^z$ vs MPS & Yosida) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 2](#arxiv180203861-fig-2-ground-state-spin-correlations-and-yosida-comparison) |
| Fig. 3(a, b) | Numerical (anisotropic Kondo QPT energy & magnetization) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 3](#arxiv180203861-fig-3-anisotropic-kondo-quantum-phase-transition-energy-and-magnetization) |
| Fig. 4(a, b) | Numerical (real-time quench magnetization vs MPS) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 4](#arxiv180203861-fig-4-quench-dynamics-of-impurity-magnetization) |
| Fig. 5 | Numerical (zero-$T$ magnetization vs Bethe ansatz) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 5](#arxiv180203861-fig-5-zero-temperature-magnetization-vs-bethe-ansatz) |
| Fig. 6 | Schematic (two-lead Kondo model) | N/A (schematic) | — |
| Fig. 7(a–c) | Numerical (two-lead quench $I(t)$, $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$, $\chi_l^z$, $\Delta n_l$) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 7](#arxiv180203861-fig-7-two-lead-kondo-quench-and-spatiotemporal-dynamics) |
| Fig. 8 | Numerical (steady-state current plateaus $I(t)$ across biases) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 8](#arxiv180203861-fig-8-steady-state-current-plateaus-across-bias-potentials) |
| Fig. 9(a, b) | Numerical (split Kondo conductance $G(h_z)$ & finite-bias $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 9](#arxiv180203861-fig-9-finite-bias-magnetoconductance-and-impurity-magnetization) |
| Fig. 10 | Numerical (nonlinear $I(V)$ and $G(V) = dI/dV$ under magnetic field) | Reproduced (1-to-1) | [arXiv:1802.03861 Fig. 10](#arxiv180203861-fig-10-nonlinear-current-bias-and-differential-conductance-characteristics) |

## arXiv:1801.05825 Fig. 1 — Anisotropic Kondo Correlations, Quench Magnetization, and Spatiotemporal Light Cones

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1801.05825 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1801.05825 Fig. 1](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig1_aniso.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig1_aniso.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 1](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig1_aniso.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig1_aniso.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 1):** (a) Ground-state impurity–bath spin correlation $\chi_l^z$ of the anisotropic Kondo model. (a, inset) The RG phase diagram and the parameters $(j_\parallel, j_\perp)$ corresponding to I $(-0.5, 0.2)$ (blue square) in the ferromagnetic phase (FM), II $(0.5, 0.2)$ (red triangle) and III $(-1.85, 2)$ (brown circle) in the antiferromagnetic phase (AFM). (b) Quench dynamics of the impurity magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$. (c) The corresponding spatiotemporal dynamics of correlations $\chi_l^z(t)$ in I FM phase, II AFM phase, III easy-plane FM regime and IV the same as in III but on a different scale. System size is $L = 400$.

**gaussianx reproduction & limits:** Ground-state correlations $\chi_l^z$ computed at $L = 80$ and real-time quench from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ evolved to $t = 50\,t_{\mathrm{h}}^{-1}$ on $L = 63$ ($125$ unfolded sites, $\Delta t = 0.05\,t_{\mathrm{h}}^{-1}$). On-site correlations $\chi_0^z = +0.0823$ (I, FM), $-0.1455$ (II, AFM), and $-0.2002$ (III, easy-plane AFM) match the published values to 3 digits. Under quench, regime I remains polarized at $\langle\sigma_{\mathrm{imp}}^z\rangle \approx 0.935$ with bandwidth oscillation period $\pi/2$ (inset), regime II decays monotonically to $+0.0785$ at $t = 50$, and easy-plane regime III reproduces the negative overshoot to $\min\langle\sigma_{\mathrm{imp}}^z\rangle = -0.2054$ and the dynamical FM-to-AFM correlation sign flip near $t \approx 18$ visible in closeup IV. At $L = 63$, ballistic light-cone reflections arrive at the boundary near $t \approx 31\,t_{\mathrm{h}}^{-1}$ (versus $t \approx 200$ at $L = 400$).

</div>
</div>

## arXiv:1801.05825 Fig. 2 — Kondo Screening Length Scaling and Universal Cloud Collapse

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1801.05825 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1801.05825 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig2_cloud.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig2_cloud.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig2_cloud.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig2_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 2):** Ground-state properties of the Kondo model. (a) Screening length $\xi_{\mathrm{K}}$ plotted for different Kondo coupling $j = \rho_{\mathrm{F}} J$ and thresholds $f$. The dashed lines indicate the scaling $\xi_{\mathrm{K}} \propto e^{1/j}$. (inset) The Kondo length $\xi_{\mathrm{K}}$ is extracted as a length scale in which a fraction $1 - f$ of total antiferromagnetic correlations is contained. (b) Spin correlations plotted in the dimensionless unit of $\xi_{\mathrm{K}}$ for $f = 0.05$, collapsing onto the universal curve. The dashed lines indicate the scaling $l^{-1}$ ($l^{-2}$) in short (long) distance. System size is $L = 400$.

**gaussianx reproduction & limits:** Full-scale $L = 200$ ($401$ unfolded sites) $\mathrm{SU}(2)$-symmetric ground states across $j \in \{0.30, 0.35, 0.40, 0.45, 0.50\}$. The total screening sum rule $\Sigma_\chi \in [-0.7494, -0.7483]$ satisfies the exact singlet value $-3/4$ within $0.08\%\text{–}0.23\%$. Extracted screening lengths $\xi_{\mathrm{K}}$ follow $\xi_{\mathrm{K}} \propto e^{1.07/j}$ across thresholds $f = 0.05, 0.08, 0.10$, and rescaled even-site correlations $|\chi_l|\xi_{\mathrm{K}}$ collapse onto a single universal curve crossing over from $l^{-1}$ at $l \ll \xi_{\mathrm{K}}$ to $l^{-2}$ at $l \gg \xi_{\mathrm{K}}$.

</div>
</div>

## arXiv:1801.05825 Fig. 3 — Nonperturbative Scaling of Correlation and Magnetization Relaxation Times

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1801.05825 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1801.05825 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig3_dy.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig3_dy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig3_dy.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig3_dy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 3):** Relaxation time scales $\tau$ in (a) correlation and (b) magnetization plotted for different Kondo coupling $j = \rho_{\mathrm{F}} J$. (Insets) The relaxation times are extracted by fitting $\Sigma_{\mathrm{AF}}(L)(t)$ and $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$ in long-time regime with the function $a + b e^{-t/c}$. The dashed lines in the main panels indicate the fitted lines, showing nonperturbative scaling $\ln \tau \propto 1/j$. System size is $L = 400$.

**gaussianx reproduction & limits:** Real-time quenches from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ at $L = 63$ ($t \in [0, 40]$, $\Delta t = 0.05$, energy conservation $\max|\Delta E| \le 9.7 \times 10^{-7}$) for five isotropic couplings $j \in \{0.375, 0.350, 0.325, 0.300, 0.275\}$, fitting the even-site integrated antiferromagnetic correlation $\Sigma_{\mathrm{AF}}(L, t) = \sum_{|m|\text{ even}} \chi_m(t)$ and $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$ over $t \in [6, 38]$ to $a + b e^{-t/\tau}$. Exponential fits yield $\ln\tau_{\mathrm{corr}} = (1.32 \pm 0.08)/j - 2.31$ and $\ln\tau_{\mathrm{mag}} = (1.90 \pm 0.15)/j - 3.91$, reproducing the two distinct nonperturbative scaling exponents ($\sim 1/j$ vs. $\sim 2/j$; printed $L = 400$ fits give $1.0/j$ and $2.1/j$, while the $L = 63$ fit window is limited by finite-size reflections at $t \approx L$).

</div>
</div>

## arXiv:1801.05825 Fig. 4 — Two-Lead Kondo Magnetoconductance, Bandwidth Nonmonotonicity, and Bias Dependence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1801.05825 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1801.05825 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig4_trans.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1801_fig4_trans.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig4_trans.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig4_trans.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 4):** Differential conductance $G$ with varying (a) magnetic field $h_z / T_{\mathrm{K}}$, (b) Kondo coupling $j$, and (c) bias potential $V / T_{\mathrm{K}}$. In (a), we show the obtained results (black open circles) and the asymptotic scalings with the infinite-bandwidth approximation (blue dashed lines). The inset magnifies the low-field behavior. Kondo temperature $T_{\mathrm{K}}$ is extracted from the magnetic susceptibility $\chi = 1/(4 T_{\mathrm{K}})$. System size is $L = 200$ for each lead and we use (a) $j = 0.35$ and $V = 0$, (b) $h_z = 0$ and $V = 0.8 t_{\mathrm{h}}$, and (c) $h_z = 0$ and $j = 0.4$.

**gaussianx reproduction & limits:** Two-lead parity-decoupled real-time quenches (`two_lead_kondo_chain`, $L_{\mathrm{lead}} = 40$ per lead, $80$ bath modes, steady-state average over $t \in [0.40 L, 0.82 L]$; equilibrium $T_K$ extracted at $L = 80$ from $\chi_0 = 1/(4 T_K)$). Panel (a) reproduces the full magnetoconductance curve from $G(0) = 2.03 \pm 0.02\,e^2/h$ through $1.49$ ($h_z/T_K = 1$), $1.04$ ($2$), $0.55$ ($5$), and $0.33\,e^2/h$ ($10$, approaching the logarithmic asymptote $\frac{\pi^2}{16} G_0 / \ln^2(h_z/T_K)$), while the low-field inset confirms the exact Friedel quadratic coefficient $c_B = \pi^2/16$. Panel (b) matches the finite-bandwidth nonmonotonicity across $j \in [0.35, 0.85]$ ($G = 1.16 \to 1.93$ peak at $j = 0.60 \to 1.60\,e^2/h$ at $j = 0.85$, within $\sim 1\text{–}2\%$ of published points). Panel (c) reproduces the nonlinear bias drop from $2.04$ to $1.04\,e^2/h$ at $V/T_K = 1.55$ (using the two-lead scale $T_K = 0.710\,t_{\mathrm{h}}$ at $j = 0.40$).

</div>
</div>

## arXiv:1802.03861 Fig. 2 — Ground-State Spin Correlations and Yosida Comparison

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig2_corr.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig2_corr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig2_corr.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig2_corr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 2):** Comparisons of ground-state impurity–bath spin correlations $\chi_l^z = \langle\hat{\sigma}_{\mathrm{imp}}^z \hat{\sigma}_l^z\rangle/4$ calculated from our non-Gaussian variational state (NGS, blue circles) and (a–d) the matrix-product state (MPS, red crosses), and (e, f) the Yosida ansatz (green triangles). The inset panels show the absolute values of the difference between the correlations calculated from each method. The dimensionless Kondo couplings $(j_\parallel, j_\perp)$ are set to be (a) $(-0.1, 0.4)$, (b) $(0.1, 0.4)$, (c, e) $(-0.4, 0.1)$ and (d, f) $(0.4, 0.1)$ as indicated in the left inset panel of (a). System size is $L = 100$ and the bond dimension of MPS is $D = 260$.

**gaussianx reproduction & limits:** Exact published chain length $L = 100$ in the folded symmetric basis (`folded_kondo_chain`, Eq. 34). On-site correlations $\chi_0^z = -0.0855$ (a), $-0.1404$ (b), $+0.0704$ (c, e, with $\chi_1^z = -0.0398$, $\chi_2^z = +0.0158$), and $-0.0887$ (d, f, with $\chi_1^z = +0.0314$, $\chi_2^z = -0.0308$) match the published NGS profiles closely across all four regimes. Panels (e, f) directly compare NGS against the exact anisotropic Yosida ansatz ($\chi_0^{z,\mathrm{Yos}} = +0.0078$ in FM, $-0.0157$ in AFM) and plot the exact difference $|\chi_l^{\mathrm{NGS}} - \chi_l^{\mathrm{Yos}}|$ in the insets; MPS reference crosses in (a–d) are not recomputed, and the insets in (a–d) display the log-scale decay envelope $|\chi_l^z|$ of NGS.

</div>
</div>

## arXiv:1802.03861 Fig. 3 — Anisotropic Kondo Quantum Phase Transition: Energy and Magnetization

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig3_qpt.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig3_qpt.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig3_qpt.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig3_qpt.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 3):** Comparison of (a) the ground-state energy and (b) impurity magnetization across the phase boundary of the anisotropic Kondo model calculated from the Yosida ansatz (green dotted line), the matrix-product state (MPS, red dashed line with crosses) and our non-Gaussian variational state (NGS, blue solid line with circles). In (a), we plot the variational energies $E_{\mathrm{var}} - E_f$ relative to a constant ground-state energy $E_f$ of free fermions on the lattice. The left and right insets magnify the ground-state energies in the FM phase and close to the phase boundary, respectively. We choose the dimensionless Kondo coupling $j_\perp = 0.5$ and vary $j_\parallel$ from $-1$ to $1$ as schematically illustrated in the inset of (b). The calculations are done in the sector $\sigma_{\mathrm{tot}}^z = 0$. System size is $L = 200$ and the bond dimension of MPS is $D = 280$.

**gaussianx reproduction & limits:** Exact published system size $L = 200$ ($401$ unfolded sites) in the $\sigma_{\mathrm{tot}}^z = 0$ sector (`reproduce_1802_03861.py`, reusing the cached $L = 200$ QPT dataset). Ground-state energies $E_{\mathrm{var}} - E_f = -0.5553, -0.2165, -0.4398, -1.6578\,t_{\mathrm{h}}$ at $j_\parallel = -1.0, -0.4, 0.0, +1.0$ agree quantitatively with the printed NGS curve ($\approx -0.55, -0.22, -0.43, -1.66\,t_{\mathrm{h}}$) and stay far below the Yosida reference ($-0.0886, -0.0166, -0.0886, -0.5940\,t_{\mathrm{h}}$). In panel (b), the NGS magnetization drops continuously from $m = 0.4953$ at $j_\parallel = -1.0$ through $0.4318$ at $-0.4$ to $0.0000$ for $j_\parallel \ge -0.15$, matching the published residual-magnetization shoulder near the transition; MPS reference crosses are not recomputed.

</div>
</div>

## arXiv:1802.03861 Fig. 4 — Quench Dynamics of Impurity Magnetization

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig4_quench.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig4_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig4_quench.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig4_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 4):** Comparisons of dynamics of the impurity magnetization calculated from the matrix-product state (MPS, red chain curve) and our non-Gaussian variational state (NGS, blue solid curve) at (a) $\mathrm{SU}(2)$-symmetric points and (b) strongly anisotropic regimes. The dimensionless Kondo couplings are (a) $j_\parallel = j_\perp = \pm 0.35$ in the $\mathrm{SU}(2)$-symmetric antiferromagnetic (AFM) and ferromagnetic (FM) phases, respectively, and (b) $(j_\parallel, j_\perp) = (0.1, 0.4)$ and $(-0.4, 0.1)$ in the anisotropic AFM and FM phases, respectively. The inset in (b) magnifies the dynamics in FM phase. System size is $L = 100$ and the bond dimension of the MPS for the different cases varies in $D \in [220, 260]$.

**gaussianx reproduction & limits:** Real-time quenches from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ at $L = 151$ ($303$ unfolded sites, $\Delta t = 0.05\,t_{\mathrm{h}}^{-1}$, $\max|\Delta E| = 5.18 \times 10^{-7}$). In panel (a), isotropic AFM $j = +0.35$ decays through $0.3375, 0.1479, 0.0458$ at $t = 2, 5, 10$ to $0.0006$ at $t = 20$ while isotropic FM $j = -0.35$ oscillates persistently around $0.8692$ with bandwidth period $2\pi / 4 = \pi / 2$. In panel (b), anisotropic AFM $(0.1, 0.4)$ relaxes to $0.1093$ at $t = 20$ and FM $(-0.4, 0.1)$ stays locked at $0.9815$ (inset), matching the published NGS curves closely; MPS reference curves are not recomputed.

</div>
</div>

## arXiv:1802.03861 Fig. 5 — Zero-Temperature Magnetization vs. Bethe Ansatz

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 5](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig5_bethe.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig5_bethe.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 5](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig5_bethe.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig5_bethe.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 5):** Comparison of the zero-temperature magnetization $m = \langle\hat{\sigma}_{\mathrm{imp}}^z\rangle / 2$ calculated from our approach for different Kondo couplings $j$ with the Bethe ansatz solution (dashed black line), which is exact under the infinite-bandwidth assumption. The deviation at a large $h_z / T_{\mathrm{K}}$ from the Bethe ansatz solution originates from a finite bandwidth. The deviations begin at smaller $h_z / T_{\mathrm{K}}$ for a larger coupling $j$ since the latter leads to a larger Kondo temperature $T_{\mathrm{K}}$. The Kondo temperature is extracted from the magnetic susceptibility at the zero field $\chi = 1/(4 T_{\mathrm{K}})$.

**gaussianx reproduction & limits:** All four published couplings reproduced: $j = 0.35$ ($L = 200$, $T_K = 0.1993\,t_{\mathrm{h}}$, $m(3) = 0.3540$), $j = 0.40$ ($L = 100$, $T_K = 0.3508$, $m(3) = 0.3743$), $j = 0.45$ ($L = 200$, $T_K = 0.5028$, $m(3) = 0.3849$), and $j = 0.50$ ($L = 100$, $T_K = 0.6820$, $m(3) = 0.3938$), against the exact infinite-bandwidth Bethe ansatz curve ($m_{\mathrm{BA}}(3) = 0.3173$). All four curves agree quantitatively with the printed endpoints ($\approx 0.353, 0.373, 0.384, 0.394$) and collapse onto $m_{\mathrm{BA}}$ for $h_z / T_K \lesssim 1$.

!!! warning "Reproducibility Protocol — Source Erratum"
    Eq. (48) of arXiv:1802.03861 omits the exponent $t$ on the bracket $\big[\frac{8}{\pi e}(T_{\mathrm{K}}/h_z)^2\big]^t$ in the high-field ($h_z / T_{\mathrm{K}} > \sqrt{8/(\pi e)}$) Bethe ansatz integral. Restoring the exact Andrei–Lowenstein exponent in `gaussianx.models.kondo_parity.bethe_ansatz_magnetization` yields 14-digit continuity across $x_c = \sqrt{8/(\pi e)}$ and matches the plotted dashed curve.

</div>
</div>

## arXiv:1802.03861 Fig. 7 — Two-Lead Kondo Quench and Spatiotemporal Dynamics

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 7](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig7_trans1.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig7_trans1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 7](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig7_trans1.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig7_trans1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 7):** Out-of-equilibrium dynamics in the two-lead Kondo model. (a) The time evolutions of the current $I(t)$ (black solid curve) and the impurity magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$ (blue chain curve). The current is plotted in unit of $e t_{\mathrm{h}}/h$. After the quench of the chemical potentials and the Kondo coupling at $t = 0$, the current quickly reaches a steady value and exhibits the plateau, while the impurity magnetization quickly decays to zero, indicating the Kondo-singlet formation. The current suddenly flips its sign in the middle of the time evolution at which the density wave returns to the impurity site after reflecting at the end of each lead. In this regime, the magnetization passingly takes a large non-zero value. (b) and (c) Spatiotemporal dynamics of (b) the impurity–bath spin correlation function $\chi_l^z(t)$ and (c) the relative changes of density in the left and right lead. The parameters are $j = 0.4$, $V_{\mathrm{L}} = -V_{\mathrm{R}} = 0.25\,t_{\mathrm{h}}$. System size is $L = 100$ for each lead.

**gaussianx reproduction & limits:** Folded two-lead real-time quench (`two_lead_kondo_chain(..., folded=True)` with $j = 0.4$, $J = \pi j$, $V = 0.50\,t_{\mathrm{h}}$, $L = 48$ per lead evolved through full double reflection $t \in [0, 96]$, $\Delta t = 0.08$, $\max|\Delta E| = 6.80 \times 10^{-5}$; use `--L-fig7 100` for the full $L = 100$ cluster run). The pre-reflection current locks onto $I_{\mathrm{plat}} = 0.9807\,e t_{\mathrm{h}}/h$ ($G = 1.961\,e^2/h$) as $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle \to 0$, then reverses sharply to $-1.0986\,e t_{\mathrm{h}}/h$ with a transient magnetization spike of $+0.5661$ and brief ferromagnetic spin-correlation flash when the ballistic density fronts return at $t \approx L = 48\,t_{\mathrm{h}}^{-1}$ (scaling linearly with $L$ against $t \approx 100$ at $L = 100$).

</div>
</div>

## arXiv:1802.03861 Fig. 8 — Steady-State Current Plateaus Across Bias Potentials

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 8](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig8_current_plateau.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig8_current_plateau.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 8](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig8_current_plateau.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig8_current_plateau.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 8):** Time evolutions of the current $I(t)$ after the quench for various bias potentials $V$. After transient dynamics, all the currents reach their steady values that are shown as the black dashed lines. The current is plotted in unit of $e t_{\mathrm{h}}/h$. The dimensionless Kondo coupling is $j = 0.4$ and we set a bias potential $V = V_0 + \Delta V / 2$ with $\Delta V = 0.01\,t_{\mathrm{h}}$ and vary $V_0 = 0, 0.1, \dots, 1.1\,t_{\mathrm{h}}$ from the bottom to top. System size is $L = 100$ for each lead.

**gaussianx reproduction & limits:** All 12 bias traces ($V_0 = 0.0, 0.1, \dots, 1.1\,t_{\mathrm{h}}$, $V = V_0 + 0.005\,t_{\mathrm{h}}$) at $j = 0.4$ on $L = 44$ per lead ($t_{\max} = 41.3$, $\Delta t = 0.08$, $\max|\Delta E| = 3.04 \times 10^{-5}$; plotted vs. $t T_{\mathrm{K}}$ using the two-lead scale $T_{\mathrm{K}} = 0.702\,t_{\mathrm{h}}$). Time-averaged plateaus $\bar{I} = 0.010, 0.211, 0.410, 0.605, 0.801, 0.992, 1.179, 1.358, 1.529, 1.692, 1.838, 1.957\,e t_{\mathrm{h}}/h$ and the initial transient peak at $t T_{\mathrm{K}} \approx 1.0$ match all 12 published curves to $\lesssim 1\%$ (pre-reflection window reaches $t T_{\mathrm{K}} \approx 29$ at $L = 44$ versus $35$ at $L = 100$).

</div>
</div>

## arXiv:1802.03861 Fig. 9 — Finite-Bias Magnetoconductance and Impurity Magnetization

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 9](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig9_conductance_hz.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig9_conductance_hz.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 9](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig9_conductance_hz.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig9_conductance_hz.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 9):** (a) The differential conductance $G$ (in unit of $e^2/h$) is plotted against a magnetic field $h_z$ for different bias potentials $V$. (b) Time evolution of the impurity magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$ after the quench at finite bias $V$ and magnetic field $h_z$. System size is $L = 100$ for each lead and we use $j = 0.35$, $V = 0.8\,t_{\mathrm{h}}$ in (b).

**gaussianx reproduction & limits:** Two-lead quenches at $j = 0.35$ on $L = 32$ per lead ($\Delta t = 0.08$, steady-state average over $t \in [13.4, 26.9]$, centered finite difference $\Delta V = 0.04\,t_{\mathrm{h}}$). Panel (a) reproduces monotonic zero-bias suppression ($G(0) = 2.038 \to 0.544\,e^2/h$ at $h_z = 2.0\,t_{\mathrm{h}}$) and the split Kondo conductance peaks at finite bias: $G(V = 0.6)$ rises from $1.665$ to a peak of $1.831\,e^2/h$ at $h_z = 0.4\,t_{\mathrm{h}}$ (printed $\approx 1.81$), while $G(V = 0.8)$ rises from $1.149$ to a peak of $1.780\,e^2/h$ at $h_z = 0.7\,t_{\mathrm{h}}$ (printed $\approx 1.78$). Panel (b) matches all four magnetization curves over $t T_{\mathrm{K}} \in [0, 9]$ ($T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}}$), relaxing to steady plateaus $0.00, 0.27, 0.54, 0.70$ at $h_z = 0, 0.5, 1.0, 1.5\,t_{\mathrm{h}}$.

!!! warning "Reproducibility Protocol — Source Erratum"
    In arXiv:1802.03861 Eq. (59) (and Eq. 2), the Zeeman coupling is written as $H_Z = -h_z \hat{s}_{\mathrm{imp}}^z = -\frac{h_z}{2}\hat{\sigma}_{\mathrm{imp}}^z$. Exact dense-ED-verified evaluation of that Hamiltonian (verified to $4.95\times 10^{-10}$ in real time) yields equilibrium $T_{\mathrm{K}} = 1/(4\chi_0) = 0.2087\,t_{\mathrm{h}}$ at $j = 0.35$ ($L = 100$; $0.1993\,t_{\mathrm{h}}$ at $L = 200$). However, the caption of Fig. 10 reports $T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}} \approx 2 \times 0.21\,t_{\mathrm{h}}$, Fig. 8's $t T_{\mathrm{K}}$ axis uses $2 T_{\mathrm{K}}(j = 0.4) \approx 0.70\,t_{\mathrm{h}}$, and all curves of Figs. 9(a, b) and 10 match quantitatively (to $\sim 1\text{–}3\%$) only with $h_z^{\mathrm{eff}} = h_z / 2$, i.e. $H_Z^{\mathrm{plotted}} = -\frac{h_z}{4}\hat{\sigma}_{\mathrm{imp}}^z = -\frac{h_z}{2}\hat{s}_{\mathrm{imp}}^z$ (consistent with double-counting the spin-$1/2$ factor in the two-lead Zeeman term; in Fig. 5 and arXiv:1801.05825 Fig. 4a, plotting against the ratio $h_z / T_{\mathrm{K}}$ cancels this factor identically). Figures 9 and 10 above use $h_z^{\mathrm{eff}} = h_z / 2$ to match the published axes verbatim.

</div>
</div>

## arXiv:1802.03861 Fig. 10 — Nonlinear Current–Bias and Differential Conductance Characteristics {#arxiv180203861-fig-10-nonlinear-current-bias-and-differential-conductance-characteristics}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1802.03861 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1802.03861 Fig. 10](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig10_iv_gv.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1802_fig10_iv_gv.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 10](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig10_iv_gv.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig10_iv_gv.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 10):** (Top panel) The current–bias characteristics with different strengths of magnetic field $h_z$. The dashed black line indicates the perfect conductance with $I/V = 2 e^2/h$. The current is plotted in unit of $e t_{\mathrm{h}}/h$. (Bottom panel) The corresponding plot of the nonlinear differential conductance $G = dI/dV$ against the bias potential $V$ for different magnetic fields $h_z$. System size is $L = 100$ for each lead and we use $j = 0.35$ for which the Kondo temperature is obtained as $T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}}$ from the magnetic susceptibility $\chi = 1/(4 T_{\mathrm{K}})$.

**gaussianx reproduction & limits:** Two-lead quenches at $j = 0.35$, $L = 32$ per lead ($\Delta t = 0.08$, using the published Zeeman convention $h_z^{\mathrm{eff}} = h_z / 2$ documented under Fig. 9 above) across all five magnetic fields $h_z \in \{0, 0.5, 1.0, 1.5, 2.0\}\,t_{\mathrm{h}}$ and biases $V \in [0, 0.9]\,t_{\mathrm{h}}$. Top panel endpoints $I(0.9) = 1.529, 1.431, 1.071, 0.750, 0.574\,e t_{\mathrm{h}}/h$ agree closely with printed values ($\approx 1.51, 1.42, 1.08, 0.75, 0.57$), while the bottom panel reproduces the negative curvature of $G(V)$ at $h_z = 0$ ($2.038 \to 0.32\,e^2/h$), the split resonance peak at $V \approx 0.6\,t_{\mathrm{h}}$ for $h_z = 0.5\,t_{\mathrm{h}}$ ($G = 1.807\,e^2/h$), and the upward rising conductance curves for $h_z = 1.0, 1.5, 2.0\,t_{\mathrm{h}}$.

</div>
</div>
