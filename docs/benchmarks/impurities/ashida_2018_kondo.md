# Kondo screening and transport { #parity-decoupled-kondo-impurity-benchmarks-arxiv180105825-180203861 }

<!-- illustration: kondo -->

Each impurity spin flip switches the number of spin-up electrons in the leads between even and odd. This symmetry lets `gaussianx` solve for the electrons alone.

<div class="bench-meta" markdown="1">
<span class="scope">Smaller chains</span> The first study uses chains of length 63–200 in place of 400. The transport runs use shorter leads. The MPS reference curves come from the paper.

<details markdown="1">
<summary>Ashida et al. (2018) · Methods and code</summary>

**Papers:** Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac & E. Demler, *Solving quantum impurity problems in and out of equilibrium with variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825); *Variational principle for quantum impurity systems in and out of equilibrium: application to Kondo problems*, Phys. Rev. B **98**, 024103 (2018), [arXiv:1802.03861](https://arxiv.org/abs/1802.03861). (Pure Anderson impurity benchmarks from T. Shi, J. I. Cirac & E. Demler, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) are documented on the [Anderson–Holstein page](shi_2019_anderson_holstein.md).)

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [reproduce_1801_05825.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1801_05825.py), [reproduce_1802_03861.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1802_03861.py)

`SpinParityDecoupling(mode="spin_up")` applies a unitary transformation that couples the spin-$1/2$ impurity to the spin-up fermion parity of one or two noninteracting metallic leads. In each sector, we approximate the transformed state with a fermionic Gaussian.

The division-free Pfaffian and adjugate calculation stays exact even where $\langle P \rangle = 0$. It agrees with dense exact diagonalization to $< 10^{-12}$. We minimize the energy in imaginary time along Bogoliubov Cayley geodesics and compare every numerical figure from both papers.

**Compute:** CPU node (float64) & 3× GPUs (float64) · full $L = 200$ QPT/cloud/Bethe sweep in 2,290.5 s and $L = 151$ real-time quenches in 1,996.5 s on a CPU node (reduced local runs: ~183 s and ~253 s on a single CPU workstation) · full $L_{\mathrm{lead}} = 100$ ($N = 200$) two-lead transport suite in ~1.5 h wall time on 3× GPUs.

</details>

</div>

## Coverage Ledger

### arXiv:1801.05825 (Phys. Rev. Lett. 121, 026805) — 4/4 numerical figures, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–c) | Numerical (anisotropic $\chi_l^z$, quench $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$, light cones) | <span class="scope">Partial · L = 63 and 80 vs 400</span> | [arXiv:1801.05825 Fig. 1](#arxiv180105825-fig-1-anisotropic-kondo-correlations-quench-magnetization-and-spatiotemporal-light-cones) |
| Fig. 2(a, b) | Numerical (screening length $\xi_{\mathrm{K}}$ & universal cloud collapse) | <span class="scope">Partial · L = 200 vs 400</span> | [arXiv:1801.05825 Fig. 2](#arxiv180105825-fig-2-kondo-screening-length-scaling-and-universal-cloud-collapse) |
| Fig. 3(a, b) | Numerical (relaxation time scales $\tau_{\mathrm{corr}}, \tau_{\mathrm{mag}}$) | <span class="scope">Partial · L = 63 vs 400</span> | [arXiv:1801.05825 Fig. 3](#arxiv180105825-fig-3-nonperturbative-scaling-of-correlation-and-magnetization-relaxation-times) |
| Fig. 4(a–c) | Numerical (magnetoconductance, coupling & bias conductance) | <span class="scope">Partial · 40 vs 200 sites per lead</span> | [arXiv:1801.05825 Fig. 4](#arxiv180105825-fig-4-two-lead-kondo-magnetoconductance-bandwidth-nonmonotonicity-and-bias-dependence) |

### arXiv:1802.03861 (Phys. Rev. B 98, 024103) — 8/8 numerical figures, 2 schematics, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1 | Schematic (canonical parity decoupling) | N/A (schematic) | — |
| Fig. 2(a–f) | Numerical (ground-state $\chi_l^z$ vs MPS & Yosida) | Compared | [arXiv:1802.03861 Fig. 2](#arxiv180203861-fig-2-ground-state-spin-correlations-and-yosida-comparison) |
| Fig. 3(a, b) | Numerical (anisotropic Kondo QPT energy & magnetization) | Compared | [arXiv:1802.03861 Fig. 3](#arxiv180203861-fig-3-anisotropic-kondo-quantum-phase-transition-energy-and-magnetization) |
| Fig. 4(a, b) | Numerical (real-time quench magnetization vs MPS) | Compared | [arXiv:1802.03861 Fig. 4](#arxiv180203861-fig-4-quench-dynamics-of-impurity-magnetization) |
| Fig. 5 | Numerical (zero-$T$ magnetization vs Bethe ansatz) | Compared | [arXiv:1802.03861 Fig. 5](#arxiv180203861-fig-5-zero-temperature-magnetization-vs-bethe-ansatz) |
| Fig. 6 | Schematic (two-lead Kondo model) | N/A (schematic) | — |
| Fig. 7(a–c) | Numerical (two-lead quench $I(t)$, $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$, $\chi_l^z$, $\Delta n_l$) | <span class="scope">Partial · 48 vs 100 sites per lead</span> | [arXiv:1802.03861 Fig. 7](#arxiv180203861-fig-7-two-lead-kondo-quench-and-spatiotemporal-dynamics) |
| Fig. 8 | Numerical (steady-state current plateaus $I(t)$ across biases) | <span class="scope">Partial · 44 vs 100 sites per lead</span> | [arXiv:1802.03861 Fig. 8](#arxiv180203861-fig-8-steady-state-current-plateaus-across-bias-potentials) |
| Fig. 9(a, b) | Numerical (split Kondo conductance $G(h_z)$ & finite-bias $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$) | <span class="scope">Partial · 32 vs 100 sites per lead</span> | [arXiv:1802.03861 Fig. 9](#arxiv180203861-fig-9-finite-bias-magnetoconductance-and-impurity-magnetization) |
| Fig. 10 | Numerical (nonlinear $I(V)$ and $G(V) = dI/dV$ under magnetic field) | <span class="scope">Partial · 32 vs 100 sites per lead</span> | [arXiv:1802.03861 Fig. 10](#arxiv180203861-fig-10-nonlinear-current-bias-and-differential-conductance-characteristics) |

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · L = 63 and 80 vs 400</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 1](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig1_aniso.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig1_aniso.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 1):** (a) Ground-state impurity–bath spin correlation $\chi_l^z$ of the anisotropic Kondo model. (a, inset) The RG phase diagram and the parameters $(j_\parallel, j_\perp)$ corresponding to I $(-0.5, 0.2)$ (blue square) in the ferromagnetic phase (FM), II $(0.5, 0.2)$ (red triangle) and III $(-1.85, 2)$ (brown circle) in the antiferromagnetic phase (AFM). (b) Quench dynamics of the impurity magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$. (c) The corresponding spatiotemporal dynamics of correlations $\chi_l^z(t)$ in I FM phase, II AFM phase, III easy-plane FM regime and IV the same as in III but on a different scale. System size is $L = 400$.

**gaussianx reproduction & limits:** We compute ground-state correlations $\chi_l^z$ on a chain of length $L = 80$. The real-time quench starts from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ and runs to $t = 50\,t_{\mathrm{h}}^{-1}$ at $L = 63$ ($125$ unfolded sites, time step $\Delta t = 0.05\,t_{\mathrm{h}}^{-1}$). The on-site correlations are $\chi_0^z = +0.0823$ (I, FM), $-0.1455$ (II, AFM), and $-0.2002$ (III, easy-plane AFM). All three match the published values to 3 digits. After the quench, regime I stays polarized near $\langle\sigma_{\mathrm{imp}}^z\rangle \approx 0.935$ and oscillates with the bandwidth period $\pi/2$ (inset). Regime II decays monotonically to $+0.0785$ at $t = 50$. Easy-plane regime III overshoots below zero to $\min\langle\sigma_{\mathrm{imp}}^z\rangle = -0.2054$. Its spin correlation also flips from FM to AFM near $t \approx 18$, as shown in closeup IV. At $L = 63$, ballistic light cones reflect from the boundary near $t \approx 31\,t_{\mathrm{h}}^{-1}$, compared with $t \approx 200$ at $L = 400$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · L = 200 vs 400</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig2_cloud.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig2_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 2):** Ground-state properties of the Kondo model. (a) Screening length $\xi_{\mathrm{K}}$ plotted for different Kondo coupling $j = \rho_{\mathrm{F}} J$ and thresholds $f$. The dashed lines indicate the scaling $\xi_{\mathrm{K}} \propto e^{1/j}$. (inset) The Kondo length $\xi_{\mathrm{K}}$ is extracted as a length scale in which a fraction $1 - f$ of total antiferromagnetic correlations is contained. (b) Spin correlations plotted in the dimensionless unit of $\xi_{\mathrm{K}}$ for $f = 0.05$, collapsing onto the universal curve. The dashed lines indicate the scaling $l^{-1}$ ($l^{-2}$) in short (long) distance. System size is $L = 400$.

**gaussianx reproduction & limits:** We compute $\mathrm{SU}(2)$-symmetric ground states at $L = 200$ ($401$ unfolded sites) for couplings $j \in \{0.30, 0.35, 0.40, 0.45, 0.50\}$. The total screening sum $\Sigma_\chi$ lies in $[-0.7494, -0.7483]$, within $0.08\%\text{–}0.23\%$ of the exact singlet value $-3/4$. Across thresholds $f = 0.05, 0.08, 0.10$, the screening length follows $\xi_{\mathrm{K}} \propto e^{1.07/j}$. The rescaled even-site correlations $|\chi_l|\xi_{\mathrm{K}}$ collapse onto one universal curve. That curve crosses over from $l^{-1}$ at short distances ($l \ll \xi_{\mathrm{K}}$) to $l^{-2}$ at long distances ($l \gg \xi_{\mathrm{K}}$).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · L = 63 vs 400</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig3_dy.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig3_dy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 3):** Relaxation time scales $\tau$ in (a) correlation and (b) magnetization plotted for different Kondo coupling $j = \rho_{\mathrm{F}} J$. (Insets) The relaxation times are extracted by fitting $\Sigma_{\mathrm{AF}}(L)(t)$ and $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$ in long-time regime with the function $a + b e^{-t/c}$. The dashed lines in the main panels indicate the fitted lines, showing nonperturbative scaling $\ln \tau \propto 1/j$. System size is $L = 400$.

**gaussianx reproduction & limits:** We run real-time quenches from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ on $L = 63$ ($t \in [0, 40]$, time step $\Delta t = 0.05$, energy drift $\max|\Delta E| \le 9.7 \times 10^{-7}$). We test five isotropic couplings $j \in \{0.375, 0.350, 0.325, 0.300, 0.275\}$. Over $t \in [6, 38]$, we fit both the even-site antiferromagnetic sum $\Sigma_{\mathrm{AF}}(L, t) = \sum_{|m|\text{ even}} \chi_m(t)$ and the impurity magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$ to $a + b e^{-t/\tau}$. These fits give $\ln\tau_{\mathrm{corr}} = (1.32 \pm 0.08)/j - 2.31$ and $\ln\tau_{\mathrm{mag}} = (1.90 \pm 0.15)/j - 3.91$. This reproduces the two distinct nonperturbative scaling exponents ($\sim 1/j$ versus $\sim 2/j$). Published $L = 400$ fits give $1.0/j$ and $2.1/j$; at $L = 63$, boundary reflections near $t \approx L$ limit the fit window.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 40 vs 200 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1801.05825 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig4_trans.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1801_fig4_trans.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 4):** Differential conductance $G$ with varying (a) magnetic field $h_z / T_{\mathrm{K}}$, (b) Kondo coupling $j$, and (c) bias potential $V / T_{\mathrm{K}}$. In (a), we show the obtained results (black open circles) and the asymptotic scalings with the infinite-bandwidth approximation (blue dashed lines). The inset magnifies the low-field behavior. Kondo temperature $T_{\mathrm{K}}$ is extracted from the magnetic susceptibility $\chi = 1/(4 T_{\mathrm{K}})$. System size is $L = 200$ for each lead and we use (a) $j = 0.35$ and $V = 0$, (b) $h_z = 0$ and $V = 0.8 t_{\mathrm{h}}$, and (c) $h_z = 0$ and $j = 0.4$.

**gaussianx reproduction & limits:** We run real-time quenches on two parity-decoupled leads (`two_lead_kondo_chain`, $L_{\mathrm{lead}} = 40$ per lead, $80$ bath modes). Steady-state currents are averaged over $t \in [0.40 L, 0.82 L]$, and the equilibrium Kondo temperature $T_K$ comes from the susceptibility $\chi_0 = 1/(4 T_K)$ at $L = 80$. In panel (a), the conductance falls from $G(0) = 2.03 \pm 0.02\,e^2/h$ to $1.49$ ($h_z/T_K = 1$), $1.04$ ($2$), $0.55$ ($5$), and $0.33\,e^2/h$ ($10$). At high field, $G$ approaches the logarithmic asymptote $\frac{\pi^2}{16} G_0 / \ln^2(h_z/T_K)$. The low-field inset matches the exact Friedel quadratic coefficient $c_B = \pi^2/16$. In panel (b), finite bandwidth makes $G$ nonmonotonic across $j \in [0.35, 0.85]$. It rises from $1.16$ to a peak of $1.93\,e^2/h$ at $j = 0.60$, then falls to $1.60\,e^2/h$ at $j = 0.85$. Every point lies within $\sim 1\text{–}2\%$ of the published curve. Panel (c) reproduces the nonlinear bias drop from $2.04$ to $1.04\,e^2/h$ at $V/T_K = 1.55$, using the two-lead scale $T_K = 0.710\,t_{\mathrm{h}}$ at $j = 0.40$.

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
<div class="fig-pane-label repro">gaussianx · Variational spin correlations · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 2](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig2_corr.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig2_corr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 2):** Comparisons of ground-state impurity–bath spin correlations $\chi_l^z = \langle\hat{\sigma}_{\mathrm{imp}}^z \hat{\sigma}_l^z\rangle/4$ calculated from our non-Gaussian variational state (NGS, blue circles) and (a–d) the matrix-product state (MPS, red crosses), and (e, f) the Yosida ansatz (green triangles). The inset panels show the absolute values of the difference between the correlations calculated from each method. The dimensionless Kondo couplings $(j_\parallel, j_\perp)$ are set to be (a) $(-0.1, 0.4)$, (b) $(0.1, 0.4)$, (c, e) $(-0.4, 0.1)$ and (d, f) $(0.4, 0.1)$ as indicated in the left inset panel of (a). System size is $L = 100$ and the bond dimension of MPS is $D = 260$.

**gaussianx reproduction & limits:** We use the published chain length $L = 100$ in the folded symmetric basis (`folded_kondo_chain`, Eq. 34). The on-site correlations are $\chi_0^z = -0.0855$ (a) and $-0.1404$ (b). In panels (c, e), $\chi_0^z = +0.0704$ with $\chi_1^z = -0.0398$ and $\chi_2^z = +0.0158$. In panels (d, f), $\chi_0^z = -0.0887$ with $\chi_1^z = +0.0314$ and $\chi_2^z = -0.0308$. All four profiles match the published NGS curves. Panels (e, f) compare NGS with the exact anisotropic Yosida ansatz ($\chi_0^{z,\mathrm{Yos}} = +0.0078$ in FM, $-0.0157$ in AFM), and their insets plot $|\chi_l^{\mathrm{NGS}} - \chi_l^{\mathrm{Yos}}|$. We do not recompute the MPS reference crosses in (a–d); instead, the insets show the log-scale NGS decay envelope $|\chi_l^z|$.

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
<div class="fig-pane-label repro">gaussianx — Variational curves only · MPS not recomputed</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig3_qpt.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig3_qpt.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 3):** Comparison of (a) the ground-state energy and (b) impurity magnetization across the phase boundary of the anisotropic Kondo model calculated from the Yosida ansatz (green dotted line), the matrix-product state (MPS, red dashed line with crosses) and our non-Gaussian variational state (NGS, blue solid line with circles). In (a), we plot the variational energies $E_{\mathrm{var}} - E_f$ relative to a constant ground-state energy $E_f$ of free fermions on the lattice. The left and right insets magnify the ground-state energies in the FM phase and close to the phase boundary, respectively. We choose the dimensionless Kondo coupling $j_\perp = 0.5$ and vary $j_\parallel$ from $-1$ to $1$ as schematically illustrated in the inset of (b). The calculations are done in the sector $\sigma_{\mathrm{tot}}^z = 0$. System size is $L = 200$ and the bond dimension of MPS is $D = 280$.

**gaussianx reproduction & limits:** We use the published system size $L = 200$ ($401$ unfolded sites) in the $\sigma_{\mathrm{tot}}^z = 0$ sector. At couplings $j_\parallel = -1.0, -0.4, 0.0, +1.0$, the variational energies are $E_{\mathrm{var}} - E_f = -0.5553, -0.2165, -0.4398, -1.6578\,t_{\mathrm{h}}$. These agree with the printed NGS curve ($\approx -0.55, -0.22, -0.43, -1.66\,t_{\mathrm{h}}$) and lie far below the Yosida energies ($-0.0886, -0.0166, -0.0886, -0.5940\,t_{\mathrm{h}}$). In panel (b), the NGS magnetization drops smoothly from $m = 0.4953$ at $j_\parallel = -1.0$ through $0.4318$ at $-0.4$ to $0.0000$ for $j_\parallel \ge -0.15$. This reproduces the published residual-magnetization shoulder near the transition. We do not recompute the MPS reference crosses.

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
<div class="fig-pane-label repro">gaussianx · Variational quench · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig4_quench.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig4_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 4):** Comparisons of dynamics of the impurity magnetization calculated from the matrix-product state (MPS, red chain curve) and our non-Gaussian variational state (NGS, blue solid curve) at (a) $\mathrm{SU}(2)$-symmetric points and (b) strongly anisotropic regimes. The dimensionless Kondo couplings are (a) $j_\parallel = j_\perp = \pm 0.35$ in the $\mathrm{SU}(2)$-symmetric antiferromagnetic (AFM) and ferromagnetic (FM) phases, respectively, and (b) $(j_\parallel, j_\perp) = (0.1, 0.4)$ and $(-0.4, 0.1)$ in the anisotropic AFM and FM phases, respectively. The inset in (b) magnifies the dynamics in FM phase. System size is $L = 100$ and the bond dimension of the MPS for the different cases varies in $D \in [220, 260]$.

**gaussianx reproduction & limits:** We run real-time quenches from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ at $L = 151$ ($303$ unfolded sites, time step $\Delta t = 0.05\,t_{\mathrm{h}}^{-1}$, energy drift $\max|\Delta E| = 5.18 \times 10^{-7}$). In panel (a), the isotropic AFM magnetization ($j = +0.35$) decays through $0.3375, 0.1479, 0.0458$ at $t = 2, 5, 10$ to $0.0006$ at $t = 20$. The isotropic FM magnetization ($j = -0.35$) oscillates around $0.8692$ with the bandwidth period $2\pi / 4 = \pi / 2$. In panel (b), anisotropic AFM $(0.1, 0.4)$ relaxes to $0.1093$ at $t = 20$, while FM $(-0.4, 0.1)$ stays locked at $0.9815$ (inset). All curves match the published NGS results; we do not recompute the MPS reference curves.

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

**gaussianx reproduction & limits:** We reproduce all four published couplings: $j = 0.35$ ($L = 200$, $T_K = 0.1993\,t_{\mathrm{h}}$, $m(3) = 0.3540$), $j = 0.40$ ($L = 100$, $T_K = 0.3508$, $m(3) = 0.3743$), $j = 0.45$ ($L = 200$, $T_K = 0.5028$, $m(3) = 0.3849$), and $j = 0.50$ ($L = 100$, $T_K = 0.6820$, $m(3) = 0.3938$). For comparison, the exact infinite-bandwidth Bethe ansatz gives $m_{\mathrm{BA}}(3) = 0.3173$. All four curves match the printed endpoints ($\approx 0.353, 0.373, 0.384, 0.394$) and collapse onto $m_{\mathrm{BA}}$ for $h_z / T_K \lesssim 1$.

!!! danger "Published Erratum"
    In the high-field Bethe ansatz integral ($h_z / T_{\mathrm{K}} > \sqrt{8/(\pi e)}$), Eq. (48) of arXiv:1802.03861 omits the exponent $t$ on the bracket $\big[\frac{8}{\pi e}(T_{\mathrm{K}}/h_z)^2\big]^t$. Restoring the exact Andrei–Lowenstein exponent in `gaussianx.models.kondo_parity.bethe_ansatz_magnetization` gives 14-digit continuity across $x_c = \sqrt{8/(\pi e)}$ and matches the published dashed curve.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 48 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 7](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig7_trans1.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig7_trans1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 7):** Out-of-equilibrium dynamics in the two-lead Kondo model. (a) The time evolutions of the current $I(t)$ (black solid curve) and the impurity magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$ (blue chain curve). The current is plotted in unit of $e t_{\mathrm{h}}/h$. After the quench of the chemical potentials and the Kondo coupling at $t = 0$, the current quickly reaches a steady value and exhibits the plateau, while the impurity magnetization quickly decays to zero, indicating the Kondo-singlet formation. The current suddenly flips its sign in the middle of the time evolution at which the density wave returns to the impurity site after reflecting at the end of each lead. In this regime, the magnetization passingly takes a large non-zero value. (b) and (c) Spatiotemporal dynamics of (b) the impurity–bath spin correlation function $\chi_l^z(t)$ and (c) the relative changes of density in the left and right lead. The parameters are $j = 0.4$, $V_{\mathrm{L}} = -V_{\mathrm{R}} = 0.25\,t_{\mathrm{h}}$. System size is $L = 100$ for each lead.

**gaussianx reproduction & limits:** We run a folded two-lead quench (`two_lead_kondo_chain(..., folded=True)`) at $j = 0.4$ ($J = \pi j$), bias $V = 0.50\,t_{\mathrm{h}}$, and length $L = 48$ per lead. The evolution covers double reflection over $t \in [0, 96]$ with time step $\Delta t = 0.08$ and energy drift $\max|\Delta E| = 6.80 \times 10^{-5}$ (pass `--L-fig7 100` for $L = 100$). Before reflection, the current holds at $I_{\mathrm{plat}} = 0.9807\,e t_{\mathrm{h}}/h$ ($G = 1.961\,e^2/h$) while $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$ decays to zero. When the ballistic density fronts return at $t \approx L = 48\,t_{\mathrm{h}}^{-1}$ (versus $t \approx 100$ at $L = 100$), the current flips sharply to $-1.0986\,e t_{\mathrm{h}}/h$. At the same time, the magnetization spikes to $+0.5661$ and the spin correlation briefly flashes ferromagnetic.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 44 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 8](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig8_current_plateau.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig8_current_plateau.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 8):** Time evolutions of the current $I(t)$ after the quench for various bias potentials $V$. After transient dynamics, all the currents reach their steady values that are shown as the black dashed lines. The current is plotted in unit of $e t_{\mathrm{h}}/h$. The dimensionless Kondo coupling is $j = 0.4$ and we set a bias potential $V = V_0 + \Delta V / 2$ with $\Delta V = 0.01\,t_{\mathrm{h}}$ and vary $V_0 = 0, 0.1, \dots, 1.1\,t_{\mathrm{h}}$ from the bottom to top. System size is $L = 100$ for each lead.

**gaussianx reproduction & limits:** We evolve all 12 bias traces ($V_0 = 0.0, 0.1, \dots, 1.1\,t_{\mathrm{h}}$, $V = V_0 + 0.005\,t_{\mathrm{h}}$) at coupling $j = 0.4$ on $L = 44$ per lead. Each run reaches $t_{\max} = 41.3$ with time step $\Delta t = 0.08$ and energy drift $\max|\Delta E| = 3.04 \times 10^{-5}$. Time is scaled by the two-lead Kondo temperature $T_{\mathrm{K}} = 0.702\,t_{\mathrm{h}}$. The time-averaged plateaus are $\bar{I} = 0.010, 0.211, 0.410, 0.605, 0.801, 0.992, 1.179, 1.358, 1.529, 1.692, 1.838, 1.957\,e t_{\mathrm{h}}/h$. Both these plateaus and the initial peak at $t T_{\mathrm{K}} \approx 1.0$ match all 12 published curves to $\lesssim 1\%$. At $L = 44$, the pre-reflection window reaches $t T_{\mathrm{K}} \approx 29$, compared with $35$ at $L = 100$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 9](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig9_conductance_hz.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig9_conductance_hz.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 9):** (a) The differential conductance $G$ (in unit of $e^2/h$) is plotted against a magnetic field $h_z$ for different bias potentials $V$. (b) Time evolution of the impurity magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$ after the quench at finite bias $V$ and magnetic field $h_z$. System size is $L = 100$ for each lead and we use $j = 0.35$, $V = 0.8\,t_{\mathrm{h}}$ in (b).

**gaussianx reproduction & limits:** We run two-lead quenches at coupling $j = 0.35$ on $L = 32$ per lead ($\Delta t = 0.08$). Steady-state currents are averaged over $t \in [13.4, 26.9]$, and conductance is obtained from centered finite differences with $\Delta V = 0.04\,t_{\mathrm{h}}$. In panel (a), zero-bias conductance falls monotonically from $G(0) = 2.038$ to $0.544\,e^2/h$ at $h_z = 2.0\,t_{\mathrm{h}}$. At finite bias, the Kondo peak splits. For $V = 0.6$, $G$ rises from $1.665$ to a peak of $1.831\,e^2/h$ at $h_z = 0.4\,t_{\mathrm{h}}$ (printed $\approx 1.81$). For $V = 0.8$, $G$ rises from $1.149$ to a peak of $1.780\,e^2/h$ at $h_z = 0.7\,t_{\mathrm{h}}$ (printed $\approx 1.78$). Panel (b) matches all four magnetization curves over $t T_{\mathrm{K}} \in [0, 9]$ ($T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}}$). They relax to steady plateaus of $0.00, 0.27, 0.54, 0.70$ at fields $h_z = 0, 0.5, 1.0, 1.5\,t_{\mathrm{h}}$.

!!! danger "Published Erratum"
    Equations (2) and (59) of arXiv:1802.03861 write the Zeeman coupling as $H_Z = -h_z \hat{s}_{\mathrm{imp}}^z = -\frac{h_z}{2}\hat{\sigma}_{\mathrm{imp}}^z$. Evaluating this Hamiltonian directly gives $T_{\mathrm{K}} = 1/(4\chi_0) = 0.2087\,t_{\mathrm{h}}$ at $j = 0.35$ for $L = 100$, and $0.1993\,t_{\mathrm{h}}$ for $L = 200$. Real-time evolution of this same Hamiltonian agrees with dense exact diagonalization to $4.95\times 10^{-10}$. In contrast, the Fig. 10 caption quotes $T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}} \approx 2 \times 0.21\,t_{\mathrm{h}}$, and the time axis of Fig. 8 uses $2 T_{\mathrm{K}}(j = 0.4) \approx 0.70\,t_{\mathrm{h}}$. All curves in Figs. 9(a, b) and 10 agree within $\sim 1\text{–}3\%$ only when we halve the field to $h_z^{\mathrm{eff}} = h_z / 2$. That corresponds to $H_Z^{\mathrm{plotted}} = -\frac{h_z}{4}\hat{\sigma}_{\mathrm{imp}}^z = -\frac{h_z}{2}\hat{s}_{\mathrm{imp}}^z$, as if the spin-$1/2$ factor were counted twice in the two-lead Zeeman term. In Fig. 5 and arXiv:1801.05825 Fig. 4(a), plotting against the ratio $h_z / T_{\mathrm{K}}$ cancels this factor identically. Figures 9 and 10 here use $h_z^{\mathrm{eff}} = h_z / 2$ to match the published axes.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1802.03861 Fig. 10](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig10_iv_gv.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_1802_fig10_iv_gv.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 10):** (Top panel) The current–bias characteristics with different strengths of magnetic field $h_z$. The dashed black line indicates the perfect conductance with $I/V = 2 e^2/h$. The current is plotted in unit of $e t_{\mathrm{h}}/h$. (Bottom panel) The corresponding plot of the nonlinear differential conductance $G = dI/dV$ against the bias potential $V$ for different magnetic fields $h_z$. System size is $L = 100$ for each lead and we use $j = 0.35$ for which the Kondo temperature is obtained as $T_{\mathrm{K}} = 0.4414\,t_{\mathrm{h}}$ from the magnetic susceptibility $\chi = 1/(4 T_{\mathrm{K}})$.

**gaussianx reproduction & limits:** We run two-lead quenches at coupling $j = 0.35$ and length $L = 32$ per lead ($\Delta t = 0.08$), using the Fig. 9 Zeeman convention $h_z^{\mathrm{eff}} = h_z / 2$. We sweep all five magnetic fields $h_z \in \{0, 0.5, 1.0, 1.5, 2.0\}\,t_{\mathrm{h}}$ and biases $V \in [0, 0.9]\,t_{\mathrm{h}}$. In the top panel, the endpoint currents $I(0.9) = 1.529, 1.431, 1.071, 0.750, 0.574\,e t_{\mathrm{h}}/h$ agree with the printed values ($\approx 1.51, 1.42, 1.08, 0.75, 0.57$). In the bottom panel, $G(V)$ curves downward at $h_z = 0$ ($2.038 \to 0.32\,e^2/h$). At $h_z = 0.5\,t_{\mathrm{h}}$, it forms a split resonance peak of $G = 1.807\,e^2/h$ near $V \approx 0.6\,t_{\mathrm{h}}$. For $h_z = 1.0, 1.5, 2.0\,t_{\mathrm{h}}$, the conductance curves rise with bias.

</div>
</div>
