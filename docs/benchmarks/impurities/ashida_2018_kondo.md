# Parity-Decoupled Kondo and Anderson Impurities (arXiv:1801.05825, 1802.03861)

<div class="bench-meta" markdown="1">
**Paper:** Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac & E. Demler, *Solving quantum impurity problems in and out of equilibrium with variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825); *Variational principle for quantum impurity systems in and out of equilibrium: application to Kondo problems*, Phys. Rev. B **98**, 024103 (2018), [arXiv:1802.03861](https://arxiv.org/abs/1802.03861); pure Anderson ($g = 0$) benchmarks also compare against T. Shi, J. I. Cirac & E. Demler, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) Figs. 3–4.

**gaussianx modules:** `gaussianx.transformations.parity` (`SpinParityDecoupling`, `AndersonParity`), `gaussianx.gaussian.fermion_twist`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [benchmarks/parity_impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/parity_impurity)
</div>

A unitary parity transformation entangling the impurity spin with the bath fermion-number parity decouples a spin-$1/2$ Kondo impurity or a single-orbital Anderson impurity from a non-interacting metallic bath, mapping the strongly correlated impurity Hamiltonian onto a parity-dressed fermionic Gaussian problem. gaussianx implements both `SpinParityDecoupling` and `AndersonParity` with division-free SVD Pfaffian/adjugate evaluation (exact through singular $\langle P \rangle = 0$ surfaces and verified to $< 10^{-12}$ against dense exact diagonalization at $L = 2, 3$) and Bogoliubov Cayley-geodesic imaginary-time minimization. The seven comparisons below cover the anisotropic Kondo phase transition, Kondo cloud scaling, Bethe ansatz magnetization, real-time quench dynamics, easy-plane dynamical crossover, and the pure Anderson limit.

## Figure 1 — Anisotropic Kondo Quantum Phase Transition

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

[![gaussianx Anisotropic Kondo QPT](../../assets/benchmarks/ashida_2018_kondo/repro_fig1_kondo_qpt.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig1_kondo_qpt.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 3):** Comparison of (a) the ground-state energy and (b) impurity magnetization across the phase boundary of the anisotropic Kondo model calculated from the Yosida ansatz (green dotted line), the matrix-product state (MPS, red dashed line with crosses) and our non-Gaussian variational state (NGS, blue solid line with circles). In (a), we plot the variational energies $E_{\mathrm{var}} - E_f$ relative to a constant ground-state energy $E_f$ of free fermions on the lattice. The left and right insets magnify the ground-state energies in the FM phase and close to the phase boundary, respectively. We choose the dimensionless Kondo coupling $j_\perp = 0.5$ and vary $j_\parallel$ from $-1$ to $1$ as schematically illustrated in the inset of (b). The calculations are done in the sector $\sigma_{\mathrm{tot}}^z = 0$. System size is $L = 200$ and the bond dimension of MPS is $D = 280$.

**gaussianx reproduction & limits:**

- **Setup:** Equilibrium calculations run at the published system size $L = 200$ ($401$ unfolded sites, $j_\perp = 0.5$, $j_\parallel \in [-1, 1]$) in the parity-decoupled Gaussian manifold using Bogoliubov Cayley-geodesic minimization.
- **Agreement:** In panel (a), $E_{\mathrm{var}} - E_f = -0.5553, -0.2165, -0.4398, -1.6578$ at $j_\parallel = -1.0, -0.4, 0.0, +1.0$ (printed $\approx -0.55, -0.22, -0.42, -1.66$), beating the Yosida ansatz throughout. In panel (b), $m = 0.4953$ at $j_\parallel = -1$ drops smoothly to zero near $j_\parallel \approx -0.2$, reproducing the published NGS curve.
- **Limits & errata:** Published MPS reference curves ($D = 280$) are not recomputed.

</div>
</div>

## Figure 2 — Kondo Screening Length and Universal Cloud Collapse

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

[![gaussianx Kondo Cloud Scaling and Collapse](../../assets/benchmarks/ashida_2018_kondo/repro_fig2_kondo_cloud.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig2_kondo_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 2):** Ground-state properties of the Kondo model. (a) Screening length $\xi_{\mathrm{K}}$ plotted for different Kondo coupling $j = \rho_{\mathrm{F}} J$ and thresholds $f$. The dashed lines indicate the scaling $\xi_{\mathrm{K}} \propto e^{1/j}$. (inset) The Kondo length $\xi_{\mathrm{K}}$ is extracted as a length scale in which a fraction $1 - f$ of total antiferromagnetic correlations is contained. (b) Spin correlations plotted in the dimensionless unit of $\xi_{\mathrm{K}}$ for $f = 0.05$, collapsing onto the universal curve. The dashed lines indicate the scaling $l^{-1}$ ($l^{-2}$) in short (long) distance. System size is $L = 400$.

**gaussianx reproduction & limits:**

- **Setup:** Isotropic antiferromagnetic ground states are solved at $L = 200$ ($401$ unfolded sites) across $j \in \{0.30, 0.35, 0.40, 0.45, 0.50\}$ via Bogoliubov Cayley-geodesic minimization; screening lengths $\xi_K(f)$ are extracted directly from the unfolded spin-correlation tails at $f = 0.05, 0.08, 0.10$.
- **Agreement:** The total screening sum rule $\Sigma_\chi \in [-0.7494, -0.7483]$ matches $-3/4$ within $0.08\%\text{–}0.23\%$. In panel (a), $\xi_K(f = 0.05)$ grows exponentially from $6.11$ ($j = 0.50$) to $25.57$ ($j = 0.30$) with scaling $\xi_K \propto e^{1.07/j}$. In panel (b), rescaled correlations $|\chi_l|\,\xi_K$ collapse onto a single universal curve crossing over from $l^{-1}$ to $l^{-2}$.
- **Limits & errata:** Computed at $L = 200$ compared with $L = 400$ in the paper; finite-size truncation slightly raises the fitted exponent from $1.00$ to $1.07$ at $f = 0.05$.

</div>
</div>

## Figure 3 — Zero-Temperature Magnetization vs. Exact Bethe Ansatz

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

[![gaussianx Bethe Ansatz Magnetization](../../assets/benchmarks/ashida_2018_kondo/repro_fig3_bethe_magnetization.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig3_bethe_magnetization.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 5):** Comparison of the zero-temperature magnetization $m = \langle \hat{\sigma}_{\mathrm{imp}}^z \rangle / 2$ calculated from our approach for different Kondo couplings $j$ with the Bethe ansatz solution (dashed black line), which is exact under the infinite-bandwidth assumption. The deviation at a large $h_z / T_{\mathrm{K}}$ from the Bethe ansatz solution originates from a finite bandwidth. The deviations begin at smaller $h_z / T_{\mathrm{K}}$ for a larger coupling $j$ since the latter leads to a larger Kondo temperature $T_{\mathrm{K}}$. The Kondo temperature is extracted from the magnetic susceptibility at the zero field $\chi = 1/(4 T_{\mathrm{K}})$.

**gaussianx reproduction & limits:**

- **Setup:** Field-dependent isotropic Kondo ground states at $L = 200$ ($401$ unfolded sites) for $j = 0.35$ and $j = 0.45$, with $T_K$ extracted from the zero-field susceptibility $\chi_0 = dm/dh_z|_{0} = 1/(4 T_K)$.
- **Agreement:** Extracting $T_K = 1/(4\chi_0) = 0.1993$ ($j = 0.35$) and $0.5028$ ($j = 0.45$) yields $m(3) = 0.3540$ and $0.3849$, matching the printed values ($\approx 0.353$ and $0.384$) and tracking the exact Bethe ansatz curve ($m_{\mathrm{BA}}(3) = 0.3173$) at low fields before showing the expected finite-bandwidth rise.
- **Limits & errata:** Eq. (48) of arXiv:1802.03861 omits the exponent $t$ on $\big[\frac{8}{\pi e}(T_K/h_z)^2\big]^t$ in the high-field Bethe integral; restoring the Andrei–Lowenstein exponent yields 14-digit continuity across $x_c = \sqrt{8/(\pi e)}$.

</div>
</div>

## Figure 4 — Real-Time Kondo Quench Dynamics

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

[![gaussianx Real-Time Kondo Quench](../../assets/benchmarks/ashida_2018_kondo/repro_fig4_kondo_quench.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig4_kondo_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1802.03861 Fig. 4):** Comparisons of dynamics of the impurity magnetization calculated from the matrix-product state (MPS, red chain curve) and our non-Gaussian variational state (NGS, blue solid curve) at (a) $\mathrm{SU}(2)$-symmetric points and (b) strongly anisotropic regimes. The dimensionless Kondo couplings are (a) $j_\parallel = j_\perp = \pm 0.35$ in the $\mathrm{SU}(2)$-symmetric antiferromagnetic (AFM) and ferromagnetic (FM) phases, respectively, and (b) $(j_\parallel, j_\perp) = (0.1, 0.4)$ and $(-0.4, 0.1)$ in the anisotropic AFM and FM phases, respectively. The inset in (b) magnifies the dynamics in FM phase. System size is $L = 100$ and the bond dimension of the MPS for the different cases varies in $D \in [220, 260]$, for which we checked that the results are converged within the time window shown in the plots.

**gaussianx reproduction & limits:**

- **Setup:** Real-time quenches start from the factorized initial state $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ at $L = 151$ ($N = 301$ unfolded sites) with RK4 time step $\Delta t = 0.05\,t_h^{-1}$ over $t \in [0, 20]\,t_h^{-1}$.
- **Agreement:** In panel (a), isotropic antiferromagnetic $j = +0.35$ decays through $\langle\sigma_{\mathrm{imp}}^z(t)\rangle = 0.3375, 0.1479, 0.0458$ at $t = 2, 5, 10$ to $0.0006$ at $t = 20$ (printed $\approx 0.34, 0.16, 0.05, 0$; energy conservation $\max|\Delta E| = 5.18\times 10^{-7}$), while isotropic ferromagnetic $j = -0.35$ reaches $0.8692$ at $t = 20$ with bandwidth oscillation period $\pi/2$. In panel (b), anisotropic AFM $(0.1, 0.4)$ decays to $0.1093$ and anisotropic FM $(-0.4, 0.1)$ remains near $0.9815$ (inset).
- **Limits & errata:** Published MPS reference curves ($D \in [220, 260]$) are not recomputed; $L = 151$ exceeds the published $L = 100$ bath so boundary reflections stay well outside $t \in [0, 20]\,t_h^{-1}$.

</div>
</div>

## Figure 5 — Anisotropic Easy-Plane Quench and Dynamical Crossover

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

[![gaussianx Easy-Plane Crossover Quench](../../assets/benchmarks/ashida_2018_kondo/repro_fig5_easyplane_crossover.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig5_easyplane_crossover.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1801.05825 Fig. 1):** (a) Ground-state impurity–bath spin correlation $\chi_l^z$ of the anisotropic Kondo model. (a, inset) The RG phase diagram and the parameters $(j_\parallel, j_\perp)$ corresponding to I $(-0.5, 0.2)$ (blue square) in the ferromagnetic phase (FM), II $(0.5, 0.2)$ (red triangle) and III $(-1.85, 2)$ (brown circle) in the antiferromagnetic phase (AFM). (b) Quench dynamics of the impurity magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$. (c) The corresponding spatiotemporal dynamics of correlations $\chi_l^z(t)$ in I FM phase, II AFM phase, III easy-plane FM regime and IV the same as in III but on a different scale. System size is $L = 400$.

**gaussianx reproduction & limits:**

- **Setup:** Real-time quenches from $|\uparrow\rangle_{\mathrm{imp}}|\mathrm{FS}\rangle$ at $L = 151$ ($N = 301$ unfolded sites) evolved over $t \in [0, 30]\,t_h^{-1}$ ($\Delta t = 0.05\,t_h^{-1}$ for regimes I–II and $\Delta t = 0.025\,t_h^{-1}$ for regime III).
- **Agreement:** In panel (a), regime I $(-0.5, 0.2)$ stays at $0.9316$, regime II $(0.5, 0.2)$ relaxes to $0.1363$, and easy-plane regime III $(-1.85, 2.0)$ reproduces the negative dip to $\min\langle\sigma_{\mathrm{imp}}^z\rangle = -0.2054$ at $t = 1.50$ (printed $-0.20$ at $t \approx 1.5$) and reaches $+0.0487$ at $t = 30$ ($\max|\Delta E| = 5.74\times 10^{-5}$). Panel (b) captures the ballistic spin-wave cone and dynamical FM-to-AFM correlation sign flip at $l = 0$ near $t \approx 18$.
- **Limits & errata:** Evolution runs to $t = 30\,t_h^{-1}$ on $L = 151$ compared with $t = 50$ on $L = 400$ in arXiv:1801.05825 Fig. 1(b–c); the equilibrium correlation profile of panel (a) and spacetime maps for regimes I–II are omitted.

</div>
</div>

## Figure 6 — Pure Anderson Impurity Spin Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 3 (g = 0)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 3](../../assets/benchmarks/ashida_2018_kondo/orig_1904_fig3_corr.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1904_fig3_corr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Pure Anderson Spin Correlations](../../assets/benchmarks/ashida_2018_kondo/repro_fig6_anderson_corr.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig6_anderson_corr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 3):** The correlation functions $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$ and the hopping amplitude $t_0$ is taken as the unit. (a) $U = 1$ and $\Gamma = 0.16$; (b) $U = 1$ and $\Gamma = 0.04$; (c) $U = 0.25$ and $\Gamma = 0.04$; (d) $U = 0.05$ and $\Gamma = 0.04$.

**gaussianx reproduction & limits:**

- **Setup:** The pure single-impurity Anderson model ($g = 0$, $\varepsilon_d = -0.5\,t_0$) is solved with `AndersonParity` on an odd-length two-lead folded bath of $N_{\mathrm{bath}} = 61$ sites in the spin-singlet parity sector $\gamma = (-1)^{(N_{\mathrm{bath}}-1)/2} = +1$.
- **Agreement:** Nearest-site correlations $C_\alpha(j = 1) = -0.0412, -0.0226, -8.88\times 10^{-3}, -5.25\times 10^{-3}$ match the printed anchors ($\approx -0.042, -0.025, -7.6\times 10^{-3}, -4.6\times 10^{-3}$), with exact $C_y = C_z$ and $\max|C_x - C_y| \le 1.4\times 10^{-3}$, alongside the expected crossover from $\langle n_d \rangle = 1.00$ in the Kondo regime to $1.81, 1.90$ in the double-occupancy regime.
- **Limits & errata:** Because the $N_{\mathrm{bath}} = 61$ bath is smaller than the $N_{\mathrm{bath}} = 100$ bath in the paper, the finite-size level spacing exceeds $T_K$ at $(U, \Gamma) = (1, 0.04)$. Adiabatic continuation from $\Gamma = 0.16 \to 0.08 \to 0.04$ keeps the variational state on the $m_z = 0$ singlet branch and avoids symmetry-broken magnetic minima.

</div>
</div>

## Figure 7 — Pure Anderson Impurity Spectral Function

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 4 (g = 0)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 4](../../assets/benchmarks/ashida_2018_kondo/orig_1904_fig4_sf.webp)](../../assets/benchmarks/ashida_2018_kondo/orig_1904_fig4_sf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Pure Anderson Spectral Function](../../assets/benchmarks/ashida_2018_kondo/repro_fig7_anderson_spectral.webp)](../../assets/benchmarks/ashida_2018_kondo/repro_fig7_anderson_spectral.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 4):** Electron spectral function in the localized orbital in the Kondo and double occupancy regimes without the electron–phonon interaction. System size is 100 and the hopping amplitude $t_0$ is taken as the unit: (a) $(U, \varepsilon_d, \Gamma) = (1, -0.5, 0.04)$ in the Kondo regime; (b) $(U, \varepsilon_d, \Gamma) = (0.05, -0.5, 0.04)$ in the double occupancy regime.

**gaussianx reproduction & limits:**

- **Setup:** Impurity spectral functions $\mathcal{A}(\omega) = -\mathrm{Im}\,G^R(\omega)/\pi$ are evaluated from the `AndersonParity` ground states at $N_{\mathrm{bath}} = 61$ ($\varepsilon_d = -0.5\,t_0$, $\Gamma = 0.04$, broadening $\delta = 0.015$).
- **Agreement:** Both spectra satisfy the spectral sum rule $\int \mathcal{A}(\omega)\,d\omega = 0.9972$, displaying the three-peak Kondo resonance ($\omega = 0$ and Hubbard sidebands at $\omega = \pm 0.65\,t_0$, peak height $3.19$) at $U = 1$ in panel (a) and the single resonance peak at $\omega = -0.46\,t_0$ (height $6.20$) at $U = 0.05$ in panel (b).
- **Limits & errata:** Finite bath length $N_{\mathrm{bath}} = 61$ (versus $100$ in the paper) produces slight finite-size level-spacing ripples on the peak flanks; adiabatic continuation from $\Gamma = 0.16 \to 0.04$ preserves the $m_z = 0$ singlet branch required for the symmetric three-peak Kondo spectrum.

</div>
</div>
