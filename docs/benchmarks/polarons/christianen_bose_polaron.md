# Continuum Bose Polarons and Efimov Physics (arXiv:2108.03175, 2306.09075)

<div class="bench-meta" markdown="1">
**Paper:** A. Christianen, J. I. Cirac & R. Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*, Phys. Rev. A **105**, 053302 (2022), [arXiv:2108.03175](https://arxiv.org/abs/2108.03175); *Phase diagram for strong-coupling Bose polarons*, SciPost Phys. **16**, 067 (2024), [arXiv:2306.09075](https://arxiv.org/abs/2306.09075).

**gaussianx modules:** `gaussianx.models.bose_polaron` (`SphericalMomentumGrid`, `SphericalBosePolaron`, `LandauBosePolaron`, `BeyondBogoliubovBosePolaron`), `gaussianx.operator.bose_hubbard` (`BosePolaronRecoil`) · **Benchmark scripts:** [benchmarks/bose_polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/bose_polaron)
</div>

After a Lee–Low–Pines transformation to the rest frame of a mobile impurity of mass $M$ immersed in a 3D Bose–Einstein condensate of atoms of mass $m$ and density $n_0$, the recoil term $\frac{1}{2M}(\sum_{\mathbf{k}} \mathbf{k}\,b_{\mathbf{k}}^\dagger b_{\mathbf{k}})^2$ generates an all-to-all quartic interaction among excitations that couples adjacent angular-momentum channels $l \leftrightarrow l \pm 1$. gaussianx solves both the Bogoliubov contact-interaction model of arXiv:2108.03175 and the finite-range $V_{IB} + V_{BB}$ beyond-Bogoliubov model of arXiv:2306.09075 on graded spherical-wave momentum quadratures, comparing coherent states (CS), correlated Gaussian states (GS), double-excitation states (DE), and the analytical Landau free-energy model. Analytic variational fields match automatic differentiation (`jax.grad`) to $\le 4\times 10^{-15}$ (Bogoliubov) and $\le 1.14\times 10^{-13}$ (finite-range beyond-Bogoliubov), and agree with 3D plane-wave `BosePolaronRecoil` and exact two-boson sector diagonalization to $< 10^{-12}$.

## Table I — Three-Body Efimov Thresholds (⁶Li Impurity)

Linearizing the zero-density ($n_0 = 0$) Gaussian equations of motion yields the exact $L = 0$ Skorniakov–Ter-Martirosian trimer threshold $a_-\Lambda$. All six atomic mixtures of Table I in [arXiv:2108.03175](https://arxiv.org/abs/2108.03175) agree within $0.07\%\text{–}0.70\%$.

| Boson species | Mass ratio $M/m$ | gaussianx $a_-\Lambda$ | Published Table I | Relative error | Fundamental bound $a_{c,\mathrm{lim}}\Lambda$ |
|:--|--:|--:|--:|--:|--:|
| $^{168}\mathrm{Er}$ | 0.03571 | `-5.197` | `-5.20` | 0.07% | `-0.05610` |
| $^{133}\mathrm{Cs}$ | 0.04511 | `-5.685` | `-5.69` | 0.09% | `-0.07086` |
| $^{87}\mathrm{Rb}$ | 0.06897 | `-6.904` | `-6.91` | 0.09% | `-0.10833` |
| $^{41}\mathrm{K}$ | 0.14634 | `-11.115` | `-11.1` | 0.13% | `-0.22987` |
| $^{23}\mathrm{Na}$ | 0.26087 | `-18.948` | `-19.0` | 0.28% | `-0.40977` |
| $^{7}\mathrm{Li}$ | 0.85714 | `-134.057` | `-135` | 0.70% | `-1.34640` |

## Figure 1 — Efimov Thresholds and Vacuum Cooperative Binding

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Figs. 2, 3 &amp; 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 2](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig2_coopbind.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig2_coopbind.webp)
[![Published 2108.03175 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig3_clustersize.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig3_clustersize.webp)
[![Published 2108.03175 Fig. 4](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig4_coopekin.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig4_coopekin.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/christianen_bose_polaron/repro_fig1_efimov_and_clusters.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig1_efimov_and_clusters.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 2):** The energy per particle $E/\langle N \rangle$ as a contour plot as a function of the number of particles $\langle N \rangle$ and the scattering length $a$ in terms of the three-body parameter $\Lambda$, for $M/m = 6/133$. The energy is given in units of $\Lambda^2/M$. The bold line indicates the critical scattering length at which a bound state first appears.

**Original caption (arXiv:2108.03175 Fig. 3):** Spatial extent $R$ of an Efimov cluster as a function of the number of particles $\langle \hat{N} \rangle$ and the scattering length (indicated by color). The mass ratio is $M/m = 6/133$.

**Original caption (arXiv:2108.03175 Fig. 4):** The kinetic energy of the bosons (a) and the impurity (b) compared to the total interaction energy, as a function of the scattering length $a$ (in terms of $\Lambda$), for several values of $\langle N \rangle$ and $M/m = 6/133$. The legend displayed in panel (a) also corresponds to panel (b).

**gaussianx reproduction & limits:**

- **Setup:** Vacuum ($n_0 = 0$, $a_B = 0$) few- to many-body Efimov clusters for $^6\mathrm{Li}$ in $^{133}\mathrm{Cs}$ ($M/m = 6/133$) are solved by fixed-$\langle\hat N\rangle$ projected imaginary-time evolution in the pure squeezing matrix $\xi^{(l)}$, alongside the six-species Table I threshold scan in panel (a).
- **Agreement:** The critical binding threshold $a_c\Lambda$ moves monotonically from $-5.59$ at $\langle\hat N\rangle = 0.1$ (approaching $a_-\Lambda = -5.685$) through $-4.22$ ($\langle\hat N\rangle = 0.90$) and $-1.23$ ($\langle\hat N\rangle = 11.6$) to $-0.528$ ($\langle\hat N\rangle = 50$). Cluster extent $R\Lambda$ contracts from $2.42$ ($a\Lambda = -6$, $\langle\hat N\rangle = 0.1$) to $1.38$ ($\langle\hat N\rangle = 50$). At $a\Lambda = -8$, $E_{\mathrm{kin}}^{(\mathrm{imp})}/|E_{\mathrm{int}}|$ falls from $0.81$ ($\langle\hat N\rangle = 0.5$) to $0.33$ ($\langle\hat N\rangle = 32$) while $E_{\mathrm{kin}}^{(\mathrm{bos})}/|E_{\mathrm{int}}|$ remains near $0.10$, confirming that impurity-recoil suppression drives cooperative binding.
- **Limits & errata:** Calculations use the zero-density ($n_0 = 0$) contact Bogoliubov model with a hard UV momentum cutoff $\Lambda$ that sets the three-body Efimov scale; finite-range interboson repulsion ($a_B > 0$) is deferred to Figs. 2–5.

</div>
</div>

## Figure 2 — Li–Cs Polaron Stability, Quasiparticle Residue, and Energy Shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Figs. 6 &amp; 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig6_lics_z.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig6_lics_z.webp)
[![Published 2108.03175 Fig. 8](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig8_lics_e.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig8_lics_e.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 6):** The quasiparticle weight $Z$ as a function of the interparticle distance $n_0^{-1/3} \Lambda$ and scattering length $a$ for mass ratio $M/m = 6/133$. Two different interboson scattering lengths are chosen: (a) $a_B \Lambda = 0.01$ and (b) $a_B \Lambda = 0.1$. The black solid line indicates the critical scattering length $a^*$ at which the polaron breaks down. The dotted line in (b) corresponds to the solid line in (a). The red region close to the solid line in (a) is a region of dynamic instability. The dashed lines indicate contours of the quasiparticle weight $Z_{\mathrm{MF}}$ obtained from mean-field theory.

**Original caption (arXiv:2108.03175 Fig. 8):** The energy difference $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ as a function of the density $n_0$ and scattering length $a$ for mass ratio $M/m = 6/133$ and two different interboson scattering lengths (a) $a_B \Lambda = 0.01$ and (b) $a_B \Lambda = 0.1$. The black solid lines indicate $a^*$. The dotted line in (b) corresponds to the solid line in (a). Note that the color scale is not linear, but cubic.

**gaussianx reproduction & limits:**

- **Setup:** Phase maps for $^6\mathrm{Li}$ in $^{133}\mathrm{Cs}$ ($M/m = 6/133$) at $a_B\Lambda = 0.01$ and $0.1$ are computed with the hybrid Faddeev–Sylvester and Red–Black Gauss–Seidel Bogoliubov solver in `SphericalBosePolaron`.
- **Agreement:** The instability boundary converges to $a^*\Lambda = -5.675 \to a_-\Lambda = -5.685$ at low density ($n_0^{-1/3}\Lambda = 400$) and shifts to $a^*\Lambda = -0.260$ ($a_B\Lambda = 0.01$) and $-0.540$ ($a_B\Lambda = 0.1$) at high density ($n_0^{-1/3}\Lambda = 2$). Fractional energy corrections $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ stay below $8\%$ across the stable region up to $a^*$ even as $Z$ drops continuously toward zero.
- **Limits & errata:** Within the Bogoliubov contact model ($V_{BB}$ linearized around the condensate), the Gaussian state becomes unstable at $a^*$ and collapses without a stabilizing cluster minimum; beyond-Bogoliubov stabilization is treated in Figs. 4–5.

</div>
</div>

## Figure 3 — Polaron Cloud Excitations and Li–Na Mass-Ratio Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Figs. 7 &amp; 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)
[![Published 2108.03175 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig9_lina.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig9_lina.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/christianen_bose_polaron/repro_fig3_polaron_cuts_and_lina.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig3_polaron_cuts_and_lina.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 7):** The number of excitations $\langle \hat{N}_{\mathrm{ex}} \rangle$ contained in the polaron cloud compared to the critical number of particles needed for bound state formation. Dashed/dotted lines indicate $\langle \hat{N}_{\mathrm{ex}} \rangle$ as a function of $a\Lambda$ using a Gaussian/coherent state variational ansatz for several background densities at (a) $a_B\Lambda = 0.01$ and (b) $a_B\Lambda = 0.1$. The black solid line indicates the vacuum critical particle number $a_c$ from Fig. 2. Colored solid lines indicate the number of particles needed to form a bound state lower in energy than the polaron in the presence of a condensate; crosses mark Gaussian-state destabilization and diamonds mark the onset of dynamical instability.

**Original caption (arXiv:2108.03175 Fig. 9):** (a) Quasiparticle weight $Z$ and (b) fractional energy difference $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ as a function of the density $n_0$ and scattering length $a$ for mass ratio $M/m = 6/23$ and $a_B \Lambda = 0.1$. Solid lines indicate the critical scattering length $a^*$.

**gaussianx reproduction & limits:**

- **Setup:** Constant-density sweeps compare Gaussian and coherent-state excitation numbers $\langle\hat N_{\mathrm{ex}}\rangle$ for Li–Cs ($M/m = 6/133$) at $a_B\Lambda = 0.01$ (panel a) and $0.1$ (panel c), alongside the Li–Na ($M/m = 6/23$, $a_B\Lambda = 0.1$) phase map in panels (b, d).
- **Agreement:** At $a_B\Lambda = 0.01$ (panel a), breakdown occurs at $a^*\Lambda = -0.516, -0.909, -1.637, -3.584, -5.044$ for $n_0^{-1/3}\Lambda = 5, 10, 20, 50, 100$, with Gaussian cloud populations reaching $\langle\hat N_{\mathrm{ex}}\rangle = 15.6, 29.6, 62.4, 127.3, 14.5$ ($17\times\text{–}103\times$ above mean field). At $a_B\Lambda = 0.1$ (panel c), breakdown shifts to $a^*\Lambda = -0.792, -1.267, -2.141, -4.168, -5.334$ with $4.3\times\text{–}12\times$ enhancement. For $^6\mathrm{Li}$–$^{23}\mathrm{Na}$ (panels b, d), $a^*\Lambda$ spans $-1.433$ ($n_0^{-1/3}\Lambda = 5$) to $-18.845$ ($n_0^{-1/3}\Lambda = 1000$, approaching $a_-\Lambda = -18.95$).
- **Limits & errata:** Unstable saddle branches (drawn as colored solid lines descending from $N_c(a)$ in published Fig. 7) are not tracked separately.

</div>
</div>

## Figure 4 — Beyond-Bogoliubov Analytical Landau Phase Diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Figs. 9–12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig9_landau_noU.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig9_landau_noU.webp)
[![Published 2306.09075 Fig. 10](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig10_landau_U.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig10_landau_U.webp)
[![Published 2306.09075 Fig. 11](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig11_phasediag.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig11_phasediag.webp)
[![Published 2306.09075 Fig. 12](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig12_massdiag.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig12_massdiag.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/christianen_bose_polaron/repro_fig4_beyond_bogoliubov_phase.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig4_beyond_bogoliubov_phase.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 9):** Coherent-state (dashed) and $U = 0$ Gaussian-state (solid) analytical energy functionals in units of $\mu_r n_0^{-2/3}$ as a function of the normalized order parameter $\phi$ for several effective scattering lengths (increasing in magnitude from top to bottom), for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$.

**Original caption (arXiv:2306.09075 Fig. 10):** Finite-repulsion analytical energy functional in units of $\mu_r n_0^{-2/3}$ versus normalized $\phi$ for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$, $L_U = 4.5\sqrt{\sigma_g}$, and interboson scattering lengths $a_B/L_U = 0.7$, $0.9$, and $1.1$ (left to right), with effective scattering length indicated by color.

**Original caption (arXiv:2306.09075 Fig. 11):** Colormap of the polaron energy versus effective impurity–boson scattering length $a_{\mathrm{eff}}$ and interboson scattering length $a_B$ from the analytical model at $n_0\sigma_g^{3/2} = 2.5\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. The red line indicates polaronic instability and the white dashed line marks the first-order phase transition; both terminate at the critical point. In the bottom-left gray region the analytical model is not applicable.

**Original caption (arXiv:2306.09075 Fig. 12):** Stability diagram of the polaron as a function of mass ratio $M/m$ and interboson repulsive scattering length $a_B$ from the analytical model at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. In the red region the polaron undergoes a first-order instability at critical scattering length $a_c$ (colormap); in the white regime it undergoes a smooth crossover.

**gaussianx reproduction & limits:**

- **Setup:** The beyond-Bogoliubov analytical energy functional is evaluated in `LandauBosePolaron` using fourth-order Numerov two-body bare Gaussian repulsion $U(a_B/L_U)$.
- **Agreement:** In panel (a), $a_{\mathrm{eff},-}\sigma_g^{-1/2} = -12.586$ and barrier maxima at $a_{\mathrm{eff}}\sigma_g^{-1/2} = -6, -7, -8$ sit at $(\phi\sqrt{S_0}, E\mu_r n_0^{-2/3}) = (0.525, +2.69), (0.437, +0.49), (0.346, -0.83)$. In panel (c), the first-order and instability lines terminate at the critical endpoint $(a_B/L_U, \sqrt{\sigma_g}a_{\mathrm{eff}}^{-1}) = (0.837, -0.102)$ against printed $\approx (0.85, -0.100)$. In panel (d), $(a_B/L_U)_{\mathrm{crit}}$ drops from $1.158$ ($M/m = 0.020$) to $0.074$ ($M/m = 1.04$).
- **Limits & errata:** Recovering Figs. 9–12 requires correcting three typographical errors in arXiv:2306.09075 Sec. 6 and App. C: (i) $T_L^2 \to T_L$ in $Y_L = T_L - U_{10}$ and in the $3S_1(U'_{10} + U_{10} + T_L)\phi^2\xi_1^2$ term, (ii) $\sigma_0^2$ placed in the numerator of $U_{10}$ (printed in the denominator), and (iii) the missing factor $S_0$ in Eq. (29).

</div>
</div>

## Figure 5 — Full Finite-Range Beyond-Bogoliubov CS, GS, DE, and Zero-Density Tangent Equivalence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Figs. 3 &amp; 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig3_ansatz_cmp.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig3_ansatz_cmp.webp)
[![Published 2306.09075 Fig. 5](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig5_cs_gs_de.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig5_cs_gs_de.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/christianen_bose_polaron/repro_fig5_beyond_bogoliubov_full.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig5_beyond_bogoliubov_full.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 3):** Polaron energies compared to cluster energies as a function of scattering length for mass ratio $M/m = 6/133$, $n_0 = 10^{-5}\,L_g^{-3}$, and interboson scattering lengths (a) $a_B = 1.5\,L_g$ and (b) $2.7\,L_g$ ($L_U = 2.3\,L_g$). The three lines correspond to the coherent-state, Gaussian-state, and double-excitation Ansätze. In panel (a), the Gaussian Ansatz exhibits a polaronic instability where the energy jumps from a polaron state to a cluster state (dots and dotted line); the pre-instability cluster branch is shown as a red dashed line where it lies below the polaron energy.

**Original caption (arXiv:2306.09075 Fig. 5):** Polaron energies (colored lines) as a function of inverse boson–impurity scattering length for a light impurity ($M/m = 6/133$), calculated using (a, b) the Gaussian-state Ansatz and (c, d) the double-excitation Ansatz at $a_B = 1.5\,L_g$ (panels a, c) and $a_B = 2.7\,L_g$ (panels b, d) across background densities $n_0 L_g^3 \in [10^{-5.5}, 10^{-3}]$. Black dashed lines indicate dimer and trimer (with triangles) energies; black solid lines indicate zero-density Gaussian cluster branches; dots and dotted lines mark polaronic instabilities in (a).

**gaussianx reproduction & limits:**

- **Setup:** Full finite-range $V_{IB} + V_{BB}$ beyond-Bogoliubov ground states are computed in `BeyondBogoliubovBosePolaron` ($n_{\mathrm{grid}} = 64$, $l_{\max} = 3$), comparing coherent-state (CS), Gaussian-state (GS), and double-excitation (DE) ansätze on the same spherical-wave momentum basis.
- **Agreement:** Panel (a) reproduces both the first-order GS instability jump at $a_B = 1.5\,L_g$ ($a_B n_0^{1/3} = 0.032$, absent in CS and DE) and the smooth crossover at $a_B = 2.7\,L_g$ ($a_B n_0^{1/3} = 0.058$); at equal mass ($M/m = 1$) and unitarity, $E/E_n = -0.774$ (CS), $-0.785$ (GS), and $-0.858$ (DE). Panels (b–c) report the corresponding quasiparticle residue $Z$, excess boson number $\Delta N$, and unitary radial bath density profiles $\rho(r)/n_0$. In panel (d), an independent verification confirms that the zero-density Gaussian tangent space $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ matches exact 1- and 2-boson eigenfrequencies to $1.42\times 10^{-14}$ and survival amplitudes to $\le 3.81\times 10^{-14}$ (pair weight $1.000000000000$).
- **Limits & errata:** The coherent-state tangent space misses the $\mathcal{H}_2$ two-boson pair sector identically (pair weight $0$), and both CS and DE omit the first-order GS cluster instability jump at $a_B = 1.5\,L_g$.

</div>
</div>
