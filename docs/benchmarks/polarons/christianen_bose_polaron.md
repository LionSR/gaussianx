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

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — arXiv:2108.03175 Table I scan</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Table I Efimov thresholds](../../assets/benchmarks/christianen_bose_polaron/repro_table1_efimov_thresholds.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_table1_efimov_thresholds.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx Table I summary (no published figure counterpart in arXiv:2108.03175):**

- **Setup:** Exact $L = 0$ Skorniakov–Ter-Martirosian trimer thresholds $a_-\Lambda$ are evaluated with `efimov_trimer_threshold(..., l_max=None)` on a piecewise Gauss–Legendre spherical momentum grid spanning $M/m \in [0.03, 0.90]$, overlaid with all six atomic mixtures from Table I.
- **Agreement:** All six species agree with published Table I within $0.07\%\text{–}0.70\%$ (e.g., $^6\mathrm{Li}$–$^{133}\mathrm{Cs}$: $-5.685$ vs. $-5.69$; $^6\mathrm{Li}$–$^{23}\mathrm{Na}$: $-18.948$ vs. $-19.0$), while the fundamental recoil bound gives $a_{c,\mathrm{lim}}\Lambda = -\frac{\pi M}{2m} = -0.07086$ for $^6\mathrm{Li}$–$^{133}\mathrm{Cs}$.

</div>
</div>

## arXiv:2108.03175 Fig. 2 — Vacuum Cooperative Binding

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 2](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig2_coopbind.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig2_coopbind.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 2](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig2_coopbind.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig2_coopbind.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 2):** The energy per particle $E/\langle N \rangle$ as a contour plot as a function of the number of particles $\langle N \rangle$ and the scattering length $a$ in terms of the three-body parameter $\Lambda$, for $M/m = 6/133$. The energy is given in units of $\Lambda^2/M$. The bold line indicates the critical scattering length at which a bound state first appears.

**gaussianx reproduction & limits:**

- **Setup:** Vacuum ($n_0 = 0$, $a_B = 0$) few- to many-body Efimov clusters for $^6\mathrm{Li}$ in $^{133}\mathrm{Cs}$ ($M/m = 6/133$) are solved by fixed-$\langle\hat N\rangle$ projected imaginary-time evolution in the pure squeezing matrix $\xi^{(l)}$ via `solve_vacuum_cluster` and `vacuum_cluster_critical_a`.
- **Agreement:** The critical binding threshold $a_c\Lambda$ moves monotonically from $-5.59$ at $\langle\hat N\rangle = 0.1$ (approaching $a_-\Lambda = -5.685$) through $-4.22$ ($\langle\hat N\rangle = 0.90$) and $-1.23$ ($\langle\hat N\rangle = 11.6$) to $-0.528$ ($\langle\hat N\rangle = 50$), matching the published energy contours and threshold curve.
- **Limits & errata:** Calculations use the zero-density ($n_0 = 0$) contact Bogoliubov model with a hard UV momentum cutoff $\Lambda$ that sets the three-body Efimov scale; finite-density condensates and finite-range interboson repulsion ($a_B > 0$) are treated in the sections below.

</div>
</div>

## arXiv:2108.03175 Fig. 3 — Efimov Cluster Spatial Extent

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig3_clustersize.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig3_clustersize.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig3_clustersize.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig3_clustersize.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 3):** Spatial extent $R$ of an Efimov cluster as a function of the number of particles $\langle \hat{N} \rangle$ and the scattering length (indicated by color). The mass ratio is $M/m = 6/133$.

**gaussianx reproduction & limits:**

- **Setup:** Root-mean-square cluster radii $R\Lambda$ are evaluated along constant-$a\Lambda \in \{-7, -6, -5, -4, -3, -2\}$ cuts of the vacuum fixed-$\langle\hat N\rangle$ solutions in `SphericalBosePolaron.cluster_radius`.
- **Agreement:** Cluster extent $R\Lambda$ contracts smoothly as boson number increases, shrinking from $2.42$ ($a\Lambda = -6$, $\langle\hat N\rangle = 0.1$) to $1.38$ ($\langle\hat N\rangle = 50$), with all six scattering-length branches converging toward the universal high-$\langle\hat N\rangle$ tail.
- **Limits & errata:** Each curve begins at the discrete grid point just inside the cooperative binding boundary $a < a_c(\langle\hat N\rangle)$ of Fig. 2, within the zero-density contact cutoff model ($n_0 = 0$, $a_B = 0$).

</div>
</div>

## arXiv:2108.03175 Fig. 4 — Kinetic-to-Interaction Energy Ratios

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 4](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig4_coopekin.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig4_coopekin.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 4](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig4_coopekin.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig4_coopekin.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 4):** The kinetic energy of the bosons (a) and the impurity (b) compared to the total interaction energy, as a function of the scattering length $a$ (in terms of $\Lambda$), for several values of $\langle N \rangle$ and $M/m = 6/133$. The legend displayed in panel (a) also corresponds to panel (b).

**gaussianx reproduction & limits:**

- **Setup:** Boson and impurity kinetic energy fractions $E_{\mathrm{kin}}^{(\mathrm{bos})}/|E_{\mathrm{int}}|$ and $E_{\mathrm{kin}}^{(\mathrm{imp})}/|E_{\mathrm{int}}|$ are decomposed via `SphericalBosePolaron.energy_components` across $\langle\hat N\rangle \in \{0.5, 1, 2, 4, 8, 16, 32\}$ for $^6\mathrm{Li}$–$^{133}\mathrm{Cs}$.
- **Agreement:** At $a\Lambda = -8$, $E_{\mathrm{kin}}^{(\mathrm{imp})}/|E_{\mathrm{int}}|$ falls by more than a factor of two from $0.81$ ($\langle\hat N\rangle = 0.5$) to $0.33$ ($\langle\hat N\rangle = 32$) while $E_{\mathrm{kin}}^{(\mathrm{bos})}/|E_{\mathrm{int}}|$ remains nearly invariant near $0.10$, confirming that impurity-recoil suppression drives cooperative binding.
- **Limits & errata:** Curves terminate at the last bound grid point before the cooperative unbinding threshold $a_c(\langle\hat N\rangle)$ within the $n_0 = 0, a_B = 0$ cutoff model.

</div>
</div>

## arXiv:2108.03175 Fig. 6 — Li–Cs Quasiparticle Weight and Breakdown Boundary

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig6_lics_z.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig6_lics_z.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 6):** The quasiparticle weight $Z$ as a function of the interparticle distance $n_0^{-1/3} \Lambda$ and scattering length $a$ for mass ratio $M/m = 6/133$. Two different interboson scattering lengths are chosen: (a) $a_B \Lambda = 0.01$ and (b) $a_B \Lambda = 0.1$. The black solid line indicates the critical scattering length $a^*$ at which the polaron breaks down. The dotted line in (b) corresponds to the solid line in (a). The red region close to the solid line in (a) is a region of dynamic instability. The dashed lines indicate contours of the quasiparticle weight $Z_{\mathrm{MF}}$ obtained from mean-field theory.

**gaussianx reproduction & limits:**

- **Setup:** Phase maps of quasiparticle weight $Z$ and mean-field contours $Z_{\mathrm{MF}}$ for $^6\mathrm{Li}$ in $^{133}\mathrm{Cs}$ ($M/m = 6/133$) at $a_B\Lambda = 0.01$ and $0.1$ are computed with the hybrid Faddeev–Sylvester and Red–Black Gauss–Seidel Bogoliubov solver in `SphericalBosePolaron` (`l_max = 9`).
- **Agreement:** The instability boundary converges to $a^*\Lambda = -5.675 \to a_-\Lambda = -5.685$ at low density ($n_0^{-1/3}\Lambda = 400$) and shifts to $a^*\Lambda = -0.260$ ($a_B\Lambda = 0.01$) and $-0.540$ ($a_B\Lambda = 0.1$) at high density ($n_0^{-1/3}\Lambda = 2$), with $Z$ dropping continuously toward zero along $a^*$ well inside the $Z_{\mathrm{MF}}$ contours.
- **Limits & errata:** Within the Bogoliubov contact model ($V_{BB}$ linearized around the condensate), the Gaussian state becomes unstable at $a^*$ and collapses without a stabilizing cluster minimum; the narrow dynamical-instability sliver shaded red near $a^*$ in published Fig. 6(a) is not shaded separately, and beyond-Bogoliubov stabilization is treated in the arXiv:2306.09075 benchmarks below.

</div>
</div>

## arXiv:2108.03175 Fig. 7 — Polaron Cloud Excitations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig7_colmech.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig7_colmech.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 7):** The number of excitations $\langle \hat{N}_{\mathrm{ex}} \rangle$ contained in the polaron cloud compared to the critical number of particles needed for bound state formation. Dashed/dotted lines indicate $\langle \hat{N}_{\mathrm{ex}} \rangle$ as a function of $a\Lambda$ using a Gaussian/coherent state variational ansatz for several background densities at (a) $a_B\Lambda = 0.01$ and (b) $a_B\Lambda = 0.1$. The black solid line indicates the vacuum critical particle number $a_c$ from Fig. 2. Colored solid lines indicate the number of particles needed to form a bound state lower in energy than the polaron in the presence of a condensate; crosses mark Gaussian-state destabilization and diamonds mark the onset of dynamical instability.

**gaussianx reproduction & limits:**

- **Setup:** Constant-density sweeps compare Gaussian (dashed) and coherent-state (dotted) excitation numbers $\langle\hat N_{\mathrm{ex}}\rangle$ for Li–Cs ($M/m = 6/133$) at $a_B\Lambda = 0.01$ (panel a) and $0.1$ (panel b), overlaid with the vacuum critical curve $N_c(a)$ from Fig. 2.
- **Agreement:** At $a_B\Lambda = 0.01$ (panel a), breakdown occurs at $a^*\Lambda = -0.516, -0.909, -1.637, -3.584, -5.044$ for $n_0^{-1/3}\Lambda = 5, 10, 20, 50, 100$, with Gaussian cloud populations reaching $\langle\hat N_{\mathrm{ex}}\rangle = 15.6, 29.6, 62.4, 127.3, 14.5$ ($17\times\text{–}103\times$ above mean field). At $a_B\Lambda = 0.1$ (panel b), breakdown shifts to $a^*\Lambda = -0.792, -1.267, -2.141, -4.168, -5.334$ with $4.3\times\text{–}12\times$ enhancement.
- **Limits & errata:** Unstable saddle branches (drawn as colored solid lines descending from $N_c(a)$ in published Fig. 7) and dynamical-instability diamonds are not tracked separately.

</div>
</div>

## arXiv:2108.03175 Fig. 8 — Li–Cs Beyond-Mean-Field Energy Shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 8](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig8_lics_e.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig8_lics_e.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 8](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig8_lics_e.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig8_lics_e.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 8):** The energy difference $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ as a function of the density $n_0$ and scattering length $a$ for mass ratio $M/m = 6/133$ and two different interboson scattering lengths (a) $a_B \Lambda = 0.01$ and (b) $a_B \Lambda = 0.1$. The black solid lines indicate $a^*$. The dotted line in (b) corresponds to the solid line in (a). Note that the color scale is not linear, but cubic.

**gaussianx reproduction & limits:**

- **Setup:** Fractional energy shifts $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ from the same `SphericalBosePolaron` Li–Cs phase-map solutions as Fig. 6 are rendered on the identical cubic (`gamma = 1/3`) color scale, with the unstable region below $a^*$ hatched.
- **Agreement:** Fractional energy corrections $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ remain below $8\%$ across the entire stable region right up to $a^*$ even as $Z$ drops continuously toward zero and $\langle\hat N_{\mathrm{ex}}\rangle$ exceeds mean field by one to two orders of magnitude.
- **Limits & errata:** Within the Bogoliubov contact model, no stable Gaussian solution exists in the hatched region below $a^*$.

</div>
</div>

## arXiv:2108.03175 Fig. 9 — Li–Na Mass-Ratio Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig9_lina.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig9_lina.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig9_lina.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig9_lina.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 9):** (a) Quasiparticle weight $Z$ and (b) fractional energy difference $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ as a function of the density $n_0$ and scattering length $a$ for mass ratio $M/m = 6/23$ and $a_B \Lambda = 0.1$. Solid lines indicate the critical scattering length $a^*$.

**gaussianx reproduction & limits:**

- **Setup:** Phase maps for $^6\mathrm{Li}$ in $^{23}\mathrm{Na}$ ($M/m = 6/23$, $a_B\Lambda = 0.1$) are computed over $n_0^{-1/3}\Lambda \in [5, 1000]$ and $a\Lambda \in [-20, 0]$ in `SphericalBosePolaron` (`l_max = 6`).
- **Agreement:** The breakdown curve $a^*\Lambda$ spans $-1.433$ at high density ($n_0^{-1/3}\Lambda = 5$) to $-18.845$ at low density ($n_0^{-1/3}\Lambda = 1000$, approaching the three-body Efimov threshold $a_-\Lambda = -18.95$), matching both the quasiparticle residue suppression and cubic-scale energy shift.
- **Limits & errata:** As in Figs. 6 and 8, the Bogoliubov contact model loses stability across $a^*$ (yellow region in panel a, hatched region in panel b).

</div>
</div>

## arXiv:2306.09075 Fig. 3 — Finite-Range Beyond-Bogoliubov CS, GS, and DE Comparison

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig3_ansatz_cmp.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig3_ansatz_cmp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 3](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig3_ansatz_cmp.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig3_ansatz_cmp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 3):** Polaron energies compared to cluster energies as a function of scattering length for mass ratio $M/m = 6/133$, $n_0 = 10^{-5}\,L_g^{-3}$, and interboson scattering lengths (a) $a_B = 1.5\,L_g$ and (b) $2.7\,L_g$ ($L_U = 2.3\,L_g$). The three lines correspond to the coherent-state, Gaussian-state, and double-excitation Ansätze. In panel (a), the Gaussian Ansatz exhibits a polaronic instability where the energy jumps from a polaron state to a cluster state (dots and dotted line); the pre-instability cluster branch is shown as a red dashed line where it lies below the polaron energy.

**gaussianx reproduction & limits:**

- **Setup:** Full finite-range $V_{IB} + V_{BB}$ beyond-Bogoliubov ground states are computed in `BeyondBogoliubovBosePolaron` at full resolution ($n_{\mathrm{grid}} = 64$, $l_{\max} = 3$, $L_U = 2.3\,L_g$, $n_0 = 10^{-5}\,L_g^{-3}$), comparing coherent-state (CS), Gaussian-state (GS), and double-excitation (DE) ansätze on the same spherical-wave momentum basis.
- **Agreement:** Panel (a) reproduces both the discontinuous first-order GS instability jump from the polaron branch to the many-body cluster branch at $a_B = 1.5\,L_g$ ($a_B n_0^{1/3} = 0.032$, absent in CS and DE) and the metastable pre-instability cluster branch (dashed), while panel (b) reproduces the smooth crossover at $a_B = 2.7\,L_g$ ($a_B n_0^{1/3} = 0.058$). In the equal-mass control ($M/m = 1$, $a_B = 1.5\,L_g$) at unitarity, $E/E_n = -0.774$ (CS), $-0.785$ (GS), and $-0.858$ (DE).
- **Limits & errata:** Both CS and DE omit the first-order GS cluster instability jump at $a_B = 1.5\,L_g$, because CS lacks pair correlations and DE truncates the excitation cloud at two bosons.

</div>
</div>

## arXiv:2306.09075 Fig. 5 — Density Dependence of GS and DE Energies

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 5](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig5_cs_gs_de.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig5_cs_gs_de.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 5](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig5_cs_gs_de.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig5_cs_gs_de.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 5):** Polaron energies (colored lines) as a function of inverse boson–impurity scattering length for a light impurity ($M/m = 6/133$), calculated using (a, b) the Gaussian-state Ansatz and (c, d) the double-excitation Ansatz at $a_B = 1.5\,L_g$ (panels a, c) and $a_B = 2.7\,L_g$ (panels b, d) across background densities $n_0 L_g^3 \in [10^{-5.5}, 10^{-3}]$. Black dashed lines indicate dimer and trimer (with triangles) energies; black solid lines indicate zero-density Gaussian cluster branches; dots and dotted lines mark polaronic instabilities in (a).

**gaussianx reproduction & limits:**

- **Setup:** Six-density sweeps ($n_0 L_g^3 \in \{10^{-5.5}, 10^{-5.0}, 10^{-4.5}, 10^{-4.0}, 10^{-3.5}, 10^{-3.0}\}$) for both GS and DE at $a_B = 1.5\,L_g$ and $2.7\,L_g$ ($M/m = 6/133$, $L_U = 2.3\,L_g$) are evaluated in `BeyondBogoliubovBosePolaron` ($n_{\mathrm{grid}} = 24$, $l_{\max} = 3$), alongside the exact zero-density dimer (`sector="single"`), trimer (`sector="pair"`), and Gaussian cluster (`branch="cluster"`) reference branches.
- **Agreement:** In panel (a), GS reproduces first-order polaronic instability jumps across the four lower densities ($n_0 L_g^3 \in [10^{-5.5}, 10^{-4.0}]$) that move to weaker coupling as density increases before rounding into smooth crossovers at $10^{-3.5}$ and $10^{-3.0}$, all asymptoting onto the zero-density Gaussian cluster curve. Panel (b) reproduces smooth crossovers across all six densities at $a_B = 2.7\,L_g$, and panels (c, d) reproduce the DE curves collapsing onto the exact trimer branch without discontinuous jumps.
- **Limits & errata:** Multi-density gallery sweeps use $n_{\mathrm{grid}} = 24, l_{\max} = 3$ radial quadrature (compared with $n_{\mathrm{grid}} = 64$ in Fig. 3), and only the ground zero-density Gaussian cluster branch is traced (excited cluster branch `cluster 1` in published Fig. 5 is omitted).

</div>
</div>

## arXiv:2306.09075 Fig. 9 — Zero-Repulsion Analytical Landau Landscape

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig9_landau_noU.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig9_landau_noU.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 9](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig9_landau_noU.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig9_landau_noU.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 9):** Coherent-state (dashed) and $U = 0$ Gaussian-state (solid) analytical energy functionals in units of $\mu_r n_0^{-2/3}$ as a function of the normalized order parameter $\phi$ for several effective scattering lengths (increasing in magnitude from top to bottom), for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$.

**gaussianx reproduction & limits:**

- **Setup:** Coherent-state (`energy_coherent`) and zero-repulsion Gaussian (`energy_zero_repulsion`) analytical energy functionals are evaluated in `LandauBosePolaron` for $^6\mathrm{Li}$–$^{133}\mathrm{Cs}$ at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$ across $a_{\mathrm{eff}}\sigma_g^{-1/2} \in \{-6, -7, -8, -9, -10\}$.
- **Agreement:** The zero-repulsion Efimov threshold sits at $a_{\mathrm{eff},-}\sigma_g^{-1/2} = -12.586$, and the Gaussian barrier maxima at $a_{\mathrm{eff}}\sigma_g^{-1/2} = -6, -7, -8$ sit at $(\phi\sqrt{S_0}, E\mu_r n_0^{-2/3}) = (0.525, +2.69)$, $(0.437, +0.49)$, and $(0.346, -0.83)$, with the metastable polaron minimum vanishing near $a_{\mathrm{eff}}\sigma_g^{-1/2} \approx -9$.
- **Limits & errata:** Recovering arXiv:2306.09075 Figs. 9–12 requires correcting three typographical errors in Sec. 6 and App. C: (i) $T_L^2 \to T_L$ in $Y_L = T_L - U_{10}$ and in the $3S_1(U'_{10} + U_{10} + T_L)\phi^2\xi_1^2$ term, (ii) $\sigma_0^2$ placed in the numerator of $U_{10}$ (printed in the denominator), and (iii) the missing factor $S_0$ in Eq. (29).

</div>
</div>

## arXiv:2306.09075 Fig. 10 — Finite-Repulsion Landau Energy Landscapes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 10](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig10_landau_U.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig10_landau_U.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 10](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig10_landau_U.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig10_landau_U.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 10):** Finite-repulsion analytical energy functional in units of $\mu_r n_0^{-2/3}$ versus normalized $\phi$ for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$, $L_U = 4.5\sqrt{\sigma_g}$, and interboson scattering lengths $a_B/L_U = 0.7$, $0.9$, and $1.1$ (left to right), with effective scattering length indicated by color.

**gaussianx reproduction & limits:**

- **Setup:** The finite-repulsion analytical energy functional is evaluated in `LandauBosePolaron` using fourth-order Numerov two-body bare Gaussian repulsion $U(a_B/L_U)$ across $a_{\mathrm{eff}}\sigma_g^{-1/2} \in [-17, -8]$ at $L_U = 4.5\sqrt{\sigma_g}$.
- **Agreement:** Repulsion stabilizes the runaway collapse of Fig. 9 into a second cluster minimum, reproducing all three regimes: double-well first-order coexistence at $a_B/L_U = 0.7$ ($a_{\mathrm{eff},-}(U) = -14.52$), critical inflection at $a_B/L_U = 0.9$ ($-16.40$), and smooth single-well crossover at $a_B/L_U = 1.1$ ($-21.31$).
- **Limits & errata:** Curves are shown only in the analytical validity domain $a_{\mathrm{eff}} > a_{\mathrm{eff},-}(U)$, incorporating the three Sec. 6 and App. C typographical corrections documented under Fig. 9.

</div>
</div>

## arXiv:2306.09075 Fig. 11 — Strong-Coupling Analytical Phase Diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 11](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig11_phasediag.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig11_phasediag.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 11](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig11_phasediag.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig11_phasediag.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 11):** Colormap of the polaron energy versus effective impurity–boson scattering length $a_{\mathrm{eff}}$ and interboson scattering length $a_B$ from the analytical model at $n_0\sigma_g^{3/2} = 2.5\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. The red line indicates polaronic instability and the white dashed line marks the first-order phase transition; both terminate at the critical point. In the bottom-left gray region the analytical model is not applicable.

**gaussianx reproduction & limits:**

- **Setup:** Landscape energies, first-order transition curves, polaronic instability spinodals, and the second-order critical endpoint are computed across $(a_B/L_U, \sigma_g^{1/2} a_{\mathrm{eff}}^{-1})$ in `LandauBosePolaron.phase_boundaries` and `LandauBosePolaron.critical_point`.
- **Agreement:** The first-order and polaronic instability lines terminate at the critical endpoint $(a_B/L_U, \sqrt{\sigma_g}a_{\mathrm{eff}}^{-1}) = (0.837, -0.102)$ against printed $\approx (0.85, -0.100)$, with the $a_{\mathrm{eff},-}(U)$ breakdown boundary crossing $-0.05$ at $a_B/L_U = 1.05$.
- **Limits & errata:** Relies on the three Sec. 6 and App. C typographical corrections documented under Fig. 9; in the shaded bottom-left region below $a_{\mathrm{eff},-}(U)$, the single-Gaussian analytical Landau reduction breaks down.

</div>
</div>

## arXiv:2306.09075 Fig. 12 — Impurity-Mass Stability Diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 12](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig12_massdiag.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig12_massdiag.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 12](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig12_massdiag.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig12_massdiag.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 12):** Stability diagram of the polaron as a function of mass ratio $M/m$ and interboson repulsive scattering length $a_B$ from the analytical model at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. In the red region the polaron undergoes a first-order instability at critical scattering length $a_c$ (colormap); in the white regime it undergoes a smooth crossover.

**gaussianx reproduction & limits:**

- **Setup:** The second-order critical boundary $(a_B/L_U)_{\mathrm{crit}}(M/m)$ and spinodal coupling $\sigma_g^{1/2}/a_c$ are swept over $M/m \in [0.016, 1.8]$ and $a_B/L_U \in [0.04, 1.70]$ in `LandauBosePolaron`.
- **Agreement:** The critical boundary $(a_B/L_U)_{\mathrm{crit}}$ decreases smoothly with impurity mass from $1.158$ ($M/m = 0.020$) through $0.906$ ($0.043$), $0.602$ ($0.104$), and $0.285$ ($0.311$) to $0.074$ ($M/m = 1.04$), reproducing the published instability/crossover phase boundary and spinodal color scale.
- **Limits & errata:** Relies on the three Sec. 6 and App. C typographical corrections documented under Fig. 9.

</div>
</div>

## Beyond-Bogoliubov Observables and Unitary Bath Density Profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Beyond-Bogoliubov observables (n_grid = 64, l_max = 3)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx beyond-Bogoliubov observables and density profiles](../../assets/benchmarks/christianen_bose_polaron/repro_2306_observables_and_profiles.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_observables_and_profiles.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx beyond-Bogoliubov extension (companion observables to arXiv:2306.09075 Fig. 3):**

- **Setup:** Quasiparticle residue $Z$, excess bath boson number $\Delta N$, and unitary ($a_{IB}^{-1} = 0$) radial bath density profiles $\rho(r)/n_0$ are extracted from the full-resolution ($n_{\mathrm{grid}} = 64$, $l_{\max} = 3$) `BeyondBogoliubovBosePolaron` CS, GS, and DE solutions at $M/m = 6/133$, $n_0 = 10^{-5}\,L_g^{-3}$, and $a_B \in \{1.5, 2.7\}\,L_g$.
- **Agreement:** At $a_B = 1.5\,L_g$, GS displays a sharp discontinuous drop in $Z \to 0$ accompanied by an abrupt jump in $\Delta N$ and a tightly bound dense unitary cluster core ($\rho(0)/n_0 \sim 7\times 10^5$), whereas DE saturates at $\Delta N \le 2$ (trimer cap) and CS/GS($a_B = 2.7\,L_g$) vary smoothly across unitarity.

</div>
</div>

## Zero-Density Tangent-Space Equivalence ($T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Independent exact tangent-vs-ED verification</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx zero-density tangent equivalence](../../assets/benchmarks/christianen_bose_polaron/repro_2306_zero_density_tangent.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_zero_density_tangent.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx independent validation (no published figure counterpart in arXiv:2108.03175 or arXiv:2306.09075):**

- **Setup:** `verify_zero_density_tangent_equivalence` compares exact diagonalization of a 5-mode zero-density Lee–Low–Pines `BosePolaronRecoil` Hamiltonian against the linearized Kähler tangent spaces of the bosonic Gaussian manifold (`BosonGaussian`) and the coherent-state submanifold for 1-boson ($|s_1\rangle \in \mathcal{H}_1$) and 2-boson pair ($|s_2\rangle \in \mathcal{H}_2$) initial states.
- **Agreement:** The zero-density Gaussian tangent space $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ matches exact 1- and 2-boson eigenfrequencies to $1.42\times 10^{-14}$ and real-time survival amplitudes $|\langle s|e^{-it(H-E_0)}|s\rangle|$ to $\le 3.81\times 10^{-14}$ across $t \in [0, 10]$, capturing $100\%$ of the two-boson pair weight (`1.000000000000`).
- **Limits & errata:** By contrast, the coherent-state tangent space spans only $\mathcal{H}_1$ and misses the $\mathcal{H}_2$ two-boson pair sector identically (pair weight `0`, $O(1)$ survival amplitude error).

</div>
</div>
