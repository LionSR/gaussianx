# Bose polarons and Efimov physics { #continuum-bose-polarons-and-efimov-physics-arxiv210803175-230609075 }

<!-- illustration: bose-polaron -->

A mobile impurity recoils when it exchanges momentum with the gas. In the impurity’s rest frame, `gaussianx` treats that recoil as an interaction between excitations of the condensate.

<div class="bench-meta" markdown="1">
<span class="scope">Partial</span> The 2022 cloud calculation omits the unstable branch. The 2023 cluster profiles use a different basis.

<details markdown="1">
<summary>Christianen et al. (2022, 2023) · Methods and code</summary>

**Papers:** A. Christianen, J. I. Cirac & R. Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*, Phys. Rev. A **105**, 053302 (2022), [arXiv:2108.03175](https://arxiv.org/abs/2108.03175); *Phase diagram for strong-coupling Bose polarons*, SciPost Phys. **16**, 067 (2024), [arXiv:2306.09075](https://arxiv.org/abs/2306.09075).

**gaussianx modules:** `gaussianx.models.bose_polaron` (`SphericalMomentumGrid`, `SphericalBosePolaron`, `LandauBosePolaron`, `BeyondBogoliubovBosePolaron`), `gaussianx.operator.bose_hubbard` (`BosePolaronRecoil`) · **Benchmark scripts:** [benchmarks/bose_polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/bose_polaron)

The Lee–Low–Pines transformation takes an impurity of mass $M$ into its rest frame in a 3D Bose–Einstein condensate of atoms with mass $m$ and density $n_0$. The recoil term $\frac{1}{2M}(\sum_{\mathbf{k}} \mathbf{k}\,b_{\mathbf{k}}^\dagger b_{\mathbf{k}})^2$ is a quartic interaction across all momenta. It couples neighboring angular-momentum channels $\ell \leftrightarrow \ell \pm 1$.

We compare **7/7 numerical figures and Table I** from `arXiv:2108.03175` and **13/13 numerical figures** from `arXiv:2306.09075`, including Fig. 13 in Appendix C. At zero density we check the exact tangent-space identity $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$.

The analytic variational fields agree with `jax.grad` to $\le 4\times 10^{-15}$ in the Bogoliubov model and $\le 1.14\times 10^{-13}$ in the finite-range model beyond Bogoliubov. They agree with the 3D plane-wave `BosePolaronRecoil` model and exact two-boson diagonalization to $< 10^{-12}$.

**Compute:** Multi-core CPU workstation & CPU node (float64) · spherical-wave momentum grids (`n_grid = 18–64`, $l_{\max} = 3\text{–}6$, plus $l_{\max} \le 10$ Efimov STM thresholds and 800-point Landau scans) with multiprocessing row parallelization for Figs. 1 & 7 · cached data re-renders in under 2 s (`--plot-only`).

</details>

</div>

## Reproduction Coverage Summary

### `arXiv:2108.03175` — *From Efimov physics to the Bose polaron using Gaussian states*

- **Total items in paper:** 9 figures + 1 table (no appendix figures/tables).
- **Excluded (schematics):** 2 figures (Fig. 1 schematic overview; Fig. 5 schematic energy-landscape cartoon).
- **Numerical items compared:** **7 / 7 numerical figures + 1 / 1 numerical table**.

| Item | Content | Type | Status | Key Match / Discrepancy Notes |
|:--|:--|:--|:--|:--|
| Fig. 1 | Schematic stable / metastable / unstable regimes | Schematic | Excluded | Conceptual illustration with schematic dashed cluster curves |
| **Table I** | Three-body Efimov thresholds $a_-\Lambda$ (6 species) | Numerical table | **Reproduced** | All 6 species match within $0.07\%\text{–}0.70\%$ |
| **Fig. 2** | Vacuum cluster energy per particle $E/\langle N\rangle$ & $a_c(\langle N\rangle)$ | Numerical | **Compared** | $a_c\Lambda$: $-5.59 \to -0.528$ across $\langle N\rangle \in [0.1, 50]$ |
| **Fig. 3** | Efimov cluster spatial extent $R\Lambda$ vs. $\langle N\rangle$ | Numerical | **Compared** | $R\Lambda$ contracts from $2.42$ to $1.38$ |
| **Fig. 4** | Boson & impurity kinetic-to-interaction ratios | Numerical | **Compared** | Impurity recoil drops $0.81 \to 0.33$ at $a\Lambda = -8$ |
| Fig. 5 | Schematic energy landscape $E(N_{\mathrm{ex}})$ | Schematic | Excluded | Conceptual cartoon of stable / metastable / unstable wells |
| **Fig. 6** | Li–Cs quasiparticle residue $Z$ ($a_B\Lambda = 0.01, 0.1$) | Numerical | **Compared** | $a^*(n_0)$ and $Z_{\mathrm{MF}}$ contours match; dynamical-instability sliver not separately tracked |
| **Fig. 7** | Cloud excitations $\langle N_{\mathrm{ex}}\rangle$ vs. $a\Lambda$ | Numerical | <span class="scope">Partial</span> | GS, CS, $a^*$ crosses & vacuum $N_c(a)$ match; unstable saddle branches & diamonds omitted |
| **Fig. 8** | Li–Cs fractional energy shift $\Delta E / E_{\mathrm{MF}}$ (cubic scale) | Numerical | **Compared** | Shifts stay $< 8\%$ up to $a^*$ on cubic `PowerNorm(1/3)` scale |
| **Fig. 9** | Li–Na residue $Z$ and shift $\Delta E / E_{\mathrm{MF}}$ ($a_B\Lambda = 0.1$) | Numerical | **Compared** | $a^*\Lambda$: $-1.433 \to -18.845$ approaching $a_-\Lambda = -18.95$ |

### `arXiv:2306.09075` — *Phase diagram for strong-coupling Bose polarons*

- **Total items in paper:** 13 figures (Figs. 1–12 main + Appendix C Fig. 13) + 1 table (Table 1).
- **Excluded (conceptual legend):** 1 table (Table 1 defines GS / CS1 / CS2 / CS3 coupling conventions $U_2, U_3, U_4$).
- **Numerical items compared:** **13 / 13 numerical figures**.

| Item | Content | Type | Status | Key Match / Discrepancy Notes |
|:--|:--|:--|:--|:--|
| **Fig. 1** | Overview: instability vs. crossover $E(L_{\mathrm{vdw}}/a)$ & stability map ($n_0 L_g^3 = 10^{-5}$) | Numerical | **Compared** | Instability jump at $L_{\mathrm{vdw}}/a_c = -0.1038$ & full $(a_B/L_{\mathrm{vdw}}, M/m)$ boundary match |
| Table 1 | Coupling definitions ($U_2, U_3, U_4$) for GS, CS1–CS3 | Method legend | Excluded | Non-numerical definition table; implemented directly in Figs. 2 & 13 |
| **Fig. 2** | Infinite-mass impurity $E$, $\rho/n_0$, and $\partial N/\partial R$ (GS, CS1–CS3) | Numerical | **Compared** | Alias-free PCHIP Bessel transform matches peak heights (`1.036, 0.546, 0.228`) to $\le 1\%$ |
| **Fig. 3** | Li–Cs CS / GS / DE energy comparison ($a_B = 1.5, 2.7\,L_g$) | Numerical | **Compared** | Instability jump at $a_c^{-1} L_g = -0.2147$ ($-3.34\times 10^{-4} \to -0.189$) + cluster branch |
| **Fig. 4** | Vacuum ($n_0 = 0$) unitary cluster wave functions $\partial N/\partial R$ | Numerical | <span class="scope">Partial</span> | Continuum quadrature ($N_k = 40, l_{\max}=4$) finds $14\text{–}30\%$ higher peaks than paper's few-orbital basis |
| **Fig. 5** | Multi-density GS & DE energies + dimer / trimer / clusters 1 & 2 | Numerical | **Compared** | All 4 instability jumps ($10^{-5.5}\text{–}10^{-4.0}$), 2 crossovers, dimer, trimer, and both cluster branches match |
| **Fig. 6** | Li–Cs phase diagram: $a_c(n_0, a_B)$ endpoints & $(n_0, a^{-1})$, $(a_B, a^{-1})$ maps | Numerical | **Compared** | All 6 critical endpoints (e.g. $a_B=1.2$: $n_0=7.15\times 10^{-4}, a_c^{-1}=-0.483$) & 1st-order lines match |
| **Fig. 7** | Stability diagrams $(a_B/L_U, M/m)$ at $n_0 L_g^3 = 10^{-6}$ and $10^{-4}$ | Numerical | **Compared** | Corrects printed TeX caption typo (`10^{-6}` repeated for panel b; true value $10^{-4}$) |
| **Fig. 8** | $3\times 3$ GS vs. DE energy & ratio maps ($a^{-1}L_g = -0.05, 0, +0.05$) | Numerical | **Compared** | Captures cluster GS advantage ($E_{\mathrm{GS}}/E_{\mathrm{DE}} > 10$) and heavy/repulsive DE advantage ($0.35\text{–}0.78$) |
| **Fig. 9** | Analytical Landau $U = 0$ landscape (GS vs. CS) | Numerical | **Compared** | Exact recovery after correcting 3 published Sec. 6 / App. C TeX typos |
| **Fig. 10** | Analytical Landau finite-$U$ landscapes ($a_B/L_U = 0.7, 0.9, 1.1$) | Numerical | **Compared** | 1st-order double well, critical inflection, and smooth crossover match |
| **Fig. 11** | Analytical Landau phase diagram $(a_B/L_U, \sigma_g^{1/2}a_{\mathrm{eff}}^{-1})$ | Numerical | **Compared** | Critical endpoint $(0.837, -0.102)$ vs. printed $\approx (0.85, -0.100)$ |
| **Fig. 12** | Analytical Landau stability diagram $(a_B/L_U, M/m)$ | Numerical | **Compared** | Second-order critical boundary drops $1.15 \to 0.072$ across $M/m \in [0.019, 1.0]$ |
| **Fig. 13** | Appendix C infinite-mass $\partial N/\partial R$ (GS, GSU, CS1, CS3, DE) | Numerical | **Compared** | Peaks `0.228` (GS), `0.227` (CS1), `0.103` (GSU), `0.099` (CS3), `0.247` (DE) match printed curves |

---

# Part I — arXiv:2108.03175 (Bogoliubov Contact-Interaction Bose Polaron & Efimov Clusters)

## arXiv:2108.03175 Table I — Three-Body Efimov Thresholds ($^6\mathrm{Li}$ Impurity)

Linearizing the Gaussian equations of motion at zero density ($n_0 = 0$) gives the exact $L = 0$ Skorniakov–Ter-Martirosian trimer threshold $a_-\Lambda$. All six atomic mixtures in Table I of [arXiv:2108.03175](https://arxiv.org/abs/2108.03175) match within $0.07\%\text{–}0.70\%$.

| Boson species | Mass ratio $M/m$ | gaussianx $a_-\Lambda$ | Published Table I | Relative error | Fundamental bound $a_{c,\mathrm{lim}}\Lambda$ |
|:--|--:|--:|--:|--:|--:|
| $^{168}\mathrm{Er}$ | 0.03571 | `-5.197` | `-5.20` | 0.07% | `-0.05610` |
| $^{133}\mathrm{Cs}$ | 0.04511 | `-5.685` | `-5.69` | 0.09% | `-0.07086` |
| $^{87}\mathrm{Rb}$ | 0.06897 | `-6.904` | `-6.91` | 0.09% | `-0.10833` |
| $^{41}\mathrm{K}$ | 0.14634 | `-11.115` | `-11.1` | 0.13% | `-0.22987` |
| $^{23}\mathrm{Na}$ | 0.26087 | `-18.948` | `-19.0` | 0.28% | `-0.40977` |
| $^{7}\mathrm{Li}$ | 0.85714 | `-134.057` | `-135` | 0.70% | `-1.34640` |

## arXiv:2108.03175 Fig. 2 — Cooperative Binding Energy per Particle $E/\langle N\rangle$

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

**gaussianx reproduction:** `solve_vacuum_cluster` ($l_{\max} = 6$) evolves the pure squeezing matrix $\xi^{(\ell)}$ in projected imaginary time. It fixes the particle number $\langle\hat N\rangle$ in vacuum ($n_0 = 0, a_B = 0$). The critical threshold $a_c\Lambda$ moves monotonically from $-5.59$ at $\langle N\rangle = 0.1$ (approaching $a_-\Lambda = -5.685$) to $-4.22$ at $\langle N\rangle = 0.90$. It reaches $-1.23$ at $\langle N\rangle = 11.6$ and $-0.528$ at $\langle N\rangle = 50$. The binding energy contours $E/\langle N\rangle$ span $0$ to $-0.075\,\Lambda^2/M$.

</div>
</div>

## arXiv:2108.03175 Fig. 3 — Spatial Extent $R\Lambda$ of Vacuum Efimov Clusters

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

**Original caption (arXiv:2108.03175 Fig. 3):** Spatial extent $R$ (defined in Eq. (25)) of an Efimov cluster as a function of the number of particles $\langle \hat{N} \rangle$ and the scattering length (indicated by color). The mass ratio $M/m = 6/133$.

**gaussianx reproduction:** `SphericalBosePolaron.cluster_radius` computes the cluster size along six cuts at scattering lengths $a\Lambda \in \{-7, -6, -5, -4, -3, -2\}$. The spatial extent $R\Lambda$ shrinks smoothly from $2.42$ ($a\Lambda = -6, \langle N\rangle = 0.1$) and $2.20$ ($a\Lambda = -7, \langle N\rangle = 0.1$) down to $1.38\text{–}1.42$ at $\langle N\rangle = 50$. Each curve ends on the left at its critical binding particle number $N_c(a)$.

</div>
</div>

## arXiv:2108.03175 Fig. 4 — Boson and Impurity Kinetic-to-Interaction Energy Ratios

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

**gaussianx reproduction:** `SphericalBosePolaron.energy_components` splits the energy for particle numbers $\langle N\rangle \in \{0.5, 1, 2, 4, 8, 16, 32\}$. At $a\Lambda = -8$, the impurity ratio $E_{\mathrm{kin}}^{(\mathrm{imp})}/|E_{\mathrm{int}}|$ falls from $0.81$ ($\langle N\rangle = 0.5$) to $0.33$ ($\langle N\rangle = 32$). The boson ratio $E_{\mathrm{kin}}^{(\mathrm{bos})}/|E_{\mathrm{int}}|$ stays near $0.10$. This drop shows that suppressing impurity recoil drives many-body cooperative binding.

</div>
</div>

## arXiv:2108.03175 Fig. 6 — Li–Cs Quasiparticle Residue $Z$ and Stability Boundary $a^*$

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

[![gaussianx 2108.03175 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig6_lics_z.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig6_lics_z.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 6):** The quasiparticle weight $Z$ as a function of the interparticle distance $n_0^{-1/3} \Lambda$ and scattering length $a$ for mass ratio $M/m = 6/133$. Two different interboson scattering lengths are chosen: (a) $a_B \Lambda = 0.01$ and (b) $a_B \Lambda = 0.1$. The black solid line indicates the critical scattering length $a^*$ at which the polaron breaks down. The dotted line in (b) corresponds to the solid line in (a). The red region close to the solid line in (a) is a region of dynamic instability. The dashed lines indicate contours of the quasiparticle weight $Z_{\mathrm{MF}}$ obtained from mean-field theory.

**gaussianx reproduction:** `solve_bose_polaron` ($l_{\max} = 9$) uses a hybrid Faddeev–Sylvester and Red–Black Bogoliubov solver. At low density ($n_0^{-1/3}\Lambda = 400$), the breakdown length $a^*\Lambda$ reaches $-5.675$, approaching $a_-\Lambda = -5.685$ for both values of $a_B$. At high density ($n_0^{-1/3}\Lambda = 2$), breakdown moves to $a^*\Lambda = -0.260$ ($a_B\Lambda = 0.01$) and $-0.540$ ($a_B\Lambda = 0.1$). Both the $a^*$ boundary and the dashed $Z_{\mathrm{MF}}$ contours match the published figure.

</div>
</div>

## arXiv:2108.03175 Fig. 7 — Polaron Cloud Excitations $\langle \hat{N}_{\mathrm{ex}}\rangle$ vs. Critical Cluster Threshold

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.03175 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.03175 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2108_fig7_colmech.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · unstable branches omitted</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.03175 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig7_colmech.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2108_fig7_colmech.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.03175 Fig. 7):** The number of excitations $\langle \hat{N}_{\mathrm{ex}} \rangle$ contained in the polaron cloud compared to the critical number of particles needed for bound state formation. Dashed/dotted lines indicate $\langle \hat{N}_{\mathrm{ex}} \rangle$ as a function of $a\Lambda$ using a Gaussian/coherent state variational ansatz for several background densities at (a) $a_B\Lambda = 0.01$ and (b) $a_B\Lambda = 0.1$. The black solid line indicates the vacuum critical particle number $a_c$ from Fig. 2. Colored solid lines indicate the number of particles needed to form a bound state lower in energy than the polaron in the presence of a condensate; crosses mark Gaussian-state destabilization and diamonds mark the onset of dynamical instability.

**gaussianx reproduction:** At $a_B\Lambda = 0.01$ (panel a), breakdown occurs at $a^*\Lambda = -0.516, -0.909, -1.637, -3.584, -5.044$ for $n_0^{-1/3}\Lambda = 5, 10, 20, 50, 100$. The cloud populations are $\langle\hat N_{\mathrm{ex}}\rangle = 15.6, 29.6, 62.4, 127.3, 14.5$, which lie $17\times\text{–}103\times$ above mean field. At $a_B\Lambda = 0.1$ (panel b), breakdown moves to $a^*\Lambda = -0.792, -1.267, -2.141, -4.168, -5.334$, with $4.3\times\text{–}12\times$ enhancement over mean field.

</div>
</div>

!!! warning "Reproducibility Protocol — Unstable Saddle Branch & Dynamical Instability (arXiv:2108.03175 Figs. 6 & 7)"
    `solve_bose_polaron` finds the stable or metastable Gaussian polaron minimum up to the static breakdown boundary $a^*$. Crosses in Fig. 7 and the black solid line in Fig. 6 mark $a^*$. It also computes the vacuum threshold $N_c(a)$ (black curve). Two secondary features from the published figures are not separately tracked:

    - The unstable barrier saddle branches (colored solid lines descending from $N_c(a)$ in published Fig. 7). Finding them requires constrained saddle tracking at fixed $N_{\mathrm{ex}}$ inside a condensate.
    - The narrow dynamical-instability sliver and diamond markers near $a^*$ in Figs. 6(a) and 7(a). Finding them requires linearizing real-time Bogoliubov–de Gennes fluctuations of the full $\ell$-coupled Gaussian state around the converged polaron minimum.

## arXiv:2108.03175 Fig. 8 — Li–Cs Fractional Energy Correction $\Delta E / E_{\mathrm{MF}}$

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

**gaussianx reproduction:** The panels use the same cubic color scale (`PowerNorm(gamma=1/3)`). Near the breakdown boundary $a^*$, the quasiparticle weight $Z$ approaches $0$ and $\langle N_{\mathrm{ex}}\rangle$ exceeds mean field by two orders of magnitude. Even there, the fractional energy shift stays below $8\%$ across the full stable polaron region.

</div>
</div>

## arXiv:2108.03175 Fig. 9 — Li–Na Mass-Ratio Scaling ($M/m = 6/23$, $a_B\Lambda = 0.1$)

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

**gaussianx reproduction:** For $^6\mathrm{Li}$–$^{23}\mathrm{Na}$ ($l_{\max} = 6$), the breakdown length $a^*\Lambda$ runs from $-1.433$ at $n_0^{-1/3}\Lambda = 5$ to $-18.845$ at $n_0^{-1/3}\Lambda = 1000$. At low density, it approaches the vacuum Efimov trimer threshold $a_-\Lambda = -18.95$. Right along $a^*$, fractional energy shifts reach $\sim 10\text{–}18\%$.

</div>
</div>

---

# Part II — arXiv:2306.09075 (Finite-Range Beyond-Bogoliubov Phase Diagram & Landau Model)

## arXiv:2306.09075 Fig. 1 — Polaronic Instability vs. Crossover and Global Stability Diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 1](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig1_overview.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig1_overview.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 1](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig1_overview.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig1_overview.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 1):** (a) Energy of the Bose polaron as a function of the inverse impurity–boson scattering length $1/a$ in the regime where it undergoes an instability (bold) or crossover (dashed). In the instability regime, the polaron state becomes unstable at the scattering length indicated by the dot and decays into a cluster; the cluster energy before instability is drawn dash-dotted where lower than the polaron energy. Bold and dash-dotted lines use the Gaussian-state Ansatz and the dashed line uses the double-excitation Ansatz. (b) Stability diagram indicating whether an instability or crossover occurs as a function of $M/m$ and $a_B/L_{\mathrm{vdw}}$, with colormap $L_{\mathrm{vdw}}/a_c$ and crosses marking panel (a) parameters ($L_g = L_U = 2 L_{\mathrm{vdw}}$, $n_0 = 10^{-5}\,L_g^{-3}$).

**gaussianx reproduction:** `BeyondBogoliubovBosePolaron` ($l_{\max} = 3$) tracks the hysteresis loop with forward and backward sweeps. At the instability cross ($M/m = 0.068, a_B/L_{\mathrm{vdw}} = 1.0$), the GS polaron jumps discontinuously at $L_{\mathrm{vdw}}/a_c = -0.1038$ from $E = -8.22\times 10^{-5}$ to $-2.43\times 10^{-2}\,\mu^{-1}L_{\mathrm{vdw}}^{-2}$. At the crossover cross ($M/m = 0.45, a_B/L_{\mathrm{vdw}} = 2.5$), DE crosses smoothly into a few-body molecule. In panel (b), the critical boundary $(a_B/L_{\mathrm{vdw}})_{\mathrm{crit}}$ drops from $2.63$ ($M/m = 0.016$) through $1.39$ ($M/m = 0.114$) to $0$ near $M/m \approx 0.9\text{–}1.0$.

</div>
</div>

## arXiv:2306.09075 Fig. 2 — Infinitely Heavy Impurity: Hybrid Born Renormalization Benchmark

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 2](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig2_infmass.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig2_infmass.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 2](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig2_infmass.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig2_infmass.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 2):** Properties of an infinite-mass impurity in an interacting BEC of density $n_0 = 10^{-5}\,L_g^{-3}$ and $a_B = L_g = L_U$. (a) Polaron energy vs. $(a k_n)^{-1}$ for GS, CS1, CS2, and CS3 (Table 1). (b) Bosonic density $\rho/n_0$ from GS at $(a k_n)^{-1} = 2, 0, -2$. (c–e) Radial excess particle density $\partial N/\partial R$ in units of $k_n$ at (c) $(a k_n)^{-1} = 2$, (d) $0$, and (e) $-2$.

**gaussianx reproduction:** We solve on an 81-node piecewise Gauss–Legendre momentum grid ($l_{\max} = 3$) refined in the infrared. Radial profiles use a spherical Bessel transform with alias-free PCHIP interpolation on a dense $k$ grid. At $(a k_n)^{-1} = -2, 0, +2$, the GS and CS1 energies $E/E_n$ are $(-0.0903, -0.0901)$, $(-0.3233, -0.3162)$, and $(-2.080, -2.369)$. They agree within $2.2\%$ up to unitarity, then diverge at positive $a$ where the Born approximation fails. The central densities reach $\rho(0)/n_0 = 48.8, 313, 1438$. For GS / CS1 / CS2 / CS3, the radial peaks $\max(\partial N/\partial R)/k_n$ are `1.036 / 1.353 / 0.638 / 0.401` in (c), `0.546 / 0.556 / 0.404 / 0.188` in (d), and `0.228 / 0.227 / 0.212 / 0.099` in (e). All five panels match the published curves.

</div>
</div>

## arXiv:2306.09075 Fig. 3 — Light-Impurity Ansatz Comparison (CS, GS, DE) Across Instability and Crossover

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

**Original caption (arXiv:2306.09075 Fig. 3):** Polaron energies compared to cluster energies as a function of scattering length for mass ratio $M/m = 6/133$, $n_0 = 10^{-5}\,L_g^{-3}$, $L_U = 2.3\,L_g$, and interboson scattering lengths (a) $a_B = 1.5\,L_g$ and (b) $2.7\,L_g$. The three lines correspond to CS, GS, and DE Ansätze. In (a), GS exhibits a polaronic instability jumping from polaron to cluster (red dots and dotted line), with the pre-instability cluster branch shown as a red dashed line where below the polaron energy.

**gaussianx reproduction:** All three Ansätze share a momentum basis with $n_{\mathrm{grid}} = 36$ and $l_{\max} = 3$. In panel (a), bisection finds the polaronic instability at $a_c^{-1} L_g = -0.2147$. There, the energy jumps nearly three orders of magnitude from $E_{\mathrm{pol}} M L_g^2 = -3.34\times 10^{-4}$ to $E_{\mathrm{clu}} M L_g^2 = -0.189$. The metastable cluster branch extends down to $a^{-1} L_g = -0.310$. In panel (b), stronger repulsion turns the instability into a smooth crossover. At unitarity, DE gives $E M L_g^2 = -1.40\times 10^{-2}$, lower than both GS ($-6.75\times 10^{-3}$) and CS ($-2.78\times 10^{-3}$) near the Feshbach resonance. Above $a^{-1} L_g \gtrsim 0.25$, GS and CS cross below DE.

</div>
</div>

## arXiv:2306.09075 Fig. 4 — Zero-Density Unitary Cluster Wave Functions $\partial N/\partial R$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 4](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig4_clusterwf.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig4_clusterwf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · different basis</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 4](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig4_clusterwf.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig4_clusterwf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 4):** The wave function $\partial N/\partial R$ of the deepest bound clusters at unitarity ($a^{-1} = 0$) found from Gaussian states for mass ratio $M/m = 6/133$ and $n_0 = 0$. The line colors indicate the interboson repulsion $a_B L_g^{-1} \in \{0.90, 1.20, 1.50, 1.80, 2.10\}$ ($L_U = 2.3\,L_g$).

**gaussianx reproduction:** We solve at $n_0 = 0$ and $a^{-1} = 0$ on a 40-node Gauss–Legendre momentum grid ($l_{\max} = 4$). Radial quadrature extends to $R = 250\,L_g$. As repulsion $a_B/L_g$ increases across $0.90, 1.20, 1.50, 1.80, 2.10$, cluster binding weakens from $E M L_g^2 = -11.45$ to $-0.175$. Meanwhile, the core peak shifts outward from $R/L_g = 0.67$ to $0.99$. Its height drops from $\partial N/\partial R = 79.3\,L_g^{-1}$ to $3.90\,L_g^{-1}$.

</div>
</div>

!!! warning "Reproducibility Protocol — Continuum Quadrature vs. Gaussian Orbital Basis (arXiv:2306.09075 Fig. 4)"
    Our converged continuum quadrature ($N_k = 40, l_{\max} = 4$) gives $14\text{–}30\%$ taller core peaks (`79.3, 40.6, 20.8, 9.9, 3.9` vs. printed `~69, 35, 17.5, 8.0, 2.9`) than published Fig. 4. It also reaches slightly deeper variational cluster energies. As Sec. 2.2 (Footnote 1) of arXiv:2306.09075 notes, the published runs used 5–20 non-orthogonal Gaussian orbitals per angular momentum. Near linear dependence in that basis causes stiffness and limits convergence to $\sim 5\%$ in strongly correlated, strongly repulsive regimes. Our orthogonal continuum momentum grid avoids linear-dependence stalling and reaches a slightly lower variational energy.

## arXiv:2306.09075 Fig. 5 — Multi-Density GS and DE Spectra with Vacuum Few-Body Baselines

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

**Original caption (arXiv:2306.09075 Fig. 5):** Polaron energies (colored lines) as a function of inverse boson–impurity scattering length for a light impurity ($M/m = 6/133, L_U = 2.3\,L_g$), calculated using (a, b) the Gaussian-state Ansatz and (c, d) the double-excitation Ansatz at $a_B = 1.5\,L_g$ (a, c) and $a_B = 2.7\,L_g$ (b, d) across six background densities $n_0 L_g^3 \in [10^{-5.5}, 10^{-3.0}]$. Black dashed lines indicate dimer and trimer (with triangles) energies; thin and thick black solid lines indicate the two zero-density Gaussian cluster types ($\phi = 0$ cluster 1 and $\phi \neq 0$ cluster 2).

**gaussianx reproduction:** `BeyondBogoliubovBosePolaron` solves all six densities ($n_{\mathrm{grid}} = 26, l_{\max} = 3$) and four vacuum baselines ($N_k = 36, l_{\max} = 4$). The baselines are the exact 1-boson dimer, exact 2-boson trimer, pure-squeezed $\phi = 0$ cluster 1, and displaced+squeezed cluster 2. In panel (a), the four lower densities jump discontinuously at $a_c^{-1} L_g = -0.1954$ ($10^{-5.5}$), $-0.2169$ ($10^{-5.0}$), $-0.2574$ ($10^{-4.5}$), and $-0.3119$ ($10^{-4.0}$). At $10^{-3.5}$ and $10^{-3.0}$, the gap closes into a smooth crossover. In panels (c, d), DE shows the opposite density trend. As $n_0$ grows, it merges smoothly onto the trimer curve at stronger attraction.

</div>
</div>

## arXiv:2306.09075 Fig. 6 — Li–Cs Polaronic Instability Endpoints and Phase Maps

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig6_lics_phase.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig6_lics_phase.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 6](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig6_lics_phase.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig6_lics_phase.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 6):** (a) Critical scattering length $a_c$ of the polaronic instability vs. density $n_0$ for $a_B L_g^{-1} \in \{0.6, 0.9, 1.2, 1.5, 1.8, 2.1\}$; square endpoints mark where the polaron–cluster gap closes into a crossover. (b, c) Polaron energy colormap vs. $a^{-1}L_g$ for (b) varying density at fixed $a_B = 1.2\,L_g$ and (c) varying $a_B$ at fixed $n_0 L_g^3 = 10^{-4.5}$, with red instability line and white dotted first-order cluster–polaron crossing line ($M/m = 6/133, L_U = 2.3\,L_g$).

**gaussianx reproduction:** Forward and backward GS hysteresis sweeps recover all six critical endpoints in panel (a) for $a_B/L_g = 0.6 \to 2.1$. Their coordinates $(n_0 L_g^3, a_c^{-1}L_g)$ are $(8.25\times 10^{-3}, -0.894)$, $(2.49\times 10^{-3}, -0.652)$, $(7.15\times 10^{-4}, -0.483)$, $(1.47\times 10^{-4}, -0.337)$, $(1.78\times 10^{-5}, -0.216)$, and $(1.62\times 10^{-6}, -0.144)$. In panel (b), the nearly flat white dotted metastability line meets the rising red instability line at $(7.15\times 10^{-4}, -0.483)$. In panel (c), the critical endpoint sits at $(a_B/L_g, a_c^{-1}L_g) = (1.819, -0.234)$ (printed $\approx (1.83, -0.225)$).

</div>
</div>

## arXiv:2306.09075 Fig. 7 — Mass-Ratio Stability Diagrams at $n_0 L_g^3 = 10^{-6}$ and $10^{-4}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig7_stab_diag.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig7_stab_diag.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 7](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig7_stab_diag.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig7_stab_diag.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 7):** Stability diagrams of the polaron for densities (a) $n_0 L_g^3 = 10^{-6}$ and (b) $n_0 L_g^3 = 10^{-4}$ as a function of the impurity–boson mass ratio $M/m$ and interboson repulsion $a_B/L_U$ ($L_g = L_U = 1$). In the lower-left red region the polaron undergoes an instability at $a_c$ (colormap); in the upper-right white region it undergoes a smooth crossover.

**gaussianx reproduction:** Raising density by two orders of magnitude shrinks the instability boundary $(a_B/L_U)_{\mathrm{crit}}$. It drops from $1.426$ to $1.109$ at $M/m = 0.016$, and from $0.855$ to $0.443$ at $M/m = 0.114$. The largest mass ratio that supports an instability falls from $M/m \approx 1.2$ to $0.55$. In panel (b), $L_g/a_c$ also shifts to more negative values (darker red).

</div>
</div>

!!! danger "Published Erratum — TeX Caption Typo (arXiv:2306.09075 Fig. 7)"
    In `results.tex` of arXiv:2306.09075, the printed Fig. 7 caption repeats `a) n_0 L_g^3 = 10^{-6} and b) n_0 L_g^3 = 10^{-6}`. Both the label inside panel (b) and Section 5.3 state $n_0 L_g^3 = 10^{-4}$ for panel (b). Our reproduction uses the true densities $10^{-6}$ and $10^{-4}$.

## arXiv:2306.09075 Fig. 8 — Systematic GS vs. DE Energy Comparison Across $(M/m, a_B/L_U)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 8](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig8_gs_vs_de.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig8_gs_vs_de.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 8](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig8_gs_vs_de.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig8_gs_vs_de.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 8):** Colormaps of the polaron energy $E\mu L_g^{-2}$ as a function of mass ratio $M/m$ and interboson scattering length $a_B/L_U$ from the Gaussian-state Ansatz (first column), double-excitation Ansatz (second column), and their ratio $E_{\mathrm{GS}}/E_{\mathrm{DE}}$ (third column), for inverse scattering lengths (a–c) $-0.05\,L_g^{-1}$, (d–f) $0\,L_g^{-1}$, and (g–i) $+0.05\,L_g^{-1}$ ($L_g = L_U$, $n_0 = 10^{-5}\,L_g^{-3}$).

**gaussianx reproduction:** We evaluate GS and exact Davidson DE on a $17 \times 17$ grid of $M/m \in [0.02, 100]$ and $a_B/L_U \in [0.1, 1.9]$. For GS, we take the lower variational energy $\min(E_{\mathrm{pol}}, E_{\mathrm{clu}})$. All nine panels match the published layout. In the lower-left corner (light impurity, weak repulsion), multi-boson clusters give $E_{\mathrm{GS}}/E_{\mathrm{DE}} \gg 10$ (deep red). In the upper-right corner (heavy impurity, strong repulsion), few-body correlations favor DE. There, $E_{\mathrm{GS}}/E_{\mathrm{DE}}$ drops to $0.775$ ($-0.05$), $0.580$ ($0$), and $0.354$ ($+0.05$) (blue). The white curve marks $E_{\mathrm{GS}} \approx E_{\mathrm{DE}}$.

</div>
</div>

## arXiv:2306.09075 Fig. 9 — Analytical Landau Model: $U = 0$ Energy Functional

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

**Original caption (arXiv:2306.09075 Fig. 9):** Coherent-state (dashed) and $U = 0$ Gaussian-state (solid) analytical energy functionals in units of $\mu_r n_0^{-2/3}$ as a function of the normalized order parameter $\phi\sqrt{S_0}$ for several effective scattering lengths (increasing in magnitude from top to bottom), for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$.

**gaussianx reproduction:** We evaluate the curves with `LandauBosePolaron` (`energy_coherent` and `energy_zero_repulsion`). The analytical Efimov threshold sits at $a_{\mathrm{eff},-}\sigma_g^{-1/2} = -12.586$. At $a_{\mathrm{eff}}\sigma_g^{-1/2} = -6, -7, -8$, the barrier maxima lie at $(\phi\sqrt{S_0}, E\mu_r n_0^{-2/3}) = (0.525, +2.69)$, $(0.437, +0.49)$, and $(0.346, -0.83)$. The barrier disappears in a saddle-node instability near $-9$.

</div>
</div>

## arXiv:2306.09075 Fig. 10 — Analytical Landau Model: Finite-Repulsion Landscapes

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

**Original caption (arXiv:2306.09075 Fig. 10):** Finite-repulsion analytical energy functional in units of $\mu_r n_0^{-2/3}$ vs. normalized $\phi\sqrt{S_0}$ for Li–Cs at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$, $L_U = 4.5\sqrt{\sigma_g}$, and interboson scattering lengths $a_B/L_U = 0.7$, $0.9$, and $1.1$ (left to right), with effective scattering length $a_{\mathrm{eff}}\sigma_g^{-1/2} \in [-17, -8]$ indicated by color.

**gaussianx reproduction:** `LandauBosePolaron.energy` uses the 4th-order Numerov calibration `gaussian_repulsion_mU`. The landscape forms a first-order double well at $a_B/L_U = 0.7$ ($a_{\mathrm{eff},-}(U) = -14.52$) and a critical inflection at $a_B/L_U = 0.9$ ($-16.40$). At $a_B/L_U = 1.1$ ($-21.31$), it becomes a smooth single-well crossover.

</div>
</div>

## arXiv:2306.09075 Fig. 11 — Analytical Landau Strong-Coupling Phase Diagram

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

**Original caption (arXiv:2306.09075 Fig. 11):** Colormap of the polaron energy vs. effective impurity–boson scattering length $a_{\mathrm{eff}}$ and interboson scattering length $a_B/L_U$ from the analytical model at $n_0\sigma_g^{3/2} = 2.5\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. The red line indicates polaronic instability and the white dotted line marks the first-order phase transition; both terminate at the critical point. In the bottom-left grey region the analytical model is not applicable.

**gaussianx reproduction:** `LandauBosePolaron.phase_boundaries` and `critical_point` place the second-order critical endpoint at $(a_B/L_U, \sigma_g^{1/2} a_{\mathrm{eff}}^{-1}) = (0.8365, -0.1019)$ (printed $\approx (0.85, -0.100)$). The bottom-left breakdown boundary $a_{\mathrm{eff},-}^{-1}(U)$ crosses $-0.05$ at $a_B/L_U = 1.05$.

</div>
</div>

## arXiv:2306.09075 Fig. 12 — Analytical Landau Mass-Ratio Stability Diagram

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

**Original caption (arXiv:2306.09075 Fig. 12):** Stability diagram of the polaron as a function of mass ratio $M/m$ and interboson repulsive scattering length $a_B/L_U$ from the analytical model at $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$ and $L_U = 2\sigma_g^{1/2}$. In the red region the polaron undergoes a first-order instability at critical scattering length $a_c$ (colormap); in the white regime it undergoes a smooth crossover.

**gaussianx reproduction:** The second-order critical boundary $(a_B/L_U)_{\mathrm{crit}}$ falls smoothly as impurity mass grows. It drops from $1.147$ ($M/m = 0.0193$) through $0.892$ ($0.0448$), $0.597$ ($0.104$), and $0.277$ ($0.292$) to $0.072$ ($0.986$). The curve matches published Fig. 12 across two decades in mass ratio.

</div>
</div>

!!! danger "Published Errata — TeX in Analytical Landau Equations (arXiv:2306.09075 Sec. 6 & App. C, Figs. 9–12)"
    Dimensional analysis of `analytics.tex` and `appendix.tex` reveals three typos in the printed arXiv TeX. Correcting all three is required to recover Figs. 9–12:

    1. Replace $T_L^2$ with $T_L$ in $Y_L = T_L - U_{10}$ and in the $3 S_1(U'_{10} + U_{10} + T_L)\phi^2\xi_1^2$ term (dimension $[E L^{-8}]$).
    2. Move $\sigma_0^2$ from the denominator to the numerator of $U_{10}$ (checked against the exact 3D Gaussian integral).
    3. Restore the missing factor $S_0$ in Eq. (29): $-S_0(T_0 + g V_0^2 + 2 U_{00}\phi^2)\xi_0\phi^2$.

    The match also uses exact two-body Numerov calibration for the bare Gaussian coupling $U(a_B/L_U)$ and keeps both $G_1$ contractions ($U'_{10} + U_{10}$).

## arXiv:2306.09075 Fig. 13 (Appendix C) — Infinite-Mass Wave Functions: GS, GSU, CS1, CS3, and DE

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2306.09075 Fig. 13 (App. C)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2306.09075 Fig. 13](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig13_app_wf.webp)](../../assets/benchmarks/christianen_bose_polaron/orig_2306_fig13_app_wf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2306.09075 Fig. 13](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig13_app_wf.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_2306_fig13_app_wf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2306.09075 Fig. 13):** Polaron wave functions $\partial N/\partial R$ for an infinite-mass impurity, $n_0 L_g^3 = 10^{-5}$, $a_B = L_U = L_g$, and $(a k_n)^{-1} = -2$ (as in Fig. 2e). Lines labeled GS, CS1, and CS3 correspond to Table 1; GSU uses the modified Gaussian-state Ansatz with $U_2 = U_3 = U$ instead of $U_B$, and DE uses the double-excitation repulsion functional Eq. (C.7).

**gaussianx reproduction:** All five curves use the same 81-node momentum grid ($l_{\max} = 3$) refined in the infrared, with an alias-free PCHIP Bessel transform. The GS peak (`0.228`) lies right on CS1 (`0.227`). GSU (`0.103`) sits just above CS3 (`0.099`) with the same shortened unrenormalized healing length. DE peaks at `0.247`. Its energy lies $2.5\%$ below GS because Eq. (C.7) uses a cubic repulsion approximation in the polaronic regime. All five curves match published Fig. 13.

</div>
</div>

---

# Part III — Independent Validation: Zero-Density Tangent-Space Equivalence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Independent Verification ($T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Zero-Density Tangent Check](../../assets/benchmarks/christianen_bose_polaron/repro_zero_density_tangent.webp)](../../assets/benchmarks/christianen_bose_polaron/repro_zero_density_tangent.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx verification:** `verify_zero_density_tangent_equivalence` tests the 5-mode LLP recoil Hamiltonian `BosePolaronRecoil` at $n_0 = 0$. The linearized Kähler tangent space of the Gaussian manifold satisfies $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$. It matches exact 1- and 2-boson eigenfrequencies, spectral weights, and real-time survival amplitudes to `max_err = 2.21 × 10^{-14}` (`pair_weight = 1.000000000000`). This explains why linearizing Gaussian TDVP at zero density gives the exact Skorniakov–Ter-Martirosian trimer equation. By contrast, the coherent-state tangent space misses the $\mathcal{H}_2$ pair sector completely (`pair_weight = 0.000000000000`).

</div>
</div>
