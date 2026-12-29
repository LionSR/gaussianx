# A ferroelectric transition between two metals (arXiv:2003.13695)

Y. Ashida, A. İmamoğlu, J. Faist, D. Jaksch, A. Cavalleri, and E. Demler, _Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase Transition_, Phys. Rev. X **10**, 041027 (2020), [arXiv:2003.13695v3](https://arxiv.org/abs/2003.13695v3), study a slab of a dipolar insulator between two metals. The phonons of the insulator have the frequency $\Omega$ and couple to light with the strength $g$, and the metals have the plasma frequency $\omega_p$. In units with $c = \hbar = k_B = 1$, the permittivities of the insulator and of the metals are

$$
\xi(\omega) = 1 + \frac{g^2}{\Omega^2 - \omega^2} , \qquad \epsilon_p(\omega) = 1 - \frac{\omega_p^2}{\omega^2} .
$$

- Fig. 4 shows the mixed modes of light and phonons in the bulk of the insulator. Fig. 6 shows those of a slab of the thickness $d$ against the wavevector $q$ in its plane. The softest one is $\mathrm{RTM}_0$. Figs. 9 to 11 show the mode functions, Fig. 7 the frequency and the damping of $\mathrm{RTM}_0$ between lossy metals, and Fig. 12 this mode at a smaller $\omega_p$, where its frequency has a minimum at $q > 0$.
- Figs. 3(c), 8 and 14 add an interaction $U$ between the phonons. A parameter $r$ takes the place of $\Omega^2$. The state of the phonons is approximated by a thermal state without interaction in which $\Omega^2$ has the value $r_{\mathrm{eff}}$, and $r_{\mathrm{eff}}^\ast$ is the value with the lowest free energy $F_v$. The insulator becomes ferroelectric where $r_{\mathrm{eff}}^\ast$ goes to zero. In Figs. 3(c) and 8(b) this happens at $r = -165$ in the bulk and at $r = -56$ in a slab with $d = 1$, both for $U = 1$ and the temperature $T = 1$.

~~~sh
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --stage collect  # the tables and the figures, half a minute
~~~

The time is for a desktop. [`digitize_2003_13695.py`](digitize_2003_13695.py) reads the published lines and markers from the bitmaps in the arXiv source. Our figures have the layout of the published ones: [3(c)](fig3_phase_diagram.pdf), [4](fig4_bulk.pdf), [6](fig6_dispersions.pdf), [7](fig7_loss.pdf), [8](fig8_free_energy.pdf), [9](fig9_tm_modes.pdf), [10](fig10_te_modes.pdf), [11](fig11_soft_mode.pdf), [12](fig12_minimum.pdf) and [14](fig14_softening.pdf). The other figures of the paper are sketches. The folder [`data`](data) holds the lines of our figures ([`figures.csv`](data/figures.csv)) and the published points ([`published.csv`](data/published.csv)).

## Method

- **Modes of the slab.** A mode function is a sine or a cosine in the insulator and decays into the metals. The boundary conditions at the two interfaces fix its frequency, which `guided_modes` in [`cavity_ferroelectric.py`](../../src/gaussianx/models/cavity_ferroelectric.py) brackets for each polarization and parity. For TE modes we derive these conditions from the continuity of the field and its slope, because Eqs. (C36) and (C37) print the ratio $\nu / \kappa$ inverted and with the opposite sign. Here $\kappa$ is the wavenumber of the mode across the insulator and $\nu$ the rate of its decay in the metals.
- **Fluctuations of the phonons.** At the temperature $T$, a mode with the frequency $\omega$ adds $\coth(\omega / 2T) \thinspace \partial \omega / \partial r_{\mathrm{eff}}$ to the variance of the phonons. This holds exactly for the theory without interaction. We sum over the longitudinal modes and over the modes of the lower transverse branch. In the bulk, the upper branch would add less than 0.04%.
- **Cutoff.** The paper gives the momentum cutoff $\Lambda_c = 100$, but not how it applies to the modes of a slab. We cut off the standing waves by their wavevector $(q^2 + \kappa^2)^{1/2}$, and the two surface modes, which decay from the interfaces into the insulator, by $q$. The values of $\kappa$ are discrete, so a sharp cutoff would let single modes enter the sum as $d$ grows. The weight of a mode therefore falls linearly from 1 to 0 between the wavevectors 95 and 105, in the slab and in the bulk.

## Figures without interaction

The table gives the distances of the published points from our lines in pixels of the published bitmaps, and [`agreement.csv`](data/agreement.csv) lists them for each line. Together with the lines of Figs. 8(a) and 14 below, these are 94 lines. The fifth column is the largest root mean square of one line.

| Figure | Lines | Points | Root mean square | Of one line | Largest | One pixel, vertically |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 3 | 176 | 0.14 | 0.17 | 1.0 | 0.005 |
| 6 | 20 | 1224 | 0.09 | 0.18 | 0.8 | 0.005 (a–c), 0.0004 (d–f) |
| 7 | 8 | 421 | 0.05 | 0.06 | 0.2 | 0.0014 (a), 0.0002 (b) |
| 9 | 40 | 3397 | 0.52 | 0.95 | 5.1 | 0.9% of the height |
| 10 | 8 | 1140 | 0.29 | 0.44 | 2.1 | 1.1% |
| 11(c, d) | 4 | 272 | 0.31 | 0.44 | 1.4 | 1.2% |
| 12 | 3 | 176 | 0.08 | 0.10 | 0.2 | 0.00001 to 0.00005 |

The bitmaps round the positions of frames and ticks to steps of up to four pixels. Therefore we choose the axes of Figs. 4, 6 to 8, 12 and 14, within about four pixels of the ticks, for which the lines agree best. The captions of Figs. 9 to 11 state no normalization, so we also fit the zero and the scale of each panel. We drew the maps of Figs. 11(a, b) without a comparison.

**Sign of the out-of-plane component.** Fig. 9 shows two components of the mode function $u$, which is proportional to the electric field, at $q = 0.1$ (low) and $q = 7$ (high): $[u]_x$ along the wavevector $q$ and $[i u]_z$ across the slab. Without charges in the slab, $\partial_z [i u]_z = q [u]_x$ holds for them. Our mode functions satisfy it. In the published panels of $\mathrm{TM}_1$ and $\mathrm{RTM}_1$ at both $q$, and of $\mathrm{RTM}_2$ to $\mathrm{RTM}_5$ at high $q$, one component has the opposite sign, which corresponds to a wave in the opposite direction. The other panels agree, except that the component is too small at low $q$ to read its sign for $\mathrm{RTM}_2$ to $\mathrm{RTM}_5$. Our Fig. 9 has the published signs.

## Figures with interaction

**What Fig. 8(a) shows.** All nine lines obey $F_v = r S + U S^2$ with one function $S(r_{\mathrm{eff}})$ for each thickness, so that their minima lie at $-r^2 / 4U$. For the bulk,

$$
S = \frac{v \Lambda_c^3}{6 \pi^2} \coth \frac{\sqrt{r_{\mathrm{eff}}}}{2 T} , \qquad v = 10^{-3} ,
$$

agrees with the 253 published points within 0.28 pixels (root mean square of each line). The first factor is the number of wavevectors below the cutoff per unit cell, whose volume $v$ the paper does not state. The second one belongs to phonons that do not couple to light. For such phonons with $m$ polarizations, Appendix G gives another expression per unit cell,

$$
F_v = -T \ln Z_0 + \frac{m (r - r_{\mathrm{eff}})}{4 \sqrt{r_{\mathrm{eff}}}} S + \frac{m^2 U}{4 r_{\mathrm{eff}}} S^2 ,
$$

where $Z_0$ is the partition function without interaction.

Our Fig. 8 uses $r S + U S^2$ with the same $S$ for the bulk. For the slabs we multiply this $S$ by the ratio of the variances in the slab and in the bulk. Three questions remain open.

**1. Fluctuations in a slab.** The published lines give an $S$ that is much smaller in a slab than in the bulk. In the sum over the modes, the slab and the bulk have almost the same variance. The table gives the ratio of the slab to the bulk ([`variances.csv`](data/variances.csv)):

| $d$ | $r_{\mathrm{eff}}$ | $S$ in Fig. 8(a) | Exact weights | Weights $c$ of Eq. (G4) | Weights $\tilde c$ of Eq. (G6) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.34 | 1.03 | 0.99 | 1.25 |
| 1 | 9 | 0.32 | 1.01 | 0.98 | 1.22 |
| 3 | 1 | 0.65 | 1.01 | 1.00 | 1.23 |
| 3 | 9 | 0.60 | 1.00 | 0.99 | 1.20 |

For small $r_{\mathrm{eff}}$ each mode of the lower branch adds $T / r_{\mathrm{eff}}$, whatever surrounds the insulator. The sum then counts the modes below the cutoff, and their number per volume is nearly the same in a slab with $\Lambda_c d \gg 1$ as in the bulk. The slab with $d = 1$ has up to 3% more because of its two surface modes. We have not found the sum that gives the published ratios. [Curtis, Michael and Demler](https://arxiv.org/abs/2301.01884) discuss in Sec. IV how the result changes if the cutoff limits the number of modes instead of their wavevectors.

**2. Position of the transition.** $S$ grows as $1 / \sqrt{r_{\mathrm{eff}}}$ for small $r_{\mathrm{eff}}$, so $r_{\mathrm{eff}}^\ast$ reaches zero only for $r \to -\infty$. The published transitions at finite $r$ need another condition, which the paper does not state. We place the transition at $r_{\mathrm{eff}}^\ast = 0.172$, for which the bulk has its transition at the published $r = -165$ for $U = 1$. The positions of the published markers are whole numbers within 0.4 ([`boundaries.csv`](data/boundaries.csv)):

| | $d = 1$ | 2 | 3 | 4 | 5 | Bulk |
|---|---:|---:|---:|---:|---:|---:|
| Published, $U = 1$ | −56 | −89 | −108 | −124 | −134 | −165 |
| Published, $U = 2$ | −98 | −161 | −196 | −219 | −238 | −325 |
| Published, $U = 3$ | −140 | −208 | −255 | −291 | −317 | −460 |
| Ours, $U = 1$ | −171 | −168 | −167 | −166 | −166 | −165 |

If $F_v = r S + U S^2$, the transition lies at an $r$ proportional to $U$. From $U = 1$ to 3, the published $r / U$ changes by 7% in the bulk and by 17% to 22% in the slabs. The published transition at $d = 1$ moves from −56 to −33 when $\omega_p$ grows from 5 to 25, and ours by less than 0.3.

**3. Fig. 14.** Its lines are the frequencies of the softest mode for the values of $r_{\mathrm{eff}}^\ast$ in the second column, within 0.1 pixels (root mean square of each line, where one pixel is 0.002). At the stated $r = -45$, the lines of Fig. 8(a) and the sum over the modes give other values ([`softening.csv`](data/softening.csv)). Our figure uses the second column.

| $d$ | Fig. 14 | Fig. 8(a) | Sum over the modes |
|---:|---:|---:|---:|
| 1 | 0.1 | 0.27 | 4.06 |
| 2 | 0.4 | | 3.93 |
| 3 | 1.2 | 1.11 | 3.88 |
| 4 | 3.0 | | 3.86 |
| Bulk | 4.2 | 3.81 | 3.80 |

The lines of Fig. 8(a) have corners at a distance of 0.1 in $r_{\mathrm{eff}}$, and the five values of Fig. 14 are multiples of 0.1. The figures therefore probably come from a table with this spacing. The line for $d = 3$ and $r = -60$ is displaced by 0.09 in $r_{\mathrm{eff}}$ against that for $r = -40$, so the ratios that we read from Fig. 8(a) are uncertain by about 5% at $r_{\mathrm{eff}} = 1$ and by less at larger values.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2020_cavity_ferroelectric/) describes an earlier calculation.

- It estimates the fluctuations in the slab from the branches of the bulk at the wavevectors of standing waves, weighted by the share of the energy in the insulator. The dependence of its Figs. 3(c), 8 and 14 on $d$ and $\omega_p$ comes from these weights and not from the model.
- It fits the volume of the unit cell and gives minima of the free energy at $-r^2 / 16 U$.
- It compares single values that were read by eye.
