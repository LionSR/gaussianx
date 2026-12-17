# 1+1D U(1) and SU(2) Lattice Gauge Theories (arXiv:1805.05190, 1811.04899)

<div class="bench-meta" markdown="1">
**Paper:** P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler & J. I. Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions*, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190](https://arxiv.org/abs/1805.05190); companion proceedings *Gaussian states for the variational study of (1+1)-dimensional lattice gauge models*, PoS LATTICE2018 (2018), [arXiv:1811.04899](https://arxiv.org/abs/1811.04899).

**gaussianx modules:** `gaussianx.operator.schwinger` (`Schwinger1D`, `SU2Gauge1D`), `gaussianx.transformations.gauge_1d`, `gaussianx.models.lgt` · **Benchmark scripts:** [benchmarks/lgt](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lgt)
</div>

In 1+1 dimensions with open boundary conditions, Gauss's law eliminates the gauge links in favor of long-range density-density and color-charge-color-charge interactions acting solely on staggered Kogut–Susskind fermions. gaussianx treats the $\mathrm{U}(1)$ Schwinger model with fermionic Gaussian states and the $\mathrm{SU}(2)$ theory with two external static charges via parity-decoupled non-Gaussian states across the four parity sectors $(s_1, s_2) \in \{\pm 1\}^2$. Ground states are computed with Riemannian Barzilai–Borwein descent using unitary Cayley retractions and positive-semidefinite Gauss-law electric kernels (`obc` and reflection-symmetric `neutral_sym`), while real-time string breaking is integrated with fourth-order Runge–Kutta dynamics and a division-free LU+SVD hybrid parity evaluator.

## Table I — SU(2) Interacting Vacuum Energies (N = 40, ε = 1)

All six $(m, g)$ vacuum rows of Table I in [arXiv:1805.05190](https://arxiv.org/abs/1805.05190) match the published four-digit Gaussian energies, with gaussianx converging $4\times 10^{-5}$ to $1.5\times 10^{-4}$ lower (residual $\le 1.8\times 10^{-6}$). Starting from general paired Gaussian states confirms that pairing amplitudes decay to $|F| < 10^{-9}$ in every row.

| Mass $m$ | Coupling $g$ | gaussianx Gaussian | Published Gaussian | Published MPS ($\chi = 200$) | gaussianx $\Delta$ vs MPS (%) | Published $\Delta$ (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 1.0 | `-64.255949` | `-64.2559` | `-64.2760` | 0.031 | 0.03 |
| 0.50 | 1.0 | `-51.957836` | `-51.9578` | `-52.0270` | 0.133 | 0.13 |
| 0.75 | 1.5 | `-54.664210` | `-54.6641` | `-54.7920` | 0.233 | 0.23 |
| 0.50 | 1.5 | `-48.245766` | `-48.2457` | `-48.4827` | 0.489 | 0.49 |
| 0.50 | 2.0 | `-43.993050` | `-43.9929` | `-44.4673` | 1.067 | 1.07 |
| 0.50 | 3.0 | `-36.113956` | `-36.1139` | `-36.8746` | 2.063 | 2.06 |

## Figure 1 — U(1) Schwinger Static Potential and Partial String Breaking

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/sala_2018_lgt/orig_fig1.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/sala_2018_lgt/repro_fig1_u1_potential.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig1_u1_potential.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 1):** Comparison between the static potential $V_Q(L)/g$ obtained from the Gaussian method and the MPS calculation from Buyens et al. (a) Deviation from the continuum analytical result for the massless case $m/g = 0$ (black solid line) for $x = 100$ (red solid line for the Gaussian ansatz and green crosses for the MPS) and $x = 400$ (blue solid line for the Gaussian ansatz and cyan asterisks for the MPS). (b) Static potential for the massive case with $Q/g = 1$ and $x = 100$ from the Gaussian ansatz (solid lines) and the MPS results (crosses). (c) Partial string breaking for noninteger values of $Q/g$ and $m/g = 1$, $x = 400$. Solid lines again represent the result from the Gaussian ansatz, crosses the MPS results from Buyens et al.

**gaussianx reproduction & limits:**

- **Setup:** The static potential $V_Q(L)/g$ is computed within fermionic Gaussian states at $N = 320$ ($x = 100$) and $N = 640$ ($x = 400$) in panel (a), $N = 220\text{–}300$ ($x = 100$, $m/g \in \{0.125, 0.25, 0.5, 0.75, 1, 2\}$) in panel (b), and $N = 200$ ($x = 100$, $Q/g \in \{1.75, 2.5, 3.25\}$) in panel (c).
- **Agreement:** Panel (a) reproduces the zero-crossing dips at $Lg = 5.10$ ($x = 100$, plateau $\Delta = 0.0442$ vs. printed $\approx 0.044$) and $Lg = 6.35$ ($x = 400$, plateau $\Delta = 0.0196$ vs. printed $\approx 0.022$). Panel (b) plateaus match at $1.1649, 1.3968, 1.8450, 2.3181, 2.7902, 4.7014$ (printed $\approx 1.16, 1.40, 1.85, 2.32, 2.79, 4.70$), and panel (c) endpoints match at $V(10.3)/g = 5.9039, 8.8365, 13.3970$ with $1, 2, 3$ screening kinks and residual slopes $\frac{1}{2}(Q_{\mathrm{rem}}/g)^2$.
- **Limits & errata:** MPS curves from the original figure are not recomputed. Matching the staggered sublattice convention requires odd separations $L/a$ with $+Q$ on an even 1-based site and $-Q$ on an odd 1-based site. The printed caption of Fig. 1(c) in arXiv:1805.05190 misstates $x = 400$; both Section III.A and arXiv:1811.04899 Fig. 1(b) confirm $x = 100$.

</div>
</div>

## Figure 2 — U(1) Real-Time Electric Flux Evolution: Static String

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/sala_2018_lgt/orig_fig2.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2 Static String](../../assets/benchmarks/sala_2018_lgt/repro_fig2_u1_static_string.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig2_u1_static_string.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 2):** Evolution of the electric flux distribution $\langle L_n \rangle$ for an initial static string of length $L/a = 19$ and $Q/g = 1$ imposed on top of the interacting vacuum. (a) The non-interacting case $m = g = 0$. (b) The appearance of string and anti-string configurations for $m = 0.1$, $g = 1$. (c) The strong coupling limit $m = 3$, $g = 3.5$.

**gaussianx reproduction & limits:**

- **Setup:** All three trajectories run at full system size $N = 100$, $\varepsilon = 1$, $L/a = 19$, $Q/g = 1$, and $t\varepsilon \in [0, 30]$, evolving the interacting vacuum under the static external charge Hamiltonian ($q_{40} = +1$, $q_{59} = -1$).
- **Agreement:** The evolution reproduces the frozen non-interacting background at $m = g = 0$, damped string/anti-string oscillations at $(m, g) = (0.1, 1)$, and persistent flux confinement at $(3, 3.5)$, with energy drift $\max|\Delta E| \le 3.3\times 10^{-4}$ across all runs.
- **Limits & errata:** Companion proceedings arXiv:1811.04899 Fig. 1(c) misprints the coupling as $g = 0.1$ (the plotted trajectory uses $g = 1$) and writes $g = g_0^2 a$ where the dimensionful relation is $g^2 = g_0^2 a$.

</div>
</div>

## Figure 3 — U(1) Real-Time Electric Flux Evolution: Free String and Schwinger Breaking

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/sala_2018_lgt/orig_fig3.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3 Free String](../../assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free_string.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free_string.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 3):** Evolution of the electric flux distribution $\langle L_n \rangle$ for an initial free string of length $L/a = 19$ and $Q/g = 1$; the columns correspond to $m = g = 0$ (first column), $m = 0.1$, $g = 1$ (second column), and $m = 3$, $g = 3.5$ (third column). Panels (a)–(c) show the evolution of a string imposed on top of the interacting vacuum, where no waves are coming from the boundaries. Panels (d)–(f) show the evolution of the string imposed on top of the bare vacuum, leading to waves propagating from the boundaries and destructively interfering with the propagating string. The parameter regime $m = g = 0$ used in panels (a) and (d) can be exactly solved with the Gaussian ansatz. Moreover, panels (b) and (e) show the Schwinger mechanism.

**gaussianx reproduction & limits:**

- **Setup:** All six free-string trajectories run at full system size $N = 100$, $\varepsilon = 1$, $L/a = 19$, $Q/g = 1$, and $t\varepsilon \in [0, 30]$, constructing the dynamical free string $\phi_{40}^\dagger \phi_{59}|\mathrm{GS}\rangle$ on the interacting vacuum (panels a–c) and bare vacuum (panels d–f) via exact rank-1 Slater projector updates.
- **Agreement:** The evolution reproduces light-cone propagation at $m = g = 0$, Schwinger string-breaking oscillations at $(0.1, 1)$, boundary wave interference in panels (d)–(e), and persistent flux confinement at $(3, 3.5)$. In Fig. 3(d), the peak electric flux reaches $\max_{n,t}|\langle L_n\rangle| = 1.3493$ at $t\varepsilon = 1.00$ against the printed $1.35$ near $t \approx 1$, with energy drift $\max|\Delta E| \le 3.3\times 10^{-4}$ across all runs.
- **Limits & errata:** No paper discrepancies affect Fig. 3; see Fig. 2 above for the companion arXiv:1811.04899 Fig. 1(c) coupling misprint.

</div>
</div>

## Figure 4 — SU(2) Static Potential, Color Flux, and Charge Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/sala_2018_lgt/orig_fig4.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/sala_2018_lgt/repro_fig4_su2_static.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig4_su2_static.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 4):** Comparison between the equilibrium properties of the $\mathrm{SU}(2)$ LGT from the non-Gaussian ansatz and the MPS simulations. The columns correspond to parameters $m = 1, g = 1$ (first column), $m = 0.5, g = 1$ (second column), and $m = 0.75, g = 1.5$ (third column). Panels (a)–(c) in the first row show the static potential $V_Q(L)/\varepsilon$. Additionally, in panel (a) we compare the results for different choices of $s_1$ and $s_2$ for the non-Gaussian ansatz and verify the result computing the expectation values for the parity operators $P_1$ and $P_2$ in the global ground state determined via a MPS simulation. Panels (d)–(f) show the color-electric flux profiles at various separations $L/a$ between the external charges yielding a string ground state. Analogously, panels (g)–(i) show the flux profiles for separations where the flux string is broken. Finally, panels (j)–(l) in the last row show the correlation function $C_2(L)$ between static charges in the ground state as a function of the distance.

**gaussianx reproduction & limits:**

- **Setup:** All twelve equilibrium panels are computed at $N = 40$, $\varepsilon = 1$, and $n_1 = 8$, retaining the positive-semidefinite Gauss-law kernel, the diagonal static self-energy $\frac{3g^2}{8}(K_{n_1 n_1} + K_{n_2 n_2})$, and exact operator evaluation of $i^{\mathcal{N}} P_y$ (verified to $< 10^{-12}$ against dense exact diagonalization at $N = 2, 3$).
- **Agreement:** Plateau potentials match at $V_{\mathrm{plat}} = 2.7609$ (printed $\approx 2.76$, sharp breaking at $L_c/a = 8$ with exact even/odd parity flip $s_1 = -1 \to +1$), $1.8630$ (printed $\approx 1.86$, smooth crossover over $L/a = 4\text{–}7$ with $C_2 = -0.4446, -0.3422, -0.0228$ at $L/a = 5, 6, 7$), and $2.4594$ (printed $\approx 2.46$, break at $L_c/a = 4$). Flux peaks agree quantitatively: $0.80$ and $0.202$ in (d, g), double-horn $0.625/0.555$ and $0.290$ in (e, h), and $0.585$ and $0.164/0.080$ in (f, i).
- **Limits & errata:** MPS reference points shown in the published panels are not recomputed; only the parity-decoupled non-Gaussian variational curves are plotted.

</div>
</div>

## Figure 5 — SU(2) Static–Dynamical Screening Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/sala_2018_lgt/orig_fig5.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/sala_2018_lgt/repro_fig5_su2_correlations.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig5_su2_correlations.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 5):** Correlation function $C_{\mathrm{dyn}}^{\alpha}(n_1, n)$ between the first static charge and dynamical fermions for $m = 1$, $g = 1$ and distances $L/a = 5$ (a) and $L/a = 23$ (b) between static charges.

**gaussianx reproduction & limits:**

- **Setup:** Static–dynamical correlations $C_{\mathrm{dyn}}^{\alpha}(n_1, n)$ are evaluated at $N = 40$, $m = 1$, $g = 1$, and $n_1 = 8$ across all three spin components $\alpha \in \{x, y, z\}$.
- **Agreement:** All three spin components agree to $\max|\Delta| \le 9.1\times 10^{-5}$, confirming $\mathrm{SU}(2)$ isotropy of the parity-decoupled variational state. At $L/a = 5$, the correlation peaks at $-0.008257$ at $n = 8$ (printed $\approx -8.3\times 10^{-3}$) and $+0.005205$ at $n = 13$; at $L/a = 23$, dynamical fermions form a localized screening meson with peak $-0.172108$ (printed $\approx -0.172$) and exact total singlet sum $\sum_{n,\alpha} C_{\mathrm{dyn}}^\alpha(n_1, n) = -0.750000$.
- **Limits & errata:** Finite-lattice $N = 40$ open boundary conditions match the published simulation geometry; $\mathrm{SU}(2)$ symmetry is not enforced explicitly by the parity-decoupled ansatz and holds numerically to $9.1\times 10^{-5}$.

</div>
</div>

## Figure 6 — SU(2) Real-Time Color-Flux String Breaking

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/sala_2018_lgt/orig_fig6.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6](../../assets/benchmarks/sala_2018_lgt/repro_fig6_su2_dynamics.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig6_su2_dynamics.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 6):** Evolution of a color-flux string for an initial spin-singlet state between the static charges. Panels (a)–(c) show the evolution of the flux profile, panels (d)–(f) the evolution of the correlation function $C_2(t)$. The different columns correspond to the parameters $m = 0.5$, $g = 1$, $L/a = 25$ (first column), $m = 0.75$, $g = 1.5$, $L/a = 25$ (second column) and $m = 0.75$, $g = 1.5$, $L/a = 15$ (third column).

**gaussianx reproduction & limits:**

- **Setup:** Real-time string breaking is integrated at full system size $N = 100$, $\varepsilon = 1$, and $t\varepsilon \in [0, 30]$ using fourth-order Runge–Kutta dynamics, the reflection-symmetric positive-semidefinite kernel `neutral_sym`, and the division-free LU+SVD hybrid parity path.
- **Agreement:** String-breaking times where $C_2(t)$ rises above $-0.1$ occur at $t_{\mathrm{SB}} = 5.30, 9.30, 2.90$ against the printed $\approx 5, 9, 3$. Panel (d) reproduces the revival dip at $t\varepsilon = 11.0$ to $C_2 = -0.130$ (printed $\approx -0.14$ at $t \approx 11$).
- **Limits & errata:** The `neutral_sym` kernel preserves exact spatial reflection symmetry across the string, while the division-free LU+SVD parity evaluator remains smooth across singular $\langle P_c \rangle = 0$ surfaces where direct Pfaffian division would fail.

</div>
</div>
