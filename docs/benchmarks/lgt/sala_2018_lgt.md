# String breaking in U(1) and SU(2) gauge theories { #11d-mathrmu1-and-mathrmsu2-lattice-gauge-theories-arxiv180505190-181104899 }

<!-- illustration: gauge -->

On an open chain, Gauss’s law determines the electric field from the charges and the field at one end. The solver replaces the gauge links with long-range interactions between charges.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Sala et al. (2018) · Methods and code</summary>

**Paper:** P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler & J. I. Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions*, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190](https://arxiv.org/abs/1805.05190); companion proceedings *Gaussian states for the variational study of (1+1)-dimensional lattice gauge models*, PoS LATTICE2018 (2018), [arXiv:1811.04899](https://arxiv.org/abs/1811.04899).

**gaussianx modules:** `gaussianx.operator.schwinger` (`Schwinger1D`, `SU2Gauge1D`), `gaussianx.transformations.gauge_1d`, `gaussianx.models.lgt` · **Benchmark scripts:** [benchmarks/lgt](https://github.com/LionSR/gaussianx/tree/main/benchmarks/lgt)

In 1+1 dimensions, the interactions act on the densities or color charges of staggered Kogut–Susskind fermions. We use fermionic Gaussian states for the $\mathrm{U}(1)$ Schwinger model. For $\mathrm{SU}(2)$ with two static external charges, we use parity-decoupled non-Gaussian states in all four sectors $(s_1, s_2) \in \{\pm 1\}^2$.

Ground-state optimization uses Riemannian Barzilai–Borwein descent with unitary Cayley retractions. The Gauss-law kernels (`obc` and reflection-symmetric `neutral_sym`) are positive semidefinite. For real-time string breaking, we use fourth-order Runge–Kutta integration and a division-free hybrid LU and SVD calculation of the parities.

**Compute:** Single CPU workstation (float64) · ~34 min end-to-end: ~14 min $\mathrm{U}(1)$ Schwinger (static up to $N = 640$; 9 $N = 100$ quenches in 356.1 s), 497.7 s (~8.3 min) $\mathrm{SU}(2)$ static (3.5 s Table I at $N = 40$), and 691.0 s (~11.5 min) $\mathrm{SU}(2)$ Fig. 6 dynamics ($N = 100, t \in [0, 30]$; ~2.9 ms/gradient).

</details>

</div>

## Coverage Ledger

### arXiv:1805.05190 (Phys. Rev. D 98, 034505) — 6/6 numerical figures, 1/1 table

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Table I | Numerical ($\mathrm{SU}(2)$ vacuum energies) | Reproduced (6/6 rows) | [Table I](#table-i-mathrmsu2-interacting-vacuum-energies-n-40-varepsilon-1) |
| Fig. 1(a–c) | Numerical ($\mathrm{U}(1)$ static potential & partial breaking) | Compared | [Figure 1](#figure-1-mathrmu1-schwinger-static-potential-and-partial-string-breaking) |
| Fig. 2(a–c) | Numerical ($\mathrm{U}(1)$ static-string dynamics) | Compared | [Figure 2](#figure-2-mathrmu1-real-time-evolution-of-a-static-electric-flux-string) |
| Fig. 3(a–f) | Numerical ($\mathrm{U}(1)$ free-string dynamics) | Compared | [Figure 3](#figure-3-mathrmu1-real-time-evolution-of-a-free-electric-flux-string) |
| Fig. 4(a–l) | Numerical ($\mathrm{SU}(2)$ static potential, flux, $C_2$) | Compared | [Figure 4](#figure-4-mathrmsu2-static-potential-color-flux-and-charge-correlations) |
| Fig. 5(a, b) | Numerical ($\mathrm{SU}(2)$ static–dynamical correlations) | Compared | [Figure 5](#figure-5-mathrmsu2-staticdynamical-screening-correlations) |
| Fig. 6(a–f) | Numerical ($\mathrm{SU}(2)$ real-time string breaking) | Compared | [Figure 6](#figure-6-mathrmsu2-real-time-color-flux-string-breaking) |

### arXiv:1811.04899 (PoS LATTICE2018) — 2/2 numerical figures, 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–d) | Numerical ($\mathrm{U}(1)$ static potential & free-string dynamics) | Compared | [arXiv:1811.04899 Figure 1](#arxiv181104899-figure-1-mathrmu1-static-potential-partial-breaking-and-flux-dynamics) |
| Fig. 2(a, c, d) | Numerical ($\mathrm{SU}(2)$ static potential & real-time breaking) | Compared | [arXiv:1811.04899 Figure 2](#arxiv181104899-figure-2-mathrmsu2-static-potential-and-real-time-string-breaking) |

## Table I — $\mathrm{SU}(2)$ Interacting Vacuum Energies ($N = 40$, $\varepsilon = 1$)

All six $(m, g)$ vacuum rows of Table I in [arXiv:1805.05190](https://arxiv.org/abs/1805.05190) match the published four-digit Gaussian energies. `gaussianx` converges $4\times 10^{-5}$ to $1.5\times 10^{-4}$ lower (residual $\le 1.8\times 10^{-6}$). Starting from general paired Gaussian states confirms that pairing amplitudes decay to $|F| < 10^{-9}$ in every row.

| Mass $m$ | Coupling $g$ | gaussianx Gaussian | Published Gaussian | Published MPS ($\chi = 200$) | gaussianx $\Delta$ vs MPS (%) | Published $\Delta$ (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 1.0 | `-64.255949` | `-64.2559` | `-64.2760` | 0.031 | 0.03 |
| 0.50 | 1.0 | `-51.957836` | `-51.9578` | `-52.0270` | 0.133 | 0.13 |
| 0.75 | 1.5 | `-54.664210` | `-54.6641` | `-54.7920` | 0.233 | 0.23 |
| 0.50 | 1.5 | `-48.245766` | `-48.2457` | `-48.4827` | 0.489 | 0.49 |
| 0.50 | 2.0 | `-43.993050` | `-43.9929` | `-44.4673` | 1.067 | 1.07 |
| 0.50 | 3.0 | `-36.113956` | `-36.1139` | `-36.8746` | 2.063 | 2.06 |

## Figure 1 — $\mathrm{U}(1)$ Schwinger Static Potential and Partial String Breaking

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/sala_2018_lgt/orig_fig1.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · Gaussian potential · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/sala_2018_lgt/repro_fig1_u1_potential.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig1_u1_potential.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 1):** Comparison between the static potential $V_Q(L)/g$ obtained from the Gaussian method and the MPS calculation from Buyens et al. (a) Deviation from the continuum analytical result for the massless case $m/g = 0$ (black solid line) for $x = 100$ (red solid line for the Gaussian ansatz and green crosses for the MPS) and $x = 400$ (blue solid line for the Gaussian ansatz and cyan asterisks for the MPS). (b) Static potential for the massive case with $Q/g = 1$ and $x = 100$ from the Gaussian ansatz (solid lines) and the MPS results (crosses). (c) Partial string breaking for noninteger values of $Q/g$ and $m/g = 1$, $x = 400$. Solid lines again represent the result from the Gaussian ansatz, crosses the MPS results from Buyens et al.

**gaussianx reproduction & limits:** We compute the static potential $V_Q(L)/g$ with fermionic Gaussian states. Panel (a) uses $N = 320$ ($x = 100$) and $N = 640$ ($x = 400$). Panel (b) uses $N = 220\text{–}300$ at $x = 100$ for $m/g \in \{0.125, 0.25, 0.5, 0.75, 1, 2\}$. Panel (c) uses $N = 200$ at $x = 100$ for $Q/g \in \{1.75, 2.5, 3.25\}$. Panel (a) reproduces the zero-crossing dip at $Lg = 5.10$ ($x = 100$, plateau $\Delta = 0.0442$ vs printed $\approx 0.044$). For $x = 400$, it matches the dip at $Lg = 6.35$ (plateau $\Delta = 0.0196$ vs printed $\approx 0.022$). In panel (b), the plateaus match at $1.1649, 1.3968, 1.8450, 2.3181, 2.7902, 4.7014$ (printed $\approx 1.16, 1.40, 1.85, 2.32, 2.79, 4.70$). In panel (c), the endpoints match at $V(10.3)/g = 5.9039, 8.8365, 13.3970$. The curves have $1, 2, 3$ screening kinks and residual slopes $\frac{1}{2}(Q_{\mathrm{rem}}/g)^2$. We did not recompute the published MPS curves. The printed Fig. 1(c) caption of arXiv:1805.05190 misstates $x = 400$; Section III.A and arXiv:1811.04899 Fig. 1(b) confirm $x = 100$. The sublattice convention requires odd separations $L/a$, with $+Q$ on an even 1-based site and $-Q$ on an odd 1-based site.

</div>
</div>

## Figure 2 — $\mathrm{U}(1)$ Real-Time Evolution of a Static Electric-Flux String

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

[![gaussianx Fig. 2](../../assets/benchmarks/sala_2018_lgt/repro_fig2_u1_static.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig2_u1_static.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 2):** Evolution of the electric flux distribution $\langle L_n \rangle$ for an initial static string of length $L/a = 19$ and $Q/g = 1$ imposed on top of the interacting vacuum. (a) The non-interacting case $m = g = 0$. (b) The appearance of string and anti-string configurations for $m = 0.1$, $g = 1$. (c) The strong coupling limit $m = 3$, $g = 3.5$.

**gaussianx reproduction & limits:** We evolve the full system ($N = 100$, $\varepsilon = 1$, $L/a = 19$, $Q/g = 1$) over $t\varepsilon \in [0, 30]$. Static external charges sit on sites $n_1 = 40$ and $n_2 = 59$ above the interacting vacuum. Panel (a) reproduces the stationary flux profile at $m = g = 0$. Panel (b) captures damped string/anti-string Schwinger oscillations at $m = 0.1, g = 1$. Panel (c) shows persistent confinement at $m = 3, g = 3.5$. Across all runs, energy drift stays within $\max|\Delta E| \le 3.3\times 10^{-4}$.

</div>
</div>

## Figure 3 — $\mathrm{U}(1)$ Real-Time Evolution of a Free Electric-Flux String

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

[![gaussianx Fig. 3](../../assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 3):** Evolution of the electric flux distribution $\langle L_n \rangle$ for an initial free string of length $L/a = 19$ and $Q/g = 1$; the columns correspond to $m = g = 0$ (first column), $m = 0.1$, $g = 1$ (second column), and $m = 3$, $g = 3.5$ (third column). Panels (a)–(c) show the evolution of a string imposed on top of the interacting vacuum, where no waves are coming from the boundaries. Panels (d)–(f) show the evolution of the string imposed on top of the bare vacuum, leading to waves propagating from the boundaries and destructively interfering with the propagating string. The parameter regime $m = g = 0$ used in panels (a) and (d) can be exactly solved with the Gaussian ansatz. Moreover, panels (b) and (e) show the Schwinger mechanism.

**gaussianx reproduction & limits:** All six runs use full size $N = 100$, $\varepsilon = 1$, $L/a = 19$, $Q/g = 1$, and $t\varepsilon \in [0, 30]$. Exact rank-1 Slater projector updates build the dynamical free string $\phi_{40}^\dagger \phi_{59}|\mathrm{GS}\rangle$. The evolution reproduces light-cone propagation at $m = g = 0$ (a, d) and damped string-breaking Schwinger oscillations at $(0.1, 1)$ (b, e). It also reproduces persistent flux confinement at $(3, 3.5)$ (c, f). In Fig. 3(d), the peak electric flux reaches $\max_{n,t}|\langle L_n\rangle| = 1.3493$ at $t\varepsilon = 1.00$ (printed $1.35$ near $t \approx 1$). Energy drift stays below $\max|\Delta E| \le 3.3\times 10^{-4}$ across all six runs. Note that arXiv:1811.04899 Fig. 1(c) misprints $g = 0.1$ for $g = 1$, and prints $g = g_0^2 a$ instead of $g^2 = g_0^2 a$.

</div>
</div>

## Figure 4 — $\mathrm{SU}(2)$ Static Potential, Color Flux, and Charge Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1805.05190 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/sala_2018_lgt/orig_fig4.webp)](../../assets/benchmarks/sala_2018_lgt/orig_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · Gaussian correlations · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/sala_2018_lgt/repro_fig4_su2_static.webp)](../../assets/benchmarks/sala_2018_lgt/repro_fig4_su2_static.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1805.05190 Fig. 4):** Comparison between the equilibrium properties of the $\mathrm{SU}(2)$ LGT from the non-Gaussian ansatz and the MPS simulations. The columns correspond to parameters $m = 1, g = 1$ (first column), $m = 0.5, g = 1$ (second column), and $m = 0.75, g = 1.5$ (third column). Panels (a)–(c) in the first row show the static potential $V_Q(L)/\varepsilon$. Additionally, in panel (a) we compare the results for different choices of $s_1$ and $s_2$ for the non-Gaussian ansatz and verify the result computing the expectation values for the parity operators $P_1$ and $P_2$ in the global ground state determined via a MPS simulation. Panels (d)–(f) show the color-electric flux profiles at various separations $L/a$ between the external charges yielding a string ground state. Analogously, panels (g)–(i) show the flux profiles for separations where the flux string is broken. Finally, panels (j)–(l) in the last row show the correlation function $C_2(L)$ between static charges in the ground state as a function of the distance.

**gaussianx reproduction & limits:** We compute all 12 equilibrium panels at $N = 40$, $\varepsilon = 1$, and $n_1 = 8$. The solver keeps the positive-semidefinite Gauss-law kernel and the diagonal static self-energy $\frac{3g^2}{8}(K_{n_1 n_1} + K_{n_2 n_2})$. It evaluates $i^{\mathcal{N}} P_y$ exactly, verified to $< 10^{-12}$ against dense exact diagonalization at $N = 2, 3$. In column 1, the plateau reaches $V_{\mathrm{plat}} = 2.7609$ (printed $\approx 2.76$). String breaking is sharp at $L_c/a = 8$, with an exact even/odd parity flip $s_1 = -1 \to +1$. In column 2, $V_{\mathrm{plat}} = 1.8630$ (printed $\approx 1.86$). The crossover is smooth over $L/a = 4\text{–}7$, with $C_2 = -0.4446, -0.3422, -0.0228$ at $L/a = 5, 6, 7$. In column 3, $V_{\mathrm{plat}} = 2.4594$ (printed $\approx 2.46$) and the string breaks at $L_c/a = 4$. Flux peaks match in (d, g) ($0.80, 0.202$), in (e, h) (double-horn $0.625/0.555$ and $0.290$), and in (f, i) ($0.585$ and $0.164/0.080$). We did not recompute the published MPS reference points.

</div>
</div>

## Figure 5 — $\mathrm{SU}(2)$ Static–Dynamical Screening Correlations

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

**gaussianx reproduction & limits:** We evaluate the correlation at $N = 40$, $m = 1$, $g = 1$, and $n_1 = 8$ for $\alpha \in \{x, y, z\}$. All three spin components agree within $\max|\Delta| \le 9.1\times 10^{-5}$. This verifies $\mathrm{SU}(2)$ isotropy of the parity-decoupled variational state. At $L/a = 5$, the correlation peaks at $-0.008257$ ($n = 8$; printed $\approx -8.3\times 10^{-3}$) and $+0.005205$ ($n = 13$). At $L/a = 23$, dynamical fermions form a localized screening meson with peak $-0.172108$ (printed $\approx -0.172$). Its total singlet sum is exact: $\sum_{n,\alpha} C_{\mathrm{dyn}}^\alpha(n_1, n) = -0.750000$.

</div>
</div>

## Figure 6 — $\mathrm{SU}(2)$ Real-Time Color-Flux String Breaking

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

**gaussianx reproduction & limits:** We integrate the full system ($N = 100$, $\varepsilon = 1$) over $t\varepsilon \in [0, 30]$ using the reflection-symmetric positive-semidefinite kernel `neutral_sym`. This kernel keeps exact spatial reflection symmetry across the string. Meanwhile, the division-free LU+SVD parity path stays smooth across singular $\langle P_c \rangle = 0$ surfaces. String-breaking times (where $C_2(t)$ rises above $-0.1$) are $t_{\mathrm{SB}} = 5.30, 9.30, 2.90$ (printed $\approx 5, 9, 3$). Panel (d) also reproduces the revival dip to $C_2 = -0.130$ at $t\varepsilon = 11.0$ (printed $\approx -0.14$ at $t \approx 11$).

</div>
</div>

## arXiv:1811.04899 Figure 1 — $\mathrm{U}(1)$ Static Potential, Partial Breaking, and Flux Dynamics

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04899 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1811.04899 Fig. 1](../../assets/benchmarks/sala_2018_lgt/orig_1811_fig1.webp)](../../assets/benchmarks/sala_2018_lgt/orig_1811_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · Gaussian calculation · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1811.04899 Fig. 1](../../assets/benchmarks/sala_2018_lgt/repro_1811_fig1.webp)](../../assets/benchmarks/sala_2018_lgt/repro_1811_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04899 Fig. 1):** (a) Static potential for integer external charges $q/g = 1$, $1/(ag_0)^2 = 100$ and various masses. (b) Static potential for various noninteger external charges $1/(ag_0)^2 = 100$ and $m/g = 1$. The solid lines represent the results from our variational ansatz, the black crosses the results from the MPS calculation from Ref. [18]. (c) Evolution of the electric flux distribution $\langle L_n \rangle$ for a string of length $L/a = 19$ imposed on top of the interacting vacuum with $Q/g = 1$, $m = 0.1$ and $g = 0.1$. (d) Same evolution as in (c), but with the string imposed on the strong-coupling vacuum.

**gaussianx reproduction & limits:** The script `benchmarks/lgt/reproduce_1811.py` reproduces this 4-panel layout. Panel (a) plots the massive $\mathrm{U}(1)$ static potential ($x = 100$, $m/g \in \{0.125, 0.25, 0.5, 0.75, 1, 2\}$). Panel (b) plots partial string breaking ($x = 100$, $m/g = 1$, $q/g \in \{1.75, 2.5, 3.25\}$). Panels (c) and (d) run $N = 100$ free-string dynamics ($L/a = 19$, $Q/g = 1$, $m = 0.1$, $g = 1$) on the interacting and bare strong-coupling vacua. Plateaus, screening kinks, Schwinger oscillation periods, and boundary-wave interference patterns match the published panels. We did not recompute the MPS reference crosses from Buyens et al.

!!! danger "Published Erratum"
    The printed caption of arXiv:1811.04899 Fig. 1(c) states $g = 0.1$. The text also writes $g = g_0^2 a$ instead of $g^2 = g_0^2 a$. The plotted panels (c) and (d) actually use $m = 0.1, g = 1$, identical to arXiv:1805.05190 Fig. 3(b, e). `gaussianx` plots $m = 0.1, g = 1$.

</div>
</div>

## arXiv:1811.04899 Figure 2 — $\mathrm{SU}(2)$ Static Potential and Real-Time String Breaking

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04899 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1811.04899 Fig. 2](../../assets/benchmarks/sala_2018_lgt/orig_1811_fig2.webp)](../../assets/benchmarks/sala_2018_lgt/orig_1811_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · Gaussian calculation · published MPS reference</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1811.04899 Fig. 2](../../assets/benchmarks/sala_2018_lgt/repro_1811_fig2.webp)](../../assets/benchmarks/sala_2018_lgt/repro_1811_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04899 Fig. 2):** (a) Static potential for $\varepsilon = 1$, $m = 0.5$, $g = 1$ in the sectors $s_1 = s_2 = -1$ (blue asterisks) and $-s_1 = s_2 = -1$ (red triangles) as well as the MPS results (black circles). The right $y$-axis shows the expectation values for $s_1$ (green squares) and $s_2$ (magenta crosses) computed from the MPS ground state. Inset: Correlation function for the global ground state. (c) Spatially resolved color-flux profile as a function of time for a string between static external charges with length $L/a = 25$ and $m = 0.75$, $g = 1.5$. (d) Corresponding correlation function between the external charges.

**gaussianx reproduction & limits:** `benchmarks/lgt/reproduce_1811.py` reproduces this layout. Panel (a) matches the $N = 40$ static potential ($V_{\mathrm{plat}} = 2.7609$, sharp breaking at $L_c/a = 8$). For $L/a \ge 8$, it reproduces the exact even/odd parity-sector alternation of $s_1 \in \{\pm 1\}$ using the variational ground-state sector signs. In the inset, $C_2(L)$ jumps from $-0.6722$ ($L/a = 7$) to $-0.00022$ ($L/a = 8$). Panels (c) and (d) reproduce color-flux string breaking at $N = 100$, $m = 0.75$, $g = 1.5$, and $L/a = 25$ ($t_{\mathrm{SB}} = 9.30$ vs. printed $\approx 9$). We did not recompute the MPS reference circles.

!!! danger "Published Erratum"
    The printed caption of arXiv:1811.04899 Fig. 2(a) misprints $m = 0.5, g = 1$. The figure also omits label `(b)` and jumps from `(a)` directly to `(c)` and `(d)`. Panel (a) actually matches $m = 1, g = 1$ (arXiv:1805.05190 Fig. 4(a, j)). Its plateau sits at $V_q/\varepsilon \approx 2.76$ with sharp breaking at $L/a = 8$, a discontinuous $C_2(L)$ inset jump, and alternating $s_1$ signs. By contrast, $m = 0.5, g = 1$ has a lower plateau ($1.863$) and a smooth crossover over $L/a = 4\text{--}7$. `gaussianx` plots the matching $m = 1, g = 1$ dataset in panel (a).

</div>
</div>
