# Trapped-Ion Spin–Holstein Models (arXiv:2108.13730v2)

<div class="bench-meta" markdown="1">
**Paper:** J. Knörzer, T. Shi, E. Demler, and J. I. Cirac, *Spin-Holstein models in trapped-ion systems*, [arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2).

**gaussianx modules:** `gaussianx.models.ions`, `gaussianx.gaussian.strings`, `gaussianx.gaussian.pfaffian`, `gaussianx.minimizers` · **Benchmark scripts:** [benchmarks/ions](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ions)
</div>

This benchmark reproduces the open 48-site trapped-ion spin–Holstein chain of Knörzer et al. (arXiv:2108.13730v2), where long-range dipolar $XY$ spin exchange couples to dispersive longitudinal phonon modes through a variational Lang–Firsov transformation $U_S = \exp(i\,p^T\lambda n)$ acting on Slater or paired Jordan–Wigner Gaussian states. Every Jordan–Wigner string transfer $\langle \sigma_i^+ \sigma_j^- \rangle$ and pairing correlation $\langle \sigma_i^- \sigma_j^- \rangle$ is evaluated directly by a single pivoted Parlett–Reid Pfaffian without dividing by $\langle P_{ij} \rangle$.

## Figure 1 — Longitudinal phonon spectrum and spin–phonon couplings

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. 1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. 1](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig1_modes.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig1_modes.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. 1):** Schematic illustration of trapped-ion chain setup (a), normal-mode frequencies $\Omega_n/\omega_z$ for different values of $\xi$ with fixed $\omega_z$ and varied $d_0$ (b), and coupling $g_{in}$ for $\xi = 0$ showing long-range spin–phonon interactions (c).

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the longitudinal normal-mode spectrum $\Omega_n/\omega_z$ (panel a, Eq. S13), diagnostic eigenvalues of $I + \beta L$ (panel b), and the real-space spin–phonon coupling matrix $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ at $\xi = 0$ (panel c) on a 48-site open chain across trap stiffness $\beta = 10^\xi$ ($\xi = -3, 0, 3$) with $\omega_z = 1$, $2m = 1$.
- **Agreement:** Eigenequation residuals stay below $4.55 \times 10^{-12}$, and $2m\,g\,\mathrm{diag}(\Omega)\,g^T = I$ holds identically.
- **Limits & errata:** gaussianx plots both S13 frequencies ($\max \Omega = 91.67$ at $\xi = 3$) and raw eigenvalues of $I + \beta L$ ($\max = 4201.6$ at $\xi = 3$) separately because the published Fig. 1(b) soft-branch scale near $4000$ is not accounted for by literal S13 frequencies. The schematic diagram Fig. 1(a) is not redrawn.

</div>
</div>

## Figure S1 — Dipolar transverse spin-exchange decay

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. S1](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs1_exchange.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs1_exchange.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S1):** Scaling $J_{ij} \sim 1/|i-j|^3$ in the stiff limit for $N = 48$ and distance from central spin $i = 24$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates the normalized transverse spin-exchange profile $J(r)/J(1)$ measured from central site $i = 24$ on the 48-site open chain across $\beta_\perp = 0.1, 0.01, 0.001$ (solid curves) and the $2\beta_\perp$ stiffness convention (dashed curves), overlaid against the asymptotic dipolar law $r^{-3}$.
- **Agreement:** At transverse $\beta_\perp = 0.1, 0.01, 0.001$, $J(2)/J(1) = 0.211, 0.135, 0.126$ approaches the dipolar limit $1/8$, and the entire decay profile collapses onto $1/|i-j|^3$ in the stiff limit.
- **Limits & errata:** Both transverse stiffness coefficient conventions ($\beta_\perp$ and $2\beta_\perp$) are shown together to document the small-$\beta_\perp$ crossover cleanly.

</div>
</div>

## Figure S2 — Spin–phonon coupling matrices in soft and stiff limits

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S2](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs2.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. S2](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs2_coupling.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs2_coupling.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S2):** Coupling strength $g_{in}$ for $\xi = 3.0$ in the soft limit (left) and $\xi = -3.0$ in the stiff limit (right) for $N = 48$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the full $48 \times 48$ spin–phonon coupling matrix $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ in the soft limit $\xi = 3.0$ (panel a) and stiff limit $\xi = -3.0$ (panel b) with $\omega_z = 1$, $2m = 1$.
- **Agreement:** Both matrices match the published spatial-mode standing-wave interference patterns and amplitude scales, with the uniform center-of-mass mode ($n = 1$) dominating the soft limit ($\xi = 3.0$) and near-uniform mode weights across all $n$ in the stiff limit ($\xi = -3.0$), while satisfying $2m\,g\,\mathrm{diag}(\Omega)\,g^T = I$ to machine precision.
- **Limits & errata:** Individual eigenvector signs carry an arbitrary $\pm 1$ gauge per normal mode $n$.

</div>
</div>

## Figure S3 — Quarter-filling ground-state energies vs. spin–phonon coupling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S3](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs3.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. S3](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs3_energies.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs3_energies.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S3):** Ground-state energies obtained with DMRG and NGS methods for (a) $\beta = -3.0$ (stiff) and (b) $\beta = 3.0$ (soft) at $N = 48$, $\omega_z/J = 1$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes 48-site Slater and fixed-mean-number paired variational energies $E/(2N)$ at quarter filling ($\nu = 1/4$) vs coupling $F_z$ for stiff ($\xi = -3$, panel a) and soft ($\xi = 3$, panel b) chains, overlaid against digitized published NGS and DMRG markers of Fig. S3.
- **Agreement:** For the stiff chain ($\xi = -3$) at $F_z \ge 2.9$, the phase-separated Slater state matches published NGS within $0.001$ (one pixel). Half-filling phase-separation crossings at $\xi = 3$ occur at $F_z = 4.62$ ($N = 48$) and $2.68$ ($N = 96$) vs the quoted $4.5$ and $2.6$.
- **Limits & errata:** Published DMRG markers are digitized from the paper and were not recomputed. For the stiff chain at $F_z \le 2.8$, the polarized staggered Slater branch lies $0.008$–$0.018$ below published NGS and $0.005$–$0.008$ below published DMRG. For the soft chain ($\xi = 3$), fixed-mean-number paired states match the slope while sitting $0.027$–$0.038$ above published NGS, which remains unexplained. The 400-site scaling (Fig. S6) is omitted because independent all-interval Pfaffians scale as $O(N^5)$.

</div>
</div>

## Figure S4 (and Fig. 3) — Spin–phonon correlators and site-resolved densities

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S4](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs4.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. S4](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs4_textures.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs4_textures.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S4):** Spin–phonon correlator $\Pi_{ij}$ (upper panels) and site-dependent density $\langle c_i^\dagger c_i \rangle$ (lower panels; gray dots: DMRG) at quarter filling $\nu = 1/4$ obtained with NGS for $(F_z, \nu_\beta = \log\beta)$: (a, e) $(1.6, 2.1)$ SC, (b, f) $(0.6, -2.1)$ CDW precursor, (c, g) $(1.2, -2.1)$ CDW, (d, h) $(1.5, -2.1)$ pCDW.

**gaussianx reproduction & limits:**

- **Setup:** At quarter filling ($\nu = 1/4$, $N = 48$), gaussianx evaluates the real-space polaron correlator matrix $\Pi_{ji}$ (top row) and site-resolved fermion density $\langle c_i^\dagger c_i \rangle$ for both Slater and fixed-mean-number paired states (bottom row) across all four published regimes: SC $(1.6, 2.1)$, CDW precursor $(0.6, -2.1)$, CDW $(1.2, -2.1)$, and pCDW $(1.5, -2.1)$.
- **Agreement:** Three of four published DMRG phonon counts $(n_c, n_s)$ are matched at $(1.6, 2.1)$, $(0.6, -2.1)$, and $(1.5, -2.1)$, reproducing the uniform superconducting density, Friedel CDW-precursor oscillations, and phase-separated staggered pCDW domain.
- **Limits & errata:** At $(1.2, -2.1)$, the variational state over-localizes ($n_c = 1.119$ vs $0.65$), producing a localized defect spike in $\Pi_{ji}$ and $\langle c_i^\dagger c_i \rangle$.

</div>
</div>

## Figure S5 — Density structure factors

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S5](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs5.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730v2 Fig. S5](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs5_structure.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figs5_structure.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S5):** Structure factor $S(q)$ at $N = 48$, $\omega_z/J = 1$: (a) $\nu = 1/2, \beta = -2.4, F_z = 2.1$; (b) $\nu = 1/4, \beta = -2.1, F_z = 0.6$; (c) $\nu = 1/4, \beta = -2.1, F_z = 1.2$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates the density structure factor $S(q)/4 = (1/N)\sum_{ij}\langle n_i n_j \rangle \cos q(i - j)$ on the 48-site chain at the three published parameter points: (a) half filling $\nu = 1/2$, $\xi = -2.4$, $F_z = 2.1$; (b) quarter filling $\nu = 1/4$, $\xi = -2.1$, $F_z = 0.6$; and (c) quarter filling $\nu = 1/4$, $\xi = -2.1$, $F_z = 1.2$.
- **Agreement:** Panels (b) and (c) reproduce the twin $q = \pi/2, 3\pi/2$ CDW-precursor cusps and sharp quarter-filling CDW peaks alongside the secondary $q = \pi$ harmonic.
- **Limits & errata:** In Fig. S5(a), gaussianx converges to a uniform staggered wave with a single sharp peak at $q = \pi$, whereas the published figure shows a three-peak domain-wall state.

</div>
</div>
