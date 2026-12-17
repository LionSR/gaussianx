# Trapped-Ion Spin–Holstein Models (arXiv:2108.13730v2)

<div class="bench-meta" markdown="1">
**Paper:** J. Knörzer, T. Shi, E. Demler, and J. I. Cirac, *Spin-Holstein models in trapped-ion systems*, [arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2).

**gaussianx modules:** `gaussianx.models.ions`, `gaussianx.gaussian.strings`, `gaussianx.gaussian.pfaffian`, `gaussianx.minimizers` · **Benchmark scripts:** [benchmarks/ions](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ions)
</div>

This benchmark reproduces the open 48-site trapped-ion spin–Holstein chain of Knörzer et al. (arXiv:2108.13730v2), where long-range dipolar $XY$ spin exchange couples to dispersive longitudinal phonon modes through a variational Lang–Firsov transformation $U_S = \exp(i\,p^T\lambda n)$ acting on Slater or paired Jordan–Wigner Gaussian states. Every Jordan–Wigner string transfer $\langle \sigma_i^+ \sigma_j^- \rangle$ and pairing correlation $\langle \sigma_i^- \sigma_j^- \rangle$ is evaluated directly by a single pivoted Parlett–Reid Pfaffian without dividing by $\langle P_{ij} \rangle$.

## Figures 1, S1, and S2 — Free phonon modes, dipolar exchange, and spin–phonon couplings

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Figs. 1, S1 &amp; S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. 1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)
[![Published 2108.13730v2 Fig. S1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs1.webp)
[![Published 2108.13730v2 Fig. S2](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs2.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Ions Free Modes](../../assets/benchmarks/knoerzer_2021_ions/repro_figs1_s1_s2_free.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_figs1_s1_s2_free.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:2108.13730v2 Figs. 1, S1, S2):** Fig. 1: Schematic illustration of trapped-ion chain setup (a), normal-mode frequencies $\Omega_n/\omega_z$ for different values of $\xi$ with fixed $\omega_z$ and varied $d_0$ (b), and coupling $g_{in}$ for $\xi = 0$ showing long-range spin–phonon interactions (c). Fig. S1: Scaling $J_{ij} \sim 1/|i-j|^3$ in the stiff limit for $N = 48$ and distance from central spin $i = 24$. Fig. S2: Coupling strength $g_{in}$ for $\xi = 3.0$ in the soft limit (left) and $\xi = -3.0$ in the stiff limit (right) for $N = 48$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the normal-mode spectrum $\Omega_n/\omega_z$ (Fig. 1(b)), diagnostic eigenvalues of $I + \beta L$, normalized transverse exchange decay $J(r)/J(1)$ from site 24 (Fig. S1), and real-space spin–phonon coupling matrices $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ (Fig. 1(c), Fig. S2) on a 48-site open chain across trap stiffness $\beta = 10^\xi$ ($\xi = -3, 0, 3$) with $\omega_z = 1$, $2m = 1$.
- **Agreement:** Eigenequation residuals stay below $4.55 \times 10^{-12}$, and $2m\,g\mathrm{diag}(\Omega)g^T = I$ holds identically. At transverse $\beta_\perp = 0.1, 0.01, 0.001$, $J(2)/J(1) = 0.211, 0.135, 0.126$ approaches the dipolar limit $1/8$.
- **Limits & errata:** gaussianx plots both S13 frequencies ($\max \Omega = 91.67$ at $\xi = 3$) and raw eigenvalues of $I + \beta L$ ($\max = 4201.6$ at $\xi = 3$) separately because the published Fig. 1(b) soft-branch scale near $4000$ is not accounted for by literal S13 frequencies.

</div>
</div>

## Figures 2, 3, and S3–S5 — Ground-state energies, textures, and structure factors

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Figs. S3–S5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730v2 Fig. S3](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs3.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs3.webp)
[![Published 2108.13730v2 Fig. S4](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs4.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs4.webp)
[![Published 2108.13730v2 Fig. S5](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs5.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figs5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Ions Ground States](../../assets/benchmarks/knoerzer_2021_ions/repro_figs2_3_s3_s5_ground.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_figs2_3_s3_s5_ground.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:2108.13730v2 Figs. S3–S5):** Fig. S3: Ground-state energies obtained with DMRG and NGS methods for (a) $\beta = -3.0$ (stiff) and (b) $\beta = 3.0$ (soft) at $N = 48$, $\omega_z/J = 1$. Fig. S4: Spin–phonon correlator $\Pi_{ij}$ (upper panels) and site-dependent density $\langle c_i^\dagger c_i \rangle$ (lower panels; gray dots: DMRG) at quarter filling $\nu = 1/4$ obtained with NGS for $(F_z, \nu_\beta = \log\beta)$: (a, e) $(1.6, 2.1)$ SC, (b, f) $(0.6, -2.1)$ CDW precursor, (c, g) $(1.2, -2.1)$ CDW, (d, h) $(1.5, -2.1)$ pCDW. Fig. S5: Structure factor $S(q)$ at $N = 48$, $\omega_z/J = 1$: (a) $\nu = 1/2, \beta = -2.4, F_z = 2.1$; (b) $\nu = 1/4, \beta = -2.1, F_z = 0.6$; (c) $\nu = 1/4, \beta = -2.1, F_z = 1.2$.

**gaussianx reproduction & limits:**

- **Setup:** The top row computes 48-site Slater and fixed-mean-number paired energies $E/(2N)$ at quarter filling ($\nu = 1/4$) vs coupling $F_z$ for stiff ($\xi = -3$) and soft ($\xi = 3$) chains overlaid against digitized published NGS and DMRG markers of Fig. S3, while the lower rows evaluate polaron matrices $\Pi_{ji}$ (Fig. S4(a–d)), site densities $\langle c_i^\dagger c_i \rangle$ (Fig. 3 / Fig. S4(e–h)), and density structure factors $S(q)/4$ (Fig. S5).
- **Agreement:** For the stiff chain ($\xi = -3$) at $F_z \ge 2.9$, the phase-separated Slater state matches published NGS within $0.001$ (one pixel). Three of four published DMRG phonon counts $(n_c, n_s)$ are matched at $(1.6, 2.1)$, $(0.6, -2.1)$, and $(1.5, -2.1)$. Phase-separation crossings at half filling ($\xi = 3$) occur at $F_z = 4.62$ ($N = 48$) and $2.68$ ($N = 96$) vs the quoted $4.5$ and $2.6$.
- **Limits & errata:** Published DMRG markers are digitized from the paper and were not recomputed. For the stiff chain at $F_z \le 2.8$, the polarized staggered Slater branch lies $0.008$–$0.018$ below published NGS and $0.005$–$0.008$ below published DMRG. For the soft chain ($\xi = 3$), fixed-mean-number paired states match the slope while sitting $0.027$–$0.038$ above published NGS, which remains unexplained. At $(1.2, -2.1)$, the state over-localizes ($n_c = 1.119$ vs $0.65$), and Fig. S5(a) converges to a uniform staggered wave while the published figure shows a three-peak domain-wall state. The 400-site scaling (Fig. S6) is omitted because independent all-interval Pfaffians scale as $O(N^5)$.

</div>
</div>
