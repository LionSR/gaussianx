# Trapped-Ion Spin–Holstein Models (arXiv:2108.13730v2)

<div class="bench-meta" markdown="1">
**Paper:** J. Knörzer, T. Shi, E. Demler, and J. I. Cirac, *Spin-Holstein models in trapped-ion systems*, [arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2).

**VarGaussX modules:** `vargaussx.models.ions`, `vargaussx.gaussian.strings`, `vargaussx.gaussian.pfaffian`, `vargaussx.minimizers` · **Benchmark scripts:** [benchmarks/ions](https://github.com/LionSR/VarGaussX/tree/main/benchmarks/ions)
</div>

This benchmark reproduces the open 48-site trapped-ion spin–Holstein chain of Knörzer et al. (arXiv:2108.13730v2), where long-range dipolar $XY$ spin exchange couples to dispersive longitudinal phonon modes through a variational Lang–Firsov transformation $U_S = \exp(i\,p^T\lambda n)$ acting on Slater or paired Jordan–Wigner Gaussian states. Every Jordan–Wigner string transfer $\langle \sigma_i^+ \sigma_j^- \rangle$ and pairing correlation $\langle \sigma_i^- \sigma_j^- \rangle$ is evaluated directly by a single pivoted Parlett–Reid Pfaffian without dividing by $\langle P_{ij} \rangle$. The original arXiv PDF and source figures of arXiv:2108.13730v2 are external to this workspace, so the VarGaussX figures are displayed in single-pane layout with digitized published curves overlaid directly where available.

## Figures 1, S1, and S2 — Free phonon modes, dipolar exchange, and spin–phonon couplings

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">VarGaussX — Reproduced (external paper PDF: arXiv:2108.13730v2 Figs. 1, S1–S2)</div>
<div class="fig-pane-canvas" markdown="1">

[![VarGaussX Ions Free Modes](../../assets/benchmarks/knoerzer_2021_ions/repro_figs1_s1_s2_free.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_figs1_s1_s2_free.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is compared:** Normal-mode spectrum $\Omega_n/\omega_z$ (Fig. 1(b)), diagnostic eigenvalues of $I + \beta L$, normalized transverse exchange decay $J(r)/J(1)$ from site 24 (Fig. S1), and real-space spin–phonon coupling matrices $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ (Fig. 1(c), Fig. S2) on a 48-site open chain across trap stiffness $\beta = 10^\xi$ ($\xi = -3, 0, 3$) with $\omega_z = 1$, $2m = 1$. **Agreement & limits:** Eigenequation residuals stay below $4.55 \times 10^{-12}$, and $2m\,g\operatorname{diag}(\Omega)g^T = I$ holds identically. VarGaussX plots both S13 frequencies ($\max \Omega = 91.67$ at $\xi = 3$) and raw eigenvalues of $I + \beta L$ ($\max = 4201.6$ at $\xi = 3$) separately because the published Fig. 1(b) soft-branch scale near $4000$ is not accounted for by literal S13 frequencies. At transverse $\beta_\perp = 0.1, 0.01, 0.001$, $J(2)/J(1) = 0.211, 0.135, 0.126$ approaches the dipolar limit $1/8$. The original paper PDF is external and not embedded side by side.

</div>
</div>

## Figures 2, 3, and S3–S5 — Ground-state energies, textures, and structure factors

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">VarGaussX — Reproduced with digitized S3 overlay (external paper PDF: arXiv:2108.13730v2 Figs. 2–3, S3–S5)</div>
<div class="fig-pane-canvas" markdown="1">

[![VarGaussX Ions Ground States](../../assets/benchmarks/knoerzer_2021_ions/repro_figs2_3_s3_s5_ground.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_figs2_3_s3_s5_ground.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is compared:** Top row: 48-site Slater and fixed-mean-number paired energies $E/(2N)$ at quarter filling ($\nu = 1/4$) vs coupling $F_z$ for stiff ($\xi = -3$) and soft ($\xi = 3$) chains overlaid against digitized published NGS and DMRG markers of Fig. S3 (DMRG values are digitized from the paper, not recomputed). Lower rows: polaron matrices $\Pi_{ji}$ (Fig. S4(a–d)), site densities $\langle c_i^\dagger c_i \rangle$ (Fig. 3 / Fig. S4(e–h)), and density structure factors $S(q)/4$ (Fig. S5). **Agreement & limits:** For the stiff chain ($\xi = -3$) at $F_z \ge 2.9$, the phase-separated Slater state matches published NGS within $0.001$ (one pixel). For $F_z \le 2.8$, the polarized staggered Slater branch lies $0.008$–$0.018$ below published NGS and $0.005$–$0.008$ below published DMRG. For the soft chain ($\xi = 3$), fixed-mean-number paired states match the slope but sit $0.027$–$0.038$ above published NGS, which remains unexplained. Three of four published DMRG phonon counts $(n_c, n_s)$ are matched ($(1.6, 2.1)$, $(0.6, -2.1)$, $(1.5, -2.1)$); $(1.2, -2.1)$ over-localizes ($n_c = 1.119$ vs $0.65$) and Fig. S5(a) yields a uniform staggered wave rather than a three-peak domain-wall state. Phase-separation crossings at half filling ($\xi = 3$) occur at $F_z = 4.62$ ($N = 48$) and $2.68$ ($N = 96$) vs the quoted $4.5$ and $2.6$; 400-site scaling (Fig. S6) is not computed because independent all-interval Pfaffians scale as $O(N^5)$.

</div>
</div>
