# Spin and motion in trapped ions { #trapped-ion-spinholstein-models-arxiv210813730v2 }

<!-- illustration: trapped-ions -->

A spin can displace even a distant ion. GaussianX tracks this effect by letting each ion’s equilibrium position depend on the spin configuration.

<div class="bench-meta" markdown="1">
<span class="scope">Smaller chains</span> Figure 2 scans 32 ions with checks at 48. Figure S6 stops at 96 ions. The DMRG data come from the paper.

<details markdown="1">
<summary>Knörzer et al. (2021) · Method and code</summary>

**Paper:** J. Knörzer, T. Shi, E. Demler, and J. I. Cirac, *Spin-Holstein models in trapped-ion systems*, [arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2).

The nine figures in [arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2) (Figs. 1–3 and S1–S6) cover a spin–Holstein chain with long-range dipolar $XY$ exchange and dispersive longitudinal phonons.

The variational Lang–Firsov transform $U_S = \exp(i\,p^T \lambda n)$ acts on Slater or paired Jordan–Wigner Gaussian states. Each string transfer $\langle \sigma_i^+ \sigma_j^- \rangle$ or pairing correlation $\langle \sigma_i^- \sigma_j^- \rangle$ takes one pivoted Parlett–Reid Pfaffian, without division by $\langle P_{ij} \rangle$.

**gaussianx modules:** `gaussianx.models.ions`, `gaussianx.gaussian.strings`, `gaussianx.gaussian.pfaffian`, `gaussianx.minimizers` · **Benchmark scripts:** [benchmarks/ions](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ions)

**Compute:** Multi-core CPU nodes (8–16 cores, float64) & single CPU workstation (float64) · $O(N^5)$ Majorana-Pfaffian value + gradient: 45 ms / 1.4 GiB RAM ($N = 48$) and 0.96 s / 5.7 GiB ($N = 96$) · 1–7 h per 48-site 10-start point on 8 CPU cores (Slurm array jobs); $N = 32$ Fig. 2 boundary sweeps (~4× faster than $N = 48$).

</details>

</div>

## Coverage Ledger

### arXiv:2108.13730v2 — 9/9 figures (3 main text + 6 supplemental), 0 tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1(a–c) | Panel (a) schematic; panels (b, c) numerical modes & $g_{in}$ | Reproduced (panels b, c) | [Figure 1](#figure-1-normal-mode-spectrum-and-spinphonon-coupling-g_in) |
| Fig. 2 | Numerical (phase diagram at $\nu = 1/2, 1/4$) | <span class="scope">Partial · 32 ions, checks at 48</span> | [Figure 2](#figure-2-spinholstein-phase-diagram) |
| Fig. 3(a–h) | Numerical (DMRG $\Pi_{ij}$ and $(1+\langle\sigma_i^z\rangle)/2$, $\nu = 1/4$) | NGS variational comparison (DMRG not recomputed) | [Figure 3](#figure-3-spinphonon-correlator-and-spin-density-at-quarter-filling) |
| Fig. S1 | Numerical (transverse exchange decay $J_{i,i+j}/J_{i,i+1}$) | Compared | [Figure S1](#figure-s1-dipolar-exchange-decay-in-the-stiff-limit) |
| Fig. S2 | Numerical (coupling matrix $g_{in}$ at $\xi = \pm 3.0$) | Compared | [Figure S2](#figure-s2-spinphonon-coupling-matrices-in-soft-and-stiff-limits) |
| Fig. S3(a, b) | Numerical (ground-state energies $E_{\mathrm{GS}}/(2N)$ at $\xi = \pm 3.0$) | NGS with digitized NGS and DMRG references | [Figure S3](#figure-s3-ground-state-energies-in-stiff-and-soft-limits) |
| Fig. S4(a–h) | Numerical (NGS $\Pi_{ij}$ and $\langle c_i^\dagger c_i \rangle$, $\nu = 1/4$) | Compared | [Figure S4](#figure-s4-ngs-spinphonon-correlators-and-site-densities) |
| Fig. S5(a–c) | Numerical (structure factor $S(q)$ at $\nu = 1/2, 1/4$) | Exact for (b), differences in (a, c) | [Figure S5](#figure-s5-spin-structure-factor-sq) |
| Fig. S6(a, b) | Numerical (domain-wall profile & width $W_z$ vs $F_z$, $\xi = 3$) | <span class="scope">Partial · up to 96 ions</span> | [Figure S6](#figure-s6-phase-separated-domain-wall-width-w_z) |

## Figure 1 — Normal-mode spectrum and spin–phonon coupling $g_{in}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. 1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (panels b, c)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. 1](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig1.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. 1):** Schematic illustration of setup. (a) Trapped-ion chain subject to three counter-propagating laser beams. The microtraps are aligned along the $\hat{z}$ direction at a distance $d_0$. Ions are coupled to each other via their mutual Coulomb interaction, indicated by springs. The inset shows an exemplary level scheme with four internal states $|\uparrow\rangle, |\downarrow\rangle, |\mathrm{e}_\downarrow\rangle, |\mathrm{e}_\uparrow\rangle$, and a $\sigma^+$ transition with laser parameters $\Omega_\alpha$ and $\Delta_\alpha$. (b) Normal-mode frequencies $\Omega_n/\omega_z$ for different values of $\xi$. $\omega_z$ is fixed while $d_0$ is varied. (c) Coupling $g_{in}$ for $\xi = 0$ exemplarily shows long-range interactions between spins and phonons.

**gaussianx reproduction & limits:** `benchmarks/ions/plot_2108_figures.py` solves an open $N = 48$ chain ($\omega_z = 1, 2m = 1, \beta = 10^\xi$). The eigenproblem residual stays below $4.55 \times 10^{-12}$, and $2m\,g\operatorname{diag}(\Omega)g^T = I$ holds to $10^{-13}$. Panel (b) covers all four stiffness values $\xi \in \{3.0, 0.0, -0.9, -3.0\}$. Panel (c) matches the concentric spin–phonon coupling $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ at $\xi = 0$, with $\max|g_{in}| = 0.2089$ (published color scale $[-0.2, +0.2]$). Panel (a) is an experimental schematic and is not redrawn.

!!! warning "Reproducibility Protocol — Plotting & Stiffness Convention"
    The four curves in printed Fig. 1(b) end near $4200$ ($\xi = 3.0$), $5.2$ ($\xi = 0$), $1.5$ ($\xi = -0.9$), and $1.0$ ($\xi = -3.0$). These endpoints are the **squared** eigenvalues $\Omega_n^2/\omega_z^2 = \operatorname{eig}(I + 10^\xi L)$, equal to $4202.1, 5.201, 1.529, 1.004$. By contrast, the literal frequencies $\Omega_n/\omega_z = \sqrt{\operatorname{eig}(I + 10^\xi L)}$ reach $64.82$ at $\xi = 3.0$, or $91.67$ under printed Eq. S13 $K = I + 2\beta L$. `gaussianx` plots both $\Omega_n^2/\omega_z^2$ and the literal $\xi = 3$ curve $\Omega_n/\omega_z$. Both Fig. 1(b) and the Fig. S3(b) zero-point energy show that the paper's numerics used $K = I + \beta L$, not $I + 2\beta L$.

</div>
</div>

## Figure 2 — Spin–Holstein phase diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. 2](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig2.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 ions, checks at 48</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. 2](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig2.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. 2):** Phase diagram of spin-Holstein model. $\xi \gtrsim 1$ ($\xi \lesssim -1$) corresponds to the soft (stiff) limit. *Left panel*: At filling factor $\nu = 1/2$, there exist three distinct phases at sufficiently large $F_z$, in a charge-density wave (CDW), a superconducting (SC) and a phase-separated (PS) regime. *Right panel*: At $\nu = 1/4$, there exists an additional pCDW phase (discussed in the main text). Numerical parameters: $N = 48$, $\omega_z/J = 1$.

**gaussianx reproduction & limits:** `benchmarks/ions/compute_figS6_and_fig2.py` tracks the re-entrant C-shaped SC/CDW–PS boundary at $\nu = 1/2$ and $\nu = 1/4$ on $N = 32$ ($\xi \in [-3.0, +2.5]$) via 1D branch-crossing minimization. It also reproduces the stiff-limit ($\xi \lesssim -1$) polarized charge-density wave (pCDW) wedge between CDW and PS at $\nu = 1/4$. At $\nu = 1/2$, the critical field traces $F_z^c = 2.49 \to 1.00 \to 3.79$. At $\nu = 1/4$, the PS boundary traces $2.23 \to 0.99 \to 3.71$, and the CDW–pCDW line runs $1.30 \to 1.15$, closing near $\xi \approx -1.1$. Overlaid $N = 48$ anchors from `families.csv` and `sizes.csv` give $F_z^c = 2.85$ ($\nu = 1/4, \xi = -3$) and $F_z^c = 4.62$ ($\nu = 1/2, \xi = 3$, published $4.5$). At $N = 96, \xi = 3$, we get $F_z^c = 2.68$ (published $2.6$).

!!! info "Compute Scale — Finite-Size & Method Scope"
    We compute the full 2D boundary curves at $N = 32$ with fixed-number Slater NGS and overlay exact $N = 48$ crossing anchors. Because the all-interval Pfaffian kernel scales as $O(N^5)$, each evaluation at $N = 32$ runs about $4\times$ faster than at $N = 48$. DMRG reference stars are not recomputed. As $N$ grows, the soft-limit PS boundary shifts to smaller $F_z$, while the stiff-limit pCDW–PS crossing shifts to larger $F_z$. At $\xi = -3$, that crossing moves from $2.23$ ($N = 32$) to $2.85$ ($N = 48$), versus published $\approx 3.25$. Finite-size shifts appear near $\xi = \pm 3$, while the re-entrant shape and middle nose ($F_z \approx 1.0\text{–}1.2$) match closely.

</div>
</div>

## Figure 3 — Spin–phonon correlator and spin density at quarter filling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. 3 (DMRG)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. 3](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig3.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · NGS at 48 ions · DMRG from the paper</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. 3](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig3.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. 3):** Spin phonon correlator $\Pi_{ij}$ and spin configuration for different ground states at quarter filling $\nu = 1/4$ as obtained with DMRG. *Upper panel*: Spin-phonon correlator $\Pi$ as defined in Eq. (3). *Lower panel*: Site-dependent spin expectation value $(1 + \langle \sigma_i^z \rangle)/2$. The four columns correspond to particular choices for $F_z$ and $\xi$ (compare right panel of Fig. 2). (a) and (e): $F_z = 1.6, \xi = 2.1$ (SC regime). (b) and (f): $F_z = 0.6, \xi = -2.1$ (precursor of CDW regime). (c) and (g): $F_z = 1.2, \xi = -2.1$ (CDW regime). (d) and (h): $F_z = 1.5, \xi = -2.1$ (pCDW regime). Other numerical parameters: $N = 48$, $\omega_z/J = 1$.

**gaussianx reproduction & limits:** `benchmarks/ions/compute_2108_figures.py` computes $N = 48, \nu = 1/4$ NGS ground states. The table compares them against published DMRG panels and main-text phonon numbers $(n_c, n_s)$, where $n_s$ includes the vacuum $1/2$:

| $(F_z, \xi)$ | Published DMRG $n_c$ | gaussianx NGS $n_c$ | Published DMRG $n_s$ | gaussianx NGS $n_s$ | Texture |
|---|---:|---:|---:|---:|---|
| $(1.6, 2.1)$ SC | `0.64` | `0.6401` | `0.51` | `0.5014` (paired: `0.5149`) | Uniform + Friedel edges |
| $(0.6, -2.1)$ precursor | `0.093` | `0.0936` | `0.52` | `0.5234` | Weak period-4 modulation |
| $(1.2, -2.1)$ CDW | `0.65` | `1.1191` | `0.75` | `0.5290` | Localized period-4 + 1 defect |
| $(1.5, -2.1)$ pCDW | `2.06` | `2.0717` | `0.50` | `0.5007` | Half empty, half staggered |

!!! warning "Reproducibility Protocol — Method Baseline, Localization, & Matrix Orientation"
    Published Fig. 3 uses DMRG, which we do not recompute (see Fig. S4 for the paper's own NGS panels). Three of the four states match the printed DMRG phonon numbers to the quoted digits. At $(F_z, \xi) = (1.2, -2.1)$, our lowest Slater NGS state ($E/(2N) = -0.5489$) over-localizes compared to DMRG ($n_c = 1.119$ vs. $0.65$; $n_s = 0.529$ vs. $0.75$). It keeps a pair-sharing defect at sites 16–17 with peak $|\Pi| = 0.65$. Panel (c) clamps the color bar to $\pm 0.10$ (`extend="both"`) so the period-4 diagonal diamonds stay visible. In panel (a), `gaussianx` puts phonon index $j$ vertical and spin index $i$ horizontal ($\Pi_{ji} = -2(\lambda D)_{ji}$), so Friedel stripes run vertically. Published Figs. 3(a) and S4(a) put spin index $i$ vertical ($\Pi_{ij} = \langle \sigma_i^z r_j \rangle_c$), so stripes run horizontally.

</div>
</div>

## Figure S1 — Dipolar exchange decay in the stiff limit

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S1](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS1.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S1](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS1.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S1):** Scaling $J_{ij} \sim 1/|i-j|^3$ in the stiff limit. Result shown for chain of length $N = 48$ and distance from central spin at site $i = 24$.

**gaussianx reproduction & limits:** `ions.exchange(ions.stiffness(...))` computes the transverse spin-exchange ratio $J_{i, i+j}/J_{i, i+1}$ for $i = 24$, $j = 1\text{–}23$, and $N = 48$. Curves span $\log_{10}\beta_{x,y} \in \{-1, -2, -3\}$ alongside the $1/j^3$ law. As $\beta_{x,y} \to 0$, the ratio $J(2)/J(1)$ approaches the exact dipolar value $1/8 = 0.125$. It takes values $0.2111, 0.1352, 0.1260$ for $K = I + \beta L$, and $0.2726, 0.1450, 0.1271$ for $K = I + 2\beta L$.

!!! warning "Reproducibility Protocol — Coefficient Convention"
    At $\log_{10}\beta_{x,y} = -1$, literal Eq. (S4) ($K = I + \beta L$) gives $J(5)/J(1) = 0.0137$ and $J(10)/J(1) = 0.00156$. Doubling the off-diagonal stiffness ($K = I + 2\beta L$) gives $J(5)/J(1) = 0.0208$ and $J(10)/J(1) = 0.00223$. That doubled curve matches the upper green dotted line in printed Fig. S1. `gaussianx` plots both $\beta$ and $2\beta$ curves at $\log_{10}\beta_{x,y} = -1$.

</div>
</div>

## Figure S2 — Spin–phonon coupling matrices in soft and stiff limits

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S2](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS2.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S2](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS2.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S2):** Coupling strength $g_{in}$ for $\xi = 3.0$ in the soft limit (left) and $\xi = -3.0$ in the stiff limit (right). Result shown for chain of length $N = 48$.

**gaussianx reproduction & limits:** `gaussianx` plots the exact normal-mode coupling matrix $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ ($N = 48, 2m = 1, \omega_z = 1$) with spin site $i$ horizontal and mode $n$ vertical. Both color bars and patterns match the print. In the soft limit ($\xi = 3.0$), coupling focuses on the uniform center-of-mass mode $n = 1$, with $g_{i1} = 1/\sqrt{48} = 0.1443$ and full range $[-0.10, +0.144]$. In the stiff limit ($\xi = -3.0$), all 48 modes act symmetrically across $[-0.2204, +0.2204]$.

</div>
</div>

## Figure S3 — Ground-state energies in stiff and soft limits

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S3](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS3.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · NGS · published NGS and DMRG references</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S3](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS3.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S3):** Ground-state energies obtained with DMRG and NGS methods. (a) $\beta = -3.0$ (stiff) and (b) $\beta = 3.0$ (soft). Other numerical parameters: $N = 48$, $\omega_z / J = 1$.

**gaussianx reproduction & limits:** We compute $N = 48, \nu = 1/4$ Slater and fixed-mean-number paired NGS energies $E/(2N)$ across $F_z \in [1.9, 3.5]$ (`benchmarks/ions/energies.csv`), including phonon zero-point energy. The plots overlay digitized NGS and DMRG markers (`s3.csv`; DMRG is not recomputed). In the stiff chain ($\xi = -3$) for $F_z \ge 2.9$, the phase-separated Slater state matches published NGS within $0.001$ (one digitization pixel).

!!! danger "Published Erratum — Caption Misprint & Residual Offsets"
    The printed caption writes $\beta = \pm 3.0$ instead of $\xi = \log_{10}\beta = \pm 3.0$. Two unadjusted offsets remain against the digitized points. (1) In the stiff chain ($\xi = -3, F_z \le 2.8$), our polarized staggered Slater branch sits $0.008\text{–}0.018$ below NGS and $0.005\text{–}0.008$ below DMRG. A $0.4\%$ exchange-calibration shift or unconverged DMRG could explain this gap. (2) In the soft chain ($\xi = 3$), fixed-mean-number paired states match the slope across all 17 couplings. However, they sit $0.027\text{–}0.038$ above published NGS, or $0.3\%$ of the zero-point-dominated energy near $10$. Grand-canonical number variance ($\operatorname{Var} N = 2.95 \to 9.54$) drives their energy drop below Slater.

</div>
</div>

## Figure S4 — NGS spin–phonon correlators and site densities

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S4](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS4.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N = 48$ Slater NGS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S4](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS4.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S4):** Spin phonon correlator $\Pi_{ij}$ and spin configuration for different ground states at quarter filling $\nu = 1/4$ as obtained with NGS. *Upper panel*: Spin-phonon correlator $\Pi$ as defined in Eq. (S41). *Lower panel*: Site-dependent density $\langle c_i^\dagger c_i \rangle$. The grey dots indicate the DMRG result. The four columns correspond to particular choices for $F_z$ and $\nu_\beta = \log\beta$ (compare right panel of Fig. 2). (a) and (e): $F_z = 1.6, \nu_\beta = 2.1$ (SC regime). (b) and (f): $F_z = 0.6, \nu_\beta = -2.1$ (precursor of CDW regime). (c) and (g): $F_z = 1.2, \nu_\beta = -2.1$ (CDW regime). (d) and (h): $F_z = 1.5, \nu_\beta = -2.1$ (pCDW regime). Other numerical parameters: equivalent to Fig. 3 in the main text.

**gaussianx reproduction & limits:** `benchmarks/ions/compute_2108_figures.py --s4` computes $N = 48, \nu = 1/4$ Slater NGS ground states matching `panels.csv` ($E/(2N) = 3.234958, -0.235367, -0.548928, -0.912947$). Panels (a, e) and (b, f) match the uniform SC Friedel texture and weak period-4 precursor wave. Panels (d, h) match the half-empty, half-staggered pCDW state. In panel (a), the Slater state gives $\max\Pi \approx 0.011$, versus $0.035$ in published paired NGS where anomalous contractions boost the uniform-mode correlator. Panel (a) also puts phonon index $j$ vertical ($\Pi_{ji}$; see Fig. 3). Panels (c, g) show the period-4 CDW with one pair-sharing defect at sites 16–17; panel (c) clamps to $\pm 0.10$ (`extend="both"`).

</div>
</div>

## Figure S5 — Spin structure factor $S(q)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S5](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS5.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared · 48 ions, differences in (a) and (c)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S5](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS5.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S5):** Structure factor $S(q)$. (a) Half filling $\nu = 1/2$, $\beta = -2.4$, $F_z = 2.1$, (b) quarter filling $\nu = 1/4$, $\beta = -2.1, F_z = 0.6$, (c) quarter filling $\nu = 1/4$, $\beta = -2.1, F_z = 1.2$. Other numerical parameters: $N = 48$, $\omega_z/J = 1$.

**gaussianx reproduction & limits:** `ions.structure_factor(Gamma_f, q) / 4` computes the density structure factor $S(q)/4 = \frac{1}{N}\sum_{i,j}\langle n_i n_j\rangle\cos(q(i-j))$ at $N = 48$. Panel (b) at $(0.6, -2.1)$ matches published Fig. S5(b). It reproduces the flat $0.25$ plateau, twin Bragg peaks of height $0.30$ at $q = \pi/2, 3\pi/2$, and finite-size interference fringes.

!!! warning "Reproducibility Protocol — Discrepancies in Panels (a, c) & Normalization"
    The printed caption writes $\beta$ instead of $\xi = \log_{10}\beta$. Also, the plotted y-axis equals Eq. (S44) divided by $4$, which is the density structure factor rather than $\sigma^z\sigma^z$. Two ground-state discrepancies remain. (1) In panel (a) ($\nu = 1/2, \xi = -2.4, F_z = 2.1$), our lowest NGS state has $E/(2N) = -4.1805$ and staggered order $-0.4931$. This uniform staggered wave gives one Bragg peak of height $11.7$ at $q = \pi$. Published Fig. S5(a) shows three peaks below $3$, pointing to a modulated or domain-wall state that our seeds did not reach. (2) In panel (c) at $(1.2, -2.1)$, the pair-sharing defect splits the $q = \pi/2, 3\pi/2$ Bragg peaks to height $0.70$ (vs. $2.2$ printed).

</div>
</div>

## Figure S6 — Phase-separated domain-wall width $W_z$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2108.13730v2 Fig. S6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2108.13730 Fig. S6](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS6.webp)](../../assets/benchmarks/knoerzer_2021_ions/orig_2108_figS6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · up to 96 ions</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2108.13730 Fig. S6](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS6.webp)](../../assets/benchmarks/knoerzer_2021_ions/repro_2108_figS6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2108.13730v2 Fig. S6):** Width of domain wall $W_z$ in the case of phase separation. (a) Sketch of domain wall and width $W_z$ at half filling $\nu = 1/2$. (b) Width $W_z$ as a function of coupling $F_z$ in soft limit at $\nu_\beta = 3$ and at $\nu = 1/2$.

**gaussianx reproduction & limits:** `benchmarks/ions/compute_figS6_and_fig2.py` (`gaussianx.models.ions`, saved in `benchmarks/ions/s6_domain_wall.csv`) solves $N \in \{32, 48, 64, 96\}$ at $\xi = 3, \nu = 1/2$ with the soft-limit full-polaron orbitals solver. At $N = 24$ and $48$, this matches full `(orbitals, lam, root)` optimization to $10^{-5}$ in $E/(2N)$ and $4$ significant digits in $W_z$. Panel (a) shows the $N = 48, F_z = 5.0$ phase-separated density profile ($E/(2N) = -2.01380$). The domain wall centers at $z_c = 24.50$ over sites 16–33 and reproduces the paired Friedel-like steps inside. Panel (b) tracks $\sqrt{W_{z,\mathrm{S46}}}$ sharpening as $F_z$ or $N$ grows. For $N = 32, 48, 64, 96$, $\sqrt{W_{z,\mathrm{S46}}} = 2.99, 1.58, 1.10, 0.72$ at $F_z = 8.0$. For $N = 48, 64, 96$, it gives $4.42, 2.89, 1.71$ at $F_z = 6.0$, and $9.51, 5.53, 3.20$ at $F_z = 5.0$. Panel (b) also plots the unweighted transition sum $\sum_n (1 - |\langle\sigma_n^z\rangle|)$ at $N = 48$ ($11.06 \to 1.93$).

!!! warning "Reproducibility Protocol — Width Formula & Tractable System-Size Limit"
    1. **Length-squared vs. linear width:** Literal Eq. (S46), $W_{z,\mathrm{S46}} = \frac{1}{2}\sum_{n=1}^N (z_n - z_c)^2 (1 - |\langle\sigma_n^z\rangle|)$, has units of sites squared ($90.45$ at $N = 48, F_z = 5.0$; $315.6$ at $F_z = 4.5$). Its square root $\sqrt{W_{z,\mathrm{S46}}}$ has units of sites and matches printed Fig. S6(b). It runs from $9.51$ to $0.76$ ($N = 48$) and $13.72$ to $0.55$ ($N = 64$).
    2. **Finite-size onset & $N \le 96$ limit:** Published Fig. S6(b) starts at $F_z = 3.5$ ($W_z = 10$). At $N = 48$, our Slater PS transition sits at $F_z = 4.62$; metastable PS survives down to $4.5$ and melts below. Larger chains lower this onset ($N = 64$ survives to $F_z = 4.0$; $N = 96$ crosses at $F_z = 2.68$). We skip the paper's extrapolation up to $N = 400$. Without nested interior updates, independent all-interval Jordan–Wigner Pfaffians scale as $O(N^5)$, taking ~20 min per gradient at $N = 400$.

</div>
</div>
