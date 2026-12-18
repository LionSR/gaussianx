# Quantum Emitters in 2D Structured Photonic Reservoirs (arXiv:1705.06673 & 1705.06677)

<div class="bench-meta" markdown="1">
**Papers:**
1. A. González-Tudela & J. I. Cirac, *Quantum Emitters in Two-dimensional Structured Reservoirs in the Non-Perturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017), [arXiv:1705.06673](https://arxiv.org/abs/1705.06673) (`3 / 3` figures reproduced 1-to-1).
2. A. González-Tudela & J. I. Cirac, *Markovian and Non-Markovian Dynamics of Quantum Emitters coupled to Two-dimensional Structured Reservoirs*, Phys. Rev. A **96**, 043811 (2017), [arXiv:1705.06677](https://arxiv.org/abs/1705.06677) (`15 / 15` figures reproduced 1-to-1).

<details markdown="1">
<summary>Code and compute details</summary>

**gaussianx modules:** `gaussianx.models.structured_bath`, `gaussianx.experiment` · **Benchmark script:** [benchmarks/structured_bath/reproduce_1705_06673.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/structured_bath/reproduce_1705_06673.py) · **README:** [benchmarks/structured_bath/README.md](https://github.com/LionSR/gaussianx/blob/main/benchmarks/structured_bath/README.md)

**Compute:** Single Apple Silicon CPU workstation (`arm64`, JAX `float64`), peak RSS `580.8 MB` — `158.07 s` total cold start (`140.43 s` across all 5 cached computation stages + `17.63 s` plot export; `15.97 s` warm `--suite plot`). Stage breakdown: Stage 1 (dispersion/self-energy) `1.26 s`, Stage 2 (1D chain $L=512$) `5.89 s`, Stage 3 (2D single-QE $512 \times 512$) `35.80 s`, Stage 4 (2D two-QE $L=512$, $2n \le 300$) `65.57 s`, Stage 5 (4-QE trapping, $N_e \le 15$ superradiance & bath loss) `31.93 s`.

</details>
</div>

??? info "Figure Coverage Ledger — arXiv:1705.06673 (3 / 3) & arXiv:1705.06677 (15 / 15)"

    | Paper | Figure | Description | Status |
    |---|---|---|---|
    | `1705.06673` (PRL) | Fig. 1 | 2D square-lattice dispersion $\omega(\mathbf{k})/J$ and Van Hove DOS $D(E)$ | Reproduced 1-to-1 |
    | `1705.06673` (PRL) | Fig. 2 | Single-QE decay ($g=0.1J$), log-scale non-Markovian tail, and $512 \times 512$ directional bath emission | Reproduced 1-to-1 |
    | `1705.06673` (PRL) | Fig. 3 | 2-QE and 4-QE collective decay, 1D waveguide emission $|\Phi_{2,-}\rangle$, and checkerboard trapping $|\Phi_{4,-}\rangle$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 1 | Iso-energy contours with group velocity fields and complex self-energy $\Sigma_e(E) = \delta\omega_e - i\Gamma_e/2$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 2 | 1D single-QE population decay for $g=0.4J$, $\Delta/J \in \{-3,-2,-1,0\}$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 3 | 1D Riemann-sheet contour decomposition ($t=0$ weights) and unstable-pole decay rate vs. Markov | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 4 | 1D two-QE symmetric/antisymmetric $t=0$ contour weights and unstable-pole decay rates ($n_{12}=1,2$) | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 5 | 1D two-QE subradiant dynamics and finite-velocity photon trapping ($n_{12} = 42$) | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 6 | 2D single-QE decay across 11 detunings $\Delta \in [-5J, 0]$ plus real-space & momentum-space emission maps | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 7 | 2D three-branch-cut Riemann contour, $t=0$ weights, and exact unstable-pole rate vs. Markov ($g=J$) | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 8 | 2D Van Hove ($\Delta = 0$) non-Markovian log-scale decay for $g/J \in \{0.1, 0.2, 0.3\}$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 9 | 2D two-QE symmetric/antisymmetric contour weights and pole decay rates for $\mathbf{n}_{12} = (0,1), (1,1)$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 10 | 2D two-QE diagonal $\mathbf{n}_{12} = (n,n)$ dynamics ($n=2\text{–}10$) and bath maps ($n=4$) | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 11 | 2D two-QE super/subradiant pole shifts, decay rates, and residues across 8 couplings ($g/J \in [5\times 10^{-4}, 10^{-1}]$) | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 12 | Asymptotic logarithmic scaling of the 2D two-QE subradiant pole rate up to $2n = 300$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 13 | 4-QE perfect subradiance, square photon trapping ($n=8, tJ=1000$), and exact $|C_4(\infty)|^2 = |R_4|^2$ | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 14 | Many-QE superradiance ($N_e = 1\text{–}15$) and sub-linear non-Markovian $\Gamma_{N_e}/\Gamma_1$ scaling | Reproduced 1-to-1 |
    | `1705.06677` (PRA) | Fig. 15 | Bath-loss $\kappa$ sensitivity of the 4-QE subradiant state ($n=1, g=0.1J$) | Reproduced 1-to-1 |

Quantum emitters coupled to a two-dimensional square-lattice bosonic reservoir $\omega(\mathbf{k}) = -2J(\cos k_x + \cos k_y)$ exhibit a logarithmic Van Hove singularity in the middle of the band ($\omega = 0$). Exact analytic continuation of the lattice Green's function onto higher Riemann sheets via complex elliptic integrals (`gaussianx.models.structured_bath`) captures non-perturbative fractional/power-law spontaneous decay, anisotropic cross-shaped photon emission, emergent 1D waveguide emission from two emitters, and compact plaquette photon trapping with four emitters.

## PRL (`arXiv:1705.06673`) — Figures 1–3

### PRL Fig. 1 — 2D Square-Lattice Dispersion and Van Hove Density of States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06673 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRL Fig. 1](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig1.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig1.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRL Fig. 1](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig1.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06673 Fig. 1):** (a) [(b)] Energy dispersion $\omega(\mathbf{k})/J$ [and density of states $D(E)$] for the square lattice tight-binding model with a black line highlighting the $\mathbf{k}$ points satisfying $\omega(\mathbf{k})=0$.
</div>
</div>

### PRL Fig. 2 — Single-Emitter Non-Markovian Decay and Directional Emission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06673 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRL Fig. 2](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig2.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig2.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRL Fig. 2](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig2.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06673 Fig. 2):** (a) Excited state population $|C_e(t)|^2$ for a single QE for $g/J=0.1$ and different QE energies as depicted in the legend. Inset: Excited state population $|C_e(t)|^2$ in logarithmic scale for $\Delta=0$ to visualize the non-perturbative dynamics. (b–c) Probability amplitude of the bath modes, $|C_{\mathbf{n}}|$, for positions $\mathbf{n}=(n_x,n_y)$ at a time $tJ = 100$ for $\Delta/J=-3$ and $0$ respectively.
</div>
</div>

### PRL Fig. 3 — Two- and Four-Emitter Subradiance and Checkerboard Photon Trapping

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06673 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRL Fig. 3](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig3.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06673_fig3.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRL Fig. 3](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig3.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06673_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06673 Fig. 3):** (a) Population of states $|\Phi_{2,\pm}\rangle$ [$|\Phi_{4,\pm}\rangle$] for a coupling $g=0.05J$ for positions $\mathbf{n}_{12}=(6,6)$ [and $(6,0),(0,6),(6,12),(12,6)$] respectively. (b–e) Bath probability amplitude at time $tJ=200$ for the initial states of panel (a) as depicted in the legend.
</div>
</div>

## PRA (`arXiv:1705.06677`) — Figures 1–15

### PRA Fig. 1 — Iso-Energy Contours, Group Velocity, and 2D Self-Energy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 1](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig1.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig1.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 1](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig1.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 1):** (a) Contour plot of $\omega(\mathbf{k})$ for the square lattice tight-binding model with the vector fields of the group velocities for $E/J=(-3,-2,-1,0)$. (b) Real $\delta\omega_e$ (dotted red) and imaginary $\Gamma_e$ [proportional to the density of states $D(E)$] (solid black) part of the single QE self-energy $\Sigma_e(E)$ for $g=J$.
</div>
</div>

### PRA Fig. 2 — 1D Tight-Binding Bath Single-Emitter Decay

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 2](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig2.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig2.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 2](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig2.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 2):** Excited state population $|C_e(t)|^2$ for a single QE for $g/J=0.4$ interacting with a one-dimensional tight-binding bath for several $\Delta/J=-3,-2,-1,0$ as depicted in the legend.
</div>
</div>

### PRA Fig. 3 — 1D Single-Emitter Contour Decomposition and Unstable Pole

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 3](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig3.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig3.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 3](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig3.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 3):** (a) Contour of integration for 1D tight-binding bath taking two detours at the band edges $E=\pm 2J$ to avoid the branch cuts. (b) Contributions to the dynamics at $t=0$ for $g=0.4J$ as a function of $\Delta$. (c) Imaginary part of the complex pole (in the second Riemann sheet) as a function of $\Delta$ compared to the Markov prediction for $g=0.4J$.
</div>
</div>

### PRA Fig. 4 — 1D Two-Emitter Contour Weights and Collective Decay Rates

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 4](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig4.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig4.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 4](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig4.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 4):** (a–b) [(c–d)] Contributions to the dynamics at $t=0$ for the symmetric/antisymmetric component starting with a state $|\Phi_{0,\pm}\rangle$ for $g=0.4J$ and $n_{12}=1$ [$n_{12}=2$]. (e) [(f)] Comparison of the symmetric/antisymmetric decay rate as a function of $\Delta$ between the Markov prediction (solid) and the imaginary part obtained from the complex pole in the second Riemann sheet.
</div>
</div>

### PRA Fig. 5 — 1D Subradiant Dynamics and Non-Markovian Photon Trapping

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 5](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig5.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig5.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 5](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig5.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 5):** (a) [(c)] Dynamics for the population of subradiant states $|C_{\mathrm{sb}}(t)|^2$ for $g=0.1J$ and $\Delta/J=0$ [$-\sqrt{2}$] and several distances as depicted in the legend. (b) Bath population dynamics $|C_n(t)|^2$ as a function of time for $\Delta=0$, $g=0.1J$ and $n_{12}=42$.
</div>
</div>

### PRA Fig. 6 — 2D Single-Emitter Decay and Real/Momentum-Space Emission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 6](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig6.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig6.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 6](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig6.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 6):** (a) Excited state population $|C_e(t)|^2$ for a single QE for $g/J=0.1$ for $11$ equally spaced $\Delta$'s from $-5J$ to $0$. (c–f) [(g–j)] Absolute value of the probability amplitude of the bath modes for positions $\mathbf{n}=(n_x,n_y)$ [momenta $\mathbf{k}$] at a time $tJ = 100$ for $\Delta/J=-3,-2,-1,0$.
</div>
</div>

### PRA Fig. 7 — 2D Riemann-Sheet Contour Decomposition and Unstable Poles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 7](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig7.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig7.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 7](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig7.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 7):** (a) Contour of integration to calculate $C_e(t)$. When closing the contour from below, it crosses three branch cuts of $G_e(z)$: the band edges and the extra branch cut in the middle of the band. (b) Different contributions to the dynamics of the QE population at $t=0$ for $g=J$. (c) Decay rate $\Gamma_e(\Delta)$ associated with the unstable poles of the analytical continuation of $G_e(z)$ vs. Markov predictions.
</div>
</div>

### PRA Fig. 8 — Van Hove Non-Markovian Log-Scale Decay vs. Coupling Strength

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 8](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig8.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig8.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 8](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig8.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 8):** Excited state population $|C_e(t)|^2$ in logarithmic scale for $\Delta=0$ and different $g/J=0.1,0.2,0.3$ as depicted in the legend.
</div>
</div>

### PRA Fig. 9 — 2D Two-Emitter Contour Weights and Pole Decay Rates

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 9](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig9.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig9.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 9](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig9.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 9):** (a–b) [(c–d)] Contributions to the probability amplitude $|C_\pm(t=0)|$ as a function of $\Delta$ for two QEs initially prepared in $|\Phi_\pm\rangle$ interacting with $g=J$ with relative position $\mathbf{n}_{12}=(0,1)$ [$(1,1)$]. (e–f) [(g–h)] Imaginary part of the unstable poles for the symmetric/antisymmetric component $\Sigma_\pm$ for two QEs coupled with $g=J$ for $\mathbf{n}_{12}=(0,1)$ [$(1,1)$] respectively.
</div>
</div>

### PRA Fig. 10 — 2D Two-Emitter Diagonal Dynamics and Emergent 1D Emission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 10](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig10.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig10.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 10](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig10.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 10):** (a–b) Symmetric/Antisymmetric population $|C_\pm(t)|^2$ for two QEs with $g=0.1J$ and $\Delta=0$ for different positions $\mathbf{n}_{12}=(n,n)$ along the diagonal as depicted in the legend. (c–d) Corresponding bath population of the upper panels for $\mathbf{n}_{12}=(4,4)$ at a time $tJ=100$.
</div>
</div>

### PRA Fig. 11 — 2D Two-Emitter Super- and Subradiant Pole Positions and Residues

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 11](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig11.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig11.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 11](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig11.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 11):** (a) [(b)] Imaginary [Real] part of super/subradiant pole with solid/dashed lines compared to a single QE as a function of $\mathbf{n}_{12}=(n,n)$ for 8 logarithmically spaced values of $g/J$ ranging from $5\times 10^{-4}$ to $10^{-1}$. Dotted lines in (a) show the sum of super- and subradiant decay rates. (c–d) Corresponding residue of super/subradiant poles for panels (a–b).
</div>
</div>

### PRA Fig. 12 — Asymptotic Logarithmic Scaling of the 2D Subradiant Pole

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 12](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig12.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig12.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 12](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig12.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig12.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 12):** Imaginary part of the subradiant pole of two QEs with positions $\mathbf{n}_{12}=(2n,2n)$ for $g/J=10^{-4},10^{-3},10^{-2},10^{-1}$. Markers correspond to the numerical solution of the pole equation, whereas solid lines correspond to the asymptotic logarithmic expansion.
</div>
</div>

### PRA Fig. 13 — Four-Emitter Perfect Subradiance and Bound-State Residue

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 13](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig13.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig13.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 13](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig13.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig13.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 13):** (a) Population dynamics $|C_4(t)|^2$ for four QEs with $\Delta=0$, $g=0.05J$ and positions as depicted in the legend. (b) Bath population in real space at $tJ=1000$, showing photon trapping in the square spanned by the QEs for $n=8$. (c) $|C_4(\infty)|^2$ as a function of $n$ for $g/J=0.05$ compared against the analytical bound-state residue $|R_4|^2$.
</div>
</div>

### PRA Fig. 14 — Many-Emitter Non-Markovian Superradiance

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 14](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig14.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig14.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 14](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig14.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig14.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 14):** (a) $|C_{N_e}(t)|^2$ for $g=0.1J$ for $N_e = 1\text{–}15$ at positions $\mathbf{n}_j=(2j,2j)$ ($j=0,\dots,N_e-1$). Inset: logarithmic scale showing non-Markovian dynamics. (b) $\Gamma_{N_e}/\Gamma_1$ for $g/J=0.05, 0.075, 0.1$ defined by $|C_{N_e}(t=1/\Gamma_{N_e})|^2 = e^{-1}$.
</div>
</div>

### PRA Fig. 15 — Bath-Loss Robustness of the Four-Emitter Subradiant State

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1705.06677 Fig. 15</div>
<div class="fig-pane-canvas" markdown="1">

[![Published PRA Fig. 15](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig15.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/orig_1705_06677_fig15.webp)

</div>
</div>
<div class="fig-pane fig-pane--repro" markdown="1">
<div class="fig-pane-label">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![Reproduced PRA Fig. 15](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig15.webp)](../../assets/benchmarks/gonzalez_tudela_2017_structured_bath/repro_1705_06677_fig15.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">
**Original caption (arXiv:1705.06677 Fig. 15):** (a) Optical-lattice realization schematic in the paper. (b) Impact of bath loss $\kappa$ on the dynamics of the perfect subradiant state of four emitters at $n=1$, $g=0.1J$, $\Delta=0$ for several $\kappa$ values.
</div>
</div>
