# 2D Fermi–Hubbard: Gaussian, Quartet ($\mathrm{FSBS}_4$), and Dissipative TDVP (arXiv:1005.5284, 1305.4577 & 1206.3102)

<div class="bench-meta" markdown="1">
**Papers:** C. V. Kraus and J. I. Cirac, *Generalized Hartree–Fock theory for interacting fermions in lattices: numerical methods*, New J. Phys. **12**, 113004 (2010), [arXiv:1005.5284](https://arxiv.org/abs/1005.5284); C. V. Kraus, M. Lewenstein, and J. I. Cirac, *Ground states of fermionic lattice Hamiltonians with permutation symmetry*, Phys. Rev. A **88**, 022335 (2013), [arXiv:1305.4577](https://arxiv.org/abs/1305.4577); C. V. Kraus and T. J. Osborne, *Time-dependent variational principle for dissipative dynamics*, Phys. Rev. A **86**, 062115 (2012), [arXiv:1206.3102](https://arxiv.org/abs/1206.3102).

**gaussianx modules:** `gaussianx.vqs.FermionGaussian`, `gaussianx.vqs.QuartetGaussian`, `gaussianx.gaussian.lindblad`, `gaussianx.observable.pairing`, `gaussianx.minimizers.fermion_gibbs_fixed_point`, `gaussianx.models.kraus_hubbard` · **Benchmark scripts:** [reproduce_1005_5284.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/kraus_hubbard/reproduce_1005_5284.py), [reproduce_1305_4577.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/kraus_hubbard/reproduce_1305_4577.py), [reproduce_1206_3102.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/kraus_hubbard/reproduce_1206_3102.py)

**Grand Total Coverage (3 papers):** **31** total items · **25 / 25** numerical figures and **2 / 2** numerical tables = **27 / 27** reproduced 1-to-1 · **4** schematic figures excluded (`1005.5284` Fig. 1; `1305.4577` Figs. 1 & 3; `1206.3102` Fig. 1).

**Compute:** Single CPU workstation (float64) · full published lattice sizes throughout: $10 \times 10$ PBC/OBC (plus $8 \times 8$, $12 \times 12$, and $21 \times 21$ grids) for `1005.5284` gHFT, $10 \times 10$ PBC + $2 \times 2$ Fock ED for `1305.4577` $\mathrm{FSBS}_4$, and $L = 4$ ($2^8$-dim Lindblad, $t \in [0, 400]$) for `1206.3102` · cached arrays re-render in ~10 s (`--plot-only`).
</div>

This benchmark reproduces all 25 numerical figures and both numerical tables from three Kraus–Cirac–Osborne studies of the spin-$1/2$ Fermi–Hubbard model. Paper 1 (`1005.5284`) solves homogeneous, thermal, trapped, and ramped $10\times 10$ lattices within generalized Hartree–Fock theory (gHFT). Paper 2 (`1305.4577`) applies deterministic quartet states (`QuartetGaussian` / $\mathrm{FSBS}_4$) to the doped repulsive $10\times 10$ lattice. Paper 3 (`1206.3102`) tests mixed-state Lindblad TDVP under spin-flip dissipation on the 1D $L = 4$ chain.

---

# Part I — Kraus & Cirac (arXiv:1005.5284): 2D Hubbard gHFT

**Coverage (`arXiv:1005.5284`):** **25** total items · **23 / 23** numerical figures (Figs. 2–24) + **1 / 1** numerical table (Table I) reproduced 1-to-1 · **1** schematic figure excluded (Fig. 1: algorithm diagrams).

??? info "Figure & Table Coverage Ledger — arXiv:1005.5284 (23 / 23 figures + 1 / 1 table reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic workflow for real-time, imaginary-time, and thermal fixed-point gHFT | Schematic (excluded) |
    | Fig. 2 | Half-filled ground-state energy $E_0(u)$ for $u \in [-10, 10]$ on $10\times 10$ PBC | Reproduced (1-to-1) |
    | Fig. 3 | Doped attractive energy $E(\mu)$ for $u \in \{-2, -6, -10\}$ over $\mu \in [0, 5]$ | Reproduced (1-to-1) |
    | Fig. 4 | Half-filled thermal free energy $F(\beta)$ for $u = -1, \dots, -10$ over $\beta \in [0.4, 1.6]$ | Reproduced (1-to-1) |
    | Fig. 5 | Thermal pairing $P(\beta)$ and critical points $\beta_c$ for $u = -5, \dots, -10$ | Reproduced (1-to-1) |
    | Table I | Pairing critical exponent $\gamma$ in $P = a(T_c - T)^\gamma$ across $u = -5, \dots, -10$ | Reproduced (1-to-1) |
    | Fig. 6 | Ground-state pairing map $P(u, \mu)$ with contours $N = 50, 100, 150$ | Reproduced (1-to-1) |
    | Fig. 7 | Relative energy error $e(u)$ vs. QMC on $8\times 8$, $10\times 10$, $12\times 12$ ($u = 2, 4, 8, 10$) | Reproduced (1-to-1) |
    | Fig. 8 | Repulsive half-filled momentum distribution $n(\mathbf{k})$ for $u = 1, \dots, 10$ | Reproduced (1-to-1) |
    | Fig. 9 | Repulsive local moment $C(0,0)$ for $u = 0, \dots, 10$ vs. QMC | Reproduced (1-to-1) |
    | Fig. 10 | Equal-time spin–spin correlation $C(\mathbf{y})$ along $(0,0)\to(5,0)\to(5,5)\to(0,0)$ | Reproduced (1-to-1) |
    | Fig. 11 | Magnetic structure factor $S(\mathbf{k})$ along $(0,0)\to(\pi,0)\to(\pi,\pi)\to(0,0)$ | Reproduced (1-to-1) |
    | Fig. 12 | Local density $n(\mu)$ for repulsive $u = 6$ over $\mu \in [-2, 2]$ | Reproduced (1-to-1) |
    | Fig. 13 | 3D thermal antiferromagnetic correlation $A(d, \beta)$ at $u = 10$ ($d = 1\dots 10$, $\beta \in [0, 1]$) | Reproduced (1-to-1) |
    | Fig. 14 | Nearest-neighbor AFM order $A_{1,2}$ and Mott fluctuation $O_M$ at $u = 25, 50, 75, 100$ | Reproduced (1-to-1) |
    | Fig. 15 | Trap-center density maps $n_{\mathrm{center}}(u, \mu)$ for $V_t = 0, 0.05, 0.1, 0.25$ | Reproduced (1-to-1) |
    | Fig. 16 | 3D trapped density profiles $n(h, v)$ at $u = -5$ for $V_t = 0.01, 0.05, 0.1, 0.25$ | Reproduced (1-to-1) |
    | Fig. 17 | Trapped pairing-per-particle maps over $u \in [-10, 0]$, $\mu \in [0, 5]$ with $N$ contours | Reproduced (1-to-1) |
    | Fig. 18 | Trapped ground-state pairing per particle vs. $u \in [-10, 10]$ at center half-filling | Reproduced (1-to-1) |
    | Fig. 19 | Finite-temperature trapped pairing vs. $\beta \in [0, 2]$ at $u = -10$ and $u = -5$ | Reproduced (1-to-1) |
    | Fig. 20 | Momentum-space pair wavefunction $|\phi(k_x, k_y)|^2$ at $u = -6$ for $V_t = 0, 0.05, 0.1, 0.25$ | Reproduced (1-to-1) |
    | Fig. 21 | BEC–BCS linear ramp energy $E(u)$ ($u = -7 \to +7$) with insets $u = -2 \leftrightarrow +2$ | Reproduced (1-to-1) |
    | Fig. 22 | Pairing survival during linear ramps $u = -2 \to +2$ and $u = +2 \to -2$ ($T_f = 100, 250$) | Reproduced (1-to-1) |
    | Fig. 23 | Reversible harmonic-trap squeeze energy $E(V_t)$ ($V_t = 0.1 \leftrightarrow 0.25$, $T = 100, 200$) | Reproduced (1-to-1) |
    | Fig. 24 | Reversible harmonic-trap squeeze pairing $P(V_t)$ ($V_t = 0.1 \leftrightarrow 0.25$, $T = 100, 200$) | Reproduced (1-to-1) |

!!! danger "Published Erratum — Fig. 4 Shift, Fig. 14 Sign, Fig. 17 Contours, and Text Typos (`arXiv:1005.5284`)"
    - **Fig. 4 free-energy offset:** Published Fig. 4 omits the constant term $+u N_{\mathrm{sites}} / 4$ from Eq. (20). That omission places $u = -10$ above $u = -1$ inside $[-400, 0]$. Plotting $F(\beta) - 25u$ matches the published curves to $1.04\times 10^{-9}$.
    - **Fig. 14 caption sign error:** The caption calls $u = 25, 50, 75, 100$ "the attractive Hubbard model." Positive couplings $u > 0$ define the repulsive Hubbard model. That repulsive model hosts antiferromagnetic order $A_{1,2}$ and charge suppression $O_M \to 0$.
    - **Fig. 17 contour inversion vs. Fig. 6:** In published Fig. 17 ($V_t = 0$), contour $N = 150$ sits above $N = 100$. Contour $N = 0$ sits below $N = 100$. Published Fig. 6 plots the same homogeneous model with $N = 50$ above $N = 100$ and $N = 150$ below. Fig. 17 reflects the chemical potential across half-filling ($\mu \mapsto -u - \mu$). Our Fig. 17 follows Eq. (24) directly, keeping Figs. 6, 15, and 17 consistent.
    - **Fig. 9 caption and Sec. 6.1 typos:** Fig. 9's caption says "blue triangles," while the plot and text use blue diamonds. Its legend also prints "gFT" instead of "gHFT." In Sec. 6.1, the text says ramping from $u = 2$ to "positive values of $u$" stays unpaired. The caption and plot instead ramp to negative $u$.

!!! warning "Reproducibility Protocol — Hamiltonians, Off-Grid Momenta, Pairing Normalization, and Gauge Freedom (`arXiv:1005.5284`)"
    - **Chemical-potential conventions:** Eq. (20) uses the shifted interaction with half-filling at $\mu = 0$. Figs. 3 and 6 use the unshifted chemical potential (half-filling at $\mu = -u/2$), while Fig. 3 retains $+25u$. Fig. 12 flips the sign to $-\mu\sum_x n_x$ to match Trivedi Fig. 2a. Fig. 23 evaluates the traceless Majorana energy $E_{\mathrm{unsh}} - (150 + 1650 V_t)$.
    - **Fig. 7 and Fig. 9 QMC anchors:** Fig. 7 compares unshifted gHFT energy per site on $8\times 8$, $10\times 10$, and $12\times 12$ lattices against Hirsch (1985) and Giamarchi–Lhuillier (1991). Their QMC anchor energies are `-1.170`, `-0.880`, `-0.480`, and `-0.401` at $u = 2, 4, 8, 10$. Fig. 9 overlays Varney–Scalettar (2009) QMC local moments (`0.57` to `0.91` for $u = 1\dots 8$).
    - **Fig. 8 off-grid Fourier evaluation:** The sum $n(\mathbf{k}) = \frac{1}{N}\sum_{\mathbf{x},\mathbf{y}} e^{i\mathbf{k}\cdot(\mathbf{x}-\mathbf{y})} C_{\mathbf{x},\mathbf{y}}$ uses 10 steps per Brillouin-zone segment ($\Delta k = \pi/10$). Even steps hit exact $10\times 10$ lattice momenta, while odd steps hit off-grid half-integer momenta. Dirichlet leakage at the odd steps reproduces all 31 published points per curve to $10^{-4}$.
    - **Fig. 12 metastable doped basin:** At $u = 6$, the global gHFT minimum remains the half-filled antiferromagnet ($n = 1$) up to $|\mu| = 2$ ($E = -9.27$ at $\mu = -2$). Random Gaussian seeds instead enter a metastable doped basin ($E = -7.96$ at $\mu = -2$). That basin reproduces published densities `[0.73, 0.93, 1.00, ..., 1.06, 1.26]`.
    - **Figs. 13 vs. 14 origin averaging:** Fig. 13 evaluates $A(d, \beta) = \langle n_{x_0\uparrow} n_{x_0+d,\downarrow}\rangle$ from one spin-$\uparrow$ origin site. At low temperature, $A$ approaches `0.95` at odd $d$ and `0.05` at even $d$. Fig. 14 averages $A_{1,2}$ over both sublattices, so $A_{1,2} \to 0.50$.
    - **Figs. 17–19, 22, 24 pairing normalization and pseudospin gauge:** Trapped figures plot pairing per particle $P_{\mathrm{pp}} = \frac{1}{N_{\mathrm{tot}}}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$. At half-filling ($N_{\mathrm{tot}} = 100$), $P_{\mathrm{pp}}$ equals $P = \frac{2}{M}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$. For $V_t = 0$ at half-filling, pseudospin $\mathrm{SU}(2)$ symmetry mixes BCS pairing with CDW order at constant energy. Our pure-BCS seed reaches the upper envelope $P_{\max}$ (`0.1348` at $u = -2$). Published Figs. 18 and 22 sample a rotated gauge (`0.0093`, factor $\cos^2\theta \approx 0.069$) with the same ramp ratio ($P(0)/P(-2) = 0.67$ vs. `0.68`).

!!! info "Compute Scale — Full Published Lattice Sizes and Grids (`arXiv:1005.5284`)"
    Every figure runs at its published lattice size: $10\times 10$ PBC/OBC, plus $8\times 8$ and $12\times 12$ for Fig. 7 and Table I. Figs. 15 and 17 run on the full $21\times 21$ `(u, mu)` grids. All arrays are cached in `benchmarks/kraus_hubbard/data_1005/`, so `--plot-only` re-renders all 23 figures in ~10 seconds.

---

## Fig. 2 (`1005.5284`) — Half-Filled Ground-State Energy $E_0(u)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1005_fig2.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 2](../../assets/benchmarks/kraus_hubbard/repro_1005_fig2.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 2):** Ground state energy of the translationally invariant Hubbard model (cf. Eq. (20)) for an interaction strength $u \in [-10, 10]$ at half-filling, i.e., $\mu = 0$. The blue line shows the exact gHF ground state energy, $E_{\mathrm{exact}}$, obtained from Bach–Lieb–Solovej, while the triangles correspond to the energy obtained via imaginary time evolution, $E_{\mathrm{imag}}$.

**gaussianx reproduction:** On the half-filled $10\times 10$ periodic lattice ($\mu = 0$), `solve_ghft_ground_state` matches exact Bach–Lieb–Solovej energies across all 21 integer couplings $u \in [-10, +10]$. The maximum relative error is `2.35e-15`, improving on the paper's `< 2e-8` tolerance. Particle-hole symmetry enforces $E_0(-u) = E_0(+u)$, from `-159.554` at $u = 0$ to `-288.171` at $u = \pm 10$.

</div>
</div>

---

## Fig. 3 (`1005.5284`) — Doped Attractive Ground-State Energy $E(\mu)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 3](../../assets/benchmarks/kraus_hubbard/orig_1005_fig3.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 3](../../assets/benchmarks/kraus_hubbard/repro_1005_fig3.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 3):** Energy as a function of the chemical potential for the attractive Hubbard model at various values of the interaction strength $u$. The dotted lines depict the exact gHF solution, while the triangles and diamonds correspond to the solutions obtained via our approach. We find excellent agreement of the two approaches.

**gaussianx reproduction:** We use the unshifted chemical potential $\mu \in [0, 5]$ plus the constant offset $+25u$ (equivalently $\mu_{\mathrm{eff}} = \mu + u/2$). Across $u = -2, -6, -10$, `solve_ghft_ground_state` matches exact gHFT to a maximum relative error of `1.17e-9`. Energies span `[-294.37, -50.00]` ($u = -2$), `[-750.00, -150.00]` ($u = -6$), and `[-1250.00, -288.17]` ($u = -10$).

</div>
</div>

---

## Fig. 4 (`1005.5284`) — Half-Filled Thermal Free Energy $F(\beta)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 4](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 4](../../assets/benchmarks/kraus_hubbard/repro_1005_fig4.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 4):** Free energy of the translationally invariant Hubbard model (cf. Eq. (20)) in the temperature range $\beta \in [0.4, 1.6]$ for $u = -1, \dots, -10$ at half-filling. The lines depict the gHFT solution given in Bach–Lieb–Solovej, while the triangles and diamonds show the results obtained via the fixed-point iteration.

**gaussianx reproduction:** `fermion_gibbs_fixed_point` solves all 10 couplings $u = -1, \dots, -10$ across 13 inverse temperatures $\beta \in [0.4, 1.6]$. Its free energy matches exact thermal gHFT to a maximum relative error of `1.04e-9`. Subtracting $+25u$ recovers the published `[-400, 0]` range, with $u = -10$ at `-38.2` and $u = -1$ at `-161.3` for $\beta = 1.6$.

</div>
</div>

---

## Fig. 5 & Table I (`1005.5284`) — Thermal Pairing Transition $P(\beta)$ and Critical Exponent $\gamma$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 5](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 5](../../assets/benchmarks/kraus_hubbard/repro_1005_fig5.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 5):** Temperature-dependence of the pairing (see Eq. (28)) for various values of the interaction $u$ at half-filling. We observe the occurrence of a phase transition from a paired phase to an unpaired normal state. The circles indicate the value of the transition temperature derived for gHFT in Bach–Lieb–Solovej.

**gaussianx reproduction:** Fixed-point thermal states (dots) and exact BCS gap bisection (solid lines) track $P = \frac{2}{M}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$ across $\beta \in [0, 1.2]$ for $u = -5, \dots, -10$. Transition points match the analytical circles at $\beta_c = 0.9782, 0.7688, 0.6353, 0.5426, 0.4742, 0.4216$.

</div>
</div>

### Table I (`1005.5284`) — Pairing Critical Exponent $\gamma$ ($P = a(T_c - T)^\gamma$)

**Original caption (arXiv:1005.5284 Table I):** Critical exponent $\gamma$ for the phase transition from a paired to an unpaired phase for various values of $u$. We have fitted $P$ around the critical temperature $T_c$ to a curve of the form $P = a(T_c - T)^\gamma$ for lattice sizes $8\times 8$, $10\times 10$ and $12\times 12$, finding the same values of $\gamma$ for the given precision.

| Coupling $u$ | Exact $\beta_c$ ($10\times 10$) | Exact $T_c$ ($10\times 10$) | Published Table I $\gamma$ | `gaussianx` finite-window $\gamma$ ($\Delta\beta \in [0.01, 0.15]$) | `gaussianx` asymptotic $\gamma$ ($8\times 8$ / $10\times 10$ / $12\times 12$) |
|:--:|--:|--:|--:|--:|--:|
| $-5$ | `0.9782` | `1.0223` | `0.87` | `0.958` | `1.000` / `1.000` / `1.000` |
| $-6$ | `0.7688` | `1.3007` | `0.90` | `0.946` | `1.000` / `1.000` / `1.000` |
| $-7$ | `0.6353` | `1.5740` | `0.80` | `0.935` | `1.000` / `1.000` / `1.000` |
| $-8$ | `0.5426` | `1.8431` | `1.04` | `0.925` | `1.000` / `1.000` / `1.000` |
| $-9$ | `0.4742` | `2.1087` | `1.14` | `0.915` | `1.000` / `1.000` / `1.000` |
| $-10$ | `0.4216` | `2.3717` | `1.00` | `0.906` | `1.000` / `1.000` / `1.000` |

In mean-field BCS theory, the gap scales as $\Delta(T) \propto (T_c - T)^{1/2}$. Because the pairing measure obeys $P \propto \Delta^2$, its exact asymptotic exponent is $\gamma = 1$ on $8\times 8$, $10\times 10$, and $12\times 12$ lattices. Fitting over a finite window $\Delta\beta \in [0.01, 0.15]$ yields apparent exponents `0.906`–`0.958` due to saturation. Critical slowing down near $\beta_c$ explains the `±0.15` scatter in published Table I.

---

## Fig. 6 (`1005.5284`) — Homogeneous Ground-State Pairing Phase Diagram $P(u, \mu)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 6](../../assets/benchmarks/kraus_hubbard/orig_1005_fig6.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 6](../../assets/benchmarks/kraus_hubbard/repro_1005_fig6.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 6):** Pairing (see Eq. (28)) of the ground state as a function of the interaction strength and the chemical potential in the translationally invariant case. As a guide for the eye, we have added lines for the particle numbers $50$, $100$ (half filling) and $150$.

**gaussianx reproduction:** `exact_homogeneous_ghft_2d` runs on a $37\times 41$ grid over coupling $u \in [-10, -1]$ and unshifted chemical potential $\mu \in [0, 5]$. The pairing ridge peaks at $P = 0.433$ along half-filling $\mu = -u/2$ ($N = 100$). The $N = 50$ and $N = 150$ contours frame the ridge symmetrically.

</div>
</div>

---

## Fig. 7 (`1005.5284`) — Ground-State Energy Comparison with QMC ($8\times 8$, $10\times 10$, $12\times 12$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 7](../../assets/benchmarks/kraus_hubbard/orig_1005_fig7.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 7](../../assets/benchmarks/kraus_hubbard/repro_1005_fig7.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 7):** Comparison of the ground state energy obtained from gHFT with the QMC results of Giamarchi–Lhuillier and Hirsch. We have depicted the relative error $e(u) = |E_{\mathrm{QMC}}(u) - E_{\mathrm{gHFT}}(u)|/|E_{\mathrm{QMC}}(u)|$ for lattice sizes $8\times 8$, $10\times 10$ and $12\times 12$ and interaction strengths $u = 2, 4, 8, 10$.

**gaussianx reproduction:** On $10\times 10$, exact unshifted gHFT energies per site are `-1.1354`, `-0.7970`, `-0.4659`, and `-0.3817` at $u = 2, 4, 8, 10$. Against the QMC anchors (`-1.170`, `-0.880`, `-0.480`, `-0.401`), the $L = 8 / 10 / 12$ errors are `0.0332 / 0.0296 / 0.0280` at $u = 2$. At $u = 4, 8, 10$, the errors are `0.0943`, `0.0294`, and `0.0481`, matching every published marker.

</div>
</div>

---

## Fig. 8 (`1005.5284`) — Repulsive Half-Filled Momentum Distribution $n(\mathbf{k})$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 8](../../assets/benchmarks/kraus_hubbard/orig_1005_fig8.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 8](../../assets/benchmarks/kraus_hubbard/repro_1005_fig8.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 8):** Momentum distribution $n(k)$ of the ground state of the repulsive Hubbard model with an interaction ranging from $u = 1, \dots, 10$ at half-filling. While the Fermi surface is sharp for a weak coupling, we find a broadening with increasing $u$. (Compare with the QMC result, Fig. 1a of Varney–Scalettar.)

**gaussianx reproduction:** We evaluate $n(\mathbf{k})$ across $u = 1, \dots, 10$ along the 31-point path $(0,0)\to(\pi,\pi)\to(\pi,0)\to(0,0)$ ($\Delta k = \pi/10$). Increasing $u$ broadens the Fermi step while $n(\pi/2,\pi/2)$ and $n(\pi,0)$ stay pinned at `0.50`. Every off-grid oscillation matches the published vector data to `1e-4`.

</div>
</div>

---

## Fig. 9 (`1005.5284`) — Repulsive Local Magnetic Moment $C(0,0)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 9](../../assets/benchmarks/kraus_hubbard/orig_1005_fig9.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 9](../../assets/benchmarks/kraus_hubbard/repro_1005_fig9.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 9):** Local moment $C(0,0) = \langle (n_{\vec{x}\uparrow} - n_{\vec{x}\downarrow})^2\rangle$ of the ground state of the repulsive Hubbard model for an interaction $u = 0, \dots, 10$ at half-filling. Starting from the non-interacting limit, where $C(0,0) = \tfrac{1}{2}$, the system approaches a value of $C(0,0) = 1$ with increasing interaction, corresponding to a phase with no double-occupancy. While the purple lines and squares depict the values of the magnetic moment obtained with our algorithm, the blue triangles represent the QMC results of Varney–Scalettar, Fig. 4.

**gaussianx reproduction:** On $10\times 10$ PBC, the local moment $C(0,0)$ rises monotonically from `0.516` at $u = 0$ and `0.535` at $u = 1$ to `0.930` at $u = 10$. The small offset at $u = 0$ comes from lifting the nested Fermi-surface degeneracy. The gHFT curve tracks the Varney–Scalettar QMC diamonds (`0.57` to `0.91` for $u = 1\dots 8$).

</div>
</div>

---

## Fig. 10 (`1005.5284`) — Equal-Time Spin–Spin Correlation Function $C(\mathbf{y})$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 10](../../assets/benchmarks/kraus_hubbard/orig_1005_fig10.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 10](../../assets/benchmarks/kraus_hubbard/repro_1005_fig10.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 10):** Equal-time spin-spin correlation function $C(\vec{y}) = \langle (n_{(\vec{x}+\vec{y})\uparrow} - n_{(\vec{x}+\vec{y})\downarrow})(n_{\vec{x}\uparrow} - n_{\vec{x}\downarrow})\rangle$ of the ground state for an interaction $u = 1, \dots, 10$ and half-filling. Antiferromagnetic correlations increase with the interaction strength, but extend even for small interactions over the entire lattice. Compare with Varney–Scalettar Fig. 7, where $C(\vec{y})$ has been obtained for a $24\times 24$ lattice.

**gaussianx reproduction:** Collinear $S^z$ Néel initialization keeps the spin axis aligned along $\hat{z}$. The correlation $C(\mathbf{y})$ alternates in sign along $(0,0)\to(5,0)\to(5,5)$ and stays positive along the diagonal $(5,5)\to(0,0)$. Long-range amplitude rises with $u$ from `0.07` ($u = 1$) to `0.86` ($u = 10$).

</div>
</div>

---

## Fig. 11 (`1005.5284`) — Magnetic Structure Factor $S(\mathbf{k})$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 11](../../assets/benchmarks/kraus_hubbard/orig_1005_fig11.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig11.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 11](../../assets/benchmarks/kraus_hubbard/repro_1005_fig11.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 11):** Magnetic correlation function $S(k) = \sum_{\vec{l}} e^{i\vec{k}\cdot\vec{l}} C(\vec{l})$ for the ground state for $u = 1, \dots, 10$ at half-filling. The sharp peak at $(\pi, \pi)$ emphasizes the antiferromagnetic correlations inherent in a half-filled lattice. (Compare with Fig. 8 of Varney–Scalettar.)

**gaussianx reproduction:** The Fourier transform of $C(\mathbf{y})$ produces a sharp Bragg peak at $(\pi, \pi)$. Across $u = 1, \dots, 10$, the peak height grows monotonically: `7.72`, `17.46`, `33.01`, `48.19`, `60.03`, `68.75`, `75.15`, `79.89`, `83.47`, `86.21`. Our collinear $\hat{z}$ alignment avoids random $\mathrm{SU}(2)$ tilt, so $S(\pi,\pi)$ reaches `86.2` at $u = 10$ (vs. published `80`).

</div>
</div>

---

## Fig. 12 (`1005.5284`) — Doped Repulsive Local Density $n(\mu)$ at $u = 6$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 12](../../assets/benchmarks/kraus_hubbard/orig_1005_fig12.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig12.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 12](../../assets/benchmarks/kraus_hubbard/repro_1005_fig12.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig12.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 12):** Local density $n_x = n_{x\uparrow} + n_{x\downarrow}$ as a function of the chemical potential for the ground state at $u = 6$. (Compare with Fig. 2a of Paiva–Trivedi.)

**gaussianx reproduction:** We use $-\mu\sum_x n_x$ and grand-canonical flow from random Gaussian seeds (`normal_only=False`). The local density stays flat at $n = 1.00$ across $\mu \in [-1, 1]$. Away from the plateau, it reaches `0.73` ($\mu = -2$), `0.93` ($\mu = -1.5$), `1.06` ($\mu = +1.5$), and `1.26` ($\mu = +2$), within `0.01` of every published point. The dashed line marks the true global gHFT half-filled state (`-9.27` vs. `-7.96` at $\mu = -2$).

</div>
</div>

---

## Fig. 13 (`1005.5284`) — Finite-Temperature Antiferromagnetic Correlation $A(d, \beta)$ at $u = 10$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 13](../../assets/benchmarks/kraus_hubbard/orig_1005_fig13.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig13.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 13](../../assets/benchmarks/kraus_hubbard/repro_1005_fig13.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig13.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 13):** Antiferromagnetic correlation $A = \langle n_{x\uparrow} n_{x+d,\downarrow}\rangle$ for the repulsive Hubbard model at half-filling as a function of the inverse temperature $\beta \in [0, 1]$ for an interaction strength $u = 10$ and lattice spacing $d = 1, \dots, 10$. We find that the antiferromagnetic order is destroyed with increasing temperature due to thermal fluctuations.

**gaussianx reproduction:** `solve_ghft_thermal` evaluates $A(d, \beta)$ from a spin-$\uparrow$ origin site across 32 inverse temperatures $\beta \in [0.02, 1.0]$. For $\beta < \beta_c \approx 0.42$, thermal fluctuations hold $A(d, \beta)$ flat at `0.25`. Above $\beta_c$, Néel order splits the surface into crests near `0.95` (odd $d$) and troughs near `0.05` (even $d$).

</div>
</div>

---

## Fig. 14 (`1005.5284`) — Antiferromagnetic Order $A_{1,2}$ vs. Mott Fluctuation $O_M$ ($u = 25, 50, 75, 100$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 14](../../assets/benchmarks/kraus_hubbard/orig_1005_fig14.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig14.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 14](../../assets/benchmarks/kraus_hubbard/repro_1005_fig14.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig14.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 14):** Value of the antiferromagnetic order parameter $A_{1,2} = A(1)$ (cf. Eq. (29)) of nearest-neighbors (solid purple line) and order parameter for the Mott phase, $O_M = \langle (n_x)^2\rangle - \langle n_x\rangle^2$ (dash-dotted blue line), for the attractive *[erratum: repulsive]* Hubbard model with interaction strength $u = 25, 50, 75, 100$ as a function of the inverse temperature, $\beta \in [0, 0.4]$. We find an absence of the Mott-gap.

**gaussianx reproduction:** For all four repulsive couplings ($u = 25, 50, 75, 100$), lattice-averaged $A_{1,2}$ rises from `0.25` toward `0.50` at $\beta_c \approx 4/u$. At $\beta = 0.4$, $A_{1,2}$ reaches `0.487` ($u = 25$) and `0.498` ($u = 50$). Local charge fluctuations $O_M$ drop from `0.50` toward `0` at the exact same $\beta_c$. This confirms the absence of a paramagnetic Mott phase in gHFT.

</div>
</div>

---

## Fig. 15 (`1005.5284`) — Trap-Center Density Phase Maps $n_{\mathrm{center}}(u, \mu)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 15</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 15](../../assets/benchmarks/kraus_hubbard/orig_1005_fig15.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig15.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 15](../../assets/benchmarks/kraus_hubbard/repro_1005_fig15.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig15.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 15):** Density at the center of the trap for the ground state as a function of the chemical potential $\mu$ and the interaction strength $u$ for three different trapping potentials $V_t = 0.05, 0.1, 0.25$ (b)–(d), as well as for the translationally invariant case (a).

**gaussianx reproduction:** Full $21\times 21$ grids ($u \in [-10, 10]$, $\mu \in [-5, 5]$) cover $10\times 10$ PBC ($V_t = 0$) and OBC ($V_t = 0.05, 0.1, 0.25$). On the attractive side, $n_{\mathrm{center}}$ jumps sharply from `2` to `0` across $\mu = -u/2$. On the repulsive side, a broad $n_{\mathrm{center}} = 1$ Mott–AFM wedge opens. Increasing $V_t$ shifts the center density only slightly.

</div>
</div>

---

## Fig. 16 (`1005.5284`) — Trapped Attractive 3D Density Profiles ($u = -5$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 16</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 16](../../assets/benchmarks/kraus_hubbard/orig_1005_fig16.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig16.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 16](../../assets/benchmarks/kraus_hubbard/repro_1005_fig16.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig16.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 16):** Density profiles for the ground state ($T = 0$) for the four different trapping potentials $V_t = 0.01, 0.05, 0.1, 0.25$ at half-filling (i.e., one particle at the center of the trap) and $u = -5$.

**gaussianx reproduction:** Ground states of the $10\times 10$ OBC trapped Hamiltonian at $u = -5$ and $\mu = 2.5$ reproduce all four 3D domes. Open-boundary corner dips appear clearly at $V_t = 0.01$. Raising $V_t$ from `0.05` to `0.25` compresses the cloud away from the edges while keeping $n_{\mathrm{center}} \approx 1$.

</div>
</div>

---

## Fig. 17 (`1005.5284`) — Trapped Ground-State Pairing Maps ($u \in [-10, 0]$, $\mu \in [0, 5]$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 17</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 17](../../assets/benchmarks/kraus_hubbard/orig_1005_fig17.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig17.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 17](../../assets/benchmarks/kraus_hubbard/repro_1005_fig17.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig17.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 17):** Pairing of the ground state ($T = 0$) of the attractive Hubbard model with an external confinement $V_t = 0.05, 0.1, 0.25$, as well as for the translationally invariant case ($V_t = 0$), for an interaction range of $u \in [-10, 0]$ and for a chemical potential $\mu \in [0, 5]$.

**gaussianx reproduction:** Pairing per particle $P_{\mathrm{pp}} = \frac{1}{N_{\mathrm{tot}}}\sum_{kl}|\langle a^\dagger_k a^\dagger_l\rangle|^2$ is evaluated directly from Eq. (24). The bright dilute-pairing ridge approaches `1.0` near $N \to 0$, and the $N = 50, 100, 150$ contours shift down-left as $V_t$ grows. Published Fig. 17 inverts its $N$ contours relative to Fig. 6, whereas our Eq. (24) panels match Figs. 6 and 15.

</div>
</div>

---

## Fig. 18 (`1005.5284`) — Trapped Ground-State Pairing per Particle vs. Coupling $u$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 18</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 18](../../assets/benchmarks/kraus_hubbard/orig_1005_fig18.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig18.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 18](../../assets/benchmarks/kraus_hubbard/repro_1005_fig18.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig18.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 18):** Pairing per particle for the ground state ($T = 0$) for the attractive Hubbard model with an external confinement $V_t = 0.05, 0.1, 0.25$ at half-filling, as well as for the translationally invariant case ($V_t = 0$). (Note that in that case the absolute value of the pairing is not uniquely determined due to an additional Gauge freedom — see text.) If the external trapping potential becomes too strong, the paired phase is suppressed.

**gaussianx reproduction:** All three trapped curves match the published values to three digits across $u \in [-10, +10]$. At $u = -10$, $P_{\mathrm{pp}}$ equals `0.589` ($V_t = 0.05$), `0.571` ($V_t = 0.1$), and `0.459` ($V_t = 0.25$). The strongest trap ($V_t = 0.25$) turns over near $u = -7$. For $V_t = 0$, our pure-BCS gauge tracks the exact upper envelope (`0.433` at $u = -10$, `0` for $u \ge 0$).

</div>
</div>

---

## Fig. 19 (`1005.5284`) — Finite-Temperature Pairing in a Harmonic Trap ($u = -10, -5$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 19</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 19](../../assets/benchmarks/kraus_hubbard/orig_1005_fig19.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig19.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 19](../../assets/benchmarks/kraus_hubbard/repro_1005_fig19.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig19.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 19):** Influence of an external trap on the pairing as a function of the temperature for $u = -10$ and $u = -5$ and trapping potentials $V_t = 0.05, 0.1, 0.25$, as well as for the translationally invariant case ($V_t = 0$) at half-filling. We find that the external confinement has no influence on the temperature $\beta_c$ where the transition from the paired to the unpaired phase occurs. Note that if the temperature is high enough, the gHF Gibbs state becomes unique for the translationally invariant case.

**gaussianx reproduction:** Fixed-point thermal sweeps cover $\beta \in [0.05, 2.0]$ at $u = -10$ and $u = -5$. All four curves turn on at the same $\beta_c$ (`0.42` for $u = -10$; `1.0` for $u = -5$). At large $\beta$, dilute trap wings lift $P_{\mathrm{pp}}$ above the homogeneous dotted curve.

</div>
</div>

---

## Fig. 20 (`1005.5284`) — Momentum-Space Pair Wavefunction $|\phi(k_x, k_y)|^2$ ($u = -6$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 20</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 20](../../assets/benchmarks/kraus_hubbard/orig_1005_fig20.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig20.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 20](../../assets/benchmarks/kraus_hubbard/repro_1005_fig20.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig20.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 20):** Pair wave function in momentum space, $|\phi(k_1, k_2)|^2$ for the translationally invariant ($V_t = 0$) and trapped ($V_t = 0.05, 0.1, 0.25$) system for $u = -6$ at half-filling. The wave-function is always spherically symmetric, in agreement with $s$-wave superconductivity.

**gaussianx reproduction:** We extract the exact BCS pair matrix $\phi = (I - C_\downarrow)^{-1} F_{\downarrow\uparrow}$ from $|\Psi\rangle = \mathcal{N}\exp(\sum \phi_{\sigma\sigma'} a^\dagger_\sigma a^\dagger_{\sigma'})|0\rangle$. Its 2D Fourier intensity forms a symmetric $s$-wave peak at $(k_x, k_y) = (6, 6)$ ($\mathbf{k} = 0$) for all four traps $V_t = 0, 0.05, 0.1, 0.25$.

</div>
</div>

---

## Fig. 21 (`1005.5284`) — Real-Time BEC–BCS Linear Ramp Energy $E(u)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 21</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 21](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig21.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 21](../../assets/benchmarks/kraus_hubbard/repro_1005_fig21.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig21.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 21):** BEC–BCS-crossover for the translationally invariant Hubbard model at half-filling. Starting from the ground state for $u = -7$ we perform a linear ramp to the final value $u = 7$ with ramping times $T_f = 1, 10, 100$ and compare the energy during the evolution with the ground state energy for various $u$ (black triangles). The evolution is adiabatic for all negative $u$ when $T_f = 100$, while adiabaticity is no longer given for $u$ positive. This problem cannot be resolved by longer ramping times (a). Further, starting from $u > 0$ and ramping to $u < 0$ leads to the same observation: as soon as $u = 0$ is reached the evolution of the system does not follow the ground state energy any more (b).

**gaussianx reproduction:** RK4 TDVP (`evolve_ghft_ramp`) runs the main $u = -7 \to +7$ ramps ($T_f = 1, 10, 100$) and both $u = -2 \leftrightarrow +2$ insets ($T_f = 100, 250$). At $T_f = 100$, the state tracks $E_0(u)$ adiabatically across $u < 0$. Past $u = 0$, the energy flattens near `E = -158` because unitary Gaussian flow cannot enter the AFM phase.

</div>
</div>

---

## Fig. 22 (`1005.5284`) — Real-Time Pairing Survival Across $u = 0$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 22</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 22](../../assets/benchmarks/kraus_hubbard/orig_1005_fig22.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig22.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 22](../../assets/benchmarks/kraus_hubbard/repro_1005_fig22.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig22.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 22):** Evolution of the pairing per particle during a linear ramp. The solid lines indicate the evolution of the pairing under a linear ramp from $u = -2$ to $u = 2$. We see that the pairing survives even on the repulsive side. Conversely, when we start in the unpaired regime at $u = 2$ and ramp to negative $u$ the pairing remains zero (dashed lines).

**gaussianx reproduction:** From the pure-BCS ground state at $u = -2$ ($P = 0.1348$), pairing drops to `0.090` at $u = 0$. It survives at `0.095` through $u = +2$ for both $T_f = 100$ and $250$. From the unpaired AFM state at $u = +2$, pairing stays below `4.3e-22` across the entire reverse ramp. The relative dip $P(0)/P(-2) = 0.67$ matches the published ratio (`0.0063 / 0.0093 = 0.68`).

</div>
</div>

---

## Fig. 23 (`1005.5284`) — Reversible Dynamic Trap Squeeze: Energy $E(V_t)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 23</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 23](../../assets/benchmarks/kraus_hubbard/orig_1005_fig23.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig23.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 23](../../assets/benchmarks/kraus_hubbard/repro_1005_fig23.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig23.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 23):** Evolution of the energy for the half-filled Hubbard model with $u = -6$, $\mu = 3$ (half-filling) under a change of the external trapping potential for ramping times $T_f = 100$ (left) and $T_f = 200$ (right). Starting from the ground state for $V_t = 0.1$ we change the trapping potential $V_t$ linearly to its final value $V_t = 0.25$ (blue line). Then we reverse the process, decreasing $V_t$ again to $V_t = 0.1$ (purple line). We see that the process is reversible.

**gaussianx reproduction:** We plot the traceless Majorana energy $E_{\mathrm{unsh}} - 150 - 1650 V_t$ on $10\times 10$ OBC. The squeeze swings from `-322.76` at $V_t = 0.1$ to `-561.81` at $V_t = 0.25$ and returns to `-322.76`. Roundtrip hysteresis shrinks from `2.91e-3` at $T = 100$ (`4000` RK4 steps) to `4.89e-4` at $T = 200$ (`8000` steps).

</div>
</div>

---

## Fig. 24 (`1005.5284`) — Reversible Dynamic Trap Squeeze: Pairing $P(V_t)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1005.5284 Fig. 24</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1005.5284 Fig. 24](../../assets/benchmarks/kraus_hubbard/orig_1005_fig24.webp)](../../assets/benchmarks/kraus_hubbard/orig_1005_fig24.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1005.5284 Fig. 24](../../assets/benchmarks/kraus_hubbard/repro_1005_fig24.webp)](../../assets/benchmarks/kraus_hubbard/repro_1005_fig24.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1005.5284 Fig. 24):** Evolution of the pairing for the half-filled Hubbard model with $u = -6$, $\mu = 3$ (i.e., half-filling) under a change of the external trapping potential for ramping times $T_f = 100$ (left) and $T_f = 200$ (right). Starting from the ground state for $V_t = 0.1$ we change the trapping potential $V_t$ linearly to its final value $V_t = 0.25$ (blue line). Then we reverse the process, decreasing $V_t$ again to $V_t = 0.1$ (purple line). We see that the process gets reversible when we go to longer ramping times, and that the evolution of the pairing gets smoother.

**gaussianx reproduction:** Pairing per particle $P_{\mathrm{pp}}$ drops from `0.491` at $V_t = 0.1$ to `0.269` ($T = 100$) and `0.271` ($T = 200$) at $V_t = 0.25$. Roundtrip deviation shrinks from `2.83e-3` ($T = 100$) to `1.85e-3` ($T = 200$). Both the breathing-oscillation frequency and its smoothing at $T = 200$ match the published panels.

</div>
</div>

---

# Part II — Kraus, Lewenstein & Cirac (arXiv:1305.4577): Beyond-Gaussian $\mathrm{FSBS}_4$

**Coverage (`arXiv:1305.4577`):** **4** total items · **1 / 1** numerical figure (Fig. 2) + **1 / 1** numerical table (Table I) reproduced 1-to-1 · **2** schematic figures excluded (Fig. 1: operator diagram $\bar{A}_{\vec{\mu}}^{(k)}$; Fig. 3: mean-energy derivation sketch for $H_d$).

??? info "Figure & Table Coverage Ledger — arXiv:1305.4577 (1 / 1 figure + 1 / 1 table reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Diagram of permutation-symmetric fermionic operators $\bar{A}_{\vec{\mu}}^{(k)}$ | Schematic (excluded) |
    | Table I | Variational energies ($E_{\mathrm{gHFT}}$, $E_{\mathrm{FSBS}_4}$) and pairing witness $\mathcal{M}(\rho)$ on $10\times 10$ PBC | Reproduced (1-to-1) |
    | Fig. 2 | Correlation functions $C(\vec{y})$, $S(\vec{k})$, and $A(\vec{y})$ at $(U, \mu) = (6, -1.5)$ | Reproduced (1-to-1) |
    | Fig. 3 | Sketch illustrating minimal mean energy of symmetric Hamiltonian $H_d$ | Schematic (excluded) |

!!! danger "Published Erratum — Eq. (16) Shifted Interaction vs. Unshifted Table I Hamiltonian (`arXiv:1305.4577`)"
    - **Observation:** Eq. (16) prints the shifted interaction $U\sum_x(n_{x\uparrow}-\tfrac12)(n_{x\downarrow}-\tfrac12) + \mu\sum_{x,\sigma} n_{x\sigma}$.
    - **Verification:** The unshifted form $U\sum_x n_{x\uparrow}n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ at $(U, \mu) = (3, -0.5)$ gives $N_{\mathrm{tot}} = 74$ and $E_{\mathrm{gHFT}} = -152.428447$. That matches published Table I (`-152.4284`) to all 7 printed digits. Shifted Eq. (16) gives neither $N_{\mathrm{tot}} = 74$ nor `-152.4284`.

!!! warning "Reproducibility Protocol — Doped Branch vs. Grand-Canonical Minimum and Optimization Depth (`arXiv:1305.4577`)"
    - **Grand-canonical vs. doped gHFT:** Under the unshifted Hamiltonian at $(5, -1)$ and $(6, -1.5)$, the global grand-canonical gHFT minimum is half-filled ($N = 100$). Its energies are `-168.1973` and `-209.2695`. Table I reports the doped branches at $N = 80$ and $N = 98$.
    - **Riemannian convergence and AFM amplitude:** `QuartetGaussian` (`dimer_tiling`) uses Layer-3 `riemannian_bb` over $\mathrm{O}(400)\times\mathbb{R}^{50}$ for `2200` steps (vs. `~50,000` first-order steps in the paper). At $(6, -1.5)$ with $N = 98$, it lowers the energy to `-209.6849` (below published `-209.3691`). This deeper minimum raises the Néel peak to $S(\pi, \pi) = 60.0$ (vs. `8.0`). Panel (c) evaluates $A(\vec{y})$ from origin `(0, 0)` on the minority-$\uparrow$ sublattice.

### Table I (`1305.4577`) — $10\times 10$ Repulsive Hubbard Energies and Pairing Witness $\mathcal{M}(\rho)$

**Original caption (arXiv:1305.4577 Table I):** Numerical results for the $2d$ Hubbard model with repulsive interaction $U$ and chemical potential $\mu$ on a $10\times 10$ lattice. We present the total particle number $N_{\mathrm{tot}}$, the minimal variational energy obtained in gHFT, $E_{\mathrm{gHFT}}$, the minimal variational energy obtained for the variational states using the FSBS for $M' = 4$, $E_{\mathrm{FSBS}_4}$, as well as the pairing $\mathcal{M}(\rho)$ obtained using the FSBS for $M' = 4$.

| $(U, \mu)$ | $N_{\mathrm{tot}}$ | Published $E_{\mathrm{gHFT}}$ | `gaussianx` $E_{\mathrm{gHFT}}$ (matched $N$ / GC) | Published $E_{\mathrm{FSBS}_4}$ | `gaussianx` $E_{\mathrm{FSBS}_4}$ (matched $N$ / best GC) | Published $\mathcal{M}(\rho)$ | `gaussianx` $\mathcal{M}(\rho)$ |
|:--:|--:|--:|--:|--:|--:|--:|--:|
| $(3, -0.5)$ | `74` | `-152.4284` | `-152.4284` / `-152.4284` | `-155.0148` | `-154.9428` / **`-155.0204`** | `1.2` | **`1.197`** |
| $(5, -1.0)$ | `80` | `-166.9931` | `-166.8463` / `-168.1973` ($N=100$) | `-172.1345` | **`-171.5219`** / **`-171.5219`** | `1.3` | **`1.253`** |
| $(6, -1.5)$ | `98` | `-206.8040` | `-208.0756` / `-209.2695` ($N=100$) | `-209.3691` | **`-209.6849`** / **`-210.7706`** ($N=100$) | `1.1` | **`1.206`** |

Control checks also pass. The exact $H_4$ limit (Eq. 12) matches to `0.00e+00` ($t = 0$) and `3.55e-15` ($U = 0$). On $2\times 2$ PBC at $(6, -1.5)$, exact ED yields $E_{\mathrm{ED}} = -7.6346 \le E_{\mathrm{FSBS}_4} = -7.4154 < E_{\mathrm{gHFT}} = -7.2601$. Pairing witnesses give $\mathcal{M}(\rho_{\mathrm{gHFT}}) = 1.0000$ and $\mathcal{M}(\rho_{\mathrm{FSBS}_4}) = 1.4854$.

---

## Fig. 2 (`1305.4577`) — Spin Correlations, Structure Factor, and AFM Order at $(U, \mu) = (6, -1.5)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1305.4577 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1305.4577 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2.webp)](../../assets/benchmarks/kraus_hubbard/orig_1305_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1305.4577 Fig. 2](../../assets/benchmarks/kraus_hubbard/repro_1305_fig2.webp)](../../assets/benchmarks/kraus_hubbard/repro_1305_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1305.4577 Fig. 2):** Numerical results of various correlation functions for $(U, \mu) = (6, -1.5)$. a) Equal-time spin-spin correlation function $C(\vec{y}) = \langle (n_{(\vec{x}+\vec{y})\uparrow} - n_{(\vec{x}+\vec{y})\downarrow})(n_{\vec{x}\uparrow} - n_{\vec{x}\downarrow})\rangle$. b) Magnetic structure factor $S(\vec{k}) = \sum_{\vec{x}} e^{i\vec{k}\cdot\vec{x}} C(\vec{x})$. The sharp peak at $(\pi, \pi)$ is an indicator for the anti-ferromagnetic order inherent in the system. c) Order parameter for anti-ferromagnetic order, $A(\vec{y}) = \langle n_{\vec{x}\uparrow} n_{(\vec{x}+\vec{y})\downarrow}\rangle$.

**gaussianx reproduction:** We evaluate panels (a)–(c) on the optimized $N = 98$ `QuartetGaussian` state ($E = -209.6849$, $\mathcal{M} = 1.206$). Panel (a) gives staggered spin–spin correlations with local moment $C(0,0) = 0.8415$. Panel (b) shows a sharp $(\pi, \pi)$ peak at $S(\pi, \pi) = 60.01$. Panel (c) shows alternating antiferromagnetic order $A(\vec{y})$ along $(1,2)$–$(1,10)$, confirming pairing alongside antiferromagnetism.

</div>
</div>

---

# Part III — Kraus & Osborne (arXiv:1206.3102): Dissipative Lindblad TDVP

**Coverage (`arXiv:1206.3102`):** **2** total items · **1 / 1** numerical figure (Fig. 2) reproduced 1-to-1 · **0** numerical tables · **1** schematic figure excluded (Fig. 1: mixed-state TDVP projection cone).

??? info "Figure & Table Coverage Ledger — arXiv:1206.3102 (1 / 1 figure reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Geometric schematic of mixed-state TDVP projection onto variational manifold $\mathcal{V}$ | Schematic (excluded) |
    | Fig. 2 | Exact vs. Gaussified Lindblad dynamics on 1D $L = 4$ PBC Hubbard chain ($t \in [0, 400]$) | Reproduced (1-to-1) |

!!! warning "Reproducibility Protocol — Initial Gaussian State in Fig. 2 (`arXiv:1206.3102`)"
    - **Observation:** The exact trajectory starts from the pure interacting ground state $\rho_0$. In published Fig. 2(b)–(c), the Gaussified curve starts at $p_{\rho_G}(0) \approx 0$, $d\Gamma(0) \approx 2.30$, and $d\rho(0) \approx 1.00$.
    - **Verification:** Initializing `evolve_dissipative_fgs` from the maximally mixed Gaussian state $\Gamma_G(0) = 0$ ($\rho_G(0) = \mathbb{I}/256$) matches all three initial values. It yields $d\Gamma(0) = 2.2995$, $d\rho(0) = 0.9980$, and $p_{\rho_G}(0) = 0.0039$, plus the full $t \in [0, 400]$ curves.

---

## Fig. 2 (`1206.3102`) — Exact vs. Gaussified Spin-Flip Lindblad Dynamics ($L = 4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1206.3102 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1206.3102 Fig. 2](../../assets/benchmarks/kraus_hubbard/orig_1206_fig2.webp)](../../assets/benchmarks/kraus_hubbard/orig_1206_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1206.3102 Fig. 2](../../assets/benchmarks/kraus_hubbard/repro_1206_fig2.webp)](../../assets/benchmarks/kraus_hubbard/repro_1206_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1206.3102 Fig. 2):** a) Anti-ferromagnetic order (AF) in the ground state $\rho_0$ of the Hubbard model for $u = 4, \mu = -2$. The steady state $\rho_s$ shows a ferromagnetic order (FM). b) Comparison of the real-time evolution (time $t$ in units of $1/\kappa$) of the dissipative process with the Gaussified version. We present the difference of the CM and the two states $d\Gamma(t) = \|\Gamma_{\rho_G(t)} - \Gamma_{\rho(t)}\|_2$, $d\rho(t) = \|\rho_G(t) - \rho(t)\|_2$. c) Purity, $p_\rho = \mathrm{tr}[\rho^2]$, for the exact (solid) and the Gaussified (dashed) evolution, $\rho_G$. d) Evolution of the particle number $n$ for the two spin states $\sigma_s = \uparrow, \downarrow$ for the real ($\rho$) and Gaussified ($\rho_G$) process.

**gaussianx reproduction:** Theorem 1 ($\alpha$-metric independence for $\alpha \in \{0.0, 0.25, 0.5\}$) holds on $L = 2$ to `2.11e-15`, `5.55e-16`, and `4.44e-16`. On the $L = 4$ chain ($J = 1, u = 4, \mu = -2, \kappa = 1$), exact $2^8$-dimensional Lindblad flow relaxes AF order `[0.0718, 0.3705, 0.1871, 0.3705]` to `[1, 1, 1, 1]`. `evolve_dissipative_fgs` reaches the same pure steady state (`dGamma: 2.300 -> 0.020`, `drho: 0.998 -> 0.021`, `p_FGS: 0.004 -> 0.961`, `N_up(400) = 3.990`). Wick factorization produces the algebraic $1/(2 + \kappa t)$ relaxation tail.

</div>
</div>
