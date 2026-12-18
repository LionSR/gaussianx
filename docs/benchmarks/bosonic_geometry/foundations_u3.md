# Gaussian geometry, phases and two-impurity Kondo physics { #kahler-foundations-metaplectic-lifts-u3-filter-and-two-impurity-kondo-arxiv201015518-240911628 }

<!-- illustration: phase-space -->

In panel (b) of the diagnostics, follow the overlap with the initial state through two rotations. The markers give the exact Fock-space result.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Gaussian geometry and Kondo papers · Methods and code</summary>

**Papers:** L. Hackl and E. Bianchi, *Bosonic and fermionic Gaussian states from Kähler structures*, SciPost Phys. Core **4**, 025 (2021), [arXiv:2010.15518](https://arxiv.org/abs/2010.15518); T. Guaita, L. Hackl, and T. Quella, *Representation theory of Gaussian unitary transformations for bosonic and fermionic systems*, [arXiv:2409.11628](https://arxiv.org/abs/2409.11628); T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states* ($U_3$ parity-filter family), Annals of Physics **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).

**gaussianx modules:** `gaussianx.gaussian.metaplectic`, `gaussianx.transformations.ParityFilter`, `gaussianx.transformations.TwoSpinParityDecoupling`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [benchmarks/foundations](https://github.com/LionSR/gaussianx/tree/main/benchmarks/foundations)

**Compute:** Single CPU workstation (float64) · ~60 s for `arXiv:2409.11628` Figs. 4, 6, 8 (2.8 s for the $181 \times 181$ bosonic grid) · ~96 s for Fig. 1 foundations + $L = 20$ two-impurity Kondo · full $L = 60$ ($R = 1\text{–}16$) joint sweep on a CPU node (float64).

`gaussianx.gaussian.metaplectic` covers all three numerical figures in [arXiv:2409.11628](https://arxiv.org/abs/2409.11628) (Figs. 4, 6 and 8). Exact Fock diagonalization checks the Kähler bipartition identities in [arXiv:2010.15518](https://arxiv.org/abs/2010.15518) and the parity filter $U_3(\alpha) = \cosh\alpha + \sinh\alpha\,P$ in [arXiv:1707.05902](https://arxiv.org/abs/1707.05902). The two-impurity Kondo extension uses normal and superconducting chains of length $L=60$.

</details>

</div>

## Coverage Ledger

### arXiv:2010.15518 (SciPost Phys. Core 4, 025) — 0 numerical figures, 0 numerical tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Figs. 1–2 | Schematic (Kähler triangle; 2-out-of-3 group intersection) | Non-numerical schematic | — |
| Tables 1–5 | Analytical formula summary tables | Verified via unit tests & diagnostics | [Foundations Diagnostics](#diagnostics-kahler-bipartitions-4pi-double-cover-and-u3-parity-filter) |

### arXiv:2409.11628 — 3/3 numerical figures, 0 numerical tables

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Figs. 1, 2, 3, 5, 7 | Schematic (group intersections & double-cover fiber bundles) | Non-numerical schematic | — |
| Tables 1–2 | Conceptual summary & real Jordan normal form blocks | Non-numerical reference table | — |
| Fig. 4(a, b) | Numerical (4-mode bosonic & fermionic phase evolution) | Compared | [Figure 4](#arxiv240911628-figure-4-time-evolution-of-complex-phase) |
| Fig. 6 | Numerical (1-mode bosonic $\langle J \vert e^{a\widehat{X}+c\widehat{Z}} \vert J \rangle$) | Compared | [Figure 6](#arxiv240911628-figure-6-bosonic-metaplectic-overlap-map) |
| Fig. 8 | Numerical (2-mode fermionic $\langle J \vert e^{-i\hat{H}} \vert J \rangle$) | Compared | [Figure 8](#arxiv240911628-figure-8-fermionic-spin4-overlap-map) |

## arXiv:2409.11628 Figure 4 — Time evolution of complex phase

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 4](../../assets/benchmarks/foundations_u3/orig_2409_fig4.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared · independent random Hamiltonians</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2409.11628 Fig. 4](../../assets/benchmarks/foundations_u3/repro_2409_fig4.webp)](../../assets/benchmarks/foundations_u3/repro_2409_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 4):** Time evolution of complex phase. We plot the complex phase $\arg\langle J | e^{\widehat{K}} | J \rangle \in [-\pi, \pi]$ as a function of $t$ for randomly generated quadratic Hamiltonians $\hat{H} = i\widehat{K}$ in (a) bosonic and (b) fermionic systems. We compare our closed formulas for bosons Eq. (155) and fermions Eq. (162) as blue, dashed line with the naive formula based on the square root of Eq. (124) as orange line. The naive formula misses the branch cuts and only gives values in the interval $[-\frac{\pi}{2}, \frac{\pi}{2}]$ based on our square root definition.

**gaussianx reproduction & limits:** The script `benchmarks/foundations/reproduce_2409_figs.py` draws deterministic random 4-mode ($N = 4$) quadratic Hamiltonians over $501$ steps in $t \in [0, 10]$. It computes bosonic lifts with `metaplectic_from_generator` and fermionic lifts with `spin_from_generator`. Because the paper omits its random Hamiltonian realizations, individual curves differ in detail, yet the branch-cut structure matches. The exact double-cover lifts follow $\arg\langle J|e^{\widehat{K}}|J\rangle$ continuously across $\pm\pi/2$ on $[-\pi, \pi]$ (blue dashed). In contrast, the naive principal square root $\sqrt{\langle J|e^{\widehat{K}}|J\rangle^2}$ (orange solid) jumps discontinuously by $\pi$ at every $\pm\pi/2$ crossing. Over $t \in [0, 10]$, step-by-step `metaplectic_compose` matches single-shot `metaplectic_from_generator` to $\max|\Delta| = 1.44 \times 10^{-12}$. The 4-mode fermionic `Spin(8)` lift matches exact $16 \times 16$ Fock-space matrix exponentiation to $\max|\Delta| = 3.99 \times 10^{-15}$.

</div>
</div>

## arXiv:2409.11628 Figure 6 — Bosonic metaplectic overlap map

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 6](../../assets/benchmarks/foundations_u3/orig_2409_fig6.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($\mathrm{Mp}(2)$ lift)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2409.11628 Fig. 6](../../assets/benchmarks/foundations_u3/repro_2409_fig6.webp)](../../assets/benchmarks/foundations_u3/repro_2409_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 6):** Bosonic $\langle J | e^{\widehat{K}} | J \rangle$ for $\widehat{K} = a\widehat{X} + c\widehat{Z}$ from Eq. (189). We show $\langle J | e^{\widehat{K}} | J \rangle$, where we indicate its complex phase from Eq. (197) by color and its modulus from Eq. (196) by brightness. White height lines represent the respective modulus as indicated in the brightness legend.

**gaussianx reproduction & limits:** We evaluate the overlap on a $181 \times 181$ ($32{,}761$-point) grid over $(a, c) \in [0, 5\pi]^2$ in $2.8\,\text{s}$ on CPU. The run batches `jax.vmap(metaplectic_from_generator)` and `metaplectic_vacuum_amplitude` with $h_{\mathrm{quad}} = \operatorname{diag}(c - a,\, c + a)$. The map reproduces the timelike ($a < c$) phase oscillations, the $a = c$ light-cone boundary, and all four white modulus contours ($0.2, 0.4, 0.6, 0.8$). In the spacelike region ($a > c$), it reproduces the exponential suppression $|\langle 0|e^{a\widehat{X}}|0\rangle| = (\cosh a)^{-1/2}$. Across all $32{,}761$ points, `metaplectic_from_generator` matches both the corrected closed-form expression and truncated Fock ED to $\max|\Delta| = 2.73 \times 10^{-14}$.

!!! danger "Published Errata"
    Fock-space and metaplectic checks of Section V.A of arXiv:2409.11628 find four typos in the printed equations. Published Fig. 6 itself plots the **correct** modulus and phase.

    1. **Eq. (189):** Prints $\widehat{X} = -i(\hat{p}^2 - \hat{q}^2)/2 = \frac{i}{2}(\hat{a}^{\dagger 2} - \hat{a}^2)$. Substituting $\hat{q} = (\hat{a}+\hat{a}^\dagger)/\sqrt{2}$ and $\hat{p} = -i(\hat{a}-\hat{a}^\dagger)/\sqrt{2}$ actually gives the anti-Hermitian generator $\widehat{X} = +\frac{i}{2}(\hat{a}^{\dagger 2} + \hat{a}^2)$.
    2. **Eq. (195):** Prints $\langle J|e^{\widehat{K}}|J\rangle^{+2} = \cosh\sqrt{a^2-c^2} + \frac{ic}{\sqrt{a^2-c^2}}\sinh\sqrt{a^2-c^2}$ instead of the reciprocal $\langle J|e^{\widehat{K}}|J\rangle^{-2}$.
    3. **Eq. (196):** Labels the right-hand side $\frac{2(a^2-c^2)}{a^2 - 2c^2 + a^2\cosh(2\sqrt{a^2-c^2})}$ as $|\langle J|e^{\widehat{K}}|J\rangle|^2$, when it actually equals $|\langle J|e^{\widehat{K}}|J\rangle|^4$. Along $c = 0$, the contours of published Fig. 6 sit at $a = \operatorname{arccosh}(v^{-2}) = 1.016, 1.681, 2.519, 3.912$, so the figure plots the true modulus $v = (\text{RHS})^{1/4}$.
    4. **Eq. (197):** Drops the square on $\cos(R)$ in the denominator of the $a^2 \le c^2$ branch. The denominator should be $c + (R-c)\cos^2 R$, not $c + (R-c)\cos R$.

</div>
</div>

## arXiv:2409.11628 Figure 8 — Fermionic $\mathrm{Spin}(4)$ overlap map {#arxiv240911628-figure-8-fermionic-spin4-overlap-map}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 8](../../assets/benchmarks/foundations_u3/orig_2409_fig8.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($\mathrm{Spin}(4)$ lift)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2409.11628 Fig. 8](../../assets/benchmarks/foundations_u3/repro_2409_fig8.webp)](../../assets/benchmarks/foundations_u3/repro_2409_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 8):** Fermionic $\langle J | e^{\widehat{K}} | J \rangle$ for $\widehat{K} = -i\hat{H}$ from Eq. (220) with $\vec{n} = (n_1, 0, n_3)$. We show $\langle J | e^{\widehat{K}} | J \rangle$ from Eq. (222), where we indicate its complex phase by color and its modulus by brightness. White height lines represent the respective modulus as indicated in the brightness legend.

**gaussianx reproduction & limits:** We evaluate the overlap on a $91 \times 91$ ($8{,}281$-point) grid over $(n_1, n_3) \in [0, 5\pi]^2$. The run applies `spin_from_generator` and `spin_vacuum_amplitude` to the 2-mode BdG generator $H_{\mathrm{even}} = \frac{1}{2}(n_1 \sigma_x + n_3 \sigma_z)$. It reproduces every modulus contour lobe ($0.2, 0.4, 0.6, 0.8$) and the continuous phase winding across the plane. It also hits the exact zeros on the quasi-boundary $\mathcal{B}_G$ at $(n_1, n_3) = (\pi, 0), (3\pi, 0), (5\pi, 0)$. At those zeros, `SpinGroupElement` routes through a non-singular reference frame $T_{\mathrm{ref}}$ following Proposition 4. Across all $8{,}281$ points, `spin_from_generator` matches Eq. (222) to $\max|\Delta| = 5.29 \times 10^{-15}$ and $4 \times 4$ Fock ED to $\max|\Delta| = 1.45 \times 10^{-15}$.

!!! danger "Published Erratum"
    In Section V.B of arXiv:2409.11628, Eq. (220) writes $\hat{H} = (\vec{n}\cdot\vec{\sigma}) \oplus (\vec{r}\cdot\vec{\sigma})$. It also prints $n_2 = (x_1 - x_6)/6$ instead of $(x_1 - x_6)/2$. However, Eqs. (221)–(222) and Fig. 8 evaluate $\cos(\theta/2) - i\sin(\theta/2)\,n_3/\theta$, which comes from $\hat{H} = \frac{1}{2}(\vec{n}\cdot\vec{\sigma}) \oplus \frac{1}{2}(\vec{r}\cdot\vec{\sigma})$ (zeros at $n_1 = \pi, 3\pi, 5\pi$). `gaussianx` uses the $\frac{1}{2}$ generator to match Eq. (222) and published Fig. 8.

</div>
</div>

## Diagnostics — Kähler bipartitions, $4\pi$ double-cover, and $U_3$ parity filter {#diagnostics-kahler-bipartitions-4pi-double-cover-and-u3-parity-filter}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Verification against Fock ED (arXiv:2010.15518, 2409.11628, 1707.05902 $U_3$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Kahler Metaplectic U3](../../assets/benchmarks/foundations_u3/repro_fig1_kahler_metaplectic_u3.webp)](../../assets/benchmarks/foundations_u3/repro_fig1_kahler_metaplectic_u3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is verified:** Neither arXiv:2010.15518 nor the $U_3$ parity-filter section of arXiv:1707.05902 includes numerical figures. Here we verify three analytical results against exact Fock diagonalization. Panel (a) tests bosonic and paired-fermionic Kähler Schmidt duality on unequal 8-mode bipartitions ($|A| = 3$, $|B| = 5$). Panel (b) tests continuous $\theta \in [0, 4\pi]$ double-cover lifts via the Siegel–Cayley cocycle (`Mp(2N)`) and Robledo polynomial Pfaffian (`Spin(2N)`). Panel (c) tests $U_3(\alpha)$ cat-state observables. For unequal bipartitions, entanglement entropies obey $\max|S_A - S_B| = 9.9 \times 10^{-13}$ (boson) and $6.7 \times 10^{-14}$ (fermion). Their Schmidt spectra match within $\max|\mathrm{spec}_A - \mathrm{spec}_B| \le 2.5 \times 10^{-14}$. At $\theta = 2\pi$, covariance matrices return ($\Delta\Gamma_b = 1.1 \times 10^{-15}$), while both bosonic and fermionic overlaps equal $-1.000000000000$. They agree with Fock ED to $6.2 \times 10^{-15}$ (boson), $8.9 \times 10^{-16}$ (fermion), and $6.7 \times 10^{-16}$ (two-path interference fringe). Every $U_3(\alpha)$ expectation value matches Fock ED to $6.2 \times 10^{-15}$ across the odd-cat ($\alpha \to -\infty$) to even-cat ($\alpha \to +\infty$) range.

</div>
</div>

## Extension — Cross-paper two-impurity Kondo joint experiment (L = 60)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (cross-paper joint benchmark)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Two-Impurity Kondo Joint](../../assets/benchmarks/foundations_u3/repro_fig2_two_impurity_kondo_joint.webp)](../../assets/benchmarks/foundations_u3/repro_fig2_two_impurity_kondo_joint.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is compared:** This cross-paper test applies two-charge parity decoupling (`TwoSpinParityDecoupling`) to two impurities on $L = 60$ 1D chains across separations $R = 1\text{–}16$. The transformation uses globally $\mathrm{SU}(2)$-invariant bath $\pi$-rotations $R_\alpha = \exp(i\pi S_{\mathrm{bath}}^\alpha)$, which remain compatible with singlet pairing. We test normal baths ($U = 0$; $J = 1.4, 2.0$) and attractive superconducting baths ($U = 2.0$; $J = 1.4 < J_c^{\mathrm{YSR}}$ and $J = 2.6 > J_c^{\mathrm{YSR}}$). **Agreement & limits:** Across all $R$, the total-singlet spin sum rule $\Sigma_1(R) = \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle + \sum_j \langle \mathbf{S}_1 \cdot \mathbf{s}_j \rangle = -3/4$ holds to $1.88 \times 10^{-3}$ (superconducting) and $8.02 \times 10^{-3}$ (normal). In the normal bath, $\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle$ shows even/odd RKKY oscillations. In the superconducting bath at $J = 1.4 < J_c^{\mathrm{YSR}} \approx 1.91$, the impurities lock into an unscreened singlet ($\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle \approx -0.64$ to $-0.70$). At $J = 2.6$, they cross over to independently Yu–Shiba–Rusinov-screened spins ($\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle: -0.233 \to -0.005$). A self-consistent $\pi$-phase pairing domain wall ($\Delta_j < 0$ between $j_1$ and $j_2$) forms between them.

</div>
</div>
