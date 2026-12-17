# Kähler Foundations, Metaplectic Lifts, U3 Filter, and Two-Impurity Kondo (arXiv:2010.15518 & 2409.11628)

<div class="bench-meta" markdown="1">
**Papers:** L. Hackl and E. Bianchi, *Bosonic and fermionic Gaussian states from Kähler structures*, SciPost Phys. Core **4**, 025 (2021), [arXiv:2010.15518](https://arxiv.org/abs/2010.15518); T. Guaita, L. Hackl, and T. Quella, *Representation theory of Gaussian unitary transformations for bosonic and fermionic systems*, [arXiv:2409.11628](https://arxiv.org/abs/2409.11628); T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states* ($U_3$ parity-filter family), Annals of Physics **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).

**gaussianx modules:** `gaussianx.gaussian.metaplectic`, `gaussianx.transformations.ParityFilter`, `gaussianx.transformations.TwoSpinParityDecoupling`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [benchmarks/foundations](https://github.com/LionSR/gaussianx/tree/main/benchmarks/foundations)
</div>

This benchmark verifies three algebraic foundations of Gaussian and non-Gaussian states — Kähler Schmidt bipartitions (Hackl and Bianchi 2021), branch-cut-free $\mathrm{Mp}(2N)$ and $\mathrm{Spin}(2N)$ double-cover unitary lifts (Guaita, Hackl, and Quella 2024), and the parity-filtering $U_3(\alpha) = \cosh\alpha + \sinh\alpha\,P$ superposition family (Shi, Demler, and Cirac 2018) — and combines `TwoSpinParityDecoupling` with normal and superconducting 1D baths in a cross-paper two-impurity Kondo study. Because arXiv:2010.15518 and the $U_3$ section of arXiv:1707.05902 contain analytical derivations without numerical data figures, the published side pairs the bosonic and fermionic complex-phase time evolutions of arXiv:2409.11628 Fig. 4(a,b) against gaussianx's three-panel numerical verification.

## Kähler bipartitions, Mp(2N)/Spin(2N) phases, and U3 parity filter

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 4(a,b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 4(a)](../../assets/benchmarks/foundations_u3/orig_2409_fig4a.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig4a.webp)
[![Published 2409.11628 Fig. 4(b)](../../assets/benchmarks/foundations_u3/orig_2409_fig4b.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig4b.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced and verified vs Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Kahler Metaplectic U3](../../assets/benchmarks/foundations_u3/repro_fig1_kahler_metaplectic_u3.webp)](../../assets/benchmarks/foundations_u3/repro_fig1_kahler_metaplectic_u3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 4):** Time evolution of complex phase. We plot the complex phase $\arg\langle J | e^{\widehat{K}} | J \rangle \in [-\pi, \pi]$ as a function of $t$ for randomly generated quadratic Hamiltonians $\hat{H} = i\widehat{K}$ in (a) bosonic and (b) fermionic systems. We compare our closed formulas for bosons Eq. (155) and fermions Eq. (162) as blue, dashed line with the naive formula based on the square root of Eq. (124) as orange line. The naive formula misses the branch cuts and only gives values in the interval $[-\frac{\pi}{2}, \frac{\pi}{2}]$ based on our square root definition.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx verifies bosonic and paired-fermionic Kähler Schmidt duality across an unequal 8-mode bipartition ($|A| = 3, |B| = 5$) (panel a), continuous $\theta \in [0, 4\pi]$ double-cover lifts via the Siegel–Cayley cocycle (`Mp(2N)`) and Robledo polynomial Pfaffian (`Spin(2N)`) (panel b), and $U_3(\alpha)$ cat-state observables against exact Fock diagonalization (panel c).
- **Agreement:** Unequal-bipartition entanglement entropies and Schmidt spectra satisfy $\max|S_A - S_B| = 9.9 \times 10^{-13}$ (boson) and $6.7 \times 10^{-14}$ (fermion), with $\max|\mathrm{spec}_A - \mathrm{spec}_B| \le 2.5 \times 10^{-14}$. At $\theta = 2\pi$, covariance matrices return ($\Delta\Gamma_b = 1.1 \times 10^{-15}$) while both bosonic and fermionic overlaps yield $-1.000000000000$, matching Fock ED to $6.2 \times 10^{-15}$ (boson), $8.9 \times 10^{-16}$ (fermion), and $6.7 \times 10^{-16}$ (two-path interference fringe). All $U_3(\alpha)$ expectation values match Fock ED to $6.2 \times 10^{-15}$ from the odd-cat limit ($\alpha \to -\infty$) to the even-cat limit ($\alpha \to +\infty$).
- **Limits & errata:** Because arXiv:2010.15518 and the $U_3$ section of arXiv:1707.05902 contain analytical derivations without numerical data figures, only the complex-phase evolution of arXiv:2409.11628 Fig. 4(a,b) is paired on the published side; no errata were found in the tested closed formulas.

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

**gaussianx extension & limits:**

- **Setup:** This cross-paper benchmark combines `TwoSpinParityDecoupling` (adapted via globally $\mathrm{SU}(2)$-invariant bath $\pi$-rotations $R_\alpha = \exp(i\pi S_{\mathrm{bath}}^\alpha)$ compatible with singlet pairing) with normal 1D ($U = 0$; $J = 1.4, 2.0$) and attractive superconducting ($U = 2.0$; $J = 1.4 < J_c^{\mathrm{YSR}}$ vs $J = 2.6 > J_c^{\mathrm{YSR}}$) baths on $L = 60$ sites across impurity separations $R = 1\text{–}16$.
- **Agreement:** The total-singlet spin sum rule $\Sigma_1(R) = \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle + \sum_j \langle \mathbf{S}_1 \cdot \mathbf{s}_j \rangle = -3/4$ holds within $1.88 \times 10^{-3}$ in the superconducting bath and $8.02 \times 10^{-3}$ in the normal bath across all separations. In the normal bath, $\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle$ exhibits even/odd RKKY oscillations; in the superconducting bath, impurities lock into an unscreened singlet for $J = 1.4 < J_c^{\mathrm{YSR}} \approx 1.91$ ($\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle \approx -0.64$ to $-0.70$) and cross over at $J = 2.6$ to independently Yu–Shiba–Rusinov-screened spins ($\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle: -0.233 \to -0.005$) separated by a self-consistent $\pi$-phase pairing domain wall ($\Delta_j < 0$ between $j_1$ and $j_2$).
- **Limits & errata:** No published figure is paired because this cross-paper experiment extends the single-impurity parity-decoupling formalism beyond the source papers; verification relies on the exact $\mathrm{SU}(2)$ singlet sum rule on $L = 60$ sites.

</div>
</div>
