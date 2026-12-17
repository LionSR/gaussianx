# Kähler Foundations, Metaplectic Lifts, U3 Filter, and Two-Impurity Kondo (arXiv:2010.15518 & 2409.11628)

<div class="bench-meta" markdown="1">
**Papers:** L. Hackl and E. Bianchi, *Bosonic and fermionic Gaussian states from Kähler structures*, SciPost Phys. Core **4**, 025 (2021), [arXiv:2010.15518](https://arxiv.org/abs/2010.15518); T. Guaita, L. Hackl, and T. Quella, *Representation theory of Gaussian unitary transformations for bosonic and fermionic systems*, [arXiv:2409.11628](https://arxiv.org/abs/2409.11628); T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states* ($U_3$ parity-filter family), Annals of Physics **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).

**gaussianx modules:** `gaussianx.gaussian.metaplectic`, `gaussianx.transformations.ParityFilter`, `gaussianx.transformations.TwoSpinParityDecoupling`, `gaussianx.models.kondo_parity` · **Benchmark scripts:** [benchmarks/foundations](https://github.com/LionSR/gaussianx/tree/main/benchmarks/foundations)
</div>

This benchmark verifies three algebraic foundations of Gaussian and non-Gaussian states — branch-cut-free $\mathrm{Mp}(2N)$ and $\mathrm{Spin}(2N)$ double-cover unitary lifts (Guaita, Hackl, and Quella 2024), Kähler Schmidt bipartitions (Hackl and Bianchi 2021), and the parity-filtering $U_3(\alpha) = \cosh\alpha + \sinh\alpha\,P$ superposition family (Shi, Demler, and Cirac 2018) — and combines `TwoSpinParityDecoupling` with normal and superconducting 1D baths in a cross-paper two-impurity Kondo study. The published side pairs arXiv:2409.11628 Fig. 4(a) and Fig. 4(b) 1-to-1 against gaussianx's bosonic and fermionic complex-phase time evolutions, followed by standalone diagnostic verifications of the $2\pi$ double-cover interference fringes, Kähler Schmidt bipartitions, $U_3$ parity filter, and two-impurity Kondo extension.

## arXiv:2409.11628 Fig. 4(a) — Bosonic $\mathrm{Mp}(2N)$ complex phase evolution

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 4(a)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 4(a)](../../assets/benchmarks/foundations_u3/orig_2409_fig4a.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig4a.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced vs Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Bosonic Complex Phase](../../assets/benchmarks/foundations_u3/repro_2409_fig4a_boson_phase.webp)](../../assets/benchmarks/foundations_u3/repro_2409_fig4a_boson_phase.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 4a):** Time evolution of complex phase. We plot the complex phase $\arg\langle J | e^{\widehat{K}} | J \rangle \in [-\pi, \pi]$ as a function of $t$ for randomly generated quadratic Hamiltonians $\hat{H} = i\widehat{K}$ in (a) bosonic systems. We compare our closed formula for bosons Eq. (155) as blue, dashed line with the naive formula based on the square root of Eq. (124) as orange line. The naive formula misses the branch cuts and only gives values in the interval $[-\frac{\pi}{2}, \frac{\pi}{2}]$ based on our square root definition.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evolves a randomly generated 2-mode bosonic quadratic Hamiltonian $\hat{H} = \frac{1}{4}\mathbf{R}^{\mathsf{T}} h_{\mathrm{quad}}\mathbf{R}$ over $t \in [0, 10]$ via the Siegel–Cayley cocycle lift `metaplectic_from_generator` and `metaplectic_vacuum_amplitude` ($\mathrm{Mp}(4)$), comparing against the naive principal square root of $\phi(M)^*$ (Eq. 124) and truncated dense Fock diagonalization (`dim = 26^2 = 676`).
- **Agreement:** The continuous $\mathrm{Mp}(4)$ lift crosses $\pm\pi/2$ smoothly across the full interval $[-\pi, \pi]$ and matches dense Fock ED amplitudes over all $401$ time points to $\max|\Delta\text{amp}| = 2.50 \times 10^{-12}$, whereas the naive square root suffers discontinuous $\pi$-jumps trapped inside $[-\pi/2, \pi/2]$.
- **Limits & errata:** Published Fig. 4(a) uses its own random quadratic realization, so individual trajectories differ while the $\pm\pi/2$ branch-cut crossing structure matches qualitatively and quantitatively against exact Fock ED; no errata were found in Eq. (155).

</div>
</div>

## arXiv:2409.11628 Fig. 4(b) — Fermionic $\mathrm{Spin}(2N)$ complex phase evolution

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2409.11628 Fig. 4(b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2409.11628 Fig. 4(b)](../../assets/benchmarks/foundations_u3/orig_2409_fig4b.webp)](../../assets/benchmarks/foundations_u3/orig_2409_fig4b.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced vs Fock ED</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fermionic Complex Phase](../../assets/benchmarks/foundations_u3/repro_2409_fig4b_fermion_phase.webp)](../../assets/benchmarks/foundations_u3/repro_2409_fig4b_fermion_phase.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2409.11628 Fig. 4b):** Time evolution of complex phase. We plot the complex phase $\arg\langle J | e^{\widehat{K}} | J \rangle \in [-\pi, \pi]$ as a function of $t$ for randomly generated quadratic Hamiltonians $\hat{H} = i\widehat{K}$ in (b) fermionic systems. We compare our closed formula for fermions Eq. (162) as blue, dashed line with the naive formula based on the square root of Eq. (124) as orange line. The naive formula misses the branch cuts and only gives values in the interval $[-\frac{\pi}{2}, \frac{\pi}{2}]$ based on our square root definition.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evolves a randomly generated 4-mode paired BdG fermionic Hamiltonian $\hat{H} = \frac{1}{2}C^\dagger H_{\mathrm{bdg}} C$ over $t \in [0, 10]$ via the Robledo polynomial Pfaffian cocycle lift `spin_from_generator` and `spin_vacuum_amplitude` ($\mathrm{Spin}(8)$), comparing against the naive principal square root of $\phi(M)$ (Eq. 124) and exact $2^4$-dimensional Fock diagonalization.
- **Agreement:** The continuous $\mathrm{Spin}(8)$ lift crosses $\pm\pi/2$ without branch-cut discontinuities across $[-\pi, \pi]$ and matches exact Fock ED amplitudes over all $401$ time points to $\max|\Delta\text{amp}| = 6.25 \times 10^{-15}$.
- **Limits & errata:** Published Fig. 4(b) uses its own random quadratic realization, so individual trajectories differ while the full-range phase tracking matches exact Fock ED to machine precision; no errata were found in Eq. (162).

</div>
</div>

## Diagnostic — $\mathrm{Mp}(2)/\mathrm{Spin}(4)$ $2\pi$ double-cover sign flip and interference fringes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Diagnostic (arXiv:2409.11628 double-cover verification vs Fock ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Metaplectic Sign Flip and Interference Fringes](../../assets/benchmarks/foundations_u3/repro_metaplectic_sign_and_fringe.webp)](../../assets/benchmarks/foundations_u3/repro_metaplectic_sign_and_fringe.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx diagnostic & limits:**

- **Setup:** Panel (a) tracks continuous $\theta \in [0, 4\pi]$ double-cover lifts via the Siegel–Cayley cocycle (`Mp(2)`) for a squeezed displaced bosonic mode ($H = n + \frac{1}{2}$) and Robledo polynomial Pfaffian (`Spin(4)`) for a paired 2-mode fermionic state ($H = n_0 - \frac{1}{2}$). Panel (b) evaluates two-path Gaussian superposition interference fringes $\|\Psi(\phi)\|^2$ for both a $2\pi$-shifted pair and distinct cocycle paths $U_1 + e^{i\phi} U_2$.
- **Agreement:** At $\theta = 2\pi$, covariance matrices return ($\Delta\Gamma_b = 1.1 \times 10^{-15}$) while both bosonic and fermionic overlaps yield $-1.000000000000$, matching dense Fock ED to $6.2 \times 10^{-15}$ (boson), $8.9 \times 10^{-16}$ (fermion), and $6.7 \times 10^{-16}$ (two-path interference fringe).
- **Limits & errata:** Standalone diagnostic verifying the exact group composition and double-cover sign structure of arXiv:2409.11628 against Fock ED.

</div>
</div>

## Validation — Kähler Schmidt bipartition duality (arXiv:2010.15518)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Validation (arXiv:2010.15518 unequal bipartition duality)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Kahler Bipartition](../../assets/benchmarks/foundations_u3/repro_kahler_bipartition.webp)](../../assets/benchmarks/foundations_u3/repro_kahler_bipartition.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx validation & limits:**

- **Setup:** gaussianx verifies bosonic and paired-fermionic Kähler Schmidt duality across an unequal 8-mode bipartition ($|A| = 3, |B| = 5$) under coupled quadratic driving over $t \in [0, 5]$, comparing von Neumann and Rényi-2 entropies $S_1, S_2$ (panel a) and exact single-mode Schmidt weights $q_k, p_k$ (panel b).
- **Agreement:** Unequal-bipartition entanglement entropies and Schmidt spectra satisfy $\max|S_A - S_B| = 9.9 \times 10^{-13}$ (boson) and $6.7 \times 10^{-14}$ (fermion), with $\max|\mathrm{spec}_A - \mathrm{spec}_B| \le 2.5 \times 10^{-14}$ (and overall $\max|A - B|$ residuals $9.2 \times 10^{-13}$ bosonic, $3.9 \times 10^{-14}$ fermionic across the time grid).
- **Limits & errata:** Because arXiv:2010.15518 contains analytical derivations without numerical data figures, verification relies directly on exact pure-state $A \leftrightarrow B$ Schmidt duality.

</div>
</div>

## Validation — $U_3(\alpha)$ parity-filter non-Gaussian superposition (arXiv:1707.05902)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Validation (arXiv:1707.05902 U3 parity filter vs Fock ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx U3 Parity Filter](../../assets/benchmarks/foundations_u3/repro_u3_parity_filter.webp)](../../assets/benchmarks/foundations_u3/repro_u3_parity_filter.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx validation & limits:**

- **Setup:** gaussianx evaluates the parity-filtered non-Gaussian superposition $U_3(\alpha)|\psi_G\rangle = (\cosh\alpha + \sinh\alpha\,P)|\psi_G\rangle$ across $\alpha \in [-2.5, 2.5]$ via `transformations.ParityFilter`, `boson_twist`, and `metaplectic_overlap`, comparing the normalized norm ratio $\mathcal{N}^2/\cosh(2\alpha)$ and observables $\langle\hat{n}\rangle_{U_3}$, $\langle x^2\rangle_{U_3}$, and $\langle x\rangle_{U_3}$ against exact Fock diagonalization (`dim = 70`).
- **Agreement:** All $U_3(\alpha)$ expectation values match Fock ED to $6.2 \times 10^{-15}$ (max plotted observable residual $\le 4.9 \times 10^{-15}$) from the odd-cat limit ($\alpha \to -\infty$) to the even-cat limit ($\alpha \to +\infty$).
- **Limits & errata:** Because the $U_3$ parity-filter section of arXiv:1707.05902 contains analytical derivations without numerical figures, all expectations are verified directly against dense Fock ED.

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
