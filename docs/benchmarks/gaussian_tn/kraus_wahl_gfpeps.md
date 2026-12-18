# Chiral edges in fermionic Gaussian PEPS { #gaussian-fermionic-peps-and-chiral-topological-states-arxiv09044667-13080316-14050447 }

<!-- illustration: chiral -->

GaussianX joins local fermionic Gaussian states into a tensor network. On a cylinder, count upward and downward crossings of zero in the boundary spectrum to determine the net chirality.

<div class="bench-meta" markdown="1">
<span class="scope">Reduced grids</span> The opening plot uses 512 × 512 bulk sites and 4,096 boundary sites. The paper uses 2,000 × 2,000 and 20,000. The entropy and disorder calculations also use smaller systems.

<details markdown="1">
<summary>Kraus and Wahl papers · Methods and code</summary>

**Papers:** C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, *Fermionic Projected Entangled Pair States*, Phys. Rev. A **81**, 052338 (2010), [arXiv:0904.4667](https://arxiv.org/abs/0904.4667); T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, *Projected Entangled-Pair States Can Describe Chiral Topological States*, Phys. Rev. Lett. **111**, 236805 (2013), [arXiv:1308.0316](https://arxiv.org/abs/1308.0316); T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, *Symmetries and boundary theories for chiral Projected Entangled Pair States*, Phys. Rev. B **90**, 115133 (2014), [arXiv:1405.0447](https://arxiv.org/abs/1405.0447).

Gaussian fermionic projected entangled-pair states (GfPEPS) join local Majorana covariance matrices $M = \begin{pmatrix} A & B \\ -B^\top & D \end{pmatrix}$ through maximally entangled virtual Majorana bonds $\Gamma_{\mathrm{in}}(\mathbf{k})$. In two dimensions the Schur complement gives the physical covariance.

$$
G_{\mathrm{out}}(\mathbf{k}) = A + B\bigl(D - \Gamma_{\mathrm{in}}(\mathbf{k})\bigr)^{-1} B^\top.
$$

`GaussianFPEPS` implements this momentum-space pullback with smooth anti-Hermitian Tikhonov regularization for automatic differentiation through removable chiral singularities. It also provides exact real-space FFT and dense Schur-complement contractions, Fukui–Hatsugai–Suzuki Chern numbers and $O(\log N)$ cylinder transfer-matrix boundary Hamiltonians.

`gaussianx.models.gfpeps` supplies the analytical families, disorder-gap Krylov solver, finite-cluster `FermionFock` projection check and variational `LBFGS` and `RiemannianBB` optimizers on $\mathrm{SO}(2n_{\mathrm{tot}})$ and quaternionic $\mathrm{Sp}(1 + d\chi/2)$ charts.

**gaussianx modules:** `gaussianx.vqs.GaussianFPEPS`, `gaussianx.models.gfpeps`, `gaussianx.minimizers` (`LBFGS`, `RiemannianBB`), `gaussianx.geometry.krylov` (`lanczos_ground_state_restarted`), `gaussianx.fock` (`FermionFock`) · **Benchmark script:** [reproduce_gfpeps.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/gfpeps/reproduce_gfpeps.py) · **Data & PDFs:** [benchmarks/gfpeps](https://github.com/LionSR/gaussianx/tree/main/benchmarks/gfpeps)

**Compute:** Apple Silicon CPU (`arm64`), 20 logical cores, `float64` (`jax` CPU backend) — `kraus`: `21.40 s`, `wahl1308`: `174.29 s`, `wahl1405`: `63.93 s`, `plot`: `6.93 s` (total `266.55 s` / `4m 27s`).

</details>

</div>

---

# Part I — Kraus, Schuch, Verstraete & Cirac (`arXiv:0904.4667`): Critical & Gapped GfPEPS

**Coverage (`arXiv:0904.4667`):** **3** total figures · **1 / 1** numerical figure (Fig. 3) compared, supplemented by an exact $2\times 2$ Fock-space projection audit, a closed-form gapped exponential-decay deformation, and variational $p+ip$ ground-state optimization vs. bond dimension $\chi$ · **2** schematic figures excluded (Figs. 1–2: 2D PEPS and fPEPS-to-PEPS mapping diagrams).

??? guide "Figure guide · Kraus, Schuch, Verstraete & Cirac (2010)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic construction of 2D PEPS and local thermal maps | Schematic (excluded) |
    | Fig. 2 | Schematic mapping from fPEPS to bosonic PEPS on a $3\times 3$ torus | Schematic (excluded) |
    | Fig. 3 | Local parent-Hamiltonian hoppings (a), algebraic correlations $p_{n_1,n_2}$ and $q_{n_1,n_2}$ vs. asymptotics along $(n,1)$, $(n,n)$, and $(n,2n)$ (b–c) | Compared (Fig. 1 panels a–b) |

!!! danger "Published Erratum — Appendix B Purity Sign (`arXiv:0904.4667`)"
    In Appendix B of `0904.4667`, the printed $\chi = 2$ fiducial covariance matrix $M$ lists entry $B_{2,8} = -1/2$. With that sign, $M$ fails purity ($\max|M M^\top - I_{10}| = 0.5$) and does not reproduce the momentum-space covariance in Eq. (9). Flipping the sign to $B_{2,8} = +1/2$ restores exact orthogonality ($M M^\top = I_{10}$ to `0.0`) and reproduces Eq. (9) identically to `< 1e-15` across the Brillouin zone.

!!! warning "Convention Boundary & Finite-Size Wrap (`arXiv:0904.4667`)"
    - **Majorana sign convention:** All three Kraus–Wahl papers use interleaved Majorana operators $c_{2j-1} = a_j^\dagger + a_j$, $c_{2j} = -i(a_j^\dagger - a_j)$ (vacuum $\Gamma_{12} = +1$), whereas `gaussianx` `NOTATION.md` uses blocked operators $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c) = -c_2$ (vacuum $\Gamma_m = -\sigma$). `GaussianFPEPS.to_fermion_gaussian` performs this exact sign flip and permutation.
    - **Cubic tail on $4097\times 4097$:** For the faster $q_{n_1, 1} \sim n_1^{-3}$ correlation decay in panel (b), periodic wrap-around on the $4097\times 4097$ grid perturbs points with $n_1 \ge 255$ at the $10^{-8}$ level; all shorter separations ($n_1 \le 127$) and all $1/r^2$ curves match the Appendix B asymptotics down to $n_1 = 1024$.

## Fig. 1 — Critical Correlations, Gapped Crossover, Fock Audit & Variational $\chi$-Convergence (`0904.4667`)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:0904.4667 Fig. 3(a–b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 0904.4667 Fig. 3b](../../assets/benchmarks/kraus_wahl_gfpeps/orig_0904_corr.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_0904_corr.webp)

[![Published 0904.4667 Fig. 3a](../../assets/benchmarks/kraus_wahl_gfpeps/orig_0904_critical.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_0904_critical.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared (Fig. 1, 4-panel suite)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 0904.4667 reproduction](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig1_kraus_0904_gfpeps.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig1_kraus_0904_gfpeps.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:0904.4667 Fig. 3):** **a)** Hopping terms in the Hamiltonian. **b)** Exact value and asymptotic scaling for the correlations in direction of the axis (red), along the diagonal (green) and along the direction $(n,2n)$ (blue) [cf. **c)**], for Majorana operators of the same type (top) and different type (bottom).

**gaussianx reproduction & limits:** Executed in `21.40 s` (`float64`, Apple Silicon CPU, 20 logical cores). Panels (a) and (b) evaluate the $\chi = 1$ critical GfPEPS on a $4097\times 4097$ periodic grid and overlay the Appendix B asymptotics: same-type correlations $p_{n_1, n_2}$ match the $1/r^2$ scaling across $2 \le n_1 \le 1024$ (`ratio = 1.0002` at $n_1 = 64, n_2 = 1$), and different-type correlations $q_{n_1, n_2}$ reproduce both $1/r^2$ (diagonal and $(n, 2n)$) and $1/r^3$ (axis $n_2 = 1$) scaling (with $4097^2$ finite-size wrap-around visible on $q_{n_1, 1}$ for $n_1 \ge 255$ near $10^{-8}$). Panel (c) shows the closed-form pure gapped deformation (`kraus_gapped_gfpeps`, exact gap $\min q(\mathbf{k}) = m^2/(1+m^2)$), where correlations cross over from algebraic ($m = 0$) to exponential decay (`1.42e-13` at $r = 39$ for $m = 0.5$; `1.13e-17` for $m = 1.0$); the inset audits the $2\times 2$ Schur-complement and FFT covariances against explicit 12-mode `FermionFock` bond projection (`max error = 4.97e-16` across 4 pure GfPEPS). Panel (d) minimizes the $10\times 10$ chiral $p+ip$ superconductor energy via `RiemannianBB`, decreasing relative energy error monotonically across $\chi = 1, 2, 3$ (`1.53e-1` at $C = 0$ $\to$ `5.58e-3` at $C = -1$ $\to$ `1.20e-3` at $C = -1$, purity defect `< 6.7e-16`).

</div>
</div>

---

# Part II — Wahl, Tu, Schuch & Cirac (`arXiv:1308.0316`): Chiral Topological GfPEPS

**Coverage (`arXiv:1308.0316`):** **3** total figures · **2 / 2** numerical figures (Figs. 2 and 3) compared · **1** schematic figure excluded (Fig. 1: schematic 2D GfPEPS construction).

??? guide "Figure guide · Wahl, Tu, Schuch & Cirac (2013)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic of a 2D GfPEPS with virtual Majorana bonds and Gaussian map | Schematic (excluded) |
    | Fig. 2 | Analytical $C = -1$ chiral GfPEPS ($\lambda = 1/\sqrt{2}$, $500\times 500$) correlation decay along $\hat{x}, \hat{y}, \hat{x}+\hat{y}$ and local parent-Hamiltonian band gap inset | Compared (Fig. 2 panels a–b) |
    | Fig. 3 | QWZ variational benchmarks on $10\times 10$: (a) $\chi = 2, 4, 6, 8$ fit error $\delta$, entropy $S_{\mathrm{GfPEPS}}$, and Hall error; (b–c) thermal Hall conductivity and relative free-energy error vs. $S_{\mathrm{ex}}/N^2$; (d) $T = 0$ relative energy error and Chern number across $e_S \in [-1, 1]$ | Compared (Fig. 2 panels c–f) |

!!! warning "Reproducibility Protocol — Normalization & Trace-Norm Conventions (`arXiv:1308.0316`)"
    - **Unnormalized FFT scaling in published Fig. 2:** The vertical axis of published `analytical_gfpeps.eps` (`10^4`–`10^5` at $r = 1$) reflects an unnormalized $500\times 500$ `fft2` factor ($N^2 = 2.5\times 10^5$) relative to the physical covariance $\Gamma_{\mathrm{out}}(\mathbf{r}) = N^{-2}\sum_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{r}} G_{\mathrm{out}}(\mathbf{k})$. In addition, the published EPS (from an earlier August 2013 draft before the December 2013 TeX revision) displays a shallower axis decay than the exact Eq. (7) cubic $1/r^3$ scaling proven in `1405.0447` Appendix A; our Fig. 2(a) plots the exact normalized Eq. (7) covariance (`slope = -2.985` along axes, `-3.012` along diagonal).
    - **$2\times 2$ complex vs. $4\times 4$ Majorana trace norm in Fig. 3(a):** Because the QWZ model is $\mathrm{U}(1)$-symmetric, the $4\times 4$ Majorana covariance $G_{\mathrm{out}}(\mathbf{k})$ consists of two identical $2\times 2$ complex particle-hole blocks. Published Fig. 3(a) plots the $2\times 2$ complex trace-norm error $\delta_{\mathbb{C}} = \frac{1}{2}\delta_{\mathrm{Maj}}$ (`0.82` at $\chi = 2$, matching our `0.8214`); both norms are saved in `wahl_1308_chi_convergence.csv`.

## Fig. 2 — Analytical Chiral GfPEPS & Variational QWZ Benchmarks (`1308.0316`)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1308.0316 Figs. 2 & 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1308.0316 Fig. 2](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1308_analytical.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1308_analytical.webp)

[![Published 1308.0316 Fig. 3](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1308_numerics.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1308_numerics.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared (Fig. 2, 6-panel suite)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1308.0316 reproduction](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig2_wahl_1308_chiral.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig2_wahl_1308_chiral.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1308.0316 Fig. 2):** Correlation functions as given by $\| \Gamma_{\mathrm{out}}(\mathbf r - \mathbf r') \|_{\mathrm{tr}}$ for $\lambda = \frac{1}{\sqrt{2}}$ on a $500 \times 500$ lattice as a function of the distance $|\mathbf r - \mathbf r'|$ along the $x$ and $y$ directions (blue crosses, both lie on top of each other) and along $\hat x + \hat y$ (green stars). Insert: Energy separation between the occupied and the unoccupied band as a function of $\mathbf{k}$.

**Original caption (arXiv:1308.0316 Fig. 3):** (a) Error $\delta$ (see text) of the covariance matrix for $T = 0$, $e_S = 1$ (blue circles), entropy $S_{\mathrm{GFPEPS}}$ of the optimized GFPEPS (red crosses), difference between the Hall conductivity $-\frac{\sigma_{xy}}{2 \pi}$ and the Chern number $C = -1$ (green stars) for the optimized GFPEPS as a function of the number of Majorana modes $\chi$. (b) The blue dashed curve and solid green curve denote the Hall conductivity of the exact thermal state and GFPEPS, respectively, as a function of the von-Neumann entropy of the exact state $S_{\mathrm{ex}}/N^2$. (c) Relative error of the free energy per site of the optimized GFPEPS as a function of $S_{\mathrm{ex}}/N^2$. The entropies of the optimized GFPEPSs were roughly proportional to $S_{\mathrm{ex}}$. The Chern numbers of the Hamiltonians of which they are thermal states were always $C = -1$. (d) Relative error of the free energy per site of the optimized GFPEPS as a function of the parameter $e_S$ of the exact state at $T = 0$. The optimized GFPEPSs with Chern number $C = 0$ are displayed by green crosses and those with $C = -1$ by open blue circles.

**gaussianx reproduction & limits:** Executed in `174.29 s` (`float64`, Apple Silicon CPU, 20 logical cores). Panel (a) verifies exact $C_4$ symmetry ($\max|\|\Gamma(r\hat{x})\|_{\mathrm{tr}} - \|\Gamma(r\hat{y})\|_{\mathrm{tr}}| = 2.22\times 10^{-16}$), quantized $C = -1$, and algebraic $1/r^3$ decay (`slope = -2.985` axis, `-3.012` diagonal on $500\times 500$). Panel (b) maps the local parent-Hamiltonian band separation $2\varepsilon(\mathbf{k}) = 2q(\mathbf{k})$, vanishing quadratically at $(\pi, \pi)$. Panel (c) runs two-stage $L_2 \to L_{12}$ `LBFGS` covariance fits on the $10\times 10$ QWZ Chern insulator ($e_S = 1, T = 0$) over quaternionic $\chi = 2, 4, 6, 8$ GfPEPS: $\delta_{\mathbb{C}}$ decays exponentially (`0.8214` $\to$ `0.08031` $\to$ `0.01303` $\to$ `0.002521`), entropy falls from `0.597` to `0.00469`, and the Hall error $|\sigma_{xy}/(2\pi) + 1|$ falls from `0.1659` to `6.77e-4` overall. From $\chi = 4$ to $6$, the error rises from $0.00083$ to $0.00113$ here and falls in the paper’s Fig. 3(a). Panels (d) and (e) minimize the thermal free energy at $\chi = 2$ over 18 temperatures $T \in [0, 60]$, tracking the exact Hall conductivity across $S_{\mathrm{ex}}/N^2 \in [0, 2\ln 2]$ and reproducing the free-energy error peak (`4.39e-2` near $S_{\mathrm{ex}}/N^2 \approx 0.30$; `4.17e-2` at $T = 0$; `1.12e-10` at $T = 60$). Panel (f) scans $e_S \in [-1, 1]$ at $T = 0$, reproducing the sharp topological phase transition at $e_S = 0$ from $C = 0$ (`2.72e-2` to `5.67e-2`) to $C = -1$ (`2.18e-2` to `4.17e-2`).

</div>
</div>

---

# Part III — Wahl, Haßler, Tu, Cirac & Schuch (`arXiv:1405.0447`): Symmetries & Chiral Boundary Theories

**Coverage** · Ten numerical figures compared. <span class="scope">Smaller systems</span> Figs. 2, 5, 9 and 10 use reduced grids. Fig. 12 covers the middle and bottom panels. Four schematics (Figs. 1, 6, 11, 14) are excluded.

??? guide "Figure guide · Wahl, Haßler, Tu, Cirac & Schuch (2014)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic construction of a 2D GfPEPS column by column | Schematic (excluded) |
    | Fig. 2 | Bulk correlation decay $\|\gamma(\mathbf{r}-\mathbf{r}')\|_{\mathrm{tr}} \sim 1/r^3$ for $\lambda = 1/2$ | <span class="scope">512 × 512 vs 2,000 × 2,000</span> (opening plot) |
    | Fig. 3 | Frustration-free parent Hamiltonian dispersion $\mathcal{H}_{\mathrm{ff}}$ ($\lambda = 1/2$, band touching at $(0,0)$) | Reproduced (Fig. 3 panel a inset) |
    | Fig. 4 | Phase diagram of perturbed $\tilde{\mathcal{H}}_{\mathrm{ff}}(\lambda, \mu_0, \nu_0)$ with $C = 0, -1, -2$ | Reproduced (Fig. 3 panel a) |
    | Fig. 5 | Disordered flat-band gap $\Delta(N_v)$ vs. torus size $N_v$ with exponential fit $a e^{-bN_v} + c$ | <span class="scope">Partial · 40 vs 225 samples</span> (Fig. 3 panel f) |
    | Fig. 6 | Schematic cylinder cut and closed virtual string operators on a torus | Schematic (excluded) |
    | Fig. 7 | Chiral superconductor ($C = -1$) right boundary dispersion $-i\hat{H}^R_\infty(k_y)$ ($\lambda = 1/4, 1/2, 3/4$) | Reproduced (Fig. 3 panel b) |
    | Fig. 8 | Non-chiral ($C = 0$) right boundary dispersion $-i\hat{H}^R_\infty(k_y)$ ($\mu = 1/4, 1/2, 3/4$) | All three in `wahl_1405_boundary_spectra.csv`. Fig. 3b shows $\mu = 1/2$. |
    | Fig. 9 | Cylinder entanglement entropies $S_{\mathrm{vN}}(N_v)$ and $S_0(N_v)$ vs. $N_v$ ($\lambda = 1/2$) | <span class="scope">Up to 500 vs 4,600</span> (Fig. 3e) |
    | Fig. 10 | Boundary Hamiltonian hopping amplitude $\lvert [H^R_\infty]_{1,1+y}\rvert \sim \ln(y)/y$ vs. $y$ | <span class="scope">4,096 vs 20,000</span> (Fig. 3f inset) |
    | Fig. 11 | Schematic bipartition into region $\mathcal{R}$ and complement $\bar{\mathcal{R}}$ | Schematic (excluded) |
    | Fig. 12 | Chern insulator ($\eta = 1/2$): boundary dispersion, $\hat{\Sigma}^R_N(k_y)$ convergence, and inter-edge coupling $\lvert [\hat{D}_N]_{LR}\rvert$ ($N = 1, 3, 8, 100$) | <span class="scope">Middle and bottom panels</span> (Fig. 3d and inset) |
    | Fig. 13 | Higher Chern number ($C = +2$, $\chi = 2$) two-band boundary dispersion diverging at $k_y = \pm 1$ | Reproduced (Fig. 3 panel c) |
    | Fig. 14 | Schematic concatenation of a single-site symmetry along a column | Schematic (excluded) |

!!! warning "Reproducibility Protocol — Rounded $C = 2$ Matrix, FFT Normalization & Disorder Scale (`arXiv:1405.0447`)"
    - **Rounded 3-decimal $C = 2$ matrix in Sec. IV.B:** The printed 3-decimal $8\times 8$ virtual block $D$ in Sec. IV.B has largest singular value `1.003` (and second virtual symmetry pair `0.9996`), which slightly violates the Gaussian admissibility bound $D^\top D \le I$. Projecting singular values onto $[0, 1]$ and snapping the two virtual symmetry pairs to $\pm 1$ restores exact fiducial purity (`1.1e-15`) while preserving $C = +2$ and the boundary divergences at $k_y = \pm 1$ (`spec(-i H^R(0)) = [-1.551, +1.551]`).
    - **Unnormalized FFT axes in Figs. 2 and 10:** Published `corr_decay.eps` ($2000^2$) and `Ham2.eps` ($N_v = 2\times 10^4$) omit the $1/N^2$ and $1/N_v$ inverse-FFT normalization factors. The local calculation includes both factors. The opening plot divides the bulk correlation and edge hopping by their respective nearest-neighbor values. Fig. 3f shows the edge hopping on its original scale.
    - **Disordered flat-band gap scale (Fig. 5):** Published Fig. 5 averages 225 random realizations per size up to $N_v = 100$ (obtaining $c = 1.204 \pm 0.003$). To keep CPU runtime under 1 minute, our benchmark averages 40 realizations per size for $N_v \in \{10, 20, 30, 40, 50, 60\}$ using matrix-free $O(N_v^2 \log N_v)$ 2D-FFT Lanczos (`lanczos_ground_state_restarted`, verified against dense diagonalization to `< 6.7e-16`), yielding $c = 1.216$ (means `1.286, 1.256, 1.243, 1.230, 1.224, 1.221`).

## Fig. 3 — Phase Diagram, Chiral Edge Spectra, Cylinder Convergence, Entropy & Disorder Gap (`1405.0447`)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1405.0447 Key Panels (Figs. 4, 7, 9, 5)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1405.0447 Fig. 4](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_phases.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_phases.webp)

[![Published 1405.0447 Fig. 7](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi1_div2.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi1_div2.webp)

[![Published 1405.0447 Fig. 9](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_entropy2.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_entropy2.webp)

[![Published 1405.0447 Fig. 5](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_gap.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_gap.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Fig. 3 <span class="scope">Reduced grids</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1405.0447 reproduction](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig3_wahl_1405_boundary.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/repro_fig3_wahl_1405_boundary.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:1405.0447 Figs. 4, 7, 9, 5):**
- **Fig. 4:** Phase diagram of the perturbed Hamiltonian $\tilde{\mathcal{H}}_{\mathrm{ff}}(\lambda, \mu_0,\nu_0)$ (see text) for $\mu_0$, $\nu_0$ close to zero and $\lambda \in (0,1)$ arbitrary. The vertical gapless line corresponds to a quadratic band touching, whereas the horizontal gapless line ($\mu_0 > 0$) corresponds to four Dirac points.
- **Fig. 7:** Dispersion relation corresponding to the right boundary Hamiltonian for the chiral state defined via Eq. (14). We plot $-i \hat{H}^R_\infty(k_y)$ (which is a $1 \times 1$ matrix), for $\lambda = 1/4$ (blue solid line), $\lambda = 1/2$ (green dashed line) and $\lambda = 3/4$ (red dash-dotted line) and $N \rightarrow \infty$. For convenience, we have plotted it for $k_y\in[0,2\pi)$. Note the divergence at $k_y = 0$, where there is a maximally entangled virtual Majorana pair between the left and the right boundary. The lines cross the Fermi level from above at $k_y = \pm \pi$, thus $C = -1$.
- **Fig. 9:** Von Neumann entropy $S_{\mathrm{vN}}$ (blue circles) and zero Rényi entropy $S_0$ (red squares) versus length of the cylinder in vertical direction, $N_v$, for the example given in Eq. (14) for $\lambda = 1/2$. The lines indicate linear fits, which have been done for 31 data points distributed equally between $N_v = 4000$ and $N_v = 4600$. These yield $S_{\mathrm{vN}} = 0.49401 N_v - 2.0 \cdot 10^{-7}$ (the constant converges to zero for intervals containing increasing $N_v$'s) and $S_0 = \ln(2) N_v - \ln(2)$.
- **Fig. 5:** Energy gap $\Delta$ of the flat band Hamiltonian $\mathcal{H}_{\mathrm{fb}}$ after the addition of disorder terms (see text). The Hamiltonian is defined on a torus of size $N_v \times N_v$ ($N_h = N_v$) and for each system size 225 random samples have been considered. The dashed line represents a fit with the function $f(N_v) = a \exp(-b N_v) + c$, which gives $a = 0.101\pm 0.005$, $b = 0.033\pm 0.004$ and $c = 1.204 \pm 0.003$ ($95\%$ confidence intervals), i.e., the gap saturates at a value that is roughly $60\%$ of the unperturbed gap.

**gaussianx reproduction & limits:** Executed in `63.93 s` (`float64`, Apple Silicon CPU, 20 logical cores). Panel (a) maps the three phases on a $21\times 21$ grid in $(\mu_0, \nu_0)$. The labels show $C = -1$ on the left, $C = -2$ in the upper right and $C = 0$ in the lower right. The inset shows the unperturbed frustration-free dispersion vanishing at $\mathbf{k} = (0,0)$ (Fig. 3).

Panel (b) compares the chiral $C = -1$ branches ($\lambda = 1/4, 1/2, 3/4$, Fig. 7) with the non-chiral $C = 0$ branch at $\mu = 1/2$ (Fig. 8). The chiral branches cross zero from above at $k_y = \pi$ and diverge at $k_y = 0$. The non-chiral branch crosses twice with opposite slopes. Panel (c) shows the two $C = +2$ bands diverging at $k_y = \pm 1$ (Fig. 13).

Panel (d) tracks the Chern-insulator edge spectrum $\hat{\Sigma}^R_N(k_y)$ for $\eta = 1/2$ and $N = 1, 3, 8, 100$ (Fig. 12). In the inset, inter-edge coupling $|[\hat{D}_N(k_y)]_{LR}|$ near $k_y = \pi/2$ falls from `3.99e-1` ($N=1$) to `1.45e-42` ($N=100$). It stays close to one near $k_y = \pm\pi$.

Panel (e) shows the area-law entropies for $N_v \in \{2, 4, 6, 8, 10, 12\}$ and checks $S_{\mathrm{vN}}$ against real-space Peschel diagonalization to `< 6.1e-9` (Fig. 9). The lines use $S_{\mathrm{vN}}/N_v = 0.4940125$ at $N_v = 500$ (published slope `0.49401`) and $S_0 = \ln(2)\,N_v - \ln(2)$.

Panel (f) shows the disordered flat-band gap on $N_v \in \{10, 20, 30, 40, 50, 60\}$ (40 realizations per size via matrix-free 2D-FFT Lanczos), fitting $c = 1.216$ ($\sim 61\%$ of the unperturbed gap $2$, Fig. 5). The inset shows $\ln(y)/y$ boundary hopping ($N_v = 4096$, slope `-0.820` on $y \in [100, 1024]$, Fig. 10). The opening plot compares this decay with the $1/r^3$ bulk correlations (slope `-2.988`, Fig. 2).

</div>
</div>

### Companion Published Panels — `arXiv:1405.0447` Figs. 2, 3, 8, 10, 12 & 13

Select a published panel to inspect it at full resolution.

<div class="doc-gallery grid-3" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 2](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_corr_decay.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_corr_decay.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 2 (`corr_decay.eps` → opening plot, bulk):** Trace norm $\|\gamma(r-r')\|_{\mathrm{tr}}$ of the block of the covariance matrix $\gamma_{l,m}$ for $\lambda = 1/2$ in Eq. (14) corresponding to sites $l$ and $m$ at positions $r$ and $r'$, respectively, as a function of distance $|r - r'|$. Blue crosses correspond to $r-r'$ aligned along the $x$- or $y$-axis (both lie on top of each other), and green stars indicate the case of $r-r'$ aligned along the diagonal of both axes. In this plot, $\gamma$ has been calculated for a $2000 \times 2000$ lattice and it decays as $\frac{1}{|r-r'|^{3.05}}$. The exponent converges to $3$ with increasing lattice size.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 3](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_ham0.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_ham0.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 3 (`Ham0.eps` → repro Fig. 3a inset):** Single-particle energy spectrum of the frustration free parent Hamiltonian $\mathcal{H}_{\mathrm{ff}}$ of the GFPEPS defined via Eq. (14) for $\lambda = 1/2$. The band-touching point is at $k = (0,0)$.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 8](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi00.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi00.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 8 (`chi00.eps` → $\mu = 1/2$ in Fig. 3b):** Dispersion relation at the right boundary for the non-chiral state defined via Eq. (73). We plot $-i \hat{H}^R_\infty(k_y)$ (which is a $1 \times 1$ matrix), for $\mu = 1/4$ (blue solid line), $\mu = 1/2$ (green dashed line) and $\mu = 3/4$ (red dash-dotted line) and $N \rightarrow \infty$. It crosses the Fermi level twice with slopes of different signs, hence $C = 0$.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 10](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_ham2.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_ham2.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 10 (`Ham2.eps` → Fig. 3f inset):** Hopping amplitudes $|[H_\infty^{R}]_{1,1+y}|$ of the boundary Hamiltonian of the example given in Eq. (14) for $\lambda = 1/2$ versus $y$. For large $y$ the curve has an inclination of $-1$ (on the log-log scale) indicating a decay as $1/y$, consistent with the fact that the logarithmic correction gets less important. The plot has been generated for $N \rightarrow \infty$ and $N_v = 2 \cdot 10^4$ sites in vertical direction.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 13](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi2.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi2.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 13 (`chi2.eps` → Fig. 3c):** Eigenvalue spectrum of $- i \hat{H}^{R}_\infty(k_y)$ for the example of Sec. IV.B. Since $\chi = 2$, there are two bands. They diverge at $k_y = \pm 1$, respectively, where only one mode of $\hat{H}^{R}_\infty(k_y)$ is defined. Since the Fermi level at $E = 0$ is crossed two times from below, $C = 2$. The dispersionless bulk bands of the (truncated) flat band Hamiltonian $\mathcal{H}_{\mathrm{R}}$ correspond to an energy of $\pm \infty$.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 12 top](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi1_div.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_chi1_div.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 12 top (`chi1_div.eps` · published only):** Analysis of the boundary and edge Hamiltonian of the model of Sec. IV.A, using the form of Eq. (72). Top: Boundary Hamiltonian $-i\hat{H}_\infty^{R}(k_y)$ for different values of $\eta$.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 12 middle](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_convergence3.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_convergence3.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 12 middle (`convergence3.eps` → Fig. 3d):** Middle: Convergence of the right edge spectrum $\hat{\Sigma}^{R}_N(k_y)$ (i.e., the block of $\hat{\Sigma}_{N}(k_y)$ corresponding to the right edge) for $\eta = 1/2$ with increasing cylinder length $N=1,3,8,100$. For $N = 100$, the spectrum is already well converged.

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Published 1405.0447 Fig. 12 bottom](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_decay_spec2.webp)](../../assets/benchmarks/kraus_wahl_gfpeps/orig_1405_decay_spec2.webp)

</div>
<div class="doc-card-body" markdown="1">

**Fig. 12 bottom (`decay_spec2.eps` → Fig. 3d inset):** Bottom: Magnitude of the corresponding off-diagonal element of $\hat{D}_{N} (k_y)$ which describes the coupling of the two boundaries (cf. Sec. III.B), for cylinder lengths $N=1,3,8,100$, illustrating the exponential decoupling in $N$.

</div>
</div>
</div>
