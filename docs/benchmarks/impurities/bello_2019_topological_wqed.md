# Quantum Emitters in a Topological Waveguide (arXiv:1811.04390)

<!-- illustration: waveguide -->

<div class="bench-meta" markdown="1">
**Paper:** M. Bello, G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in topological waveguide QED*, Sci. Adv. **5**, eaaw0297 (2019), [arXiv:1811.04390](https://arxiv.org/abs/1811.04390).

<details markdown="1">
<summary>Code and compute details</summary>

**gaussianx modules:** `gaussianx.models.topological_wqed`, `gaussianx.solvers` (`bracketed`, `newton`), `gaussianx.quadrature`, `gaussianx.geometry.krylov` · **Benchmark script:** [reproduce_1811_04390.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/topological_wqed/reproduce_1811_04390.py)

**Compute:** Figs. 2, 5 and S2–S5 take 75 s on an Apple Silicon laptop. Fig. 3 took 349 s and Fig. 4 took 932 s on 16 cores of a CPU cluster node.

</details>

</div>

All eight numerical figures are computed at the published parameters and sizes. Two things are not the paper's: the disorder realizations of Fig. 3A, and the fit that defines the localization length in Fig. 3B, which the paper does not specify.

??? info "Figure coverage for arXiv:1811.04390 · 8 numerical comparisons"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic of emitters coupled to the SSH photonic lattice | Schematic (excluded) |
    | Fig. 2 | Spontaneous emission of one emitter in the middle of the gap | Reproduced |
    | Fig. 3 | Bound-state wavefunctions, localization length under disorder, directional dipolar coupling | Reproduced. Panel A bars differ by the factor $C_e$; panel B uses our definition of $\lambda_{\mathrm{BS}}$ |
    | Fig. 4 | Phase diagram and correlations of the effective spin chain, $N_e = 20$ | Reproduced. Panel B (right) shows every magnetization plateau; the paper's values of $\mu$ are not given |
    | Fig. 5 | Single-photon transmission through one and two emitters | Panel B reproduced; panel A is a schematic |
    | Fig. S1 | Integration contour | Schematic (excluded) |
    | Fig. S2 | Bound-state, unstable-pole and branch-cut weights; decay rate | Reproduced |
    | Fig. S3 | Algebraic decay at a band edge | Reproduced |
    | Fig. S4 | Two-emitter bound states and critical detunings | Reproduced |
    | Fig. S5 | Finite open baths with and without edge states | Reproduced |

??? warning "Two differences from the printed equations"
    - **SM Sec. S2, long-time expansion.** The second line prints $K_0(t) \simeq \pm(\pi g^2)^{-1/2}\sqrt{\cdot}\,t^{-3/2}$. Integrating the first line of the same equation gives $\pm(\sqrt{\pi}\,g^2)^{-1}\sqrt{\cdot}\,t^{-3/2}$, and the branch-cut integral follows this second form: at $tJ = 1000$ the two agree to $1.3 \times 10^{-6}$.
    - **SM Sec. S5, three-level model.** At $\Delta = 0$ the printed $H_{\mathrm{eff}}$ has eigenvalues $0, \pm\sqrt{\epsilon^2 + 2\tilde g^2}$. The text prints $\omega_0 = \sqrt{\epsilon^2 - 2\tilde g^2}$.

??? info "Conventions"
    - **Unit cell and topology.** Cell $j$ holds $A_j$ and $B_j$ joined by $-J(1+\delta)$; $B_j$ and $A_{j+1}$ are joined by $-J(1-\delta)$. An open chain ends on weak bonds for $\delta < 0$ and then has two edge states.
    - **Self-energy branch.** The square root in $\Sigma_e(z) = g^2 z / \sqrt{z^4 - 4J^2(1+\delta^2)z^2 + 16J^4\delta^2}$ is taken as a product of four principal roots, which is analytic away from the two bands and replaces the step functions of Eqs. (5)–(6).
    - **Scattering amplitudes.** Eqs. (17)–(18) are the causal amplitudes for a right-moving incident wave, $\pm\sin k < 0$ in the upper/lower band. For the other sign of $k$ they give the complex conjugate, with the same $\lvert t\rvert^2$. The test suite compares them with the $T$-matrix built from the bath Green's functions.
    - **Localization length.** For Fig. 3B, $1/\lambda_{\mathrm{BS}}$ is minus the least-squares slope of $\tfrac12 \ln(C_{j,a}^2 + C_{j,b}^2)$ against the distance from the emitter over 10 unit cells, on both sides for the upper state and on the heavier side for the middle state.

An emitter with transition frequency $\Delta$ couples to one site of a chain of cavities whose hoppings alternate between $J(1+\delta)$ and $J(1-\delta)$:

$$
H = \Delta \sum_m \sigma^m_{ee} - J \sum_j \left[(1+\delta)\, a_j^\dagger b_j + (1-\delta)\, a_{j+1}^\dagger b_j + \mathrm{H.c.}\right] + g \sum_m \left(\sigma^m_{eg} c_{x_m} + \mathrm{H.c.}\right).
$$

Photons propagate in two bands, $2\lvert\delta\rvert J \le \lvert\omega\rvert \le 2J$. An emitter tuned into a gap cannot radiate and binds a photon instead. In the middle of the gap this bound photon sits on one sublattice and on one side of the emitter, and the side is set by the sign of $\delta$. Two emitters exchange excitations through these bound photons, so they interact only in one spatial order. `gaussianx.models.topological_wqed` evaluates the bath Green's functions in closed form, solves the pole equations for the bound states, and diagonalizes finite chains for comparison.

---

## Fig. 2 — Spontaneous Emission in the Middle of the Gap

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig2.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Ring of 512 cells</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig2.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. 2):** **Single QE dynamics**. Probability to find the emitter in the excited state, $|C_e(t)|^2$, for different values of $|\delta|$. The other parameters are $\Delta=0$ (middle of the band gap) and $g=0.4J$. As the band gap closes, i.e., $\delta\rightarrow 0$, the decay becomes stronger. Dashed lines mark the value of $|C_e(t\to\infty)|^2=\big(1+\frac{g^2}{4J^2|\delta|}\big)^{-2}$.

**gaussianx reproduction & limits:** Exact evolution on a periodic ring of 512 unit cells, long enough that nothing returns before $tJ = 100$. At $tJ = 5, 25, 100$ the ring agrees with the infinite-bath contour integral to $7 \times 10^{-15}$. The mean of $\lvert C_e\rvert^2$ over $60 \le tJ \le 100$ is 0.895, 0.858, 0.778, 0.507 and 0.292 for $\lvert\delta\rvert = 0.7, 0.5, 0.3, 0.1, 0.05$; the dotted limits are 0.895, 0.857, 0.779, 0.510 and 0.309. The curve for $\lvert\delta\rvert = 0.05$ is still oscillating at the end of the window, as in the paper.

</div>
</div>
---

## Fig. 3 — Bound States, Disorder and Directional Coupling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig3.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Pole equation and disordered chains</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig3.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. 3):** **Bound state properties.** (**A**) BS wavefunction for a QE placed at $j=0$ that couples to the $A$ sublattice; $\delta=0.2$ and $g=0.4J$. Probability amplitudes $C_{j,a}$ are shown in blue, while the $C_{j,b}$ are shown in red. The QE frequency is set to $\Delta=2.2J$ (top row), $\Delta=0$ (middle row) and $\Delta=-2.2J$ (bottom row). The first column corresponds to the model without disorder, the second to the model with disorder in the couplings between cavities and the third to the model with disorder in the cavities resonant frequencies. In both cases with disorder its strength is set to $w=0.5J$. […] (**B**) Inverse bound state localization length for the two different models of disorder as a function of the disorder strength. Parameters: $g=0.4J$, $\delta=0.5$. The dots correspond to the average value computed with a total of $10^4$ instances of disorder, and the error bars mark the value of one standard deviation above and below the average value […]. Two cases are shown which correspond to $\Delta\simeq 2.06J$ (triangles, outer band gaps), and $\Delta=0$ (circles, inner band gap). (**C**) Absolute value of the dipolar coupling for $\Delta=0$ and $g=0.4J$; Markov (solid line), exact (dots). […]

**gaussianx reproduction & limits:** **A.** The clean column is the normalized eigenstate from the pole equation, with $E_{\mathrm{BS}} = \pm 2.33J$ and $0$ as published. A periodic chain of 200 cells gives the same energies and amplitudes to $10^{-12}$. The published bars are about 0.91 times ours (0.27–0.28 against 0.30 at $j = 0$). That ratio equals the emitter amplitude $C_e$, so the paper appears to plot $C_e$ times the eigenstate. The disorder columns show one realization on 81 open cells and are not the paper's realization. With off-diagonal disorder the middle state keeps $\lvert E\rvert < 10^{-15}$ and $\lvert C_{j,a}\rvert < 10^{-16}$; with diagonal disorder it moves to $-0.014J$ and gains weight 0.031 on sublattice $A$.<br>**B.** $10^4$ realizations per point on 41 open cells. Without disorder $1/\lambda_{\mathrm{BS}} = 1.10$ for both states. Off-diagonal disorder at $w = J$ gives $1.40 \pm 0.34$ for the middle state and $1.11 \pm 0.38$ for the upper one. Diagonal disorder at $w = 4J$ gives $0.91 \pm 0.25$ and $0.97 \pm 0.23$, and the upper state passes through a minimum of $0.74 \pm 0.25$ at $w = 2.2J$. These follow the published points. The paper does not say how $\lambda_{\mathrm{BS}}$ is extracted from a disordered state, so agreement at this level depends on our fit (see Conventions).<br>**C.** The exact coupling is half the splitting of the symmetric and antisymmetric middle bound states. It vanishes for every $\delta < 0$ and has maxima 0.71, 0.57, 0.49 and 0.44 (in units of $g^2/J$) for $x_{12} = 0, 1, 2, 3$, as in the paper. For $0 < \delta \lesssim 0.04$ one of the two states has merged into a band, and no circle is drawn.

</div>
</div>
---

## Fig. 4 — Spin Chain with Chiral Long-Range Exchange

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig4.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Exact diagonalization, 20 spins</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig4.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. 4):** **Spin models: phase diagram and correlations**. (**A**) Ground state average polarization obtained by exact diagonalization for a chain with $N_e=20$ emitters with frequency tuned to $\Delta=0$ as a function of the chemical potential $\mu$ and the decay length of the interactions $\xi$. The different phases discussed in the text, a Valence-Bond Solid (VBS) and a Double Néel ordered phase (DN) are shown schematically below […]. (**B**) Correlations $C_\nu(r) = \langle\sigma^{9}_\nu \sigma^{9+r}_\nu\rangle - \langle\sigma^{9}_\nu\rangle\langle\sigma^{9+r}_\nu\rangle$, $\nu=x,y,z$ [$C_x(r)=C_y(r)$] for the same system as in (A) for different interaction lengths, fixing $\mu=0$ (left column). Correlations for different chemical potentials fixing $\xi=5$, darker colors correspond to lower chemical potentials (right column). […] The yellow dashed line marks the value of $1/2$ expected when the interactions are of infinite range.

**gaussianx reproduction & limits:** Lanczos in every sector with $N_\uparrow = 10, \dots, 20$ (dimension up to 184 756) for 59 values of $\xi$, with the ordering of $\delta > 0$ in which every spin is coupled. The largest eigen-residual $\lVert H\psi - E\psi\rVert$ is $9 \times 10^{-10}$. **A.** The magnetization vanishes up to $\mu = 1.00, 0.46, 0.15, 0.15$ and saturates at $\mu = 1.01, 1.54, 2.28, 2.88$ for $\xi = 0.1, 1, 2, 3$ (in units of $\lvert J^{AB}_{nn}\rvert$, on a grid of step 0.01), matching the published boundaries. **B, left.** $C_z(1) = -1.00, -0.56, -0.20$ for $\xi = 0.1, 1.5, 5$. At $\xi = 5$ the $x$ correlations follow the double-Néel pattern with $\lvert C_x\rvert$ between 0.49 and 0.59, close to the infinite-range value $1/2$. **B, right.** The paper does not list its values of $\mu$. We show the ground state of each of the 11 magnetization plateaus at $\xi = 5$, which a scan in $\mu$ visits in order; the steps are at $\mu = 0.15, 0.46, 0.80, 1.18, 1.59, 2.00, 2.43, 2.85, 3.28, 3.72$. For the fully polarized state $C_x(0) = 1$ here because $\sigma_x^2 = 1$; the published curve appears to start at zero.

</div>
</div>
---

## Fig. 5 — Single-Photon Transmission

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig5.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Eqs. (17) and (18)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig5.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. 5):** **Single-photon scattering**. (**A**) Pictorial representation of the scattering process […]. (**B**) Transmission probability for a single emitter coupled to both $A$ and $B$ cavities of the same unit cell (left panel) and two emitters in the $AB$ configuration separated a total of $x_{12}=2$ unit cells (right panel). The parameters in the single emitter case are: $g=0.4J$, $\delta=\pm 0.5$ and $\Delta=1.5J$. The dashed line corresponds to the case where the emitter couples to a single sublattice ($\alpha=0,1$) (does not depend on the sign of $\delta$). When the emitter couples to both sublattices ($\alpha=0.3$), the perfect-reflection resonance experiences a shift that is different for $\delta>0$ (purple line) or $\delta<0$ (blue line). The parameters for the two emitter case are: $g=0.1J$, $\delta=\pm0.5$, and $\Delta\simeq 1.65J$ for which the two QE are in a subradiant configuration if $\delta > 0$.

**gaussianx reproduction & limits:** Only panel B is computed. The dips for $\alpha = 0.3$ sit at $0.0223J$ ($\delta > 0$) and $0.0672J$ ($\delta < 0$) above $\Delta$, equal to $g^2\alpha(1-\alpha)/J(1+\delta)$. For two emitters we take $\Delta = 1.6514J$, the root of $k x_{12} - \phi(k) = n\pi$ nearest to the quoted $1.65J$, where $\Gamma_e = 0.0223J$. For $\delta > 0$ there is one dip of full width $2.09\,\Gamma_e$ at half depth. For $\delta < 0$ the transmission returns to 0.9997 on our grid at $0.526\,\Gamma_e$, the V-type transparency frequency marked by the dashed line.

</div>
</div>
---

## Fig. S1 — Integration Contour (schematic)

[![Published Fig. S1](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS1.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS1.webp)

The published schematic is shown for reference and is not redrawn. `single_qe_contour_decomposition` evaluates the three kinds of contribution it shows: residues at the real poles outside the bands, residues at the second-sheet poles below the bands, and the four detours around the band edges.

---

## Fig. S2 — Weights of Poles and Branch Cuts

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. S2](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS2.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Contour decomposition</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S2](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS2.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. S2):** Non-Markovian dynamics. (a) Absolute value of the different contributions to the single QE dynamics at time $t=0$ as a function of the emitter detuning $\Delta$; bound state residues $|R(z_\mathrm{BS})|$ (circles), unstable pole residues $|R(z_\mathrm{UP})|$ (squares) and branch-cut contributions $|C_{\mathrm{BC},j}(0)|$ (crosses). The system parameters are $\delta=0.5$ and $g=0.4J$. (b) Comparison between the exact decay rate given by the imaginary part of the complex poles of $G_e$ (diamonds) and the approximate Markovian decay rate (black lines) for the same parameters as in (a)

**gaussianx reproduction & limits:** 140 detunings with 1024 quadrature nodes per detour. The contributions sum to $C_e(0) = 1$ within $5 \times 10^{-13}$ at every detuning. Unstable poles with real part inside a band exist for $0.93 \le \lvert\Delta\rvert/J \le 2.13$, slightly beyond the band $[1, 2]$ as in the paper, with $-2\,\mathrm{Im}\,z_{\mathrm{UP}}$ between $0.29J$ and $0.37J$. The Markov rate has its minimum $0.32J$ at the band centre and diverges at the edges.

</div>
</div>
---

## Fig. S3 — Algebraic Decay at a Band Edge

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. S3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. S3](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS3.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Ring of 1200 cells and contour integral</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S3](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS3.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. S3):** Decaying part of the dynamics of a single emitter with parameters $\Delta=-2J$, $|\delta|=0.5$ and $g=0.2J$.

**gaussianx reproduction & limits:** $D(t)$ is the emitter amplitude on a ring of 1200 cells minus the three bound-state terms. It agrees with the contour integral to $1.5 \times 10^{-8}$ (relative) at $tJ = 10, 30, 100, 300, 1000$. A fit over $100 \le tJ \le 1000$ gives the exponent $-2.98$. The red line is $\lvert K_0(t)\rvert^2 = \lvert 2J^2(1+\delta^2) - x_0^2\rvert / (\pi \lvert x_0\rvert g^4 t^3)$ with its computed prefactor; the paper draws a line proportional to $t^{-3}$. The other three band edges add an oscillating part, so $\lvert D\rvert^2$ averages 1.04 times the line.

</div>
</div>
---

## Fig. S4 — Two-Emitter Bound States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. S4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. S4](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS4.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Pole equation in both parity sectors</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S4](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS4.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. S4):** Bound states for the symmetric (continuous) and the antisymmetric (dashed) subspaces as a function of the QEs transition frequency in the topological (a) and the trivial (b) cases; $g=0.8J$ and $x_{12}=0$. The shaded areas mark the bath's band regions, where no bound states can be found.

**gaussianx reproduction & limits:** 641 detunings. The symmetric upper state appears, and the symmetric middle state appears ($\delta < 0$) or vanishes ($\delta > 0$), within one grid step ($0.0125J$) of $\Delta_c^{\mathrm{out}} = 1.36J, 1.787J$ and $\Delta_c^{\mathrm{mid}} = -1.64J, 0.787J$. On a periodic chain of 200 cells every eigenvalue in a gap coincides with one of these poles to $10^{-9}$.

</div>
</div>
---

## Fig. S5 — Finite Baths and Edge States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1811.04390 Fig. S5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. S5](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS5.webp)](../../assets/benchmarks/bello_2019_topological_wqed/orig_1811_figS5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Open chains of 40 and 10 cells</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S5](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS5.webp)](../../assets/benchmarks/bello_2019_topological_wqed/repro_1811_figS5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1811.04390 Fig. S5):** Finite-size effects. (Left panel) Bath dynamics in the topological, $\delta=-0.3$, (a) and trivial, $\delta=0.3$ (b) regimes, for a lattice with $N=40$ unit cells and open boundary conditions. A single QE with $\Delta=0$ is coupled with strength $g=0.2J$ to the middle of the bath. The color shows the probability to find the photon in each site of the lattice. […] Below (c), it is shown the probability to find the emitter in the excited state for both the topological (blue) and trivial (red) cases. The dashed black line is a cosine function with frequency $2\tilde{\omega}_0$, as obtained by a more precise treatment using Green functions. (Right panel) Dynamics for two QEs coupled to the $A/B$ lattices respectively, placed symmetrically around the middle of the bath ($\Delta=0$) with parameters $N=10$, $g=0.1J$, $x_{12}=3$, and $\delta=0.3$ (d), $\delta=-0.3$ (e). The dashed black line is a cosine with a frequency obtained from the exact treatment with Green functions.

**gaussianx reproduction & limits:** **(a–c)** The emitter couples to $B_{19}$ of 40 cells; the maps show the photon probability per unit cell on a logarithmic scale of three decades. In the topological chain the excitation moves between the emitter and the right edge with $\tilde\omega_0 = 6.9607 \times 10^{-7}J$, the same from the extended Green's function and from diagonalization, and a population period of $4.51 \times 10^{6}/J$. The three-level model gives $7.08 \times 10^{-7}J$. In the trivial chain the population stays above 0.90. **(d)** Emitters on $A_3$ and $B_6$ of 10 cells exchange the excitation with $J_{12} = 1.191 \times 10^{-3}J$ (Markov value $1.201 \times 10^{-3}J$) and a maximum transfer of 0.997. **(e)** With edge states the poles of the extended Green's function are $0.01219J$ and $0.01408J$; diagonalization gives $0.01221J$ and $0.01407J$. The dashed envelope uses their difference. The paper places the emitter of (a–c) only as “the middle of the bath”; $B_{19}$ reproduces the published period.

</div>
</div>
