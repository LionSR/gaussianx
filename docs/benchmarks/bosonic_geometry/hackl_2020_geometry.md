# Variational Geometry of Closed Quantum Systems (arXiv:2004.01015)

<div class="bench-meta" markdown="1">
**Paper:** L. Hackl, T. Guaita, T. Shi, J. Haegeman, E. Demler, and J. I. Cirac, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), [arXiv:2004.01015](https://arxiv.org/abs/2004.01015).

**gaussianx modules:** `gaussianx.geometry.projection`, `gaussianx.geometry.phase`, `gaussianx.driver.evolution`, `gaussianx.observable.tangent`, `gaussianx.observable.linear_response` · **Benchmark scripts:** [benchmarks/geometry](https://github.com/LionSR/gaussianx/tree/main/benchmarks/geometry)

**Coverage (`arXiv:2004.01015`):** **1 / 1** numerical figure reproduced 1-to-1 (Fig. 4) · **0** numerical tables · **7** schematic/conceptual figures & **3** conceptual tables excluded (Figs. 1–3, 5–8; Tables 1–3) · **1** substantive erratum flagged (Fig. 4 swapped panel labels).

**Compute:** Single CPU workstation (float64) · 2-mode Fig. 4 (4,500 RK4 steps + 256-dim Fock audit), 3-mode 4D partially Kähler trajectories, and 26-point Holstein-dimer spectra with real-time linear response ($T = 160$, 40–60-level Fock reference).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2004.01015 (1 / 1 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Figs. 1–3, 5–8 & Tables 1–3 | Manifold geometry schematics, tangent projections & conceptual method tables | Schematic / conceptual (excluded) |
    | Fig. 4 | Non-Kähler two-mode bosonic Lagrangian vs McLachlan phase portraits | Reproduced (1-to-1; erratum flagged) |

!!! danger "Published Erratum — Six Verified Errata in arXiv:2004.01015 (Including Swapped Fig. 4 Labels)"
    - **Item:** `arXiv:2004.01015` Fig. 4 and Example 20 (non-Kähler coherent submanifold, Eqs. (101) and (271)–(277)).
    - **Observation:** Eqs. (274)–(275) and the legend of `figure4.pdf` swap the **Lagrangian** and **McLachlan** labels. True Lagrangian evolution traces the energy-conserving ellipse ($b/a = 0.876$, red solid). True McLachlan evolution traces the particle-number-conserving unit circle (blue dashed). Four other errata appear in the text: $\phi \leftrightarrow 2\phi$ between Eqs. (101) and (272), and an $r \to -r$ sign flip between Ex. 7 and Ex. 20. We also flag the distinction between canonical readout $P_{\mathrm{obs}}$ and $g$-orthogonal projector $P_{\mathrm{orth}}$ in Eq. (271), plus $\sinh(2\phi) \to \sinh(2r)$ in Eq. (277).
    - **Verification:** We checked all four variational principles (`lagrangian`, `mclachlan`, `kahlerized`, `imaginary_time`) with an independent 256-dimensional Fock-space projection in `benchmarks/geometry/`. Lagrangian flow conserves energy identically on closed orbits. McLachlan flow does not conserve energy along non-Kähler trajectories.
    - **Resolution:** `gaussianx` plots both exact flows with corrected labels and matches Fock-space projection with zero drift.

This benchmark reproduces Example 20 and Fig. 4 of Hackl et al. (2020) on a two-mode non-Kähler bosonic coherent submanifold. We check every equation against an independent 256-dimensional Fock-space implementation. We also extend the test to a 4D partially Kähler manifold and the Sec. IV.B–C excitation and linear-response formalism. The unified `gaussianx.geometry.project_flow` interface runs all four variational principles (`lagrangian`, `mclachlan`, `kahlerized`, `imaginary_time`), conserved-quantity projections, and Berry-phase tracking.

## Figure 4 — Non-Kähler Lagrangian vs McLachlan phase portraits

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2004.01015 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/hackl_2020_geometry/orig_fig4_nonkahler.webp)](../../assets/benchmarks/hackl_2020_geometry/orig_fig4_nonkahler.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (corrected labels)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4 Phase Portraits](../../assets/benchmarks/hackl_2020_geometry/repro_fig4_principles.webp)](../../assets/benchmarks/hackl_2020_geometry/repro_fig4_principles.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2004.01015 Fig. 4):** Comparison of variational principles. We illustrate how exact, Lagrangian, and McLachlan evolution differ in Example 9. We choose $\epsilon_1 = 1$, $\epsilon_2 = 2$, initial conditions $\tilde{z} \equiv (1, 0)$, and $r = 0.3$ for non-Kähler, $r = 0$ for Kähler, $\phi = 0.3$ for coupled, and $\phi = 0$ for uncoupled. To indicate speed, we place an arrow at $t \in \{1.5, 3, 4.5\}$. (a) All trajectories differ, (b) Lagrangian and McLachlan give the same trajectories with different speed, (c) Lagrangian and McLachlan agree, (d) Lagrangian and McLachlan become exact.

**gaussianx reproduction & limits:**

- **Setup:** `driver.RealTime` ($dt = 10^{-3}$) integrates the two-mode non-Kähler bosonic coherent submanifold of Example 20 via `gaussianx.geometry.project_flow`. Parameters are $\epsilon_1 = 1$, $\epsilon_2 = 2$, initial state $\tilde{z} = (1, 0)$, $r \in \{0, 0.3\}$, and $\phi \in \{0, 0.3\}$.
- **Agreement:** The integrator matches the exact closed-form evolutions $e^{tK_2}$ and $e^{tK_1}$ to $1.47 \times 10^{-13}$. It also matches an independent 256-dimensional Fock-space implementation to $10^{-10}$–$10^{-16}$.
- **Scope & limits:** See the red **Published Erratum** banner above for all six verified errata in Eqs. (101), (271)–(277), and `figure4.pdf`.

</div>
</div>

## Figure 4 Diagnostics — Conservation laws, Schrödinger residual, and Berry phase

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Diagnostics (audit of Fig. 4(a))</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4 Diagnostics](../../assets/benchmarks/hackl_2020_geometry/repro_fig4_diagnostics.webp)](../../assets/benchmarks/hackl_2020_geometry/repro_fig4_diagnostics.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx diagnostics & limits:**

- **Setup:** Along panel (a) ($r = 0.3$, $\phi = 0.3$, Kähler defect $\tanh^2 2r = 0.2884$), `gaussianx` compares Exact, Lagrangian, McLachlan, and energy-constrained McLachlan (`conserve=(H,)`) flows. It records energy $E(t)$, particle number $\langle \hat N(t) \rangle$, instantaneous Schrödinger residual $\|(\partial_t + i\hat H)|\psi\rangle\|$, and geometric/total phase (`PhasedState`, `berry_phase_rhs`).
- **Agreement:** Lagrangian flow holds energy $E_0 = 0.592895$ fixed and cancels the dynamic phase identically ($\varphi_{\mathrm{tot,Lag}}(4.5) = 2.13 \times 10^{-18}\text{ rad}$). McLachlan flow instead holds particle number $N_0 = \frac{1}{2}\cosh(0.6) = 0.592733$ fixed. Along it, $E(t)$ oscillates up to $0.772635$ and the total phase drifts to $-1.1021\text{ rad}$. Energy-constrained McLachlan restores $E$ conservation to $1.89 \times 10^{-15}$. It keeps the pointwise residual order $\text{McLachlan} \le \text{McLachlan (conserve } E\text{)} < \text{Lagrangian}$ (time means $0.5854 \le 0.5884 < 0.6940$).
- **Scope & limits:** arXiv:2004.01015 contains no published diagnostic plot. These conservation and residual traces verify the swapped Lagrangian and McLachlan legend in Fig. 4.

</div>
</div>

## Extension — 4D partially Kähler divergence, excitation spectra, and linear response

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (arXiv:2004.01015 Sec. IV.B–C)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Kahlerized and Modes](../../assets/benchmarks/hackl_2020_geometry/repro_kahlerized_and_modes.webp)](../../assets/benchmarks/hackl_2020_geometry/repro_kahlerized_and_modes.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx extension & limits:**

- **Setup:** In 2D Fig. 4, Kählerized dynamics freezes identically. To separate all three principles (`lagrangian`, `mclachlan`, `kahlerized`), panels (a,b) use a 4D partially Kähler submanifold across 3 modes. It couples one $c = 1$ Kähler plane to one $c = \mathrm{sech}(0.9) = 0.6978$ non-Kähler plane. Panels (c,d) study the $\mathbb{Z}_2$-symmetric Holstein dimer ($t = 0.6$, $\omega_b = 1.0$) across its self-trapping transition ($g_c = \sqrt{\omega_b t/2} = 0.5477$). They compare linearized TDVP modes, projected Ritz eigenvalues, frozen quasiparticles, and exact Fock diagonalization. They also plot the retarded susceptibility $\chi_{xx}(\omega + i\eta)$ at $g = 0.45, \eta = 0.08$.
- **Agreement:** Under dense $\mathrm{GL}(4)$ coordinate mixing, `project_flow` preserves intrinsic coordinate invariance to $\le 2.22 \times 10^{-15}$ for all three principles. Kählerized flow freezes the $c < 1$ sector with zero drift and conserves energy $E_0 = 1.367361$ to $1.78 \times 10^{-15}$. On the Holstein dimer, TDVP softens continuously at $g_c$. Meanwhile, Ritz levels stay gapped and obey $E_{\mathrm{var}} + \mu_k \ge E_k^{\mathrm{exact}}$ everywhere. The tangent resolvent matches the Proposition 11 spectral sum to $3.90 \times 10^{-14}$ and obeys the $f$-sum rule $\sum_n \omega_n W_n = \omega_b$ to $10^{-14}$. It also matches a real-time weak-kick run ($\epsilon = 10^{-6}$, $T = 160$) within $3.87 \times 10^{-6}$ relative error.
- **Scope & limits:** Sec. IV.B–C of arXiv:2004.01015 has no numerical figures. We verify all panels against Fock diagonalization, coordinate-invariance tests, and sum rules.

</div>
</div>
