# Variational Geometry of Closed Quantum Systems (arXiv:2004.01015)

<div class="bench-meta" markdown="1">
**Paper:** L. Hackl, T. Guaita, T. Shi, J. Haegeman, E. Demler, and J. I. Cirac, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), [arXiv:2004.01015](https://arxiv.org/abs/2004.01015).

**gaussianx modules:** `gaussianx.geometry.projection`, `gaussianx.geometry.phase`, `gaussianx.driver.evolution`, `gaussianx.observable.tangent`, `gaussianx.observable.linear_response` · **Benchmark scripts:** [benchmarks/geometry](https://github.com/LionSR/gaussianx/tree/main/benchmarks/geometry)

**Coverage (`arXiv:2004.01015`):** **1 / 1** numerical figure reproduced 1-to-1 (Fig. 4) · **0** numerical tables · **7** schematic/conceptual figures & **3** conceptual tables excluded (Figs. 1–3, 5–8; Tables 1–3) · **1** substantive erratum flagged (Fig. 4 swapped panel labels).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2004.01015 (1 / 1 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Figs. 1–3, 5–8 & Tables 1–3 | Manifold geometry schematics, tangent projections & conceptual method tables | Schematic / conceptual (excluded) |
    | Fig. 4 | Non-Kähler two-mode bosonic Lagrangian vs McLachlan phase portraits | Reproduced (1-to-1; erratum flagged) |

!!! warning "Reproducibility Protocol — Printed Erratum (Swapped Panel Labels in Fig. 4)"
    - **Item:** `arXiv:2004.01015` Fig. 4 (Example 20 non-Kähler coherent submanifold).
    - **Observation:** In the published Fig. 4, the printed labels for the Lagrangian and McLachlan phase portraits are interchanged relative to their defining equations in Sec. III.
    - **Verification:** Independently verified via exact 256-dimensional Fock-space projection of all four variational principles (`lagrangian`, `mclachlan`, `kahlerized`, `imaginary_time`) in `benchmarks/geometry/`; Lagrangian preserves energy identically along closed orbits whereas McLachlan dissipates energy along non-Kähler trajectories.
    - **Resolution:** The `gaussianx` reproduction plots both exact flows with corrected labels and confirms zero drift against Fock-space projection.

This benchmark reproduces Example 20 and Fig. 4 of Hackl et al. (2020) on a two-mode non-Kähler bosonic coherent submanifold, audits the equations against an independent 256-dimensional Fock-space implementation, and extends the verification to a 4D partially Kähler manifold and the Sec. IV.B–C excitation and linear-response formalism. All four variational principles (`lagrangian`, `mclachlan`, `kahlerized`, and `imaginary_time`), conserved-quantity projections, and Berry-phase tracking are evaluated through the unified `gaussianx.geometry.project_flow` interface.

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

- **Setup:** `driver.RealTime` ($dt = 10^{-3}$) integrates the two-mode non-Kähler bosonic coherent submanifold of Example 20 ($\epsilon_1 = 1, \epsilon_2 = 2$, initial condition $\tilde{z} = (1, 0)$, $r \in \{0, 0.3\}$, $\phi \in \{0, 0.3\}$) through `gaussianx.geometry.project_flow`.
- **Agreement:** The integrator matches exact closed-form evolutions $e^{tK_2}$ and $e^{tK_1}$ to $1.47 \times 10^{-13}$ and an independent 256-dimensional Fock-space implementation to $10^{-10}$–$10^{-16}$.
- **Limits & errata:** The audit identifies six errata in arXiv:2004.01015, most notably that Eqs. (274)–(275) and the legend of `figure4.pdf` swap the Lagrangian and McLachlan labels: true Lagrangian evolution traces the energy-conserving ellipse ($b/a = 0.876$, red solid) while true McLachlan evolution traces the particle-number-conserving unit circle (blue dashed). Additional documented errata cover $\phi \leftrightarrow 2\phi$ between Eqs. (101) and (272), the $r \to -r$ sign flip between Ex. 7 and Ex. 20, the distinction between canonical readout $P_{\mathrm{obs}}$ and $g$-orthogonal projector $P_{\mathrm{orth}}$ in Eq. (271), and $\sinh(2\phi) \to \sinh(2r)$ in Eq. (277).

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

- **Setup:** gaussianx records time traces along panel (a) ($r = 0.3, \phi = 0.3$, Kähler defect $\tanh^2 2r = 0.2884$) of energy $E(t)$, particle number $\langle \hat N(t) \rangle$, instantaneous Schrödinger residual $\|(\partial_t + i\hat H)|\psi\rangle\|$, and geometric/total phase (`PhasedState`, `berry_phase_rhs`) for Exact, Lagrangian, McLachlan, and energy-constrained McLachlan (`conserve=(H,)`) flows.
- **Agreement:** Lagrangian evolution holds $E_0 = 0.592895$ constant and cancels the dynamic phase identically ($\varphi_{\mathrm{tot,Lag}}(4.5) = 2.13 \times 10^{-18}\text{ rad}$), whereas McLachlan holds $N_0 = \frac{1}{2}\cosh(0.6) = 0.592733$ constant while $E(t)$ oscillates up to $0.772635$ and total phase drifts to $-1.1021\text{ rad}$. Energy-constrained McLachlan restores $E$ conservation to $1.89 \times 10^{-15}$ while maintaining the pointwise residual ordering $\text{McLachlan} \le \text{McLachlan (conserve } E\text{)} < \text{Lagrangian}$ (time means $0.5854 \le 0.5884 < 0.6940$).
- **Limits & errata:** No published diagnostic figure appears in arXiv:2004.01015; these conservation and residual traces directly verify the swapped Lagrangian and McLachlan legend documented in Fig. 4.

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

- **Setup:** Panels (a,b) embed a 4D partially Kähler submanifold (one $c = 1$ Kähler plane coupled to one $c = \mathrm{sech}(0.9) = 0.6978$ non-Kähler plane across 3 modes) to separate all three variational principles (`lagrangian`, `mclachlan`, `kahlerized`), because Kählerized dynamics freezes identically in 2D Fig. 4. Panels (c,d) compare linearized TDVP modes, projected Ritz eigenvalues, frozen quasiparticles, and exact Fock diagonalization across the self-trapping transition ($g_c = \sqrt{\omega_b t/2} = 0.5477$) of the $\mathbb{Z}_2$-symmetric Holstein dimer ($t = 0.6, \omega_b = 1.0$), plus retarded susceptibility $\chi_{xx}(\omega + i\eta)$ at $g = 0.45, \eta = 0.08$.
- **Agreement:** Under dense $\mathrm{GL}(4)$ coordinate mixing, `project_flow` preserves intrinsic coordinate invariance to $\le 2.22 \times 10^{-15}$ for all three principles; Kählerized dynamics freezes the $c < 1$ sector to zero drift while conserving $E_0 = 1.367361$ to $1.78 \times 10^{-15}$. On the Holstein dimer, TDVP softens continuously at $g_c$ while Ritz levels remain gapped and satisfy $E_{\mathrm{var}} + \mu_k \ge E_k^{\mathrm{exact}}$ everywhere. The tangent resolvent matches the Proposition 11 spectral sum to $3.90 \times 10^{-14}$, obeys the $f$-sum rule $\sum_n \omega_n W_n = \omega_b$ to $10^{-14}$, and matches a real-time weak-kick simulation ($\epsilon = 10^{-6}, T = 160$) to $3.87 \times 10^{-6}$ relative error.
- **Limits & errata:** No numerical figures appear in Sec. IV.B–C of arXiv:2004.01015, so all panels are verified directly against Fock diagonalization, coordinate-invariance tests, and sum rules.

</div>
</div>
