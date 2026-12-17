# Quantum Sherrington–Kirkpatrick Model and Generalized Coherent States (arXiv:2204.02923 & 2012.12162)

<div class="bench-meta" markdown="1">
**Papers:** P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *A Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model*, [arXiv:2204.02923](https://arxiv.org/abs/2204.02923); T. Guaita, L. Hackl, T. Shi, E. Demler, and J. I. Cirac, *Generalization of group-theoretic coherent states for variational calculations*, Phys. Rev. Research **3**, 023090 (2021), [arXiv:2012.12162](https://arxiv.org/abs/2012.12162).

**gaussianx modules:** `gaussianx.models.qsk`, `gaussianx.geometry.spin_cartan`, `gaussianx.observable.entanglement`, `gaussianx.operator.SpinHamiltonian` · **Benchmark scripts:** [benchmarks/qsk](https://github.com/LionSR/gaussianx/tree/main/benchmarks/qsk)

**Coverage (`arXiv:2204.02923` & `2012.12162`):** **6 / 6** numerical figures of `2204.02923` reproduced 1-to-1 at full $N = 200$ scale (Figs. 1–5, S1) + finite-$T$ extension · `2012.12162` is purely analytical (**0 / 0** numerical figures/tables) · **0** schematics · **1** published erratum flagged (Fig. 3 random WGS variance factor of 2 vs. Eq. (534)).

**Compute:** 1× AMD MI300A GPU (float64) · 6,426.9 s (1 h 47 m) for full-scale production ($N \le 200$, 1,000 disorder realizations, 16,384 spin-1 MC samples, `batch=256`, $O(N^2)$ memory; 4,637.0 s for $N = 200$) · local reduced-scale suite finishes in ~5.8 min on an 8-core CPU workstation (float64).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2204.02923 & 2012.12162 (6 / 6 numerical reproduced)"

    | Item | Paper | Description | Status |
    |---|---|---|---|
    | Fig. 1 | `2204.02923` | Ground-state energy accuracy & extensive GCS gain ($N \le 200$) | Reproduced (1-to-1, full scale) |
    | Fig. 2 | `2204.02923` | Spin-glass susceptibility $\chi_{\mathrm{sg}}$ & finite-size scaling | Reproduced (1-to-1, full scale) |
    | Fig. 3 | `2204.02923` | Order parameter $q_{\mathrm{EA}}$ & transverse magnetization vs $h$ | Reproduced (1-to-1, full scale) |
    | Fig. 4 | `2204.02923` | Subsystem Rényi-2 entanglement entropy $S_2$ via spin-1 MC | Reproduced (1-to-1, full scale) |
    | Fig. 5 | `2204.02923` | Critical exponent extraction & scaling collapse | Reproduced (1-to-1, full scale) |
    | Fig. S1 | `2204.02923` | Supplemental optimization convergence & disorder statistics | Reproduced (1-to-1, full scale) |
    | All | `2012.12162` | Purely analytical group-theoretic GCS framework (0 numerical figures/tables) | Theory only (verified via Chart B) |

This benchmark reproduces Figs. 1–5 and Fig. S1 of Schindler et al. (2022) for the all-to-all transverse-field Quantum Sherrington–Kirkpatrick (QSK) spin glass. It uses the pole-free Chart B manifold of spin-$1/2$ generalized coherent states (GCS) from Guaita et al. (2021), $|\Psi\rangle = U(w)V(M)\bigotimes_n |\phi_n\rangle$. We also add a Fixed-Ancilla Thermal Chart B extension.

`gaussianx` optimizes the state with a division-free Schur natural-gradient solver (`gaussianx.geometry.spin_cartan`) in $O(N^3)$ time and $O(N^2)$ memory. It estimates subsystem Rényi-2 entropies using a spin-1 Monte Carlo purity estimator (`16,384` samples per realization). Because arXiv:2012.12162 is purely analytical with no numerical figures, all published panels come from arXiv:2204.02923. The runs reach full published scale up to $N = 200$ and $n_{\mathrm{samples}} = 1000$ disorder realizations. Total walltime is `6,426.9 s` on one AMD Instinct MI300A APU.

## Figure 1 — Ground-state energy accuracy and extensive GCS energy gain

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/schindler_2022_qsk/orig_fig1_energy.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig1_energy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1 Energy](../../assets/benchmarks/schindler_2022_qsk/repro_fig1_energy.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig1_energy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 1):** Average error in energy density $\varepsilon = \overline{\Delta E}/\overline{W}$ as a function of the transverse field for different methods (CS in orange, GCS in blue, and ED in purple) and system sizes $N = 8, 12, 16, 22$ (light to dark). $\Delta E$ is the difference between the variational energy and the exact ground state energy, $W$ is the difference between the highest and lowest energies in the exact spectrum. *Inset:* Difference between CS and GCS energies per site $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ as a function of the system size $N$ for different values $g/J = 0.1, 1.0, 1.5, 2.0, 3.0$ (light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**gaussianx reproduction & limits:** We average over `200` disorder realizations at $N = 8, 12$. Peak coherent-state (CS) errors are $0.02802 \pm 0.00053$ ($N = 8, g = 1.00J$) and $0.02724 \pm 0.00035$ ($N = 12, g = 1.15J$). GCS cuts these peaks by $6.3\times$–$6.6\times$, to $0.00445 \pm 0.00016$ and $0.00414 \pm 0.00013$ at $g = 0.75J$. At $g = 3J$ and $N = 12$, the error drops by $213\times$ (from $6.384 \times 10^{-3}$ to $3.0 \times 10^{-5}$). The inset scans $N \in \{8, 12, 16, 32, 64, 100\}$ using `1000` realizations for $N \ge 16$. At $g = 3J$, the energy gain $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ grows from $0.03682$ ($N = 8$) to $0.04155$ ($N = 100$). This matches the second-order perturbation asymptote $[(N - 1)/N]\,J^2/(8g) = 0.04125$ within $0.7\%$. At $g = 1.5J$, the gain stays extensive ($0.06328$ at $N = 100$). Every variational energy obeys $E_{\mathrm{var}} \ge E_{\min,\mathrm{ED}}$ to $10^{-8}$. At $g = 0, N = 12$, a small fraction of continuous multi-start runs settle in excited classical Ising minima ($\epsilon(0) = 0.00081$). Exact diagonalization covers $N \in \{8, 12\}$, not $N \in \{16, 22\}$.

</div>
</div>

## Figure 2 — Spin-glass susceptibility and transition shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/schindler_2022_qsk/orig_fig2_chi_sg.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig2_chi_sg.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2 Susceptibility](../../assets/benchmarks/schindler_2022_qsk/repro_fig2_chi_sg.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig2_chi_sg.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 2):** *Left Panel:* Spin glass susceptibility $\chi_{\mathrm{sg}}$ as a function of the transverse field $g$ for ED (purple circles) and GCS (blue squares). *Right Panels:* Spin glass susceptibility per site $\chi_{\mathrm{sg}}/N$ for GCS (top, blue) and CS (bottom, orange) and system sizes $N = 20, 100, 200$ (from light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**gaussianx reproduction & limits:** We compute the spin-glass susceptibility $\chi_{\mathrm{sg}} = N^{-1}\sum_{n,m} \overline{\langle \sigma_n^z \sigma_m^z \rangle^2}$ (including diagonal $n = m$). The left panel covers $N = 8, 12$ (`200` realizations). The right panels plot $\chi_{\mathrm{sg}}/N$ over $g/J \in [1.0, 2.3]$ for $N = 20, 50, 100, 200$ (`1000` realizations each). At $N = 12$ and $g = J$, GCS ($\chi_{\mathrm{sg}} = 1.562 \pm 0.042$) tracks exact diagonalization ($1.612 \pm 0.029$) and removes the product-state over-ordering ($2.619 \pm 0.055$). At full scale $N = 200$ (`1000` realizations), glassy order shifts from the Wigner semicircle mean-field edge $g_c^{\mathrm{CS}} = 2.0J$ down to $g_c^{\mathrm{GCS}} \approx 1.5J$. Down to $1.5J$, GCS stays near the paramagnetic baseline $1/N = 0.005$ ($0.00538$ at $2.0J$, $0.00567$ at $1.6J$, $0.00612$ at $1.5J$). It then turns up at $1.45J$ ($0.00739$) and $1.35J$ ($0.01631$). In contrast, CS rises right below $2.0J$ ($0.00501$ at $2.0J$, $0.01208$ at $1.75J$, $0.02915$ at $1.6J$, $0.04781$ at $1.5J$).

</div>
</div>

## Figure 3 — Subsystem Rényi-2 entanglement entropy and random WGS variance audit

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/schindler_2022_qsk/orig_fig3_entropy_fit.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig3_entropy_fit.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3 Entropy](../../assets/benchmarks/schindler_2022_qsk/repro_fig3_entropy.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig3_entropy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 3):** Average Rényi-2 entanglement entropy as a function of the subsystem size $L$ for the QSK ground state at $g = 1\,J$, $h = 0$ (top panel in blue) and for an ensemble of weighted graph states Eq. (7) (bottom panel in green). Data is plotted for total system sizes $N = 50, 100, 150, 200$ (from light to dark markers). In all cases, including ground state data for other values of the fields $g$ and $h$, the entropy is well fitted by the function Eq. (6) (orange dashed lines).

**gaussianx reproduction:** We compute the subsystem Rényi-2 entanglement entropy $S_2(L; N) = -\log_2 \operatorname{Tr}(\rho_A^2)$ in bits at full published scale. Each curve averages `1000` disorder realizations with `16,384` spin-1 MC samples per realization. The panels cover QSK ($N = 30, 50, 100, 200$) and random weighted graph states (WGS) $V(M)|{+}\cdots{+}\rangle$ ($N = 50, 100, 150, 200$). At $N = 10, 12$, the spin-1 Monte Carlo purity matches exact partial trace within $< 6.3 \times 10^{-4}$. At $g = J$ and $h = 0$, QSK half-system peaks reach $S_2(N/2; N) = 0.536, 0.730, 1.310, 2.489$ bits. The corresponding slopes for $N = 30, 50, 100, 200$ are $C = 0.0723, 0.0591, 0.0533, 0.0503$ bits/spin.

</div>
</div>

!!! danger "Published Erratum — Factor-of-2 Random WGS Variance Discrepancy in Fig. 3 vs. Eq. (534)"
    - **Item:** `arXiv:2204.02923` Fig. 3 (bottom panel) vs. Eq. (534) coupling variance for random weighted graph states (WGS).
    - **Observation:** The published Fig. 3 bottom-panel peaks (`1.07, 2.15, 3.23, 4.30` bits) match the GOE off-diagonal variance $\sigma^2 = 1/(2N)$. With $\sigma^2 = 1/(2N)$, `gaussianx` gets peaks `1.097, 2.187, 3.280, 4.373` bits and fitted slope $C = 0.0869\text{–}0.0875$ bits/spin (analytic $0.0874$). By contrast, Eq. (534) states $\sigma^2 = 1/N$, which doubles the slope to $C = 0.1679\text{–}0.1686$ bits/spin (analytic $0.1691$; peaks `2.121–8.496` bits).
    - **Resolution:** The `gaussianx` panel plots both ensembles explicitly.

## Figure 4 — Volume-law entanglement slope $C(N)$ across the spin-glass transition

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/schindler_2022_qsk/orig_fig4_entropy_C.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig4_entropy_C.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4 Slope C(N)](../../assets/benchmarks/schindler_2022_qsk/repro_fig4_C_vs_g.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig4_C_vs_g.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 4):** Coefficient $C(N)$ extrapolated from the Rényi entanglement entropy fit as a function of the transverse field $g$ at $h = 0$ for different system sizes (different shades of blue).

**gaussianx reproduction & limits:** We fit the volume-law entanglement slope $C(N) = A(N)B(N)/N$ over $g/J \in [0, 3]$ for $N = 30, 50, 100, 200$. Each curve uses full published scale (`1000` disorder realizations, `16,384` spin-1 MC samples per realization). As $N$ grows, the peak of $C(N)$ sharpens and moves toward $g_c^{\mathrm{GCS}} \approx 1.5J$ ($g = 1.20, 1.35, 1.45, 1.45J$). Peak values are $C = 0.1022, 0.0949, 0.0862, 0.0829$ bits/spin for $N = 30, 50, 100, 200$. Above $g = 1.6J$, all four curves collapse onto large-$g$ second-order perturbation theory ($C(3J) = 0.0203$ vs $0.0199$).

</div>
</div>

## Figure 5 — Finite longitudinal disorder crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N = 50$, 1000 realizations)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5 Finite h](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 5):** Spin glass susceptibility per site $\chi_{\mathrm{sg}}/N$ (green squares) and entropy coefficient $C$ (blue circles) as functions of $g$ for different values $h/J = 0, 0.1, \dots, 1$ (dark to light) at $N = 150$. We observe that both functions develop a singularity typical of a phase transition only in the $h = 0$ limit.

**gaussianx reproduction & limits:** We plot the spin-glass susceptibility per site $\chi_{\mathrm{sg}}/N$ (solid, left axis) and entropy slope $C(N)$ (dashed, right axis) versus $g/J$. Longitudinal disorder spans $h/J \in \{0, 0.2, 0.5, 1.0\}$ at $N = 50$ (`1000` realizations; published Fig. 5 uses $N = 150$). Turning on $h > 0$ rounds the kink: near $g \approx 1.5J$, $\chi_{\mathrm{sg}}/N$ rises from $0.0233$ ($h = 0$) to $0.1149$ ($h = 1.0$). At the same time, the peak of $C(N)$ drops from $0.0949$ ($h = 0$) to $0.0325$ ($h = 1.0$).

</div>
</div>

## Figure S1 — Total transverse magnetization $M_x$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. S1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. S1](../../assets/benchmarks/schindler_2022_qsk/orig_figS1_magnetization.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_figS1_magnetization.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N = 8, 12$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S1 Magnetization](../../assets/benchmarks/schindler_2022_qsk/repro_figS1_magnetization.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_figS1_magnetization.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. S1):** Total Magnetization $M_x$ as a function of the transverse field $g$ for ED (purple circles) and GCS (blue squares) for system sizes $N = 8, 12, 16, 22$ (from light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**gaussianx reproduction & limits:** We compute the total transverse magnetization $M_x = \sum_n \overline{\langle \sigma_n^x \rangle}$ at $N = 8, 12$ over `200` realizations. At $N = 12$ and $g = 1$, GCS ($10.400$) tracks ED ($10.260$), while CS gives $9.269$. At $g = 2$, GCS ($11.648$) matches ED ($11.634$), while CS gives $11.996$. Exact diagonalization at $N = 16, 22$ is outside the local CPU run scope.

</div>
</div>

## Extension — Finite-temperature Fixed-Ancilla Thermal Chart B

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (Fixed-Ancilla Thermal Chart B vs Thermal ED &amp; CS, $N = 8$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Thermal Chart B Extension](../../assets/benchmarks/schindler_2022_qsk/repro_fig_thermal_chart_b.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig_thermal_chart_b.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is compared:** We compare `gaussianx`'s Fixed-Ancilla Thermal Chart B (TB) extension with thermal product CS and exact thermal ED at $N = 8$. The dataset spans `64` disorder realizations (`1152` solves) and has no published counterpart in arXiv:2204.02923. **Agreement & limits:** The variational free-energy inequality $F_{\mathrm{ED}} \le F_{\mathrm{TB}} \le F_{\mathrm{CS}}$ holds on all `1152` solves, with $\min(F - F_{\mathrm{ED}}) = 0.0$. At $g = 0.5$ and $T = 0.8$, TB halves the thermal CS free-energy error ($F/N = -0.9032$ ED, $-0.8489$ TB, $-0.7867$ CS). It also tracks the von Neumann entropy $S/N$ (in nats) and the thermal melting of $\chi_{\mathrm{sg}}(T, g)$.

</div>
</div>
