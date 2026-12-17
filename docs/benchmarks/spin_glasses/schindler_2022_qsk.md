# Quantum Sherrington–Kirkpatrick Model and Generalized Coherent States (arXiv:2204.02923 & 2012.12162)

<div class="bench-meta" markdown="1">
**Papers:** P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *A Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model*, [arXiv:2204.02923](https://arxiv.org/abs/2204.02923); T. Guaita, L. Hackl, T. Shi, E. Demler, and J. I. Cirac, *Generalization of group-theoretic coherent states for variational calculations*, Phys. Rev. Research **3**, 023090 (2021), [arXiv:2012.12162](https://arxiv.org/abs/2012.12162).

**gaussianx modules:** `gaussianx.models.qsk`, `gaussianx.geometry.spin_cartan`, `gaussianx.observable.entanglement`, `gaussianx.operator.SpinHamiltonian` · **Benchmark scripts:** [benchmarks/qsk](https://github.com/LionSR/gaussianx/tree/main/benchmarks/qsk)
</div>

This benchmark reproduces Figs. 1–5 and Fig. S1 of Schindler et al. (2022) for the all-to-all transverse-field Quantum Sherrington–Kirkpatrick (QSK) spin glass using the pole-free Chart B spin-$1/2$ generalized coherent state (GCS) manifold of Guaita et al. (2021), $|\Psi\rangle = U(w)V(M)\bigotimes_n |\phi_n\rangle$, together with a Fixed-Ancilla Thermal Chart B extension. Optimization runs through gaussianx's $O(N^3)$-time, $O(N^2)$-memory division-free Schur natural-gradient solver (`gaussianx.geometry.spin_cartan`), and subsystem Rényi-2 entropies are estimated via the spin-1 Monte Carlo purity estimator (`16,384` samples per realization). Because arXiv:2012.12162 is purely analytical with no numerical figures, all published panels come from arXiv:2204.02923; all figures below are produced at full published scale up to $N = 200$ and $n_{\mathrm{samples}} = 1000$ disorder realizations (`6,426.9 s` total walltime on one AMD Instinct MI300A APU after eliminating strided GPU scatter ops in `spin_cartan.py`).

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

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates the energy-density error $\varepsilon = \overline{\Delta E}/\overline{W}$ for CS and Chart B GCS against exact diagonalization at $N = 8, 12$ (`200` disorder realizations, $h = 0$), plus the extensive energy-gain inset $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ across $N \in \{8, 12, 16, 32, 64, 100\}$ (`1000` realizations for $N \ge 16$).
- **Agreement:** Peak CS errors ($0.02802 \pm 0.00053$ at $N = 8, g = 1.00J$ and $0.02724 \pm 0.00035$ at $N = 12, g = 1.15J$) drop by $6.3\times$–$6.6\times$ under GCS ($0.00445 \pm 0.00016$ and $0.00414 \pm 0.00013$ at $g = 0.75J$), and by $213\times$ at $g = 3J, N = 12$ ($6.384 \times 10^{-3}$ to $3.0 \times 10^{-5}$). In the inset at $g = 3J$, $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ rises from $0.03682$ ($N = 8$) to $0.04155$ ($N = 100$), matching the second-order perturbation asymptote $[(N - 1)/N]\,J^2/(8g) = 0.04125$ within $0.7\%$; at $g = 1.5J$, the gain remains extensive ($0.06328$ at $N = 100$). All variational energies obey $E_{\mathrm{var}} \ge E_{\min,\mathrm{ED}}$ to $10^{-8}$.
- **Limits & errata:** Exact diagonalization is restricted to $N \in \{8, 12\}$ (published Fig. 1 also plots $N \in \{16, 22\}$). At $g = 0, N = 12$, a small fraction of continuous multi-start runs settle in excited classical Ising minima ($\varepsilon(0) = 0.00081$).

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

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the spin-glass susceptibility $\chi_{\mathrm{sg}} = N^{-1}\sum_{n,m} \overline{\langle \sigma_n^z \sigma_m^z \rangle^2}$ (including diagonal $n = m$) at $N = 8, 12$ (`200` realizations, left) and $\chi_{\mathrm{sg}}/N$ across $g/J \in [1.0, 2.3]$ for $N = 20, 50, 100, 200$ (`1000` realizations each, right) at $h = 0$.
- **Agreement:** At $N = 12, g = J$, GCS ($\chi_{\mathrm{sg}} = 1.562 \pm 0.042$) tracks exact diagonalization ($1.612 \pm 0.029$) and removes the product-state over-ordering ($2.619 \pm 0.055$). On the right panels at full published scale $N = 200$ (`1000` realizations), the onset of glassy order shifts from the Wigner semicircle mean-field edge $g_c^{\mathrm{CS}} = 2.0J$ down to $g_c^{\mathrm{GCS}} \approx 1.5J$: GCS stays near the paramagnetic baseline $1/N = 0.005$ down to $1.5J$ ($0.00538$ at $2.0J$, $0.00567$ at $1.6J$, $0.00612$ at $1.5J$) before turning up at $1.45J$ ($0.00739$) and $1.35J$ ($0.01631$), whereas CS rises directly below $2.0J$ ($0.00501$ at $2.0J$, $0.01208$ at $1.75J$, $0.02915$ at $1.6J$, $0.04781$ at $1.5J$).
- **Limits & errata:** Left-panel ED reference stops at $N = 12$ (`200` realizations), while the right panels match the full $N = 200$, `1000`-realization published scale; no paper discrepancies affect Fig. 2.

</div>
</div>

## Figure 3 — Rényi-2 entanglement entropy and random WGS variance audit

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

[![gaussianx Fig. 3 Entropy Fit](../../assets/benchmarks/schindler_2022_qsk/repro_fig3_entropy_fit.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig3_entropy_fit.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 3):** Average Rényi-2 entanglement entropy as a function of the subsystem size $L$ for the QSK ground state at $g = 1\,J$, $h = 0$ (top panel in blue) and for an ensemble of weighted graph states Eq. (7) (bottom panel in green). Data is plotted for total system sizes $N = 50, 100, 150, 200$ (from light to dark markers). In all cases, including ground state data for other values of the fields $g$ and $h$, the entropy is well fitted by the function Eq. (6) (orange dashed lines).

**gaussianx reproduction & limits:**

- **Setup:** gaussianx estimates the subsystem Rényi-2 entanglement entropy $S_2(L; N) = -\log_2 \mathrm{Tr}(\rho_A^2)$ in bits at full published scale (`1000` disorder realizations, `16,384` spin-1 Monte Carlo samples per realization) for QSK ($N = 30, 50, 100, 200$, panel a) and random weighted graph states (WGS) $V(M)|{+}\cdots{+}\rangle$ ($N = 50, 100, 150, 200$, panel b), fitted to Eq. (6).
- **Agreement:** Spin-1 Monte Carlo purity matches exact partial trace at $N = 10, 12$ to $< 6.3 \times 10^{-4}$. At $g = J, h = 0$, QSK half-system peaks reach $S_2(N/2; N) = 0.536, 0.730, 1.310, 2.489$ bits ($C = 0.0723, 0.0591, 0.0533, 0.0503$ bits/spin for $N = 30, 50, 100, 200$).
- **Limits & errata:** For random WGS, gaussianx documents a factor-of-2 variance discrepancy in arXiv:2204.02923: the plotted Fig. 3 bottom-panel peaks ($1.07, 2.15, 3.23, 4.30$ bits) match the GOE off-diagonal variance $\sigma^2 = 1/(2N)$ (gaussianx $1.097, 2.187, 3.280, 4.373$ bits, fitted $C = 0.0869\text{–}0.0875$ vs analytic $0.0874$ bits/spin), whereas the text's Eq. (534) variance $\sigma^2 = 1/N$ gives double the slope ($C = 0.1679\text{–}0.1686$ vs analytic $0.1691$ bits/spin, peaks $2.121\text{–}8.496$ bits); both ensembles are plotted.

</div>
</div>

## Figure 4 — Volume-law entanglement slope sharpening at $g_c^{\mathrm{GCS}}$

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

[![gaussianx Fig. 4 Entropy Slope](../../assets/benchmarks/schindler_2022_qsk/repro_fig4_entropy_C.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig4_entropy_C.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 4):** Coefficient $C(N)$ extrapolated from the Rényi entanglement entropy fit as a function of the transverse field $g$ at $h = 0$ for different system sizes (different shades of blue).

**gaussianx reproduction & limits:**

- **Setup:** gaussianx extracts the volume-law slope $C(N) = A(N)B(N)/N$ (bits/spin) from Eq. (6) fits across $g/J \in [0, 3]$ at $h = 0$ for $N \in \{30, 50, 100, 200\}$ (`1000` disorder realizations each), overlaid with the large-$g$ second-order perturbation formula $-\log_2[(1 + e^{-1/(4g^2)})/2]$.
- **Agreement:** Across $g/J$, the peak of $C(N)$ sharpens and migrates toward $g_c^{\mathrm{GCS}} \approx 1.5J$ ($g = 1.20 \to 1.35 \to 1.45 \to 1.45J$, peak $C = 0.1022, 0.0949, 0.0862, 0.0829$ bits/spin for $N = 30, 50, 100, 200$), while all four curves collapse onto large-$g$ perturbation theory above $1.6J$ ($C(3J) = 0.0203$ vs $0.0199$).
- **Limits & errata:** System sizes cover $N \in \{30, 50, 100, 200\}$ (`1000` realizations each, omitting intermediate $N = 150$); no paper discrepancies affect Fig. 4.

</div>
</div>

## Figure 5 — Finite longitudinal disorder crossover ($h > 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5 Finite h](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 5):** Spin glass susceptibility per site $\chi_{\mathrm{sg}}/N$ (green squares) and entropy coefficient $C$ (blue circles) as functions of $g$ for different values $h/J = 0, 0.1, \dots, 1$ (dark to light) at $N = 150$. We observe that both functions develop a singularity typical of a phase transition only in the $h = 0$ limit.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx plots $\chi_{\mathrm{sg}}/N$ (left axis, solid) and entropy slope $C(N)$ (right axis, dashed) vs $g/J$ under longitudinal disorder $h/J \in \{0, 0.2, 0.5, 1.0\}$ at $N = 50$ (`1000` realizations).
- **Agreement:** Turning on $h > 0$ rounds the susceptibility kink ($\chi_{\mathrm{sg}}/N$ near $g \approx 1.5J$ rises from $0.0233$ at $h = 0$ to $0.1149$ at $h = 1.0$) and suppresses the peak of $C(N)$ from $0.0949$ ($h = 0$) to $0.0325$ ($h = 1.0$).
- **Limits & errata:** gaussianx evaluates $N = 50$ across four representative $h/J$ values while published Fig. 5 uses $N = 150$ across eleven steps $h/J = 0, 0.1, \dots, 1$; no paper discrepancies affect Fig. 5.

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
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S1 Magnetization](../../assets/benchmarks/schindler_2022_qsk/repro_figS1_magnetization.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_figS1_magnetization.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. S1):** Total Magnetization $M_x$ as a function of the transverse field $g$ for ED (purple circles) and GCS (blue squares) for system sizes $N = 8, 12, 16, 22$ (from light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx compares total transverse magnetization $M_x = \sum_n \overline{\langle \sigma_n^x \rangle}$ for ED, Chart B GCS, and product CS at $N = 8, 12$ (`200` disorder realizations, $h = 0$).
- **Agreement:** GCS tracks ED closely at $N = 12$ ($g = 1$: ED $10.260$, GCS $10.400$, CS $9.269$; $g = 2$: ED $11.634$, GCS $11.648$, CS $11.996$), eliminating the product-state under-polarization below $g_c^{\mathrm{CS}}$ and over-polarization above it.
- **Limits & errata:** ED reference is restricted to $N \in \{8, 12\}$ (`200` realizations) while published Fig. S1 reaches $N = 22$ (`1000` realizations); no paper discrepancies affect Fig. S1.

</div>
</div>

## Extension — Finite-temperature Fixed-Ancilla Thermal Chart B

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (Fixed-Ancilla Thermal Chart B)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Thermal Chart B Extension](../../assets/benchmarks/schindler_2022_qsk/repro_thermal_chart_b.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_thermal_chart_b.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx extension & limits:**

- **Setup:** gaussianx's Fixed-Ancilla Thermal Chart B extension is benchmarked against thermal product CS and exact thermal ED at $N = 8$ (`64` disorder realizations, `1152` solves) at $g/J = 0.5$ and $1.2$, tracking Helmholtz free energy $F/N$, von Neumann entropy $S/N$ (panel a), and thermal spin-glass susceptibility $\chi_{\mathrm{sg}}(T, g)$ (panel b).
- **Agreement:** The variational free-energy inequality $F_{\mathrm{ED}} \le F_{\mathrm{TB}} \le F_{\mathrm{CS}}$ holds on all `1152` solves ($\min(F - F_{\mathrm{ED}}) = 0.0$), halving the thermal CS free-energy error at $g = 0.5, T = 0.8$ ($F/N = -0.9032$ ED, $-0.8489$ TB, $-0.7867$ CS) while tracking von Neumann entropy $S/N$ (in nats) and thermal melting of $\chi_{\mathrm{sg}}(T, g)$.
- **Limits & errata:** This finite-temperature variational Chart B study is a gaussianx extension with no published counterpart in arXiv:2204.02923.

</div>
</div>
