# Quantum Sherrington–Kirkpatrick Model and Generalized Coherent States (arXiv:2204.02923 & 2012.12162)

<div class="bench-meta" markdown="1">
**Papers:** P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *A Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model*, [arXiv:2204.02923](https://arxiv.org/abs/2204.02923); T. Guaita, L. Hackl, T. Shi, E. Demler, and J. I. Cirac, *Generalization of group-theoretic coherent states for variational calculations*, Phys. Rev. Research **3**, 023090 (2021), [arXiv:2012.12162](https://arxiv.org/abs/2012.12162).

**FlowNGS modules:** `flowngs.models.qsk`, `flowngs.geometry.spin_cartan`, `flowngs.observable.entanglement`, `flowngs.operator.SpinHamiltonian` · **Benchmark scripts:** [benchmarks/qsk](https://github.com/LionSR/FlowNGS/tree/main/benchmarks/qsk)
</div>

This benchmark reproduces Figs. 1–5 and Fig. S1 of Schindler et al. (2022) for the all-to-all transverse-field Quantum Sherrington–Kirkpatrick (QSK) spin glass using the pole-free Chart B spin-$1/2$ generalized coherent state (GCS) manifold of Guaita et al. (2021), $|\Psi\rangle = U(w)V(M)\bigotimes_n |\phi_n\rangle$, together with a Fixed-Ancilla Thermal Chart B extension. Optimization runs through FlowNGS's $O(N^3)$-time, $O(N^2)$-memory division-free Schur natural-gradient solver (`flowngs.geometry.spin_cartan`), and subsystem Rényi-2 entropies are estimated via the spin-1 Monte Carlo purity estimator. Because arXiv:2012.12162 is purely analytical with no numerical figures, all published panels come from arXiv:2204.02923; local CPU sweeps run up to $N = 100$ for QSK (64–8 realizations) and $N = 200$ for random weighted graph states, while full $N = 200$, $1000$-realization sweeps use the GPU Slurm workflow (`submit_tqo.slurm`).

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
<div class="fig-pane-label repro">FlowNGS — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Fig. 1 Energy](../../assets/benchmarks/schindler_2022_qsk/repro_fig1_energy.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig1_energy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 1):** Average error in energy density $\varepsilon = \overline{\Delta E}/\overline{W}$ as a function of the transverse field for different methods (CS in orange, GCS in blue, and ED in purple) and system sizes $N = 8, 12, 16, 22$ (light to dark). $\Delta E$ is the difference between the variational energy and the exact ground state energy, $W$ is the difference between the highest and lowest energies in the exact spectrum. *Inset:* Difference between CS and GCS energies per site $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ as a function of the system size $N$ for different values $g/J = 0.1, 1.0, 1.5, 2.0, 3.0$ (light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**FlowNGS reproduction & limits:** Peak CS errors ($0.0269 \pm 0.0008$ at $N = 8$, $0.0268 \pm 0.0007$ at $N = 12$ near $g = 1.15J$) drop by $5.8\times$–$6.8\times$ under GCS ($0.00466$ and $0.00393$ near $g = 0.75J$), and by $220\times$ at $g = 3J$ ($6.15 \times 10^{-3}$ to $2.8 \times 10^{-5}$). In the inset ($N \in \{8, 12, 16, 32, 64, 100\}$) at $g = 3J$, $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N$ rises from $0.0394$ ($N = 8$) to $0.0417$ ($N = 100$), matching the second-order perturbation asymptote $[(N - 1)/N]\,J^2/(8g) = 0.0413$ within $1\%$; at $g = 1.5J$, the gain remains $O(1)$ ($0.0628$ at $N = 100$). All variational energies obey $E_{\mathrm{var}} \ge E_{\min,\mathrm{ED}}$ to $10^{-8}$; at $g = 0, N = 12$, 2 of 48 continuous multi-start runs settled in excited classical Ising minima ($\epsilon(0) = 0.00171$). Local CPU averages use 64–8 realizations rather than 1000.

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
<div class="fig-pane-label repro">FlowNGS — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Fig. 2 Susceptibility](../../assets/benchmarks/schindler_2022_qsk/repro_fig2_chi_sg.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig2_chi_sg.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2204.02923 Fig. 2):** *Left Panel:* Spin glass susceptibility $\chi_{\mathrm{sg}}$ as a function of the transverse field $g$ for ED (purple circles) and GCS (blue squares). *Right Panels:* Spin glass susceptibility per site $\chi_{\mathrm{sg}}/N$ for GCS (top, blue) and CS (bottom, orange) and system sizes $N = 20, 100, 200$ (from light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**FlowNGS reproduction & limits:** Spin-glass susceptibility $\chi_{\mathrm{sg}} = N^{-1}\sum_{n,m} \overline{\langle \sigma_n^z \sigma_m^z \rangle^2}$ (including diagonal $n = m$) at $N = 8, 12$ (left) and $\chi_{\mathrm{sg}}/N$ across $g/J \in [1.0, 2.3]$ for $N = 20, 50, 100$ (right). At $N = 12, g = J$, GCS ($\chi_{\mathrm{sg}} = 1.561$) tracks exact diagonalization ($1.590$) and removes the product-state over-ordering ($2.515$). On the right panels at $N = 100$, the onset of glassy order shifts from the Wigner semicircle mean-field edge $g_c^{\mathrm{CS}} = 2.0J$ down to $g_c^{\mathrm{GCS}} \approx 1.5J$ (GCS rises from $0.0114$ at $1.6J$ to $0.0127$ at $1.5J$ and $0.0206$ at $1.35J$, whereas CS rises from $0.0101$ at $2.0J$ to $0.0320$ at $1.6J$). Local CPU runs cover $N \le 100$ rather than the published $N = 200$, $1000$-sample sweep.

</div>
</div>

## Figures 3 and 4 — Rényi-2 entanglement entropy, random WGS variance audit, and slope sharpening

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Figs. 3 & 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/schindler_2022_qsk/orig_fig3_entropy_fit.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig3_entropy_fit.webp)
[![Published Fig. 4](../../assets/benchmarks/schindler_2022_qsk/orig_fig4_entropy_C.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig4_entropy_C.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">FlowNGS — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Figs. 3–4 Entropy](../../assets/benchmarks/schindler_2022_qsk/repro_figs3_4_entropy.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_figs3_4_entropy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:2204.02923 Figs. 3 & 4):** Fig. 3: Average Rényi-2 entanglement entropy as a function of the subsystem size $L$ for the QSK ground state at $g = 1\,J$, $h = 0$ (top panel in blue) and for an ensemble of weighted graph states Eq. (7) (bottom panel in green). Data is plotted for total system sizes $N = 50, 100, 150, 200$ (from light to dark markers). In all cases, including ground state data for other values of the fields $g$ and $h$, the entropy is well fitted by the function Eq. (6) (orange dashed lines). Fig. 4: Coefficient $C(N)$ extrapolated from the Rényi entanglement entropy fit as a function of the transverse field $g$ at $h = 0$ for different system sizes (different shades of blue).

**FlowNGS reproduction & limits:** Subsystem Rényi-2 entanglement entropy $S_2(L; N) = -\log_2 \operatorname{Tr}(\rho_A^2)$ in bits for QSK ($N = 30, 50, 100$) and random weighted graph states (WGS) $V(M)|{+}\cdots{+}\rangle$ ($N = 50, 100, 150, 200$), plus the fitted slope $C(N) = A(N)B(N)/N$. Spin-1 Monte Carlo purity matches exact partial trace at $N = 10, 12$ to $< 6.3 \times 10^{-4}$. For QSK, the peak of $C(N)$ sharpens and migrates toward $g_c^{\mathrm{GCS}} \approx 1.5J$ ($g = 1.20 \to 1.35 \to 1.45J$ for $N = 30, 50, 100$) while matching large-$g$ perturbation theory ($C(3J) = 0.0199$) at high field. For random WGS, FlowNGS documents a factor-of-2 variance discrepancy in arXiv:2204.02923: the plotted Fig. 3 bottom panel peaks ($1.07, 2.15, 3.23, 4.30$ bits) match the GOE off-diagonal variance $\sigma^2 = 1/(2N)$ (FlowNGS $1.11, 2.19, 3.28, 4.37$ bits, analytic slope $C = 0.0874$ bits/spin), whereas the text's Eq. (534) variance $\sigma^2 = 1/N$ gives double the slope ($C = 0.1691$ bits/spin, peaks $2.13$–$8.50$ bits); both ensembles are plotted.

</div>
</div>

## Figures 5, S1, and Thermal Extension — Finite longitudinal field, magnetization, and Thermal Chart B

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2204.02923 Figs. 5 & S1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_fig5_finite_h.webp)
[![Published Fig. S1](../../assets/benchmarks/schindler_2022_qsk/orig_figS1_magnetization.webp)](../../assets/benchmarks/schindler_2022_qsk/orig_figS1_magnetization.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">FlowNGS — Reproduced + Thermal Chart B extension</div>
<div class="fig-pane-canvas" markdown="1">

[![FlowNGS Fig. 5, S1 and Thermal](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h_and_thermal.webp)](../../assets/benchmarks/schindler_2022_qsk/repro_fig5_finite_h_and_thermal.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original captions (arXiv:2204.02923 Figs. 5 & S1):** Fig. 5: Spin glass susceptibility per site $\chi_{\mathrm{sg}}/N$ (green squares) and entropy coefficient $C$ (blue circles) as functions of $g$ for different values $h/J = 0, 0.1, \dots, 1$ (dark to light) at $N = 150$. We observe that both functions develop a singularity typical of a phase transition only in the $h = 0$ limit. Fig. S1: Total Magnetization $M_x$ as a function of the transverse field $g$ for ED (purple circles) and GCS (blue squares) for system sizes $N = 8, 12, 16, 22$ (from light to dark). All data is for $h = 0$ and averaged over $n_{\mathrm{samples}} = 1000$ disorder realizations.

**FlowNGS reproduction & limits:** Panel (a) plots $\chi_{\mathrm{sg}}/N$ and slope $C(N)$ vs $g/J$ under longitudinal disorder $h/J \in \{0, 0.2, 0.5, 1.0\}$ at $N = 50$ (published at $N = 150$); turning on $h > 0$ rounds the susceptibility kink ($\chi_{\mathrm{sg}}/N(1.5J)$ increases from $0.023$ to $0.114$) and suppresses the peak of $C(N)$ from $0.089$ ($h = 0$) to $0.039$ ($h = 1.0$). Panel (b) compares total transverse magnetization $M_x = \sum_n \overline{\langle \sigma_n^x \rangle}$ at $N = 8, 12$, where GCS matches ED closely at $N = 12$ ($g = 1$: ED $10.32$, GCS $10.42$, CS $9.38$; $g = 2$: ED $11.65$, GCS $11.66$, CS $12.00$). Panels (c,d) show FlowNGS's Fixed-Ancilla Thermal Chart B extension against thermal product CS and exact thermal ED at $N = 8$ (24 disorder realizations): the variational free-energy inequality $F_{\mathrm{ED}} \le F_{\mathrm{TB}} \le F_{\mathrm{CS}}$ holds on all 432 solves, halving thermal CS free-energy error at $g = 0.5, T = 0.8$ ($F/N = -0.920$ ED, $-0.865$ TB, $-0.808$ CS) while tracking von Neumann entropy $S/N$ (in nats) and thermal melting of $\chi_{\mathrm{sg}}(T, g)$.

</div>
</div>
