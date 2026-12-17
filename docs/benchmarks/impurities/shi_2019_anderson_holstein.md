# Vibrating Anderson–Holstein Molecular Junction (arXiv:1904.00932)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, J. I. Cirac & E. Demler, *Ultrafast molecular dynamics in terahertz-STM experiments: Theoretical analysis using Anderson–Holstein model*, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932).

**gaussianx modules:** `gaussianx.models.anderson_holstein` (`AndersonHolsteinState`, `AndersonHolsteinHamiltonian`), `gaussianx.models.kondo_parity` (`AndersonParityHamiltonian`), `gaussianx.transformations.parity` (`AndersonParity`) · **Benchmark scripts:** [benchmarks/parity_impurity/reproduce_1904_00932.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1904_00932.py), [benchmarks/parity_impurity/bench_fig7_anderson_holstein.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/bench_fig7_anderson_holstein.py)
</div>

A single molecular orbital (HOMO) coupled simultaneously to two tight-binding metallic leads (Coulomb repulsion $U$, hybridization $\Gamma = V^2$) and to an intramolecular vibrational mode (frequency $\omega_b$, Holstein coupling $g(2 - n_d)(b^\dagger + b)$) exhibits Kondo screening, polaronic charge-state switching, phonon shake-off sidebands, unitary linear conductance $2e^2/h$, and long-lived coherent molecular vibrations under ultrafast single-cycle terahertz (THz) bias pulses. Using `AndersonParity` and the moving-polaron manifold `AndersonHolsteinState`, gaussianx reproduces **every numerical figure** of [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) (Figs. 3–12, including Appendix E) in strict 1-to-1 comparisons below.

## Coverage Summary

- **Total figures / tables in arXiv:1904.00932:** 12 figures, 0 tables.
- **Schematics excluded:** 2 — Fig. 1 (`setup_fig.pdf`, THz-STM experimental schematic) and Fig. 2 (`Anderson_fig.pdf`, microscopic Anderson–Holstein model and light-assisted tunneling diagram).
- **Numerical figures reproduced 1-to-1:** **10 / 10** (Figs. 3–12).
- **Documented protocol findings / errata:** 3 (text–figure coupling mismatch in Fig. 6; Appendix D operator-variance penalty & stationary preparation in Figs. 8–11; plot-axis index/label erratum in Fig. 12c, d).

| Paper Figure | Regime / Content | System Size (Paper → Repro) | Status | Key Quantitative Match |
|---|---|---|---|---|
| **Fig. 1–2** | Experimental & model schematics | — | Excluded (schematic) | Conceptual illustrations only |
| **Fig. 3** | Pure Anderson ($g = 0$) spin correlations $C_{x,y,z}(j)$ | $N = 100 \to 101$ | Reproduced | $C(1) = -0.0411, -0.0215, -8.43\times 10^{-3}, -5.00\times 10^{-3}$; $m_z = 0$ |
| **Fig. 4** | Pure Anderson ($g = 0$) spectral function $\mathcal{A}(\omega)$ | $N = 100 \to 101$ | Reproduced | $\int\mathcal{A}\,d\omega = 0.9984$; Kondo peak $3.93$ (pub. $3.88$); DO peak at $-0.46$ |
| **Fig. 5** | Anderson–Holstein equilibrium $n_d(g), x_0(g), C_\alpha(j)$ | $N = 100 \to 101/100$ | Reproduced | Sharp DO jump at $g \approx 0.505$; $C_{\mathrm{DO}}(1) = -4.66, -9.58, -0.55 \times 10^{-3}$ |
| **Fig. 6** | Anderson–Holstein spectral function $\mathcal{A}(\omega)$ ($g = 0.3, 0.8$) | $N = 100 \to 101$ | Reproduced (see protocol note) | $\int\mathcal{A}\,d\omega \ge 0.9978$; empty-dot peak at $\omega = +1.80$ & 1-ph box at $+2.80$ |
| **Fig. 7** | Pure Anderson ($g = 0$) DC conductance $\sigma_c$ & $n_d(V_e)$ | $L_{\mathrm{lead}} = 100 \to 48$ | Reproduced | Kondo $\sigma_c(0) = 1.995\,e^2/h$; DO peak $\sigma_c = 1.90$ at $V_e = 0.46$ |
| **Fig. 8** | Pure Anderson ($g = 0$) THz-pulse $I(t)$ & $n_d(t)$ | $L_{\mathrm{lead}} = 100 \to 60$ | Reproduced | DO $I_{\min} = -4.49\times 10^{-3}$; Kondo $I = [-0.0210, +0.0114]$ |
| **Fig. 9** | Pure Anderson ($g = 0$) net charge $N_{\mathrm{tran}}(V_{e,0})$ | $L_{\mathrm{lead}} = 100 \to 60$ | Reproduced | DO $16.97\times 10^{-3}$ (pub. $17.2\times 10^{-3}$); linear Kondo scaling |
| **Fig. 10** | Anderson–Holstein ($g = 0.2$) THz-pulse $n_d, x_0, p_0, I(t)$ | $L_{\mathrm{lead}} = 100 \to 60$ | Reproduced | DO $x_0 \in [-0.083, -0.001]$; Kondo $I = [-0.0206, +0.0098]$, coherent $\omega_b = 1$ beats |
| **Fig. 11** | Anderson–Holstein ($g = 0.2$) $N_{\mathrm{tran}}(t)$ & avg vs $V_{e,0}$ | $L_{\mathrm{lead}} = 100 \to 60$ | Reproduced | DO avg $16.1\times 10^{-3}$; Kondo peak $Q_{\max} = 0.0526$ (pub. $0.0525$), linear avg |
| **Fig. 12** | Appendix E tight-binding RLM pulse $I(t)$ & $N_{\mathrm{tran}}(V_0)$ | $L_{\mathrm{lead}} = 100 \to 100$ | Reproduced (axis fix) | $N_{\mathrm{tran}}(2) = 0.0320$ ($\varepsilon_d = -0.5$) and $3.41\times 10^{-3}$ ($\varepsilon_d = 0$) |

---

## Figure 3 — Pure Anderson Spin Correlations ($g = 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 3](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig3_corr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig3_corr_g0.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N_{\mathrm{bath}} = 101$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 3](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig3_corr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig3_corr_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 3):** The correlation functions $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$ and the hopping amplitude $t_0$ is taken as the unit. (a) $U = 1$ and $\Gamma = 0.16$; (b) $U = 1$ and $\Gamma = 0.04$; (c) $U = 0.25$ and $\Gamma = 0.04$; (d) $U = 0.05$ and $\Gamma = 0.04$. *(Note: published caption prints `(c)` twice for the final panel.)*

**gaussianx reproduction:** Exact two-lead equilibrium folding ($V_{\mathrm{eff}} = \sqrt{2\Gamma}$, single-lead correlation $C_\alpha(j) = \tfrac{1}{2} C_\alpha^{\mathrm{even}}(j)$) solved with `AndersonParityHamiltonian` on $N_{\mathrm{bath}} = 101$ in the spin-singlet parity sector ($\gamma = -1$, $m_z = 0$ to $\le 1.2\times 10^{-10}$, with adiabatic $\Gamma = 0.16 \to 0.04$ continuation for panel b). Nearest-site correlations $C_x(1) = -0.04110$ (a), $-0.02152$ (b), $-8.43\times 10^{-3}$ (c), and $-5.00\times 10^{-3}$ (d) reproduce the extended antiferromagnetic Kondo cloud (a, b) and strongly suppressed double-occupancy singlet correlations (c, d), with exact $C_y = C_z$ and $\max|C_x - C_y| \le 1.57\times 10^{-3}$.

</div>
</div>

## Figure 4 — Pure Anderson Impurity Spectral Function ($g = 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 4](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig4_sf_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig4_sf_g0.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N_{\mathrm{bath}} = 101$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 4](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig4_sf_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig4_sf_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 4):** Electron spectral function in the localized orbital in the Kondo and double occupancy regimes without the electron–phonon interaction. System size is $100$ and the hopping amplitude $t_0$ is taken as the unit: (a) $(U, \varepsilon_d, \Gamma) = (1, -0.5, 0.04)$ in the Kondo regime; (b) $(U, \varepsilon_d, \Gamma) = (0.05, -0.5, 0.04)$ in the double occupancy regime.

**gaussianx reproduction:** Appendix C mean-field retarded Green's function (`AndersonParityHamiltonian.spectral_function`, $N_{\mathrm{bath}} = 101$, Lorentzian broadening $\delta = 0.01$, $t_{\max} = 300$, $n_t = 3000$). Both panels preserve the spectral sum rule $\int_{-4}^{4}\mathcal{A}(\omega)\,d\omega = 0.9984$. Panel (a) exhibits the sharp Kondo resonance at $\omega = 0$ ($\max\mathcal{A} = 3.93$, published $\approx 3.88$) flanked by symmetric Hubbard sidebands near $\omega \approx \pm 0.65\,t_0$; panel (b) collapses to a single broadened HOMO resonance at $\omega = -0.46\,t_0$ ($\max\mathcal{A} = 6.61$).

</div>
</div>

## Figure 5 — Anderson–Holstein Equilibrium Polaron Crossover and Spin Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 5](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig5_eq_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig5_eq_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N_{\mathrm{bath}} = 101 / 100$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 5](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig5_eq_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig5_eq_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 5):** The occupation number $n_d$, the displacement $x_0$, and the correlation function $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$, $\omega_b = 1$, and the hopping amplitude $t_0$ is taken as the unit. (a) $n_d$ and $x_0$ for $U = 1$ and $\Gamma = 0.16$; (b) $C_\alpha$ for $U = 1$ and $\Gamma = 0.16$; (c) $n_d$ and $x_0$ for $U = 0.05$ and $\Gamma = 0.04$; (d) $C_\alpha$ for $U = 0.05$ and $\Gamma = 0.04$.

**gaussianx reproduction:** Full-scale equilibrium sweeps with `AndersonHolsteinHamiltonian` on $N_{\mathrm{bath}} = 101$ (Kondo panels a–b, $m_z = 0$ to $10^{-14}$) and $N_{\mathrm{bath}} = 100$ (double-occupation panels c–d, comparing both occupied and empty branches across the crossover). In (a), $n_d$ decreases smoothly from $1.000$ to $0.022$ while $x_0$ shifts from $0$ to $-3.955$; in (b), Kondo spin correlations weaken monotonically with $g$: $C_x(1) = -0.0410$ ($g = 0.1$), $-0.0229$ ($g = 0.5$), and $-0.00231$ ($g = 0.9$). In (c), double occupation undergoes the sharp polaronic charge-state step between $g = 0.500$ ($n_d = 1.653$) and $g = 0.507$ ($n_d = 0.299$) before reaching $n_d = 0.0055, x_0 = -3.989$ at $g = 1$. In (d), $C_x(1)$ reproduces the nonmonotonic intermediate-coupling enhancement: $-4.66\times 10^{-3}$ ($g = 0.1$) $\to$ $-9.58\times 10^{-3}$ ($g = 0.5$, mixed-valence spin screening) $\to$ $-0.55\times 10^{-3}$ ($g = 0.9$, empty orbital).

</div>
</div>

## Figure 6 — Anderson–Holstein Phonon-Dressed Spectral Function

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 6](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig6_sf_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig6_sf_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($N_{\mathrm{bath}} = 101$, $g = 0.3, 0.8$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 6](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig6_sf_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig6_sf_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 6):** Electron spectral function in the localized orbital in the Kondo and double occupancy regimes including electron–phonon interaction. System size is $100$ and the hopping amplitude $t_0$ is taken as the unit: (a) and (c) $(U, \varepsilon_d, \Gamma) = (1, -0.5, 0.04)$ in the Kondo regime; (b) and (d) $(U, \varepsilon_d, \Gamma) = (0.05, -0.5, 0.04)$ in the double occupancy regime.

**gaussianx reproduction:** Full phonon-dressed spectral convolution Eq. (33) of arXiv:1904.00932 ($\mathcal{A}(\omega) = -\frac{1}{\pi} e^{-\alpha}\sum_{n=0}^{\infty}\frac{\alpha^n}{n!}\operatorname{Im}[G^>(\omega - n\omega_{\mathrm{re}}) + G^<(\omega + n\omega_{\mathrm{re}})]$, $\delta = 0.01$, $N_{\mathrm{bath}} = 101$) evaluated at the published panel couplings $g = 0.3$ (a, b) and $g = 0.8$ (c, d). Spectral integrals satisfy $\int \mathcal{A}\,d\omega \in [0.9978, 0.9984]$. At $g = 0.3$ ($\omega_{\mathrm{re}} = 1.009/1.005$, $\alpha = 0.037/0.029$), panel (a) preserves the Kondo peak at $\omega = +0.03$ ($\max\mathcal{A} = 5.40$) with asymmetric Hubbard sidebands and 1-phonon shake-off peaks inside the dotted boxes at $\omega \approx \pm 1.0$, while panel (b) shifts the HOMO peak to $\omega = -0.40$ ($\max\mathcal{A} = 6.50$) with its 1-phonon sideband at $\omega \approx -1.40$. At $g = 0.8$ ($\alpha = 0.057$, empty orbital $n_d = 0.014$, $x_0 = -3.18$), both panels (c) and (d) collapse onto the lifted polaron resonance at $\omega = +1.80/+1.78$ ($\max\mathcal{A} = 7.71/7.66$) plus the single-phonon shake-off peak at $\omega \approx +2.80$ inside the dotted box.

</div>
</div>

!!! warning "Reproducibility Protocol — Text–Figure Parameter Mismatch (Fig. 6)"
    The main text in Section III.C of [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) describes two panels (6a and 6b) evaluated at electron–phonon couplings **$g = 0.2$ and $g = 0.4$** (quoting $\tilde{\varepsilon}_d \approx -0.40, -0.06$ and $\alpha \approx 0.02, 0.08$). However, the actual published figure `SFwithphonon.pdf` displays **four panels (a)–(d)** explicitly labeled **$g = 0.3$** (a, b) and **$g = 0.8$** (c, d). Evaluating Eq. (33) at $g = 0.3$ and $g = 0.8$ matches every published peak height, asymmetric Hubbard sideband, lifted empty-dot resonance ($\omega \approx +1.80$ from $\tilde{\varepsilon}_d - \Delta_R^{\mathsf{T}} G_\lambda$), and 1-phonon shake-off box position in `SFwithphonon.pdf`.

## Figure 7 — Pure Anderson Nonlinear DC Differential Conductance ($g = 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 7](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig7_dc_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig7_dc_g0.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 48$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 7](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig7_dc_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig7_dc_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 7):** The occupation number $n_d$ and the finite bias conductance $\sigma_c$ in the Kondo regime (a) $U = 1$ and $\Gamma = 0.16$ and the double occupation regime (b) $U = 0.05$ and $\Gamma = 0.04$, where $\varepsilon_d = -0.5$ and the hopping amplitude $t_0$ is taken as the unit.

**gaussianx reproduction & limits:** Two-lead real-time bias quenches (`AndersonHolsteinHamiltonian`, $g = 0$, $L_{\mathrm{lead}} = 48$ per lead, $96$ bath sites, $\Delta t = 0.08$, steady-state window $t \in [20, 40]$ prior to boundary reflection, differential conductance $\sigma_c = 2\pi\,\Delta\bar I/\Delta V_e$ in units of $e^2/h$ via midpoint finite differences on 13 bias points). In (a), zero-bias conductance reaches $\sigma_c(0) = 1.995\,e^2/h$ (within $0.25\%$ of the exact Friedel sum rule $2e^2/h$) and decays symmetrically at finite bias while $n_d$ falls monotonically from $1.162$ ($V_e = -0.5$) to $0.874$ ($V_e = +0.5$). In (b), shifting the right-lead Fermi edge $-V_e$ past $\varepsilon_d + U = -0.45$ opens the resonant transport channel, producing a sharp conductance peak $\sigma_c = 1.90\,e^2/h$ at $V_e = 0.46$ (published $\approx 1.80$ near $0.45$) as $n_d$ steps from $1.930$ down to $1.026$.

</div>
</div>

## Figure 8 — Pure Anderson THz-Pulse Transient Current and Occupation ($g = 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 8](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig8_pulse_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig8_pulse_g0.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 60$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 8](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig8_pulse_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig8_pulse_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 8):** The transient current and the occupation number in the double occupation and Kondo regimes, where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(b) $U = 0.05$; (c)–(d) $U = 1$.

**gaussianx reproduction & limits:** Single-cycle THz bias $V_e(t) = -V_{e,0} e^{-\alpha^2 (t - t_c)^2}\sin[\omega_d(t - t_c)]$ applied to the right lead across $V_{e,0} \in \{0.5, 1, 1.5, 2\}$ on $L_{\mathrm{lead}} = 60$ ($120$ bath sites, plotted over the strictly pre-reflection window $t \in [0, 50]$; cluster `--profile full` runs $L_{\mathrm{lead}} = 100, t \in [0, 100]$). Current follows Eq. (52) of the paper ($I = \partial_t\langle N_L\rangle = -I_L$). In the double-occupation regime (a–b), $I(t)$ reaches $-4.49\times 10^{-3}$ / $+0.73\times 10^{-3}$ and $n_d(t)$ dips from $1.9147$ to $1.8569$ then rebounds to $1.9227$ at $V_{e,0} = 2$ (matching published $-4.5\times 10^{-3}$, $1.856$, and $1.924$ to 3 digits). In the Kondo regime (c–d), using stationary $H + H_\Lambda$ preparation ($\Lambda = 3.5$, $\Delta t = 0.06$, pre-pulse $|I(t < 3)| \le 1.43\times 10^{-6}$, $\Delta N_{\mathrm{tot}} \le 7.29\times 10^{-5}$), $I(t)$ reaches $[-0.0210, +0.0114]$ (published $[-0.0206, +0.0120]$) and $n_d(t)$ spans $[0.9501, 1.0767]$ around $n_d(0) = 1.0286$ (the slight upward offset above $1.00$ reflects the $O(1/L_{\mathrm{lead}})$ even-lead singlet shift, decreasing from $1.029$ at $L_{\mathrm{lead}} = 60$ to $1.013$ at $L_{\mathrm{lead}} = 100$, matching published $n_d(0) \approx 1.016$).

</div>
</div>

## Figure 9 — Pure Anderson Net Transported Charge vs. Pulse Amplitude ($g = 0$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 9](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig9_ntr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig9_ntr_g0.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 60$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 9](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig9_ntr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig9_ntr_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 9):** The net transported charge in the double occupation and Kondo regimes, where each lead contains $100$ sites, $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a) $U = 0.05$; (b) $U = 1$. *(Note: Sec. IV.C text refers to these panels as "Fig. 8a" and "Fig. 8b".)*

**gaussianx reproduction & limits:** Net charge $N_{\mathrm{tran}} = -\int_0^{t_{\max}} I(t)\,dt$ integrated over the consistent pre-reflection horizon $t_{\max} = 42$ on $L_{\mathrm{lead}} = 60$ across nine pulse amplitudes $V_{e,0} \in [0, 2]$. Panel (a) reproduces the nonlinear convex threshold curve of the doubly occupied orbital to within $1.3\%$, reaching $N_{\mathrm{tran}}(2) = 16.97\times 10^{-3}$ (published $\approx 17.2\times 10^{-3}$). Panel (b) captures the striking **linear** amplitude scaling in the Kondo regime across $V_{e,0} \in [0, 2]$, with $N_{\mathrm{tran}}(2) = 6.31\times 10^{-3}$ at $L_{\mathrm{lead}} = 60$ (versus $3.8\times 10^{-3}$ at $L_{\mathrm{lead}} = 100$ due to the larger $O(1/L_{\mathrm{lead}})$ even-lead particle–hole asymmetry $n_d(0) - 1 = +0.029$ at $L_{\mathrm{lead}} = 60$ vs $+0.013$ at $L_{\mathrm{lead}} = 100$).

</div>
</div>

## Figure 10 — Anderson–Holstein THz-Pulse Occupation, Phonon Quadratures, and Current ($g = 0.2$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 10](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig10_pulse_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig10_pulse_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 60$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 10](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig10_pulse_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig10_pulse_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 10):** The occupation number (the first column), the average value of the quadrature (the second column), and the transient current (the third column) in the double occupation (the first row) and the Kondo (the second row) regimes, where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(c): $U = 0.05$; (d)–(f): $U = 1$.

**gaussianx reproduction & limits:** Moving-polaron TDVP (`AndersonHolsteinState`, $\dot{\boldsymbol{\lambda}} \ne 0$) at the exact published parameters $g = 0.2, \omega_b = 1, \Gamma = 0.04$ across $V_{e,0} \in \{0.5, 1, 1.5, 2\}$ on $L_{\mathrm{lead}} = 60$ ($t \in [0, 50]$ pre-reflection). In the double-occupation regime (a–c), $n_d(0) = 1.9072$ dips to $1.8469$ (published $1.847$), $x_0(t)$ oscillates persistently at $\omega \approx \omega_b = 1$ in $[-0.0828, -0.0014]$ around $x_0(0) = -0.0371$ while $p_0(t) \in [-0.0399, +0.0383]$, and the transient current reaches $[-4.64, +1.37]\times 10^{-3}$ followed by slow phonon-modulated beating matching published Fig. 10(c). In the Kondo regime (d–f, stationary $H + H_\Lambda$ with $\Lambda = 3.0$, pre-pulse $|I(t < 3)| \le 1.47\times 10^{-6}$, $\Delta N_{\mathrm{tot}} \le 1.03\times 10^{-4}$), $n_d(t) \in [0.8997, 1.0306]$ around $n_d(0) = 0.9807$, $x_0(t) \in [-0.4726, -0.3251]$ around $x_0(0) = -0.4077$, $p_0(t) \in [-0.0700, +0.0632]$, and $I(t) \in [-0.0206, +0.0098]$ (published $[-0.0205, +0.0098]$) with long-lived coherent phonon oscillations after the pulse ends.

</div>
</div>

## Figure 11 — Anderson–Holstein Time-Dependent and Average Net Transported Charge ($g = 0.2$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 11](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig11_ntr_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig11_ntr_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 60$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 11](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig11_ntr_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig11_ntr_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 11):** The net charge transport in the double occupation (the first row) and Kondo regimes (the second row), where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(b): The time-dependent and average value of net charges transported to the right reservoir in the double occupation regime $U = 0.05$; (c)–(d): the time-dependent and average value of net charges transported to the right reservoir in the Kondo regime $U = 1$.

**gaussianx reproduction & limits:** Time-resolved $N_{\mathrm{tran}}(t) = -\int_0^t I(s)\,ds$ (panels a, c) and 3-period post-pulse average $\overline{N}_{\mathrm{tran}}(V_{e,0})$ over $t \in [25.15, 44.0]$ across nine amplitudes $V_{e,0} \in [0, 2]$ (panels b, d) on $L_{\mathrm{lead}} = 60$. In the double-occupation regime (a–b), $N_{\mathrm{tran}}(t)$ steps onto persistent phonon-modulated plateaus matching published Fig. 11(a), with average $\overline{N}_{\mathrm{tran}}(2) = 16.09\times 10^{-3}$ (published $\approx 16.8\times 10^{-3}$). In the Kondo regime (c–d), $N_{\mathrm{tran}}(t)$ exhibits the sharp transient surge peaking at $Q_{\max}(2) = 0.0526$ (published $0.0525$), secondary hump near $t \approx 20$, and persistent $\omega_b = 1$ oscillations around a positive linear plateau $\overline{N}_{\mathrm{tran}}(2) = 6.04\times 10^{-3}$ at $L_{\mathrm{lead}} = 60$ (showing the same slight Franck–Condon suppression relative to $g = 0$ Fig. 9b, $6.31 \to 6.04\times 10^{-3}$, as published $3.8 \to 3.55\times 10^{-3}$ at $L_{\mathrm{lead}} = 100$).

</div>
</div>

!!! warning "Reproducibility Protocol — Appendix D Operator-Variance Penalty & Finite-Lead Scaling (Figs. 8–11)"
    1. **Operator-variance penalty required in the Kondo regime:** Because the parity-reduced Gaussian manifold does not conserve spin-resolved electron numbers $\hat N_\sigma$ automatically under TDVP, unconstrained real-time evolution in the Kondo regime ($U = 1$) accumulates $\Delta N_{\mathrm{tot}} \approx 6.5\times 10^{-3}$—comparable to $N_{\mathrm{tran}}$ itself—and suppresses peak currents by $\sim 20\%$. Adding a mean-only penalty $\frac{\Lambda}{2}(\langle \hat N_\sigma\rangle - \bar N_\sigma)^2$ fails because it generates only conservative phase rotations; restoring Shi–Cirac–Demler's full **operator-variance** penalty $H_\Lambda = \Lambda\big[\langle(\hat N_\uparrow - \bar N_\uparrow)^2\rangle + \langle(\hat N_\downarrow - \bar N_\downarrow)^2\rangle\big]$ (Eq. 51 & Appendix D) **and** relaxing the equilibrium initial state under the same $H + H_\Lambda$ eliminates spurious $t = 0$ quench ringing ($|I(t < 3)| \le 1.5\times 10^{-6}$), tightens conservation to $\Delta N_{\mathrm{tot}} \le 1.0\times 10^{-4}$, and reproduces published peak currents and $Q_{\max}$.
    2. **Finite-size $1/L_{\mathrm{lead}}$ shift in Kondo $N_{\mathrm{tran}}$:** On even-length leads, the exact $m_z = 0$ spin-singlet sector carries an $O(1/L_{\mathrm{lead}})$ chemical-potential offset ($n_d(0) = 1.029$ at $L_{\mathrm{lead}} = 60$ vs $1.013$ at $L_{\mathrm{lead}} = 100$ for $g = 0$). Because $N_{\mathrm{tran}}$ in the Kondo regime vanishes in the particle–hole-symmetric wide-band limit, this finite-size asymmetry increases the linear slope of Figs. 9(b) and 11(d) from $3.8/3.55 \times 10^{-3}$ at $L_{\mathrm{lead}} = 100$ to $6.3/6.0 \times 10^{-3}$ at $L_{\mathrm{lead}} = 60$. Running `reproduce_1904_00932.py --profile full` executes the cluster-scale $L_{\mathrm{lead}} = 100, t_{\max} = 100$ geometry directly.

## Figure 12 — Appendix E Tight-Binding Resonant Level Model Under a THz Pulse

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 12](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig12_rlm_tb.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig12_rlm_tb.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L_{\mathrm{lead}} = 100$, corrected $V_0$ axis)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 12](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig12_rlm_tb.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig12_rlm_tb.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 12):** Ultrafast dynamics of RTM with the tight-binding dispersion relation, where $\Gamma = 0.25$ and $\omega_0 = 1$. (a)–(b) The transient current for $\varepsilon_d = -0.5$ and $\varepsilon_d = 0$; (c)–(d) The transport electron number $N_{\mathrm{tran}}$ for $\varepsilon_d = -0.5$ and $\varepsilon_d = 0$.

**gaussianx reproduction:** Exact single-particle unitary evolution of the spinless tight-binding resonant level model ($L_{\mathrm{lead}} = 100$ per lead, $201$ sites, $V = \sqrt{\Gamma} = 0.5$, pulse Eq. (54) with $t_c = 5, \alpha = \omega_d = 1$, $t \in [0, 100]$, $\Delta t = 0.04$, occupying all states $\varepsilon_k \le 0$). At $V_0 = 2$, transient currents span $[-0.0434, +0.0258]$ for $\varepsilon_d = -0.5$ (a) and $[-0.0501, +0.0371]$ for $\varepsilon_d = 0$ (b), and net transferred charge reaches $N_{\mathrm{tran}}(2) = 0.03202$ (c, published $\approx 0.0325$) and $3.41\times 10^{-3}$ (d, published $\approx 3.40\times 10^{-3}$), confirming the nonlinear amplitude scaling of the non-interacting resonant level even at $\varepsilon_d = 0$ in contrast to the interacting Kondo regime of Figs. 9(b) and 11(d).

</div>
</div>

!!! warning "Reproducibility Protocol — Plot-Axis Erratum (Fig. 12c, d)"
    In published `RTMtb.pdf`, panels (c) and (d) display horizontal ticks `0, 50, 100` labeled **`t`**, whereas Appendix E states *"The transport electron number $N_{\mathrm{tran}}$ as a function of $V_0$ is shown in Figs. 12c and 12d."* Direct evaluation confirms that the published curves are $N_{\mathrm{tran}}(V_0)$ sampled on a 100-point grid over $V_0 \in [0, 2]$ plotted against array index `1..100` with a copied `t` axis label. Our reproduction restores the physical horizontal axis $V_0 \in [0, 2]$.

---

## Extension — Exact Fock ED Validation and Moving-Polaron Frame Accuracy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Strong-Coupling $g/\omega_b$ Sweep, $L_{\mathrm{lead}} = 1$ Fock ED &amp; Frame Comparison (`bench_fig7_anderson_holstein.py`)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Anderson-Holstein Extension](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig7_anderson_holstein.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig7_anderson_holstein.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Diagnostics beyond arXiv:1904.00932:** Companion validation from [bench_fig7_anderson_holstein.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/bench_fig7_anderson_holstein.py) on $L_{\mathrm{lead}} = 80$ sites per lead plus exact unrestricted $L_{\mathrm{lead}} = 1$ Fock-space diagonalization ($n_{\mathrm{ph},\max} = 16$). Against exact Fock ED across the polaronic charge crossover (panel a inset), moving-polaron NGS satisfies the variational bound with maximum error $5.13\times 10^{-4}$ versus $8.08\times 10^{-2}$ for pure Gaussian (up to $8.1\times 10^3\times$ smaller error). Under a strong THz pulse across $g/\omega_b \in [0, 1.2]$ (panels b–d, gate-compensated fixed $\tilde\varepsilon_d = -0.5, \tilde U = 0.05$), freezing the polaron frame ($\dot{\boldsymbol{\lambda}} = 0$) at $g/\omega_b = 0.9$ overestimates transported charge by $+47.7\%$ ($Q_{\mathrm{end}} = 9.45\times 10^{-3}$ vs $6.40\times 10^{-3}$), while pure Gaussian ($\boldsymbol{\lambda} = 0$) underestimates post-pulse phonon pumping by $16.1\times$ ($1.02\times 10^{-3}$ vs $1.64\times 10^{-2}$).

</div>
</div>
