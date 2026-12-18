# Transport through a vibrating molecule { #vibrating-andersonholstein-molecular-junction-arxiv190400932 }

<!-- illustration: junction -->

A brief voltage pulse changes the charge on the molecule. In Fig. 10, follow the current and see how the molecule keeps vibrating after the pulse ends.

<div class="bench-meta" markdown="1">
<span class="scope">Mixed sizes</span> Figures 3, 4, 5a–b and 6 use 101 bath sites instead of 100. Figures 7–11 use 48 or 60 sites per lead. Figure 12 uses the published length of 100.

<details markdown="1">
<summary>Shi, Cirac & Demler (2019) · Method and code</summary>

**Paper:** T. Shi, J. I. Cirac & E. Demler, *Ultrafast molecular dynamics in terahertz-STM experiments: Theoretical analysis using Anderson–Holstein model*, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932).

**gaussianx modules:** `gaussianx.models.anderson_holstein` (`AndersonHolsteinState`, `AndersonHolsteinHamiltonian`), `gaussianx.models.kondo_parity` (`AndersonParityHamiltonian`), `gaussianx.transformations.parity` (`AndersonParity`) · **Benchmark scripts:** [benchmarks/parity_impurity/reproduce_1904_00932.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/reproduce_1904_00932.py), [benchmarks/parity_impurity/bench_fig7_anderson_holstein.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/bench_fig7_anderson_holstein.py)

The highest occupied molecular orbital (HOMO) has Coulomb repulsion $U$ and hybridization $\Gamma = V^2$ with two metallic tight-binding leads. The Holstein interaction $g(2 - n_d)(b^\dagger + b)$ couples the orbital to a vibration of frequency $\omega_b$.

We use `AndersonParity` and the moving-polaron state `AndersonHolsteinState` for all numerical figures in [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) (Figs. 3–12, including Appendix E). The comparisons cover Kondo screening, polaronic charge switching, phonon sidebands, the unitary conductance limit $2e^2/h$ and coherent vibrations after a single-cycle terahertz (THz) pulse.

**Compute:** Single CPU workstation & CPU node (float64) · 19.3 s for pure Anderson ($N_{\mathrm{bath}} = 61$) correlations and spectral function · 822.7 s (13.7 min) on a CPU node for the full $L_{\mathrm{lead}} = 80$ moving-polaron THz-STM benchmark · gallery (Figs. 3–12) runs $N_{\mathrm{bath}} = 100$ or $101$ at equilibrium and $L_{\mathrm{lead}} = 48\text{–}100$ real-time pulses across 4 CPU workers.

</details>

</div>

## Coverage Summary

- **Total figures / tables in arXiv:1904.00932:** 12 figures, 0 tables.
- **Schematics excluded:** 2 — Fig. 1 (`setup_fig.pdf`, THz-STM experimental schematic) and Fig. 2 (`Anderson_fig.pdf`, microscopic Anderson–Holstein model and light-assisted tunneling diagram).
- **Numerical figures compared:** **10 / 10** (Figs. 3–12).
- **Documented protocol findings / errata:** 3 (text–figure coupling mismatch in Fig. 6; Appendix D operator-variance penalty & stationary preparation in Figs. 8–11; plot-axis index/label erratum in Fig. 12c, d).

| Paper Figure | Regime / Content | System Size (Paper → Repro) | Status | Key Quantitative Match |
|---|---|---|---|---|
| **Fig. 1–2** | Experimental & model schematics | — | Excluded (schematic) | Conceptual illustrations only |
| **Fig. 3** | Pure Anderson ($g = 0$) spin correlations $C_{x,y,z}(j)$ | $N = 100 \to 101$ | <span class="scope">Partial</span> | $C(1) = -0.0411, -0.0215, -8.43\times 10^{-3}, -5.00\times 10^{-3}$; $m_z = 0$ |
| **Fig. 4** | Pure Anderson ($g = 0$) spectral function $\mathcal{A}(\omega)$ | $N = 100 \to 101$ | <span class="scope">Partial</span> | $\int\mathcal{A}\,d\omega = 0.9984$; Kondo peak $3.93$ (pub. $3.88$); DO peak at $-0.46$ |
| **Fig. 5** | Anderson–Holstein equilibrium $n_d(g), x_0(g), C_\alpha(j)$ | $N = 100 \to 101/100$ | <span class="scope">Partial · panels a–b</span> | Sharp DO jump at $g \approx 0.505$; $C_{\mathrm{DO}}(1) = -4.66, -9.58, -0.55 \times 10^{-3}$ |
| **Fig. 6** | Anderson–Holstein spectral function $\mathcal{A}(\omega)$ ($g = 0.3, 0.8$) | $N = 100 \to 101$ | <span class="scope">Partial</span> (see protocol note) | $\int\mathcal{A}\,d\omega \ge 0.9978$; empty-dot peak at $\omega = +1.80$ & 1-ph box at $+2.80$ |
| **Fig. 7** | Pure Anderson ($g = 0$) DC conductance $\sigma_c$ & $n_d(V_e)$ | $L_{\mathrm{lead}} = 100 \to 48$ | <span class="scope">Partial · 48 vs 100 sites per lead</span> | Kondo $\sigma_c(0) = 1.995\,e^2/h$; DO peak $\sigma_c = 1.90$ at $V_e = 0.46$ |
| **Fig. 8** | Pure Anderson ($g = 0$) THz-pulse $I(t)$ & $n_d(t)$ | $L_{\mathrm{lead}} = 100 \to 60$ | <span class="scope">Partial · 60 vs 100 sites per lead</span> | DO $I_{\min} = -4.49\times 10^{-3}$; Kondo $I = [-0.0210, +0.0114]$ |
| **Fig. 9** | Pure Anderson ($g = 0$) net charge $N_{\mathrm{tran}}(V_{e,0})$ | $L_{\mathrm{lead}} = 100 \to 60$ | <span class="scope">Partial · 60 vs 100 sites per lead</span> | DO $16.97\times 10^{-3}$ (pub. $17.2\times 10^{-3}$); linear Kondo scaling |
| **Fig. 10** | Anderson–Holstein ($g = 0.2$) THz-pulse $n_d, x_0, p_0, I(t)$ | $L_{\mathrm{lead}} = 100 \to 60$ | <span class="scope">Partial · 60 vs 100 sites per lead</span> | DO $x_0 \in [-0.083, -0.001]$; Kondo $I = [-0.0206, +0.0098]$, coherent $\omega_b = 1$ beats |
| **Fig. 11** | Anderson–Holstein ($g = 0.2$) $N_{\mathrm{tran}}(t)$ & avg vs $V_{e,0}$ | $L_{\mathrm{lead}} = 100 \to 60$ | <span class="scope">Partial · 60 vs 100 sites per lead</span> | DO avg $16.1\times 10^{-3}$; Kondo peak $Q_{\max} = 0.0526$ (pub. $0.0525$), linear avg |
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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 101 vs 100 bath sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 3](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig3_corr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig3_corr_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 3):** The correlation functions $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$ and the hopping amplitude $t_0$ is taken as the unit. (a) $U = 1$ and $\Gamma = 0.16$; (b) $U = 1$ and $\Gamma = 0.04$; (c) $U = 0.25$ and $\Gamma = 0.04$; (d) $U = 0.05$ and $\Gamma = 0.04$. *(Note: published caption prints `(c)` twice for the final panel.)*

**gaussianx reproduction:** We fold the two equilibrium leads into one even chain with effective hopping $V_{\mathrm{eff}} = \sqrt{2\Gamma}$ and single-lead correlation $C_\alpha(j) = \tfrac{1}{2} C_\alpha^{\mathrm{even}}(j)$. We solve this model with `AndersonParityHamiltonian` on $N_{\mathrm{bath}} = 101$ sites in the spin-singlet parity sector ($\gamma = -1$, $|m_z| \le 1.2\times 10^{-10}$). Panel (b) uses adiabatic continuation from $\Gamma = 0.16$ to $0.04$. The nearest-site correlations are $C_x(1) = -0.04110$ (a), $-0.02152$ (b), $-8.43\times 10^{-3}$ (c), and $-5.00\times 10^{-3}$ (d). Panels (a, b) show the extended antiferromagnetic Kondo cloud, while panels (c, d) show the weak correlations of the doubly occupied singlet. Across all sites, $C_y = C_z$ holds exactly and $\max|C_x - C_y| \le 1.57\times 10^{-3}$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 101 vs 100 bath sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 4](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig4_sf_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig4_sf_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 4):** Electron spectral function in the localized orbital in the Kondo and double occupancy regimes without the electron–phonon interaction. System size is $100$ and the hopping amplitude $t_0$ is taken as the unit: (a) $(U, \varepsilon_d, \Gamma) = (1, -0.5, 0.04)$ in the Kondo regime; (b) $(U, \varepsilon_d, \Gamma) = (0.05, -0.5, 0.04)$ in the double occupancy regime.

**gaussianx reproduction:** We evaluate the retarded Green's function from the Appendix C mean-field formula (`AndersonParityHamiltonian.spectral_function`, $N_{\mathrm{bath}} = 101$, Lorentzian broadening $\delta = 0.01$, $t_{\max} = 300$, $n_t = 3000$). Both panels satisfy the spectral sum rule $\int_{-4}^{4}\mathcal{A}(\omega)\,d\omega = 0.9984$. Panel (a) shows a sharp Kondo resonance at $\omega = 0$ ($\max\mathcal{A} = 3.93$, published $\approx 3.88$), flanked by symmetric Hubbard sidebands near $\omega \approx \pm 0.65\,t_0$. Panel (b) reduces to one broadened HOMO peak at $\omega = -0.46\,t_0$ with $\max\mathcal{A} = 6.61$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 101 vs 100 bath sites in a–b</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 5](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig5_eq_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig5_eq_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 5):** The occupation number $n_d$, the displacement $x_0$, and the correlation function $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$, $\omega_b = 1$, and the hopping amplitude $t_0$ is taken as the unit. (a) $n_d$ and $x_0$ for $U = 1$ and $\Gamma = 0.16$; (b) $C_\alpha$ for $U = 1$ and $\Gamma = 0.16$; (c) $n_d$ and $x_0$ for $U = 0.05$ and $\Gamma = 0.04$; (d) $C_\alpha$ for $U = 0.05$ and $\Gamma = 0.04$.

**gaussianx reproduction:** We run equilibrium sweeps with `AndersonHolsteinHamiltonian` on $N_{\mathrm{bath}} = 101$ for the Kondo regime (a–b, $|m_z| \le 10^{-14}$) and $N_{\mathrm{bath}} = 100$ for double occupation (c–d). Across the crossover in (c–d), we compare both occupied and empty branches. In (a), the occupation $n_d$ falls smoothly from $1.000$ to $0.022$, while the displacement $x_0$ shifts from $0$ to $-3.955$. In (b), Kondo spin correlations weaken monotonically with coupling $g$: $C_x(1) = -0.0410$ ($g = 0.1$), $-0.0229$ ($g = 0.5$), and $-0.00231$ ($g = 0.9$). In (c), $n_d$ drops sharply across the polaronic step from $1.653$ at $g = 0.500$ to $0.299$ at $g = 0.507$. By $g = 1$, it reaches $n_d = 0.0055$ and $x_0 = -3.989$. In (d), $C_x(1)$ strengthens at intermediate coupling because of mixed-valence spin screening. It moves from $-4.66\times 10^{-3}$ ($g = 0.1$) to $-9.58\times 10^{-3}$ ($g = 0.5$), then drops to $-0.55\times 10^{-3}$ ($g = 0.9$, empty orbital).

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 101 vs 100 bath sites</span> ($g = 0.3, 0.8$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 6](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig6_sf_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig6_sf_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 6):** Electron spectral function in the localized orbital in the Kondo and double occupancy regimes including electron–phonon interaction. System size is $100$ and the hopping amplitude $t_0$ is taken as the unit: (a) and (c) $(U, \varepsilon_d, \Gamma) = (1, -0.5, 0.04)$ in the Kondo regime; (b) and (d) $(U, \varepsilon_d, \Gamma) = (0.05, -0.5, 0.04)$ in the double occupancy regime.

**gaussianx reproduction:** We evaluate the phonon-dressed spectral convolution in Eq. (33) of arXiv:1904.00932, $\mathcal{A}(\omega) = -\frac{1}{\pi} e^{-\alpha}\sum_{n=0}^{\infty}\frac{\alpha^n}{n!}\operatorname{Im}[G^>(\omega - n\omega_{\mathrm{re}}) + G^<(\omega + n\omega_{\mathrm{re}})]$, with broadening $\delta = 0.01$ on $N_{\mathrm{bath}} = 101$. We use the published panel couplings $g = 0.3$ (a, b) and $g = 0.8$ (c, d). All four spectral integrals satisfy $\int \mathcal{A}\,d\omega \in [0.9978, 0.9984]$. At $g = 0.3$ ($\omega_{\mathrm{re}} = 1.009/1.005$, $\alpha = 0.037/0.029$), panel (a) keeps the Kondo peak at $\omega = +0.03$ ($\max\mathcal{A} = 5.40$) and asymmetric Hubbard sidebands. Its 1-phonon shake-off peaks sit inside the dotted boxes near $\omega \approx \pm 1.0$. Panel (b) shifts the HOMO peak to $\omega = -0.40$ ($\max\mathcal{A} = 6.50$), with its 1-phonon sideband near $\omega \approx -1.40$. At $g = 0.8$, the orbital empties ($n_d = 0.014$, $x_0 = -3.18$, $\alpha = 0.057$). Panels (c) and (d) collapse onto a lifted polaron peak at $\omega = +1.80/+1.78$ ($\max\mathcal{A} = 7.71/7.66$). Both also show a 1-phonon shake-off peak near $\omega \approx +2.80$ inside the dotted box.

</div>
</div>

!!! danger "Published Erratum — Text–Figure Parameter Mismatch (Fig. 6)"
    Section III.C of [arXiv:1904.00932](https://arxiv.org/abs/1904.00932) describes two panels (6a and 6b) at couplings $g = 0.2$ and $g = 0.4$, quoting $\tilde{\varepsilon}_d \approx -0.40, -0.06$ and $\alpha \approx 0.02, 0.08$. The published figure `SFwithphonon.pdf` instead shows four panels (a)–(d) labeled $g = 0.3$ (a, b) and $g = 0.8$ (c, d). Evaluating Eq. (33) at $g = 0.3$ and $g = 0.8$ matches every peak height, asymmetric Hubbard sideband, and 1-phonon shake-off box in `SFwithphonon.pdf`. It also matches the lifted empty-dot resonance at $\omega \approx +1.80$, which comes from $\tilde{\varepsilon}_d - \Delta_R^{\mathsf{T}} G_\lambda$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 48 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 7](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig7_dc_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig7_dc_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 7):** The occupation number $n_d$ and the finite bias conductance $\sigma_c$ in the Kondo regime (a) $U = 1$ and $\Gamma = 0.16$ and the double occupation regime (b) $U = 0.05$ and $\Gamma = 0.04$, where $\varepsilon_d = -0.5$ and the hopping amplitude $t_0$ is taken as the unit.

**gaussianx reproduction & limits:** We run two-lead bias quenches with `AndersonHolsteinHamiltonian` at $g = 0$ on $L_{\mathrm{lead}} = 48$ per lead ($96$ bath sites, time step $\Delta t = 0.08$). Steady-state currents are averaged over $t \in [20, 40]$, before boundary reflections arrive. Differential conductance $\sigma_c = 2\pi\,\Delta\bar I/\Delta V_e$ (in units of $e^2/h$) comes from midpoint finite differences across 13 bias points. In (a), the zero-bias conductance reaches $\sigma_c(0) = 1.995\,e^2/h$, within $0.25\%$ of the exact Friedel sum rule $2e^2/h$. It decays symmetrically at finite bias, while $n_d$ falls monotonically from $1.162$ ($V_e = -0.5$) to $0.874$ ($V_e = +0.5$). In (b), moving the right-lead Fermi edge $-V_e$ past $\varepsilon_d + U = -0.45$ opens resonant transport. That creates a sharp conductance peak of $\sigma_c = 1.90\,e^2/h$ at $V_e = 0.46$ (published $\approx 1.80$ near $0.45$). Across the same step, $n_d$ drops from $1.930$ to $1.026$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 60 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 8](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig8_pulse_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig8_pulse_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 8):** The transient current and the occupation number in the double occupation and Kondo regimes, where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(b) $U = 0.05$; (c)–(d) $U = 1$.

**gaussianx reproduction & limits:** We apply the single-cycle THz bias $V_e(t) = -V_{e,0} e^{-\alpha^2 (t - t_c)^2}\sin[\omega_d(t - t_c)]$ to the right lead for $V_{e,0} \in \{0.5, 1, 1.5, 2\}$. Each lead has $L_{\mathrm{lead}} = 60$ sites ($120$ bath sites), plotted over the pre-reflection window $t \in [0, 50]$ (`--profile full` runs $L_{\mathrm{lead}} = 100$ to $t = 100$). The current follows Eq. (52), $I = \partial_t\langle N_L\rangle = -I_L$. In the double-occupation regime (a–b) at $V_{e,0} = 2$, $I(t)$ spans $[-4.49, +0.73]\times 10^{-3}$, while $n_d(t)$ dips from $1.9147$ to $1.8569$ and rebounds to $1.9227$. These values match the published $-4.5\times 10^{-3}$, $1.856$, and $1.924$ to 3 digits. For the Kondo regime (c–d), we prepare a stationary ground state of $H + H_\Lambda$ ($\Lambda = 3.5$, $\Delta t = 0.06$). That holds the pre-pulse current to $|I(t < 3)| \le 1.43\times 10^{-6}$ and total number drift to $\Delta N_{\mathrm{tot}} \le 7.29\times 10^{-5}$. Under the pulse, $I(t)$ spans $[-0.0210, +0.0114]$ (published $[-0.0206, +0.0120]$), and $n_d(t)$ spans $[0.9501, 1.0767]$ around $n_d(0) = 1.0286$. The offset above $1.00$ is an $O(1/L_{\mathrm{lead}})$ singlet shift on even-length leads. It shrinks from $1.029$ at $L_{\mathrm{lead}} = 60$ to $1.013$ at $L_{\mathrm{lead}} = 100$, which matches the published $n_d(0) \approx 1.016$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 60 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 9](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig9_ntr_g0.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig9_ntr_g0.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 9):** The net transported charge in the double occupation and Kondo regimes, where each lead contains $100$ sites, $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a) $U = 0.05$; (b) $U = 1$. *(Note: Sec. IV.C text refers to these panels as "Fig. 8a" and "Fig. 8b".)*

**gaussianx reproduction & limits:** We integrate the net charge $N_{\mathrm{tran}} = -\int_0^{t_{\max}} I(t)\,dt$ over $t_{\max} = 42$ (before reflection) on $L_{\mathrm{lead}} = 60$ across nine amplitudes $V_{e,0} \in [0, 2]$. Panel (a) matches the convex threshold curve of the doubly occupied orbital within $1.3\%$, with $N_{\mathrm{tran}}(2) = 16.97\times 10^{-3}$ (published $\approx 17.2\times 10^{-3}$). Panel (b) reproduces the linear scaling with $V_{e,0} \in [0, 2]$ in the Kondo regime. Here $N_{\mathrm{tran}}(2) = 6.31\times 10^{-3}$ at $L_{\mathrm{lead}} = 60$, compared with $3.8\times 10^{-3}$ at $L_{\mathrm{lead}} = 100$. The larger slope at $L_{\mathrm{lead}} = 60$ comes from the $O(1/L_{\mathrm{lead}})$ particle–hole asymmetry of even-length leads. At $L_{\mathrm{lead}} = 60$, $n_d(0) - 1 = +0.029$, versus $+0.013$ at $L_{\mathrm{lead}} = 100$.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 60 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 10](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig10_pulse_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig10_pulse_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 10):** The occupation number (the first column), the average value of the quadrature (the second column), and the transient current (the third column) in the double occupation (the first row) and the Kondo (the second row) regimes, where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(c): $U = 0.05$; (d)–(f): $U = 1$.

**gaussianx reproduction & limits:** We evolve the moving-polaron state (`AndersonHolsteinState`, $\dot{\boldsymbol{\lambda}} \ne 0$) at $g = 0.2$, $\omega_b = 1$, and $\Gamma = 0.04$ for $V_{e,0} \in \{0.5, 1, 1.5, 2\}$. Each lead has $L_{\mathrm{lead}} = 60$ sites, shown over the pre-reflection window $t \in [0, 50]$. In the double-occupation regime (a–c), $n_d(t)$ dips from $n_d(0) = 1.9072$ to $1.8469$ (published $1.847$). The phonon coordinate $x_0(t)$ oscillates at $\omega \approx \omega_b = 1$ within $[-0.0828, -0.0014]$ around $x_0(0) = -0.0371$, while $p_0(t) \in [-0.0399, +0.0383]$. The transient current spans $[-4.64, +1.37]\times 10^{-3}$ and then shows slow phonon-modulated beating, as in published Fig. 10(c). For the Kondo regime (d–f), stationary $H + H_\Lambda$ preparation ($\Lambda = 3.0$) holds pre-pulse $|I(t < 3)| \le 1.47\times 10^{-6}$ and $\Delta N_{\mathrm{tot}} \le 1.03\times 10^{-4}$. Under the pulse, $n_d(t) \in [0.8997, 1.0306]$ around $n_d(0) = 0.9807$, $x_0(t) \in [-0.4726, -0.3251]$ around $x_0(0) = -0.4077$, and $p_0(t) \in [-0.0700, +0.0632]$. The current spans $[-0.0206, +0.0098]$ (published $[-0.0205, +0.0098]$), followed by long-lived coherent phonon oscillations after the pulse ends.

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
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 60 vs 100 sites per lead</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1904.00932 Fig. 11](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig11_ntr_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_1904_fig11_ntr_phonon.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 11):** The net charge transport in the double occupation (the first row) and Kondo regimes (the second row), where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(b): The time-dependent and average value of net charges transported to the right reservoir in the double occupation regime $U = 0.05$; (c)–(d): the time-dependent and average value of net charges transported to the right reservoir in the Kondo regime $U = 1$.

**gaussianx reproduction & limits:** Panels (a, c) plot the time-resolved charge $N_{\mathrm{tran}}(t) = -\int_0^t I(s)\,ds$ on $L_{\mathrm{lead}} = 60$. Panels (b, d) plot the 3-period post-pulse average $\overline{N}_{\mathrm{tran}}(V_{e,0})$ over $t \in [25.15, 44.0]$ across nine amplitudes $V_{e,0} \in [0, 2]$. In the double-occupation regime (a–b), $N_{\mathrm{tran}}(t)$ settles onto phonon-modulated plateaus like those in published Fig. 11(a), with $\overline{N}_{\mathrm{tran}}(2) = 16.09\times 10^{-3}$ (published $\approx 16.8\times 10^{-3}$). In the Kondo regime (c–d), $N_{\mathrm{tran}}(t)$ peaks at $Q_{\max}(2) = 0.0526$ (published $0.0525$). It then forms a second hump near $t \approx 20$ and oscillates at $\omega_b = 1$. The average scales linearly with $V_{e,0}$ and reaches $\overline{N}_{\mathrm{tran}}(2) = 6.04\times 10^{-3}$ at $L_{\mathrm{lead}} = 60$. Compared with $g = 0$ in Fig. 9(b), this shows the same Franck–Condon suppression ($6.31 \to 6.04\times 10^{-3}$, versus published $3.8 \to 3.55\times 10^{-3}$ at $L_{\mathrm{lead}} = 100$).

</div>
</div>

!!! warning "Reproducibility Protocol — Appendix D Operator-Variance Penalty & Finite-Lead Scaling (Figs. 8–11)"
    1. **Operator-variance penalty in the Kondo regime:** Under TDVP, the parity-reduced Gaussian manifold does not automatically conserve spin-resolved electron numbers $\hat N_\sigma$. Without a penalty, Kondo evolution ($U = 1$) accumulates drift $\Delta N_{\mathrm{tot}} \approx 6.5\times 10^{-3}$. That drift is comparable to $N_{\mathrm{tran}}$ itself and lowers peak currents by $\sim 20\%$. A mean-only penalty $\frac{\Lambda}{2}(\langle \hat N_\sigma\rangle - \bar N_\sigma)^2$ fails because it generates only conservative phase rotations. Instead, we apply the operator-variance penalty from Eq. (51) and Appendix D: $H_\Lambda = \Lambda\big[\langle(\hat N_\uparrow - \bar N_\uparrow)^2\rangle + \langle(\hat N_\downarrow - \bar N_\downarrow)^2\rangle\big]$. We also relax the equilibrium initial state under the same $H + H_\Lambda$. This suppresses spurious $t = 0$ ringing ($|I(t < 3)| \le 1.5\times 10^{-6}$), cuts number drift to $\Delta N_{\mathrm{tot}} \le 1.0\times 10^{-4}$, and reproduces the published peak currents and $Q_{\max}$.
    2. **Finite-size $1/L_{\mathrm{lead}}$ shift in Kondo $N_{\mathrm{tran}}$:** On even-length leads, the $m_z = 0$ spin-singlet sector has an $O(1/L_{\mathrm{lead}})$ chemical-potential offset ($n_d(0) = 1.029$ at $L_{\mathrm{lead}} = 60$ versus $1.013$ at $L_{\mathrm{lead}} = 100$ for $g = 0$). In the wide-band particle–hole-symmetric limit, $N_{\mathrm{tran}}$ vanishes in the Kondo regime. The finite-size offset therefore lifts the linear slopes of Figs. 9(b) and 11(d) from $3.8/3.55 \times 10^{-3}$ at $L_{\mathrm{lead}} = 100$ to $6.3/6.0 \times 10^{-3}$ at $L_{\mathrm{lead}} = 60$. Running `reproduce_1904_00932.py --profile full` simulates the full $L_{\mathrm{lead}} = 100$, $t_{\max} = 100$ geometry directly.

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

**gaussianx reproduction:** We run exact single-particle evolution for the spinless resonant level on a tight-binding chain ($L_{\mathrm{lead}} = 100$ per lead, $201$ sites, $V = \sqrt{\Gamma} = 0.5$). All states with energy $\varepsilon_k \le 0$ are occupied initially. We apply the pulse in Eq. (54) ($t_c = 5$, $\alpha = \omega_d = 1$) over $t \in [0, 100]$ with time step $\Delta t = 0.04$. At $V_0 = 2$, the current spans $[-0.0434, +0.0258]$ for $\varepsilon_d = -0.5$ (a) and $[-0.0501, +0.0371]$ for $\varepsilon_d = 0$ (b). The net transferred charge reaches $N_{\mathrm{tran}}(2) = 0.03202$ in (c) (published $\approx 0.0325$) and $3.41\times 10^{-3}$ in (d) (published $\approx 3.40\times 10^{-3}$). Even at $\varepsilon_d = 0$, this non-interacting model scales nonlinearly with pulse amplitude $V_0$, unlike the linear Kondo regime in Figs. 9(b) and 11(d).

</div>
</div>

!!! danger "Published Erratum — Plot-Axis Erratum (Fig. 12c, d)"
    In published `RTMtb.pdf`, panels (c) and (d) show horizontal ticks `0, 50, 100` with the label `t`. Yet Appendix E states *"The transport electron number $N_{\mathrm{tran}}$ as a function of $V_0$ is shown in Figs. 12c and 12d."* Direct evaluation shows that the published curves are $N_{\mathrm{tran}}(V_0)$ on a 100-point grid over $V_0 \in [0, 2]$. They were plotted against the array index `1..100` with a copied `t` label. Our figure restores the physical horizontal axis $V_0 \in [0, 2]$.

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

**Diagnostics beyond arXiv:1904.00932:** [bench_fig7_anderson_holstein.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/bench_fig7_anderson_holstein.py) tests $L_{\mathrm{lead}} = 80$ sites per lead and exact Fock-space diagonalization at $L_{\mathrm{lead}} = 1$ ($n_{\mathrm{ph},\max} = 16$). Across the polaronic charge crossover (panel a inset), moving-polaron NGS obeys the variational bound with maximum error $5.13\times 10^{-4}$. Pure Gaussian states have maximum error $8.08\times 10^{-2}$. Across the sweep, moving-polaron NGS reduces the error by up to $8.1\times 10^3\times$. Panels (b–d) apply a strong THz pulse across $g/\omega_b \in [0, 1.2]$ with gate-compensated parameters fixed at $\tilde\varepsilon_d = -0.5$ and $\tilde U = 0.05$. At $g/\omega_b = 0.9$, freezing the polaron frame ($\dot{\boldsymbol{\lambda}} = 0$) overestimates transported charge by $+47.7\%$ ($Q_{\mathrm{end}} = 9.45\times 10^{-3}$ versus $6.40\times 10^{-3}$). At the same coupling, a pure Gaussian state ($\boldsymbol{\lambda} = 0$) underestimates post-pulse phonon pumping by $16.1\times$ ($1.02\times 10^{-3}$ versus $1.64\times 10^{-2}$).

</div>
</div>
