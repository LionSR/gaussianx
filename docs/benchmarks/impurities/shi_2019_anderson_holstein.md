# Vibrating Anderson–Holstein Molecular Junction (arXiv:1904.00932)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, J. I. Cirac & E. Demler, *Ultrafast molecular dynamics in terahertz-STM experiments: Theoretical analysis using Anderson–Holstein model*, [arXiv:1904.00932](https://arxiv.org/abs/1904.00932).

**gaussianx modules:** `gaussianx.models.anderson_holstein` (`AndersonHolsteinState`), `gaussianx.transformations.parity` (`AndersonParity`) · **Benchmark scripts:** [benchmarks/parity_impurity/bench_fig7_anderson_holstein.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/parity_impurity/bench_fig7_anderson_holstein.py)
</div>

A single molecular orbital coupled simultaneously to two metallic leads (Coulomb repulsion $U$, hybridization $\Gamma$) and to an intramolecular vibrational mode (frequency $\omega_b$, electron–phonon coupling $g$) undergoes a sharp equilibrium charge-state crossover and Franck–Condon current suppression under ultrafast terahertz (THz) voltage pulses. gaussianx solves the interacting Anderson–Holstein junction with the parity-decoupled moving-polaron manifold `AndersonHolsteinState`, in which the conditional polaron shift $(\lambda_x(t), \lambda_p(t))$ evolves self-consistently alongside the bosonic quadrature $(X(t), P(t))$ and fermionic covariance matrix. The pure Anderson ($g = 0$) limit of the same paper appears on the [Kondo and Anderson parity page](ashida_2018_kondo.md#figure-6-pure-anderson-impurity-spin-correlations).

## Figure 1 — Equilibrium Polaron Transition and Exact Fock ED Validation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 5](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig5_eq_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig5_eq_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Equilibrium Polaron Transition](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig1_eq_polaron.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig1_eq_polaron.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 5):** The occupation number $n_d$, the displacement $x_0$, and the correlation function $C_\alpha$ in the Kondo regime (a)–(b) and the double occupation regime (c)–(d), where $\varepsilon_d = -0.5$, $\omega_b = 1$, and the hopping amplitude $t_0$ is taken as the unit. (a) The occupation number $n_d$ and the displacement $x_0$ for $U = 1$ and $\Gamma = 0.16$; (b) the correlation function $C_\alpha$ for $U = 1$ and $\Gamma = 0.16$; (c) the occupation number $n_d$ and the displacement $x_0$ for $U = 0.05$ and $\Gamma = 0.04$; (d) the correlation function $C_\alpha$ for $U = 0.05$ and $\Gamma = 0.04$.

**gaussianx reproduction & limits:**

- **Setup:** Equilibrium two-lead junction at $L_{\mathrm{lead}} = 80$ sites per lead ($\varepsilon_d = -0.5\,t_0$, $U = 0.05\,t_0$, $\Gamma = 0.04$, $\omega_b = 1.0\,t_0$, $n_0 = 2.0$, panel a) solved with `AndersonHolsteinState`, paired with an independent exact unrestricted Fock diagonalization benchmark at $L_{\mathrm{lead}} = 1$, $n_{\mathrm{ph},\max} = 16$ (panel b).
- **Agreement:** In panel (a), $\langle n_d \rangle$ drops sharply from $1.914$ at $g = 0$ to $0.130$ at $g/\omega_b = 0.54$ and $0.011$ at $g/\omega_b = 0.85$ while $\langle X \rangle$ shifts from $0$ to $-3.37$, matching the step near $g \approx 0.52$ in Fig. 5(c). Against exact $L_{\mathrm{lead}} = 1$ Fock diagonalization (panel b), moving-polaron NGS satisfies the variational bound with maximum error $5.13\times 10^{-4}$ compared with $8.08\times 10^{-2}$ for pure Gaussian (up to $8.1\times 10^3\times$ smaller error).
- **Limits & errata:** Focuses on the sharp double-occupancy crossover of Fig. 5(c) at $L_{\mathrm{lead}} = 80$ (versus $100$ in the paper) and omits the Kondo crossover of Fig. 5(a) and spatial correlation profiles of Figs. 5(b, d).

</div>
</div>

## Figure 2 — THz-Driven Occupation, Phonon Dynamics, and Franck–Condon Current

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 10](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig10_pulse_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig10_pulse_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx THz-Driven Dynamics and Franck-Condon Current](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig2_thz_pulse_dynamics.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig2_thz_pulse_dynamics.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 10):** The occupation number (the first column), the average value of the quadrature (the second column), and the transient current (the third column) in the double occupation (the first row) and the Kondo (the second row) regimes, where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(c): $U = 0.05$; (d)–(f): $U = 1$.

**gaussianx reproduction & limits:**

- **Setup:** Real-time two-lead junction ($L_{\mathrm{lead}} = 80$ sites per lead, $\omega_b = 1.0\,t_0$, $n_0 = 2.0$, gate-compensated polaron-renormalized HOMO at $\tilde{\varepsilon}_d = -0.5\,t_0$, $\tilde{U} = 0.05\,t_0$, $\Gamma = 0.0625$) driven by the single-cycle THz bias $V_{\mathrm{bias}}(t) = -V_0 e^{-\alpha^2 (t - t_c)^2}\sin[\omega_d (t - t_c)]$ ($V_0 = 1.6$, $t_c = 5$, $\alpha = \omega_d = 1$) across $g/\omega_b \in [0, 1.2]$.
- **Agreement:** Reproduces the ultrafast dip in impurity occupation $\Delta\langle n_d(t)\rangle$ during the pulse (panel a), sustained coherent post-pulse phonon oscillations $\Delta\langle X(t)\rangle$ at frequency $\omega_b$ (panel c), progressive Franck–Condon suppression of peak transient current $I(t)$ with increasing $g/\omega_b$ (panel b), and persistent post-pulse phonon pumping $\Delta\langle n_b(t)\rangle$ (panel d).
- **Limits & errata:** Sweeps the electron–phonon coupling $g/\omega_b$ at fixed pulse amplitude $V_0 = 1.6$ and evolves to $t = 40\,t_0^{-1}$ on $L_{\mathrm{lead}} = 80$, whereas published Fig. 10 sweeps pulse amplitude $V_{e,0}$ at fixed $g = 0.2$ and evolves to $t = 100$ on $L_{\mathrm{lead}} = 100$.

</div>
</div>

## Figure 3 — Net Transported Charge and Moving-Frame Polaron Accuracy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1904.00932 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1904.00932 Fig. 11](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig11_ntr_phonon.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/orig_1904_fig11_ntr_phonon.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Net Charge and Moving-Frame Accuracy](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig3_net_charge_moving_frame.webp)](../../assets/benchmarks/shi_2019_anderson_holstein/repro_fig3_net_charge_moving_frame.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1904.00932 Fig. 11):** The net charge transport in the double occupation (the first row) and Kondo regimes (the second row), where $\varepsilon_d = -0.5$, $\Gamma = 0.04$, $g = 0.2$, $t_c = 5$, $\alpha = \omega_d = 1$, and $t_0$ is taken as the unit. (a)–(b): The time-dependent and average value of net charges transported to the right reservoir in the double occupation regime $U = 0.05$; (c)–(d): the time-dependent and average value of net charges transported to the right reservoir in the Kondo regime $U = 1$.

**gaussianx reproduction & limits:**

- **Setup:** Net transported charge $Q(t) = \int_0^t I(t')\,dt'$ at strong electron–phonon coupling $g/\omega_b = 0.9$ ($L_{\mathrm{lead}} = 80$, single-cycle THz pulse $V_0 = 1.6$) comparing the self-consistent moving polaron frame ($\dot\lambda \neq 0$) against the bare $g = 0$ limit, a frozen polaron frame ($\dot\lambda = 0$), and pure Gaussian evolution ($\lambda = 0$) in panel (a), with the dynamical moving-frame coordinates $(\lambda_x(t), \Delta\lambda_p(t))$ shown in panel (b).
- **Agreement:** Under the THz pulse at $g/\omega_b = 0.9$, freezing the polaron frame ($\dot\lambda = 0$) overestimates final net transported charge by $+47.7\%$ ($Q_{\mathrm{end}} = 9.45\times 10^{-3}$ vs. $6.40\times 10^{-3}$), while pure Gaussian underestimates post-pulse phonon population by $16.1\times$ ($1.02\times 10^{-3}$ vs. $1.64\times 10^{-2}$), demonstrating the necessity of self-consistent $(\lambda_x(t), \lambda_p(t))$ evolution in strong coupling.
- **Limits & errata:** Compares variational frame approximations at fixed $(g/\omega_b = 0.9, V_0 = 1.6)$ out to $t = 40\,t_0^{-1}$ on $L_{\mathrm{lead}} = 80$, whereas published Fig. 11 sweeps pulse amplitude $V_{e,0}$ at fixed $g = 0.2$ out to $t = 100$ on $L_{\mathrm{lead}} = 100$.

</div>
</div>
