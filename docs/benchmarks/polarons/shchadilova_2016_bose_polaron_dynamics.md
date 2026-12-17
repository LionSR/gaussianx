# Quantum Dynamics of Ultracold Bose Polarons (arXiv:1604.06469)

<div class="bench-meta" markdown="1">
**Paper:** Y. E. Shchadilova, R. Schmidt, F. Grusdt, and E. Demler, *Quantum Dynamics of Ultracold Bose Polarons*, Phys. Rev. Lett. **117**, 113002 (2016), [arXiv:1604.06469](https://arxiv.org/abs/1604.06469) (tracking issue [#137](https://github.com/LionSR/gaussianx/issues/137)).

**gaussianx modules:** `gaussianx.models.bose_polaron.quench_dynamics`, `gaussianx.quadrature`, `gaussianx.solvers` · **Benchmark scripts:** [benchmarks/bose_polaron/reproduce_1604_06469.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/bose_polaron/reproduce_1604_06469.py)
</div>

??? info "Figure Coverage Ledger — arXiv:1604.06469 (4 / 4 numerical figures reproduced 1-to-1)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | RF absorption heatmap $A(\omega)$ vs. $1/(a_{\mathrm{IB}} n^{1/3})$ ($a_{\mathrm{BB}} n^{1/3} = 0.05, \Lambda n^{-1/3} = 20$) with polaron & 1–3 phonon bound branches | Reproduced 1-to-1 |
    | Fig. 2 | Fixed-coupling RF spectral cuts at $1/(a_{\mathrm{IB}} n^{1/3}) \in \{-2, 0, 2.5, 4.5\}$ | Reproduced 1-to-1 |
    | Fig. 3 (`Figure4VersionA`) | Real-time phonon number $N_{\mathrm{ph}}(t)$ at $1/(a_{\mathrm{IB}} n^{1/3}) \in \{-2, -1, 4\}$: coherent state vs. single-excitation Chevy | Reproduced 1-to-1 |
    | Fig. S1 (`FigureSuppCom`) | Ideal-BEC ($a_{\mathrm{BB}} = 0$) comparison: single-particle Chevy (NSCT), self-consistent T-matrix (SCT), and coherent-state dynamics | Reproduced 1-to-1 |

!!! warning "Convention & Minor Notation Notes (arXiv:1604.06469v1)"
    - **Spectral normalization:** The main text prints $A(\omega) = 2\mathrm{Re}\int_0^\infty dt\, e^{i\omega t} S(t)$ (area $2\pi$), whereas the Fig. 2 vertical axis uses unit area $\int d\omega\, A(\omega) = 1$, i.e. $A(\omega) = \frac{1}{\pi}\mathrm{Re}\int_0^\infty dt\, e^{(i\omega - \eta) t} S(t)$.
    - **Two-body dimer binding energy & label typos:** With $\hbar = n = m_B = m_I = 1$ ($\mu_{\mathrm{red}} = 1/2$), the exact two-body dimer energy is $\epsilon_B = -\hbar^2/(2\mu_{\mathrm{red}} a_{\mathrm{IB}}^2) = -1/a_{\mathrm{IB}}^2$ (matching the plotted gray curve $-4, -9, -16$ at $1/a_{\mathrm{IB}} = 2, 3, 4$); the text omits the factor of $2$ in the denominator.

In the Lee–Low–Pines co-moving frame at total momentum $\mathbf{P} = 0$, the time-dependent coherent-state ansatz $|\Psi_{\mathrm{coh}}(t)\rangle = e^{-i\phi(t)}\exp(\sum_{\mathbf{k}} \beta_{\mathbf{k}}(t) b_{\mathbf{k}}^\dagger - \mathrm{h.c.})|0\rangle$ yields a canonical linear-affine symplectic flow driven by the Lippmann–Schwinger-regularized contact vertex $g_\Lambda$ (`gaussianx.models.bose_polaron.quench_dynamics`). Integrating with the exact implicit-midpoint rule conserves the variational quench energy $E_{\mathrm{coh}}(t) = g_\Lambda n$ to $< 10^{-11}$, capturing the attractive and repulsive polaron branches, broad incoherent response at unitarity, equidistant multi-phonon bound states on the repulsive side, and coherent real-time phonon oscillations beyond single-excitation (Chevy) truncation.

## Figure 1 — RF Absorption Spectrum Across the Feshbach Resonance

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1604.06469 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1604.06469 Fig. 1](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig1.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (LLP Coherent Quench)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1604.06469 Fig. 1](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig1_spectrum_map.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig1_spectrum_map.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1604.06469 Fig. 1):** Absorption spectra $A(\omega)$ of a single impurity immersed in a weakly interacting BEC as a function of $1/(n^{1/3} a_{\mathrm{IB}})$. The polaron energy (Eq. 5) is shown as the green line and the energies (Eq. 8) of bound states with one, two, and three quasiparticles attached to the polaron are shown as red dashed lines. The gray dash-dotted line shows the vacuum dimer energy ($\Lambda n^{-1/3} = 20$, $a_{\mathrm{BB}} n^{1/3} = 0.05$, $m_I = m_B$).

**gaussianx reproduction & verification:**

- **Setup:** 160-node composite Gauss–Legendre radial grid on $[0, 20]$ (`BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0)`), evolved over 161 values of $1/(a_{\mathrm{IB}} n^{1/3}) \in [-4, 6]$ to $t n^{2/3} = 10$ ($2000$ implicit-midpoint steps, energy drift $< 10^{-11}$), Fourier transformed with $\eta = 0.35$.
- **Agreement:** Reproduces the shifted resonance $a_0^{-1} n^{-1/3} = 1.2858$, attractive and repulsive saddle-point polaron branches ($E_{\mathrm{pol}} = -2.38$ at $-4$, $-9.77$ at $0$, $+2.67$ at $+6$), broad incoherent spectral weight near unitarity, and the full sequence of 1-, 2-, and 3-phonon bound states $E_{\mathrm{pol}} + m\Delta E$ emerging on the repulsive side.

</div>
</div>

## Figure 2 — Fixed-Coupling RF Spectral Cuts

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1604.06469 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1604.06469 Fig. 2](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig2.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (RF Cuts at $1/(a_{\mathrm{IB}}n^{1/3}) \in \{-2, 0, 2.5, 4.5\}$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1604.06469 Fig. 2](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig2_spectral_cuts.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig2_spectral_cuts.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1604.06469 Fig. 2):** Absorption spectra $A(\omega)$ for fixed inverse scattering lengths: (a) $-2$, (b) $0$, (c) $2.5$, (d) $4.5$, displaying the attractive polaron peak, broad incoherent unitary response, equidistant multi-phonon bound-state comb, and dominant repulsive polaron with deep dimer peak.

**gaussianx reproduction & verification:**

- **Agreement:** All four regimes match both peak frequencies and spectral weights quantitatively (exact unit sum rule verified across all cuts), including the full 7-peak multi-phonon comb at $1/(a_{\mathrm{IB}} n^{1/3}) = 2.5$ (`-23.3, -16.6, -9.9, -3.1, +3.7, +10.4` plus the weak anomalous sideband at `+17.1`) and the sharp attractive (`-3.8`) and repulsive (`+3.9`) polaron peaks.

</div>
</div>

## Figure 3 — Real-Time Phonon Number Dynamics: Coherent State vs. Single-Excitation Chevy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1604.06469 Fig. 3 (`Figure4VersionA`)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1604.06469 Fig. 3](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig3.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Coherent vs. Exact Chevy)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1604.06469 Fig. 3](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig3_phonon_number.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_fig3_phonon_number.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1604.06469 Fig. 3):** Time evolution of the phonon number $N_{\mathrm{ph}}(t)$ at (a) $1/(a_{\mathrm{IB}} n^{1/3}) = -2$, (b) $-1$, and (c) $4$, comparing the time-dependent coherent-state ansatz (gold solid) and the single-excitation Chevy ansatz (red dashed).

**gaussianx reproduction & verification:**

- **Agreement:** Coherent-state phonon numbers saturate at $1.45$ ($-2$) and $3.72$ ($-1$) and sustain undamped beating oscillations in $[0.65, 2.60]$ at $+4$, while single-excitation Chevy saturates strictly below $1$ ($0.33$, $0.46$, and damped convergence to $0.97$ at $+4$), reproducing all three panels quantitatively.

</div>
</div>

## Figure S1 — Ideal-BEC ($a_{\mathrm{BB}} = 0$) Method Comparison: Chevy vs. SCT vs. Coherent State

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1604.06469 Fig. S1 (`FigureSuppCom`)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1604.06469 Fig. S1](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_figS1.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/orig_1604_figS1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Chevy / SCT / Coherent at $a_{\mathrm{BB}} = 0$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1604.06469 Fig. S1](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_figS1_method_comparison.webp)](../../assets/benchmarks/shchadilova_2016_bose_polaron_dynamics/repro_1604_figS1_method_comparison.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1604.06469 Fig. S1):** Comparison of ideal-BEC ($a_{\mathrm{BB}} = 0, \Lambda n^{-1/3} = 20$) absorption spectra $A(\omega)$ obtained from (a) single-particle excitation / non-self-consistent T-matrix (NSCT), (b) self-consistent T-matrix (SCT), and (c) time-dependent coherent-state dynamics.

**gaussianx reproduction & verification:**

- **Agreement:** Reproduces all three diagnostic contrasts: (a) the artificial spectral gap between the attractive polaron and continuum in single-excitation Chevy; (b) closing of that gap and enhanced repulsive-polaron weight in SCT (`sct_rf_spectrum_ideal_bec`, Galilean-shifted center-of-mass self-energy); and (c) quasiparticle breakdown at unitarity plus equidistant multi-phonon bound states captured exclusively by the coherent-state approach.

</div>
</div>
