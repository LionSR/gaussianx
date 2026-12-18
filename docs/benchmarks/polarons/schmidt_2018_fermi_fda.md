# A heavy impurity in a Fermi sea { #universal-many-body-response-of-heavy-impurities-in-a-fermi-sea-arxiv170208587 }

<!-- illustration: ramsey -->

The Ramsey signal compares how the Fermi gas evolves for the two impurity spin states. A single determinant gives the overlap.

<div class="bench-meta" markdown="1">
<span class="scope">Theory only</span> For Figs. 4 and 17, we calculate the theory curves. The experimental points appear only in the published figures.

<details markdown="1">
<summary>Schmidt et al. (2018) · Method and code</summary>

**Paper:** R. Schmidt, M. Knap, D. A. Ivanov, J.-S. You, M. Cetina, and E. Demler, *Universal many-body response of heavy impurities coupled to a Fermi sea*, Rep. Prog. Phys. **81**, 024401 (2018), [arXiv:1702.08587](https://arxiv.org/abs/1702.08587) (tracking issue [#141](https://github.com/LionSR/gaussianx/issues/141), errata audit [#147](https://github.com/LionSR/gaussianx/issues/147)).

**gaussianx modules:** `gaussianx.observable.fermion_fda`, `gaussianx.models.fermi_polaron.heavy_fda`, `gaussianx.fock` · **Benchmark script:** [benchmarks/fermi_polaron/reproduce_1702_08587.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/fermi_polaron/reproduce_1702_08587.py)

For quadratic fermionic Hamiltonians, the Levitov–Klich functional determinant gives the finite-temperature grand-canonical overlap from single-particle evolution. We check `gaussianx.observable.fermion_fda` against full $2^N$-dimensional `gaussianx.fock.FermionFock` traces to $< 10^{-13}$.

We use the two-channel Anderson–Fano model in a spherical box and Toeplitz–Szegő asymptotics (`gaussianx.models.fermi_polaron.heavy_fda`) to compute the theory curves for all 17 numerical figures on CPU.

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 (`NewIntroV1b`) | Conceptual overview of time/frequency impurity response | Excluded (schematic) |
    | Fig. 2 (`FigureModel`) | Experimental hyperfine-state / Feshbach schematic | Excluded (schematic) |
    | Fig. 3 (`PhaseShiftFigSmall`) | Scattering phase shift $\delta_k$ in attractive, mixed, and repulsive regimes ($k_F r^* = 0$ vs. $0.8$) | Reproduced 1-to-1 |
    | Fig. 4 (`InvSpecComparison3`) | Finite-$T$ reverse RF 2D spectral map $A(\omega)$ vs. $1/(k_F a)$ with Fumi onset curves ($T/T_F = 0.16, k_F r^* = 0.71$) | <span class="scope">Theory only · panel a</span> Experiment by Kohstall et al. |
    | Fig. 5 (`InverseRFSingle2`) | Reverse RF spectral cuts at $T/T_F \in \{0.01, 0.16\}$, $k_F r^* = 0.71$, $1/(k_F a) \in \{-0.91, -0.1, 1.0\}$ | Reproduced 1-to-1 (panel b erratum [#147](https://github.com/LionSR/gaussianx/issues/147)) |
    | Fig. 6 (`NewIllustration`) | Conceptual single-particle level rearrangement diagram | Excluded (schematic) |
    | Fig. 7 (`StandardRFSingle2`) | Standard RF spectral cuts at $T/T_F \in \{0.01, 0.16\}$, $k_F r^* = 0.71$, $1/(k_F a) \in \{-0.91, -0.1, 1.0\}$ | Reproduced 1-to-1 |
    | Fig. 8 (`Decoherence5`) | Real-time Ramsey $\lvert S(t)\rvert$ & spin-echo $\lvert E(t)\rvert$ quantum-to-thermal crossover ($k_F a = -1.1, k_F r^* = 0.8, T/T_F = 0.01$) | Reproduced 1-to-1 |
    | Fig. 9 (`DecoherenceFig3b`) | Long-time decoherence rate $\gamma/\epsilon_F$ vs. $1/(k_F a)$ ($\pi T/4$ cusp) and vs. $T/T_F$ at matched $\delta_F$ | Reproduced 1-to-1 |
    | Table 1 (`tab.branches`) | Conceptual summary of regimes, branches, and low-$T$ decay rates | Excluded (conceptual table) |
    | Fig. 10 (`CrossoverLeading`) | Bi-exponential subleading-to-leading crossover down to $\lvert S(t)\rvert \sim 10^{-18}$ ($T/T_F=0.1, 1/(k_F a)=-0.61, k_F r^*=0.8$) | Reproduced 1-to-1 |
    | Fig. 11 (`BosonizationPowerLaw2`) | Complex $S(t)$ bosonization fits across all 3 regimes and log-log thermal weight scaling $\lvert \tilde{C}_\alpha(T)\rvert \propto T^{(\delta_F/\pi - n)^2}$ | Reproduced 1-to-1 (panel c erratum [#147](https://github.com/LionSR/gaussianx/issues/147)) |
    | Fig. 12 (`SEvolutions`) | Ramsey contrast $\lvert S(t)\rvert$ for $T/T_F \in \{0, 0.01, 0.05, 0.1, 0.2\}$ and thermal-weight extrapolation $\tilde{C}_A(T)$ | Reproduced 1-to-1 |
    | Fig. 13 (`BosComparison2`) | High-$T$ decoherence rate $\gamma(T)$ up to $T/T_F = 0.8$: FDA vs. Toeplitz Szegő vs. bosonization | Reproduced 1-to-1 |
    | Fig. 14 (`C0BranchChoiceIm`) | Analytic continuation of $\mathrm{Im}(\ln \sigma(E))$ from principal branch into lower Riemann sheet in the mixed regime | Reproduced 1-to-1 |
    | Fig. 15 (`Fig11Two2`) | Leading and subleading Toeplitz rates vs. exact FDA across $1/(k_F a) \in [-4, 4]$ ($T/T_F = 0.1, k_F r^* = 0.8$) | Reproduced 1-to-1 |
    | Fig. 16 (`UniversalRelation`) | Universal scaling $(\sqrt{\gamma_L} + \sqrt{\gamma_{SL}})/\sqrt{\epsilon_F}$ vs. $\sqrt{\pi T}$ up to $T/T_F = 0.5$ | Reproduced 1-to-1 (y-axis typo [#147](https://github.com/LionSR/gaussianx/issues/147)) |
    | Fig. 17 (`ExpComp4`) | Cetina et al. parameters ($k_F r^* = 0.7, T/T_F = 0.16, 0.20$): leading/subleading rates and Ramsey/spin-echo dynamics | <span class="scope">Theory only</span> Experiment by Cetina et al. |
    | Fig. 18 (`MixedRFCuts`) | RF spectra with finite initial and final interactions ($1/(k_F a_f) = 0.05, 1/(k_F a_i) \in \{-6, -2, -0.05, 2\}$) | Reproduced 1-to-1 |
    | Fig. 19 (`HighFrequencyTail3`) | High-frequency RF tail on log-log scale: exact FDA vs. Braaten–Tan OPE Eq. (35) ($\omega^{-3/2} \to \omega^{-5/2}$ at $\omega = 16\,\epsilon_F$) | Reproduced 1-to-1 |
    | Fig. 20 (`HigherContrast`, App. F) | High-contrast bi-exponential crossover ($T/T_F = 0.2, 1/(k_F a) = -0.61, k_F r^* = 1.1$) | Reproduced 1-to-1 |
    | Fig. 21 (`Contours3`, App. G) | Complex-plane integration contours for subleading Toeplitz branches | Excluded (schematic) |

!!! danger "Verified Errata in arXiv:1702.08587 (tracked in [#147](https://github.com/LionSR/gaussianx/issues/147))"
    1. **RF spectral sum rule (factor of 2):** Eqs. (8), (9), (32), and (B.2) print $A(\omega) = 2\mathrm{Re}\int_0^\infty dt\, e^{i\omega t} S(t)$ (area $2\pi$), whereas Braaten's OPE Eq. (35) and the plotted curves in Figs. 5, 18, and 19 use $A(\omega) = \mathrm{Re}\int_0^\infty dt\, e^{i\omega t} S(t)$ (area $\pi$, half of the printed equation).
    2. **Fig. 5(b) (`InverseRFSingle2.pdf`) caption vs. plotted scattering length:** The caption specifies $1/(k_F a) = -0.1$ at $k_F r^* = 0.71$ (where exact Fumi thresholds are $-0.584\,\epsilon_F$ and $+0.416\,\epsilon_F$, matching Fig. 7(b) verbatim). However, printed Fig. 5(b) shows low-$T$ edges at $-0.72\,\epsilon_F$ and $+0.31\,\epsilon_F$ and a $T=0.16$ peak of $8.06$ at $+0.30\,\epsilon_F$, which quantitatively matches $1/(k_F a) = +0.10$ ($E_{\mathrm{mol}} = -0.695\,\epsilon_F$, $E_{\mathrm{rep}} = +0.314\,\epsilon_F$, peak $7.69$ at $+0.302\,\epsilon_F$). Both $-0.10$ and $+0.10$ are shown in our Fig. 5(b) panel.
    3. **Fig. 11(c) (`BosonizationPowerLaw2.pdf`) caption vs. plotted scattering length:** The caption states `$1/(k_F a) = 2$, $k_F r^* = 0$` (which gives a slow, nearly single-frequency oscillation with $|S| \approx 0.85\text{–}0.90$), whereas the published panel (c) shows two-frequency beating with peak $|S| \approx 0.55$ at $t\epsilon_F \approx 14$, matching $k_F a = 2 \Leftrightarrow 1/(k_F a) = +0.5$.
    4. **Fig. 16 (`UniversalRelation.pdf`) y-axis dimension:** Prints $(\sqrt{\gamma_L} + \sqrt{\gamma_{SL}})/\epsilon_F$; since $\gamma \sim \epsilon_F$, the plotted quantity is $(\sqrt{\gamma_L} + \sqrt{\gamma_{SL}})/\sqrt{\epsilon_F} = \sqrt{\pi T/T_F}$ (reaching $1.253$ at $T/T_F = 0.5$).
    5. **Text & caption typos:** Sec. 5.1 prints "$k_F r^* \ll 1$" for narrow resonances (should be $k_F r^* \gg 1$); Sec. 6.2 prints "$k_F a_i = -0.5, k_F a_f = -4$" (missing `1/`, correctly given in Fig. 19's caption); Fig. 17 caption labels both panels (b) and (c) as `(b)`.

## Figure 3 — Scattering Phase Shift in the Three Interaction Regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 3](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig03_phaseshift.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig03_phaseshift.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (`scattering_phase_shift`)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 3](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig03_phaseshift.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig03_phaseshift.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 3):** Momentum dependence of the $s$-wave scattering phase shift $\delta_k$ in the (a) attractive ($k_F a = -0.5$), (b) mixed ($k_F a = -100$), and (c) repulsive ($k_F a = +100$) regimes for contact ($k_F r^* = 0$, blue dashed) and two-channel ($k_F r^* = 0.8$, red solid) models.

**gaussianx reproduction:** Exact `hfda.scattering_phase_shift` matching $\delta_F > \pi/2$ in the mixed regime ($-k_F r^* < 1/(k_F a) < 0$) and the $\pi$ jump onto $\delta_k < 0$ in the repulsive regime.

</div>
</div>

## Figure 4 — Finite-Temperature Reverse RF Absorption Map

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 4](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig04_inv_spec_map.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig04_inv_spec_map.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Theory only · panel a</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 4](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig04_inv_spec_map.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig04_inv_spec_map.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 4):** Reverse RF absorption spectrum $A(\omega)$ at $T/T_F = 0.16$ and $k_F r^* = 0.71$ vs. $1/(k_F a)$ with Fumi-theorem attractive/molecular (dashed) and repulsive/bottom-of-band (dash-dotted) onset curves; panels (b–c) show Kohstall et al. experimental data.

**gaussianx reproduction:** Exact two-channel FDA map over 89 values of $1/(k_F a) \in [-2.2, 2.2]$ on a composite radial box ($R = 240$), matching the attractive branch, broad mixed-regime crossover, sharp repulsive branch, and Fumi onset curves (experimental data not redistributed).

</div>
</div>

## Figure 5 — Reverse RF Spectral Cuts Across Interaction Regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 5](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig05_inverse_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig05_inverse_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Reverse RF, $T/T_F = 0.01, 0.16$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 5](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig05_inverse_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig05_inverse_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 5):** Reverse RF absorption spectra at $T/T_F = (0.01, 0.16)$ (dashed, solid), $k_F r^* = 0.71$, and $1/(k_F a) = (-0.91, -0.1, 1.0)$.

**gaussianx reproduction:** Exact FDA curves with area $\pi$ (`area="pi"`). In panel (b), the solid red curve shows the caption's literal $1/(k_F a) = -0.10$ while the dotted gray curve overlays $1/(k_F a) = +0.10$ matching printed Fig. 5(b) (erratum [#147](https://github.com/LionSR/gaussianx/issues/147)).

</div>
</div>

## Figure 7 — Standard RF Spectral Cuts Across Interaction Regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 7](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig07_standard_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig07_standard_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Standard RF, Open-Channel Projected)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 7](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig07_standard_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig07_standard_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 7):** Standard RF absorption spectra from the interacting ground state to the non-interacting state at $T/T_F = (0.01, 0.16)$, $k_F r^* = 0.71$, and $1/(k_F a) = (-0.91, -0.1, 1.0)$.

**gaussianx reproduction:** Zero-aliasing `heavy_polaron_standard_ramsey` ($k_{\max}=15$, $\Delta t = 0.01$) normalized to unit open-channel initial weight $z_{\mathrm{open}} = 1 - \langle m^\dagger m\rangle_{\mathrm{GS}}$ ($0.835, 0.636, 0.429$). Reproduces all three Fumi/molecular breakup thresholds ($+0.275, +0.584, +1.317\,\epsilon_F$) and high-frequency tails; in panel (c), the exact $\rho=0$ two-channel open-channel fraction puts $\sim 40\%$ of area $\pi$ inside $[1, 3]\,\epsilon_F$.

</div>
</div>

## Figure 8 — Real-Time Ramsey & Spin-Echo Quantum-to-Thermal Crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 8](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig08_decoherence_rt.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig08_decoherence_rt.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Ramsey vs. Spin-Echo FDA)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 8](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig08_decoherence_rt.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig08_decoherence_rt.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 8):** Real-time Ramsey $|S(t)|$ (red) and spin-echo $|E(t)|$ (green) contrast at $k_F a = -1.1$, $k_F r^* = 0.8$, and $T/T_F = 0.01$, showing the crossover at $\tau_{\mathrm{th}} = 1/T = 100\,\epsilon_F^{-1}$ from power-law decay ($3\times$ faster exponent for spin-echo) to identical thermal exponential decay.

**gaussianx reproduction:** Exact FDA Ramsey and spin-echo traces match both the early $t^{-\alpha}$ vs. $t^{-3\alpha}$ quantum dephasing and identical long-time exponential slope $\gamma_L$ to the pixel.

</div>
</div>

## Figure 9 — Finite-Temperature Decoherence Rate vs. Interaction & Temperature

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 9](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig09_decoherence_rates.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig09_decoherence_rates.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (`toeplitz_rates`)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 9](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig09_decoherence_rates.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig09_decoherence_rates.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 9):** (a) Decoherence rate $\gamma/\epsilon_F$ vs. $1/(k_F a)$ at $T/T_F = 0.1$ for $k_F r^* = 0$ (dashed) and $0.8$ (solid), peaking at the universal cusp $\pi T/4$. (b) $\gamma(T)$ at matched Fermi-surface phase shifts $\delta_F = +0.95$ (attractive) and $\delta_F = -0.66$ (repulsive).

**gaussianx reproduction:** Exact Szegő–Toeplitz integral using the exact 3D chemical potential $\mu_{3\mathrm{D}}(T)$, matching the shifted cusp at $1/(k_F a) = -0.8$, $\pi T/4$ ceiling, and matched-$\delta_F$ high-$T$ splitting verbatim.

</div>
</div>

## Figure 10 — Bi-Exponential Subleading-to-Leading Crossover ($|S(t)| \to 10^{-18}$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 10](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig10_crossover.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig10_crossover.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (`slogdet` FDA, $R = 720$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 10](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig10_crossover.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig10_crossover.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 10):** Ramsey contrast $|S(t)|$ in the mixed regime ($T/T_F = 0.1$, $1/(k_F a) = -0.61$, $k_F r^* = 0.8$) crossing over near $t\epsilon_F \approx 240$ from fast subleading decay $\gamma_0$ to slow leading decay $\gamma_1$.

**gaussianx reproduction:** Evaluated cleanly down to $|S(500)| = 5.5\times 10^{-18}$ via `jnp.linalg.slogdet` on a $R = 720$ composite radial box (zero revival before $t = 500$), reproducing the exact quantum beating interference dip near $t\epsilon_F \approx 240$ and both asymptotic slopes.

</div>
</div>

## Figure 11 — Complex Bosonization Fits & OC Power-Law Thermal Weights

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 11](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig11_bosonization.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig11_bosonization.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (FDA + Bosonization Fits)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 11](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig11_bosonization.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig11_bosonization.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 11):** (a–c) Real and imaginary parts of $S(t)$ from exact FDA vs. analytical bosonization branch sums at $T/T_F = 0.012$ across attractive, mixed, and repulsive regimes. (d–f) Log-log temperature scaling of fitted branch weights $|\tilde{C}_\alpha(T)| \propto T^{(\delta_F/\pi - n)^2}$.

**gaussianx reproduction:** Complex linear least-squares extraction against exact `bosonization_fs_branch` and contour-rotated `bosonization_fb_integral` recovers all three oscillating traces and the distinct OC power-law slopes across all six panels. Panel (c) uses $k_F a = 2 \Leftrightarrow 1/(k_F a) = +0.5$ to match the published beating pattern (caption erratum [#147](https://github.com/LionSR/gaussianx/issues/147)).

</div>
</div>

## Figure 12 — Thermal Decay and Thermal Weight $\tilde{C}_A(T)$ Extrapolation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 12](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig12_thermal_weights.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig12_thermal_weights.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Thermal Weights)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 12](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig12_thermal_weights.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig12_thermal_weights.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 12):** Ramsey contrast $|S(t)|$ at $k_F a = -1.1$, $k_F r^* = 0.8$ for $T/T_F \in \{0, 0.01, 0.05, 0.1, 0.2\}$ with dashed exponential fits extrapolating to the vanishing $T \to 0$ thermal weights $\tilde{C}_A(T)$ (green dots).

**gaussianx reproduction:** Exact match of all five temperature traces and their $t = 0$ extrapolated thermal-weight intercepts.

</div>
</div>

## Figure 13 — High-Temperature Decoherence Rate: FDA vs. Toeplitz vs. Bosonization

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 13](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig13_high_t_comparison.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig13_high_t_comparison.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (FDA vs. Toeplitz vs. Bosonization)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 13](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig13_high_t_comparison.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig13_high_t_comparison.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 13):** High-temperature decoherence rate $\gamma/\epsilon_F$ vs. $T/T_F \in [0, 0.8]$ at $k_F r^* = 0.8$ for $1/(k_F a) = -1.5$ and $+0.5$: exact FDA (solid), Toeplitz determinant (dashed), and linear bosonization (dotted).

**gaussianx reproduction:** Using the exact 3D chemical potential $\mu_{3\mathrm{D}}(T)$, the Toeplitz integral tracks exact FDA quantitatively up to $T/T_F = 0.8$ ($\gamma = 0.119$ at $-1.5$ and $0.059$ at $+0.5$), whereas linear bosonization departs above $T/T_F \approx 0.15$.

</div>
</div>

## Figure 14 — Analytic Continuation of the Toeplitz Symbol $\ln \sigma(E)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 14](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig14_toeplitz_branch.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig14_toeplitz_branch.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (`toeplitz_log_symbol_unwrapped`)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 14](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig14_toeplitz_branch.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig14_toeplitz_branch.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 14):** Imaginary part of $\ln\sigma(E)$ in the mixed regime ($1/(k_F a) = -0.5, k_F r^* = 0.8, T/T_F = 0.114$), illustrating analytic continuation from $\ln\sigma(\infty) = 0$ onto the lower Riemann sheet ($-2\pi$ shift below $E \approx 0.63\,\epsilon_F$).

**gaussianx reproduction:** Exact backward phase-unwrapping from $E \to \infty$ reproduces both the principal branch jump and the smooth analytically continued contour verbatim.

</div>
</div>

## Figure 15 — Leading & Subleading Toeplitz Decoherence Rates vs. FDA

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 15</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 15](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig15_leading_subleading.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig15_leading_subleading.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Toeplitz Leading/Subleading + FDA)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 15](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig15_leading_subleading.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig15_leading_subleading.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 15):** Leading (solid) and subleading (dashed) decoherence rates from Toeplitz determinant theory compared against exact FDA fits (open squares) at $T/T_F = 0.1, k_F r^* = 0.8$.

**gaussianx reproduction:** Complex-plane Newton root solver for $\sigma(E_r) = 0$ yields the exact subleading rate $\gamma_{SL} = \gamma_L + |\mathrm{Im}\,E_r|$ meeting $\gamma_L$ cleanly at the mixed-regime boundary $1/(k_F a) = -0.8$, with exact FDA points lying directly on the leading branch across all three regimes.

</div>
</div>

## Figure 16 — Universal Scaling Relation $\sqrt{\gamma_L} + \sqrt{\gamma_{SL}} = \sqrt{\pi T}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 16</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 16](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig16_universal_scaling.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig16_universal_scaling.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Corrected y-axis $\sqrt{\epsilon_F}$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 16](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig16_universal_scaling.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig16_universal_scaling.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 16):** Universal scaling relation $\sqrt{\gamma_L} + \sqrt{\gamma_{SL}} = \sqrt{\pi T}$ (solid black) vs. Toeplitz determinant theory at $1/(k_F a) \in \{-1.5, -0.5, +0.5\}$, $k_F r^* = 0.8$.

**gaussianx reproduction:** Exact collapse onto $\sqrt{\pi T/T_F}$ up to $T/T_F \approx 0.25$ and exact divergence ordering ($-1.5$ above, $+0.5$ slightly below, $-0.5$ lowest) up to $T/T_F = 0.5$. Corrects the printed y-axis dimension `/\epsilon_F` to `/\sqrt{\epsilon_F}` (erratum [#147](https://github.com/LionSR/gaussianx/issues/147)).

</div>
</div>

## Figure 17 — Decoherence Rates & Spin-Echo Dynamics at Cetina et al. Parameters

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 17</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 17](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig17_exp_comparison.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig17_exp_comparison.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Theory only · FDA and Toeplitz</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 17](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig17_exp_comparison.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig17_exp_comparison.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 17):** Theory comparison at $k_F r^* = 0.7$: (a) leading and subleading decoherence rates at $T/T_F = 0.16$; (b) Ramsey vs. spin-echo contrast at $1/(k_F a) = -2.1$; (c) spin-echo contrast at $1/(k_F a) = -0.15, T/T_F = 0.2$ with and without initial-state interactions (plus short-time inset).

**gaussianx reproduction:** Reproduces all theory curves including the identical Ramsey/spin-echo decay at $-2.1$ and the deep oscillatory spin-echo minima around $t\epsilon_F \approx 11$ and $22$ at $-0.15$ (experimental Cetina et al. points not redistributed).

</div>
</div>

## Figure 18 — RF Spectra with Finite Initial and Final State Interactions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 18</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 18](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig18_mixed_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig18_mixed_rf.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Mixed Initial/Final FDA)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 18](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig18_mixed_rf.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig18_mixed_rf.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 18):** RF spectra at $T/T_F = 0.1$, $k_F r_i^* = k_F r_f^* = 0.8$, fixed $1/(k_F a_f) = 0.05$, and initial interaction (a) $-6$ (plus dashed reverse-RF baseline), (b) $-2$, (c) $-0.05$, and (d) $+2$.

**gaussianx reproduction:** Exact unitary two-channel FDA matches all four panels to within 1–2% in both peak positions and absolute amplitudes (`5.79` vs. `5.6` in a; `8.00` and `1.97` vs. `8.1` and `2.0` in b; sharp $\delta$-peak at `-0.05` in c; narrow molecular shift at `+1.4` in d).

</div>
</div>

## Figure 19 — High-Frequency RF Tail & Braaten–Tan OPE Relation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 19</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 19](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig19_high_freq_tail.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig19_high_freq_tail.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (FDA vs. Braaten–Tan OPE)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 19](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig19_high_freq_tail.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig19_high_freq_tail.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 19):** High-frequency RF tail for contact interactions ($k_F r^* = 0$, $1/(k_F a_i) = -0.5, 1/(k_F a_f) = -4$) from exact FDA (blue) vs. Braaten–Tan OPE Eq. (35) (red dashed) with contact $C$ from Tan's adiabatic theorem, crossing from $\omega^{-3/2}$ to $\omega^{-5/2}$ at $\omega/\epsilon_F = 16$.

**gaussianx reproduction:** Zero-aliasing contact FDA (`dt = 0.0005` near $t=0$) tracks exact parameter-free Eq. (35) ($C = 3.5714$) across more than four decades of spectral weight down to $\omega/\epsilon_F \sim 1$, together with the linear-scale low-frequency inset.

</div>
</div>

## Figure 20 — High-Contrast Bi-Exponential Crossover (Appendix F)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1702.08587 Fig. 20 (App. F)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1702.08587 Fig. 20](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig20_higher_contrast.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/orig_1702_fig20_higher_contrast.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (High-Contrast Crossover)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1702.08587 Fig. 20](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig20_higher_contrast.webp)](../../assets/benchmarks/schmidt_2018_fermi_fda/repro_1702_fig20_higher_contrast.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1702.08587 Fig. 20):** Ramsey contrast $|S(t)|$ in the mixed regime at $T/T_F = 0.2$, $1/(k_F a) = -0.61$, and $k_F r^* = 1.1$, raising the crossover contrast by six orders of magnitude ($|S| \sim 10^{-4}$ near $t\epsilon_F \approx 40$).

**gaussianx reproduction:** Exact FDA reproduces all three destructive-interference oscillations ($t \approx 7, 14, 21, 27$) and the crossover from subleading $\gamma_0$ to leading $\gamma_1$ cleanly over $[10^{-7}, 1]$.

</div>
</div>
