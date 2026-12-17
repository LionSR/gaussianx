# Trapped-Ion Long-Range Rabi–Hubbard Model (arXiv:2110.03227)

<div class="bench-meta" markdown="1">
**Paper:** Q.-X. Mei, B.-W. Li, Y.-K. Wu, M.-L. Cai, Y. Wang, L. Yao, Z.-C. Zhou, and L.-M. Duan, *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022), [arXiv:2110.03227](https://arxiv.org/abs/2110.03227).

**gaussianx modules:** `gaussianx.models.rabi_hubbard`, `gaussianx.tn.spin_boson` (optional `[tn]`), `gaussianx.tn.quimb_backend`, `gaussianx.tn.tdvp`, `gaussianx.fock`, `gaussianx.gaussian.bosons` · **Benchmark scripts:** [reproduce_2110_03227.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/rabi_hubbard/reproduce_2110_03227.py)

**Coverage (`arXiv:2110.03227`):** **13** total items (Main Figs. 1–3, SM Figs. S1–S10; 0 tables) · **9 / 9** numerical/theoretical figures reproduced 1-to-1 · **4** non-numerical/experimental-calibration figures excluded (`Fig. 1`, `SM Figs. S1, S3, S4`).

**Compute:** Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, float64, `gaussianx[tn]`): `--suite supplement` (SM Figs. S2, S5–S8 + Fig. 3(f), up to $N = 24$ NGSMPS and $D = 234{,}256$ exact Fock) `650.0 s`; $400\,\mu\mathrm{s}$ real-time dynamics `5.3–11.8 s` ($N = 2, 4$ TD-NGSMPS), `66.8 s` ($N = 16, \chi = 16, g/2\pi = 1\,\mathrm{kHz}$), and `174.5 s` ($N = 16, \chi = 24, g/2\pi = 6\,\mathrm{kHz}$); `--suite plot` (all 9 PDFs + 240-DPI WebPs from cached CSVs) `14.7 s`.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2110.03227 (9 / 9 numerical figures reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Experimental setup schematic and $^{171}\mathrm{Yb}^+$ 355 nm Raman frequency-comb level diagram | Schematic (excluded) |
    | Fig. 2 | Equilibrium QPT under slow quench: (a–e) $N = 10$ ion pairs ($d = 1\text{–}5$, $\pm 300\,\mathrm{Hz}$ bands); (f) $N = 2\text{–}16$ scaled central correlations | Reproduced (1-to-1) |
    | Fig. 3 | Real-time spin–phonon dynamics from $|\uparrow, 0\rangle^{\otimes N}$: (a–c) $N = 2$; (d–g) $N = 4$ (including $S(t)$); (h–i) $N = 16$ predictions | Reproduced (1-to-1) |
    | SM Fig. S1 | Experimental red-sideband cooling spectroscopy for 16 ions (before vs. after cooling) | Experimental calibration (excluded) |
    | SM Fig. S2 | Collective $x$-mode spectrum for $N = 6$ from fitted ion spacings $\Delta z$ (Eq. S3) and lowest/highest mode zooms | Reproduced (1-to-1) |
    | SM Fig. S3 | Experimental 16-ion carrier Raman Rabi oscillations and Gaussian beam profile | Experimental calibration (excluded) |
    | SM Fig. S4 | Experimental microwave carrier AC Stark shift spectrum (270 Hz) | Experimental calibration (excluded) |
    | SM Fig. S5 | Uniform inverse-cube chain DMRG/NGSMPS QPT finite-size scaling and collapse (a–e) | Reproduced (1-to-1) |
    | SM Fig. S6 | Individual Fig. 2(f) curves with $\pm 300\,\mathrm{Hz}$ trap-frequency shift bands ($N = 2, 6, 10, 14, 16$) | Reproduced (1-to-1) |
    | SM Fig. S7 | Forward-and-reverse slow-quench adiabaticity test $\langle\overline{\sigma_z}(t)\rangle$ ($N = 2, 6, 10, 16$) | Reproduced (1-to-1) |
    | SM Fig. S8 | Local phonon cutoff convergence ($n_{\mathrm{cut}} = 6, 8, 10$) for $N = 4$ edge and central spins over $t \in [0, 500]\,\mu\mathrm{s}$ | Reproduced (1-to-1) |
    | SM Fig. S9 | Collective phonon mode occupations $\langle b_k^\dagger b_k(t)\rangle$ for $N = 4$ at $g/2\pi = 6\,\mathrm{kHz}$ | Reproduced (1-to-1) |
    | SM Fig. S10 | Holstein–Primakoff approximation vs. exact Schrödinger dynamics for $N = 4$ ($g/2\pi = 1, 6\,\mathrm{kHz}$) | Reproduced (1-to-1) |

This benchmark reproduces all 9 numerical and theoretical figures of Mei et al. ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)) for the long-range $^{171}\mathrm{Yb}^+$ trapped-ion Rabi–Hubbard Hamiltonian
$$H_{\mathrm{RH}} = \sum_{i=1}^N \frac{\omega_0}{2}\sigma_i^z + \sum_{i,j=1}^N \Omega_{ij}\, a_i^\dagger a_j + \sum_{i=1}^N g\,\sigma_i^x (a_i + a_i^\dagger).$$
Using the optional `gaussianx[tn]` bridge (`gaussianx.tn.spin_boson`), a nonlocal conditional-Weyl transformation $U_S(\lambda_x, \lambda_p)$ disentangles the continuous Gaussian phonon manifold from a $d_{\mathrm{loc}} = 2$ `quimb` spin MPS with zero phonon Fock truncation. The solver handles negative collective mode detunings ($\delta_k < 0$), large coherent displacements ($\bar{n}_k > 10$), and the full $N = 16$ chain (16 spins + 16 unbounded phonon modes) where exact Fock truncation exceeds $2^{57}$ states.

!!! danger "Published Errata — SM Fig. S10 Caption Misprint and SM Sec. VI.B Formula Typo (`arXiv:2110.03227`)"
    - **SM Fig. S10 caption misprint:** Captions (a) and (b) refer to `"Fig. 2(d) and 2(e) of the main text"` (which plot $N = 10$ equilibrium QPT correlations) instead of `"Fig. 3(d) and 3(e)"` ($N = 4$ real-time spin dynamics).
    - **SM Sec. VI.B scaling formula typo:** The text writes that collective mode occupations do not follow `$(g\delta_k)^2$` (missing division slash; means $(g/\delta_k)^2$) before introducing $\bar{n}_k \sim (\sqrt{N}g/\delta_k)^2$.

!!! warning "Reproducibility Protocol — Phonon Cutoffs, Trap-Frequency Calibration, and Experiment-Only Panels (`arXiv:2110.03227`)"
    - **Equilibrium DMRG cutoff (`Fig. 2`, `SM Figs. S5 & S6`):** Published DMRG truncates local phonons at $n_{\mathrm{cut}} = 10$ (`SM Sec. V.B`). For $g/g_c^{\mathrm{mf}} \gtrsim 1.2$, coherent mode occupation reaches $\bar{n}_0 = 9.4\text{–}26.2$ (local $\bar{n}_i \le 10.6$ on $N = 6$ at $1.4\,g_c^{\mathrm{mf}}$), so $n_{\mathrm{cut}} = 10$ suppresses published $|C_{ij}|$ above the transition. Direct verification on $N = 2$ at $1.4\,g_c^{\mathrm{mf}}$ confirms this: exact collective Fock `(56, 8)` and zero-cutoff NGSMPS give `0.851`, whereas local Fock at $n_{\mathrm{cut}} = 10$ gives `0.784`, matching published Fig. 2(f) and SM Fig. S6(a).
    - **Dynamics local cutoff (`Fig. 3(f, g)` & `SM Fig. S8`):** Published Fig. 3(f, g) ($N = 4, g/2\pi = 6\,\mathrm{kHz}$) matches local cutoff $n_{\mathrm{cut}} = 8$ ($S(400\,\mu\mathrm{s}) = 5.13\,\mathrm{bits}$, local phonon peaks `1.60–1.70`, boundary tail `4.0e-2`). Raising the local cutoff to $n_{\mathrm{cut}} = 10$ (`2.23, 2.19`) or using converged collective Fock `(5, 28, 7, 5)` (`2.30, 2.11`, tail `1.2e-3`) and zero-cutoff TD-NGSMPS resolves the true $t \approx 300\,\mu\mathrm{s}$ second peak, matching SM Fig. S9 ($n_{\mathrm{cut}} = 14$, $\bar{n}_1 \approx 7.8\text{–}8.0$).
    - **Trap-frequency calibration offsets (`Fig. 2`, `SM Figs. S2, S7, S8`):** Diagonalizing the SM Sec. V.C spacings with $\omega_x = \max \omega_k^{\mathrm{meas}}$ places $\delta_0 / 2\pi = 2.07\text{–}2.17\,\mathrm{kHz}$, shifting $g_c^{\mathrm{mf}}$ by `+0.02` to `+0.20 kHz` relative to the `2.0 kHz` target (inside the $\pm 300\,\mathrm{Hz}$ drift band). Published SM Fig. S8 reflects a `+0.5 kHz` frequency offset relative to SM Sec. VI.A (shifting the $t \approx 200\text{–}220\,\mu\mathrm{s}$ edge feature from `+0.29` to `-0.05..-0.16`); our SM Fig. S8 uses the exact SM Sec. VI.A parameters so Fig. 3 and SM Figs. S8–S10 share one Hamiltonian.
    - **Experiment-only panels (`Fig. 3(h, i)`, `SM Fig. S7`):** Published Fig. 3(h, i) and SM Fig. S7 plot experimental ion-trap data without theory curves. `gaussianx` supplies zero-cutoff TD-NGSMPS trajectories for $N = 16$ in Fig. 3(h, i), and symmetric instantaneous ground-state baselines ($\pm 300\,\mathrm{Hz}$ bands) plus the exact unitary $N = 2$ Fock ramp in SM Fig. S7. Experimental data additionally include SPAM errors (~2–3%), motional dephasing (hundreds of $\mu\mathrm{s}$), and non-negative cosine-fit offsets at low $g$.

!!! info "Compute Scale — Exact Published Chain Sizes and Zero-Cutoff Unbounded Phonons (`arXiv:2110.03227`)"
    Every figure runs at the exact published ion counts: calibrated chains $N \in \{2, 4, 6, 10, 14, 16\}$ and uniform chains $N \in \{2, 4, 6, 8, 10, 12, 16, 20, 24\}$. On $N = 16$ dynamics (`Fig. 3(h, i)`), Strang-split moving-frame TD-NGSMPS runs in `66.8 s` ($\chi = 16, g/2\pi = 1\,\mathrm{kHz}$) and `174.5 s` ($\chi = 24, g/2\pi = 6\,\mathrm{kHz}$) on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`). At $g/2\pi = 6\,\mathrm{kHz}$, dressed spin-MPS entropy saturates at `4.32 bits` ($\log_2 24 = 4.585\,\mathrm{bits}$, relative energy drift `3.25%`); comparing $\chi = 16$ vs. $\chi = 24$ yields RMS differences of `0.0032` (edge) and `0.0049` (center) over `0–100 us`, and `0.0251` / `0.0125` over `0–400 us`. All CSV datasets are cached in `benchmarks/rabi_hubbard/`, so `--suite plot` regenerates all 9 figures in `14.7 s`.

---

## arXiv:2110.03227 Fig. 2 — Equilibrium Quantum Phase Transition (Calibrated Chains)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 Fig. 2](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig2.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — Reproduced (NGSMPS + $\mathbb{Z}_2$ projection)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 Fig. 2](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig2.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 Fig. 2):** Quantum phase transition under slow quench. We start from the ground state $|\Psi_0\rangle \equiv |\downarrow, 0\rangle^{\otimes N}$ with the on-site spin–phonon coupling $g = 0$, and then slowly tune up the coupling across the predicted critical point. (a)–(e) Spin–spin correlations $C_{ij} \equiv \langle\sigma_x^i \sigma_x^j\rangle - \langle\sigma_x^i\rangle\langle\sigma_x^j\rangle$ for various ion pairs in an $N = 10$ chain versus the coupling $g$ after slow quench. For small $g$, the correlation remains close to zero apart from small detection errors; once $g$ is tuned across a critical point (indicated by the vertical dashed line as the numerically computed value $g_c \approx 1.03\,g_c^{\mathrm{mf}}$), the spin–spin correlation increases rapidly, which indicates a quantum phase transition. The solid line is the theoretical ground-state value from the DMRG calculation, and the shaded region between the dashed lines represents the theoretical results under a shift of $\pm 300\,\mathrm{Hz}$ in the trap frequency. (f) The nearest-neighbor spin–spin correlation for two central ions in a chain of $2\text{–}16$ ions (dots with error bars representing one standard deviation) and the corresponding theoretical ground-state values from the DMRG calculation (solid lines). Here we normalize the horizontal axis by the mean-field transition point $g_c^{\mathrm{mf}}$, and scale the vertical axis by $N^{2\beta/\nu}$ where $\beta = 1/8$ and $\nu = 1$ are two critical exponents. Theoretically, the rise of the curves becomes sharper near the predicted transition point as $N$ increases. Although this is less clear from the experimental data due to the noise and errors including the violation of adiabaticity and decoherence, the overall tendency between the theoretical and the experimental results still agree with each other for different system sizes (see Supplementary Materials for individual plots of each ion number $N$).

**gaussianx reproduction:** `solve_spin_boson_ngsmps_ground(..., max_bond=24, z2_symmetric=False, multi_start=True)` followed by exact $\mathbb{Z}_2$-even parity projection (`z2_projected_observables`) solves the calibrated $^{171}\mathrm{Yb}^+$ Coulomb chains (`rabi_hubbard_qpt_experiment`, SM Sec. V.C). On $N = 10$ ($g_c^{\mathrm{mf}}/2\pi = 4.754\,\mathrm{kHz}$), all five pairs $d = 1\text{–}5$ stay near zero below $1.03\,g_c^{\mathrm{mf}}$ and rise cleanly into the coherent phase (`0.654, 0.513, 0.403, 0.190, 0.089` at $g/2\pi = 6.0\,\mathrm{kHz}$), bracketed by $\pm 300\,\mathrm{Hz}$ trap-frequency shift bands. On $N \in \{2, 6, 10, 14, 16\}$, the scaled central correlation $|C_{ij} N^{1/4}|$ steepens monotonically with $N$. On $N = 2$, zero-cutoff NGSMPS matches exact `gaussianx.fock` collective ED `(56, 8)` to relative energy error `1.46e-8` ($0.4\,g_c^{\mathrm{mf}}$) through `4.50e-6` ($2.0\,g_c^{\mathrm{mf}}$, where $\bar{n}_0 = 25.06$ and $|C_{01}| = 0.9346$ vs. exact `0.9346`).

</div>
</div>

---

## arXiv:2110.03227 Fig. 3 — Real-Time Spin–Phonon Dynamics ($N = 2, 4, 16$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 Fig. 3](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig3.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Exact Fock &amp; zero-cutoff TD-NGSMPS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 Fig. 3](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 Fig. 3):** Generic spin dynamics. We initialize the system in $|\uparrow, 0\rangle^{\otimes N}$, immediately turn on the RH Hamiltonian to evolve the system and measure $\langle\sigma_z^i(t)\rangle$ of individual spins. (a) Measured data (dots with error bars representing one standard deviation) and theoretical results from numerically integrating the Schrödinger equation (solid lines) for $N = 2$ at $g = 2\pi \times 2\,\mathrm{kHz}$ (red) and $2\pi \times 7\,\mathrm{kHz}$ (blue). The two ions are symmetric and hence only one is plotted. (d), (e) Similar results for $N = 4$ at $g = 2\pi \times 1\,\mathrm{kHz}$ (red) and $2\pi \times 6\,\mathrm{kHz}$ (blue) for an ion on the edge and in the center, respectively. (b), (f) The corresponding evolution of entanglement entropy $S(t)$ for $N = 2$ and $N = 4$ between the left and the right halves of the chain (with both spin and phonon states included) under the two coupling strengths. (c), (g) Corresponding theoretical results for local phonon numbers $\langle a_i^\dagger(t) a_i(t)\rangle$. For $N = 4$ the solid and the dashed lines are for the central and the edge sites, respectively. (h), (i) The measured dynamics for the edge and the central spins of an $N = 16$ chain at $g = 2\pi \times 1\,\mathrm{kHz}$ (red) and $2\pi \times 6\,\mathrm{kHz}$ (blue).

**gaussianx reproduction:** Calibrated dynamics chains (`rabi_hubbard_dynamics_experiment`, SM Sec. VI.A; $\omega_0/2\pi = 2.000\,\mathrm{kHz}$) evolve from $|\uparrow, 0\rangle^{\otimes N}$ over $t \in [0, 400]\,\mu\mathrm{s}$. On $N = 2$ and $N = 4$, exact `gaussianx.fock` matches published panels (a–f) quantitatively: $N = 2$ entanglement peaks at `1.46 bits > N/2`, and $N = 4$ local-basis entanglement reaches `0.366 bits` ($1\,\mathrm{kHz}$, $n_{\mathrm{cut}} = 6$) and `5.13 bits` at $400\,\mu\mathrm{s}$ ($6\,\mathrm{kHz}$, $n_{\mathrm{cut}} = 8$, matching published `~5.1`). Zero-cutoff moving-frame TD-NGSMPS matches exact Fock with $\mathrm{RMS}|\Delta\langle\sigma_z\rangle| = 1.0 \times 10^{-4}$ ($N = 2, 2\,\mathrm{kHz}$), `0.0437` ($N = 2, 7\,\mathrm{kHz}$), `2.0e-4` ($N = 4, 1\,\mathrm{kHz}$), and `0.068` (edge) / `0.106` (center) ($N = 4, 6\,\mathrm{kHz}$), with bosonic purity defect $\le 2.9 \times 10^{-15}$. Panel (g) contrasts the truncated $n_{\mathrm{cut}} = 8$ curve (`1.62–1.69`, matching the published figure) against converged collective Fock `(5, 28, 7, 5)` and TD-NGSMPS (`2.11–2.30` at $300\,\mu\mathrm{s}$). In panels (h, i), zero-cutoff TD-NGSMPS ($\chi = 24$) supplies the missing $N = 16$ theory predictions: at $1\,\mathrm{kHz}$, $\langle\sigma_z^1\rangle \in [0.997, 1.000]$ and $\langle\sigma_z^8\rangle \in [0.951, 1.000]$; at $6\,\mathrm{kHz}$, the central spin depolarizes to `+0.018` by $60\,\mu\mathrm{s}$ and stays in `[0.00, 0.07]`, while the edge spin decays slowly to `0.62–0.67` and total phonons breathe up to `15.64` (dominated by near-resonant modes $k = 5$ at $\bar{n}_5 \le 11.18$ and $k = 6$ at $\bar{n}_6 \le 3.94$).

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S2 — Collective Phonon Mode Calibration ($N = 6$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S2](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS2.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Eq. S3 2nd-order RWA normal modes)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S2](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS2.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S2):** (a) Measured collective mode frequencies in the $x$ direction (blue) and the theoretical values computed from the fitted ion spacings (red dashed lines). This gives us a fitting result of $\Delta z = (5.910, 5.142, 4.983, 5.142, 5.910)\,\mu\mathrm{m}$ for $N = 6$ ions. (b) Fine spectrum of the lowest mode. (c) Fine spectrum of the highest mode.

**gaussianx reproduction:** `calibrated_ion_chain_phonon_matrix` diagonalizes the second-order RWA transverse Coulomb matrix (`SM Eqs. S3–S7`) for the published $N = 6$ spacings $\Delta z = (5.910, 5.142, 4.983, 5.142, 5.910)\,\mu\mathrm{m}$ at center-of-mass frequency $\omega_x/2\pi = 2.47244\,\mathrm{MHz}$. It yields all six theoretical mode positions: `2.35128, 2.38509, 2.41492, 2.43936, 2.45873, 2.47244 MHz`, matching all six red dashed vertical lines in published panel (a). Panels (b) and (c) zoom onto the lowest zigzag mode ($k = 0$) and highest center-of-mass mode ($k = 5$), showing the counter-rotating second-order RWA downshift of `-0.52 kHz` and `-0.64 kHz` relative to first-order RWA (`2.35180` and `2.47308 MHz`). Across the SM Sec. V.C calibrated $N = 6$ QPT chain, computed lab modes match all six measured frequencies within `0.50 kHz` (and within `0.49 kHz` across all 16 modes of the $N = 16$ dynamics chain).

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S5 — Uniform-Chain DMRG/NGSMPS Finite-Size Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S5](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS5.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — Reproduced ($\mathbb{Z}_2$-symmetric NGSMPS, $N = 2\text{–}24$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S5](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS5.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S5):** Numerical results from DMRG for the quantum phase transition. (a) Spin–spin correlation over half a chain $C_{N/4,3N/4} \equiv \langle\sigma_x^{N/4}\sigma_x^{3N/4}\rangle - \langle\sigma_x^{N/4}\rangle\langle\sigma_x^{3N/4}\rangle$ vs. spin–phonon coupling $g$ for 2–30 ions with uniform spacing. We normalize $g$ by the mean-field critical point $g_c^{\mathrm{mf}}$ and scale the correlation by $N^{2\beta/\nu}$. (b) Semi-log plot for (a). We can extract a critical point $g_c \approx 1.03\,g_c^{\mathrm{mf}}$. (c) We further present the horizontal axis as $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$. Curves for different system sizes overlap near the transition point. (d, e) Similar plot as (a, b) using the nearest-neighbor correlation. We extract the same transition point as before.

**gaussianx reproduction:** `solve_spin_boson_ngsmps_ground(..., z2_symmetric=True, max_bond=24)` solves the uniform inverse-cube chain (`rabi_hubbard_uniform_chain`, $t_{ij}/2\pi = 26/|i - j|^3\,\mathrm{kHz}$, $\delta_0/2\pi = 2\,\mathrm{kHz}$, $\omega_0 = \omega_{N/2}$) across nine system sizes $N \in \{2, 4, 6, 8, 10, 12, 16, 20, 24\}$ over $g/g_c^{\mathrm{mf}} \in [0.2, 1.6]$. Scaled central correlations $|C_{\mathrm{center}}|\,N^{1/4}$ cross cleanly at $g_c/g_c^{\mathrm{mf}} \approx 1.038$ (`0.1083–0.1135` across $N = 8\text{–}24$ at `1.04`, matching published `~0.11` at `1.03`), and half-chain correlations $|C_{N/4, 3N/4}|\,N^{1/4}$ collapse onto one master curve vs. $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$ with 2D-Ising exponents $\beta = 1/8, \nu = 1$. On uniform $N = 4$ at $g/g_c^{\mathrm{mf}} = 1.4$ ($\bar{n}_0 = 18.86$), zero-cutoff NGSMPS achieves variational energy `-541.84 rad/ms`, strictly below 24-phonon truncated Fock ED (`-538.15 rad/ms`).

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S6 — Individual System-Size QPT Curves ($N = 2\text{–}16$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S6](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS6.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — Reproduced ($\mathbb{Z}_2$-projected NGSMPS + $\pm 300\,\mathrm{Hz}$ bands)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S6](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS6.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S6):** Individual plots for the experimental data and the corresponding theoretical curves in Fig. 2(f) of the main text. The shaded region between the dashed curves represents a shift of $\pm 300\,\mathrm{Hz}$ in the trap frequency.

**gaussianx reproduction:** For each calibrated chain $N \in \{2, 6, 10, 14, 16\}$ (`rabi_hubbard_qpt_experiment`), we evaluate the nominal ground state and both $\pm 300\,\mathrm{Hz}$ trap-shifted curves (`trap_shift_khz = -0.3, 0.0, +0.3`) at fixed physical coupling $g$ plotted against $g/g_{c,\mathrm{nom}}^{\mathrm{mf}}$. At the top of each published window, nominal $|C_{\mathrm{center}}|\,N^{1/4}$ and its $\pm 300\,\mathrm{Hz}$ bracket equal `0.851 [0.733, 0.948]` ($N = 2$ at `1.4`), `1.220 [1.093, 1.322]` ($N = 6$ at `1.4`), `1.246 [1.032, 1.412]` ($N = 10$ at `1.3`), `0.949 [0.512, 1.268]` ($N = 14$ at `1.16`), and `0.984 [0.527, 1.316]` ($N = 16$ at `1.16`). The transition sharpens steadily with $N$, while removing the paper's $n_{\mathrm{cut}} = 10$ local phonon cutoff lifts the large-$g$ plateau above `0.9`.

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S7 — Forward-and-Reverse Slow-Quench Adiabaticity Test

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S7](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS7.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Instantaneous GS ($\pm 300\,\mathrm{Hz}$) &amp; Exact $N = 2$ Fock Ramp</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S7](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS7.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S7):** We follow the sequence in the main text to slowly tune the spin–phonon coupling to the highest value, and then reverse the sequence to tune it back to zero. The four subplots are the average magnetization $\langle\overline{\sigma_z}\rangle$ for 2, 6, 10, 16 ions, respectively. Initially the ions are prepared in $|\downarrow\rangle^{\otimes N}$ with $\langle\overline{\sigma_z}\rangle = -1$. As the system approaches the critical point, the magnetization increases as the orientations of the spins move away from the $z$ axis to acquire $\sigma_x$-$\sigma_x$ correlations. If the system stays in the instantaneous ground state, the average magnetization will finally go back to $-1$. Deviation can be caused by nonadiabatic excitations to higher levels and decoherence during the slow quench.

**gaussianx reproduction:** Published SM Fig. S7 shows experimental measurements without theory curves. We compute the ideal symmetric instantaneous ground-state magnetization $\langle\overline{\sigma_z}\rangle_{\mathrm{GS}}(g(t))$ (solid blue, with $\pm 300\,\mathrm{Hz}$ trap-drift band) along the exact exponential forward-and-reverse ramp $g(t) = g_{\mathrm{peak}}(1 - e^{-t/\tau})/(1 - e^{-1})$ ($\tau = 1\,\mathrm{ms}$, peak $g_{\mathrm{peak}}/2\pi = 5.40, 5.20, 5.18, 5.06\,\mathrm{kHz}$ for $N = 2, 6, 10, 16$). Peak ground-state magnetizations reach `-0.508` (`-0.430` at `-300 Hz`) for $N = 2$, `-0.985` (`-0.939`) for $N = 6$, `-0.953` (`-0.900`) for $N = 10$, and `-0.993` (`-0.987`) for $N = 16$, returning symmetrically to `-1.000` at $t = 2000\,\mu\mathrm{s}$. On $N = 2$ (panel a), exact time-dependent `gaussianx.fock` Schrödinger integration (`cuts = (48, 8)`, max tail `6.85e-11`) peaks at `-0.454` just past the turnaround (`-0.525` at $1000\,\mu\mathrm{s}$) and returns cleanly to `-1.0000` at $2000\,\mu\mathrm{s}$, directly confirming SM Sec. V.E's conclusion that unitary two-ion dynamics is far more symmetric than the measured dephased trace (`-0.81` at $2000\,\mu\mathrm{s}$).

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S8 — Local Phonon Cutoff Convergence ($N = 4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S8](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS8.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Exact Fock $n_{\mathrm{cut}} = 6, 8, 10$ vs. collective)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S8](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS8.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S8):** Spin dynamics by integrating the Schrödinger equation for $N = 4$ ions with a local phonon cutoff of $n_{\mathrm{cut}} = 6$ (blue), $n_{\mathrm{cut}} = 8$ (red) and $n_{\mathrm{cut}} = 10$ (black). (a) The ion on the edge. (b) The ion in the center.

**gaussianx reproduction:** `exact_rabi_hubbard_fock_dynamics` integrates the SM Sec. VI.A $N = 4$ Hamiltonian at $g/2\pi = 6\,\mathrm{kHz}$ over $t \in [0, 500]\,\mu\mathrm{s}$ at local cutoffs $n_{\mathrm{cut}} = 6$ ($d_b = 7$, $D = 38{,}416$, tail `9.51e-2`), $n_{\mathrm{cut}} = 8$ ($d_b = 9$, $D = 104{,}976$, tail `4.03e-2`), and $n_{\mathrm{cut}} = 10$ ($d_b = 11$, $D = 234{,}256$, tail `2.90e-2`), overlaid against the converged collective-mode Fock reference `(5, 28, 7, 5)` ($D = 78{,}400$, tail `1.20e-3`). All four curves coincide through $t \approx 90\,\mu\mathrm{s}$, then diverge visibly once the near-resonant mode $k = 1$ fills. On the central spin at $t = 200\,\mu\mathrm{s}$, $\langle\sigma_z^2\rangle$ converges monotonically from `+0.117` ($n_{\mathrm{cut}} = 6$) to `+0.181` ($n_{\mathrm{cut}} = 8$) and `+0.258` ($n_{\mathrm{cut}} = 10$) toward the collective reference (`+0.320`), showing why local cutoffs remain unconverged even at $D = 234{,}256$.

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S9 — Collective Phonon Mode Occupations ($N = 4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S9](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS9.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Exact Fock &amp; zero-cutoff TD-NGSMPS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S9](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS9.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S9):** Evolution of phonon numbers in each collective phonon mode by integrating the Schrödinger equation for $N = 4$ ions with a local phonon cutoff of $n_{\mathrm{cut}} = 14$. The blue, orange, green and red curves are for the collective modes in ascending order in their frequencies.

**gaussianx reproduction:** Converged collective-mode exact Fock `(5, 28, 7, 5)` (solid) and zero-cutoff TD-NGSMPS ($\chi = 16$, dashed) plot all four collective phonon numbers $\langle b_k^\dagger b_k(t)\rangle$ in ascending frequency order: $\delta_k/2\pi = (-29.3, -5.1, +15.2, +29.3)\,\mathrm{kHz}$ (blue, orange, green, red). The single near-resonant mode $k = 1$ ($\delta_1/2\pi = -5.06\,\mathrm{kHz}$, period $T \approx 1/|\delta_1| \approx 198\,\mu\mathrm{s}$) dominates the phonon budget, peaking at $\bar{n}_1 = 5.83$ ($100\,\mu\mathrm{s}$) and `8.03` ($300\,\mu\mathrm{s}$) in exact Fock vs. `5.94` and `8.27` in zero-cutoff TD-NGSMPS (compared to published $n_{\mathrm{cut}} = 14$ peaks `~5.9` and `~7.8`). Off-resonant mode $k = 2$ oscillates below `0.73`, while $k = 0, 3$ remain below `0.19`.

</div>
</div>

---

## arXiv:2110.03227 SM Fig. S10 — Holstein–Primakoff Approximation vs. Exact Dynamics ($N = 4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S10](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS10.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figS10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (HP, Exact Fock &amp; TD-NGSMPS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 SM Fig. S10](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS10.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_2110_figS10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S10):** Spin dynamics for the edge (blue) and the central (red) ions at $N = 4$. Solid curves are exact solutions by integrating the Schrödinger equation, while the dashed curves are from the HP approximation. (a) Weak spin–phonon coupling $g = 2\pi \times 1\,\mathrm{kHz}$ (red curves in Fig. 2(d) and 2(e) *[erratum: Fig. 3(d) and 3(e)]* of the main text). (b) Strong spin–phonon coupling $g = 2\pi \times 6\,\mathrm{kHz}$ (blue curves in Fig. 2(d) and 2(e) *[erratum: Fig. 3(d) and 3(e)]* of the main text).

**gaussianx reproduction:** `holstein_primakoff_dynamics` solves the exact $4N \times 4N$ linearized generator (`SM Eqs. S15–S19`, dashed) alongside exact collective Fock (solid) and zero-cutoff TD-NGSMPS (dotted/dash-dot) on calibrated $N = 4$. At weak coupling ($g/2\pi = 1\,\mathrm{kHz}$, panel a), every eigenvalue of $A$ is purely imaginary ($\max\mathrm{Re}\,\lambda = 0$), so HP tracks the full $400\,\mu\mathrm{s}$ oscillation envelope while TD-NGSMPS sits directly on exact Fock ($\mathrm{RMS} \le 2.0 \times 10^{-4}$). At strong coupling ($g/2\pi = 6\,\mathrm{kHz}$, panel b), negative-detuning counter-rotating terms trigger a parametric instability ($\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$ on $N = 4$; `31.04 ms^-1` on $N = 16$), driving HP expectations unphysically below `-1` within `30 us`, while exact spin saturation inside Fock and TD-NGSMPS keeps all spins bounded.

</div>
</div>
