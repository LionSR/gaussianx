# Bosonic qubits in phase space { #fast-simulation-of-bosonic-qubits-via-gaussian-functions-in-phase-space-arxiv210305530 }

<!-- illustration: bosonic-code -->

GaussianX represents a bosonic qubit’s Wigner function as a sum of Gaussians. Gates and measurements update the sum directly, without a photon-number cutoff.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Bourassa et al. (2021) · Method and code</summary>

**Paper:** J. E. Bourassa, N. Quesada, I. Tzitrin, A. Száva, T. Isacsson, J. Izaac, K. K. Sabapathy, G. Dauphinais, and I. Dhand, *Fast simulation of bosonic qubits via Gaussian functions in phase space*, PRX Quantum **2**, 040315 (2021), [arXiv:2103.05530](https://arxiv.org/abs/2103.05530).

**gaussianx modules:** `gaussianx.gaussian.wigner` (`wigner_eval`, `gaussian_cptp_channel`, `squeezed_covariance_blocks`, `pair_overlap_dense`), `gaussianx.models.wigner_vmg` (`fock_wigner_1mode`) · **Benchmark script:** [reproduce_2103_05530.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_boson/reproduce_2103_05530.py)

**Compute:** Single CPU workstation (float64, 2 CPU threads) · 1–3 mode LCG Wigner maps, Gaussian CPTP channels, 2,000-shot Algorithm 1 homodyne rejection sampling, and 50-cutoff Fock comparisons (cached under `data_2103/`; pass `--cluster` for higher-statistics/finer-grid sweeps).

`gaussianx.gaussian.wigner` covers every numerical figure and table in [arXiv:2103.05530](https://arxiv.org/abs/2103.05530). The cache is in `benchmarks/lcgs_boson/data_2103/`.

Finite-energy Gottesman–Kitaev–Preskill (GKP), Schrödinger cat and photon-added Fock states admit exact or controlled expansions with real or complex centers. Gaussian completely positive trace-preserving (CPTP) maps update the weights, means and covariances. Conditional homodyne measurements reweight each peak. Algorithm 1 rejection sampling and teleported non-Clifford gates use the same representation.

</details>

</div>

## Coverage Ledger

### arXiv:2103.05530 (PRX Quantum 2, 040315) — 12 / 12 numerical figures, 1 / 1 numerical table reproduced (6 schematics & 2 analytical formula tables excluded)

| Published item | Type | Status | Benchmark section |
|---|---|---|---|
| Fig. 1 | Circuit schematic (Choi–Jamiołkowski Gaussian CP map) | Schematic (excluded) | — |
| Fig. 2 | Circuit schematic (GKP error-syndrome measurement) | Schematic (excluded) | — |
| Fig. 3 | Algebraic illustration (4-Gaussian cat Wigner decomposition) | Schematic (excluded) | — |
| Fig. 4 | Circuit schematic (single- and many-photon addition heralding) | Schematic (excluded) | — |
| Fig. 5 | Numerical (Fock-state LCG approximation infidelity vs $r$) | Compared | [Figure 5](#figure-5-fock-state-gaussian-approximation-infidelity) |
| Fig. 6 | Circuit schematic (optical GKP $T$-gate teleportation) | Schematic (excluded) | — |
| Fig. 7 | Numerical (two cat states in lossy 50:50 BS, Fock-50 vs LCG) | Compared | [Figure 7](#figure-7-two-cat-states-through-a-lossy-beam-splitter-fock-50-vs-lcg) |
| Fig. 8 | Numerical (20 dB GKP teleported onto 15 dB squeezed state, Fock-50 vs LCG) | Compared | [Figure 8](#figure-8-high-energy-gkp-teleportation-fock-50-vs-lcg) |
| Fig. 9(a–c) | Numerical (Wigner functions: GKP, cat, single-photon Fock) | Compared | [Figure 9](#figure-9-wigner-functions-for-gkp-cat-and-single-photon-fock-states) |
| Fig. 10 | Numerical (2000 homodyne samples via Algorithm 1: cat & GKP) | Compared | [Figure 10](#figure-10-homodyne-measurement-rejection-sampling-for-cat-and-gkp-states) |
| Fig. 11 | Numerical (measurement-based squeezing on vacuum: ideal, avg, single-shot) | Compared | [Figure 11](#figure-11-measurement-based-inline-squeezing-on-vacuum) |
| Fig. 12(a–d) | Numerical (realistic GKP phase-gate Wigner functions) | Compared | [Figure 12](#figure-12-realistic-gkp-phase-gate-wigner-functions) |
| Fig. 13(a, b) | Numerical (GKP phase-gate homodyne marginals along $q \mp p$) | Compared | [Figure 13](#figure-13-gkp-phase-gate-pauli-y-homodyne-marginals) |
| Table I | Numerical (Pauli-$Y$ qubit-0 readout probability along $q-p$ vs $q+p$) | Reproduced (6/6 entries) | [Table I](#table-i-gkp-phase-gate-pauli-y-readout-probabilities) |
| Fig. 14(a–c) | Numerical (GKP-to-CV-cluster teleportation readout contours) | Compared | [Figure 14](#figure-14-gkp-to-cv-cluster-teleportation-readout-statistics) |
| Fig. 15(a–c) | Numerical (GKP magic state & $T$-gate teleportation Wigners) | Compared | [Figure 15](#figure-15-gkp-magic-state-and-t-gate-teleportation-wigner-functions) |
| Fig. 16 | Numerical (ideal-circuit $T$-gate Pauli readout vs magic squeezing) | Compared | [Figure 16](#figure-16-t-gate-pauli-readout-versus-magic-state-squeezing) |
| Fig. 17 | Numerical (lossy optical $T$-gate Pauli readout vs element loss $1-\eta$) | Compared | [Figure 17](#figure-17-lossy-optical-t-gate-teleportation-readout) |
| Fig. 18 (App. G) | Circuit schematics (MB squeezing, phase gate, CZ decomposition) | Schematic (excluded) | — |
| Table II (App. G) | Analytical formula table (average MB-squeezing CPTP maps) | Formula table (excluded) | — |
| Table III (App. G) | Analytical formula table (single-shot MB-squeezing update rules) | Formula table (excluded) | — |

## Table I — GKP Phase-Gate Pauli-$Y$ Readout Probabilities

All six entries of Table I in [arXiv:2103.05530](https://arxiv.org/abs/2103.05530) match the printed percentages to the last digit when $\eta$ is the homodyne detector efficiency in Eq. (66) and Table II.

| Simulation parameters | Published ($q-p$) | gaussianx ($q-p$) | Published ($q+p$) | gaussianx ($q+p$) | Notes |
|---|---:|---:|---:|---:|---|
| $\lvert +i^\epsilon\rangle_{\mathrm{gkp}}$, $\epsilon = 0.1$ | `99.5%` | `99.49%` | `99.5%` | `99.49%` | Exact symmetric finite-energy target |
| $r_{\mathrm{anc}} = 14\text{ dB}$, $\eta = 1.00$ | `99.9%` | `99.89%` | `92.2%` | `92.24%` | $\hat{P}(1)$ shear narrows $q-p$, broadens $q+p$ |
| $r_{\mathrm{anc}} = 6\text{ dB}$, $\eta = 0.95$ | `95.2%` | `95.16%` | `87.2%` | `87.17%` | Printed as $\sqrt{\eta} = 0.95$ (see protocol note below) |

!!! danger "Published Erratum (Homodyne Efficiency Label $\sqrt{\eta}$ vs $\eta$ in Figs. 12–13 & Table I)"
    - **Item:** Figs. 12(c–d), 13(a–b), and Table I row 3 (`r_anc = 6 dB, sqrt(eta) = 0.95`).
    - **Observation:** The printed labels read $\sqrt{\eta} = 0.98$ and $\sqrt{\eta} = 0.95$. However, Eq. (66) and Table II write the average measurement-based squeezing noise matrix directly in terms of detector efficiency $\eta$: $Y_{pp} = \frac{\hbar}{2}\tan^2\theta\,\frac{1-\eta}{\eta}$.
    - **Verification:** Evaluating Eq. (66) at $\eta = 0.95$ gives $95.16\%$ ($q-p$) and $87.17\%$ ($q+p$). These match Table I (`95.2%`, `87.2%`) to every printed digit and match the Fig. 13 peak heights (`0.561` in $q-p$, `0.182` in $q+p$). Setting $\sqrt{\eta} = 0.95$ literally ($\eta = 0.9025$) shifts row 3 to $94.90\%$ ($q-p$) and $82.63\%$ ($q+p$, off by $4.6$ percentage points), and lowers the $q+p$ peak to `0.163`.
    - **Resolution:** Figs. 12, 13, and Table I use $\eta = 1.0, 0.98, 0.95$ with corrected $\eta$ labels. The literal $\eta = 0.9025$ numbers are saved in `data_2103/table1_pgate_readout.json`.

## Figure 5 — Fock-State Gaussian Approximation Infidelity

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 5](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig5.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig5.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 5):** Infidelity between the Gaussian approximation of a Fock state $\hat{\rho}_n$ with Wigner function described in Eq. (64) and an exact Fock state $\lvert n\rangle$ as a function of the squeezing parameter $r$. The fidelity is defined as $F = \langle n \rvert \hat{\rho}_n \lvert n \rangle$.

**gaussianx reproduction & limits:** We use the exact thermal-mixture form $\hat{\rho}_n = \sum_{m=0}^n c_m \hat{\rho}_{\mathrm{th}}(\bar{n}_m)$ with covariance $\Sigma_m = \frac{\hbar}{2}\frac{1+(n-m)r^2}{1-(n-m)r^2} I_2$ for $n = 1, 2, 3$ across 25 log-spaced points $r \in [10^{-2}, 0.5]$ ($r < 1/\sqrt{3} \approx 0.577$). At $r = 10^{-2}$, the infidelity $1 - F$ is $1.000 \times 10^{-4}, 3.000 \times 10^{-4}, 6.477 \times 10^{-4}$ (all above $99.9\%$ fidelity). At $r = 0.5$, it rises to $0.2500, 0.6250, 0.9062$, matching the published curves over all four decades. As a cross-check, `gaussianx.gaussian.wigner.pair_overlap_dense(..., hilbert_schmidt=True)` at $n = 1, r = 0.1$ gives $F = 0.989990$ vs. analytical $1 - r^2 = 0.990000$.

</div>
</div>

## Figure 7 — Two Cat States Through a Lossy Beam-Splitter (Fock-50 vs LCG)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 7](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig7.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared · central peak differs at $\alpha = 4$</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 7](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig7.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 7):** Simulation of two cat states passing through a lossy beam-splitter, with the Wigner function of the first mode displayed for increasing values of $\alpha$. Note the difference in scale between $q$ and $p$. We compare the output of the simulation using the `fock` backend of `Strawberry Fields` with a cutoff of 50 photons (top row), and using a linear combination of Gaussians in the `bosonic` backend (bottom row).

**gaussianx reproduction & limits:** Two even cat states $\lvert 0^\alpha\rangle_{\mathrm{cat}}^{\otimes 2}$ ($\alpha = 2, 4, 6$) interfere on a 50:50 beam-splitter ($\theta = \pi/4, \phi = 0$) with $1\%$ pure loss ($\eta = 0.99$), and mode 2 is traced out. The value $\eta = 0.99$ is fixed uniquely by the published bottom-row origin heights $W(0,0) = 0.2948, 0.2431, 0.1969$ via $W(0,0) = \frac{1}{2\pi}(1 + e^{-4\alpha^2(1-\eta)})$. In the bottom row, `gaussian_cptp_channel` and `wigner_eval` use a fixed 16-component LCG expansion for all $\alpha$. This reproduces every bottom panel including side lobes at $q = \pm 2\sqrt{\eta}\alpha \approx \pm 4, \pm 8, \pm 12\,\sqrt{\hbar}$ and non-negative $p$-fringes of period $\pi/(2\alpha)$. In the top row, an exact $D = 50$ Fock simulation (`fock_wigner_1mode`) matches $\alpha = 2$ ($\operatorname{Tr}\rho_1 = 1.0000$, $W(0,0) = 0.2948$) and collapses to blank white at $\alpha = 6$ ($\langle N\rangle = 72 > 50$, $\operatorname{Tr}\rho_1 = 0.0028$, $W(0,0) = 0.0006$).

</div>
</div>

!!! warning "Reproducibility Protocol — Model Discrepancy (Exact Fock Cutoff $D = 50$ at $\alpha = 4$ in Fig. 7)"
    - **Item:** Fig. 7 top-middle panel ($\alpha = 4$, Fock cutoff $D = 50$).
    - **Observation:** In the published top-middle panel, the $\alpha = 4$ Wigner function collapses to $W(0,0) \approx 0.042$. Its side lobes shift inward to $q \approx \pm 6.6\sqrt{\hbar}$, and its $p$-fringe period widens to $0.462$.
    - **Verification:** For $\lvert 0^{\alpha=4}\rangle_{\mathrm{cat}}^{\otimes 2}$, total photon number $N = n_1 + n_2$ has mean $\langle N \rangle = 32$ and $P(N < 50) = 99.81\%$. Both the beam-splitter ($\hat{N}$-conserving) and pure loss ($\hat{N}$-non-increasing) leave $\{n_1 + n_2 < 50\}$ invariant. Any exact Fock simulation with $D = 50$ per mode must keep $\operatorname{Tr}(\rho_1) = 0.9976$, giving $W(0,0) = 0.2426$ (vs. exact LCG $0.2431$), lobes at $q = \pm 7.95\sqrt{\hbar}$, and $p$-fringe period $0.385$. The published $\alpha = 4$ panel instead matches an effective cutoff $D \approx 27$ ($\operatorname{Tr} = 0.1895$, $W(0,0) = 0.0487$, $q_{\mathrm{lobe}} = 6.70\sqrt{\hbar}$, $\Delta p = 0.460$).
    - **Resolution:** Our Fig. 7 top row plots the exact $D = 50$ Fock truncation. It matches LCG at $\alpha = 2$, retains $99.76\%$ trace at $\alpha = 4$, and fails at $\alpha = 6$ ($\langle N\rangle = 72 > 50$).

## Figure 8 — High-Energy GKP Teleportation (Fock-50 vs LCG)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 8](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig8.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 8](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig8.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 8):** Wigner functions for a $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ state with $\epsilon = 0.01$ (20 dB of per-peak squeezing) teleported onto a 15 dB squeezed state. We entangle the states via a CV $\mathrm{CZ}$ gate and subject them to $1\%$ loss in each mode; next, we measure the mode originally containing the GKP state in the $p$-basis, postselecting on $p = 0$. Top: `fock` backend with cutoff 50 photons; bottom: `bosonic` backend.

**gaussianx reproduction & limits:** We plot the rescaled Wigner density $\pi\hbar W(\sqrt{\pi\hbar}\,\tilde{q}, \sqrt{\pi\hbar}\,\tilde{p})$ (unit pure-state maximum) on the published colorbar range $\pm 0.52$. The LCG solver (`n_max = 30`, `squeezed_covariance_blocks`, `gaussian_cptp_channel`, and exact conditional homodyne update) recovers the teleported $\lvert 0^\epsilon\rangle_{\mathrm{gkp}}$ lattice across $[-5, 5]\sqrt{\pi\hbar}$, with peak height $\pi W(0,0) = 0.5214$ and negative valley $-0.4522$. For the Fock-50 row, we decompose $\mathrm{CZ}(1) = \mathrm{BS}_2(\hat{S}(r)\otimes\hat{S}(r))\mathrm{BS}_1$ with $D = 50$ truncated squeezing and a 1% loss Kraus sum. This reproduces both the radial cutoff oval ($\lvert q\rvert \lesssim 2.2\sqrt{\pi\hbar}$, $\lvert p\rvert \lesssim 3.6\sqrt{\pi\hbar}$) and the spurious ringing fringes outside the central columns.

</div>
</div>

## Figure 9 — Wigner Functions for GKP, Cat, and Single-Photon Fock States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 9](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig9.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 9](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig9.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 9):** Wigner functions for GKP, cat, and Fock states. All figures are produced using linear combinations of Gaussians in phase space, as presented in Section IV. For the GKP state, negative regions correspond directly to Gaussian peaks with negative weights, while for the cat state negativity is produced by the sinusoidal oscillations of complex-valued Gaussian peaks. In the single photon case, negativity is produced by the difference of two zero-mean Gaussians with slightly different covariance matrices.

**gaussianx reproduction & limits:** We evaluate each state directly with `gaussianx.gaussian.wigner.wigner_eval` at $\hbar = 1$ on $[-5, 5]^2$ ($\mathrm{RdBu}$ scale $[-1/\pi, +1/\pi]$). Panel (a) shows $\lvert 0^\epsilon\rangle_{\mathrm{gkp}}$ ($\epsilon = 0.1$, real-weight Eq. 17) with $W(0,0) = +0.31831 = 1/\pi$. Panel (b) shows $\lvert 0^\alpha\rangle_{\mathrm{cat}}$ ($\alpha = 2$, 4-Gaussian complex-center Eq. 27) with coherent lobes at $q = \pm 2\sqrt{2}\approx \pm 2.828$ and $W(0,0) = +0.31831$. Panel (c) shows the single-photon Fock state (2-Gaussian difference Eq. 64, $r = 0.05$) with central negativity $W(0,0) = -0.31672$, within $0.5\%$ of the exact $-1/\pi = -0.31831$.

</div>
</div>

## Figure 10 — Homodyne Measurement Rejection Sampling for Cat and GKP States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 10](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig10.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 10](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig10.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 10):** 2000 homodyne measurement samples in both quadratures for a cat (top row) and a GKP (bottom row) state obtained using Algorithm 1. We compare histograms obtained from finite sampling to the asymptotic distributions, obtained easily from the linear combination of the marginals of each Gaussian function in the Wigner function, as in Eq. (10).

**gaussianx reproduction & limits:** We implement Algorithm 1 for positive-envelope rejection sampling, covering both complex-centered cat terms and negative real-weighted GKP terms. We draw $N = 2000$ independent samples per panel and compare them against exact 1D Gaussian marginals. In the top row ($\lvert 0^\alpha\rangle_{\mathrm{cat}}, \alpha = 2$), the $q$-marginal peaks at $\pm 2\sqrt{2}$ with height $1/(2\sqrt{\pi}) = 0.282$, and the $p$-marginal shows interference fringes with central peak $2/\sqrt{\pi} = 1.128$. In the bottom row ($\lvert 0^\epsilon\rangle_{\mathrm{gkp}}, \epsilon = 0.1$, in units of $\sqrt{\pi\hbar}$), the $q$-marginal peaks only at even integers ($0, \pm 2, \pm 4$, central height $1.998$). The $p$-marginal peaks at all integers ($0, \pm 1, \pm 2, \pm 3$, central height $0.999$).

</div>
</div>

## Figure 11 — Measurement-Based Inline Squeezing on Vacuum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 11](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig11.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig11.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 11](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig11.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 11):** For different levels of target squeezing on vacuum $r_{\mathrm{target}}$, a comparison of the states produced from ideal squeezing (red), the average map from measurement-based squeezing (green), and a single-shot occurrence of measurement-based squeezing (blue). The centre and axis lengths are set by the mean and variances of the output state. We simulate using an ancillary squeezed state of $r = 1.2$ ($\sim 10.5$ dB), and a homodyne detection efficiency of $0.99$.

**gaussianx reproduction & limits:** We compare ideal squeezing (`squeezed_covariance_blocks`), the average CPTP map (Table II, `gaussian_cptp_channel`), and the exact 2-mode symplectic circuit. The circuit applies `BS(arccos e^{-r_target})`, detector loss $\eta = 0.99$, conditional $p$-homodyne measurement, and feedforward $p_M\tan\theta/\sqrt{\eta}$. Each ellipse plots the $1/e$ Wigner contour semi-axes $(\sqrt{2\Sigma_{qq}/\hbar}, \sqrt{2\Sigma_{pp}/\hbar})$. At $r_{\mathrm{target}} = 0.3, 1, 2$, ideal semi-axes are $(0.741, 1.350)$, $(0.368, 2.718)$, and $(0.135, 7.389)$; average semi-axes are $(0.768, 1.353)$, $(0.462, 2.730)$, and $(0.328, 7.426)$. Single-shot semi-axes narrow in $p$ to $(0.768, 1.304)$, $(0.462, 2.168)$, and $(0.328, 3.054)$ while shifting randomly along $p$ ($\mu_p = -0.151, +0.740, +4.974$ for seed 16). Exact conditional matrix updates obey the law of total variance $\Sigma_{pp,\mathrm{ss}} + \operatorname{Var}(\mu_p) = \Sigma_{pp,\mathrm{avg}}$ to $\le 1.8 \times 10^{-14}$ for all three $r_{\mathrm{target}}$. Printed Table III and Eq. (G12) have a sign typo in the second mean-update term. That typo breaks total variance unless the update is derived directly from the symplectic beam-splitter block $\Sigma_{AB}$.

</div>
</div>

## Figure 12 — Realistic GKP Phase-Gate Wigner Functions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 12](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig12.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig12.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 12](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig12.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig12.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 12):** (a) Wigner function for $\lvert +i^\epsilon\rangle_{\mathrm{gkp}}$ simulated directly with $\epsilon = 0.1$ (10 dB). We compare this to a method for ideally preparing the same state by generating $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ with $\epsilon = 0.1$, then applying a GKP phase gate $\hat{P} = e^{i\hbar\hat{q}^2/2}$ via measurement-based squeezing with various levels of ancillary squeezing and ancilla detector efficiency labeled in (b)–(d).

**gaussianx reproduction & limits:** We apply the optical quadratic phase gate $\hat{P}(1) = \hat{R}(\theta)\hat{S}(r e^{i\phi})$ ($\theta = \arctan\frac{1}{2}$, $\phi = -\frac{\pi}{2}-\theta$, $r = \operatorname{arccosh}\sqrt{5/4}$) to $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ ($\epsilon = 0.1$). Squeezing uses the average measurement-based CPTP map (`gaussian_cptp_channel`) at $(r_{\mathrm{anc}}, \eta) = (14\text{ dB}, 1.0)$, $(10\text{ dB}, 0.98)$, and $(6\text{ dB}, 0.95)$. Wigner functions are evaluated with `wigner_eval` on $[-4, 4]^2\sqrt{\pi\hbar}$ ($\mathrm{RdBu}$, $[-1/\pi, +1/\pi]$). Panel (a) reproduces the isotropic direct state (positive peaks along $q = p$, negative along $q = -p$). Panel (b) reproduces the $+45^\circ$ envelope and per-peak shear, and panels (c)–(d) capture the asymmetric peak broadening and decay.

</div>
</div>

## Figure 13 — GKP Phase-Gate Pauli-$Y$ Homodyne Marginals

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 13](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig13.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig13.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 13](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig13.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig13.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 13):** The marginal distribution for a homodyne measurement along (a) $\frac{q-p}{\sqrt{2}}$ and (b) $\frac{q+p}{\sqrt{2}}$, each followed by a rescaling of the results by $\sqrt{2}$. Binning the result to the nearest $n\sqrt{\pi}$ and taking the parity of (a) $n$ or (b) $n+1$ effects a GKP qubit $Y$ measurement. We present the marginals for Wigner functions (a), (b), and (d) from Fig. 12.

**gaussianx reproduction & limits:** We compute exact 1D Gaussian projections along $\mathbf{v}_\mp = (1, \mp 1)$ for states (a), (b), and (d) of Fig. 12. Along $q - p$ (top), shearing narrows the peaks and raises the central peak from `0.5642` (direct $\lvert +i^\epsilon\rangle$) to `0.9307` ($14\text{ dB}, \eta = 1.0$) and `0.5609` ($6\text{ dB}, \eta = 0.95$). Along $q + p$ (bottom), shearing broadens the peaks at odd integer multiples of $\sqrt{\pi\hbar}$, lowering the peak from `0.4822` (direct) to `0.2112` ($14\text{ dB}$) and `0.1818` ($6\text{ dB}$). Integrating the exact Fourier-convolved bin probabilities compares all six percentages in [Table I](#table-i-gkp-phase-gate-pauli-y-readout-probabilities).

</div>
</div>

## Figure 14 — GKP-to-CV-Cluster Teleportation Readout Statistics

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 14](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig14.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig14.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 14](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig14.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig14.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 14):** Teleportation of $\lvert 0^\epsilon\rangle_{\mathrm{gkp}}$ onto a $p$-squeezed state. Ideally, the teleported state should be $\lvert +\rangle_{\mathrm{gkp}}$, with Pauli $X$ ($Z$) measurement yielding a qubit 0 outcome with $100\%$ ($50\%$) probability. We simulate the noisy teleportation circuit 500 times. In (a) and (b), we plot the mean and $\log_{10}$ standard deviation for the probability of a Pauli $X$ measurement yielding 0 as a function of circuit loss and squeezing; in (c), we plot the $\log_{10}$ standard deviation for Pauli $Z$ yielding 0.

**gaussianx reproduction & limits:** We scan a $15 \times 15$ grid of loss $(1-\eta) \in [0.001, 0.10]$ and ancilla squeezing $6\text{–}15\text{ dB}$ with 500 Algorithm 1 homodyne shots per point (`1.62 s` total). The simulation uses an `n_max = 18` GKP lattice, detector efficiency $\eta_{\mathrm{det}} = 0.99$, feedforward $q_1 \mapsto q_1 - p_0$, and exact vectorized Fourier-convolved GKP binning. The realistic optical $\mathrm{CZ}(1)$ gate includes loss $\eta$ after state preparation and after all four beam-splitters. In panel (a), mean $P(X=0)$ spans `0.9985` ($15\text{ dB}, 0.1\%$ loss), `0.9492` ($6\text{ dB}, 0.1\%$ loss), `0.7708` ($15\text{ dB}, 10\%$ loss), and `0.7370` ($6\text{ dB}, 10\%$ loss). Above $10\text{ dB}$, loss dominates. In panel (b), $\log_{10}\operatorname{std}[P(X=0)]$ spans `-10.28` ($15\text{ dB}, 0.1\%$ loss), `-3.94` ($6\text{ dB}, 0.1\%$ loss), and `-4.82` ($6\text{ dB}, 10\%$ loss). The larger cutoff $n_{\max} = 18$ removes the small high-loss floor near `-8.5` in the upper-right corner of the published panel (b). In panel (c), $\log_{10}\operatorname{std}[P(Z=0)]$ spans `-2.76` ($15\text{ dB}, 0.1\%$ loss), `-1.19` ($6\text{ dB}, 0.1\%$ loss), `-2.28` ($15\text{ dB}, 10\%$ loss), and `-1.14` ($6\text{ dB}, 10\%$ loss). Squeezing dominates Pauli-$Z$ shot-to-shot bias.

</div>
</div>

## Figure 15 — GKP Magic State and $T$-Gate Teleportation Wigner Functions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 15</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 15](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig15.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig15.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 15](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig15.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig15.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 15):** (a) Wigner function for a GKP magic state $\lvert M^\epsilon\rangle_{\mathrm{gkp}} = \hat{E}(\epsilon)[\frac{1}{\sqrt{2}}(e^{-i\pi/8}\lvert 0\rangle_{\mathrm{gkp}} + e^{i\pi/8}\lvert 1\rangle_{\mathrm{gkp}})]$ with $\epsilon = 0.1$ (10 dB). (b) Wigner function for $T$-gate teleportation applied to $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ with $\epsilon = 0.1$ (10 dB) using the circuit from Fig. 6 and postselecting on an outcome that does not require the feedforward phase gate. (c) Output from the same circuit postselecting on an outcome that does require the feedforward phase gate.

**gaussianx reproduction & limits:** We plot the rescaled Wigner density $\pi\hbar W(\sqrt{\pi\hbar}\,\tilde{q}, \sqrt{\pi\hbar}\,\tilde{p})$ (`RdBu`, $[-1, +1]$) using `wigner_eval`, lossless peak merging, and ideal $\hat{H} = \hat{R}(\pi/2)$, $\mathrm{CZ}(1)$, and feedforward $\hat{P}(1)$ gates. In (a), direct $\lvert M^\epsilon\rangle_{\mathrm{gkp}}$ ($\theta = \pi/2, \phi = -\pi/4$ in Eq. 15) reaches $\pi W(0,0) = 1.0000$, with positive peaks at $(\pm\frac{1}{2}, \pm\frac{1}{2})\sqrt{\pi\hbar}$ and negative peaks at $(\pm\frac{1}{2}, \mp\frac{1}{2})\sqrt{\pi\hbar}$. In (b), postselecting $p_1 = 0$ ($n = 0$, no feedforward) keeps every logical peak sign ($\pi W(0,0) = 1.0000$). Noise from the finite-energy magic resource passes through $\mathrm{CZ}$ and stretches every peak along $p$. In (c), postselecting $p_1 = \sqrt{\pi\hbar}$ ($n = 1$) and applying $\hat{P}(1)$ restores all logical peak signs while shearing both the envelope and each peak along $q = p$ ($\pi W(0,0) = 0.8548$).

</div>
</div>

## Figure 16 — $T$-Gate Pauli Readout Versus Magic-State Squeezing

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 16</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 16](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig16.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig16.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 16](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig16.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig16.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 16):** Mean probability of obtaining a qubit 0 outcome from different Pauli operator measurements after applying a $T$ gate to $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ with $\epsilon = 0.1$ (10 dB). We vary the per-peak squeezing of the GKP magic resource state and see how well the qubit readout matches the ideal readout values for the Pauli operators (dashed lines).

**gaussianx reproduction & limits:** We run 500 Algorithm 1 homodyne teleportation shots at each magic-state squeezing level ($4\text{–}13\text{ dB}$, $\epsilon_M = 10^{-\mathrm{dB}/10}$; `2.77 s` total). The code uses lossless 3D $(q_0, p_0, p_1)$ peak compression and exact vectorized Fourier-convolved Pauli readout. Every mean and $\pm 1\sigma$ error bar matches the published plot. At $4\text{ dB}$, $X = 0.771 \pm 0.091$, $Z = 0.499 \pm 0.136$, $Y(q-p) = 0.216 \pm 0.088$, and $Y(q+p) = 0.269 \pm 0.055$. By $11\text{ dB}$, $X = 0.845 \pm 0.015$ (ideal $\cos^2\frac{\pi}{8} = 0.8536$) and $Z = 0.500 \pm 0.009$ (ideal $0.500$). Feedforward $\hat{P}(1)$ shearing keeps $Y(q-p) = 0.155 \pm 0.014$ (within $0.9\%$ of $\sin^2\frac{\pi}{8} = 0.1464$), well ahead of $Y(q+p) = 0.191 \pm 0.056$.

</div>
</div>

!!! danger "Published Erratum (Pauli-$Y$ Binning Parity in Figs. 16 & 17 vs Figs. 13 & 15)"
    - **Item:** Pauli-$Y$ curves $Y(q-p)$ and $Y(q+p)$ and the ideal dashed line $\sin^2(\pi/8)$ in Figs. 16 and 17.
    - **Observation:** Consider the magic state $\lvert M\rangle = \frac{1}{\sqrt{2}}(e^{-i\pi/8}\lvert 0\rangle + e^{i\pi/8}\lvert 1\rangle) = e^{-i\pi/8}\frac{1}{\sqrt{2}}(\lvert 0\rangle + e^{i\pi/4}\lvert 1\rangle)$ teleported onto $\lvert +\rangle$ with feedforward $\hat{P}(+1)$. In Fig. 15(a–c), $(+\frac{1}{2}, +\frac{1}{2})\sqrt{\pi\hbar}$ is positive and $(+\frac{1}{2}, -\frac{1}{2})\sqrt{\pi\hbar}$ is negative, matching $\lvert +i\rangle$ in Fig. 12(a). Thus both $\langle X\rangle = +1/\sqrt{2}$ and $\langle Y\rangle = +1/\sqrt{2}$ have ideal $+1$-eigenstate probability $\cos^2(\pi/8) \approx 0.8536$.
    - **Verification:** Under the Fig. 13 / Table I Pauli-$Y$ rule (even $n$ on $q-p$, odd $n$ on $q+p$), $P(Y=+1)$ converges to $\cos^2(\pi/8) \approx 0.8536$ right on top of the $X$ curve. The complementary parity $P(Y=-1) = 1 - P(Y=+1)$ (odd $n$ on $q-p$, even $n$ on $q+p$) converges to $\sin^2(\pi/8) \approx 0.1464$. It matches every mean and error bar of published Figs. 16 and 17 within $\lesssim 0.005$ while keeping the $q-p$ readout advantage over $q+p$.
    - **Resolution:** Our Figs. 16 and 17 use the complementary Pauli-$Y$ parity to match the published $\sin^2(\pi/8)$ convention. We note this parity swap relative to Table I and Fig. 13.

## Figure 17 — Lossy Optical $T$-Gate Teleportation Readout

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2103.05530 Fig. 17</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2103.05530 Fig. 17](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig17.webp)](../../assets/benchmarks/bourassa_2021_bosonic/orig_2103_fig17.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 17](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig17.webp)](../../assets/benchmarks/bourassa_2021_bosonic/repro_2103_fig17.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2103.05530 Fig. 17):** Mean probability of obtaining a qubit 0 outcome from different Pauli operator measurements after applying a $T$ gate to $\lvert +^\epsilon\rangle_{\mathrm{gkp}}$ with $\epsilon = 0.1$ (10 dB) using imperfect optical elements (Figs. 6 and 18). We fix the ancillary magic state to $\epsilon = 0.1$, employ $12\text{ dB}$ squeezed states for measurement-based squeezing, set homodyne efficiency to $99\%$, and vary loss $1-\eta$ applied after each of the five states are initialized and after each of the five beam-splitters.

**gaussianx reproduction & limits:** We run 500 Algorithm 1 homodyne shots at each element loss $1-\eta \in \{0, 0.005, 0.01, 0.02, 0.05, 0.10\}$ (`0.44 s` total). The circuit uses the full 5-beam-splitter realistic optical $\mathrm{CZ}(1)$ and feedforward $\hat{P}(1)$ CPTP maps. Parameters are $12\text{ dB}$ squeezed ancillas, $\eta_{\mathrm{det}} = 0.99$, and the balanced 4-BS data-mode loss path of Section VII.B.4. Every curve and $\pm 1\sigma$ error bar matches published Fig. 17 across the full loss range. At $1-\eta = 0$, $X = 0.831 \pm 0.030$, $Y(q-p) = 0.170 \pm 0.025$, and $Y(q+p) = 0.222 \pm 0.056$. At $1-\eta = 0.02$, $X = 0.777 \pm 0.061$, $Y(q-p) = 0.235 \pm 0.054$, and $Y(q+p) = 0.308 \pm 0.074$. At $1-\eta = 0.05$, $X = 0.671 \pm 0.071$, $Y(q-p) = 0.342 \pm 0.060$, and $Y(q+p) = 0.421 \pm 0.057$. At $1-\eta = 0.10$, all four Pauli readouts approach the $0.5$ noise floor: $X = 0.567 \pm 0.041$, $Z = 0.502 \pm 0.029$, $Y(q-p) = 0.446 \pm 0.032$, and $Y(q+p) = 0.486 \pm 0.017$.

</div>
</div>
