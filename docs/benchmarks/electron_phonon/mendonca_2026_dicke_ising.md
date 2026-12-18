# Light and spin order in Dicke–Ising models { #dicke-and-dickeising-models-via-non-gaussian-dmrg-arxiv260717934 }

<!-- illustration: dicke -->

With no direct interaction between spins, GaussianX treats them as one collective spin. When neighboring spins interact, a matrix product state tracks correlations along the ring.

<div class="bench-meta" markdown="1">
<span class="scope">Partial timing</span> The calculations use the published chain sizes, up to 100 spins. In Fig. 5(c) each timing bar averages 3 runs here and 500 in the paper. The hardware and software also differ.

<details markdown="1">
<summary>Mendonça, Wang & Jachymski (2026) · Method and code</summary>

**Paper:** J. P. Mendonça, Y. Wang, and K. Jachymski, *Variational non-gaussian approach to interacting spin-boson models*, [arXiv:2607.17934](https://arxiv.org/abs/2607.17934) (2026).

The spins couple to one light mode. The Ising coupling $J$ acts between neighbors on the ring.

$$
H_{\mathrm{DI}} = \omega\, a^\dagger a + \varepsilon \sum_{j=1}^N s_j^z + \frac{2g}{\sqrt{N}} \sum_{j=1}^N s_j^x (a + a^\dagger) - 4J \sum_{\langle i,j\rangle} s_i^z s_j^z,
$$

with $\omega = \varepsilon = 1$. The pure-JAX module `gaussianx.models.dicke_ising` computes mean-field and perturbative phase boundaries, optimizes the bosonic parameters $(\lambda, \xi)$ with compiled `minimizers.lbfgs`, and solves the symmetric-$S$ Dicke problem up to $N = 100$. Small-$N$ checks use `gaussianx.fock`. The optional `[tn]` adapter `gaussianx.tn.dicke_ising` supplies real `float64` FSA MPOs and $O(N \chi^3)$ `quimb` DMRG2 solvers.

**gaussianx modules:** `gaussianx.models.dicke_ising`, `gaussianx.tn.dicke_ising` (optional `[tn]`), `gaussianx.minimizers.lbfgs`, `gaussianx.group.su2`, `gaussianx.fock` · **Benchmark script:** [reproduce_2607_17934.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/dicke_ising/reproduce_2607_17934.py)

**Compute:** Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, 8 parallel workers for multi-$N$ sweeps), `3,229.9 s` total (`3,222.5 s` compute across all 5 cached stages at full published $N = 10\text{–}100$ + `7.5 s` plotting and WebP export).

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 (`fig:method`, `method.jpg`) | Schematic flowchart of the self-consistent variational optimization loop | Schematic (excluded) |
    | Fig. 2 (`fig:dicke`) | Pure Dicke model ($J = 0$, $N = 10\text{–}100$, $g \in [0.2, 0.8]$): $E_0 / N$, $\langle n \rangle / N$, and $\lvert\langle m_z \rangle\rvert$ | Reproduced (1-to-1; erratum flagged on App. A Eq. A2) |
    | Fig. 3 (`fig:DI_diagram`) | Dicke–Ising Gaussian-limit phase diagram (with AFM-SP coexistence inset) and $N = 100$ cuts at $J = 0.4, 0.8, -0.8, -0.3$ | Reproduced (1-to-1) |
    | Fig. 4 (`fig:accuracy`) | NGS-DMRG accuracy at $J = -0.8$ ($N = 10\text{–}100$): per-spin energy error vs. $g$, algebraic $1/N$ decay, and $\langle n \rangle / N$ | Reproduced (1-to-1) |
    | Fig. 5 (`fig:cost`) | Computational cost at $J = -0.8$: max bond dimension $\chi$, exponential outer-loop convergence, and $N = 100$ runtime | <span class="scope">Partial · Fig. 5(c)</span> 3 runs vs 500 |
    | Fig. 6 (`fig:appx_dmrg`) | Reference spin–boson DMRG Fock truncation convergence ($N = 40, J = 0.8$, $n_{\max} = 40\text{–}160$) | Reproduced (1-to-1) |
    | Fig. 7 (`fig:app_costacc_1`) | Expanded max bond dimension $\chi$ vs. $g$ across $J = 0.4, 0.8, -0.3, -0.8$ ($N = 10\text{–}100$) | Reproduced (1-to-1) |
    | Fig. 8 (`fig:app_costacc_2`) | Expanded per-spin energy error vs. $N$ across $J = 0.4, 0.8, -0.3, -0.8$ | Reproduced (1-to-1) |

??? warning "Two differences from the printed equations and panel references"
    - **Appendix A Eq. (A2) (`mft_n`) missing factor of 2:** Eq. (A2) prints the mean-field photon density in the superradiant phase as $\langle n \rangle / N = \frac{1}{2\omega^2}(g^2 - g_c^4/g^2)$, which gives `0.27117` at $g = 0.8, \omega = \varepsilon = 1$. Evaluating Eqs. (11)–(12) and (C3) directly with $\Delta_x^* = -(g'/\omega)\langle S^x \rangle$ gives $\langle n \rangle / N = \frac{1}{\omega^2}(g^2 - g_c^4/g^2) = 0.54234375$ at $g = 0.8$ — matching both our self-consistent GS solver and the authors' own published Fig. 2(b) (`~0.542`). `gaussianx.models.dicke_ising.dicke_mft_observables` implements the exact prefactor $1/\omega^2$.
    - **Fig. 2 panel references and Eq. (2) zero-point energy drift:** Sec. IV.A.2 refers to `Fig. 2(b)` for the energy curves and `Fig. 2(c)` for the order parameters, whereas Fig. 2 contains two panels: `(a)` ($E_0 / N$) and `(b)` ($\langle n \rangle / N$ and $\lvert\langle m_z \rangle\rvert$). Similarly, Eq. (2) writes $\omega(a^\dagger a + 1/2)$, whereas Eq. (1), Eqs. (12) and (15), Eq. (A4), and all numerical plots drop the constant $+\omega / 2$ offset (giving $E_0 / N = -0.500$ at $g = 0.2$ for every $N = 10\text{–}100$, rather than $-0.5 + 0.5/N$).

??? info "Energy errors, initial states and operator conventions"
    - **Per-spin energy error in Figs. 4 and 8:** The published captions write $\lvert E_0 - E_0^{\mathrm{ref}} \rvert$, where $E_0$ denotes the energy *per spin* ($E_0 / N$). Plotting $\lvert E_0 - E_0^{\mathrm{ref}} \rvert / N$ reproduces published Figs. 4 and 8 across all four $J$ regimes and all seven sizes $N = 10\text{–}100$ (`N = 10` at $J = -0.8$: `1.59e-3` at $g = 0.7$, `8.63e-3` max, `4.27e-4` at $g = 0.9$; `N = 100`: `1.38e-4` at $g = 0.7$, `2.72e-4` max, `2.01e-5` at $g = 0.9$).
    - **Dressed Ising rotation & exact real FSA MPOs:** Rotating $-4J\sum_{\langle i,j\rangle} s_i^z s_j^z$ by $U_\lambda = \exp(i\frac{g'}{\omega}\lambda S^x p)$ produces a purely real effective spin Hamiltonian containing $-J\frac{1+\alpha_1^4}{2}\sigma_i^z\sigma_j^z - J\frac{1-\alpha_1^4}{2}\sigma_i^y\sigma_j^y$ alongside infinite-range $\frac{2g^2}{N\omega}(\lambda^2 - 2\lambda)\sum_{i<j}\sigma_i^x\sigma_j^x$ (with $\alpha_1 = \exp(-\frac{2\lambda^2 g^2}{N\omega^2}e^{-2\xi})$). `gaussianx.tn.dicke_ising` compiles both $H_{\mathrm{eff}}$ ($D_{\mathrm{MPO}} \le 7$) and the explicit spin–boson reference Hamiltonian ($D_{\mathrm{MPO}} \le 5$) directly into exact real `float64` finite-state-automaton MPOs and evaluates all 7 spin moments in one $O(N \chi^3)$ canonical sweep.
    - **Symmetry breaking and Fig. 5(c) runtime:** Across first-order transitions we run bidirectional warm-started sweeps (from normal AFM/FM and superradiant coherent seeds) and keep the strictly lower energy, eliminating hysteresis. Collapsing into one symmetry-broken superradiant well avoids the factor-of-2 cat-state bond-dimension doubling present in $\mathbb{Z}_2$-symmetric random-init `ITensors.jl` Reference DMRG runs. Consequently, while NGS-DMRG still requires strictly smaller $\chi$ than Reference DMRG everywhere (Figs. 5a and 7), our exact 5-bond real FSA Reference DMRG in `quimb` runs slightly faster than outer-loop NGS-DMRG at $N = 100, J = -0.8$ (`3.8–6.8 s` vs. `5.1–13.9 s`, compared to `160–400 s` vs. `45–90 s` in `ITensors.jl` on PLGrid Helios).
    - **Quadrature convention:** The paper uses unit-commutator quadratures $[x_{\mathrm{pap}}, p_{\mathrm{pap}}] = i$; `gaussianx` (`NOTATION.md`) uses $[x_{\mathrm{gx}}, p_{\mathrm{gx}}] = 2i$, so $x_{\mathrm{gx}} = \sqrt{2} x_{\mathrm{pap}}$, $p_{\mathrm{gx}} = \sqrt{2} p_{\mathrm{pap}}$, and $\Gamma_{\mathrm{gx}} = 2 \Gamma_{\mathrm{pap}} = \mathrm{diag}(e^{2\xi}, e^{-2\xi})$.

??? info "Timing protocol and hardware for Fig. 5(c)"
    Every physics figure (Figs. 2, 3, 4, 5a–b, 6, 7, 8) runs at the full published chain lengths $N \in \{10, 20, 30, 40, 60, 80, 100\}$ with verified Fock truncation tails $\le 7.53 \times 10^{-9}$. For the Fig. 5(c) wall-time bars at $N = 100, J = -0.8$, published bars average 500 random realizations on 24-core PLGrid Helios nodes (`ITensors.jl`), while our bars average 3 independent random realizations per $g$ on Apple M1 Ultra (`quimb`, `OMP_NUM_THREADS=2`, `n_max = 350`, `cutoff = 1e-8`, `tol = 1e-8`, `min_sweeps = 5` `"RL"` = 10 half-sweeps).

---

## Fig. 2 — Pure Dicke Model ($J = 0$, $N = 10\text{–}100$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig2.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (GS, NGS &amp; Exact symmetric-S / DMRG)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2 Pure Dicke](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig2.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 2):** Dicke model observables for the three solvers and various $N$. (a) Average energy, (b) photon number per spin and absolute magnetization as a function of $g$. Marker sizes scale proportionally with the $N$. For reference DMRG, we fix $n_{\max} = 40, 40, 60, 60, 80, 100$, and $140$ for $N = 10, 20, 30, 40, 60, 80$, and $100$, respectively.

**gaussianx reproduction:** Exploits total-spin conservation $S = N/2$ ($\dim = N + 1$) via `exact_dicke_spin_solver` and `solve_dicke_exact` across all 7 sizes and exact published cutoffs (`max_tail = 1.41e-11`), cross-checked at $N = 10, g = 0.6$ against full-chain `quimb` DMRG2 (`8.68e-14` NGS diff, `1.55e-11` Ref diff). Strictly obeys $E_{\mathrm{exact}} \le E_{\mathrm{NGS}} \le E_{\mathrm{GS}}$ everywhere (`max_var_violation = -1.58e-12`). At $g = 0.8$, GS gives $E_0 / N = -0.737656$, $\langle n \rangle / N = 0.542344$ (confirming the $1/\omega^2$ prefactor vs. App. A Eq. A2's $1/(2\omega^2)$ typo), and $\lvert m_z \rvert = 0.195313$; at $N = 100$, $\max\lvert E_{\mathrm{NGS}} - E_{\mathrm{exact}}\rvert / N = 8.98 \times 10^{-5}$.

</div>
</div>

---

## Fig. 3 — Dicke–Ising Phase Diagram and $N = 100$ Observable Cuts

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig3.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Phase Diagram &amp; N = 100 Cuts)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3 Dicke-Ising Phase Diagram](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig3.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 3):** Dicke-Ising model phase diagram and observables. (a) Phase diagram in the Gaussian limit as a function of the spin-spin interaction $J$ and spin-photon coupling $g$, depicting first- and second-order phase boundaries alongside a tricritical point. The mapped regions include the normal phases (AFM/FM-NP), the superradiant phase (PM-SP), and a coexistence phase (AFM-SP) detailed in the inset. (b)-(e) System observables evaluated along vertical cuts at fixed $N=100$ for representative $J$ values, indicated by triangles in (a). The panels correspond to (b) $J=0.4$, (c) $J=0.8$, (d) $J=-0.8$, and (e) $J=-0.3$. Results from the three solvers are shown for comparison in each panel. Reference DMRG data is obtained with a maximum photon number $n_{\max}=350$.

**gaussianx reproduction:** Reparametrizing the Gaussian limit via $h_x = g'\Delta_x/2$ reduces the 2D $(J, g)$ minimization to exact 1D optimization $\min_{h_x} [\frac{\omega}{4g^2} h_x^2 + e_{\mathrm{spin}}(h_x; J)]$ (`gaussian_effective_energy_curve` with even-symmetric $u = h_x^2$ spline over `solve_ising_mixed_field_dmrg`). Recovers the exact continuous FM boundary $g_c(J) = \sqrt{1/4 + J}$ up to the tricritical point $(J_{\mathrm{tri}}, g_{\mathrm{tri}}) = (0.5, \sqrt{3}/2 = 0.8660)$, the first-order FM boundary ($g_c(0.8) = 1.0213$, $g_c(1.0) = 1.1096$), the direct first-order AFM boundary ($g_c(-0.8) = 0.7910$, $g_c(-1.0) = 0.8957$), and the narrow 1D AFM-SP coexistence sliver in the inset ($J = -0.30$: $g \in [0.3028, 0.3278]$, pinching off near $J = -0.38, g = 0.462$). Panels (b)–(e) show full $N = 100$ GS, NGS-DMRG, and Reference DMRG cuts in close agreement across all four transitions.

</div>
</div>

---

## Fig. 4 — Quantitative Accuracy of NGS-DMRG ($J = -0.8$, $N = 10\text{–}100$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig4.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (J = -0.8 Accuracy &amp; 1/N Scaling)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4 Accuracy](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig4.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 4):** Accuracy of the NGS-DMRG approach for the Dicke-Ising model for $J=-0.8$ and various $N$. (a) Ground-state energy error relative to the reference DMRG solution as a function of the spin-photon coupling $g$. (b) Energy error evaluated at selected coupling strengths as a function of $N$. (c) Photon number per spin $\langle n \rangle/N$ versus $g$ for both NGS-DMRG (circles) and reference DMRG (squares). Marker sizes scale proportionally with the $N$. For the reference DMRG baseline, the photon cutoff $n_{\max}$ is chosen according to the number of atoms as $n_{\max} = 30, 60, 80, 160, 160, 300,$ and $350$ for $N = 10, 20, 30, 40, 60, 80,$ and $100$, respectively.

**gaussianx reproduction:** Matches every curve quantitatively across $N = 10\text{–}100$ (`max_tail = 1.02e-10`). Per-spin errors $\lvert E_0 - E_0^{\mathrm{ref}} \rvert / N$ peak just below the first-order transition ($g_c \approx 0.791$) and drop cleanly as $1/N$: from `8.63e-3` (max), `1.59e-3` ($g = 0.7$), and `4.27e-4` ($g = 0.9$) at $N = 10$ down to `2.72e-4` (max), `1.38e-4` ($g = 0.7$), and `2.01e-5` ($g = 0.9$) at $N = 100$. Panel (c) reproduces both the finite-size rounding for $N = 10, 20$ and the sharp $N = 100$ photon jump to $\langle n \rangle / N \approx 0.467$ across $g_c$.

</div>
</div>

---

## Fig. 5 — Computational Cost: Bond Dimension, Convergence, and Runtime ($J = -0.8$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig5.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · timing in Fig. 5(c)</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5 Cost](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig5.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 5):** Computational cost comparison for the Dicke-Ising model for $J=-0.8$. (a) Maximum MPS bond dimension $\chi$ as a function of $g$ for the NGS-DMRG (circles) and reference DMRG (squares) across distinct $N$. Marker sizes scale proportionally with $N$. (b) Energy difference per iteration step $i$ demonstrating exponentially fast convergence of the self-consistent NGS loop for $N=100$ and selected values of $g$. (c) Total execution runtime comparing the NGS-DMRG and reference DMRG solvers for $N=100$ and selected values of $g$. For the reference DMRG baseline, the photon cutoff $n_{\max}$ is chosen according to the number of atoms as $n_{\max} = 30, 60, 80, 160, 160, 300,$ and $350$ for $N = 10, 20, 30, 40, 60, 80,$ and $100$, respectively. 500 realizations were employed to minimize initialization biases in NGS runtime.

**gaussianx reproduction:** (a) NGS-DMRG keeps $\chi \le 25$ across all $N = 10\text{–}100$ ($\chi = 4\text{–}17$ at $N = 100$), strictly below Reference DMRG ($\chi \le 104$ peaking at $g_c$). (b) Outer-loop energy differences $\lvert E_i - E_{i+1} \rvert$ decay exponentially to `< 1e-8` in `6` steps ($g = 0.9$), `8` steps ($g = 0.8$), and `11` steps ($g = 0.7$). (c) On Apple M1 Ultra (`quimb`, `n_max = 350`, `3` trials), symmetry-broken seeds plus our exact 5-bond real FSA MPO reduce Reference DMRG runtime to `3.79 ± 0.03 s` ($g = 0.7$), `6.84 ± 0.13 s` ($g = 0.8$), and `5.35 ± 0.38 s` ($g = 0.9$), versus `5.08 ± 0.18 s`, `13.90 ± 2.72 s`, and `8.41 ± 1.26 s` for NGS-DMRG (see protocol note above explaining the contrast with `ITensors.jl` on PLGrid Helios).

</div>
</div>

---

## Fig. 6 — Boson Fock Truncation Convergence in Reference DMRG ($N = 40, J = 0.8$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig6.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Boson Cutoff Convergence)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6 Truncation](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig6.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 6):** Convergence of the boson truncation for reference spin-boson DMRG in the Dicke-Ising model with $N=40$ and $J=0.8$.

**gaussianx reproduction:** Evaluates `solve_dicke_ising_reference_dmrg` at $N = 40, J = 0.8$ (`cutoff = 1e-12`, `tol = 1e-11`) across $n_{\max} \in \{40, 60, 80, 100, 120, 160\}$ over $g \in [0.8, 1.2]$. Below $g_c \approx 1.02$, all cutoffs agree to the `1e-12` DMRG floor; in the superradiant phase at $g = 1.2$, $\lvert E_{40} - E_{60} \rvert = 1.609$, $\lvert E_{60} - E_{80} \rvert = 0.155$, $\lvert E_{80} - E_{100} \rvert = 4.34 \times 10^{-4}$, $\lvert E_{100} - E_{120} \rvert = 9.57 \times 10^{-9}$, and $\lvert E_{120} - E_{160} \rvert = 2.63 \times 10^{-13}$, matching every curve of published Fig. 6.

</div>
</div>

---

## Fig. 7 — Expanded Maximum Bond Dimension Across All Four Regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 7](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig7.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (4-Regime Bond Dimensions)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 7 Bond Dimensions](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig7.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 7):** Maximum bond dimension of both NGS-DMRG and spin-photon DMRG using the Dicke-Ising model as a representative case. For the reference DMRG baseline, a converged photon cutoff $n_{\max}$ is fixed, which varies with $N$ and $J$. (a) $J=0.4$, (b) $J=0.8$, (c) $J=-0.3$, and (d) $J=-0.8$. Marker sizes scale proportionally with $N$.

**gaussianx reproduction:** Confirms the systematic bond-dimension advantage of NGS-DMRG across all four regimes: peak $\chi_{\mathrm{NGS}}$ stays at `18` ($J = 0.4$), `19` ($J = 0.8$), `69` ($J = -0.3$), and `25` ($J = -0.8$), versus `38`, `43`, `192`, and `104` for Reference DMRG. As in published Fig. 7, the strongest entanglement cusp occurs in the narrow AFM-SP coexistence regime at $J = -0.3$.

</div>
</div>

---

## Fig. 8 — Expanded Per-Spin Energy Error Scaling Across All Four Regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.17934 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 8](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig8.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/orig_2607_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (4-Regime Energy Error vs. N)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 8 Energy Errors](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig8.webp)](../../assets/benchmarks/mendonca_2026_dicke_ising/repro_2607_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.17934 Fig. 8):** Energy error of the NGS-DMRG method with respect to reference DMRG, $|E_0-E_0^{\rm ref}|$, as a function of $N$ using the Dicke-Ising model as a representative case. For the reference DMRG baseline, a converged photon cutoff $n_{\max}$ is fixed, which varies with $N$ and $J$. (a) $J=0.4$, (b) $J=0.8$, (c) $J=-0.3$, and (d) $J=-0.8$.

**gaussianx reproduction:** All 12 error-scaling curves (`max`, lower $g$, upper $g$ across all 4 values of $J$) match published Fig. 8 quantitatively across $N = 10\text{–}100$, decaying algebraically as $N^{-\alpha}$ ($\alpha \approx 1\text{–}2$) toward the exact thermodynamic limit.

</div>
</div>

### Summary of Quantitative Accuracy and Bond Dimensions ($N = 10$ vs. $N = 100$)

| Regime | $g$ range | $N = 10$ max $\lvert\Delta E\rvert/N$ | $N = 100$ max $\lvert\Delta E\rvert/N$ | $N = 100$ low-$g$ $\lvert\Delta E\rvert/N$ | $N = 100$ high-$g$ $\lvert\Delta E\rvert/N$ | Peak $\chi_{\mathrm{NGS}}$ | Peak $\chi_{\mathrm{ref}}$ | Max Fock tail |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| $J = +0.4$ (FM continuous) | `[0.4, 1.2]` | `4.04e-3` | `1.78e-4` | `4.60e-8` | `1.71e-5` | `18` | `38` | `7.53e-9` |
| $J = +0.8$ (FM 1st-order) | `[0.8, 1.2]` | `6.05e-3` | `4.50e-4` | `5.26e-7` | `8.46e-5` | `19` | `43` | `9.03e-10` |
| $J = -0.3$ (AFM-SP coex.) | `[0.25, 0.40]` | `2.95e-3` | `3.47e-4` | `1.17e-4` | `1.43e-5` | `69` | `192` | `1.50e-16` |
| $J = -0.8$ (AFM 1st-order) | `[0.7, 0.9]` | `8.63e-3` | `2.72e-4` | `1.38e-4` | `2.01e-5` | `25` | `104` | `1.02e-10` |
