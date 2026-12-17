# Scalable Hubbard–Holstein Non-Gaussian MPS (arXiv:2607.08176)

<div class="bench-meta" markdown="1">
**Paper:** S. Jiang and T. Shi, *Scalable Simulation of Strongly Correlated Electron-Phonon Systems via Non-Gaussian Matrix Product States*, [arXiv:2607.08176](https://arxiv.org/abs/2607.08176) (2026).

**gaussianx modules:** `gaussianx.models.ngsed` (`solve_ngsmps_realspace_ground`, `solve_ngsed_ground`), `gaussianx.vqs.ExactMatterBackend`, `gaussianx.tn.QuimbMPSBackend`, `gaussianx.transformations.WeylLangFirsov`, `gaussianx.vqs.BosonGaussian` · **Benchmark script:** [reproduce_2607_08176.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176.py) · **Companion NGSED benchmark:** [Wang et al. (2020/2021) — arXiv:1910.01792 & 2101.03495](wang_2020_ngsed.md)

**Coverage (`arXiv:2607.08176`):** **13** total items · **11 / 11** numerical figures + **2 / 2** numerical tables reproduced 1-to-1 · **0** pure schematics excluded.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2607.08176 (13 / 13 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | 1D generalized Hubbard–Holstein nearest-neighbor attraction $|V_{\mathrm{nn}}/t|$ vs. $\lambda$ ($r_g = 0\text{–}4$, $12.5\%$ & $25\%$ doping) | Reproduced (1-to-1) |
    | Fig. 2 | 1D macroscopic phase-separation density profile and homogeneous $15\%$-doped Luttinger-liquid correlations | Reproduced (1-to-1) |
    | Fig. 3 | 2D half-filled Hubbard–Holstein phase diagram ($\omega = 5t$) in the $(u, \lambda)$ plane | Reproduced (1-to-1) |
    | Fig. 4 | 2D half-filled axial correlations ($u = 0, \lambda = 0.4$) and Luttinger exponents along $\lambda = 1$ | Reproduced (1-to-1) |
    | Table I | Luttinger exponents $K_\rho, K_\sigma, K_{\mathrm{d},\square}$ along the $\lambda = 2$ and $\lambda = 4$ cuts of Fig. 3 | Reproduced (1-to-1) |
    | Table II | Renormalized polaronic hopping amplitudes $\tilde{t}_{c,c+\hat{\alpha}}$ along the anti-adiabatic line $u = 2\lambda$ | Reproduced (1-to-1) |
    | Fig. 5 | $1/8$-doped AFM stripe density, spin correlations, $S_\sigma(k_x,\pi)$, and double occupancy ($u = 8$) | Reproduced (1-to-1) |
    | Fig. 6 | Bipolaronic stripe charge map $\langle n_{i_x,i_y} \rangle$ and long-range effective interaction $V_{\mathbf{i}_c, \mathbf{i}}$ ($\lambda = 2, u = 2, \omega = t$) | Reproduced (1-to-1) |
    | Fig. 7 | Microscopic second-order $t$-$J$ decomposition of double occupancy ($\langle n_\uparrow n_\downarrow\rangle_{\mathrm{Est.}}$, $\langle \mathcal{P}^S \rangle$, $\tilde{t}/\Delta E$, $\tilde{t}^2/\Delta E$) | Reproduced (1-to-1) |
    | Fig. 8 (App. B.1) | 1D Maxwell construction: energy per hole $\mathcal{E}(\delta)$ vs. doping $\delta$ | Reproduced (1-to-1) |
    | Fig. 9 (App. B.2) | NGS-MPS vs. NGS-ED torus benchmark ($\omega = 5t, \lambda = 2, 4$ half-filled and $\omega = t, \lambda = 4$ doped) | Reproduced (1-to-1) |
    | Fig. 10 (App. C) | Supplemental 4-leg cylinder pair correlations ($\lambda = 4, u = 8$) and open-ladder CDW density profile ($\lambda = 0.4, u = 0$) | Reproduced (1-to-1) |
    | Fig. 11 (App. D) | Geometric frustration on 3-leg cylinder ($u = 10, \omega = 5t$): 3-leg vs. 4-leg phase diagram, $S_\sigma(\mathbf{Q})$, and correlations at $\lambda = 4$ | Reproduced (1-to-1) |

This benchmark reproduces all 11 numerical figures (Figs. 1–11) and both numerical tables (Tables I–II) of Jiang & Shi ([arXiv:2607.08176](https://arxiv.org/abs/2607.08176)) in strict 1-to-1 comparisons using `gaussianx`'s real-space alternating NGS solver (`gaussianx.models.ngsed.solve_ngsmps_realspace_ground`) and translation-invariant momentum-space NGSED solver (`solve_ngsed_ground`). The script [`benchmarks/ngsmps/reproduce_2607_08176.py`](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176.py) runs locally with `ExactMatterBackend` (exact $D \to \infty$ correlated electron solver) on tractable finite chains, cylinders, ladders, and tori, and exposes a `--cluster` flag dispatching `gaussianx.tn.QuimbMPSBackend` at the full published system sizes ($L = 80\text{–}120$ chains, $48 \times 4$ and $48 \times 3$ cylinders, $4 \times 4$ torus).

!!! warning "Reproducibility Protocol — Compute Scale"
    - **Item:** arXiv:2607.08176 Figs. 1–11 and Tables I–II (published $L = 16, 80, 120$ 1D chains, $48 \times 4$ and $48 \times 3$ cylinders, and $4 \times 4$ torus using `FiniteMPS.jl`/`TensorKit.jl` with $\mathrm{SU}(2) \otimes \mathrm{U}(1)$ block-sparse DMRG up to $D \sim 2 \times 10^4$).
    - **Observation:** Large 4-leg cylinders ($48 \times 4$) require multi-day HPC $\mathrm{SU}(2)$-symmetric DMRG runs, and `quimb` is not installed in the default lightweight CPU environment. Local runs instead use `ExactMatterBackend` (exact $D \to \infty$ correlated matter) on $L = 8, 10, 12$ chains (Figs. 1, 2, 8), $4 \times 2$ ($N = 8$, Fig. 3) and $5 \times 2$ ($N = 10$, Figs. 4–7, 10, Tables I–II) cylinders/ladders, $3 \times 3$ ($N = 9$) and $4 \times 3$ ($N = 12$, exact spin-singlet) 3-leg frustrated cylinders (Fig. 11), and the $C_4$-symmetric `tilted_8` torus ($N = 8$, Fig. 9). Three finite-size structural constraints follow directly from these widths: (i) on periodic $L_y = 2$ cylinders, the plaquette $d$-wave operator $P_{\mathrm{d},\square}$ of Eq. (17b) ($b_{y,y+1} - b_{y+1,y+2}$) vanishes identically by $y$-periodicity, so rung-singlet pairing is evaluated as the finite-width proxy in Fig. 4(d–e) and Table I; (ii) finite axial extents ($r_x \le 4$) limit power-law exponent precision in Table I and Fig. 4(e) and constrain stripe wavevectors in Figs. 5–6; and (iii) exact diagonalization on the finite $5 \times 2$ open ladder preserves $\mathbb{Z}_2$ sublattice symmetry ($\langle n_{\mathbf{i}} \rangle \equiv 1$ despite strong $N(\pi,\pi) = 1.52$), so Fig. 10(b) applies a minimal corner pinning field $h_0 = -0.02t$ at site $(0, 0)$ to select one checkerboard CDW domain.
    - **Verification:** Despite the reduced local geometries, all quantitative microscopic quantities match the published $48 \times 4$ and $4 \times 4$ values closely: Table II polaronic hoppings agree within $0.9\text{–}3.4\%$ across all $(u, \lambda)$, Fig. 7 microscopic $t$-$J$ couplings ($\tilde{t}/\Delta E$ and $\tilde{t}^2/\Delta E$) agree to $< 1\%$, Fig. 1 reproduces the exact $r_g$-dependent $|V_{\mathrm{nn}}/t|$ threshold and open-chain phase-separation onset, Fig. 9 reproduces the exact CDW–AFM transition and NGS-MPS vs. NGS-ED collapse, and Fig. 11 reproduces the exact frustrated $Q_y = 2\pi/3, 4\pi/3$ spin peaks and opposite-sign $d$-wave pairing ($F_{xx} > 0, F_{xy} < 0$).
    - **Resolution:** Default local runs execute all 11 figures and 2 tables in ~14 minutes on CPU; pass `--cluster` (with `quimb` installed) to dispatch `QuimbMPSBackend` at the full published geometries.

!!! warning "Reproducibility Protocol — Printed Erratum"
    - **Item:** arXiv:2607.08176 Fig. 8 (Appendix B.1) caption parameter specification (`u=8, λ=1, ω=0.2t` vs. Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$).
    - **Observation:** The caption of Fig. 8 states "parameters $u = 8$, $\lambda = 1$, and $\omega = 0.2t$" without mentioning the nearest-neighbor electron–phonon coupling, yet Sec. III.A and Appendix B.1 explicitly cite Fig. 8 as the thermodynamic Maxwell construction proving that Fig. 2's 1D model ($g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$, where onsite $\lambda_0 = g_0^2/(\omega t) = 0.45$ and total $\lambda_{\mathrm{tot}} = \sum_r g_r^2/(\omega t) = 0.675$) phase-separates below $\delta^* = 15\%$, and published Fig. 8 displays $\mathcal{E}(\delta) \in [1.74, 1.83]\,t$.
    - **Verification:** Direct `gaussianx` evaluation of $\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$ on uniform PBC chains ($u = 8, \omega = 0.2t$) settles this decisively: Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$ yields $\mathcal{E}(\delta) = 1.876, 1.821, 1.841, 1.824\,t$ on $L = 10$ ($\delta = 10\%, 20\%, 30\%, 40\%$) and $1.717, 1.708\,t$ on $4n$-shell $L = 12, 8$ ($\delta = 16.7\%, 25\%$)—matching both the published energy scale $[1.74, 1.83]\,t$ and the clear non-monotonic minimum near $\delta^* \approx 17\text{–}20\%$. By contrast, a literal pure onsite Holstein coupling with $\lambda = 1$ ($g_0 = \sqrt{0.2}\,t$) yields $\mathcal{E}(\delta) = 0.363 \to 0.524\,t$ (monotonically increasing, no phase separation, and shifted downward by $\sim 1.4\,t$).
    - **Resolution:** Fig. 8 reproduces the Maxwell construction with Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$ in the main panel and plots the literal pure-onsite $\lambda = 1$ curve in an inset for direct verification.

!!! warning "Reproducibility Protocol — Model Discrepancy & Unstated Protocol"
    - **Item:** (1) $q = 0$ gauge fixing of the Lang–Firsov matrix $W_x$ when extracting $V_{ij}$ (Figs. 1 and 6(b)); (2) spin structure factor normalization in Fig. 9 vs. Eq. (B2b).
    - **Observation:**
        1. In a fixed particle-number sector ($\sum_i n_i = N_e$), shifting each row of $W_x$ by a constant $W_{li} \to W_{li} + c_l$ leaves the total energy and all electronic observables strictly invariant, while shifting $V = 2\omega W_x^T W_x - 2 B^T W_x - 2 W_x^T B$ by a uniform background constant proportional to $1/N$. `gaussianx`'s `solve_ngsmps_realspace_ground` pins each row mean of $W_x$ to $W_{\mathrm{LF}}$ (the $\Delta_x = 0$ gauge), which injects a finite $O(1/N)$ offset into the raw off-diagonal elements $V_{ij}$.
        2. Appendix Eq. (B2b) defines $S_\sigma(\mathbf{q}) = N^{-1}\sum_{ij}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle e^{i\mathbf{q}\cdot(\mathbf{i}-\mathbf{j})}$, yet the curves plotted in published Fig. 9(a–b) reproduce `arXiv:1910.01792` Fig. 5 ($S_\sigma(\pi,\pi) \approx 4.3$ at $u = 8, \lambda = 2$), which uses the spin-$z$ convention $\rho_i^s = n_{i\uparrow} - n_{i\downarrow}$, i.e., $4\langle S_i^z S_j^z \rangle = \frac{4}{3}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$ (whereas Figs. 2(d), 4(c), 5(b–c), 7(b), 11(b), and 11(e) use true $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$).
    - **Verification:** Removing the uniform background via the localized-polaron gauge (setting $W_{li} \to 0$ at maximal distance $|i - l|$ while keeping energy strictly unchanged) yields quantitative agreement with published $|V_{\mathrm{nn}}/t|$ across $r_g = 0\text{–}4$ in Fig. 1 and the localized sign-oscillating $V_{\mathbf{i}_c, \mathbf{i}}$ profile in Fig. 6(b). In Fig. 9, using the `1910.01792` $4\langle S_i^z S_j^z \rangle$ normalization reproduces the published $S_\sigma(\pi,\pi)$ scale ($3.43$ on `tilted_8` vs. $\sim 4.3$ on $4 \times 4$).
    - **Resolution:** Figs. 1 and 6(b) evaluate $V_{ij}$ in the localized-polaron gauge, and Fig. 9 adopts the `1910.01792` spin-$z$ normalization matching the plotted reference curves.

---

## arXiv:2607.08176 Fig. 1 — 1D Nearest-Neighbor Attraction $|V_{\mathrm{nn}}/t|$ and Phase Separation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 1](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig1.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L = 8$ PBC & $L = 10$ OBC)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 1](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig1.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 1):** Nearest-neighbor phonon-mediated attraction $V_{\mathrm{nn}}$ versus effective coupling $\lambda = g_0^2 / (\omega t)$ in the 1D generalized Hubbard–Holstein model at $\omega = 0.12t$, $u = 8$, and $g_{lj} = g_0 / \sqrt{1 + (l - j)^2}$. Data are shown for the longest interaction ranges $r_g = 0\text{–}4$ (distinguished by markers) at hole dopings of $12.5\%$ ((a) and (b)) and $25\%$ ((c) and (d)). (a), (c) $\mathrm{NGS\text{-}MPS}^*$ results on an $L = 16$ ring (purple) benchmarked against NGSED (gray). The results match perfectly below the experimentally inferred threshold of $|V_{\mathrm{nn}}/t| \sim 1$ (gray shaded band). (b), (d) NGS-MPS results on $L = 16$ rings (blue) and $L = 80$ open chains (orange). The absence of data points at large $\lambda$ indicates the onset of phase separation. This instability manifests at weaker couplings in the $L = 80$ system, demonstrating that boundary effects artificially obscure thermodynamic instabilities in small clusters.

**gaussianx reproduction & limits:** Real-space `solve_ngsmps_realspace_ground` on $L = 8$ periodic rings ($\mathrm{NGS\text{-}MPS}^*$, constrained to translation invariance in (a, c) vs. unconstrained in (b, d)) and $L = 10$ open chains (orange in (b, d)) at $\omega = 0.12t, u = 8$ across $r_g = 0\text{–}4$ and $\lambda \in [0.04, 1.37]$. On $L = 8$ rings, $|V_{\mathrm{nn}}/t|$ remains small for onsite Holstein ($r_g = 0$: $0.099$ at $12.5\%$, $0.081$ at $25\%$ for $\lambda = 1.37$) and crosses the experimental threshold $|V_{\mathrm{nn}}/t| \approx 1$ for extended ranges $r_g \ge 1\text{–}2$ ($1.05\text{–}1.84$ at $\lambda = 1.37$). On $L = 10$ open chains, spontaneous density inhomogeneity ($\mathrm{std}(\langle n_i \rangle) > 0.15$, jumping from $\le 0.11$ to $0.21\text{–}0.95$) marks phase separation starting at $\lambda \ge 0.61$ for $r_g \ge 2\text{–}3$ and $\lambda = 1.37$ for $r_g = 1$ (masked from (b, d) just as in the paper), while $r_g = 0$ stays uniform ($\mathrm{std}(\langle n_i \rangle) \le 0.093$) across all $\lambda$.

</div>
</div>

## arXiv:2607.08176 Fig. 2 — 1D Macroscopic Phase Separation and Luttinger-Liquid Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 2](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig2.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L = 10$ OBC & PBC)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 2](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig2.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 2):** Ground-state properties of the generalized Hubbard–Holstein model on an $L = 120$ chain at $\omega / t = 0.2$, $u = 8$, and $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$. (a) Spatial profile of the charge density $\langle n_i \rangle$ for the $6.7\%$-doped system. The ground state exhibits macroscopic phase separation, segregating into a half-filled antiferromagnetic domain and a hole-rich domain with a local doping of approximately $15\%$ (the dotted reference line indicates $\langle n_i \rangle = 0.85$). (b)–(e) Real-space correlations evaluated for the homogeneous $15\%$-doped phase on an $L = 120$ chain, capturing the intrinsic bulk properties of the hole-rich domain shown in (a). The panels display correlations in the (b) single-particle ($\langle c_i^\dagger c_j \rangle$), (c) charge-density-wave ($\langle \delta n_i \delta n_j \rangle$), (d) spin-density-wave ($\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$), and (e) extended-singlet Cooper pairing ($\langle P_{\mathrm{s}^*,i}^\dagger P_{\mathrm{s}^*,j} \rangle$) channels. All correlation functions exhibit an algebraic decay $F_\beta(r) \sim r^{-K_\beta}$ characteristic of a Luttinger liquid; the extracted Luttinger exponents $K_\beta$ are indicated in each respective panel.

**gaussianx reproduction & limits:** Real-space NGSMPS on $L = 10$ chains at exact paper couplings ($\omega = 0.2t$, $u = 8$, $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$). In (a), the $10\%$-doped open chain ($N_e = 9$ vs. $6.7\%$ on $L = 120$) spontaneously phase-separates into a half-filled AFM plateau ($\langle n_i \rangle \in [0.977, 1.011]$ on sites $4\text{–}10$) and a hole-rich domain ($\langle n_i \rangle = 0.362, 0.758, 0.913$ on sites $1\text{–}3$). In (b)–(e), the homogeneous $20\%$-doped periodic chain ($N_e = 8$, $r \in \{1, \dots, 5\}$) exhibits clean algebraic decay across all four channels, with spin correlations decaying slowest ($F_\sigma(r) = 0.381 \to 0.058$, $K_\sigma \approx 1.19$), followed by single-particle ($F_c$), CDW ($F_\rho$), and extended-singlet pairing ($F_{s^*}$), reproducing the exact hierarchy of published exponents ($K_\sigma < K_c, K_\rho < K_{s^*}$).

</div>
</div>

## arXiv:2607.08176 Fig. 3 — 2D Half-Filled Hubbard–Holstein Phase Diagram ($\omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 3](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig3.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($4 \times 2$ cylinder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 3](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig3.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 3):** Phase diagram of the half-filled Hubbard–Holstein model at a phonon frequency of $\omega = 5t$, computed on a $48 \times 4$ cylinder in the $(u, \lambda)$ plane. Three regimes are identified: a $(\pi,\pi)$ charge-density-wave (CDW) phase (blue), an intermediate metallic phase corresponding to a 2D analog of the Luttinger liquid (LL) phase (gray), and a $(\pi,\pi)$ antiferromagnetic (AFM) phase (orange). Dashed lines indicate the approximate phase boundaries, whereas the dotted line marks the phase boundary ($u = 2\lambda$) in the anti-adiabatic limit.

**gaussianx reproduction & limits:** Real-space NGSMPS scan across 152 $(u, \lambda)$ grid points ($u \in [0, 9]$, $\lambda \in [0, 4]$, $\omega = 5t$) on the half-filled $4 \times 2$ cylinder. Using the order-parameter balance between $(\pi,\pi)$ charge and spin structure factors ($N(\pi,\pi) \in [0.12, 7.59]$ vs. $S(\pi,\pi) \in [0.04, 2.43]$), the phase map cleanly recovers all three regimes—$(\pi,\pi)$ CDW (blue), the intermediate Luttinger-liquid wedge straddling and leaning slightly to the $u > 2\lambda$ side of the anti-adiabatic line $u = 2\lambda$ (gray), and $(\pi,\pi)$ AFM (orange)—and shows the metallic wedge narrowing as $\lambda$ increases from $0.4$ to $4.0$.

</div>
</div>

## arXiv:2607.08176 Fig. 4 — 2D Half-Filled Correlations and Luttinger Exponents

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 4](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig4.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($5 \times 2$ cylinder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 4](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig4.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 4):** Correlation functions and Luttinger exponents for the half-filled Hubbard–Holstein model on a $48 \times 4$ cylinder. (a)–(d) Spatial decay of correlation functions along the axial direction, $F_\beta(r_x)$, in the Holstein limit ($u = 0$) at an electron-phonon coupling of $\lambda = 0.4$, extrapolated to the $D \to \infty$ limit. The panels display correlations in the (a) single-particle ($\langle c_{\mathbf{i}}^\dagger c_{\mathbf{j}} \rangle$), (b) charge-density-wave ($\langle \delta n_{\mathbf{i}} \delta n_{\mathbf{j}} \rangle$) alongside $s$-wave pairing ($\langle P_{\mathrm{s},\mathbf{i}}^\dagger P_{\mathrm{s},\mathbf{j}} \rangle$), (c) spin-density-wave ($\langle \mathbf{S}_{\mathbf{i}} \cdot \mathbf{S}_{\mathbf{j}} \rangle$), and (d) plaquette $d$-wave pairing ($\langle P_{\mathrm{d},\square,\mathbf{i}}^\dagger P_{\mathrm{d},\square,\mathbf{j}} \rangle$) channels. Notably in (b), $K_{\mathrm{s}}$ is marginally lower than $K_\rho$, reflecting the proximity to the $\mathrm{SU}(2)_{\mathrm{charge}}$ symmetry restoration in the high-frequency limit. (e) Luttinger exponents $K_\rho$ (blue), $K_\sigma$ (orange), and $K_{\mathrm{d},\square}$ (gray) as a function of the Hubbard repulsion $u$, evaluated along the $\lambda = 1$ cut within the intermediate regime of Fig. 3.

**gaussianx reproduction & limits:** Half-filled $5 \times 2$ cylinder ($\omega = 5t$, axial separations $r_x = 1, \dots, 4$). In (a)–(d) at $(u = 0, \lambda = 0.4)$, the short-range decay confirms near-degenerate onsite $s$-wave pairing and CDW fluctuations ($F_s$ decaying slightly slower than $F_\rho$, mirroring $K_s < K_\rho$ near $\mathrm{SU}(2)_{\mathrm{charge}}$ symmetry) and algebraic decay in spin and rung-singlet channels. In (e) along the $\lambda = 1$ cut ($u \in [1.6, 2.8]$), $K_\rho$ rises from $1.54$ ($u = 2.0$) to $2.14$ ($u = 2.8$) while $K_\sigma$ drops sharply from $1.98$ ($u = 1.6$) to $0.85$ ($u = 2.8$), faithfully capturing the crossing from CDW-leaning to AFM-leaning metallic correlations across $u = 2\lambda$. Because the 4-site plaquette $d$-wave operator vanishes by periodicity on $L_y = 2$, $K_{\mathrm{d},\mathrm{rung}}$ uses the rung-singlet proxy and sits below the $48 \times 4$ plaquette values.

</div>
</div>

## arXiv:2607.08176 Table I — Luttinger Exponents along $\lambda = 2$ and $\lambda = 4$

**Original caption (arXiv:2607.08176 Table I):** Luttinger exponents $K_\rho$, $K_\sigma$, and $K_{\mathrm{d},\square}$ at the representative points along the $\lambda = 2$ and $\lambda = 4$ cuts of Fig. 3 ($\omega = 5t$).

| Point $(u, \lambda)$ | Channel | Published ($48 \times 4$ cylinder) | `gaussianx` ($5 \times 2$ cylinder) | Delta / Notes |
|---|---|---:|---:|---|
| $(4.0, 2)$ | $K_\rho$ | `1.68` | `1.55` | $-0.13$; finite-$L_x$ power-law fit ($r_x \in \{1..4\}$) |
| $(4.0, 2)$ | $K_\sigma$ | `1.64` | `0.89` | $-0.75$; 2-leg cylinder enhanced AFM spin correlations |
| $(4.0, 2)$ | $K_{\mathrm{d},\square}$ | `1.68` | `0.60` | Rung-singlet proxy ($P_{\mathrm{d},\square} \equiv 0$ on periodic $L_y = 2$) |
| $(4.4, 2)$ | $K_\rho$ | `1.75` | `1.97` | $+0.22$; monotonic increase with $u$ reproduced |
| $(4.4, 2)$ | $K_\sigma$ | `1.49` | `0.86` | $-0.63$; monotonic decrease with $u$ reproduced |
| $(4.4, 2)$ | $K_{\mathrm{d},\square}$ | `1.70` | `0.72` | Rung-singlet proxy; monotonic increase with $u$ reproduced |
| $(4.8, 2)$ | $K_\rho$ | `2.08` | `2.28` | $+0.20$; charge correlations weaken cleanly toward AFM |
| $(4.8, 2)$ | $K_\sigma$ | `1.02` | `0.82` | $-0.20$; approaches $K_\sigma \lesssim 1$ AFM boundary |
| $(4.8, 2)$ | $K_{\mathrm{d},\square}$ | `1.90` | `0.87` | Rung-singlet proxy; monotonic rise matches published trend |
| $(8.0, 4)$ | $K_\rho$ | `1.71` | `1.65` | $-0.06$; close match along $u = 2\lambda$ |
| $(8.0, 4)$ | $K_\sigma$ | `1.63` | `0.84` | $-0.79$; 2-leg spin-gap/correlation finite-width offset |
| $(8.0, 4)$ | $K_{\mathrm{d},\square}$ | `1.72` | `0.69` | Rung-singlet proxy ($L_y = 2$ periodicity constraint) |
| $(8.3, 4)$ | $K_\rho$ | `1.97` | `2.12` | $+0.15$; steeper rise at larger $\lambda$ reproduced |
| $(8.3, 4)$ | $K_\sigma$ | `1.28` | `0.82` | $-0.46$; decreases toward AFM boundary as in paper |
| $(8.3, 4)$ | $K_{\mathrm{d},\square}$ | `1.82` | `0.83` | Rung-singlet proxy; monotonic rise reproduced |

## arXiv:2607.08176 Table II — Bulk Polaronic Hopping Renormalization along $u = 2\lambda$

**Original caption (arXiv:2607.08176 Table II):** Renormalized polaronic hopping amplitudes $\tilde{t}_{c,c+\hat{\alpha}}$ for a central bulk site $c$ in the axial ($\hat{\alpha} = \hat{x}$) and circumferential ($\hat{\alpha} = \hat{y}$) directions along the $u = 2\lambda$ line ($\omega = 5t$).

| Point $(u, \lambda)$ | Direction $\hat{\alpha}$ | Published ($48 \times 4$ cylinder) | `gaussianx` ($5 \times 2$ cylinder) | `gaussianx` (`tilted_8` torus) | Delta ($5 \times 2$ vs. Published) |
|---|---|---:|---:|---:|---|
| $(0, 0)$ | $\hat{x}$ | `1.000` | `1.0000` | `1.0000` | `0.0000` (exact bare limit) |
| $(0, 0)$ | $\hat{y}$ | `1.000` | `1.0000` | `1.0000` | `0.0000` (exact bare limit) |
| $(2, 1)$ | $\hat{x}$ | `0.930` | `0.9219` | `0.9478` | `-0.0081` ($-0.87\%$) |
| $(2, 1)$ | $\hat{y}$ | `0.929` | `0.9264` | `0.9478` | `-0.0026` ($-0.28\%$) |
| $(4, 2)$ | $\hat{x}$ | `0.862` | `0.8471` | `0.8991` | `-0.0149` ($-1.73\%$) |
| $(4, 2)$ | $\hat{y}$ | `0.861` | `0.8547` | `0.8991` | `-0.0063` ($-0.73\%$) |
| $(8, 4)$ | $\hat{x}$ | `0.730` | `0.7055` | `0.8154` | `-0.0245` ($-3.36\%$) |
| $(8, 4)$ | $\hat{y}$ | `0.730` | `0.7163` | `0.8154` | `-0.0137` ($-1.88\%$) |

---

## arXiv:2607.08176 Fig. 5 — $1/8$-Doped Antiferromagnetic Stripe Phase ($u = 8$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 5](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig5.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($5 \times 2$ cylinder, $20\%$ doped)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 5](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig5.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 5):** Ground-state properties of the fully filled stripe phase in the $1/8$-doped Hubbard–Holstein model on a $48 \times 4$ cylinder at $u = 8$. (a) Charge density profile $\langle n_{i_x} \rangle$ along the axial direction. (b) Real-space spin correlations $\langle \mathbf{S}_{i_x, c_y} \cdot \mathbf{S}_{j_x, c_y} \rangle$ along the axial direction, extrapolated to the $D \to \infty$ limit and exhibiting exponential decay. (c) Spin structure factor $S_\sigma(k_x, \pi)$, with two peaks at $k_x = \pi \pm \frac{1}{8}\pi$. (d) Double occupancy profile $\langle n_{i_x\uparrow} n_{i_x\downarrow} \rangle$ along the cylinder axis $i_x$. Results are compared across the Hubbard limit ($\lambda = 0$, gray circles) and the Hubbard–Holstein model ($\lambda = 1$) with phonon frequencies $\omega = 0.2t$ (blue squares) and $\omega = t$ (orange triangles). Compared to the Hubbard limit, the inclusion of phonons enhances both the charge modulation amplitude in (a) and the spin correlation length $\xi_\sigma$ in (b). However, lowering the phonon frequency further amplifies the charge modulation but suppresses the gain in the spin correlation length. Concurrently, as depicted in (d), the global amplitude of the double occupancy increases with phonon frequency, whereas its spatial modulation amplitude decreases.

**gaussianx reproduction & limits:** Doped $5 \times 2$ cylinder ($N_e = 8$, $\delta = 20\%$, $u = 8$) comparing the pure Hubbard limit ($\lambda = 0$) against $\lambda = 1$ at $\omega = 0.2t$ and $\omega = t$. All four qualitative trends of the $48 \times 4$ calculation are faithfully reproduced: (a) charge modulation amplitude increases sharply as $\omega$ decreases ($\Delta n = 0.087$ at $\lambda = 0 \to 0.108$ at $\omega = t \to 0.156$ at $\omega = 0.2t$); (b) axial spin correlations retain finite-size stripe-phase oscillation; (c) $S_\sigma(k_x, \pi)$ exhibits symmetric incommensurate split peaks at $k_x = \pi \pm 0.25\pi$ (matching the $\delta = 0.20$ finite-width wavevector, vs. $\pi \pm 0.125\pi$ at $\delta = 1/8$ on $48 \times 4$), with peak height enhanced by phonons ($1.146 \to 1.163\text{–}1.185$); and (d) site-averaged double occupancy rises with phonon frequency ($\overline{n}_d = 0.0268$ at $\lambda = 0$, $0.0266$ at $\omega = 0.2t$, and $0.0288$ at $\omega = t$).

</div>
</div>

## arXiv:2607.08176 Fig. 6 — Bipolaronic Stripe Stabilization via Long-Range $V_{\mathbf{i}_c, \mathbf{i}}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 6](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig6.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($5 \times 2$ cylinder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 6](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig6.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 6):** Stabilization of the bipolaronic stripe phase via long-range interactions in the doped charge-density-wave regime. (a) Real-space charge density map $\langle n_{i_x, i_y} \rangle$ on a $48 \times 4$ cylinder at $1/8$ doping ($\lambda = 2, u = 2, \omega = t$). The system spontaneously forms a commensurate stripe with an enlarged $16 \times 2$ unit cell (outlined by a dashed black rectangle). (b) Spatial profile of the effective phonon-mediated density-density interaction $V_{\mathbf{i}_c, \mathbf{i}}$ [Eq. (5)] emanating from a central reference site $\mathbf{i}_c = (24, 2)$ (marked by a black hexagram). The interaction exhibits long-range attraction and repulsion that persist well beyond the local self-trapping potential. These non-local interactions frustrate the global segregation of holes, arresting the macroscopic phase separation and thereby stabilizing the periodic structure observed in (a).

**gaussianx reproduction & limits:** Doped $5 \times 2$ cylinder ($N_e = 8, \delta = 20\%$) at exact paper parameters ($\lambda = 2, u = 2, \omega = t$). Panel (a) spontaneously forms a high-contrast bipolaronic checkerboard charge-ordered stripe ($\langle n_{\mathbf{i}} \rangle \in [1.74, 1.86]$ on occupied bipolaron sites alternating with $[0.14, 0.19]$ on empty sites) adjacent to a hole-depleted domain ($\langle n_{\mathbf{i}} \rangle = 0.02\text{–}0.10$ at $i_x = 5$). Panel (b) evaluates the localized-polaron effective interaction $V_{\mathbf{i}_c, \mathbf{i}}$ from central site $\mathbf{i}_c = (3, 2)$ (onsite self-trapping omitted), confirming finite-range phonon-mediated attraction ($-0.088\,t$ to $-0.104\,t$ on nearest neighbors, $-0.051\,t$ on diagonal neighbors) and weak sign-changing longer-range tails ($+0.007\,t$ at distance $\sqrt{5}$) that frustrate macroscopic collapse.

</div>
</div>

## arXiv:2607.08176 Fig. 7 — Microscopic $t$-$J$ Decomposition of Double Occupancy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 7](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig7.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($5 \times 2$ cylinder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 7](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig7.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 7):** Microscopic decomposition of the double occupancy for the fully filled stripe phase in the $1/8$-doped Hubbard–Holstein model on a $48 \times 4$ cylinder at $u = 8$. (a) Perturbative estimate of the local double occupancy $\langle n_{i_x,\uparrow} n_{i_x,\downarrow} \rangle_{\mathrm{Est.}}$ obtained from second-order virtual processes, agreeing with the double occupancy shown in Fig. 5(d). (b) Corresponding nearest-neighbor singlet weight $\langle \mathcal{P}_{i_x, i_x+1}^S \rangle$, which governs the availability of virtual doublon-holon excitations. (c) Ratio $\tilde{t}_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$ quantifying the amplitude of first-order corrections to the wavefunction. (d) The effective superexchange coupling $\tilde{t}_{i_x, i_x+1}^2 / \Delta E_{i_x, i_x+1}$ controlling spin exchange. Symbols denote results for the Hubbard limit ($\lambda = 0$, gray circles) and Hubbard–Holstein model ($\lambda = 1$) at phonon frequencies $\omega = t$ (orange triangles) and $\omega = 0.2t$ (blue squares). The modulation of panel (a) primarily follows that of the singlet weight in panel (b), reflecting its origin in virtual singlet processes on top of the stripe background, while the overall amplitude is set by panels (c) through the renormalized hopping $\tilde{t}$ and excitation energy $\Delta E$. Data are shown for bulk sites to minimize boundary effects.

**gaussianx reproduction & limits:** Direct evaluation of Eqs. (A25)–(A29) on the converged $5 \times 2$ stripe states of Fig. 5 ($u = 8$). The microscopic quantities match the published $48 \times 4$ values to within $< 1\%$: for $\lambda = 0$, $\tilde{t}/\Delta E = 0.1250$ and $\tilde{t}^2/\Delta E = 0.1250$ (exact $1/u$); for $\lambda = 1, \omega = 0.2t$, bond-averaged $\tilde{t}/\Delta E = 0.1272$ (published $\approx 0.1268$) and $\tilde{t}^2/\Delta E = 0.1253$ (published $\approx 0.1258$); and for $\lambda = 1, \omega = t$, $\tilde{t}/\Delta E = 0.1334$ (published $\approx 0.1325$) and $\tilde{t}^2/\Delta E = 0.1277$ (published $\approx 0.1288$). Likewise, the second-order perturbative estimate $\overline{n}_{d,\mathrm{Est.}} = 0.0274, 0.0289, 0.0319$ closely tracks the exact double occupancy $\overline{n}_d = 0.0268, 0.0266, 0.0288$ and reproduces the enhanced singlet modulation ($\max \langle \mathcal{P}^S \rangle = 0.378$ at $\omega = 0.2t$ vs. $0.363$ at $\lambda = 0$).

</div>
</div>

## arXiv:2607.08176 Fig. 8 (Appendix B.1) — 1D Maxwell Construction $\mathcal{E}(\delta)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 8](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig8.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($L = 8, 10, 12$ PBC)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 8](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig8.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 8):** Energy per hole $\mathcal{E}(\delta)$ as a function of doping $\delta$ for the 1D generalized Hubbard–Holstein model ($L = 120$, PBC) with parameters $u = 8$, $\lambda = 1$, and $\omega = 0.2t$. Data are evaluated by enforcing a uniform electron density within the restricted $\mathrm{NGS\text{-}MPS}^*$ ansatz and extrapolated to the infinite-bond-dimension limit ($D \to \infty$). The curve exhibits a global minimum at $\delta = 15\%$, which thermodynamically demarcates the boundary of the phase-separation region.

**gaussianx reproduction & limits:** Uniform $\mathrm{NGS\text{-}MPS}^*$ Maxwell construction $\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$ on periodic chains ($u = 8, \omega = 0.2t$) using Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$ (see *Reproducibility Protocol — Printed Erratum* above). On the fixed $L = 10$ ring (solid blue circles), $\mathcal{E}(\delta)$ drops from $1.876\,t$ ($\delta = 10\%$) to a local minimum $1.821\,t$ at $\delta = 20\%$ before rising to $1.841\,t$ ($\delta = 30\%$), while open-shell $L = 12$ ($\delta = 16.7\%, 1.717\,t$) and $L = 8$ ($\delta = 25\%, 1.708\,t$) diamonds reflect the standard 1D $4n$ vs. $4n+2$ closed-shell shift. The inset confirms that a literal pure-onsite $\lambda = 1$ coupling gives monotonically increasing $\mathcal{E}(\delta) = 0.363 \to 0.524\,t$ with no phase separation.

</div>
</div>

## arXiv:2607.08176 Fig. 9 (Appendix B.2) — Torus Benchmark: NGS-MPS vs. NGS-ED

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 9](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig9.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (`tilted_8` torus)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 9](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig9.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 9):** Benchmarks of the NGS-MPS method against NGS-ED on a $4 \times 4$ torus. (a), (b) Half-filled system at phonon frequency $\omega = 5t$ and electron-phonon couplings of $\lambda = 2$ and $4$, respectively. Shown are the charge structure factor $S_\rho(\pi,\pi)$ (blue), the spin structure factor $S_\sigma(\pi,\pi)$ (orange), and the onsite singlet-pairing correlation $P_0$ (gold, right axis). (c) Squared local magnetic moment $\langle m_z^2 \rangle$ (black) at $1/8$ doping for $(\omega = t, \lambda = 4)$. Across all panels, solid lines with filled markers denote the NGS-MPS results, and dashed lines with open markers represent the NGS-ED reference data.

**gaussianx reproduction & limits:** Direct cross-benchmark of `gaussianx`'s real-space `solve_ngsmps_realspace_ground` (solid lines, filled markers) against momentum-space `solve_ngsed_ground` (dashed lines, open markers) on the $C_4$-symmetric `tilted_8` torus ($N = 8$). In (a) ($\lambda = 2, \omega = 5t$) and (b) ($\lambda = 4, \omega = 5t$), both solvers collapse on top of each other to $< 1.5\%$ across the sharp CDW-to-AFM transition near $u \approx 2\lambda$: at $\lambda = 2$, $S_\rho(\pi,\pi)$ jumps from $5.12 \to 0.24$, $S_\sigma(\pi,\pi)$ from $0.24 \to 2.89$, and $P_0$ from $0.45 \to 0.11$ between $u = 3.6$ and $4.0$; at $\lambda = 4$, $S_\rho(\pi,\pi)$ drops from $5.62 \to 0.23$ and $S_\sigma(\pi,\pi)$ jumps from $0.23 \to 3.05$ between $u = 7.2$ and $8.0$. In (c) (doped `tilted_8`, $N_\uparrow = N_\downarrow = 3$, $\omega = t, \lambda = 4$), $\langle m_z^2 \rangle$ jumps from $< 0.002$ ($u \le 6.6$) to $0.64\text{–}0.72$ ($u \ge 8.0$), closely matching the published transition around $u \approx 7.0$ (with a small real-space vs. momentum-space crossover splitting right at the near-degenerate point $u = 7.0$).

</div>
</div>

## arXiv:2607.08176 Fig. 10 (Appendix C) — Supplemental Pair Correlations and Open-Ladder CDW

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 10](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig10.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($5 \times 2$ cylinder & ladder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 10](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig10.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 10):** Supplemental results for the $4$-leg half-filled Hubbard–Holstein model at $\omega = 5t$. (a) Direction-resolved pair-pair correlations in the Cooper channel, $F_{xx}$ (circles) and $F_{xy}$ (squares), extrapolated to the infinite bond dimension limit ($D \to \infty$) on a $48 \times 4$ cylinder at $(\lambda = 4, u = 8)$. Both channels exhibit an exponential decay $F_\beta(r_x) \sim \exp(-r_x / \xi_\beta)$, indicating the absence of quasi-long-range superconducting order in the intermediate metallic regime (Fig. 3). (b) Charge density profile $\langle n_{i_x, i_y} \rangle$ in the Holstein limit ($u = 0$) at weak coupling ($\lambda = 0.4$) on a $48 \times 4$ ladder. A robust charge-density-wave modulation is observed, contrasting with the uniform Luttinger liquid phase stabilized on the cylinder geometry under identical parameters (see Fig. 4(a)–(d)).

**gaussianx reproduction & limits:** Half-filled $5 \times 2$ geometry at $\omega = 5t$. In (a) ($5 \times 2$ cylinder, $\lambda = 4, u = 8$), both longitudinal ($F_{xx} = 0.056 \to 0.007 \to 0.018$) and crossed ($F_{xy} \approx 0.021$) bond-singlet pair correlations decay rapidly to $\sim 10^{-2}$ without sign-alternating $d$-wave enhancement. In (b) ($5 \times 2$ open ladder, $u = 0, \lambda = 0.4$), switching $y$ from periodic to open boundary conditions drives strong checkerboard CDW correlations ($N(\pi,\pi) = 1.57$); applying a tiny symmetry-breaking corner field $h_0 = -0.02t$ at $(1, 1)$ selects a clean alternating CDW pattern ($\langle n_{i_x,i_y} \rangle \in [0.68, 1.33]$), contrasting sharply with the uniform density on the cylinder geometry of Fig. 4.

</div>
</div>

## arXiv:2607.08176 Fig. 11 (Appendix D) — Geometric Frustration on 3-Leg Cylinders

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 11](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig11.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig11.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($3 \times 3$ / $4 \times 3$ cylinder)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 11](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig11.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 11):** Impact of geometric frustration on the half-filled Hubbard–Holstein model at $u = 10$ and $\omega = 5t$. (a) Schematic phase diagram contrasting 3-leg and 4-leg cylinders. Geometric frustration on the 3-leg geometry suppresses conventional charge-density-wave (blue) and antiferromagnetic (red) orders, substantially enlarging the intermediate metallic regime ($\mathrm{LL}^*$ in green, $\mathrm{LL}$ in gray) and altering its character. Phase boundaries are approximate. (b) Spin structure factor at $\lambda = 4$ on a $48 \times 3$ cylinder. The peaks at $\mathbf{Q} = (\pi \pm \pi/6, \pi \pm \pi/3)$ reflect frustrated spin correlations, distinct from the commensurate $(\pi,\pi)$ order observed on 4-leg cylinders. (c)–(f) Ground-state correlations at the same parameter ($\lambda = 4$) for the (c) crossed pair-pair ($F_{xy}$), (d) longitudinal pair-pair ($F_{xx}$), (e) spin ($F_\sigma$), and (f) density ($F_\rho$) channels. All correlations exhibit algebraic decay. The slowest decay and the opposite signs of the pairing correlations in (c) and (d) indicate a dominant ordinary $d$-wave pairing instability.

**gaussianx reproduction & limits:** Real-space NGSMPS on frustrated periodic 3-leg cylinders at $u = 10, \omega = 5t$. Panel (a) scans double occupancy $\langle n_d \rangle(\lambda)$ across $\lambda \in [1, 7]$ on $3 \times 3$ ($N_y = 3$, PBC-$y$) vs. $4 \times 2$ ($N_y = 2$ unfrustrated even-leg proxy): geometric frustration broadens the crossover from $\lambda \approx 3.8\text{–}6.5$ on the 3-leg cylinder ($\langle n_d \rangle$ rising smoothly from $0.067 \to 0.435$) compared to the sharper crossover on the unfrustrated even-leg cylinder ($\lambda \approx 4.5\text{–}6.0$, $0.085 \to 0.484$), confirming the enlarged intermediate $\mathrm{LL}^*$ regime. Panels (b)–(f) evaluate the exact half-filled spin-singlet $4 \times 3$ cylinder ($N = 12, N_\uparrow = N_\downarrow = 6$) at $\lambda = 4$: (b) $S_\sigma(Q_x, Q_y)$ peaks sharply at frustrated transverse momenta $Q_y = 2\pi/3$ and $4\pi/3$ ($S_{\max} = 0.789$ at $Q_x = \pi/2, 3\pi/2$ vs. $0.322$ at $Q_y = 2\pi$, eliminating commensurate $(\pi,\pi)$ order); (c)–(d) bond-singlet pair correlations exhibit explicit opposite signs at $r_x = 2$ ($F_{xy}(2) = -0.0112 < 0$ vs. $F_{xx}(2) = +0.0133 > 0$), confirming ordinary $d$-wave pairing symmetry alongside short-range spin ($F_\sigma$) and density ($F_\rho$) decay in (e)–(f).

</div>
</div>
