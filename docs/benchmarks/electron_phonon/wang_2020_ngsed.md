# Hubbard–Holstein order and pump dynamics { #2d-hubbardholstein-ngsed-and-td-ngsed-pump-dynamics-arxiv191001792-210103495 }

<!-- illustration: charge-order -->

GaussianX solves the electrons exactly on a small cluster and lets the phonons follow the charge. For longer systems, compare the [matrix product state approach](jiang_2026_ngsmps.md).

<div class="bench-meta" markdown="1">
<span class="scope">Smaller clusters</span> The electronic solver uses 8 or 10 sites, compared with 16 in the papers. Some mean-field and Gaussian checks use all 16.

<details markdown="1">
<summary>Wang et al. (2020, 2021) · Methods and code</summary>

**Papers:** Y. Wang, I. Esterlis, T. Shi, J. I. Cirac, and E. Demler, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, Phys. Rev. Research **2**, 043258 (2020), [arXiv:1910.01792](https://arxiv.org/abs/1910.01792); Y. Wang, T. Shi, and C.-C. Chen, *Fluctuating nature of light-enhanced $d$-wave superconductivity: A time-dependent variational non-Gaussian exact diagonalization study*, Phys. Rev. X **11**, 041028 (2021), [arXiv:2101.03495](https://arxiv.org/abs/2101.03495).

**gaussianx modules:** `gaussianx.models.ngsed`, `gaussianx.models.holstein.cdw`, `gaussianx.vqs.ExactKet`, `gaussianx.vqs.MatterBackend`, `gaussianx.transformations.WeylLangFirsov`, `gaussianx.geometry.krylov` · **Benchmark scripts:** [reproduce_1910_01792_full.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsed/reproduce_1910_01792_full.py), [reproduce_2101_03495.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsed/reproduce_2101_03495.py) · **Companion NGSMPS benchmark:** [Jiang & Shi (2026) — arXiv:2607.08176](jiang_2026_ngsmps.md)

**Compute:** Single CPU workstation (float64) & 1× NVIDIA V100 GPU (float64) · local `tilted_8` ($D_e \le 4{,}900$) suites: ~120 s / 161.8 s / 58.4 s (`fig1–fig3`) and ~11 min for the full `2101.03495` gallery · closed-shell 10-site PBC ($D_e = 63{,}504$) on 1× V100 GPU · pass `--cluster` / `--lattice square_4x4` for $4 \times 4$ HPC runs.

The papers used multi-node Arnoldi runs on $4 \times 4$ clusters. The electronic basis has $1.66 \times 10^8$ states at half filling and $1.31 \times 10^8$ at $12.5\%$ doping. Our NGSED and Kählerized TD-NGSED runs use a tilted, periodic eight-site cluster with $C_4$ symmetry and $4{,}900$ states at half filling or $3{,}136$ when doped. Selected cuts use a closed-shell ten-site cluster with $63{,}504$ states.

The $4 \times 4$ checks cover finite-temperature free energy (Fig. 11), adiabatic mean field (Fig. 12) and the pure Holstein limit (Fig. 15). Both scripts accept `--cluster` or `--lattice square_4x4` for the full lattice.

</details>

</div>

??? guide "Figure guide · Wang et al. (2020)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic illustration of alternating NGSED iterations | Schematic (excluded) |
    | Fig. 2 | NGSED ground-state energy and $(\pi,\pi)$ structure-factor convergence | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 3 | Pure Holstein ($u = 0$) $N(\pi,\pi)$ and $E/N$ vs. $\lambda$ across $\omega$ | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 4 | Brillouin-zone maps of $S(\mathbf{q})$ and $N(\mathbf{q})$ ($u = 10$ and $u = 0$) | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 5 | Structure factors, 2D phase maps, and excitation gap $\Delta E / N$ ($\omega = 5t$) | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 6 | Momentum-resolved $\lambda_{\mathbf{q}}$ and $U_{\mathbf{q}}^{(\mathrm{eff})}$ ($\lambda = 4, \omega = 5t$) | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 7 | Hole binding energy $E_{\mathrm{bd}}$ vs. $u$ ($\lambda = 2, 4$, $\omega = 5t$) | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 8 | Phonon-dressed $s$-wave pairing $P_s$ and 2D phase diagram ($\omega = 5t$) | <span class="scope">Partial · 8 and 10 vs 16 sites</span> |
    | Fig. 9 | Phonon-frequency dependence ($\omega = t \dots 16t$) and $\omega = t$ phase maps | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 10 | Hole-doped structure factors $N(\pi,\pi)$ and $S(\pi,\pi)$ ($\omega = 5t$) | <span class="scope">Partial · 10 sites, 20% doping</span> |
    | Fig. 11 (App. A1) | Finite-temperature convergence of $E/N$ and $N(\pi,\pi)$ vs. $\beta$ | <span class="scope">Partial · 4 × 4 FEFVM, 8-site NGSED</span> |
    | Fig. 12 (App. B1) | Adiabatic ($\omega = 0$) MFT CDW gap $\Delta(\lambda)$ | Compared |
    | Fig. 13 (App. C1) | Small-frequency ($\omega = t$) warm-up vs. direct convergence | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 14 (App. C2) | Momentum spectrum of $U_{\mathbf{q}}^{(\mathrm{eff})}$ at $\omega = t$ | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 15 (App. D1) | Pure Holstein ground-state energy: NGSED vs. pure NGS+GS | <span class="scope">Partial · 8-site NGSED, 4 × 4 NGS+GS</span> |
    | Fig. 16 (App. E1) | FFLO momentum and real-space $s$-wave Cooper-pair correlations | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 17 (App. E2) | $d$-wave and extended-$s$-wave pairing correlations ($\lambda = 1 \dots 4$) | <span class="scope">Partial · 8 vs 16 sites</span> |

??? guide "Figure guide · Wang et al. (2021)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Experimental cuprate cartoon (a) and summary curves extracted from Figs. 2–3 (b) | Schematic (excluded) |
    | Fig. 2 | Doped equilibrium $(u,\lambda)$ local-moment map, $\lambda=4$ cut, and pump dynamics of $N(\pi,\pi), S(\pi,\pi), P^{(d)}$ | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 3 | Time-dependent $d$-wave correlation length $\xi(t)/\xi_0$ and real-space $\langle \Delta_{\mathbf{r}}^{(d)\dagger} \Delta_{\mathbf{0}}^{(d)} \rangle$ maps | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 4 | Pump-frequency dependence ($\Omega = t_h \dots 10t_h$, $A_0 = 0.8$) of $N(\pi,\pi)$, $P^{(d)}$, and $\xi/\xi_0$ | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 5 (App. A) | Exact 8-site half-filled TD-NGSED vs. coupled Fock ED benchmark ($U = 8t_h, \omega_0 = 5t_h, g = t_h$) | <span class="scope">Partial · 8-site TD-NGSED, 2 × 2 Fock check</span> |
    | Fig. 6 (App. C) | Non-nesting momentum dynamics $N(\mathbf{q}, t)$ and $S(\mathbf{q}, t)$ for Set 1 ($u=6.6$) and Set 2 ($u=7$) | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 7 (App. C) | Charge correlation length $\xi_{\mathrm{CDW}}(t)/\xi_0$ dynamics for $u = 6.6$ and $u = 7$ | <span class="scope">Partial · 8 vs 16 sites</span> |
    | Fig. 8 (App. D) | Post-pump Fourier spectra of $N(\pi,\pi)$ and $S(\pi,\pi)$ vs. $A_0$ and $\omega$ | <span class="scope">Partial · 8 vs 16 sites</span> |

## arXiv:1910.01792 Fig. 2 — NGSED Iteration Convergence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig2.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig2.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 2):** (a) The evolution of site-averaged ground-state energy during the NGSED iterations, for $u = 10$, $5$, and $0$, respectively. (b, c) The evolution of charge (blue) and spin (red) structure factor at the nesting momentum $(\pi, \pi)$ for (b) $u = 10$ and (c) $u = 0$. All calculations in this figure are obtained for $\lambda = 2$ and $\omega = 5$.

**gaussianx reproduction & limits:** `gaussianx` runs alternating Lanczos and phonon updates on the 8-site tilted periodic cluster ($\lambda = 2, \omega = 5t$), starting from the bare Hubbard state ($k = 0$). Energy per site converges monotonically within 5 outer steps to $E/N = -2.448\,t$ ($u = 10$), $-2.719\,t$ ($u = 5$), and $-4.461\,t$ ($u = 0$). Published $4 \times 4$ values are $\approx -2.52, -3.00, -4.55\,t$. At $u = 10$, spin order dominates: $S(\pi,\pi) = 3.57$ vs. $N(\pi,\pi) = 0.13$. At $u = 0$, charge order reaches $N(\pi,\pi) = 6.38$ vs. $S(\pi,\pi) = 0.17$.

</div>
</div>

## arXiv:1910.01792 Fig. 3 — Pure Holstein ($u = 0$) Structure Factor and Energy vs. $\lambda$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig3.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig3.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 3):** The ground-state (a) charge structure factor $N(\pi, \pi)$ and (b) average energy per site $E/N$ as function of $\lambda$ in the Holstein model ($u = 0$). The open dots are obtained by NGSED iterations, while the stars are obtained by DQMC with temperature extrapolated to $T = 0$. The gray dashed lines indicate the adiabatic limit $\omega = 0$ results obtained by MFT, while the gray dotted line represents the charge structure factor $N(\pi, \pi)$ for the anti-adiabatic limit $\omega = \infty$ obtained by the attractive Hubbard model.

**gaussianx reproduction & limits:** On the 8-site periodic cluster ($N_{\max} = 8$ vs. $16$ on $4 \times 4$), `gaussianx` solves the pure Holstein model ($u = 0$) at $\omega \in \{0.2t, 0.5t, t, 5t\}$. It also plots the anti-adiabatic attractive Hubbard limit ($\omega = \infty$, $U_{\mathrm{eff}} = -2\lambda t$, dotted) and Appendix B adiabatic MFT ($\omega = 0$, dashed). As $\omega \to 0$, both $N(\pi,\pi)$ and $E/N$ approach the exact MFT curve. At $\omega = \infty$, exact $\mathrm{SO}(4)$ symmetry bounds $N(\pi,\pi) \le 3.65$. DQMC star baselines are not recomputed.

</div>
</div>

## arXiv:1910.01792 Fig. 4 — Brillouin-Zone Distribution of $S(\mathbf{q})$ and $N(\mathbf{q})$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 4](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig4.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 4](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig4.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 4):** (a, b) Distribution of (a) $S(\mathbf{q})$ and (b) $N(\mathbf{q})$ associated with the ground state obtained for $u = 10$, $\lambda = 4$ and $\omega = 5$. (c, d) Same as (a, b) but for $u = 0$. The $S(0,0) \equiv 0$ and $N(0,0) \equiv 16$ are not shown in the figure.

**gaussianx reproduction & limits:** Maps show structure factors on the 8-site tilted Brillouin zone (7 nonzero $\mathbf{q}$ vectors, tiled over $[0, 2\pi]^2$, omitting $\mathbf{q} = (0,0)$). At $u = 10$ and $\lambda = 4$, $S(\mathbf{q})$ peaks sharply at $(\pi, \pi)$ over a finite magnon background, while $N(\mathbf{q})$ stays small. At $u = 0$ and $\lambda = 4$, almost all weight sits in $N(\pi,\pi) = 7.46$ (out of $8$), with negligible $S(\mathbf{q})$.

</div>
</div>

## arXiv:1910.01792 Fig. 5 — Structure Factors, Phase Maps, and Excitation Gap ($\omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig5.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig5.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 5):** The ground-state $N(\pi, \pi)$ and $S(\pi, \pi)$ calculated for various $u$ values with (a) $\lambda = 2$ and (b) $\lambda = 4$. (c, d) Diagram of (c) $N(\pi, \pi)$ and (d) $S(\pi, \pi)$ as a function of both $u$ and $\lambda$. The dashed lines denote the anti-adiabatic critical line $u = 2\lambda$. (e, f) Energy gap per site $\Delta E / N$ as a function of $u$ for (e) $\lambda = 2$ and (f) $\lambda = 4$. The phonon frequency $\omega$ is set as $5t$ for all panels.

**gaussianx reproduction & limits:** We scan the 8-site tilted periodic cluster on a $10 \times 11$ grid, with dense cuts at $\lambda = 2, 4$ and deflated-Lanczos gaps $\Delta E/N$. The AFM–CDW boundary shifts below $u = 2\lambda$, to $u_c \approx 3.85$ ($\lambda = 2$) and $7.85$ ($\lambda = 4$). The CDW phase has exact two-fold checkerboard degeneracy ($\Delta E / N = 0$). In the AFM phase, a non-degenerate singlet gap opens, reaching $\Delta E / N = 0.0187\,t$ ($\lambda = 2$) and $0.0120\,t$ ($\lambda = 4$) at $u = 10$. On 8 sites, the narrow $4 \times 4$ intermediate windows A/B collapse to a sharp first-order crossing (see closed-shell 10-site cuts in Fig. 8).

</div>
</div>

## arXiv:1910.01792 Fig. 6 — Momentum-Resolved $\lambda_{\mathbf{q}}$ and $U_{\mathbf{q}}^{(\mathrm{eff})}$ ($\lambda = 4, \omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig6.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig6.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 6):** (a, b) Distribution of the ground-state $\lambda_{\mathbf{q}}$ and $U_{\mathbf{q}}^{(\mathrm{eff})}$ in the first Brillouin zone, for $\lambda = 4$, $\omega = 5$, and $u = 6, 7, 7.5, 8$, and $9$. (c) Distribution of $U_{\mathbf{q}}^{(\mathrm{eff})}$ for various $u$ values and $\lambda = 4$, $\omega = 5t$. The red bars represent $U_{\mathbf{q}}^{(\mathrm{eff})} > 0$, blue bars represent $U_{\mathbf{q}}^{(\mathrm{eff})} < 0$, and black bars represent $U_{\mathbf{q}}^{(\mathrm{eff})} = 0$. The lowest bar for each parameter set is always the $\mathbf{q} = 0$ case. The dashed line indicates the anti-adiabatic limit $u = 2\lambda$.

**gaussianx reproduction & limits:** Panels (a, b) show Voronoi Brillouin-zone maps of $\lambda_{\mathbf{q}}$ and $U_{\mathbf{q}}^{(\mathrm{eff})} = U - V_{\mathbf{q}}$ on all 8 momenta at $\lambda = 4, \omega = 5t$. Panel (c) plots the full spectrum across $u \in [0, 10]$. The $\mathbf{q} = (0,0)$ bar follows the anti-adiabatic line $U - 2\lambda t$ and crosses zero at $u = 8$ (black bar). Retarded screening lifts finite-$\mathbf{q}$ modes by up to $+3.0\,t$. As a result, $U_{\mathbf{q} \neq 0}^{(\mathrm{eff})}$ turns repulsive at $u \approx 6.5 < 2\lambda$ and shifts the AFM boundary below $u = 2\lambda$.

</div>
</div>

## arXiv:1910.01792 Fig. 7 — Hole Binding Energy $E_{\mathrm{bd}}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 7](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig7.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 7](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig7.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 7):** The binding energy as a function of $u$ for (a) $\lambda = 2$ and (b) $\lambda = 4$ and $\omega = 5$.

**gaussianx reproduction & limits:** We compute the hole binding energy $E_{\mathrm{bd}} = E(4, 4) + E(3, 3) - 2 E(4, 3)$ on the 8-site periodic cluster at $\omega = 5t$. Strong bipolaron binding at $u = 0$ ($E_{\mathrm{bd}} = -3.02\,t$ for $\lambda = 2$; $-6.53\,t$ for $\lambda = 4$) weakens linearly with $u$ in the CDW phase. It then flattens near $-0.2\text{ to }-0.5\,t$ in the AFM phase. One hole corresponds to $12.5\%$ doping on 8 sites, versus $6.25\%$ on $4 \times 4$.

</div>
</div>

## arXiv:1910.01792 Fig. 8 — $s$-Wave Pairing Correlations and 2D Phase Diagram ($\omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 8](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig8.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 and 10 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 8](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig8.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 8):** The pairing correlation calculated for half-filled Hubbard–Holstein model with (a) $\lambda = 1$, (b) $\lambda = 2$, (c) $\lambda = 3$, and (d) $\lambda = 4$ for various $u$s and $\omega = 5t$. (e) The phase diagram of the 2D Hubbard–Holstein model. The gray dashed line denotes the anti-adiabatic phase boundary $u = 2\lambda$.

**gaussianx reproduction & limits:** Panels (a–d) plot the phonon-dressed $s$-wave pair correlation $P_s$ (Eq. 24) on 8-site PBC (circles) and closed-shell 10-site PBC (dashed green). At weak coupling, the 10-site cluster reaches $P_s = 0.63$ at $\lambda = 2$. Panel (e) maps the order-parameter contrast $[N(\pi,\pi) - S(\pi,\pi)]/N$. Its $N(\pi,\pi) = S(\pi,\pi)$ boundary sits strictly below the anti-adiabatic $u = 2\lambda$ line.

</div>
</div>

## arXiv:1910.01792 Fig. 9 — Phonon-Frequency Dependence and $\omega = t$ Phase Maps

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 9](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig9.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 9](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig9.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 9):** (a) Charge and (b) spin structure factor as a function of dimensionless e-ph coupling $\lambda$ for $u = 8$ and $\omega = t, 2t, 4t, 8t$, and $16t$, respectively. Diagram of (c) $N(\pi, \pi)$ and (d) $S(\pi, \pi)$ as a function of both $u$ and $\lambda$. The dashed lines denote the anti-adiabatic critical line $u = 2\lambda$. The phonon frequency $\omega$ is set as $t$.

**gaussianx reproduction & limits:** On 8-site PBC, lowering the phonon frequency $\omega$ from $16t$ to $t$ sharpens the AFM-to-CDW transition. It also pushes the critical coupling $\lambda_c$ further above the anti-adiabatic line $\lambda = u/2 = 4$. In panels (c, d), the $\omega = t$ maps converged with warm-up show a sharp boundary and suppressed intermediate fluctuations.

</div>
</div>

## arXiv:1910.01792 Fig. 10 — Hole-Doped Structure Factors ($\omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 10](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig10.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 10 sites, 20% doping</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 10](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig10.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 10):** Structure factors $N(\pi, \pi)$ and $S(\pi, \pi)$ calculated for 12.5% doping: for various interaction parameters $u$ and (a) $\lambda = 2$, (b) $\lambda = 4$. The phonon frequency is $\omega = 5t$.

**gaussianx reproduction & limits:** We solve the spin-balanced 2-hole sector ($N_\uparrow = N_\downarrow = 4$, $D_e = 44{,}100$) on the 10-site tilted periodic cluster. This gives $20\%$ doping, versus $12.5\%$ for 2 holes on $4 \times 4$. Doping suppresses both $N(\pi,\pi)$ and $S(\pi,\pi)$ compared to half filling. Their crossings sit near $u \approx 3.5$ ($\lambda = 2$) and $u \approx 7.3$ ($\lambda = 4$).

</div>
</div>

## arXiv:1910.01792 Fig. 11 (Appendix A1) — Finite-Temperature Convergence vs. $\beta = 1/T$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. A1 (DQMC $4 \times 4$)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 11](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig11.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig11.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 4 × 4 FEFVM, 8-site NGSED</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 11](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig11.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. A1):** (a) Average energy $E/N$ and (b) structure factor $N(\pi, \pi)$ as a function of inverse temperature $\beta = 1/T$ for representative parameters $\lambda = 1$ and $\omega = 0.2, 1, 5$.

**gaussianx reproduction & limits:** `gaussianx` does not run DQMC. Instead, `gaussianx.models.holstein.cdw` (FEFVM) solves the $4 \times 4$ Holstein model across inverse temperatures $\beta \in [1, 28]$. Dotted lines mark $T = 0$ 8-site NGSED energy asymptotes. At $\beta = 28$, FEFVM gives $E/N = -2.795, -2.834, -2.943\,t$ and $N(\pi,\pi) = 8.12, 7.22, 5.62$. Published $4 \times 4$ DQMC asymptotes are $-2.80, -2.85, -3.06\,t$ and $8.2, 7.1, 4.6$. At $\omega = 0.2t$ and $\beta = 4$, FEFVM shows the known thermal polaron band-narrowing overshoot before relaxing monotonically to the $T \to 0$ plateau.

</div>
</div>

## arXiv:1910.01792 Fig. 12 (Appendix B1) — Adiabatic ($\omega = 0$) MFT CDW Gap

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. B1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 12](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig12.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig12.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx · 4 × 4 and 64 × 64 mean field</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 12](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig12.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig12.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. B1):** CDW gap $\Delta$ as a function of $\lambda$ in the adiabatic $\omega = 0$ limit, obtained by solving Eq. (B7).

**gaussianx reproduction & limits:** `gaussianx` solves the Appendix B gap equation $2\lambda N^{-1}\sum'_{\mathbf{k}\sigma} \tanh(\beta E_{\mathbf{k}}/2)/E_{\mathbf{k}} = 1$ directly. Solid and dashed curves show $4 \times 4$ ($\beta = 100$) and $64 \times 64$ (thermodynamic limit). On $4 \times 4$, the gap is $\Delta(\lambda = 1.0) = 1.409\,t$ and crosses $2.0\,t$ at $\lambda = 1.28$. This matches the printed curve.

</div>
</div>

## arXiv:1910.01792 Fig. 13 (Appendix C1) — Warm-Up Convergence at Small Frequency ($\omega = t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. C1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 13](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig13.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig13.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 13](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig13.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig13.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. C1):** (a) The average energy of ground state calculated for various $u$ values and fixed $\lambda = 2$. The orange (black) squares with dashed (solid) lines denote the final results without (with) a warm-up process. (b) The calculated spin (red) and charge (blue) structure factor for various $u$ values and $\lambda = 2$, with (solid) and without (dashed) the warm-up process. (c, d) The same as (a, b) but for $\lambda = 4$ instead.

**gaussianx reproduction & limits:** On 8-site PBC at $\omega = t$, `gaussianx` reproduces the local-minimum trapping. Direct starts at $\omega = t$ from small uniform $\lambda_{\mathbf{q}}$ (dashed) trap the solver in a higher-energy AFM basin. This occurs across $u \in [1, 3]$ ($\lambda = 2$) and $u \in [4, 7]$ ($\lambda = 4$). Ramping $\omega' = \alpha\omega$ and $g' = \sqrt{\alpha} g$ through $\alpha = 16 \to 8 \to 4 \to 2 \to 1$ (solid) reaches the lower-energy CDW ground state.

</div>
</div>

## arXiv:1910.01792 Fig. 14 (Appendix C2) — Effective Interaction $U_{\mathbf{q}}^{(\mathrm{eff})}$ at $\omega = t$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. C2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 14](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig14.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig14.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 14](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig14.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig14.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. C2):** Distribution of the effective interaction $U_{\mathbf{q}}^{(\mathrm{eff})}$ for various $u$ values, with fixed (a) $\lambda = 2$ and (b) $\lambda = 4$. The phonon frequency is fixed as $\omega = 1t$. The dashed line indicates the anti-adiabatic limit $u = 2\lambda$.

**gaussianx reproduction & limits:** Bars show the momentum spectrum of $U_{\mathbf{q}}^{(\mathrm{eff})}$ at $\omega = t$ from the warm-up states of Fig. 13. Stronger phonon retardation widens the spread between $U_{(0,0)}^{(\mathrm{eff})} = U - 2\lambda t$ and finite-$\mathbf{q}$ modes. That spread reaches $\sim 3.5\,t$ ($\lambda = 2$) and $\sim 6.5\,t$ ($\lambda = 4$). Both match the printed bar heights closely.

</div>
</div>

## arXiv:1910.01792 Fig. 15 (Appendix D1) — NGSED vs. Pure Gaussian NGS+GS Energies

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. D1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 15](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig15.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig15.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8-site NGSED, 4 × 4 NGS+GS</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 15](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig15.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig15.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. D1):** Comparison of the ground-state energies obtained by NGSED calculations (solid lines) and the NGS + Gaussian wavefunction ansatz (blue squares), for phonon energies $\omega = 0.2t$, $0.5t$, $t$ and $5t$.

**gaussianx reproduction & limits:** This test compares two `gaussianx` solvers on the pure Holstein model ($u = 0$). It pairs `gaussianx.models.ngsed` on 8-site PBC (solid brown) against `gaussianx.models.holstein.cdw` on $4 \times 4$ pure NGS+GS (blue squares). Both agree closely across all four phonon frequencies from $\lambda = 0.5$ to $5.0$. A small finite-size kinetic offset appears at $\lambda \le 1$ between the 8-site and $4 \times 4$ clusters.

</div>
</div>

## arXiv:1910.01792 Fig. 16 (Appendix E1) — FFLO Momentum and Real-Space Cooper-Pair Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. E1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 16](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig16.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig16.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 16](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig16.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig16.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. E1):** (a) The FFLO pairing correlation calculated in the intermediate regime, e.g. $\lambda = 1, u = 1.5$; $\lambda = 2, u = 3.3$; $\lambda = 3, u = 5.2$; and $\lambda = 4, u = 7.1$ respectively. (b) The real-space correlations of Cooper pairs as a function of distance, calculated for the same sets of parameters as (a).

**gaussianx reproduction & limits:** On the 8-site tilted periodic cluster ($\omega = 5t$), `gaussianx` evaluates phonon-dressed momentum pairing $P_{\mathbf{q}}^{(s)}$ (Eq. E2) and real-space correlations $\langle\Delta^{(s)\dagger}_{\mathbf{i}+\Delta\mathbf{r}}\Delta^{(s)}_{\mathbf{i}}\rangle$. Runs sit at the crossover points $u = 1.9, 3.8, 5.8, 7.8$ for $\lambda = 1, 2, 3, 4$. Zero-momentum pairing $P_{(0,0)}^{(s)}$ drops monotonically ($0.468 \to 0.448 \to 0.435 \to 0.428$) as $\lambda$ grows. Spatial correlations stay concentrated on the local site and its periodic images.

</div>
</div>

## arXiv:1910.01792 Fig. 17 (Appendix E2) — $d$-Wave and Extended-$s$-Wave Pairing Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. E2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 17](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig17.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig17.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 17](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig17.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig17.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. E2):** (a1–a4) $d$-wave and (b1–b4) extended-$s$-wave pairing correlations for $\lambda = 1, 2, 3$, and $4$, respectively.

**gaussianx reproduction & limits:** `gaussianx` computes phonon-dressed $d$-wave ($P_d$) and extended-$s$-wave ($P_{s^*}$) pairing correlations using Eq. (E5) on 8-site PBC ($\omega = 5t$). Across all four couplings, $P_d$ jumps from near zero in the CDW phase to $\approx 0.64$ in the AFM phase (published $\approx 0.62\text{–}0.65$). Meanwhile, $P_{s^*}$ rises smoothly with $u$, from $0.43, 0.32, 0.20, 0.12$ at $u = 0$ to $0.52\text{–}0.57$ at $u = 10$. Neither non-local channel peaks above the AFM baseline in the intermediate regime.

</div>
</div>

## Companion Benchmark — TD-NGSED Pump Dynamics (arXiv:2101.03495)

[`benchmarks/ngsed/reproduce_2101_03495.py`](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsed/reproduce_2101_03495.py) compares all 7 numerical figures (Figs. 2–8) of Wang, Shi, and Chen (Phys. Rev. X **11**, 041028, 2021; [arXiv:2101.03495](https://arxiv.org/abs/2101.03495)). It uses the Kählerized real-time TD-NGSED propagator `evolve_td_ngsed`.

!!! info "Compute Scale"
    - **Item:** arXiv:2101.03495 Figs. 2, 3, 4, 6, 7, 8 (doped $4 \times 4$ cluster, $N_\uparrow = N_\downarrow = 7$, $D_e = 1.31 \times 10^8$). Also Fig. 5 (8-site coupled Fock ED, $M = 10$ across 7 modes, $D_{\mathrm{tot}} \sim 9.5 \times 10^7$).
    - **Observation:** The paper ran doped $4 \times 4$ pump dynamics ($12.5\%$ doping) with multi-node Krylov propagation on TACC Frontera. Local runs use the $C_4$-symmetric 8-site tilted periodic cluster ($N = 8$, $N_\uparrow = N_\downarrow = 3$, $25\%$ doping, $D_e = 3{,}136$). At $\lambda = 4, \omega_0 = t_h$, the retarded CDW branch with spin fluctuations is the strict ground state near $u = 7.0$. Its energy is $E/N = -3.39133\,t_h$, versus $-3.38412\,t_h$ from uniform seeds. At $u = 6.6$, uniform strong-coupling seeds collapse to an immobile bipolaron ($E/N = -3.52621\,t_h, S(\pi,\pi) = 0.004$). Seeding the anisotropic CDW branch ($\lambda_{(\pi,\pi)} \approx 0.95 g/\omega_0$, $\lambda_{\mathbf{q}\neq 0,(\pi,\pi)} \approx 0.15 g/\omega_0$) gives $E/N = -3.47887\,t_h$. Also, `tilted_8` has momenta $(\pm\pi/2, \pm\pi/2), (\pi, 0), (0, \pi), (\pi, \pi)$ instead of $(\pi/2, 0)$ and $(\pi, \pi/2)$.
    - **Verification:** Evolving those anisotropic CDW states at the paper's parameters ($u = 6.6, 7.0$, $\lambda = 4$, $\omega_0 = t_h$) compares all main trends in Figs. 2–4 and 6–8. These include CDW melting, spin growth, $+176\%$ to $+191\%$ $d$-wave pairing gain, and a $-37\%$ to $-40\%$ drop in correlation length. They also include the 800 nm vs. 400 nm frequency trend and the $\omega_0 = t_h$ phonon Fourier peak. For Fig. 5, half-filled `tilted_8` ($N_\uparrow = N_\downarrow = 4$) is the **exact** cluster size of the paper. It matches published NGSED curves to 4 significant figures. Exact coupled Fock ED ($M = 5$) is checked on $2 \times 2$.
    - **Resolution:** Default local runs finish on `tilted_8` in about 11 min on CPU. Pass `--cluster` to run the full $4 \times 4$ ($N_\uparrow = N_\downarrow = 7$) HPC cluster.

!!! warning "Reproducibility Protocol — Unstated Protocol"
    - **Item:** arXiv:2101.03495 Eq. (2) Gaussian pump pulse width $\sigma$ and Fig. 8 Fourier-transform window.
    - **Observation:** The paper defines $\mathbf{A}(t) = A_0 \hat{e}_{\mathrm{pol}} \exp[-(t - t_0)^2 / (2\sigma^2)] \cos(\Omega t)$ with $\hat{e}_{\mathrm{pol}} = (\hat{x} + \hat{y})/\sqrt{2}$ and $\Omega = 4t_h$ ($\Omega = 5t_h$ in Fig. 5). However, neither the text nor the captions state the pulse width $\sigma$.
    - **Verification:** We swept $\sigma \in \{2.0, 2.5, 3.0\}\,t_h^{-1}$ on the exact 8-site half-filled Fig. 5 benchmark. At $\sigma = 2.5\,t_h^{-1}$, the ranges are $N(\pi,\pi) \in [0.121, 0.266]$, $S(\pi,\pi) \in [2.914, 3.592]$, $P^{(d)} \in [0.633, 0.681]$, and $P^{(s)} \in [0.059, 0.083]$. All four waveforms match printed Fig. 5 within $\lesssim 1\%$.
    - **Resolution:** All runs in Figs. 2–8 use $\sigma = 2.5\,t_h^{-1}$ and $t_0 = 0$. Fig. 8 applies a Hann-windowed post-pump FFT over $t \in [5, 50]\,t_h^{-1}$.

!!! danger "Published Erratum"
    - **Item:** arXiv:2101.03495 Fig. 4(c) y-axis label vs. caption and Fig. 4(e).
    - **Observation:** Printed Fig. 4(c) labels the y-axis $\xi / \xi_0$, yet the curves start at $\approx 0.85$ at $t = -10\,t_h^{-1}$. That is the unnormalized equilibrium correlation length $\xi_0 \approx 0.85$ lattice spacings. For $\Omega = 10t_h$, the curve settles at $\approx 0.68$. That matches the ratio $0.68 / 0.85 = 0.80$ in Fig. 4(e). The caption itself calls panel (c) "the correlation length $\xi$" and panel (e) "relative to their equilibrium values."
    - **Verification:** Comparing published Figs. 4(c) and 4(e) across $\Omega = 4t_h \dots 10t_h$ confirms that panel (c) plots unnormalized $\xi(t)$, despite its $\xi / \xi_0$ axis label.
    - **Resolution:** Our Fig. 4(c) plots normalized $\xi(t) / \xi_0$ starting at $1.0$. This matches both the printed axis label and Fig. 4(e).

### arXiv:2101.03495 Fig. 2 — Equilibrium Local-Moment Map and Light-Driven Dynamics

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig2.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig2.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 2):** (a) The square of local moment $\langle m_z^2 \rangle$ for different model parameters, subtracting off that for noninteracting electrons $\langle m_z^2 \rangle_0$. (b) The square of local moment $\langle m_z^2 \rangle$ (red) and the double occupation $\langle n_d \rangle$ as a function of $u$ for a fixed $\lambda = 4$, where $\langle m_z^2 \rangle_0$ is indicated by a horizontal dotted line. The two parameter sets used on right are marked as the dots in (a) and the dashed lines in (b). (c1–c2) The evolution of charge correlation $N(\pi,\pi)$ after a linear pump of various strengths $A_0$ ranging from 0.1 to 1 (denoted by different colors) with $\lambda = 4$ and (c1) $u = 6.6$ and (c2) $u = 7$, respectively. (d1–e2) The same as (c1–c2) but for (d1–d2) the spin correlation $S(\pi,\pi)$ and (e1–e2) the $d$-wave pairing susceptibility $P^{(d)}$.

**gaussianx reproduction & limits:** `gaussianx` runs Kählerized TD-NGSED on doped `tilted_8` ($N_\uparrow = N_\downarrow = 3$, $\omega_0 = t_h$, $\Omega = 4t_h$, $\sigma = 2.5\,t_h^{-1}$). Runs cover $t \in [-10, 50]\,t_h^{-1}$ across all 10 pump strengths $A_0 = 0.1, \dots, 1.0$. Panel (b) plots the global minimum (open symbols) and the anisotropic CDW-seeded branch (filled symbols, global minimum at $u = 7.0$) against $\langle m_z^2 \rangle_0 = 0.469$. At $A_0 = 0.8$, pumping melts $N(\pi,\pi)$ from $3.160 \to 1.522$ ($u = 6.6$) and $3.144 \to 1.463$ ($u = 7.0$). Spin order $S(\pi,\pi)$ rises from $0.177 \to 0.372$ (peak $0.395$) and $0.184 \to 0.274$ (peak $0.365$). Dressed pairing $P^{(d)}$ grows $2.76\times$ ($0.0458 \to 0.1264$) and $2.91\times$ ($0.0412 \to 0.1199$), and turns over at $A_0 = 1.0$.

</div>
</div>

### arXiv:2101.03495 Fig. 3 — $d$-Wave Correlation Length and Real-Space Pairing Distribution

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig3.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig3.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 3):** (a, b) Evolution of the correlation length $\xi$ of $d$-wave Cooper pairs renormalized by its equilibrium value $\xi_0$, obtained for (a) $u = 6.6$ and (b) $u = 7$, respectively. (c) The real-space distribution of $\langle \Delta_{\mathbf{r}}^{(d)\dagger} \Delta_{\mathbf{0}}^{(d)} \rangle$ for different $\mathbf{r}$ (considering translational invariance) evaluated at equilibrium, $t = -3t_h^{-1}$, $0$, and $3t_h^{-1}$, respectively. The upper and lower present the dynamics induced by two different pump strengths $A_0 = 0.5$ and $A_0 = 1$, respectively. The simulations are obtained for the $u = 6.6$ and $\lambda = 4$ system. (d) The same as (c) but for the $u = 7$ and $\lambda = 4$ system.

**gaussianx reproduction & limits:** Although total pairing $P^{(d)}$ grows $\sim 2.8\times$ (Fig. 2), the Ornstein–Zernike correlation length $\xi_d(t)/\xi_{d,0}$ drops monotonically with pump strength. For $A_0 \ge 0.5$, it falls to $0.596$ at $u = 6.6$ ($\xi_{d,0} = 0.759$) and $0.627$ at $u = 7.0$ ($\xi_{d,0} = 0.721$). This confirms that light-enhanced $d$-wave pairing stays short-ranged and fluctuating. The $5 \times 5$ real-space plus-plaquette maps (tiled from `tilted_8`) match the equilibrium sign pattern: positive at $\mathbf{r} = (0,0)$ and $(\pm 1,0)/(0,\pm 1)$, negative (blue) at $(\pm 1,\pm 1)$. From $t = -3$ to $+3\,t_h^{-1}$, on-site pairing strengthens while nonlocal off-site correlations fade.

</div>
</div>

### arXiv:2101.03495 Fig. 4 — Pump-Frequency Dependence ($\Omega = t_h \dots 10t_h$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 4](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig4.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 4](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig4.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 4):** (a–c) Evolution of the (a) charge correlation $N(\pi,\pi)$, (b) the $d$-wave pairing susceptibility $P^{(d)}$, and (c) the correlation length $\xi$, at fixed pump strength $A_0 = 0.8$ but with different pump frequencies $\Omega$. (d, e) The postpump (d) pairing correlation $P^{(d)}$ and (e) correlation length $\xi$ averaged between time $t = 10\text{–}30\,t_h^{-1}$ for different pump frequencies, relative to their equilibrium values.

**gaussianx reproduction & limits:** Ten TD-NGSED runs scan pump frequency $\Omega = 1, 2, \dots, 10\,t_h$ ($0.35\text{–}3.5\,\mathrm{eV}$ for $t_h = 350\,\mathrm{meV}$) at $u = 7.0, \lambda = 4, \omega_0 = t_h, A_0 = 0.8$. At the parametric phonon resonance $\Omega = 2\omega_0 = 2t_h$, CDW melting is strongest ($N(\pi,\pi): 3.14 \to 0.57$). There, $\xi/\xi_0$ dips to $0.37$ at $t \approx 0$ (post-pump mean $0.612$). From $\Omega = 3t_h$ to $10t_h$, pairing gain falls monotonically from $3.07\times$ ($2.91\times$ at $4t_h$, 800 nm). It drops to $1.06\times$ at $9t_h$ (400 nm) and $1.01\times$ at $10t_h$. Over the same range, $\xi/\xi_0$ recovers monotonically from $0.625$ to $0.971$.

</div>
</div>

### arXiv:2101.03495 Fig. 5 (Appendix A) — 8-Site Exact TD-NGSED Benchmark vs. Coupled Fock ED

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig5.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8-site TD-NGSED, 2 × 2 Fock check</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig5.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 5):** Time evolution of the charge structure factor (blue curve), spin structure factor (red curve), $d$-wave pairing susceptibility (green curve), and $s$-wave pairing susceptibility (orange curve), for a pump pulse with $A_0 = 0.4$ and frequency $\Omega = 5t_h$. The solid and dotted lines denote the results obtained by NGSED and the standard ED (with maximal phonon number $M = 10$), respectively. The inset guides the eye for the pump pulse.

**gaussianx reproduction & limits:** This run uses the **exact** published cluster: half-filled `tilted_8` ($N = 8$, $4\uparrow + 4\downarrow$). Model and pump parameters are $U = 8t_h, \omega_0 = 5t_h, g = t_h, A_0 = 0.4, \Omega = 5t_h, \sigma = 2.5\,t_h^{-1}$ over $t \in [-14, 16]\,t_h^{-1}$. Equilibrium values are $N(\pi,\pi) = 0.1324$, $S(\pi,\pi) = 3.5582$, $P^{(d)} = 0.6470$, and $P^{(s)} = 0.0657$. Driven ranges are $N(\pi,\pi) \in [0.1205, 0.2656]$, $S(\pi,\pi) \in [2.9138, 3.5915]$, $P^{(d)} \in [0.6329, 0.6812]$, and $P^{(s)} \in [0.0586, 0.0827]$. All four curves match printed NGSED closely, and undriven energy drift stays below $\max|\Delta E|/N = 2.01 \times 10^{-9}$. Eight-site coupled Fock ED ($M = 10$, 7 modes) has dimension $\sim 9.5 \times 10^7$. Instead, the inset checks Kählerized TD-NGSED against exact Fock ED ($M = 5$) on $2 \times 2$ at the same parameters. Peak errors are $\max|\Delta S(\pi,\pi)| = 3.21 \times 10^{-4}$, $\max|\Delta P^{(d)}| = 4.22 \times 10^{-4}$, and $\max|\Delta P^{(s)}| = 1.48 \times 10^{-4}$.

</div>
</div>

### arXiv:2101.03495 Fig. 6 (Appendix C) — Spin and Charge Dynamics at Non-Nesting Momenta

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig6.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig6.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 6):** Dynamics of $N(\mathbf{q}, t)$ and $S(\mathbf{q}, t)$ for other momenta [left to right: $(\pi/2, 0)$, $(\pi, 0)$, $(\pi/2, \pi/2)$, and $(\pi, \pi/2)$] not shown in the main text. The upper two rows are obtained for parameter Set 1, while the lower two rows are for parameter Set 2.

**gaussianx reproduction & limits:** Panels plot $N(\mathbf{q}, t)$ (blue) and $S(\mathbf{q}, t)$ (red) at the four non-nesting momenta of `tilted_8`: $(\pi/2, \pi/2)$, $(\pi, 0)$, $(\pi/2, -\pi/2)$, and $(0, \pi)$. Top rows show Set 1 ($u = 6.6$) and bottom rows show Set 2 ($u = 7.0$), for all 10 pump strengths $A_0 = 0.1, \dots, 1.0$. As the $(\pi,\pi)$ CDW melts (Fig. 2), the $\sum_{\mathbf{q}} N(\mathbf{q})$ sum rule pushes charge weight into every non-nesting momentum. Meanwhile, spin weight moves from $(\pm\pi/2, \pm\pi/2)$ to $(\pi, 0)/(0, \pi)$ and $(\pi, \pi)$.

</div>
</div>

### arXiv:2101.03495 Fig. 7 (Appendix C) — Charge Correlation Length $\xi_{\mathrm{CDW}}(t)/\xi_0$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 7](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig7.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 7](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig7.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 7):** Evolution of the correlation length $\xi$ of the charge structure factor renormalized by its equilibrium value $\xi_0$, obtained for (upper) $u = 6.6$ and (lower) $u = 7$, respectively.

**gaussianx reproduction & limits:** `gaussianx` evaluates the charge Ornstein–Zernike correlation length $\xi_{\mathrm{CDW}}(t) = |\delta\mathbf{q}|^{-1}\sqrt{\max(N(\pi,\pi)/N((\pi,\pi)-\delta\mathbf{q}) - 1, 0)}$ on `tilted_8`. Equilibrium lengths are $\xi_{\mathrm{CDW},0} = 2.216$ ($u = 6.6$) and $2.175$ ($u = 7.0$). After the pump arrives ($A_0 \ge 0.5$), $\xi_{\mathrm{CDW}}$ drops to $0.28\text{–}0.40\,\xi_0$ ($u = 6.6$) and $0.24\text{–}0.35\,\xi_0$ ($u = 7.0$) during $t \in [10, 30]\,t_h^{-1}$. Both CDW amplitude and spatial charge coherence melt together.

</div>
</div>

### arXiv:2101.03495 Fig. 8 (Appendix D) — Post-Pump Fourier Spectra of $N(\pi,\pi)$ and $S(\pi,\pi)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 8](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig8.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 vs 16 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 8](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig8.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 8):** Fourier spectra for the pump-induced evolution of $N(\pi,\pi)$ and $S(\pi,\pi)$ for (left) $u = 6.6$, (right) $u = 7$, and different pump strengths shown in the main text.

**gaussianx reproduction & limits:** Maps show Hann-windowed Fourier spectra over $t \in [5, 50]\,t_h^{-1}$ for $N(\pi,\pi)(t) - \bar{N}$ ("charge") and $S(\pi,\pi)(t) - \bar{S}$ ("spin"). Axes span pump strength $A_0 = 0.1, \dots, 1.0$ and frequency $\omega \in [0, 10]\,t_h$. At both $u = 6.6$ and $u = 7.0$, most weight sits near and below the bare phonon frequency $\omega_0 = t_h$ (green arrow). The charge channel shows strong phonon softening that varies with $A_0$, while the spin channel shows weaker low-frequency modulation.

</div>
</div>

---

## Beyond-ED Extension: Non-Gaussian Matrix Product States (NGSMPS)

See the [Jiang & Shi comparison](jiang_2026_ngsmps.md) for smaller chains and cylinders with exact electrons and a separate MPS implementation.
