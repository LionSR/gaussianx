# Finite-Temperature Holstein Coexistence and Lattice BCS (arXiv:1912.11907)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, E. Demler, and J. I. Cirac, *Variational Approach for Many-Body Systems at Finite Temperature*, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907](https://arxiv.org/abs/1912.11907).

**gaussianx modules:** `gaussianx.models.holstein.two_sublattice`, `gaussianx.models.holstein.sublattice`, `gaussianx.models.holstein.branch`, `gaussianx.observable.coexistence`, `gaussianx.observable.response`, `gaussianx.dynamics` · **Benchmark scripts:** [benchmarks/coexistence](https://github.com/LionSR/gaussianx/tree/main/benchmarks/coexistence), [benchmarks/shi_bcs](https://github.com/LionSR/gaussianx/tree/main/benchmarks/shi_bcs), [benchmarks/temperature](https://github.com/LionSR/gaussianx/tree/main/benchmarks/temperature), [benchmarks/domains](https://github.com/LionSR/gaussianx/tree/main/benchmarks/domains), [benchmarks/response](https://github.com/LionSR/gaussianx/tree/main/benchmarks/response)

**Coverage (`arXiv:1912.11907`):** **3 / 3** numerical figures (5 dedicated 1-to-1 panel cards covering Figs. 1(a,b), 2, 3(a–d)) · **0** numerical tables · **0** schematics · **4** protocol/convention findings highlighted below.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:1912.11907 (3 / 3 numerical figures reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1(a) | Finite-temperature 2D Holstein phase diagram ($\omega_b/t = 10$, $50\times 50$) | Reproduced (1-to-1) |
    | Fig. 1(b) | Free-energy branches & first-order SC–CDW coexistence | Reproduced (1-to-1) |
    | Fig. 2 | Half-filled $50\times 50$ attractive Hubbard ($U/t = -2$) BCS transition & $\Delta(T)$ | Reproduced (1-to-1) |
    | Fig. 3(a–d) | Real-space domain-wall coexistence & temperature response susceptibilities | Reproduced (1-to-1) |

This benchmark reproduces the fixed-temperature free-energy variational method (FEFVM) of Shi, Demler, and Cirac (2020) for two systems on periodic square lattices: the half-filled attractive Hubbard model at interaction $U/t = -2$ ($50 \times 50$ sites) and the finite-temperature spinful Holstein model at phonon frequency $\omega_b/t = 10$ ($50 \times 50$ two-sublattice Bloch states and $8 \times 8$ to $32 \times 32$ unrestricted real-space states). All comparisons check digitized vector curves from the arXiv source figures (`fig0.pdf`, `fig1.pdf`, `fig2.pdf`, corresponding to Figs. 1, 2, and 3 in the published Letter) against converged gaussianx roots and real-space fixed points.

## Figure 1(a) — Finite-temperature Holstein phase diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1912.11907 Fig. 1(a)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1(a)](../../assets/benchmarks/shi_2020_thermal/orig_fig1a_phase.webp)](../../assets/benchmarks/shi_2020_thermal/orig_fig1a_phase.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1(a)](../../assets/benchmarks/shi_2020_thermal/repro_fig1a_boundaries.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig1a_boundaries.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1912.11907 Fig. 1(a)):** Phase diagrams for the Holstein model in a $50 \times 50$ lattice for $\omega_b/t = 10$ and $\nu = 0.6$. The inset displays the filling factor $\nu$ as a function of the chemical potential at the point $P$, where $g/t = 5$, $T/t = 0.2$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates three phase-boundary criteria on 68 temperature cuts of the $50 \times 50$ Holstein model at $\omega_b/t = 10$ and per-spin filling $\nu = 0.60$ in the two-sublattice family (ansatz ii), overlaid against digitized vector vertices of the published blue and red curves.
- **Agreement:** Across all 21 digitized blue vertices, the zero of the finite difference $\mu(0.60) - \mu(0.59)$ matches the printed blue stroke within $0.0047$ in $g/t$ (median error $0.0009$). Lattice-size controls from $L = 20$ to $80$ shift every boundary by less than $10^{-7}$ for $L \ge 40$, ruling out finite-size effects.
</div>
</div>

!!! warning "Reproducibility Protocol — Phase-Boundary Criterion (Fig. 1a)"
    The printed blue stroke tracks the raw finite-difference zero $\mu(0.60) - \mu(0.59) = 0$; the true CDW–SC common-tangent endpoint at $\nu = 0.60$ lies up to $0.53$ lower in $g/t$ at low temperature ($g/t = 3.8127$ at $T = 0$ vs. $4.3364$ for the increment zero) and merges with the increment criterion only above $T/t \approx 0.66$. The printed red stroke tracks the uniform pairing temperature from $g/t = 3$ to $6$, sitting $0.008$–$0.023$ above the converged pairing onset across all 29 red vertices.

## Figure 1(b) — Real-space CDW–SC phase-separated domains

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1912.11907 Fig. 1(b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1(b)](../../assets/benchmarks/shi_2020_thermal/orig_fig1b_domains.webp)](../../assets/benchmarks/shi_2020_thermal/orig_fig1b_domains.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1(b)](../../assets/benchmarks/shi_2020_thermal/repro_fig1b_domains.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig1b_domains.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1912.11907 Fig. 1(b)):** Phase separations at $P$ ($g/t = 5$, $T/t = 0.2$) for $\nu = 0.56$ (left panel) and $\nu = 0.6$ (right panel) in a $20 \times 20$ lattice. The first and second rows display the electron density and the SC order parameter.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx solves unrestricted real-space fixed-filling states at point $P$ ($g/t = 5$, $T/t = 0.2$, $\omega_b/t = 10$) for per-spin fillings $\nu = 0.56$ and $\nu = 0.60$ on $L = 20$ (with finite-size scaling on $L = 8$–$32$), displaying site-resolved per-spin density and pairing maps alongside free-energy scaling against $1/L$.
- **Agreement:** Every non-uniform seed converges to coexisting checkerboard (per-spin density $0.08$–$0.92$) and superconducting domains whose free energy on $20 \times 20$ lies $0.0223$ ($\nu = 0.56$) and $0.0080$ ($\nu = 0.60$) per site below the uniform superconductor, and $0.0044$ and $0.0046$ above the bulk common tangent; the excess scales as $1/L$ with wall tension $\sigma \approx 0.046\,t$.
</div>
</div>

!!! warning "Reproducibility Protocol — Bare vs. Polaron-Dressed Pair Amplitude (Fig. 1b)"
    Domain geometry is nearly degenerate (stripes and droplets differ by $\le 10^{-3}$ in free energy). Calibration of the published contour levels shows that the printed pair map plots the bare Gaussian anomalous density $|F_{ii}|$ (computed max $0.416$–$0.428$ vs. implied $0.4225 \pm 0.0011$), whereas the polaron-dressed physical pair amplitude $|\langle c_{i\downarrow} c_{i\uparrow} \rangle|$ plotted in the `gaussianx` panel stays at or below $0.281$.

## Figure 2 — Lattice BCS free-energy flow vs imaginary-time evolution

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1912.11907 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/shi_2020_thermal/orig_fig2_bcs.webp)](../../assets/benchmarks/shi_2020_thermal/orig_fig2_bcs.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/shi_2020_thermal/repro_fig2_bcs.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig2_bcs.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1912.11907 Fig. 2):** Lattice BCS Model: $s$-wave order parameter (a) and free energy density (b) as a function of the temperature $T/t$, for $U/t = -2$ and a $50 \times 50$ lattice at half filling. The red curve gives the result of the FEFVM, which is on top of the mean field result in the thermodynamic limit. The black dashed line and the green curve (see insert) correspond to the ITVM for a symmetry-breaking field with $\epsilon = 10^{-8}, 10^{-12}$, respectively.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx runs the fixed-temperature FEFVM and imaginary-time variational method (ITVM, symmetry-breaking fields $\epsilon = 10^{-8}, 10^{-12}$) on the half-filled $50 \times 50$ attractive Hubbard lattice ($U/t = -2$) across $T/t \in [0, 0.30]$.
- **Agreement:** Fixed-temperature FEFVM and exact finite-size $50 \times 50$ BCS agree to $1.9 \times 10^{-10}$ in gap and $3 \times 10^{-14}$ in free energy ($T_c = 0.205588$, $|\Delta_s(0)| = 0.376089$, shifted $f(0) - U/4 = -1.638860$). Published PDF marker centers agree to $1.7 \times 10^{-5}$ in gap through $T/t = 0.195$ and $1.6 \times 10^{-6}$ in shifted free energy across all 60 markers; both ITVM inset curves agree within $1.9 \times 10^{-5}$ in gap and $9 \times 10^{-7}$ in free energy.
</div>
</div>

!!! warning "Reproducibility Protocol — Critical Slowing Down Near $T_c$ (Fig. 2)"
    Near the transition ($T/t = 0.205, 0.210, 0.215$), the printed markers show a finite tail ($0.0540, 0.0138, 0.0024$) above the converged values ($0.03496, 0, 0$), consistent with slow critical relaxation ($\tau = 7910$ needed at $T = 0.205$).

## Figure 3(a,b) — Temperature cuts of gaps and filling response

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1912.11907 Fig. 3(a,b)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3(a,b)](../../assets/benchmarks/shi_2020_thermal/orig_fig3ab_temperature.webp)](../../assets/benchmarks/shi_2020_thermal/orig_fig3ab_temperature.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3(a,b)](../../assets/benchmarks/shi_2020_thermal/repro_fig3ab_temperature.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig3ab_temperature.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1912.11907 Fig. 3(a,b)):** The SC order parameters and the compressibility along three vertical lines in Fig. 1 obtained using homogeneous Ansaetze. Negative compressibility indicates thermodynamically unstable states and corresponds to phase separation.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes uniform and staggered reference gaps $|\Delta_0|/t$, $|\Delta_\pi|/t$ and compressibility diagnostics along $g/t = 4.3, 4.7, 5$ at $\nu = 0.60$ on $50 \times 50$ ($\omega_b/t = 10$), overlaid on 778 digitized vector points.
- **Agreement:** At $g/t = 5$, $|\Delta_0|$ agrees within $1.65 \times 10^{-4}$ through $T/t = 0.99$ and $|\Delta_\pi|$ within $1.23 \times 10^{-4}$ across all temperatures. All 295 matched signs in panel (b) agree with the finite increment $D = \mu(0.60) - \mu(0.59)$ (at $g = 5, T = 0.2$, $D = -0.041187$ vs $-0.041186$ digitized).
</div>
</div>

!!! warning "Reproducibility Protocol — Finite Increment vs. Compressibility Derivative & $g/t = 4.3$ Gap (Fig. 3a, b)"
    Panel (b) matches the raw finite increment $D = \mu(0.60) - \mu(0.59)$ while differing from the local derivative $0.01\,\partial_\nu\mu$ ($-0.06932$ at $g = 5, T = 0.2$; 38 points disagree in sign with the local derivative). Two discrepancies remain: at $g/t = 4.3$, `gaussianx` finds zero staggered gap (up to $0.0381$ in the print) because the mixed-order branch merges into the uniform root at $\nu_* \approx 0.59945 < 0.60$; at $g/t = 4.7, T/t = 0.2$, converged gaps are $(1.6091, 0.1098)$ vs. $(1.5906, 0.1288)$ printed.

## Figure 3(c,d) — Filling dependence and CDW–SC common tangent

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1912.11907 Fig. 3(c,d)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3(c,d)](../../assets/benchmarks/shi_2020_thermal/orig_fig3cd_filling.webp)](../../assets/benchmarks/shi_2020_thermal/orig_fig3cd_filling.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3(c,d)](../../assets/benchmarks/shi_2020_thermal/repro_fig3cd_coexistence.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig3cd_coexistence.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1912.11907 Fig. 3(c,d)):** The SC order parameters, the free energy, and the chemical potential versus the filling factor $\nu$ for $\omega_b/t = 10$, $g/t = 5$, $T/t = 0.2$. All plots have been obtained with the homogeneous Ansatz.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates filling profiles of $\Delta_0$, $\Delta_\pi$, chemical potential $\mu$, and shifted free energy $f_s = f + 10\nu$ on $50 \times 50$ at $g/t = 5$, $T/t = 0.2$, $\omega_b/t = 10$, comparing 34 continued mixed-order solutions and the uniform superconducting branch against digitized vertices.
- **Agreement:** Across the ten matched fillings $\nu = 0.51$–$0.60$, maximum absolute deviations from the vector strokes are $8.3 \times 10^{-4}$ for $\Delta_0$, $5.1 \times 10^{-4}$ for $\Delta_\pi$, $2.9 \times 10^{-4}$ for $\mu$, and $4.0 \times 10^{-5}$ for $f_s$ (at $\nu = 0.60$, $\mu = -4.792552$ vs $-4.792562$ digitized).
- **Scope & limits:** The reoptimized two-phase common tangents join $\nu_{\mathrm{CDW}} = 0.500005$ to $\nu_{\mathrm{SC}} = 0.686336$ (and particle–hole image $0.313664$ to $0.499995$), matching the tangent reconstructed from the printed vector curves ($0.314$ and $0.686 \pm 0.001$) while refining the text's approximate $0.35$–$0.65$ interval. Every mixed-order solution has negative $d\mu/d\nu$ and lies above the two-phase line (by $0.0151$ in grand potential at the crossing).

</div>
</div>

## Extension — Local checkerboard stiffness and common-tangent intervals

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (implicit response & common tangents)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Charge Stiffness and Coexistence](../../assets/benchmarks/shi_2020_thermal/repro_fig1_charge_stiffness.webp)](../../assets/benchmarks/shi_2020_thermal/repro_fig1_charge_stiffness.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx extension & limits:**

- **Setup:** Matrix-free implicit-response calculations (`gaussianx.observable.response`) evaluate the local checkerboard stiffness $(\partial b/\partial r)_\nu$ at $g/t = 4.3, \nu = 0.60$ (left), local slope $\partial_\nu\mu$ vs finite secant $[\mu(0.60) - \mu(0.59)]/0.01$ (middle), and six reoptimized CDW–SC common-tangent intervals at $g/t = 4.3, 4.7, 5$ and $T/t = 0.2, 0.5$ (right) on $50 \times 50$.
- **Agreement:** Implicit GMRES response derivatives match extrapolated centered finite differences to $1.6 \times 10^{-10}$ (mixed) and $8.6 \times 10^{-9}$ (uniform SC) at an order-of-magnitude lower runtime. Along $g/t = 4.3, \nu = 0.60$, the uniform state keeps positive local stiffness throughout $T/t \in [0.20, 0.63]$ with a minimum of $8.585 \times 10^{-4}$ near $T/t = 0.5379$, yet the common-tangent mixture still lowers the free energy by $2.42 \times 10^{-3}\,t$ ($T = 0.2$) and $1.05 \times 10^{-3}\,t$ ($T = 0.5$).
- **Scope & limits:** No published figure is paired; these diagnostics extend arXiv:1912.11907 to separate local spinodal stability from global two-phase coexistence on the $50 \times 50$ lattice.

</div>
</div>
