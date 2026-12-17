# Finite-Temperature Holstein Coexistence and Lattice BCS (arXiv:1912.11907)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, E. Demler, and J. I. Cirac, *Variational Approach for Many-Body Systems at Finite Temperature*, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907](https://arxiv.org/abs/1912.11907).

**gaussianx modules:** `gaussianx.models.holstein.two_sublattice`, `gaussianx.models.holstein.sublattice`, `gaussianx.models.holstein.branch`, `gaussianx.observable.coexistence`, `gaussianx.observable.response`, `gaussianx.dynamics` · **Benchmark scripts:** [benchmarks/coexistence](https://github.com/LionSR/gaussianx/tree/main/benchmarks/coexistence), [benchmarks/shi_bcs](https://github.com/LionSR/gaussianx/tree/main/benchmarks/shi_bcs), [benchmarks/temperature](https://github.com/LionSR/gaussianx/tree/main/benchmarks/temperature), [benchmarks/domains](https://github.com/LionSR/gaussianx/tree/main/benchmarks/domains), [benchmarks/response](https://github.com/LionSR/gaussianx/tree/main/benchmarks/response)

**Coverage (`arXiv:1912.11907`):** **3 / 3** numerical figures (5 dedicated 1-to-1 panel cards covering Figs. 1(a,b), 2, 3(a–d)) · **0** numerical tables · **0** schematics · **4** protocol/convention findings highlighted below.

**Compute:** Single CPU workstation & 16-core CPU node (float64) · $50 \times 50$ $O(N \log N)$ Bloch sweeps: 6.4 CPU-h for 68 Fig. 1(a) boundary cuts, 228–262 s/cut for Fig. 3 temperature cuts ($\le 448\,\text{MiB}$ peak RAM), 66–85 ms implicit GMRES slopes · unrestricted real-space domains (16 cores): 0.134 s/step ($20 \times 20$) to 1.59 s/step ($32 \times 32$, up to ~6 h).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:1912.11907 (3 / 3 numerical figures reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1(a) | Finite-temperature 2D Holstein phase diagram ($\omega_b/t = 10$, $50\times 50$) | Reproduced (1-to-1) |
    | Fig. 1(b) | Free-energy branches & first-order SC–CDW coexistence | Reproduced (1-to-1) |
    | Fig. 2 | Half-filled $50\times 50$ attractive Hubbard ($U/t = -2$) BCS transition & $\Delta(T)$ | Reproduced (1-to-1) |
    | Fig. 3(a–d) | Real-space domain-wall coexistence & temperature response susceptibilities | Reproduced (1-to-1) |

This benchmark reproduces the fixed-temperature free-energy variational method (FEFVM) of Shi, Demler, and Cirac (2020) on periodic square lattices. It tests two models: the half-filled attractive Hubbard model ($U/t = -2$, $50 \times 50$ sites) and the finite-temperature spinful Holstein model ($\omega_b/t = 10$). For the Holstein model, `gaussianx` solves $50 \times 50$ two-sublattice Bloch states and $8 \times 8$ to $32 \times 32$ unrestricted real-space states. We digitize vector curves from the arXiv source PDFs (`fig0.pdf`, `fig1.pdf`, `fig2.pdf`, corresponding to Figs. 1, 2, and 3 in the Letter). We compare them against converged `gaussianx` roots and real-space fixed points.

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

- **Setup:** `gaussianx` tests three phase-boundary criteria on 68 temperature cuts of the $50 \times 50$ Holstein model ($\omega_b/t = 10$, per-spin filling $\nu = 0.60$). It uses the two-sublattice family (ansatz ii) and overlays digitized vertices from the printed blue and red curves.
- **Agreement:** Across all 21 blue vertices, the finite-difference zero $\mu(0.60) - \mu(0.59) = 0$ matches the printed blue curve within $0.0047$ in $g/t$ (median $0.0009$). Lattice checks from $L = 20$ to $80$ shift every boundary by less than $10^{-7}$ for $L \ge 40$. Finite-size effects are negligible.
</div>
</div>

!!! warning "Reproducibility Protocol — Phase-Boundary Criterion (Fig. 1a)"
    The printed blue curve tracks the raw finite-difference zero $\mu(0.60) - \mu(0.59) = 0$. At low temperature, the true CDW–SC common-tangent endpoint at $\nu = 0.60$ sits up to $0.53$ lower in $g/t$. At $T = 0$, it lies at $g/t = 3.8127$, compared to $4.3364$ for the increment zero. The two criteria merge only above $T/t \approx 0.66$. The printed red curve tracks the uniform pairing temperature from $g/t = 3$ to $6$. Across all 29 red vertices, it sits $0.008$–$0.023$ above the converged pairing onset.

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

- **Setup:** `gaussianx` solves unrestricted real-space states at fixed filling for point $P$ ($g/t = 5$, $T/t = 0.2$, $\omega_b/t = 10$). It runs per-spin fillings $\nu = 0.56$ and $0.60$ on $L = 20$, with size scaling across $L = 8$–$32$. The panels show local per-spin density maps, pairing maps, and free-energy scaling against $1/L$.
- **Agreement:** Every non-uniform seed forms coexisting checkerboard CDW (per-spin density $0.08$–$0.92$) and SC domains. On $20 \times 20$, their free energy per site lies $0.0223$ ($\nu = 0.56$) and $0.0080$ ($\nu = 0.60$) below the uniform superconductor. It sits $0.0044$ and $0.0046$ above the bulk common tangent. This excess scales as $1/L$ with domain-wall tension $\sigma \approx 0.046\,t$.
</div>
</div>

!!! warning "Reproducibility Protocol — Bare vs. Polaron-Dressed Pair Amplitude (Fig. 1b)"
    Domain shapes are nearly degenerate: stripes and droplets differ by at most $10^{-3}$ in free energy. Contour calibration shows that the printed pair map plots the bare Gaussian anomalous density $|F_{ii}|$. Our computed maximum of $|F_{ii}|$ is $0.416$–$0.428$. That matches the printed contour level $0.4225 \pm 0.0011$. By contrast, the polaron-dressed pair amplitude $|\langle c_{i\downarrow} c_{i\uparrow} \rangle|$ plotted in `gaussianx` stays at or below $0.281$.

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

- **Setup:** `gaussianx` runs both FEFVM and the imaginary-time variational method (ITVM) on the half-filled $50 \times 50$ attractive Hubbard lattice ($U/t = -2$, $T/t \in [0, 0.30]$). ITVM uses symmetry-breaking fields $\epsilon = 10^{-8}$ and $10^{-12}$.
- **Agreement:** FEFVM matches exact $50 \times 50$ BCS to $1.9 \times 10^{-10}$ in gap and $3 \times 10^{-14}$ in free energy. It gives $T_c = 0.205588$, $|\Delta_s(0)| = 0.376089$, and shifted free energy $f(0) - U/4 = -1.638860$. Across all 60 printed PDF markers, shifted free energies match to $1.6 \times 10^{-6}$, and gaps match to $1.7 \times 10^{-5}$ through $T/t = 0.195$. Both ITVM inset curves agree within $1.9 \times 10^{-5}$ in gap and $9 \times 10^{-7}$ in free energy.
</div>
</div>

!!! warning "Reproducibility Protocol — Critical Slowing Down Near $T_c$ (Fig. 2)"
    Near $T_c$ ($T/t = 0.205, 0.210, 0.215$), the printed markers retain a tail ($0.0540, 0.0138, 0.0024$) above our converged gaps ($0.03496, 0, 0$). Slow critical relaxation explains this tail: reaching convergence at $T = 0.205$ requires flow time $\tau = 7910$.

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

- **Setup:** `gaussianx` computes uniform and staggered gaps $|\Delta_0|/t$ and $|\Delta_\pi|/t$, plus compressibility diagnostics, on the $50 \times 50$ lattice ($\omega_b/t = 10$, $\nu = 0.60$). Runs scan couplings $g/t = 4.3, 4.7, 5$ and overlay 778 digitized vector points.
- **Agreement:** At $g/t = 5$, $|\Delta_0|$ matches within $1.65 \times 10^{-4}$ up to $T/t = 0.99$, and $|\Delta_\pi|$ matches within $1.23 \times 10^{-4}$ at all temperatures. In panel (b), all 295 matched signs agree with the finite increment $D = \mu(0.60) - \mu(0.59)$. At $g = 5$ and $T = 0.2$, we get $D = -0.041187$ vs. $-0.041186$ digitized.
</div>
</div>

!!! warning "Reproducibility Protocol — Finite Increment vs. Compressibility Derivative & $g/t = 4.3$ Gap (Fig. 3a, b)"
    Panel (b) matches the finite increment $D = \mu(0.60) - \mu(0.59)$, not the local slope $0.01\,\partial_\nu\mu$. At $g = 5$ and $T = 0.2$, that slope is $-0.06932$, and 38 points have opposite sign from the printed curve. Two gaps also differ. At $g/t = 4.3$, `gaussianx` gets zero staggered gap (printed: up to $0.0381$). There, the mixed-order branch merges into the uniform root at $\nu_* \approx 0.59945 < 0.60$. At $g/t = 4.7$ and $T/t = 0.2$, our converged gaps are $(1.6091, 0.1098)$ vs. $(1.5906, 0.1288)$ printed.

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

- **Setup:** The system is the $50 \times 50$ lattice at $g/t = 5$, $T/t = 0.2$, and $\omega_b/t = 10$. `gaussianx` scans filling $\nu$ for $\Delta_0$, $\Delta_\pi$, chemical potential $\mu$, and shifted free energy $f_s = f + 10\nu$. It compares 34 continued mixed-order solutions and the uniform SC branch against digitized vertices.
- **Agreement:** Across ten matched fillings ($\nu = 0.51$–$0.60$), maximum deviations from the vector curves are $8.3 \times 10^{-4}$ for $\Delta_0$ and $5.1 \times 10^{-4}$ for $\Delta_\pi$. Deviations are $2.9 \times 10^{-4}$ for $\mu$ and $4.0 \times 10^{-5}$ for $f_s$. At $\nu = 0.60$, we get $\mu = -4.792552$ vs. $-4.792562$ digitized.
- **Scope & limits:** The reoptimized two-phase common tangent joins $\nu_{\mathrm{CDW}} = 0.500005$ to $\nu_{\mathrm{SC}} = 0.686336$, with particle–hole partner $0.313664$ to $0.499995$. This matches the tangent from the printed vector curves ($0.314$ and $0.686 \pm 0.001$) and refines the text's rough $0.35$–$0.65$ range. Every mixed-order state has $d\mu/d\nu < 0$ and sits above the two-phase line, by $0.0151$ in grand potential at the crossing.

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

- **Setup:** On the $50 \times 50$ lattice, `gaussianx.observable.response` runs matrix-free implicit-response checks. Left: local checkerboard stiffness $(\partial b/\partial r)_\nu$ at $g/t = 4.3, \nu = 0.60$. Middle: local slope $\partial_\nu\mu$ versus finite secant $[\mu(0.60) - \mu(0.59)]/0.01$. Right: six reoptimized CDW–SC common-tangent intervals at $g/t = 4.3, 4.7, 5$ and $T/t = 0.2, 0.5$.
- **Agreement:** Implicit GMRES derivatives match extrapolated centered finite differences to $1.6 \times 10^{-10}$ (mixed) and $8.6 \times 10^{-9}$ (uniform SC), with an order-of-magnitude lower runtime. Along $g/t = 4.3$ and $\nu = 0.60$, the uniform state keeps positive local stiffness across $T/t \in [0.20, 0.63]$. Its minimum is $8.585 \times 10^{-4}$ near $T/t = 0.5379$. Yet the common-tangent mixture lowers free energy by $2.42 \times 10^{-3}\,t$ at $T = 0.2$ and $1.05 \times 10^{-3}\,t$ at $T = 0.5$.
- **Scope & limits:** This extension has no published counterpart. It separates local spinodal stability from global two-phase coexistence on the $50 \times 50$ lattice in arXiv:1912.11907.

</div>
</div>
