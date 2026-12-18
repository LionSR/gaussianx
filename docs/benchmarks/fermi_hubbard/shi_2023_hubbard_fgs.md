# Hubbard fermions on chains and square lattices { #1d-and-2d-attractive-and-repulsive-fermihubbard-fgs-arxiv230806700 }

<!-- illustration: binding -->

Check a single fermionic Gaussian state by comparing its energy and double occupancy with exact chain results and published Monte Carlo data for the square lattice.

<div class="bench-meta" markdown="1">
In Figs. 4–6 the Monte Carlo and experimental reference points come from published data.

<details markdown="1">
<summary>Shi, He, Liu & Zhang (2023) · Method and code</summary>

**Paper:** Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, *Gaussian variational method to Fermi–Hubbard model in one and two dimensions*, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700](https://arxiv.org/abs/2308.06700) (DOI `10.1088/1367-2630/acfbf2`).

The six figures of Shi, He, Liu and Zhang (`arXiv:2308.06700`) test pure fermionic Gaussian states (FGS) for the attractive spin-$1/2$ Fermi–Hubbard model on periodic chains ($L = 20, 40, 60$) and square lattices ($L = 4, 6, 8, 10$). A partial particle–hole transformation maps the spin-imbalanced attractive model ($\rho_\downarrow = 1 - \rho_\uparrow$) onto the spin-balanced repulsive model.

**gaussianx modules:** `gaussianx.models.hubbard_fgs`, `gaussianx.vqs.FermionGaussian`, `gaussianx.vqs.SpinSlater`, `gaussianx.operator.Hubbard`, `gaussianx.minimizers.fermion_cayley_bb_jit`, `gaussianx.solvers.bisect`, and optional `gaussianx.tn.QuimbMPSBackend` (benchmark verification only) · **Benchmark script:** [reproduce_2308_06700.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/hubbard_fgs/reproduce_2308_06700.py)

**Compute:** Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`), float64 · `330.4 s` total end-to-end (`20.3 s` Stage 1 two-body + Riemannian check, `187.7 s` Stage 2 1D including `186.4 s` for five folded-ring `quimb` DMRG2 checkpoints on $L = 20$, `11.7 s` Stage 3 2D, `112.3 s` Stage 4 spin-imbalanced 1D/2D FFLO and collinear sweeps, `6.2 s` plotting) · full published lattice sizes throughout ($L = 20, 40, 60$ in 1D; $L = 4, 6, 8, 10$ in 2D) · cached arrays re-render in `~6.9 s` (`--plot-only`).

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Two-body binding energy $E_b / t$ vs. $U/t \in [-10, 0]$ in 1D ($L = 20, 40, 60$) and 2D ($L = 4, 6, 8, 10$) vs. exact Eq. (16) TDL | Reproduced |
    | Fig. 2 | 1D ground-state energy per site $E/L$ ($L = 60$) and relative error ($L = 20, 40, 60$) at $\rho = 1/4, 1/2$ vs. exact finite-$L$ BA | Reproduced |
    | Fig. 3 | 1D double occupancy $d$ at $\rho = 1/4, 1/2$ ($L = 20, 40, 60$) vs. exact finite-$L$ BA and `quimb` DMRG2 checkpoints | Reproduced |
    | Fig. 4 | 2D ground-state energy per site $E/L^2$ ($L = 10$) and relative error ($L = 4, 6, 8, 10$) at $\rho = 1/4, 1/2$ vs. AFQMC anchors | Reproduced |
    | Fig. 5 | 2D double occupancy $d$ at $\rho = 1/4, 1/2$ vs. AFQMC, plus $L = 10$ sweep ($\rho = 0.05\text{–}0.40$) vs. Hartke et al. (2022) | Reproduced |
    | Fig. 6 | Spin-imbalanced 1D ($L = 40, 60$) and 2D ($L = 10$) energies at $\rho_\downarrow = 1 - \rho_\uparrow$ plus 2D repulsive $\tilde{d}$ vs. Boll (2016) & Cocchi–Köhl (2016) | Reproduced (FFLO improves 1D) |

!!! warning "Reproducibility Notes — 1D Fig. 2(b) MPS Drift, Spin-Imbalanced FFLO Improvement, and Reference Anchors"
    - **Independent exact 1D baseline (Figs. 2, 3, 6):** On even periodic rings ($L = 20, 40, 60$), the partial particle–hole map $c_{j\downarrow}^\dagger \mapsto (-1)^j c_{j\downarrow}$ preserves PBC and maps every 1D sector in the paper onto real, string-free repulsive Lieb–Wu Bethe Ansatz equations (`exact_1d_attractive_bethe_ansatz`, residual `< 1e-13`, verified against Fock ED to `1e-15`). We also cross-check five $L = 20$ points independently with folded-ring `gaussianx.tn.QuimbMPSBackend` (`quimb` DMRG2, $\chi = 48$).
    - **Published Fig. 2(b) strong-coupling MPS curve:** At $L = 60, \rho = 1/2$, the dotted MPS line in published Fig. 2(b) sits slightly high for $U/t \le -9$ (`-6.1951` vs. exact `-6.2252` at $U/t = -12$, implying `0.48%` error), whereas published Figs. 2(d) and 6(a) plot `-6.2227` (`0.92%` error vs. exact `0.96%`). Our Figs. 2–3 use exact finite-$L$ Bethe Ansatz throughout, giving smooth size collapse across all couplings.
    - **Spin-imbalanced 1D FFLO improvement (Fig. 6a–b):** In Sec. 4, the authors note that random-seed imaginary-time flow leaves larger errors in 1D imbalanced chains (`1.47%`, `3.16%`, `4.01%` at $U/t = -12$) and suggest finite-momentum FFLO pairing as the missing ingredient. Optimizing an unrestricted spin-mixed `FermionGaussian` in the particle–hole dual frame (`ansatz="fflo"`) followed by exact $\mathrm{SU}(2)$ alignment to $\tilde{S}_z = 0$ captures spatially modulated FFLO pairing directly and lowers those errors to `0.30%`, `1.43%`, and `2.88%` (while collinear `SpinSlater` reproduces the paper's zero-pairing curve at $\rho_\uparrow = 1/8$ to five digits).
    - **2D QMC and experimental overlays (Figs. 4, 5, 6d):** Because 2D attractive Hubbard has no closed-form exact solution, Figs. 4 and 5(a–b) compare our fresh FGS results against the paper's published AFQMC reference anchors (`QMC (Ref.)`), and Figs. 5(c) and 6(d) overlay the cold-atom optical-lattice measurements of Hartke et al. (2022), Boll et al. (2016), and Cocchi–Köhl et al. (2016).

!!! info "Compute Scale — Full Published System Sizes Throughout"
    Every figure runs at its full published lattice size: $L = 20, 40, 60$ in 1D and $L = 4, 6, 8, 10$ in 2D. All arrays and CSV tables are cached in `benchmarks/hubbard_fgs/data_2308/`, so `--plot-only` re-renders all six figures in ~7 seconds.

---

## Fig. 1 — Two-Body Binding Energy in 1D and 2D

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 1](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig1.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 1](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig1.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 1):** (Color online) Two-body binding energy for (a) 1D chain of size $L=20,40,60$ and (b) 2D square lattice with linear system size $L=4,6,8,10$. Exact solutions for both cases are obtained by solving Eq. (16) numerically in the thermodynamic limit. The inset is a zoom in for strongly interacting limit, to show that the variational energy converges to the exact solution with increasing system size.

**gaussianx reproduction:** `exact_two_body_binding_energy_1d` and `exact_two_body_binding_energy_2d` solve Eq. (16) to $10^{-14}$ (`6.77033` in 1D and `3.65323` in 2D at $U/t = -10$). Fixed-density FGS ($N_\uparrow = N_\downarrow = 1$, $\rho = 1/V$) converges monotonically from below in the insets: `6.73550`, `6.75300`, `6.75880` for 1D $L = 20, 40, 60$, and `3.56590`, `3.59551`, `3.61930`, `3.63136` for 2D $L = 4, 6, 8, 10$. On 2D $L = 4$, the weak-coupling Hartree term $|U|/V$ reproduces the linear tail (`0.2500` at $U/t = -4$). Direct real-space Riemannian Cayley–BB agrees with BCS to `1.52e-7`.

</div>
</div>

---

## Fig. 2 — 1D Ground-State Energy per Site and Systematic Error

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 2](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig2.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 2](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig2.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 2):** (Color online) One-dimensional ground-state energy per-site for (a) $\rho = 1/4$ and (b) $\rho = 1/2$ and system size $L=60$, from the Gaussian variational method (solid) and MPS (dotted). Panel (c) and (d) show the systematic errors defined as $|(E_{\mathrm{MPS}}-E_{\mathrm{GS}})/E_{\mathrm{MPS}}|$ for different size $L=20$ (red), $L=40$ (blue) and $L=60$ (black).

**gaussianx reproduction:** On $L = 60$, FGS energies run from `-0.90073` ($U = 0$) to `-3.12350` ($U = -12$) at $\rho = 1/4$ (exact BA: `-3.15193`), and from `-1.27208` to `-6.16551` at $\rho = 1/2$ (exact BA: `-6.22516`). Relative errors against exact finite-$L$ Bethe Ansatz collapse across $L = 20, 40, 60$ and peak at $U/t = -3$: `3.92% / 3.83% / 3.83%` at $\rho = 1/4$ and `4.39% / 4.34% / 4.34%` at $\rho = 1/2$, falling to `0.90%` and `0.96%` at $U/t = -12$.

</div>
</div>

---

## Fig. 3 — 1D Double Occupancy and Independent DMRG2 Verification

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 3](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig3.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 3](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig3.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 3):** (Color online) Double occupancy $d$ for a 1D chain with filling factor (a) $\rho = 1/4$ and (b) $\rho = 1/2$ from the Gaussian variational method (dashed lines), and MPS (symbols). The results share the same color codes with Fig. 2 as $L=20$ (red), $L=40$ (blue) and $L=60$ (black).

**gaussianx reproduction:** Double occupancy rises smoothly from exact free-fermion values $\rho^2 = 0.0625$ and $0.2500$ at $U = 0$ toward $\rho = 0.25$ and $0.50$ at strong attraction (`0.2400` and `0.4864` at $U/t = -12$, vs. exact BA `0.2380` and `0.4822`). At $\rho = 1/4, U/t = -1$, closed-shell chains ($L = 20, 60$) stay flat near `0.0625`, while open-shell $L = 40$ turns upward earlier (`0.0675`), matching the published dashed lines. Orange diamonds overlay independent folded-ring `quimb` DMRG2 ($\chi = 48$) checkpoints on $L = 20$.

</div>
</div>

### Independent 1D `quimb` DMRG2 ($\chi = 48$) vs. Exact Finite-$L$ Bethe Ansatz Checkpoints

| Chain & sector $(L, N_\uparrow, N_\downarrow)$ | $U/t$ | `quimb` DMRG2 $E/L$ | Exact BA $E/L$ | Rel. diff | `quimb` DMRG2 $d$ | Exact BA $d$ |
|:--:|:--:|--:|--:|--:|--:|--:|
| $(20, 5, 5)$ ($\rho = 1/4$) | $-4$ | `-1.386609` | `-1.389555` | `0.212%` | `0.18118` | `0.18096` |
| $(20, 5, 5)$ ($\rho = 1/4$) | $-8$ | `-2.220237` | `-2.221654` | `0.064%` | `0.22525` | `0.22516` |
| $(20, 10, 10)$ ($\rho = 1/2$) | $-4$ | `-2.570215` | `-2.575252` | `0.196%` | `0.40144` | `0.39972` |
| $(20, 10, 10)$ ($\rho = 1/2$) | $-8$ | `-4.317174` | `-4.328494` | `0.262%` | `0.46454` | `0.46326` |
| $(20, 5, 15)$ (imbalanced) | $-4$ | `-1.747238` | `-1.761592` | `0.815%` | `0.23234` | `0.23135` |

---

## Fig. 4 — 2D Ground-State Energy per Site and Systematic Error

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 4](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig4.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 4](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig4.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 4):** (Color online) Two-dimensional ground-state energy per-site for a 2D square lattice with filling (a) $\rho = 1/4$ and (b) $\rho = 1/2$ and linear system size $L=10$, obtained from the Gaussian variational method (solid line) and QMC method (dashed line). Panels (c) and (d) show the systematic error defined as $|(E_{\mathrm{QMC}}-E_{\mathrm{GS}})/E_{\mathrm{QMC}}|$ for different sizes $L=4$ (red), $L=6$ (green), $L=8$ (blue), and $L=10$ (black).

**gaussianx reproduction:** On $10\times 10$ PBC, FGS energies span `-1.30610` ($U = 0$) to `-3.24526` ($U = -12$) at $\rho = 1/4$, and `-1.59554` to `-6.32247` at $\rho = 1/2$, matching the published FGS curves to five digits. Against the published AFQMC reference anchors (`QMC (Ref.)`), the systematic error peaks at $U/t = -4$: `3.26%` on $10\times 10$ (`3.82%` on the closed-shell $6\times 6$ lattice with $N = 9$ per spin) at $\rho = 1/4$, and `2.31%` on $10\times 10$ at $\rho = 1/2$.

</div>
</div>

---

## Fig. 5 — 2D Double Occupancy and Comparison with Cold-Atom Microscopy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 5](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig5.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 5](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig5.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 5):** (Color online) Double occupancy $d$ for a 2D square lattice with filling (a) $\rho = 1/4$ and (b) $\rho = 1/2$, obtained from the Gaussian variational method (dashed lines) and QMC (symbols). The results are presented with the same color code as in Fig. 4 for $L=4$ (red), $L=6$ (green), $L=8$ (blue), and $L=10$ (black). (c) Double occupancy $d$ for a 2D attractive Hubbard model of linear size $L=10$ and particle filling $\rho = 0.05 \sim 0.4$ with an interval of $0.05$ (from bottom to top). The crosses, solid rectangles, and solid circles represent experiment data given by Hartke et al. (2022) with $L=20$, and the small dots connected by dotted lines are numerical results.

**gaussianx reproduction:** In (a–b), 2D FGS double occupancy tracks the published AFQMC markers across $L = 4, 6, 8, 10$, reproducing both the $L = 6$ closed-shell flat plateau for $|U|/t \le 2$ at $\rho = 1/4$ and the exact $U = 0$ limits (`0.0625` and `0.2500`). In (c), our $10\times 10$ sweep across all eight densities $\rho = 0.05, 0.10, \dots, 0.40$ matches the Hartke et al. (2022) optical-lattice crosses closely throughout $|U|/t \ge 4$ (`0.376` vs. `0.375` at $\rho = 0.40, U/t = -12$), linking smoothly to the $U = -\infty$ ($d = \rho$) squares and $U = 0$ ($d = \rho^2$) circles.

</div>
</div>

---

## Fig. 6 — Spin-Imbalanced Attractive Hubbard and Particle–Hole Dual Repulsive Model

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2308.06700 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2308.06700 Fig. 6](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig6.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/orig_2308_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2308.06700 Fig. 6](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig6.webp)](../../assets/benchmarks/shi_2023_hubbard_fgs/repro_2308_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2308.06700 Fig. 6):** (Color online) (a) Energy per-site of 1D attractive Hubbard model with different particle density $\rho_\uparrow = 1/8$ (red), $1/4$ (blue), $3/8$ (green), $1/2$ (black) and $\rho_\downarrow = 1-\rho_\uparrow$. Panel (b) gives the systematic errors compared to MPS results $|(E_{\mathrm{MPS}}-E_{\mathrm{GS}})/E_{\mathrm{MPS}}|$. The system size is $L=40$ for $\rho_\uparrow = 1/8, 3/8$ and $L=60$ for $\rho_\uparrow = 1/4, 1/2$. (c) Energy per-site for 2D system with $L=10$, particle density $\rho_\uparrow = 0.05, 0.13, 0.25, 0.5$ and $\rho_\downarrow = 1-\rho_\uparrow$. (d) Double occupancy $\tilde{d}$ for a 2D repulsive Hubbard model with $\rho = 1/2$ and $L=10$ (dotted lines), compared with experiments of Boll et al. (2016) (diamonds) and Cocchi et al. (2016) (dots), respectively. The color of diamonds correspond to loose (blue) and tight (red) filter cases.

**gaussianx reproduction:** `solve_imbalanced_ph_hubbard_fgs` solves the exact particle–hole dual repulsive model and maps back to exact $(\rho_\uparrow, 1 - \rho_\uparrow)$ via `align_spin_sz_zero` and `partial_particle_hole_state`. In (a–b), allowing unrestricted spin-mixed FFLO pairing (dots) cuts strong-coupling errors at $U/t = -12$ far below both collinear SDW (dashed) and published Fig. 6(b): `0.30%` vs. `1.47%` ($\rho_\uparrow = 1/8$), `1.43%` vs. `3.16%` ($\rho_\uparrow = 1/4$), and `2.88%` vs. `4.01%` ($\rho_\uparrow = 3/8$). In (c), 2D $10\times 10$ energies at $U/t = -12$ reach `-0.9417`, `-2.2327`, `-3.8290`, and `-6.3225` (matching published values to 4–5 digits). In (d), the half-filled repulsive double occupancy $\tilde{d} = \tfrac{1}{2} - d$ drops from `0.2500` ($\tilde{U} = 0$) to `0.0247` ($\tilde{U}/t = 12$), tracking both Boll et al. (2016) and Cocchi–Köhl et al. (2016) measurements.

</div>
</div>
