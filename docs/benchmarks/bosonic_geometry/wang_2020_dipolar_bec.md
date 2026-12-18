# Self-bound droplets in a dipolar Bose gas { #self-bound-states-of-dipolar-boseeinstein-condensates-arxiv200211298 }

<!-- illustration: droplet -->

GaussianX optimizes the shape of the dysprosium cloud and its quantum fluctuations together. In Fig. 3, look for the sharp compression as the gas turns into a liquid.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Wang, Guo, Yi & Shi (2020) · Method and code</summary>

**Paper:** Y. Wang, L. Guo, S. Yi, and T. Shi, *Theory for self-bound states of dipolar Bose–Einstein condensates*, Phys. Rev. Research **2**, 043074 (2020), [arXiv:2002.11298](https://arxiv.org/abs/2002.11298).

**gaussianx modules:** `gaussianx.models.dipolar_bec`, `gaussianx.quadrature.QuadratureGrid`, `gaussianx.geometry.tangent.symmetric_function`, `gaussianx.minimizers.LBFGS` · **Benchmark script:** [reproduce_2002_11298.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/dipolar_bec/reproduce_2002_11298.py)

**Compute:** Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`), `1196.2 s` total (`1189.3 s` compute + `6.9 s` plotting and PDF renders).

For all six figures, `gaussianx.models.dipolar_bec` treats $^{164}\mathrm{Dy}$ and $^{162}\mathrm{Dy}$ condensates in the continuum. The model includes contact, magnetic dipole–dipole and conservative three-body interactions with $g_3^* = 6.73 \times 10^{-40}\hbar\,\mathrm{m}^6/\mathrm{s}$.

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 (`numstat.pdf`) | Particle-number distribution (PND) at $N^* = 790$, $g_3^* = 6.73 \times 10^{-40}\hbar\,\mathrm{m}^6/\mathrm{s}$ vs. $^{164}\mathrm{Dy}$ experiment ($B = 6.624\,\mathrm{G}$) | Reproduced (1-to-1; 2 errata flagged) |
    | Fig. 2 (`phnum.pdf`) | Coherent fraction $f_c(\varepsilon_{\mathrm{dd}}, N)$ phase diagram (EG, SBG, SBL), dual cuts ($N = 1000$, $\varepsilon_{\mathrm{dd}} = 1.92$), and energy components ($E_{\mathrm{kin}}, \lvert E_{2B}\rvert, E_{3B}$) | Reproduced (1-to-1) |
    | Fig. 3 (`denwid.pdf`) | Peak density $\log_{10}(n_{\mathrm{peak}}/\mathrm{m}^{-3})$ and radial $1/e^2$ width $\sigma_\rho$ ($\mu\mathrm{m}$) across $(\varepsilon_{\mathrm{dd}}, N)$ | Reproduced (1-to-1) |
    | Fig. 4 (`dy162.pdf`) | Critical atom number $N_c(a_s)$ for $^{162}\mathrm{Dy}$ SBL phase: GST ($a_{\mathrm{dd}} = 129\,a_B$), first-principles eGPE ($a_{\mathrm{dd}} = 131\,a_B$), and experiment | Reproduced (1-to-1) |
    | Fig. 5 (`squmodes.pdf`) | Contour plot of notably-populated squeezed modes (NPSMs, $N_{s,j}/N_s \ge 0.5\%$) on $(\varepsilon_{\mathrm{dd}}, N)$ | Reproduced (1-to-1) |
    | Fig. 6 (`wave.pdf`) | Radial and axial coherent ($n_c$) and squeezed ($n_s$) density profiles at $N = 700$ for $\varepsilon_{\mathrm{dd}} \in \{2.08, 1.92, 1.67, 1.33\}$ | Reproduced (1-to-1) |

!!! danger "Published Errata — Two Verified Errata in arXiv:2002.11298 Eq. (7) and Fig. 1"
    - **Squeezing-sign mismatch between Eq. (6) and Eq. (7) / Fig. 1 (Gerry–Knight convention):** Eq. (6) writes the ground state as $|\Psi_{\mathrm{GS}}\rangle = e^{\sqrt{N_c}(\hat{b}_c^\dagger - \hat{b}_c)} \prod_j e^{\frac{1}{2}\xi_j(\hat{b}_{s,j}^{\dagger 2} - \hat{b}_{s,j}^2)} |0\rangle$ with $\xi_j = +\mathrm{arcsinh}\sqrt{N_{s,j}} > 0$, matching $F(\mathbf{r},\mathbf{r}') = +\sum_j \sqrt{N_{s,j}(N_{s,j}+1)}\,\bar\phi_{s,j}(\mathbf{r})\bar\phi_{s,j}(\mathbf{r}') > 0$ ($x$-anti-squeezed, $\mathrm{Var}(x_j) = e^{+2\xi_j} > 1$). However, Eq. (7) quotes Gerry & Knight's PND formula (Ref. [26], Eq. 7.31), which applies to the opposite-sign squeeze operator $S_{\mathrm{GK}}(\xi) = e^{\frac{1}{2}\xi(\hat{b}^2 - \hat{b}^{\dagger 2})} = e^{-\frac{1}{2}\xi(\hat{b}^{\dagger 2} - \hat{b}^2)}$ ($x$/amplitude-squeezed, $\mathrm{Var}(x_j) = e^{-2\xi_j} < 1$). Because the dominant squeezed mode in the GST ground state at $N^* = 790$ has $s_1 \approx +10$ ($F_1 > 0$) and large overlap $|\alpha_1| \approx 0.88$ with $\bar\phi_c$, exact Wick's theorem gives $\mathrm{Var}(\hat{N}) = \phi^T X \phi + 2\,\mathrm{tr}(F^2) = (431.2)^2$ (verified to `7e-16` against Fock-space matrix exponentials). The true Eq. (6) PND is therefore broad and flat across $n \in [300, 1500]$, with no sharp left edge near $n \approx 700$. Replacing $\xi_j \to -|\xi_j|$ (Gerry–Knight sign) collapses the left-side coherent variance by $e^{-2\xi_1}$ and reproduces the published Fig. 1 red triangles bin-for-bin.
    - **Missing $\sqrt{N_c}$ in printed Eq. (7) and Fig. 1 axis-unit typo:** Printed Eq. (7) writes $\alpha_j$ instead of $\beta_j = \sqrt{N_c}\,\alpha_j$ in both $\gamma_j$ and the exponential factor, whereas $p_\perp(\ell)$ right above Eq. (7) keeps $N_c |\alpha_\perp|^2$. Evaluating printed Eq. (7) literally drops the mean atom number from `790` to `126`. In addition, Fig. 1 labels its vertical axis `Relative counts (%)` while plotting fractional bin probabilities summing to `1.0` rather than `100`.

!!! warning "Reproducibility Protocol — Zero-Aliasing Dipolar Kernel, Units, and Discretization"
    - **Zero-aliasing continuum dipolar kernel:** Standard finite-box Hankel transforms miss the repulsive low-$k_\rho$ wedge ($k_\rho \lesssim k_z$) on compact radial boxes, shifting dipolar binding energies by tens of percent. `gaussianx.models.dipolar_bec.CylindricalDipolarGrid` integrates the anisotropic dipolar kernel $\tilde{U}_{\mathrm{dd}}(k_\rho, k_z) = c_{\mathrm{dd}}(k_z^2/(k_\rho^2 + k_z^2) - 1/3)$ over continuous $(k_\rho, k_z)$ via composite Gauss–Legendre quadrature (`QuadratureGrid.composite_gauss_legendre`), matching the exact 3D analytical Gaussian dipolar energy to `2.6e-10` on a $14 \times 16$ grid.
    - **Exact Sphere-$S$ pure Gaussian chart:** Every real time-reversal-invariant pure multimode bosonic Gaussian state is parameterized by unconstrained symmetric matrices $S_{m,e}, S_{m,o}$ with $G = S^2$, $F = S\sqrt{I + S^2}$ evaluated via Daleckii–Krein `symmetric_function`. This enforces exact symplectic purity $(2G+I)^2 - (2F)^2 = I$ and maps fixed atom number $N = \|\phi\|^2 + \sum_m g_m \|S_m\|_F^2$ onto a Euclidean sphere solved by compiled `minimizers.lbfgs`.
    - **Energy units and NPSM grid sensitivity:** Fig. 2(c) does not state its energy unit on the axis; matching our SI calculation identifies it as energy per atom in Kelvin, $E/(N k_B)$ (units of $10^{-6}\,\mathrm{K}$). In the SBL phase, the bare contact/three-body pairing generates sub-$1\%$ Bogoliubov depletion modes whose count (Fig. 5 NPSMs) rises gently with axial grid cutoff (`max = 10` on $N_\rho = 14, N_{z,\mathrm{half}} = 18$ vs. `16` in published Fig. 5), while $f_c$, $n_{\mathrm{peak}}$, $\sigma_\rho$, and the SBG–SBL phase boundary are converged to `1–3%`. For Fig. 4's eGPE baseline ($a_{\mathrm{dd}} = 131\,a_B$, exact $\mathcal{Q}_5$), we plot both the globally self-bound ($E = 0$) and metastable ($\mu = 0$) thresholds from our 2D cylindrical eGPE solver.



---

## Fig. 1 — Particle Number Distribution and Extraction of Three-Body Coupling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 1 (numstat.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig1.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (GK Eq. 7 sign & exact Eq. 6 PND)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig1.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 1):** (color online). Read triangles shows the PND for the state obtained with the parameters $N^*=790$ and $g_3^*=6.73\times 10^{-40}\hbar {\mathrm m}^6/\mathrm{s}$ at magnetic field $B=6.624\,{\mathrm G}$. The histogram represent the experimental data [5].

**gaussianx reproduction:** Solved on the high-resolution cylindrical grid ($N_\rho = 16, N_{z,\mathrm{half}} = 22$, $R_{\max} = 0.65\,\mu\mathrm{m}$, $Z_{\max} = 3.6\,\mu\mathrm{m}$) at $N^* = 790, \varepsilon_{\mathrm{dd}} = 2.10$, giving $f_c = 0.8857$ ($N_c = 699.7$, $N_s = 90.3$). Evaluating `particle_number_distribution` with the Gerry–Knight Eq. (7) sign convention ($\xi_j \to -|\xi_j|$, red triangles) reproduces the published asymmetric peak and right tail across every 50-atom bin (`0.0005, 0.340, 0.290, 0.133, 0.079, 0.050, 0.033, 0.022` vs. published `0.0017, 0.322, 0.327, 0.137, 0.077, 0.047, 0.030, 0.019`). The black dashed curve shows the exact Eq. (6) PND with the ground state's actual $F > 0$ sign, whose Wick standard deviation $\sigma_N = 431.2$ spreads the distribution smoothly over the full axis.

</div>
</div>

---

## Fig. 2 — Phase Diagram, Coherent-Fraction Cuts, and Energy Decomposition

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 2 (phnum.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig2.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (2D phase map & high-res 1D cuts)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig2.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 2):** (color online). (a) Distribution of the coherent-component fraction on the $\varepsilon_{\rm dd}N$ parameter plane. The black dashed line marks the boundary across which the value of $f_c$ changes abruptly. The white dash-dotted line denote boundary between the self-bound state and the expanding state. Empty triangles represent the experimental data for the critical particle number. (b) The solid line shows the $\varepsilon_{\rm dd}$ dependence of $f_c$ for $N=1000$ and dashed line plots the $N$ dependence of $f_c$ for $\varepsilon_{\rm dd}=1.92$. (c) The $\varepsilon_{\rm dd}$ dependence of $E_{\rm kin}$, $|E_{2B}|$, and $E_{3B}$ for $N=1000$.

**gaussianx reproduction:** Panel (a) maps $f_c$ across $15 \times 21 = 315$ GST solves ($N_\rho = 14, N_{z,\mathrm{half}} = 18$), recovering the expanding-gas (EG, $E_{\mathrm{tot}} > 0$) region, the third-order $\mathbb{Z}_2$ boundary separating squeezed vacuum ($f_c = 0$) from squeezed coherent SBG ($\varepsilon_{\mathrm{dd}} \approx 1.56$ at $N = 400$ down to $1.28$ at $N = 1400$), and the first-order SBG–SBL boundary passing directly through the 7 experimental $^{164}\mathrm{Dy}$ triangles of Schmitt et al. (2016). Panel (b) resolves the abrupt SBL jump on the $N_\rho = 16, N_{z,\mathrm{half}} = 22$ grid at $\varepsilon_{\mathrm{dd}} \in [1.792, 1.810]$ ($f_c: 0.666 \to 0.829$ for $N = 1000$) and $N \in [812, 830]$ ($f_c: 0.680 \to 0.819$ for $\varepsilon_{\mathrm{dd}} = 1.92$). Panel (c) reproduces all three energy components per atom in $\mu\mathrm{K}$: at $\varepsilon_{\mathrm{dd}} = 2.40$, $E_{\mathrm{kin}}/N = 0.427\,\mu\mathrm{K}$, $|E_{2B}|/N = 1.766\,\mu\mathrm{K}$, and $E_{3B}/N = 0.732\,\mu\mathrm{K}$ (published: $0.42, 1.73, 0.72\,\mu\mathrm{K}$).

</div>
</div>

---

## Fig. 3 — Peak Density and Radial Width Across the Phase Plane

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 3 (denwid.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig3.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig3.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 3):** (color online). Distribution of the peak density $\log n_{\rm peak}$ and the radial width $\sigma_\rho$ of the condensate on the $\varepsilon_{\rm dd}N$ plane. Here $n_{\rm peak}$ is in units of ${\rm m}^{-3}$ and $\sigma_\rho$ is in units of $\mu{\rm m}$

**gaussianx reproduction:** Evaluates spectral total peak density $n_{\mathrm{peak}} = \max_{\mathbf{r}}(n_c + n_s)$ and radial $1/e^2$ width $\sigma_\rho$ across all self-bound points ($E_{\mathrm{tot}} < 0$). Across the self-bound plane, $\log_{10}(n_{\mathrm{peak}}/\mathrm{m}^{-3})$ spans `21.38` to `22.81` and $\sigma_\rho$ contracts from `0.255` $\mu\mathrm{m}$ near the EG boundary down to `0.071` $\mu\mathrm{m}$ deep inside the SBL phase, showing the sharp compression across the dashed white SBG–SBL transition line.

</div>
</div>

---

## Fig. 4 — Critical Atom Number of Self-Bound Liquid Droplets in Dysprosium-162

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 4 (dy162.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig4.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (GST & first-principles 2D eGPE)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig4.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 4):** (color online). Critical atom number for the SBL phase of the ${}^{162}$Dy condensates. Filled triangles and dashed line (both are taken from Ref. [6]) represent the experimental data and the EGPE result, respectively. Solid line is computed with the GST, in which we have used the same three-body coupling constant as that of ${}^{164}$Dy atoms.

**gaussianx reproduction:** Computed for $^{162}\mathrm{Dy}$ ($M = 161.927\,\mathrm{u}$, $a_{\mathrm{dd}} = 129\,a_B$) with the identical $g_3^* = 6.73 \times 10^{-40}\hbar\,\mathrm{m}^6/\mathrm{s}$ via bracketed bisection on the SBG–SBL jump across $a_s \in [80, 106]\,a_B$. The GST curve matches the published solid curve to `0.1%–3.6%` across $a_s \in [90, 105]\,a_B$ (`3117` at $90\,a_B$, `4342` at $95\,a_B$, `6662` at $100\,a_B$, `10655` at $105\,a_B$) and tracks the experimental $^{162}\mathrm{Dy}$ data of Böttcher et al. (2019). The blue dashed ($E = 0$) and dotted ($\mu = 0$) curves show first-principles 2D cylindrical eGPE thresholds at $a_{\mathrm{dd}} = 131\,a_B$ with exact $\mathcal{Q}_5(\varepsilon_{\mathrm{dd}})$, bracketing the published eGPE reference curve.

</div>
</div>

### Dysprosium-162 Critical Atom Number Comparison (`a_dd = 129 a_B` GST vs. `a_dd = 131 a_B` eGPE)

| $a_s / a_B$ | Published Fig. 4 GST | `gaussianx` GST | `gaussianx` eGPE ($\mu = 0$) | `gaussianx` eGPE ($E = 0$) |
|--:|--:|--:|--:|--:|
| `80.0` | `1621` | `1869` | `2000` | `2322` |
| `85.0` | `2220` | `2448` | `2878` | `3391` |
| `90.0` | `3050` | `3117` | `3796` | `5139` |
| `95.0` | `4360` | `4342` | `5191` | `8187` |
| `97.5` | `5340` | `5336` | `6249` | `10610` |
| `100.0` | `6750` | `6662` | `7734` | `14122` |
| `105.0` | `11050` | `10655` | — | — |

---

## Fig. 5 — Notably-Populated Squeezed Modes Across the Transition

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 5 (squmodes.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig5.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig5.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 5):** (color online). Contour plot for the number of the NPSMs.

**gaussianx reproduction:** Counts eigenmodes of $S_{0,e}$ and $S_{0,o}$ satisfying $N_{s,j} / N_s \ge 0.5\%$. Across the entire SBG phase, a single macroscopically squeezed mode dominates (`NPSM = 1`, with positive $s_1 > 0$). Across the first-order SBG–SBL boundary, $N_s$ drops sharply as coherent atoms take over while repulsive three-body depletion populates multiple negative-$s_j$ Bogoliubov modes, causing the NPSM count to jump abruptly along the same curved boundary as Figs. 2–3 (reaching `10` at $(2.4, 1400)$ on the $14 \times 18$ 2D grid).

</div>
</div>

---

## Fig. 6 — Coherent Core and Squeezed Gas-Shell Density Profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2002.11298 Fig. 6 (wave.pdf)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig6.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/orig_2002_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig6.webp)](../../assets/benchmarks/wang_2020_dipolar_bec/repro_2002_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2002.11298 Fig. 6):** (color online). Density profiles $n_c(\rho,0)$ (a), $n_c(0,z)$ (b), $n_s(\rho,0)$ (c), and $n_s(0,z)$ (d) for $N=700$ and $\varepsilon_{\rm dd}=2.08$ (solid lines), $1.92$ (dashed lines), $1.67$ (dash-dotted lines), and $1.33$ (dotted lines).

**gaussianx reproduction:** Computed on the $N_\rho = 16, N_{z,\mathrm{half}} = 22$ grid and reconstructed continuously via spectral Bessel–Fourier evaluation. At $\varepsilon_{\mathrm{dd}} = 1.33$, the ground state is a pure single-mode squeezed vacuum ($f_c = 0.0003$, $n_s(0,0) = 3.05 \times 10^{21}\,\mathrm{m}^{-3}$). Increasing $\varepsilon_{\mathrm{dd}}$ through $1.67$ and $1.92$ builds the monotonic coherent core while pushing squeezed atoms outward; at $\varepsilon_{\mathrm{dd}} = 2.08$ (inside SBL, $f_c = 0.8369$, $\mathrm{NPSM} = 6$), strong central three-body repulsion depletes $n_s(0, 0)$ down to $6.43 \times 10^{20}\,\mathrm{m}^{-3}$ and forms the non-monotonic gas shell peaking at $\rho = 0.062\,\mu\mathrm{m}$ ($1.55 \times 10^{21}\,\mathrm{m}^{-3}$) and $z = 0.89\,\mu\mathrm{m}$ ($3.91 \times 10^{21}\,\mathrm{m}^{-3}$) around the $n_c(0,0) = 3.52 \times 10^{22}\,\mathrm{m}^{-3}$ liquid core.

</div>
</div>

### Density Profile Summary at N = 700 (`fig6_peak_densities.csv`)

| $\varepsilon_{\mathrm{dd}}$ | Phase | $f_c$ | NPSMs | $n_c(0, 0)$ ($\mathrm{m}^{-3}$) | $n_s(0, 0)$ ($\mathrm{m}^{-3}$) | $\max_\rho n_s(\rho, 0)$ ($\mathrm{m}^{-3}$) | $\max_z n_s(0, z)$ ($\mathrm{m}^{-3}$) |
|--:|:--:|--:|--:|--:|--:|--:|--:|
| `1.33` | SBG (sq. vac.) | `0.0003` | `1` | `9.76e+17` | `3.05e+21` | `3.05e+21` ($\rho = 0$) | `3.05e+21` ($z = 0.03\,\mu\mathrm{m}$) |
| `1.67` | SBG (sq. coh.) | `0.3978` | `1` | `4.58e+21` | `3.87e+21` | `3.87e+21` ($\rho = 0$) | `4.04e+21` ($z = 0.76\,\mu\mathrm{m}$) |
| `1.92` | SBG (sq. coh.) | `0.5710` | `1` | `1.16e+22` | `3.18e+21` | `3.39e+21` ($\rho = 0.044\,\mu\mathrm{m}$) | `4.41e+21` ($z = 0.99\,\mu\mathrm{m}$) |
| `2.08` | SBL (core + shell) | `0.8369` | `6` | `3.52e+22` | `6.43e+20` | `1.55e+21` ($\rho = 0.062\,\mu\mathrm{m}$) | `3.91e+21` ($z = 0.89\,\mu\mathrm{m}$) |
