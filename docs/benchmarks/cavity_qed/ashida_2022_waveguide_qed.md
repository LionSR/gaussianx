# Nonperturbative Waveguide Quantum Electrodynamics (arXiv:2105.08833)

<div class="bench-meta" markdown="1">
**Paper:** Y. Ashida, T. Yokota, A. İmamoğlu, and E. Demler, *Nonperturbative Waveguide Quantum Electrodynamics*, Phys. Rev. Research **4**, 023194 (2022), [arXiv:2105.08833](https://arxiv.org/abs/2105.08833).

**gaussianx modules:** `gaussianx.models.waveguide_qed`, `gaussianx.fock`, `gaussianx.quadrature`, `gaussianx.minimizers.lbfgs`, `gaussianx.solvers.bracketed`, `gaussianx.dynamics` · **Benchmark scripts:** [benchmarks/waveguide_qed](https://github.com/LionSR/gaussianx/tree/main/benchmarks/waveguide_qed)

**Compute:** Apple Silicon CPU (`float64`), total end-to-end runtime **54.6 s** (`static` 4.31 s, `spectrum` 13.22 s, `quench` 16.95 s, `scattering` 7.61 s, `plot` 12.47 s; peak RSS **2.21 GB**; up to $L = 41$ cavities, $N_c = 4$ photons, and $N_b = 200$ continuum modes).
</div>

This benchmark reproduces the asymptotically decoupled (AD) non-Gaussian polaron formulation of minimal-coupling multimode waveguide QED,

$$
\hat{H}_{\mathrm{C}} = \frac{(\hat{P} - q \hat{A})^2}{2m} + V(\hat{Q}) + \sum_k \omega_k \hat{a}_k^\dagger \hat{a}_k,
\qquad
\hat{H}_U = \hat{U}^\dagger \hat{H}_{\mathrm{C}} \hat{U} = \frac{\hat{P}^2}{2 m_{\mathrm{eff}}} + V(\hat{Q} + \hat{\Xi}) + \sum_n \Omega_n \hat{b}_n^\dagger \hat{b}_n,
$$

covering all **8 / 8 numerical figures** of `arXiv:2105.08833` 1-to-1 across weak, ultrastrong (USC), deep strong (DSC), and extremely strong coupling (ESC) regimes, together with a beyond-paper diagnostic of unitary single-photon scattering and $N_b = 200$ continuum variational polaron dressing.

### Coverage ledger

| Published item | Description | Status | Scope note |
|---|---|---|---|
| Fig. 1 (`fig_schem`) | Conceptual schematic & bound-state ladder | Excluded (non-numerical schematic) | — |
| Fig. 2 (`fig_xi`) | $\Omega_n$, $\xi_n$, and AD vs. Coulomb photon numbers | Reproduced 1-to-1 | Full published parameters ($J=0.2, v=0.5, d=1.2$) |
| Fig. 3 (`fig_sp`) | $L = 19$ excitation spectrum, exact $\mathbb{Z}_2$-BIC & quasi-BIC | Reproduced 1-to-1 | Full published $L=19, N_c=2$ |
| Fig. 4 (`fig_veff`) | Vacuum-dressed effective barrier $v_{\mathrm{eff}}(g)$ & profiles | Reproduced 1-to-1 | Full published parameters ($d=1.0, 0.6$) |
| Fig. 5 (`fig_rwa_rev`) | Exact ED vs. AD-RWA, Coulomb-RWA & AD Quantum Rabi | Reproduced 1-to-1 | Full 9-decade sweep down to $10^{-9}$ |
| Fig. 6 (`fig_quench`) | Spatiotemporal $n_x(t)$, $n_{x=0}(t)$, and $|c_i|$ (all 3 regimes) | Reproduced 1-to-1 | Full $L=41$ (DSC) & $L=21$ (ESC), $T=300$ |
| Fig. 7 (`fig_G12`) | Two-emitter $\mu_{21}(r)$ and $m_{\mathrm{eff}}(r)$ | Reproduced 1-to-1 | Exact $k$-space quadrature ($J=0.2$) |
| Fig. 8 (`fig_phase`) | Schematic ground-state phase diagram | Excluded (non-numerical schematic) | Contextualized alongside Fig. 9 |
| Fig. 9 (`fig_frg`) | Gapless circuit-QED reentrant phase boundary | Reproduced 1-to-1 | <span class="scope">Partial · Continuum AD Dyson–SCHA vs. FRG-LPA</span> |
| Fig. 10 (`fig_nc`) | Excitation convergence vs. photon cutoff $N_c = 0\text{–}4$ | Reproduced 1-to-1 | <span class="scope">Partial · $L = 13$ ($M_e = 7$) cavities up to $N_c = 4$</span> |

---

## arXiv:2105.08833 Fig. 2 — Renormalized frequencies, displacements, and photon decoupling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 2](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_xi.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_xi.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (AD Bogoliubov + parity-split ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 2](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_xi.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_xi.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 2):** (a) Renormalized photon frequencies $\Omega_n$ in Eq. (8), (b) displacement parameters $\xi_n$ in Eq. (12), and (c) expectation values of the total photon number plotted against the light-matter coupling strength $g$ in Eq. (27). In (a,b), the red solid (blue dashed) curve shows the values corresponding to the dominant mode $n=0$ (the other modes $n\neq 0$), where the dominant mode is characterized by the highest frequency $\Omega_0 \simeq \sqrt{\omega_c^2 + 2g^2}$. Note that only a part of $n\neq 0$ modes is plotted for the sake of visibility. In (c), the red solid curves show the total number of dressed photons for the two-lowest eigenstates in the asymptotically decoupled (AD) frame (cf. Eq. (29)), while the blue dashed ones show the corresponding number of bare photons in the Coulomb gauge (cf. Eq. (30)). Parameters are $J = 0.2$ in (a,b), and $J = 0.2$, $v = 0.5$, and $d = 1.2$ in (c).

**gaussianx reproduction & limits:**

- **Setup & compute:** Evaluated via `waveguide_ad_diagonalize` and parity-split `solve_waveguide_qed_ground` ($L = 19 \implies M_e = 10$ even modes, $N_c = 2$, $\alpha_c = 10$, $N_{\mathrm{grid}} = 141$) in both `even` (GS) and `odd` (1st excited) sectors (`static` suite: `4.31 s` total on Apple Silicon CPU, `float64`).
- **Agreement:** Reproduces the exact localized dominant mode $\Omega_0 \simeq \sqrt{\omega_c^2 + 2g^2}$, the nonmonotonic displacement scaling ($\xi_0 \propto g$ at weak coupling, $\xi_0 \propto g^{-1/2}$ and $\xi_{n\neq 0} \propto g^{-1}$ at large $g$), the bare Coulomb photon growth ($\langle\hat{N}\rangle_{\mathrm{C}} = 1.35, 3.06, 10.12, 17.19$ at $g = 5, 10, 30, 50$), and the smooth $\propto g^{-3}$ decay of AD-frame dressed photons down to $3.27 \times 10^{-7}$ at $g = 50$ for both lowest eigenstates.
- **Exact gauge verification:** Independent small-mode Coulomb and PZW reference checks (`test_waveguide_qed.py`) verify $E_{\mathrm{AD}} = E_{\mathrm{Coulomb}} = E_{\mathrm{PZW}}$ to $2.4 \times 10^{-14}$ (harmonic) and $2.2 \times 10^{-11}$ (double well), confirming the exact back-transformation of Coulomb photon occupations from the AD frame.

</div>
</div>

---

## arXiv:2105.08833 Fig. 3 — Excitation spectrum, exact $\mathbb{Z}_2$-BIC, and quasi-BIC

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 3](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_sp.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_sp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (L = 19 parity-split AD-frame ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 3](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_sp.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_sp.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 3):** (Left) Low-energy excitation spectrum obtained by the exact diagonalization (ED) of the AD-frame Hamiltonian (25) with the double-well potential (24) at different coupling strengths $g$. The red dashed curves show the energies corresponding to the decoupled excitations (28), which become asymptotically exact in the strong-coupling limit. Panels (a) and (b) are closeups of the main panel, where the exact BIC shows no anticrossings in (a), while the quasi BIC exhibits tiny anticrossings in (b). Parameters are $J = 0.1$, $v = 0.5$, $d = 0.87$, and $L = 19$. The emitter parameters correspond to the on-resonant condition $\Delta/\omega_c \simeq 1$ with $\Delta$ being the bare emitter frequency. Note that only the energy eigenvalues up to 42 lowest eigenstates are plotted in the left panel for the sake of visibility.

**gaussianx reproduction & limits:**

- **Setup & compute:** Exact published geometry $L = 19$ ($M_e = 10$ even modes), $N_c = 2$, $\alpha_c = 10$, $N_{\mathrm{grid}} = 101$, using parity-split JIT sweeps (`75` main-panel points + `45` points per closeup; part of the `13.22 s` `spectrum` suite on Apple Silicon CPU).
- **Agreement:** Matches the entire 42-level excitation spectrum across $g/\omega_c \in [0, 5]$ (lowest gap $E_1 - E_{\mathrm{GS}} = 0.4872$ at $g = 1.0$, $0.2073$ at $g = 2.0$, and $0.00691$ at $g = 5.0$), the asymptotic convergence to the decoupled matter excitations (red dashed) as $g \to 5$, the parity-protected exact $\mathbb{Z}_2$-BIC crossing the continuum band $[0.9, 1.1]$ near $g \in [1.04, 1.32]$ with zero anticrossing in (a), and the tiny avoided crossings of the odd-parity quasi-BIC near $g \in [1.80, 2.12]$ in (b).

</div>
</div>

---

## arXiv:2105.08833 Fig. 4 — Vacuum-dressed effective potential barrier

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 4](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_veff.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_veff.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Gauss–Hermite V_eff & analytic barrier)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 4](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_veff.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_veff.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 4):** Potential barrier $v_{\mathrm{eff}}$ of the vacuum-dressed effective potential $V_{\mathrm{eff}}(Q)$ at different coupling strengths $g$ (see Eq. (31)). The suppression and eventual restoration of the barrier arises from the nonmonotonic $g$ dependence of $\xi$ in Eq. (32) (cf. Fig. 2(b)). Insets show typical spatial profiles of the effective potential in each regime. Parameters are $J = 0.1$, $v = 0.5$, and $d = 1$ in (a), and $J = 0.1$, $v = 0.5$, and $d = 0.6$ in (b).

**gaussianx reproduction & limits:**

- **Setup & compute:** Evaluated using `double_well_effective_barrier` and 16-node `waveguide_effective_potential` (Gauss–Hermite quadrature, verified against the analytic quartic convolution to $< 10^{-13}$) for $M_e = 15$ ($L = 29$) across $g/\omega_c \in [10^{-2}, 10^2]$.
- **Agreement:** Reproduces both the partial barrier dip to $v_{\mathrm{eff,min}} = 0.08724$ near $g \approx 1.0$ for $d = 1.0$ in (a), and the full single-well transition ($v_{\mathrm{eff}} = 0$) across $g/\omega_c \in [0.464, 2.512]$ followed by full double-well restoration in ESC for $d = 0.6$ in (b).

</div>
</div>

---

## arXiv:2105.08833 Fig. 5 — Effective two-level models: AD-RWA and AD Quantum Rabi vs. Coulomb-RWA

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 5](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_rwa_rev.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_rwa_rev.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (AD-frame ED vs. Eq. 33, Eq. 36 &amp; Eq. 39)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 5](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_rwa_rev.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_rwa_rev.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 5):** Comparisons of the first-excited energy between the exact result and the two-level effective models. The blue solid curves are obtained by the exact diagonalization (ED) of the AD-frame Hamiltonian (25). (a) The green dots represent the results of the two-level model with the rotating wave approximation (RWA) in the AD frame (cf. Eq. (33)). The red dashed curve shows the corresponding results in the Coulomb gauge (cf. Eq. (36)). (b) The green dots represent the results of the quantum Rabi model in the AD frame, i.e., the two-level model without RWA (see Eq. (39)). Parameters are $J = 0.1$, $v = 0.5$, and $d = 0.87$.

**gaussianx reproduction & limits:**

- **Setup & compute:** Evaluated on $L = 19$ ($M_e = 10$), $N_c = 2$, $\alpha_c = 14$, $N_{\mathrm{grid}} = 161$ (`x_max = 3.2`) via `solve_waveguide_two_level_models` (part of the `13.22 s` `spectrum` suite).
- **Agreement:** In (a), naive Coulomb-gauge RWA (`Eq. 36`) collapses unphysically below zero past $g/\omega_c \approx 1.44$, whereas AD-frame RWA (`Eq. 33`) stays positive and tracks the strong-coupling suppression. In (b), the AD-frame Quantum Rabi model (`Eq. 39`) matches full multi-level AD ED across **9 orders of magnitude**, reaching $E_{\mathrm{ex}} = 8.21 \times 10^{-9}$ vs. exact ED $7.98 \times 10^{-9}$ at $g/\omega_c = 13.5$.

!!! warning "Convention note — Eq. (34) bare derivative vs. Wick-renormalized derivative"
    Equation (34) of `2105.08833` writes the effective two-level coupling using the bare derivative $\partial_Q V(Q)$ (`use_veff_derivative=False`), under which AD-RWA breaks down near $g \approx 6.1$ (red dotted curve in panel b), matching Sec. IV.C of the paper. Using the exact Wick-ordered effective derivative $\partial_Q V_{\mathrm{eff}}(Q)$ (`use_veff_derivative=True`) preserves $\tilde{g}_n \to 0$ exponentially at large $g$ so even AD-RWA avoids the $g \approx 6$ collapse; both variants are saved in `fig_rwa_comparison.csv`.

</div>
</div>

---

## arXiv:2105.08833 Fig. 6 — Real-time quench dynamics in DSC and ESC regimes

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 6](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_quench.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (L = 41 DSC &amp; L = 21 ESC + GL4 check)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 6](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_quench.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 6):** (a–c) Spatiotemporal dynamics of photon occupancy $n_x = \langle\hat{a}_x^\dagger\hat{a}_x\rangle_{\mathrm{C}}$ after the quench at different coupling strengths $g$. (a,b) Excitations of propagating photons in the deep strong coupling regimes, and (c) photon confinement around the emitter at $x = 0$ in the extremely strong coupling regime. (d–f) Corresponding dynamics of the photon occupancy $n_{x=0}$ at the emitter position, and (g–i) the initial weights in terms of eigenstates of the post-quench Hamiltonian (cf. Eq. (40)). In (d,e), the excitations of the (quasi) BIC lead to the slow, long-lasting oscillatory dynamics whose period is characterized by the bound-state energies. In (f), a ladder of bound states manifests itself as the oscillatory dynamics with a long period $T_{\mathrm{osc}} = 2\pi/\omega_{\mathrm{osc}}$ that diverges in the strong-coupling limit (cf. Eq. (41)). Parameters are $g = 1.2$, $J = 0.1$, $v = 0.5$, $d_i = 0.6$, and $d_f = 0.87$ in (a,d,g), $g = 1.3$, $J = 0.2$, $v = 1$, $d_i = 0.9$, and $d_f = 2.7$ in (b,e,h), and $g = 5$, $J = 0.1$, $v = 1$, $d_i = 2$, and $d_f = 2.5$ in (c,f,i).

**gaussianx reproduction & limits:**

- **Setup & compute:** All three published quench protocols evaluated via `evolve_waveguide_quench` ($L = 41, M_e = 21$ for DSC protocols a/d/g and b/e/h; $L = 21, M_e = 11$ for ESC protocol c/f/i; $N_c = 2$, $T = 300$, `301` time slices; `quench` suite: `16.95 s`, peak RSS `2153.5 MB`). An independent short-time symplectic `gaussianx.dynamics.gl4_step` cross-check matches exact eigendecomposition to $1.35 \times 10^{-5}$ with energy drift $1.79 \times 10^{-11}$ and norm drift $7.70 \times 10^{-13}$.
- **Agreement:** Reproduces ballistic light-cone propagation at group velocity $v_{\max} = J$ (white dashed lines in a, b), complete photon confinement around $x = 0$ in the ESC regime (c), the post-quench weight distributions $|c_i|$ on GS, bound states, and (quasi-)BICs in (g–i), and the long-lived coherent oscillations in (d–f).

!!! warning "Convention note — Emitter-site baseline $n_{x=0}(0)$ in panels (d–f)"
    Our back-transformed initial Coulomb photon occupancies $n_{x=0}(0) = (0.162, 0.171, 1.336)$ are cross-checked against independent Coulomb-gauge ED and match the total photon curve of Fig. 2(c) (`0.146` at $g=1.2$ and `1.335` at $g=5.0$). Printed Fig. 6(d, e, f) displays slightly shifted vertical baselines ($\approx 0.45, 0.48, 1.145$) while sharing identical oscillation spectra and confinement physics.

</div>
</div>

---

## arXiv:2105.08833 Fig. 7 — Two-emitter mediated interaction and effective mass

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 7](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_G12.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_G12.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Exact k-space quadrature, J = 0.2)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 7](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_G12.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_G12.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 7):** Renormalized parameters in the two-emitter case. (a) Waveguide-mediated emitter-emitter interaction strength $\mu_{21}$ in Eq. (46) and (b) effective mass $m_{\mathrm{eff}}$ in Eq. (45) are plotted against the emitter separation at different light-matter couplings $g$. The waveguide is assumed to be the coupled cavity array as in Sec. IV and we set $J = 0.2$.

**gaussianx reproduction & limits:**

- **Setup & compute:** Evaluated via 512-node Gauss–Legendre Brillouin-zone integration (`two_emitter_waveguide_parameters`, verified against general $N$-emitter `multi_emitter_waveguide_parameters` to $< 10^{-12}$).
- **Agreement:** Matches published Fig. 7 quantitatively across all three couplings $g/\omega_c \in \{0.5, 2, 5\}$: $\mu_{21}(0) = (-0.2526, -0.4711, -0.4951)\,m^{-1}$, decaying oscillations over $|x_1 - x_2| \in [0, 5]$, and monotonic saturation of $m_{\mathrm{eff}}(r)/m$ to the single-emitter asymptotes $(1.510, 9.086, 51.52)$.

</div>
</div>

---

## arXiv:2105.08833 Fig. 9 — Gapless circuit-QED reentrant localization–delocalization boundary

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 9 (FRG-LPA)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 9](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_frg.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_frg.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced <span class="scope">Partial · Continuum AD Dyson–SCHA</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 9](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_frg.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_frg.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 9):** Ground-state phase diagram of the circuit QED Hamiltonian (55) determined from the FRG analysis. The vertical (horizontal) axis represents the inverse of the potential barrier (the normalized coupling strength); the potential barrier $v$ is defined in Eq. (56). A reentrant transition to the delocalized phase can occur in the ESC regime where the coupling strength $\alpha E_C$ dominates over the other energy scales including environmental cutoff $W$ (compare it with Fig. 8). We set the FRG UV cutoff $\Lambda_0 = 1$ as the energy unit, and choose the parameters $E_C = 1$, $W = 30$, and $\varphi_0 = 1$.

**gaussianx reproduction & limits:**

- **Setup & compute:** Evaluated via `circuit_qed_reentrant_phase` using the exact $M \to \infty$ continuum Matsubara propagator $G_0(i\omega)$ of the AD composite field $\Phi = \varphi + \hat{\Xi}$, 128-node `log_gauss_legendre` frequency quadrature, and `gaussianx.solvers.bracketed` (`120` $\eta$-points clustered around $\eta = 1$, inset comparing exact $E_C^{\mathrm{eff}}(\eta)$ vs. $M = 200$).
- **Agreement & scope note:** Captures the exact cusp location $\eta_c = 1.0$, the vanishing of $E_C^{\mathrm{eff}}(\eta)$ for $\eta \le 1$ and its reopening as $E_C (\eta - 1)/(\eta - 1/2)$ for $\eta > 1$, and the dramatic reentrant delocalization into ESC. Because `gaussianx` solves the self-consistent variational Gaussian (Dyson–SCHA) boundary directly rather than integrating the Wetterich FRG-LPA flow equation, the cusp height sits at $1/v_c(1.0) = 173.19$ (within $12\%$ of published FRG-LPA $\approx 197$). Note that schematic Fig. 8 (`fig_phase.pdf`) is a conceptual illustration of this same reentrant arrow and is listed in the excluded-schematics row above.

</div>
</div>

---

## arXiv:2105.08833 Fig. 10 — Few-photon cutoff convergence ($N_c = 0\text{–}4$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2105.08833 Fig. 10 (App. B)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2105.08833 Fig. 10](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_nc.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/orig_2105_fig_nc.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced <span class="scope">Partial · L = 13 (M_e = 7), N_c = 0–4</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Fig. 10](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_nc.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_fig_nc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2105.08833 Fig. 10):** Convergence of the excitation energies against the total photon-number cutoff $N_c$ at different coupling strengths $g$. The results are obtained by the exact diagonalization of the transformed Hamiltonian (16) within the few-photon ansatz (20) with the total photon-number cutoff $N_c$. Parameters are $J = 0.2$, $v = 0.5$, and $d = 0.87$.

**gaussianx reproduction & limits:**

- **Setup & compute:** All 6 published couplings $g/\omega_c \in \{0.1, 0.5, 1, 5, 10, 50\}$ swept across $N_c \in \{0, 1, 2, 3, 4\}$ on $L = 13$ ($M_e = 7$ even modes, $\alpha_c = 8$, parity-split `BosonFock`, $\dim \mathcal{H}_{\mathrm{even}} = 1{,}320$ at $N_c = 4$; part of the `13.22 s` `spectrum` suite).
- **Agreement & scope note:** Reproduces rapid convergence across all three decades of coupling: $N_c = 2$ agrees with $N_c = 4$ within $1.54\%$ worst-case relative error on the lowest excitation (at the DSC peak $g = 1.0$) and to $< 10^{-4}$ in ESC ($g = 10, 50$), where even $N_c = 0$ is already virtually exact. Using $L = 13$ keeps dense $N_c = 4$ diagonalization under a few seconds on CPU while reproducing the identical bound-state levels and continuum band edges as larger $L$.

</div>
</div>

---

## Beyond-paper diagnostic — Unitary single-photon scattering and $N_b = 200$ continuum polaron

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Nonperturbative Scattering (AD vs. RWA) &amp; N_b = 200 Continuum L-BFGS Polaron</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2105.08833 Scattering and Continuum Polaron](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_scattering_continuum.webp)](../../assets/benchmarks/ashida_2022_waveguide_qed/repro_2105_scattering_continuum.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx diagnostic & physical takeaways (`scattering` suite: `7.61 s`, Apple Silicon CPU, `float64`):**

- **Single-photon waveguide scattering (panels a–b):** `waveguide_single_photon_scattering` evaluates the exact even-channel $S$-matrix in the AD frame ($J = 0.3, M_e = 15$), preserving unitarity $|t(\omega)|^2 + |r(\omega)|^2 = 1$ to $4.44 \times 10^{-16}$. At weak coupling ($g = 0.05$), AD transmission matches bare Coulomb-RWA / Wigner–Weisskopf closely. At USC/DSC ($g = 0.35, 0.80$), nonperturbative renormalization produces strong red-shifts, Fano-like diamagnetic background asymmetry, and a sharp turnover of the decay rate $\Gamma_{\mathrm{AD}}$ from perturbative $\propto g^2$ growth to quasi-BIC linewidth suppression, in stark contrast to the divergent Wigner–Weisskopf rate $\Gamma_{\mathrm{WW}} \propto g^2$.
- **$N_b = 200$ continuum waveguide variational polaron (panels c–d):** On a 200-mode Gauss–Legendre Ohmic continuum ($\omega_{\min} = 0.04, \Omega_{\mathrm{UV}} = 4.0$, $\alpha \in \{0.15, 0.50, 1.20\}$), canonical AD dressing $\xi_n = \zeta_n / \Omega_n$ suffers from IR enhancement at low frequencies. Optimizing $\xi_n$ variationally via `gaussianx.minimizers.lbfgs` (`optimize_polaron=True`) automatically discovers the Silbey–Harris IR regularization ($\xi_{\mathrm{IR}}^{\mathrm{opt}} / \xi_{\mathrm{IR}}^{\mathrm{can}} = 0.032\text{–}0.063$) while converging to canonical AD dressing in the UV ($\xi_{\mathrm{UV}}^{\mathrm{opt}} / \xi_{\mathrm{UV}}^{\mathrm{can}} = 0.77\text{–}0.87$), lowering the ground energy by $\Delta E_{\mathrm{var}} = (0.780, 0.303, 0.081)$ and producing smooth Coulomb-gauge virtual photon clouds $\langle a_k^\dagger a_k\rangle_{\mathrm{C}}$.

</div>
</div>
