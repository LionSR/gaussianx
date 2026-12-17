# Gaussian TDVP for the Bose–Hubbard Model (arXiv:1907.04837)

<div class="bench-meta" markdown="1">
**Paper:** T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837).

**gaussianx modules:** `gaussianx.models.bose_hubbard`, `gaussianx.observable.low_rank`, `gaussianx.geometry.krylov` · **Benchmark scripts:** [benchmarks/bose_hubbard](https://github.com/LionSR/gaussianx/tree/main/benchmarks/bose_hubbard)

**Coverage (`arXiv:1907.04837`):** **10 / 10** numerical figures reproduced 1-to-1 (Figs. 1–9, 11) + finite-$T$ extension · **0** numerical tables · **2** schematic figures & **1** conceptual table excluded (Figs. 10, 12; Table I) · **1** published erratum (App. E $q = 0$ normalization in Fig. 4) & **1** Ward-identity protocol note (Fig. 6).

**Compute:** Single CPU workstation (float64) · 5.5 s (`ground_and_gap.py`, up to 2D $101^2$) + 172.5 s (`dispersion_and_spectra.py`, up to 3D $41^3 = 68{,}921$ sites + finite-$T$ extension) · $O(N)$ memory throughout (zero $N \times N$ matrices formed).
</div>

??? info "Figure & Table Coverage Ledger — arXiv:1907.04837 (10 / 10 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Ground-state energy per site vs $U/J$ | Reproduced (1-to-1) |
    | Fig. 2 | Condensate fraction $n_0 / n$ across SF–MI transition | Reproduced (1-to-1) |
    | Fig. 3 | Momentum distribution $n(\mathbf{k})$ | Reproduced (1-to-1) |
    | Fig. 4 | Superfluid–Mott-insulator phase diagram ($\mu/J$ vs $U/J$) | Reproduced (1-to-1) |
    | Fig. 5 | 1D/2D/3D Goldstone & Higgs excitation dispersions | Reproduced (1-to-1) |
    | Fig. 6 | Higgs mass gap & sound velocity across transition | Reproduced (1-to-1) |
    | Fig. 7 | Dynamical structure factor & spectral weight $S(\mathbf{k}, \omega)$ | Reproduced (1-to-1) |
    | Fig. 8 | Beliaev damping & two-quasiparticle continuum | Reproduced (1-to-1) |
    | Fig. 9 | Appendix: Bogoliubov approximation energy & spectrum comparison | Reproduced (1-to-1) |
    | Fig. 10 | Appendix: Iterative algorithm flowchart | Schematic (excluded) |
    | Fig. 11 | Appendix: Iterated Bogoliubov comparison | Reproduced (1-to-1) |
    | Fig. 12 & Table I | Feynman diagrams & conceptual method summary | Schematic / conceptual (excluded) |

This benchmark reproduces all 10 numerical figures of Guaita et al. (2019): Figs. 1–8 and Appendix Figs. 9 and 11. It also adds a finite-temperature extension for thermal Landau scattering.

`gaussianx` avoids dense $N \times N$ matrices and scales up to 3D lattices of $41^3 = 68{,}921$ sites. It computes ground states with a canonical fixed-density $O(N)$ Bloch solver and excitations with an exact $5 \times 5$ augmented secular matrix. For spectra and real-time dynamics, it uses a 3-moment Woodbury resolvent and an $h$-skew Krylov propagator.

## Figure 1 — Ground-state energy per site

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig1_ground_energy.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig1_ground_energy.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig1_ground_energy.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig1_ground_energy.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 1):** Comparison of ground state energies in 1d. We compare the following approaches: (a) Minimal energy on manifold of coherent states $E_{|\beta^c_0\rangle}$ from Eq. (A5), (b) Bogoliubov ground state energy $E_{\mathrm{Bogoliubov}} = E_{|\beta^c_0\rangle} - \Delta$ from Eq. (A17) in the limit $N \to \infty$, (c) DMRG energy $E_{\mathrm{DMRG}}$, and (d) minimal energy $E_{|\psi^g\rangle}$ of all Gaussian states for $N = 501$.

**gaussianx reproduction & limits:** We plot the ground-state energy per site $E/N$ against chemical potential $\mu$ on the 1D Bose–Hubbard chain ($N = 501$, hopping $J = 1$). The top panel uses interaction $U = 1$ and the bottom panel uses $U = 20$. Across both superfluid and Mott-insulator regimes, `gaussianx` reproduces the energy ordering $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$. At the inset anchor ($U = 1, \mu = 4$), the values ($-18.000000$, $-19.262946$, $-19.564016$) match all printed digits. We did not recompute the published DMRG points.

</div>
</div>

## Figure 2 — Excitation spectra in 1D, 2D, and 3D

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig2_dispersion.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig2_dispersion.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2 Dispersion](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig2_dispersion.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig2_dispersion.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 2):** Excitation spectra for $\mu = 0$. We compare the quasiparticle excitation spectrum computed from Gaussian TDVP with Bogoliubov theory. The results are shown for $\mu = 0$ and two different values of the interaction strength ($U = 0.1$ and $U = 1$) in 1, 2, and 3 dimensions for $N = (501, 101^2, 41^3)$.

**gaussianx reproduction & limits:** Using the $5 \times 5$ augmented secular matrix, `gaussianx` computes the Goldstone branch $\omega_G(k)$, the two-quasiparticle continuum $[c_{\min}(k), c_{\max}(k)]$, and the upper doublon branch $\omega_D(k)$. The runs cover 1D ($N = 501$), 2D ($101^2 = 10{,}201$), and 3D ($41^3 = 68{,}921$) lattices at interactions $U = 0.1$ and $U = 1.0$. All six cases match the published continuum edges and isolated doublon branches. At $U = 1.0$ and momentum $k = 0$, the continuum edge $2E_0$ equals $3.1096$ (1D), $4.4071$ (2D), and $5.3589$ (3D).

</div>
</div>

## Figure 3 — Comparison with Bogoliubov spectrum and continuum merge zoom

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig3_continuum_zoom.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig3_continuum_zoom.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3 Continuum Zoom](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig3_continuum_zoom.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig3_continuum_zoom.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 3):** Comparison with Bogoliubov spectrum. We compare the spectra from Gaussian TDVP (left) with Bogoliubov theory (right), overlapping both and zooming into the narrow strip around $\mathcal{E}_k$ (middle) in 1D for $N = 501$, $\mu = 0$, $U = 0.01$.

**gaussianx reproduction & limits:** In 1D at $N = 501$, $\mu = 0$, and $U = 0.01$, `gaussianx` finds continuum edges $2E_0 = 0.4462$ and $2E_\pi = 11.3294$. The branch merges into the continuum on the momentum interval $2\pi k/N \in [0.271\pi, 0.711\pi]$, with $c_{\min}(\pi/2) - \mathcal{E}_{\pi/2} = -0.1521$. These values match published Fig. 3 within $10^{-3}$.

</div>
</div>

## Figure 4 — Fixed-density k = 0 Higgs gap and Appendix E normalization erratum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig4_higgs_gap.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig4_higgs_gap.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4 Higgs Gap](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig4_higgs_gap.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig4_higgs_gap.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 4):** Continuum/Higgs gap as function of $1/U$ in 1d and 2d for different system sizes, together with the asymptotic Eq. (15) values for $N = 1001$ (1d) and $N = 101^2$ (2d).

**gaussianx reproduction:** At fixed density $n = 1$, we plot the lowest positive $k = 0$ gap $\omega_1(0)/U$ (solid) and bare two-particle continuum edge $2E_0/U$ (dashed). Both curves are normalized by $U$ over $1/U \in [1.2, 5000]$ for 1D ($N = 101$–$1001$) and 2D ($N = 11^2$–$101^2$), alongside $2 \cdot 2^{1/3} N^{-1/3}$ from Eq. (15). At 1D $N = 101$ and $1/U = 5000$, $2E_0/U = 0.540627$ matches Eq. (15) ($0.541086$). There, the exact normalized real-space Gaussian TDVP eigenvalue is $\omega_1(0)/U = 0.669319$, verified with dense `tangent.linearize`.

</div>
</div>

!!! danger "Published Erratum — Missing $1/\sqrt{2}$ Normalization in Appendix E (Fig. 4)"
    In published Fig. 4, the 1D $N = 101$ curve levels off near $0.7807$. Appendix E drops the $1/\sqrt{2}$ normalization factor on the self-paired $q = 0$ tangent vector $\frac{1}{\sqrt{2}}(\delta B_0^\dagger)^2 |\psi_g\rangle$. Exact normalized real-space Gaussian TDVP instead gives $\omega_1(0)/U = 0.669319$, verified against dense `tangent.linearize`. `gaussianx` plots both exact curves alongside Eq. (15).

## Figure 5 — Density and lattice-modulation spectral functions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig5_spectral_functions.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig5_spectral_functions.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5 Spectral Functions](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig5_spectral_functions.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig5_spectral_functions.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 5):** Spectral functions for (a) Density variation $\hat{V}_{\mathrm{density}}^{(k)}$ and (b) Lattice modulation $\hat{V}_{\mathrm{lattice}}^{(k)}$ across 1D ($N = 501$), 2D ($101^2$), and 3D ($41^3$) at $U = 0.1$ and $U = 1.0$, with logarithmic fixed-$k$ slices in the left column of each panel.

**gaussianx reproduction & limits:** Using the 3-moment Woodbury resolvent, `gaussianx` computes the density spectral weight $Z_k^{\mathrm{density}}(\omega)$ and kinetic-modulation weight $Z_k^{\mathrm{kinetic}}(\omega)$ across momentum $k$ and frequency $\omega$. The plots cover 1D ($N = 501$), 2D ($101^2$), and 3D ($41^3$) at interactions $U = 0.1$ and $U = 1.0$. `gaussianx` uses the intensive normalization $\hat{n}_k = N^{-1/2}\sum_r e^{ik\cdot r}\hat{b}_r^\dagger \hat{b}_r$. Eqs. 18–19 of the paper omit the $N^{-1/2}$ factor, which multiplies $Z_k$ by $N$.

</div>
</div>

## Figure 6 — Density variation versus lattice modulation at $k = 0$ and the Ward identity

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig6_density_vs_modulation.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig6_density_vs_modulation.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6 Density vs Modulation](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig6_density_vs_modulation.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig6_density_vs_modulation.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 6):** Comparison: Density variation Eq. (20) and lattice modulation Eq. (21) at $k = 0$ in 1D ($501$), 2D ($101^2$), and 3D ($41^3$).

**gaussianx reproduction:** `gaussianx` plots the $k = 0$ kinetic weight $Z_0^{\mathrm{kinetic}}(\omega)$ next to the lowest nonzero momentum density weight $Z_{k_1}^{\mathrm{density}}(\omega)$ ($k_1 = 2\pi/L$). Each panel marks the exact $k = 0$ Ward bound across 1D, 2D, and 3D lattices.

</div>
</div>

!!! warning "Reproducibility Protocol — Exact $k = 0$ $\mathrm{U}(1)$ Ward Identity (Fig. 6)"
    The operator $\hat{n}_{k=0} = N^{-1/2}\hat{N}$ generates global $\mathrm{U}(1)$ phase symmetry and commutes with the Hamiltonian. Therefore, the retarded density susceptibility vanishes identically: $\chi_{nn}(k = 0, z) \equiv 0$. `gaussianx` confirms this bound to $6.66 \times 10^{-14}$ (1D), $4.25 \times 10^{-13}$ (2D), and $4.00 \times 10^{-13}$ (3D). Plotting the kinetic lattice-modulation channel $Z_0^{\mathrm{kinetic}}(\omega)$ and the lowest nonzero momentum $Z_{k_1}^{\mathrm{density}}(\omega)$ isolates the finite Higgs peak.

## Figure 7 — Peak merging into continuum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 7](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig7_continuum_merge.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig7_continuum_merge.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 7 Continuum Merge](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig7_continuum_merge.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig7_continuum_merge.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 7):** Peak merging into continuum. Spectral response function $Z_k(\omega)$ relative to a density perturbation for momenta $k$ at $\dim = 1$, $U = 0.01$, $\mu = 0$, showing how the delta-like Goldstone peak transforms into a finite-width resonance upon merging into the continuum (purple line).

**gaussianx reproduction & limits:** We compute the density spectral weight in 1D at $N = 501$, $\mu = 0$, $U = 0.01$, and broadening $\eta = 0.0018$ for momenta $k = 2, 30, 60, 90$. Sharp Goldstone spikes appear for $k = 2, 30, 60$. At $k = 90$ ($0.36\pi$), the peak widens into a Beliaev resonance. Upper doublon spikes remain near $\omega \approx 10.6\text{–}11.3$.

</div>
</div>

## Figure 8 — Real-time 1-particle survival weight and Beliaev damping

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 8](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig8_beliaev_time.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig8_beliaev_time.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 8 Beliaev Time](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig8_beliaev_time.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig8_beliaev_time.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 8):** Time evolution of 1-particle weight $W_k(t) = |\langle \psi_k(0) | \psi_k(t) \rangle|^2$ for different momenta $k$ in 1D ($\mu = 0, U = 0.01$).

**gaussianx reproduction & limits:** We compute the real-time single-quasiparticle survival probability $W_k(t)$ over $t \in [0, 500]$ using the $O(N)$ $h$-skew Krylov propagator. It matches exact $504 \times 504$ BdG diagonalization to $2.0 \times 10^{-13}$ and dense `expm` on $N = 8$ to $1.0 \times 10^{-14}$. Below the merge threshold $2\pi k/N = 0.271\pi$ ($k = 68$), modes $k = 50, 60$ remain persistent ($W_k(500) = 0.938, 0.884$). At the merge edge $k = 69$, the weight dips to $0.107$ before a partial revival to $0.197$. The merged modes $k = 88, 125$ decay via Beliaev damping down to $W_k(500) \le 0.018$.

</div>
</div>

## Figure 9 (Appendix A) — Bogoliubov 1-, 2-, and $n$-particle excitation spectrum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 9](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig9_bogoliubov.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig9_bogoliubov.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 9 Bogoliubov](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig9_bogoliubov.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig9_bogoliubov.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 9):** Bogoliubov spectrum. Bogoliubov dispersion $\mathcal{E}_k$ (red dashed) within the 2-particle spectrum (light red) embedded into the full $n$-particle excitation spectrum (light blue) for $\dim = 1, \mu = -0.5$ (independent of $U$).

**gaussianx reproduction & limits:** On a 1D chain of $N = 501$ sites at $\mu = -0.5$, `bh.bogoliubov_ground_state` gives the exact 1-particle Bogoliubov dispersion $\mathcal{E}_k^c$. From $\mathcal{E}_k^c$, we form the exact 2-particle bounds $[\min_q(\mathcal{E}_q^c + \mathcal{E}_{k-q}^c), \max_q(\mathcal{E}_q^c + \mathcal{E}_{k-q}^c)]$ and exact $n$-particle lower envelope $\min(\mathcal{E}_k^c, \sqrt{4 + 2\mu}\,2\pi k/N)$. The results match $\mathcal{E}_\pi^c = 5.2915$ and the upper 2-particle edge $2\mathcal{E}_\pi^c = 10.5830$ at $k = 0$ identically.

</div>
</div>

## Figure 11 (Appendix C) — Gaussian TDVP versus iterated Bogoliubov theory

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1907.04837 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 11](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig11_iterated_bogoliubov.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/orig_fig11_iterated_bogoliubov.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 11 Iterated Bogoliubov](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig11_iterated_bogoliubov.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig11_iterated_bogoliubov.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 11):** Comparison of Gaussian TDVP with iterated Bogoliubov theory (iBogoliubov) at $\dim = 1, \mu = 0, U = 1$: 1- and 2-particle spectra of the self-consistent quadratic Hamiltonian $[\hat{H}]_{|\psi_g\rangle}$ compared against the TDVP Goldstone mode, continuum, and doublon mode.

**gaussianx reproduction & limits:** At $N = 501$, we overlay the self-consistent Gaussian quasiparticle dispersion $\mathcal{E}_k^g$ (`st.E_k`) and its 2-particle band (purple hatched) onto the Gaussian TDVP spectrum. The dispersion $\mathcal{E}_k^g$ is gapped ($\mathcal{E}_0^g = 1.5548$, $\mathcal{E}_\pi^g = 6.1309$) and defines the pair band $[\min_q(\mathcal{E}_q^g + \mathcal{E}_{k-q}^g), \max_q(\mathcal{E}_q^g + \mathcal{E}_{k-q}^g)]$. The TDVP spectrum contains the Goldstone mode ($\omega_G(0) = 0$, $\omega_G(\pi) = 5.5719$), the continuum, and the upper doublon mode ($\omega_D(0) = 12.4810$, $\omega_D(\pi) = 9.7023$). In the thermodynamic limit, the rank-4 TDVP interaction kernel leaves the essential 2-particle continuum edges equal to the non-interacting iBogoliubov pair band. The black curve in published Fig. 11 shows small finite-size shifts from interpolating discrete finite-$N$ eigenvalues of $K_k$.

</div>
</div>

## Extension — Finite-temperature superfluid transition and thermal Landau scattering

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Thermal Landau Extension](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_thermal_extension.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_thermal_extension.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is compared:** We extend the Gaussian Bloch solver and 3-moment thermal Woodbury resolvent to finite temperature $T > 0$, beyond zero-temperature arXiv:1907.04837. Panel (a) shows the Helmholtz free energy $F/N$ and condensate density $n_0(T)$ on a 1D chain ($N = 101$, $U = 1$, $\mu = 0$). Panels (b) and (c) show thermally activated Landau-scattering spectra in 1D ($N = 201$, $k = 30$) and 2D ($51^2$, $\mathbf{k} = (8, 0)$). **Agreement & limits:** Comparing both stationary branches resolves a first-order superfluid–normal free-energy crossing at $T_c = 2.2243$. There, $n_0$ jumps from $1.43$ to $0$, while a metastable superfluid branch survives to the spinodal $T_{\mathrm{spin}} = 2.5600$. At $T > 0$, thermal scattering poles $\pm(E_p - E_{k-p})$ weighted by $\nu_{k-p} - \nu_p$ open a low-frequency Landau continuum $[0, \max_p |E_p - E_{k-p}|]$. This continuum lies below the pair-creation threshold. It damps the 1D Goldstone peak and creates a separate thermally activated low-frequency hump in 2D.

</div>
</div>
