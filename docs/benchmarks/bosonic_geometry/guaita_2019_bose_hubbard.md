# Gaussian TDVP for the Bose–Hubbard Model (arXiv:1907.04837)

<div class="bench-meta" markdown="1">
**Paper:** T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837).

**gaussianx modules:** `gaussianx.models.bose_hubbard`, `gaussianx.observable.low_rank`, `gaussianx.geometry.krylov` · **Benchmark scripts:** [benchmarks/bose_hubbard](https://github.com/LionSR/gaussianx/tree/main/benchmarks/bose_hubbard)
</div>

This benchmark reproduces Figs. 1–8 of Guaita et al. (2019) for the bosonic Gaussian time-dependent variational principle (TDVP) on the 1D, 2D, and 3D Bose–Hubbard model, together with a finite-temperature thermal Landau-scattering extension. Using a canonical fixed-density $O(N)$ Bloch solver, an exact $5 \times 5$ augmented secular matrix, a 3-moment Woodbury resolvent, and an $h$-skew Krylov propagator, gaussianx scales without forming dense $N \times N$ matrices up to 3D lattices of $41^3 = 68{,}921$ sites.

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

**Original caption (arXiv:1907.04837 Fig. 1):** Comparison of ground state energies in 1d. We compare the following approaches: (a) Minimal energy on manifold of coherent states $E_{|\beta^c_0\rangle}$ from Eq. (A5), (b) Bogoliubov ground state energy $E_{\mathrm{Bogoliubov}} = E_{|\beta^c_0\rangle} - \Delta$ from Eq. (A17) in the limit $N \to \infty$, (c) DMRG energy $E_{\mathrm{DMRG}}$, and (d) minimal energy $E_{|\psi^g\rangle}$ of all Gaussian states for $N = 501$. The DMRG results were computed for finite systems with open boundary conditions and then extrapolated to the thermodynamic limit $N \to \infty$. The Gaussian state energy $E_{|\psi^g\rangle}$ at $N = 501$ appears to have already substantially reached the thermodynamic limit value.

**gaussianx reproduction & limits:**

- **Setup:** The canonical fixed-density $O(N)$ Gaussian Bloch solver computes ground-state energy per site $E/N$ vs chemical potential $\mu$ on the 1D Bose–Hubbard chain ($N = 501$, hopping $J = 1$) at interactions $U = 1$ (top) and $U = 20$ (bottom).
- **Agreement:** gaussianx reproduces the ordering $E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$ across both superfluid and Mott-insulator parameter ranges and matches the $U = 1, \mu = 4$ inset anchor ($-18.000000$, $-19.262946$, $-19.564016$) to all printed digits.
- **Limits & errata:** Published DMRG comparison points were not recomputed; no paper discrepancies affect this figure.

</div>
</div>

## Figure 2 — Excitation dispersions across 1D, 2D, and 3D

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

**Original caption (arXiv:1907.04837 Fig. 2):** Excitation spectra for $\mu = 0$. We compare the quasiparticle excitation spectrum computed from Gaussian TDVP with Bogoliubov theory. The results are shown for $\mu = 0$ and two different values of the interaction strength ($U = 0.1$ and $U = 1$) in 1, 2, and 3 dimensions. The spectrum was computed as eigenvalues of $K^a{}_b$ from Eq. (10), where we interpolated the continuum part of the spectrum from finite systems. The computations were performed for $N = (501, 101^2, 41^3)$ for $\dim = (1, 2, 3)$, respectively.

**gaussianx reproduction & limits:**

- **Setup:** The $5 \times 5$ augmented secular matrix resolves the Goldstone branch $\omega_G(k)$, two-quasiparticle continuum $[c_{\min}(k), c_{\max}(k)]$, and upper doublon branch $\omega_D(k)$ across 1D ($N = 501$), 2D ($101^2 = 10{,}201$), and 3D ($41^3 = 68{,}921$) at $\mu = 0$ with $U = 0.1$ and $1.0$.
- **Agreement:** All six 1D–3D dispersion regimes match the published continuum edges and isolated doublon branches (for example, at $U = 1.0$, $k = 0$: $2 E_0 = 3.1096$ in 1D, $4.4071$ in 2D, and $5.3589$ in 3D).
- **Limits & errata:** Continuum edges are evaluated directly on the published finite lattices ($N = 501, 101^2, 41^3$) without thermodynamic extrapolation; no paper discrepancies affect Fig. 2.

</div>
</div>

## Figure 3 — Continuum merge zoom in 1D ($U = 0.01, \mu = 0$)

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

**Original caption (arXiv:1907.04837 Fig. 3):** Comparison with Bogoliubov spectrum. We compare the spectra from Gaussian TDVP (left figure) with the one from Bogoliubov theory (right figure). For this, we overlap both figures (middle figure) and zoom into the narrow light strip around the Bogoliubov dispersion relation $\mathcal{E}_k$ (red dotted line). We see that the Goldstone mode merges into the TDVP continuum spectrum in the same region, where free Bogoliubov theory predicts $\mathcal{E}_k$ to lie inside the 2-particle continuum (indicated by arrows). The TDVP was performed in 1 dimension for $N = 501$, $\mu = 0$, and $U = 0.01$.

**gaussianx reproduction & limits:**

- **Setup:** The $5 \times 5$ augmented secular matrix resolves the full 1D $N = 501, \mu = 0, U = 0.01$ Gaussian TDVP dispersion (panel a) and the zoomed strip $\omega - E_k^c$ around the Bogoliubov dispersion alongside the free Bogoliubov 2-particle and $n$-particle continua (panel b).
- **Agreement:** At 1D $N = 501, \mu = 0, U = 0.01$, gaussianx yields $2 E_0 = 0.4462$, $2 E_\pi = 11.3294$, and a continuum merge interval $2\pi k/N \in [0.271\pi, 0.711\pi]$ with $c_{\min}(\pi/2) - E^c_{\pi/2} = -0.1521$, matching published Fig. 3 to $10^{-3}$.
- **Limits & errata:** Continuum edges are evaluated directly on the published $N = 501$ lattice without thermodynamic extrapolation; no paper discrepancies affect Fig. 3.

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

**Original caption (arXiv:1907.04837 Fig. 4):** Continuum/Higgs gap as function of $1/U$. This figure shows the gap between the gapless Goldstone mode and the continuum of excitations as a function of $1/U$ in 1d and 2d and for different system sizes. The asymptotic value for large $N$ and small $U$ obtained in Eq. (15) is also indicated for $N = 1001$ in 1d and $N = 101^2$ in 2d.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the normalized lowest positive $k = 0$ excitation gap $\omega_1(0)/U$ (solid) and bare two-particle continuum edge $2E_0/U$ (dashed) at fixed density $n = 1$ across $1/U \in [1.2, 5000]$ for 1D ($N = 101$–$1001$) and 2D ($N = 11^2$–$101^2$), compared with the analytical asymptote $2 \cdot 2^{1/3} N^{-1/3}$ of Eq. (15).
- **Agreement:** At 1D $N = 101, 1/U = 5000$, the bare continuum edge $2 E_0/U = 0.540627$ matches Eq. (15) ($0.541086$), and the exact normalized real-space Gaussian TDVP eigenvalue (independently verified by dense `tangent.linearize`) is $\omega_1(0)/U = 0.669319$.
- **Limits & errata:** In published Fig. 4, the 1D $N = 101$ curve plateaus near $0.7807$ because Appendix E omits the $1/\sqrt{2}$ bosonic normalization on the self-paired $q = 0$ tangent vector $\frac{1}{\sqrt{2}}(\delta B_0^\dagger)^2 |\psi_g\rangle$, doubling its interaction weight; gaussianx plots both exact curves alongside Eq. (15).

</div>
</div>

## Figure 5 — Density and lattice-modulation spectral functions in 1D–3D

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

**Original caption (arXiv:1907.04837 Fig. 5):** Spectral functions for (a) Density variation $\hat{V}_{\mathrm{density}}^{(k)}$ from Eq. (20) and (b) Lattice modulation $\hat{V}_{\mathrm{lattice}}^{(k)}$ from Eq. (21). We show, as colour plots, the values of the spectral response functions $Z_k(\omega)$ in the relevant range of values of $k$ and $\omega$. In the first column of each panel, we show logarithmic graphs of $Z_k(\omega)$ for fixed slices of $k$ (indicated by vertical lines of the respective color in the second column). The computations were performed for $N = (501, 101^2, 41^3)$ for $\dim = (1, 2, 3)$, respectively, with energy binning $\Delta\omega = (0.13, 0.2, 0.37)$.

**gaussianx reproduction & limits:**

- **Setup:** The 3-moment Woodbury resolvent evaluates momentum- and frequency-resolved density and kinetic-modulation spectral weights $Z_k^{\mathrm{density}}(\omega)$ and $Z_k^{\mathrm{kinetic}}(\omega)$ across 1D ($N = 501$), 2D ($101^2$), and 3D ($41^3$) at $U = 0.1, \mu = 0$ using intensive normalization $\hat{n}_k = N^{-1/2}\sum_r e^{ik\cdot r}\hat{b}_r^\dagger \hat{b}_r$.
- **Agreement:** gaussianx reproduces all 1D–3D spectral maps and fixed-momentum slices ($2\pi k_x/N_x = 0.05\pi, 0.38\pi, 0.86\pi$) across both density and lattice-modulation probes.
- **Limits & errata:** Eqs. (18)–(19) of the paper omit the $N^{-1/2}$ normalization factor, scaling $Z_k$ by $N$; gaussianx uses intensive normalization so amplitudes remain size-independent across 1D–3D.

</div>
</div>

## Figure 6 — Density variation vs lattice modulation at k = 0 and the U(1) Ward identity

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

**Original caption (arXiv:1907.04837 Fig. 6):** Comparison: Density variation Eq. (20) and lattice modulation Eq. (21) at $k = 0$. We compare the response functions from density variation with the one from lattice modulations. The response to the lattice modulation is by several orders of magnitude stronger. Note that we rescaled the data by factors of $10^{\pm x}$ to fit into the same range. The computations were performed for $N = (501, 101^2, 41^3)$ for $\dim = (1, 2, 3)$, respectively, with energy binning $\Delta\omega = (0.5, 1, 1)$.

**gaussianx reproduction & limits:**

- **Setup:** The 3-moment Woodbury resolvent evaluates the $k = 0$ lattice-modulation response $Z_0^{\mathrm{kinetic}}(\omega)$, the $k = 0$ density susceptibility $\chi_{nn}(k = 0, z)$, and the lowest nonzero-momentum density response $Z_{k_1}^{\mathrm{density}}(\omega)$ ($k_1 = 2\pi/L$) in 1D ($N = 501$), 2D ($101^2$), and 3D ($41^3$) at $U = 0.1, \mu = 0$.
- **Agreement:** Because $\hat{n}_{k=0} = N^{-1/2}\hat{N}$ generates global $\mathrm{U}(1)$ phase symmetry and commutes with the Hamiltonian, the retarded density susceptibility satisfies the exact Ward identity $\chi_{nn}(k = 0, z) \equiv 0$, verified in gaussianx to $6.66 \times 10^{-14}$ (1D), $4.25 \times 10^{-13}$ (2D), and $4.00 \times 10^{-13}$ (3D), while $Z_0^{\mathrm{kinetic}}(\omega)$ reproduces the strong continuum peak in all three dimensions.
- **Limits & errata:** Eqs. (18)–(19) of the paper omit the $N^{-1/2}$ normalization factor, scaling $Z_k$ by $N$. Because $\chi_{nn}(k = 0, z) \equiv 0$ identically, gaussianx plots $Z_0^{\mathrm{kinetic}}(\omega)$ alongside the lowest nonzero momentum $Z_{k_1}^{\mathrm{density}}(\omega)$ ($k_1 = 2\pi/L$) and annotates the $k = 0$ Ward bound.

</div>
</div>

## Figure 7 — Goldstone peak merging into the continuum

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

**Original caption (arXiv:1907.04837 Fig. 7):** Peak merging into continuum. We plot the spectral response function $Z_k(\omega)$ relative to a density perturbation for a set of different momenta $k$. The function is calculated for a set of parameters ($\dim = 1$, $U = 0.01$, and $\mu = 0$) such that for some values of $k$ the Goldstone mode merges into the continuum spectrum. The plot shows how the delta-like peak of the Goldstone mode transforms into a finite width feature when this merge occurs (purple line).

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the density spectral response $Z_k^{\mathrm{density}}(\omega)$ via the 3-moment Woodbury resolvent at 1D $N = 501, \mu = 0, U = 0.01$ for momenta $k = 2, 30, 60, 90$ ($\eta = 0.0018$), with an inset locating each momentum slice on the two-particle continuum envelope.
- **Agreement:** Sharp delta-like Goldstone resonances at $k = 2, 30, 60$ broaden into a finite-width Beliaev resonance inside the continuum at $k = 90$ ($0.36\pi$), alongside the upper doublon spikes near $\omega \approx 10.7\text{–}11.3$.
- **Limits & errata:** Evaluates directly on the published $N = 501$ chain; no paper discrepancies affect Fig. 7.

</div>
</div>

## Figure 8 — Real-time 1-particle survival probability and Beliaev damping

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

[![gaussianx Fig. 8 Beliaev Survival](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig8_beliaev_time.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_fig8_beliaev_time.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1907.04837 Fig. 8):** Time evolution of 1-particle weight. We show, for different momenta $k$, the real time evolution of the 1-particle weight $W_k(t) = |\langle \psi_k(0) | \psi_k(t) \rangle|^2$, where $|\psi_k\rangle = \hat{V}^{(k)}_{\mathrm{1\text{-}particle}} |\psi_{\mathrm{g}}\rangle$ is a perturbation vector in the one particle sector of the tangent plane. The overlap in the previous equation is computed as explained in Appendix F.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evolves the real-time single-quasiparticle survival probability $W_k(t)$ at 1D $N = 501, \mu = 0, U = 0.01$ over $t \in [0, 500]$ via $O(N)$ $h$-skew Krylov propagation across isolated, merge-edge, and continuum-merged momenta.
- **Agreement:** The $O(N)$ Krylov survival probability agrees with exact $504 \times 504$ BdG diagonalization over $t \in [0, 500]$ to $2.0 \times 10^{-13}$ (and dense real-space `expm` on $N = 8$ to $1.0 \times 10^{-14}$). Consistent with Fig. 3, the exact merge threshold sits at $2\pi k/N = 0.271\pi$ ($k = 68$): modes at $k = 50$ ($0.20\pi$) and $k = 60$ ($0.24\pi$) remain persistent ($W_k(500) = 0.938, 0.884$), $k = 69$ ($0.275\pi$) dips to $0.107$ before partial revival ($0.197$), and $k = 75, 88, 125$ ($0.30\pi$–$0.50\pi$) undergo Beliaev decay down to $W_k(500) \le 0.018$.
- **Limits & errata:** Finite-size revivals appear beyond the $t \le 500$ window on $N = 501$ sites; no paper discrepancies affect Fig. 8.

</div>
</div>

## Extension — Finite-temperature superfluid transition and thermal Landau scattering

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Extension (finite-temperature Landau scattering)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Thermal Landau Extension](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_thermal_extension.webp)](../../assets/benchmarks/guaita_2019_bose_hubbard/repro_thermal_extension.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx extension & limits:**

- **Setup:** This finite-temperature extension applies the Gaussian Bloch solver and 3-moment thermal Woodbury resolvent beyond zero-temperature arXiv:1907.04837, computing Helmholtz free energy $F/N$ and condensate density $n_0(T)$ on 1D $N = 101, U = 1, \mu = 0$ (panel a) and temperature-activated Landau-scattering spectra in 1D ($N = 201, k = 30$, panel b) and 2D ($51^2, \mathbf{k} = (8, 0)$, panel c).
- **Agreement:** Comparing both stationary branches resolves a first-order superfluid–normal free-energy crossing at $T_c = 2.2243$ ($n_0$ jumps from $1.43$ to $0$), while a metastable superfluid branch persists to the spinodal $T_{\mathrm{spin}} = 2.5600$. At $T > 0$, thermal scattering poles $\pm(E_p - E_{k-p})$ weighted by $\nu_{k-p} - \nu_p$ open a low-frequency Landau continuum $[0, \max_p |E_p - E_{k-p}|]$ below the pair-creation threshold, damping the 1D Goldstone peak and producing a separate thermally activated low-frequency hump in 2D.
- **Limits & errata:** No published figure is paired because arXiv:1907.04837 treats only $T = 0$; results characterize the stationary Gaussian free-energy branches and thermal Woodbury resolvent directly.

</div>
</div>
