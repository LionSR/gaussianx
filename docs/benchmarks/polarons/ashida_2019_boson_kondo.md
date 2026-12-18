# Rydberg spins and bosonic Kondo impurities { #bosonic-kondo-and-rydberg-central-spin-model-arxiv190508523-190509615 }

<!-- illustration: rydberg -->

<div class="bench-meta" markdown="1">
<span class="scope">Mixed resolution</span> Three spectra use 32 bath modes and 1,200 grid points. The higher-resolution calculation uses 80 modes and 1,600 points.

<details markdown="1">
<summary>Ashida et al. (2019) · Methods and code</summary>

**Papers:** Y. Ashida, T. Shi, R. Schmidt, H. R. Sadeghpour, J. I. Cirac & E. Demler, *Quantum Rydberg Central Spin Model*, Phys. Rev. Lett. **123**, 183001 (2019), [arXiv:1905.08523](https://arxiv.org/abs/1905.08523); *Efficient variational approach to dynamics of a spatially extended bosonic Kondo model*, Phys. Rev. A **100**, 043618 (2019), [arXiv:1905.09615](https://arxiv.org/abs/1905.09615).

**gaussianx modules:** `gaussianx.models.boson_kondo` (`BosonicKondoHamiltonian`, `build_rydberg_bath`, `static_central_spin_mc`), `gaussianx.transformations.parity` (`BosonParityDecoupling`), `gaussianx.vqs.gaussian` (`BosonKet`) · **Benchmark scripts:** [benchmarks/boson_kondo](https://github.com/LionSR/gaussianx/tree/main/benchmarks/boson_kondo)

**Compute:** CPU node (float64) · 4,196.4 s (70 m 24 s) end-to-end at full published resolution ($N_b = 80$ radial modes, $N_{\mathrm{grid}} = 1{,}600$; 3.98 s for $3 \times 4{,}000$ exact $m \to \infty$ MC samples) · reduced local run ($N_b = 28$, $N_{\mathrm{grid}} = 900$) finishes in ~163 s on a single CPU workstation.

</details>

</div>

## Coverage Summary

| Paper | Total Figures (Tables) | Numerical Figures | Schematics | Compared |
|:--|:--:|:--:|:--:|:--:|
| **arXiv:1905.08523** (PRL **123**, 183001) | 5 (0 tables) | 4 (Figs. 2–5) | 1 (Fig. 1) | **4 / 4** |
| **arXiv:1905.09615** (PRA **100**, 043618) | 6 (0 tables) | 6 (Figs. 1–5, App. Fig. 1) | 0 | **6 / 6** |

### Figure-by-Figure Status

| Paper | Figure | Type | Status | Reproduction Summary |
|:--|:--|:--|:--|:--|
| `1905.08523` | Fig. 1 | Schematic | Excluded (schematic) | Conceptual diagram of Rydberg electron spin-exchange collisions in a BEC. |
| `1905.08523` | [Fig. 2](#1905-fig2) | Numerical | Compared | Mobile (`N_b = 80`) vs. exact $m \to \infty$ MC $A(\omega)$ and $m_z(t)$ at $\rho \in \{1.8, 3.0, 6.0\}\times 10^{12}\,\mathrm{cm}^{-3}$; static late-time plateaus $0.128, 0.254, 0.524$ vs. printed $\approx 0.11, 0.25, 0.52$. |
| `1905.08523` | [Fig. 3](#1905-fig3) | Numerical | Compared | Spectral autocorrelation $C(\nu)/C(0)$, $V_{\mathrm{mean}}$ inset, and density-dependent peak shifts $\omega_s - \omega_b = +6.0, +4.5, +3.5, +2.5\,\mathrm{kHz}$ vs. printed $+4.7, +3.8, +3.4, +2.8\,\mathrm{kHz}$. |
| `1905.08523` | [Fig. 4](#1905-fig4) | Numerical | <span class="scope">Partial · 32 bath modes</span> | 3D waterfalls $\tilde m_z(\omega)$ vs. density $\rho$ ($\omega \propto \sqrt{\rho}$) and Zeeman field $h_z$ (isotropic $\mathrm{SU}(2)$); App. C penalty stiffens $\lvert d\omega/dh_z\rvert < 1$. |
| `1905.08523` | [Fig. 5](#1905-fig5) | Numerical | Compared | Anisotropic XXZ $\omega_{\mathrm{mag}}(\rho)$ ($a_{\mathrm{XXZ}}/a_{\mathrm{SU}(2)} = 1.414$ vs. $\sqrt{2} = 1.414$) and Zeeman shift $\delta\omega(h_z)$ at $\lambda = 120, 566\,\mathrm{kHz}$. |
| `1905.09615` | [Fig. 1](#1905b-fig1) | Numerical | <span class="scope">Partial · 32 bath modes</span> | 2×3 XXZ Ramsey $S(t)$ (with log $\lvert S(t)\rvert$ insets on $t \in [0, 1.0]\,\mathrm{ms}$) and $A(\omega)$ at $\rho \in \{0.6, 1.2, 3.0\}\times 10^{12}\,\mathrm{cm}^{-3}$. |
| `1905.09615` | [Fig. 2](#1905b-fig2) | Numerical | Compared | Full interacting $\hat H$ vs. quadratic $\hat H_\parallel$ absorption spectra at $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$ (`N_b = 80`, isotropic). |
| `1905.09615` | [Fig. 3](#1905b-fig3) | Numerical | <span class="scope">Partial · 32 bath modes</span> | XXZ $m_z(t)$ on $t \in [0, 0.5]\,\mathrm{ms}$ and log-scale $\tilde m_z(\omega)$ on $\omega \in [-900, 900]\,\mathrm{kHz}$ with $\pm a\sqrt{\rho}$ markers. |
| `1905.09615` | [Fig. 4](#1905b-fig4) | Numerical | Compared | XXZ Zeeman Fourier spectra $\tilde m_z(\omega)$ and $m_z(t)$ on $t \in [0, 0.5]\,\mathrm{ms}$ at $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$. |
| `1905.09615` | [Fig. 5](#1905b-fig5) | Numerical | Compared | $10^4$-sample exact $m \to \infty$ XXZ MC histogram $A(\omega)$ and $m_z(t)$ with single realizations at $\rho = 6\times 10^{12}\,\mathrm{cm}^{-3}$ (late plateau $0.373$ vs. printed $\approx 0.31$). |
| `1905.09615` | [App. Fig. 1](#1905b-appfig1) | Numerical | Compared | $^{87}\mathrm{Rb}(87s)$ $V_{\mathrm{mean}}(r)$ (outer depth $-61.2\,\mathrm{kHz}$ vs. $-61\,\mathrm{kHz}$) and bound states $(-21.41, -13.70, -3.77)\,\mathrm{kHz}$ vs. $(-21.5, -13.1, -3.8)\,\mathrm{kHz}$. |

A photoexcited $^{87}\mathrm{Rb}(87s)$ Rydberg electron scatters off an ultracold Bose gas through spin-dependent triplet and singlet $s$-wave pseudopotentials $V_{T,S}(r)$. This system forms a spatially extended central-spin (bosonic Kondo) model that mixes orbital atomic motion with spin-exchange collisions. The bosonic parity transformation $\hat U = \frac{1}{\sqrt{2}}(1 + i\hat\sigma_e^y \hat P_{\mathrm{env}})$ maps the central spin onto a bosonic Gaussian manifold. The manifold is dressed by the environment parity $\hat P_{\mathrm{env}} = e^{i\pi \hat N_\Uparrow}$.

gaussianx builds the $^{87}\mathrm{Rb}(87s)$ radial bath using inward Numerov integration and O'Malley scattering lengths. It integrates real-time `BosonKet` overlaps with phase tracking. Core spectra and correlations use `N_b = 80, N_grid = 1600`, while extended multi-parameter scans use `N_b = 32, N_grid = 1200`. For the exact immobile-bath limit ($m \to \infty$), it runs vectorized Monte Carlo on the single-spin-flip arrowhead matrix.

!!! warning "Reproducibility Protocol — Unspecified Input Potential & Basis-Truncation Sensitivity"
    Both papers build the potentials $V_{T,S}(r)$ from external tabulated $e$–$^{87}\mathrm{Rb}$ phase shifts rather than a printed formula. Appendix B of `1905.09615` also drops the two cutoff-dependent inner bound states ($r_{\mathrm{peak}} < 8000\,a_0$). gaussianx uses the analytical three-term O'Malley effective-range expansion (`a_T = -14.8 a_0, a_S = 0.627 a_0, alpha = 319.2 a_0^3`). It matches the outermost well ($-61.2\,\mathrm{kHz}$ at $13{,}588\,a_0$) and all three physical bound states of $V_{\mathrm{mean}}$ to $\le 0.6\,\mathrm{kHz}$. However, it is deeper in the inner core ($r < 8000\,a_0$). Three effects follow from this input and basis choice:

    - Keeping inner states (`drop_inner = 0`) gives a full mean-field shift $\Delta_{\mathrm{MF}} = -27.2\,\mathrm{kHz}$ per $6\times 10^{11}\,\mathrm{cm}^{-3}$ (within $1.4\%$ of published $-27.6\,\mathrm{kHz}$). Dropping the two inner-core states (`drop_inner = 2`, per App. B) removes $0.36\%$ of initial norm carrying $-6.8\,\mathrm{kHz}$. That shifts the basis-projected $\Delta_{\mathrm{MF}}$ to $-20.4\,\mathrm{kHz}$ per $6\times 10^{11}\,\mathrm{cm}^{-3}$.
    - Exact $m \to \infty$ Monte Carlo samples uniformly on $[2200, 18000]\,a_0$. Because the analytical potential is deeper in the inner core, the spectral first moment shifts to $\langle\omega\rangle = -299\,\mathrm{kHz}$ at $\rho = 6\times 10^{12}\,\mathrm{cm}^{-3}$. Published `1905.08523` Fig. 2(c) and `1905.09615` Fig. 5(a) give $\approx -160\,\mathrm{kHz}$. That published value also differs from the papers' own mobile $\Delta_{\mathrm{MF}} \approx -275\,\mathrm{kHz}$ at the same density.
    - In `1905.09615` Fig. 1, the extended $T = 1.0\,\mathrm{ms}$ trajectories use $N_b = 32$. For $t > 0.5\,\mathrm{ms}$, $|S(t)|$ shows larger finite-basis revival envelopes than the $N_b = 80$ continuum limit.

!!! warning "Reproducibility Protocol — Unspecified Regularization & Variational Manifold Constraint"
    Appendix C of `1905.09615` adds a spin-conservation penalty $\hat V = \lambda(\hat\sigma_e^z + 2\hat N_\Uparrow - 1)^2$ to stabilize the nonlinear TDVP flow. Neither paper reports the value of the penalty strength $\lambda$. On a pure bosonic Gaussian state with coherent spin-up amplitude $\alpha_\Uparrow$, its expectation value expands as $\langle\hat{\tilde V}\rangle = 8\lambda |\alpha_\Uparrow|^4 + O(|\alpha_\Uparrow|^6)$. This strictly positive quartic Duffing barrier never vanishes for any non-trivial Gaussian state with $0 < \langle \hat N_\Uparrow\rangle < 1$. Three consequences follow:

    - At $\lambda = 0$, the exact Gaussian TDVP flow drifts in total spin ($\max|\langle\hat\sigma_e^z + 2\hat N_\Uparrow\rangle - 1| \sim 0.9$).
    - At fixed $\lambda$, the quartic barrier changes the density scaling to $\omega_{\mathrm{mag}} \propto \lambda^{1/3}\rho^{1/3}$. Choosing $\lambda = \lambda_0 (g^\perp/g^\parallel)\sqrt{\rho/\rho_0}$ ($\lambda_0 = 400\,\mathrm{kHz}$) holds conservation drift uniformly $\le 0.02$. It also recovers exact $\omega_{\mathrm{mag}} \propto (g^\perp/g^\parallel)\sqrt{\rho}$ with $a_{\mathrm{XXZ}}/a_{\mathrm{SU}(2)} = 1.414 = \sqrt{2}$.
    - The quartic barrier dominates over the quadratic Zeeman energy $\frac{h_z}{2}\sigma_e^x\hat P_{\mathrm{env}}$. The Gaussian TDVP Zeeman shift keeps the right sign and amplitude modulation (enhanced oscillation for $h_z > 0$, suppressed for $h_z < 0$). However, the frequency slope stiffens to $|d\omega/dh_z| \approx 0.13\text{–}0.23 < 1$ relative to the bare line $\delta\omega = -h_z$ in `1905.08523` Figs. 4(b), 5(b) and `1905.09615` Fig. 4(a).

!!! danger "Published Erratum — Equation Typo"
    Equation (7) of `arXiv:1905.09615` misprints the transformed transverse exchange prefactor as $\frac{1}{4}\sigma_e^x \hat S_{\mathrm{env}}^x$ instead of $\frac{1}{2}\sigma_e^x \hat S_{\mathrm{env}}^x$. Equation (18) of the same paper gives the right matrix, $\tilde h_0 = \mathrm{diag}(\epsilon_{n\alpha}) + \frac{\sigma_e^x}{4}\sigma^x \otimes g^x$. gaussianx implements Eq. (18) and checks it against exact $N_b = 2$ multi-mode Fock ED to $< 10^{-12}$.

---

## arXiv:1905.08523 — Quantum Rydberg Central Spin Model

### Fig. 2 — Mobile Bosonic Bath versus Exact $m \to \infty$ Static Central-Spin Monte Carlo {#1905-fig2}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig2.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig2_mobile_vs_static.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig2_mobile_vs_static.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 2):** (a, c) Absorption spectra $A(\omega)$ at different densities $\rho$ of (a) mobile and (c) immobile environmental atoms. Dashed lines indicate the mean-field shifts $\Delta_{\mathrm{MF}}$ of the spectra. (b, d) Central spin dynamics $m_z(t) = \langle\hat{\sigma}_e^z(t)\rangle$ after a quench with (b) mobile and (d) immobile environmental spins. We set the magnetic field to be zero $h_z = 0$.

**gaussianx reproduction:** We use isotropic $\mathrm{SU}(2)$ coupling ($g^\perp = g^\parallel$, $h_z = 0$) at densities $\rho \in \{1.8, 3.0, 6.0\}\times 10^{12}\,\mathrm{cm}^{-3}$. We compare mobile Gaussian TDVP (`N_b = 80, N_grid = 1600`) against 4000-sample exact $m \to \infty$ arrowhead Monte Carlo. The Monte Carlo kernel agrees with `1905.09615` Eq. (40) Bethe roots to $< 10^{-12}$. Mobile atoms preserve sharp molecular absorption combs in (a) and long-lived central-spin oscillations in (b). Freezing orbital motion smears the molecular peaks into a broad step histogram in (c). It also dephases $m_z(t)$ within $t \lesssim 0.03\,\mathrm{ms}$ onto stationary late-time plateaus ($t > 0.1\,\mathrm{ms}$). The plateau values $0.128, 0.254, 0.524$ match published panel (d) ($\approx 0.11, 0.25, 0.52$).

</div>
</div>

### Fig. 3 — Spectral Autocorrelation and Many-Body Molecular Peak Shift {#1905-fig3}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig3.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig3_autocorr.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig3_autocorr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 3):** Correlation $C(\nu)$ of the absorption spectrum with detuning $\nu$ (main panel). Blue solid and dashed curves (red dotted curve) show the results obtained by quenching the full interacting Hamiltonian $\hat{H}$ (the quadratic Hamiltonian $\hat{H}_\parallel$). Red dashed vertical lines indicate multiple values of the dominant bound-state energy $\omega_{\mathrm{b}}$ of $V_{\mathrm{mean}}$ (cf. left inset), which match with the peak positions of the quadratic result. Many-body features appear as deviations of the interacting results from the single-particle energies and their sensitivity to environmental density (cf. right inset). We set $h_z = 0$.

**gaussianx reproduction:** `spectral_autocorrelation` computes the Gaussian-subtracted autocorrelation $C(\nu)/C(0)$ at full resolution (`N_b = 80, N_grid = 1600`, isotropic $\mathrm{SU}(2)$). The quadratic curve $C_{\mathrm{MF}}(\nu)$ peaks at exact integer multiples of $\omega_{\mathrm{b}} = 22.0\,\mathrm{kHz}$. The left inset shows $V_{\mathrm{mean}}(r)$ and the dominant $\nu = 1$ bound wavefunction. In the right inset, interactions raise the peak spacing by $\omega_{\mathrm{s}} - \omega_{\mathrm{b}} = +6.00, +4.50, +3.50, +2.50\,\mathrm{kHz}$ at $\rho = 1.2, 1.8, 3.0, 6.0\times 10^{12}\,\mathrm{cm}^{-3}$. These shifts track the published values ($+4.7, +3.8, +3.4, +2.8\,\mathrm{kHz}$) and decay monotonically toward $\omega_{\mathrm{b}}$ at high density.

</div>
</div>

### Fig. 4 — Fourier Spectra $\tilde m_z(\omega)$ vs. Density and Magnetic Field (Isotropic $\mathrm{SU}(2)$) {#1905-fig4}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig4_mz_spectrum.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig4_mz_spectrum.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 bath modes</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig4_mz_spectrum.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig4_mz_spectrum.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 4):** The Fourier spectra $\tilde{m}_z(\omega)$ of the central spin dynamics $m_z(t)$ (a) at different particle densities $\rho$ with a zero magnetic field and (b) at different magnetic fields $h_z$ with $\rho = 1.8\times 10^{12}\,\mathrm{cm}^{-3}$. The black dashed curve and line at the bottom planes indicate the square root scaling $\omega \propto \sqrt{\rho}$ in (a) and the linear relation $\delta\omega = -h_z$ in (b), respectively. The circles at the bottom planes indicate the mean frequencies of the spectra around the peak values.

**gaussianx reproduction:** Real-time isotropic $\mathrm{SU}(2)$ runs use `N_b = 32` and `N_grid = 1200`. In panel (a), six densities $\rho \in \{0.6, 1.2, 1.8, 3.0, 4.5, 6.0\}\times 10^{12}\,\mathrm{cm}^{-3}$ give sharp precession peaks at $\omega = 195, 275, 336, 431, 526, 597\,\mathrm{kHz}$. These peaks sit on the bottom-plane $\omega \propto \sqrt{\rho}$ curve. Panel (b) scans nine magnetic fields $h_z \in [-120, +120]\,\mathrm{kHz}$ at $\rho = 1.8\times 10^{12}\,\mathrm{cm}^{-3}$. It reproduces the monotonic amplitude growth for $h_z > 0$ (approaching resonance) and the negative frequency shift $\delta\omega(h_z)$. As noted above, the App. C quartic penalty barrier stiffens the slope.

</div>
</div>

### Fig. 5 — Anisotropic XXZ Precession Frequency vs. Density and Zeeman Field {#1905-fig5}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig5.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig5_aniso_scaling.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig5_aniso_scaling.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 5):** The mean frequencies of the central spin dynamics with the anisotropic spin interaction at (a) different densities $\rho$ with zero magnetic field and at (b) different magnetic fields $h_z$ with $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$. The black dashed curve and line indicate the scalings $\omega \propto \sqrt{\rho}$ in (a) and $\delta\omega = -h_z$ in (b), respectively.

**gaussianx reproduction:** These runs use anisotropic XXZ coupling ($g^\perp = \sqrt{2}\,g^\parallel$). In panel (a) (`N_b = 80`), densities $\rho = 0.6, 1.2, 1.8, 2.4, 3.0\times 10^{12}\,\mathrm{cm}^{-3}$ give $\omega_{\mathrm{mag}} = 343, 438, 517, 587, 650\,\mathrm{kHz}$. This follows the $\sqrt{\rho}$ law ($a_{\mathrm{XXZ}} = 386\,\mathrm{kHz}$) and matches the exact anisotropy ratio $a_{\mathrm{XXZ}}/a_{\mathrm{SU}(2)} = 1.414$ (exact $\sqrt{2} = 1.414$). Panel (b) compares $\delta\omega(h_z)$ across $h_z \in \{-62, -41, -21, 0, +21, +41, +62\}\,\mathrm{kHz}$ at $\lambda = 566\,\mathrm{kHz}$ and $\lambda = 120\,\mathrm{kHz}$ against the bare linear reference $\delta\omega = -h_z$. Reducing $\lambda$ moves the slope monotonically toward $-1$.

</div>
</div>

---

## arXiv:1905.09615 — Variational Approach to the Spatially Extended Bosonic Kondo Model

### Fig. 1 — XXZ Ramsey Overlaps $S(t)$ and Absorption Spectra $A(\omega)$ {#1905b-fig1}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 bath modes</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig1_ramsey_spectra.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig1_ramsey_spectra.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 1):** Applications of the variational approach to nonequilibrium dynamics of a Rydberg impurity interacting with surrounding bosons via the anisotropic central spin coupling. The obtained overlaps $S(t)$ (top panels) and the corresponding absorption spectra $A(\omega)$ (bottom panels) are plotted at different densities. In the top panels, the blue solid curves (red dashed curves) show the real (imaginary) parts of the overlaps. The absolute values $|S(t)|$ are shown in the insets. In the bottom panels, the dashed lines indicate the mean-field (MF) shifts $\Delta_{\mathrm{MF}}$.

**gaussianx reproduction:** We evolve phase-tracked `BosonKet` states to $T = 1.0\,\mathrm{ms}$ ($g^\perp = \sqrt{2}\,g^\parallel$, $h_z = 0$, `N_b = 32, N_grid = 1200`) at $\rho \in \{0.6, 1.2, 3.0\}\times 10^{12}\,\mathrm{cm}^{-3}$. The log $|S(t)|$ insets reproduce four periodic Ramsey revivals spaced by $\Delta t \approx 0.24\,\mathrm{ms}$ over $t \in [0, 1.0]\,\mathrm{ms}$. The spectra reproduce the crossover from resolved molecular combs to a Gaussian-enveloped polaron peak centered at $\Delta_{\mathrm{MF}}$.

</div>
</div>

### Fig. 2 — Interacting $\hat H$ versus Quadratic $\hat H_\parallel$ Absorption Spectrum {#1905b-fig2}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig2_rev.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig2_rev.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig2_rev_compare.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig2_rev_compare.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 2):** The comparison between the absorption spectra obtained from the variational approach for the full interacting Hamiltonian $\hat{H}$ (blue) and the results for the noninteracting (quadratic) Hamiltonian $\hat{H}_\parallel$ (red). The density is $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$. We use the isotropic interaction as consistent with Fig. 3 in the accompanying paper and rescale the overall factors of $A(\omega)$ for the sake of comparison between the two cases.

**gaussianx reproduction:** At full resolution (`N_b = 80, N_grid = 1600`, isotropic $\mathrm{SU}(2)$, $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$), we compare `evolve_bosonic_kondo` for full $\hat H$ with exact coherent-state `mean_field_ramsey` for $\hat H_\parallel$. Spin-exchange collisions widen the molecular peak spacing from $\omega_{\mathrm{b}} = 22.0\,\mathrm{kHz}$ to $\omega_{\mathrm{s}} = 25.5\,\mathrm{kHz}$. They also red-shift the interacting comb relative to the bare mean-field peaks.

</div>
</div>

### Fig. 3 — Anisotropic Central-Spin Dynamics $m_z(t)$ and Log-Scale Spectra $\tilde m_z(\omega)$ {#1905b-fig3}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig3_spin_density.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig3_spin_density.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 32 bath modes</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig3_spin_density.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig3_spin_density.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 3):** (a) The dynamics of the electron spin $m_z(t) = \langle\hat{\sigma}_e^z(t)\rangle$ of the Rydberg impurity interacting with environmental bosons via the anisotropic central spin coupling. The results are obtained from the variational approach and plotted at different densities $\rho$. (b) The corresponding Fourier spectra $\tilde{m}_z(\omega)$. The dashed lines indicate the values of the square root scaling $\omega \propto \sqrt{\rho}$.

**gaussianx reproduction:** Anisotropic XXZ runs (`N_b = 32, N_grid = 1200`, $h_z = 0$) span $t \in [0, 0.5]\,\mathrm{ms}$ at densities (i) $\rho = 6\times 10^{11}$, (ii) $1.2\times 10^{12}$, and (iii) $3\times 10^{12}\,\mathrm{cm}^{-3}$. Panel (a) reproduces sustained high-frequency spin precession whose frequency grows with density. Panel (b) matches the central $\omega = 0$ polarized peak and symmetric $\pm\omega$ sidebands aligned with the $\pm a\sqrt{\rho}$ dashed lines.

</div>
</div>

### Fig. 4 — Zeeman-Field Control of Anisotropic Spin Spectra and Real-Time Magnetization {#1905b-fig4}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig4_zeeman.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig4_zeeman.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig4_zeeman.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig4_zeeman.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 4):** (a) The Fourier spectra $\tilde{m}_z(\omega)$ of the time evolution of the Rydberg electron spin with the anisotropic central spin coupling at different magnetic fields $h_z$. The dashed lines indicate the linear scaling $\delta\omega = -h_z$. (b) The corresponding real-time dynamics of the Rydberg spin at different magnetic fields. In (a) and (b), we set $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$.

**gaussianx reproduction:** Anisotropic XXZ runs at $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$ and `lam = 566 kHz` span $t \in [0, 0.5]\,\mathrm{ms}$ across $h_z \in \{-62, -21, 0, +21, +62\}\,\mathrm{kHz}$. In panel (b), the spin-flip oscillation amplitude grows monotonically near resonance: $\min m_z$ drops from $0.707$ ($h_z = -62\,\mathrm{kHz}$) through $0.673$ ($0$) to $0.633$ ($+62\,\mathrm{kHz}$). Panel (a) shows the negative peak shifts $\delta\omega(h_z)$. The App. C quartic penalty barrier stiffens their slope relative to the dashed $\delta\omega = -h_z$ lines.

</div>
</div>

### Fig. 5 — Exact $m \to \infty$ Static Central-Spin Monte Carlo Ensemble and Single Realizations {#1905b-fig5}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig5_static_mc.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig5_static_mc.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig5_static_mc.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig5_static_mc.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 5):** (a) Absorption spectrum $A(\omega)$ and (b) the corresponding central spin dynamics $m_z(t)$ for environmental particles of infinite mass (i.e., localized environmental spins). The results are obtained by taking the ensemble average over $10^5$ different stochastic realizations of atomic configurations. In (a), the dashed line indicates the mean-field shift $\Delta_{\mathrm{MF}}$. In (b), the blue thick solid curve indicates the ensemble-averaged result while the dashed thin curves show typical dynamics for single stochastic realizations. We set the density to $\rho = 6\times 10^{12}\,\mathrm{cm}^{-3}$.

**gaussianx reproduction:** `static_central_spin_mc` runs $10^4$ vectorized samples of exact arrowhead Monte Carlo for anisotropic XXZ coupling ($g^\perp = \sqrt{2}\,g^\parallel$). We set $\rho = 6\times 10^{12}\,\mathrm{cm}^{-3}$ and $t \in [0, 0.5]\,\mathrm{ms}$. Panel (a) matches the broad, asymmetric, featureless absorption histogram with a long red tail out to $-800\,\mathrm{kHz}$. Under the analytical O'Malley inner potential, its mean is $\langle\omega\rangle = -299\,\mathrm{kHz}$. In panel (b), single realizations keep oscillating without decay (dashed curves). Their ensemble average dephases rapidly onto a stationary late-time plateau at $m_z \approx 0.373$ (published $\approx 0.31$).

</div>
</div>

### App. Fig. 1 — $^{87}\mathrm{Rb}(87s)$ Mean-Field Potential $V_{\mathrm{mean}}(r)$ and Radial Bound States {#1905b-appfig1}

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 App. Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 App. Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_appfig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_appfig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Compared</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 App. Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_appfig1_bath.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_appfig1_bath.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 App. Fig. 1):** Radial wavefunctions of the single-particle energy eigenstates for the mean-field Rydberg potential $V_{\mathrm{mean}}$. Solution $\nu = 1$ is the most dominant bound state having the largest overlap with the initial single-particle wavefunction. The black dashed curve indicates the spatial profile of the Rydberg potential. The bound-state energies for $\nu = 1, 2, 3$ modes are $-21.5$, $-13.1$, and $-3.8\,\mathrm{kHz}$, respectively.

**gaussianx reproduction:** We compute the $^{87}\mathrm{Rb}(87s)$ radial wavefunction by inward Numerov integration at full resolution (`N_grid = 1600`). A stretched-grid tridiagonal eigensolver finds the eigenstates on $r \in [2200, 10^5]\,a_0$. The outermost well lies at $r_{\mathrm{outer}} = 13{,}588\,a_0$ with depth $-61.2\,\mathrm{kHz}$ (published $\approx 13{,}700\,a_0$, $-61\,\mathrm{kHz}$). The bound-state energies $(-21.41, -13.70, -3.77)\,\mathrm{kHz}$ and nodal profiles of $u_1, u_2, u_3$ closely match published $(-21.5, -13.1, -3.8)\,\mathrm{kHz}$.

</div>
</div>

---

## Independent Validation — Exact $N_b = 2$ Fock ED & App. A Ground State

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Independent Verification (No Published Counterpart)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Independent Validation](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig4_validation_and_ground.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig4_validation_and_ground.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**What is verified:** This check compares gaussianx against exact Fock-space diagonalization (no published counterpart in `arXiv:1905.08523` or `arXiv:1905.09615`). Panel (a) tests a real-time $N_b = 2$ coherent quench of `BosonKet` Gaussian TDVP against exact Fock ED ($n_{\max} = 7$). It compares the return amplitude $|S(t)|$ and magnetization $m_z(t)$. Panel (b) compares the two-sector imaginary-time ground state (`1905.09615` App. A)—energy $E_{\mathrm{GS}}(h_z)$ and spin $\langle\sigma_e^z\rangle_{\mathrm{GS}}$—against exact Fock ED across $g^\perp/g^\parallel \in \{0, 1, \sqrt{2}\}$. Real-time RK4 conserves total energy to $\max_t|\Delta E(t)| = 1.81\times 10^{-9}$. It captures all multi-mode revivals across $t \in [0, 12]$ ($\max|\Delta S| = 0.0767$, $\max|\Delta m_z| = 0.1131$). Every imaginary-time ground state obeys the Rayleigh–Ritz bound $E_{\mathrm{var}} \ge E_{\mathrm{ED}}$ and matches exact ED to $< 10^{-10}$ for $h_z \le 0$. For $h_z \in [0.4, 1.4]$, exact ED reaches the single-boson Fock singlet $|\downarrow\rangle_e|1_\Uparrow\rangle$ ($\langle\hat P_{\mathrm{env}}\rangle = -1$). That state lies outside the parity-positive bosonic Gaussian manifold in sector $s = +1$.

</div>
</div>
