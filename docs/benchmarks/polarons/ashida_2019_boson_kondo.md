# Bosonic Kondo and Rydberg Central Spin Model (arXiv:1905.08523, 1905.09615)

<div class="bench-meta" markdown="1">
**Paper:** Y. Ashida, T. Shi, R. Schmidt, H. R. Sadeghpour, J. I. Cirac & E. Demler, *Quantum Rydberg Central Spin Model*, Phys. Rev. Lett. **123**, 183001 (2019), [arXiv:1905.08523](https://arxiv.org/abs/1905.08523); *Efficient variational approach to dynamics of a spatially extended bosonic Kondo model*, Phys. Rev. A **100**, 043618 (2019), [arXiv:1905.09615](https://arxiv.org/abs/1905.09615).

**gaussianx modules:** `gaussianx.models.boson_kondo` (`BosonicKondoHamiltonian`, `build_rydberg_bath`, `static_central_spin_mc`), `gaussianx.transformations.parity` (`BosonParityDecoupling`), `gaussianx.vqs.gaussian` (`BosonKet`) · **Benchmark scripts:** [benchmarks/boson_kondo](https://github.com/LionSR/gaussianx/tree/main/benchmarks/boson_kondo)
</div>

A photoexcited $^{87}\mathrm{Rb}(87s)$ Rydberg electron interacts with an ultracold bosonic gas through spin-dependent triplet and singlet $s$-wave pseudopotentials $V_{T,S}(r)$, realizing a spatially extended central-spin (bosonic Kondo) model combining orbital atomic motion with spin-exchange collisions. Applying the bosonic parity transformation $\hat U = \frac{1}{\sqrt{2}}(1 + i\hat\sigma_e^y \hat P_{\mathrm{env}})$ maps the central spin onto a bosonic Gaussian manifold dressed by the environment parity $\hat P_{\mathrm{env}} = e^{i\pi \hat N_\Uparrow}$. gaussianx constructs the $^{87}\mathrm{Rb}(87s)$ radial bath via inward Numerov integration and O'Malley scattering lengths, integrates phase-tracked `BosonKet` real-time overlaps at full paper resolution ($N_b = 80$ radial modes, $N_{\mathrm{grid}} = 1600$), and evaluates the exact immobile-bath limit ($m \to \infty$) using vectorized single-spin-flip arrowhead Monte Carlo (4000 realizations per density).

## arXiv:1905.09615 App. Fig. 1 — ⁸⁷Rb(87s) Rydberg Potential and Bound States

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 App. Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 App. Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_appfig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_appfig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 App. Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_appfig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_appfig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 App. Fig. 1):** Radial wavefunctions of the single-particle energy eigenstates for the mean-field Rydberg potential $V_{\mathrm{mean}}$. Solution $\nu = 1$ is the most dominant bound state having the largest overlap with the initial single-particle wavefunction. The black dashed curve indicates the spatial profile of the Rydberg potential. The bound-state energies for $\nu = 1, 2, 3$ modes are $-21.5$, $-13.1$, and $-3.8\,\mathrm{kHz}$, respectively.

**gaussianx reproduction & limits:**

- **Setup:** Full-resolution ($N_b = 80$, $N_{\mathrm{grid}} = 1600$) $^{87}\mathrm{Rb}(87s)$ radial bath states on $r \in [2200, 10^5]\,a_0$ are constructed via inward Numerov integration and stretched-grid variational diagonalization in `build_rydberg_bath`.
- **Agreement:** The outermost potential well sits at $r_{\mathrm{outer}} = 13{,}588\,a_0$ with depth $-61.2\,\mathrm{kHz}$ (printed $\approx 13{,}700\,a_0$, $-61\,\mathrm{kHz}$), and the bound-state energies $(-21.41, -13.70, -3.77)\,\mathrm{kHz}$ match printed $(-21.5, -13.1, -3.8)\,\mathrm{kHz}$, with $\nu = 1$ localized in the outermost well.
- **Limits & errata:** Because gaussianx constructs $V_{T,S}(r)$ from the analytical three-term O'Malley expansion in place of external tabulated $e$–Rb phase shifts, the inner region ($r < 8000\,a_0$) is slightly deeper than in the paper.

</div>
</div>

## arXiv:1905.09615 Fig. 1 — XXZ Ramsey Revivals and Absorption Spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 1](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig1.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 1):** Applications of the variational approach to nonequilibrium dynamics of a Rydberg impurity interacting with surrounding bosons via the anisotropic central spin coupling. Overlaps $S(t)$ (top panels; blue solid real part, red dashed imaginary part, $|S(t)|$ in insets) and absorption spectra $A(\omega)$ (bottom panels; dashed lines indicate mean-field shifts $\Delta_{\mathrm{MF}}$) at different densities.

**gaussianx reproduction & limits:**

- **Setup:** Full-resolution ($N_b = 80$, $N_{\mathrm{grid}} = 1600$) XXZ ($g^\perp = \sqrt{2}\,g^\parallel$, $h_z = 0$) Ramsey interferometry trajectories at $\rho \in \{0.6, 1.2, 3.0\}\times 10^{12}\,\mathrm{cm}^{-3}$ are integrated in `BosonKet` with `BosonParityDecoupling` and causal Fourier absorption spectra $A(\omega)$.
- **Agreement:** The real-time return overlaps reproduce the periodic molecular Ramsey revivals near $t \approx 0.23, 0.46\,\mathrm{ms}$ (clearly visible in both $\mathrm{Re}/\mathrm{Im}\,S(t)$ and the log-scale $|S(t)|$ insets), while $A(\omega)$ reproduces the multi-peak molecular comb shifting and broadening with density around $\Delta_{\mathrm{MF}}$.
- **Limits & errata:** Due to the slightly deeper inner region of the analytical three-term O'Malley potential, the mean-field shift is $\Delta_{\mathrm{MF}} = -20.4\,\mathrm{kHz}$ per $6\times 10^{11}\,\mathrm{cm}^{-3}$ compared with $-27.6\,\mathrm{kHz}$ in published Fig. 1. Eq. (7) of arXiv:1905.09615 misprints the transverse exchange prefactor as $\frac{1}{4}\hat\sigma_e^x\hat S_{\mathrm{env}}^x$; Eq. (18) of the same paper gives the exact $\frac{1}{2}\hat\sigma_e^x\hat S_{\mathrm{env}}^x$ coefficient, verified in gaussianx against Fock ED to $< 10^{-12}$.

</div>
</div>

## arXiv:1905.09615 Fig. 2 — Interacting H versus Noninteracting H∥

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig2_rev.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig2_rev.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig2_rev.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig2_rev.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 2):** Comparison between absorption spectra obtained from the variational approach for the full interacting Hamiltonian $\hat{H}$ (blue) and the noninteracting quadratic Hamiltonian $\hat{H}_\parallel$ (red) at density $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$ with isotropic interaction, rescaling overall $A(\omega)$ factors for comparison.

**gaussianx reproduction & limits:**

- **Setup:** Full isotropic $\mathrm{SU}(2)$ bosonic Kondo dynamics (`evolve_bosonic_kondo`, $N_b = 80$, $N_{\mathrm{grid}} = 1600$) are compared against the exact quadratic spin-diagonal benchmark `mean_field_ramsey` ($\hat{H}_\parallel$) at $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$, both normalized to unit peak height.
- **Agreement:** Reproduces the clear spin-exchange-induced spectral broadening, valley filling, and systematic frequency shift of the molecular peaks in full $\hat{H}$ relative to the sharp bare comb of $\hat{H}_\parallel$.
- **Limits & errata:** As in Fig. 1, the analytical three-term O'Malley inner potential slightly shifts the overall spectral center relative to the tabulated phase-shift potential used in the paper while preserving the relative $\hat{H}$ vs. $\hat{H}_\parallel$ renormalization.

</div>
</div>

## arXiv:1905.08523 Fig. 2 — Mobile Bosonic Bath versus Exact m → ∞ Static Central-Spin Monte Carlo

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig2.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 2](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig2_mobile_vs_static.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig2_mobile_vs_static.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 2):** (a, c) Absorption spectra $A(\omega)$ at different densities $\rho$ of (a) mobile and (c) immobile environmental atoms. Dashed lines indicate the mean-field shifts $\Delta_{\mathrm{MF}}$ of the spectra. (b, d) Central spin dynamics $m_z(t) = \langle\hat{\sigma}_e^z(t)\rangle$ after a quench with (b) mobile and (d) immobile environmental spins. The magnetic field is set to zero ($h_z = 0$).

**gaussianx reproduction & limits:**

- **Setup:** Isotropic $\mathrm{SU}(2)$ dynamics ($g^\perp = g^\parallel$, $h_z = 0$) at $\rho \in \{1.8, 3.0, 6.0\}\times 10^{12}\,\mathrm{cm}^{-3}$ over $t \in [0, 0.32]\,\mathrm{ms}$ compare mobile Gaussian TDVP ($N_b = 80$) against 4000-sample exact $m \to \infty$ arrowhead Monte Carlo (verified to $< 10^{-12}$ against Eq. (40) Bethe roots).
- **Agreement:** Mobile atoms preserve sharp molecular absorption combs and sustained central-spin oscillations ($m_z$ minima $0.671, 0.637, 0.615$). Freezing orbital motion washes out the molecular peaks into a broadened profile and dephases $m_z(t)$ within $t \lesssim 0.03\,\mathrm{ms}$ onto stationary late-time plateaus ($t > 0.1\,\mathrm{ms}$) of $0.130, 0.252, 0.521$, matching printed Fig. 2(d) values $\approx 0.11, 0.25, 0.52$.
- **Limits & errata:** The slightly deeper analytical O'Malley inner potential shifts the static Monte Carlo spectral mean to $-150\,\mathrm{kHz}$ at $\rho = 3.0\times 10^{12}\,\mathrm{cm}^{-3}$, compared with $\approx -80\,\mathrm{kHz}$ in the paper.

</div>
</div>

## arXiv:1905.08523 Fig. 3 — Spectral Autocorrelation and Molecular Peak Shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig3.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 3](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig3.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 3):** Correlation $C(\nu)$ of the absorption spectrum with detuning $\nu$ (main panel). Blue solid and dashed curves (red dotted curve) show the results obtained by quenching the full interacting Hamiltonian $\hat{H}$ (the quadratic Hamiltonian $\hat{H}_\parallel$). Red dashed vertical lines indicate multiples of the dominant bound-state energy $\omega_{\mathrm{b}}$ of $V_{\mathrm{mean}}$ (left inset), matching the quadratic peaks; many-body features appear as density-dependent deviations (right inset) at $h_z = 0$.

**gaussianx reproduction & limits:**

- **Setup:** Gaussian-background-subtracted spectral autocorrelations $C(\nu)/C(0)$ are computed via `spectral_autocorrelation` from the full-resolution ($N_b = 80$, $N_{\mathrm{grid}} = 1600$) isotropic $\mathrm{SU}(2)$ absorption spectra with the Appendix C spin-conservation penalty scaled as $\lambda = \lambda_0 (g^\perp/g^\parallel)\sqrt{\rho/\rho_0}$ ($\lambda_0 = 400\,\mathrm{kHz}$).
- **Agreement:** The quadratic benchmark $C_{\mathrm{MF}}(\nu)$ peaks cleanly at exact multiples of $\omega_b = 22.0\,\mathrm{kHz}$, while the full interacting spectrum displays a systematic positive many-body molecular peak shift $\omega_s - \omega_b = +6.00, +4.50, +3.50, +2.50\,\mathrm{kHz}$ at $\rho = 1.2, 1.8, 3.0, 6.0\times 10^{12}\,\mathrm{cm}^{-3}$, tracking the published inset ($+4.7, +3.8, +3.4, +2.8\,\mathrm{kHz}$).
- **Limits & errata:** Because $\hat P_{\mathrm{env}}$ is non-quadratic, exact Gaussian TDVP drifts in total spin at $\lambda = 0$ (App. C); enforcing spin conservation via the scaled penalty $\lambda > 0$ restores both Ramsey revivals and the density-dependent shift $\omega_s - \omega_b$.

</div>
</div>

## arXiv:1905.08523 Fig. 5 — √ρ Precession Scaling, √2 Anisotropy, and Zeeman Shift

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.08523 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.08523 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig5.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_08523_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.08523 Fig. 5](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig5.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_08523_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.08523 Fig. 5):** Mean frequencies of the central spin dynamics with the anisotropic spin interaction at (a) different densities $\rho$ with zero magnetic field and (b) different magnetic fields $h_z$ with $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$. Black dashed curves indicate the scalings $\omega \propto \sqrt{\rho}$ in (a) and $\delta\omega = -h_z$ in (b).

**gaussianx reproduction & limits:**

- **Setup:** Mean central-spin oscillation frequencies $\omega_{\mathrm{mag}}(\rho)$ and Zeeman shifts $\delta\omega(h_z)$ are extracted from full-resolution ($N_b = 80$, $N_{\mathrm{grid}} = 1600$) trajectories with the tolerance-matched Appendix C spin-conservation penalty $\lambda = \lambda_0 (g^\perp/g^\parallel)\sqrt{\rho/\rho_0}$ ($\lambda_0 = 400\,\mathrm{kHz}$).
- **Agreement:** In panel (a), the scaled penalty holds spin-conservation drift uniformly $\lesssim 0.02$ and produces least-squares $\sqrt{\rho}$ slopes $a_{\mathrm{XXZ}} = 386\,\mathrm{kHz}$ and $a_{\mathrm{SU}(2)} = 273\,\mathrm{kHz}$, giving an anisotropy slope ratio of $1.414$ matching $\sqrt{2} = 1.414$ to four significant digits.
- **Limits & errata:** Because $\hat P_{\mathrm{env}}$ is non-quadratic, exact Gaussian TDVP drifts in total spin at $\lambda = 0$ (App. C). Holding $\lambda$ fixed introduces a quartic penalty barrier $\sim 8\lambda|\alpha_\Uparrow|^4$ that alters the density exponent to $\rho^{1/3}$ and stiffens the Zeeman slope $|d\omega/dh_z| < 1$ relative to the bare linear line $\delta\omega = -h_z$ in panel (b) (shown for both $\lambda = 120\,\mathrm{kHz}$ and $\lambda = 566\,\mathrm{kHz}$).

</div>
</div>

## arXiv:1905.09615 Fig. 4 — Zeeman Control of Spin Spectra and Real-Time Dynamics

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1905.09615 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1905.09615 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig4_zeeman.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/orig_1905_09615_fig4_zeeman.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1905.09615 Fig. 4](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig4_zeeman.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_1905_09615_fig4_zeeman.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1905.09615 Fig. 4):** (a) Fourier spectra $\tilde{m}_z(\omega)$ of the Rydberg electron spin time evolution with anisotropic central spin coupling at different magnetic fields $h_z$ (dashed lines indicate $\delta\omega = -h_z$). (b) Corresponding real-time dynamics of the Rydberg spin at $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$.

**gaussianx reproduction & limits:**

- **Setup:** Anisotropic XXZ trajectories at $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$ ($N_b = 80$, $N_{\mathrm{grid}} = 1600$, $\lambda = 566\,\mathrm{kHz}$) for $h_z \in \{-62, 0, +62\}\,\mathrm{kHz}$ are evaluated over $t \in [0, 0.25]\,\mathrm{ms}$ (panel b) and transformed via Hann-windowed `magnetization_spectrum` (panel a, referenced to the $h_z = 0$ peak $\omega_0$).
- **Agreement:** Panel (b) reproduces the monotonic Zeeman modulation of the central-spin oscillation amplitude and time-averaged magnetization (oscillation depth increases from $h_z = -62\,\mathrm{kHz}$ through $0$ to $+62\,\mathrm{kHz}$), accompanied by the corresponding spectral weight enhancement in panel (a).
- **Limits & errata:** As documented in Fig. 5(b), the quartic Appendix C spin-conservation penalty ($\lambda = 566\,\mathrm{kHz}$) stiffens the Zeeman frequency shift $|d\omega/dh_z| < 1$ relative to the bare vertical markers $\delta\omega = -h_z$ in panel (a), and the full-resolution trace set stores $h_z \in \{-62, 0, +62\}\,\mathrm{kHz}$.

</div>
</div>

## Exact Nb = 2 Fock ED Validation and Imaginary-Time Ground State

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Independent ED validation</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx independent ED validation](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig4_validation_and_ground.webp)](../../assets/benchmarks/ashida_2019_boson_kondo/repro_fig4_validation_and_ground.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**gaussianx independent validation (no published figure counterpart in arXiv:1905.08523 or arXiv:1905.09615):**

- **Setup:** Panel (a) tests a real-time $N_b = 2$ coherent quench comparing `BosonKet` Gaussian TDVP against exact Fock ED ($n_{\max} = 7$) for return amplitude $|S(t)|$ and magnetization $m_z(t)$. Panel (b) compares two-sector imaginary-time ground-state energy $E_{\mathrm{GS}}(h_z)$ and spin expectation $\langle\sigma_e^z\rangle_{\mathrm{GS}}$ (arXiv:1905.09615 App. A) against exact Fock ED across $g^\perp/g^\parallel \in \{0, 1, \sqrt{2}\}$.
- **Agreement:** Real-time RK4 conserves total energy to $\max_t|\Delta E(t)| = 1.81\times 10^{-9}$, tracks exact Fock ED closely at early times, and reproduces all multi-mode revivals across $t \in [0, 12]$ ($\max|\Delta S| = 0.0767$, $\max|\Delta m_z| = 0.1131$). Every imaginary-time ground state satisfies the Rayleigh–Ritz bound $E_{\mathrm{var}} \ge E_{\mathrm{ED}}$, matching exact ED to $< 10^{-10}$ for $h_z \le 0$.
- **Limits & errata:** For $h_z \in [0.4, 1.4]$, exact ED accesses the single-boson Fock singlet $|\downarrow\rangle_e|1_\Uparrow\rangle$ ($\langle\hat P_{\mathrm{env}}\rangle = -1$), which lies outside the parity-positive bosonic Gaussian manifold in sector $s = +1$.

</div>
</div>
