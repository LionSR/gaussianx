# Cavity QED at Arbitrary Light–Matter Coupling Strengths (arXiv:2010.03583)

<div class="bench-meta" markdown="1">
**Paper:** Y. Ashida, A. Imamoglu, and E. Demler, *Cavity Quantum Electrodynamics at Arbitrary Light–Matter Coupling Strengths*, Phys. Rev. Lett. **126**, 153603 (2021), [arXiv:2010.03583](https://arxiv.org/abs/2010.03583) (tracking issue [#133](https://github.com/LionSR/gaussianx/issues/133); verified errata audit [#134](https://github.com/LionSR/gaussianx/issues/134)).

**gaussianx modules:** `gaussianx.models.cavity_qed`, `gaussianx.vqs.BosonGaussian` · **Benchmark scripts:** [benchmarks/cavity_qed](https://github.com/LionSR/gaussianx/tree/main/benchmarks/cavity_qed)
</div>

??? info "Figure Coverage Ledger — arXiv:2010.03583 (5 / 5 numerical figures reproduced 1-to-1)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Effective displacement length $\xi_g(g)$ and periodic electron-polariton spectrum vs. $g/\omega_c$ | Reproduced 1-to-1 ($v = 5/d^2 = 5/16$; erratum [#134](https://github.com/LionSR/gaussianx/issues/134)) |
    | Fig. 2 | Exact electron-polariton bands at $g/\omega_c \in \{0.1, 1, 10, 100\}$ and AD vs. Coulomb tight-binding | Reproduced 1-to-1 ($< 1\text{ px}$ match at $v = 5/16$; erratum [#134](https://github.com/LionSR/gaussianx/issues/134)) |
    | Fig. 3 | Deep ($\lambda=50,\mu=95$) and shallow ($\lambda=3,\mu=3.85$) double-well spectra at $n_c = 100$ (AD vs. PZW) | Reproduced 1-to-1 (verbatim parameters) |
    | Fig. S1 | Linear ($\propto 1/g^{1/2}$) vs. circular ($\propto 1/g$) polarization length scale $\xi_g(g)$ | Reproduced 1-to-1 (exact analytical) |
    | Fig. S2 | Photon-number cutoff $n_c \in [0, 100]$ convergence at $g/\omega_c \in \{2, 5, 10, 50\}$ (AD vs. PZW) | Reproduced 1-to-1 (verbatim parameters) |

!!! danger "Published Errata — Two Verified Discrepancies in arXiv:2010.03583v3 ([#134](https://github.com/LionSR/gaussianx/issues/134))"
    - **Fig. 1 & Fig. 2 caption potential depth ($v = 5$ vs. $v = 5/d^2 = 5/16 = 0.3125$):** The text and captions specify $V(x) = v[1+\cos(2\pi x/d)]$ with $v = 5, d = 4$ in units $\omega_c = \hbar = m = 1$, which yields a deep lattice ($2v = 10 \approx 32 E_R$) with $E_0(k=0, g=0.1) = 1.6712$ and flat bandwidth $4 \times 10^{-4}$ ($6\text{–}8\times$ above the published curves). The plotted figures use the dimensionless unit-cell rescaling $v = 5/d^2 = 5/16 = 0.3125$ (barrier top $2v = 0.625$), which reproduces every curve in Fig. 2(e) at $k = 0$ to sub-pixel precision (`0.2736` vs. `0.2738` at $g=0.1$, `0.2407` vs. `0.2409` at $g=1$, `0.1730` vs. `0.1733` at $g=2$, `0.0431` vs. `0.0437` at $g=10$) and all 16 harmonic levels in Fig. 2(d).
    - **Supplement Eq. (S18) missing modulus on $\tilde{\lambda}_g \in i\mathbb{R}$:** Eq. (S16) defines $\tilde{\lambda}_g$ as purely imaginary ($\tilde{\lambda}_g^2 = -|\tilde{\lambda}_g|^2 < 0$), whereas Eq. (S18) writes $-4\tilde{\lambda}_g^2/\Omega$. Exact diagonalization of Eq. (S17) (and the downward-curving red dotted lines in Fig. 2e) requires $-4|\tilde{\lambda}_g|^2/\Omega$.

Applying the nonperturbative asymptotically decoupled (AD) unitary transformation
$$\hat{U} = \exp\!\left(-i \xi_g \frac{\hat{p}}{\hbar} \hat{\pi}\right), \qquad \hat{\pi} = i(\hat{b}^\dagger - \hat{b}), \qquad \hat{H}_U = \frac{\hat{p}^2}{2 m_{\mathrm{eff}}} + V(x + \xi_g \hat{\pi}) + \hbar\Omega \hat{b}^\dagger \hat{b},$$
with $\Omega = \sqrt{\omega_c^2 + 2 g^2}$, $\xi_g = g x_\Omega / \Omega$, and $m_{\mathrm{eff}} = m[1 + 2(g/\omega_c)^2]$ maps the minimal-coupling Coulomb-gauge Hamiltonian to a frame where light and matter decouple in both weak ($g \to 0$) and extremely strong coupling ($g \to \infty$) regimes. All five figures below are computed directly with `gaussianx.models.cavity_qed`, cross-checked for exact unitary equivalence across AD, PZW, and Coulomb frames, and paired with a factorized `gaussianx.vqs.BosonGaussian` squeezed-photon variational upper bound.

## Figure 1 — Effective Coupling $\xi_g(g)$ and Periodic Electron-Polariton Spectrum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2010.03583 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2010.03583 Fig. 1](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig1.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (AD frame, $v = 5/16, d = 4$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig1_periodic_spectrum.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig1_periodic_spectrum.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2010.03583 Fig. 1):** (Top) Effective parameter $\xi_g$ characterizing interaction strength in the asymptotically decoupled frame against the bare light-matter coupling $g$. (Bottom) Exact spectrum obtained by diagonalizing $\hat{H}_U$ for an electron in a periodic potential. In the extremely strong coupling (ESC) regime, it exhibits equally spaced flat bands narrowing as $\propto 1/g$, corresponding to localized electrons with the large renormalized mass.

**gaussianx reproduction & verification:**

- **Setup:** Evaluates `cavity_qed.periodic_cavity_spectrum` across 72 log-spaced couplings $g/\omega_c \in [10^{-2}, 10^2]$ and 6 Bloch wavevectors $k \in [0, \pi/d]$ with $v = 5/16 = 0.3125, d = 4$ (see [#134](https://github.com/LionSR/gaussianx/issues/134)). Exact AD vs. Coulomb-gauge unitary equivalence is verified to $< 10^{-10}$ across the lowest 6 bands.
- **Agreement & `BosonGaussian` check:** $\xi_g$ peaks at $g/\omega_c = 1$ ($\xi_{\max} = 3^{-3/4} \approx 0.4387$) and decays $\propto g^{-1/2}$; the spectrum collapses into flat equally spaced harmonic levels narrowing as $\propto 1/g$. The factorized `BosonGaussian` squeezed-photon variational state (`ad_gaussian_photon_periodic`) obeys $E_{\mathrm{var}} \ge E_{\mathrm{exact}}$ everywhere, closing to $< 10^{-3}$ for $g \ge 10$ with dressed photon occupancy $\langle b^\dagger b \rangle \to 0$.

</div>
</div>

## Figure 2 — Electron-Polariton Band Structures and AD vs. Coulomb Tight-Binding

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2010.03583 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2010.03583 Fig. 2](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig2.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (AD bands &amp; Wannier TB)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig2_bands_and_tb.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig2_bands_and_tb.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2010.03583 Fig. 2):** (a–d) Exact electron-polariton bands obtained by diagonalizing $\hat{H}_U$. Gray dashed curves indicate dispersions at $g = 0$. (e) Comparisons between the exact results and the tight-binding models at $g = 0.1, 1, 2, 10$ from top to bottom. Black dashed (red dotted) curves indicate the tight-binding results in the asymptotically decoupled frame (Coulomb gauge).

**gaussianx reproduction & verification:**

- **Setup:** Panels (a–d) compute 81-point Brillouin zone dispersions at $g/\omega_c \in \{0.1, 1, 10, 100\}$ overlaid with bare $g = 0$ photon replicas. Panel (e) compares exact lowest bands against `periodic_ad_tight_binding_spectrum` (Eq. 9, computed via exact Bloch Fourier integrals) and `periodic_coulomb_tight_binding_spectrum` (corrected Eq. S18 with $-4|\tilde{\lambda}_g|^2/\Omega$).
- **Agreement:** At $v = 5/16, d = 4$, every $k = 0$ curve matches the published PDF to $< 1\text{ px}$ (`0.2736`, `0.2407`, `0.1730`, `0.0431`), dispersive bands emerge directly above the barrier top $2v = 0.625$ in (c), and all 16 flat levels in (d) match $[0.445, 1.063, \dots, 9.65]\times 10^{-2}$. The AD tight-binding error drops below $2 \times 10^{-3}$ at $g = 10$, whereas Coulomb tight-binding remains pinned at the bare band edges $k = 0, \pm\pi/d$.

</div>
</div>

## Figure 3 — Double-Well Dipole Spectra at $n_c = 100$: AD Frame vs. PZW Frame

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2010.03583 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2010.03583 Fig. 3](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig3.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Parity-resolved DVR, $n_c = 100$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig3_double_well.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/repro_fig3_double_well.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2010.03583 Fig. 3):** Low-energy spectra for (a) deep and (b) shallow double-well potentials with photon-number cutoff $n_c = 100$. Blue solid curves (red dotted curves) show the results in the AD frame (PZW frame). Parameters: (a) $\lambda = 50, \mu = 95$ and (b) $\lambda = 3, \mu = 3.85$, tuned so the lowest matter transition is resonant with $\omega_c$.

**gaussianx reproduction & verification:**

- **Setup:** Parity-resolved Colbert–Miller sine-DVR matter eigenbasis (`n_m = 28`, `n_grid = 280 / 240`) coupled to `n_c = 100` photon Fock states in both AD and PZW frames (`cavity_qed.double_well_cavity_spectrum`). At moderate coupling ($g = 0.8$), exact 3-frame unitary equivalence (AD = PZW = Coulomb) is verified to $< 10^{-6}$.
- **Agreement:** Reproduces both deep and shallow double-well spectra verbatim, including the $g \to 0$ resonant vacuum Rabi splitting around $\omega_c = 1$, exact parity double degeneracy and $1/g$ harmonic level narrowing in the ESC regime, and the dramatic breakdown of the PZW frame for $g/\omega_c \gtrsim 10$ even at $n_c = 100$.

</div>
</div>

## Figure S1 — Polarization Dependence of the Effective Length Scale $\xi_g(g)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2010.03583 Fig. S1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2010.03583 Fig. S1](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_figS1.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_figS1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Linear vs. Circular AD Frame)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S1](../../assets/benchmarks/ashida_2021_cavity_qed/repro_figS1_polarization_xi.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/repro_figS1_polarization_xi.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2010.03583 Fig. S1):** Effective length scale $\xi_g$ for circularly polarized light (black solid curve) and linearly polarized light (red dashed curve) against the bare light-matter coupling $g$ ($\omega_c = \hbar = m = 1$).

**gaussianx reproduction & verification:**

- **Agreement:** Exact closed-form evaluation of `ad_frame_params(..., polarization="circular" | "linear")`. Both curves peak at $g/\omega_c = 1$ ($\xi_{\max}^{\mathrm{circ}} = 0.5000$, $\xi_{\max}^{\mathrm{lin}} = 3^{-3/4} \approx 0.4387$) and decay asymptotically as $1/g$ (circular) vs. $2^{-3/4} g^{-1/2}$ (linear).

</div>
</div>

## Figure S2 — Photon-Number Cutoff $n_c$ Convergence: AD Frame vs. PZW Frame

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2010.03583 Fig. S2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2010.03583 Fig. S2](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_figS2.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/orig_2010_figS2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Shallow Double Well, $n_c \in [0, 100]$)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. S2](../../assets/benchmarks/ashida_2021_cavity_qed/repro_figS2_cutoff_convergence.webp)](../../assets/benchmarks/ashida_2021_cavity_qed/repro_figS2_cutoff_convergence.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2010.03583 Fig. S2):** Convergence of low-energy spectra $E - E_0$ in the AD frame (blue solid curves) and the PZW frame (red dotted curves) with respect to the photon-number cutoff $n_c$ at $g/\omega_c \in \{2, 5, 10, 50\}$ for the shallow double well ($\lambda = 3, \mu = 3.85$).

**gaussianx reproduction & verification:**

- **Agreement:** Matches every panel quantitatively from $n_c = 0$ through $n_c = 100$ (including the exact truncated-$\hat{\pi}^k$ onset at $n_c = 0$). The AD frame converges by $n_c \approx 6\text{–}8$ at $g = 2, 5$ and already by $n_c \approx 2\text{–}4$ at $g = 50$ ($E_n - E_0 = [0, 0, 0.0337, 0.0337, 0.0671, 0.0671, 0.1000]$), while the PZW frame fails to converge even at $n_c = 100$ for $g = 10, 50$.

</div>
</div>
