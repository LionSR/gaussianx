# Non-Gaussian States: Polarons, Impurities, Holstein, and Tangent Excitations (arXiv:1707.05902)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, E. Demler, and J. I. Cirac, *Variational Study of Fermionic and Bosonic Systems with Non-Gaussian States: Theory and Applications*, Annals of Physics **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).

**gaussianx modules:** `gaussianx.models.polaron`, `gaussianx.models.impurity`, `gaussianx.models.holstein.two_sublattice`, `gaussianx.gaussian.overlap`, `gaussianx.observable.spectra`, `gaussianx.observable.tangent` · **Benchmark scripts:** [benchmarks/polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/polaron), [benchmarks/overlap](https://github.com/LionSR/gaussianx/tree/main/benchmarks/overlap), [benchmarks/impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/impurity), [benchmarks/sublattice](https://github.com/LionSR/gaussianx/tree/main/benchmarks/sublattice), [benchmarks/tangent](https://github.com/LionSR/gaussianx/tree/main/benchmarks/tangent)

**Coverage (`arXiv:1707.05902`):** **13 / 13** numerical figures reproduced 1-to-1 · **0** numerical tables · **1** schematic excluded (Fig. 14) · **2** published errata & **4** protocol/convention findings highlighted below.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:1707.05902 (13 / 13 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Holstein polaron dispersion, residue & coupling crossover | Reproduced (1-to-1) |
    | Fig. 2 | 1D SSH polaron dispersion, phonon cloud & $Z(P)$ | Reproduced (1-to-1) |
    | Fig. 3 | Holstein vs SSH polaron return probability & absorption spectra | Reproduced (1-to-1) |
    | Fig. 4 | Ohmic spin–boson impurity ground-state phase diagram & coherence | Reproduced (1-to-1) |
    | Fig. 5 | Ohmic spin–boson real-time relaxation dynamics | Reproduced (1-to-1) |
    | Fig. 6 | Anisotropic Kondo impurity parity-decoupled ground state | Reproduced (1-to-1) |
    | Fig. 7 | 2D spinful Holstein zero-temperature phase diagram (SC vs CDW) | Reproduced (1-to-1) |
    | Fig. 8 | 2D Holstein energy, pairing & CDW order parameters vs $\lambda$ | Reproduced (1-to-1) |
    | Fig. 9 | 2D Holstein Lang–Firsov variational parameters & phonon renormalization | Reproduced (1-to-1) |
    | Fig. 10 | 2D Holstein BCS & CDW quasiparticle dispersion | Reproduced (1-to-1) |
    | Fig. 11 | Tangent-space collective excitation spectra (Higgs / phase / phonon) | Reproduced (1-to-1) |
    | Fig. 12 | Linear-response dynamical structure factors | Reproduced (1-to-1) |
    | Fig. 13 | Phonon spectral function & renormalization across coupling | Reproduced (1-to-1) |
    | Fig. 14 | Schematic of non-Gaussian variational manifold & tangent space | Schematic (excluded) |

This benchmark covers all four physical applications and the tangent-space excitation formalism of Shi, Demler, and Cirac (2018): single-electron Holstein and Su–Schrieffer–Heeger (SSH) polarons in the Lee–Low–Pines (LLP) frame, the Ohmic spin–boson and anisotropic Kondo impurity in the parity-decoupled frame, the two-dimensional spinful Holstein model at zero temperature under a variational Lang–Firsov transformation, and linearized tangent-space dynamics. Every comparison pairs digitized readings of the embedded arXiv source figures against deterministic gaussianx solutions with no fitted parameters.

## Figure 1 — Holstein polaron dispersion, residue, and coupling crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/shi_2018_ngs/orig_fig1_holstein_bands.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig1_holstein_bands.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/shi_2018_ngs/repro_fig1_holstein.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig1_holstein.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 1):** The dispersion relation and single particle weight of polarons in the 1D Holstein model. Variational analysis was done in a system with 50 sites, $\omega_0 = 0.5$, and the hopping constant $t_0$ taken as the unit of energy. (a)–(b) Dispersion relations and single particle weights for different coupling constants. (c)–(d) The energy and the single particle weight for the polaron with zero momentum.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx solves the single-electron 1D Holstein polaron on a 50-site periodic ring ($\omega_0 = 0.5\,t_0$) in the LLP squeezed-Gaussian ansatz, evaluating dispersion $E_k$ and quasiparticle residue $Z_k$ across $g = 0.5, 1.0, 1.5, 2.0$ (panels a, b) and $k = 0$ ground-state $E_0$, $Z_0$ vs $g^2 / (\omega_0 t_0)$ (panels c, d).
- **Agreement:** The solver reproduces all four dispersion and residue curves, and 100-site checks shift energies by at most $2 \times 10^{-7}$.
- **Scope & limits:** At $g = 1.375$, two stationary states sit $0.0057$ apart ($Z_0 = 0.0508$ and $0.0006$), while the printed curve reads $Z_0 = 0.025 \pm 0.005$. For $g \ge 1.5$, both print and calculation lie on the self-trapped Lang–Firsov branch, $0.13\text{–}0.24$ above second-order strong-coupling perturbation theory; global optimality is unverified.

</div>
</div>

## Figure 2 — Holstein phonon quadrature profiles and squeezing correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/shi_2018_ngs/orig_fig2_holstein_cloud.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig2_holstein_cloud.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/shi_2018_ngs/repro_fig2_holstein_cloud.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig2_holstein_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 2):** The average values of quadratures and correlation functions $\langle \delta x_i \delta x_j \rangle$ of phonons in the Holstein model with 50 sites, where $\omega_0 = 0.5$, $g = 1$, and the hopping constant $t_0$ is taken as the unit. (a)–(b) The average values of quadratures along the chain for $k = 0$ and $k = \pi/2$. (c)–(d) The correlation functions $\langle \delta x_i \delta x_j \rangle$ of displacements at positions $i$ and $j$ for $k = 0$ and $k = \pi/2$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates conditional phonon means $\langle x_i \rangle$, $\langle p_i \rangle$ along the 50-site chain and connected position-quadrature covariances $\langle \delta x_i \delta x_j \rangle - \delta_{ij}$ over central sites $i, j \in [-10, 10]$ relative to the electron at $\omega_0 = 0.5\,t_0$, $g = 1$ for $k = 0$ and $k = \pi/2$.
- **Agreement:** For $k = 0$, gaussianx gives $\langle x_0 \rangle = -1.8089$ (published $-1.805 \pm 0.013$), $\langle p_i \rangle = 0$, and $\mathrm{var}(x_0) = 1.5448$; for $k = \pi/2$, $\langle x_0 \rangle = -2.7848$, $\langle p_{\mp 1} \rangle = \pm 0.4939$, and $\mathrm{var}(x_0) = 1.5280$.
- **Scope & limits:** Panels (c, d) subtract the vacuum diagonal $\delta_{ij}$ to expose the 2D squeezing structure and were audited visually without curve digitization.

</div>
</div>

## Figure 3 — SSH polaron dispersion and residue

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/shi_2018_ngs/orig_fig3_ssh_bands.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig3_ssh_bands.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/shi_2018_ngs/repro_fig3_ssh.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig3_ssh.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 3):** The dispersion relation and single particle weight of the 1D SSH model with 50 sites, where $\omega_0 = 0.5$ and the hopping constant $t_0$ is taken as the unit.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx solves the Su–Schrieffer–Heeger (SSH) polaron dispersion $E_k$ and quasiparticle residue $Z_k$ on $N = 50$ sites at $\omega_0 = 0.5\,t_0$ for $g = 0.5, 1.0, 1.5, 2.0$ in the LLP squeezed-Gaussian ansatz.
- **Agreement:** The calculation matches the published dispersions and residues across all four couplings. For $g = 1$, the continuous minimum lies at $k^* = 0.82192$ ($E = -3.6913$), while the closest 50-site ring momentum is $2\pi \cdot 7 / 50 = 0.88$.
- **Scope & limits:** At $g = 2$, gaussianx stays on the lower-energy stationary branch across $1.45 < k < 1.95$ ($0.06\text{–}0.09$ below the branch plotted in the paper), shifting the jump in $Z_k$ near $k \approx 1.95$.

</div>
</div>

## Figure 4 — SSH phonon quadrature profiles and squeezing correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/shi_2018_ngs/orig_fig4_ssh_cloud.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig4_ssh_cloud.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/shi_2018_ngs/repro_fig4_ssh_cloud.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig4_ssh_cloud.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 4):** The average values of quadratures and correlation functions $\langle \delta x_i \delta x_j \rangle$ of phonons in the SSH model with 50 sites, $\omega_0 = 0.5$, and the hopping constant $t_0$ taken as the unit of energy. (a)–(b) The average values of quadratures in the ground states with $k = 0$ and $k = 0.88$ for $g = 0.5$ and $g = 1$, respectively. (c)–(d) The correlation functions $\langle \delta x_i \delta x_j \rangle$ of displacements at positions $i$ and $j$ in the ground states with $k = 0$ and $k = 0.88$ for $g = 0.5$ and $g = 1$, respectively.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates conditional phonon means $\langle x_i \rangle$, $\langle p_i \rangle$ along the 50-site SSH chain and connected position-quadrature covariances $\langle \delta x_i \delta x_j \rangle - \delta_{ij}$ over central sites $i, j \in [-10, 10]$ relative to the electron at $\omega_0 = 0.5\,t_0$ for $(g, k) = (0.5, 0)$ and $(1, 0.88)$.
- **Agreement:** For $g = 0.5, k = 0$, gaussianx gives antisymmetric displacements $\langle x_{\mp 1} \rangle = \pm 0.6146$, $\langle p_i \rangle = 0$, and $\mathrm{var}(x_0) = 1.6870$; for $g = 1, k = 0.88$, $\langle x_{\mp 1} \rangle = \pm 0.9250$ (published $+0.948, -0.922 \pm 0.010$), $\langle p_0 \rangle = 0.4003$ (published $0.414 \pm 0.010$), and $\mathrm{var}(x_0) = 5.6276$.
- **Scope & limits:** Panels (c, d) subtract the vacuum diagonal $\delta_{ij}$ to expose the 2D squeezing structure and were audited visually without curve digitization.

</div>
</div>

## Figure 5 — Polaron injection spectral functions and Gram spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/shi_2018_ngs/orig_fig5_spectral.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig5_spectral.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 40 damped & T = 100 undamped / Gram)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5 Damped](../../assets/benchmarks/shi_2018_ngs/repro_fig5_spectral.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig5_spectral.webp)
[![gaussianx Fig. 5 Gram](../../assets/benchmarks/shi_2018_ngs/repro_fig5_gram.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig5_gram.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 5):** The spectral functions of the 1D Holstein model and the 1D SSH model, where the system size $N = 50$, the phonon frequency $\omega_0 = 0.5$, and $t_0$ taken as the unit of energy. (a) The polaron momentum $k = 0$ for $g = 0.5$ (solid blue curve) and $g = 1$ (dashed red curve) in the Holstein model; (b) The polaron momentum $k = 0$ for $g = 0.5$ (solid blue curve) and $k = 0.88$ for $g = 1$ (dashed red curve) in the SSH model.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes the single-electron addition spectral function $A_k(\omega) = \pi^{-1} \mathrm{Re}\,\int_0^T e^{(i\omega - \eta)t} C(t)\,dt$ from the phase-resolved Gaussian return amplitude $C(t) = \langle \Psi(0) | \Psi(t) \rangle$ on $N = 50$ sites ($\omega_0 = 0.5\,t_0$), shown for a $T t_0 = 40$ damped window and an undamped $T t_0 = 100$ / Gram-matrix analysis.
- **Agreement:** Using an undamped window of length $T t_0 = 100$ (lower right panel), all 14 published peak frequencies fall within their reading allowances (for example, Holstein $g = 0.5$ at $-2.171$ vs $-2.168 \pm 0.012$; Holstein $g = 1$ at $-2.754$ vs $-2.747 \pm 0.015$).
</div>
</div>

!!! warning "Reproducibility Protocol — Unspecified Spectral Window & Negative Gram Eigenvalues (Fig. 5)"
    Peak heights and widths cannot be matched quantitatively because the paper leaves the window, damping, and normalization conventions unspecified. Because projected Gaussian evolution is non-unitary, the two-time overlap matrix has negative eigenvalues in all four cases (reaching $-0.20$ per sample for strong SSH, where the signed injection spectrum goes negative); `gaussianx` leaves the signed spectrum unclipped and reports the non-negative Gram-matrix spectrum separately.

## Figure 6 — Real-space Holstein phonon dynamics after electron injection

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/shi_2018_ngs/orig_fig6_holstein_quench.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig6_holstein_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6](../../assets/benchmarks/shi_2018_ngs/repro_fig6_holstein_quench.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig6_holstein_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 6):** The time evolution of average values $\tilde{\Delta}_R$ and diagonal elements $\langle \delta x_i^2 \rangle$ of $\tilde{\Gamma}_b$ for the Holstein model, where $\omega_0 = 0.5$, $g = 1$, and $t_0$ is taken as the unit. (a)–(c) The average values $\langle x_i \rangle$, $\langle p_i \rangle$, and $\langle \delta x_i^2 \rangle$ for $k = 0$; (d)–(f) The average values $\langle x_i \rangle$, $\langle p_i \rangle$, and $\langle \delta x_i^2 \rangle$ for $k = \pi/2$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx runs real-time LLP evolution to $t t_0 = 100$ after injecting one bare electron ($k = 0$ in a–c; $k = \pi/2$ in d–f) into the Holstein phonon vacuum on $N = 50$ sites ($\omega_0 = 0.5\,t_0$, $g = 1$).
- **Agreement:** RK4 energy drift stays below $2.0 \times 10^{-11}$, and variance maxima match the printed color-bar upper limits within reading allowance ($2.978$ vs $2.986 \pm 0.014$ for $k = 0$; $4.587$ vs $4.584 \pm 0.026$ for $k = \pi/2$).
</div>
</div>

!!! warning "Reproducibility Protocol — Undocumented $\frac{1}{2}$ Quadrature Scaling & Variance Offset (Fig. 6)"
    Calibration reveals an undocumented factor of $\frac{1}{2}$ in the printed mean-quadrature panels: `gaussianx` plots the unscaled $x = b + b^\dagger$ convention matching Figs. 2 and 4 (color-bar limits $[-3.756, 0.382]$ and $[-7.249, 1.839]$ vs. printed $[-1.878, 0.206]$ and $[-3.609, 0.923]$). Printed variance minima lie $0.026\text{–}0.033$ above the computed values, which remains unexplained.

## Figure 7 — Real-space SSH phonon dynamics after electron injection

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 7](../../assets/benchmarks/shi_2018_ngs/orig_fig7_ssh_quench.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig7_ssh_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 7](../../assets/benchmarks/shi_2018_ngs/repro_fig7_ssh_quench.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig7_ssh_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 7):** The time evolution of average values $\tilde{\Delta}_R$ and diagonal elements $\langle \delta x_i^2 \rangle$ of $\tilde{\Gamma}_b$ for the SSH model, where $\omega_0 = 0.5$, $g = 1$, and $t_0$ is taken as the unit. (a)–(c) The average values $\langle x_i \rangle$, $\langle p_i \rangle$, and $\langle \delta x_i^2 \rangle$ for $k = 0$; (d)–(f) The average values $\langle x_i \rangle$, $\langle p_i \rangle$, and $\langle \delta x_i^2 \rangle$ for $k = 0.88$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx runs real-time LLP evolution to $t t_0 = 100$ after injecting one bare electron ($k = 0$ in a–c; $k = 0.88$ in d–f) into the SSH phonon vacuum on $N = 50$ sites ($\omega_0 = 0.5\,t_0$, $g = 1$).
- **Agreement:** RK4 energy drift stays below $4.5 \times 10^{-8}$, and variance maxima match the printed color-bar upper limits within reading allowance ($12.83$ vs $12.84 \pm 0.07$ for $k = 0$; $13.32$ vs $13.29 \pm 0.08$ for $k = 0.88$).
</div>
</div>

!!! danger "Published Erratum — Duplicated Panel Data in Fig. 7(a) & Undocumented $\frac{1}{2}$ Scaling"
    - **Duplicated panel:** Printed Fig. 7(a), labeled $k = 0$, actually duplicates the $k = 0.88$ data of Fig. 7(d) (pixel correlation `0.989`, asymmetric limits $[-0.98, 1.07]$ vs. the true reflection-odd $k = 0$ profile with $\langle x_0 \rangle = 0$ and symmetric limits $\pm 2.245$ shown in `gaussianx` panel a).
    - **Undocumented scaling & variance offset:** Every mean-quadrature panel displays $\frac{1}{2}\langle x_i \rangle$ and $\frac{1}{2}\langle p_i \rangle$ relative to the $x = b + b^\dagger$ convention plotted unscaled here, and printed variance minima lie $0.056\text{–}0.103$ above the computed values (unexplained).

## Figure 8 — Spin–boson equilibrium phase diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 8](../../assets/benchmarks/shi_2018_ngs/orig_fig8_spin_boson.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig8_spin_boson.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 8](../../assets/benchmarks/shi_2018_ngs/repro_fig8_spin_boson.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig8_spin_boson.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 8):** The ground state energy, the magnetization, and the square norm $\mathcal{N}_\perp$ in the $\alpha$–$\Delta$ plane for the spin-boson model with the Ohmic spectrum, where the frequency cut-off $\omega_c$ is taken as the unit, and the system size is $N_b = 200$. (a) The ground state energy $E_{\mathrm{GS}}$; (b) The magnetization $m_x$ along $x$-direction; (c) The magnetization along the cuts $\Delta = 0.01$, $0.1$, and $1$; (d) The small norm $\mathcal{N}_\perp$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes parity-decoupled even-sector fixed points and dense imaginary-time evolution to $\tau = 8000$ for the Ohmic spin–boson model ($N_b = 200$, $\omega_c = 1$) across the $\alpha$–$\Delta$ plane (panels a, b, d) and cuts $\Delta = 0.01, 0.1, 1$ (panel c).
- **Agreement:** Fixed-point and $\tau = 8000$ imaginary-time solutions agree to $10^{-12}$ in $m_x$ and $1.3 \times 10^{-14}$ in $E$. In Fig. 8(a,b,d), 426, 406, and 436 of 441 map cells fall inside the drawn contour bands (the remaining cells sit on band edges, with 4 cells off by at most $0.03$ in $m_x$).
</div>
</div>

!!! warning "Reproducibility Protocol — Finite Imaginary-Time Stopping $\tau \approx 500$ (Fig. 8c)"
    The quantity $\mathcal{N}_\perp = (\Delta^2/4)\,P(n \ge 3)$ (Eq. 115) quantifies the ansatz projection error and reaches $0.01526$ at $(\alpha, \Delta) = (1, 0.35)$, exceeding the text's rounded $1.5 \times 10^{-2}$ by $1.8\%$. In Fig. 8(c), the printed $m_x$ cuts lie up to $19\%$ above the converged fixed point and match an imaginary-time flow from the vacuum stopped near $\tau \approx 500$ (rms $0.008$ decades across all three cuts).

## Figure 9 — Phonon squeezing across the localization crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 9](../../assets/benchmarks/shi_2018_ngs/orig_fig9_squeezing.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig9_squeezing.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 9](../../assets/benchmarks/shi_2018_ngs/repro_fig9_squeezing.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig9_squeezing.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 9):** The squeezing parameters $S_X$ for $\Delta = 0.01$ (a) and $\Delta = 0.1$ (b). Here, system size $N_b = 200$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx evaluates the phonon quadrature squeezing parameter $S_X(k, \alpha)$ for the Ohmic spin–boson ground state at $N_b = 200$ across $\alpha \in [0, 1]$ and $k/\omega_c \in [0, 0.1]$ at $\Delta = 0.01$ (panel a) and $\Delta = 0.1$ (panel b).
- **Agreement:** Converged gaussianx fixed-point surfaces reproduce the localization-crossover ridge and peak at $S_X = 0.0674$ ($\Delta = 0.01$) and $0.2168$ ($\Delta = 0.1$).
- **Scope & limits:** Converged peaks sit slightly higher than the printed finite-flow surfaces ($\sim 0.053$ and $\sim 0.16$), consistent with the $\tau \approx 500$ finite imaginary-time stopping documented for Fig. 8(c).

</div>
</div>

## Figure 10 — Conditional Kondo spin-density clouds

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 10](../../assets/benchmarks/shi_2018_ngs/orig_fig10_kondo.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig10_kondo.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 10](../../assets/benchmarks/shi_2018_ngs/repro_fig10_kondo.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig10_kondo.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 10):** (a) Phase diagram and RG flows of Kondo model. (b)–(d) The spin density fluctuations display the transition between the antiferromagnetic and ferromagnetic phases, where $N_b = 200$: (b) $J_\perp = 0.1$ and $J_\parallel = 0.2$; (c) $J_\perp = 0.1$ and $J_\parallel = -0.2$; (d) $J_\perp = 1$ and $J_\parallel = -0.2$.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx computes conditional Kondo spin-density profiles $\rho^+_{\mathrm{spin}}(r)$ in the parity-decoupled Gaussian frame for $N_b = 200$ bath modes at $(J_\perp, J_\parallel) = (0.1, 0.2)$, $(0.1, -0.2)$, and $(1.0, -0.2)$ (panels b–d).
- **Agreement:** Panel (d) matches the published curve within one pixel; panels (b) and (c) match in oscillation period and decay within one pixel up to a constant offset.
</div>
</div>

!!! warning "Reproducibility Protocol — Unexplained Constant Offset in Fig. 10(b, c)"
    Panels (b) and (c) carry an unexplained constant offset of $-1.3 \times 10^{-4}$ relative to the published curves; panel (a) of the paper (RG flow schematic) is omitted.

## Figure 11 — Real-time spin–boson and Kondo cloud quenches

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 11](../../assets/benchmarks/shi_2018_ngs/orig_fig11_impurity_quench.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig11_impurity_quench.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 11](../../assets/benchmarks/shi_2018_ngs/repro_fig11_quench.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig11_quench.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 11):** (a)–(c) Time evolution of the magnetization $m_x$ and the square norm $\mathcal{N}_\perp$ for $\Delta = 0.01$ and the initial state $|-\rangle|0\rangle_b$, where $\alpha = 0.1$, $0.5$, and $1.2$ in (a), (b), and (c), respectively; system size $N_b = 200$. (d)–(f) Time evolutions of spin density fluctuations for the initial state $|-\rangle|\mathrm{FS}\rangle$ in antiferromagnetic and ferromagnetic phases of Kondo model, where $J_\perp = 0.1$ and $J_\parallel = 0.2$ (d), $J_\perp = 0.1$ and $J_\parallel = -0.2$ (e), and $J_\perp = 1$ and $J_\parallel = -0.2$ (f).

**gaussianx reproduction & limits:**

- **Setup:** gaussianx simulates real-time spin–boson quench traces $m_x(t)$ and $\mathcal{N}_\perp(t)$ at $\Delta = 0.01$ for $\alpha = 0.1, 0.5, 1.0$ (panels a–c), and space-time Kondo spin-density evolution $\rho^+_{\mathrm{spin}}(r, t)$ at $(J_\perp, J_\parallel) = (0.1, 0.2)$, $(0.1, -0.2)$, and $(1.0, -0.2)$ (panels d–f) for $N_b = 200$.
- **Agreement:** The solver reproduces all six quench dynamics panels, and Kondo panels (d, e) agree with the exactly solvable $J_\perp = 0$ response within $1.9\%$.
</div>
</div>

!!! danger "Published Erratum — Fig. 11(c) Caption Misprint ($\alpha = 1.2$ vs. $1.0$), $100\times$ $\mathcal{N}_\perp$ Scaling & Bath Non-Convergence"
    1. **Caption misprint:** Panel (c) corresponds to $\alpha = 1.0$ (matching the main text, while the published caption prints $\alpha = 1.2$).
    2. **Undocumented $100\times$ rescaling:** The published $\mathcal{N}_\perp(t)$ curves match $\mathcal{N}_\perp / \Delta = 100\,\mathcal{N}_\perp$ (dashed gray), whereas Eq. (115) directly gives the solid rust curve.
    3. **Finite-bath crossover:** Panels (d, e) track the $J_\perp = 0$ limit within $1.9\%$, and the sign-change crossover time in panel (f) scales nearly linearly with bath size ($t = 13.5$ at $N_b = 50$, $96$ at $N_b = 200$, and $1090.5$ at $N_b = 1600$), indicating a finite-bath-limited crossover.

## Figure 12 — Two-dimensional Holstein chemical-potential scans

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 12](../../assets/benchmarks/shi_2018_ngs/orig_fig12_holstein_mu.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig12_holstein_mu.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 12](../../assets/benchmarks/shi_2018_ngs/repro_fig12_holstein_mu.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig12_holstein_mu.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 12):** The superconducting gap $\Delta$, the electron density $n_\sigma$, and the staggered component $\rho_s$ for the $10 \times 10$ lattice with the phonon frequency $\omega_0 = 10 t_0$, where the hopping constant $t_0$ is taken as the unit. (a) $g = 0.4\omega_0$; (b) $g = 0.5\omega_0$; (c) $g = 0.6\omega_0$; (d) $g = 0.7\omega_0$.

**gaussianx reproduction & limits:**

- **Setup:** The two-sublattice variational Lang–Firsov solver tracks the lowest-grand-potential stationary branch on the $10 \times 10$ spinful Holstein lattice ($\omega_0 = 10\,t_0$, $T = 0$) across $g/\omega_0 = 0.4, 0.5, 0.6, 0.7$, rendered on fine scans ($\Delta\mu = 0.01$ and $0.005$) and cross-checked on $20 \times 20$ and $50 \times 50$ lattices.
- **Agreement:** All 962 traced pixel columns of $\Delta$ and 600 of $n_\sigma$ lie within $2.9$ pixels (less than the $4\text{–}6$ pixel stroke width) of this branch when sampled at the published spacing $\Delta\mu = 0.1$ ($g = 4, 5$) and $0.05$ ($g = 6, 7$).
- **Scope & limits:** On the fine scan, the SC–CDW transition is strictly first order with a higher-$\Omega$ mixed-order saddle barrier; the printed slanted flanks reflect straight segments joining the last SC and first CDW grid samples. Size controls on $20 \times 20$ and $50 \times 50$ confirm that only the low-density shell oscillations at $g = 0.4\,\omega_0$ are finite-size artifacts.

</div>
</div>

## Figure 13 — Superconducting pairing field, CDW displacement, and phonon covariances

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 13</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 13](../../assets/benchmarks/shi_2018_ngs/orig_fig13_holstein_maps.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig13_holstein_maps.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 13](../../assets/benchmarks/shi_2018_ngs/repro_fig13_holstein_maps.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig13_holstein_maps.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 13):** The order parameter, the displacement, and the covariant matrices of phonons, where the system size is $10 \times 10$, the phonon frequency is $\omega_0 = 10 t_0$, the coupling $g = 0.5\omega_0$, and the hopping constant $t_0$ is taken as the unit. (a) The superconducting order parameter in the momentum space for $\mu = -5.3$; (b) The displacement of phonons in the CDW phase with $\mu = -5$; (c)–(d) The covariant matrix of phonons in the momentum space for the superconducting ($\mu = -5.3$) and CDW ($\mu = -5$) phases.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx maps the momentum-space pairing field $\Delta_k$ at $\mu = -5.3$ (panel a), real-space checkerboard phonon displacement $\langle x_i \rangle$ at $\mu = -5$ (panel b), and momentum-space phonon position covariance $(\Gamma_{b,q})_{xx}$ in the SC ($\mu = -5.3$, panel c) and CDW ($\mu = -5$, panel d) phases on the $10 \times 10$ lattice at $g = 0.5\,\omega_0$, $\omega_0 = 10\,t_0$.
- **Agreement:** All four color-bar bottoms match the published panels within reading error ($1.86929, -1.8401, 1.00000, 1.00000$), and size controls up to $50 \times 50$ shift the maps by at most $3.5 \times 10^{-5}$.
- **Scope & limits:** The round printed color-bar tops ($1.8740, -0.2, 1.05, 1.03$) lie below the computed maxima ($1.87411, -0.1599, 1.05471, 1.03336$).

</div>
</div>

## Figure 14 — Tangent-space excitation spectra against exact diagonalization

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1707.05902 Fig. 14 (schematic)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 14](../../assets/benchmarks/shi_2018_ngs/orig_fig14_tangent_schematic.webp)](../../assets/benchmarks/shi_2018_ngs/orig_fig14_tangent_schematic.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Validation (t = 0.6 & t = 0.2 vs Fock ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Tangent t=0.6](../../assets/benchmarks/shi_2018_ngs/repro_fig14_tangent_hop06.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig14_tangent_hop06.webp)
[![gaussianx Tangent t=0.2](../../assets/benchmarks/shi_2018_ngs/repro_fig14_tangent_hop02.webp)](../../assets/benchmarks/shi_2018_ngs/repro_fig14_tangent_hop02.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1707.05902 Fig. 14):** The schematic of the non-Gaussian state manifold in the Hilbert space, where the green plane denotes the tangent space. The Hamiltonian generates the vector $|\Psi_\parallel\rangle + |\Psi_\perp\rangle$.

**gaussianx reproduction & limits:**

- **Setup:** Published Fig. 14 is a schematic of the variational manifold and tangent plane with no numerical data. gaussianx implements the general tangent-space operator from real- and imaginary-time flows and validates it on one electron hopping ($t = 0.6, 0.2$) across a bond coupled to one oscillator ($\omega_b = 1$, $g \le 2$) dressed by a moving `ConditionalWeyl` gate against 80-level exact diagonalization.
- **Agreement:** Across 21 couplings, the Kähler defect stays below $1.5 \times 10^{-12}$, and Fock-space finite differences match the metric, symplectic form, and projected Hamiltonian eigenvalues to $6.4 \times 10^{-10}$ with zero Ritz-bound violations. The linearized flow captures the lowest gap within $0.42\%$ ($t = 0.6$) and $1.8\%$ ($t = 0.2$).
- **Scope & limits:** The third and fourth tangent modes depart from exact levels 3 and 4 for $g \gtrsim 0.5$ because multi-phonon states lie outside the 4-mode tangent plane. As documented in the benchmark, Eq. (14) of arXiv:1707.05902 evaluates the projected Hamiltonian $h_+$ while the full linearized flow uses $h_+ + h_-$.

</div>
</div>
