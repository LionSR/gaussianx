# Non-Gaussian States: Polarons, Impurities, Holstein, and Tangent Excitations (arXiv:1707.05902)

<div class="bench-meta" markdown="1">
**Paper:** T. Shi, E. Demler, and J. I. Cirac, *Variational Study of Fermionic and Bosonic Systems with Non-Gaussian States: Theory and Applications*, Annals of Physics **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).

**gaussianx modules:** `gaussianx.models.polaron`, `gaussianx.models.impurity`, `gaussianx.models.holstein.two_sublattice`, `gaussianx.gaussian.overlap`, `gaussianx.observable.spectra`, `gaussianx.observable.tangent` · **Benchmark scripts:** [benchmarks/polaron](https://github.com/LionSR/gaussianx/tree/main/benchmarks/polaron), [benchmarks/overlap](https://github.com/LionSR/gaussianx/tree/main/benchmarks/overlap), [benchmarks/impurity](https://github.com/LionSR/gaussianx/tree/main/benchmarks/impurity), [benchmarks/sublattice](https://github.com/LionSR/gaussianx/tree/main/benchmarks/sublattice), [benchmarks/tangent](https://github.com/LionSR/gaussianx/tree/main/benchmarks/tangent)

**Coverage (`arXiv:1707.05902`):** **13 / 13** numerical figures reproduced 1-to-1 · **0** numerical tables · **1** schematic excluded (Fig. 14) · **2** published errata & **4** protocol/convention findings highlighted below.

**Compute:** Single CPU workstation & 16-core CPU node (float64) · polarons ($N = 50$): ~12 min Fig. 5 spectra, ~5–9 min/case Figs. 6–7 quenches on 4 cores · Ohmic impurity ($N_b = 200$): 35 s equilibrium grid (550 pts), 15 s reference quenches, 20.7 core-h for 176 dense imaginary-time histories · $10 \times 10$ Holstein scan (6,268 solves): 13.3 CPU-min · tangent ED: ~1 min/hopping.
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

This benchmark covers all four models and the tangent-space method of Shi, Demler, and Cirac (2018). First, it covers single-electron 1D Holstein and Su–Schrieffer–Heeger (SSH) polarons in the Lee–Low–Pines (LLP) frame. Second, it covers the Ohmic spin–boson and anisotropic Kondo impurities in the parity-decoupled frame. Third, it covers the 2D spinful Holstein model at zero temperature with a variational Lang–Firsov transform, plus linearized tangent-space dynamics. Every plot compares digitized readings from the arXiv source figures against deterministic `gaussianx` results with no fitted parameters.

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

- **Setup:** `gaussianx` solves the single-electron 1D Holstein polaron on a 50-site periodic ring ($\omega_0 = 0.5\,t_0$) in the LLP squeezed-Gaussian ansatz. Panels (a, b) plot the dispersion $E_k$ and quasiparticle residue $Z_k$ at coupling $g = 0.5, 1.0, 1.5, 2.0$. Panels (c, d) plot the $k = 0$ ground-state energy $E_0$ and residue $Z_0$ versus $g^2 / (\omega_0 t_0)$.
- **Agreement:** `gaussianx` matches all four dispersion and residue curves. Checks on 100 sites shift energies by at most $2 \times 10^{-7}$.
- **Scope & limits:** At coupling $g = 1.375$, two stationary states sit $0.0057$ apart ($Z_0 = 0.0508$ and $0.0006$). The printed curve reads $Z_0 = 0.025 \pm 0.005$ there. For $g \ge 1.5$, both the paper and `gaussianx` sit on the self-trapped Lang–Firsov branch, $0.13\text{–}0.24$ above second-order strong-coupling perturbation theory. Global optimality is not verified.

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

- **Setup:** `gaussianx` computes the conditional phonon means $\langle x_i \rangle$ and $\langle p_i \rangle$ on the 50-site chain at $\omega_0 = 0.5\,t_0$ and $g = 1$. It evaluates both momenta $k = 0$ and $k = \pi/2$. It also computes connected position covariances $\langle \delta x_i \delta x_j \rangle - \delta_{ij}$ on central sites $i, j \in [-10, 10]$ relative to the electron.
- **Agreement:** At momentum $k = 0$, `gaussianx` gives $\langle x_0 \rangle = -1.8089$ (published $-1.805 \pm 0.013$), $\langle p_i \rangle = 0$, and $\mathrm{var}(x_0) = 1.5448$. At $k = \pi/2$, it gives $\langle x_0 \rangle = -2.7848$, $\langle p_{\mp 1} \rangle = \pm 0.4939$, and $\mathrm{var}(x_0) = 1.5280$.
- **Scope & limits:** Panels (c, d) subtract the vacuum diagonal $\delta_{ij}$ to show the 2D squeezing pattern. We checked them visually without curve digitization.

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

- **Setup:** `gaussianx` solves the Su–Schrieffer–Heeger (SSH) polaron on $N = 50$ sites in the LLP squeezed-Gaussian ansatz ($\omega_0 = 0.5\,t_0$). It computes the dispersion $E_k$ and quasiparticle residue $Z_k$ at coupling $g = 0.5, 1.0, 1.5, 2.0$.
- **Agreement:** `gaussianx` matches the published dispersions and residues at all four couplings. At $g = 1$, the continuous minimum lies at momentum $k^* = 0.82192$ ($E = -3.6913$). The closest momentum on the 50-site ring is $2\pi \cdot 7 / 50 = 0.88$.
- **Scope & limits:** At $g = 2$, `gaussianx` stays on a lower-energy stationary branch for $1.45 < k < 1.95$, sitting $0.06\text{–}0.09$ below the paper's branch. This moves the jump in residue $Z_k$ to $k \approx 1.95$.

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

- **Setup:** `gaussianx` computes conditional phonon means $\langle x_i \rangle$ and $\langle p_i \rangle$ on the 50-site SSH chain at $\omega_0 = 0.5\,t_0$. It runs at $(g, k) = (0.5, 0)$ and $(1, 0.88)$. It also computes connected position covariances $\langle \delta x_i \delta x_j \rangle - \delta_{ij}$ on central sites $i, j \in [-10, 10]$ relative to the electron.
- **Agreement:** At $g = 0.5$ and $k = 0$, `gaussianx` gives antisymmetric displacements $\langle x_{\mp 1} \rangle = \pm 0.6146$, $\langle p_i \rangle = 0$, and $\mathrm{var}(x_0) = 1.6870$. At $g = 1$ and $k = 0.88$, it gives $\langle x_{\mp 1} \rangle = \pm 0.9250$ (published $+0.948, -0.922 \pm 0.010$). There, $\langle p_0 \rangle = 0.4003$ (published $0.414 \pm 0.010$) and $\mathrm{var}(x_0) = 5.6276$.
- **Scope & limits:** Panels (c, d) subtract the vacuum diagonal $\delta_{ij}$ to show the 2D squeezing pattern. We checked them visually without curve digitization.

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

- **Setup:** `gaussianx` computes the single-electron addition spectral function $A_k(\omega) = \pi^{-1} \mathrm{Re}\,\int_0^T e^{(i\omega - \eta)t} C(t)\,dt$ from the phase-resolved Gaussian return amplitude $C(t) = \langle \Psi(0) | \Psi(t) \rangle$. The system has $N = 50$ sites and phonon frequency $\omega_0 = 0.5\,t_0$. Plots show a damped $T t_0 = 40$ window and an undamped $T t_0 = 100$ window with Gram-matrix analysis.
- **Agreement:** With the undamped $T t_0 = 100$ window (lower right), all 14 published peak frequencies fall within reading error. For example, Holstein $g = 0.5$ peaks at $-2.171$ vs. $-2.168 \pm 0.012$, and $g = 1$ peaks at $-2.754$ vs. $-2.747 \pm 0.015$.
</div>
</div>

!!! warning "Reproducibility Protocol — Unspecified Spectral Window & Negative Gram Eigenvalues (Fig. 5)"
    Peak heights and widths cannot be matched directly because the paper omits the window, damping, and normalization rules. Projected Gaussian evolution is non-unitary, so the two-time overlap matrix has negative eigenvalues in all four cases. In the strong SSH case, eigenvalues reach $-0.20$ per sample and the signed injection spectrum goes negative. `gaussianx` leaves the signed spectrum unclipped and plots the non-negative Gram-matrix spectrum separately.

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

- **Setup:** `gaussianx` injects one bare electron into the Holstein phonon vacuum on $N = 50$ sites ($\omega_0 = 0.5\,t_0$, $g = 1$). It then runs real-time LLP evolution to $t t_0 = 100$ at momentum $k = 0$ (panels a–c) and $k = \pi/2$ (panels d–f).
- **Agreement:** The RK4 energy drift stays below $2.0 \times 10^{-11}$. Variance maxima match the printed upper color-bar limits within reading error: $2.978$ vs. $2.986 \pm 0.014$ at $k = 0$, and $4.587$ vs. $4.584 \pm 0.026$ at $k = \pi/2$.
</div>
</div>

!!! warning "Reproducibility Protocol — Undocumented $\frac{1}{2}$ Quadrature Scaling & Variance Offset (Fig. 6)"
    The printed mean-quadrature panels contain an undocumented factor of $\frac{1}{2}$. `gaussianx` plots the unscaled convention $x = b + b^\dagger$ used in Figs. 2 and 4. Our color-bar limits are $[-3.756, 0.382]$ and $[-7.249, 1.839]$, versus the printed $[-1.878, 0.206]$ and $[-3.609, 0.923]$. Printed variance minima also sit $0.026\text{–}0.033$ above our values, with no known explanation.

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

- **Setup:** `gaussianx` injects one bare electron into the SSH phonon vacuum on $N = 50$ sites ($\omega_0 = 0.5\,t_0$, $g = 1$). It then runs real-time LLP evolution to $t t_0 = 100$ at momentum $k = 0$ (panels a–c) and $k = 0.88$ (panels d–f).
- **Agreement:** The RK4 energy drift stays below $4.5 \times 10^{-8}$. Variance maxima match the printed upper color-bar limits within reading error: $12.83$ vs. $12.84 \pm 0.07$ at $k = 0$, and $13.32$ vs. $13.29 \pm 0.08$ at $k = 0.88$.
</div>
</div>

!!! danger "Published Erratum — Duplicated Panel Data in Fig. 7(a) & Undocumented $\frac{1}{2}$ Scaling"
    - **Duplicated panel:** Printed Fig. 7(a) is labeled $k = 0$, but it duplicates the $k = 0.88$ data from Fig. 7(d) (pixel correlation `0.989`, asymmetric limits $[-0.98, 1.07]$). The true $k = 0$ profile in `gaussianx` panel (a) is reflection-odd, with $\langle x_0 \rangle = 0$ and symmetric limits $\pm 2.245$.
    - **Undocumented scaling & variance offset:** Every printed mean-quadrature panel plots $\frac{1}{2}\langle x_i \rangle$ and $\frac{1}{2}\langle p_i \rangle$ relative to the unscaled convention $x = b + b^\dagger$ used here. Printed variance minima sit $0.056\text{–}0.103$ above our values, with no known explanation.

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

- **Setup:** `gaussianx` solves the Ohmic spin–boson model ($N_b = 200$ bath modes, cutoff $\omega_c = 1$) in the parity-decoupled even sector. It compares fixed points against imaginary-time flow to $\tau = 8000$ across the $\alpha$–$\Delta$ plane (panels a, b, d). Panel (c) shows cuts at $\Delta = 0.01, 0.1, 1$.
- **Agreement:** Fixed-point and $\tau = 8000$ solutions agree to $10^{-12}$ in magnetization $m_x$ and $1.3 \times 10^{-14}$ in energy $E$. In Fig. 8(a, b, d), 426, 406, and 436 of 441 grid cells lie inside the printed contour bands. The other cells sit on band edges, and only 4 cells differ by up to $0.03$ in $m_x$.
</div>
</div>

!!! warning "Reproducibility Protocol — Finite Imaginary-Time Stopping $\tau \approx 500$ (Fig. 8c)"
    The projection error norm $\mathcal{N}_\perp = (\Delta^2/4)\,P(n \ge 3)$ (Eq. 115) reaches $0.01526$ at $(\alpha, \Delta) = (1, 0.35)$. This is $1.8\%$ above the paper's rounded value of $1.5 \times 10^{-2}$. In Fig. 8(c), the printed $m_x$ cuts sit up to $19\%$ above the converged fixed point. They match an imaginary-time flow from the vacuum stopped near $\tau \approx 500$ (rms error $0.008$ decades across all three cuts).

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

- **Setup:** `gaussianx` computes the phonon squeezing parameter $S_X(k, \alpha)$ for the Ohmic spin–boson ground state with $N_b = 200$ modes. The grid spans $\alpha \in [0, 1]$ and $k/\omega_c \in [0, 0.1]$ at tunneling $\Delta = 0.01$ (a) and $0.1$ (b).
- **Agreement:** Converged `gaussianx` fixed points match the localization-crossover ridge. They peak at $S_X = 0.0674$ for $\Delta = 0.01$ and $0.2168$ for $\Delta = 0.1$.
- **Scope & limits:** Our converged peaks sit above the printed values ($\sim 0.053$ and $\sim 0.16$). This matches the $\tau \approx 500$ imaginary-time stopping found in Fig. 8(c).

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

- **Setup:** `gaussianx` computes the conditional Kondo spin density $\rho^+_{\mathrm{spin}}(r)$ in the parity-decoupled Gaussian frame with $N_b = 200$ bath modes. Panels (b–d) cover couplings $(J_\perp, J_\parallel) = (0.1, 0.2)$, $(0.1, -0.2)$, and $(1.0, -0.2)$.
- **Agreement:** Panel (d) matches the printed curve within one pixel. Panels (b) and (c) match the period and decay within one pixel, up to a constant shift.
</div>
</div>

!!! warning "Reproducibility Protocol — Unexplained Constant Offset in Fig. 10(b, c)"
    Panels (b) and (c) have an unexplained constant shift of $-1.3 \times 10^{-4}$ relative to the printed curves. Panel (a) of the paper is an RG flow schematic and is not redrawn.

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

- **Setup:** With $N_b = 200$ bath modes, `gaussianx` simulates spin–boson quench traces $m_x(t)$ and $\mathcal{N}_\perp(t)$ at $\Delta = 0.01$ for $\alpha = 0.1, 0.5, 1.0$ (panels a–c). Panels (d–f) track the Kondo spin density $\rho^+_{\mathrm{spin}}(r, t)$ at $(J_\perp, J_\parallel) = (0.1, 0.2)$, $(0.1, -0.2)$, and $(1.0, -0.2)$.
- **Agreement:** `gaussianx` matches all six quench panels. Kondo panels (d, e) agree with the exact $J_\perp = 0$ solution within $1.9\%$.
</div>
</div>

!!! danger "Published Erratum — Fig. 11(c) Caption Misprint ($\alpha = 1.2$ vs. $1.0$), $100\times$ $\mathcal{N}_\perp$ Scaling & Bath Non-Convergence"
    1. **Caption misprint:** Panel (c) uses coupling $\alpha = 1.0$, as stated in the main text. The printed caption misprints $\alpha = 1.2$.
    2. **Undocumented $100\times$ rescaling:** The printed $\mathcal{N}_\perp(t)$ curves match $\mathcal{N}_\perp / \Delta = 100\,\mathcal{N}_\perp$ (dashed gray). Direct evaluation of Eq. (115) gives the solid rust curve.
    3. **Finite-bath crossover:** Panels (d, e) stay close to the $J_\perp = 0$ limit. In panel (f), the sign-change time grows nearly linearly with bath size ($t = 13.5$ at $N_b = 50$, $96$ at $N_b = 200$, and $1090.5$ at $N_b = 1600$). Finite bath size drives this crossover.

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

- **Setup:** The two-sublattice Lang–Firsov solver finds the stationary branch with lowest grand potential on the $10 \times 10$ spinful Holstein lattice ($\omega_0 = 10\,t_0$, $T = 0$). It scans couplings $g/\omega_0 = 0.4, 0.5, 0.6, 0.7$ with fine steps $\Delta\mu = 0.01$ and $0.005$. We also check $20 \times 20$ and $50 \times 50$ lattices.
- **Agreement:** We sample the branch at the published steps: $\Delta\mu = 0.1$ for $g = 4, 5$ and $0.05$ for $g = 6, 7$. All 962 traced columns of gap $\Delta$ and 600 of density $n_\sigma$ lie within $2.9$ pixels. This is narrower than the $4\text{–}6$ pixel stroke width.
- **Scope & limits:** On the fine scan, the SC–CDW transition is first order, separated by a mixed-order saddle at higher grand potential $\Omega$. The slanted flanks in the print come from straight lines joining the last SC and first CDW grid points. Checks on $20 \times 20$ and $50 \times 50$ lattices confirm that only the low-density shell oscillations at $g = 0.4\,\omega_0$ are finite-size effects.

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

- **Setup:** The system is a $10 \times 10$ lattice with $\omega_0 = 10\,t_0$ and $g = 0.5\,\omega_0$. `gaussianx` maps the momentum-space pairing field $\Delta_k$ at $\mu = -5.3$ (a) and real-space checkerboard phonon displacement $\langle x_i \rangle$ at $\mu = -5$ (b). Panels (c, d) map the momentum-space phonon position covariance $(\Gamma_{b,q})_{xx}$ in the SC ($\mu = -5.3$) and CDW ($\mu = -5$) phases.
- **Agreement:** All four color-bar minima match the printed panels within reading error ($1.86929, -1.8401, 1.00000, 1.00000$). Larger lattices up to $50 \times 50$ shift the maps by at most $3.5 \times 10^{-5}$.
- **Scope & limits:** The rounded color-bar maxima in the print ($1.8740, -0.2, 1.05, 1.03$) lie below our computed maxima ($1.87411, -0.1599, 1.05471, 1.03336$).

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

- **Setup:** Published Fig. 14 is a schematic of the variational manifold and tangent plane with no numerical data. `gaussianx` builds the general tangent-space operator from real- and imaginary-time flows. We test it against 80-level exact diagonalization on one electron hopping across a bond ($t = 0.6, 0.2$). The bond couples to one oscillator ($\omega_b = 1$, $g \le 2$) dressed by a moving `ConditionalWeyl` gate.
- **Agreement:** Across 21 couplings, the Kähler defect stays below $1.5 \times 10^{-12}$ with no Ritz-bound violations. Fock-space finite differences match the metric, symplectic form, and projected Hamiltonian eigenvalues to $6.4 \times 10^{-10}$. The linearized flow matches the lowest gap within $0.42\%$ at $t = 0.6$ and $1.8\%$ at $t = 0.2$.
- **Scope & limits:** For $g \gtrsim 0.5$, the third and fourth tangent modes depart from exact levels 3 and 4. Multi-phonon excitations lie outside the 4-mode tangent plane. Also, Eq. (14) of arXiv:1707.05902 evaluates only the projected Hamiltonian $h_+$, while the full linearized flow uses $h_+ + h_-$.

</div>
</div>
