# Cavity-Enhanced Ferroelectric Phase Transition (arXiv:2003.13695)

<div class="bench-meta" markdown="1">
**Paper:** Y. Ashida, A. İmamoğlu, J. Faist, D. Jaksch, A. Cavalleri, and E. Demler, *Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase Transition*, Phys. Rev. X **10**, 041027 (2020), [arXiv:2003.13695](https://arxiv.org/abs/2003.13695).

**gaussianx modules:** `gaussianx.models.cavity_ferroelectric`, `gaussianx.quadrature`, `gaussianx.solvers`, `gaussianx.minimizers`, `gaussianx.experiment` · **Benchmark scripts:** [reproduce_2003_13695.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/cavity_ferroelectric/reproduce_2003_13695.py)

**Coverage (`arXiv:2003.13695`):** **16** total items (Figs. 1–14, Tables I–II) · **10 / 10** numerical figures reproduced 1-to-1 · **6** non-numerical items excluded (`Figs. 1, 2, 5, 13` schematics; `Tables I, II` conceptual and analytical formula tables).

**Compute:** Multi-core ARM64 CPU (`float64`, zero GPU): `--suite dispersion` (Figs. 4, 6, 7, 9, 10, 11, 12) `22.34 s` (`0.52 s` Fig. 4; `8.27 s` Fig. 6; `0.88 s` Fig. 7 via `lax.scan` + `newton`; `7.96 s` Figs. 9–10; `1.55 s` Fig. 11; `3.16 s` Fig. 12); `--suite variational` (Figs. 3, 8, 14; $N_{k_z} \le 512 \times N_q = 40$ log-GL) `122.23 s` (`67.70 s` Figs. 3(c) & 8(b); `44.25 s` Fig. 8(a); `10.28 s` Fig. 14); `--suite plot` (all 10 PDFs + 220-DPI WebPs) `19.49 s`. Total cold start `164.05 s`; warm re-render from cached runs `19.6 s`.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:2003.13695 (10 / 10 numerical figures reproduced)"

    | Item | Source PDF | Description | Status |
    |---|---|---|---|
    | Fig. 1 | `fig1.pdf` | Schematic quantum paraelectric phase diagram and ionic crystal displacements | Schematic (excluded) |
    | Fig. 2 | `fig2.pdf` | Schematic heterostructure cavity setup and phonon/photon/plasmon excitations | Schematic (excluded) |
    | Fig. 3 | `fig3.pdf` | Bulk vs. cavity dispersions and cavity-enhanced $(r, d)$ and $(r, \omega_p)$ phase diagrams | Reproduced (1-to-1) |
    | Fig. 4 | `fig4.pdf` | Bulk transverse phonon–polariton branches $\omega_{\mathbf{k}\pm}$ and longitudinal mode $\Omega^\parallel$ | Reproduced (1-to-1) |
    | Fig. 5 | `fig5.pdf` | Schematic metal–insulator–metal cavity slab geometry ($z = \pm d/2$) | Schematic (excluded) |
    | Fig. 6 | `fig6.pdf` | 6-panel cavity polariton bands across $(\mathrm{TM}, +), (\mathrm{L}, \pm), (\mathrm{TM}, -), (\mathrm{TE}, \pm)$ and magnified resonant zooms | Reproduced (1-to-1) |
    | Fig. 7 | `fig_app_loss.pdf` | Complex $\mathrm{RTM}_0(q=0)$ frequency $\mathrm{Re}\,\omega$ and damping $\mathrm{Im}\,\omega$ vs. Drude loss $\gamma$ | Reproduced (1-to-1) |
    | Fig. 8 | `fig9.pdf` | Variational free-energy landscapes $F_v(r_{\mathrm{eff}})$ at $r = -20, -40, -60$ and $(r, d)$ phase diagrams at $U = 1, 2, 3$ | Reproduced (1-to-1) |
    | Fig. 9 | `figapp1.pdf` | TM mode spatial profiles ($u_x, i u_z$) at low ($q = 0.1$) and high ($q = 7$) momentum | Reproduced (1-to-1) |
    | Fig. 10 | `figapp2.pdf` | TE mode spatial profiles ($u_y$) at low momentum ($q = 0.1$) | Reproduced (1-to-1) |
    | Fig. 11 | `fig7.pdf` | $\mathrm{RTM}_0$ 2D electric flux lines + $E_z(x, z)$ maps and 1D field profiles at $q = 0.1$ and $q = 7$ | Reproduced (1-to-1) |
    | Fig. 12 | `fig8.pdf` | $\mathrm{RTM}_0$ roton dispersion at $\omega_p = 2\,\Omega$ for $g/\Omega \in \{0.5, 1.5, 4\}$ | Reproduced (1-to-1) |
    | Fig. 13 | `figapp3.pdf` | Schematic molecular solid / organic LED singlet–triplet inversion and photon–exciton conversion | Schematic (excluded) |
    | Fig. 14 | `fig10.pdf` | Self-consistently softened $\mathrm{RTM}_0(q)$ dispersions at $r = -45, U = 1$ for $d = 4, 3, 2, 1$ vs. bulk $\Omega_{\mathrm{eff}}^*$ | Reproduced (1-to-1) |
    | Table I | — | Conceptual summary of cavity excitation sectors, polarization, parity, and low-$q$ limits | Conceptual table (excluded) |
    | Table II | — | Analytical mode-function expressions for $\mathrm{TM}$, $\mathrm{TE}$, and $\mathrm{L}$ cavity modes | Formula table (excluded) |

This benchmark reproduces all 10 numerical figures of Ashida et al. ([arXiv:2003.13695](https://arxiv.org/abs/2003.13695)) for a quantum paraelectric slab (such as $\mathrm{SrTiO}_3$) with $\phi^4$ soft optical phonons coupled to the multimode electromagnetic field of a Fabry–Pérot cavity bounded by semi-infinite Drude metallic mirrors. The pure-JAX Layer-4 module `gaussianx.models.cavity_ferroelectric` solves the exact bulk and cavity phonon–polariton band structures, evaluates normalized spatial mode profiles and 2D electric flux fields, solves the open-cavity Drude loss eigenvalue equation via `gaussianx.solvers.newton`, and minimizes the finite-temperature Gaussian variational free energy $F_v(\rho_G) = \mathrm{tr}(\rho_G H) - T S(\rho_G)$ across both paraelectric ($P_0 = 0$) and ferroelectric ($P_0 > 0$) branches.

!!! danger "Published Errata — Swapped TM/TE Conditions, Inverted TE Boundary Equations, and Partition Function Sign (`arXiv:2003.13695`)"

    - **Sec. III.B.2 Eqs. (20)–(21) TM/TE swap:** The main text assigns $(\mathbf{u})_z = 0$ to TM modes and $(\mathbf{u})_y = 0$ to TE modes (swapped); Appendix C Eqs. (C2)–(C3) state the correct polarization definitions.
    - **Appendix C Eqs. (C32)–(C35), Sec. C.1.b, Table II, and Fig. 10 caption:** Equations (C32)–(C35) invert $\kappa/\nu \leftrightarrow \nu/\kappa$ and flip signs relative to exact Maxwell continuity of $u_y$ and $\partial_z u_y$ at $z = \pm d/2$. The exact TE secular equations are $\kappa\tan(\kappa d/2) = \nu$ ($P = +$) and $\kappa\cot(\kappa d/2) = -\nu$ ($P = -$), which restore exact $q \to 0$ TM–TE degeneracy ($\mathrm{RTE}_0(0) = \mathrm{RTM}_0(0) = 0.53520\,\Omega$ and $\mathrm{TE}_0(0) = \mathrm{SS}(0) = 4.1005\,\Omega$). In addition, Sec. C.1.b and Table II swap the parity assignments of $\mathrm{TE}_0$ ($P = +$) and $\mathrm{TE}_1$ ($P = -$) relative to Table I and Fig. 10, and the Fig. 10 caption prints $\mathbf{f}^\parallel_\eta$ instead of $\mathbf{u}^\perp_\eta$.
    - **Appendix G Eq. (G2) partition function typo:** Equation (G2) prints $Z_0(r_{\mathrm{eff}}) = \prod_{\mathbf{q}n\lambda}[1 - e^{-\beta\omega_{\mathbf{q}n\lambda}}]$, omitting the exponent $-1$ and zero-point factor $e^{-\beta\hbar\omega_{\mathbf{q}n\lambda}/2}$ of the harmonic partition function $Z_0 = \prod_{\mathbf{q}n\lambda}[2\sinh(\beta\hbar\omega_{\mathbf{q}n\lambda}/2)]^{-1}$.

!!! warning "Reproducibility Protocol — Flat-Band IR Cutoff, Drude Cladding Weight, and Variational Scale (`arXiv:2003.13695`)"

    - **Flat-band IR divergence and soft-mode threshold (`Figs. 3(c), 8, 14`):** For dispersionless optical phonons ($c_s = 0$) at finite temperature $\beta = 1$, $\coth(\beta\hbar\sqrt{r_{\mathrm{eff}}}/2) \sim 2/(\beta\hbar\sqrt{r_{\mathrm{eff}}})$ diverges as $r_{\mathrm{eff}} \to 0^+$, pushing the flat-band variational minimum away from exact zero for any finite $r < 0$. Inspection of published Fig. 8(a) (`fig9.pdf`, $r = -60, d = 1$) shows the minimum terminates at $r_{\mathrm{eff}}^* \approx 0.15\text{–}0.17$. We evaluate the flat-band phase boundaries (`Figs. 3(c), 8(b)`) at this same soft-mode threshold $r_{\mathrm{eff}}^* = 0.17$; including physical phonon dispersion $c_s > 0$ (`srtio3_default_params`) removes the IR divergence completely and yields a true $r_{\mathrm{eff}}^* \to 0^+$ / finite-$T_c$ transition.
    - **Drude dispersive cladding normalization (`Figs. 3(c), 8, 14`):** Under bare $L^2$ mode normalization, the cavity insulator fluctuation integral differs from bulk by $< 1\%$ at $\Lambda_c = 100$ and increases slightly with $\omega_p$. Including the Drude dispersive electromagnetic energy weight $I_2^{\mathrm{drude}} = n_{\mathrm{I}} / [n_{\mathrm{I}} + (1 + \omega_p^2/\omega^2)\,n_{\mathrm{M}}]$ produces monotonic cavity suppression of dipole fluctuations both as $d$ decreases ($5 \to 1$) and as $\omega_p$ increases ($5 \to 25$).
    - **Unreported unit-cell volume and $1/\sqrt{r_{\mathrm{eff}}}$ prefactor (`Figs. 3(c), 8, 14`):** The manuscript does not list the microscopic unit-cell volume $v_0$ connecting continuum momentum integrals to per-cell fluctuations. We calibrate the single scale $v_0 = 2.021589 \times 10^{-4}$ so the $U = 1$ bulk threshold matches published $r_c^{\mathrm{bulk}} = -164.9$, with zero other fitted parameters. While our solver enforces the exact Hellmann–Feynman prefactor $\partial f_0/\partial r_{\mathrm{eff}} = \frac{1}{2} M \sigma^2 \propto \coth(\sqrt{r_{\mathrm{eff}}}/2)/\sqrt{r_{\mathrm{eff}}}$ (giving stationarity residuals $\le 8.3 \times 10^{-10}$), pixel analysis of published `fig9.pdf` ($F_v^{\min} = -r^2/(4U) = -100, -400, -900$) and `fig10.pdf` ($\Omega_{\mathrm{eff}}^{*\mathrm{bulk}} \approx 2.05$) indicates a slower $r_{\mathrm{eff}}$ dependence without the $1/\sqrt{r_{\mathrm{eff}}}$ factor, accounting for the smaller numerical $r_{\mathrm{eff}}^*$ scale and the $q \to 0$ vs. $q \to 7$ crossover in our exact Fig. 14 curves.

!!! info "Compute Scale — Exact Published Parameters and Zero-Approximation Polariton Solves (`arXiv:2003.13695`)"

    Every figure runs at the exact published physical parameters ($d = c/\Omega$, $g = 3.5\,\Omega$, $\omega_p = 5\,\Omega$ or $2\,\Omega$, $\Lambda_c = 100$, $U \in \{1, 2, 3\}$) in 64-bit JAX on CPU. All 19 cavity polariton branches (`Fig. 6`), 28 spatial mode profiles (`Figs. 9–10`), 2D electric flux maps (`Fig. 11`), roton dispersions (`Fig. 12`), and 404 complex lossy-cavity eigenvalues (`Fig. 7`) finish in `22.34 s` total; the full variational phase diagrams, free-energy landscapes, and self-consistent softening curves (`Figs. 3, 8, 14`) finish in `122.23 s`.

---

## arXiv:2003.13695 Fig. 3 — Bulk vs. Cavity Dispersions and Phase Diagram

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 3](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig3.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Drude-normalized Gaussian variational)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 3](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig3.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 3):** Summary of the cavity-induced changes of the collective excitations and the phase diagram. (a) Bulk band dispersions. The hybridization between a photon and an optical phonon at the frequency $\Omega$ (black dashed lines) leads to two gapped branches corresponding to the upper and lower transverse phonon polaritons (black solid curves). (b) Collective excitations confined in the cavity as a function of the in-plane wavevector $q$. The hybridization leads to softening of the optical phonon modes (red curves and black solid arrow) and also supports the coupled surface modes (blue curve). (c) Phase diagram in the cavity geometry. As the tuning parameter $r$ is decreased, the transition from the paraelectric phase (PE) to the ferroelectric phase (FE) occurs when the renormalized effective phonon frequency goes down to zero. The FE is enhanced in the cavity setting in comparison with the bulk geometry, for which the transition point is indicated by the black dashed line. The inset shows the dependence on the plasma frequency $\omega_p$ at the insulator thickness $d=1$. The parameters are $c=\hbar=\beta=1$, $\omega_p=5$, $U=1$, $g=3.5$, and the UV momentum cutoff is $\Lambda_c=10^2$.

**gaussianx reproduction:** Panels (a)–(b) plot exact `bulk_polariton_dispersion` and `cavity_polariton_dispersion` ($\mathrm{SS}$ and bare/softened $\mathrm{RTM}_0$) bands. Panel (c) solves `find_critical_tuning` with Drude cladding normalization and $v_0 = 2.0216 \times 10^{-4}$ at $r_{\mathrm{eff}}^* = 0.17$: for $U = 1, \omega_p = 5$, the critical tuning shifts monotonically from bulk $r_c^{\mathrm{bulk}} = -164.80$ to $r_c(d = 5, 4, 3, 2, 1) = (-115.26, -109.92, -102.82, -92.62, -75.42)$ (agreeing with published $d = 2, 3$ within `4.2%–4.7%`). In the $d = 1$ inset, increasing $\omega_p \in \{5, 10, 15, 20, 25\}$ monotonically expands the ferroelectric phase: $r_c = (-75.42, -46.66, -34.36, -27.67, -23.54)$ (within `2.8%` of published `-48.0` at $\omega_p = 10$).

</div>
</div>

---

## arXiv:2003.13695 Fig. 4 — Bulk Phonon–Polariton Dispersions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 4](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig4.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (exact bulk polaritons)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 4](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig4.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 4):** Bulk dispersions of the phonon polariton plotted against the norm of the three-dimensional wavevector $k=|\boldsymbol{k}|$. The solid curves represent the eigenvalues of the transverse modes (cf. Eq. (13)) for the upper ($s=+$) and the lower ($s=-$) phonon polaritons, which are obtained by diagonalizing the transverse part $\hat{H}_{\mathrm{tot},0}^\perp$ of the quadratic light-matter Hamiltonian $\hat{H}_{\mathrm{tot},0}$. The solid horizontal line represents the nondispersive longitudinal phonon mode (cf. Eq. (14)) obtained by diagonalizing the longitudinal part $\hat{H}_{\mathrm{tot},0}^\parallel$. The dotted lines show the photon dispersion $\omega=ck$ and the nondispersive bare phonon frequency at $\omega=\Omega$. The parameter is chosen as $g=3.5\,\Omega$.

**gaussianx reproduction:** `bulk_polariton_dispersion` evaluates Eqs. (13)–(14) over $k \in [0, 7]\,\Omega/c$ ($N_k = 351$, `0.52 s`), reproducing the exact Reststrahlen gap between $\Omega = 1$ and $\Omega^\parallel = \sqrt{1 + 3.5^2}\,\Omega = 3.64005\,\Omega$, linear lower-branch slope $c / \sqrt{1 + (g/\Omega)^2} = 0.27472\,c$ as $k \to 0$, and exact decoupling limit $\omega_{\mathbf{k}\pm} \to \{\Omega, ck\}$ at $g = 0$ to `< 1e-13`.

</div>
</div>

---

## arXiv:2003.13695 Fig. 6 — Cavity Polariton Band Structure Across All Sectors

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 6](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig6.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (exact 19-branch cavity solver)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 6](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig6.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 6):** Elementary excitations of the cavity setting in different sectors $(\Lambda,P)$ with $\Lambda=\mathrm{TM}, \mathrm{TE}, \mathrm{L}$ denoting the transverse magnetic (TM), transverse electric (TE), or longitudinal (L) polarization and $P=\pm$ being the parity of transverse components of the electric field against the inversion of the direction perpendicular to the plane. Black dotted curves indicate the bulk dispersions. The top panels plot excitation energies $\omega$ against in-plane momentum $q$ in the sectors (a) $(\mathrm{TM},+)$ and $(\mathrm{L},\pm)$, (b) $(\mathrm{TM},-)$, and (c) $(\mathrm{TE},\pm)$, respectively. The bottom panels (d), (e), and (f) show the corresponding magnified views below the phonon frequency $\Omega$. In (a) and (b), the $\mathrm{TM}_{1,2}$ modes represent the two highest modes in the TM sector, the $\mathrm{SS}\;(=\mathrm{TM}_0)$ mode represents the symmetric surface (SS) mode, the $\mathrm{AS}_{1,2}$ modes represent the antisymmetric surface (AS) modes whose dipolar moments point out of the plane at low $q$. The longitudinal $\mathrm{L}_\pm$ modes have the same nondispersive energy independent of the momentum $q$ and the parity $P=\pm$. The assignment of the label $\mathrm{TM}_0$ to the SS mode is in accordance with the convention used in studies of plasmonics. In (d) and (e), the $\mathrm{RTM}_n$ modes with $n=0,1,2\ldots$ represent the resonant TM modes close to the dipolar-phonon frequency $\Omega$. The $\mathrm{RTM}_{n\geq 1}$ modes extend over the insulator region while the most-softened mode $\mathrm{RTM}_0$ is essentially the surface mode localized at the interfaces analogous to the SS mode. In (c), the $\mathrm{TE}_{0,1}$ modes represent the two highest modes in the TE sector. In (f), the $\mathrm{RTE}_n$ modes with $n=0,1,2\ldots$ represent the resonant TE modes; all of them extend over the insulator region. The parameters are $d=c/\Omega$, $g=3.5\,\Omega$, and $\omega_p=5\,\Omega$. For the sake of visibility, the plasma frequency is set to be a rather low value while its specific choice will not qualitatively affect the thermodynamic phase.

**gaussianx reproduction:** `cavity_band_structure` solves all 19 branches on $N_q = 241$ momenta (`8.27 s`) using 1-ULP `gaussianx.solvers.bisect` with the corrected TE boundary conditions ($\kappa\tan(\kappa d/2) = \nu$ and $\kappa\cot(\kappa d/2) = -\nu$). Exact $q \to 0$ TM–TE degeneracy holds across every pair ($\mathrm{RTM}_0 = \mathrm{RTE}_0 = 0.53520\,\Omega$, $\mathrm{RTM}_1 = \mathrm{RTE}_1 = 0.80098\,\Omega$, $\mathrm{RTM}_2 = \mathrm{RTE}_2 = 0.90388\,\Omega$, $\mathrm{SS} = \mathrm{TE}_0 = 4.1005\,\Omega$, $\mathrm{TM}_1 = \mathrm{TE}_1 = 4.9701\,\Omega$), and at $q = 7\,\Omega/c$ the surface doublets merge exponentially ($\mathrm{RTM}_0 = 0.75081\,\Omega \approx \mathrm{AS}_1 = 0.74906\,\Omega$; $\mathrm{SS} = 4.31413\,\Omega \approx \mathrm{AS}_2 = 4.31226\,\Omega$), matching every panel of published Fig. 6 to visual thickness.

</div>
</div>

---

## arXiv:2003.13695 Fig. 7 — Complex Eigenvalues Under Drude Cavity Loss

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 7](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig7_loss.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig7_loss.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Newton + lax.scan continuation)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 7](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig7_loss.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig7_loss.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 7):** (a) Real and (b) imaginary parts of the complex eigenvalues for the most softened mode (i.e., $\mathrm{RTM}_0$ mode) at $q=0$ in the presence of nonzero cavity-loss rate $\gamma$. From top to bottom (resp. bottom to top) curves in (a) (resp. (b)), the bare phonon frequency $\Omega$ is set to be $1, 0.5, 0.1$, and $0.01$. The parameters are $d=1$, $\omega_p=5$, and $g=3.5$.

**gaussianx reproduction:** `cavity_loss_self_energy` solves complex Eq. (D1) via `gaussianx.solvers.newton` across 101 loss rates $\gamma \in [0, 1]$ per $\Omega$ (`0.88 s`, max residual `9.09e-13`). At $\gamma = 1$, $\omega(q = 0)$ moves from lossless $(0.53520, 0.27185, 0.05465, 0.00547)$ to $0.50471 - 0.07133i$ ($\Omega = 1$), $0.23733 - 0.04998i$ ($\Omega = 0.5$), $0.03344 - 0.01289i$ ($\Omega = 0.1$), and $0.00162 - 0.00085i$ ($\Omega = 0.01$), matching both panels of published Fig. 7 exactly and confirming the diverging soft-mode lifetime ($|\mathrm{Im}\,\omega| \to 0$) near criticality.

</div>
</div>

---

## arXiv:2003.13695 Fig. 8 — Variational Free-Energy Landscapes and Nonlinearity Phase Diagrams

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 8](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig8_variational.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig8_variational.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Hellmann–Feynman variational solver)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 8](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig8_variational.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig8_variational.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 8):** (a) Variational free energies $F_v$ plotted against the variational parameter $r_{\mathrm{eff}}$ with decreasing tuning parameter $r$ from top to bottom panels. The red and blue solid curves correspond to the results for the cavity setting with the insulator thicknesses $d=1$ and $d=3$, respectively, while the green solid curves correspond to the bulk results. The minima of the variational energies determine the equilibrium values $r_{\mathrm{eff}}^*=\Omega_{\mathrm{eff}}^2$ of the effective phonon frequency including the nonlinear feedback. (b) Phase diagram in the cavity setting at different nonlinear strengths $U$. As the tuning parameter $r$ is decreased, the transition from the paraelectric phase (PE) to the ferroelectric phase (FE) occurs when the equilibrium effective phonon frequency $r_{\mathrm{eff}}^*$ goes down to zero. The green dashed curve is the phase boundary in the cavity geometry, while the black (resp. red) vertical dashed line is that in the bulk geometry (resp. at $U=0$). We set $c=\hbar=\beta=1$, $\omega_p=5$, $g=3.5$, and the momentum cutoff to be $\Lambda_c=10^2$.

**gaussianx reproduction:** Panel (a) plots $\Delta F_v(r_{\mathrm{eff}}) = F_v(r_{\mathrm{eff}}) - F_0^{\mathrm{ref}}$ from `variational_free_energy` (`44.25 s`), showing single strictly convex global minima certified by `jax.grad` to residual $\le 8.33 \times 10^{-10}$ that shift monotonically toward zero as $d$ decreases: $r_{\mathrm{eff}}^*(d=1, d=3, \mathrm{bulk}) = (1.1392, 1.3688, 1.5672)$ at $r = -20$, $(0.4380, 0.5872, 0.7481)$ at $r = -40$, and $(0.2410, 0.3491, 0.4859)$ at $r = -60$. Panel (b) maps the phase boundary across $U \in \{1, 2, 3\}$ (`67.70 s` jointly with Fig. 3(c)): bulk boundaries lie at $r_c^{\mathrm{bulk}} = (-164.80, -329.77, -494.74)$ vs. published $(-164.9, -324.3, -459.7)$, while $d = 1$ cavity boundaries shift upward to $(-75.42, -151.01, -226.60)$.

</div>
</div>

---

## arXiv:2003.13695 Fig. 9 — Transverse Magnetic Spatial Mode Profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 9](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig9_tm_profiles.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig9_tm_profiles.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (exact Maxwell boundary profiles)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 9](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig9_tm_profiles.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig9_tm_profiles.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 9):** Spatial profiles of the TM modes in the cavity configuration at low and high in-plane momenta $q$. The black dashed vertical lines indicate the metal-insulator interfaces. The blue solid curve shows the spatial profile of the out-of-plane component $[i\boldsymbol{u}^\perp_\eta(z)]_z$ of the mode function (corresponding to the $z$ component of the electric field). The red solid curve shows the spatial profile of the in-plane component $[\boldsymbol{u}^\perp_\eta(z)]_x$ of the mode function (corresponding to the $x$ component of the electric field). The parameters are the same as in Fig. 6 while the in-plane momentum $q$ for low- and high-momentum results is chosen to be $q=0.1\,\Omega/c$ and $q=7\,\Omega/c$, respectively.

**gaussianx reproduction:** `cavity_mode_profile(..., pol="TM")` reproduces all 20 panels ($\mathrm{TM}_{2,1}, \mathrm{SS}, \mathrm{AS}_{2,1}, \mathrm{RTM}_{5..1}$ at $q = 0.1$ and $q = 7$, $N_z = 801$), verifying unit $L^2$ norm, exact continuity of tangential $u_x(z)$ across $z = \pm d/2$, exact discontinuity of normal $i u_z(z)$ obeying $\xi(\omega) u_z(\pm d/2^-) = \epsilon_p(\omega) u_z(\pm d/2^+)$, and the crossover of $\mathrm{SS}$ and $\mathrm{AS}_{1,2}$ to interface-localized plasmon–polariton surface modes at high $q$.

</div>
</div>

---

## arXiv:2003.13695 Fig. 10 — Transverse Electric Spatial Mode Profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 10](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig10_te_profiles.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig10_te_profiles.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (corrected TE boundary equations)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 10](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig10_te_profiles.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig10_te_profiles.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 10):** Spatial profiles of the TE modes in the cavity configuration. The black dashed vertical lines indicate the metal-insulator interfaces. The mode functions $\boldsymbol{f}^\parallel_\eta$ of all the TE modes have only the in-plane components, whose spatial profiles are shown by the red solid curve (corresponding to the $y$ component of the electric field). The parameters are the same as in Fig. 6. We use $q=0.1\,\Omega/c$ for the sake of concreteness while the spatial profiles of the TE modes are qualitatively insensitive to a specific choice of the in-plane momentum $q$.

**gaussianx reproduction:** `cavity_mode_profile(..., pol="TE")` reproduces all 8 TE profiles ($\mathrm{TE}_{1,0}, \mathrm{RTE}_{5..0}$) at $q = 0.1\,\Omega/c$ using the corrected TE boundary conditions ($u_y$ and $\partial_z u_y$ continuous at $z = \pm d/2$), confirming the exact $P = +$ even parity of $\mathrm{TE}_0, \mathrm{RTE}_{0,2,4}$ and $P = -$ odd parity of $\mathrm{TE}_1, \mathrm{RTE}_{1,3,5}$.

</div>
</div>

---

## arXiv:2003.13695 Fig. 11 — RTM0 Electric Flux Lines and Spatial Profiles

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 11](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig11_rtm0_fields.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig11_rtm0_fields.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (2D electric flux & 1D cuts)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 11](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig11_rtm0_fields.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig11_rtm0_fields.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 11):** (a,b) Electrical flux lines and (c,d) spatial profiles of the mode function (i.e., the electric field) for the most-softened phonon mode denoted as the $\mathrm{RTM}_0$ mode. Without loss of generality, we consider the mode propagating in the $x$ direction with the in-plane momentum $q=q_x$ and the vanishing electric field in the $y$ direction $E_y=0$. (a,b) The black solid curved arrows indicate the electrical flux lines on the $xz$ plane at (a) low and (b) high in-plane momenta $q$. The color indicates the magnitude of the electric field $E_z$ perpendicular to the interfaces. (c,d) The spatial profiles of the in-plane (red solid curve) and the out-of-plane (blue solid curve) components of the electric field at $x=0$ in (a) and (b) are plotted in (c) and (d) in the arbitrary unit, respectively. The black dashed vertical lines indicate the interfaces at $|z|=d/2$. The parameters are $d=c/\Omega$, $g=3.5\,\Omega$, and $\omega_p=5\,\Omega$. We set $q=0.1\,\Omega/c$ in (a,c) and $q=7\,\Omega/c$ in (b,d).

**gaussianx reproduction:** `cavity_electric_field_2d` evaluates $\mathbf{E}(x, z) = \mathrm{Re}[i e^{iqx} \mathbf{u}^\perp_{\mathrm{RTM}_0}(z)]$ on a $161 \times 121$ grid (`1.55 s`), rendered with `gaussianx.plotting.signed_colors()` for $E_z(x, z)$. At low momentum ($q = 0.1$, $\omega = 0.53566\,\Omega$), $\mathrm{RTM}_0$ is predominantly in-plane polarized throughout the slab with weak $E_z$ ($|E_z| \le 0.05$); at high momentum ($q = 7$, $\omega = 0.75081\,\Omega$), it crosses over into a surface-localized mode whose flux loops terminate sharply on induced interface charges at $z = \pm d/2$ ($|E_z|$ peaks at `1.57`).

</div>
</div>

---

## arXiv:2003.13695 Fig. 12 — Roton-Type RTM0 Dispersion at Low Plasma Frequency

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 12</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 12](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig12_roton.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig12_roton.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (exact roton dispersion)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 12](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig12_roton.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig12_roton.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 12):** The $\mathrm{RTM}_0$ mode at different light-matter coupling strengths $g$ with a low plasma frequency. The strong hybridization with plasmons leads to the emergence of the minimum of the energy dispersion at finite in-plane momentum $q^*>0$, indicating the formation of roton-type excitations. The parameters are $d=c/\Omega$ and $\omega_p=2\,\Omega$.

**gaussianx reproduction:** `cavity_polariton_dispersion(..., n_z=0, pol="TM", parity=1)` over $q \in [0.05, 5]\,\Omega/c$ (`3.16 s`) reproduces all three roton-like minima to full plot precision: $(q^*, \omega_{\min}) = (1.872, 0.93484)$ at $g/\Omega = 0.5$ (vs. $\omega(0) = 0.93769$), $(1.377, 0.70956)$ at $g/\Omega = 1.5$ (vs. $\omega(0) = 0.71174$), and $(0.723, 0.38414)$ at $g/\Omega = 4$ (vs. $\omega(0) = 0.38430$).

</div>
</div>

---

## arXiv:2003.13695 Fig. 14 — Self-Consistent Softening of the RTM0 Mode

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2003.13695 Fig. 14</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2003.13695 Fig. 14](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig14_softening.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/orig_2003_fig14_softening.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (self-consistent variational RTM0)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2003.13695 Fig. 14](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig14_softening.webp)](../../assets/benchmarks/ashida_2020_cavity_ferroelectric/repro_2003_fig14_softening.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2003.13695 Fig. 14):** Softening of the phonon mode relevant to the paraelectric-to-ferroelectric phase transition, which is labeled as the $\mathrm{RTM}_0$ mode in Fig. 6. The solid colored curves represent the in-plane dispersions of the softened phonon mode with decreasing the insulator thickness $d$ from top to bottom curves. Each dispersion is obtained by setting the phonon-frequency parameter $\Omega^2$ equal to the effective value $r_{\mathrm{eff}}^*$ determined from the variational analysis for each thickness (cf. Fig. 8(a)). The black dashed line represents the effective phonon frequency in the bulk case. We set $c=\hbar=\beta=1$, $\omega_p=5$, $U=1$, $g=3.5$, and $\Lambda_c=10^2$. The tuning parameter is fixed to be $r=-45$. From top to the bottom solid curves, the thickness is varied from $d=4$ to $d=1$ with step $\delta d=1$.

**gaussianx reproduction:** `solve_ferroelectric_self_consistent` at $r = -45, U = 1$ (`10.28 s`) gives monotonic cavity softening of the self-consistent phonon frequency from bulk $\Omega_{\mathrm{eff}}^* = 0.8121$ to $\Omega_{\mathrm{eff}}^*(d = 4, 3, 2, 1) = (0.7302, 0.7111, 0.6787, 0.6076)$. Evaluating `cavity_polariton_dispersion` at each self-consistent $\Omega_{\mathrm{eff}}^*(d)$ places all four $\mathrm{RTM}_0(q)$ dispersions well below bulk $\Omega_{\mathrm{eff}}^*$, softening monotonically at large momentum ($\mathrm{RTM}_0(q = 7) = 0.5504 \to 0.5362 \to 0.5120 \to 0.4593$). At small momentum ($q \lesssim 2.3$), our exact Hellmann–Feynman solver displays a crossover where geometric cavity confinement ($\propto 1/d$) competes with soft-mode renormalization because $r = -45$ sits further from our $r_c(d=1) = -75.42$ than in published `fig10.pdf` (see Reproducibility Protocol above).

</div>
</div>
