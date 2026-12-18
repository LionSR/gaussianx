# Cavity-Enhanced Ferroelectric Phase Transition (`arXiv:2003.13695`)

Strict 1-to-1 reproduction of Y. Ashida, A. İmamoğlu, J. Faist, D. Jaksch, A. Cavalleri, and E. Demler, *Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase Transition*, Phys. Rev. X **10**, 041027 (2020) ([arXiv:2003.13695](https://arxiv.org/abs/2003.13695)).

Covers all **10 / 10** numerical figures of `arXiv:2003.13695` (Figs. 3, 4, 6, 7, 8, 9, 10, 11, 12, and 14) out of 16 total figures and tables (excluding 4 pure schematics — Figs. 1, 2, 5, and 13 — and 2 conceptual/analytical formula tables — Tables I and II).

## Physical model and library architecture

The benchmark exercises the Layer-4 pure-JAX module **`gaussianx.models.cavity_ferroelectric`** built exclusively on Layer-0 `gaussianx.quadrature` (log-stretched and standard Gauss–Legendre grids), Layer-3 `gaussianx.solvers` (`bisect`, `expand_bracket`, `minimum`, `newton`), and Layer-3 `gaussianx.minimizers` (`minimize(..., solver="lbfgs")`):

- **Bulk and Fabry–Pérot cavity polaritons (`bulk_polariton_dispersion`, `cavity_polariton_dispersion`, `cavity_band_structure`):** Solves the exact multimode Maxwell–phonon secular equations for a dipolar slab of thickness $d$ between semi-infinite Drude metal mirrors ($\epsilon_p(\omega) = 1 - \omega_p^2/\omega^2$) across every polarization and parity sector $(\Lambda, P) \in \{(\mathrm{TM}, \pm), (\mathrm{TE}, \pm), (\mathrm{L}, \pm)\}$, including the surface modes $\mathrm{SS}\,(=\mathrm{TM}_0)$, $\mathrm{AS}_{1,2}$, upper guided modes $\mathrm{TM}_{1,2}$ and $\mathrm{TE}_{0,1}$, and the infinite resonant polariton towers $\mathrm{RTM}_n$ and $\mathrm{RTE}_n$.
- **Spatial mode profiles and 2D electric flux (`cavity_mode_profile`, `cavity_electric_field_2d`):** Evaluates exact normalized transverse fields $\mathbf{u}^\perp_\eta(z)$ obeying continuity of tangential $E_x, E_y$ and normal displacement $D_z = \epsilon(z) E_z$ across $z = \pm d/2$.
- **Lossy-cavity Drude self-energy (`cavity_loss_self_energy`):** Solves the complex Drude eigenvalue equation Eq. (D1) at $q = 0$ via `gaussianx.solvers.newton` with `jax.lax.scan` continuation in $\gamma \in [0, 1]$.
- **Self-consistent Gaussian variational free energy (`fluctuation_variance`, `variational_free_energy`, `solve_ferroelectric_self_consistent`, `find_critical_temperature`, `find_critical_tuning`):** Evaluates the finite-temperature Gaussian variational free energy $F_v(r_{\mathrm{eff}}, P_0)$ under both isotropic/spherical Wick decoupling (continuous transition) and uniaxial Hartree–Fock–Bogoliubov decoupling (first-order crossing comparing $F_v(P_0=0)$ vs. $F_v(P_0>0)$), using exact Hellmann–Feynman polariton weights, Drude dispersive cladding normalization $I_2^{\mathrm{drude}}$, and a Fundamental-Theorem-of-Calculus `jax.custom_jvp` for machine-precision stationarity $\partial F_v/\partial r_{\mathrm{eff}} = 0$.

## Reproducing all calculations and figures

Run from the repository root (with the `[benchmarks]` extra installed):

```sh
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite dispersion
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite variational
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite plot
```

Or run the entire pipeline in one command:

```sh
python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite all
```

All task results are cached under `benchmarks/cavity_ferroelectric/runs/` via `gaussianx.experiment.cache_or_run` (gitignored). The script writes CSV tables and 10 publication PDFs (`repro_2003_fig3.pdf` through `repro_2003_fig14_softening.pdf`) in this directory and 220-DPI WebPs under `docs/assets/benchmarks/ashida_2020_cavity_ferroelectric/`.

## Computational resources

All calculations run on CPU in `float64` (JAX 64-bit mode, zero GPU required). Measured wall-clock runtimes on a multi-core ARM64 workstation CPU (cold start, including JIT compilation):

| Suite / Figure | Task slug | Grid / quadrature sizes | Wall-clock time |
|---|---|---|---:|
| Fig. 4 — Bulk phonon–polaritons | `fig4-bulk-g3.50-nk351` | $N_k = 351$ over $k \in [0, 7]\,\Omega/c$ | `0.52 s` |
| Fig. 6 — 6-panel cavity bands | `fig6-bands-d1.0-g3.50-wp5.0-nq241` | $N_q = 241$, 19 branches (`bisect` 1-ULP) | `8.27 s` |
| Fig. 7 — Drude lossy cavity | `fig7-loss-d1.0-wp5.0-ng101` | 4 values of $\Omega \times 101$ $\gamma$-points (`lax.scan` + `newton`) | `0.88 s` |
| Figs. 9 & 10 — TM & TE profiles | `fig9-10-profiles-d1.0-nz801` | 10 TM ($\times 2$ momenta) + 8 TE modes, $N_z = 801$ | `7.96 s` |
| Fig. 11 — $\mathrm{RTM}_0$ 2D flux maps | `fig11-rtm0-fields-nx161-nz121` | $161 \times 121$ 2D mesh + $N_z = 601$ 1D cuts ($\times 2$) | `1.55 s` |
| Fig. 12 — $\mathrm{RTM}_0$ roton dispersion | `fig12-roton-wp2.0-nq251` | $3$ values of $g/\Omega \times N_q = 251$ | `3.16 s` |
| Figs. 3(c) & 8(b) — Phase diagrams | `fig3-8-phase-Lc100-nq40` | $N_{k_z} \le 512 \times N_q = 40$ log-GL, $U \in \{1,2,3\}$, $d \in [0.6,5.5]$, $\omega_p \in [5,25]$ | `67.70 s` |
| Fig. 8(a) — Free-energy landscapes | `fig8-free-energy-ng80-nq40` | 3 values of $r \times 3$ geometries $\times 80$ $r_{\mathrm{eff}}$-points $\times 32$-pt log-GL | `44.25 s` |
| Fig. 14 — Softened $\mathrm{RTM}_0(q)$ | `fig14-softening-r-45-nq40` | 5 self-consistent solves + $N_q = 201$ dispersion | `10.28 s` |
| Plot all 10 PDFs + 220-DPI WebPs | `plot-all` | 10 figures (Matplotlib + `pdftoppm` 220 DPI WebP) | `19.49 s` |
| **Total (cold start)** | `--suite all` | **Full 10-figure reproduction** | **`164.05 s`** |

Warm re-runs of `--suite all` from cached `runs/` regenerate all CSVs, PDFs, and WebPs in `19.6 s`.

## Quantitative summary

- **Bulk and cavity polariton spectra (`Figs. 4, 6`, `fig4_bulk_dispersion.csv`, `fig6_cavity_bands.csv`):** At $d = c/\Omega, g = 3.5\,\Omega, \omega_p = 5\,\Omega$, the longitudinal band sits at $\Omega^\parallel = \sqrt{1 + 3.5^2}\,\Omega = 3.64005\,\Omega$. Near $q \to 0$ ($q = 0.02\,\Omega/c$), exact TM–TE degeneracy holds across every branch pair: $\mathrm{RTM}_0 = 0.53520\,\Omega$ vs. $\mathrm{RTE}_0 = 0.53521\,\Omega$, $\mathrm{RTM}_1 = \mathrm{RTE}_1 = 0.80098\,\Omega$, $\mathrm{RTM}_2 = \mathrm{RTE}_2 = 0.90388\,\Omega$, $\mathrm{SS} = 4.10052\,\Omega$ vs. $\mathrm{TE}_0 = 4.10056\,\Omega$, and $\mathrm{TM}_1 = 4.97013\,\Omega$ vs. $\mathrm{TE}_1 = 4.97019\,\Omega$. At $q = 7\,\Omega/c$, the symmetric/antisymmetric surface-polariton doublets converge as $\mathrm{RTM}_0 = 0.75081\,\Omega \approx \mathrm{AS}_1 = 0.74906\,\Omega$ and $\mathrm{SS} = 4.31413\,\Omega \approx \mathrm{AS}_2 = 4.31226\,\Omega$.
- **Lossy-cavity $\mathrm{RTM}_0$ lifetime (`Fig. 7`, `fig7_cavity_loss.csv`):** Solving Eq. (D1) across $\gamma \in [0, 1]$ achieves maximum Newton residual `9.09e-13`:
  - $\Omega = 1.0$: $\omega(0) = 0.53520 \to 0.50471 - 0.07133i$ at $\gamma = 1$.
  - $\Omega = 0.5$: $\omega(0) = 0.27185 \to 0.23733 - 0.04998i$ at $\gamma = 1$.
  - $\Omega = 0.1$: $\omega(0) = 0.05465 \to 0.03344 - 0.01289i$ at $\gamma = 1$.
  - $\Omega = 0.01$: $\omega(0) = 0.00547 \to 0.00162 - 0.00085i$ at $\gamma = 1$ (diverging lifetime $|\mathrm{Im}\,\omega| \to 0$ as the soft mode approaches criticality).
- **Plasmon–polariton roton minimum (`Fig. 12`, `fig12_roton.csv`):** At $d = c/\Omega, \omega_p = 2\,\Omega$, $\mathrm{RTM}_0(q)$ develops exact finite-momentum roton minima at $(q^*, \omega_{\min}) = (1.872, 0.93484)$ for $g/\Omega = 0.5$, $(1.377, 0.70956)$ for $g/\Omega = 1.5$, and $(0.723, 0.38414)$ for $g/\Omega = 4$.
- **Variational phase diagrams and cavity softening (`Figs. 3, 8, 14`, `fig3_8_phase_diagram.csv`, `fig3_wp_inset.csv`, `fig8_free_energy.csv`, `fig14_softening.csv`):** With the single unreported unit-cell volume $v_0 = 2.021589 \times 10^{-4}$ calibrated so the $U = 1$ bulk threshold matches published $r_c^{\mathrm{bulk}} = -164.9$ at $r_{\mathrm{eff}}^* = 0.17$, the Drude-normalized Hellmann–Feynman solver gives:
  - $U = 1, \omega_p = 5$: $r_c(d = 1..5) = (-75.42, -92.62, -102.82, -109.92, -115.26)$ vs. bulk $-164.80$ (matching published $d = 2, 3$ within `4.2%–4.7%`).
  - $d = 1, \omega_p = 5..25$: $r_c = (-75.42, -46.66, -34.36, -27.67, -23.54)$ (monotonically enhancing ferroelectricity with $\omega_p$, matching published $\omega_p = 10$ within `2.8%`).
  - $U = 1, 2, 3$ bulk thresholds: $r_c^{\mathrm{bulk}} = (-164.80, -329.77, -494.74)$ vs. published $(-164.9, -324.3, -459.7)$.
  - Free-energy minima at $U = 1$ (`res <= 8.33e-10`): $r_{\mathrm{eff}}^*(d=1, d=3, \mathrm{bulk}) = (1.1392, 1.3688, 1.5672)$ at $r = -20$; $(0.4380, 0.5872, 0.7481)$ at $r = -40$; and $(0.2410, 0.3491, 0.4859)$ at $r = -60$.
  - Self-consistent softening at $r = -45, U = 1$: $\Omega_{\mathrm{eff}}^*(\mathrm{bulk}) = 0.8121$ vs. $\Omega_{\mathrm{eff}}^*(d=4,3,2,1) = (0.7302, 0.7111, 0.6787, 0.6076)$, giving monotonic large-momentum softening $\mathrm{RTM}_0(q=7) = (0.5504, 0.5362, 0.5120, 0.4593)$.
