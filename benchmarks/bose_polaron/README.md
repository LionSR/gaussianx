# Continuum LLP Bose Polaron, Efimov Clusters & Beyond-Bogoliubov Phase Diagram

Reproduces continuum Lee–Low–Pines (LLP) Bose polaron and Efimov benchmarks from **Christianen, Cirac & Schmidt**:
1. *From Efimov physics to the Bose polaron using Gaussian states*, Phys. Rev. A **105**, 053302 (2022), [arXiv:2108.03175](https://arxiv.org/abs/2108.03175) (Table I and Figs. 2, 3, 4, 6, 7, 8, 9).
2. *Phase diagram for strong-coupling Bose polarons*, SciPost Phys. **16**, 067 (2024), [arXiv:2306.09075](https://arxiv.org/abs/2306.09075) (Figs. 1–8 finite-range $V_{IB}+V_{BB}$ beyond-Bogoliubov CS/GS/DE comparison, Sec. 6 Figs. 9–12 analytical Landau model, and the `paper_coverage.md §5` zero-density tangent-space equivalence proof).

- **Efimov thresholds & vacuum clusters (`2108.03175`):** Matches all 6 atomic species of Table I to `0.07%–0.70%` and reproduces cooperative binding and impurity-recoil suppression (Figs. 2–4).
- **Polaron phase maps (`2108.03175`):** Reproduces Li–Cs and Li–Na breakdown curves $a^*\Lambda$ and $4.3\times\text{–}103\times$ cloud-excitation enhancements over mean field (Figs. 6–9).
- **Beyond-Bogoliubov & zero-density proof (`2306.09075`):** Reproduces the Landau critical endpoint $(0.837, -0.102)$ (documenting 3 published TeX typos), full finite-range CS/GS/DE curves (`n_grid=64, l_max=3`), and exact $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ tangent equivalence to `3.8e-14`.

[Efimov & clusters script](efimov_and_clusters.py) · [Polaron phase maps & cuts script](polaron_phase_maps.py) · [Beyond-Bogoliubov phase script](beyond_bogoliubov_phase.py) · [Full beyond-Bogoliubov CS/GS/DE script](bench_fig5_beyond_bogoliubov_full.py) · [Reusable library](../../src/gaussianx/models/bose_polaron/) · [Unit tests](../../test/variational/test_bose_polaron.py)

Figures: [Fig. 1 — Efimov & Clusters](fig1_efimov_and_clusters.pdf) · [Fig. 2 — Li–Cs Polaron Phase Map](fig2_polaron_phase_map.pdf) · [Fig. 3 — Cloud Cuts & Li–Na](fig3_polaron_cuts_and_lina.pdf) · [Fig. 4 — Beyond-Bogoliubov Phase Diagram](fig4_beyond_bogoliubov_phase.pdf) · [Fig. 5 — Full Beyond-Bogoliubov CS/GS/DE & Zero-Density Proof](fig5_beyond_bogoliubov_full.pdf)

## Run commands

From the `gaussianx` repository root (CPU, x64):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/efimov_and_clusters.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/polaron_phase_maps.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/beyond_bogoliubov_phase.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_bose_polaron.py -v
~~~

Both `efimov_and_clusters.py` and `polaron_phase_maps.py` accept `--plot-only` to re-render PDFs directly from saved CSVs in `< 2 s`.

## Reusable library primitives (`gaussianx.models.bose_polaron`)

All continuum physics and solvers live in pure JAX + NumPy inside [`src/gaussianx/models/bose_polaron/`](../../src/gaussianx/models/bose_polaron/) (zero SciPy or external solver dependencies):

- `SphericalMomentumGrid`: Gauss–Legendre, exponential log-mapped, and composite piecewise Gauss–Legendre radial grids on $[0, \Lambda]$ satisfying $\sum_i w_i = \Lambda$ to machine precision while resolving both IR healing-length ($k \sim 10^{-5}\Lambda$) and UV cutoff ($k \sim \Lambda$) scales.
- `SphericalBosePolaron`: spherical-wave block-diagonal Bogoliubov + quartic Lee–Low–Pines recoil Hamiltonian (`2108.03175` Eq. (5) & Apps. A–C) with exact `energy`, `energy_components`, AD-verified analytic `fields` ($\eta, \mathcal{E}^{(l)}, \Delta^{(l)}$), `mean_field_benchmark`, `excitation_number`, `cluster_radius`, and overflow-free `quasiparticle_residue` / `quasiparticle_residue_from_xi`.
- `efimov_trimer_threshold` & `efimov_trimer_energy`: exact 2-boson $L=0$ Faddeev / Skorniakov–Ter-Martirosian reduction (equivalent to linearizing the $n_0=0$ vacuum Gaussian EOM around $\phi=0, G=0, F=0$), supporting both exact $l_{\max}\to\infty$ Legendre Green's functions and finite-$l_{\max}$ tridiagonal continued fractions.
- `solve_vacuum_cluster` & `vacuum_cluster_critical_a`: fixed-$\langle\hat{N}\rangle$ projected semi-implicit imaginary-time evolution in the pure squeezing matrix $\xi^{(l)}$ with dynamically adjusted chemical potential $\mu_N$ and exact manifold retraction maintaining $\langle\hat{N}\rangle = N_{\mathrm{target}}$ and zero purity drift.
- `solve_bose_polaron` & `find_polaron_instability_a`: hybrid solver combining exact all-$l$ **Faddeev–Sylvester** linear inversion (exact rank-2 Woodbury in $l=0$ + tridiagonal Thomas elimination across $l=1\dots l_{\max}$, zero condition-number loss down to $k \sim 10^{-7}\Lambda$) with batched **Red–Black Gauss–Seidel iterated Bogoliubov** (condition-number-safe SVD symplectic diagonalization) for strongly correlated clouds ($\langle\hat{N}_{\mathrm{ex}}\rangle \sim 5\text{–}150$) up to the breakdown $a^*$.
- `LandauBosePolaron` & `gaussian_repulsion_mU`: beyond-Bogoliubov single-Gaussian-per-angular-momentum Landau model (`2306.09075` Sec. 6) with exact 4th-order Numerov two-body repulsive Gaussian bare coupling $U(a_B/L_U)$, landscape analyzer, vectorized first-order / instability boundary finder, and critical-endpoint locator.

### Cross-checks verified in [`test/variational/test_bose_polaron.py`](../../test/variational/test_bose_polaron.py)

- **Automatic differentiation:** `jax.grad(model.energy)` matches analytic `(2 eta, (2l+1) E_l, (2l+1) D_l)` to $\le 4\times 10^{-15}$ for both $n_0 = 0$ and finite $n_0, a_B > 0$.
- **Exact 3D plane-wave cross-check:** On a 12-mode octahedral spherical 3-design ($2$ radial shells $\times$ $6$ directions, exact for $l \le 1$), `SphericalBosePolaron.energy` agrees with `gaussianx`'s 3D `operator.BosePolaronRecoil.energy(BosonGaussian)` to $< 10^{-13}$, `quasiparticle_residue` agrees with `gaussian.overlap.amplitude` to $< 10^{-13}$, and `efimov_trimer_energy(..., l_max=1)` agrees with the exact $L=0$ 2-boson subspace of `vqs.exact_sector.truncated_boson_012_hamiltonian` to $< 10^{-12}$.

---

## Quantitative verification

### Fig. 1 — Efimov thresholds (`2108.03175` Table I) & vacuum cooperative binding (`2108` Figs. 2–4)

Data: [`fig1_efimov_table.csv`](fig1_efimov_table.csv), [`fig1_clusters.csv`](fig1_clusters.csv) · Figure: [`fig1_efimov_and_clusters.pdf`](fig1_efimov_and_clusters.pdf) · Wall time: `85.9 s`.

| Boson species ($^6$Li impurity) | $M/m$ | `gaussianx` $a_-\Lambda$ | `2108.03175` Table I | Rel. error | Fundamental bound $a_{c,\mathrm{lim}}\Lambda$ |
|:--|--:|--:|--:|--:|--:|
| $^{168}\mathrm{Er}$ | `0.03571` | `-5.197` | `-5.20` | `0.07%` | `-0.05610` |
| $^{133}\mathrm{Cs}$ | `0.04511` | `-5.685` | `-5.69` | `0.09%` | `-0.07086` |
| $^{87}\mathrm{Rb}$  | `0.06897` | `-6.904` | `-6.91` | `0.09%` | `-0.10833` |
| $^{41}\mathrm{K}$   | `0.14634` | `-11.115` | `-11.1` | `0.13%` | `-0.22987` |
| $^{23}\mathrm{Na}$  | `0.26087` | `-18.948` | `-19.0` | `0.28%` | `-0.40977` |
| $^{7}\mathrm{Li}$   | `0.85714` | `-134.057` | `-135` | `0.70%` | `-1.34640` |

For $^6$Li–$^{133}$Cs vacuum clusters ($n_0 = 0, a_B = 0$):
- **Binding threshold:** $a_c(\langle\hat{N}\rangle)\Lambda$ shifts monotonically from `-5.59` ($\langle\hat{N}\rangle = 0.1$, approaching $a_- = -5.685$) through `-4.22` ($\langle\hat{N}\rangle = 0.90$) and `-1.23` ($\langle\hat{N}\rangle = 11.6$) to `-0.528` ($\langle\hat{N}\rangle = 50$), matching `2108.03175` Fig. 2.
- **Spatial extent:** $R\Lambda$ shrinks from `2.42` ($a\Lambda=-6, \langle\hat{N}\rangle=0.1$) down to `1.38` ($\langle\hat{N}\rangle=50$), matching `2108.03175` Fig. 3.
- **Recoil suppression:** $E_{\mathrm{kin}}^{(\mathrm{imp})}/|E_{\mathrm{int}}|$ drops by more than a factor of 2 (from `0.81` at $\langle\hat{N}\rangle=0.5$ to `0.33` at $\langle\hat{N}\rangle=32$ for $a\Lambda=-8$) while $E_{\mathrm{kin}}^{(\mathrm{bos})}/|E_{\mathrm{int}}|$ stays nearly invariant around `0.10`, confirming impurity-recoil suppression as the driver of cooperative binding (`2108.03175` Fig. 4).

---

### Figs. 2 & 3 — Bose polaron phase maps, cloud excitations & Li–Na mass scaling (`2108.03175` Figs. 6–9)

Data: [`fig2_polaron_phase_map.csv`](fig2_polaron_phase_map.csv), [`fig3_polaron_cuts.csv`](fig3_polaron_cuts.csv) · Figures: [`fig2_polaron_phase_map.pdf`](fig2_polaron_phase_map.pdf), [`fig3_polaron_cuts_and_lina.pdf`](fig3_polaron_cuts_and_lina.pdf) · Wall time: `213.1 s` (both maps + 10 high-res Fig. 7 cuts + Li–Na map).

| System & $a_B\Lambda$ | $n_0^{-1/3}\Lambda$ | Breakdown $a^*\Lambda$ | $\langle\hat{N}_{\mathrm{ex}}\rangle_{\mathrm{GS}}(a^*)$ | $\langle\hat{N}_{\mathrm{ex}}\rangle_{\mathrm{MF}}(a^*)$ | Enhancement GS / MF |
|:--|--:|--:|--:|--:|--:|
| Li–Cs, `0.01` | `5`   | `-0.516` | `15.61`  | `0.77` | `20×` |
| Li–Cs, `0.01` | `10`  | `-0.909` | `29.62`  | `0.87` | `34×` |
| Li–Cs, `0.01` | `20`  | `-1.637` | `62.39`  | `1.01` | `62×` |
| Li–Cs, `0.01` | `50`  | `-3.584` | `127.29` | `1.24` | `103×` |
| Li–Cs, `0.01` | `100` | `-5.044` | `14.49`  | `0.87` | `17×` |
| Li–Cs, `0.1`  | `5`   | `-0.792` | `3.33`   | `0.48` | `7×` |
| Li–Cs, `0.1`  | `10`  | `-1.267` | `4.06`   | `0.48` | `8×` |
| Li–Cs, `0.1`  | `20`  | `-2.141` | `5.54`   | `0.52` | `11×` |
| Li–Cs, `0.1`  | `50`  | `-4.168` | `6.10`   | `0.52` | `12×` |
| Li–Cs, `0.1`  | `100` | `-5.334` | `1.29`   | `0.30` | `4.3×` |

- **Density limits (`2108.03175` Fig. 6):** At low density ($n_0^{-1/3}\Lambda = 400$), both Li–Cs curves converge to $a^*\Lambda = -5.675 \to a_-\Lambda = -5.685$; at high density ($n_0^{-1/3}\Lambda = 2$), $a^*\Lambda = -0.260$ ($a_B\Lambda=0.01$) and `-0.540` ($a_B\Lambda=0.1$).
- **Cloud vs. energy (`2108.03175` Figs. 7–8):** Energy shifts $(E_p - E_{\mathrm{MF}})/E_{\mathrm{MF}}$ remain `< 8%` right up to $a^*$ even while $Z \to 0$ and $\langle\hat{N}_{\mathrm{ex}}\rangle$ exceeds the coherent-state cloud by 1–2 orders of magnitude.
- **Li–Na mass scaling (`2108.03175` Fig. 9):** For Li–Na ($M/m = 6/23, a_B\Lambda = 0.1$), $a^*\Lambda$ shifts from `-1.433` ($n_0^{-1/3}\Lambda=5$) to `-18.845` ($n_0^{-1/3}\Lambda=1000$, approaching $a_-\Lambda = -18.95$).

---

### Fig. 4 — Beyond-Bogoliubov analytical Landau phase diagram (`2306.09075` Figs. 9–12)

Data: [`fig4_beyond_bogoliubov.csv`](fig4_beyond_bogoliubov.csv) · Figure: [`fig4_beyond_bogoliubov_phase.pdf`](fig4_beyond_bogoliubov_phase.pdf) · Wall time: `7.0 s`.

> [!NOTE]
> Dimensional verification of `2306.09075` Sec. 6 & App. C identified three typographical errors in the published TeX that must be corrected to recover the plotted figures: (i) $T_L^2 \to T_L$ in $Y_L = T_L - U_{10}$ and in the $3 S_1 (U'_{10} + U_{10} + T_L)\phi^2 \xi_1^2$ coefficient (dimension $[E L^{-8}]$), (ii) $\sigma_0^2$ belongs in the numerator of $U_{10}$ (printed in the denominator; verified against the exact 3D Gaussian integral), and (iii) the factor $S_0$ in Eq. (29) ($-S_0(T_0 + gV_0^2 + 2 U_{00}\phi^2)\xi_0\phi^2$), together with the exact two-body bare Gaussian repulsion coupling $U(a_B/L_U)$ and both $G_1$ contractions ($U'_{10} + U_{10}$).

- **Fig. 9 ($U = 0$, Li–Cs, $n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$):** $a_{\mathrm{eff},-}\sigma_g^{-1/2} = -12.586$; barrier maxima at $a_{\mathrm{eff}}\sigma_g^{-1/2} = -6, -7, -8$ sit at $(\phi\sqrt{S_0}, E\mu_r n_0^{-2/3}) = (0.525, +2.69)$, $(0.437, +0.49)$, $(0.346, -0.83)$, with breakdown near $-9$.
- **Fig. 10 ($L_U = 4.5\sqrt{\sigma_g}$):** Double-well first-order landscape at $a_B/L_U = 0.7$ ($a_{\mathrm{eff},-}(U) = -14.52$), critical inflection at $a_B/L_U = 0.9$ ($-16.40$), and smooth single-well crossover at $a_B/L_U = 1.1$ ($-21.31$).
- **Fig. 11 (Li–Cs, $n_0\sigma_g^{3/2} = 2.5\times 10^{-5}, L_U = 2\sqrt{\sigma_g}$):** First-order transition and polaronic instability lines terminate at the second-order critical endpoint $(a_B/L_U, \sqrt{\sigma_g} a_{\mathrm{eff}}^{-1}) = (0.837, -0.102)$ (matching `2306` Fig. 11's $\approx (0.85, -0.100)$), with the $a_{\mathrm{eff},-}(U)$ breakdown boundary crossing $-0.05$ at $a_B/L_U = 1.05$.
- **Fig. 12 ($n_0\sigma_g^{3/2} = 1.25\times 10^{-5}, L_U = 2\sqrt{\sigma_g}$):** Critical boundary $(a_B/L_U)_{\mathrm{crit}}$ decreases smoothly with impurity mass from `1.158` ($M/m = 0.020$) through `0.906` ($0.043$), `0.602` ($0.104$), and `0.285` ($0.311$) to `0.074` ($1.04$), matching `2306` Fig. 12.

---

### Fig. 5 — Full Finite-Range Beyond-Bogoliubov CS / GS / DE & Zero-Density Tangent Equivalence (`2306.09075` Figs. 1–8 & `paper_coverage.md §5`)

Data: [`fig5_beyond_bogoliubov_curves.csv`](fig5_beyond_bogoliubov_curves.csv), [`fig5_beyond_bogoliubov_profiles.csv`](fig5_beyond_bogoliubov_profiles.csv), [`fig5_zero_density_tangent.csv`](fig5_zero_density_tangent.csv) · Figure: [`fig5_beyond_bogoliubov_full.pdf`](fig5_beyond_bogoliubov_full.pdf) · Full resolution `n_grid=64, l_max=3` (CPU node, 215.75 s).

- **Finite-range `BeyondBogoliubovBosePolaron` (`V_IB + V_BB`):** Analytic fields match `jax.grad` to `<= 1.14e-13`. Reproduces the discontinuous first-order instability jump at $a_B n_0^{1/3} = 0.032$ ($a_B = 1.5$), smooth crossover at $a_B n_0^{1/3} = 0.058$ ($a_B = 2.7$) and equal mass ($M/m=1$, unitarity $E/E_n$: CS `-0.774`, GS `-0.785`, DE `-0.858`), quasiparticle residue $Z$, excess bosons $\Delta N$, and real-space bath density profiles $\rho(r)/n_0$.
- **Zero-density tangent equivalence (`verify_zero_density_tangent_equivalence`):** Verifies numerically that at $n_0 = 0$ the Gaussian tangent space $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ reproduces exact 1- and 2-boson dynamics and eigenfrequencies (`freq_err = 1.421e-14`, `weight_err = (3.886e-16, 1.249e-15)`, `surv_err_G <= 3.808e-14`, `pair_weight = 1.000000000000`), whereas coherent-state tangents lie purely in $\mathcal{H}_1$ (`pair_weight = 0.000000000000`).
