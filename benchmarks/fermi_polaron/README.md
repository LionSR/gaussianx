# 1D & 2D Lee–Low–Pines Fermi Polaron Benchmarks

Reproduces Lee–Low–Pines (LLP) Fermi polaron benchmarks from:
1. **Dolgirev, Qu, Zvonarev, Shi & Demler**, *Emergence of a sharp quantum collective mode in a one-dimensional Fermi polaron*, [arXiv:2008.02416](https://arxiv.org/abs/2008.02416) (Figs. 1, 3, 4, 5, 6, 8) — compared against the exact **McGuire (1965, 1966) Bethe ansatz** dispersion.
2. **Qu, Dolgirev, Demler & Shi**, *Non-Gaussian variational approach to the two-dimensional Fermi polaron: polaron-to-molecule transition and Ramsey/RF spectroscopy*, [arXiv:2209.10998](https://arxiv.org/abs/2209.10998) (Figs. 1, 2, 3, 5, 6).

- **1D Fermi polaron (`2008.02416`):** Matches exact McGuire Bethe ansatz dispersion to `0.6%` ($\gamma=+5$) and `1.0%` ($\gamma=-5$) at $N=101$, reproduces the RPA collective-mode peak (`0.720` vs. `0.71` at $M=m$), Anderson orthogonality scaling ($\alpha(M=m)=0.1049 < \alpha(M=\infty)=0.1250$), and real-time Ramsey/RF spectra.
- **2D Fermi polaron (`2209.10998`):** Reproduces the equal-mass polaron-to-molecule crossing at $x_c = 2.232$ ($E = -0.352 E_F$ at $\delta_p = k_F/40$, matching `2.2` and `-0.35 E_F`), catches the printed Eq. (13) exchange sign typo, resolves the heavy-impurity jump from $K_0=0$ to $K_0=k_F$ at $x_c = 1.551$, and reproduces 2D Ramsey and molecular RF beatings with unitarity error $\sim 2.3\times 10^{-13}$.

[1D benchmark script](run_1d_benchmarks.py) · [2D benchmark script](run_2d_benchmarks.py) · [Reusable library](../../src/gaussianx/models/fermi_polaron.py) · [Unit tests](../../test/variational/test_fermi_polaron.py)

Figures: [Fig. 1 (1D dispersion & RPA)](fig1_1d_dispersion_and_rpa.pdf) · [Fig. 2 (1D correlations & Ramsey)](fig2_1d_correlations_and_ramsey.pdf) · [Fig. 3 (2D polaron–molecule & heavy impurity)](fig3_2d_polaron_molecule.pdf) · [Fig. 4 (2D Ramsey & molecular RF)](fig4_2d_ramsey_rf.pdf)

## Run commands

From the `gaussianx` repository root (CPU, x64):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -u -B benchmarks/fermi_polaron/run_1d_benchmarks.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -u -B benchmarks/fermi_polaron/run_2d_benchmarks.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_fermi_polaron.py -v
~~~

## Reusable library (`gaussianx.models.fermi_polaron`)

All general-purpose models, solvers, RPA routines, and real-time propagators live in pure JAX + NumPy inside [`src/gaussianx/models/fermi_polaron.py`](../../src/gaussianx/models/fermi_polaron.py) (zero `scipy`, `netket`, `diffrax`, `fermix`, or `feedforwardtns` imports) and integrate directly with `FermionGaussian`, `gaussianx.gaussian.fermions`, `gaussianx.gaussian.fermion_overlap`, and `gaussianx.observable.spectra`:

- **1D LLP Fermi polaron (`FermiPolaron1D`):**
  - Exact Wick expectation `energy(state_or_Gamma)` (accepting `FermionGaussian` or dense $\Gamma_{kk'} = \langle c_k^\dagger c_{k'}\rangle$), $O(N_{\mathrm{sp}} N^2)$ orbital functional `energy_orbitals(X)`, mean-field Hamiltonian `hartree_fock(Gamma)`, and closed-form `imaginary_time_rhs` / `real_time_rhs`.
  - `solve_1d_polaron(H, ...)` — canonical-preconditioned Grassmannian Riemannian Conjugate Gradient (RCG) using BLAS-3 Cholesky retraction (`jax.lax.linalg.triangular_solve`) and an asymptotic gradient-secant step that drives residuals below $10^{-13}$.
  - `rpa_collective_modes_1d(H, Gamma)` — exact linearized RPA spectrum (`arXiv:2008.02416`, Eq. 9), partitioning `h_Q` eigenstates by $\mathrm{diag}(U^\dagger \Gamma_Q U) > 0.5$ to handle exchange-inverted local minima at $M > m$. Verified against `gaussianx.observable.tangent.linearize` to `< 1e-12`.
  - `evolve_1d_ramsey(H, X0, dt, n_steps, ...)` — module-level JIT-compiled average-density coupled Woodbury implicit midpoint (`order=2`) / Yoshida 4th-order (`order=4`) propagator conserving unitarity to $\sim 10^{-13}$ and total energy to $< 10^{-10}$ (tight step).
  - `pair_correlator_1d`, `momentum_distribution_1d` (exact $O(N^3)$ Sylvester determinant + shifted-grid FFT satisfying $\sum_k n_k = 1$ and $\sum_k k\,n_k = Q - P_f$ to $< 10^{-10}$), `residue`, `broadened_dos`, `ramsey_spectrum`, `plasmon_1d_dispersion`, and exact Bethe ansatz `mcguire_1d_ground_energy` / `mcguire_1d_dispersion`.
- **2D radial angular-momentum LLP polaron (`FermiPolaron2DRadial`):**
  - Exact Lippmann–Schwinger `coupling_2d_radial(p_grid, dp, E_B, m_r)` (two-body $s$-wave bound eigenvalue equals $-E_B$ to $< 10^{-13}$).
  - Exact energy `energy(Gammas)` (`arXiv:2209.10998`, Eq. 22) and channel mean-field Hamiltonian `hartree_fock(Gammas)` (Eq. 19) using the verified minus sign $-\frac{1}{2 m_{\mathrm{imp}}}$ on the inter-channel exchange term (catching the printed sign typo in Eq. 13 of `2209.10998`; verified via `jax.grad` to `< 1e-13`).
  - `solve_2d_radial(H, extra_n0=0|1, ...)` for both polaronic ($N_f$) and molecular ($N_f + 1$) branches, `molecular_wavefunction_radial` ($|\bar\Psi_B\rangle$ and Yosida $|\bar\Psi_M\rangle$, Eqs. 32–34), `residue_radial`, and `evolve_2d_radial_ramsey` (coupled Woodbury midpoint in the exact static two-body eigenbasis, handling $E_B = 32 E_F$ and $k_\Lambda^2/(2m_r) = 800 E_F$ with unitarity $\sim 10^{-13}$).
- **2D Cartesian finite-$\mathbf{K}_0$ LLP polaron (`FermiPolaron2DCartesian`):**
  - `FermiPolaron2DCartesian.box(...)`, `coupling_2d_cartesian`, `energy` (`FermionGaussian`, dense $\Gamma$, or orbitals $X$), `hartree_fock`, and `solve_2d_cartesian` with polaronic and finite-$\mathbf{K}_0$ molecular seeds.

---

## Quantitative verification vs. arXiv:2008.02416 (1D Fermi Polaron)

### Fig. 1 — Magnon dispersion, RPA collective mode & mass-ratio dependence

Data: [`fig1_1d_dispersion.csv`](fig1_1d_dispersion.csv) · Figure: [`fig1_1d_dispersion_and_rpa.pdf`](fig1_1d_dispersion_and_rpa.pdf) · Wall time: `104.8 s`.

#### (a) 1D magnon dispersion at $M = m$, $\Lambda = 10 k_F$ (`2008.02416` Figs. 1a & 4)

| Coupling $\gamma$ | Method / $N$ | $(E_{\mathrm{GS}}(0) - E_{\mathrm{FS}})/E_F$ | $E_m(k_F)\,t_F$ | $E_m(2 k_F)\,t_F$ |
|:--|:--|--:|--:|--:|
| `+5.0` (repulsive) | NGS ($N = 51$) | `+0.59102` | `0.44733` | `0.0784` ($4/N$) |
| `+5.0` (repulsive) | NGS ($N = 101$) | `+0.58914` | `0.43044` | `0.0396` ($4/N$) |
| `+5.0` (repulsive) | **Exact McGuire BA** ($N\to\infty$) | `+0.57224` | **`0.42776`** | `0.00000` |
| `-5.0` (attractive) | NGS ($N = 51$) | `-1.70231` | `0.84145` | `0.0784` ($4/N$) |
| `-5.0` (attractive) | NGS ($N = 101$) | `-1.70386` | `0.84199` | `0.0396` ($4/N$) |
| `-5.0` (attractive) | **Exact McGuire BA** ($N\to\infty$) | `-1.66564` | **`0.83386`** | `0.00000` |

At $N = 101$, the NGS magnon peak agrees with exact McGuire Bethe ansatz to **0.6%** ($\gamma = +5$) and **1.0%** ($\gamma = -5$), reproducing both the smooth repulsive peak and the sharp first-order attractive cusp at $Q = k_F$. On a finite odd-$N$ ring, shifting the Fermi sea by one momentum quantum $\Delta k = 2k_F / N$ carries momentum $2 k_F$ with exact kinetic cost $4 E_F / N$, converging toward the thermodynamic $2 k_F$-periodic Bethe ansatz curve.

#### (b–c) RPA collective-mode peak vs. mass ratio $M/m$ ($\gamma = 5, N = 51, \Lambda = 5 k_F$, `2008.02416` Figs. 1b & 1e)

Evaluated at the finite-$N$ zero-group-velocity point $Q^*$ where $P_f(Q^*) = Q^*$ (capturing the exchange-inverted local minimum at $M > m$):

| $M/m$ | $Q^* / k_F$ | $E_m(Q^*)\,t_F$ | $[E_p(k_F) - E_m(Q^*)]\,t_F$ | RPA peak $\omega_{k_F}\,t_F$ |
|--:|--:|--:|--:|--:|
| `0.50` | `1.0276` | `0.5934` | `0.4066` | `0.525` |
| `0.75` | `1.0320` | `0.5016` | `0.4984` | `0.630` |
| `1.00` | `1.0363` | `0.4328` | `0.5672` | **`0.720`** |
| `1.25` | `1.0407` | `0.3797` | `0.6203` | `0.745` |
| `1.50` | `1.0462` | `0.3381` | `0.6619` | `0.790` |
| `1.75` | `1.0505` | `0.3047` | `0.6953` | `0.820` |
| `2.00` | `1.0560` | `0.2775` | `0.7225` | `0.840` |
| `2.25` | `1.0615` | `0.2550` | `0.7450` | `0.865` |

Matches `2008.02416` Fig. 1b ($\omega_{k_F} t_F \approx 0.71$ at $M = m$) and the smooth monotonic climb across $M/m \in [0.5, 2.25]$ in Fig. 1e.

---

### Fig. 2 — Pair correlations, impurity momentum distribution, orthogonality catastrophe & Ramsey/RF spectroscopy

Data: [`fig2_1d_ramsey.csv`](fig2_1d_ramsey.csv) · Figure: [`fig2_1d_correlations_and_ramsey.pdf`](fig2_1d_correlations_and_ramsey.pdf) · Wall time: `114.1 s`.

- **Pair correlator $G_2(x)$** ($N = 51, \Lambda = 15 k_F, M = m$, `2008.02416` Fig. 5):
  - $\gamma = +10, Q = 0$: $G_2(0) = 0.1136$ (strong repulsion dip + Friedel oscillations).
  - $\gamma = +10, Q = k_F$: $G_2(0) = 1.3\times 10^{-4}$ (near-exact node at the impurity position).
  - $\gamma = -10, Q = 0$: $G_2(0) = 4.2151$ (tightly bound attraction peak).
- **Lab-frame momentum distribution $n_k(Q)$** ($\gamma = +10, N = 51$, `2008.02416` Fig. 6):
  - Normalization $\sum_k n_k = 1.000000$ for both $Q = 0$ and $Q = 0.8 k_F$; first moment at $Q = 0.8 k_F$ gives $\langle k \rangle / k_F = 0.1413$, matching exact $(Q - P_f)/k_F = 0.1413$ and displaying the sharp asymmetric power-law edges at $k = +0.8 k_F$ and $-1.2 k_F$.
- **Anderson orthogonality catastrophe** ($\gamma = 5, \Lambda = 5 k_F$, $N \in \{25, 51, 101, 201\}$, $L \in \{50, 102, 202, 402\}$, `2008.02416` Fig. 8):
  - Power-law scaling $R_0 \propto L^{-\alpha}$ with mobile exponent $\alpha(M = m) = 0.1049 < \alpha(M = \infty) = 0.1250$.
- **Real-time Ramsey & RF spectroscopy** ($\gamma = 5, M = m, N = 101, \Lambda = 5 k_F$, $T = 63 t_F$, $\Delta t = 0.035 t_F$, $\eta = 0.045 E_F$, `2008.02416` Fig. 3):
  - $Q = 0$: $R_0 = 0.6613$, $|S(T)| = 0.6121$, energy drift `1.60e-6`, unitarity error `5.01e-13`; single sharp RF peak at $(\omega - \omega_{\mathrm{GS}}) t_F = +0.005$ ($h = 4.77$).
  - $Q = k_F$: $R_{k_F} = 1.09\times 10^{-2}$, $|S(10 t_F)| = 0.0667$, $|S(T)| = 0.0288$, energy drift `1.09e-5`, unitarity error `2.31e-14`; strongly shifted RF spectrum peaking at $(\omega - \omega_{\mathrm{GS}}) t_F = 0.510$ ($h = 1.06$) with a lower-edge shoulder near $0.20$, near $\omega_{\mathrm{pm}} t_F = [E_p(k_F) - E_m(k_F)] t_F = 0.586$.

---

## Quantitative verification vs. arXiv:2209.10998 (2D Fermi Polaron)

### Fig. 3 — Equal-mass polaron-to-molecule transition, residues & heavy-impurity momentum jump

Data: [`fig3_2d_polaron_molecule.csv`](fig3_2d_polaron_molecule.csv) · Figure: [`fig3_2d_polaron_molecule.pdf`](fig3_2d_polaron_molecule.pdf) · Wall time: `81.4 s`.

#### (a–b) Equal-mass 2D radial angular-momentum channels ($m_{\mathrm{imp}} = m_b$, $k_\Lambda = 20 k_F$, $n_\Lambda = 8$, `2209.10998` Figs. 2 & 3)

| $(k_F a_{\mathrm{2D}})^{-1}$ | Polaron $(\delta_p = k_F/20)$ | Molecule $(\delta_p = k_F/20)$ | Fine $(\delta_p = k_F/40)$ Pol / Mol | $\mathcal{Z}$ | $\mathcal{Z}_{\mathrm{mol}}$ | $\mathcal{Z}_B$ | $\mathcal{Z}_M$ |
|--:|--:|--:|:--|--:|--:|--:|--:|
| `0.10` | `-0.4158` | `+0.8805` | — | `0.9242` | `0.8617` | — | — |
| `0.65` | **`-0.7247`** | `+0.0503` | **`-0.7260`** / `+0.0689` | `0.6363` | `0.3531` | `0.2179` | `0.7753` |
| `1.00` | `-0.6861` | `-0.1085` | — | `0.4738` | `0.1936` | `0.3485` | `0.7624` |
| `2.00` | `-0.4058` | `-0.3436` | — | `0.2148` | `0.0546` | `0.6346` | `0.7908` |
| `2.15` | `-0.3694` | `-0.3653` | `-0.3704` / `-0.3412` | `0.1933` | `0.0475` | `0.6641` | `0.7960` |
| `2.25` | `-0.3470` | `-0.3783` | `-0.3479` / `-0.3542` | `0.1804` | `0.0431` | `0.6828` | `0.7995` |
| `4.00` | `-0.1316` | `-0.5204` | `-0.1319` / **`-0.4957`** | `0.0661` | `0.0132` | `0.8448` | `0.8461` |

- **Polaron minimum:** `-0.7247 E_F` ($\delta_p = k_F/20$) and `-0.7260 E_F` ($\delta_p = k_F/40$) at $(k_F a_{\mathrm{2D}})^{-1} = 0.65$, matching `2209.10998` Fig. 2 (`-0.72 E_F`).
- **First-order crossing:** Subtracting the discrete Fermi-surface bin energy $\varepsilon_{N_F} = p_{N_F}^2 / (2 m_b)$ of the added $(N_f+1)$-th mode gives **$x_c = 2.162$** at $E = -0.367 E_F$ ($\delta_p = k_F/20$) and **$x_c = 2.232$** at $E = -0.352 E_F$ ($\delta_p = k_F/40$, matching `2209.10998` Fig. 2's $x_c \approx 2.2$ and $-0.35 E_F$, as well as $-0.496 E_F$ at $x = 4.0$). Subtracting the continuum chemical potential $E_F$ directly (saved alongside in `fig3_2d_polaron_molecule.csv`) gives $x_c = 2.309$ at both $\delta_p = k_F/20$ and $k_F/40$.
- **Residues:** Match `2209.10998` Fig. 3 quantitatively: $\mathcal{Z}: 0.92 \to 0.47 \to 0.21 \to 0.066$, $\mathcal{Z}_B: 0.35 \to 0.845$, and Yosida $\mathcal{Z}_M: 0.76 \to 0.846$.

#### (c) Heavy impurity 2D Cartesian dispersion ($m_{\mathrm{imp}} = 5 m_b$, `2209.10998` Fig. 1)

Computed at full resolution on an NVIDIA V100 GPU (7m52s total for Figs. 3–4) with radial $\delta_p = k_F/40$ and 2D Cartesian disk $\delta_p = k_F / 10$, $k_\Lambda = 8.0 k_F$:

The global minimum jumps discontinuously from $K_0 = 0$ to $K_0 = k_F$ at **$x_c = 1.551$** (vs. `1.593` on the smaller local $\delta_p = k_F/6, k_\Lambda = 4 k_F$ grid), with $\mathcal{Z}(0)$ remaining finite across the jump while $\mathcal{Z}(k_F) \approx 0.01$ and Fig. 4 unitary evolution conserved to `~2.3e-13`.

---

### Fig. 4 — 2D Polaronic Ramsey & Molecular RF Spectroscopy

Data: [`fig4_2d_ramsey_rf.csv`](fig4_2d_ramsey_rf.csv) · Figure: [`fig4_2d_ramsey_rf.pdf`](fig4_2d_ramsey_rf.pdf) · Wall time: `94.0 s`.

Computed at $m_{\mathrm{imp}} = m_b$, $k_\Lambda = 20 k_F$, $\delta_p = k_F/20$, $n_\Lambda = 6$, $T E_F = 18.0$, broadening $\eta = 0.20 E_F$, using `evolve_2d_radial_ramsey` (`dt * E_F = 0.02, n_fp = 5` at $x = 1$; `dt * E_F = 0.008, n_fp = 4` at $x = 4$):

| Protocol & Regime | Energy drift $\vert \Delta E\vert $ | Unitarity error | $\vert S(T)\vert $ | Dominant spectral peaks $\omega / E_F$ (height $\mathcal{A} E_F$) |
|:--|--:|--:|--:|:--|
| Polaronic Ramsey, $x = 1$ ($N_f$) | `3.29e-6` | `2.32e-13` | `0.5263` | Attractive `-2.62` (`0.865`), repulsive `+1.75` (`0.236`) |
| Polaronic Ramsey, $x = 4$ ($N_f + 1$) | `1.20e-5` | `6.92e-13` | `0.7045` | Molecular `-32.3`, attractive `-30.85` (`0.077`), repulsive `+1.73` (`1.199`) |
| Molecular RF, $x = 1$ ($\vert \bar\Psi_B\rangle$) | `1.41e-4` | `2.27e-13` | `0.3639` | Molecular peak `-1.88` (`0.599`) + broad positive tail |
| Molecular RF, $x = 4$ ($\vert \bar\Psi_B\rangle$) | `1.08e-5` | `6.86e-13` | `0.8307` | Sharp molecular peak **`-32.30`** (`1.344`) |

Reproduces all spectral features and long-lived coherent beatings of `2209.10998` Figs. 5 & 6, including the simultaneous molecular (`-32.3 E_F`), attractive polaron (`-30.85 E_F`), and repulsive polaron (`+1.73 E_F`) resonances in the $x = 4$ polaronic Ramsey signal (`|S(T)| ≈ 0.705`) and the high-contrast coherent molecular oscillation (`|S_B(T)| ≈ 0.831`) in molecular RF spectroscopy.

---

## CPU Wall-Clock Summary

| Benchmark / Suite | CPU Wall Time | Outputs |
|:--|--:|:--|
| `test/variational/test_fermi_polaron.py` (5 unit tests) | `19.9 s` | Wick, `jax.grad` (`< 1e-13`), RPA vs `tangent.linearize` (`< 1e-12`), Ramsey vs `driver.RealTime`, McGuire BA, Eq. (22) sign check |
| `benchmarks/fermi_polaron/run_1d_benchmarks.py` | `218.9 s` (`104.8 s` Fig. 1 + `114.1 s` Fig. 2) | `fig1_1d_dispersion_and_rpa.pdf`, `fig1_1d_dispersion.csv`, `fig2_1d_correlations_and_ramsey.pdf`, `fig2_1d_ramsey.csv` |
| `benchmarks/fermi_polaron/run_2d_benchmarks.py` | `175.4 s` (`81.4 s` Fig. 3 + `94.0 s` Fig. 4) | `fig3_2d_polaron_molecule.pdf`, `fig3_2d_polaron_molecule.csv`, `fig4_2d_ramsey_rf.pdf`, `fig4_2d_ramsey_rf.csv` |
