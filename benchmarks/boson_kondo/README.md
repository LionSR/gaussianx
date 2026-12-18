# Quantum Rydberg Central Spin & Spatially Extended Bosonic Kondo Model

Reproduces **Ashida, Shi, Schmidt, Sadeghpour, Cirac & Demler**, *Quantum Rydberg Central Spin Model*, [arXiv:1905.08523](https://arxiv.org/abs/1905.08523) (PRL **123**, 183001) and *Efficient Variational Approach to Dynamics of a Spatially Extended Bosonic Kondo Model*, [arXiv:1905.09615](https://arxiv.org/abs/1905.09615) (PRA **100**, 043618), using `gaussianx`'s parity-decoupled bosonic Gaussian solver, `BosonKet` phase-tracked overlap, `driver.RealTime`, `driver.GroundState`, and vectorized exact $m \to \infty$ arrowhead Monte Carlo.

- **Key results (`N_b = 80, N_grid = 1600`):** $^{87}\mathrm{Rb}(87s)$ bound states `(-21.41, -13.70, -3.76)` kHz vs. published `(-21.5, -13.1, -3.8)` kHz (the second differs by `0.6` kHz); static $m\to\infty$ late-time means `0.130, 0.252, 0.521` ($t > 0.1\,\mathrm{ms}$ in `fig2_mobile_vs_static.csv`) vs. `(~0.11, ~0.25, ~0.52)` read from the published panel; the fitted XXZ/SU(2) slope ratio `1.414` is not an independent test of $\sqrt{2}$, because our penalty schedule scales with $g^\perp\sqrt{\rho}$ (pointwise ratios `1.27–1.55`, see Fig. 3(b) below); $N_b=2$ RK4 real-time drift is `1.81e-9` and static energy/fields match Fock ED to `< 1e-12`.
- **Audit notes:** Documents the factor of two between Eqs. (6) and (25) of `1905.09615v5`, linear-kHz evolution units, analytical O'Malley $a_{T,S}(k)$ scattering lengths, and the exact role and density scaling of the Appendix C spin-conservation penalty $\lambda$.

[Legacy bundled script](reproduce_boson_kondo.py) · [Strict 1-to-1 script](reproduce_figures.py) · [Library module](../../src/gaussianx/models/boson_kondo.py) · [Unit tests](../../test/variational/test_boson_kondo.py)

Strict 1-to-1 figures:
- **arXiv:1905.08523** (Figs. 2–5; Fig. 1 schematic): [Fig. 2](repro_1905_08523_fig2_mobile_vs_static.pdf) · [Fig. 3](repro_1905_08523_fig3_autocorr.pdf) · [Fig. 4](repro_1905_08523_fig4_mz_spectrum.pdf) · [Fig. 5](repro_1905_08523_fig5_aniso_scaling.pdf)
- **arXiv:1905.09615** (Figs. 1–5 & App. Fig. 1): [Fig. 1](repro_1905_09615_fig1_ramsey_spectra.pdf) · [Fig. 2](repro_1905_09615_fig2_rev_compare.pdf) · [Fig. 3](repro_1905_09615_fig3_spin_density.pdf) · [Fig. 4](repro_1905_09615_fig4_zeeman.pdf) · [Fig. 5](repro_1905_09615_fig5_static_mc.pdf) · [App. Fig. 1](repro_1905_09615_appfig1_bath.pdf)
- **Independent validation:** [Fig. 4 — Fock ED & App. A Ground State](fig4_validation_and_ground.pdf)

Data: [`fig1_ramsey.csv`](fig1_ramsey.csv) · [`fig2_mobile_vs_static.csv`](fig2_mobile_vs_static.csv) · [`fig3_scaling.csv`](fig3_scaling.csv) · [`fig4_validation.csv`](fig4_validation.csv) · [`boson_kondo_extra.npz`](boson_kondo_extra.npz)

## Run commands

From the `gaussianx` repository root (CPU, x64):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/reproduce_figures.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/reproduce_figures.py --plot-only
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_boson_kondo.py -v
~~~

Total end-to-end wall time: **`4196.4 s`** (`70m24s` on a CPU node) at full paper resolution **`N_b = 80` radial modes, `N_grid = 1600`** (`~163 s` locally at `--n-modes 28 --n-grid 900`, 4000 MC samples per density).

---

## Reusable library routines

All calculations call pure-JAX/NumPy primitives in `gaussianx.models.boson_kondo` (zero `scipy` imports):

- `rydberg_s_wavefunction(r_grid, n_star=83.86882)` & `build_rydberg_bath(n_modes, ...)` — inward Numerov solver for the $^{87}\mathrm{Rb}(87s)$ Coulomb radial wavefunction ($\delta_s = 3.1311804$), O'Malley energy-dependent $s$-wave pseudopotentials $V_{T,S}(r)$, and pure-NumPy stretched-grid variational tridiagonal eigensolver on $r \in [r_0, R] = [2200, 10^5]\,a_0$ (dropping the 2 cutoff-dependent inner states per `1905.09615` App. B).
- `BosonicKondoHamiltonian` (`@jax.tree_util.register_dataclass`, `sector = "boson"`) — parity-decoupled Hamiltonian $\hat{\tilde H} = \hat{\mathbf b}^\dagger \tilde h_0 \hat{\mathbf b} + \frac{1}{4}\hat P_{\mathrm{env}}\hat{\mathbf b}^\dagger \Sigma_g \hat{\mathbf b} + \frac{h_z}{2}\sigma_e^x\hat P_{\mathrm{env}} + \lambda(\sigma_e^x\hat P_{\mathrm{env}} + 2\hat N_\Uparrow - 1)^2$ with mode ordering $(\Uparrow_1,\dots,\Uparrow_{N_b},\Downarrow_1,\dots,\Downarrow_{N_b})$. Computes `energy(state)` via `BosonParityDecoupling.parity_moments` (real Cholesky `boson_twist`) and `fields(state)` via fast block-$2N_b$ analytic gradients of `1905.09615` Eqs. (20)–(21) & App. C (verified to `< 1e-12` against exact $N_b = 2$ multi-mode Fock ED and to `< 1e-13` against `jax.grad`).
- `evolve_bosonic_kondo(H, state0, dt, n_steps, stride=1, track_overlap=True)` — wraps `driver.RealTime.trajectory` on `BosonKet` (returning exact overlap $S(t) = \langle\Psi_0|\Psi(t)\rangle$, verified to `< 1e-10` against independent RK4 integration of `1905.09615` Eqs. (26)–(29) $(\theta(t), \Xi(t))$) or `BosonGaussian` (`track_overlap=False` fast path).
- `solve_ground_state(H, state0, ...)` — wraps `driver.GroundState` for `1905.09615` App. A imaginary-time evolution.
- `mean_field_ramsey`, `absorption_spectrum`, `magnetization_spectrum`, `spectral_autocorrelation` — exact quadratic $\hat H_\parallel$ Loschmidt amplitude, causal Fourier absorption $A(\omega)$, normalized spin-precession spectrum $|\tilde m_z(\omega)|$, and Gaussian-subtracted autocorrelation $C(\nu)/C(0)$.
- `static_central_spin_mc(...)` — `jax.jit(jax.vmap(...))` exact $m \to \infty$ central-spin Monte Carlo via the $(N_{\max}+1)\times(N_{\max}+1)$ single-spin-flip arrowhead Hamiltonian (verified to `< 1e-12` against `1905.09615` Eq. (40) Bethe roots; `3.98 s` total for 3 densities $\times$ 4000 realizations).

---

## Quantitative verification vs. arXiv:1905.08523 & arXiv:1905.09615

### Fig. 1 — $^{87}\mathrm{Rb}(87s)$ bath, XXZ Ramsey revivals, and $\hat H$ vs. $\hat H_\parallel$

Data: [`fig1_ramsey.csv`](fig1_ramsey.csv) · Figure: [`fig1_rydberg_bath_and_ramsey.pdf`](fig1_rydberg_bath_and_ramsey.pdf).

| Quantity | `gaussianx` (`build_rydberg_bath`) | `1905.09615` App. Fig. 1 |
|:--|--:|--:|
| Outermost antinode radius $r_{\mathrm{outer}}$ | `13,588 a0` | `~13,700 a0` |
| Outermost $V_{\mathrm{mean}}$ well depth | `-61.2 kHz` | `~ -61 kHz` |
| Bound state $\nu = 1$ ($V_{\mathrm{mean}}$) | `-21.41 kHz` | `-21.5 kHz` |
| Bound state $\nu = 2$ ($V_{\mathrm{mean}}$) | `-13.70 kHz` | `-13.1 kHz` |
| Bound state $\nu = 3$ ($V_{\mathrm{mean}}$) | `-3.77 kHz` | `-3.8 kHz` |

XXZ ($g^\perp = \sqrt{2}\,g^\parallel$, $h_z = 0$) real-time `BosonKet` trajectories (`N_b = 28`, 3600 RK4 steps, single XLA compilation):

| Density $\rho$ [cm$^{-3}$] | $\lambda$ [kHz] | $\Delta t$ [ms] | $\Delta_{\mathrm{MF}}$ [kHz] | $\max\vert \langle\sigma_e^z + 2\hat N_\Uparrow\rangle - 1\vert $ | $\min_t m_z(t)$ | Wall time |
|--:|--:|--:|--:|--:|--:|--:|
| `6.0e11` | `566` | `0.000200` | `-20.4` | `0.0130` | `0.673` | `17.4 s` (incl. compile) |
| `1.2e12` | `800` | `0.000141` | `-40.9` | `0.0151` | `0.653` | `13.9 s` |
| `3.0e12` | `1265` | `0.000089` | `-102.2` | `0.0166` | `0.648` | `12.8 s` |

Periodic Ramsey revivals in $|S(t)|$ ($t \approx 0.23, 0.46\,\mathrm{ms}$), the multi-peak molecular comb shifting with $\Delta_{\mathrm{MF}}$, and the spin-exchange renormalization between full $\hat H$ and quadratic $\hat H_\parallel$ (`1905.09615` Fig. 1 & `fig_rev`) are reproduced.

---

### Fig. 2 — Mobile bath vs. exact $m \to \infty$ static central-spin Monte Carlo

Data: [`fig2_mobile_vs_static.csv`](fig2_mobile_vs_static.csv) · Figure: [`fig2_mobile_vs_static.pdf`](fig2_mobile_vs_static.pdf).

Isotropic $\mathrm{SU}(2)$ ($g^\perp = g^\parallel$, $h_z = 0$, $t \in [0, 0.32]\,\mathrm{ms}$), comparing mobile bosonic Gaussian TDVP against 4000-sample exact $m \to \infty$ MC (`1905.08523` Fig. 2 & `1905.09615` Fig. 4):

| Density $\rho$ [cm$^{-3}$] | Mobile $\Delta_{\mathrm{MF}}$ [kHz] | Mobile $\min_t m_z$ | Static MC $\langle\omega\rangle$ [kHz] | Static MC $\min_t m_z$ | Static MC late $m_z$ (`t > 0.1 ms`) | `1905.08523` Fig. 2(d) late $m_z$ |
|--:|--:|--:|--:|--:|--:|--:|
| `1.8e12` | `-61.3` | `0.634` | `-87.4` | `-0.022` | `0.128` | `~0.11` |
| `3.0e12` | `-102.2` | `0.631` | `-150.4` | `+0.043` | `0.254` | `~0.25` |
| `6.0e12` | `-204.4` | `0.597` | `-298.4` | `+0.290` | `0.524` | `~0.52` |

Mobile atoms sustain coherent central-spin oscillations and sharp molecular peaks in $A(\omega)$; freezing orbital motion ($m \to \infty$) washes out the molecular peaks into a featureless broadened profile and dephases $m_z(t)$ within $t \lesssim 0.03\,\mathrm{ms}$ onto stationary plateaus matching `1905.08523` Fig. 2(d) to $\sim 0.02$.

---

### Fig. 3 — Spectral autocorrelation, $\sqrt{\rho}$ & $\sqrt{2}$ scaling, and Zeeman control

Data: [`fig3_scaling.csv`](fig3_scaling.csv) · Figure: [`fig3_autocorr_and_scaling.pdf`](fig3_autocorr_and_scaling.pdf).

#### (a) Many-body molecular peak shift $\omega_s(\rho) - \omega_b$ (`1905.08523` Fig. 3; `N_b = 80, N_grid = 1600`, $\omega_b = 22.00\,\mathrm{kHz}$)

| Density $\rho$ [cm$^{-3}$] | `gaussianx` (`N_b = 80`) $\omega_s$ [kHz] | `gaussianx` $\omega_s - \omega_b$ [kHz] | `1905.08523` Fig. 3 inset [kHz] |
|--:|--:|--:|--:|
| `1.2e12` | `28.00` | `+6.00` | `+4.7` |
| `1.8e12` | `26.50` | `+4.50` | `+3.8` |
| `3.0e12` | `25.50` | `+3.50` | `+3.4` |
| `6.0e12` | `24.50` | `+2.50` | `+2.8` |

#### (b) Magnetization precession frequency $\omega_{\mathrm{mag}}(\rho)$ (`N_b = 80, N_grid = 1600`, uniform window $t \in [0, 0.16]\,\mathrm{ms}$)

With the tolerance-matched App. C schedule $\lambda = \lambda_0 (g^\perp/g^\parallel)\sqrt{\rho/\rho_0}$ ($\lambda_0 = 400\,\mathrm{kHz}$, $\rho_0 = 6\times 10^{11}\,\mathrm{cm}^{-3}$):

| Density $\rho$ [cm$^{-3}$] | $\mathrm{SU}(2)$ $\omega_{\mathrm{mag}}$ [kHz] | XXZ ($g^\perp = \sqrt{2}g^\parallel$) $\omega_{\mathrm{mag}}$ [kHz] |
|--:|--:|--:|
| `0.6e12` | `221.6` | `343.0` |
| `1.2e12` | `345.9` | `437.9` |
| `1.8e12` | `393.6` | `517.4` |
| `2.4e12` | — | `586.9` |
| `3.0e12` | `466.7` | `649.6` |
| `6.0e12` | `633.4` | — |

One-parameter least-squares fits $\omega_{\mathrm{mag}} = a\sqrt{\rho_{12}}$ at full `N_b = 80` give $a_{\mathrm{XXZ}} = 386.0\,\mathrm{kHz}$ and $a_{\mathrm{SU(2)}} = 272.9\,\mathrm{kHz}$, with ratio `1.414`. This ratio is not an independent test of $\sqrt{2}$:

- The papers give no penalty strength. The schedule above is our choice, and it scales $\lambda$ with $g^\perp\sqrt{\rho}$, the variable under test; $\omega_{\mathrm{mag}}$ depends on $\lambda$ (fixed-$\lambda$ rows below).
- The two fits use different density grids. Restricted to the four common densities they give `285.9` and `388.6` kHz, ratio `1.359`.
- The pointwise ratios at $\rho = 0.6, 1.2, 1.8, 3.0\times 10^{12}$ are `1.548, 1.266, 1.315, 1.392`.
- The points deviate from the $a\sqrt{\rho}$ fits by `-5%` to `+16%` (SU(2)) and `-3%` to `+15%` (XXZ); free power-law fits give exponents `0.44` (SU(2)) and `0.40` (XXZ) instead of `0.5`.
- At fixed $\lambda = 400\,\mathrm{kHz}$ (`ISO_fixed400`, `XXZ_fixed400` rows) the frequencies are `221.6, 368.0, 401.3` kHz (SU(2)) and `300.2, 435.2, 503.9` kHz (XXZ) at $\rho = 0.6, 1.8, 3.0\times 10^{12}$, with ratios `1.355, 1.183, 1.255`.

The four-digit agreement of the fit ratio with $\sqrt{2}$ is therefore a property of the schedule and the fit grids.

#### (c) Zeeman field modulation ($\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$, XXZ)

| $h_z$ [kHz] | $\delta\omega$ ($\lambda = 566$) [kHz] | $\min_t m_z$ ($\lambda = 566$) | $\delta\omega$ ($\lambda = 120$) [kHz] | $\min_t m_z$ ($\lambda = 120$) |
|--:|--:|--:|--:|--:|
| `-62` | `-48.31` | `0.752` | `+6.14` | `0.626` |
| `-21` | `+1.12` | `0.722` | `-3.01` | `0.560` |
| `0` | `0.00` | `0.708` | `0.00` | `0.526` |
| `+21` | `-0.72` | `0.694` | `+1.55` | `0.496` |
| `+62` | `-0.20` | `0.668` | `+0.98` | `0.442` |

These are the `zeeman_hi` and `zeeman_lo` rows of the committed `fig3_scaling.csv` (window $t \le 0.25\,\mathrm{ms}$), as plotted in the panel (c) inset. They do not follow $\delta\omega = -h_z$, and the $-48.3$ kHz entry has the opposite sign. An earlier version of this table listed values (`+6.73 … -8.52` and `+11.89 … -14.63`) that are in no committed file. The longer scan of `reproduce_figures.py` (seven fields, $t \le 0.45\,\mathrm{ms}$, `boson_kondo_extra.npz`, plotted in `repro_1905_08523_fig5_aniso_scaling.pdf`) gives $\delta\omega = +7.14, +4.62, +2.04, 0, -3.95, -7.61, -10.98$ kHz at $\lambda = 566$ and $+11.07, +7.27, +3.74, 0, -5.17, -11.02, -17.36$ kHz at $\lambda = 120$ for $h_z = -62, -41, -21, 0, +21, +41, +62$ kHz, with linear slopes `-0.15` and `-0.23` against the bare `-1`.

---

### Fig. 4 — Exact $N_b = 2$ Fock ED validation & App. A imaginary-time ground state

Data: [`fig4_validation.csv`](fig4_validation.csv) · Figure: [`fig4_validation_and_ground.pdf`](fig4_validation_and_ground.pdf).

- **Panel (a) — Real-time $N_b = 2$ coherent quench vs. exact Fock ED (`n_max = 7`):**
  - Exact energy conservation under RK4: $\max_t |\Delta E(t)| = 1.81\times 10^{-9}$.
  - `BosonKet` return amplitude $|S(t)|$ and magnetization $m_z(t)$ track exact Fock ED at early times and capture all multi-mode revivals across $t \in [0, 12]$ ($\max|\Delta S| = 0.0767$, $\max|\Delta m_z| = 0.1131$; the difference measures the non-Gaussian correlations at $N_{\mathrm{tot}} \sim 0.55$).
  - Static Hamiltonian `energy` and `fields` match exact Fock ED (`n_max = 10`) to `< 1e-12` in [`test_boson_kondo.py`](../../test/variational/test_boson_kondo.py).
- **Panel (b) — Two-sector App. A imaginary-time ground state (`driver.GroundState`) vs. full-Hilbert-space Fock ED** ($\epsilon = [0.40, 1.15, 0.85, 1.60]$, $g = [[-1.05, 0.22], [0.22, -0.45]]$, $\lambda = 0.25$):

| $g^\perp/g^\parallel$ | $h_z$ | $E_{\mathrm{var}}$ (two-sector ITE) | $E_{\mathrm{ED}}$ | $\langle\sigma_e^z\rangle_{\mathrm{var}}$ | $\langle\sigma_e^z\rangle_{\mathrm{ED}}$ |
|--:|--:|--:|--:|--:|--:|
| `0.0` | `-1.00` | `-0.5000` | `-0.5000` | `+1.000` | `+1.000` |
| `0.0` | `+1.00` | `+0.4590` | `+0.1575` | `+0.648` | `-1.000` |
| `0.0` | `+1.40` | `+0.3000` | `-0.0425` | `-1.000` | `-1.000` |
| `1.0` | `+0.60` | `+0.2844` | `+0.1416` | `+0.751` | `-0.708` |
| `1.0` | `+1.00` | `+0.4152` | `-0.0112` | `+0.578` | `-0.811` |
| `sqrt(2)` | `+0.60` | `+0.2476` | `-0.0298` | `+0.648` | `-0.573` |
| `sqrt(2)` | `+1.00` | `+0.3645` | `-0.1573` | `+0.530` | `-0.695` |
| `sqrt(2)` | `+1.40` | `+0.3000` | `-0.3050` | `-1.000` | `-0.777` |

Every point satisfies the Rayleigh–Ritz variational bound $E_{\mathrm{var}} \ge E_{\mathrm{ED}}$. For $h_z \le 0$ ($s = +1$ vacuum), ITE matches exact ED to `< 1e-10`; for intermediate $h_z > 0$, the $s = +1$ bosonic condensate lowers energy with increasing $g^\perp/g^\parallel$ before crossing into the $s = -1$ spin-flipped sector at $h_z = 1.2$.

The gap to $E_{\mathrm{ED}}$ for $h_z \in [0.4, 1.4]$ arises from an exact non-Gaussian single-boson Fock singlet $|\downarrow\rangle_e |1_\Uparrow\rangle$ ($\langle \hat P_{\mathrm{env}}\rangle = -1$), which lies outside the bosonic Gaussian manifold (where $\langle \hat P_{\mathrm{env}}\rangle_{\mathrm{GS}} > 0$ throughout $s = +1$).

---

## Scientific & numerical audit notes

1. **Transverse exchange in [Eq. (6)](https://arxiv.org/html/1905.09615v5#S2.E6) and [Eq. (25)](https://arxiv.org/html/1905.09615v5#S2.E25)**
   Under $\hat U = \frac{1}{\sqrt{2}}(1 + i\hat\sigma_e^y \hat P_{\mathrm{env}})$, $\hat U^\dagger (\frac{1}{2}\hat\sigma_e^x \hat S_{\mathrm{env}}^x)\hat U = \frac{1}{2}\hat\sigma_e^x \hat S_{\mathrm{env}}^x$ (giving $\frac{s}{4}\sigma^x \otimes g^x$ in $\tilde h_0$). Equation (6) gives the prefactor $\frac{1}{4}\hat\sigma_e^x \hat S_{\mathrm{env}}^x$, whereas Eq. (25) gives the $\frac{1}{4}\sigma^x \otimes g^x$ block. We use Eq. (25) and check it against exact Fock diagonalization to `< 1e-12`.
2. **Frequency & time unit convention:**
   `1905.08523` and `1905.09615` express $\epsilon_n, V(r), g(r), h_z$ in linear kHz ($E/h$) and evolve via $e^{-i H_{\mathrm{kHz}} t}$ with $t$ in ms (so $T = 2\pi/\omega_{\mathrm{kHz}}$). This is independently confirmed by the Ramsey revival period ($0.233\,\mathrm{ms} = 2\pi / 27\,\mathrm{kHz}$), the spin oscillation period ($0.0206\,\mathrm{ms} = 2\pi/305\,\mathrm{kHz}$), and the $m\to\infty$ MC first dip at $t \approx 0.015\,\mathrm{ms}$. `build_rydberg_bath(..., units="kHz")` matches this convention by default (with `units="rad_ms"` also available for $E/\hbar$).
3. **Analytical O'Malley $^{87}\mathrm{Rb}(87s)$ potential vs. numerical $e$-Rb phase-shift table:**
   We construct $V_{T,S}(r)$ from first principles using inward Numerov integration for $\Psi_{87s}(r)$ ($\delta_s = 3.1311804$) and the 3-term O'Malley expansion $a_{T,S}(k) = a_{T,S}(0) - \frac{\pi}{3}\alpha k + \frac{4}{3}a_{T,S}(0)\alpha k^2\ln k$ ($\alpha = 319.2\,a_0^3$, $a_T(0) = -14.8\,a_0$, $a_S(0) = +0.627\,a_0$). This gives the outermost well (`-61.2 kHz`) and bound states `(-21.41, -13.70, -3.76) kHz` vs. the published `(-21.5, -13.1, -3.8) kHz`; the second state differs by `0.6 kHz`.

   Because the analytical 3-term $a_T(k)$ stays slightly deeper in the inner region ($r < 8000\,a_0$) than tabulated numerical phase shifts, dropping the 2 inner states gives $\Delta_{\mathrm{MF}} = -20.4\,\mathrm{kHz}$ per $6\times 10^{11}\,\mathrm{cm}^{-3}$ (vs. $-27.6\,\mathrm{kHz}$ in `1905.09615` Fig. 1, where the inner-state norm is smaller) and shifts the static MC spectral mean slightly more negative (`-150 kHz` vs. `-80 kHz` at $3\times 10^{12}\,\mathrm{cm}^{-3}$), while the static MC late-time means (`0.130, 0.252, 0.521` for $t > 0.1\,\mathrm{ms}$) stay within about `0.02` of the values read from the published panel (`~0.11, ~0.25, ~0.52`).
4. **Role of the Appendix C spin-conservation penalty $\hat{\tilde V} = \lambda(\sigma_e^x\hat P_{\mathrm{env}} + 2\hat N_\Uparrow - 1)^2$:**
   Although `1905.09615` App. C describes conservation drift as purely numerical integration error, $\hat P_{\mathrm{env}} = e^{i\pi \hat N_\Uparrow}$ is non-quadratic, so its Hamiltonian flow leaves the bosonic Gaussian manifold: at $\lambda = 0$, exact symplectic Gaussian TDVP produces an $O(1)$ drift in $\langle \sigma_e^z + 2\hat N_\Uparrow \rangle$ at $\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$.

   Adding $\lambda > 0$ enforces spin conservation and restores both Ramsey revivals and the molecular shift $\omega_s - \omega_b$, while introducing a quartic barrier $\langle\hat{\tilde V}\rangle_{\mathrm{GS}} \sim 8\lambda|\alpha_\Uparrow|^4$ on the Gaussian manifold. This barrier produces two regimes:
   - At **fixed $\lambda = 400\,\mathrm{kHz}$** (saved in `fig3_scaling.csv`), the oscillation frequency scales as $\omega_{\mathrm{mag}} \sim \lambda^{1/3}(g^\perp\sqrt{\rho})^{2/3} \propto \rho^{1/3}$ (`221.6, 368.0, 401.3 kHz` for $\mathrm{SU}(2)$ and `300.2, 435.2, 503.9 kHz` for XXZ at $\rho = 0.6, 1.8, 3.0\times 10^{12}$, ratios `1.36, 1.18, 1.26` against $2^{1/3} = 1.26$; fitted exponents `0.38` and `0.32`), conservation drift grows with density (`0.009 -> 0.042` for $\mathrm{SU}(2)$, `0.012 -> 0.060` for XXZ), and the Zeeman slope $|d\omega/dh_z|$ is reduced below $1$ by the quartic stiffness (`-0.23` at $\lambda = 120\,\mathrm{kHz}$, `-0.15` at $\lambda = 566\,\mathrm{kHz}$ in `boson_kondo_extra.npz`).
   - Scaling $\lambda = \lambda_0(g^\perp/g^\parallel)\sqrt{\rho/\rho_0}$ (`lam0 = 400 kHz`) is designed to hold conservation drift $\lesssim 0.02$ and, by the fixed-$\lambda$ law above, to make $\omega_{\mathrm{mag}}$ follow $g^\perp\sqrt{\rho}$ (`222–633 kHz` for $\mathrm{SU}(2)$, `343–650 kHz` for XXZ). The $\sqrt{\rho}$ law and the fitted ratio `1.414` are therefore consequences of this choice, not independent results; see the Fig. 3(b) section for the pointwise ratios (`1.27–1.55`) and free exponents (`0.44`, `0.40`). For RK4 stability against the penalty stiffness ($16\lambda$ on $n_\Uparrow = 2$), keeping $\lambda\,\Delta t \le 0.113$ maintains energy conservation and numerical stability.
