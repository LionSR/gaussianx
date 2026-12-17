# Trapped-Ion Long-Range Rabi–Hubbard Model (`arXiv:2110.03227`)

Reproduction and beyond-ED extension of Q.-X. Mei, B.-W. Li, Y.-K. Wu, M.-L. Cai, Y. Wang, L. Yao, Z.-C. Zhou, and L.-M. Duan, *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022) ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)).

## Physical model and library architecture

The benchmark uses two cleanly separated modules obeying the `gaussianx` five-layer dependency DAG:

- **`gaussianx.models.rabi_hubbard`** (Layer 4, pure JAX, zero `quimb`/`tn` imports): constructs the calibrated $^{171}\mathrm{Yb}^+$ ($m = 170.936323\,\mathrm{u}$) transverse Coulomb phonon matrix $\Omega_{ij}$ under the second-order rotating-wave approximation (`SM Eqs. (S4)–(S10)`), evaluates the mean-field critical coupling $g_c^{\mathrm{mf}} = \sqrt{\omega_0 \delta_0}/2$, solves the exact $4N \times 4N$ linearized Holstein–Primakoff dynamics (`SM Eqs. (S15)–(S19)`), and provides small-$N$ coupled spin–boson ground-state and Schrödinger-dynamics references through `gaussianx.fock` (`ProductSpace((SpinFock, BosonFock))`) in either local or collective phonon bases.
- **`gaussianx.tn.spin_boson`** (optional `gaussianx[tn]` leaf adapter with deferred `quimb` imports): represents the coupled spin–boson wavefunction as a nonlocal conditional-Weyl non-Gaussian matrix product state
  $$|\Psi\rangle = U_S(\lambda_x, \lambda_p)\,|\psi_{\mathrm{MPS}}\rangle_{\mathrm{spin}} \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle_{\mathrm{phonon}}, \qquad U_S = \exp\!\Bigl(-\frac{i}{2}\sum_{l,j} (p_l \lambda_{x,lj} - x_l \lambda_{p,lj}) \sigma_j^x\Bigr),$$
  with continuous bosonic quadratures $R = (x_1,\dots,x_N, p_1,\dots,p_N)^\top$ and **zero phonon Fock-space truncation**. Ground states alternate `quimb.tensor.DMRG2` (`gaussianx.tn.solve_dmrg2`) on the exact pulled-back $d_{\mathrm{loc}}=2$ spin MPO with JIT-compiled L-BFGS (`gaussianx.minimizers.lbfgs`) on the bosonic parameters, plus exact $\mathbb{Z}_2$-even parity projection (`z2_projected_observables`). Real-time dynamics propagate the moving-frame TDVP equations (`evolve_spin_boson_td_ngsmps`) by coupling two-site spin TDVP (`gaussianx.tn.tdvp2_step`) with symplectic RK4 updates of $(\Delta_R, \Gamma_b, \lambda_x, \lambda_p)$ retracted onto pure bosonic covariance states via `gaussianx.gaussian.bosons.retract_pure_covariance`, handling both negative collective detunings $\delta_k < 0$ and large phonon populations ($\bar{n}_k > 10$).

## Reproducing all calculations and figures

Run from the repository root (with the `[benchmarks]` and `[tn]` extras installed):

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

All calculations are cached under `benchmarks/rabi_hubbard/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script emits CSV tables in this directory, publication PDFs (`fig1_qpt_scaling.pdf`, `fig2_dynamics_n2_n4_n16.pdf`, `fig3_hp_and_collective.pdf`), and 220-DPI gallery WebPs under `docs/assets/benchmarks/mei_2022_rabi_hubbard/`.

## Quantitative summary

### 1. Calibrated $^{171}\mathrm{Yb}^+$ chains and exact `gaussianx.fock` validation

- **Mode calibration:** Across $N \in \{2, 4, 6, 10, 14, 16\}$, the second-order RWA transverse phonon matrix reproduces the published `SM Sec. VI.A` local frequencies $\omega_i$ and collective detunings $\delta_k$ to $\le 0.144\,\mathrm{kHz}$ ($N=16$ measured lab modes match to $< 0.49\,\mathrm{kHz}$). For the dynamics chains ($\omega_0 / 2\pi = 2.000\,\mathrm{kHz}$):
  - $N = 2$: $\delta_k / 2\pi = (-29.174, +29.250)\,\mathrm{kHz}$.
  - $N = 4$: $\delta_k / 2\pi = (-29.298, -5.059, +15.212, +29.280)\,\mathrm{kHz}$.
  - $N = 16$: $\delta_k / 2\pi \in [-62.665, +63.000]\,\mathrm{kHz}$, with near-resonant modes $k = 5$ ($\delta_5 / 2\pi = -3.926\,\mathrm{kHz}$) and $k = 6$ ($\delta_6 / 2\pi = +6.251\,\mathrm{kHz}$).
- **Exact pullback verification:** On $N = 2$, the analytic conditional-Weyl pullback energy, $\mathbb{Z}_2$-projected energy, spin observables, and dressed phonon numbers agree with exact `gaussianx.fock` contractions to $< 10^{-12}$.
- **Equilibrium QPT vs. Fock ED (`exact_qpt_n2_n4.csv`):**
  - On calibrated $N = 2$ ($g_c^{\mathrm{mf}} / 2\pi = 3.789\,\mathrm{kHz}$, collective Fock cutoffs $(56, 8)$), $\mathbb{Z}_2$-projected NGSMPS matches exact Fock energies to relative error $1.46 \times 10^{-8}$ ($g/g_c^{\mathrm{mf}} = 0.4$), $1.22 \times 10^{-4}$ ($g/g_c^{\mathrm{mf}} = 1.0$), $4.83 \times 10^{-4}$ ($g/g_c^{\mathrm{mf}} = 1.2$), $6.68 \times 10^{-5}$ ($g/g_c^{\mathrm{mf}} = 1.4$), and $4.50 \times 10^{-6}$ ($g/g_c^{\mathrm{mf}} = 2.0$, where $\bar{n}_0 = 25.06$ phonons and $|C_{01}| = 0.9346$ vs. exact $0.9346$).
  - On uniform $N = 4$ (collective Fock cutoffs $(24, 4, 4, 4)$), relative energy errors stay within $[1.27 \times 10^{-8}, 1.49 \times 10^{-4}]$ for $g/g_c^{\mathrm{mf}} \le 1.2$. At $g/g_c^{\mathrm{mf}} = 1.4$ ($\bar{n}_0 = 18.86$), the zero-cutoff NGSMPS ground energy ($-541.84\,\mathrm{rad/ms}$) lies strictly below the 24-phonon truncated Fock reference ($-538.15\,\mathrm{rad/ms}$, truncation tail $2.66 \times 10^{-3}$).

### 2. Equilibrium quantum phase transition (`fig1_qpt_scaling.pdf`)

- **Uniform chain scaling (`SM Fig. S6`, `qpt_uniform_scaling.csv`):** On the $\mathbb{Z}_2$-symmetric branch (`z2_symmetric=True`, $\chi = 24$) for $N \in \{4, 8, 12, 16, 20\}$, the scaled central nearest-neighbor correlation $|C_{\mathrm{center}}|\,N^{2\beta/\nu}$ ($\beta = 1/8, \nu = 1$) crosses cleanly across all sizes between $g/g_c^{\mathrm{mf}} = 1.036$ and $1.040$ ($|C_{\mathrm{center}}|\,N^{1/4} \approx 0.108\text{–}0.112$ at $1.04$), and the half-chain correlation $|C_{N/4, 3N/4}|\,N^{1/4}$ crosses at $1.043\text{–}1.047$ and collapses onto a single curve versus $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$ (`g_c / g_c^mf ≈ 1.038`, consistent with the published DMRG estimate `1.03`).
- **Calibrated experimental chains (`Fig. 2(a–f)`, `qpt_exp_n10_pairs.csv`, `qpt_exp_sizes.csv`):** On $N = 10$ ($g_c^{\mathrm{mf}}/2\pi = 4.754\,\mathrm{kHz}$), all five ion-pair correlations ($d = 1\text{–}5$) rise sharply past $1.03\,g_c^{\mathrm{mf}}$ and retain long-range order across half the chain ($C_{d=1} = 0.654$, $C_{d=5} = 0.089$ at $g/2\pi = 6.0\,\mathrm{kHz}$), bracketed by $\pm 300\,\mathrm{Hz}$ trap-frequency drift bands. Across $N \in \{2, 6, 10, 14, 16\}$ ($g_c^{\mathrm{mf}}/2\pi = 3.789, 5.158, 4.754, 5.339, 5.200\,\mathrm{kHz}$), the scaled central correlation steepens monotonically with $N$ while the equilibrium magnetization $\langle\overline{\sigma_z}\rangle$ lifts off $-1$ across the critical point.

### 3. Real-time dynamics, Holstein–Primakoff breakdown, and $N=16$ predictions (`fig2_dynamics_n2_n4_n16.pdf`, `fig3_hp_and_collective.pdf`)

| System | $g / 2\pi$ [kHz] | Method | Runtime | $\max|\Delta E|$ [rad/ms] | Key observables ($t \in [0, 400]\,\mu\mathrm{s}$) |
|---|---:|---|---:|---:|---|
| $N = 2$ | $2.0$ | Exact Fock $(8,8)$ vs. TD-NGSMPS ($\chi=8$) | $1.7\,\mathrm{s}$ / $7.0\,\mathrm{s}$ | $1.47 \times 10^{-4}$ | $\mathrm{RMS}|\Delta\langle\sigma_z^1\rangle| = 1.0 \times 10^{-4}$; $\max\langle a_1^\dagger a_1\rangle = 0.019$ (both) |
| $N = 2$ | $7.0$ | Exact Fock $(12,12)$ vs. TD-NGSMPS ($\chi=8$) | $1.5\,\mathrm{s}$ / $5.3\,\mathrm{s}$ | $3.23 \times 10^{-2}$ | $\mathrm{RMS}|\Delta\langle\sigma_z^1\rangle| = 0.0437$; $\max S = 1.46\,\mathrm{bits} > N/2$; $\max\langle a_1^\dagger a_1\rangle = 0.229 / 0.231$ |
| $N = 4$ | $1.0$ | Exact Fock $(4,8,5,4)$ vs. TD-NGSMPS ($\chi=16$) | $3.9\,\mathrm{s}$ / $11.8\,\mathrm{s}$ | $1.24 \times 10^{-4}$ | $\mathrm{RMS}|\Delta\langle\sigma_z\rangle| = 2\times 10^{-4}$ (edge), $1\times 10^{-4}$ (center); HP stable ($\max\mathrm{Re}\,\lambda = 0$) |
| $N = 4$ | $6.0$ | Exact Fock $(5,28,7,5)$ vs. TD-NGSMPS ($\chi=16$) | $14.3\,\mathrm{s}$ / $11.4\,\mathrm{s}$ | $4.56 \times 10^{-2}$ | $\mathrm{RMS}|\Delta\langle\sigma_z\rangle| = 0.068$ (edge), $0.106$ (center); $\max\bar{n}_1 = 8.03 / 8.27$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$) |
| $N = 16$ | $1.0$ | Zero-cutoff TD-NGSMPS ($\chi=16$) | $66.8\,\mathrm{s}$ | $9.80 \times 10^{-3}$ | $\langle\sigma_z^1\rangle \in [0.997, 1.000]$, $\langle\sigma_z^8\rangle \in [0.951, 1.000]$, $\max\bar{n}_5 = 0.13$, HP stable |
| $N = 16$ | $6.0$ | Zero-cutoff TD-NGSMPS ($\chi=24$) | $174.5\,\mathrm{s}$ | $3.26$ ($3.25\%$ of $E_0$) | $\langle\sigma_z^1\rangle: 1 \to 0.62\text{–}0.67$; $\langle\sigma_z^8\rangle: 1 \to 0.018$ by $60\,\mu\mathrm{s}$; $\max\bar{n}_5 = 11.18$, $\max\bar{n}_6 = 3.94$, $\max N_{\mathrm{ph}} = 15.64$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.04\,\mathrm{ms}^{-1}$) |

**Regime notes and controlled diagnostics:**

- **Published `Fig. 3(g)` local-cutoff discrepancy:** Published `Fig. 3(g)` ($N = 4, g = 2\pi \times 6\,\mathrm{kHz}$) was computed with a local cutoff $n_{\mathrm{cut}} = 6$, capping the second local phonon peak near $1.6\text{–}1.7$. Both our converged collective-mode Fock reference (`cuts = (5, 28, 7, 5)`, dimension $78{,}400$, max tail $1.2 \times 10^{-3}$) and zero-cutoff TD-NGSMPS resolve the higher second peak at $\langle a_1^\dagger a_1\rangle \approx 2.30\text{–}2.40$ around $t = 300\,\mu\mathrm{s}$, consistent with the paper's own `Fig. S7` ($n_{\mathrm{cut}} = 14$, $\bar{n}_1 \approx 7.8$).
- **$N = 16$ bond-dimension sensitivity:** At $N = 16, g = 2\pi \times 6\,\mathrm{kHz}$, the dressed spin-MPS entanglement entropy $S_{\mathrm{spin}}(t)$ grows rapidly to $3.63\,\mathrm{bits}$ by $80\,\mu\mathrm{s}$ and saturates near $4.32\,\mathrm{bits}$ (approaching the $\log_2 24 = 4.585\,\mathrm{bits}$ ceiling at $\chi = 24$). Comparing $\chi = 16$ ($87.4\,\mathrm{s}$, $\max|\Delta E| = 4.07$, $\max\bar{n}_5 = 10.90$) against $\chi = 24$ ($174.5\,\mathrm{s}$, $\max|\Delta E| = 3.26$, $\max\bar{n}_5 = 11.18$) yields RMS differences of only $0.0032$ ($\langle\sigma_z^1\rangle$) and $0.0049$ ($\langle\sigma_z^8\rangle$) over $t \in [0, 100]\,\mu\mathrm{s}$, and $0.0251$ ($\langle\sigma_z^1\rangle$) and $0.0125$ ($\langle\sigma_z^8\rangle$) across the entire $400\,\mu\mathrm{s}$ window. Both the slow edge-ion decay ($\sim 0.62\text{–}0.67$) and the rapid central-ion depolarization to $\sim 0$ by $60\,\mu\mathrm{s}$ quantitatively track the $^{171}\mathrm{Yb}^+$ experimental measurements in published `Fig. 3(h–i)`.
