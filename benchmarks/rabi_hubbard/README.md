# Trapped-Ion Long-Range Rabi–Hubbard Model (`arXiv:2110.03227`)

Strict 1-to-1 reproduction and beyond-ED extension of Q.-X. Mei, B.-W. Li, Y.-K. Wu, M.-L. Cai, Y. Wang, L. Yao, Z.-C. Zhou, and L.-M. Duan, *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022) ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)).

Covers all **9 / 9** numerical and theoretical figures (Main Figs. 2–3; SM Figs. S2, S5–S10) out of 13 total figures (excluding 4 non-numerical/experimental-calibration figures: Fig. 1 schematic, SM Fig. S1 cooling spectroscopy, SM Fig. S3 carrier Rabi beam profile, and SM Fig. S4 AC Stark shift spectrum).

## Physical model and library architecture

The benchmark uses two cleanly separated modules obeying the `gaussianx` five-layer dependency DAG:

- **`gaussianx.models.rabi_hubbard`** (Layer 4, pure JAX, zero `quimb`/`tn` imports): constructs the calibrated $^{171}\mathrm{Yb}^+$ ($m = 170.936323\,\mathrm{u}$) transverse Coulomb phonon matrix $\Omega_{ij}$ under the second-order rotating-wave approximation (`SM Eqs. (S3)–(S9)`), evaluates the mean-field critical coupling $g_c^{\mathrm{mf}} = \sqrt{\omega_0 \delta_0}/2$, solves the exact $4N \times 4N$ linearized Holstein–Primakoff dynamics (`SM Eqs. (S15)–(S19)`), and provides small-$N$ coupled spin–boson ground-state and Schrödinger-dynamics references through `gaussianx.fock` (`ProductSpace((SpinFock, BosonFock))`) in either local or collective phonon bases.
- **`gaussianx.tn.spin_boson`** (optional `gaussianx[tn]` leaf adapter with deferred `quimb` imports): represents the coupled spin–boson wavefunction as a nonlocal conditional-Weyl non-Gaussian matrix product state
  $$|\Psi\rangle = U_S(\lambda_x, \lambda_p)\,|\psi_{\mathrm{MPS}}\rangle_{\mathrm{spin}} \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle_{\mathrm{phonon}}, \qquad U_S = \exp\!\Bigl(-\frac{i}{2}\sum_{l,j} (p_l \lambda_{x,lj} - x_l \lambda_{p,lj}) \sigma_j^x\Bigr),$$
  with continuous bosonic quadratures $R = (x_1,\dots,x_N, p_1,\dots,p_N)^\top$ and **zero phonon Fock-space truncation**. Ground states alternate `quimb.tensor.DMRG2` (`gaussianx.tn.solve_dmrg2`) on the exact pulled-back $d_{\mathrm{loc}}=2$ spin MPO with JIT-compiled L-BFGS (`gaussianx.minimizers.lbfgs`) on the bosonic parameters, plus exact $\mathbb{Z}_2$-even parity projection (`z2_projected_observables`). Real-time dynamics propagate the moving-frame TDVP equations (`evolve_spin_boson_td_ngsmps`) by coupling two-site spin TDVP (`gaussianx.tn.tdvp2_step`) with symplectic RK4 updates of $(\Delta_R, \Gamma_b, \lambda_x, \lambda_p)$ retracted onto pure bosonic covariance states via `gaussianx.gaussian.bosons.retract_pure_covariance`, handling both negative collective detunings $\delta_k < 0$ and large phonon populations ($\bar{n}_k > 10$).

## Reproducing all calculations and figures

Run from the repository root (with the `[benchmarks]` and `[tn]` extras installed):

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite supplement
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

All calculations are cached under `benchmarks/rabi_hubbard/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script emits CSV tables in this directory, 9 dedicated 1-to-1 publication PDFs (`fig_main2_qpt.pdf`, `fig_main3_dynamics.pdf`, `fig_s2_mode_calibration.pdf`, `fig_s5_dmrg_scaling.pdf`, `fig_s6_individual_sizes.pdf`, `fig_s7_adiabatic_quench.pdf`, `fig_s8_cutoff_convergence.pdf`, `fig_s9_collective_modes.pdf`, `fig_s10_holstein_primakoff.pdf`), and 240-DPI gallery WebPs under `docs/assets/benchmarks/mei_2022_rabi_hubbard/`.

Measured runtime on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`): `--suite supplement` finishes in `650.0 s` (`N=24` uniform NGSMPS `66.8 s`; `N=4` local $n_{\mathrm{cut}}=10$ Fock `54.0 s`; `N=4` local $n_{\mathrm{cut}}=8$ with exact $S(t)$ `37.5 s`; `N=2` exact Fock adiabatic ramp `0.9 s`); `N=16` zero-cutoff TD-NGSMPS takes `66.8 s` ($\chi=16, 1\,\mathrm{kHz}$) and `174.5 s` ($\chi=24, 6\,\mathrm{kHz}$); `--suite plot` renders all 9 PDFs and WebPs from cached CSVs in `14.7 s`.

## Quantitative summary

### 1. Calibrated $^{171}\mathrm{Yb}^+$ chains and exact `gaussianx.fock` validation

- **Mode calibration (`SM Fig. S2`, `mode_calibration_s2.csv`):** For the SM Fig. S2 $N = 6$ chain ($\Delta z = (5.910, 5.142, 4.983, 5.142, 5.910)\,\mu\mathrm{m}$, $\omega_x/2\pi = 2.47244\,\mathrm{MHz}$), the second-order RWA transverse phonon matrix produces `2.35128, 2.38509, 2.41492, 2.43936, 2.45873, 2.47244 MHz` (counter-rotating RWA downshifts `-0.52 kHz` at $k = 0$ and `-0.64 kHz` at $k = 5$). Across all calibrated $N \in \{2, 4, 6, 10, 14, 16\}$ chains, local frequencies $\omega_i$ and collective detunings $\delta_k$ reproduce SM Sec. VI.A to $\le 0.144\,\mathrm{kHz}$ ($N = 16$ measured lab modes match to $< 0.49\,\mathrm{kHz}$).
- **Equilibrium QPT vs. Fock ED (`exact_qpt_n2_n4.csv`):**
  - On calibrated $N = 2$ ($g_c^{\mathrm{mf}}/2\pi = 3.789\,\mathrm{kHz}$, collective Fock cutoffs `(56, 8)`), $\mathbb{Z}_2$-projected NGSMPS matches exact Fock energies to relative error `1.46e-8` ($0.4\,g_c^{\mathrm{mf}}$) through `4.50e-6` ($2.0\,g_c^{\mathrm{mf}}$, where $\bar{n}_0 = 25.06$ and $|C_{01}| = 0.9346$ vs. exact `0.9346`). At $1.4\,g_c^{\mathrm{mf}}$, exact collective Fock and zero-cutoff NGSMPS give $|C_{01}| 2^{1/4} = 0.851$, whereas truncating local phonons at the paper's DMRG cutoff $n_{\mathrm{cut}} = 10$ gives `0.784` (matching published Fig. 2(f) & SM Fig. S6(a)).
  - On uniform $N = 4$ at $1.4\,g_c^{\mathrm{mf}}$ ($\bar{n}_0 = 18.86$), zero-cutoff NGSMPS reaches `-541.84 rad/ms`, strictly below 24-phonon truncated Fock ED (`-538.15 rad/ms`).

### 2. Equilibrium quantum phase transition (`Fig. 2`, `SM Figs. S5–S7`)

- **Uniform chain scaling (`SM Fig. S5`, `qpt_uniform_scaling.csv`):** On the $\mathbb{Z}_2$-symmetric branch (`z2_symmetric=True`, $\chi = 24$) for $N \in \{2, 4, 6, 8, 10, 12, 16, 20, 24\}$, $|C_{\mathrm{center}}|\,N^{1/4}$ crosses cleanly at $g_c/g_c^{\mathrm{mf}} \approx 1.038$ (`0.1083–0.1135` across $N = 8\text{–}24$ at `1.04`, vs. published `1.03`), and $|C_{N/4, 3N/4}|\,N^{1/4}$ collapses onto one master curve vs. $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$ ($\beta = 1/8, \nu = 1$).
- **Calibrated chains & trap-drift bands (`Fig. 2`, `SM Fig. S6`, `qpt_exp_n10_pairs.csv`, `qpt_exp_sizes_bands.csv`):** On $N = 10$ ($g_c^{\mathrm{mf}}/2\pi = 4.754\,\mathrm{kHz}$), all five pairs ($d = 1\text{–}5$) rise past $1.03\,g_c^{\mathrm{mf}}$ (`0.654, 0.513, 0.403, 0.190, 0.089` at $6.0\,\mathrm{kHz}$). Across $N \in \{2, 6, 10, 14, 16\}$, $\pm 300\,\mathrm{Hz}$ trap-frequency shift bands bracket the sharpening transition curve in every individual panel.
- **Adiabaticity test (`SM Fig. S7`, `adiabatic_quench_s7.csv`, `adiabatic_quench_n2_fock.csv`):** Along the forward-and-reverse exponential ramp ($0\to 1\to 2\,\mathrm{ms}$, $g_{\mathrm{peak}}/2\pi = 5.40, 5.20, 5.18, 5.06\,\mathrm{kHz}$), instantaneous ground-state $\langle\overline{\sigma_z}\rangle$ returns symmetrically to `-1.000`. Exact unitary $N = 2$ Fock evolution (`cuts = (48, 8)`, tail `6.85e-11`) peaks at `-0.454` (`-0.525` at $1000\,\mu\mathrm{s}$) and returns cleanly to `-1.0000` at $2000\,\mu\mathrm{s}$, isolating motional dephasing as the source of the experimental reversal asymmetry.

### 3. Real-time dynamics, cutoff convergence, collective modes & HP breakdown (`Fig. 3`, `SM Figs. S8–S10`)

| System | $g / 2\pi$ [kHz] | Method | Runtime | $\max|\Delta E|$ [rad/ms] | Key observables |
|---|---:|---|---:|---:|---|
| $N = 2$ | $2.0$ | Exact Fock `(8,8)` vs. TD-NGSMPS ($\chi=8$) | `1.7 s` / `7.0 s` | `1.47e-4` | $\mathrm{RMS}|\Delta\langle\sigma_z^1\rangle| = 1.0 \times 10^{-4}$; $\max\langle a_1^\dagger a_1\rangle = 0.019$ |
| $N = 2$ | $7.0$ | Exact Fock `(12,12)` vs. TD-NGSMPS ($\chi=8$) | `1.5 s` / `5.3 s` | `3.23e-2` | $\mathrm{RMS}|\Delta\langle\sigma_z^1\rangle| = 0.0437$; $\max S = 1.46\,\mathrm{bits} > N/2$; $\max\langle a_1^\dagger a_1\rangle = 0.229 / 0.231$ |
| $N = 4$ | $1.0$ | Exact Fock `(4,8,5,4)` & local $n_{\mathrm{cut}}=6$ vs. TD-NGSMPS | `3.9 s` / `12.0 s` / `11.8 s` | `1.24e-4` | $\mathrm{RMS}|\Delta\langle\sigma_z\rangle| \le 2\times 10^{-4}$; $\max S = 0.366\,\mathrm{bits}$; HP stable ($\max\mathrm{Re}\,\lambda = 0$) |
| $N = 4$ | $6.0$ | Local $n_{\mathrm{cut}}=6, 8, 10$ vs. collective `(5,28,7,5)` & TD-NGSMPS | `14.8–54.0 s` / `22.5 s` / `11.4 s` | `4.56e-2` | $S(400\,\mu\mathrm{s}) = 5.13\,\mathrm{bits}$ ($n_{\mathrm{cut}}=8$); $\max\bar{n}_1 = 8.03 / 8.27$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$) |
| $N = 16$ | $1.0$ | Zero-cutoff TD-NGSMPS ($\chi=16$) | `66.8 s` | `9.80e-3` | $\langle\sigma_z^1\rangle \in [0.997, 1.000]$, $\langle\sigma_z^8\rangle \in [0.951, 1.000]$, $\max\bar{n}_5 = 0.13$, HP stable |
| $N = 16$ | $6.0$ | Zero-cutoff TD-NGSMPS ($\chi=24$) | `174.5 s` | `3.26` (`3.25%` of $E_0$) | $\langle\sigma_z^1\rangle: 1 \to 0.62\text{–}0.67$; $\langle\sigma_z^8\rangle: 1 \to 0.018$ by $60\,\mu\mathrm{s}$; $\max\bar{n}_5 = 11.18$, $\max\bar{n}_6 = 3.94$, $\max N_{\mathrm{ph}} = 15.64$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.04\,\mathrm{ms}^{-1}$) |
