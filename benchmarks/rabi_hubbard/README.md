# Trapped-Ion Long-Range Rabi–Hubbard Model (`arXiv:2110.03227`)

How does a trapped ion’s spin respond when it can set the whole chain in motion? We compare nine figures from Q.-X. Mei et al., *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022) ([arXiv:2110.03227](https://arxiv.org/abs/2110.03227)).

**◐ Shorter chains.** In [Fig. S5](fig_s5_dmrg_scaling.pdf) the [stored calculation](qpt_uniform_scaling.csv) reaches 24 ions. The paper reaches 30. The 16-ion curves in [Fig. 3(h–i)](fig_main3_dynamics.pdf) and the baselines in [Fig. S7](fig_s7_adiabatic_quench.pdf) add theory to experimental panels.

## Physical model and library architecture

The ion spacings determine how a disturbance spreads through the chain. `gaussianx.models.rabi_hubbard` builds the phonon matrix from these spacings. [`calibrated_chains.py`](calibrated_chains.py) lists the spacings, detunings and measured mode frequencies of each experiment. On small chains, `gaussianx.fock` can follow the spins and phonons directly.

For longer chains, `gaussianx.tn.spin_boson` combines a spin matrix product state with Gaussian phonons. A conditional displacement ties the two together.

$$
\begin{aligned}
|\Psi\rangle &= U_S (|\psi_{\mathrm{spin}}\rangle \otimes |\psi_{\mathrm{ph}}\rangle),\\
U_S &= \exp\!\Bigl(-\frac{i}{2}\sum_{l,j} (p_l \lambda_{x,lj} - x_l \lambda_{p,lj}) \sigma_j^x\Bigr).
\end{aligned}
$$

The spin at site $j$ controls how much the oscillator at $l$ moves in phase space. A Gaussian describes that motion without a cutoff on the phonon number. To find the ground state, alternate a DMRG update of the spins with an L-BFGS update of the phonon parameters. The moving-frame calculation evolves both after a quench.

## Reproducing all calculations and figures

To redraw the nine figures from the saved CSVs, install `.[benchmarks,tn]` and run the plot command from the repository root.

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

<details>
<summary>Recompute the data and figures</summary>

```sh
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite supplement
python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
```

All calculations are cached under `benchmarks/rabi_hubbard/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script emits CSV tables in this directory, 9 dedicated 1-to-1 publication PDFs (`fig_main2_qpt.pdf`, `fig_main3_dynamics.pdf`, `fig_s2_mode_calibration.pdf`, `fig_s5_dmrg_scaling.pdf`, `fig_s6_individual_sizes.pdf`, `fig_s7_adiabatic_quench.pdf`, `fig_s8_cutoff_convergence.pdf`, `fig_s9_collective_modes.pdf`, `fig_s10_holstein_primakoff.pdf`), and 240-DPI gallery WebPs under `docs/assets/benchmarks/mei_2022_rabi_hubbard/`.

Measured runtime on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`): `--suite supplement` finishes in `650.0 s` (`N=24` uniform NGSMPS `66.8 s`; `N=4` local $n_{\mathrm{cut}}=10$ Fock `54.0 s`; `N=4` local $n_{\mathrm{cut}}=8$ with exact $S(t)$ `37.5 s`; `N=2` exact Fock adiabatic ramp `0.9 s`); `N=16` zero-cutoff TD-NGSMPS takes `66.8 s` ($\chi=16, 1\,\mathrm{kHz}$) and `174.5 s` ($\chi=24, 6\,\mathrm{kHz}$); `--suite plot` renders all 9 PDFs and WebPs from cached CSVs in `14.7 s`.

</details>

## Quantitative summary

<a id="1-calibrated-171mathrmyb-chains-and-exact-gaussianxfock-validation"></a>

### From ion spacings to normal modes

For six ions, compare the vibrational frequencies inferred from the trap geometry with the [measured spectrum in Fig. S2](fig_s2_mode_calibration.pdf). On a shorter chain, an explicit phonon basis gives an independent check.

<details>
<summary>Calibration and the two- and four-ion checks</summary>

- **Mode calibration (`SM Fig. S2`, `mode_calibration_s2.csv`):** For the SM Fig. S2 $N = 6$ chain ($\Delta z = (5.910, 5.142, 4.983, 5.142, 5.910)\,\mu\mathrm{m}$, $\omega_x/2\pi = 2.47244\,\mathrm{MHz}$), the second-order RWA transverse phonon matrix produces `2.35128, 2.38509, 2.41492, 2.43936, 2.45873, 2.47244 MHz` (counter-rotating RWA downshifts `-0.52 kHz` at $k = 0$ and `-0.64 kHz` at $k = 5$). The center-of-mass value `2.47244 MHz` is the input read from SM Fig. S2(c); the other five follow from the spacings. The Lorentzian and $\mathrm{sinc}^2$ curves in the figure are schematic guides of hand-set width and height drawn at the computed frequencies, not computed lineshapes. The only residuals in the committed data are the six $N = 6$ QPT-chain modes (`qpt_n6_resid_khz`, $|\Delta f_k| \le 0.50\,\mathrm{kHz}$). Earlier statements that all calibrated chains reproduce SM Sec. VI.A to $\le 0.144\,\mathrm{kHz}$ and that the $N = 16$ modes match to $< 0.49\,\mathrm{kHz}$ are not produced by a committed script or data file and are unverified.
- **Equilibrium QPT vs. Fock ED (`exact_qpt_n2_n4.csv`):**
  - On calibrated $N = 2$ ($g_c^{\mathrm{mf}}/2\pi = 3.789\,\mathrm{kHz}$, collective Fock cutoffs `(56, 8)`), $\mathbb{Z}_2$-projected NGSMPS differs from exact Fock energies by relative energy error from `1.46e-8` ($0.4\,g_c^{\mathrm{mf}}$) to `1.54e-3` ($1.1\,g_c^{\mathrm{mf}}$), falling back to `4.50e-6` at $2.0\,g_c^{\mathrm{mf}}$ (where $\bar{n}_0 = 25.06$ and $|C_{01}| = 0.9346$ vs. exact `0.9346`). The error peaks at the transition: at $1.1\,g_c^{\mathrm{mf}}$ the NGSMPS correlation is `0.1357` against exact `0.1761` ($-23\%$), and at $1.2\,g_c^{\mathrm{mf}}$ it is `0.4499` against `0.4358` (energy error `4.83e-4`). At $1.4\,g_c^{\mathrm{mf}}$, exact collective Fock and zero-cutoff NGSMPS give $|C_{01}| 2^{1/4} = 0.851$. An earlier statement that truncating local phonons at the paper's DMRG cutoff $n_{\mathrm{cut}} = 10$ gives `0.784` is not produced by a committed script or data file and is unverified.
  - On uniform $N = 4$ at $1.4\,g_c^{\mathrm{mf}}$ ($\bar{n}_0 = 18.86$), zero-cutoff NGSMPS reaches `-541.84 rad/ms`, below 24-phonon truncated Fock ED (`-538.15 rad/ms`, Fock tail `2.7e-3`), so the Fock reference is not converged there and the `6.87e-3` relative difference (correlation `0.7674` vs. `0.7237`) is not an NGSMPS error estimate. Below that point the $N = 4$ relative energy errors are `1.27e-8` ($0.5$), `6.99e-7` ($0.8$), `3.81e-5` ($1.0$; correlation `0.0552` vs. `0.0575`), `1.49e-4` ($1.04$; `0.0784` vs. `0.0883`, $-11\%$) and `1.75e-5` ($1.2$).

</details>

<a id="2-equilibrium-quantum-phase-transition-fig-2-sm-figs-s5–s7"></a>

### Where do the correlations cross?

Compare [calibrated chains](fig_main2_qpt.pdf) with [uniform chains](fig_s5_dmrg_scaling.pdf). On uniform chains the pairwise crossings of the scaled central correlation drift from 1.045 (N = 4, 6) to 1.033 (N = 20, 24) times the mean-field coupling. The figures mark 1.038, a value set by hand inside that range. The paper gives about 1.03.

<details>
<summary>Scaling, trap drift and the slow quench</summary>

- **Uniform chain scaling (`SM Fig. S5`, `qpt_uniform_scaling.csv`):** On the $\mathbb{Z}_2$-symmetric branch (`z2_symmetric=True`, $\chi = 24$) for $N \in \{2, 4, 6, 8, 10, 12, 16, 20, 24\}$, consecutive-size crossings of $|C_{\mathrm{center}}|\,N^{1/4}$ (log-linear interpolation on the `0.01` grid) are `1.045, 1.043, 1.040, 1.038, 1.036, 1.034, 1.033` for $(4,6)$ through $(20,24)$, so the crossing has not converged at $N = 24$ (`0.1083–0.1135` across $N = 8\text{–}24$ at `1.04`; published `1.03` at $N = 30$). The dashed line and the rescaled axis use $g_c = 1.038\,g_c^{\mathrm{mf}}$, typed in as `gc_ratio`, not fitted. $|C_{N/4, 3N/4}|\,N^{1/4}$ is plotted vs. $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$ with $\beta = 1/8, \nu = 1$ taken as inputs; the exponents are not fitted and the quality of the collapse is not quantified.
- **Calibrated chains & trap-drift bands (`Fig. 2`, `SM Fig. S6`, `qpt_exp_n10_pairs.csv`, `qpt_exp_sizes_bands.csv`):** On $N = 10$ ($g_c^{\mathrm{mf}}/2\pi = 4.754\,\mathrm{kHz}$), all five pairs ($d = 1\text{–}5$) rise past $1.03\,g_c^{\mathrm{mf}}$ (`0.654, 0.513, 0.403, 0.190, 0.089` at $6.0\,\mathrm{kHz}$). Across $N \in \{2, 6, 10, 14, 16\}$, $\pm 300\,\mathrm{Hz}$ trap-frequency shift bands bracket the sharpening transition curve in every individual panel.
- **Adiabaticity test (`SM Fig. S7`, `adiabatic_quench_s7.csv`, `adiabatic_quench_n2_fock.csv`):** Along the forward-and-reverse exponential ramp ($0\to 1\to 2\,\mathrm{ms}$, $g_{\mathrm{peak}}/2\pi = 5.40, 5.20, 5.18, 5.06\,\mathrm{kHz}$), instantaneous ground-state $\langle\overline{\sigma_z}\rangle$ returns symmetrically to `-1.000`. Exact unitary $N = 2$ Fock evolution (`cuts = (48, 8)`, tail `6.85e-11`) peaks at `-0.454` (`-0.525` at $1000\,\mu\mathrm{s}$) and returns cleanly to `-1.0000` at $2000\,\mu\mathrm{s}$, isolating motional dephasing as the source of the experimental reversal asymmetry.

</details>

<a id="3-real-time-dynamics-cutoff-convergence-collective-modes--hp-breakdown-fig-3-sm-figs-s8–s10"></a>

### How long can we follow a spin flip?

[Fig. 3](fig_main3_dynamics.pdf) follows the first 400 μs. In the 16-ion prediction at $g/2\pi=6$ kHz, the spin entropy reaches 4.32 bits, close to the 4.585 bits that a bond of size 24 can carry. The [trajectory](td_ngsmps_n16.csv) shows a maximum relative energy drift of 3.25%.

<details>
<summary>Compare energy drift and spin dynamics by size and coupling</summary>

| System | $g / 2\pi$ [kHz] | Method | Runtime | $\max\lvert \Delta E\rvert$ [rad/ms] | Key observables |
|---|---:|---|---:|---:|---|
| $N = 2$ | $2.0$ | Exact Fock `(8,8)` vs. TD-NGSMPS ($\chi=8$) | `1.7 s` / `7.0 s` | `1.47e-4` | $\mathrm{RMS}\lvert \Delta\langle\sigma_z^1\rangle\rvert = 1.0 \times 10^{-4}$; $\max\langle a_1^\dagger a_1\rangle = 0.019$ |
| $N = 2$ | $7.0$ | Exact Fock `(12,12)` vs. TD-NGSMPS ($\chi=8$) | `1.5 s` / `5.3 s` | `3.23e-2` | $\mathrm{RMS}\lvert \Delta\langle\sigma_z^1\rangle\rvert = 0.0437$; $\max S = 1.46\,\mathrm{bits} > N/2$; $\max\langle a_1^\dagger a_1\rangle = 0.229 / 0.231$ |
| $N = 4$ | $1.0$ | Exact Fock `(4,8,5,4)` & local $n_{\mathrm{cut}}=6$ vs. TD-NGSMPS | `3.9 s` / `12.0 s` / `11.8 s` | `1.24e-4` | $\mathrm{RMS}\lvert \Delta\langle\sigma_z\rangle\rvert \le 2\times 10^{-4}$; $\max S = 0.366\,\mathrm{bits}$; HP stable ($\max\mathrm{Re}\,\lambda = 0$) |
| $N = 4$ | $6.0$ | Local $n_{\mathrm{cut}}=6, 8, 10$ vs. collective `(5,28,7,5)` & TD-NGSMPS | `14.8–54.0 s` / `22.5 s` / `11.4 s` | `4.56e-2` | $S(400\,\mu\mathrm{s}) = 5.13\,\mathrm{bits}$ ($n_{\mathrm{cut}}=8$); $\max\bar{n}_1 = 8.03 / 8.27$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$) |
| $N = 16$ | $1.0$ | Zero-cutoff TD-NGSMPS ($\chi=16$) | `66.8 s` | `9.80e-3` | $\langle\sigma_z^1\rangle \in [0.997, 1.000]$, $\langle\sigma_z^8\rangle \in [0.951, 1.000]$, $\max\bar{n}_5 = 0.13$, HP stable |
| $N = 16$ | $6.0$ | Zero-cutoff TD-NGSMPS ($\chi=24$) | `174.5 s` | `3.26` (`3.25%` of $E_0$) | $\langle\sigma_z^1\rangle: 1 \to 0.62\text{–}0.67$; $\langle\sigma_z^8\rangle: 1 \to 0.018$ by $60\,\mu\mathrm{s}$; $\max\bar{n}_5 = 11.18$, $\max\bar{n}_6 = 3.94$, $\max N_{\mathrm{ph}} = 15.64$; HP unstable ($\max\mathrm{Re}\,\lambda = 31.04\,\mathrm{ms}^{-1}$) |

</details>
