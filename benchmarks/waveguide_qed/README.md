# Nonperturbative Waveguide Quantum Electrodynamics (`arXiv:2105.08833`)

Reproduction and continuum-scattering extension of Y. Ashida, T. Yokota, A. İmamoğlu, and E. Demler, *Nonperturbative Waveguide Quantum Electrodynamics*, Phys. Rev. Research **4**, 023194 (2022) ([arXiv:2105.08833](https://arxiv.org/abs/2105.08833)).

## Physical model and library architecture

All calculations use the pure-JAX Layer-4 module **`gaussianx.models.waveguide_qed`**, reusing `gaussianx.quadrature` (Gauss–Hermite, Gauss–Legendre, and log-mapped grids), `gaussianx.fock` (`BosonFock` with `total_cutoff=True` and `fock.eigh`), `gaussianx.minimizers.lbfgs`, `gaussianx.solvers.bracketed`, and `gaussianx.dynamics` (`gl4_step`, `rk4_step`):

- **Asymptotically decoupled (AD) frame:** Diagonalizes the diamagnetic matrix $K_{kk'} = \delta_{kk'}\omega_k^2 + 2 g_k g_{k'}$ (`waveguide_ad_diagonalize`), applies the polaron unitary $\hat{U} = \exp(-i \hat{P}\hat{\Xi})$, and evaluates the exact vacuum-dressed potential $V_{\mathrm{eff}}(Q) = \langle 0 | V(Q + \hat{\Xi}) | 0 \rangle$ via Gauss–Hermite quadrature (`waveguide_effective_potential`, `double_well_effective_barrier`).
- **Real-symmetric parity-split few-photon ED:** Under the canonical phase rotation $\hat{b}_n = -i \tilde{b}_n$, all Wick normal-ordered powers $:\!\hat{\Xi}^l\!:$ are real symmetric `float64`. Combined with exact Sturm–Liouville parity interleaving and $\mathbb{Z}_2$ parity splitting on `BosonFock(M, N_c, total_cutoff=True)`, multi-cavity spectra and quenches converge in seconds on CPU across weak, ultrastrong (USC), deep strong (DSC), and extremely strong coupling (ESC) regimes.
- **Exact small-mode gauge checks, scattering, multi-emitter couplings, and circuit QED:** Includes independent Coulomb- and PZW-gauge reference solvers (`solve_waveguide_coulomb_reference`), two-level AD-RWA / AD-Rabi vs. Coulomb-RWA models (`solve_waveguide_two_level_models`), unitary nonperturbative single-photon scattering (`waveguide_single_photon_scattering`), real-time quenches (`evolve_waveguide_quench`), multi-emitter couplings (`two_emitter_waveguide_parameters`, `multi_emitter_waveguide_parameters`), and the gapless circuit-QED continuum Dyson–SCHA reentrant phase boundary (`circuit_qed_reentrant_phase`).

## Reproducing all calculations and figures

Run from the repository root (with the `[benchmarks]` extra installed):

```sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite all
```

Individual suites can also be run independently (`--suite static`, `--suite spectrum`, `--suite quench`, `--suite scattering`, `--suite plot`). Content-addressed intermediate runs are cached under `benchmarks/waveguide_qed/runs/` via `gaussianx.experiment.cache_or_run` (untracked in git). The script writes summary CSV tables and 9 publication PDFs (`repro_2105_*.pdf`) in this directory, plus 9 220-DPI gallery WebPs under `docs/assets/benchmarks/ashida_2022_waveguide_qed/`.

## Computational resources

All suites and figures were computed on a single **Apple Silicon CPU** in `float64` precision (measured via `compute_summary.csv`; total end-to-end runtime **54.6 s**, peak resident memory **2.21 GB**):

| Suite | Figures / Scope | Mode count & cutoffs | Hardware | Wall time | Peak RSS |
|---|---|---|---|---:|---:|
| `static` | Figs. 2, 4, 7, 9 (`fig_xi`, `fig_veff`, `fig_G12`, `fig_frg`) | $M_e = 10\text{–}15$, $N_c = 2$, $\alpha_c = 10$, $N_{\mathrm{grid}} = 141$; $M = 200$ circuit QED | Apple Silicon CPU (`float64`) | 4.31 s | 421.9 MB |
| `spectrum` | Figs. 3, 5, 10 (`fig_sp`, `fig_rwa_rev`, `fig_nc`) | $L = 19$ ($M_e = 10$), $N_c = 2$, $\alpha_c = 10\text{–}14$; $L = 13$ ($M_e = 7$), $N_c = 0\text{–}4$ | Apple Silicon CPU (`float64`) | 13.22 s | 558.5 MB |
| `quench` | Fig. 6(a–i) (`fig_quench`) + `gl4` verification | $L = 41$ ($M_e = 21$) DSC, $L = 21$ ($M_e = 11$) ESC, $N_c = 2$, $T = 300$ | Apple Silicon CPU (`float64`) | 16.95 s | 2153.5 MB |
| `scattering` | Single-photon AD vs. RWA + $N_b = 200$ continuum polaron | $M_e = 15$ scattering; $N_b = 200$ Gauss–Legendre continuum + `lbfgs` | Apple Silicon CPU (`float64`) | 7.61 s | 2210.2 MB |
| `plot` | 9 publication PDFs + 9 220-DPI gallery WebPs | All cached arrays rendered via `gaussianx.plotting` | Apple Silicon CPU (`float64`) | 12.47 s | 733.8 MB |

## Quantitative summary and regime notes

- **Exact three-gauge invariance (`test_waveguide_qed.py`):** On $M = 1$ harmonic matter, Coulomb, PZW dipole, and AD ground and first-excited energies match exact analytical polariton frequencies $\omega_\pm$ to $2.4 \times 10^{-14}$ and $2.6 \times 10^{-15}$. On $M = 1$ double-well matter ($g = 0.4$), all three gauges agree to $2.2 \times 10^{-11}$ (energy) and $< 10^{-9}$ (Coulomb photon count). At $g = 6.0$, AD with $N_c = 0$ is $> 78\times$ more accurate than $N_c = 2$ PZW/Coulomb ED, and AD with $N_c = 2$ is $> 1500\times$ more accurate.
- **Asymptotic photon decoupling (`fig_xi_photons.csv`, Fig. 2):** At $J = 0.2, v = 0.5, d = 1.2$, bare Coulomb photon occupancy grows to $\langle\hat{N}\rangle_{\mathrm{C}} = 17.19$ at $g/\omega_c = 50$, while AD-frame dressed photon occupancy drops smoothly as $\propto g^{-3}$ to $3.27 \times 10^{-7}$ for both lowest eigenstates.
- **Spectrum, BICs, and effective two-level models (`fig_rwa_comparison.csv`, `fig_nc_convergence.csv`, Figs. 3, 5, 10):** At $L = 19, J = 0.1, v = 0.5, d = 0.87$, exact parity-split ED resolves both the zero-anticrossing $\mathbb{Z}_2$-BIC ($g \in [1.0, 1.35]$) and the tiny-anticrossing quasi-BIC ($g \in [1.75, 2.18]$), with lowest gap $E_1 - E_{\mathrm{GS}} = 0.4872$ ($g = 1$) and $0.00691$ ($g = 5$). In Fig. 5(b), the AD Quantum Rabi model (`Eq. 39`) tracks full ED over 9 decades down to $7.98 \times 10^{-9}$ at $g = 13.5$, whereas naive Coulomb-RWA (`Eq. 36`) goes negative past $g \approx 1.44$ and literal Eq. (34) AD-RWA breaks down near $g \approx 6.1$. Across $g \in [0.1, 50]$ on $L = 13$, $N_c = 2$ agrees with $N_c = 4$ within $1.54\%$ worst-case relative error (`fig_nc_convergence.csv`).
- **Vacuum-dressed barrier (`fig_veff_barrier.csv`, Fig. 4):** For $J = 0.1, v = 0.5$, the barrier reaches $v_{\mathrm{eff,min}} = 0.08724$ at $d = 1.0$, and completely collapses ($v_{\mathrm{eff}} = 0$) across $g/\omega_c \in [0.464, 2.512]$ at $d = 0.6$ before restoring in the ESC limit.
- **Real-time quenches (`fig_quench_traces.csv`, Fig. 6):** Full $L = 41$ DSC and $L = 21$ ESC quenches reproduce ballistic light-cone emission at velocity $v_{\max} = J$, long-lived BIC/quasi-BIC oscillations, and ESC photon confinement around $x = 0$. Short-time `gl4_step` integration matches exact eigendecomposition to $1.35 \times 10^{-5}$ with energy drift $1.79 \times 10^{-11}$ and norm drift $7.70 \times 10^{-13}$. Note that our Coulomb-ED-verified initial occupations $n_{x=0}(0) = (0.162, 0.171, 1.336)$ match Fig. 2(c) quantitatively, whereas printed Fig. 6(d–f) starts at slightly shifted baselines ($\sim 0.45, 0.48, 1.145$).
- **Two-emitter couplings and circuit-QED reentrance (`fig_G12_two_emitter.csv`, `fig_frg_circuit_qed.csv`, Figs. 7, 9):** Two-emitter $\mu_{21}(r)$ and $m_{\mathrm{eff}}(r)$ match Fig. 7 quantitatively. For the gapless circuit-QED model ($E_C = 1, W = 30, \varphi_0 = 1$), the exact continuum AD Dyson–SCHA variational Gaussian boundary reproduces the sharp cusp right at $\eta = 1.0$ ($1/v_c = 173.19$ vs. published FRG-LPA $\approx 197$) and sharp reentrant delocalization for $\eta > 1$.
- **Single-photon scattering & $N_b = 200$ continuum polaron (`scattering_linewidth.csv`):** Exact AD scattering preserves unitarity $|t(\omega)|^2 + |r(\omega)|^2 = 1$ to $4.44 \times 10^{-16}$, matches Wigner–Weisskopf as $g \to 0$, and resolves strong-coupling red-shifts and quasi-BIC linewidth suppression. On an $N_b = 200$ Ohmic continuum ($\omega_{\min} = 0.04, \Omega_{\mathrm{UV}} = 4$), `lbfgs` variational polaron optimization automatically regularizes IR modes ($\xi_{\mathrm{IR}}^{\mathrm{opt}}/\xi_{\mathrm{IR}}^{\mathrm{can}} \approx 0.03\text{–}0.06$) while recovering canonical AD dressing in the UV, lowering the ground energy by $0.780, 0.303, 0.081$ at $\alpha = 0.15, 0.50, 1.20$.
