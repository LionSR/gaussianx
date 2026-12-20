# Dicke and Dicke–Ising Models (`arXiv:2607.17934`)

Reproduction of the 7 numerical figures (Figs. 2–8; Fig. 1 is a schematic) in:

> J. P. Mendonça, Y. Wang, and K. Jachymski, *Variational non-gaussian approach to interacting spin-boson models*, [arXiv:2607.17934](https://arxiv.org/abs/2607.17934) (2026).

## Running the reproduction

Run all 5 compute stages and render Figs. 2–8 (cached in `data/*.nc`, `data/fig5_conv_runtime.npz` and `data/summary.json`):

```sh
OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --workers 8
```

Re-render all vector PDFs and WebP docs assets from cached data in ~7.5 s:

```sh
OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --plot-only
```

Run a subset of stages (`1` = Fig. 2 pure Dicke, `2` = Fig. 3a Gaussian phase diagram, `3` = multi-$N$ 4-regime sweep for Figs. 3b–e, 4, 5a, 7, 8, `4` = Fig. 5b–c convergence & runtime, `5` = Fig. 6 Fock truncation):

```sh
OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --stages 1,2,5 --workers 4
```

## Reusable library modules

- `gaussianx.models.dicke_ising` (Layer 4, pure JAX/NumPy, zero `tn`/`quimb` imports): `DickeIsingModel`, exact MFT and analytical phase-boundary formulas (`dicke_mft_observables`, `dicke_ising_fm_critical_g`, `dicke_ising_tricritical_point`, `dicke_ising_afm_spinodal_g`, `gaussian_effective_energy_curve`), compiled JAX `minimizers.lbfgs` bosonic optimizer, backend-agnostic `solve_dicke_ising_ngs`, symmetric-$S$ Dicke solvers (`exact_dicke_spin_solver`, `solve_dicke_exact`), and small-$N$ Fock ED (`solve_dicke_ising_fock_exact`).
- `gaussianx.tn.dicke_ising` (optional `[tn]` adapter): exact real `float64` FSA MPOs (`build_dicke_ising_effective_mpo` with $D_{\mathrm{MPO}} \le 7$; `build_dicke_ising_spin_boson_mpo` with $D_{\mathrm{MPO}} \le 5$), single-pass $O(N \chi^3)$ canonical MPS moment sweeps (`dicke_ising_mps_moments`), `make_dicke_ising_dmrg_spin_solver`, `solve_dicke_ising_reference_dmrg`, and `solve_ising_mixed_field_dmrg`.

## Measured compute & key numbers

Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, 8 parallel workers for multi-$N$ sweeps): `3,229.9 s` total (`3,222.5 s` compute across all 5 cached stages at full published $N = 10\text{–}100$ + `7.5 s` plotting and WebP export).

| Figure | Regime / Target | `gaussianx` result |
|---|---|---|
| Fig. 2 | Pure Dicke ($J = 0$, $N = 10\text{–}100$, $g \in [0.2, 0.8]$) | Exact MFT at $g = 0.8$: $E_0/N = -0.737656$, $\langle n \rangle/N = 0.542344$ (flags App. A Eq. A2 factor-of-2 typo), $\lvert m_z \rvert = 0.195313$; $N = 100$ $\max\lvert\Delta E\rvert/N = 8.98 \times 10^{-5}$; `quimb` DMRG vs symmetric-$S$ agrees to `8.68e-14` (NGS) / `1.55e-11` (Ref). |
| Fig. 3 | Phase diagram & $N = 100$ cuts | Located numerically: $g_c(0.8) = 1.0213$, $g_c(-0.8) = 0.7910$, upper edge of AFM-SP coexistence at $J = -0.3$: $g = 0.3278$. Closed-form expressions, drawn dashed and not computed by the scan: tricritical point $(0.5, \sqrt{3}/2 = 0.8660)$, $g_c(0.4) = \sqrt{0.65} = 0.8062$, AFM spinodal $g = 0.3028$ at $J = -0.3$. |
| Figs. 4 & 8 | Per-spin error $\lvert E_0 - E_0^{\mathrm{ref}} \rvert / N$ ($N = 10 \to 100$) | $J = 0.4$: $4.04 \times 10^{-3} \to 1.78 \times 10^{-4}$ (max); $J = 0.8$: $6.05 \times 10^{-3} \to 4.50 \times 10^{-4}$; $J = -0.3$: $2.95 \times 10^{-3} \to 3.47 \times 10^{-4}$; $J = -0.8$: $8.63 \times 10^{-3} \to 2.72 \times 10^{-4}$ (`1.38e-4` at $g = 0.7$, `2.01e-5` at $g = 0.9$). |
| Figs. 5 & 7 | Bond dimension $\chi$, convergence & runtime | NGS $\chi \le 18, 19, 69, 25$ vs Ref $\chi \le 38, 43, 192, 104$ across $J = 0.4, 0.8, -0.3, -0.8$ (192 is the reference cap `ref_max_bond`, reached at 3 of 147 points at $J = -0.3$); exponential outer convergence to `< 1e-8` in `6–12` steps; `max_tail <= 7.53e-9`. |
| Fig. 6 | Boson truncation ($N = 40, J = 0.8, g = 1.2$) | $\lvert E_{40} - E_{60} \rvert = 1.609$, $\lvert E_{60} - E_{80} \rvert = 0.155$, $\lvert E_{80} - E_{100} \rvert = 4.34 \times 10^{-4}$, $\lvert E_{100} - E_{120} \rvert = 9.57 \times 10^{-9}$, $\lvert E_{120} - E_{160} \rvert = 2.63 \times 10^{-13}$. |
