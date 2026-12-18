# González-Tudela & Cirac (`1705.06673` & `1705.06677`) — 2D Structured Photonic Reservoirs

Strict 1-to-1 reproduction of both companion papers:

1. **A. González-Tudela & J. I. Cirac**, *Quantum Emitters in Two-dimensional Structured Reservoirs in the Non-Perturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017) ([arXiv:1705.06673](https://arxiv.org/abs/1705.06673), Figs. 1–3).
2. **A. González-Tudela & J. I. Cirac**, *Markovian and Non-Markovian Dynamics of Quantum Emitters coupled to Two-dimensional Structured Reservoirs*, Phys. Rev. A **96**, 043811 (2017) ([arXiv:1705.06677](https://arxiv.org/abs/1705.06677), Figs. 1–15).

All **18 / 18** figures (`3 / 3` PRL + `15 / 15` PRA) are reproduced deterministically using `gaussianx.models.structured_bath` (analytic complex elliptic-integral 1D/2D Green's functions and Riemann-sheet continuations, contour pole/branch-cut resolvers, exact FFT/Fourier single-excitation propagators, and Markovian/non-Markovian multi-emitter subradiance & superradiance solvers) orchestrated through `gaussianx.experiment`.

## Running

From the repository root:

```sh
PYTHONPATH="$PWD/src" JAX_ENABLE_X64=1 python benchmarks/structured_bath/reproduce_1705_06673.py --suite all
# Re-render all 18 PDFs and WebPs from cached stage runs:
PYTHONPATH="$PWD/src" JAX_ENABLE_X64=1 python benchmarks/structured_bath/reproduce_1705_06673.py --suite plot
```

## Outputs

- **PRL (`1705.06673`):** `repro_1705_06673_fig1.pdf` (2D dispersion & Van Hove DOS), `repro_1705_06673_fig2.pdf` (non-Markovian single-QE decay & anisotropic $512 \times 512$ cross emission), `repro_1705_06673_fig3.pdf` (2- and 4-QE directional emission and subradiant checkerboard photon trapping $|\Phi_{4,-}\rangle$).
- **PRA (`1705.06677`):** `repro_1705_06677_fig1.pdf`–`repro_1705_06677_fig15.pdf` (1D & 2D complex self-energies, Riemann-sheet contour decompositions, single-QE and two-QE Markovian/non-Markovian dynamics, diagonal pole scaling vs. analytic asymptotics, 4-QE trapping, $N_e = 1\text{–}15$ superradiance, and bath-loss sensitivity $\kappa$).
- **CSV / summary tables (`data/`):** `van_hove_decay_2d.csv`, `two_qe_subradiant_scaling.csv`, `four_qe_subradiance.csv`, `many_qe_superradiance.csv`, and `summary.json`.

## Quantitative Highlights

- **1D & 2D analytic self-energies:** Exact complex AGM elliptic-integral evaluation matches $N = 2048$ (1D) and $512 \times 512$ (2D) Brillouin-zone sums to `< 1e-12` (1D) and `< 1e-10` (2D).
- **2D two-QE subradiant pole scaling (`two_qe_subradiant_scaling.csv`, PRA Fig. 12):** Exact complex pole root $\Gamma_{\mathrm{sb}} / \Gamma_e$ agrees with the analytic logarithmic asymptotic formula to `< 5e-4` at $2n = 2$ and `< 2e-8` at $2n = 300$ ($g/J = 10^{-4}$).
- **Four-QE perfect subradiance (`four_qe_subradiance.csv`, PRL Fig. 3 / PRA Fig. 13):** Long-time trapped population $|C_4(tJ=1000)|^2$ matches the exact bound-state residue $|R_4|^2$ (`0.99502` vs. `0.99502` at $n = 1$; `0.92523` vs. `0.92456` at $n = 4$; `0.75084` vs. `0.74316` at $n = 8$).
- **Many-QE superradiance (`many_qe_superradiance.csv`, PRA Fig. 14):** Sub-linear non-Markovian superradiant enhancement $\Gamma_{N_e}/\Gamma_1$ reaches `4.613` ($g/J=0.05$), `3.887` ($g/J=0.075$), and `3.350` ($g/J=0.10$) at $N_e = 15$.

## Compute Resources

- **Hardware & precision:** Single Apple Silicon CPU workstation (`arm64`, JAX `float64`), peak RSS `580.8 MB`.
- **Wall-clock times (`data/summary.json`, cold start `158.07 s` total):**
  - Stage 1 (dispersion & self-energies, $N_k = 201$, $N_E = 1201$): `1.26 s`
  - Stage 2 (1D tight-binding bath, $L = 512$): `5.89 s`
  - Stage 3 (2D single-QE dynamics & $512 \times 512$ bath maps): `35.80 s`
  - Stage 4 (2D two-QE dynamics & pole scaling, $L = 512$, $2n \le 300$): `65.57 s`
  - Stage 5 (2D 4-QE trapping, $N_e \le 15$ superradiance & bath loss, $L = 512/256$): `31.93 s`
  - Plot rendering (`--suite plot`, all 18 PDFs + 220-DPI WebPs): `17.63 s`
