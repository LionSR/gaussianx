# Nonperturbative waveguide QED (arXiv:2105.08833)

Comparison with Y. Ashida, T. Yokota, A. İmamoğlu and E. Demler, *Nonperturbative waveguide quantum electrodynamics*, Phys. Rev. Research **4**, 023194 (2022), [arXiv:2105.08833v5](https://arxiv.org/abs/2105.08833v5). The model lives in `gaussianx.models.waveguide_qed`. The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/) shows each published figure next to the calculation.

## Run

```sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite all    # compute and plot
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite plot   # plot from saved runs
```

The suites `static`, `spectrum`, `quench` and `scattering` can be run separately. Each one sweeps its coupling grid in a single compiled map and stores arrays under `runs/`.

The suite `cutoff` evolves one quench at a chosen photon cutoff with a matrix-free Krylov propagator. It is not part of `all`, and `plot` uses whichever of its runs are saved:

```sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite cutoff --cutoff.protocol a --cutoff.n-photon-cutoff 6 --cutoff.t-max 21
```

Cutoff 6 on 41 cavities has 7.1 million basis states and is meant for a GPU.

## Status

| Figure | Calculation | Status |
|---|---|---|
| 2 | Dressed frequencies, displacements, photon numbers | Partial. The paper gives no array length. Panels (a, b) use 85 cavities, inferred from the height of the published displacements (`fig_xi_size_scan.csv`). |
| 3 | 42 excitations, 19 cavities, photon cutoff 2 | Partial. Compared by eye. Our level in closeup (a) crosses 1 at g ≈ 1.185, the published one near 1.11. |
| 4 | Barrier of the vacuum-dressed potential | Agrees by eye. Array length inferred. |
| 5 | Exact curve, rotating-wave and Rabi two-level models | Partial. The Rabi model agrees within 8% up to g = 11. Rotating-wave dots are 9–36% higher for g between 1 and 3.4. |
| 6 | Quench dynamics, 41 and 21 cavities | Open. Weights agree. The photon number at the emitter is converged in the photon cutoff to within 0.02 (change from 4 to 6 at most 0.018, 0.011, 0.00007, `fig_quench_cutoff.csv`) and still offset (0.147, 0.173, 1.336 at t = 0 against about 0.46, 0.5, 1.14). |
| 7 | Two-emitter coupling and effective mass | Agrees by eye. |
| 9 | Phase boundary of the circuit Hamiltonian | Open. A Gaussian ansatz replaces the functional renormalization group and agrees only in the position of the peak. |
| 10 | Convergence with the photon cutoff | Partial. The points without photons differ for g ≤ 1. |

`repro_2105_scattering_continuum.pdf` goes beyond the paper. It uses a two-level rotating-wave model and has not been compared with an exact calculation.

## Data

- `fig_*.csv` and `scattering_linewidth.csv` hold the plotted curves. `compute_summary.csv` lists the time and memory per suite.
- `published_fig5_digitized.csv` and `published_fig9_digitized.csv` were read from the published figures of arXiv:2105.08833v5 by locating the marker centers and curve pixels and mapping them through the axis ticks. The exact curve in Fig. 5 is the mean of two readings 26 pixels on either side of each dot, which reads low where the curve is steep.
