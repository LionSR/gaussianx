# Cooling a fermion chain with a bath that is reset (`arXiv:2503.24330`)

Comparison with D. Molpeceres, S. Lu, J. I. Cirac, and B. Kraus, *Quantum algorithms for cooling: a simple case study*, Phys. Rev. Research **7**, 033162 (2025), [arXiv:2503.24330v2](https://arxiv.org/abs/2503.24330v2), Sec. V (Figs. 3–12). Dissipative state preparation (Fig. 2) and the variational optimization (Sec. VI, Figs. 13–23) are not calculated. The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2025_cooling/) shows each figure next to the published one and lists the differences.

## Library code

- `gaussianx.gaussian.lindblad`: finite-time maps $\Gamma\mapsto X\Gamma X^\dagger+Y$ for a quadratic Hamiltonian with linear jump operators (`GaussianChannel`, `linear_channel`, `spectral_channel`, `depolarizing_channel`).
- `gaussianx.operator.QuadraticFermion.bloch_matrices`: momentum blocks of a quadratic Hamiltonian on a lattice.
- `gaussianx.models.gaussian_cooling`: the chain and its bath as a ladder with two sites per cell, `cooling_channel` for all cycles, and `averaged_rates` for weak coupling.

## Run

```sh
python benchmarks/gaussian_cooling/reproduce_2503_24330.py --stage run --workers 8      # all points
python benchmarks/gaussian_cooling/reproduce_2503_24330.py --stage run --shard 0 192    # one of 192 jobs
python benchmarks/gaussian_cooling/reproduce_2503_24330.py --stage run --figures 3 4 7  # chosen figures
python benchmarks/gaussian_cooling/reproduce_2503_24330.py --stage collect              # write the tables
python benchmarks/gaussian_cooling/figures_2503_24330.py                                # comparison and figures
python benchmarks/gaussian_cooling/digitize_2503_24330.py <source directory>            # published curves
```

## Settings

The grids `3-scripts` and `11-scripts` use the settings in the authors' scripts, which differ from the captions.

| Figure | Caption | Scripts |
|---|---|---|
| 3 | $t=10$ | $t=20$ |
| 11 | $t=20$, five values of $\kappa$ for four curves | $t=50$, $\kappa/g^2=0, 0.1, 0.3, 1$ |

A point is converged when the change of the steady state under one more pass, divided by $1-e^{-\alpha LR}$, is below $10^{-6}$. All saved rows satisfy this. An empty `alpha` in `totals.csv` means that one pass contracts below the smallest double-precision number.

CPU only, JAX `float64`, one thread per process. Three batch jobs allocated 102 core-hours, including a first run that was cancelled, tests with other settings that are not shown, and points on one node that ran about four times slower than elsewhere. About 1.5 process-hours ran on a 10-process workstation. Fig. 10(a) takes most of the time: one point with 4,900 sites and 980 frequencies needs about 650 s for two draws. All 200-site figures together take a few minutes.

## Files

- `data/totals.csv`: total relative energy and slowest rate per elementary cycle, one row per point and draw.
- `data/modes.nc`: energies and rates of every mode for the chains of 200 sites in Figs. 3, 4, 7, 8, 11 and 12.
- `data/pairs.csv`: relative energies at $k=N/8$ and $N/4$ for Fig. 10(b).
- `data/published.csv`: points of the published vector graphics.
- `data/comparison.csv`, `data/summary.csv`: signed differences (calculated minus published) per point and per curve.
- `fig*.pdf`: figures in the layout of the paper.

# Random bath frequencies and times (`arXiv:2606.20551`)

Comparison with D. Molpeceres, S. Lu, J. I. Cirac, and B. Kraus, *Benchmark of quantum algorithms for ground state preparation in the presence of noise*, [arXiv:2606.20551v1](https://arxiv.org/abs/2606.20551v1): the cooling points of Fig. 4 and Figs. 8–10. Adiabatic preparation, QAOA and optimized cooling are not calculated. See the [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2026_randomized_cooling/).

The average over random cycles is a linear map of the covariance matrix (`lindblad.MeanChannel`, `gaussian_cooling.mean_cycle`), so the mean energy needs no sampling.

```sh
python benchmarks/gaussian_cooling/reproduce_2606_20551.py --stage run --workers 8         # all curves
python benchmarks/gaussian_cooling/reproduce_2606_20551.py --stage run --figures 8 N-time  # chosen curves
python benchmarks/gaussian_cooling/reproduce_2606_20551.py --stage collect                 # write the tables
python benchmarks/gaussian_cooling/figures_2606_20551.py                                   # comparison and figures
python benchmarks/gaussian_cooling/digitize_2606_20551.py <source directory>               # published curves
```

The frequencies of Fig. 8 have the exact spacing $x\gamma_0$ and are centered in the window. The caption does not state the position; the published curve fits this choice.

- `data_2606_20551/curves.csv`: energies of Figs. 4 and 8–10, with the range of 20 random sequences for Figs. 8 and 9.
- `data_2606_20551/sizes.csv`: energies and total times against $N$.
- `data_2606_20551/published.csv`, `comparison.csv`, `summary.csv`: published points and differences.
- `randomized_*.pdf`: figures in the layout of the paper.
