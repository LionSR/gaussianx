# Figure reproduction

Run from the repository root. [`environment/README.md`](../../environment/README.md) gives the setup and the command prefix.

```sh
F=benchmarks/gaussian_cooling/code/figure-reproduction
python $F/figures_2503_24330.py                                 # figures and comparison from the saved data
python $F/figures_2503_24330_variational.py
python $F/figures_2606_20551.py
python $F/figures_2606_20551_circuits.py
python $F/reproduce_2503_24330.py --stage run --workers 8       # all points
python $F/reproduce_2503_24330.py --stage run --shard 0 192     # one of 192 jobs
python $F/reproduce_2503_24330.py --stage run --figures 3 4 7   # chosen figures
python $F/reproduce_2503_24330.py --stage collect               # write the tables
python $F/reproduce_2606_20551.py --stage run --figures 8 N-time
python $F/reproduce_2606_20551.py --stage collect
python $F/reproduce_2503_24330_variational.py --stage run --workers 8
python $F/reproduce_2503_24330_variational.py --stage collect
python $F/reproduce_2606_20551_circuits.py --stage run --shard 0 64
python $F/reproduce_2606_20551_circuits.py --stage collect
python $F/digitize_2503_24330.py <source directory of the paper>
python $F/digitize_2606_20551.py <source directory of the paper>
```

The `figures_*.py` scripts draw the figures in the layout of the papers. They share `paper_figures.py` (input, comparison, page layout) and `adiabatic.py` (analytical energies of the second paper). The output in `figures/` is committed because the website links to it.

| Paper | Figure | Output in `figures/` | Input in `data/` | Status |
|---|---|---|---|---|
| 2503.24330 | 2 | `fig2_state_preparation.pdf` | `2503_24330/variational.csv` | reproduced |
| 2503.24330 | 3 | `fig3_single_time.pdf` | `2503_24330/modes.nc` | reproduced with $t=20$ (authors' scripts) |
| 2503.24330 | 4, 7, 8 | `fig4_7_8_frequencies.pdf` | `2503_24330/modes.nc` | reproduced |
| 2503.24330 | 5, 6 | `fig5_6_theta.pdf` | `2503_24330/totals.csv` | reproduced |
| 2503.24330 | 9, 10 | `fig9_10_many_frequencies.pdf` | `2503_24330/totals.csv`, `pairs.csv` | reproduced |
| 2503.24330 | 11 | `fig11_noise.pdf` | `2503_24330/modes.nc`, `totals.csv` | reproduced with $t=50$ (authors' scripts) |
| 2503.24330 | 12 | `fig12_noise_many_frequencies.pdf` | `2503_24330/modes.nc`, `totals.csv` | reproduced with 100 cycles in total (authors' scripts) |
| 2503.24330 | 13 | `fig13_optimal_cooling.pdf` | `2503_24330/variational.csv` | reproduced with $\Delta=0.991$, $t=3.27$ (fitted); these are not optimal |
| 2503.24330 | 14–17 | `fig14_17_optimized.pdf` | `2503_24330/variational.csv`, `optima.csv` | reproduced; our cooling minima in Fig. 14 are lower, and the narrow minima of Fig. 17 are less deep |
| 2503.24330 | 18 | `fig18_noise.pdf` | `2503_24330/variational.csv` | reproduced with four times the noise rate |
| 2503.24330 | 19, 20 | `fig19_20_environment.pdf` | `2503_24330/environment.nc` | trends only, parameters not stated |
| 2503.24330 | 21, 22 | `fig21_22_reoptimized.pdf` | `2503_24330/variational.csv` | 22 reproduced; 21 not reproduced |
| 2503.24330 | 23 | `fig23_size.pdf` | `2503_24330/variational.csv` | reproduced with $nn=1$ (the caption states $nn=2$) |
| 2606.20551 | 1 | `randomized_fig1_cooling_adiabatic.pdf` | `2606_20551/curves.csv` | reproduced with the window $f(\theta)$ of Fig. 10 (inferred); the contour is shifted by up to $0.02\pi$, and the cooling region in (d) is smaller |
| 2606.20551 | 2 | `randomized_fig2_cooling_qaoa.pdf` | `2606_20551/variational.nc` | overall shape reproduced; cooling uses the weak-coupling energy and $g=0.1$ (both inferred), outside the range of that formula; published QAOA energies need less noise than the text states, about that of one layer |
| 2606.20551 | 4 | `randomized_fig4_optimal_energy.pdf` | `2606_20551/curves.csv`, `ramps.csv` | adiabatic curves reproduced; published cooling points 0.03 to 0.33 lower in $\log_{10}e$, cause unknown |
| 2606.20551 | 5 | `randomized_fig5_finite_size.pdf` | `2606_20551/ramps.csv` | reproduced for $N=1000$; for smaller $N$ up to $0.05$ lower in $\log_{10}e$, and within $0.014$ with the duration that is best for $N=1000$ |
| 2606.20551 | 6 | `randomized_fig6_surfaces.pdf` | `2606_20551/variational.nc` | overall shape reproduced; cooling uses the weak-coupling energy and $g=0.1$ (both inferred), outside the range of that formula; published QAOA energies need less noise than the text states, about that of one layer |
| 2606.20551 | 8 | `randomized_fig8_spacing.pdf` | `2606_20551/curves.csv` | reproduced with the frequencies centered in the window |
| 2606.20551 | 9 | `randomized_fig9_noise.pdf` | `2606_20551/curves.csv` | (b, c) reproduced; (a) published points up to 0.08 lower in $\log_{10}e$, cause unknown |
| 2606.20551 | 10 | `randomized_fig10_few_frequencies.pdf` | `2606_20551/curves.csv` | reproduced |
| 2606.20551 | 11 | `randomized_fig11_ramp_time.pdf` | `2606_20551/ramps.csv` | reproduced within $0.005$ in $\log_{10}e$ |
| not in a paper | scaling with $N$ | `randomized_scaling_with_n.pdf` | `2606_20551/sizes.csv` | additional calculation |

## Settings that differ from the captions

The grids `3-scripts`, `11-scripts` and `12-scripts` use the settings in the authors' scripts.

| Figure of 2503.24330 | Caption | Scripts |
|---|---|---|
| 3 | $t=10$ | $t=20$ |
| 11 | $t=20$, five values of $\kappa$ for four curves | $t=50$, $\kappa/g^2=0, 0.1, 0.3, 1$ |
| 12 | 100 sweeps, noise on chain and bath (text) | 100 cycles in total, noise on the chain only |

Two settings of 2503.24330 come from the published curves and not from scripts: $\Delta=0.991$ and $t=3.27$ in Fig. 13, and four times the noise rate in Fig. 18. The times printed in Table II are half of the cycle time.

In Fig. 8 of 2606.20551 the frequencies have the exact spacing $x\gamma_0$. The caption does not state their position. The published curve fits frequencies centered in the window.
