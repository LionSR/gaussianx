# Figure reproduction

Run from the repository root. [`environment/README.md`](../../environment/README.md) gives the setup and the command prefix.

```sh
F=benchmarks/gaussian_cooling/code/figure-reproduction
python $F/figures_2503_24330.py                                 # figures and comparison from the saved data
python $F/figures_2606_20551.py
python $F/reproduce_2503_24330.py --stage run --workers 8       # all points
python $F/reproduce_2503_24330.py --stage run --shard 0 192     # one of 192 jobs
python $F/reproduce_2503_24330.py --stage run --figures 3 4 7   # chosen figures
python $F/reproduce_2503_24330.py --stage collect               # write the tables
python $F/reproduce_2606_20551.py --stage run --figures 8 N-time
python $F/reproduce_2606_20551.py --stage collect
python $F/digitize_2503_24330.py <source directory of the paper>
python $F/digitize_2606_20551.py <source directory of the paper>
```

The two `figures_*.py` scripts are grouped wrappers: each one draws all figures of one paper in the layout of the paper. The output in `figures/` is committed because the website links to it.

| Paper | Figure | Output in `figures/` | Input in `data/` | Status |
|---|---|---|---|---|
| 2503.24330 | 3 | `fig3_single_time.pdf` | `2503_24330/modes.nc` | reproduced with $t=20$ (authors' scripts) |
| 2503.24330 | 4, 7, 8 | `fig4_7_8_frequencies.pdf` | `2503_24330/modes.nc` | reproduced |
| 2503.24330 | 5, 6 | `fig5_6_theta.pdf` | `2503_24330/totals.csv` | reproduced |
| 2503.24330 | 9, 10 | `fig9_10_many_frequencies.pdf` | `2503_24330/totals.csv`, `pairs.csv` | reproduced |
| 2503.24330 | 11 | `fig11_noise.pdf` | `2503_24330/modes.nc`, `totals.csv` | reproduced with $t=50$ (authors' scripts) |
| 2503.24330 | 12 | `fig12_noise_many_frequencies.pdf` | `2503_24330/modes.nc`, `totals.csv` | reproduced with 100 cycles in total (authors' scripts) |
| 2503.24330 | 2, 13–23 | none | none | not calculated |
| 2606.20551 | 4 | `randomized_fig4_optimal_energy.pdf` | `2606_20551/curves.csv` | cooling only; published points 0.03 to 0.33 lower in $\log_{10}e$, cause unknown |
| 2606.20551 | 8 | `randomized_fig8_spacing.pdf` | `2606_20551/curves.csv` | reproduced with the frequencies centered in the window |
| 2606.20551 | 9 | `randomized_fig9_noise.pdf` | `2606_20551/curves.csv` | (b, c) reproduced; (a) published points up to 0.08 lower in $\log_{10}e$, cause unknown |
| 2606.20551 | 10 | `randomized_fig10_few_frequencies.pdf` | `2606_20551/curves.csv` | reproduced |
| 2606.20551 | other figures | none | none | not calculated |
| not in a paper | scaling with $N$ | `randomized_scaling_with_n.pdf` | `2606_20551/sizes.csv` | additional calculation |

## Settings that differ from the captions

The grids `3-scripts`, `11-scripts` and `12-scripts` use the settings in the authors' scripts.

| Figure of 2503.24330 | Caption | Scripts |
|---|---|---|
| 3 | $t=10$ | $t=20$ |
| 11 | $t=20$, five values of $\kappa$ for four curves | $t=50$, $\kappa/g^2=0, 0.1, 0.3, 1$ |
| 12 | 100 sweeps, noise on chain and bath (text) | 100 cycles in total, noise on the chain only |

In Fig. 8 of 2606.20551 the frequencies have the exact spacing $x\gamma_0$. The caption does not state their position. The published curve fits frequencies centered in the window.
