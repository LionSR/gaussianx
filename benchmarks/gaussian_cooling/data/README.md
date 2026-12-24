# Data

Everything is stored in this folder. Energies are relative energies $e=(E-E_{\rm GS})/|E_{\rm GS}|$ unless stated otherwise.

## `2503_24330/`

| File | Content | Written by | Used for |
|---|---|---|---|
| `totals.csv` | Total relative energy and slowest rate per elementary cycle, one row per point and draw. An empty `alpha` means that one pass contracts below the smallest double-precision number | `reproduce_2503_24330.py --stage collect` | Figs. 5, 6, 9–12 |
| `modes.nc` | Energies and rates of every mode for the chains of 200 sites | same | Figs. 3, 4, 7, 8, 11, 12 |
| `pairs.csv` | Relative energies at $k=N/8$ and $N/4$ | same | Fig. 10(b) |
| `published.csv` | Points of the published vector graphics | `digitize_2503_24330.py` | all |
| `comparison.csv`, `summary.csv` | Calculated minus published, per point and per curve | `figures_2503_24330.py` | record |
| `variational.csv` | Curves of the optimized protocols; `13-optimum`, `16-table`, `18-total` and `environment-only` are additional runs | `reproduce_2503_24330_variational.py --stage collect` | Figs. 2, 13–18, 21–23 |
| `optima.csv` | Energy, parameters, convergence flag and number of starts at the lowest minimum, one row per optimization. $\lambda_j$ and $\mu_j$ are ordered by increasing $j$ | same | Figs. 13–23 |
| `environment.nc` | Energy against the gap and the polarization of the environment | same | Figs. 19, 20 |
| `comparison_variational.csv`, `summary_variational.csv` | As above, for the optimized protocols | `figures_2503_24330_variational.py` | record |

A point is converged when the change of the steady state under one more pass, divided by $1-e^{-\alpha LR}$, is below $10^{-6}$. All rows satisfy this.

## `2606_20551/`

| File | Content | Written by | Used for |
|---|---|---|---|
| `curves.csv` | Energies, with the range of 20 random sequences for Figs. 8 and 9 | `reproduce_2606_20551.py --stage collect` | Figs. 1, 4, 8–10 |
| `sizes.csv` | Energies and total times against $N$ | same | scaling with $N$ |
| `published.csv` | Points of the published vector graphics | `digitize_2606_20551.py` | all |
| `comparison.csv`, `summary.csv` | Calculated minus published, per point and per curve | `figures_2606_20551.py` | record |
| `ramps.csv` | Energy without noise after the linear ramp against its duration | `reproduce_2606_20551_circuits.py --stage collect` | Figs. 4, 5, 11 |
| `variational.nc` | Energies of optimized cooling and QAOA with random deviations of the parameters, the best parameters and the convergence flag. `e_cooling` is the weak-coupling energy, `e_cooling_channel` the exact one for the same parameters, and `e_exact` the minimum of the exact energy with couplings up to 0.3 | same | Figs. 2, 6 |
| `coupling_bounds.csv` | Minimum of the exact cooling energy at $\kappa=10^{-2}$ for five bounds on the couplings, and whether the best start converged | same | record |
| `published_maps.nc` | Energy differences read from the colors of the published maps | `digitize_2606_20551.py` | Figs. 1, 2 |
| `comparison_circuits.csv`, `summary_circuits.csv`, `summary_maps.csv` | Calculated minus published, per point, per curve and per map | `figures_2606_20551_circuits.py` | record |
