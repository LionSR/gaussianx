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

A point is converged when the change of the steady state under one more pass, divided by $1-e^{-\alpha LR}$, is below $10^{-6}$. All rows satisfy this.

## `2606_20551/`

| File | Content | Written by | Used for |
|---|---|---|---|
| `curves.csv` | Energies, with the range of 20 random sequences for Figs. 8 and 9 | `reproduce_2606_20551.py --stage collect` | Figs. 4, 8–10 |
| `sizes.csv` | Energies and total times against $N$ | same | scaling with $N$ |
| `published.csv` | Points of the published vector graphics | `digitize_2606_20551.py` | all |
| `comparison.csv`, `summary.csv` | Calculated minus published, per point and per curve | `figures_2606_20551.py` | record |
