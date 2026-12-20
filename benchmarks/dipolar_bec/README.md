# Self-Bound States of Dipolar Bose–Einstein Condensates (`arXiv:2002.11298`)

Recomputes all six numerical figures of Y. Wang, L. Guo, S. Yi, and T. Shi, *Theory for self-bound states of dipolar Bose–Einstein condensates*, Phys. Rev. Research **2**, 043074 (2020), [`arXiv:2002.11298`](https://arxiv.org/abs/2002.11298), using `gaussianx.models.dipolar_bec`.

## Running the reproduction

```sh
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/dipolar_bec/reproduce_2002_11298.py
```

To regenerate plots from the cached `data_2002_11298.nc` dataset without recomputing:

```sh
OMP_NUM_THREADS=2 .venv/bin/python benchmarks/dipolar_bec/reproduce_2002_11298.py --plot-only
```

## Outputs

- `data_2002_11298.nc`: cached numerical arrays for Figs. 1–6 (NetCDF with named dimensions).
- `dy162_critical_number.csv`, `fig6_peak_densities.csv`, `timing_2002_11298.json`: exported summary tables and wall-clock timings.
- `repro_2002_fig{1..6}.pdf`: publication-quality PDF figures exported via `gaussianx.plotting.savefig`.
- `docs/assets/benchmarks/wang_2020_dipolar_bec/{orig,repro}_2002_fig{1..6}.webp`: side-by-side web assets wired into `docs/benchmarks/bosonic_geometry/wang_2020_dipolar_bec.yml`.
