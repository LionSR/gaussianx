# Continuum LLP Bose Polaron, Efimov Clusters & Beyond-Bogoliubov Phase Diagram

Comparison with the numerical figures and tables of:
1. **Christianen, Cirac & Schmidt**, *From Efimov physics to the Bose polaron using Gaussian states*, Phys. Rev. A **105**, 053302 (2022), [arXiv:2108.03175](https://arxiv.org/abs/2108.03175).
2. **Christianen, Cirac & Schmidt**, *Phase diagram for strong-coupling Bose polarons*, SciPost Phys. **16**, 067 (2024), [arXiv:2306.09075](https://arxiv.org/abs/2306.09075).
3. **Shchadilova, Schmidt, Grusdt & Demler**, *Quantum dynamics of ultracold Bose polarons*, Phys. Rev. Lett. **117**, 113002 (2016), [arXiv:1604.06469](https://arxiv.org/abs/1604.06469).

Results and their comparison with the papers are on the [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/).

## Scripts and outputs

| Script | Cached data | PDFs |
|:--|:--|:--|
| [`efimov_and_clusters.py`](efimov_and_clusters.py) | `fig1_efimov_table.csv`, `fig1_clusters.csv` | `fig_2108_2_coopbind.pdf`, `fig_2108_3_clustersize.pdf`, `fig_2108_4_coopekin.pdf` |
| [`polaron_phase_maps.py`](polaron_phase_maps.py) | `fig2_polaron_phase_map.csv`, `fig3_polaron_cuts.csv` | `fig_2108_6_lics_z.pdf`, `fig_2108_7_colmech.pdf`, `fig_2108_8_lics_e.pdf`, `fig_2108_9_lina.pdf` |
| [`beyond_bogoliubov_phase.py`](beyond_bogoliubov_phase.py) | `fig_2306_9_12_landau.nc`, `fig4_beyond_bogoliubov.csv` | `fig_2306_9_landau_noU.pdf`, `fig_2306_10_landau_U.pdf`, `fig_2306_11_phasediag.pdf`, `fig_2306_12_massdiag.pdf` |
| [`repro_2306_part1.py`](repro_2306_part1.py) | `data_2306_part1.nc` | `fig_2306_2_infmass.pdf`, `fig_2306_3_ansatz_cmp.pdf`, `fig_2306_4_clusterwf.pdf`, `fig_2306_13_app_wf.pdf`, `fig_zero_density_tangent.pdf` |
| [`repro_2306_part2.py`](repro_2306_part2.py) | `data_2306_fig1_7.nc`, `data_2306_fig5.nc`, `data_2306_fig6.nc`, `data_2306_fig8.nc` | `fig_2306_1_overview.pdf`, `fig_2306_5_cs_gs_de.pdf`, `fig_2306_6_lics_phase.pdf`, `fig_2306_7_stab_diag.pdf`, `fig_2306_8_gs_vs_de.pdf` |
| [`reproduce_1604_06469.py`](reproduce_1604_06469.py) | `data_1604_06469.nc`, `published_1604_06469.nc` (from [`digitize_1604_06469.py`](digitize_1604_06469.py)), `fig1_1604_lines.csv`, `fig2_1604_cuts_summary.csv`, `fig3_1604_phonon_number.csv`, `shift_1604_scan.csv`, `data_1604_06469_tmatrix.nc`, `fig4_1604_tmatrix.csv`, `fig4_1604_tmatrix_convergence.csv` | `repro_1604_fig1_spectrum_map.pdf`, `repro_1604_fig2_spectral_cuts.pdf`, `repro_1604_fig3_phonon_number.pdf`, `repro_1604_fig4_method_comparison.pdf` |
| [`bench_fig5_beyond_bogoliubov_full.py`](bench_fig5_beyond_bogoliubov_full.py) | `fig5_beyond_bogoliubov_curves.csv`, `fig5_beyond_bogoliubov_profiles.csv` (each feeds a card of the website gallery), `fig5_zero_density_tangent.csv` | `fig5_beyond_bogoliubov_full.pdf` |

All scripts support `--plot-only` to redraw the PDFs from the cached CSV and NetCDF files in a few seconds. The scripts for `2108.03175` and `2306.09075`, except `bench_fig5_beyond_bogoliubov_full.py`, also write the images of the benchmark page.

## Run commands

From the repository root (CPU, x64):

~~~sh
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/efimov_and_clusters.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/polaron_phase_maps.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/beyond_bogoliubov_phase.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/repro_2306_part1.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/repro_2306_part2.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -m pytest test/variational/test_bose_polaron.py -v
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/reproduce_1604_06469.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -m pytest test/variational/test_bose_polaron_dynamics.py -v
~~~

Drop `--plot-only` to recompute any figure's numerical dataset from scratch.

## Reusable library primitives (`gaussianx.models.bose_polaron`)

All continuum physics and solvers live in JAX and NumPy, with Bessel functions from SciPy, inside [`src/gaussianx/models/bose_polaron/`](../../src/gaussianx/models/bose_polaron/):

- `SphericalMomentumGrid`: Gauss–Legendre, exponential log-mapped, and composite piecewise Gauss–Legendre radial grids on $[0, \Lambda]$.
- `SphericalBosePolaron`, `efimov_trimer_threshold`, `solve_vacuum_cluster`, `solve_bose_polaron`, `refine_polaron_instability_a`: spherical-wave Bogoliubov + quartic Lee–Low–Pines recoil solvers (`2108.03175`).
- `LandauBosePolaron`, `gaussian_repulsion_mU`: analytical Landau beyond-Bogoliubov model (`2306.09075` Sec. 6).
- `BeyondBogoliubovBosePolaron`, `gaussian_attraction_mug`: full finite-range $V_{IB} + V_{BB}$ CS / GS / DE solvers (`2306.09075` Figs. 1–8 & App. C Fig. 13). `zero_density_tangent.py` in this folder compares the tangent spaces of Gaussian and coherent states with exact two-boson dynamics, using `gaussianx.observable.tangent`.
- `quench_dynamics`: `BosePolaronQuenchModel` (polaron branches, bound states, dimer at the cutoff), `coherent_quench` (exact propagation of the linear coherent-state equations), `chevy_hamiltonian`, `chevy_levels` and `chevy_quench`, `pair_propagator` and `tmatrix_spectra` (bare and first self-consistent T-matrix, `1604.06469` Figs. 1–4). Spectra use `gaussianx.observable.spectra.absorption`.
