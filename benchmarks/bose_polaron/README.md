# Continuum LLP Bose Polaron, Efimov Clusters & Beyond-Bogoliubov Phase Diagram

Comparison with the numerical figures and tables of:
1. **Christianen, Cirac & Schmidt**, *From Efimov physics to the Bose polaron using Gaussian states*, Phys. Rev. A **105**, 053302 (2022), [arXiv:2108.03175](https://arxiv.org/abs/2108.03175) — **Table I + Figs. 2, 3, 4, 6, 7, 8, 9** (7/7 numerical figures + 1/1 numerical table; Figs. 1 & 5 are schematics).
2. **Christianen, Cirac & Schmidt**, *Phase diagram for strong-coupling Bose polarons*, SciPost Phys. **16**, 067 (2024), [arXiv:2306.09075](https://arxiv.org/abs/2306.09075) — **Figs. 1–13** (13/13 numerical figures including Appendix C Fig. 13; Table 1 is a conceptual method-legend table), plus independent verification of the zero-density tangent-space equivalence $T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$.
3. **Shchadilova, Schmidt, Grusdt & Demler**, *Quantum dynamics of ultracold Bose polarons*, Phys. Rev. Lett. **117**, 113002 (2016), [arXiv:1604.06469](https://arxiv.org/abs/1604.06469) — **Figs. 1–4** without the self-consistent T-matrix of Fig. 4(b). The lines of Fig. 1 match the published vector paths. The curves of Figs. 2 and 3 agree after a shift of $1/a_{\mathrm{IB}}$ by 0.03 and 0.02 whose cause is unconfirmed; see the [comparison](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/#part-iv-arxiv160406469).

## Scripts & Standalone 1-to-1 Outputs

| Script | Cached data | Standalone 1-to-1 PDFs |
|:--|:--|:--|
| [`efimov_and_clusters.py`](efimov_and_clusters.py) | `fig1_efimov_table.csv`, `fig1_clusters.csv` | `fig_2108_2_coopbind.pdf`, `fig_2108_3_clustersize.pdf`, `fig_2108_4_coopekin.pdf` |
| [`polaron_phase_maps.py`](polaron_phase_maps.py) | `fig2_polaron_phase_map.csv`, `fig3_polaron_cuts.csv` | `fig_2108_6_lics_z.pdf`, `fig_2108_7_colmech.pdf`, `fig_2108_8_lics_e.pdf`, `fig_2108_9_lina.pdf` |
| [`beyond_bogoliubov_phase.py`](beyond_bogoliubov_phase.py) | `fig_2306_9_12_landau.npz`, `fig4_beyond_bogoliubov.csv` | `fig_2306_9_landau_noU.pdf`, `fig_2306_10_landau_U.pdf`, `fig_2306_11_phasediag.pdf`, `fig_2306_12_massdiag.pdf` |
| [`repro_2306_part1.py`](repro_2306_part1.py) | `data_2306_part1.npz` | `fig_2306_2_infmass.pdf`, `fig_2306_3_ansatz_cmp.pdf`, `fig_2306_4_clusterwf.pdf`, `fig_2306_13_app_wf.pdf`, `fig_zero_density_tangent.pdf` |
| [`repro_2306_part2.py`](repro_2306_part2.py) | `data_2306_fig5.npz`, `data_2306_fig6.npz`, `data_2306_fig8.npz` | `fig_2306_5_cs_gs_de.pdf`, `fig_2306_6_lics_phase.pdf`, `fig_2306_8_gs_vs_de.pdf` |
| [`repro_2306_fig1_7.py`](repro_2306_fig1_7.py) | `data_2306_fig1_7.npz` | `fig_2306_1_overview.pdf`, `fig_2306_7_stab_diag.pdf` |
| [`reproduce_1604_06469.py`](reproduce_1604_06469.py) | `data_1604_06469.npz`, `published_1604_06469.npz` (from [`digitize_1604_06469.py`](digitize_1604_06469.py)), `fig1_1604_lines.csv`, `fig2_1604_cuts_summary.csv`, `fig3_1604_phonon_number.csv`, `shift_1604_scan.csv` | `repro_1604_fig1_spectrum_map.pdf`, `repro_1604_fig2_spectral_cuts.pdf`, `repro_1604_fig3_phonon_number.pdf`, `repro_1604_fig4_method_comparison.pdf` |

All scripts support `--plot-only` to re-render standalone PDFs directly from cached CSV/NPZ files in `< 2 s`.

## Run commands

From the repository root (CPU, x64):

~~~sh
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/efimov_and_clusters.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/polaron_phase_maps.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/beyond_bogoliubov_phase.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/repro_2306_part1.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/repro_2306_part2.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/repro_2306_fig1_7.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -m pytest test/variational/test_bose_polaron.py -v
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python benchmarks/bose_polaron/reproduce_1604_06469.py --plot-only
OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -m pytest test/variational/test_bose_polaron_dynamics.py -v
~~~

Drop `--plot-only` to recompute any figure's numerical dataset from scratch.

## Reusable library primitives (`gaussianx.models.bose_polaron`)

All continuum physics and solvers live in pure JAX + NumPy inside [`src/gaussianx/models/bose_polaron/`](../../src/gaussianx/models/bose_polaron/) (zero SciPy/external solver dependencies):

- `SphericalMomentumGrid`: Gauss–Legendre, exponential log-mapped, and composite piecewise Gauss–Legendre radial grids on $[0, \Lambda]$.
- `SphericalBosePolaron`, `efimov_trimer_threshold`, `solve_vacuum_cluster`, `solve_bose_polaron`, `find_polaron_instability_a`: spherical-wave Bogoliubov + quartic Lee–Low–Pines recoil solvers (`2108.03175`).
- `LandauBosePolaron`, `gaussian_repulsion_mU`: analytical Landau beyond-Bogoliubov model (`2306.09075` Sec. 6).
- `BeyondBogoliubovBosePolaron`, `gaussian_attraction_mug`, `verify_zero_density_tangent_equivalence`: full finite-range $V_{IB} + V_{BB}$ CS / GS / DE solvers (`2306.09075` Figs. 1–8 & App. C Fig. 13) and exact zero-density tangent-space verification.
- `quench_dynamics`: `BosePolaronQuenchModel` (polaron branches, bound states, dimer at the cutoff), `coherent_quench` (exact propagation of the linear coherent-state equations), `chevy_hamiltonian`, `chevy_levels` and `chevy_quench` (`1604.06469` Figs. 1–4). Spectra use `gaussianx.observable.spectra.absorption`.
