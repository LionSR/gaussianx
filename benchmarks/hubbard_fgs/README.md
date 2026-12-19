# Gaussian states of Hubbard fermions on rings and squares

[Shi, He, Liu and Zhang (2023)](https://arxiv.org/abs/2308.06700v1)
compare Gaussian ground states with matrix product states, Monte Carlo results
and measurements. The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/)
gives the comparison for each of the six figures. All energies in the many-body
tables are per site, in units of the hopping $t$. The density $\rho$ counts
particles of one spin per site in the balanced case.

## Repeating the comparisons

From the repository root, use `gaussianx[benchmarks,tn]` for the simulations.
The four saved archives in `data_2308/` suffice to reproduce the plots and
numerical comparisons. The optional `digitize` extra is needed only to read
the paths again from the [v1 PDF](https://arxiv.org/pdf/2308.06700v1).

```sh
python benchmarks/hubbard_fgs/digitize_2308_06700.py /path/to/2308.06700v1.pdf
python benchmarks/hubbard_fgs/compare_2308_06700.py
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
```

Omit `--plot-only` to compute missing stages. Use `--force` to recompute
all four stages in a batch job.

## Interpreting the tables

- [Binding](2308_06700_fig1_two_body.csv) compares one pair at finite volume with the thermodynamic limit in Eq. (23).
- [Rings](2308_06700_fig2_3_1d.csv) compares the Gaussian energy and double occupancy with the finite-size Lieb–Wu equations. The [five matrix product states](2308_06700_dmrg_crosscheck.csv) use bond dimension 48.
- [Squares](2308_06700_fig4_5_2d.csv) gives the Gaussian values and the published Monte Carlo double occupancies.
- [Spin imbalance](2308_06700_fig6_imbalanced.csv) uses the particle–hole transformation on one spin. The errors in this table are percentages.
- [Published paths](published_2308_06700.csv) contains 958 points from 19 panels, read independently of the local results. The [comparison table](2308_06700_comparison.csv) gives the indicated calculation minus the published ordinate. Relative errors are fractions in these two files. The reading allowances bound coordinate rounding under the stated digitization model, without a statistical error estimate.

In Fig. 4 only panels (a,b) supply Monte Carlo energies, both for $L=10$.
The error $|1-e/q|$ uses a calculated Gaussian energy $e$ and the directly
read energy $q$. The published errors in panels (c,d) enter only after this
calculation. For $L=4,6,8$ the dashed curves in the lower panels are the
published ratios.
