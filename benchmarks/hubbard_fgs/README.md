# Gaussian states of Hubbard fermions on rings and squares

[Shi, He, Liu and Zhang (2023)](https://arxiv.org/abs/2308.06700v1)
compare Gaussian ground states with matrix product states, Monte Carlo results
and measurements. The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/)
gives the comparison for each of the six figures. All energies in the many-body
tables are per site, in units of the hopping $t$. The density $\rho$ counts
particles of one spin per site in the balanced case.

## Repeating the comparisons

From the repository root, use `gaussianx[benchmarks]` for the simulations.
The four saved archives in `data_2308/` suffice to reproduce the plots and
numerical comparisons. The optional `digitize` extra is needed only to read
the paths again from the [v1 PDF](https://arxiv.org/pdf/2308.06700v1).

```sh
python benchmarks/hubbard_fgs/digitize_2308_06700.py /path/to/2308.06700v1.pdf
python benchmarks/hubbard_fgs/compare_2308_06700.py
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
```

Omit `--plot-only` to compute missing stages. Use `--force` to recompute
all four stages in a batch job. Each new stage is saved in NetCDF4. The reader accepts the original arrays of the three stages that have yet to be rerun.

## Interpreting the tables

- [Binding](2308_06700_fig1_two_body.csv) compares one pair at finite volume with Eq. (23). In two dimensions the archived integral uses a $256\times256$ momentum grid. At weak attraction the binding energy can fall below the resolution of this grid.
- [Rings](2308_06700_fig2_3_1d.csv) compares the Gaussian energy and double occupancy with the finite-size Lieb–Wu equations. The MPS data serve as published references. The earlier five-point DMRG check is archived separately and excluded here.
- [Squares](2308_06700_fig4_5_2d.csv) gives the Gaussian values and the published Monte Carlo double occupancies.
- [Spin imbalance](2308_06700_fig6_imbalanced.csv) uses the particle–hole transformation on one spin. The errors in this table are percentages. Both orbital searches use a global spin rotation before the inverse transformation. They share the balanced solution at half filling and the free solution at zero interaction.
- [Published paths](published_2308_06700.csv) contains 1,036 points from 19 panels, including 78 published MPS double occupancies in Fig. 3, read independently of the local results. The [comparison table](2308_06700_comparison.csv) gives the indicated calculation minus the published ordinate. Relative errors are fractions in these two files. The reading allowances bound coordinate rounding under the stated digitization model, without a statistical error estimate.

In Fig. 4 only panels (a,b) supply Monte Carlo energies, both for $L=10$.
The error $|1-e/q|$ uses a calculated Gaussian energy $e$ and the directly
read energy $q$. The published errors in panels (c,d) enter only after this
calculation. For $L=4,6,8$ the dashed curves in the lower panels are the
published ratios.

As an independent check on the readings, [reconstruct the ratios](2308_06700_published_ratios.csv)
using only the three published curves. For a Gaussian energy $a$ and
reference energy $b$ with coordinate bounds $d_a,d_b$, compare
$|1-a/b|$ with the separately drawn ratio $r$. A bound on the combined
reading error is

$$
d_r+\frac{d_a+|a/b|d_b}{|b|-d_b}.
$$

It follows from the reverse triangle inequality when $|b|>d_b$.
The intervals are disjoint in 7 of 26 tests in Fig. 2 and 5 of 52 in
Fig. 6. All 26 in Fig. 4 overlap. A further 52 errors on rings and 78 on
squares lack the two corresponding energy curves in the paper. These
are marked `unavailable`. The bounds concern the coordinates of the
drawings. They do not account for statistical or variational errors.
