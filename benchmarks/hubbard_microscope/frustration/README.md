# Spin correlations at half filling

In [Fig. 2b of Xu, Kendrick et al.](https://arxiv.org/pdf/2212.13983v2#page=3), the spin correlation on the hopping diagonal changes sign between $t'/t=0.57$ and $0.75$. Both Slater estimates reproduce this sign change. Only the longitudinal result at the second point lies within one experimental standard error.

| $t'/t$ | Measured $C_{11}$ | Longitudinal | Rotation average |
|---:|---:|---:|---:|
| 0.57 | $+0.0193(51)$ | $+0.0450(5)$ | $+0.01280(15)$ |
| 0.75 | $-0.0277(54)$ | $-0.0259(9)$ | $-0.01325(31)$ |

Parentheses give the uncertainty in the last digits. For the calculation this is one sampling standard error. The two estimates share the same configurations. Of the 76 map entries, 18 longitudinal and 32 rotation-averaged values lie in the reported intervals. Among the 15 bond averages the counts are one and two. The [comparison table](comparison.csv) gives every signed residual, defined as prediction minus measurement. The counts have no joint confidence level.

## Reproduction

Use the [benchmark environment](../README.md#reproduction) with JAX 0.12.1. From this directory run

```sh
python compare.py
python plot.py --output figures --assets figures
```

The first command recomputes all 182 comparisons, checks the saved table and verifies the Fourier means against the spin maps. The second writes a PDF and WebP for each estimator. For the vector rendering of the WebP, install Poppler's `pdftoppm`. Omitting `--assets figures` writes the WebP files to the documentation tree.

For an independent import of [Source Data Fig. 2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06280-5/MediaObjects/41586_2023_6280_MOESM1_ESM.csv) run

```sh
python compare.py --source 41586_2023_6280_MOESM1_ESM.csv
```

The code checks SHA-256 `835da921c6e78fbcb517be7994e0badbdc0e20bb82056866279027a90bd7a337` and compares the import with [measurements.csv](measurements.csv). The optional `--write` flag regenerates the source extract and the comparison. The reference illustration is the crop $(80,69)$ to $(544,265)$ in points from the top left of page 3 of arXiv:2212.13983v2. All measured numbers come from the tables.

The full sampling calculation takes substantially longer. To regenerate [estimates.csv](estimates.csv) and [cuts.csv](cuts.csv) on a batch system, run

```sh
python sample.py --root runs/xu-fig2 --output .
python compare.py --write
```

For parallel execution, run `python sample.py --root runs/xu-fig2 --shard i n` with integer indices $0\le i<n$ and a shared run directory. The command with `--output .` then collects the completed calculations. The grid has 60 pairs of chains. Floating-point differences between devices can change individual Markov trajectories.

## Calibration and observables

[Extended Data Tables 1 and 2](https://doi.org/10.1038/s41586-023-06280-5) give the following settings. We take $t=\hbar=k_B=1$, the central values in each row, and equal axial hoppings. The experimental axial hoppings differ. The temperatures were inferred with determinant Monte Carlo from the axial spin correlation. The axial comparison is therefore conditional on this thermometer. We do not fit either Slater estimate to any observable.

| $t'/t$ | $U/t$ | $T/t$ at half filling |
|---:|---:|---:|
| 0.0265(3) | 9.7(6) | 0.26(1) |
| 0.26(1) | 8.9(4) | 0.33(1) |
| 0.57(3) | 8.2(2) | 0.34(2) |
| 0.75(3) | 8.2(3) | 0.32(3) |
| 0.97(4) | 9.2(5) | 0.39(4) |

With hopping $-t'$ along $(1,1)$, source displacements $(i,j)$ become $(-j,i)$. The diagonal that changes sign in the source thus has indices $(1,-1)$. This convention follows the order of the cut in **d**. In the printed map **a**, the two axial labels are interchanged relative to this convention. The model gives identical predictions along these axes and the comparison keeps both measured values. For the spin product $C_{\mathbf d}=4\langle S^z_i S^z_{i+\mathbf d}\rangle_c$, the mean spin vanishes by reversal symmetry. At the origin, $C_{\mathbf 0}$ is the single occupancy.

* For **a** the source columns for the measured values are 3, 8, 13 and 18, each followed by its error. The 37 sites with $\max(|d_x|,|d_y|,|d_x-d_y|)\le3$ give 19 entries after identifying inversion partners. The source rows and columns are one-based, including both header lines. We check that inversion partners have identical values and errors. The two axial bonds remain separate measurements.
* For **b** the measured block occupies columns 55–61. Its values differ from the map entries. For example, at $t'/t=0.97$ the diagonal gives $-0.097320$ in **a** and $-0.105729$ in **b**. The tabulated Monte Carlo blocks for two temperatures coincide, so we draw no conclusion from their difference. Only experimental values enter the residuals.
* For **c** and **d** the structure factor is the sum of $w_{\mathbf d} C_{\mathbf d}\cos(\mathbf q\cdot\mathbf d)$ over displacements. In **d** the measured input has unit weights and square cutoffs of eight and five sites at $t'/t=0.0265$ and $0.97$. The radii follow the published Methods. The square shape is an assumption. No covariance matrix is supplied for propagating the experimental errors. For the periodic calculation we split the weight equally between the images of a half-period. Intermediate momenta give a trigonometric interpolation. The first two panels of **c** show the same map in the square and triangular bases. Our square-window transform differs slightly from the points printed in **d**. For example, 5.15 at the smallest hopping ratio is the reconstructed peak from the tabulated map. The comparisons in **c** and **d** are visual only and supply no further interval counts.

## Thermal calculation

[Cruz, Cirac and Wild, Eq. (13)](https://arxiv.org/pdf/2611.19313v1#page=13) uses one Gaussian trajectory from each occupation state. They tested the method on a spinless $t$–$V$ model and proposed applying it to the Fermi–Hubbard model. Here we sample initial occupations of 64 particles on a periodic $8\times8$ lattice, allowing both spin populations to vary. For each occupation $x$ we evolve the Slater determinant to $1/(2T)$ by the time-dependent variational principle in imaginary time. Its squared norm determines the sampling weight. We evaluate $4S^z_i S^z_j$ in the normalized determinant. Averaging over a common spin rotation replaces the observable by $\tfrac43\mathbf S_i\cdot\mathbf S_j$, with no change to the weights.

Each coupling uses 12 ordered and 12 random starts. After 4,096 discarded proposals each chain contributes two halves of 8,192 proposals. We require split $\widehat R\le1.05$ for every sampled quantity and visits to unequal spin populations by at least two chains of each start type in each half. All five settings pass these diagnostics. We compare only estimates whose standard error across chains is at most the reported experimental error. For **d** we transform each chain before taking the standard error to retain the covariance between displacements. The numerical intervals do not include finite-size errors, calibration uncertainty, the variational approximation, or errors from the imaginary-time step of at most $1/32$.

The experiment averages over about 200 sites. The periodic calculation also enforces equality of the axial correlations. At the smallest diagonal hopping the corresponding two experimental values are $-0.2942$ and $-0.2256$. An equal-hopping model cannot yield both central values. A comparison with unequal axial hoppings can test how much of this discrepancy comes from the lattice model.

## Snapshots

A sampled initial occupation is not a measurement of the thermal state. [snapshots.py](snapshots.py) therefore draws a second occupation from the normalized determinant evolved from it. Averages over these snapshots sample the same diagonal density matrix as the longitudinal estimate. Each coupling has 24 chains with 32 snapshots each, separated by 256 proposals after 4,096 discarded ones. [snapshots.nc](snapshots.nc) holds the occupations and [snapshot_correlations.csv](snapshot_correlations.csv) their spin correlations.

These correlations agree with [estimates.csv](estimates.csv) within the sampling error at four couplings. At $t'/t=0.26$ the axial bond is $-0.2682(35)$ against $-0.2814(9)$, a difference of 3.6 standard errors. A repetition with 48 new chains gave $-0.2817(24)$, so we attribute the difference to sampling. The repetition is not included in the files. The website shows the last snapshot of each chain at the four couplings with a measured map.

```sh
python snapshots.py --root runs/xu-snapshots --output .
```
