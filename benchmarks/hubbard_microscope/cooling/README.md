# Spin correlations at half filling

In [Xu et al., Fig. 3c–f](https://arxiv.org/pdf/2502.00095v2#page=3), the measured nearest-neighbour product is $-0.3563\pm0.0138$. The leading Heisenberg approximation gives $-0.44592(37)$. Transforming the equal-time observable to include virtual hopping gives $-0.35055(28)$ on the **same spin samples**. The diagonal prediction $0.20040(36)$ still falls below the measured $0.2350\pm0.0160$.

[SpinMonteCarlo.jl](https://github.com/yomichi/SpinMonteCarlo.jl/tree/v1.2.2) samples the equilibrium spin state. GaussianX applies the [observable transformation](../../../src/gaussianx/models/hubbard_exchange.py), forms the structure factor and compares the predictions with experiment. This is a separate strong-coupling check. It assumes half filling, omits the trap and cooling dynamics, and takes the temperature from the experimental calibration.

## Reproducing the comparison

Install the `benchmarks` extra of GaussianX from the repository root and run the following from this directory. The first two commands use the saved averages. To check the independent inputs, download the [Fig. 3 workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09112-w/MediaObjects/41586_2025_9112_MOESM2_ESM.xlsx) and install `openpyxl` for the third command. Poppler’s `pdftoppm` renders the web figures from PDF.

```sh
python compare.py --check
python figure.py --pdf figures --assets figures
python compare.py --workbook 41586_2025_9112_MOESM2_ESM.xlsx --check
```

Omit `--check` to write [comparison.csv](comparison.csv) and, when the workbook is supplied, [source.csv](source.csv). Omit `--assets figures` to write the web images to the documentation tree. The workbook SHA-256 is `b0b31e29c6e58887396870852f7df38db978a6a6fc1e279428e2823d77560c6e`.

| Worksheet | Cells | Quantity |
|---|---|---|
| Panel c | J10 | On-site product |
| Panel c | J9, I10, K10, J11 and the 113 points with $d\le6$ in D4:P16 | Axial mean and staggered moment reconstructed for consistency checks only |
| Panel d | Q3:S38 | All 36 distances, staggered products and standard errors |
| Panel d | A3:A28, E3:E28, I3:I28, M3:M28 | Common abscissae of the four published theory curves |
| Panel e | AG33, BN2:BN65 | Peak and measured cut along the array diagonal |
| Panel f | A2:B52, E2:E5, F5 | Published calibration, measured moment, inferred temperature and uncertainties |

The original illustration is the excerpt of Fig. 3c–f on page 3 of M. Xu et al., [arXiv:2502.00095v2](https://arxiv.org/abs/2502.00095v2), rendered within the rectangle $(318,97)$ to $(561,285)$ in points from the upper left. The panels are unchanged. The [journal article](https://doi.org/10.1038/s41586-025-09112-w) is © The Author(s) 2025, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The figure serves only to identify the panels and axes. Numerical inputs come from the workbook.

## The equal-time product

Write $P$ for the subspace with one fermion per site, $K$ for the hopping and $A=(1-P)KP/U$. One hop creates one hole and one doubly occupied site at energy cost $U$. To second order in $t/U$, the transformed operator for a product $O=m_i m_j$, $m_i=2S_i^z$, is

$$
POP + A^\dagger O A - \tfrac12\{A^\dagger A, POP\}.
$$

Indeed the first-order amplitude outside $P$ is $-A$ and normalization contributes $-A^\dagger A/2$ on each side inside $P$. Distinct bonds yield orthogonal charge configurations. On a bond $ab$, only the singlet hops, with squared norm $4|t_{ab}/U|^2$. The corresponding term in $A^\dagger A$ is therefore $W_{ab}(1-\boldsymbol{\sigma}_a\cdot\boldsymbol{\sigma}_b)$ with $W_{ab}=|t_{ab}/U|^2$.

Let $C_{ij}=\langle\sigma_i^z\sigma_j^z\rangle$ in the isotropic spin state and $L(W)=\mathrm{diag}(W\mathbf1)-W$. Bonds disjoint from the insertions cancel. A hop touching an insertion gives zero in $A^\dagger O A$. Evaluating the remaining anticommutator gives

$$
C_{\mathrm{eq}} = C-L(W)C-CL(W) + L\bigl(W\odot(1+C)\bigr),
$$

where $\odot$ denotes entrywise multiplication. The last term retains the contribution from projecting the product as a whole. In particular it subtracts $W_{ij}(1+C_{ij})$ for neighbouring sites. The spin Hamiltonian retains only $J\sum_{\langle ab\rangle}\mathbf S_a\cdot\mathbf S_b$, $J=4t^2/U$. At fixed $T/J$ the omitted correction to the spin state is of the same relative order as the observable correction. Numerical standard errors cannot quantify this approximation.

## Observables and limits

The comparisons use $U/t=8.3$ and $T/t=0.046$, the central values in the paper and workbook. The thermometer gives $T/t=0.046^{+0.056}_{-0.046}$. Energy units in the input tables are $t$. The spin products and the moment are dimensionless.

* **c.** [Spin averages](spin.csv) cover one representative of each square-symmetry orbit up to distance 10. The extra layer supplies the neighbours of insertions at distance 9. The displayed map retains the 249 displacements $|\mathbf d|<9$.
* **d.** The plotted lines follow the 26 published theory distances. The coldest line uses $T/t=0.046$ in place of the published $T=0$ reference. The other lines use $0.10$, $0.15$ and $0.25$. The table uses **all 36** measured distances and only the central experimental temperature. The sign multiplying the raw product is $(-1)^{d_x+d_y}=(-1)^{|\mathbf d|^2}$. The theory averages displacement vectors with equal weights within each shell. The experimental angular weights are unknown. Only squared distances 25, 50 and 65 have two inequivalent orbits, and using either orbit alone leaves the interval counts unchanged.
* **e.** The Fourier sum uses the same 249 displacements, including the origin. On the $64\times64$ grid, $(q_x,q_y)/\pi=(j,63-i)/32$. The published cut follows $i=j$ and misses $(\pi,\pi)$ by one pixel. Its slope differs from the printed guide. The dashed curve shows this measured cut. The finite window can produce negative values. The colour scales saturate outside $[-0.4,0.4]$ in **c** and $[0,32.4352]$ in **e**. The bare and corrected peaks are 42.90 and 33.01. Triangles mark off-scale predictions in the line plots.
* **f.** The moment averages the staggered products over $|\mathbf d|\le6$, including the on-site product. In [thermometer.csv](thermometer.csv), `moment` denotes this average $M$ for the spin system. In `shifted` the product at each $\mathbf d$ is replaced by the average of its four neighbours, keeping the original sign factor. With this average $M'$ and nearest-neighbour product $B$, the corrected moment is $M+8(t/U)^2[M'-M+(1+B)/113]$. The $113$ counts the displacements in the disk. At the central temperature this gives $0.15298(40)$. It lies inside $0.166\pm0.016$, although no point of the corrected temperature scan reaches $0.166$. The dashed curve is the published calibration. The moment fixes the temperature and is excluded from scoring.

## Sampling and numerical checks

Each periodic square has periods $(L,L)$ and $(L,-L)$ and $2L^2$ spins. The primary calculation uses $L=32$. A volume check uses $L=16$. At each setting eight independent chains of 4,096 updates sample all magnetization sectors. The loop estimator averages over independent flips of distinct loops. The quoted errors are the standard deviation of the eight chain means divided by $\sqrt8$, after forming the observables within each chain.

For each distance, [errors.csv](errors.csv) gives the standard error, the second-half mean minus the first, the direct estimator minus the loop estimator, and the large-volume mean minus the smaller one. All four magnitudes must fit within the reported experimental width for a prediction to enter the comparison. Both methods pass on all 36 distances. For the temperature scan the same checks apply except for the volume comparison. We also require split $\widehat R\le1.05$ and a maximum single-chain contribution to the variance of chain means below $0.8$. All 26 temperatures pass.

The bare and corrected estimates lie in 2 and 26 of the 36 experimental intervals. Their mean absolute errors are 0.04253 and 0.01637. The corrected result misses the intervals at squared distances $2,5,8,10,18,36,50,52,61,65$. These are pointwise comparisons on shared samples. Only the experimental widths define the intervals.

To regenerate [spin.csv](spin.csv), [errors.csv](errors.csv) and [thermometer.csv](thermometer.csv), use Julia 1.11.7 with SpinMonteCarlo 1.2.2 in the active Julia environment. The full calculation takes several CPU hours. Run [sample.py](sample.py) in a batch allocation. Separate tasks can append `--shard i n` with $0\le i<n$ to the first sampling command and use a shared run directory. Collect once, without sharding.

```sh
julia -e 'using Pkg; Pkg.add(PackageSpec(name="SpinMonteCarlo", version="1.2.2"))'
python sample.py
python sample.py --output .
python compare.py --check
```

The declared grid fixes the 240 seeds and includes 32 chains on 512 spins and 208 on 2,048 spins. The four temperatures in **d** use 1,024 warm-up updates. The additional points in **f** use 4,096 updates at $T/t\le0.04$, 2,048 up to $0.08$ and 1,024 above it. Numerical data in the repository are averages and diagnostics. The sampler uses the local run directory for block data.
