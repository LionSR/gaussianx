# Xu et al. (2025): settings, limits and numbers

The [page on the website](https://sirui-lu.com/gaussianx/benchmarks/experiments/xu_2025_cooling/) summarizes this reproduction. This file keeps the rest, figure by figure.

## Fig. 3c–f

**Published:** The nearest-neighbour product is $-0.3563(138)$ and the diagonal product is $0.2350(160)$. The squared staggered moment $0.166(16)$ gives $T/t=0.046^{+0.056}_{-0.046}$.

**Heisenberg with virtual hopping:** Virtual hopping brings the nearest-neighbour prediction to $-0.35055(28)$. The diagonal remains low at $0.20040(36)$. The corrected product lies in 26 of the 36 measured intervals.

**Heisenberg:** The nearest-neighbour product is $-0.44592(37)$. Only 2 of the 36 predictions lie within the reported intervals. The squared moment $0.19845(52)$ exceeds its measured interval.

### Heisenberg with virtual hopping

**Settings.** In **d** the coldest theory curve uses $T/t=0.046$ in place of the published $T=0$ reference. The other curves use $T/t=0.10,0.15,0.25$. The moment in **f** averages the 113 displacements with $d\le6$, including the origin.

**Limits.** The spin state retains only the leading exchange. At fixed $T/J$ the first omitted correction to the state is of the same order as the correction to the observable.

**Open.** Testing the diagonal residual requires the next-order exchange terms at fixed $U/t$ and $T/t$.

### Heisenberg

**Settings.** The spin samples and temperatures are the same as for the corrected products. Each displacement is averaged over translations, rotations and reflections of the square.

**Limits.** Unit single occupancy fixes $C_{00}=1$ whereas the measured value is $0.8902$. Triangles mark predictions outside the axes. Three curves in **d** exceed the upper limit at $d=1$.

## Numerical parameters

**Spin sampling.** Each chain contributes 4,096 loop updates after at least 1,024 warm-up updates. The 512-spin control tests the volume dependence.

**Corrected products.** The transformation acts on each chain before averaging. The sampling check compares successive halves of each chain, two estimators and two volumes.
