# Xu, Kendrick et al. (2023): settings, limits and numbers

The [page on the website](https://sirui-lu.com/gaussianx/benchmarks/experiments/xu_2023_frustration/) summarizes this reproduction. This file keeps the rest, figure by figure.

## Fig. 2

**Published:** On the hopping diagonal in **b**, the measured correlation changes from $+0.0193(51)$ at $t'/t=0.57$ to $-0.0277(54)$ at $0.75$.

**CCW (13) · longitudinal:** The longitudinal calculation gives $+0.0450(5)$ and $-0.0259(9)$. The first value exceeds twice the measured correlation. Only the second falls within its experimental interval.

**CCW (13) + rotation average:** The rotation average gives $+0.01280(15)$ and $-0.01325(31)$. Both magnitudes are too small.

### CCW (13) · longitudinal

**Settings.** Longitudinal spin products on 64 sites at half filling.

**Limits.** In **a**, 18 of 76 estimates lie within one experimental error, and in **b** one of 15 does. In **d**, the peak at $M$ for $t'/t=0.0265$ is $11.47(16)$ against $5.15$ reconstructed from the authors’ measured map. Triangles mark two values beyond the axes in **b** and five in **d**. At the smallest diagonal hopping all four axial neighbours in **a** fall below the colour scale.

### CCW (13) + rotation average

**Settings.** Common spin rotation on the same 64-site sample.

**Limits.** In **a**, 32 of 76 estimates lie within one experimental error, and in **b** two of 15 do. The axial mean absolute error in **b** increases from $0.0515$ to $0.1055$ under rotation averaging.

## Numerical parameters

**Collinear.** At each coupling, 24 independent chains sample 64 particles on a periodic $8\times8$ lattice, allowing both spin populations to vary. Each discards 4,096 proposals and retains 16,384. The largest split $\widehat R$ is below $1.004$. The computation uses double precision on CPU and an imaginary-time step at most $1/32$. Numerical widths measure sampling error alone. Finite size, discretization and parameter uncertainty remain separate.
