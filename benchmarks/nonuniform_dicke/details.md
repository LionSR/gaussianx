# Guo et al. (2026): settings, limits and numbers

The [page on the website](https://sirui-lu.com/gaussianx/benchmarks/experiments/guo_2026_dicke/) summarizes this reproduction. This file keeps the rest, figure by figure.

## Fig. 1(c–f)

**Published:** From $-y$, the measured $\langle\sigma_z\rangle$ returns from $-0.880$ at 1.25 ms to $-0.1915$ at 4 ms. The running means include time zero.

**M=60 · phase means:** With the three phase means, the final $z$ component from $-y$ reaches $+0.1295$, opposite in sign to the measurement.

**M=60 · zero phases:** With zero phases, the final $z$ component from $-y$ is $+0.0908$, so the sign discrepancy persists.

**M=1 · uniform:** Uniform coupling leaves the final $z$ component from $-y$ at $-0.7098$, well below the measurement.

**M=2 · two groups:** With two groups, the final $z$ component from $-y$ reaches $+0.0209$, about 0.21 above the measurement.

### M=60 · phase means

**Settings.** 60 magnitudes and three phase means, without spin grouping.

### M=60 · zero phases

**Settings.** 60 magnitudes and zero phases, without spin grouping.

### M=1 · uniform

**Settings.** Uniform coupling, 0.16 kHz.

### M=2 · two groups

**Settings.** Couplings 0.23 and 0.09 kHz.

## Fig. 1(g)

**Published:** At 4 ms, the measured $\langle S^2\rangle/930$ is 0.633 from $-x$ and 0.596 from $-y$; the paper does not include a theory curve for this panel.

**M=60 · phase means:** At 4 ms the predictions are 0.357 and 0.338 from negative x and negative y, respectively.

**M=60 · zero phases:** At 4 ms the predictions are 0.375 and 0.347 from negative x and negative y, respectively.

**M=1 · uniform:** Uniform coupling preserves the $S=30$ sector, so the shared dashed line at $\langle S^2\rangle/930=1$ for both preparations serves as a consistency check.

**M=2 · two groups:** At 4 ms the predictions are 0.671 and 0.258 from negative x and negative y, respectively.

**M=3 · three groups:** At 4 ms the predictions are 0.449 and 0.273 from negative x and negative y, respectively.

### M=60 · phase means

**Settings.** 60 magnitudes and three phase means, without spin grouping.

### M=60 · zero phases

**Settings.** 60 magnitudes and zero phases, without spin grouping.

### M=1 · uniform

**Settings.** Uniform coupling, 0.16 kHz.

### M=2 · two groups

**Settings.** Couplings 0.23 and 0.09 kHz.

### M=3 · three groups

**Settings.** Couplings 0.26, 0.14 and 0.07 kHz.

## Fig. 8

**Published:** The paper compares one, two, and three groups on the same measurements as Fig. 1(c, d) without an M=60 theory curve.

**M=60 · phase means:** The weighted residual sums are 2904 and 1844 from negative x and negative y, respectively.

**M=60 · zero phases:** The weighted residual sums are 2679 and 1643 from negative x and negative y, respectively.

**M=1 · uniform:** The weighted residual sums are 7068 and 6118 from negative x and negative y, respectively.

**M=2 · two groups:** The weighted residual sums are 4296 and 2353 from negative x and negative y, respectively.

**M=3 · three groups:** The weighted residual sums are 3189 and 2272 from negative x and negative y, respectively.

### M=60 · phase means

**Settings.** 60 magnitudes and three phase means, without spin grouping.

### M=60 · zero phases

**Settings.** 60 magnitudes and zero phases, without spin grouping.

### M=1 · uniform

**Settings.** Uniform coupling, 0.16 kHz.

### M=2 · two groups

**Settings.** Couplings 0.23 and 0.09 kHz.

### M=3 · three groups

**Settings.** Couplings 0.26, 0.14 and 0.07 kHz.

## Numerical parameters

**Site echo.** Bond cap 4, Krylov dimension 6, and four substeps per 0.125 ms; the endpoint checks do not establish convergence over a full trace.

**Cluster echo.** Both preparations evolve together in double precision with bond caps $1, 31, 21$ and $192, 24, 24$ fixed RK4 steps per $0.125\,\mathrm{ms}$ for $M=1, 2, 3$, respectively. The [refinement checks](checks.csv) quantify sensitivity to these discretization choices without bounding variational or experimental errors.
