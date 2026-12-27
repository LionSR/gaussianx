# Quartic oscillator under an optimized point transformation

Benchmarks a 1D anharmonic oscillator ($H=p^2/2+x^2/2+\lambda x^4$, $\lambda=0.1$) using a Gaussian reference state transformed by the unitary `Asinh` coordinate map $X=\mathrm{asinh}(aZ)/a$ at $T=0, 0.5, 1$, against exact 128-level harmonic Gibbs states.

- **Key result:** At $T=0$, the optimized `Asinh` map eliminates `99.7%` of the Gaussian free-energy error ($\Delta f_{\mathrm{ex}}=3.92\times10^{-6}$) and reproduces the fourth cumulant $\kappa_4$ within `0.6%`; the error reduction is `75%` at $T=0.5$ and `55%` at $T=1$. At $\lambda=0$, both Gaussian and `Asinh` trials recover the exact Gibbs free energy to $3\times10^{-16}$.
- **Verification:** All three kinetic-energy routes (Gauss–Hermite AD, closed-form slope, and physical-space Gauss–Legendre grid) agree to $5.3\times10^{-15}$ across all 18 variational rows.

[Kernel derivation](../../docs/coordinates.md) · [Calculation](quartic.py) · [Table](quartic.csv) · [Map](../../src/gaussianx/transformations/coordinates.py)

~~~sh
python -B -m benchmarks.coordinates.quartic          # print both tables
python -B -m benchmarks.coordinates.quartic --write  # regenerate quartic.csv
~~~

For one oscillator with $\hbar=m=\omega=1$, $H=p^2/2+x^2/2+\lambda x^4$ ($\lambda=0.1$) takes the SDC quadrature form ($X=\sqrt{2}\thinspace x$, $P=\sqrt{2}\thinspace p$):

$$
H=(P^2+X^2+\lambda X^4)/4 .
$$

## Trial state and objective

The reference state is a centered Gaussian with covariance $\Gamma_b=\nu\thinspace\mathrm{diag}(e^{2r},e^{-2r})$. The unitary [`Asinh`](../../src/gaussianx/transformations/coordinates.py) map $X=\mathrm{asinh}(aZ)/a$ acts on its position kernel: it is odd and bijective, compresses the tails, and reduces to the identity at $a=0$. The optimization chart is $(\log n, r, a)$ with $\nu=1+2n$, omitting a redundant linear map scale already absorbed by the squeezing $r$.

One function `free_energy(free, fixed, T, lam, rule)` evaluates every row, optimizing parameters in `free` while holding parameters in `fixed` constant:

| Trial | Free | Fixed |
|---|---|---|
| `pilot` | none | $\nu=1.5$, $r=0$, $a=0.3$ |
| `gaussian` | $\log n$, $r$ | $a=0$ |
| `asinh` | $\log n$, $r$, $a$ | |

- **Zero-temperature purity & exact entropy:** At $T=0$, optimized trials are pure ($\nu=1$ fixed, optimizing over $(r,a)$ only). Because the coordinate map is unitary, the von Neumann entropy equals the exact entropy of the Gaussian reference directly.
- **Quadrature & kinetic operator:** Expectations average over $Z\sim\mathcal N(0,\nu e^{2r})$ with 96 Gauss–Hermite nodes. The kinetic energy calls `transformations.local_kinetic`, evaluating $\partial_X\partial_Y\rho_f(X,Y)/\rho_f(X,X)$ at $Y=X$ via forward differentiation of the log kernel with both legs differentiated **before** setting $Y=X$.
- **Optimization:** `minimizers.lbfgs` runs from three starting points in parallel (gradient tolerance $10^{-10}$, up to 200 line searches, with the pilot point as the middle start) and reports the lowest endpoint.

## Result

The `exact` rows provide an independent JAX reference from the Gibbs state of $H$ in the lowest 128 harmonic levels. Here $\Delta f_G=f-f_{\mathrm{gaussian}}$ and $\Delta f_{\mathrm{ex}}=f-f_{\mathrm{exact}}$ at matching $(\lambda, T)$, and $\kappa_4=\langle X^4\rangle-3\langle X^2\rangle^2$ (divide by 4 for $x$).

| $\lambda$ | $T$ | State | $\nu$ | $r$ | $a$ | $E$ | $S$ | $f$ | $\kappa_4$ | $\Delta f_G$ | $\Delta f_{\mathrm{ex}}$ |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | pilot | 1.5 | 0 | 0.3 | 0.88491588 | 0.62550303 | 0.88491588 | −0.60010098 | 0.32460851 | 0.32576956 |
| 0.1 | 0 | gaussian | 1 | −0.09991563 | 0 | 0.56030737 | 0 | 0.56030737 | 0 | 0 | 0.00116104 |
| 0.1 | 0 | asinh | 1 | −0.07849937 | 0.21103999 | 0.55915025 | 0 | 0.55915025 | −0.08668054 | −0.00115712 | 0.00000392 |
| 0.1 | 0 | exact | | | | 0.55914633 | 0 | 0.55914633 | −0.08718004 | −0.00116104 | 0 |
| 0.1 | 0.5 | pilot | 1.5 | 0 | 0.3 | 0.88491588 | 0.62550303 | 0.57216437 | −0.60010098 | 0.05590572 | 0.05835426 |
| 0.1 | 0.5 | gaussian | 1.17843594 | −0.11199815 | 0 | 0.67060624 | 0.30869519 | 0.51625865 | 0 | 0 | 0.00244854 |
| 0.1 | 0.5 | asinh | 1.18151559 | −0.08609249 | 0.21638060 | 0.67069362 | 0.31253592 | 0.51442566 | −0.13684709 | −0.00183299 | 0.00061555 |
| 0.1 | 0.5 | exact | | | | 0.67206466 | 0.31650911 | 0.51381011 | −0.18057794 | −0.00244854 | 0 |
| 0.1 | 1 | pilot | 1.5 | 0 | 0.3 | 0.88491588 | 0.62550303 | 0.25941285 | −0.60010098 | 0.02474817 | 0.03333766 |
| 0.1 | 1 | gaussian | 1.71739009 | −0.14326849 | 0 | 1.01890212 | 0.78423744 | 0.23466468 | 0 | 0 | 0.00858949 |
| 0.1 | 1 | asinh | 1.72836947 | −0.10662666 | 0.21907731 | 1.02147987 | 0.79151793 | 0.22996194 | −0.34853071 | −0.00470274 | 0.00388675 |
| 0.1 | 1 | exact | | | | 1.02614843 | 0.80007323 | 0.22607519 | −0.62654345 | −0.00858949 | 0 |

**Temperature dependence:** At $T=0$, the `Asinh` map removes 99.7% of the Gaussian free-energy error and reproduces $\kappa_4$ within 0.6%. That error reduction decreases to 75% at $T=0.5$ and 55% at $T=1$ (where $\kappa_4$ reaches 56% of the exact value and entropy lies 0.0086 below exact), because a single scale $a$ transforms every reference harmonic level uniformly whereas anharmonic level spacing grows with energy. Every variational $f$ obeys $f \ge f_{\mathrm{exact}}$ (agreeing to rounding in the $\lambda=0$ control).

**Pilot baseline:** The `pilot` rows evaluate the fixed-parameter trial ($\nu=1.5, r=0, a=0.3$) through the same objective, giving kinetic energy 0.42788586, potential energy 0.45703002, $\kappa_4=-0.60010098$, and entropy 0.62550303 nats.

### Zero-quartic control

At $\lambda=0$, the Gaussian family contains the exact Gibbs state. Both optimized trials recover $r=0$, $\nu=\coth(1/2T)$, exact free energies (0.5, 0.42729327, 0.04132485) within $3\times10^{-16}$, and $|\kappa_4|<5\times10^{-9}$. Because $f-f_{\mathrm{exact}}\propto a^4$ near $a=0$, the $10^{-10}$ gradient tolerance pins the map scale to $|a|\le3.4\times10^{-5}$ (cube-root scaling) with a lowest Hessian eigenvalue near $10^{-8}$. At $T=1$, one of the three starts stopped after a line-search halt along this flat quartic direction while matching the other starts in $f$ to $2\times10^{-16}$.

## Stationarity

`gradient` is the largest gradient component at the endpoint, `gradient_refined` recomputes it with 192 nodes, `hessian_min` is the lowest eigenvalue of the chart Hessian, and `start_spread` is the range of $f$ across all three starts.

| $\lambda$ | $T$ | State | Converged | Starts converged | Searches | Gradient | Gradient, 192 nodes | Lowest Hessian eigenvalue | Start spread |
|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | gaussian | yes | 3 | 5 | 7.7e−15 | 8.1e−15 | 2.8 | 0 |
| 0.1 | 0 | asinh | yes | 3 | 9 | 5.9e−13 | 5.9e−13 | 0.18 | 1.1e−16 |
| 0.1 | 0.5 | gaussian | yes | 3 | 15 | 8.6e−15 | 8.5e−15 | 0.044 | 2.2e−16 |
| 0.1 | 0.5 | asinh | yes | 3 | 17 | 2.7e−11 | 2.7e−11 | 0.044 | 1.1e−16 |
| 0.1 | 1 | gaussian | yes | 3 | 11 | 2.3e−11 | 2.3e−11 | 0.30 | 1.1e−16 |
| 0.1 | 1 | asinh | yes | 3 | 12 | 8.8e−11 | 8.8e−11 | 0.30 | 6.7e−16 |
| 0 | 0 | gaussian | yes | 3 | 3 | 1.8e−13 | 1.9e−13 | 2.0 | 1.1e−16 |
| 0 | 0 | asinh | yes | 3 | 34 | 7.9e−11 | 7.9e−11 | 9.0e−9 | 5.6e−17 |
| 0 | 0.5 | gaussian | yes | 3 | 11 | 2.5e−11 | 2.5e−11 | 0.068 | 2.2e−16 |
| 0 | 0.5 | asinh | yes | 3 | 40 | 8.5e−11 | 8.5e−11 | 7.7e−9 | 1.1e−16 |
| 0 | 1 | gaussian | yes | 3 | 10 | 7.5e−16 | 6.3e−16 | 0.37 | 2.2e−16 |
| 0 | 1 | asinh | yes | 2 | 41 | 7.8e−12 | 7.8e−12 | 6.7e−9 | 2.2e−16 |

For $\lambda=0.1$, all three starts converge to the same $f$ within $7\times10^{-16}$ with a positive-definite Hessian, certifying a local minimum of the three-parameter chart with $a>0$ ($a$ and $-a$ define the same map).

## Two-leg kinetic derivative at the optimum

Every CSV row cross-checks the kinetic energy via three independent routes:

1. **Objective:** Gauss–Hermite over $Z$ with log-kernel derivatives from `local_kinetic`.
2. **Closed-form slope (`kinetic_closed`):** The same nodes using the analytic slope $s=-ZJ/(2\sigma^2)+a^2Z/(2J)$, where $J=dZ/dX=\sqrt{1+a^2Z^2}$ and $\sigma^2=\nu e^{2r}$, integrating $s^2+e^{-2r}(\nu-1/\nu)J^2/4$ (the second term vanishes for a pure reference).
3. **Physical-space grid (`kinetic_grid`):** Gauss–Legendre over physical $X$ on a box spanning the image of ten reference standard deviations, differentiating the density kernel $\rho_f(X,Y)$ directly via $\partial_X\partial_Y$. The same grid evaluates the trace and $\int dX\thinspace dY\thinspace\rho_f(X,Y)^2=1/\nu$.

Largest absolute deviation across all 18 variational rows:

| Check | Largest deviation |
|---|---:|
| Kinetic, 192 against 96 Gauss–Hermite nodes | 2.8e−16 |
| Kinetic, hand-written slope against automatic differentiation | 3.9e−16 |
| Kinetic, 192-node physical grid against Gauss–Hermite | 5.3e−15 |
| Kinetic, 192 against 96 grid nodes | 6.3e−15 |
| Trace on the grid − 1 | 9.8e−15 |
| Purity on the grid − $1/\nu$ | 1.9e−14 |
| $f$, 192 against 96 Gauss–Hermite nodes | 4.4e−16 |
| Exact $f$, 256 against 128 levels | 2.2e−14 |

At the $T=1$ optimum, all three routes give kinetic energy 0.5713235691864. Convergence with respect to the finest rule:

| Gauss–Hermite nodes | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---:|---:|---:|---:|---:|---:|
| $f$ | −1.6e−6 | −1.1e−8 | −1.6e−10 | −1.4e−13 | −4e−16 | 0 |

| Grid nodes per leg | 24 | 48 | 96 |
|---|---:|---:|---:|
| Kinetic | 6.4e−9 | 3e−15 | 6e−15 |

| Harmonic levels | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Exact $f$ | 2.6e−6 | 4.3e−11 | −1.1e−13 | 2.2e−14 |

Quadrature error in $f$ sits below $10^{-15}$, well underneath the gradient tolerance and all reported free-energy differences.

## Cost and limitations

The complete table runs in 0.2–0.3 s after JIT compilation (~20 s including compilation) on one laptop CPU in x64.

- **Single-mode one-parameter scope:** Evaluates one bosonic mode under a one-parameter analytic map ($a$).
- **Finite-temperature residual:** The residual gap to $f_{\mathrm{exact}}$ at $T>0$ reflects the expressivity of the one-parameter trial; all three starts reach the same stationary minimum to gradient $<10^{-10}$.
- **Reference symmetry:** The reference Gaussian is restricted to centered, unsheared states, matching the parity and time-reversal symmetries of $H$.
- **Analyticity strip:** Gauss–Hermite quadrature requires a smooth integrand in $Z$; since $\mathrm{asinh}(aZ)$ is analytic for $|\mathrm{Im}\thinspace Z|<1/|a|$, verify the refinement columns whenever $a\sigma\gtrsim1$.
