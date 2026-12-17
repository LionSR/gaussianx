# Quartic oscillator under an optimized point transformation

[Kernel derivation](../../docs/coordinates.md) · [Calculation](quartic.py) · [Table](quartic.csv) · [Map](../../src/vargaussx/transformations/coordinates.py) · [Original anharmonic example](../../research/legacy/Boson/gaussian_test.py)

~~~sh
python -B -m benchmarks.coordinates.quartic          # print both tables
python -B -m benchmarks.coordinates.quartic --write  # regenerate quartic.csv
~~~

Take one oscillator with $\hbar=m=\omega=1$,
$H=p^2/2+x^2/2+\lambda x^4$ and $\lambda=0.1$. In SDC quadratures
$X=\sqrt2x$, $P=\sqrt2p$,

$$
H=(P^2+X^2+\lambda X^4)/4 .
$$

## Trial state and objective

The reference is a centered Gaussian with $\Gamma_b=\nu\,\mathrm{diag}(e^{2r},e^{-2r})$.
The unitary [`Asinh`](../../src/vargaussx/transformations/coordinates.py) map
$X=\mathrm{asinh}(aZ)/a$ acts on its position kernel. It is odd and
bijective, compresses the tails, and is the identity at $a=0$. The chart is
$(\log n, r, a)$ with $\nu=1+2n$. A separate scale of the map would repeat
the squeezing $r$.

One function `free_energy(free, fixed, T, lam, rule)` serves every row. The
keys in `free` are optimized and those in `fixed` are not:

| Trial | Free | Fixed |
|---|---|---|
| `pilot` | none | $\nu=1.5$, $r=0$, $a=0.3$ |
| `gaussian` | $\log n$, $r$ | $a=0$ |
| `asinh` | $\log n$, $r$, $a$ | |

At $T=0$ the optimized trials are pure: $\nu=1$ is fixed and $\log n$ is not
a coordinate. The entropy is that of the reference, exact because the map
is unitary. It is never taken from the output covariance or from the purity.

The energy is an average over the reference variable $Z\sim\mathcal N(0,\nu e^{2r})$
with 96 Gauss–Hermite nodes. The kinetic term is
`transformations.local_kinetic`: at each node,
$\partial_X\partial_Y\rho_f(X,Y)/\rho_f(X,X)$ at $Y=X$ by forward
differentiation of the log kernel. The two legs are differentiated **before**
they are identified.

`minimizers.lbfgs` runs from three starts at once, with gradient tolerance
$10^{-10}$ and at most 200 searches. The middle start is the pilot point.
The row is the lowest end point.

## Result

`exact` is a reference and never an input: the Gibbs state of $H$ in the
lowest 128 harmonic levels, in JAX. $\Delta f_G=f-f_{\mathrm{gaussian}}$ and
$\Delta f_{\mathrm{ex}}=f-f_{\mathrm{exact}}$ at the same $\lambda$ and $T$.
$\kappa_4=\langle X^4\rangle-3\langle X^2\rangle^2$; divide by 4 for $x$.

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

**The map is a variational improvement, not the Gibbs state.** At $T=0$ it
removes 99.7% of the Gaussian error in $f$ and reproduces $\kappa_4$ to 0.6%.
The share falls to 75% at $T=0.5$ and 55% at $T=1$, where $\kappa_4$ is 56% of
the exact value and the entropy is still 0.0086 below it. One scale $a$ acts on
all levels of the reference alike; the anharmonic levels are not equally
spaced. Every variational $f$ lies above the reference, as it must, or agrees with it to rounding in the control.

The `pilot` rows are the former fixed-parameter script, now the same code with
nothing free: kinetic 0.42788586, potential 0.45703002, $\kappa_4=-0.60010098$
and entropy 0.62550303 nats as before. It is a valid trial but a poor one.

### Zero-quartic control

At $\lambda=0$ the Gaussian family contains the Gibbs state. Both optimized
trials return $r=0$, $\nu=\coth(1/2T)$ and the exact $f$
(0.5, 0.42729327, 0.04132485) within $3\times10^{-16}$, and $|\kappa_4|<5\times10^{-9}$.
The map scale ends at $|a|\le3.4\times10^{-5}$, **not** at zero to rounding:
there $f-f_{\mathrm{exact}}\propto a^4$, so the gradient tolerance fixes $a$
only to its cube root and the lowest Hessian eigenvalue is $10^{-8}$. At
$T=1$ one of the three starts stopped in a failed line search on this flat
direction before the tolerance; its value agrees with the others to
$2\times10^{-16}$.

## Stationarity

`gradient` is the largest component at the end point; `gradient_refined`
recomputes it with 192 nodes. `hessian_min` is the lowest eigenvalue of the
chart Hessian. `start_spread` is the range of $f$ over the three starts.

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

For $\lambda=0.1$ all starts reach the same $f$ to $7\times10^{-16}$ with a
positive-definite Hessian. This certifies a local minimum of this
three-parameter chart with $a>0$; $a$ and $-a$ are the same map.

## Two-leg kinetic derivative at the optimum

Every row of the CSV repeats the check. Three routes give the kinetic energy:

1. **Objective.** Gauss–Hermite over $Z$, log-kernel derivatives by `local_kinetic`.
2. **Second derivative route** (`kinetic_closed`). The same nodes with the
   slope written by hand. With $J=dZ/dX=\sqrt{1+a^2Z^2}$ and $\sigma^2=\nu e^{2r}$,
   $s=-ZJ/(2\sigma^2)+a^2Z/(2J)$ and the integrand is
   $s^2+e^{-2r}(\nu-1/\nu)J^2/4$. The second term vanishes for a pure reference.
3. **Second integration** (`kinetic_grid`). Gauss–Legendre over physical $X$
   on a box ending at the image of ten reference standard deviations, with
   $\partial_X\partial_Y$ of the density itself, not of its logarithm. The same
   grid gives the trace and $\int dX\,dY\,\rho_f(X,Y)^2=1/\nu$.

Largest absolute deviation over all 18 variational rows:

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

At the $T=1$ optimum the kinetic energy is 0.5713235691864 by all three
routes. Refinement there, as a difference from the finest rule:

| Gauss–Hermite nodes | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---:|---:|---:|---:|---:|---:|
| $f$ | −1.6e−6 | −1.1e−8 | −1.6e−10 | −1.4e−13 | −4e−16 | 0 |

| Grid nodes per leg | 24 | 48 | 96 |
|---|---:|---:|---:|
| Kinetic | 6.4e−9 | 3e−15 | 6e−15 |

| Harmonic levels | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Exact $f$ | 2.6e−6 | 4.3e−11 | −1.1e−13 | 2.2e−14 |

The quadrature error of $f$ is below $10^{-15}$, far under the gradient
tolerance and the reported differences.

## Cost and limitations

The whole table takes 0.2–0.3 s once compiled and about 20 s with
compilation, on one laptop CPU with x64.

- One mode and one map parameter. Nothing here is a trainable family or a
  many-mode kernel.
- The finite-temperature gap is a property of this trial, not of the
  optimizer: the minima are stationary to $10^{-10}$ and the same from three starts.
- The trial is centered and unsheared, as the parity and time reversal of $H$
  allow. A displaced or chirped reference was not tried.
- The Gauss–Hermite rule relies on a smooth integrand in $Z$: the map is
  analytic only for $|\mathrm{Im}\,Z|<1/|a|$. Recheck the refinement columns for
  $a\sigma\gtrsim1$.
