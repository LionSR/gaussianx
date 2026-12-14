# Mixed oscillator under a nonlinear point transformation

[Kernel derivation](../../docs/coordinates.md) · [Calculation](quartic.py) · [Original anharmonic example](../../research/legacy/Boson/gaussian_test.py)

Run `python -B benchmarks/coordinates/quartic.py` from the installed checkout.
Take one oscillator with $\hbar=m=\omega=1$ and the quartic coefficient
0.1. In SDC quadratures $X=\sqrt2 x$, $P=\sqrt2 p$, so

$$
H=(P^2+X^2+0.1X^4)/4.
$$

The reference is centered with $\Gamma_b=\nu I$, $\nu=1.5$. We fix
$X=\mathrm{asinh}(a Z)/a$ with $a=0.3$. This is a trial density operator,
not the anharmonic Gibbs state. The map is bijective and odd. The transformed
mean stays zero but its fourth cumulant does not.

The first integration uses Gauss–Legendre nodes on $[-8,8]$ for the physical
variables. It evaluates trace, $\int dX\,dY\,|\rho_f(X,Y)|^2$, and the kinetic
energy $\int dX\,\partial_X\partial_Y \rho_f(X,Y)|_{Y=X}$ by automatic
differentiation. The two legs must be differentiated **before** identification.
The small two-dimensional quadrature is for validation only.

Independently integrate over the original $Z\sim\mathcal N(0,\nu)$ using
96 Gauss–Hermite nodes. Here $J=dZ/dX=\sqrt{1+a^2 Z^2}$. The diagonal
log-kernel derivative in the first leg is $s=-ZJ/(2\nu)+a^2Z/(2J)$.
The independent kinetic integrand is

$$
s^2+(\nu-1/\nu)J^2/4.
$$

The second term vanishes for a pure reference. In the identity limit the
full kinetic energy tends to $\nu/4$, not $1/(4\nu)$.

| Physical-space nodes per leg | Trace | Purity | Kinetic | Potential | Fourth cumulant of $X$ |
|---:|---:|---:|---:|---:|---:|
|128|1|0.66666667|0.42788586|0.45703002|−0.60010098|
|256|1|0.66666667|0.42788586|0.45703002|−0.60010098|

Both rules agree to absolute tolerance $2\times10^{-10}$. The von Neumann
entropy is 0.62550303 nats by unitarity, evaluated from the reference, not
from the output covariance or from the purity.
