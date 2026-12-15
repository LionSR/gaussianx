"""Two stationary branches at fixed temperature and physical chemical potential.

Use per-site energies and filling ν per spin (particle density n = 2ν).
An equal-Ω crossing is a candidate for coexistence, not a spinodal or a
proof of local or global stability. Branch selection is the caller's job.

The searches compile together with the branches they are given: pass
traceable functions of the control and further array arguments, which
return NaN where a branch is lost. Wrap a routine that must stay on the
host in solvers.host, with `like` set to the structure of its output (PAIR).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import fma, isfinite

import jax
import jax.numpy as jnp

from .. import solvers


def grand_potential(mu: float, filling: float, free_energy: float) -> float:
    """Scalar Ω = f − 2μν per site, with unshifted f = E − TS and physical μ.

    All arguments are real scalars with 0 ≤ ν ≤ 1 per spin. Use a single
    rounding for the subtraction, important near an equal-Ω crossing.
    """
    return fma(-2 * mu, filling, free_energy)


@dataclass(frozen=True, slots=True)
class Tangent:
    """Common line through two phases A and B at scalar μ and equal Ω.

    Fillings are per spin in [0, 1]. Keep the phase labels in either
    density order: B can be the less dense phase.
    """

    mu: float
    grand_potential: float
    filling_a: float
    filling_b: float

    def __post_init__(self):
        if not (isfinite(self.mu) and isfinite(self.grand_potential)):
            raise ValueError("Require finite μ and Ω.")
        if not (0 <= self.filling_a <= 1 and 0 <= self.filling_b <= 1):
            raise ValueError("Require fillings per spin in [0, 1].")
        if self.filling_a == self.filling_b:
            raise ValueError("Coexistence requires distinct fillings.")

    def free_energy(self, filling):
        """Line Ω + 2μν for scalar or array ν, preserving shape.

        Outside the endpoints this is a line extension, not a mixture.
        """
        return self.grand_potential + 2 * self.mu * filling

    def fraction(self, filling: float) -> float:
        """Lever-rule fraction of B, (ν − ν_A)/(ν_B − ν_A), for scalar ν."""
        a, b = self.filling_a, self.filling_b
        if not min(a, b) <= filling <= max(a, b):
            raise ValueError("Filling outside the coexistence interval.")
        return (filling - a) / (b - a)


type _Point = tuple[float, float]
# Output structure of `branches`, as solvers.host needs it for a host routine.
PAIR: tuple[_Point, _Point] = (0.0, 0.0), (0.0, 0.0)


def _gap(a, b, mu):
    """Ω_B − Ω_A of two (ν, f) points at μ, subtracting like terms first."""
    return (b[1] - a[1]) - 2 * mu * (b[0] - a[0])


# Mismatches compare equal for the same branches, so searches share a compilation.
@dataclass(frozen=True, slots=True)
class _Crossing:
    branches: Callable

    def __call__(self, mu, lo, hi, *args):
        a, b = self.branches(mu, *args)
        gap = _gap(a, b, mu)
        # dΩ/dμ = −2ν: the denser phase loses at the lower end and wins above.
        end = jnp.where(mu == hi, 1, 0) - jnp.where(mu == lo, 1, 0)
        return jnp.where(end * gap * (b[0] - a[0]) > 0, jnp.nan, gap), (mu, a, b)


@dataclass(frozen=True, slots=True)
class _Endpoint:
    phases: Callable

    def __call__(self, x, *args):
        mu, a, b = self.phases(x, *args)
        return _gap(a, b, mu), (mu, a, b)


@partial(jax.jit, static_argnums=0)
def _neighbors(branches, mus, *args):
    return jax.vmap(lambda mu: branches(mu, *args))(mus)


def _tangent(mismatch, bracket, args, xtol, atol):
    lo, hi = bracket
    if not (isfinite(lo) and isfinite(hi) and lo < hi):
        raise ValueError("Require a finite, increasing bracket.")
    if not (isfinite(atol) and atol >= 0):
        raise ValueError("Require a finite, nonnegative Ω tolerance.")
    x, _, gap, (mu, a, b) = solvers.zero(
        mismatch, lo, hi, *args, xtol=xtol, has_aux=True
    )
    if abs(gap) > atol:
        raise RuntimeError(f"Unresolved equal-Ω point at {x}: ΔΩ={gap}.")
    mu, (nu_a, f_a), (nu_b, _) = jax.tree.map(float, (mu, a, b))
    return x, Tangent(mu, grand_potential(mu, nu_a, f_a), nu_a, nu_b)


def crossing(
    branches: Callable[..., tuple[_Point, _Point]],
    bracket: tuple[float, float],
    *args,
    xtol: float,
    atol: float = 1e-10,
) -> Tangent:
    """Find Ω_B − Ω_A = 0 for two distinct branches on a μ bracket.

    For each scalar μ, `branches(mu, *args)` must reoptimize both phases
    and return ((ν_A, f_A), (ν_B, f_B)) in consistent phase order, with NaN
    on loss of either branch. Use physical free energies, not shifted plot
    ordinates. Assume continuous stationary branches with distinct fillings
    throughout the finite interval lo < hi. Since dΩ/dμ = −2ν, the denser
    phase wins on the high-μ side: a bracket with the opposite order at
    either end is rejected. Return the tangent with Ω taken from phase A.

    The search is solvers.zero: it encloses μ within xtol, which is separate
    from the absolute per-site Ω tolerance `atol` checked here. A lost
    branch, a bracket without a physical crossing and an unresolved Ω raise
    RuntimeError. Pass a stable `branches`, so that calls share a compilation.
    """
    return _tangent(_Crossing(branches), bracket, (*bracket, *args), xtol, atol)[1]


def endpoint(
    phases: Callable[..., tuple[float, _Point, _Point]],
    bracket: tuple[float, float],
    *args,
    xtol: float,
    atol: float = 1e-10,
) -> tuple[float, Tangent]:
    """Find the control x at which a common tangent ends at a prescribed point.

    For each scalar x (a coupling or temperature), `phases(x, *args)` holds
    one phase at the prescribed mean filling, reoptimizes the other at the
    chemical potential μ of the first and returns (μ, (ν_A, f_A), (ν_B, f_B))
    in consistent order, with NaN on loss of either branch. Inside the
    two-phase region the prescribed phase has the higher Ω at its own μ, so
    Ω_B − Ω_A changes sign where the coexistence interval reaches that
    filling. Require opposite signs at the ends of the finite bracket.

    `xtol`, `atol` and the failures are as in crossing. Return x and the
    tangent there. This locates an equal-Ω point of the two supplied
    branches only.
    """
    return _tangent(_Endpoint(phases), bracket, args, xtol, atol)


def responses(
    branches: Callable[..., tuple[_Point, _Point]],
    line: Tangent,
    h: float,
    *args,
    atol: float = 1e-6,
) -> tuple[float, float]:
    """Check a tangent against reoptimized neighbors and return both ∂ν/∂μ.

    `branches` is as in crossing and is evaluated at μ ± h in one batch.
    Require that the denser phase has the lower Ω above the crossing and the
    higher Ω below, that the centered ∂Ω/∂μ equals −2ν within atol on each
    branch, and that neither density response is negative. The responses are
    centered differences in the order (A, B). They test the two supplied
    branches, not stability against any other state.
    """
    if not (isfinite(h) and h > 0):
        raise ValueError("Require a positive finite μ step.")
    mus = line.mu + h * jnp.array([-1.0, 1.0])
    sides = _neighbors(branches, mus, *args)
    below, above = _gap(*sides, mus) * (line.filling_b - line.filling_a)
    if not below > 0 > above:
        raise RuntimeError("Grand potentials do not exchange order.")
    chi = []
    for (nu, f), n in zip(sides, (line.filling_a, line.filling_b), strict=True):
        slope = float(jnp.diff(f - 2 * mus * nu)[0]) / (2 * h)
        if not abs(slope + 2 * n) <= atol:
            raise RuntimeError(f"∂Ω/∂μ = {slope} differs from −2ν = {-2 * n}.")
        chi.append(float(jnp.diff(nu)[0]) / (2 * h))
    if not min(chi) >= 0:
        raise RuntimeError(f"Negative density response: {chi}.")
    return chi[0], chi[1]
