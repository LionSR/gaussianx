r"""Two-branch grand-potential crossings at fixed temperature and physical chemical potential.

Uses per-site energies and per-spin filling $\nu$ (total particle density
$n = 2\nu$). Locates equal-$\Omega$ (common-tangent) crossings between
branches as candidate coexistence points; local stability, global stability,
and branch selection must be verified separately by the caller.

Searches compile together with the supplied branch callbacks: pass
JAX-traceable functions of the control parameter and array arguments that
return NaN where a branch terminates. Routines that execute on the host can
be wrapped with `solvers.host` using `like=PAIR`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import fma, isfinite

import jax
import jax.numpy as jnp

from .. import solvers


def grand_potential(mu: float, filling: float, free_energy: float) -> float:
    r"""Scalar $\Omega = f - 2\mu\nu$ per site, with unshifted $f = E - TS$ and physical $\mu$.

    All arguments are real scalars with $0 \le \nu \le 1$ per spin. Uses a single
    rounding for the subtraction, important near an equal-$\Omega$ crossing.
    """
    return fma(-2 * mu, filling, free_energy)


@dataclass(frozen=True, slots=True)
class Tangent:
    r"""Common tangent line through two phases $A$ and $B$ at scalar $\mu$ and equal $\Omega$.

    Fillings are per spin in $[0, 1]$. Phase labels may appear in either
    density order: $B$ can be the less dense phase.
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
        r"""Evaluate the common-tangent line $\Omega + 2\mu\nu$ for scalar or array $\nu$, preserving shape.

        Represents a two-phase mixture only on the interval between `filling_a` and
        `filling_b` and continues linearly outside those endpoints.
        """
        return self.grand_potential + 2 * self.mu * filling

    def fraction(self, filling: float) -> float:
        r"""Lever-rule fraction of phase $B$, $(\nu - \nu_A)/(\nu_B - \nu_A)$, for scalar $\nu$."""
        a, b = self.filling_a, self.filling_b
        if not min(a, b) <= filling <= max(a, b):
            raise ValueError("Filling outside the coexistence interval.")
        return (filling - a) / (b - a)


type _Point = tuple[float, float]
# Output structure of `branches`, as solvers.host needs it for a host routine.
PAIR: tuple[_Point, _Point] = (0.0, 0.0), (0.0, 0.0)


def _gap(a, b, mu):
    r"""Grand-potential difference $\Omega_B - \Omega_A$ of two $(\nu, f)$ points at $\mu$, subtracting like terms first."""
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
    r"""Find $\Omega_B - \Omega_A = 0$ for two distinct branches on a $\mu$ bracket.

    For each scalar $\mu$, `branches(mu, *args)` must reoptimize both phases
    and return $\bigl((\nu_A, f_A), (\nu_B, f_B)\bigr)$ in consistent phase order,
    with NaN on loss of either branch. Free energies must be unshifted physical
    free energies per site. Assumes continuous stationary branches with distinct fillings
    throughout the finite interval $\text{lo} < \text{hi}$. Since
    $\mathrm{d}\Omega/\mathrm{d}\mu = -2\nu$, the denser phase wins on the
    high-$\mu$ side: a bracket with the opposite order at either end is rejected.
    Returns the tangent with $\Omega$ taken from phase $A$.

    The search uses `solvers.zero`: it encloses $\mu$ within `xtol`, which is
    separate from the absolute per-site $\Omega$ tolerance `atol` checked here.
    A lost branch, a bracket without a physical crossing, and an unresolved
    $\Omega$ raise `RuntimeError`. Pass a stable `branches` so calls share a
    compilation.
    """
    return _tangent(_Crossing(branches), bracket, (*bracket, *args), xtol, atol)[1]


def endpoint(
    phases: Callable[..., tuple[float, _Point, _Point]],
    bracket: tuple[float, float],
    *args,
    xtol: float,
    atol: float = 1e-10,
) -> tuple[float, Tangent]:
    r"""Find the control $x$ at which a common tangent ends at a prescribed point.

    For each scalar $x$ (a coupling or temperature), `phases(x, *args)` holds
    one phase at the prescribed mean filling, reoptimizes the other at the
    chemical potential $\mu$ of the first, and returns
    $\bigl(\mu, (\nu_A, f_A), (\nu_B, f_B)\bigr)$ in consistent order, with NaN
    on loss of either branch. Inside the two-phase region the prescribed phase
    has the higher $\Omega$ at its own $\mu$, so $\Omega_B - \Omega_A$ changes
    sign where the coexistence interval reaches that filling. Requires opposite
    signs at the ends of the finite bracket.

    `xtol`, `atol`, and failure modes are as in `crossing`. Returns $x$ and the
    tangent there. This locates an equal-$\Omega$ point of the two supplied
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
    r"""Check a tangent against reoptimized neighbors and return both $\partial\nu/\partial\mu$.

    `branches` is as in `crossing` and is evaluated at $\mu \pm h$ in one batch.
    Requires that the denser phase has the lower $\Omega$ above the crossing and
    the higher $\Omega$ below, that the centered $\partial\Omega/\partial\mu$
    equals $-2\nu$ within `atol` on each branch, and that neither density
    response is negative. The responses are centered differences in the order
    $(A, B)$. These checks verify local thermodynamic consistency of the two
    supplied branches; stability against other candidate phases must be assessed
    separately.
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
