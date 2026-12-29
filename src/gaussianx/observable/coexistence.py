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


# Mismatches of the same branches compare equal, so that searches share a compilation.
@dataclass(frozen=True, slots=True)
class _Crossing:
    branches: Callable

    def __call__(self, mu, lo, hi, *args):
        (nu_a, f_a), (nu_b, f_b) = points = self.branches(mu, *args)
        gap = (f_b - f_a) - 2 * mu * (nu_b - nu_a)  # Ω_B − Ω_A
        # dΩ/dμ = −2ν: the denser phase loses at the lower end and wins above.
        end = jnp.where(mu == hi, 1, 0) - jnp.where(mu == lo, 1, 0)
        return jnp.where(end * gap * (nu_b - nu_a) > 0, jnp.nan, gap), points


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
    lo, hi = bracket
    if not (isfinite(lo) and isfinite(hi) and lo < hi):
        raise ValueError("Require a finite, increasing bracket.")
    if not (isfinite(atol) and atol >= 0):
        raise ValueError("Require a finite, nonnegative Ω tolerance.")
    mu, _, gap, points = solvers.zero(_Crossing(branches), lo, hi, lo, hi, *args, xtol=xtol, has_aux=True)
    if abs(gap) > atol:
        raise RuntimeError(f"Unresolved equal-Ω point at {mu}: ΔΩ={gap}.")
    (nu_a, f_a), (nu_b, _) = jax.tree.map(float, points)
    return Tangent(mu, grand_potential(mu, nu_a, f_a), nu_a, nu_b)
