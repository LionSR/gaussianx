"""Two stationary branches at fixed temperature and physical chemical potential.

Use per-site energies and filling ν per spin (particle density n = 2ν).
An equal-Ω crossing is a candidate for coexistence, not a spinodal or a
proof of local or global stability. Branch selection is the caller's job.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import fma, isfinite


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


def crossing(
    branches: Callable[[float], tuple[_Point, _Point]],
    bracket: tuple[float, float],
    *,
    solve: Callable[[Callable[[float], float], float, float], float],
    atol: float = 1e-10,
) -> Tangent:
    """Find Ω_B − Ω_A = 0 for two distinct branches on a μ bracket.

    For each scalar μ, `branches(mu)` must reoptimize both phases and return
    ((ν_A, f_A), (ν_B, f_B)) in consistent phase order, raising on loss of
    either branch. Use physical free energies, not shifted plot ordinates.
    Assume continuous stationary branches with distinct fillings throughout
    the finite interval lo < hi. Since dΩ/dμ = −2ν, the denser phase wins
    on the high-μ side. Return the tangent with Ω taken from phase A.

    Supply a bracketed scalar root finder `solve(mismatch, lo, hi)` such as
    scipy.optimize.brentq. Its μ tolerance is separate from the absolute
    per-site Ω tolerance `atol` checked here. Solver failures propagate.
    """
    lo, hi = bracket
    if not (isfinite(lo) and isfinite(hi) and lo < hi):
        raise ValueError("Require a finite, increasing μ bracket.")
    if not (isfinite(atol) and atol >= 0):
        raise ValueError("Require a finite, nonnegative Ω tolerance.")

    @cache
    def evaluate(mu):
        (a, fa), (b, fb) = branches(mu)
        omega_a = grand_potential(mu, a, fa)
        omega_b = grand_potential(mu, b, fb)
        gap = omega_b - omega_a
        if not (0 <= a <= 1 and 0 <= b <= 1 and a != b and isfinite(gap)):
            raise ValueError(
                f"Require distinct physical fillings and finite Ω at μ={mu}."
            )
        return a, b, omega_a, gap

    a, b, _, left = evaluate(lo)
    b_denser = a < b

    def mismatch(mu):
        x, y, _, gap = evaluate(mu)
        if (x < y) != b_denser:
            raise ValueError(f"Branch density order changed at μ={mu}.")
        return gap

    right = mismatch(hi)
    if not (left >= 0 >= right if b_denser else left <= 0 <= right):
        raise ValueError("Bracket does not enclose a physical Ω crossing.")
    mu = solve(mismatch, lo, hi)
    if not lo <= mu <= hi:
        raise RuntimeError(f"Root outside the μ bracket: {mu}.")
    gap = mismatch(mu)
    if abs(gap) > atol:
        raise RuntimeError(f"Unresolved Ω crossing at μ={mu}: ΔΩ={gap}.")
    a, b, omega, _ = evaluate(mu)
    return Tangent(mu, omega, a, b)
