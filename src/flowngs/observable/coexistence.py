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


def _potentials(mu, a, b):
    """Return Ω_A and Ω_B − Ω_A for two distinct (ν, f) points at μ."""
    omega_a, omega_b = (grand_potential(mu, *point) for point in (a, b))
    gap = omega_b - omega_a
    if not (0 <= a[0] <= 1 and 0 <= b[0] <= 1 and a[0] != b[0] and isfinite(gap)):
        raise ValueError(f"Require distinct physical fillings and finite Ω at μ={mu}.")
    return omega_a, gap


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
        a, b = branches(mu)
        return a[0], b[0], *_potentials(mu, a, b)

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


def endpoint(
    phases: Callable[[float], tuple[float, _Point, _Point]],
    bracket: tuple[float, float],
    *,
    solve: Callable[[Callable[[float], float], float, float], float],
    atol: float = 1e-10,
) -> tuple[float, Tangent]:
    """Find the control x at which a common tangent ends at a prescribed point.

    For each scalar x (a coupling or temperature), `phases(x)` holds one
    phase at the prescribed mean filling, reoptimizes the other at the
    chemical potential μ of the first and returns (μ, (ν_A, f_A), (ν_B, f_B))
    in consistent order, raising on loss of either branch. Inside the
    two-phase region the prescribed phase has the higher Ω at its own μ, so
    Ω_B − Ω_A changes sign where the coexistence interval reaches that
    filling. Require opposite signs at the ends of the finite bracket.

    `solve` and `atol` are as in crossing. Return x and the tangent there.
    This locates an equal-Ω point of the two supplied branches only.
    """
    lo, hi = bracket
    if not (isfinite(lo) and isfinite(hi) and lo < hi):
        raise ValueError("Require a finite, increasing control bracket.")

    @cache
    def evaluate(x):
        mu, a, b = phases(x)
        return mu, a[0], b[0], *_potentials(mu, a, b)

    def mismatch(x):
        return evaluate(x)[-1]

    if not mismatch(lo) * mismatch(hi) <= 0:
        raise ValueError("Bracket does not enclose an end of the tangent.")
    x = solve(mismatch, lo, hi)
    if not lo <= x <= hi:
        raise RuntimeError(f"Root outside the control bracket: {x}.")
    mu, a, b, omega, gap = evaluate(x)
    if abs(gap) > atol:
        raise RuntimeError(f"Unresolved end of the tangent at {x}: ΔΩ={gap}.")
    return x, Tangent(mu, omega, a, b)


def responses(
    branches: Callable[[float], tuple[_Point, _Point]],
    line: Tangent,
    h: float,
    *,
    atol: float = 1e-6,
) -> tuple[float, float]:
    """Check a tangent against reoptimized neighbors and return both ∂ν/∂μ.

    `branches` is as in crossing and is called at μ ± h. Require that the
    denser phase has the lower Ω above the crossing and the higher Ω below,
    that the centered ∂Ω/∂μ equals −2ν within atol on each branch, and
    that neither density response is negative. The responses are centered
    differences in the order (A, B). They test the two supplied branches,
    not stability against any other state.
    """
    if not (isfinite(h) and h > 0):
        raise ValueError("Require a positive finite μ step.")
    sides = {s: branches(line.mu + s * h) for s in (-1, 1)}
    denser = 1 if line.filling_a < line.filling_b else -1
    for s, pair in sides.items():
        if not s * denser * _potentials(line.mu + s * h, *pair)[1] < 0:
            raise RuntimeError("Grand potentials do not exchange order.")
    chi = []
    for (n0, f0), (n1, f1), n in zip(
        sides[-1], sides[1], (line.filling_a, line.filling_b), strict=True
    ):
        slope = (
            grand_potential(line.mu + h, n1, f1) - grand_potential(line.mu - h, n0, f0)
        ) / (2 * h)
        if not abs(slope + 2 * n) <= atol:
            raise RuntimeError(f"∂Ω/∂μ = {slope} differs from −2ν = {-2 * n}.")
        chi.append((n1 - n0) / (2 * h))
    if not min(chi) >= 0:
        raise RuntimeError(f"Negative density response: {chi}.")
    return chi[0], chi[1]
