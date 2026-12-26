r"""Polaron and cluster as the stable pieces of one curve of stationary states.

The energy of the bosons around an impurity is $E = T + g B$, with $g < 0$ the strength of the attraction and $B$ the
density of the bosons at the impurity. Let $T(B)$ be the lowest energy without the attraction at a given $B$. Stationary
states at a coupling $g$ are the points of slope $T'(B) = -g$, and they are stable where $T$ is convex, that is, where
the inverse scattering length $1/a$, which rises with $|g|$, rises with $B$. Therefore

- the first maximum of $1/a$ along the curve is the largest $1/a$ of a polaron. There it decays into a cluster.
- the minimum behind it is the smallest $1/a$ of a cluster.
- between them both are stable, and a first-order transition occurs where their energies cross.
- without these two extrema the polaron turns into a cluster smoothly.
"""

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Branch:
    r"""Stable states between two ends, as functions of $1/a$.

    Called with one or many values of $1/a$, it returns a dictionary with the `"density"`, `"inv_a"` and the other
    quantities given to `stable_branches`, NaN outside of the branch. `start` and `end` are the states of smallest and
    of largest $1/a$.
    """

    names: tuple[str, ...]
    splines: Any  # of the logarithm of the density
    lower: float
    upper: float

    def _states(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {"density": np.exp(x), **dict(zip(self.names, np.moveaxis(self.splines(x), -1, 0)))}

    @property
    def start(self) -> dict[str, np.ndarray]:
        return self._states(self.lower)

    @property
    def end(self) -> dict[str, np.ndarray]:
        return self._states(self.upper)

    def sample(self, n: int) -> dict[str, np.ndarray]:
        r"""The states at `n` equally spaced values of $\ln B$ from `start` to `end`."""
        return self._states(np.linspace(self.lower, self.upper, n))

    def __call__(self, inv_a: float | np.ndarray) -> dict[str, np.ndarray]:
        from scipy.optimize import brentq

        first, last = float(self.start["inv_a"]), float(self.end["inv_a"])

        def position(y):
            if not first <= y <= last:
                return math.nan
            return brentq(lambda x: np.clip(self.splines(x)[0], first, last) - y, self.lower, self.upper, xtol=1e-13)

        return self._states(np.vectorize(position, otypes=[float])(inv_a))


def stable_branches(density: np.ndarray, inv_a: np.ndarray, **quantities: np.ndarray) -> list[Branch]:
    r"""Split a curve of stationary states into its stable pieces, for a polaron and a cluster or for one of them.

    Parameters
    ----------
    density : np.ndarray
        Density $B$ of the bosons at the impurity, or another positive parameter that rises along the curve.
    inv_a : np.ndarray
        Inverse scattering length at which the state is stationary.
    **quantities : np.ndarray
        Energies and expectation values along the curve. All are interpolated by cubic splines in $\ln B$.
    """
    from scipy.interpolate import CubicSpline

    x, table = np.log(density), np.column_stack([inv_a, *quantities.values()])
    rises = np.concatenate([[False], np.diff(inv_a) > 0.0, [False]])
    pieces = np.flatnonzero(np.diff(rises.astype(int))).reshape(-1, 2)
    branches = []
    for first, last in pieces:
        # Three points beyond each end fix the position of the extremum. One spline for all points would
        # oscillate where the curve jumps from one family of states to another.
        part = slice(max(first - 3, 0), last + 4)
        splines = CubicSpline(x[part], table[part])
        extrema = CubicSpline(x[part], inv_a[part]).derivative().roots(extrapolate=False)
        lower = x[0] if first == 0 else extrema[np.argmin(np.abs(extrema - x[first]))]
        upper = x[-1] if last == len(x) - 1 else extrema[np.argmin(np.abs(extrema - x[last]))]
        branches.append(Branch(("inv_a", *quantities), splines, float(lower), float(upper)))
    return branches


def first_order_point(polaron: Branch, cluster: Branch, energy: str = "E") -> float:
    r"""The $1/a$ at which both branches have the same energy, or NaN if there is none."""
    from scipy.optimize import brentq

    lower = max(polaron.start["inv_a"], cluster.start["inv_a"])
    upper = min(polaron.end["inv_a"], cluster.end["inv_a"])

    def difference(inv_a):
        return float(cluster(inv_a)[energy] - polaron(inv_a)[energy])

    if not lower < upper or difference(lower) * difference(upper) > 0.0:
        return math.nan
    return brentq(difference, lower, upper, xtol=1e-12)


def smallest_slope(density: np.ndarray, inv_a: np.ndarray) -> tuple[float, float]:
    r"""Lowest minimum of $\mathrm{d}(1/a) / \mathrm{d}\ln B$ along a curve, and the $1/a$ where it occurs.

    It is negative where polaron and cluster coexist, positive where one turns smoothly into the other, and zero at the
    critical end point of the first-order transition. NaN if the slope has no minimum between the ends of the curve.
    """
    from scipy.interpolate import CubicSpline

    x = np.log(density)
    curve = CubicSpline(x, inv_a)
    slope = curve.derivative()
    k = slope(x)
    minima = 1 + np.flatnonzero((k[1:-1] < k[:-2]) & (k[1:-1] <= k[2:]))
    if len(minima) == 0:
        return math.nan, math.nan
    turning = slope.derivative().roots(extrapolate=False)
    at = turning[np.argmin(np.abs(turning - x[minima[np.argmin(k[minima])]]))]
    return float(slope(at)), float(curve(at))


__all__ = ["Branch", "first_order_point", "smallest_slope", "stable_branches"]
