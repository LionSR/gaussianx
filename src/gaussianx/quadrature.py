"""Layer-0 numerical quadrature rules for continuum radial/momentum discretizations.

Provides `QuadratureGrid(nodes, weights, domain)` with factory methods:

- `gauss_legendre(n, a, b)`
- `log_gauss_legendre(n, k_min, k_max, *, shift=0.0)`
- `composite_gauss_legendre(breakpoints, counts)`
- `uniform_midpoint(n, a, b)`
- `gauss_hermite(n, *, normalized=False)`

and the `jax.jit` / `jax.vmap`-compatible shape-preserving interpolant `pchip_interpolate(xq, x, y)`.

Layer-0 purity: imports only stdlib, `numpy`, and `jax`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import jax.numpy as jnp
from jax import Array
import numpy as np


@dataclass(frozen=True, slots=True)
class QuadratureGrid:
    """Immutable 1D quadrature rule `(nodes, weights)` on `domain = (a, b)`."""

    nodes: np.ndarray
    weights: np.ndarray
    domain: tuple[float, float]

    @property
    def n_points(self) -> int:
        """Number of quadrature nodes."""
        return int(self.nodes.shape[0])

    @classmethod
    def gauss_legendre(cls, n: int, a: float = 0.0, b: float = 1.0) -> "QuadratureGrid":
        """Single-panel $n$-point Gauss–Legendre quadrature on $[a, b]$."""
        n_int = int(n)
        a_f, b_f = float(a), float(b)
        if n_int < 1:
            raise ValueError(f"Require n >= 1, got {n}.")
        if not (b_f > a_f):
            raise ValueError(f"Require b > a, got domain ({a_f}, {b_f}).")
        u, w = np.polynomial.legendre.leggauss(n_int)
        half = 0.5 * (b_f - a_f)
        mid = 0.5 * (a_f + b_f)
        nodes = half * u + mid
        weights = half * w
        return cls(
            nodes=np.asarray(nodes, dtype=np.float64),
            weights=np.asarray(weights, dtype=np.float64),
            domain=(a_f, b_f),
        )

    @classmethod
    def log_gauss_legendre(
        cls,
        n: int,
        k_min: float,
        k_max: float,
        *,
        shift: float = 0.0,
    ) -> "QuadratureGrid":
        r"""Exponentially graded Gauss–Legendre quadrature on $[k_{\min}, k_{\max}]$.

        Uses the smooth exponential coordinate map

        $$
        k(t) = s + (k_{\min} - s) e^{\alpha t}, \qquad t \in [0, 1],
        $$

        with $\alpha = \ln\!\bigl((k_{\max} - s)/(k_{\min} - s)\bigr)$ and
        $s < k_{\min} < k_{\max}$, where $s$ is `shift`. Setting `k_min=0.0`,
        `k_max=cutoff`, and `shift=-k_scale` yields the infrared-resolving map

        $$
        k(t) = \Lambda\,\frac{e^{\alpha t} - 1}{e^{\alpha} - 1}, \qquad t \in [0, 1],
        $$

        on $[0, \Lambda]$, where $\Lambda$ is the cutoff.
        """
        n_int = int(n)
        lo, hi, sh = float(k_min), float(k_max), float(shift)
        if n_int < 1:
            raise ValueError(f"Require n >= 1, got {n}.")
        if not (hi > lo):
            raise ValueError(f"Require k_max > k_min, got ({lo}, {hi}).")
        s0 = lo - sh
        if not (s0 > 0.0):
            raise ValueError(f"Require shift < k_min for log_gauss_legendre, got shift={sh}, k_min={lo}.")
        s1 = hi - sh
        alpha = math.log(s1 / s0)
        u, w = np.polynomial.legendre.leggauss(n_int)
        t = 0.5 * (u + 1.0)
        wt = 0.5 * w
        # k(t) = lo + s0 * (exp(alpha * t) - 1) avoids cancellation near lo = 0 and overflow
        span = hi - lo
        scale = span / math.expm1(alpha) if alpha < 700.0 else s0
        nodes = lo + scale * np.expm1(alpha * t)
        dk_dt = scale * alpha * np.exp(alpha * t)
        weights = wt * dk_dt
        return cls(
            nodes=np.asarray(nodes, dtype=np.float64),
            weights=np.asarray(weights, dtype=np.float64),
            domain=(lo, hi),
        )

    @classmethod
    def composite_gauss_legendre(
        cls,
        breakpoints: Sequence[float],
        counts: Sequence[int] | int,
    ) -> "QuadratureGrid":
        """Composite Gauss–Legendre quadrature over adjacent panels defined by `breakpoints`."""
        bps = [float(x) for x in breakpoints]
        if len(bps) < 2:
            raise ValueError("Require at least 2 breakpoints.")
        for lo, hi in zip(bps[:-1], bps[1:]):
            if not (hi > lo):
                raise ValueError(f"Breakpoints must be strictly increasing, got {bps!r}.")

        n_panels = len(bps) - 1
        if isinstance(counts, int):
            panel_counts = [int(counts)] * n_panels
        else:
            panel_counts = [int(c) for c in counts]
            if len(panel_counts) != n_panels:
                raise ValueError(
                    f"Expected {n_panels} panel counts for {len(bps)} breakpoints, got {len(panel_counts)}."
                )
        if any(c < 1 for c in panel_counts):
            raise ValueError(f"All panel node counts must be >= 1, got {panel_counts!r}.")

        rule_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        ks: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for lo, hi, cnt in zip(bps[:-1], bps[1:], panel_counts):
            if cnt not in rule_cache:
                rule_cache[cnt] = np.polynomial.legendre.leggauss(cnt)
            u, w = rule_cache[cnt]
            ks.append(0.5 * (hi - lo) * u + 0.5 * (hi + lo))
            ws.append(0.5 * (hi - lo) * w)

        return cls(
            nodes=np.asarray(np.concatenate(ks), dtype=np.float64),
            weights=np.asarray(np.concatenate(ws), dtype=np.float64),
            domain=(bps[0], bps[-1]),
        )

    @classmethod
    def uniform_midpoint(cls, n: int, a: float = 0.0, b: float = 1.0) -> "QuadratureGrid":
        """Uniform $n$-point midpoint rule on $[a, b]$."""
        n_int = int(n)
        a_f, b_f = float(a), float(b)
        if n_int < 1:
            raise ValueError(f"Require n >= 1, got {n}.")
        if not (b_f > a_f):
            raise ValueError(f"Require b > a, got domain ({a_f}, {b_f}).")
        h = (b_f - a_f) / n_int
        nodes = a_f + (np.arange(n_int, dtype=np.float64) + 0.5) * h
        weights = np.full((n_int,), h, dtype=np.float64)
        return cls(nodes=nodes, weights=weights, domain=(a_f, b_f))

    @classmethod
    def gauss_hermite(cls, n: int, *, normalized: bool = False) -> "QuadratureGrid":
        r"""Physicists' $n$-point Gauss–Hermite quadrature on $(-\infty, \infty)$.

        With `normalized=False` (default), weights integrate against $e^{-x^2}$
        with $\sum_i w_i = \sqrt{\pi}$. With `normalized=True`, weights are divided
        by $\sqrt{\pi}$ so that $\sum_i w_i = 1$.
        """
        n_int = int(n)
        if n_int < 1:
            raise ValueError(f"Require n >= 1, got {n}.")
        nodes, weights = np.polynomial.hermite.hermgauss(n_int)
        if normalized:
            weights = weights / math.sqrt(math.pi)
        return cls(
            nodes=np.asarray(nodes, dtype=np.float64),
            weights=np.asarray(weights, dtype=np.float64),
            domain=(-math.inf, math.inf),
        )


def _pchip_end_slope(h0: Array, h1: Array, d0: Array, d1: Array) -> Array:
    """Shape-preserving three-point boundary slope from the two nearest secants `d0`, `d1`."""
    s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    s = jnp.where((d0 * d1 < 0.0) & (jnp.abs(s) > 3.0 * jnp.abs(d0)), 3.0 * d0, s)
    return jnp.where(s * d0 <= 0.0, 0.0, s)


def pchip_interpolate(xq: Array, x: Array, y: Array) -> Array:
    r"""Shape-preserving monotone cubic Hermite (Fritsch–Carlson PCHIP) interpolation.

    Interpolates samples `y` of shape `(n,)` at strictly increasing nodes `x` onto query
    points `xq` of any shape (argument order of `jnp.interp`), matching
    `scipy.interpolate.PchipInterpolator`. Node slopes
    are weighted harmonic means of adjacent secants (zero at local extrema), so the
    interpolant never overshoots the data. Queries outside $[x_0, x_{n-1}]$ continue the
    boundary cubic. Compatible with `jax.jit`, `jax.vmap`, and `jax.grad`.
    """
    xq, x, y = jnp.asarray(xq), jnp.asarray(x), jnp.asarray(y)
    n = x.shape[0]
    if n < 2:
        raise ValueError(f"pchip_interpolate requires at least 2 nodes, got {n}.")
    h = jnp.diff(x)
    delta = jnp.diff(y) / h
    if n == 2:
        d = jnp.broadcast_to(delta, y.shape)
    else:
        same = delta[:-1] * delta[1:] > 0.0
        w1, w2 = 2.0 * h[1:] + h[:-1], h[1:] + 2.0 * h[:-1]
        safe = lambda v: jnp.where(same, v, 1.0)  # noqa: E731
        inner = jnp.where(same, (w1 + w2) / (w1 / safe(delta[:-1]) + w2 / safe(delta[1:])), 0.0)
        d = jnp.concatenate(
            [
                _pchip_end_slope(h[0], h[1], delta[0], delta[1])[None],
                inner,
                _pchip_end_slope(h[-1], h[-2], delta[-1], delta[-2])[None],
            ]
        )
    i = jnp.clip(jnp.searchsorted(x, xq, side="right") - 1, 0, n - 2)
    t = (xq - x[i]) / h[i]
    t2, t3 = t * t, t * t * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y[i]
        + (t3 - 2.0 * t2 + t) * h[i] * d[i]
        + (3.0 * t2 - 2.0 * t3) * y[i + 1]
        + (t3 - t2) * h[i] * d[i + 1]
    )


__all__ = ["QuadratureGrid", "pchip_interpolate"]
