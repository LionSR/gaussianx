"""Layer-0 numerical quadrature rules for continuum radial/momentum discretizations.

Provides `QuadratureGrid(nodes, weights, domain)` with factory methods:

- `gauss_legendre(n, a, b)`
- `log_gauss_legendre(n, k_min, k_max, *, shift=0.0)`
- `composite_gauss_legendre(breakpoints, counts)`
- `uniform_midpoint(n, a, b)`
- `gauss_hermite(n, *, normalized=False)`

`filon_cosine(nodes, values, t)` evaluates oscillatory cosine transforms of sampled functions, and
`pchip_interpolate(xq, x, y)` is a `jax.jit` / `jax.vmap`-compatible shape-preserving interpolant.

`sinc_dvr` and `sine_dvr` discretize derivatives on a grid symmetric about zero, and `parity_eigh`
diagonalizes a reflection-symmetric matrix on such a grid in its even and odd blocks.

`su2_spin_grid` is the Euler-angle quadrature of the spin-projection operator, and `exact_su2_grid`
gives the smallest grid on which it projects a determinant exactly.

`complete_elliptic_ke` evaluates both complete elliptic integrals, including near the logarithmic pole.

Layer-0 purity: imports only stdlib, `numpy`, `jax`, and the Layer-0 sibling `group.su2`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .group import su2


@lru_cache(maxsize=64)
def _legendre_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre rule on [-1, 1]. Computing it takes longer than most integrals, so the rules are kept."""
    rule = np.polynomial.legendre.leggauss(n)
    for values in rule:
        values.flags.writeable = False
    return rule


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
    def gauss_legendre(cls, n: int, a: float = 0.0, b: float = 1.0) -> QuadratureGrid:
        """Single-panel $n$-point Gauss–Legendre quadrature on $[a, b]$."""
        n_int = int(n)
        a_f, b_f = float(a), float(b)
        if n_int < 1:
            raise ValueError(f"Require n >= 1, got {n}.")
        if not (b_f > a_f):
            raise ValueError(f"Require b > a, got domain ({a_f}, {b_f}).")
        u, w = _legendre_rule(n_int)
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
    ) -> QuadratureGrid:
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
        u, w = _legendre_rule(n_int)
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
    ) -> QuadratureGrid:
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

        ks: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for lo, hi, cnt in zip(bps[:-1], bps[1:], panel_counts):
            u, w = _legendre_rule(cnt)
            ks.append(0.5 * (hi - lo) * u + 0.5 * (hi + lo))
            ws.append(0.5 * (hi - lo) * w)

        return cls(
            nodes=np.asarray(np.concatenate(ks), dtype=np.float64),
            weights=np.asarray(np.concatenate(ws), dtype=np.float64),
            domain=(bps[0], bps[-1]),
        )

    @classmethod
    def uniform_midpoint(cls, n: int, a: float = 0.0, b: float = 1.0) -> QuadratureGrid:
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
    def gauss_hermite(cls, n: int, *, normalized: bool = False) -> QuadratureGrid:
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


def filon_cosine(nodes, values, t):
    r"""Cosine transform $\int f(x)\cos(xt)\,dx$ of the piecewise-linear interpolant of samples.

    Each panel is integrated in closed form (Filon's rule for linear panels), so the
    error is the interpolation error of $f$ for every $t$. A fixed-node rule aliases
    once $t$ exceeds the inverse node spacing. With panel widths $h_j$, midpoints
    $m_j$ and slopes $s_j$ the sum telescopes to

    $$
    \Bigl[f(x)\,\frac{\sin xt}{t}\Bigr]_{x_0}^{x_N}
    - \sum_j s_j\,\frac{2\sin(m_j t)\sin(h_j t/2)}{t^2},
    $$

    which reduces to the trapezoidal rule at $t = 0$.

    Parameters
    ----------
    nodes, values : array
        Strictly increasing sample points of shape `(N,)` and samples of shape `(..., N)`.
    t : array or float
        Transform variable of any shape, broadcast against the leading axes of `values`.

    Notes
    -----
    The arithmetic runs in the array namespace of `values`, so JAX samples stay on
    their device and the transform can be traced, differentiated and batched.
    """
    xp = values.__array_namespace__() if hasattr(values, "__array_namespace__") else np
    x, f = xp.asarray(nodes), xp.asarray(values)
    tt = xp.asarray(t)[..., None] / np.pi
    h = xp.diff(x)
    mid = 0.5 * (x[1:] + x[:-1])
    ends = f[..., -1:] * x[-1] * xp.sinc(x[-1] * tt) - f[..., :1] * x[0] * xp.sinc(x[0] * tt)
    panels = xp.diff(f, axis=-1) * mid * xp.sinc(mid * tt) * xp.sinc(0.5 * h * tt)
    return ends[..., 0] - panels.sum(axis=-1)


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
        safe = lambda v: jnp.where(same, v, 1.0)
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


def sinc_dvr(n: int, x_max: float | Array) -> tuple[Array, Array, Array]:
    r"""Colbert–Miller sinc grid on $[-x_{\max}, x_{\max}]$: nodes, $-d^2/dx^2$ and $d/dx$.

    With spacing $\Delta x$, the matrix elements are

    $$
    \Bigl(-\frac{d^2}{dx^2}\Bigr)_{ii} = \frac{\pi^2}{3 \Delta x^2}, \qquad
    \Bigl(-\frac{d^2}{dx^2}\Bigr)_{i \ne j} = \frac{2 (-1)^{i - j}}{\Delta x^2 (i - j)^2}, \qquad
    \Bigl(\frac{d}{dx}\Bigr)_{i \ne j} = \frac{(-1)^{i - j}}{\Delta x (i - j)}.
    $$

    The matrix of $d/dx$ is real and antisymmetric, with zero diagonal; the momentum is $-i\,d/dx$.
    """
    if n < 3:
        raise ValueError(f"sinc_dvr requires n >= 3, got {n}.")
    x = jnp.linspace(-x_max, x_max, n)
    dx = x[1] - x[0]
    diff = np.arange(n)[:, None] - np.arange(n)
    gap = np.where(diff == 0, 1, diff)  # the diagonal is set separately
    off = (-1.0) ** diff / gap
    minus_d2 = np.where(diff == 0, np.pi**2 / 3.0, 2.0 * off / gap) / dx**2
    return x, minus_d2, np.where(diff == 0, 0.0, off) / dx


def sine_dvr(n: int, x_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Sine grid on $(-x_{\max}, x_{\max})$ with vanishing boundary values: nodes, $-d^2/dx^2$ and $d/dx$.

    The particle-in-a-box functions $\phi_a(y) = \sqrt{2/L}\sin(a\pi y/L)$ have
    $\langle\phi_a|\phi_b'\rangle = 4ab/[L(a^2 - b^2)]$ for odd $a + b$ and zero
    otherwise. The symmetric orthogonal sine transform maps them to grid points.
    """
    a = np.arange(1, n + 1)
    length = 2.0 * x_max
    x = -x_max + a * length / (n + 1)
    S = math.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(a, a) / (n + 1))
    odd = (a[:, None] + a[None, :]) % 2 == 1
    gap = np.where(odd, a[:, None] ** 2 - a[None, :] ** 2, 1)
    d1 = np.where(odd, 4.0 * np.outer(a, a) / (length * gap), 0.0)
    return x, (S * (np.pi * a / length) ** 2) @ S, S @ d1 @ S


def parity_bases(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal columns spanning the even and the odd vectors on `n` points symmetric about zero."""
    right = np.eye(n)[:, n // 2 :]
    even = right + right[::-1]
    odd = (right - right[::-1])[:, n % 2 :]  # an odd vector vanishes at the center
    return even / np.linalg.norm(even, axis=0), odd / math.sqrt(2.0)


def parity_eigh(H: Array, n_states: int) -> tuple[Array, Array]:
    r"""Lowest eigenvalues and eigenvectors of a reflection-symmetric one-dimensional Hamiltonian.

    Bound states of a symmetric well alternate in parity, so state $i$ has parity $(-1)^i$. The even
    and odd blocks are solved separately, which keeps this order when the tunneling splitting falls
    below floating-point precision.
    """
    n = H.shape[0]
    if n_states > n:
        raise ValueError(f"A grid of {n} points has fewer than {n_states} states.")
    energies, states = jnp.zeros(n_states, H.dtype), jnp.zeros((n, n_states), H.dtype)
    for parity, basis in enumerate(parity_bases(n)):
        e, v = jnp.linalg.eigh(basis.T @ H @ basis)
        count = (n_states + 1 - parity) // 2
        energies = energies.at[parity::2].set(e[:count])
        states = states.at[:, parity::2].set(basis @ v[:, :count])
    return energies, states


def exact_su2_grid(n_sites: int, n_electrons: int, *, S: float = 0.0, M: float = 0.0) -> tuple[int, int]:
    r"""Smallest `(n_alpha, n_beta)` for which the spin projection of any determinant is exact.

    A determinant of $N_e$ electrons on $N$ sites has spin components $S' \le S_{\max} = \min(N_e, 2N - N_e)/2$.
    A uniform grid of $n$ angles $\alpha$ (or $\gamma$) is exact once $n > S_{\max} + |M|$, and $n_\beta$
    Gauss–Legendre nodes integrate the remaining polynomial of degree $S + S_{\max}$ in $\cos\beta$ once
    $2 n_\beta - 1 \ge S + S_{\max}$. UHF determinants need only the $\beta$ grid.
    """
    s_max = min(n_electrons, 2 * n_sites - n_electrons) / 2
    return math.floor(s_max + abs(M)) + 1, math.floor((S + s_max) / 2) + 1


def su2_spin_grid(
    S: float, M: float, K: float, *, n_beta: int, n_alpha: int = 1, n_gamma: int = 1
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    r"""Euler-angle quadrature of the spin projector $\hat{P}^S_{MK}$ with its spin-$1/2$ rotation matrices.

    Returns `((r_dd, r_du, r_ud, r_uu), weights)` over the flattened
    $(\alpha, \beta, \gamma)$ grid, in $(\downarrow, \uparrow)$ order: Gauss–Legendre in
    $\cos\beta$ and uniform midpoints in $\alpha$ and $\gamma$. A single node in
    $\alpha$ or $\gamma$ sits at zero with unit weight, as suits an $\hat{S}_z$ eigenstate.
    """
    # Gauss-Legendre in x = cos(beta) in [-1, 1] -> int_0^pi sin(beta) d(beta) f(beta) = sum_b w_b f(arccos x_b)
    gl = QuadratureGrid.gauss_legendre(int(n_beta), -1.0, 1.0)
    betas = np.arccos(np.clip(gl.nodes, -1.0, 1.0))
    two_s, two_m, two_k = (int(round(2.0 * float(v))) for v in (S, M, K))
    if abs(two_m) > two_s or abs(two_k) > two_s or (two_s - two_m) % 2 != 0 or (two_s - two_k) % 2 != 0:
        raise ValueError(f"Invalid spin quantum numbers S={S}, M={M}, K={K}.")
    # d^S_{MK}(beta) is entry (S - M, S - K) of the spin-S lift of exp(-i beta S_y).
    with jax.enable_x64(), jax.ensure_compile_time_eval():
        d_mk = np.asarray(
            su2.su2_to_spin_S_element(
                su2.euler_to_su2(jnp.asarray(betas), 0.0), 0.5 * two_s, (two_s - two_m) // 2, (two_s - two_k) // 2
            ).real
        )
    wb = 0.5 * (2.0 * float(S) + 1.0) * gl.weights * d_mk

    def phase_average(n_nodes: int, projection: float) -> tuple[np.ndarray, np.ndarray]:
        """Nodes and weights of the average of one azimuthal angle with the phase of `projection`."""
        if n_nodes == 1:
            return np.zeros(1), np.ones(1, dtype=np.complex128)
        grid = QuadratureGrid.uniform_midpoint(int(n_nodes), 0.0, 2.0 * math.pi)
        return grid.nodes, grid.weights / (2.0 * math.pi) * np.exp(1j * float(projection) * grid.nodes)

    alphas, wa = phase_average(n_alpha, M)
    gammas, wg = phase_average(n_gamma, K)

    # Build 2x2 SU(2) spin rotation matrices in (down, up) convention for all (alpha, beta, gamma) nodes
    a_g, b_g, g_g = np.meshgrid(alphas, betas, gammas, indexing="ij")
    wa_g, wb_g, wg_g = np.meshgrid(wa, wb, wg, indexing="ij")
    a_flat, b_flat, g_flat = a_g.ravel(), b_g.ravel(), g_g.ravel()
    w_spin = (wa_g * wb_g * wg_g).ravel()

    cb = np.cos(0.5 * b_flat)
    sb = np.sin(0.5 * b_flat)
    r = (
        np.exp(0.5j * (a_flat + g_flat)) * cb,
        np.exp(0.5j * (a_flat - g_flat)) * sb,
        -np.exp(-0.5j * (a_flat - g_flat)) * sb,
        np.exp(-0.5j * (a_flat + g_flat)) * cb,
    )
    return r, w_spin


@partial(jax.jit, static_argnames="n_iter")
def complete_elliptic_ke(
    m: Array | complex | float,
    *,
    b0: Array | complex | float | None = None,
    one_minus_m: Array | complex | float | None = None,
    n_iter: int = 20,
) -> tuple[Array, Array]:
    r"""Pure-JAX complete elliptic integrals $K(m)$ and $E(m)$ via the AGM.

    Evaluates

    $$
    K(m) = \int_0^{\pi/2} \frac{d\phi}{\sqrt{1 - m\sin^2\phi}},
    \qquad
    E(m) = \int_0^{\pi/2} \sqrt{1 - m\sin^2\phi}\,d\phi
    $$

    for real or complex parameter $m \in \mathbb{C} \setminus [1, \infty)$ using
    the arithmetic–geometric mean iteration $a_{k+1} = \frac{1}{2}(a_k + b_k)$,
    $b_{k+1} = \sqrt{a_k}\sqrt{b_k}$, initialized with $a_0 = 1$ and
    $b_0 = \sqrt{1 - m}$ ($\mathrm{Re}\,b_0 \ge 0$). Passing `one_minus_m` avoids
    catastrophic cancellation as $m \to 1$; passing `b0` selects a smooth analytic
    branch across negative real $1 - m$. At $m = 1$ the result is $(\infty, 1)$.
    """
    m_c = jnp.asarray(m, dtype=jnp.complex128)
    a0 = jnp.ones_like(m_c)
    if b0 is not None:
        b_init = jnp.broadcast_to(jnp.asarray(b0, dtype=jnp.complex128), m_c.shape)
    elif one_minus_m is not None:
        om_c = jnp.broadcast_to(jnp.asarray(one_minus_m, dtype=jnp.complex128), m_c.shape)
        b_init = jnp.sqrt(om_c)
    else:
        b_init = jnp.sqrt(1.0 - m_c)

    c2_sum0 = 0.5 * m_c

    def body(i, carry):
        a_c, b_c, s_c = carry
        a_n = 0.5 * (a_c + b_c)
        b_n = jnp.sqrt(a_c) * jnp.sqrt(b_c)
        c_n = 0.5 * (a_c - b_c)
        s_n = s_c + jnp.ldexp(jnp.ones((), dtype=jnp.float64), i) * (c_n * c_n)
        return (a_n, b_n, s_n)

    a_fin, _, s_fin = jax.lax.fori_loop(0, n_iter, body, (a0, b_init, c2_sum0))
    K = (0.5 * jnp.pi) / a_fin
    # At m = 1 the mean only halves in each iteration, while K diverges and E is one.
    singular = b_init == 0
    return jnp.where(singular, jnp.inf, K), jnp.where(singular, 1.0, K * (1.0 - s_fin))


def branch_cut_detour_rule(
    n_panel: int,
    scale: float | Array = 1.0,
    *,
    breakpoints: Sequence[float] | Array | None = None,
    singularities: Sequence[tuple[float | Array, Array]] = (),
) -> tuple[Array, Array]:
    r"""Composite Gauss–Legendre rule for vertical branch-cut integrals $\int_0^\infty f(y)\,dy$.

    Maps $u \in [0, 1)$ onto $y \in [0, \infty)$ via $y(u) = \mathrm{scale}\cdot(u / (1 - u))^2$
    with Jacobian $dy/du = 2\,\mathrm{scale}\,u / (1 - u)^3$, removing square-root band-edge
    singularities at $y = 0$ and resolving algebraic tails as $y \to \infty$.

    Parameters
    ----------
    n_panel : int
        Number of Gauss–Legendre nodes placed on each panel of $u \in [0, 1]$.
    scale : float or Array, default=1.0
        Characteristic energy scale multiplying $(u / (1 - u))^2$ (for instance a bath
        bandwidth $J$, or $L^2$ for $s = L u / (1 - u)$, $y = s^2$).
    breakpoints : sequence of float or Array, optional
        Panel breakpoints in $[0, 1]$ (defaults to 8 uniform panels `linspace(0, 1, 9)`).
    singularities : sequence of `(edge, z_p)`, optional
        Nearby poles or bound states $z_p$ relative to branch-point real parts `edge`.
        Each finite $z_p$ inserts breakpoints at $y_p = -\mathrm{Im}\,z_p$ and on both sides of it, at distances
        in geometric progression from the width $|\mathrm{Re}\,z_p - \mathrm{edge}|$ of the Lorentzian peak on
        the cut up to `scale`. A $z_p$ that is not finite is ignored.

    Returns
    -------
    tuple[Array, Array]
        `(y, w)` JAX arrays of nodes and integration weights such that
        $\int_0^\infty f(y)\,dy \approx \sum_k w_k f(y_k)$. Compatible with `jax.jit`.
    """
    n_int = int(n_panel)
    if n_int < 1:
        raise ValueError(f"Require n_panel >= 1, got {n_panel}.")
    scale_arr = jnp.asarray(scale)
    dtype = jnp.result_type(scale_arr, 0.0)
    scale_arr = scale_arr.astype(dtype)

    u_gl, w_gl = _legendre_rule(n_int)
    u_gl_j = jnp.asarray(u_gl, dtype=dtype)
    w_gl_j = jnp.asarray(w_gl, dtype=dtype)

    if breakpoints is None:
        base_breaks = jnp.linspace(0.0, 1.0, 9, dtype=dtype)
    else:
        base_breaks = jnp.asarray(breakpoints, dtype=dtype)
    breaks = [base_breaks]
    steps = jnp.linspace(0.0, 1.0, 9, dtype=dtype)
    for edge, z_p in singularities:
        width = jnp.abs(jnp.real(z_p) - edge)
        distances = width ** (1 - steps) * scale_arr**steps
        y_brk = -jnp.imag(z_p) + jnp.concatenate([-distances, jnp.zeros(1, dtype), distances])
        root = jnp.sqrt(jnp.maximum(y_brk, 0.0) / scale_arr)
        # A breakpoint without use goes to u = 1/2: repeated at an end, it would put nodes of zero weight
        # there, where the integrand may be singular.
        breaks.append(jnp.where((y_brk > 0) & jnp.isfinite(y_brk), root / (1.0 + root), 0.5).astype(dtype))

    s_brk = jnp.sort(jnp.concatenate(breaks))
    half = 0.5 * jnp.diff(s_brk)[:, None]
    u = (s_brk[:-1, None] + half * (1.0 + u_gl_j)).ravel()
    y = scale_arr * (u / (1.0 - u)) ** 2
    w = (half * w_gl_j).ravel() * 2.0 * scale_arr * u / (1.0 - u) ** 3
    return y, w


__all__ = [
    "complete_elliptic_ke",
    "QuadratureGrid",
    "branch_cut_detour_rule",
    "filon_cosine",
    "parity_bases",
    "parity_eigh",
    "pchip_interpolate",
    "sinc_dvr",
    "sine_dvr",
    "exact_su2_grid",
    "su2_spin_grid",
]
