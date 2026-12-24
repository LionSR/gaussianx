r"""Exact decay of a discrete level into a bath with gaps and bands.

A level at detuning $\Delta$, coupled with strength $g$ to a normalized state $|b\rangle$ of a bath $H_B$, keeps
at times $t > 0$ the amplitude

$$
C(t) = \frac{i}{2\pi} \int_{-\infty}^{\infty} dE\, G(E + i0^+)\, e^{-iEt},
\qquad
G(z) = \frac{1}{z - \Delta - g^2 G_b(z)},
\qquad
G_b(z) = \langle b | (z - H_B)^{-1} | b \rangle .
$$

The branch points $x_0 < \dots < x_{n-1}$ of $G_b$ split the real axis into the intervals $0, \dots, n$, each a gap
or a band. Write $G^{(j)}$ for $G$ continued from the upper half-plane through interval $j$. Below that interval the
contour closes on $G^{(j)}$ in the lower half-plane, which leaves the poles of $G^{(j)}$ there and a vertical cut
below every branch point (González-Tudela & Cirac, Phys. Rev. A **96**, 043811 (2017), Sec. III):

$$
C(t) = \sum_{j=0}^{n} Z_j\, e^{-i z_j t}
  + \sum_{j=0}^{n-1} e^{-i x_j t} \int_0^\infty \frac{dy}{2\pi}\,
    \bigl[G^{(j+1)}(x_j - iy) - G^{(j)}(x_j - iy)\bigr]\, e^{-yt} .
$$

A gap holds at most one pole, a bound state with real $z_j$. The pole of a band is an unstable state, which decays at
the rate $-2\,\mathrm{Im}\,z_j$. The residues are $Z_j = [1 - g^2 G_b'(z_j)]^{-1}$.

A model describes its bath by the branch points and the continued Green's function (`Bath`). `decompose` returns all
parts at once, `bound_states` and `unstable_pole` the poles alone, and `retarded` gives $G_b(E + i0^+)$, hence the
Markovian level shift $g^2\,\mathrm{Re}\,G_b(\Delta)$ and decay rate $-2 g^2\,\mathrm{Im}\,G_b(\Delta)$. The pole
searches take one detuning and one coupling, so that a scan is a `jax.vmap`, and need 64-bit precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import quadrature, solvers


class Bath(Protocol):
    r"""Bath as seen by the level: the Green's function $G_b$ of the normalized state that the level couples to.

    `edges` holds the branch points of $G_b$ in increasing order. `bands` names the intervals that are bands. Interval
    0 lies below the first branch point and interval `len(edges)` above the last, and both are gaps. Implementations
    are registered dataclasses, with `bands` a class attribute or a static field.
    """

    bands: tuple[int, ...]

    @property
    def edges(self) -> Array: ...

    def green(self, z: Array, interval: int) -> Array:
        r"""$G_b(z)$ continued from the upper half-plane through `interval` of the real axis.

        Continued through a gap, it is the resolvent on the physical sheet. On the vertical line below a branch point
        it takes the limit from the side of the interval.
        """
        ...


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Decomposition:
    r"""Poles and branch cuts of the amplitude $C(t)$ of a level in a bath with $n$ branch points.

    Attributes
    ----------
    poles : Array
        The pole $z_j$ of each interval, shape `(n + 1,)`: real in a gap, with $\mathrm{Im}\,z_j \le 0$ in a band, and
        `NaN` where the interval has none.
    residues : Array
        The residues $Z_j$, zero where the interval has no pole.
    edges : Array
        The branch points $x_j$, shape `(n,)`.
    depth : Array
        Quadrature nodes $y$ along each cut, shape `(n, m)`.
    jumps : Array
        $[G^{(j+1)}(x_j - iy) - G^{(j)}(x_j - iy)]/2\pi$ times the quadrature weight, shape `(n, m)`.
    """

    poles: Array
    residues: Array
    edges: Array
    depth: Array
    jumps: Array

    def cuts(self, t: Array | float) -> Array:
        """Contribution of each branch cut at the times `t`, shape `(*t.shape, n)`."""
        t = jnp.asarray(t)[..., None]
        return jnp.exp(-1j * self.edges * t) * (jnp.exp(-self.depth * t[..., None]) * self.jumps).sum(axis=-1)

    def amplitude(self, t: Array | float) -> Array:
        """The amplitude $C(t)$. Its distance from one at $t = 0$ measures the error of the decomposition."""
        poles = jnp.where(self.residues == 0, 0, self.poles)
        decaying = jnp.exp(-1j * poles * jnp.asarray(t)[..., None]) @ self.residues
        return decaying + self.cuts(t).sum(axis=-1)


def branch_root(z: Array | complex, edges: Array, interval: int) -> Array:
    r"""$\prod_k \sqrt{z - x_k}$ over the branch points, continued from the upper half-plane through `interval`.

    The cuts run along the real axis away from `interval`: the factors are $\sqrt{z - x_k}$ for the branch points
    below it and $i\sqrt{x_k - z}$ for those above. The root is thus analytic below the interval, and on the vertical
    line below a branch point it takes the limit from the side of the interval.
    """
    z = jnp.asarray(z) + 0j
    below = [jnp.sqrt(z - x) for x in edges[:interval]]
    above = [1j * jnp.sqrt(x - z) for x in edges[interval:]]
    return jnp.stack(below + above).prod(axis=0)


@jax.jit
def retarded(bath: Bath, E: Array | float) -> Array:
    r"""$G_b(E + i0^+)$ on the real axis, without a finite broadening. It diverges or jumps at the branch points."""
    E = jnp.asarray(E)
    n = bath.edges.shape[0]
    values = jnp.stack([bath.green(E + 0j, interval) for interval in range(n + 1)])
    interval = (E[..., None] > bath.edges).sum(axis=-1)
    return jnp.take_along_axis(values, interval[None], axis=0)[0]


def _residue(z, bath, coupling, interval):
    _, slope = jax.jvp(lambda z: bath.green(z, interval), (z,), (jnp.ones_like(z),))
    return 1 / (1 - coupling**2 * slope)


def _bound_state(bath, detuning, coupling, interval):
    """Energy and residue of the bound state in the gap `interval`, `(NaN, 0)` if there is none."""
    edges = bath.edges
    n = edges.shape[0]
    # 1/G increases across a gap, and level repulsion moves the outermost states by at most `coupling`. A state within
    # rounding of a band edge has a residue of the same order and counts as merged with the band.
    margin = 8 * jnp.finfo(edges.dtype).eps * (edges[-1] - edges[0])
    reach = 2 * jnp.abs(coupling) + margin
    lower = jnp.minimum(detuning, edges[0]) - reach if interval == 0 else edges[interval - 1] + margin
    upper = jnp.maximum(detuning, edges[-1]) + reach if interval == n else edges[interval] - margin
    energy, _, _ = solvers.bracketed(
        lambda E: E - detuning - coupling**2 * bath.green(E + 0j, interval).real, lower, upper
    )
    residue = _residue(energy + 0j, bath, coupling, interval).real
    return energy, jnp.where(jnp.isnan(energy), 0.0, residue)


@jax.jit
def bound_states(bath: Bath, detuning: Array | float, coupling: Array | float) -> tuple[Array, Array]:
    r"""Energies $z_j$ and residues $Z_j$ of the bound states, one entry per gap from below.

    A gap without a bound state gives the energy `NaN` and the residue zero.
    """
    gaps = [j for j in range(bath.edges.shape[0] + 1) if j not in bath.bands]
    energies, residues = zip(*(_bound_state(bath, detuning, coupling, j) for j in gaps), strict=True)
    return jnp.stack(energies), jnp.stack(residues)


# Energies from which the search for an unstable pole starts, as fractions of the band.
_STARTS = np.array([0.02, 0.25, 0.5, 0.75, 0.98])


def _band_roots(bath, detuning, coupling, band):
    """Zeros of 1/G continued through `band` that Newton's method reaches, `NaN` where it does not converge."""
    lower, upper = bath.edges[band - 1], bath.edges[band]
    width = bath.edges[-1] - bath.edges[0]

    # The unknown is G_b itself, so that a pole at a distance of order coupling**2 keeps its relative accuracy.
    def pole(value):
        return detuning + coupling**2 * value

    def mismatch(value):
        return width * (value - bath.green(pole(value), band))

    fractions = jnp.append(_STARTS, jnp.clip((detuning - lower) / (upper - lower), _STARTS[0], _STARTS[-1]))
    inside = lower + fractions * (upper - lower) + 0j
    # A weakly coupled pole is close to the level, a strongly coupled one close to the band.
    distant = (inside - detuning) / jnp.maximum(coupling**2, 1e-12 * width**2)
    starts = jnp.concatenate([bath.green(inside, band), distant])
    values, _, residuals = jax.vmap(lambda x: solvers.newton(mismatch, x, atol=1e-12, max_steps=60))(starts)
    # The iteration can run away to where G_b is so large that rounding hides the mismatch.
    rounding = 1e-15 * width * jnp.abs(values)
    return jnp.where(residuals + rounding < 1e-9, pole(values), jnp.nan)


def _unstable_pole(bath, detuning, coupling, band):
    """The pole in the strip below `band`, its residue, and all roots found."""
    lower, upper = bath.edges[band - 1], bath.edges[band]
    roots = _band_roots(bath, detuning, coupling, band)
    # A state that does not decay lies on the real axis up to rounding.
    inside = (roots.real > lower) & (roots.real < upper) & (roots.imag < 1e-11 * (upper - lower))
    slowest = jnp.argmin(jnp.where(inside, -roots.imag, jnp.inf))
    found, pole = inside[slowest], roots[slowest]
    pole = jnp.where(found, jax.lax.complex(pole.real, jnp.minimum(pole.imag, 0.0)), complex(np.nan, np.nan))
    residue = jnp.where(found, _residue(pole, bath, coupling, band), 0.0)
    return pole, residue, roots


@partial(jax.jit, static_argnames="band")
def unstable_pole(bath: Bath, detuning: Array | float, coupling: Array | float, band: int) -> tuple[Array, Array]:
    r"""Pole $z$ and residue $Z$ of the unstable state in the strip below `band`, an entry of `bath.bands`.

    Newton's method starts from several energies of the band. Of the poles that it reaches in the strip, the slowest to
    decay is returned. Without a pole, or without convergence, the result is `(NaN, 0)`.
    """
    return _unstable_pole(bath, detuning, coupling, band)[:2]


@partial(jax.jit, static_argnames="n_panel")
def decompose(bath: Bath, detuning: Array | float, coupling: Array | float, *, n_panel: int = 16) -> Decomposition:
    r"""Bound states, unstable poles and branch cuts of the amplitude $C(t)$.

    Each cut has one quadrature rule for all times. Its panels are graded geometrically towards the branch point and
    towards infinity, for logarithmic singularities and for the range of $e^{-yt}$, and refined around a pole next to
    the cut. `n_panel` is the number of Gauss–Legendre nodes on each panel.

    Each band contributes at most one pole, the slowest to decay. One emitter has no others. Two emitters far apart
    do: these poles describe the travel time between the emitters, and without them the amplitude is right only after
    they have decayed. The baths state up to which separation all poles are found.

    `Decomposition.amplitude(0)` differs from one if a pole is missing. It also does at the detuning where a pole
    crosses a cut, for which the split into pole and cut is undefined, and for a pole many bandwidths deep, which only
    matters at $t = 0$.
    """
    edges = bath.edges
    n = edges.shape[0]
    poles, residues, roots = [], [], []
    for interval in range(n + 1):
        if interval in bath.bands:
            pole, residue, found = _unstable_pole(bath, detuning, coupling, interval)
        else:
            pole, residue = _bound_state(bath, detuning, coupling, interval)
            found = pole[None]
        poles.append(pole + 0j)
        residues.append(residue + 0j)
        roots.append(found + 0j)

    def sharpest(roots, edge):
        # The panels are as wide as they are deep, which resolves every peak but one that is narrow at its depth.
        relative_width = jnp.where(roots.imag < 0, jnp.abs(roots.real - edge) / -roots.imag, jnp.inf)
        return roots[jnp.argmin(relative_width)]

    grading = 0.5 ** np.arange(4, 17)
    breakpoints = np.concatenate([np.linspace(0.0, 1.0, 9), grading, 1 - grading])

    def cut(j):
        y, weights = quadrature.branch_cut_detour_rule(
            n_panel,
            (edges[-1] - edges[0]) / 4,
            breakpoints=breakpoints,
            singularities=[(edges[j], sharpest(roots[side], edges[j])) for side in (j, j + 1)],
        )
        z = edges[j] - 1j * y

        def green(side):
            # Between distant emitters G_b grows as a power of z below a band. Where it overflows, G vanishes.
            value = bath.green(z, side)
            return jnp.where(jnp.abs(value) < 1e60, value, 1e60)

        left, right = green(j), green(j + 1)
        # The difference of the two resolvents, without the cancellation of 1/z at large depth. At special couplings
        # g^2 G_b cancels z there, up to rounding or exactly. Such a node counts at t = 0 alone.
        product = (z - detuning - coupling**2 * left) * (z - detuning - coupling**2 * right)
        cancelled = product == 0
        jump = jnp.where(cancelled, 0, coupling**2 * (right - left) / jnp.where(cancelled, 1, product))
        return y, weights / (2 * jnp.pi) * jump

    depth, jumps = zip(*(cut(j) for j in range(n)), strict=True)
    return Decomposition(jnp.stack(poles), jnp.stack(residues), edges, jnp.stack(depth), jnp.stack(jumps))


__all__ = ["Bath", "Decomposition", "bound_states", "branch_root", "decompose", "retarded", "unstable_pole"]
