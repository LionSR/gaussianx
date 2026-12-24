r"""Thermal states of the Hubbard model as signed sums of Gaussian operators.

Let $h$ be a real symmetric one-body matrix, including $-\mu$, and
$$H=\sum_{ij\sigma}h_{ij}c_{i\sigma}^\dagger c_{j\sigma}
+U\sum_i(n_{i\uparrow}-\tfrac12)(n_{i\downarrow}-\tfrac12),\qquad U\ge0.$$
The binary decomposition of Hirsch, Phys. Rev. B **28**, 4059 (1983),
$$e^{-\Delta\tau U(n_\uparrow-1/2)(n_\downarrow-1/2)}
=\tfrac12e^{-\Delta\tau U/4}\sum_{s=\pm1}e^{\gamma s(n_\uparrow-n_\downarrow)},
\qquad\cosh\gamma=e^{\Delta\tau U/2},$$
turns the symmetric product
$[e^{-\Delta\tau T/2}e^{-\Delta\tau V}e^{-\Delta\tau T/2}]^L$ into a sum over
paths $s_i(\tau)$ of one Gaussian operator per spin with transfer matrix
$B_\sigma$. These operators are not Hermitian, so a path is not a density
matrix, even if its weight is positive. A path has the real weight
$\det(1+B_\downarrow)\det(1+B_\uparrow)$, which can be negative away from
half filling or with frustrated hopping. We sample its magnitude and
return the sign. Every expectation value is the ratio of the mean of sign
times observable to the mean sign, and all moments of one path follow from
Wick's theorem. The number of samples needed for a fixed error grows as
the inverse square of the mean sign.

The error of the product is of order $\Delta\tau^2$. It affects the
double occupancy and the spin correlations at large $U\Delta\tau$, and
has to be checked separately from the sampling error.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.scipy.linalg import lu_factor, lu_solve

from ..geometry import eigh


class Propagators(NamedTuple):
    r"""One time step: $e^{\mp\Delta\tau h}$, $e^{\mp\Delta\tau h/2}$ and the field strength $\gamma$."""

    step: Array
    unstep: Array
    half: Array
    unhalf: Array
    gamma: Array


class Graded(NamedTuple):
    r"""Products $QDT$ for each spin with $\det Q=1$ and positive decreasing scales $D$."""

    q: Array
    d: Array
    t: Array


class Path(NamedTuple):
    r"""State of the Markov chain.

    `fields` has shape `(blocks, slices, sites)` with entries $\pm1$, in
    the direction of the next sweep. `stack` holds the graded products of
    the reversed path at all block boundaries.
    """

    fields: Array
    stack: Graded


class Samples(NamedTuple):
    r"""Averages over the block boundaries of each sweep.

    `sign` is the mean sign of the weight, `signed` the mean of sign times
    observable. `accepted` is the fraction of fields changed and `drift`
    the largest change of the Green matrix on refreshing it, which checks
    roundoff and not equilibration.
    """

    sign: Array
    signed: Any
    accepted: Array
    drift: Array


def propagators(h: Array, u: float | Array, dt: float | Array) -> Propagators:
    r"""Prepare the factors of one time step in double precision.

    Parameters
    ----------
    h : Array
        Real symmetric one-body matrix for either spin, including $-\mu$.
    u : float or Array
        Repulsion $U\ge0$ of the particle-hole symmetric interaction.
    dt : float or Array
        Positive time step.
    """
    if h.ndim != 2 or h.shape[0] != h.shape[1] or jnp.iscomplexobj(h):
        raise ValueError("Supply a real symmetric one-body matrix.")
    if h.dtype != jnp.float64:
        raise ValueError("The graded products need double precision.")
    energies, modes = eigh(h)

    def exponential(time):
        return (modes * jnp.exp(-time * energies)) @ modes.T

    return Propagators(exponential(dt), exponential(-dt), exponential(dt / 2),
                       exponential(-dt / 2), jnp.arccosh(jnp.exp(dt * u / 2)))


def _boost(prop, s):
    """Diagonal field factors of one slice, spin down first."""
    return jnp.exp(prop.gamma * jnp.stack([-s, s]))


def _identity(n):
    eye = jnp.broadcast_to(jnp.eye(n), (2, n, n))
    return Graded(eye, jnp.ones((2, n)), eye)


def _extend(prop, product, block):
    """Apply the slices of one block to a graded product."""
    x = prop.half @ product.q
    x, _ = lax.scan(lambda x, s: (prop.step @ (_boost(prop, s)[:, :, None] * x), None), x, block[:-1])
    x = prop.half @ (_boost(prop, block[-1])[:, :, None] * x) * product.d[:, None, :]
    order = jnp.argsort(-jnp.sum(x**2, axis=1), axis=-1)
    q, r = jnp.linalg.qr(jnp.take_along_axis(x, order[:, None, :], axis=2))
    # A rotation keeps the sign of the determinant in the core of _green.
    turn = jnp.linalg.slogdet(q)[0][:, None]
    q, r = q.at[:, :, -1].multiply(turn), r.at[:, -1].multiply(turn)
    d = jnp.abs(jnp.diagonal(r, axis1=1, axis2=2))
    return Graded(q, d, (r / d[:, :, None]) @ jnp.take_along_axis(product.t, order[:, :, None], axis=1))


def _green(left, right):
    r"""Return $[1+F R^T]^{-1}$ for graded $F$ and $R$, and the sign of the weight.

    Large and small scales are kept apart as in Loh and Gubernatis,
    *Electronic Phase Transitions* (1992).
    """
    a, b = 1 / jnp.maximum(left.d, 1), 1 / jnp.maximum(right.d, 1)
    c, d = jnp.minimum(left.d, 1), jnp.minimum(right.d, 1)
    core = (a[:, :, None] * (left.q.mT @ right.q) * b[:, None, :]
            + c[:, :, None] * (left.t @ right.t.mT) * d[:, None, :])
    lu, pivots = lu_factor(core)
    swaps = jnp.sum(pivots != jnp.arange(pivots.shape[-1]))
    sign = jnp.prod(jnp.sign(jnp.diagonal(lu, axis1=1, axis2=2))) * (1 - 2 * (swaps % 2))
    return right.q @ (b[:, :, None] * lu_solve((lu, pivots), a[:, :, None] * left.q.mT)), sign


def _visit(prop, G, sign, s, uniforms):
    r"""Metropolis updates of all fields on the slice next to $G$.

    Changing $e^{\gamma s_i}$ by the factor $1+\Delta_i$ multiplies the
    determinant by $1+\Delta_i(1-G_{ii})$. The decisions in a group $I$ of
    sites need only the block $G_{II}$. We accumulate
    $M=\Delta[1+(1-G)_{II}\Delta]^{-1}$ and change the full matrix once,
    $G\to G-G_{:I}M(1-G)_{I:}$.
    """
    n = s.shape[0]
    width = max(w for w in range(1, 17) if n % w == 0)
    eye = jnp.eye(width)
    change = jnp.expm1(-2 * prop.gamma * jnp.stack([-s, s]))

    def group(carry, first):
        G, sign = carry
        columns = lax.dynamic_slice(G, (0, 0, first), (2, n, width))
        rows = -lax.dynamic_slice(G, (0, first, 0), (2, width, n))
        g = lax.dynamic_slice(columns, (0, first, 0), (2, width, width))
        delta = lax.dynamic_slice(change, (0, first), (2, width))
        u = lax.dynamic_slice(uniforms, (first,), (width,))
        hole = eye - g

        def decide(carry, j):
            M, sign = carry
            column = eye[j] - (M * hole[:, None, :, j]).sum(-1)
            row = eye[j] + (g[:, j, :, None] * M).sum(-2)
            factor = 1 + delta[:, j] * (1 - (g[:, j] * column).sum(-1))
            ratio = factor[0] * factor[1]
            flip = u[j] < jnp.abs(ratio)
            scale = jnp.where(flip, delta[:, j] / factor, 0)
            M = M + (scale[:, None] * column)[:, :, None] * row[:, None, :]
            return (M, jnp.where(flip, sign * jnp.sign(ratio), sign)), flip

        # XLA compiles this small scan into one function. Unrolled, it is half as fast.
        (M, sign), flips = lax.scan(decide, (jnp.zeros_like(g), sign), jnp.arange(width))
        rows = lax.dynamic_update_slice(rows, hole, (0, 0, first))
        return (G - (columns @ M) @ rows, sign), flips

    (G, sign), flips = lax.scan(group, (G, sign), jnp.arange(0, n, width))
    flips = flips.reshape(-1)
    return G, sign, jnp.where(flips, -s, s), flips.mean()


def _boundaries(first, last):
    return jax.tree.map(lambda a, b: jnp.concatenate([a, b[None]]), first, last)


@partial(jax.jit, static_argnames=("blocks", "slices"))
def start(key: Array, prop: Propagators, *, blocks: int, slices: int) -> Path:
    r"""Random path of `blocks * slices` time steps, refreshed after every `slices` steps."""
    n = prop.step.shape[0]
    fields = jax.random.rademacher(key, (blocks, slices, n), dtype=prop.step.dtype)
    last, first = lax.scan(lambda p, b: (_extend(prop, p, b), p), _identity(n), fields[::-1, ::-1])
    return Path(fields, _boundaries(first, last))


def _sweep(prop, path, key, observe):
    """Visit all slices once. The products formed on the way serve the reversed path."""
    fields, stack = path
    blocks, _, n = fields.shape
    ends = jax.tree.map(lambda a: a[:blocks][::-1], stack)
    G, sign = _green(_identity(n), jax.tree.map(lambda a: a[blocks], stack))

    def block(carry, x):
        product, G, sign = carry
        s, u, end = x

        def one(carry, y):
            G, sign, first = carry
            s, u = y
            before, after = lax.cond(first, lambda: (prop.half, prop.unhalf), lambda: (prop.step, prop.unstep))
            b = _boost(prop, s)
            G = b[:, :, None] * (before @ G @ after) / b[:, None, :]
            G, sign, s, accepted = _visit(prop, G, sign, s, u)
            return (G, sign, jnp.array(False)), (s, accepted)

        (G, sign, _), (s, accepted) = lax.scan(one, (G, sign, jnp.array(True)), (s, u))
        wrapped = prop.half @ G @ prop.unhalf
        extended = _extend(prop, product, s)
        G, sign = _green(extended, end)
        signed = jax.tree.map(lambda a: sign * a, observe(jnp.eye(n) - G))
        return (extended, G, sign), (s, product, accepted.mean(), jnp.abs(G - wrapped).max(), sign, signed)

    uniforms = jax.random.uniform(key, fields.shape, dtype=fields.dtype)
    (last, _, _), out = lax.scan(block, (_identity(n), G, sign), (fields, uniforms, ends))
    fields, first, accepted, drift, signs, signed = out
    mean = jax.tree.map(lambda a: a.mean(axis=0), (signs, signed, accepted))
    return Path(fields[::-1, ::-1], _boundaries(first, last)), Samples(*mean, drift.max())


@partial(jax.jit, static_argnames=("sweeps", "observe"))
def sample(
    key: Array, prop: Propagators, path: Path, *, sweeps: int, observe: Callable[[Array], Any],
) -> tuple[Path, Samples]:
    r"""Continue one Markov chain.

    Parameters
    ----------
    key : Array
        Independent random key for this segment.
    prop : Propagators
        Factors of one time step from `propagators`.
    path : Path
        Chain state from `start` or an earlier segment.
    sweeps : int
        Number of passes through all fields.
    observe : Callable
        Map from the correlation matrices to a pytree of arrays. The
        argument has shape `(2, N, N)`, spin down first, with entries
        $\langle c_{j\sigma}^\dagger c_{i\sigma}\rangle=\delta_{ij}-G_{ij}$ of one
        path. It is real and in general not symmetric.

    Returns
    -------
    Path, Samples
        The chain state and one entry per sweep. Pool the entries of all
        chains, then divide the mean of `signed` by the mean of `sign`.
    """
    return lax.scan(lambda p, k: _sweep(prop, p, k, observe), path, jax.random.split(key, sweeps))
