r"""Ground-state projection of the balanced attractive Hubbard model.

For real hopping $h$, $U=-g\le0$ and the same real trial orbitals in both
spin sectors, the two Slater determinants in an auxiliary-field path
integral coincide. The weight of every path is therefore nonnegative.
We sample it without branching or a constraint on the sign of either
single determinant. The projection time, the imaginary-time step and
Monte Carlo sampling all give distinct errors.

The discrete charge decomposition is the one in Appendix A of Shi,
Chiesa and Zhang, Phys. Rev. A **92**, 033603 (2015), arXiv:1504.00925.
Here each Ising variable is drawn from its exact conditional distribution.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax


class Projection(NamedTuple):
    r"""Samples from successive sweeps of a single Markov chain.

    Each row of ``kinetic`` and ``double`` is a profile in imaginary time
    starting at the trial determinant, in the direction of that sweep.
    Kinetic energy includes both spins. Both observables are per site.
    ``flipped`` and ``trace_error`` give respectively the fraction of fields
    changed and the largest error in particle number per spin at the
    measurement cuts in a sweep. ``fields`` may start a subsequent chain
    segment with a fresh random key.
    """

    kinetic: Array
    double: Array
    flipped: Array
    trace_error: Array
    fields: Array


def _heat_bath(left, right, signs, gamma, uniforms):
    r"""Draw a time slice, updating the single-spin overlap inverse.

    Write $D_{ii}=\exp(\gamma s_i)$ and $M=L^TDR$. Conditional on the
    other slices, the density is proportional to
    $\exp(-\gamma\sum_i s_i)\det(M)^2$. A flip changes $M$ by
    $\delta L_i^T R_i$, where $\delta=1/D_{ii}-D_{ii}$. Thus the odds
    of flipping are $D_{ii}^2(1+\delta R_iM^{-1}L_i^T)^2$. Each new
    slice starts with a fresh factorization.
    """
    diagonal = jnp.exp(gamma * signs)
    overlap = left.T @ (diagonal[:, None] * right)
    inverse = jnp.linalg.inv(overlap)

    def visit(inv, site):
        l, r, d, u = site
        v = inv @ l
        change = 1 / d - d
        factor = 1 + change * (r @ v)
        odds = (d * factor) ** 2
        flip = u * (1 + odds) < odds

        def update():
            return inv - (change / factor) * jnp.outer(v, r @ inv)

        return lax.cond(flip, update, lambda: inv), flip

    inv, flips = lax.scan(visit, inverse, (left, right, diagonal, uniforms))
    return jnp.where(flips, -signs, signs), inv


def _cut(h, half, undo_half, left, weighted_right, inv):
    r"""Insert observables at a boundary of symmetric Trotter factors."""
    ket = half @ weighted_right
    bra = undo_half @ left
    normalized = ket @ inv
    # The diagonal and hopping trace of the transition density suffice.
    n = (normalized * bra).sum(axis=1)
    kinetic = 2 * jnp.sum((h @ normalized) * bra) / h.shape[0]
    return kinetic, jnp.mean(n**2), jnp.abs(n.sum() - inv.shape[0])


def project(
    key: Array,
    h: Array,
    trial: Array,
    g: float | Array,
    dt: float | Array,
    *,
    slices: int,
    sweeps: int,
    stabilize: int = 6,
    stride: int = 4,
    fields: Array | None = None,
) -> Projection:
    r"""Sample a finite imaginary-time projector using local heat-bath sweeps.

    Use `observable.mcmc.diagnostics` on a sequence of sweep averages
    to estimate the autocorrelation time and the standard error.

    Parameters
    ----------
    key : Array
        Independent random key for this segment.
    h : Array
        Real symmetric hopping matrix, shape $(V,V)$.
    trial : Array
        Real full-rank occupied orbitals, shape $(V,n)$ per spin.
    g : float or Array
        Nonnegative attraction magnitude. The energy per site of
        $H=T-g\sum_i n_{i\uparrow}n_{i\downarrow}$ is estimated by
        ``kinetic - g * double``.
    dt : float or Array
        Positive time step. Use double precision for propagation.
    slices, sweeps : int
        Path length in time steps and number of one-way updates. Projection
        time on each side of the midpoint is $\mathrm{slices}\,dt/2$.
    stabilize : int
        Reorthogonalize the propagated orbitals every this many slices.
    stride : int
        Measure at cuts $\mathrm{stride},2\,\mathrm{stride},\ldots$
        including the far end of each sweep.
    fields : Array or None
        Initial signs of shape $(\mathrm{slices},V)$ with entries $\pm1$.
        By default start from independent uniform signs.

    Returns
    -------
    Projection
        Raw samples including warm-up. Check equilibration and autocorrelation
        before averaging. A small trace error checks roundoff, not equilibration.
    """
    if h.ndim != 2 or h.shape[0] != h.shape[1] or trial.ndim != 2:
        raise ValueError("Expected square hopping and a matrix of trial orbitals.")
    if trial.shape[0] != h.shape[0] or not 0 < trial.shape[1] <= h.shape[0]:
        raise ValueError("Incompatible site count or number of trial orbitals.")
    if jnp.iscomplexobj(h) or jnp.iscomplexobj(trial):
        raise ValueError("The spin determinants must be real.")
    if min(slices, sweeps, stabilize, stride) < 1 or slices % stride:
        raise ValueError("Use positive counts and a stride dividing slices.")
    if (
        isinstance(g, (int, float))
        and g < 0
        or isinstance(dt, (int, float))
        and dt <= 0
    ):
        raise ValueError("Require g >= 0 and dt > 0.")
    return _project(key, h, trial, g, dt, slices=slices, sweeps=sweeps,
                    stabilize=stabilize, stride=stride, fields=fields)


@partial(jax.jit, static_argnames=("slices", "sweeps", "stabilize", "stride"))
def _project(key, h, trial, g, dt, *, slices, sweeps, stabilize, stride, fields):
    """Compile the conditional updates once for each path shape."""
    dtype = jnp.result_type(h, trial, 1.0)
    h = jnp.asarray(h, dtype)
    g, dt = jnp.asarray(g, dtype), jnp.asarray(dt, dtype)
    gamma = jnp.arccosh(jnp.exp(dt * g / 2))
    eig, vec = jnp.linalg.eigh(h)
    factor = jnp.exp(-dt * eig / 2)
    half = (vec * factor) @ vec.T
    undo_half = (vec / factor) @ vec.T
    step = (vec * factor**2) @ vec.T
    start = half @ trial
    shape = slices, h.shape[0]
    key, init = jax.random.split(key)
    if fields is None:
        fields = jax.random.rademacher(init, shape, dtype=jnp.int8)
    elif fields.shape != shape:
        raise ValueError(f"Expected initial fields of shape {shape}.")

    def advance(i, weighted):
        # The next cut lies across two consecutive half kinetic steps.
        propagated = step @ weighted
        return lax.cond(
            (i + 1) % stabilize == 0,
            lambda x: jnp.linalg.qr(x, mode="reduced")[0],
            lambda x: x,
            propagated,
        )

    def initial_left(left, args):
        i, signs = args
        weighted = jnp.exp(gamma * signs)[:, None] * left
        return advance(i, weighted), left

    indices = jnp.arange(slices)
    _, lefts = lax.scan(initial_left, start, (indices, fields[::-1]))

    def one_slice(right, args):
        i, left, old, rand = args
        new, inv = _heat_bath(left, right, old, gamma, rand)
        weighted = jnp.exp(gamma * new)[:, None] * right
        observable = lax.cond(
            (i + 1) % stride == 0,
            lambda: _cut(h, half, undo_half, left, weighted, inv),
            lambda: (jnp.zeros((), dtype),) * 3,
        )
        return advance(i, weighted), (right, new, observable)

    def sweep(carry, subkey):
        old, opposite = carry
        rand = jax.random.uniform(subkey, shape, dtype=dtype)
        _, (frames, new, obs) = lax.scan(
            one_slice, start, (indices, opposite[::-1], old, rand)
        )
        kin, double, error = obs
        # The two ends use the same trial state. Reverse the path so the
        # environments just computed serve as the next sweep's left states.
        return (new[::-1], frames), (
            kin[stride - 1 :: stride],
            double[stride - 1 :: stride],
            jnp.mean(new != old, dtype=dtype),
            jnp.max(error),
        )

    (final, _), samples = lax.scan(
        sweep, (fields, lefts), jax.random.split(key, sweeps)
    )
    return Projection(*samples, final)
