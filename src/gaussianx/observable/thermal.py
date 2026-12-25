r"""Positive spectral filters and sampling a trace.

Suppose $\int |x\rangle\langle x|\,d\nu(x)=I$. For a nonnegative function
$f$ and a Hermitian observable $A$, put $v_x=f(H)^{1/2}|x\rangle$.
Then

$$
\frac{\mathrm{tr}(A f(H))}{\mathrm{tr}(f(H))}
=\frac{\int w_x a_x\,d\nu(x)}{\int w_x\,d\nu(x)},\qquad
w_x=\|v_x\|^2,\quad a_x=\langle v_x|A|v_x\rangle/w_x .
$$

An evaluator returns the pair `(log_weight, moments)` for one seed $x$.
It can use exact evolution, imaginary-time variational dynamics, or a
different projected Hamiltonian for each seed. The last two choices
generally give approximations. Use `sum_trace` for a discrete measure or
`sampling.metropolis` to sample with probability proportional to the
weight. Combine raw moments before taking ratios or connected parts.

For $f(E)=e^{-\beta E}$ see Cruz, Cirac and Wild
([arXiv:2611.19313](https://arxiv.org/abs/2611.19313), Eqs. 12–14).
For an energy window see Lu, Bañuls and Cirac
([arXiv:2006.03032v3](https://arxiv.org/abs/2006.03032v3), Eqs. 7–12 and 28–38).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np
import optimistix as optx

from .. import driver
from .._jit import kernel_callback
from ..geometry.projection import generalized_eigh
from ..operator.contraction import hamiltonian_matrix, hamiltonian_squared_matrix
from ..quadrature import pchip_interpolate
from ..vqs.gaussian_sum import GaussianSum
from .spectra import _cosine_coefficients, cosine_power


class Trace(NamedTuple):
    r"""Log unnormalized mass and normalized moments with a final observable axis.

    `log_z` includes the supplied measure. It is the log partition function
    only for the Boltzmann filter and a correctly normalized resolution of
    the identity. Zero-mass blocks use `(-inf, zeros)` and can be added to
    nonempty blocks. A zero total mass has no expectation value.
    """

    log_z: Array
    moments: Array


def square_filter(
    matrix: Array, log_scale: Array = 0., *, squarings: int = 1, unweight=None,
) -> tuple[Array, Array]:
    r"""Form a positive density operator by composing a short-time filter.

    Let $K=e^a B$, with `matrix` $=B$ and `log_scale` $=a$. Return
    $\log\mathrm{tr}(Q)$ and $Q/\mathrm{tr}(Q)$, where
    $Q=(K^\dagger K)^{2^{s-1}}$ for `squarings` $=s\ge1$. Rescale after
    each product. A zero operator has no normalized state.

    For a Hermitian approximation to $e^{-\beta H/2^s}$ this constructs
    a positive approximation to the Gibbs state even if the short-time
    approximation has negative eigenvalues. The powers refer to a single
    operator assembled from all columns, not to independent propagation
    within each seed-dependent space. This procedure needs quadratic
    storage in the dimension of the represented Hilbert space.

    When using symmetry multiplicities $W>0$, store $W^{1/2} B W^{1/2}$
    instead and supply `unweight(X)` returning $W^{-1}X$. The normalized
    matrix is returned in the same convention, with the physical trace
    already including $W$. Apply the same convention at every step.
    """
    a = jnp.asarray(matrix)
    if a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1] or squarings < 1:
        raise ValueError("Supply a nonempty square filter and at least one squaring.")
    if jnp.ndim(log_scale) or jnp.iscomplexobj(log_scale):
        raise ValueError("The logarithmic scale is a real scalar.")
    a = a.astype(jnp.result_type(a, 1.))
    scale = jnp.asarray(log_scale, dtype=a.real.dtype)
    compile_call, unweight = kernel_callback(unweight)
    apply = _compiled_square_filter if compile_call else _square_filter
    return apply(a, scale, squarings=squarings, unweight=unweight)


def _square_filter(a, scale, *, squarings, unweight):
    def square(i, pair):
        shift, b = pair
        product = b.conj().T @ (b if unweight is None else unweight(b))
        mass = jnp.trace(product).real
        return 2*shift+jnp.log(mass), (product+product.conj().T)/(2*mass)

    return jax.lax.fori_loop(0,squarings,square,(scale,a))


_compiled_square_filter = jax.jit(_square_filter, static_argnames=("squarings",))


def extrapolate_filter(filters, *, unweight=None) -> tuple[Array, Array]:
    r"""Combine Hermitian short-time amplitudes by Richardson extrapolation.

    The `j`-th pair `(a, B)` represents $K(h/2^j)=e^a B$, starting
    with $j=0$. Reinsert the identity between short steps and combine
    $K(h/2^j)^{2^j}$ by polynomial extrapolation in $2^{-j}$ to zero.
    The output pair represents a Hermitian amplitude in the same scale
    convention. Its trace need not be one and its eigenvalues can have
    either sign. Apply `square_filter` afterwards for a positive state.

    If $K(0)=I$, $K'(0)=-H$ and $K$ is analytic, then $p$ input pairs
    give $e^{-hH}+O(h^{p+1})$ in fixed dimension. To see this, expand
    $m\log K(h/m)$ about $h=0$. The coefficient of $h^k$ in the
    exponential is a polynomial in $1/m$ of degree at most $k-1$
    for $k\ge1$. No commutation of different coefficients is required.

    `unweight` has the convention of `square_filter`. Use the same
    operator and the same multiplicities at every resolution. A zero
    input operator has no normalized square.
    """
    filters = tuple(filters)
    if not filters:
        raise ValueError("Supply at least one short-time filter.")
    shapes = {jnp.shape(b) for _, b in filters}
    shape = next(iter(shapes))
    if len(shapes) != 1 or len(shape) != 2 or not shape[0] or shape[0] != shape[1]:
        raise ValueError("All short-time matrices must have the same nonempty square shape.")
    if any(jnp.ndim(a) or jnp.iscomplexobj(a) for a, _ in filters):
        raise ValueError("Each logarithmic scale must be a real scalar.")
    scales, terms = [], []
    for j, (a, b) in enumerate(filters):
        if j:
            a, b = square_filter(b, a, squarings=j, unweight=unweight)
        weight = 1.
        for k in range(len(filters)):
            if j != k:
                weight /= 1 - 2.**(k-j)
        scales.append(a + np.log(abs(weight)))
        terms.append(jnp.asarray(b) * np.sign(weight))
    shift = jnp.max(jnp.stack(scales))
    return shift, sum(jnp.exp(a-shift)*b for a, b in zip(scales, terms, strict=True))


def _log_shift(logs, axis):
    """Remove a common scale before forming normalized masses or amplitudes."""
    largest = jnp.max(logs, axis=axis, keepdims=True, initial=-jnp.inf)
    return jax.lax.stop_gradient(jnp.where(jnp.isneginf(largest), 0, largest))


def weighted_trace(
    log_weight: Array, values: Array, axis: int = 0, *, log_measure: Array | None = None,
) -> Trace:
    r"""Combine terms or partial traces by adding their unnormalized numerators.

    `values` has shape `log_weight.shape + (n_observables,)`, with
    broadcasting allowed. `axis` refers to an axis of `log_weight`.
    Negative infinity discards a term. NaNs in active terms propagate.
    An optional ``log_measure`` broadcasts to the shape of the log
    weights. Supply multiplicities separately when a large common
    energy offset could round away the logarithms of the multiplicities.
    """
    logs = jnp.asarray(log_weight, dtype=jnp.result_type(log_weight, 1.0))
    axis = range(logs.ndim)[axis]
    offset = 0.
    if log_measure is not None:
        measure = jnp.broadcast_to(jnp.asarray(log_measure), logs.shape)
        active = ~(jnp.isneginf(measure) | jnp.isneginf(logs))
        logs = jnp.where(active, logs, -jnp.inf)
        measure = jnp.where(active, measure, -jnp.inf)
        a, b = _log_shift(logs, axis), _log_shift(measure, axis)
        logs = (logs - a) + (measure - b)
        offset = a + b
    # At a large energy offset log Z can round to the largest log weight.
    # Normalize at unit scale so the identity still has expectation one.
    shift = _log_shift(logs, axis)
    mass = jnp.exp(logs - shift)
    total = mass.sum(axis=axis, keepdims=True)
    weights = mass / jnp.where(total == 0, 1, total)
    weighted = weights[..., None] * jnp.where(jnp.isneginf(logs)[..., None], 0, values)
    return Trace(jnp.squeeze((shift + jnp.log(total)) + offset, axis=axis), weighted.sum(axis=axis))


class ReplicatedTrace(NamedTuple):
    r"""Ratio estimate from independent estimates of the *unnormalized* traces.

    `trace` pools the numerators and denominators before division. `se`
    and `log_z_se` are delete-one-replicate jackknife standard errors of
    the moments and the logarithm of the mean mass. `effective` is the
    inverse sum of squared normalized masses across replicates. It lies
    between one and the number of replicates. Neither this diagnostic
    nor the jackknife can detect a region missed by all replicates.
    """

    trace: Trace
    se: Array
    log_z_se: Array
    effective: Array
    max_share: Array


@partial(jax.jit, static_argnames=("statistic",))
def replicate_trace(replicates: Trace, *, statistic=None) -> ReplicatedTrace:
    r"""Pool independent estimates with the same normalization on the first axis.

    Each row estimates the same trace, for instance by drawing one seed
    in each of a collection of strata and weighting it by the size of its
    stratum. Ratios of sample means can have finite-sample bias. Prefer
    comparing independent batches at more than one sample size.

    For a vector of functions of the raw moments, pass a pure function
    `statistic(moments)` that acts on the last dimension, preserving
    arbitrary leading axes. It is applied once to the pooled estimate
    and separately to every leave-one-out estimate. In particular a
    conditional mean or a connected correlation retains the covariance
    of its numerator, denominator and disconnected terms.

    Compute leave-one-out estimates from a prefix and a suffix sum.
    This takes linear work and avoids subtracting a dominant mass from a
    total almost equal to it. Require at least two positive masses at
    each parameter value to estimate an error.
    """
    logs = jnp.asarray(replicates.log_z, dtype=jnp.result_type(replicates.log_z, 1.0))
    moments = jnp.asarray(replicates.moments, dtype=jnp.result_type(logs, replicates.moments))
    n = logs.shape[0]
    if n < 2 or moments.shape[:-1] != logs.shape:
        raise ValueError("Provide two or more replicates with one moment vector per weight.")
    offset = _log_shift(logs, 0)
    logs = logs - offset
    replicates = Trace(logs, moments)
    zero = Trace(jnp.full_like(logs[0], -jnp.inf), jnp.zeros_like(moments[0]))

    def combine(a, b):
        return weighted_trace(*jax.tree.map(lambda x, y: jnp.stack((x, y)), a, b))

    def step(total, term):
        return combine(total, term), total

    total, left = jax.lax.scan(step, zero, replicates)
    _, right = jax.lax.scan(step, zero, replicates, reverse=True)
    omitted = combine(left, right)
    if statistic is not None:
        def transformed(t):
            y = jnp.asarray(statistic(t.moments))
            if y.shape[:-1] != t.log_z.shape or y.ndim != t.moments.ndim:
                raise ValueError("A statistic must return one vector per weight.")
            return Trace(t.log_z, y)

        total, omitted = transformed(total), transformed(omitted)
    pooled = Trace((total.log_z - jnp.log(n)) + offset[0], total.moments)
    shares = jnp.exp(logs - total.log_z)
    valid = jnp.all(jnp.isfinite(omitted.log_z), axis=0)

    def error(x):
        return jnp.sqrt(n - 1) * jnp.std(x, axis=0)

    se = jnp.where(valid[..., None], error(omitted.moments), jnp.nan)
    log_z_se = jnp.where(valid, error(omitted.log_z), jnp.nan)
    return ReplicatedTrace(pooled, se, log_z_se, 1/(shares**2).sum(axis=0), shares.max(axis=0))


def sum_trace(evaluate, seeds, log_measure: Array | None = None) -> Trace:
    r"""Sum the terms of a finite resolution of the identity with `jax.vmap`.

    Each leaf of `seeds` has a leading seed axis of length $B$.
    `evaluate(seed)` returns log weights of shape `(...)` and moments
    `(...,n_observables)`, e.g. one vector of observables per temperature.
    `log_measure` has shape `(B,)`. Examples include log orbit sizes and
    the log importance factor $-\log(Bq_x)$ for independent draws from
    $q$. Omit it for an orthonormal basis enumerated once.
    """
    logs, moments = jax.vmap(evaluate)(seeds)
    if log_measure is not None:
        measure = jnp.asarray(log_measure)
        if measure.shape != logs.shape[:1]:
            raise ValueError("Provide one log measure per seed.")
        log_measure = measure.reshape(measure.shape + (1,) * (logs.ndim - 1))
    return weighted_trace(logs, moments, log_measure=log_measure)


class ScaledTrace(NamedTuple):
    r"""Accumulate traces without rounding away differences in their masses.

    The unnormalized mass and numerator are `mass` and `numerator`
    in units of $e^{\mathrm{origin}}$. For each term first call
    `from_trace` with its multiplicity. Use `add` for successive
    reductions and `normalize` once at the end. In particular two
    partial sums can have very different masses even when their
    logarithms round to the same floating-point number.
    """

    origin: Array
    mass: Array
    numerator: Array

    @staticmethod
    @jax.jit
    def from_trace(trace: Trace, measure: Array = 1.) -> ScaledTrace:
        r"""Include a nonnegative multiplicity before adding this term to the sum."""
        logs, moments = trace
        logs = jnp.asarray(logs, dtype=jnp.result_type(logs, measure, 1.0))
        present = ~jnp.isneginf(logs) & (jnp.asarray(measure) != 0)
        values = jnp.asarray(moments, dtype=jnp.result_type(logs, moments))
        mass = jnp.where(present, jnp.asarray(measure, dtype=logs.dtype), 0)
        origin = jnp.where(present, logs, -jnp.inf)
        return ScaledTrace(origin, mass, mass[..., None] * jnp.where(present[..., None], values, 0))

    @staticmethod
    def from_seeds(evaluate, seeds, multiplicities: Array) -> ScaledTrace:
        r"""Sum a batch of seed terms at a common scale, retaining its relative mass.

        The function `evaluate` has the same convention as in `sum_trace`.
        Here the measure consists of one nonnegative multiplicity per seed,
        including zeros for padding. Use this form when further batches will
        be added with `stream_trace` or `host_trace`.
        """
        logs, moments = jax.vmap(evaluate)(seeds)
        weights = jnp.asarray(multiplicities)
        if weights.shape != logs.shape[:1]:
            raise ValueError("Provide one multiplicity per seed.")
        weights = weights.reshape(weights.shape + (1,) * (logs.ndim - 1))
        terms = ScaledTrace.from_trace(Trace(logs, moments), weights)
        origin = _log_shift(terms.origin, 0)
        factors = jnp.exp(terms.origin - origin)
        total = (factors * terms.mass).sum(axis=0)
        return ScaledTrace(jnp.where(total == 0, -jnp.inf, origin[0]), total,
                           (factors[..., None] * terms.numerator).sum(axis=0))

    @jax.jit
    def add(self, other: ScaledTrace) -> ScaledTrace:
        r"""Sum the two masses and their numerators in a common unit."""
        origin = jax.lax.stop_gradient(jnp.maximum(self.origin, other.origin))
        shift = jnp.where(jnp.isneginf(origin), 0, origin)
        a = jnp.exp(self.origin - shift)
        b = jnp.exp(other.origin - shift)
        return ScaledTrace(origin, a * self.mass + b * other.mass,
                           a[..., None] * self.numerator + b[..., None] * other.numerator)

    @jax.jit
    def normalize(self) -> Trace:
        r"""Recover the log total mass and the normalized expectation values."""
        mass = jnp.where(self.mass == 0, 1, self.mass)
        return Trace(self.origin + jnp.log(mass), self.numerator / mass[..., None])


def _partial_trace(trace):
    return trace if isinstance(trace, ScaledTrace) else ScaledTrace.from_trace(trace)


@partial(jax.jit, static_argnames=("evaluate_batch",))
def stream_trace(evaluate_batch, batches, count: Array | None = None) -> Trace:
    r"""Sum nonempty or zero-padded batches using constant accumulator memory.

    `evaluate_batch(batch)` returns a `Trace` or `ScaledTrace`. Supply a PyTree of
    arrays with a common leading batch axis. Use `count` for a dynamic
    prefix of length at least one, up to the number of stored batches.
    """
    size = jax.tree.leaves(batches)[0].shape[0]
    if not size:
        raise ValueError("At least one batch is required.")

    def evaluate(i):
        return _partial_trace(evaluate_batch(jax.tree.map(lambda a: a[i], batches)))

    def add(i, previous):
        return previous.add(evaluate(i))

    return jax.lax.fori_loop(1, size if count is None else count, add, evaluate(0)).normalize()


def host_trace(evaluate_batch, seeds, weights, *, batch_size: int, combine_aux=None):
    r"""Sum a large resolution of the identity in fixed-size transfers.

    The seed arrays reside on the host. Each call to
    `evaluate_batch(seeds, weights, count)` receives one batch padded
    with zeros up to `batch_size`. The scalar `count` gives its active
    length. Return a `Trace` or `ScaledTrace` including the supplied weights, e.g. by
    passing their logarithms to `sum_trace`. Optional diagnostics can be
    accumulated by returning `(trace, aux)` and providing an associative
    `combine_aux(left, right)` such as addition or the maximum.

    Call this function outside `jit`. It waits for one batch to finish
    before dispatching the next, releasing scratch storage between calls.
    A binary reduction stores at most one partial trace per power of two
    in the number of batches. For a single compiled loop over arrays
    already on the device use `stream_trace`.
    """
    weights = np.asarray(weights)
    leaves = jax.tree.leaves(seeds)
    if (batch_size < 1 or weights.ndim != 1 or not weights.size or not leaves
            or any(np.shape(x)[:1] != weights.shape for x in leaves)):
        raise ValueError("Provide nonempty samples and one weight per seed, with positive batch size.")
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Use finite positive weights. Only the padding may have zero weight.")

    def merge(left, right):
        if combine_aux is None:
            return left.add(right)
        return left[0].add(right[0]), combine_aux(left[1], right[1])

    levels = {}
    for start in range(0, weights.size, batch_size):
        stop = min(start + batch_size, weights.size)
        pad = batch_size - (stop - start)

        def part(x):
            a = np.asarray(x[start:stop])
            return np.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1)) if pad else a

        x, w = jax.tree.map(part, (seeds, weights))
        value = evaluate_batch(x, w, np.int32(stop - start))
        value = (_partial_trace(value) if combine_aux is None
                 else (_partial_trace(value[0]), value[1]))
        level = 0
        while level in levels:
            value = merge(levels.pop(level), value)
            level += 1
        levels[level] = jax.block_until_ready(value)

    # Smaller blocks contain the more recent samples.
    result = levels.pop(min(levels))
    for level in sorted(levels):
        result = merge(levels[level], result)
    return result.normalize() if combine_aux is None else (result[0].normalize(), result[1])


def _normalized_filter(amplitudes, log_weights, *, linear):
    # Separate the units of each amplitude from its differentiable part.
    # In particular d(a exp(w))/da at a=0 need not vanish. Differentiating
    # log |a| at this point would instead give an undefined tangent.
    size = jax.lax.stop_gradient(jnp.abs(amplitudes))
    zero = size == 0
    units = jnp.where(zero, 1, size)
    phase = amplitudes / units
    # A level orthogonal to the input cannot set either energy origin.
    offset = _log_shift(jnp.where(zero, -jnp.inf, log_weights), -1)
    centered = log_weights - offset
    log_size = jnp.log(units)
    logs = centered + 2 * log_size
    origin = _log_shift(jnp.where(zero, -jnp.inf, logs), -1)

    def scaled(exponent):
        # If even the linear coefficient overflows, keep the exactly
        # vanishing component zero. A derivative there is not representable.
        bound = np.log(jnp.finfo(exponent.dtype).max)
        exponent = jnp.where(zero & ~(exponent < bound), -jnp.inf, exponent)
        return phase * jnp.exp(exponent)

    v = scaled(.5 * (logs - origin))
    mass = (v.real**2 + v.imag**2).sum(axis=-1, keepdims=True)
    denom = jnp.where(mass == 0, 1, mass)
    shift = origin + jnp.log(denom)
    result = scaled(centered + log_size - shift) if linear else v / jnp.sqrt(denom)
    relative = jnp.where(mass == 0, -jnp.inf, shift)
    return offset[..., 0], relative[..., 0], result


def scaled_filter_amplitudes(amplitudes: Array, log_weights: Array) -> tuple[Array, Array, Array]:
    r"""Keep the spectral scale separate when combining filtered states.

    Return $(s,\ell,v)$, where $v$ is the normalized ket of
    `filter_amplitudes` and $s+\ell$ is the log squared norm before
    normalization. The scale $s$ is the largest log weight on the
    support of the input. For several kets subtract a common maximum
    from their scales before adding $\ell$ and any log multiplicities.
    Empty support gives $(0,-\infty,0)$.
    """
    return _normalized_filter(amplitudes, log_weights, linear=False)


def filter_amplitudes(amplitudes: Array, log_weights: Array) -> tuple[Array, Array]:
    r"""Apply $\sqrt{f(H)}$ to energy amplitudes $a_j$ and normalize.

    The spectral index is last. Leading axes broadcast. Supply
    `log_weights = log f(energies)`. Return $\log\sum_j|a_j|^2f(E_j)$
    and the normalized complex amplitudes. Zero spectral support gives
    `(-inf, zeros)`. The phase convention is that of the input ket.
    """
    scale, relative, result = scaled_filter_amplitudes(amplitudes, log_weights)
    return scale + relative, result


def linear_amplitudes(amplitudes: Array, log_weights: Array) -> tuple[Array, Array]:
    r"""Coefficients for a one-sided filter, with the energy index last.

    Given $a_j=\langle j|x\rangle$ and $\log f_j$, return $(\log Z,b)$
    where $Z=\sum_j |a_j|^2 f_j$ and $b_j=a_j f_j/Z$. Thus
    $\sum_j a_j^* b_j=1$ whenever $Z>0$. These coefficients need not
    have unit Euclidean norm. Zero support gives `(-inf, zeros)`.
    """
    scale, relative, result = _normalized_filter(amplitudes, log_weights, linear=True)
    return scale + relative, result


def _snapshot(state, H, initial):
    return state


@partial(jax.jit, static_argnames=("real", "imag", "real_dt", "imag_dt", "substeps"))
def trajectory_basis(
    H, initial, *, real: int, imag: int, real_dt: float = 0.05,
    imag_dt: float = 0.1, substeps: int = 1,
):
    r"""Stack variational snapshots, starting each trajectory at the same seed.

    The order is the initial state once, `real` real-time snapshots, then
    `imag` imaginary-time snapshots. Each spacing is divided into `substeps`
    integration steps. The states must support the requested drivers and
    share one PyTree structure. This constructs a span. Real-time overlaps
    for a Fourier transform additionally require a dynamical phase.
    """
    if min(real, imag) < 0 or substeps < 1:
        raise ValueError("Use nonnegative path lengths and at least one substep.")
    if (real and real_dt <= 0) or (imag and imag_dt <= 0):
        raise ValueError("Snapshot spacings must be positive.")
    if real:
        rt = driver.RealTime(H, initial, dt=real_dt / substeps)
        states = rt.trajectory(real * substeps, _snapshot, stride=substeps)[1]
    else:
        states = jax.tree.map(lambda a: a[None], initial)
    if imag:
        it = driver.ImaginaryTime(H, initial, dt=imag_dt / substeps)
        extra = it.trajectory(imag * substeps, _snapshot, stride=substeps)[1]
        states = jax.tree.map(lambda a, b: jnp.concatenate((a, b[1:])), states, extra)
    return states


def log_boltzmann(energies: Array, beta: Array) -> Array:
    r"""Log Boltzmann factors $-\beta E_i$ with the spectral axis last."""
    return -jnp.asarray(beta)[..., None] * jnp.asarray(energies)


def level_trace(
    energies: Array, diagonal: Array, beta: Array, *,
    log_measure: Array | None = None, ground_atol: float = 0.,
) -> Trace:
    r"""Gibbs trace over levels, with the ground-space projector at $\beta=+\infty$.

    All axes of `energies` enumerate levels. The final axis of `diagonal`
    enumerates observables. The optional `log_measure` broadcasts to
    `energies` and can encode degeneracies or mask a null space with
    $-\infty$. The shape of `beta` determines the output batch axes.

    At finite inverse temperature `log_z` is the usual log partition
    function. At positive infinity it is the log mass of the levels
    within `ground_atol` of the *global* minimum over active levels.
    For unit weights this is the log ground-space dimension. The tolerance
    has the same units as the total energies. A mask cannot single out
    the lowest state of every symmetry sector as a global ground state.
    """
    energy, values = jnp.asarray(energies), jnp.asarray(diagonal)
    if values.shape[:-1] != energy.shape or not energy.size or values.ndim == 0:
        raise ValueError("Supply at least one level and one trailing observable axis.")
    mass = jnp.zeros_like(energy) if log_measure is None else jnp.broadcast_to(
        jnp.asarray(log_measure), energy.shape)
    active = ~jnp.isneginf(mass)
    energy = jnp.where(active, energy, jnp.inf).reshape(-1)
    cold = jnp.isposinf(beta)
    logs = log_boltzmann(jnp.where(active.ravel(), energy, 0), jnp.where(cold, 0., beta))
    ground = jnp.where(energy <= energy.min()+ground_atol, 0., -jnp.inf)
    logs = jnp.where(cold[..., None], ground, logs)
    return weighted_trace(logs, values.reshape(energy.size, values.shape[-1]), axis=-1,
                          log_measure=mass.reshape(-1))


def _span(branches):
    leaf = jax.tree.leaves(branches)[0]
    return GaussianSum(jnp.ones(leaf.shape[0], dtype=leaf.dtype), branches)


@partial(jax.jit, static_argnames=("steps", "dt", "substeps", "chunk_size", "split", "measure"))
def imaginary_terms(
    H, initial, beta: Array, *, steps: int, dt: float, substeps: int = 1,
    split: int = 0, rtol: float = 1e-10, chunk_size: int | None = None, measure=None,
) -> Trace:
    r"""Projected trace terms along a single imaginary-time variational path.

    The basis contains `initial` and all `steps` snapshots spaced by `dt`.
    By default the only moment is the total energy. Alternatively, supply
    `measure(branches)` returning a stack of observable matrices in this
    basis. Set `split` to an even number of steps to include the continuations
    of `ProjectedSpectrum.continue_path`. The leading axis always includes
    time zero, the ordinary projected filter.

    For cheaper preliminary estimates in a larger calculation, the log
    masses can also serve as scores for `sampling.systematic_subset`.
    """
    if not 0 <= split <= steps or split % 2:
        raise ValueError("Choose an even splitting step between zero and the end of the path.")
    states = trajectory_basis(H, initial, real=0, imag=steps, imag_dt=dt, substeps=substeps)
    gram, h = hamiltonian_matrix(H, _span(states), hermitian=True, chunk_size=chunk_size)
    p = ProjectedSpectrum.from_matrices(h, gram, rtol=rtol)
    values = h[None] if measure is None else measure(states)
    return p.continue_path(h, values, beta, path=jnp.arange(split+1), dt=dt)


class ProjectedSpectrum(NamedTuple):
    r"""Spectrum in one span of possibly dependent, nonorthogonal kets.

    Let $B$ have the basis kets as columns and $S=B^\dagger B$. Each
    retained column $c_j$ of `vectors` gives a normalized ket $B c_j$.
    The method `trace` counts those orthonormal directions once. The
    method `term` instead filters one seed, e.g. when every seed determines
    a different span. Use `jax.vmap` over spans, and reuse each spectrum
    across all temperatures or window centres.
    """

    energies: Array
    vectors: Array
    active: Array
    gram: Array

    @classmethod
    def from_matrices(
        cls, hamiltonian: Array, gram: Array, *, rtol: float = 1e-10,
        atol: float = 0., preserve_first: bool = True,
    ) -> ProjectedSpectrum:
        r"""Diagonalize $(B^\dagger H B, B^\dagger B)$, preserving the seed by default.

        The first ket must be nonzero if `preserve_first=True`. For a
        common variational basis with no distinguished seed use `False`.
        """
        if jnp.ndim(gram) != 2 or jnp.ndim(hamiltonian) != 2:
            raise ValueError("Use jax.vmap for multiple subspaces.")
        E, C, mask = generalized_eigh(hamiltonian, gram, rtol=rtol, atol=atol,
                                     preserve_first=preserve_first)
        return cls(E, C, mask, jnp.asarray(gram))

    @classmethod
    def from_branches(
        cls, H, branches, *, rtol: float = 1e-10, preserve_first: bool = True,
        chunk_size: int | None = None,
    ) -> ProjectedSpectrum:
        r"""Form a spectrum from a stack of Gaussian kets without a Fock-space lift.

        `branches` is a batched PyTree supported by `hamiltonian_matrix`,
        for instance the result of `trajectory_basis` for a `SpinSlater`.
        Pass phase-resolved kets when overlaps are required.
        """
        S, h = hamiltonian_matrix(H, _span(branches), hermitian=True, chunk_size=chunk_size)
        return cls.from_matrices(h, S, rtol=rtol, preserve_first=preserve_first)

    @property
    def rank(self) -> Array:
        r"""Number of retained orthonormal directions."""
        return self.active.sum()

    def _amplitudes(self, overlaps):
        source = self.gram[:, 0] if overlaps is None else jnp.asarray(overlaps)
        return jnp.einsum("bi,...b->...i", self.vectors.conj(), source)

    def residual_gram(self, second: Array) -> Array:
        r"""Gram matrix of the omitted components of $H$ in the Ritz eigenbasis.

        Let $V=B C$ consist of the retained orthonormal eigenvectors and
        $D=V^\dagger H V$. With `second` equal to $B^\dagger H^2 B$, the result is

        $$
        R^\dagger R=C^\dagger (B^\dagger H^2 B) C-D^2,\qquad
        R=HV-VD .
        $$

        In particular, the diagonal gives the physical energy variances
        of the Ritz vectors. Inactive rows and columns vanish. A negative
        eigenvalue larger than roundoff in magnitude is a reason to check
        the matrix elements and conditioning of the retained span.
        """
        if jnp.shape(second) != self.gram.shape:
            raise ValueError("Provide the physical second moment on the same trial kets.")
        q = self.vectors.conj().T @ second @ self.vectors
        return (q + q.conj().T)/2 - jnp.diag(self.energies**2)

    def evolution_error(
        self, second: Array, time: Array, *, imaginary: bool = False,
        lower: float | Array | None = None, overlaps: Array | None = None,
    ) -> Array:
        r"""Upper bound in exact arithmetic on the norm error for one projected seed.

        If $x=V a$ is in the retained span, this bounds
        $\|e^{-itH}x - V e^{-itD}a\|$. If `imaginary=True`, supply a
        **lower bound on the full spectrum** $b\leq\inf\sigma(H)$ and
        nonnegative times $\tau$. The corresponding bound is for the
        unnormalized kets with $e^{-\tau(H-b)}$ and $e^{-\tau(D-b)}$.
        A lowest Ritz value is generally an upper bound and cannot serve
        as $b$. With a seed outside the span both evolutions start from
        its projection.

        Duhamel's formula and Cauchy–Schwarz bound the squared error by
        $|t|^2\int_0^1\|R e^{-istD}a\|^2\,ds$, with the analogous
        substitution in imaginary time. This integral is evaluated
        analytically, including at a degeneracy. Pass the same `second`
        matrix as in `residual_gram`. Roundoff, including cancellation in
        the second moment, is outside the bound.
        """
        a = self._amplitudes(overlaps)
        if a.ndim != 1:
            raise ValueError("Use jax.vmap for multiple seeds.")
        t = jnp.asarray(time)
        E = self.energies
        if imaginary:
            if lower is None or jnp.ndim(lower):
                raise ValueError("Supply a scalar lower bound for imaginary time.")
            shift = jnp.where(self.active, E - lower, 0)
            rate = -(shift[:,None] + shift[None,:])
            t = jnp.where(t >= 0, t, jnp.nan)
        else:
            rate = 1j * (E[:,None]-E[None,:])
        z = t[...,None,None]*rate
        # Integral of exp(s*z), continued at z=0. Mask the denominator
        # before division, so that the degenerate case remains finite.
        f = jnp.where(z == 0, 1 + z/2, jnp.expm1(z)/jnp.where(z == 0, 1, z))
        value = jnp.einsum("i,...ij,j->...", a.conj(), self.residual_gram(second)*f, a).real
        return jnp.abs(t)*jnp.sqrt(jnp.maximum(0.,value))

    def filter(self, log_weights: Array, *, overlaps: Array | None = None) -> tuple[Array, Array]:
        r"""Return log seed mass and coefficients in the original nonorthogonal basis.

        `log_weights` holds $\log f(E_j)$ with spectral index last.
        `overlaps` holds $B^\dagger|x\rangle$ and defaults to the first
        column of $S$. The output ket is proportional to
        $\sqrt{f(H_\mathrm{proj})}\Pi|x\rangle$. Its coefficients have
        the basis index last.
        """
        logs = jnp.where(self.active, log_weights, -jnp.inf)
        log_z, values = filter_amplitudes(self._amplitudes(overlaps), logs)
        return log_z, jnp.einsum("bi,...i->...b", self.vectors, values)

    def signals(self, observables: Array, times: Array, *, overlaps: Array | None = None):
        r"""Phase-resolved return and observable amplitudes for a projected seed.

        For $x$ projected into this span, return
        $\langle x|e^{-itH_{\mathrm{proj}}}|x\rangle$ and
        $\langle x|A_o e^{-itH_{\mathrm{proj}}}|x\rangle$ at every input
        time. The shapes are `(times,)` and `(observables, times)`. These
        are the complex signals for `FourierWindow.apply`. Their phase
        follows from the projected Hamiltonian, even when the columns
        spanning the subspace were propagated in an arbitrary gauge.
        No additional normalization of the projected seed is made.
        """
        a = self._amplitudes(overlaps)
        if a.ndim != 1 or jnp.ndim(times) != 1 or jnp.ndim(observables) != 3:
            raise ValueError("Provide one seed, a stack of observable matrices and a vector of times.")
        initial = self.vectors @ a
        ket = self.vectors @ (a[:, None] * jnp.exp(-1j * jnp.outer(self.energies, times)))
        return initial.conj() @ self.gram @ ket, (initial.conj() @ observables) @ ket

    def linear_term(self, rows: Array, log_weights: Array, *, overlaps: Array | None = None) -> Trace:
        r"""Evaluate a one-sided filter from one row per Hermitian observable.

        For a trial basis $B$, supply `rows[o,b]` equal to
        $\langle x|A_o|B_b\rangle$ and `overlaps` equal to $B^\dagger x$
        (defaulting to the first trial ket). The normalized numerator
        is $\mathrm{Re}\langle x|A_o f(H_{\mathrm{proj}})|x\rangle/Z$.
        For an observable diagonal in the occupation basis this reduces
        to its eigenvalue on the seed, provided the seed belongs to that
        basis. This form avoids the other rows of each observable.
        """
        logs = jnp.where(self.active, log_weights, -jnp.inf)
        log_z, values = linear_amplitudes(self._amplitudes(overlaps), logs)
        c = jnp.einsum("bi,...i->...b", self.vectors, values)
        return Trace(log_z, jnp.einsum("...oi,...i->...o", rows, c).real)

    def term(
        self, observables: Array, log_weights: Array, *, overlaps: Array | None = None,
        form: Literal["sandwich", "symmetrized", "squared"] = "sandwich",
    ) -> Trace:
        r"""Filter one seed for a stack of Hermitian matrices $B^\dagger A_o B$.

        Pass `observables` of shape `(n_observables, K, K)`. For $F=f(H)$
        and $x$ projected into this span the numerators are

        - `sandwich`, $\langle x|\sqrt F A\sqrt F|x\rangle$ (Cruz et al. Eq. 14),
        - `symmetrized`, $\mathrm{Re}\langle x|A F|x\rangle$ (Lu et al. Eq. 17a),
        - `squared`, $\langle x|F A F|x\rangle$ (Lu et al. Eq. 17b).

        The mass is the same expression with $A=I$. Only the first two
        give the same *complete* trace for a common $H$. They can differ
        for a seed-dependent projection. The third uses the filter $f^2$.
        """
        if form not in ("sandwich", "symmetrized", "squared"):
            raise ValueError(f"Unknown filter form {form!r}.")
        if form == "symmetrized":
            a = self._amplitudes(overlaps)
            bra = jnp.einsum("bi,...i->...b", self.vectors, a)
            rows = jnp.einsum("...i,oij->...oj", bra.conj(), observables)
            return self.linear_term(rows, log_weights, overlaps=overlaps)
        log_z, c = self.filter(2 * log_weights if form == "squared" else log_weights,
                               overlaps=overlaps)
        moments = jnp.einsum("...i,oij,...j->...o", c.conj(), observables, c).real
        return Trace(log_z, moments)

    def continue_term(self, observables: Array, beta: Array, *, time: Array,
                      overlaps: Array, log_mass: Array) -> Trace:
        r"""Continue a normalized imaginary-time trajectory in the retained span.

        Let $y$ at time $\tau$ approximate the direction of $e^{-\tau H}x$.
        Supply `time` $=\tau$, `overlaps` $=B^\dagger y$ and `log_mass`
        approximating $\log\|e^{-\tau H}x\|^2$. Normalize the projection
        of $y$ onto the retained span and propagate for $\beta/2-\tau$.
        The result is a positive sandwich with the supplied mass factor.
        This factor can come from the energy integral in Eq. (13) of
        Cruz et al. The subsequent propagation uses their Eq. (14).

        With exact input and an invariant span containing $y$, this is
        independent of the splitting time. In general it is a separate
        approximation. At zero projected norm the contribution is zero.
        All leading axes broadcast, including those of `beta` and `time`.
        Negative times or a split after $\beta/2$ give a nonfinite mass,
        allowing for roundoff in the last time step.
        """
        tau = jnp.asarray(time)
        beta = jnp.asarray(beta)
        remaining = beta - 2*tau
        tolerance = 4*jnp.finfo(jnp.result_type(remaining, 1.)).eps * beta
        valid = (tau >= 0) & (remaining >= -tolerance)
        a = self._amplitudes(overlaps)
        norm = jnp.linalg.norm(a, axis=-1)
        source = jnp.asarray(overlaps) / jnp.where(norm > 0, norm, 1)[..., None]
        weights = log_boltzmann(self.energies, jnp.where(remaining < 0, 0, remaining))
        tr = self.term(observables, weights, overlaps=source)
        mass = jnp.where(valid, tr.log_z + log_mass, jnp.nan)
        return Trace(mass, tr.moments)

    def continue_path(
        self, hamiltonian: Array, observables: Array, beta: Array, *, path: Array, dt: float,
    ) -> Trace:
        r"""Join an imaginary-time energy integral to a projected filter at several times.

        The indices `path` select columns of $B$ at times $0,h,\ldots,2mh$,
        with $h=$ `dt`. These columns may already have undergone a symmetry
        projection. For $b_j$ the selected columns, integrate

        $$
        \ell(\tau)=\log\|b_0\|^2 - 2\int_0^\tau
          \frac{\langle b(s)|H|b(s)\rangle}{\|b(s)\|^2}\,ds
        $$

        by composite Simpson quadrature, using the supplied matrix
        $B^\dagger H B$. Continue each even-indexed direction by
        `continue_term`. The leading output axis corresponds to splitting
        times $0,2h,\ldots,2mh$. A zero initial column gives zero mass,
        a later vanishing direction on a nonzero path is invalid. All
        splitting times must be at most $\beta/2$.

        The first entry recovers the ordinary projected sandwich when
        the initial column is retained. The energy integral is variational
        unless the path follows exact imaginary time. A projection of
        a variational trajectory need not be a variational trajectory
        in the projected subspace.
        """
        labels, beta = jnp.asarray(path), jnp.asarray(beta)
        if (labels.ndim != 1 or labels.size % 2 != 1 or jnp.shape(hamiltonian) != self.gram.shape
                or not jnp.issubdtype(labels.dtype, jnp.integer)):
            raise ValueError("Supply the Hamiltonian and an odd number of trajectory indices.")
        norms = jnp.diagonal(self.gram).real[labels]
        energy = jnp.diagonal(hamiltonian).real[labels]/jnp.where(norms > 0, norms, 1)
        integral = (dt/3)*(energy[:-2:2] + 4*energy[1::2] + energy[2::2])
        shifts = jnp.concatenate((jnp.zeros_like(norms[:1]), -2*jnp.cumsum(integral)))
        invalid = (jnp.cumsum(norms <= 0)[::2] > 0) & (norms[0] > 0)
        logs = jnp.where(invalid, jnp.nan, jnp.log(norms[0]) + shifts)
        shape = (len(logs),) + (1,)*beta.ndim
        return self.continue_term(
            observables, beta, time=(2*dt*jnp.arange(len(logs))).reshape(shape),
            overlaps=self.gram[:, labels[::2]].T.reshape((*shape, self.gram.shape[0])),
            log_mass=logs.reshape(shape),
        )

    def diagonal(self, observables: Array) -> Array:
        r"""Diagonal expectations in Ritz states, with the observable index last."""
        return jnp.einsum("ik,oij,jk->ko", self.vectors.conj(), observables, self.vectors).real

    def trace(self, observables: Array, log_weights: Array) -> Trace:
        r"""Trace over the span once, for observables of shape `(n_observables,K,K)`.

        In particular `log_boltzmann(self.energies, beta)` gives the Gibbs
        expectation **restricted to this subspace**. Duplicate columns
        and discarded directions contribute no entropy.
        """
        return weighted_trace(jnp.where(self.active, log_weights, -jnp.inf),
                              self.diagonal(observables), axis=-1)


class ResidualMinimum(NamedTuple):
    r"""Unit vector nearest to a prescribed energy in mean square.

    `coefficients` refer to the original trial kets. `objective` is the
    squared residual, i.e. the physical variance plus the squared
    difference between the mean energy and the prescribed energy.
    """

    coefficients: Array
    energy: Array
    variance: Array
    objective: Array
    rank: Array


class HamiltonianMoments(NamedTuple):
    r"""The overlap, Hamiltonian and physical second moment on trial kets $B$.

    One triple of matrices suffices for the minimum-residual state of
    Cruz, Cirac and Wild (Eqs. 9–11), their thermal projection (Eq. 14)
    and the evolution error estimate. The three arrays have entries
    $\langle B_i|H^m|B_j\rangle$ for $m=0,1,2$ respectively. In general
    the last matrix cannot be recovered from the first two.
    """

    gram: Array
    first: Array
    second: Array

    @classmethod
    def from_branches(cls, H, branches, *, chunk_size: int | None = None) -> HamiltonianMoments:
        r"""Contract all three matrices on the same batched Gaussian kets.

        See `operator.contraction.hamiltonian_squared_matrix` for the
        supported operator and ket pairs. No Fock basis is needed.
        """
        return cls(*hamiltonian_squared_matrix(H, _span(branches), chunk_size=chunk_size))

    def spectrum(self, **kwargs) -> ProjectedSpectrum:
        r"""Use the overlap and first moment with `ProjectedSpectrum.from_matrices`."""
        return ProjectedSpectrum.from_matrices(self.first, self.gram, **kwargs)

    def leading(self, size: Array) -> HamiltonianMoments:
        r"""Matrices of the first `size` trial kets, with zeros for the others.

        The shape does not depend on `size`, so `jax.vmap` covers several
        sizes. The spectral cutoffs remove the zero rows and columns.
        """
        kept = jnp.arange(self.gram.shape[-1]) < size
        return HamiltonianMoments(*(jnp.where(kept & kept[:, None], A, 0) for A in self))

    def shifted_square(self, target: Array) -> Array:
        r"""Return $B^\dagger (H-E)^2 B$ for real target energies $E$."""
        e = jnp.asarray(target)[...,None,None]
        return self.second - 2*e*self.first + e**2*self.gram

    @jax.jit
    def minimum_residual(self, target: Array, *, rtol: float = 1e-10,
                         atol: float = 0.) -> ResidualMinimum:
        r"""Minimize $\|(H-E)B c\|^2$ subject to $c^\dagger S c=1$.

        Supply a single real energy and use `jax.vmap` for an energy grid.
        All trial directions have equal status. The cutoffs apply to
        eigenvalues of the overlap matrix. A zero retained rank gives
        undefined moments. The variance is left unclipped to expose
        roundoff near an exact eigenstate.
        """
        if jnp.ndim(target):
            raise ValueError("Supply one target energy.")
        E, C, mask = generalized_eigh(self.shifted_square(target), self.gram,
                                      rtol=rtol, atol=atol)
        c = C[:,0]
        norm2 = jnp.vdot(c, self.gram@c).real
        c = c / jnp.sqrt(jnp.where(norm2 > 0, norm2, jnp.nan))
        mean = jnp.vdot(c, self.first@c).real
        variance = jnp.vdot(c, self.second@c).real - mean**2
        return ResidualMinimum(c,mean,variance,jnp.where(mask[0],E[0],jnp.nan),mask.sum())


def purification_bound(log_mass: Array, error: Array, log_measure: Array | None = None,
                       *, axis: int = 0) -> Array:
    r"""Trace distance bound from norm errors of unnormalized filtered kets.

    Let $\|u_x-v_x\|\leq\epsilon_x$, with `log_mass` equal to
    $\log \|v_x\|^2$ and `error` equal to $\epsilon_x$. Form the two
    mixtures of the unnormalized kets with weights $\nu_x$, then
    normalize each mixture. Assume both total masses are positive.
    With `log_measure` equal to $\log\nu_x$ (default zero) the bound is

    $$
    \tfrac12\|\rho_u-\rho_v\|_1 \leq
      \min\left(1,\sqrt{\frac{\sum_x\nu_x\epsilon_x^2}
                                   {\sum_x\nu_x\|v_x\|^2}}\right).
    $$

    Indeed, append an orthogonal label $x$ to each term of a coherent
    sum with amplitudes $\sqrt{\nu_x}$. The sine of the angle between
    the resulting vectors is bounded by the norm of their difference
    divided by the norm of the second. Partial trace cannot increase
    trace distance. The sum must cover the entire resolution, including
    the same energy shift in the errors and masses. A sample estimate
    of the ratio alone gives no such guarantee.
    """
    logs, eps = jnp.broadcast_arrays(jnp.asarray(log_mass), jnp.asarray(error))
    axis = range(logs.ndim)[axis]
    measure = 0.
    if log_measure is not None:
        measure = jnp.asarray(log_measure)
        if measure.ndim == 1:
            shape = [1]*logs.ndim
            shape[axis] = measure.size
            measure = measure.reshape(shape)
        measure = jnp.broadcast_to(measure,logs.shape)
    total = jax.scipy.special.logsumexp(logs+measure,axis=axis)
    bound = jax.scipy.special.logsumexp(2*jnp.log(eps)+measure,axis=axis)
    return jnp.where(jnp.isfinite(total), jnp.exp(jnp.minimum(0.,(bound-total)/2)),jnp.nan)


class FourierWindow(NamedTuple):
    r"""Fourier rule for a cosine power and the omitted binomial probability."""

    times: Array
    coefficients: Array
    discarded_mass: Array

    def apply(self, signals: Array, centers: Array) -> Array:
        r"""Evaluate $\sum_m c_m e^{i E t_m} g(t_m)$ for each centre $E$.

        Supply `signals[...,m]`, e.g. $\langle x|A e^{-it_m H}|x\rangle$,
        with the full dynamical phase. The centre axes precede the signal
        axes in the output. The real part is the symmetrized numerator.
        Truncation permits small negative estimates of positive weights.
        """
        phase = jnp.exp(1j * jnp.asarray(centers)[..., None] * self.times)
        return jnp.tensordot(phase * self.coefficients, signals, axes=([-1], [-1]))


@dataclass(frozen=True, slots=True)
class CosineFilter:
    r"""Lu–Bañuls–Cirac energy window $P_\delta(E)=\cos^M((H-E)/s)$.

    `width` is $\delta$, `scale` is $s$ (the paper uses $s=N$ after
    rescaling $H$). The power is the nearest even integer to
    $(s/\delta)^2$, rounding ties up. Choose $s$ so every relevant
    difference satisfies $|E_j-E|\le\pi s/2$. This avoids periodic
    replicas. The Gaussian approximation is unnecessary here.
    """

    width: float
    scale: float

    def __post_init__(self):
        cosine_power(self.scale, self.width)

    @property
    def power(self) -> int:
        r"""Even integer exponent in the spectral window."""
        return cosine_power(self.scale, self.width)

    def check_range(self, energy_bounds, center_bounds) -> None:
        r"""Check a known spectral enclosure and the entire interval of centres on the host."""
        lo, hi = energy_bounds
        left, right = center_bounds
        if not (lo <= hi and left <= right and
                max(hi - left, right - lo) <= np.pi * self.scale / 2):
            raise ValueError("Increase the scale to keep all frequencies in the principal window.")

    def log_weights(self, energies: Array, centers: Array) -> Array:
        r"""Exact log filter with spectral index last. Out-of-window entries give NaN."""
        x = (jnp.asarray(energies) - jnp.asarray(centers)[..., None]) / self.scale
        # The half-angle identity retains precision in narrow windows at large scale.
        x = jnp.abs(x)
        logs = jnp.where(x < jnp.pi / 4, jnp.log1p(-2 * jnp.sin(x / 2)**2),
                         jnp.log(jnp.maximum(jnp.cos(x), 0)))
        return self.power * jnp.where(x <= jnp.pi / 2, logs, jnp.nan)

    def fourier(self, cutoff: float | None = None) -> FourierWindow:
        r"""Return the exact binomial expansion or its central terms.

        Keep $|m|\le\lfloor x\sqrt M\rfloor$ with `cutoff=x` as in
        Eq. (9). The omitted probability bounds the absolute error for
        signals bounded by one. The coefficients are not renormalized.
        """
        from scipy.stats import binom

        M = self.power
        if cutoff is not None and (not np.isfinite(cutoff) or cutoff < 0):
            raise ValueError("Use a nonnegative finite cutoff or None.")
        end = M // 2 if cutoff is None else min(M // 2, int(cutoff * np.sqrt(M)))
        m = np.arange(-end, end + 1)
        positive = _cosine_coefficients(M // 2, end)
        coeff = np.concatenate((positive[:0:-1], positive))
        tail = 2 * binom.cdf(M // 2 - end - 1, M, 0.5)
        return FourierWindow(jnp.asarray(2 * m / self.scale), jnp.asarray(coeff), jnp.asarray(tail))


def integrate_windows(windows: Trace, centers: Array, weights: Array, beta: Array) -> Trace:
    r"""Boltzmann integral of energy windows (Lu et al. Eq. 37).

    `windows` holds one trace per centre. `weights` are the positive
    quadrature weights for $dE$, for instance from `QuadratureGrid`.
    The returned `log_z` includes the kernel normalization. Only the
    ratio of the two integrals approximates a canonical expectation.
    Check quadrature refinement and the lower and upper tails, especially
    at large $|\beta|$ where the dominant energy can shift by $\beta\delta^2$.
    """
    origin = _log_shift(windows.log_z, -1)
    measure = (windows.log_z - origin) + jnp.log(weights)
    pooled = weighted_trace(log_boltzmann(centers, beta), windows.moments,
                            axis=-1, log_measure=measure)
    return Trace(pooled.log_z + origin[..., 0], pooled.moments)


def coherent_log_weights(log_windows: Array, centers: Array, weights: Array, beta: Array) -> Array:
    r"""Integrate amplitudes before forming a positive sandwich.

    For a nonnegative spectral window $f_c(e)$, return the log weights

    $$
    2\log \sum_c w_c e^{-\beta c/2}\sqrt{f_c(e)}
    $$

    for `filter_amplitudes` or `ProjectedSpectrum.term`. Supply a matrix
    of log windows with one row per centre and one column per energy,
    positive quadrature weights $w_c$ and any shape of inverse
    temperatures. The energy axis comes last in the output.

    For a translated kernel $f_c(e)=g(c-e)$, the integral over the
    whole real line, when finite, gives $-\beta e$ plus a constant
    independent of $e$. This recovers the Gibbs sandwich even for
    different projected Hamiltonians at different seeds. Use the same
    normalization across seeds. Check the tails and quadrature error.
    `integrate_windows` instead averages measured numerators and masses
    and cannot retain interference between different centres.
    """
    logs, centers, weights = map(jnp.asarray, (log_windows, centers, weights))
    if (logs.ndim != 2 or not logs.shape[0] or centers.shape != logs.shape[:1]
            or weights.shape != centers.shape):
        raise ValueError("Provide one centre and quadrature weight per row of log windows.")
    factors = jnp.log(weights) + .5 * log_boltzmann(centers, beta)
    return 2 * jax.scipy.special.logsumexp(factors[..., None] + .5*logs, axis=-2)


@jax.jit
def interpolate_trace(beta: Array, nodes: Array, data: Trace) -> Trace:
    r"""Interpolate log masses and normalized moments in inverse temperature.

    The leading axis of each input table enumerates the strictly
    increasing inverse temperatures `nodes`. Other axes such as particle
    number are left alone. All sectors must have finite positive mass at
    every node. The interpolation uses shape-preserving cubic Hermite
    polynomials separately for each column. Queries outside the supplied
    range give NaNs. Apply this approximation to raw moments before
    mixing sectors or computing conditional averages and cumulants.
    """
    beta, nodes = jnp.asarray(beta), jnp.asarray(nodes)
    logs, moments = map(jnp.asarray, data)
    if (nodes.ndim != 1 or logs.shape[:1] != nodes.shape or
            moments.shape[:-1] != logs.shape):
        raise ValueError("The first axis of both trace tables must index the same nodes.")
    table = jnp.concatenate((logs[..., None], moments), axis=-1)
    columns = table.reshape(nodes.size, -1).T
    result = jax.vmap(pchip_interpolate, in_axes=(None, None, 0), out_axes=-1)(beta, nodes, columns)
    valid = (beta >= nodes[0]) & (beta <= nodes[-1]) & jnp.all(jnp.diff(nodes) > 0)
    values = jnp.where(valid[..., None], result, jnp.nan).reshape(beta.shape + table.shape[1:])
    return Trace(values[..., 0], values[..., 1:])


class SectorMixture(NamedTuple):
    r"""A trace evaluated at a prescribed mean conserved charge.

    `field` multiplies the charge in the exponent, e.g. $\beta\mu$ for
    particle number. `residual` is the achieved mean minus the target.
    Interpret the trace only if `converged` is true.
    """

    trace: Trace
    field: Array
    residual: Array
    converged: Array


@jax.jit
def match_charge(
    sectors: Trace, charges: Array, target: Array, *, weights: Array | None = None,
) -> SectorMixture:
    r"""Mix canonical sectors to match a prescribed average charge.

    `sectors.log_z` and `charges` have shape `(n_sectors,)` and
    `sectors.moments` has shape `(n_sectors,n_observables)`. The target
    must lie strictly inside the range of sectors with positive mass.
    Use `jax.vmap` for several temperatures or targets.

    Solve $\sum_q(q-q_*)Z_q e^{\alpha(q-q_*)}=0$ in $\alpha$ by equating
    the logarithms of the positive and negative contributions. Their
    difference is strictly increasing, even when a charge gap makes
    $\langle q\rangle$ indistinguishable from an integer to machine
    precision. A missing sector is treated as having zero weight.

    With `weights`, allow a further leading axis on both trace arrays,
    e.g. for twists of the boundary conditions or disorder realizations.
    Give each sample a positive fixed weight. The field is common to all
    samples. Match the weighted average of their individually normalized
    charge expectations. The output averages the moments and the
    **logarithms** of their partition sums with the normalized weights.
    Every sample must bracket the target. For boundary conditions this
    implements the grand-canonical average of
    [Gros](https://arxiv.org/abs/cond-mat/9511113).
    """
    logs = jnp.asarray(sectors.log_z, dtype=jnp.result_type(sectors.log_z, 1.))
    if logs.ndim != (1 if weights is None else 2) or not logs.size or (
            jnp.shape(charges) != logs.shape[-1:] or jnp.ndim(target)):
        raise ValueError("Provide charges along the last axis of the log masses and one target.")
    origin = _log_shift(logs, -1)
    logs = logs - origin
    if weights is not None:
        weights = jnp.asarray(weights, dtype=logs.dtype)
        if weights.shape != logs.shape[:1]:
            raise ValueError("Provide one weight per sample.")
    dq = jnp.asarray(charges, dtype=logs.dtype) - target
    pos = (dq > 0) & jnp.isfinite(logs)
    neg = (dq < 0) & jnp.isfinite(logs)
    valid = (jnp.all(pos.any(axis=-1) & neg.any(axis=-1))
             & jnp.all(jnp.isfinite(logs) | jnp.isneginf(logs)))
    if weights is not None:
        valid &= jnp.all((weights > 0) & jnp.isfinite(weights))
        log_prob = jax.nn.log_softmax(jnp.log(weights))
    coeff = logs + jnp.log(jnp.where(pos | neg, jnp.abs(dq), 1))
    gap = jnp.min(jnp.where(pos, dq, jnp.inf)) - jnp.max(jnp.where(neg, dq, -jnp.inf))
    spread = (jnp.max(jnp.where(pos | neg, coeff, -jnp.inf))
              - jnp.min(jnp.where(pos | neg, coeff, jnp.inf)))
    # Each sample separately has F'(alpha) >= gap and |F(0)| <=
    # spread + log(number of sectors). Their roots bracket the common
    # root because each normalized mean is increasing.
    bound = jnp.where(valid, (spread + jnp.log(logs.size) + 1) / gap, 1)

    def difference(field, _):
        terms = coeff + field * dq
        if weights is not None:
            log_z = jax.scipy.special.logsumexp(logs + field*dq, axis=-1)
            terms = terms + (log_prob - log_z)[:, None]
        hi = jax.scipy.special.logsumexp(jnp.where(pos, terms, -jnp.inf))
        lo = jax.scipy.special.logsumexp(jnp.where(neg, terms, -jnp.inf))
        return jnp.where(valid, hi - lo, field)

    # A relative field tolerance is inappropriate in a large charge gap.
    # In particular the midpoint returned by a bisection need not be the
    # last point at which the residual was evaluated.
    tol = 5e-12 if logs.dtype == jnp.float64 else 2e-4
    result = optx.root_find(
        difference, optx.Bisection(atol=tol, rtol=0., flip=False),
        jnp.zeros_like(bound), options={"lower": -bound, "upper": bound},
        max_steps=100, throw=False,
    )
    field = jnp.where(valid, result.value, jnp.nan)
    tilted = logs + field * dq
    mean = weighted_trace(tilted, sectors.moments, axis=-1)
    mean = Trace(mean.log_z + origin[..., 0], mean.moments)
    residual = jnp.dot(jax.nn.softmax(tilted), dq)
    if weights is not None:
        p = jnp.exp(log_prob)
        mean = jax.tree.map(lambda x: p @ x, mean)
        residual = p @ residual
    residual_tol = 1e-9 if logs.dtype == jnp.float64 else 2e-3
    ok = valid & (result.result == optx.RESULTS.successful) & (jnp.abs(residual) < residual_tol)
    return SectorMixture(Trace(mean.log_z + field * target, mean.moments), field, residual, ok)
