r"""Systematic subsampling and independent Metropolis–Hastings chains for a positive trace."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..driver.mcmc import metropolis_step
from .mcmc import split_rhat


class Subset(NamedTuple):
    r"""Distinct row indices and their marginal inclusion probabilities."""

    indices: Array
    inclusion: Array

    def log_measure(self, log_base: Array) -> Array:
        r"""Log Horvitz–Thompson weights for a sum with base measure `exp(log_base)`."""
        return jnp.asarray(log_base)[self.indices] - jnp.log(self.inclusion)


def _inclusion_ticks(probs, count):
    """Partition an integer grid into positive intervals of length at most one."""
    n = probs.size
    wide = probs.dtype == jnp.float64
    integer = jnp.int64 if wide else jnp.int32
    # Leave room for rounding before balancing the total. Use a power of
    # two so every position of the random shift is equally likely.
    budget = jnp.iinfo(integer).bits - 2 - (count - 1).bit_length()
    required = ((n - 1) // count).bit_length()
    if required > budget:
        raise ValueError("Use double precision to resolve all rows of this table.")
    bits = min(budget, max(required, jnp.finfo(probs.dtype).nmant))
    unit = 1 << bits
    widths = jnp.clip(jnp.rint(unit * probs).astype(integer), 1, unit)
    delta = count * unit - widths.sum()

    # Distribute single ticks over noncertain rows whenever possible.
    # With many tiny intervals rounded up to one tick, a larger adjustment
    # may be needed. For additions the first k rows alone have enough room,
    # so the cumulative sums below never require n * unit to fit.
    room = jnp.where(delta > 0, jnp.where(jnp.arange(n) < count, unit - widths, 0), widths - 1)
    eligible = ((widths < unit) & ((delta > 0) | (widths > 1))).astype(integer)
    room = jnp.where(eligible.sum() >= jnp.abs(delta), eligible, room)
    remaining = jnp.abs(delta) - (jnp.cumsum(room) - room)
    widths += jnp.sign(delta) * jnp.clip(remaining, 0, room)
    return widths, bits


@partial(jax.jit, static_argnames=("count", "uniform"))
def systematic_subset(
    key: Array, log_scores: Array, *, count: int, uniform: float = .02,
) -> Subset:
    r"""Select a fixed number of distinct rows using one or more inexpensive estimates.

    Each column of `log_scores` estimates log contributions to one sum,
    **including** the log base measure. The rows are common to all sums.
    Normalize each column, average the resulting probability vectors and
    mix in the positive `uniform` fraction of the uniform distribution.
    Given the resulting scores $q_i$, set $\pi_i=\min(1,cq_i)$ with
    $\sum_i\pi_i=k$, where $k$ is `count`. A single uniform shift of the
    integers $0,\ldots,k-1$ selects rows from consecutive intervals of
    lengths $\pi_i$. Each row occurs at most once and with probability
    $\pi_i$. Their order can affect the variance.

    For arbitrary values $a_i$, $\sum_{i\ \mathrm{selected}} a_i/\pi_i$
    is unbiased for $\sum_i a_i$, conditional on the table and scores.
    A ratio of two such sums need not be unbiased. Repeat the entire
    procedure independently for error estimates. In finite precision the
    interval lengths are rounded to a common binary grid with exact total
    ``count``. The returned inclusion probabilities are those of this grid,
    so the correction uses the actual sampling law. Use double precision
    for large tables. An all-zero score column gets uniform weights.
    """
    logs = jnp.asarray(log_scores, dtype=jnp.result_type(log_scores, jnp.float32))
    if logs.ndim == 1:
        logs = logs[:, None]
    if logs.ndim != 2 or not logs.shape[1] or not 1 <= count <= logs.shape[0]:
        raise ValueError("Provide a nonempty score matrix and select between one and all rows.")
    if not 0 < uniform <= 1:
        raise ValueError("Choose a positive uniform fraction at most one.")
    n = logs.shape[0]
    scores = jax.nn.softmax(jnp.where(jnp.all(jnp.isneginf(logs), axis=0), 0., logs), axis=0)
    if count == n:
        return Subset(jnp.arange(n), jnp.ones(n, dtype=scores.dtype))
    q = (1-uniform)*scores.mean(axis=1) + uniform/n
    # After removing r largest rows the required scaling is (k-r)/tail.
    # It increases exactly while the largest remaining interval exceeds 1.
    tail = jnp.cumsum(jnp.sort(q))[::-1][:count]
    scale = jnp.max((count-jnp.arange(count))/tail)
    widths, bits = _inclusion_ticks(jnp.minimum(1., scale*q), count)
    cuts = jnp.cumsum(widths)
    word = jnp.uint64 if widths.dtype == jnp.int64 else jnp.uint32
    shift = jax.random.bits(key, dtype=word) >> (jnp.iinfo(word).bits - bits)
    position = (jnp.arange(count, dtype=widths.dtype) << bits) + shift.astype(widths.dtype)
    indices = jnp.searchsorted(cuts, position, side="right")
    return Subset(indices, widths[indices].astype(q.dtype) / (1 << bits))


class ChainSummary(NamedTuple):
    r"""Moments and diagnostics of each chain, retaining states after rejection.

    For $B$ chains and $p$ real observables, `mean` and `variance` have
    shape `(B,2,p)` and `move_rate` has shape `(B,2)`. The middle axis
    distinguishes the two consecutive measurement blocks. `finite` has
    shape `(B,)`, and `final_state` has the same shape as the input.
    For replica exchange, `move_rate` also has a trailing axis for
    the individual replica and swap rates.
    """

    mean: Array
    variance: Array
    move_rate: Array
    finite: Array
    final_state: Array


def _local_move(key, current, trial, log_delta, correction, *, tempered=False):
    """Check trial weights before selecting a state together with its cached data."""
    x, _, _ = current
    y, weights, moments = trial
    proposed = weights[0] if tempered else weights
    if jnp.ndim(correction) or jnp.iscomplexobj(correction):
        raise ValueError("Expected a real scalar logarithmic proposal correction.")
    reject = jnp.isneginf(correction) | jnp.isneginf(proposed)
    ok = (jnp.isfinite(proposed) | jnp.isneginf(proposed)) & (
        jnp.isfinite(correction) | jnp.isneginf(correction)
    ) & (reject | jnp.all(jnp.isfinite(moments)))
    if tempered:
        ok &= jnp.isfinite(weights).all() & jnp.isfinite(log_delta)
    ratio = jnp.where(ok & ~reject, log_delta + correction, -jnp.inf)
    state, accepted = metropolis_step(current, trial, ratio, jnp.log(jax.random.uniform(key)))
    return state, ok, accepted & jnp.any(x != y)


def _summary(initial, advance, burn, half, observe, rates):
    r"""Measure the updated state, including every rejection, with Welford's recurrence."""
    state = jax.lax.fori_loop(0, burn, lambda i, s: advance(s)[0], initial)

    def block(state, _):
        def accumulate(i, carry):
            previous, mean, m2, accepted = carry
            updated, changed = advance(previous)
            obs = observe(updated)
            delta = obs - mean
            mean = mean + delta / (i + 1)
            return updated, mean, m2 + delta * (obs - mean), accepted + changed

        zero = jnp.zeros_like(observe(state))
        last, avg, m2, moved = jax.lax.fori_loop(
            0, half, accumulate, (state, zero, zero, rates))
        return last, (avg, m2 / (half - 1), moved / half)

    final, (mean, variance, rate) = jax.lax.scan(block, state, None, length=2)
    return ChainSummary(mean, variance, rate, final[3], final[0])


@partial(jax.jit, static_argnames=("evaluate", "propose", "burn", "half"))
def metropolis(
    key: Array,
    initial: Array,
    evaluate: Callable[[Array], tuple[Array, Array]],
    propose: Callable[[Array, Array], tuple[Array, Array]],
    *,
    burn: int,
    half: int,
) -> ChainSummary:
    r"""Estimate expectations under a positive weight $w$ by Metropolis–Hastings.

    Parameters
    ----------
    key : Array
        Random key split independently among chains.
    initial : Array
        Batched configurations, with one chain on each leading index.
    evaluate, propose : callable
        For one configuration, `evaluate(x)` returns a log weight and
        a real vector of observables. Each initial weight must be positive
        and finite. The call `propose(key, x)` returns the
        proposed configuration $y$ and $\log q(x|y)-\log q(y|x)$. For a
        mixture of kernels, condition this ratio on the chosen kernel and
        use mixing probabilities independent of $x$. A proposal of zero
        weight or without a reverse transition has a log weight or log
        ratio of $-\infty$ and is rejected.
    burn, half : int
        Discard `burn` steps, then record two blocks of `half` steps each.
        Both counts are static. Require `burn >= 0` and `half >= 2`.

    Returns
    -------
    ChainSummary
        Block means and sample variances with divisor `half-1`, fractions of steps that
        changed the configuration, finiteness flags and final states.
        Each step contributes a measurement, including null proposals and
        rejections. Check `finite` before using the results.
    """
    if initial.ndim < 1 or initial.shape[0] == 0:
        raise ValueError("Supply at least one initial configuration.")
    if burn < 0 or half < 2:
        raise ValueError("Use a nonnegative burn-in and at least two draws per half.")

    def one(start, rng):
        w0, obs0 = evaluate(start)
        if jnp.ndim(w0) or jnp.iscomplexobj(w0) or jnp.ndim(obs0) != 1 or jnp.iscomplexobj(obs0):
            raise ValueError("Expected a real scalar log weight and a real observable vector.")
        obs0 = jnp.asarray(obs0, dtype=jnp.result_type(obs0, 1.0))
        state = start, w0, obs0, jnp.isfinite(w0) & jnp.all(jnp.isfinite(obs0)), rng

        def advance(state):
            x, log_w, obs, finite, rng = state
            rng, kp, ka = jax.random.split(rng, 3)
            y, correction = propose(kp, x)
            log_y, obs_y = evaluate(y)
            updated, ok, moved = _local_move(
                ka, (x, log_w, obs), (y, log_y, obs_y), log_y - log_w, correction,
            )
            return (*updated, finite & ok, rng), moved

        return _summary(state, advance, burn, half, lambda s: s[2], 0)

    return jax.vmap(one)(initial, jax.random.split(key, initial.shape[0]))


@partial(jax.jit, static_argnames=("evaluate", "propose", "reference", "burn", "half"))
def replica_exchange(
    key: Array,
    initial: Array,
    evaluate: Callable[[Array], tuple[Array, Array]],
    propose: Callable[[Array, Array], tuple[Array, Array]],
    reference: Callable[[Array], Array],
    exponents: Array,
    *,
    burn: int,
    half: int,
) -> ChainSummary:
    r"""Metropolis sampling with exchange between a target and auxiliary measures.

    The leading axes of `initial` are independent chains and $r\ge2$
    replicas. The first replica has the target weight $w$ of `evaluate`.
    The remaining $r-1$ replicas have weights $w^\lambda g^{1-\lambda}$
    for $\lambda$ in `exponents`, where `reference(x)` returns $\log g(x)$.
    Require finite log weights on the common state space. Exponents are
    usually decreasing from just below one to zero. A power of a
    variational thermal weight generally differs from changing its
    physical temperature.

    Use `evaluate` and `propose` as in `metropolis`. Each step performs one
    Metropolis update per replica, followed by swaps of adjacent replicas
    on even and then odd bonds. For $d=\log w-\log g$, the log acceptance
    ratio for exchanging $x_i,x_j$ is
    $(\lambda_i-\lambda_j)(d(x_j)-d(x_i))$. The stored weights suffice,
    including when `evaluate` is expensive. Each operation preserves
    the product of the replica measures.

    Only the first replica contributes to `mean` and `variance`. The first
    $r$ entries of the last axis of `move_rate` give the local move rates.
    The other $r-1$ give swap acceptance rates in order of increasing bond
    index. Estimate errors across independent chains, never across the
    coupled replicas. Check `finite` on all chains.
    """
    powers = jnp.asarray(exponents)
    if (initial.ndim < 2 or not initial.shape[0] or powers.ndim != 1
            or not powers.size or initial.shape[1] != powers.size+1 or jnp.iscomplexobj(powers)):
        raise ValueError("Supply (chains,replicas,...) states and one real exponent per auxiliary replica.")
    if burn < 0 or half < 2:
        raise ValueError("Use a nonnegative burn-in and at least two draws per half.")
    n = initial.shape[1]
    lam = jnp.concatenate((jnp.ones(1, dtype=powers.dtype),powers))

    def values(x):
        w, obs = evaluate(x)
        g = reference(x)
        logs = jnp.stack((w, g))
        if logs.ndim != 1 or jnp.iscomplexobj(logs) or jnp.ndim(obs) != 1 or jnp.iscomplexobj(obs):
            raise ValueError("Expected real scalar log weights and a real observable vector.")
        return logs, jnp.asarray(obs, dtype=jnp.result_type(obs, 1.0))

    def local(x, logs, obs, power, rng):
        kp, ka = jax.random.split(rng)
        y, correction = propose(kp, x)
        new, obs_y = values(y)
        delta = new-logs
        change = power*delta[0] + (1-power)*delta[1]
        updated, ok, moved = _local_move(
            ka, (x, logs, obs), (y, new, obs_y), change, correction, tempered=True,
        )
        return *updated, ok, moved

    def one(start, rng):
        logs, obs = jax.vmap(values)(start)
        finite = jnp.isfinite(logs).all() & jnp.isfinite(obs).all() & jnp.isfinite(lam).all()

        def advance(state):
            x, energies, moments, ok, key = state
            key, move, swap = jax.random.split(key,3)
            x, energies, moments, good, moved = jax.vmap(local)(
                x, energies, moments, lam, jax.random.split(move,n))
            log_u = jnp.log(jax.random.uniform(swap,(n-1,)))
            d = energies[:,0]-energies[:,1]
            indices, swaps = jnp.arange(n), jnp.zeros(n-1,dtype=bool)
            for parity in range(min(n-1,2)):
                i = jnp.arange(parity,n-1,2)
                a, b = indices[i], indices[i+1]
                ratio = (lam[i]-lam[i+1])*(d[b]-d[a])
                ok &= jnp.isfinite(ratio).all()
                accept = log_u[i] < ratio
                swaps = swaps.at[i].set(accept)
                indices = indices.at[i].set(jnp.where(accept,b,a))
                indices = indices.at[i+1].set(jnp.where(accept,a,b))
            updated = x[indices], energies[indices], moments[indices], ok & good.all(), key
            return updated, jnp.concatenate((moved,swaps))

        return _summary((start,logs,obs,finite,rng),advance,burn,half,lambda s: s[2][0],
                        jnp.zeros(2*n-1,dtype=jnp.int32))

    return jax.vmap(one)(initial, jax.random.split(key,initial.shape[0]))


def merge_blocks(blocks: ChainSummary, half: int) -> ChainSummary:
    r"""Pool equal-length consecutive blocks of a chain in chronological order.

    The leaves of `blocks` have one additional leading axis, indexing
    successive calls to `metropolis` with the same `half`. Each call must
    start at the final state of its predecessor and use an independent
    key. Only the first call may include a burn-in period. The result is
    a two-half summary for the whole measurement period.
    """
    count, chains, halves, observables = blocks.mean.shape
    if halves != 2 or count < 1 or half < 2:
        raise ValueError("Each block must consist of two halves with at least two draws each.")

    def reshape(x):
        return np.swapaxes(x, 0, 1).reshape(chains, 2, count, observables)

    means = reshape(blocks.mean)
    average = means.mean(axis=2)
    within = (half - 1) * reshape(blocks.variance)
    between = half * (means - average[:, :, None, :]) ** 2
    variance = (within + between).sum(axis=2) / (count * half - 1)
    rates = np.swapaxes(blocks.move_rate, 0, 1).reshape(
        chains, 2, count, *blocks.move_rate.shape[3:]).mean(axis=2)
    return ChainSummary(average, variance, rates, blocks.finite.all(axis=0), blocks.final_state[-1])


class ChainEstimate(NamedTuple):
    r"""Statistics of independent, equal-length Markov chains.

    The error `se` uses the independent chain means. `half_shift` is the
    pooled second-half mean minus the pooled first-half mean. The largest
    contribution of one chain to the variance of chain means is
    `variance_share`. A value near one can indicate an isolated excursion
    that requires more sampling even when `rhat` is small.
    """

    mean: np.ndarray
    se: np.ndarray
    half_shift: np.ndarray
    rhat: np.ndarray
    variance_share: np.ndarray


def estimate_chains(blocks: np.ndarray) -> ChainEstimate:
    r"""Analyze equal-length block averages of shape `(chains, observables, blocks)`.

    Use an even number of at least four chronological blocks after burn-in.
    The chains are assumed independent. Linear combinations of observables
    should be formed within each block to preserve covariances.
    """
    a = np.asarray(blocks, dtype=np.float64)
    if a.ndim != 3 or len(a) < 2 or a.shape[-1] < 4 or a.shape[-1] % 2:
        raise ValueError("Provide two or more independent chains with an even number of blocks.")
    avg = a.mean(-1)
    mean = avg.mean(0)
    se = avg.std(0, ddof=1)/np.sqrt(len(a))
    dev = (avg - mean)**2
    share = dev.max(0)/np.maximum(dev.sum(0), np.finfo(float).tiny)
    half = a.shape[-1]//2
    halves = a.transpose(0, 2, 1).reshape(len(a), 2, half, a.shape[1])
    rhat = split_rhat(halves.mean(2), halves.var(2, ddof=1), half)
    shift = halves.mean((0, 2))
    return ChainEstimate(mean, se, shift[1] - shift[0], rhat, share)


class RatioEstimate(NamedTuple):
    r"""Ratio of pooled means and paired delete-one-chain replicates.

    `ratio` has the same fields as `estimate_chains`, with a jackknife
    error, the difference between the two half-ratios, the larger split
    diagnostic of numerator and denominator, and the maximum fractional
    contribution to the jackknife variance. The other fields retain the
    raw diagnostics and the replicate estimates for subsequent functions
    of several correlated observables.
    """

    ratio: ChainEstimate
    numerator: ChainEstimate
    denominator: ChainEstimate
    leave_out: np.ndarray


def ratio_chains(numerator: np.ndarray, denominator: np.ndarray) -> RatioEstimate:
    r"""Estimate ratios from weighted measurements on independent chains.

    Supply arrays of block averages with shapes `(chains, observables, blocks)`
    and `(chains, blocks)`. For reweighting, the inputs are the averages
    of $wA$ and $w$ in each block. Real weights can have either sign.
    An exact zero denominator gives a NaN for the corresponding ratio.
    Check whether the mean weight is resolved before interpreting an error
    bar. The jackknife cannot decide that by itself.
    """
    a = np.asarray(numerator,dtype=np.float64)
    w = np.asarray(denominator,dtype=np.float64)
    if a.ndim != 3 or w.shape != (a.shape[0],a.shape[-1]):
        raise ValueError("Supply all numerators and one matching denominator per block.")
    num, den = estimate_chains(a), estimate_chains(w[:,None,:])

    def divide(x,y):
        return x / np.where(y != 0,y,np.nan)

    def get(part):
        return divide(part[:,:-1],part[:,-1:])

    blocks = np.concatenate((a,w[:,None,:]),axis=1)
    half = get(blocks.reshape(len(a),-1,2,a.shape[-1]//2).mean((0,3)).T)
    chains = blocks.mean(-1)
    # Prefix and suffix sums avoid subtracting the largest chain from
    # the pooled result, e.g. when only one chain samples a rare event.
    zero = np.zeros_like(chains[:1])
    left = np.vstack((zero,chains[:-1].cumsum(axis=0)))
    right = np.vstack((chains[:0:-1].cumsum(axis=0)[::-1],zero))
    replicates = get(left+right)
    dev = (replicates-replicates.mean(0))**2
    share = dev.max(0)/np.maximum(dev.sum(0),np.finfo(float).tiny)
    ratio = ChainEstimate(divide(num.mean,den.mean), np.sqrt((len(a)-1)*dev.mean(0)),
                          half[1]-half[0], np.maximum(num.rhat,den.rhat),share)
    return RatioEstimate(ratio,num,den,replicates)


__all__ = ["ChainEstimate", "ChainSummary", "RatioEstimate", "Subset", "estimate_chains",
           "merge_blocks", "metropolis", "ratio_chains", "replica_exchange", "split_rhat",
           "systematic_subset"]
