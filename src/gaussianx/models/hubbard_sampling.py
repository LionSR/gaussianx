r"""Canonical Monte Carlo for the imaginary-time Slater approximation.

At fixed total particle number, the basis in Eq. (13) of Cruz, Cirac and
Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313)) contains all
spin populations. A Fock configuration $x$ has weight
$w(x)=\exp[-2\int_0^{\beta/2} E_x(\tau)\,d\tau]$, computed by
`hubbard_thermal.imaginary_path`. The guide below modifies proposals only.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian.fermions import slater_norm_path
from ..observable.sampling import ChainSummary, metropolis, replica_exchange
from ..operator.hubbard import Hubbard
from . import hubbard_spinors
from .hubbard_thermal import Neighborhood, imaginary_path, slater_moments


def initial_occupations(
    signs: np.ndarray, particles: int, chains: int, seed: int,
) -> np.ndarray:
    r"""Fock seeds of shape `(chains, 2, n_sites)`, down spin first.

    Half the chains have a Néel background with randomly located holes or
    doublons. The other half choose a uniform subset of spin orbitals.
    """
    signs = np.asarray(signs)
    if signs.ndim != 1:
        raise ValueError("Expected one sublattice sign per site.")
    n = len(signs)
    if chains < 2 or chains % 2:
        raise ValueError("Choose an even number of chains, at least two.")
    if not 0 <= particles <= 2 * n or not np.all(np.abs(signs) == 1):
        raise ValueError("Invalid filling or sublattice signs.")
    rng = np.random.default_rng(seed)
    ranks = np.argsort(np.argsort(rng.random((chains, 2 * n)), axis=1), axis=1)
    occ = (ranks < particles).reshape(chains, 2, n)
    orientation = np.where(np.arange(chains // 2) % 2, 1, -1)[:, None]
    order = signs[None, :] * orientation
    sites = np.argsort(np.argsort(rng.random(order.shape), axis=1), axis=1)
    occ[: chains // 2] = np.where(
        (sites < abs(n - particles))[:, None, :],
        particles > n,
        np.stack([order == -1, order == 1], axis=1),
    )
    return occ.astype(np.int32)


def _move(x, neighbors, kind, u):
    r"""Symmetric spin flips, spin exchanges, site swaps and particle transfers."""
    n = x.shape[1]
    m = x[1] - x[0]
    single = m != 0

    def choose(mask, numbers):
        return jnp.argmax(jnp.where(mask, numbers, -1))

    a = choose(single, u[0])
    b = choose(~single, u[1])
    i = choose(m == 1, u[0])
    j = choose(m == -1, u[1])
    positions = jnp.arange(n)
    flip = jnp.where(positions == a, x[::-1], x)
    swap = jnp.where((positions == i) | (positions == j), x[::-1], x)
    swap = jnp.where((m[i] == 1) & (m[j] == -1), swap, x)
    shift = x[:, jnp.where(positions == a, b, jnp.where(positions == b, a, positions))]
    shift = jnp.where(single[a] & ~single[b], shift, x)

    # Every occupied-to-empty pair has the same reverse proposal probability
    # at fixed total count. For an empty or full system the move is null.
    flat = x.reshape(-1)
    src = choose(flat == 1, u.ravel())
    dst = choose(flat == 0, u.ravel())
    transfer = flat.at[src].set(flat[dst]).at[dst].set(flat[src]).reshape(x.shape)

    # Local transfer along an unoriented bond, at fixed spin.
    src = (u[0, 0] * (2 * n)).astype(jnp.int32)
    direction = (u[1, 0] * neighbors.shape[1]).astype(jnp.int32)
    dst = neighbors[src % n, direction] + (src // n) * n
    hop = flat.at[src].set(flat[dst]).at[dst].set(flat[src]).reshape(x.shape)
    return jnp.where(kind < 3, flip,
                     jnp.where(kind == 3, swap,
                               jnp.where(kind == 4, shift,
                                         jnp.where(kind < 7, transfer, hop))))


def _guide(x, exchange, penalty):
    m = x[1] - x[0]
    return -0.5 * (m @ exchange @ m) - penalty * jnp.dot(x[0], x[1])


def _pair_proposal(key, x, adjacency):
    r"""Create or annihilate a doublon and a hole on two distinct sites.

    Choose a spin channel and a direction of the reaction with equal
    probabilities. In the chosen channel, every eligible ordered pair has
    the same probability. The reverse reaction exchanges the same two
    orbitals. This accounts for the ratio of the two counts below.
    """
    k1, k2 = jax.random.split(key)
    create, up, local = jax.random.bernoulli(k1, 0.5, (3,))
    spin = up.astype(jnp.int32)
    valid = ~local | adjacency

    def candidates(y, creation):
        labels = jnp.where(creation, y[1 - spin] - y[spin], y[0] + y[1] - 1)
        return valid & (labels[:, None] == 1) & (labels[None, :] == -1)

    mask = candidates(x, create)
    scores = jax.random.uniform(k2, mask.shape)
    i, j = jnp.divmod(jnp.argmax(jnp.where(mask, scores, -1)), x.shape[1])
    y = x.at[spin, i].set(x[spin, j]).at[spin, j].set(x[spin, i])
    forward = mask.sum()
    backward = candidates(y, ~create).sum()
    correction = jnp.log(jnp.maximum(forward, 1)) - jnp.log(jnp.maximum(backward, 1))
    return jnp.where(forward > 0, y, x), jnp.where(forward > 0, correction, 0.0)


def _cluster_proposal(key, x, coupling):
    r"""Swendsen–Wang update of the Ising guide on singly occupied sites."""
    kb, kf = jax.random.split(key)
    m = x[1] - x[0]
    satisfied = coupling * m[:, None] * m[None, :] < 0
    active = jax.random.uniform(kb, coupling.shape) < -jnp.expm1(-2 * jnp.abs(coupling))
    edges = jnp.triu(satisfied & active, 1)
    edges = edges | edges.T
    n = m.size

    def propagate(pair):
        labels, _ = pair
        neighbors = jnp.min(jnp.where(edges, labels[None, :], n), axis=1)
        updated = jnp.minimum(labels, neighbors)
        return updated, jnp.any(updated != labels)

    roots, _ = jax.lax.while_loop(lambda p: p[1], propagate, (jnp.arange(n), True))
    flips = jax.random.bernoulli(kf, 0.5, (n,))[roots]
    y = jnp.where(flips, x[::-1], x)
    return y, _guide(x, coupling, 0.0) - _guide(y, coupling, 0.0)


def _staggered_flip(key, x, signs):
    r"""Flip one spin, first choosing the sign of its staggered moment."""
    ks, ki = jax.random.split(key)
    sign = jnp.where(jax.random.bernoulli(ks), 1, -1)
    moment = signs * (x[1] - x[0])
    mask = moment == sign
    i = jnp.argmax(jnp.where(mask, jax.random.uniform(ki, mask.shape), -1))
    y = x.at[:, i].set(x[::-1, i])
    forward, backward = mask.sum(), 1 + (moment == -sign).sum()
    correction = jnp.log(jnp.maximum(1, forward)) - jnp.log(backward)
    return jnp.where(forward > 0, y, x), jnp.where(forward > 0, correction, 0.0)


def _proposal(key, x, neighbors, exchange, penalty, moves):
    r"""A power of a reversible guide kernel, mixed with direct proposals."""
    def inner(k, pair):
        y, value = pair
        z = _move(y, neighbors, kinds[k], u[k])
        new_value = _guide(z, exchange, penalty)
        accept = log_u[k] < new_value - value
        return jnp.where(accept, z, y), jnp.where(accept, new_value, value)

    kg, kk, ku, ka = jax.random.split(key, 4)
    guided = jax.random.uniform(kg) < 0.75
    kinds = jax.random.randint(kk, (moves,), 0, 8)
    u = jax.random.uniform(ku, (moves, *x.shape))
    log_u = jnp.log(jax.random.uniform(ka, (moves,)))
    old = _guide(x, exchange, penalty)
    y, value = jax.lax.fori_loop(0, moves, inner, (x, old))
    direct = _move(x, neighbors, kinds[0], u[0])
    return jnp.where(guided, y, direct), jnp.where(guided, old - value, 0.0)


def _nothing(_):
    return ()


@partial(jax.jit, static_argnames=("burn", "half", "moves", "higher", "isotropic", "two_step",
                                  "pair_probability", "cluster_probability",
                                  "staggered_probability", "spin_bias", "extra_observe"))
def sample(
    key: Array, H: Hubbard, initial: Array, sites: Neighborhood,
    steps: Array, counts: Array, *, burn: int, half: int,
    exchange: float, penalty: float, moves: int = 6, higher: bool = False, isotropic: bool = False,
    pair_probability: float = 0.0, cluster_probability: float = 0.0,
    staggered_probability: float = 0.0, spin_bias: float = 0.0,
    extra_observe: Callable[[Array], Array] | None = None,
    spinors: Array | None = None,
    two_step: float = 0.0,
    exponents: Array | None = None,
    reference_scale: float = 1.0,
) -> ChainSummary:
    r"""Sample the canonical Slater trace with Metropolis–Hastings.

    With probability `pair_probability` attempt a directed conversion
    of opposite spins into a doublon and a hole, or its inverse. Half
    these attempts use only links with nonzero hopping. With probability
    `cluster_probability` use a Swendsen–Wang spin update of the Ising
    guide on singly occupied sites. With probability `staggered_probability`
    choose either sign of the staggered moment, then flip a uniformly
    chosen spin of that sign. Correct the proposal by the ratio of
    eligible site counts. Of the remaining proposals, $1/4$ are direct
    symmetric moves. Otherwise make
    `moves` Metropolis updates for the log guide
    $g=-\frac12 K\sum_{ij}|t_{ij}|^2m_i m_j-\lambda\sum_i n_{i\downarrow}n_{i\uparrow}$
    with `exchange` $K$ and `penalty` $\lambda$. Its transition kernel
    and all powers are reversible for $\exp(g)$, giving log acceptance
    $\min(0,\log w(y)-\log w(x)+g(x)-g(y))$ for the outer update.
    Thus the guide need not approximate the thermal state accurately.

    `initial` has shape `(chains,2,n_sites)`, `steps` and `counts` are the
    substeps for a single interval from $0$ to $\beta/2$. Discard `burn`
    proposals, then keep two consecutive blocks of `half` proposals each.
    The mean and sample variance have shape `(chains,2,n_observables)`.
    The variance uses divisor `half-1`. Estimate errors across independent
    chains, since successive observations can be correlated.
    The flags `higher` and `isotropic` have the meaning in `slater_moments`.
    Observables follow `slater_moments`, the optional real vector
    `extra_observe(P)` of the final spin projectors, then total energy, log weight,
    initial Fock doublon count and squared spin imbalance. The move rate
    excludes null proposals. Check `finite` before interpreting the result.

    With `spin_bias` $b\ne 0$, sample from $w(x)\exp(b\,I_x)$ where
    $I_x$ indicates unequal spin populations. Every observable above is
    then multiplied by $a_x=\exp(-b\,I_x)$. Four extra entries give
    $a_x$ and the unweighted initial doublon count, squared imbalance and
    original log weight. Divide each pooled weighted moment by the pooled
    mean of $a_x$ to recover the target expectation.

    With `spinors` of shape `(n_sites, 2)`, the two occupation bits refer
    to the local orthonormal basis $\chi_i,\chi_i^\perp$. Supply unit
    spinors. Evolve the full spin-orbital projector. The guide exchange
    on each link is multiplied by the dot product of the two axes,
    $2|\chi_i^\dagger\chi_j|^2-1$. An imbalance now refers to the basis
    labels. The observable block before `extra_observe` consists of the
    rotation-averaged bonds, single occupancy, rotation-averaged peak,
    squared projector defect and squared particle-number error. The same
    four auxiliary entries beginning with total energy follow. Use
    `higher=False` for this resolution.

    Set `two_step` to $\kappa$ to replace $W_{ij}=|t_{ij}|^2$ in the
    proposal guide by $W_{ij}-\kappa(W^2)_{ij}$ for $i\ne j$, before the
    spin-axis factor. This allows alignment between sites on the same
    sublattice even when perpendicular axes remove the nearest-neighbour
    term. The target weights are independent of this choice.

    With `exponents`, supply `initial` of shape `(chains,replicas,2,n_sites)`
    and use `observable.sampling.replica_exchange`. The reference
    log weight is the proposal guide with `exchange` multiplied by
    `reference_scale`, keeping the charge penalty fixed. Only the first
    replica is measured. As before, undo any explicit `spin_bias`.
    """
    if initial.ndim != (3 if exponents is None else 4) or initial.shape[-2:] != (2, H.hopping.shape[0]):
        raise ValueError("Expected chains of (2, n_sites) occupations, with a replica axis if tempering.")
    # The spin difference n_up - n_down must be signed even for bit or byte inputs.
    initial = initial.astype(jnp.int32)
    if moves < 1:
        raise ValueError("Use at least one update per guided proposal.")
    probabilities = (pair_probability, cluster_probability, staggered_probability)
    if min(probabilities) < 0 or sum(probabilities) >= 1:
        raise ValueError("The mixture must leave a positive probability of direct moves.")
    weights = H.hopping.real**2 + H.hopping.imag**2
    if two_step:
        paths = weights @ weights
        weights = weights - two_step * (paths - jnp.diag(jnp.diag(paths)))
    coupling = exchange * weights
    if spinors is not None:
        if higher or spinors.shape != (H.hopping.shape[0], 2):
            raise ValueError("Supply one two-component spinor per site and set higher=False.")
        spinors = jnp.asarray(spinors, dtype=jnp.result_type(H.hopping, spinors))
        overlap = spinors.conj() @ spinors.T
        coupling *= 2 * (overlap.real**2 + overlap.imag**2) - 1

    def evaluate(x):
        if spinors is None:
            P0 = jax.vmap(jnp.diag)(x.astype(H.hopping.dtype))
            (P, log_w), _ = imaginary_path(H, P0, steps, counts=counts, observe=_nothing)
            moments = slater_moments(P, sites, higher=higher, isotropic=isotropic)
            energy, _ = H.projector_energy_and_field(P)
        else:
            P0 = hubbard_spinors.seed_projector(x, spinors)
            (P, log_w), _ = slater_norm_path(
                lambda p: hubbard_spinors.energy_and_field(H, p), P0, steps, counts=counts
            )
            terms = hubbard_spinors.slater_moments(H, P, sites, x.sum())
            moments = jnp.concatenate((terms[:-3], terms[-2:]))
            energy = terms[-3]
        if extra_observe is not None:
            moments = jnp.concatenate((moments, extra_observe(P)))
        aux = jnp.array([energy, log_w, x[0] @ x[1], jnp.sum(x[1] - x[0]) ** 2])
        observables = jnp.concatenate((moments, aux))
        if spin_bias:
            shift = spin_bias * (aux[-1] > 0)
            weight = jnp.exp(-shift)
            extra = jnp.stack((weight, aux[-2], aux[-1], log_w))
            return log_w + shift, jnp.concatenate((weight * observables, extra))
        return log_w, observables

    def propose(key, x):
        if not any(probabilities):
            return _proposal(key, x, sites.diamonds, coupling, penalty, moves)
        key, draw, pair = jax.random.split(key, 3)
        u = jax.random.uniform(draw)
        if staggered_probability:
            pair, flip = jax.random.split(pair)
        if cluster_probability:
            pair, cluster = jax.random.split(pair)
        y, correction = _proposal(key, x, sites.diamonds, coupling, penalty, moves)
        if pair_probability:
            use_pair = u < pair_probability
            z, ratio = _pair_proposal(pair, x, H.hopping != 0)
            y, correction = jnp.where(use_pair, z, y), jnp.where(use_pair, ratio, correction)
        if cluster_probability:
            use_cluster = u >= 1 - cluster_probability
            z, ratio = _cluster_proposal(cluster, x, coupling)
            y, correction = jnp.where(use_cluster, z, y), jnp.where(use_cluster, ratio, correction)
        if staggered_probability:
            use_flip = (u >= pair_probability) & (u < pair_probability + staggered_probability)
            z, ratio = _staggered_flip(flip, x, sites.signs)
            y, correction = jnp.where(use_flip, z, y), jnp.where(use_flip, ratio, correction)
        return y, correction

    if exponents is None:
        return metropolis(key, initial, evaluate, propose, burn=burn, half=half)

    def reference(x):
        return _guide(x, reference_scale * coupling, penalty)

    return replica_exchange(key, initial, evaluate, propose, reference, exponents, burn=burn, half=half)


__all__ = ["initial_occupations", "sample"]
