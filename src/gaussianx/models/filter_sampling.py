r"""Energy-filter sampling for factorized return amplitudes (Lu et al., Sec. V)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..driver.mcmc import metropolis_scan


class FilterState(NamedTuple):
    """Two-bit codes, energy grid index, phase-weighted product and its real sum."""

    codes: Array
    index: Array
    signal: Array
    mass: Array


@jax.jit
def filter_state(
    table: Array, kernels: Array, codes: Array, index: Array
) -> FilterState:
    r"""Build a single state from pair codes and $w_m e^{i E_j t_m}$ kernels."""
    product = jnp.prod(table[jnp.arange(len(table)), codes], axis=0)
    signal = kernels[index] * product
    return FilterState(codes, index, signal, signal.real.sum())


@jax.jit
def sample_filter(
    table: Array,
    kernels: Array,
    energies: Array,
    initial: FilterState,
    moves: Array,
    log_uniform: Array,
    beta: Array,
    cutoff: Array,
):
    r"""Sample $e^{-\beta E}D(E)$ from a symmetric stream of local moves.

    Inputs are for one chain; vmap over chains. Table shape is (B, 4, T),
    kernels (energies, T). Supply positive initial mass at least cutoff.
    Codes encode two occupations per block, low bit first. Moves 0 through
    2B-1 toggle one bit. Moves 2B, 2B+1 change energy index by -1, +1;
    reject at boundaries. With one kernel this is microcanonical sampling.
    Small/zero factors trigger direct reconstruction instead of division.
    Returns final state and time series of particle number, energy index,
    accepted flags, and proposed masses (including truncation artifacts).
    """
    n = 2 * len(table)
    # Precompute both flip directions per bit. A grid move only changes phase.
    labels = jnp.arange(4)[None, :] ^ jnp.array([[1], [2]])
    ratios = (
        table[:, labels, :]
        / jnp.where(jnp.abs(table[:, None]) > 1e-12, table[:, None], 1)
    ).reshape(n, 4, -1)
    unsafe = jnp.any(jnp.abs(table) <= 1e-12, axis=-1)
    if len(energies) > 1:
        steps = kernels[1:] / jnp.where(kernels[:-1] != 0, kernels[:-1], 1)

    def propose(state, inputs):
        move, log_u = inputs
        bit = jnp.minimum(move, n - 1)
        block = bit // 2
        old = state.codes[block]
        flip = move < n
        idx = state.index + jnp.where(flip, 0, jnp.where(move == n, -1, 1))
        valid = (idx >= 0) & (idx < len(energies))
        idx = jnp.clip(idx, 0, len(energies) - 1)
        codes = state.codes.at[block].set(old ^ jnp.where(flip, 1 << (bit % 2), 0))

        def update():
            if len(energies) == 1:
                return state.signal * ratios[bit, old]
            return jax.lax.cond(
                flip,
                lambda: state.signal * ratios[bit, old],
                lambda: (
                    state.signal
                    * jnp.where(
                        idx > state.index, steps[state.index], steps[idx].conj()
                    )
                ),
            )

        signal = jax.lax.cond(
            unsafe[block, old],
            lambda: filter_state(table, kernels, codes, idx).signal,
            update,
        )
        mass = signal.real.sum()
        allowed = valid & (mass > 0) & (mass >= cutoff)
        ratio = (
            jnp.log(jnp.where(allowed, mass, 1))
            - jnp.log(state.mass)
            - beta * (energies[idx] - energies[state.index])
        )
        return (
            FilterState(codes, idx, signal, mass),
            jnp.where(allowed, ratio, -jnp.inf),
            log_u,
            mass,
        )

    def measure(state, accepted, mass):
        return jax.lax.population_count(state.codes).sum(), state.index, accepted, mass

    return metropolis_scan(
        initial, (moves, log_uniform), propose=propose, measure=measure
    )


@jax.jit
def sample_chains(
    table, kernels, energies, codes, indices, moves, log_uniform, beta, cutoff
):
    r"""Run independent chains and return the time series and final cache errors.

    Chain axis first. Use map to preserve branching of the zero-factor fallback.
    For a fixed number of chains, pass new streams to reuse the compiled scan.
    """

    def run(inputs):
        start, idx, move, log_u = inputs
        state = filter_state(table, kernels, start, idx)
        last, obs = sample_filter(
            table, kernels, energies, state, move, log_u, beta, cutoff
        )
        direct = filter_state(table, kernels, last.codes, last.index)
        return obs, jnp.max(jnp.abs(direct.signal - last.signal))

    return jax.lax.map(run, (codes, indices, moves, log_uniform))
