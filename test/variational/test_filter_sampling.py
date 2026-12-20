"""Deterministic checks against full products and explicit MH decisions."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from gaussianx.driver.mcmc import metropolis_scan
from gaussianx.gaussian.fermions import fock_pair_table, paired_fock_return
from gaussianx.models.filter_sampling import filter_state, sample_chains, sample_filter


def test_fock_pair_table_all_occupations():
    with jax.enable_x64():
        dispersion = jnp.array([0.3, -0.7, 1.2, -0.7])
        pairing = jnp.array([0, 0.4j, 0, -0.4j])
        partners = jnp.array([0, 3, 2, 1])
        times = jnp.array([-1.3, 0, 0.6])
        modes, table = fock_pair_table(dispersion, pairing, partners, times)
        assert_array_equal(modes, [[1, 3], [0, 2]])
        occ = (jnp.arange(16)[:, None] >> jnp.arange(4)) & 1
        codes = occ[:, modes] @ jnp.array([1, 2])
        direct = paired_fock_return(occ, dispersion, pairing, partners, times)
        assert_allclose(
            table[jnp.arange(2), codes].prod(axis=1), direct, atol=1e-14, rtol=0
        )


def test_filter_every_attempt():
    # The second block starts with a zero factor. Flipping bit 2 restores it.
    table = np.array(
        [[[1, 1], [1, -1], [1, 1j], [1, -1j]], [[1, 0], [1, 1], [1, -1], [1, 1j]]]
    )
    kernels = np.array([[2, 1], [2, 1j]])
    energies = np.array([0.0, 2.0])
    beta, cutoff = 0.5, 2.0
    starts = np.array([[0, 0], [2, 0]])
    indices = np.array([0, 1])
    moves = np.array([[4, 2, 0, 5, 5, 4, 3, 1], [5, 4, 2, 1, 0, 3, 2, 5]])
    log_u = np.array([[-2, -2, -2, -0.6, -2, -2, -2, -2], [-1] * 8])
    series, errors = sample_chains(
        table, kernels, energies, starts, indices, moves, log_u, beta, cutoff
    )
    assert_array_equal(errors, [0, 0])

    def direct(codes, index):
        signal = kernels[index] * table[0, codes[0]] * table[1, codes[1]]
        return signal, signal.real.sum()

    for k, (codes, index) in enumerate(zip(starts, indices, strict=True)):
        state = filter_state(table, kernels, codes, index)
        for t, move in enumerate(moves[k]):
            trial, j = codes.copy(), index
            if move < 4:
                trial[move // 2] ^= 1 << (move % 2)
            else:
                j += -1 if move == 4 else 1
            valid = 0 <= j < len(energies)
            j = np.clip(j, 0, len(energies) - 1)
            _, mass = direct(trial, j)
            ratio = (
                mass
                / direct(codes, index)[1]
                * np.exp(beta * (energies[index] - energies[j]))
            )
            accept = valid and mass >= cutoff and np.exp(log_u[k, t]) < ratio
            if accept:
                codes, index = trial, j
            state, obs = sample_filter(
                table,
                kernels,
                energies,
                state,
                moves[k, t : t + 1],
                log_u[k, t : t + 1],
                beta,
                cutoff,
            )
            expected = (sum(c.bit_count() for c in codes), index, accept, mass)
            for single, batch, value in zip(obs, series, expected, strict=True):
                assert_array_equal(single, [value])
                assert_array_equal(batch[k, t], value)
            for actual, value in zip(
                state, (codes, index, *direct(codes, index)), strict=True
            ):
                assert_array_equal(actual, value)


def test_metropolis_asymmetric_batched_cache():
    def state(x):
        return x, jnp.stack([x, 1 - x, x + 2], axis=-1)

    def propose(current, log_u):
        x, _ = current
        y = 1 - x
        # Target weights (1, 2), flip probabilities (0.8, 0.2).
        log_ratio = (y - x) * jnp.log(2.0) + (x - y) * jnp.log(4.0)
        return state(y), log_ratio, log_u, y

    last, (history, accepted, trials) = metropolis_scan(
        state(jnp.array([0, 1])),
        jnp.log(jnp.array([[0.7, 0.8], [0.3, 0.6]])),
        propose=propose,
        measure=lambda s, a, y: (s, a, y),
    )
    assert_array_equal(accepted, [[False, True], [True, False]])
    assert_array_equal(trials, [[1, 0], [1, 1]])
    expected = state(jnp.array([[0, 0], [1, 0]]))
    for trace, final, values in zip(history, last, expected, strict=True):
        assert_array_equal(trace, values)
        assert_array_equal(final, values[-1])
