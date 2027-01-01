"""Amplitudes after moves of fermions against new determinants and Pfaffians (needs the extra `vmc`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.gaussian import low_rank
from gaussianx.gaussian.pfaffian import pf

pytest.importorskip("lrux")


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_moves_agree_with_new_amplitudes(k, paired, dtype):
    rng = np.random.default_rng(k)
    modes, n = 20, 10
    table = jnp.asarray(rng.standard_normal((modes, modes if paired else n)), dtype)
    if dtype is complex:
        table = table + 1j * rng.standard_normal(table.shape)
    if paired:
        table = table - table.T

    def amplitude(occ):
        rows = table[jnp.sort(occ)]
        return pf(rows[:, jnp.sort(occ)]) if paired else jnp.linalg.det(rows)

    state = low_rank.occupy(table, jnp.asarray(rng.permutation(modes)[:n]), paired=paired)
    assert_allclose(state.amplitude, amplitude(state.occ), rtol=1e-11)
    hop = jax.jit(low_rank.hop, static_argnames="update")
    accepted = 0
    while accepted < 10:
        slots = rng.permutation(n)[:k]
        empty = rng.permutation(np.setdiff1d(np.arange(modes), state.occ))[:k]
        ratio = hop(table, state, slots, empty)
        again, new = hop(table, state, slots, empty, update=True)
        assert_allclose([ratio, again], amplitude(new.occ) / amplitude(state.occ), rtol=1e-10, atol=1e-10)
        if rng.random() < abs(ratio) ** 2:  # as in a Markov chain, which avoids nearly singular matrices
            state, accepted = new, accepted + 1
    assert_allclose(state.amplitude, amplitude(state.occ), rtol=1e-10)
    assert low_rank.inverse_error(table, state) < 1e-10
