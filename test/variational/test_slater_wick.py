"""Higher Slater moments at orthogonality and through rank changes."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx.gaussian import pfaffian, transition


def _augmented(a, b, i, j):
    return np.linalg.det(np.block([
        [a.conj().T @ b, a[j].conj().T],
        [-b[i], np.zeros((len(i), len(j)))],
    ]))


def _frames(rng, dtype):
    def unitary(m):
        return np.linalg.qr(rng.normal(size=(m,m)) + 1j*rng.normal(size=(m,m)))[0]

    # Eight occupied orbitals, exact nullities from zero to eight, plus
    # a well-resolved but ill-conditioned pair and a change of orientation.
    a = unitary(16)
    s = np.stack([np.arange(8) >= i for i in range(9)] + [
        np.array([.008, .07, .4, .5, .61, .71, .8, .91])
    ])
    b = a[:, :8]*s[:, None] + a[:, 8:]*np.sqrt(1-s[:, None]**2)
    return (a[:, :8] @ unitary(8)).astype(dtype), (b @ unitary(8)).astype(dtype)


@pytest.mark.parametrize("x64", [True, False])
def test_arbitrary_minors_at_all_nullities(x64):
    rng = np.random.default_rng(202612)
    a, b = _frames(rng, np.complex128 if x64 else np.complex64)
    with jax.enable_x64(x64):
        ii = rng.permutation(16)[:6]
        jj = rng.permutation(16)[:6]

        def wick(x):
            return jnp.stack((1., x[3, 5], pfaffian.det_smooth(x[ii[:, None], jj])))

        tr = transition.slater_transition(jnp.asarray(a), jnp.asarray(b.reshape(2, 5, 16, 8)))
        values = jax.jit(lambda tr: transition.slater_wick(tr, wick))(tr)
        ref = [[np.linalg.det(a.conj().T @ y), _augmented(a, y, [3], [5]),
                _augmented(a, y, ii, jj)] for y in b]
        assert values.shape == (2, 5, 3)
        assert values.dtype == b.dtype
        assert_allclose(values.reshape(-1, 3), ref, atol=8e-13 if x64 else 2e-5)


def test_tangents_when_the_minor_is_nonzero_but_the_overlap_vanishes():
    with jax.enable_x64():
        a = jnp.eye(10, 5)
        b = jnp.stack([a, a.at[:, :4].set(jnp.eye(10)[:, 5:9]), jnp.eye(10)[:, 5:]])
        rng = np.random.default_rng(4)
        delta = rng.normal(size=b.shape)

        def evaluate(b):
            tr = transition.slater_transition(a, b)
            return transition.slater_wick(tr, lambda x: pfaffian.det_smooth(x[5:9, :4]))

        def reference(b):
            return np.array([_augmented(np.asarray(a), x, np.arange(5, 9), np.arange(4))
                             for x in b])

        f, df = jax.jit(lambda x, dx: jax.jvp(evaluate, (x,), (dx,)))(b, delta)
        assert_allclose(f, [0., 1., 0.], atol=2e-12)
        h = 1e-6
        expected = (reference(b+h*delta)-reference(b-h*delta))/(2*h)
        assert_allclose(df, expected, atol=1e-8)
        reverse = jax.jit(jax.grad(lambda x: evaluate(x).sum()))(b)
        assert_allclose((reverse*delta).sum(axis=(1, 2)), expected, atol=1e-8)
        empty = transition.slater_transition(a[:, :0], a[:, :0])
        assert_allclose(transition.slater_wick(empty, lambda x: 1 + x[0, 0]), 1.)
