"""Properties of `gaussianx.geometry.krylov.eigsh`, the adapter to SciPy's and CuPy's eigensolvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.geometry.krylov import eigsh


@pytest.mark.parametrize("which, first", [("SA", -3.0), ("LA", 60.0), ("LM", 60.0)])
@pytest.mark.parametrize("complex_mat", [False, True], ids=["real", "complex"])
def test_eigsh_returns_orthonormal_eigenvectors(which, first, complex_mat):
    """Also within a degenerate level, on arrays of any shape, and for `k` beyond SciPy's limit."""
    with jax.enable_x64():
        rng = np.random.default_rng(5)
        shape, n = (12, 15), 180
        spectrum = np.concatenate(([-3.0, -1.0, -1.0, 55.0, 60.0, 60.0], rng.uniform(0.0, 50.0, n - 6)))

        def normal(*size):
            return jnp.asarray(rng.normal(size=size) + (1j * rng.normal(size=size) if complex_mat else 0.0))

        Q = jnp.linalg.qr(normal(n, n))[0]
        H = (Q * spectrum) @ Q.conj().T
        for k in (3, n):
            found = eigsh(lambda v: (H @ v.ravel()).reshape(shape), normal(*shape), k=k, which=which, tol=1e-11).checked()
            energies, states = found.value
            assert_allclose(energies[0], first, atol=1e-11)
            flat = states.reshape(k, n)
            assert_allclose(flat.conj() @ flat.T, np.eye(k), atol=1e-11)
            assert_allclose(flat @ H.T, energies[:, None] * flat, atol=2e-9)


def test_level_of_energy_zero():
    """ARPACK removes such a level, for example the vacuum, from its start vector."""
    with jax.enable_x64():
        levels = jnp.arange(100.0)
        start = jnp.asarray(np.random.default_rng(0).normal(size=100))
        for which, sign in (("SA", 1.0), ("LA", -1.0)):
            found = eigsh(lambda x, sign=sign: sign * levels * x, start, k=3, which=which).checked()
            assert_allclose(found.value[0], sign * levels[:3], atol=1e-12)


def test_few_distinct_levels():
    """ARPACK can then stop with a residual above the tolerance, and the search continues from its vector."""
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        Q = jnp.linalg.qr(jnp.asarray(rng.normal(size=(200, 200))))[0]
        H = (Q * np.resize(1e5 * 0.5 ** np.arange(22), 200)) @ Q.T
        for start in jnp.asarray(rng.normal(size=(20, 200))):
            found = eigsh(jax.tree_util.Partial(jnp.dot, H), start, which="LA", ncv=20).checked()
            assert_allclose(found.value[0], 1e5, rtol=1e-13)


def test_products_that_are_not_finite_end_the_run():
    found = eigsh(lambda x: jnp.nan * x, jnp.ones(30))
    assert not found.converged and found.steps < 100


def test_unfinished_ground_state_is_reported():
    """A run cut short says so and returns a finite variational state; `fock.ground_state` raises."""
    with jax.enable_x64():
        n = 300
        hopping = -jnp.eye(n, k=1) - jnp.eye(n, k=-1)
        exact = -2.0 * np.cos(np.pi / (n + 1))
        start = jnp.ones(n).at[0].set(2.0)
        assert_allclose(eigsh(lambda x: hopping @ x, start).checked().value[0], exact, atol=1e-12)
        part = eigsh(lambda x: hopping @ x, start, max_steps=40)
        assert not part.converged and exact < part.value[0] < 0.0
        assert_allclose(jnp.linalg.norm(hopping @ part.value[1] - part.value[0] * part.value[1]), part.residual)
        with pytest.raises(RuntimeError, match="Not converged"):
            fock.ground_state(hopping, dense_threshold=0, max_steps=40)


def test_preconditioner_resolves_a_spectrum_over_many_decades():
    with jax.enable_x64():
        n = 400
        diagonal = jnp.logspace(-4, 4, n)
        u = jnp.full(n, 0.1 / np.sqrt(n))
        found = eigsh(
            lambda x: diagonal * x - u * (u @ x), jnp.ones(n), precondition=lambda r: r / diagonal, tol=1e-9, max_steps=200
        ).checked()
        assert_allclose(found.value[0], np.linalg.eigvalsh(np.diag(diagonal) - np.outer(u, u))[0], atol=1e-12)
