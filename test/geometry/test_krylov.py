"""Properties of the matrix-free eigensolver `gaussianx.geometry.krylov.extremal_eigenpairs`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.geometry.krylov import extremal_eigenpairs


@pytest.mark.parametrize("which, wanted", [("SA", [-3, -1, -1]), ("LA", [60, 60, 55]), ("LM", [60, 60, 55])])
@pytest.mark.parametrize("complex_mat", [False, True], ids=["real", "complex"])
def test_extremal_eigenpairs_find_every_state_of_a_degenerate_level(which, wanted, complex_mat):
    """Orthonormal eigenvectors with the right multiplicities, on arrays of any shape, batched under `jit`."""
    with jax.enable_x64():
        rng = np.random.default_rng(5)
        shape, n = (12, 15), 180
        spectrum = np.concatenate(([-3.0, -1.0, -1.0, 55.0, 60.0, 60.0], rng.uniform(0.0, 50.0, n - 6)))

        def normal(*size):
            return rng.normal(size=size) + (1j * rng.normal(size=size) if complex_mat else 0.0)

        Q = np.linalg.qr(normal(2, n, n))[0]
        H = jnp.asarray((Q * spectrum) @ Q.conj().swapaxes(-1, -2))

        def matvec(H, v):
            return (H @ v.ravel()).reshape(shape)

        found = jax.jit(
            jax.vmap(lambda H, v: extremal_eigenpairs(lambda x: matvec(H, x), v, k=3, which=which, tol=1e-9))
        )(H, jnp.asarray(normal(2, 3, *shape))).checked()
        energies, states = found.value
        assert_allclose(energies, [wanted, wanted], atol=1e-11)
        flat = states.reshape(2, 3, n)
        assert_allclose(flat.conj() @ flat.mT, np.broadcast_to(np.eye(3), (2, 3, 3)), atol=1e-11)
        for matrix, values, vectors in zip(H, energies, flat, strict=True):
            assert float(jnp.max(jnp.linalg.norm(vectors @ matrix.T - values[:, None] * vectors, axis=1))) < 2e-9


def test_unfinished_ground_state_is_reported_and_continues_from_its_last_vector():
    """A run cut short says so and loses nothing: its vector completes the work in the remaining steps."""
    with jax.enable_x64():
        n = 300
        hopping = -jnp.eye(n, k=1) - jnp.eye(n, k=-1)
        exact = -2.0 * np.cos(np.pi / (n + 1))
        start = jnp.ones(n).at[0].set(2.0)

        def solve(v, max_steps):
            return extremal_eigenpairs(lambda x: hopping @ x, v, tol=1e-9, max_steps=max_steps)

        whole = solve(start, 2000).checked()
        assert_allclose(whole.value[0], exact, atol=1e-12)
        part = solve(start, whole.steps // 2)
        assert not part.converged and jnp.all(jnp.isfinite(part.value[1]))
        assert exact < part.value[0] < 0.0
        assert solve(part.value[1], 2000).checked().steps < whole.steps

        options = {"dense_threshold": 0, "max_steps": 20}
        with pytest.raises(RuntimeError, match="Not converged"):
            fock.ground_state(hopping, **options)
        assert jnp.isnan(jax.jit(lambda h: fock.ground_state(h, **options)[0])(hopping))
