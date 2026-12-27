import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx import transformations


def test_displacement_conjugation():
    # Non-diagonal springs and rectangular phonon-to-matter matrices.
    K = jnp.array([[2.0, 0.4], [0.4, 1.0]])
    B = jnp.array([[0.2, -0.4, 0.1], [0.5, 0.1, -0.3]])
    lam = jnp.array([[0.5, -0.4, 0.2], [-0.2, 0.3, 0.2]])
    x = jnp.array([0.3, 0.5])
    n = jnp.array([1.0, 0.0, 2.0])
    y = x - 2 * lam @ n
    G, V = transformations.lang_firsov(K, B, lam)
    assert_allclose(V, V.T, atol=1e-14)
    assert_allclose(
        y @ K @ y / 4 + y @ B @ n, x @ K @ x / 4 + x @ G @ n + n @ V @ n / 2, atol=1e-13
    )
