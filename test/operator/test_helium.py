import jax
import jax.numpy as jnp
import numpy as np

from vargaussx.models.helium import (
    lennard_jones,
    mcmillan_log_psi,
    minimum_image_distances,
)


def test_unordered_pairs_and_batch_axes():
    box = jnp.array([10.0, 12.0, 16.0])
    x = jnp.array([[0.0, 0, 0], [7, 0, 0], [0, 8, 0]])
    batch = jnp.stack([x, x.at[1, 0].set(1.0)])
    r = jax.jit(minimum_image_distances)(batch, box)
    expected = np.array([[3, 4, 5], [1, 4, np.sqrt(17)]])
    np.testing.assert_allclose(r, expected, rtol=1e-12)
    log_psi = -np.sum((2.5 / expected) ** 5, axis=-1)
    np.testing.assert_allclose(mcmillan_log_psi(r, 2.5), log_psi, rtol=1e-12)
    s = 2.556 / expected
    energy = 4 * 0.85 * np.sum(s**12 - s**6, axis=-1)
    np.testing.assert_allclose(lennard_jones(r, 0.85, 2.556), energy, rtol=1e-12)

    empty = minimum_image_distances(x[:1], box)
    assert empty.shape == (0,)
    assert mcmillan_log_psi(empty, 2.5) == lennard_jones(empty, 0.85, 2.556) == 0


def test_periodicity_translation_and_exchange():
    x = jnp.array([[0.0, 1, 2], [3, 0, 1], [1, 9, 0]])
    images = jnp.array([[2, 0, -1], [0, 3, 1], [-1, 0, 0]])
    r = minimum_image_distances(x, 10.0)
    for y in (x + 10 * images, x + jnp.array([2.5, 1, -3]), x[::-1]):
        d = minimum_image_distances(y, 10.0)
        np.testing.assert_allclose(np.sort(d), np.sort(r), rtol=1e-12)
        np.testing.assert_allclose(mcmillan_log_psi(d, 2.5), mcmillan_log_psi(r, 2.5))
        np.testing.assert_allclose(lennard_jones(d, 1, 2), lennard_jones(r, 1, 2))


def test_lennard_jones_zero_minimum_and_slope():
    epsilon, sigma = 0.85, 2.556

    def potential(r):
        return lennard_jones(jnp.array([r]), epsilon, sigma)

    r_min = 2 ** (1 / 6) * sigma
    assert potential(sigma) == 0
    np.testing.assert_allclose(potential(r_min), -epsilon, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(potential)(r_min), 0, atol=1e-12)
    np.testing.assert_allclose(jax.grad(potential)(sigma), -24 * epsilon / sigma)


def test_wrapped_pair_gradient_and_3d_laplacian():
    # First particle relative to the second: (-1.2, -1.6, 0) after wrapping.
    x = jnp.array([[0.0, 0, 0], [1.2, 1.6, 10]])
    b, r = 2.5, 2.0

    def log_psi(y):
        return mcmillan_log_psi(minimum_image_distances(y, 10.0), b)

    q = (b / r) ** 5
    g = 5 * q / r * np.array([-0.6, -0.8, 0])
    np.testing.assert_allclose(jax.grad(log_psi)(x), [g, -g], atol=1e-12)
    # Both particles contribute u'' + 2u'/r.
    lap = jnp.trace(jax.hessian(log_psi)(x).reshape(6, 6))
    np.testing.assert_allclose(lap, -40 * q / r**2, rtol=1e-12)
