import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from vargaussx.transformations.rotor import forward, inverse


def test_signed_lift():
    t = jnp.array([-jnp.pi, -1.2, 0.0, 1.2, jnp.pi])
    s = jnp.array([[-0.8], [0.0], [1.3]])
    y, log_jac = jax.jit(forward)(t, s)
    assert_allclose(y[1], t, atol=1e-14)
    reference = 2 * jnp.arctan2(jnp.exp(s) * jnp.sin(t / 2), jnp.cos(t / 2))
    assert_allclose(y, reference, atol=1e-14)
    for winding in (-2, 1):
        turn = winding * 2 * jnp.pi
        shifted, log_shifted = forward(t + turn, s)
        assert_allclose(shifted, y + turn, atol=1e-14)
        assert_allclose(log_shifted, log_jac, atol=1e-14)
        x, log_inv = inverse(shifted, s)
        assert_allclose(x, jnp.broadcast_to(t + turn, y.shape), atol=1e-14)
        assert_allclose(log_inv + log_jac, 0, atol=1e-14)


def test_derivatives_across_cut():
    t = jnp.array([-jnp.pi, 0.0, jnp.pi - 1e-7, jnp.pi, jnp.pi + 1e-7])
    s = -1.1
    y, log_jac = forward(t, s)
    grad = jax.grad(lambda x, scale: forward(x, scale)[0], argnums=(0, 1))
    dx, ds = jax.vmap(grad, in_axes=(0, None))(t, s)
    assert_allclose(dx, jnp.exp(log_jac), atol=1e-14)
    assert_allclose(ds, jnp.sin(y), atol=1e-14)
    # A periodic kinetic operator also probes curvature of the log amplitude.
    curvature = jax.grad(jax.grad(lambda x: inverse(x, s)[1] / 2))
    cuts = jnp.array([-jnp.pi, jnp.pi])
    assert_allclose(jax.vmap(curvature)(cuts), -jnp.expm1(2 * s) / 4, atol=1e-14)
