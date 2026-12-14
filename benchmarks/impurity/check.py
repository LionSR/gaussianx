"""Independent checks of parity dynamics and the sharp-cutoff map."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from flowngs.gaussian import bosons
from flowngs.models import impurity as sb

jax.config.update("jax_enable_x64", True)


def check():
    n = 5
    k, g = sb.ohmic(n, 0.6)
    vacuum = (jnp.zeros(2 * n), jnp.eye(2 * n))
    for coupling, gap in [(0 * g, 0.4), (g, 0.0)]:
        y, _ = sb.stationary(k, coupling, gap, 0 * k)
        E, mx, r, sx = sb.observables(y, k, coupling, gap)
        assert_allclose(E, -gap / 2 - jnp.sum(coupling**2 / k) / 4)
        assert_allclose(mx, jnp.exp(-jnp.sum((coupling / k) ** 2) / 2))
        assert_allclose(r, 0.0)
        assert_allclose(sx, 0.0, atol=1e-14)
    t = 2.3
    d, G = sb.rotating_step(vacuum, k, g, 0.0, 0.0, t)
    lab = sb.lab_mean(d, k, t)
    assert_allclose(
        lab, jnp.concatenate((g / k * (1 - jnp.cos(k * t)), g / k * jnp.sin(k * t)))
    )
    assert_allclose(G, vacuum[1])
    assert_allclose(
        sb.observables((lab, G), k, g, 0.0)[1],
        jnp.exp(-jnp.sum((g / k) ** 2 * (1 - jnp.cos(k * t)))),
    )

    # Nonstationary, squeezed, nonzero momentum. Undo the rotation
    # including both covariance axes and differentiate at zero step.
    gap = 0.3
    (d, G), _ = sb.stationary(k, g, gap, 0 * k)
    assert G[0, 1] > 0
    y = d + 0.12, G
    eye = jnp.eye(n)
    sigma = jnp.block([[0 * eye, eye], [-eye, 0 * eye]])
    h, H = sb.fields(y, k, g, gap)

    def step(dt):
        a, B = sb.rotating_step(y, k, g, gap, 0.0, dt)
        U = jax.vmap(lambda v: sb.lab_mean(v, k, dt), in_axes=1, out_axes=1)(
            jnp.eye(2 * n)
        )
        return U @ a, U @ B @ U.T

    dd, dG = jax.jacfwd(step)(0.0)
    assert_allclose(dd, sigma @ h, atol=1e-12)
    assert_allclose(dG, bosons.real_time_rhs(G, H), atol=1e-12)
    vel = sb.imaginary_time_rhs(y, k, g, gap)
    assert jax.jvp(lambda z: sb.observables(z, k, g, gap)[0], (y,), (vel,))[1] < 0
    (k, g, gap), initial = sb.kondo(n, 0.0, 0.0)
    assert_allclose(sb.spin_density(initial[0], k, jnp.arange(6)), 0.0, atol=1e-14)
    a, _ = sb.rotating_step(initial, k, g, gap, 0.0, t)
    assert_allclose(sb.lab_mean(a, k, t), initial[0], atol=1e-14)
    print("analytic limits, real and imaginary tangents, and free Kondo sea passed")


if __name__ == "__main__":
    check()
