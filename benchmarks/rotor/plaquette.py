"""One-plaquette variational energy by periodic quadrature, in lattice units."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx.transformations.rotor import inverse


def amplitude(theta, s):
    _, log_density = inverse(theta, s)  # Relative to normalized Haar measure.
    return jnp.exp(log_density / 2)


def quadrature(s, g2, n=256):
    theta = 2 * jnp.pi * jnp.arange(n) / n - jnp.pi
    psi, derivative = jax.vmap(jax.value_and_grad(amplitude), (0, None))(theta, s)
    norm = jnp.mean(psi**2)
    electric = 2 * g2 * jnp.mean(derivative**2)
    magnetic = jnp.mean((1 - jnp.cos(theta)) * psi**2) / g2
    return norm, electric, magnetic


def main():
    g2 = 0.5
    print(f"g² = {g2} (lattice units)")
    print("             s        norm    electric    magnetic       total")
    for s in (0.0, -jnp.log(3.0), jnp.log(3.0)):
        norm, electric, magnetic = quadrature(s, g2)
        control = (1.0, g2 * jnp.sinh(s) ** 2 / 4, (1 + jnp.tanh(s / 2)) / g2)
        assert_allclose((norm, electric, magnetic), control, atol=1e-12, rtol=0)
        print(
            f"{s:14.6f}{norm:12.6f}{electric:12.6f}{magnetic:12.6f}{electric + magnetic:12.6f}"
        )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
