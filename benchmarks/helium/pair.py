"""One fixed helium-4 pair at the Lennard–Jones minimum; Å and meV."""

import jax
import jax.numpy as jnp
import numpy as np

from vargaussx.models.helium import (
    lennard_jones,
    mcmillan_log_psi,
    minimum_image_distances,
)


def main():
    box, b, sigma, epsilon = 10.0, 2.5, 2.556, 0.85
    kinetic = 0.52218007  # ħ²/(2 m₄), meV Å²
    r = 2 ** (1 / 6) * sigma
    x = jnp.array([[0.0, 0, 0], [box - r, 0, 0]])

    def log_psi(y):
        return mcmillan_log_psi(minimum_image_distances(y, box), b)

    grad = jax.grad(log_psi)(x)
    lap = jnp.trace(jax.hessian(log_psi)(x).reshape(6, 6))
    v = lennard_jones(minimum_image_distances(x, box), epsilon, sigma)
    local = v - kinetic * (lap + jnp.sum(grad**2))
    q = (b / r) ** 5
    exact = -epsilon - 2 * kinetic * (25 * q**2 - 20 * q) / r**2
    np.testing.assert_allclose(local, exact, atol=1e-12, rtol=0)
    print(f"r = {r:.8f} Å, V = {v:.8f} meV, E_local = {local:.8f} meV")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
