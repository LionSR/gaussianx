"""One-mode nonlinear point transformation of a mixed thermal oscillator."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from flowngs import transformations, vqs


@jax.jit
def measure(nu, a, x, weights):
    reference = vqs.BosonGaussian(jnp.zeros(2), nu * jnp.eye(2))
    kernel = reference.position_kernel()

    def inverse(X):
        return jnp.atleast_1d(jnp.sinh(a * X) / a), jnp.log(jnp.cosh(a * X))

    def rho(X, Y):
        log = transformations.pullback_log_kernel(kernel.log_element, inverse, X, Y)
        return jnp.exp(log.real)  # centered, unsheared reference

    # P = −2i ∂_X. Kinetic energy needs one derivative of EACH leg.
    kinetic = jax.jacfwd(jax.jacfwd(rho, 0), 1)
    diagonal = weights * jax.vmap(rho)(x, x)
    K = jax.vmap(jax.vmap(rho, (None, 0)), (0, None))(x, x)
    potential = (x**2 + 0.1 * x**4) / 4
    return jnp.array(
        [
            diagonal.sum(),
            weights @ (K**2) @ weights,
            weights @ jax.vmap(kinetic)(x, x),
            diagonal @ potential,
            diagonal @ x**4 - 3 * (diagonal @ x**2) ** 2,
        ]
    )


def reference(nu, a):
    # Independent quadrature over the original Gaussian instead of physical X.
    u, w = hermgauss(96)
    z = np.sqrt(2 * nu) * u
    x = np.arcsinh(a * z) / a
    jac = np.hypot(1.0, a * z)
    slope = -z * jac / (2 * nu) + a * a * z / (2 * jac)
    kinetic = slope**2 + (nu - 1 / nu) * jac**2 / 4
    w = w / np.sqrt(np.pi)
    return np.array(
        [
            1.0,
            1 / nu,
            w @ kinetic,
            w @ ((x**2 + 0.1 * x**4) / 4),
            w @ x**4 - 3 * (w @ x**2) ** 2,
        ]
    )


def main():
    # hbar=m=omega=1; physical coordinate x=X/sqrt(2).
    nu, a = 1.5, 0.3
    for order in (128, 256):
        x, w = leggauss(order)
        values = measure(nu, a, 8 * x, 8 * w)
        np.testing.assert_allclose(values, reference(nu, a), atol=2e-10, rtol=0)
        print(
            f"{order}: trace, purity, kinetic, potential, fourth cumulant",
            np.asarray(values),
        )
    assert values[-1] < 0
    print(
        "Invariant entropy (nats):",
        vqs.BosonGaussian(jnp.zeros(2), nu * jnp.eye(2)).entropy(),
    )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
