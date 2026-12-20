"""Compare a Gaussian ground state with the harmonic oscillator in physical x."""

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import minimizers, operator, vqs


def main():
    mass, omega = 2.0, 1.5  # Non-unit mω requires squeezing the initial vacuum.
    # x = X/√2, p = P/√2, so H = (mω² X² + P²/m)/4 in SDC quadratures.
    h_b = jnp.diag(jnp.array([mass * omega**2, 1 / mass]))
    H = operator.Harmonic(h_b)
    initial = vqs.BosonGaussian.vacuum(1)
    ground = minimizers.minimize(H, initial, "flow", dt=0.02, tol=1e-10, max_steps=1000)
    state = ground.checked().value

    x2 = (state.Gamma_b[0, 0] + state.Delta_R[0] ** 2) / 2
    exact = 1 / (2 * mass * omega)
    print(f"<x²>: Gaussian {x2:.10f}, analytic {exact:.10f}")
    np.testing.assert_allclose([x2, state.expect(H)], [exact, omega / 2], rtol=1e-9)


if __name__ == "__main__":
    with jax.enable_x64():
        main()
