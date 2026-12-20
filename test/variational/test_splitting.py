r"""Time-ordered evolution for a linear Hamiltonian with a prescribed ramp."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def test_cf4_step_rotating_field():
    r"""A change of frame gives the propagator for $H(t)=X\cos t+Y\sin t$."""
    with jax.enable_x64():
        X = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        Y = jnp.array([[0.0, -1j], [1j, 0.0]])
        Z = jnp.diag(jnp.array([1.0, -1.0]))
        initial = jnp.array([1.0 + 0j, 0j])
        exact = ng.fock.expm_step(Z / 2, ng.fock.expm_step(X - Z / 2, initial, 1.0), 1.0)

        def H(t):
            return jnp.cos(t) * X + jnp.sin(t) * Y

        def apply(psi, a, h1, b, h2, dt):
            return ng.fock.expm_step(a * h1 + b * h2, psi, dt)

        def step(psi, time):
            t, dt = time
            gl4 = ng.dynamics.GL4_COEFFS
            return ng.dynamics.cf4_step(psi, H(t + gl4.c1 * dt), H(t + gl4.c2 * dt), dt, apply)

        def advance(n):
            dt = 1 / n
            grid = dt * jnp.arange(16)[None, :], dt * jnp.ones((1, 16))
            psi, _ = ng.dynamics.record_steps(step, initial, grid, lambda q: q, counts=n[None])
            return psi

        states = jax.jit(jax.vmap(advance))(jnp.array([4, 8, 16]))
        errors = np.linalg.norm(states - exact, axis=-1)
        np.testing.assert_allclose(np.linalg.norm(states, axis=-1), 1, atol=1e-13, rtol=0)
        np.testing.assert_allclose(errors[:-1] / errors[1:], 16, rtol=0.03)
        reverse = ng.dynamics.cf4_step(initial, X, X, -0.7, apply)
        np.testing.assert_allclose(reverse, ng.fock.expm_step(X, initial, -0.7), atol=1e-14, rtol=0)
