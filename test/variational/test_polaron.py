"""Pure LLP chart versus the full momentum-quadrature functional."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, polaron, vqs


@pytest.mark.parametrize("ssh", [False, True])
def test_stationary_objective(ssh):
    n = 6
    H = operator.Polaron(0.88, 0.6, ssh, omega=0.7, t0=1.2)
    params = np.random.default_rng(42).normal(size=n * (n + 3) // 2) * 0.2

    def full(z):
        return vqs.BosonGaussian(*polaron.stationary_state(z, ssh)).expect(H)

    E, grad = polaron.stationary_value_and_grad(params, *H)
    value, expected = jax.jit(jax.value_and_grad(full))(params)
    assert_allclose(E, value, atol=1e-12, rtol=0)
    assert_allclose(grad, expected, atol=1e-12, rtol=0)
    d = polaron.stationary_diagnostics(params, H)
    assert_allclose(d.energy, value, atol=1e-12, rtol=0)
    assert d.purity_error < 1e-13
    assert d.rhs_xp < 1e-13
    assert (d.rhs_x if ssh else d.rhs_p) < 1e-13
    assert (d.rhs_p if ssh else d.rhs_x) > 0.01


def test_atomic_seed():
    H = operator.Polaron(0.9, -0.5, omega=0.8, t0=0.0)
    z = polaron.stationary_seed(5, atomic_g=H.g, omega=H.omega)
    E, grad = polaron.stationary_value_and_grad(z, *H)
    d = polaron.stationary_diagnostics(z, H)
    assert_allclose([d.energy, E], -(H.g**2) / H.omega, atol=1e-14)
    assert_allclose(d.Z, np.exp(-((H.g / H.omega) ** 2)), atol=1e-14)
    assert_allclose(grad, 0, atol=1e-14)
    assert_allclose([d.n_squeezed, d.rhs_max, d.purity_error], 0, atol=1e-14)


@pytest.mark.parametrize("shear, p", [(0.0, 0.8), (0.5, 0.1)])
def test_unrestricted_residual(shear, p):
    # Outside the Holstein chart: p or xp alone sets the largest defect.
    # For one free oscillator E28 gives -ω Γ d and ω(I - Γ²).
    H = operator.Polaron(0.0, 0.0, omega=1.0, t0=0.0)
    G = jnp.array([[1.0, shear], [shear, 1 + shear**2]])
    state = vqs.BosonGaussian(jnp.array([0.0, p]), G)
    d = polaron.diagnostics(state, H)
    assert_allclose(d.purity_error, 0, atol=1e-14)
    assert_allclose(d.rhs_x, shear * p)
    assert_allclose(d.rhs_p, (1 + shear**2) * p)
    assert_allclose(d.rhs_xp, (2 + shear**2) * shear)
    assert_allclose(d.rhs_max, max(d.rhs_p, d.rhs_xp))


def test_coherent_projection_is_not_the_unrestricted_residual():
    H = operator.Polaron(0.0, 1.0)
    with pytest.raises(TypeError, match="BosonGaussian"):
        polaron.diagnostics(vqs.Coherent(jnp.zeros(4)), H)


def _newton(seed, H, steps=12):
    """Chart minimum by Cholesky Newton steps; fails away from a convex basin."""
    z = seed
    for _ in range(steps):
        _, grad = polaron.stationary_value_and_grad(z, *H)
        factor = jax.scipy.linalg.cho_factor(polaron.stationary_hessian(z, *H))
        z = z - jax.scipy.linalg.cho_solve(factor, grad)
    assert abs(polaron.stationary_value_and_grad(z, *H)[1]).max() < 1e-12
    return polaron.stationary_diagnostics(z, H)


@pytest.mark.parametrize("ssh", [False, True])
def test_weak_coupling_agrees_through_second_order(ssh):
    # Below the one-phonon threshold the Gaussian minimum and one-phonon
    # perturbation theory share the g² terms; the remainder scales as g⁴.
    n, k = 6, 0.3
    errors = []
    for g in (0.1, 0.05):
        H = operator.Polaron(k, g, ssh)
        d = _newton(polaron.stationary_seed(n), H)
        E, Z = polaron.weak_coupling(k, g, n, ssh)
        assert abs(E + 2 * np.cos(k)) > 0.5 * g**2  # a resolved shift
        errors.append([d.energy - E, d.Z - Z])
    errors = np.array(errors)
    assert_allclose(errors[0] / errors[1], 16, rtol=0.08)
    assert np.all(abs(errors[1]) < 5 * 0.05**4)


def _llp_ring(k, g, omega, t0, n=3, cutoff=10):
    """Dense Holstein LLP Hamiltonian in the site Fock basis (test reference)."""
    states = list(product(range(cutoff), repeat=n))
    index = {state: i for i, state in enumerate(states)}
    half = np.zeros((len(states),) * 2, complex)
    for state, i in index.items():
        # e^{iQ_b} moves the cloud by one site in the frame of the electron.
        half[index[state[1:] + state[:1]], i] -= t0 * np.exp(-1j * k)
        if state[0] + 1 < cutoff:
            half[index[(state[0] + 1, *state[1:])], i] += g * np.sqrt(state[0] + 1)
    return half + half.conj().T + np.diag(omega * np.sum(states, axis=1))


@pytest.mark.slow
def test_strong_coupling_orders():
    # Exact three-site ring: the t₀² coefficient is the virtual-hop sum. The
    # Gaussian LLP minimum keeps the Lang–Firsov band but not that term.
    k, g, omega = 0.7, 0.35, 0.5
    exact, variational, second = [], [], []
    for t0 in (0.02, 0.01):
        H = operator.Polaron(k, g, omega=omega, t0=t0)
        first, E2, Z = polaron.strong_coupling(k, g, omega, t0)
        d = _newton(polaron.stationary_seed(3, atomic_g=g, omega=omega), H)
        ground = np.linalg.eigvalsh(_llp_ring(k, g, omega, t0))[0]
        assert ground < d.energy <= first + 1e-14
        assert_allclose(d.Z, Z, rtol=20 * t0)
        exact.append((ground - first) / t0**2)
        variational.append((d.energy - first) / t0**2)
        second.append((E2 - first) / t0**2)
    # Linear extrapolation in t₀ removes the third-order term.
    assert_allclose(2 * exact[1] - exact[0], second[1], rtol=2e-3)
    assert second[1] < 2 * variational[1] - variational[0] < 0.9 * second[1]
