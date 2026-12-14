"""Pure LLP chart versus the full momentum-quadrature functional."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs import operator, polaron, vqs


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
