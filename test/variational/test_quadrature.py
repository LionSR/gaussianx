"""Unit tests for `gaussianx.quadrature`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate
import scipy.special

from gaussianx import quadrature


def test_complete_elliptic_integrals():
    """K and E on the real axis with their limits at m = 1, and Legendre's relation off the axis."""
    with jax.enable_x64():
        m = np.array([-50.0, -0.3, 0.0, 0.5, 0.999999, 1.0])
        K, E = quadrature.complete_elliptic_ke(m)
        np.testing.assert_allclose(K, scipy.special.ellipk(m), rtol=1e-13)
        np.testing.assert_allclose(E, scipy.special.ellipe(m), rtol=1e-13)
        m = np.array([2.0 + 0.3j, -1.0 - 4.0j])
        K, E = quadrature.complete_elliptic_ke(m)
        K1, E1 = quadrature.complete_elliptic_ke(1 - m)
        np.testing.assert_allclose(E * K1 + E1 * K - K * K1, np.pi / 2, rtol=1e-13)


def test_filon_cosine_is_exact_for_linear_panels_and_stable_at_large_t():
    """Filon panels integrate linear data exactly and do not alias at large transform variable."""
    x = np.linspace(0.0, 1.0, 7)
    t = np.array([0.3, 5.0, 1e3, 1e5])
    np.testing.assert_allclose(
        quadrature.filon_cosine(x, x, t), (np.cos(t) + t * np.sin(t) - 1.0) / t**2, atol=1e-14
    )
    np.testing.assert_allclose(quadrature.filon_cosine(x, x, 0.0), 0.5, atol=1e-15)
    grid = np.concatenate([np.linspace(0.0, 1.0, 2001)[:-1], np.geomspace(1.0, 60.0, 6000)])
    t = np.array([0.0, 1.0, 30.0, 1e4])
    np.testing.assert_allclose(
        quadrature.filon_cosine(grid, np.exp(-grid), t), 1.0 / (1.0 + t**2), atol=2e-7
    )


def test_pchip_matches_scipy():
    """Monotone cubic interpolation on irregular nodes with a plateau, continued outside of them."""
    x = np.sort(np.random.default_rng(0).uniform(0.0, 5.0, 12))
    y = np.sin(3.0 * x)
    y[6] = y[5]
    points = np.linspace(-0.2, 5.2, 57)
    with jax.enable_x64():
        values = quadrature.pchip_interpolate(points, x, y)
    np.testing.assert_allclose(values, scipy.interpolate.PchipInterpolator(x, y)(points), rtol=1e-12)


@pytest.mark.parametrize("n", [40, 41])
@pytest.mark.parametrize("grid", [quadrature.sinc_dvr, quadrature.sine_dvr])
def test_parity_eigenstates_of_the_harmonic_oscillator(grid, n):
    """Energies are i + 1/2, parities alternate, and <0|d/dx|1> = 1/sqrt(2)."""
    with jax.enable_x64():
        x, minus_d2, ddx = grid(n, 8.0)
        energies, states = quadrature.parity_eigh(jnp.asarray(0.5 * minus_d2 + np.diag(0.5 * x**2)), 5)
        np.testing.assert_allclose(energies, np.arange(5) + 0.5, atol=1e-9)
        np.testing.assert_allclose(states[::-1], states * (-1.0) ** np.arange(5), atol=1e-12)
        np.testing.assert_allclose(abs(states[:, 0] @ ddx @ states[:, 1]), np.sqrt(0.5), atol=1e-9)
        with pytest.raises(ValueError, match="fewer than"):
            quadrature.parity_eigh(jnp.asarray(minus_d2), n + 1)
