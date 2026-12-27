"""Pure bosonic amplitudes with Weyl displacement of a centered Gaussian."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import bosons, overlap, polaron, vqs


def covariance(X, K):
    X, K = np.asarray(X), np.asarray(K)
    return jnp.asarray(np.block([[X, X @ K], [K @ X, np.linalg.inv(X) + K @ X @ K]]))


def test_coherent_and_independent_phases():
    a, b = np.array([0.3 + 0.6j, -0.8j]), np.array([-0.7j, 0.1 - 0.9j])
    da, db = (2 * jnp.r_[z.real, z.imag] for z in (a, b))
    G = jnp.eye(4)
    angles = jnp.array([0.0, 0.82, -4.7, 27.1])
    actual = jax.jit(overlap.amplitude)(da, G, db, G, -1.3, angles)
    exact = np.exp(np.vdot(a, b) - (np.vdot(a, a) + np.vdot(b, b)) / 2)
    assert_allclose(actual, exact * np.exp(1j * (angles + 1.3)), rtol=1e-13, atol=1e-14)
    assert_allclose(
        overlap.amplitude(db, G, db, G, angles, angles), 1, rtol=1e-13, atol=1e-14
    )


def test_mixed_xp_against_position_integral():
    # Noncommuting X and K: Γ_xp itself is not symmetric.
    a = ([0.9, -0.3, 0.7, -0.8], [[1.3, 0.4], [0.4, 1]], [[0.4, 0.3], [0.3, -0.7]])
    b = ([-0.4, 0.6, 0.8, 0.2], [[0.9, -0.1], [-0.1, 0.7]], [[0.1, -0.2], [-0.2, 0.5]])
    x, w = np.polynomial.hermite.hermgauss(64)
    grid = np.stack(np.meshgrid(x, x), axis=-1)

    def wavefunction(d, X, K):
        q, p = np.split(np.asarray(d), 2)
        z = grid - q
        width = np.linalg.inv(X) - 1j * np.asarray(K)
        exponent = -(z @ width * z).sum(axis=-1) / 4 + 0.5j * ((grid - q / 2) @ p)
        return np.exp(exponent) / np.linalg.det(2 * np.pi * np.array(X)) ** 0.25

    weights = w * np.exp(x**2)
    integral = weights @ (wavefunction(*a).conj() * wavefunction(*b)) @ weights
    da, Ga = jnp.array(a[0]), covariance(*a[1:])
    db, Gb = jnp.array(b[0]), covariance(*b[1:])
    actual = overlap.amplitude(da, Ga, db, Gb)
    assert_allclose(actual, integral, rtol=1e-12)
    assert_allclose(
        overlap.amplitude(db, Gb, da, Ga), actual.conj(), rtol=1e-13, atol=1e-14
    )
    assert_allclose(overlap.amplitude(da, Ga, da, Ga), 1, rtol=1e-13, atol=1e-14)


def test_vacuum_projection_sec_iii():
    # Eq. (75): the centered vacuum coefficient includes the normalization.
    X = np.array([[1.3, 0.4], [0.4, 1]])
    K = np.array([[0.4, 0.3], [0.3, -0.7]])
    d, G = jnp.array([0.9, -0.3, 0.7, -0.8]), covariance(X, K)
    A = np.linalg.inv(X) - 1j * K
    Lambda_1 = np.linalg.solve(np.eye(2) + A, np.eye(2) - A) / 2
    alpha = (d[:2] + 1j * d[2:]) / 2
    vacuum = jnp.zeros(4), jnp.eye(4)
    centered = overlap.amplitude(*vacuum, jnp.zeros(4), G)
    expected = centered * np.exp(
        -np.vdot(alpha, alpha) / 2 + alpha.conj() @ Lambda_1 @ alpha.conj()
    )
    actual = overlap.amplitude(*vacuum, d, G)
    assert_allclose(actual, expected, rtol=1e-13)
    assert_allclose(abs(actual) ** 2, polaron.residue(vqs.BosonGaussian(d, G)), rtol=1e-13)


def test_continuous_determinant_phase_and_gradient():
    n = 12
    d, I = jnp.zeros(2 * n), jnp.eye(n)

    def log_product(t):
        K = 2 * t * I
        G = jnp.block([[I, K], [K, I + K @ K]])
        return overlap.log_amplitude(d, jnp.eye(2 * n), d, G)

    # Multiple turns, including det M on the negative axis and a degenerate vacuum.
    t = jnp.array([-4.0, -1.0, 0.0, 1.0, 4.0])
    value, slope = jax.jit(jax.vmap(lambda s: jax.jvp(log_product, (s,), (1.0,))))(t)
    assert_allclose(value, -n / 2 * np.log(1 - 1j * t), atol=1e-13)
    assert_allclose(slope, 0.5j * n / (1 - 1j * t), atol=1e-13)


def test_squeezed_oscillator_batch():
    # H = b†b + 1/2. One period restores the moments but negates the ket.
    t = jnp.linspace(0, 2 * jnp.pi, 17)
    r = 0.55
    c, s = jnp.cos(t), jnp.sin(t)
    rotation = jnp.stack([c, s, -s, c], axis=-1).reshape(-1, 2, 2)
    d = jnp.zeros(2)
    G0 = jnp.diag(jnp.exp(jnp.array([-2 * r, 2 * r])))
    G = rotation @ G0 @ rotation.mT
    dG = bosons.real_time_rhs(G, jnp.eye(2))
    rate = overlap.phase_rhs(d, G, d, dG, jnp.trace(G0) / 4)
    assert_allclose(rate, -0.5 / G[:, 0, 0], rtol=1e-13, atol=1e-14)
    z = jnp.exp(-2j * t)
    phase = -0.5 * (t + jnp.angle(1 - jnp.tanh(r) * z))
    actual = jax.jit(overlap.amplitude)(d, G0, d, G, phase_b=phase)
    exact = np.exp(-0.5j * t) / np.sqrt(np.cosh(r) ** 2 - z * np.sinh(r) ** 2)
    assert_allclose(actual, exact, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("same_state", [False, True])
def test_quadratic_unitarity(same_state):
    # H = Rᵀ h R/4 + fᵀ R/2 + c. A common unitary preserves even the phase.
    rng = np.random.default_rng(42)
    h = rng.normal(size=(4, 4))
    h = jnp.asarray(h + h.T)
    f = jnp.asarray(rng.normal(size=4))
    sigma = jnp.kron(jnp.array([[0, 1], [-1, 0]]), jnp.eye(2))
    a = (jnp.asarray(rng.normal(size=4)), jnp.eye(4), 1.2)
    b = (
        jnp.asarray(rng.normal(size=4)),
        covariance([[1.2, 0.3], [0.3, 0.8]], [[-0.7, 0.4], [0.4, 0.5]]),
        -0.8,
    )
    if same_state:
        a = b

    def rates(d, G, phase):
        E = (d @ h @ d + jnp.trace(h @ G)) / 4 + f @ d / 2 + 0.38
        dd, dG = sigma @ (h @ d + f), bosons.real_time_rhs(G, h)
        return E, (dd, dG, overlap.phase_rhs(d, G, dd, dG, E))

    def inner(a, b):
        return overlap.amplitude(a[0], a[1], b[0], b[1], a[2], b[2])

    _, da = rates(*a)
    E, db = rates(*b)
    if same_state:
        # Freeze the bra to test the absolute energy, including its constant.
        _, rate = jax.jvp(lambda ket: inner(a, ket), (b,), (db,))
        assert_allclose(rate, -1j * E, atol=1e-13)
    else:
        _, rate = jax.jvp(inner, (a, b), (da, db))
        assert_allclose(rate, 0, atol=1e-13)
