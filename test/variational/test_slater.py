"""Fixed spin sectors: complex orbital gradients and number conservation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, minimizers, operator, vqs


def random_matrix(rng, shape, complex_entries):
    x = rng.normal(size=shape)
    return jnp.array(x + 1j * rng.normal(size=shape) if complex_entries else x)


@pytest.mark.parametrize("complex_orbitals", [False, True])
@pytest.mark.parametrize("separate_spins", [False, True])
def test_restricted_orbital_flow(complex_orbitals, separate_spins):
    """Orbitals follow the flows of the covariance matrix, with one frame for each spin or one for both."""
    def draw(*shape):
        return random_matrix(rng, shape, complex_orbitals)

    rng = np.random.default_rng(451)
    y = (vqs.SpinSlater(draw(5, 2), draw(5, 3)) if separate_spins else vqs.SlaterKet(draw(10, 5))).retract()
    t = draw(5, 5)
    H = operator.Hubbard((t + t.conj().T) / 3, draw(5).real)
    full = vqs.FermionGaussian(y.Gamma_f)
    assert_allclose(y.expect(H), full.expect(H), atol=1.0e-12)
    for method in ("imaginary_time_rhs", "real_time_rhs"):
        v = getattr(y, method)(H)
        if method == "real_time_rhs":
            y = y.evolution_state(H, real_time=True)
        _, rate = jax.jvp(lambda z: z.Gamma_f, (y,), (v,))
        assert_allclose(rate, getattr(full, method)(H).Gamma_f, atol=1.0e-12)
    z = driver.RealTime(H, y, 0.005).run(40)
    assert_allclose(z.expect(H), y.expect(H), atol=1e-10)
    for X in jax.tree.leaves(z):
        assert_allclose(X.conj().T @ X, jnp.eye(X.shape[1]), atol=1.0e-12)
    assert driver.ImaginaryTime(H, y, 0.005).run(40).expect(H) < y.expect(H)


def test_retraction_of_nearly_dependent_orbitals():
    """The retraction keeps the span of the orbitals and orthonormalizes them to rounding."""
    rng = np.random.default_rng(12)
    q = np.linalg.qr(random_matrix(rng, (9, 4), True))[0]
    x = vqs.SlaterKet(jnp.asarray(q * np.geomspace(1, 1e-6, 4) @ random_matrix(rng, (4, 4), True)))
    y = x.retract().orbitals
    assert_allclose(y.conj().T @ y, np.eye(4), atol=1e-14)
    assert_allclose(y @ y.conj().T, q @ q.conj().T, atol=1e-9)


@pytest.mark.parametrize("complex_orbitals", [False, True])
def test_descent_removes_twice_the_single_excitations(complex_orbitals):
    """The energy falls at twice the weight of the single excitations in the energy variance."""
    rng = np.random.default_rng(451)
    y = vqs.SpinSlater(*(random_matrix(rng, (5, n), complex_orbitals) for n in (2, 3))).retract()
    t = random_matrix(rng, (5, 5), complex_orbitals)
    H = operator.Hubbard((t + t.conj().T) / 3, jnp.asarray(rng.normal(size=5)))
    parts = H.variance_components(y)
    _, slope = jax.jvp(H.energy, (y,), (y.imaginary_time_rhs(H),))
    assert_allclose(slope, -2 * parts.singles, atol=1.0e-12)
    assert parts.doubles > 0


def test_stationary_dimer_variance():
    X = jnp.ones((2, 1)) / jnp.sqrt(2.0)
    y = vqs.SpinSlater(X, X)
    H = operator.Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]]), 8.0)
    # The bonding product is stationary but the doublon count is Bernoulli(1/2).
    assert_allclose(y.expect(H), 2.0)
    parts = H.variance_components(y)
    assert_allclose(parts, (0.0, 16.0), atol=1e-14)
    assert_allclose(H.slater_variance(y), 16.0)
    assert_allclose(H._replace(U=0.0).slater_variance(y), 0.0, atol=1e-13)


@pytest.mark.parametrize("periodic", [False, True])
def test_plaquette_hopping_signs(periodic):
    """Both diagonals, without doubling Hermitian conjugates at the seams."""
    H = operator.Hubbard.square((4, 5), U=8.0, t_prime=-0.2, pbc=periodic)
    t = np.asarray(H.hopping)
    assert_allclose(t, t.T)
    assert t[0, 1] == t[0, 5] == -1.0
    assert t[0, 6] == t[1, 5] == 0.2
    assert t[0, 19] == (0.2 if periodic else 0.0)
    assert t[0, 4] == (-1.0 if periodic else 0.0)
    assert_allclose(t.sum(1)[0], -3.2 if periodic else -1.8)
    if periodic:
        k, l = np.meshgrid(
            2 * np.pi * np.arange(4) / 4, 2 * np.pi * np.arange(5) / 5, indexing="ij"
        )
        expected = -2 * (np.cos(k) + np.cos(l)) + 0.8 * np.cos(k) * np.cos(l)
        assert_allclose(np.fft.fft2(t[0].reshape(4, 5)), expected, atol=2e-15)


def test_fully_polarized_sector():
    """An empty opposite spin block eliminates U, not the physical tangent."""
    H = operator.Hubbard.square((2, 2), U=8.0)
    initial = vqs.SpinSlater(jnp.eye(4)[:, :2], jnp.empty((4, 0)))
    point = minimizers.minimize(H, initial, "flow", dt=0.05, tol=1.0e-9, max_steps=500).checked()
    assert point.value.up.shape == (4, 0)
    assert_allclose(point.value.expect(H), -2.0, atol=1e-12)
    assert_allclose(H.slater_variance(point.value), 0.0, atol=1e-14)
