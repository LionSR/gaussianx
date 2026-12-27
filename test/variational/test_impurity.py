"""Spin–boson and Kondo impurity: a truncated Fock space, solvable limits, and the general solvers."""

import jax
import jax.numpy as jnp
import pytest
from jax.scipy.linalg import expm
from jax.scipy.special import digamma
from numpy.testing import assert_allclose

from gaussianx import driver, minimizers, operator, vqs
from gaussianx.models import impurity

N = 5


def test_energy_and_projection_error_in_fock_space():
    """One mode: Eq. (115) is the part of H|Ψ⟩ outside the tangent space of a displaced and squeezed state.

    The state, its tangent vectors and its moments are built in a truncated Fock space, without any Gaussian formula.
    """
    cut, k, g, Delta = 90, 0.7, 0.9, 0.8
    a = jnp.diag(jnp.sqrt(jnp.arange(1.0, cut)), 1)
    x, p = a + a.T, -1j * (a - a.T)
    parity = (-1.0) ** jnp.arange(cut)
    H = k * a.T @ a - g / 2 * x - Delta / 2 * jnp.diag(parity)

    def psi(z):
        squeeze = z[2] / 2 * (a @ a - a.T @ a.T) + 0.5j * z[3] * (a @ a + a.T @ a.T)
        return expm(1j * (z[0] * x + z[1] * p)) @ expm(squeeze)[:, 0]

    z = jnp.array([0.35, -0.45, 0.3, 0.2])
    ket = psi(z)
    assert abs(ket[-1]) < 1e-12
    R = jnp.stack([x, p])
    d = jnp.einsum("i,aij,j->a", ket.conj(), R, ket).real
    Gamma = jnp.einsum("i,aij,bjk,k->ab", ket.conj(), R, R, ket).real - jnp.outer(d, d)
    state = vqs.BosonGaussian(d, Gamma)
    image = H @ ket
    energy = operator.SpinBoson(jnp.array([k]), jnp.array([g]), Delta).energy(state)
    assert_allclose(energy, jnp.vdot(ket, image).real, atol=1e-12)
    assert_allclose(impurity.magnetization(state), jnp.vdot(ket, parity * ket).real, atol=1e-12)

    tangent = jnp.column_stack([ket, jax.jacfwd(psi, holomorphic=False)(z)])
    basis = jnp.linalg.svd(tangent, full_matrices=False)[0][:, :3]
    outside = image - basis @ (basis.conj().T @ image)
    error = impurity.projection_error(state, Delta)
    assert_allclose(jnp.vdot(outside, outside).real, error, atol=1e-11)
    variance = jnp.vdot(image, image).real - energy**2
    assert variance > 2 * error > 0.01


@pytest.mark.parametrize("alpha, Delta", [(0.0, 0.4), (0.6, 0.0)])
def test_ground_state_without_coupling_or_without_tunneling(alpha, Delta):
    H = impurity.ohmic(N, alpha, Delta)
    found = minimizers.minimize(H, vqs.BosonGaussian.vacuum(N)).checked()
    assert_allclose(found.objective, -Delta / 2 - jnp.sum(H.g**2 / H.k) / 4)
    assert_allclose(impurity.magnetization(found.value), jnp.exp(-jnp.sum((H.g / H.k) ** 2) / 2))


def test_imaginary_time_flow_reaches_the_minimum():
    H, vacuum = impurity.ohmic(N, 0.6, 0.3), vqs.BosonGaussian.vacuum(N)
    found = minimizers.minimize(H, vacuum, tol=1e-10).checked().value
    relaxed = driver.ImaginaryTime(H, vacuum, dt=0.25).run(800)
    assert found.Gamma_b[0, 1] > 0.01
    assert_allclose(relaxed.Delta_R, found.Delta_R, atol=1e-8)
    assert_allclose(relaxed.Gamma_b, found.Gamma_b, atol=1e-8)


def test_quench_without_tunneling_is_the_driven_oscillator():
    H = impurity.ohmic(N, 0.6, 0.0)
    evolution = driver.RealTime(H, vqs.BosonGaussian.vacuum(N), dt=0.05)
    _, m_x = evolution.trajectory(200, lambda state, H, _: impurity.magnetization(state), stride=20)
    t = jnp.arange(11.0)[:, None]
    assert_allclose(m_x, jnp.exp(-jnp.sum((H.g / H.k) ** 2 * (1 - jnp.cos(H.k * t)), axis=1)), rtol=1e-6)


def test_free_fermi_sea_is_stationary_and_has_no_spin_density():
    H, sea = impurity.kondo(N, 0.0, 0.0)
    assert_allclose(impurity.spin_density(sea, H.k, jnp.arange(6.0)), 0.0, atol=1e-14)
    assert_allclose(jnp.concatenate([leaf.ravel() for leaf in jax.tree.leaves(sea.real_time_rhs(H))]), 0.0, atol=1e-14)


def test_kondo_cutoff_and_quench_without_spin_flips():
    """Eq. (113), and for J_perp = 0 a static cloud with one packet that leaves at unit velocity."""
    (_, _, Delta), _ = impurity.kondo(N, 0.8, 0.7)
    cutoff = 0.8 / (2 * jnp.pi * Delta)
    assert_allclose(digamma(N + 1) - digamma(1), -jnp.log(1 - jnp.exp(-cutoff / N)))

    H, sea = impurity.kondo(N, 0.0, 0.7)
    radius, c = jnp.arange(6.0), 0.7 / (4 * jnp.pi)
    evolution = driver.RealTime(H, sea, dt=0.05)
    _, density = evolution.trajectory(200, lambda state, H, _: impurity.spin_density(state, H.k, radius), stride=20)
    t = jnp.arange(11.0)[:, None, None]
    waves = jnp.cos(H.k * radius[:, None]) - jnp.cos(H.k * (radius[:, None] - t))
    assert_allclose(density, -c * H.k[0] / jnp.pi * waves.sum(axis=-1), atol=1e-8)
