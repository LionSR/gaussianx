"""Conventions and analytic thermodynamics, without a many-body basis."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import bosons, dynamics, fermions


@pytest.mark.parametrize("occupation", [0.0, 0.3, 0.5, 1.0])
def test_single_fermion(occupation):
    p = occupation
    G = jnp.diag(jnp.array([1 - p, p]))
    assert_allclose(
        fermions.majorana_covariance(G), [[0, 2 * p - 1], [1 - 2 * p, 0]], atol=1.0e-14
    )
    entropy = -sum(x * np.log(x) for x in [p, 1 - p] if x > 0)
    assert_allclose(fermions.entropy(G), entropy, atol=1.0e-14)
    # The Nambu partners describe one mode, not two independent modes.
    assert_allclose(fermions.log_purity(G), np.log(p * p + (1 - p) ** 2), atol=1.0e-14)


def test_complex_batched_basis_change():
    rng = np.random.default_rng(77)
    O, _ = np.linalg.qr(rng.normal(size=(3, 6, 6)))
    canonical = np.kron([[0, -1], [1, 0]], np.diag([0.8, 0.3, 1.0]))
    G = jnp.asarray(O @ canonical @ O.mT)
    converted = jax.jit(fermions.nambu_covariance)(G)
    assert_allclose(fermions.majorana_covariance(converted), G, atol=1.0e-14)
    assert_allclose(converted, converted.conj().mT, atol=1.0e-14)


@pytest.mark.parametrize("squeeze", [0.0, 0.8])
def test_squeezed_oscillator(squeeze):
    e = 0.7
    n = 1 / np.expm1(e)
    G = (1 + 2 * n) * jnp.diag(jnp.exp(jnp.array([squeeze, -squeeze])))
    assert_allclose(bosons.symplectic_eigenvalues(G), [1 + 2 * n])
    assert_allclose(bosons.log_purity(G), -np.log(1 + 2 * n))
    assert_allclose(bosons.entropy(G), (n + 1) * np.log(n + 1) - n * np.log(n))


def test_invalid_covariance_is_not_repaired():
    G_f = jnp.diag(jnp.array([1.01, -0.01]))
    G_b = 0.9 * jnp.eye(2)
    for module, G in ((fermions, G_f), (bosons, G_b)):
        assert jnp.isnan(jax.jit(module.entropy)(G))
        assert module.log_purity(G) > 0  # Unphysical tr(ρ²)>1 is visible, not clipped.
    # Neither a mode with many bosons nor a strongly squeezed one hides an invalid mode in single precision.
    for x2, p2 in ((1e3, 1e3), (4096, 1 / 4096)):
        assert jnp.isnan(bosons.entropy(jnp.diag(jnp.array([x2, 0.5, p2, 0.5], jnp.float32))))


def test_a_state_without_modes_has_no_entropy():
    for module in (fermions, bosons):
        assert module.entropy(jnp.zeros((0, 0))) == 0


def test_rounding_errors_do_not_invalidate_a_pure_state():
    # A covariance carries the rounding errors of the calculation that led to it.
    assert_allclose(fermions.entropy(jnp.diag(jnp.array([1 + 1e-12, -1e-12]))), 0, atol=1e-14)
    # Strong squeezing amplifies those of the symplectic eigenvalues.
    rng = np.random.default_rng(5)
    u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    O = np.block([[u.real, -u.imag], [u.imag, u.real]])
    r = np.array([-3.0, -1.0, 2.0, 3.0])
    G = (O * np.exp(2 * np.concatenate([r, -r]))) @ O.T
    for dtype, atol in ((jnp.float64, 1e-8), (jnp.float32, 5e-2)):
        assert_allclose(bosons.entropy(jnp.asarray(G, dtype)), 0, atol=atol)


def test_thermal_covariances_at_degenerate_levels():
    """Their derivatives are finite and exact where levels coincide, here those of a ring with two equal bands."""
    rng = np.random.default_rng(3)
    ring = np.roll(np.eye(4), 1, axis=0) + np.roll(np.eye(4), -1, axis=0)
    zero = np.zeros((8, 8))
    normal = np.kron(np.eye(2), 0.3 * np.eye(4) - ring)
    stiffness = np.kron(np.eye(2), 3 * np.eye(4) - ring)
    for module, blocks in [(fermions, (normal, -normal)), (bosons, (stiffness, 2 * np.eye(8)))]:
        Omega = jnp.asarray(np.block([[blocks[0], zero], [zero, blocks[1]]]))
        noise = rng.normal(size=Omega.shape)
        change = jnp.asarray(noise + noise.T)
        slope = jax.jvp(module.thermal_covariance, (Omega,), (change,))[1]
        h = 1e-5
        difference = module.thermal_covariance(Omega + h * change) - module.thermal_covariance(Omega - h * change)
        assert_allclose(slope, difference / (2 * h), rtol=0, atol=1e-7)


@pytest.mark.parametrize("scale", [0.0, 1.0, 20.0])
def test_flow_of_the_generators(scale):
    """The thermal covariances of the moving generators follow the flow of the covariances."""
    rng = np.random.default_rng(5)

    def hermitian(n, dtype):
        a = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if dtype == complex else 0)
        return jnp.asarray(a + a.conj().T)

    for dtype in (float, complex):
        Omega_f, F_f = scale * hermitian(6, dtype), hermitian(6, dtype)
        velocity = fermions.generator_rhs(*jnp.linalg.eigh(Omega_f), F_f)
        G, dG = jax.jvp(fermions.thermal_covariance, (Omega_f,), (velocity,))
        assert_allclose(dG, fermions.imaginary_time_rhs(G, F_f), rtol=0, atol=1e-9)

    K = [0.1 * jnp.eye(3) + scale * a @ a.T for a in rng.normal(size=(2, 3, 3))]
    F = [hermitian(3, float) for _ in K]
    zero = jnp.zeros((3, 3))

    def direct_sum(x, p):
        return jnp.block([[x, zero], [zero, p]])

    velocity = bosons.generator_rhs(*bosons.harmonic_modes(*K), *F)
    G, dG = jax.jvp(bosons.thermal_covariance, (direct_sum(*K),), (direct_sum(*velocity),))
    expected = bosons.imaginary_time_rhs(G, direct_sum(*F))
    assert_allclose(dG, expected, rtol=0, atol=1e-9 * jnp.abs(expected).max())


def test_relaxation_rate():
    """The value and the slope of x coth(x / 2), for levels that coincide, are close, or far apart."""
    x = jnp.array([0.0, 1e-9, 0.05, -0.3, 40.0, 1e3])
    values = [2.0, 2.0, 0.05 / np.tanh(0.025), 0.3 / np.tanh(0.15), 40.0, 1e3]
    slopes = [0.0, 1e-9 / 3, *(1 / np.tanh(a) - a / np.sinh(a) ** 2 for a in (0.025, -0.15)), 1.0, 1.0]
    assert_allclose(dynamics.relaxation_rate(x), values, rtol=1e-15)
    assert_allclose(jax.vmap(jax.grad(dynamics.relaxation_rate))(x), slopes, rtol=1e-12)


def test_interleaved_majorana_order():
    # c_{2j-1} = a_{1,j} and c_{2j} = -a_{2,j}: the single-mode vacuum [[0, -1], [1, 0]] changes sign.
    vacuum = fermions.majorana_covariance(jnp.diag(jnp.array([1.0, 0.0])))
    assert_allclose(fermions.majorana_blocked_to_interleaved(vacuum), [[0, 1], [-1, 0]], atol=1.0e-14)
    G = jnp.asarray(np.arange(2 * 36.0).reshape(2, 6, 6))
    K = fermions.majorana_blocked_to_interleaved(G)
    assert_allclose(K[:, 2, 5], -G[:, 1, 5])  # <c_3 c_6> = -<a_{1,2} a_{2,3}>
    assert_allclose(K[:, 3, 5], G[:, 4, 5])  # <c_4 c_6> = <a_{2,2} a_{2,3}>
    assert_allclose(jax.jit(fermions.majorana_interleaved_to_blocked)(K), G)


def test_nambu_normal_form_energy():
    # <H> for H = C† h_f C / 2 from the Nambu trace and from the normal-ordered form agree on a paired state.
    rng = np.random.default_rng(5)
    n = 4

    def cnormal(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    h, d = cnormal(n, n), cnormal(n, n)
    bdg = np.block([[h + h.conj().T, d - d.T], [(d - d.T).conj().T, -(h + h.conj().T).T]])
    v = np.linalg.eigh(bdg)[1][:, n:]
    G = v @ v.conj().T  # <C C†> of the Bogoliubov vacuum
    rho, kappa, kappa_dag = G[n:, n:], G[:n, n:], G[n:, :n]  # <c†c>, <c c>, <c†c†>
    assert np.abs(kappa).max() > 0.05

    h_f = cnormal(3, 2 * n, 2 * n)
    with jax.enable_x64():
        const, normal, pairing = jax.jit(fermions.nambu_normal_form)(jnp.asarray(h_f))
    assert const.shape == (3,) and normal.shape == pairing.shape == (3, n, n)
    assert_allclose(pairing, -pairing.mT, atol=1.0e-14)
    energy = (
        const
        + np.sum(normal * rho, axis=(-2, -1))
        + 0.5 * np.sum(pairing * kappa_dag, axis=(-2, -1))
        + 0.5 * np.sum(h_f[:, n:, :n] * kappa, axis=(-2, -1))
    )
    trace = 0.5 * (np.trace(h_f, axis1=-2, axis2=-1) - np.trace(h_f @ G, axis1=-2, axis2=-1))
    assert_allclose(energy, trace, atol=1.0e-13)
