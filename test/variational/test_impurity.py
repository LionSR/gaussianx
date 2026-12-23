"""Even-parity impurity: analytic limits, Fock-space residual and integrators."""

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm
from numpy.testing import assert_allclose

from gaussianx.gaussian import bosons
from gaussianx.models import impurity as sb

N = 5


def model(Delta=0.3, alpha=0.6):
    return *sb.ohmic(N, alpha), Delta


def vacuum():
    return jnp.zeros(2 * N), jnp.eye(2 * N)


def test_decoupled_limits():
    k, g, _ = model()
    for coupling, gap in [(0 * g, 0.4), (g, 0.0)]:
        state = sb.stationary(k, coupling, gap, 0 * k).value
        E, mx, N_perp, squeezing = sb.observables(state, k, coupling, gap)
        assert_allclose(E, -gap / 2 - jnp.sum(coupling**2 / k) / 4)
        assert_allclose(mx, jnp.exp(-jnp.sum((coupling / k) ** 2) / 2))
        assert_allclose(N_perp, 0.0)
        assert_allclose(squeezing, 0.0, atol=1e-14)


@pytest.mark.parametrize("modes, alpha, displaced_wins", [(20, 2.0, False), (10, 2.2, True)])
def test_ground_state_is_the_lower_of_two_fixed_points(modes, alpha, displaced_wins):
    k, g = sb.ohmic(modes, alpha)
    vacuum, displaced = (sb.stationary(k, g, 1.0, seed).checked().value for seed in (0 * k, g / k))
    energies = [sb.observables(state, k, g, 1.0)[0] for state in (vacuum, displaced)]
    assert abs(energies[0] - energies[1]) > 1e-3
    assert (energies[1] < energies[0]) == displaced_wins
    found = sb.ground_state(k, g, 1.0).checked()
    assert_allclose(found.objective, min(energies), rtol=1e-13)
    assert_allclose(found.value[1], (displaced if displaced_wins else vacuum)[1], atol=1e-10)
    assert not sb.ground_state(k, g, 1.0, max_steps=40).converged


def test_fock_space_energy_and_tangent_residual():
    """One mode: Eq. (115) is the part of H|Ψ⟩ outside the Gaussian tangent space.

    Build the displaced squeezed state, its tangent vectors and its moments
    in a truncated Fock space, without any Gaussian formula.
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
    state = psi(z)
    assert abs(state[-1]) < 1e-12
    R = jnp.stack([x, p])
    d = jnp.einsum("i,aij,j->a", state.conj(), R, state).real
    Gamma = jnp.einsum("i,aij,bjk,k->ab", state.conj(), R, R, state).real
    Gamma -= jnp.outer(d, d)
    E, mx, N_perp, _ = sb.observables((d, Gamma), jnp.array([k]), jnp.array([g]), Delta)
    image = H @ state
    assert_allclose(E, jnp.vdot(state, image).real, atol=1e-12)
    assert_allclose(mx, jnp.vdot(state, parity * state).real, atol=1e-12)

    tangent = jnp.column_stack([state, jax.jacfwd(psi, holomorphic=False)(z)])
    basis = jnp.linalg.svd(tangent, full_matrices=False)[0][:, :3]
    outside = image - basis @ (basis.conj().T @ image)
    assert_allclose(jnp.vdot(outside, outside).real, N_perp, atol=1e-11)
    variance = jnp.vdot(image, image).real - E**2
    assert variance > 2 * N_perp > 0.01


def test_imaginary_time_flow_reaches_the_fixed_point():
    k, g, Delta = model()
    target = sb.stationary(k, g, Delta, 0 * k).value
    final, history = sb.relax(vacuum(), k, g, Delta, 0.25, samples=40, stride=40)
    assert jnp.all(jnp.diff(history[:, 0]) < 1e-15)
    assert history[-1, 3] < 1e-12
    assert_allclose(final[0], target[0], atol=1e-10)
    assert_allclose(final[1], target[1], atol=1e-10)
    assert_allclose(history[-1, :3], jnp.stack(sb.observables(target, k, g, Delta)[:3]))


def test_rotating_step_tangent_matches_dense_real_time():
    """Nonstationary, squeezed, nonzero momentum; undo the rotation of both axes."""
    k, g, Delta = model()
    d, G = sb.stationary(k, g, Delta, 0 * k).value
    assert G[0, 1] > 0
    state = d + 0.12, G
    eye = jnp.eye(N)
    sigma = jnp.block([[0 * eye, eye], [-eye, 0 * eye]])
    h, H = sb.fields(state, k, g, Delta)

    def step(dt):
        a, B = sb.rotating_step(state, k, g, Delta, 0.0, dt)
        U = jax.vmap(lambda v: sb.lab_mean(v, k, dt), in_axes=1, out_axes=1)(
            jnp.eye(2 * N)
        )
        return U @ a, U @ B @ U.T

    dd, dG = jax.jacfwd(step)(0.0)
    assert_allclose(dd, sigma @ h, atol=1e-12)
    assert_allclose(dG, bosons.real_time_rhs(G, H), atol=1e-12)
    velocity = sb.imaginary_time_rhs(state, k, g, Delta)
    energy = lambda y: sb.observables(y, k, g, Delta)[0]
    assert jax.jvp(energy, (state,), (velocity,))[1] < 0


def test_quench_without_tunneling_is_the_driven_oscillator():
    k, g, _ = model()
    radius = jnp.arange(3.0)
    final, series, _ = sb.quench(vacuum(), k, g, 0.0, 0.23, 10, 1, radius)
    t = 0.23 * jnp.arange(11)[:, None]
    assert_allclose(
        series[:, 1], jnp.exp(-jnp.sum((g / k) ** 2 * (1 - jnp.cos(k * t)), axis=1))
    )
    assert_allclose(series[:, 0], 0.0, atol=1e-14)
    assert_allclose(final[1], jnp.eye(2 * N), atol=1e-14)


def test_quench_conserves_energy_and_purity_at_fourth_order():
    k, g, Delta = model()
    radius = jnp.zeros(1)
    traces = []
    for stride in (1, 2, 4):
        final, series, _ = sb.quench(
            vacuum(), k, g, Delta, 0.4 / stride, 20, stride, radius
        )
        traces.append(np.asarray(series))
    assert np.ptp(traces[-1][:, 0]) < 1e-6
    assert abs(bosons.symplectic_eigenvalues(final[1]) - 1).max() < 1e-12
    coarse, fine = (abs(a - b)[:, 1].max() for a, b in pairwise(traces))
    assert 12 < coarse / fine < 20
    assert traces[-1][-1, 1] < 0.9


def test_free_kondo_sea_has_no_spin_density():
    (k, g, Delta), initial = sb.kondo(N, 0.0, 0.0)
    radius = jnp.arange(6.0)
    assert_allclose(sb.spin_density(initial[0], k, radius), 0.0, atol=1e-14)
    _, series, density = sb.quench(initial, k, g, Delta, 0.23, 10, 1, radius)
    assert_allclose(density, 0.0, atol=1e-13)
    assert_allclose(series[:, 1], series[0, 1])


def test_kondo_quench_without_spin_flips_is_a_static_cloud_and_one_packet():
    """J_perp = 0: displaced oscillators with c = J_parallel / (4 pi)."""
    (k, g, Delta), initial = sb.kondo(N, 0.0, 0.7)
    radius, c = jnp.arange(6.0), 0.7 / (4 * jnp.pi)
    _, _, density = sb.quench(initial, k, g, Delta, 0.23, 10, 1, radius)
    t = 0.23 * jnp.arange(11)[:, None, None]
    waves = jnp.cos(k * radius[:, None]) - jnp.cos(k * (radius[:, None] - t))
    assert_allclose(density, -c * k[0] / jnp.pi * waves.sum(axis=-1), atol=1e-13)
