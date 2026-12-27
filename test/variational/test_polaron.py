"""One electron on a ring of phonons: energy in the Lee–Low–Pines frame, and its limits of weak and strong coupling."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, minimizers, operator, polaron, vqs


def _dense_cloud(state):
    """Moments on the sites from the dense matrix of the Fourier transformation."""
    n = state.Delta_R.size // 2
    modes = np.fft.ifft(np.eye(n), norm="ortho", axis=0)
    V = np.block([[modes.real, -modes.imag], [modes.imag, modes.real]])
    return V @ state.Delta_R, V @ state.Gamma_b @ V.T


def test_cloud():
    state = vqs.BosonGaussian.vacuum(5).perturb(jax.random.key(1), 0.4)
    cloud = jax.jit(polaron.cloud)(state)
    mean, covariance = _dense_cloud(state)
    assert_allclose(cloud.Delta_R, mean, atol=1e-13)
    assert_allclose(cloud.Gamma_b, covariance, atol=1e-13)


@pytest.mark.parametrize("ssh", [False, True])
def test_energy_against_the_integral_over_positions(ssh):
    r"""Integrals over the positions, with $\psi \sim \exp[-(x-d)^T A (x-d)/4 + i p^T (x-d)/2]$ on the sites."""
    n, k, g = 6, 1.12, 0.47
    state = vqs.BosonGaussian.vacuum(n).perturb(jax.random.key(2), 0.3)
    mean, covariance = _dense_cloud(state)
    x, p = np.split(mean, 2)
    X = covariance[:n, :n]
    A = np.linalg.solve(X, np.eye(n) - 1j * covariance[:n, n:])
    # e^{iQ} moves the phonons by one site to the left.
    B = np.roll(A, (-1, -1), axis=(0, 1))
    y, r = np.roll(x, -1), np.roll(p, -1)
    C = (A.conj() + B) / 2
    b = (A.conj() @ x + B @ y + 1j * (r - p)) / 2
    m = np.linalg.solve(C, b)
    exponent = b @ m / 2 - (x @ A.conj() @ x + y @ B @ y) / 4 + 0.5j * (p @ x - r @ y)
    logdet = np.log(np.linalg.eigvals(C)).sum() + np.linalg.slogdet(X)[1]
    translation = np.exp(exponent - logdet / 2 - 1j * k)
    phonons = 0.5 * (mean @ mean + np.trace(covariance) - 2 * n) / 4
    expected = phonons + 2 * (translation * (g * (m[0] - m[-1]) - 1 if ssh else -1)).real + (0 if ssh else g * x[0])
    assert_allclose(operator.Polaron(k, g, ssh).energy(state), expected, atol=1e-12)


def test_phase_of_the_determinant_beyond_pi():
    # Squeezed independent modes: the right square root of the determinant has the opposite sign of the principal one.
    n = 32
    C = np.ones(n)
    C[1:8] = 100.0
    f = np.exp(2j * np.pi * np.arange(n) / n)
    phase = np.log(1 + (C + 1 / C - 2) * (1 - f**2) / 4).sum()
    assert abs(phase.imag) > np.pi
    state = vqs.BosonGaussian(jnp.zeros(2 * n), jnp.diag(jnp.r_[C, 1 / C]))
    assert_allclose(operator.Polaron(0.0, 0.0, omega=0.0).energy(state), -2 * np.exp(-phase / 2).real, atol=1e-13)


def test_localized_state_is_exact_without_hopping():
    H = operator.Polaron(0.9, -0.5, omega=0.8, t0=0.0)
    state = polaron.localized(5, H.g, H.omega)
    velocity = state.imaginary_time_rhs(H)
    assert_allclose(H.energy(state), -(H.g**2) / H.omega, atol=1e-14)
    assert_allclose(polaron.residue(state), np.exp(-((H.g / H.omega) ** 2)), atol=1e-14)
    assert_allclose(polaron.cloud(state).Delta_R, -2 * H.g / H.omega * np.eye(10)[0], atol=1e-14)
    assert_allclose(velocity.Delta_R, 0, atol=1e-14)
    assert_allclose(velocity.Gamma_b, 0, atol=1e-14)


def test_evolution_without_hopping_is_exact():
    # Only the oscillator under the electron moves, around the displaced equilibrium.
    n, g, omega = 4, 0.7, 0.5
    start = vqs.BosonKet(vqs.BosonGaussian.vacuum(n))
    evolution = driver.RealTime(operator.Polaron(0.3, g, omega=omega, t0=0.0), start, dt=0.02)

    def observe(ket, H, initial):
        return initial.overlap(ket), polaron.cloud(ket.state).Delta_R

    _, (overlap, mean) = evolution.trajectory(300, observe, stride=50)
    t = np.arange(7)
    turn = np.expm1(-1j * omega * t)
    expected = np.zeros((7, 2 * n))
    expected[:, 0], expected[:, n] = 2 * g / omega * turn.real, 2 * g / omega * turn.imag
    assert_allclose(mean, expected, atol=1e-9)
    assert_allclose(overlap, np.exp((g / omega) ** 2 * (turn + 1j * omega * t)), atol=1e-9)


@pytest.mark.parametrize("ssh", [False, True])
def test_weak_coupling_agrees_through_second_order(ssh):
    # Below the one-phonon threshold the Gaussian minimum and one-phonon
    # perturbation theory share the g² terms; the remainder scales as g⁴.
    n, k = 6, 0.3
    errors = []
    for g in (0.1, 0.05):
        H = operator.Polaron(k, g, ssh)
        best = minimizers.minimize(H, vqs.BosonGaussian.vacuum(n), tol=1e-11).checked()
        E, Z = polaron.weak_coupling(H, n)
        assert abs(E + 2 * np.cos(k)) > 0.5 * g**2  # a resolved shift
        errors.append([best.objective - E, polaron.residue(best.value) - Z])
    errors = np.array(errors)
    assert_allclose(errors[0] / errors[1], 16, rtol=0.08)
    assert np.all(abs(errors[1]) < 5 * 0.05**4)


def _exact_ring(H, n=3, cutoff=10):
    """Dense Holstein Hamiltonian in the frame of the electron, on the occupations of the sites."""
    states = list(product(range(cutoff), repeat=n))
    index = {state: i for i, state in enumerate(states)}
    half = np.zeros((len(states),) * 2, complex)
    for state, i in index.items():
        # e^{iQ_b} moves the cloud by one site in the frame of the electron.
        half[index[state[1:] + state[:1]], i] -= H.t0 * np.exp(-1j * H.k)
        if state[0] + 1 < cutoff:
            half[index[(state[0] + 1, *state[1:])], i] += H.g * np.sqrt(state[0] + 1)
    return half + half.conj().T + np.diag(H.omega * np.sum(states, axis=1))


def test_strong_coupling_orders():
    # Exact three-site ring: the t₀² coefficient is the sum over virtual hops. The
    # Gaussian minimum keeps the Lang–Firsov band but not that term.
    exact, variational, second = [], [], []
    for t0 in (0.02, 0.01):
        H = operator.Polaron(0.7, 0.35, t0=t0)
        first, E2, Z = polaron.strong_coupling(H)
        best = minimizers.minimize(H, polaron.localized(3, H.g), tol=1e-11).checked()
        ground = np.linalg.eigvalsh(_exact_ring(H))[0]
        assert ground < best.objective <= first + 1e-14
        assert_allclose(polaron.residue(best.value), Z, rtol=20 * t0)
        exact.append((ground - first) / t0**2)
        variational.append((best.objective - first) / t0**2)
        second.append((E2 - first) / t0**2)
    # Linear extrapolation in t₀ removes the third-order term.
    assert_allclose(2 * exact[1] - exact[0], second[1], rtol=2e-3)
    assert second[1] < 2 * variational[1] - variational[0] < 0.9 * second[1]
    band = -2 * np.cos(0.7)
    assert_allclose(polaron.strong_coupling(operator.Polaron(0.7, 0.0)), [band, band, 1.0])
