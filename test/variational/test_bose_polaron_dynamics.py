"""Bose polaron interaction quenches of Shchadilova, Schmidt, Grusdt & Demler (arXiv:1604.06469v1)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models.bose_polaron import quench_dynamics as qd
from gaussianx.observable import spectra


@pytest.fixture(scope="module")
def model():
    with jax.enable_x64():
        yield qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=96)


def test_regularization_resonance_shift_and_two_body_limit(model):
    with jax.enable_x64():
        ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=96)
        # Eq. (2): the quadrature integrates the constant counterterm exactly.
        np.testing.assert_allclose(1.0 / ideal.g_bare(0.0), -ideal.mu_red * 20.0 / math.pi**2, rtol=1e-13)
        # Without boson repulsion W = 1 and Omega = k^2 / 2 mu, so the resonance does not move.
        np.testing.assert_allclose(ideal.a0_inv(), 0.0, atol=1e-13)
        np.testing.assert_allclose(ideal.polaron_energy(-4.0), -math.pi, rtol=1e-12)
        # Value read from the green lines of the published Fig. 1 (fit of 4 pi / (1/a - 1/a0)): 1.2859.
        np.testing.assert_allclose(model.a0_inv(), 1.2859, atol=2e-4)

        # The two-body bound state at a sharp cutoff obeys 1/a = (2/pi) kappa arctan(Lambda / kappa).
        inv_a = jnp.linspace(0.5, 6.0, 12)
        kappa = jnp.sqrt(-2.0 * ideal.mu_red * jax.vmap(ideal.dimer_energy)(inv_a))
        np.testing.assert_allclose(2.0 / math.pi * kappa * jnp.arctan(20.0 / kappa), inv_a, rtol=1e-10)
        np.testing.assert_allclose(jax.vmap(ideal.bound_state_energy)(inv_a), -(kappa**2), rtol=1e-12)
        wide = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=2000.0, n_k=400)
        np.testing.assert_allclose(wide.dimer_energy(2.0), -4.0, rtol=2e-3)
        assert np.isnan(ideal.dimer_energy(-2.0)) and np.isnan(model.bound_state_energy(-2.0))

        # At vanishing density the lowest single-excitation level is the dimer.
        dilute = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=96, n0=1e-9)
        np.testing.assert_allclose(qd.chevy_levels(dilute, 3.0)[0][0], dilute.dimer_energy(3.0), rtol=1e-8)


def test_coherent_quench_is_exact_for_any_step(model):
    with jax.enable_x64():
        coarse = qd.coherent_quench(model, 4.0, t_max=2.0, n_steps=40)
        fine = qd.coherent_quench(model, 4.0, t_max=2.0, n_steps=1600)
        np.testing.assert_allclose(coarse.overlap, fine.overlap[::40], atol=1e-11)
        np.testing.assert_allclose(coarse.phonon_number, fine.phonon_number[::40], atol=1e-10)
        assert float(fine.energy_drift) < 1e-10
        assert coarse.overlap[0] == 1.0 and coarse.phonon_number[0] == 0.0

        # Both ansatzes start as N_ph = g^2 n sum_k W_k^2 t^2 and the single excitation stays below one.
        t = 1.0e-3
        leading = model.g_bare(-2.0) ** 2 * model.n0 * jnp.sum(model.phase_weights * model.W**2) * t**2
        short = qd.coherent_quench(model, -2.0, t_max=t, n_steps=4)
        chevy = qd.chevy_quench(model, -2.0, short.times)
        np.testing.assert_allclose(short.phonon_number[-1], leading, rtol=5e-3)
        np.testing.assert_allclose(chevy.phonon_number[1:], short.phonon_number[1:], rtol=1e-4)
        repulsive = qd.coherent_quench(model, 4.0, t_max=4.0, n_steps=800)
        assert float(repulsive.phonon_number.max()) > 2.0
        assert float(qd.chevy_quench(model, 4.0, repulsive.times).phonon_number.max()) <= 1.0

        batched = jax.jit(jax.vmap(lambda x: qd.coherent_quench(model, x, t_max=2.0, n_steps=40).overlap))
        np.testing.assert_allclose(batched(jnp.array([-2.0, 4.0]))[1], coarse.overlap, atol=1e-11)


def test_single_excitation_moments(model):
    with jax.enable_x64():
        g = model.g_bare(2.0)
        energies, weights = qd.chevy_levels(model, 2.0)
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-13)
        np.testing.assert_allclose(weights @ energies, g * model.n0, rtol=1e-12)
        second = g**2 * (model.n0**2 + model.n0 * jnp.sum(model.phase_weights * model.W**2))
        np.testing.assert_allclose(weights @ energies**2, second, rtol=1e-12)


def _bound_mode(model, inv_a):
    """Frequency of the normal mode of Eq. (5) built on the bound state of the quadratic form H_q."""
    H_q, H_p, _, _ = (np.asarray(x) for x in model.hamiltonian_blocks(inv_a))
    levels, states = np.linalg.eigh(H_q)
    assert levels[0] < 0.0 < levels[1]
    squares, modes = np.linalg.eig(H_p @ H_q)
    overlap = np.abs(states[:, 0] @ modes) / np.linalg.norm(modes, axis=0)
    return math.sqrt(squares[np.argmax(overlap)].real)


def test_spectral_lines_follow_the_polaron_branch_and_the_bound_mode(model):
    with jax.enable_x64():
        dt, eta = 0.005, 0.05
        omega = jnp.linspace(-30.0, 15.0, 9001)

        def lines(inv_a, floor):
            trajectory = qd.coherent_quench(model, inv_a, t_max=80.0, n_steps=16000)
            A = np.asarray(spectra.absorption(trajectory.overlap, dt, eta=eta, omega_grid=omega)[1])
            peak = (A[1:-1] > A[:-2]) & (A[1:-1] > A[2:]) & (A[1:-1] > floor * A.max())
            return np.asarray(omega)[1:-1][peak]

        np.testing.assert_allclose(lines(-2.0, 0.5), [model.polaron_energy(-2.0)], atol=0.02)

        # A ladder of bound excitations hangs below the repulsive polaron (Fig. 2(c)).
        spacing = _bound_mode(model, 2.5)
        ladder = model.polaron_energy(2.5) - spacing * np.arange(6)[::-1]
        np.testing.assert_allclose(lines(2.5, 0.15), ladder, atol=0.02)
        # Eq. (7) keeps one excitation on top of the polaron and drops the pair terms of Eq. (1):
        # it gives 7.11 where the equations of motion oscillate at 6.73.
        np.testing.assert_allclose(spacing, 6.7324, atol=2e-3)
        np.testing.assert_allclose(model.bound_state_energy(2.5), -7.1111, atol=2e-3)


def test_coherent_state_is_unstable_between_the_bare_and_shifted_resonance(model):
    with jax.enable_x64():

        def growth_rate(inv_a):
            H_q, H_p, _, _ = model.hamiltonian_blocks(inv_a)
            return math.sqrt(max(0.0, -float(jnp.linalg.eigvals(H_p @ H_q).real.min())))

        assert growth_rate(-2.0) < 1e-4 and growth_rate(4.0) < 1e-4
        rate = growth_rate(0.5)
        assert 0.9 < rate < 1.0
        late = qd.coherent_quench(model, 0.5, t_max=12.0, n_steps=120).phonon_number
        np.testing.assert_allclose(jnp.log(late[-1] / late[-21]) / 2.0, 2.0 * rate, rtol=2e-2)


def test_tmatrix_spectra_match_single_excitation_and_conserve_weight():
    with jax.enable_x64():
        ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=64)
        inv_a, eta = jnp.array([-2.0, 0.0, 2.5]), 0.25
        omega = jnp.linspace(-20.0, 20.0, 41)
        z = omega + 1j * eta
        scale = ideal.mu_red / (2.0 * math.pi)

        # The exact angular integral against Gauss-Legendre quadrature, and its p -> 0 limit.
        c, wc = np.polynomial.legendre.leggauss(400)
        k = np.asarray(ideal.k)[:, None]
        brute = np.sum(ideal.phase_weights * (0.5 * (wc / (3.0 + 0.7j - k**2 - (1.3**2 - 2.6 * k * c) / 2)).sum(-1) + 1.0 / k[:, 0] ** 2))
        np.testing.assert_allclose(qd.pair_propagator(ideal, 3.0 + 0.7j, 1.3), brute, rtol=1e-12)
        np.testing.assert_allclose(qd.pair_propagator(ideal, z, 1e-7), qd.pair_propagator(ideal, z), atol=1e-13)

        # In vacuum the T-matrix pole is the dimer at the cutoff.
        np.testing.assert_allclose(scale * 3.0, qd.pair_propagator(ideal, ideal.dimer_energy(3.0) + 0j).real, rtol=1e-10)

        # Eq. (8) is the bare T-matrix with the impurity in the pair shifted by g n0, on the same quadrature.
        for x in inv_a:
            energies, weights = qd.chevy_levels(ideal, x)
            single = (eta / math.pi / ((omega[:, None] - energies) ** 2 + eta**2)) @ weights
            shifted = 1.0 / (z - ideal.n0 / (scale * x - qd.pair_propagator(ideal, z - ideal.g_bare(x) * ideal.n0)))
            np.testing.assert_allclose(-shifted.imag / math.pi, single, atol=1e-12)
        bare = qd.tmatrix_spectra(ideal, inv_a, omega, eta=eta)
        assert np.abs(bare - qd.tmatrix_spectra(ideal, inv_a, omega, eta=eta, batch_size=2)).max() < 1e-14

        # The first self-consistent iteration is causal, carries unit weight and binds the attractive polaron more.
        dressed = qd.tmatrix_spectra(ideal, inv_a, omega, eta=eta, self_consistent=True)
        assert float(dressed.min()) > 0.0
        np.testing.assert_allclose(math.pi * 1e7 * qd.tmatrix_spectra(ideal, inv_a, jnp.zeros(1), eta=1e7, self_consistent=True), 1.0, rtol=1e-5)
        assert np.all(omega[jnp.argmax(dressed, axis=1)] < omega[jnp.argmax(bare, axis=1)])
        with pytest.raises(ValueError, match="ideal condensate"):
            qd.tmatrix_spectra(qd.BosePolaronQuenchModel.build(a_bb=0.05, n_k=32), inv_a, omega, eta=eta)
