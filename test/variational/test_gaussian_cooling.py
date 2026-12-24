"""Finite-time Gaussian channels of linear jump operators, and the cooling ladder of arXiv:2503.24330."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm
from scipy.integrate import solve_ivp

from gaussianx import fock
from gaussianx.gaussian import lindblad
from gaussianx.lattice import Lattice
from gaussianx.models import gaussian_cooling as gc
from gaussianx.operator import QuadraticFermion


def _fock_system(n, seed):
    """Random quadratic Hamiltonian and three linear jumps, as Nambu matrices and in Fock space."""
    c, cd = (np.asarray(ops, complex) for ops in fock.FermionFock(n).fermion_ops())
    C = np.concatenate([c, cd])
    rng = np.random.default_rng(seed)
    h, D, ell = (
        rng.normal(size=s) + 1j * rng.normal(size=s) for s in ((n, n), (n, n), (3, 2 * n))
    )
    h, D = (h + h.conj().T) / 2, (D - D.T) / 2
    h_f = np.block([[h, D], [D.conj().T, -h.T]])
    H = 0.5 * np.einsum("iab,ij,jbc->ac", C.conj().transpose(0, 2, 1), h_f, C)
    jumps = np.einsum("ai,ibc->abc", ell, C)
    return C, h_f, H, ell, jumps


def _covariance(C, rho):
    return np.einsum("iab,jcb,ca->ij", C, C.conj(), rho)


def test_channel_of_linear_jumps_matches_the_fock_space_master_equation():
    """Finite-time evolution, its steady state and its slowest rate, against the full Liouvillian."""
    with jax.enable_x64():
        n, dim, t = 2, 4, 1.7
        C, h_f, H, ell, jumps = _fock_system(n, seed=3)
        rates = np.array([0.3, 0.1, 0.2])
        one = np.eye(dim)
        # Row-major vectorization: A rho B -> kron(A, B^T).
        liouvillian = -1j * (np.kron(H, one) - np.kron(one, H.T))
        for r, L in zip(rates, jumps):
            LL = L.conj().T @ L
            liouvillian += r * (np.kron(L, L.conj()) - 0.5 * (np.kron(LL, one) + np.kron(one, LL.T)))

        M = lindblad.jump_matrix(ell[:, :n], ell[:, n:], rates)
        channel = lindblad.linear_channel(jnp.asarray(h_f), M, t)

        rho = np.zeros((dim, dim), complex)
        rho[0, 0], rho[3, 3], rho[0, 3], rho[3, 0] = 0.7, 0.3, 0.2j, -0.2j
        evolved = np.asarray(expm(jnp.asarray(liouvillian * t)) @ rho.ravel()).reshape(dim, dim)
        np.testing.assert_allclose(
            channel(jnp.asarray(_covariance(C, rho))), _covariance(C, evolved), atol=1e-12
        )

        levels, modes = np.linalg.eig(liouvillian)
        steady = modes[:, np.argmin(abs(levels))].reshape(dim, dim)
        np.testing.assert_allclose(
            channel.steady_state(), _covariance(C, steady / np.trace(steady)), atol=1e-11
        )
        rapidities = np.sort(-levels.real)
        # The slowest mode of the Liouvillian is linear in C and has half the rate of the covariance.
        np.testing.assert_allclose(channel.decay_rate(), 2 * rapidities[1] * t, rtol=1e-10)


def test_loss_and_gain_at_equal_rates_commute_with_the_evolution():
    """The factorization of Eq. 21, which fails for loss alone."""
    with jax.enable_x64():
        n, kappa, t = 3, 0.2, 1.3
        _, h_f, *_ = _fock_system(n, seed=5)
        h_f, eye, zero = jnp.asarray(h_f), np.eye(n), np.zeros((n, n))
        unitary = lindblad.unitary_channel(h_f, t)
        noise = lindblad.depolarizing_channel(kappa * t, n)
        both = lindblad.linear_channel(
            h_f, lindblad.jump_matrix(np.vstack([eye, zero]), np.vstack([zero, eye]), kappa), t
        )
        for order in (unitary.then(noise), noise.then(unitary)):
            np.testing.assert_allclose(order.X, both.X, atol=1e-13)
            np.testing.assert_allclose(order.Y, both.Y, atol=1e-13)
        loss = lindblad.jump_matrix(eye, zero, kappa)
        first = lindblad.linear_channel(jnp.zeros_like(h_f), loss, t)
        joint = lindblad.linear_channel(h_f, loss, t)
        assert np.abs(first.then(unitary).Y - joint.Y).max() > 1e-2


def _bloch(lattice, matrix):
    """Diagonal momentum blocks of a real-space Nambu matrix, and the largest entry outside them."""
    F = np.kron(np.eye(2), np.asarray(lattice.F_qr))
    K, n = lattice.n_cells, lattice.n_basis
    full = (F @ np.asarray(matrix) @ F.conj().T).reshape(2, K, n, 2, K, n)
    blocks = np.stack([full[:, i, :, :, i].reshape(2 * n, 2 * n) for i in range(K)])
    full = full.copy()
    full[:, np.arange(K), :, :, np.arange(K)] = 0
    return blocks, np.abs(full).max()


@pytest.mark.parametrize("theta", [np.pi / 3, 0.4])
def test_bloch_blocks_reproduce_the_real_space_ladder(theta):
    """Cooling cycles with noise in real space, resetting one leg, equal the momentum-space channel."""
    with jax.enable_x64():
        N, g, kappa = 6, 0.3, 0.02
        Deltas, times = np.array([0.9, 1.2]), np.array([[1.1, 2.3], [0.4, 1.9]])
        lattice = gc.ladder(N)
        q = jnp.asarray(lattice.q_grid[:, 0])
        bloch = gc.cooling_channel(theta, g, jnp.asarray(Deltas), jnp.asarray(times), q, kappa)

        swapped = gc.cooling_channel(
            theta, g, jnp.asarray(Deltas[::-1]), jnp.asarray(times), q, kappa, order=jnp.array([[1, 0], [1, 0]])
        )
        np.testing.assert_allclose(swapped.Y, bloch.Y, atol=1e-14)

        n = lattice.n_sites
        eye, zero = np.eye(n), np.zeros((n, n))
        noise = lindblad.jump_matrix(np.vstack([eye, zero]), np.vstack([zero, eye]), kappa)
        vacuum = jnp.diag(jnp.repeat(jnp.array([1.0, 0.0]), N))
        real = None
        for row in times:
            for Delta, t in zip(Deltas, row):
                H = QuadraticFermion.from_lattice(lattice, **gc.couplings(theta, g, Delta))
                blocks, rest = _bloch(lattice, H.H_f)
                assert rest < 1e-14
                np.testing.assert_allclose(gc.bloch_hamiltonian(theta, g, Delta, q), blocks, atol=1e-14)
                cycle = lindblad.linear_channel(H.H_f, noise, t).reset(np.arange(N) * 2, vacuum)
                real = cycle if real is None else real.then(cycle)
        chain = Lattice.rectangular((N,))
        for ours, reference in zip(bloch, real):
            blocks, rest = _bloch(chain, reference)
            assert rest < 1e-13
            np.testing.assert_allclose(ours, blocks, atol=1e-13)

        levels = jnp.linalg.eigvalsh(gc.system_hamiltonian(theta, q))
        np.testing.assert_allclose(levels[:, 1], gc.dispersion(theta, q), atol=1e-14)
        np.testing.assert_allclose(
            gc.energy(theta, q, gc.highest_state(theta, q)), gc.dispersion(theta, q), atol=1e-14
        )


@pytest.mark.parametrize("n_rungs", [1, 2, 3])
def test_couplings_to_other_cells(n_rungs):
    """Bloch blocks against the real-space ladder, and the weak-coupling rates against the exact channel."""
    with jax.enable_x64():
        N, theta, Delta, t = 6, 0.4, 0.9, 5.0
        rungs = jnp.asarray(np.random.default_rng(n_rungs).uniform(-1, 1, (2, n_rungs)))
        lattice = gc.ladder(N, n_rungs)
        q = jnp.asarray(lattice.q_grid[:, 0])
        for system in (1.0, 0.0):  # cooling, and dissipative state preparation
            H = QuadraticFermion.from_lattice(lattice, **gc.couplings(theta, 0.3, Delta, rungs, system))
            blocks, rest = _bloch(lattice, H.H_f)
            assert rest < 1e-14
            np.testing.assert_allclose(gc.bloch_hamiltonian(theta, 0.3, Delta, q, rungs, system), blocks, atol=1e-14)

            g = 1e-3
            kappa = 0.1 * g**2
            channel = gc.cooling_channel(
                theta, g, jnp.array([Delta]), jnp.array([[t]]), q, kappa, rungs=rungs, system=system
            )
            cooling, heating = gc.cycle_rates(theta, g, Delta, t, q, kappa, rungs, system)
            e = gc.relative_energy(theta, q, channel.steady_state())
            np.testing.assert_allclose(e, 2 * heating / (cooling + heating), atol=1e-3)
            for wrong_kappa, wrong_rungs in ((4 * kappa, rungs), (kappa, rungs[::-1])):
                cooling, heating = gc.cycle_rates(theta, g, Delta, t, q, wrong_kappa, wrong_rungs, system)
                assert jnp.abs(e - 2 * heating / (cooling + heating)).max() > 1e-2


@pytest.mark.parametrize("n_cells", [7, 8])
def test_half_momenta_sum_over_the_whole_chain(n_cells):
    q, count = gc.half_momenta(n_cells)
    full = Lattice.rectangular((n_cells,)).momenta[:, 0]
    assert count.sum() == n_cells
    np.testing.assert_allclose((count * np.cos(3 * q)).sum(), np.cos(3 * full).sum(), atol=1e-12)
    np.testing.assert_allclose((count * np.exp(np.cos(q))).sum(), np.exp(np.cos(full)).sum(), rtol=1e-12)
    with jax.enable_x64():
        # The filled chain: the average over the modes is the ratio of the total energies.
        theta, filled = 1.1, jnp.diag(jnp.array([0.0, 1.0]))
        e = gc.relative_energy(theta, jnp.asarray(q), filled)
        total = gc.energy(theta, jnp.asarray(full), filled).sum() / gc.dispersion(theta, jnp.asarray(full)).sum()
        np.testing.assert_allclose(gc.chain_energy(theta, q, count, e), 1 + total, rtol=1e-12)


def test_weak_coupling_rates():
    """One frequency at resonance and off resonance: rates and steady state of Eqs. 43 to 49."""
    with jax.enable_x64():
        theta, g, t = np.pi / 3, 1e-4, 20.0
        q = jnp.array([np.pi / 2, 0.0])
        eps, Delta = gc.dispersion(theta, q), jnp.ones(1)
        times = 2 * t * jax.random.uniform(jax.random.key(0), (4000, 1))
        channel = gc.cooling_channel(theta, g, Delta, times, q)
        cooling, heating = gc.averaged_rates(eps, g, Delta, t)
        np.testing.assert_allclose(channel.decay_rate() / 4000, cooling + heating, rtol=0.05)
        e = gc.energy(theta, q, channel.steady_state()) / eps + 1
        np.testing.assert_allclose(e, 2 * heating / (cooling + heating), rtol=0.05)


def test_mean_cycle_is_the_average_over_random_cycles():
    """The mean over times and frequencies equals a quadrature, and its steady state is the mean of random sequences."""
    with jax.enable_x64():
        theta, g, t, kappa = 0.5, 0.3, 2.0, 0.02
        q, Deltas = jnp.array([0.0, 0.3, 1.7]), jnp.array([0.8, 1.3])
        mean = gc.mean_cycle(theta, g, Deltas, t, q, kappa)
        Gamma = gc.highest_state(theta, q)
        x, w = np.polynomial.legendre.leggauss(40)
        expected = 0.0
        for tau, weight in zip(t * (x + 1), w / 4):
            for r in range(2):
                cycle = gc.cooling_channel(theta, g, Deltas, jnp.array([[tau]]), q, kappa, order=jnp.array([[r]]))
                expected = expected + weight * cycle(Gamma)
        np.testing.assert_allclose(mean(Gamma), expected, atol=1e-12)
        other_window = gc.mean_cycle(theta, g, Deltas, 0.9 * t, q, kappa)
        assert np.abs(other_window(Gamma) - expected).max() > 1e-3
        np.testing.assert_allclose(mean.then(mean)(Gamma), mean(mean(Gamma)), atol=1e-14)

        steady = mean.steady_state()
        np.testing.assert_allclose(mean(steady), steady, atol=1e-13)

        def sequence(key):
            times, order = jax.random.split(key)
            times = 2 * t * jax.random.uniform(times, (60, 2))
            order = jax.random.randint(order, (60, 2), 0, 2)
            return gc.cooling_channel(theta, g, Deltas, times, q, kappa, order)(Gamma)

        draws = jax.vmap(sequence)(jax.random.split(jax.random.key(0), 4000))
        error = np.std(draws, axis=0) / np.sqrt(4000)
        assert (np.abs(draws.mean(0) - steady) < 5 * error + 1e-12).all()


def test_edge_cases_of_the_inputs():
    """Zero-energy modes, integer momenta and one reset state per momentum."""
    with jax.enable_x64():
        q = jnp.array([0.0, jnp.pi])
        highest = gc.highest_state(jnp.pi / 4, q)
        np.testing.assert_allclose(highest[1], 0.5 * np.eye(2), atol=1e-12)
        np.testing.assert_allclose(gc.energy(jnp.pi / 4, q, highest), [np.sqrt(2), 0.0], atol=1e-12)
        np.testing.assert_allclose(gc.relative_energy(jnp.pi / 4, q, highest), [2.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            gc.bloch_hamiltonian(0.3, 0.1, 0.9, jnp.array([0])), gc.bloch_hamiltonian(0.3, 0.1, 0.9, jnp.array([0.0]))
        )
        E, U = jnp.linalg.eigh(gc.bloch_hamiltonian(0.3, 0.1, 0.9, jnp.array([0.4, 1.1])))
        baths = jnp.stack([jnp.diag(jnp.array([1.0 - n, n])) for n in (0.0, 0.3)])
        together = lindblad.random_time_channel(E, U, 3.0, 0.01, [0], baths)
        single = [lindblad.random_time_channel(E[i], U[i], 3.0, 0.01, [0], baths[i]) for i in range(2)]
        np.testing.assert_allclose(together.Y, jnp.stack([x.Y for x in single]), atol=1e-13)
        # One Hamiltonian with several bath states
        shared = lindblad.random_time_channel(E[0], U[0], 3.0, 0.01, [0], baths)
        np.testing.assert_allclose(shared.steady_state()[0], single[0].steady_state(), atol=1e-12)


def test_driven_channel_solves_the_master_equation_in_second_order():
    """Time-dependent Hamiltonian with linear jumps, against an ODE solver for the covariance."""
    rng = np.random.default_rng(3)
    n = 2

    def nambu():
        A, B = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
        A, B = (A + A.conj().T) / 2, (B - B.T) / 2
        return np.block([[A, B], [-B.conj(), -A.conj()]])

    h0, h1 = nambu(), nambu()
    M = np.asarray(lindblad.jump_matrix(rng.normal(size=(3, n)), rng.normal(size=(3, n)), 0.2))
    A = M + np.roll(M.T, (n, n), axis=(0, 1))
    Gamma, T = np.diag([1.0, 0.0, 0.0, 1.0]).astype(complex), 1.5

    def rhs(t, y):
        G = -1j * (h0 + np.cos(2 * t) * h1) - 0.5 * A
        y = y.reshape(2 * n, 2 * n)
        return (G @ y + y @ G.conj().T + M).ravel()

    expected = solve_ivp(rhs, (0, T), Gamma.ravel(), rtol=1e-11, atol=1e-12).y[:, -1].reshape(2 * n, 2 * n)
    with jax.enable_x64():

        def hamiltonian(x):
            return h0 + x * h1

        def error(steps):
            times = (np.arange(steps) + 0.5) * T / steps
            channel = lindblad.driven_channel(hamiltonian, jnp.cos(2 * times), T / steps, jnp.asarray(M))
            return np.abs(channel(Gamma) - expected).max()

        coarse, fine = error(50), error(200)
        # Several jump matrices for one Hamiltonian.
        rates = jnp.array([0.0, 1.0])[:, None, None] * M
        batch = lindblad.driven_channel(hamiltonian, jnp.ones(3), 0.5, rates)
        single = lindblad.linear_channel(jnp.asarray(h0 + h1), jnp.asarray(M), 1.5)
        np.testing.assert_allclose(batch(Gamma)[1], single(Gamma), atol=1e-12)
        # A Hamiltonian in single precision with a time step in double precision.
        mixed = lindblad.driven_channel(lambda x: jnp.asarray(h0, jnp.complex64), jnp.ones(3), jnp.full(3, 0.5))
        np.testing.assert_allclose(mixed(Gamma), lindblad.unitary_channel(h0, 1.5)(Gamma), atol=1e-5)
    assert fine < 2e-4
    np.testing.assert_allclose(coarse / fine, 16, rtol=0.05)


def test_driven_cycle_with_a_smooth_pulse_prepares_the_gibbs_state():
    """Demkov-Kunike pulse (`2611.07021`): one cycle from the maximally mixed state, with and without noise."""
    with jax.enable_x64():
        theta, beta, q = 1.0, 3.0, jnp.array([0.0, 1.1, 2.9])
        tau, K, steps = beta / np.pi, 16.0, 4000
        x = ((np.arange(steps) + 0.5) / steps * 2 - 1) * K
        B = 1.4 + 6 / beta
        gs, Deltas = 0.5 * np.hypot(B, 0.5 / tau) / np.cosh(x), B * (1 - np.tanh(x))
        epsilon = gc.dispersion(theta, q)
        for kappa in (0.0, 0.01):
            cycle = gc.driven_cycle(theta, jnp.asarray(gs), jnp.asarray(Deltas), 2 * K * tau / steps, q, kappa)
            energy = gc.energy(theta, q, cycle(0.5 * jnp.eye(2)))
            expected = -epsilon * jnp.tanh(beta * epsilon / 2) * jnp.exp(-4 * kappa * K * tau)
            np.testing.assert_allclose(energy, expected, atol=1e-5)


def test_occupied_bath():
    """Mean cycle with a thermal bath against a quadrature over driven cycles, and the Gibbs state it approaches."""
    with jax.enable_x64():
        theta, g, t, kappa, beta = 1.0, 0.3, 2.0, 0.02, 2.0
        q, Deltas = jnp.array([0.0, 0.3, 1.7]), jnp.array([0.8, 1.3])
        nu = 1 / (jnp.exp(beta * Deltas) + 1)
        Gamma = gc.highest_state(theta, q)
        x, w = np.polynomial.legendre.leggauss(30)
        expected = 0.0
        for tau, weight in zip(t * (x + 1), w / 4):
            for Delta, occupation in zip(Deltas, nu):
                cycle = gc.driven_cycle(theta, jnp.full(1, g), Delta[None], tau, q, kappa, occupation)
                expected = expected + weight * cycle(Gamma)
        np.testing.assert_allclose(gc.mean_cycle(theta, g, Deltas, t, q, kappa, nu)(Gamma), expected, atol=1e-12)

        for occupation in (0.0, nu):
            blocks = gc.mean_cycle(theta, g, Deltas, t, q, kappa, occupation)
            one = gc.mean_cycle(theta, g, Deltas, t, q[1], kappa, occupation)
            np.testing.assert_allclose(one(Gamma[1]), blocks(Gamma)[1], atol=1e-13)

        epsilon, errors = gc.dispersion(theta, q), []
        for t in (100.0, 200.0):
            Deltas = jnp.linspace(0.1, 1.8, 1024)
            nu = 1 / (jnp.exp(beta * Deltas) + 1)
            steady = gc.mean_cycle(theta, 0.5 / t, Deltas, t, q, bath_occupation=nu).steady_state()
            errors.append(np.abs(gc.energy(theta, q, steady) / epsilon + jnp.tanh(beta * epsilon / 2)).max())
        assert errors[1] < 0.6 * errors[0] < 0.02
