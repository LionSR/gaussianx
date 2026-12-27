"""Tests of `gaussianx.models.topological_wqed` with finite waveguides and the closed forms of arXiv:1811.04390."""

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.models.topological_wqed import SSHBath, dipolar_spin_chain, scattering, ssh_hamiltonian
from gaussianx.observable import resolvent


def test_bloch_waves_diagonalize_a_ring():
    """In a ring of one cell both bonds join the same two cavities."""
    bath = SSHBath(J=1.3, delta=0.2)
    for n in (1, 2, 7):
        k = 2 * np.pi * np.arange(n) / n
        waves = np.exp(1j * np.outer(np.arange(n), k))
        H = ssh_hamiltonian(bath, n, periodic=True)
        np.testing.assert_allclose(H[::2, 1::2] @ waves, waves * bath.bloch(k), atol=1e-14)
        np.testing.assert_array_equal(H[::2, ::2] + H[1::2, 1::2], 0)


@pytest.mark.parametrize("delta", [0.3, -0.3])
def test_greens_functions_match_a_long_ring(delta):
    x, bath = np.arange(-2, 3), SSHBath(delta=delta)
    energies, states = np.linalg.eigh(ssh_hamiltonian(bath, 400, periodic=True))
    for z in (0.25 + 0.15j, -1.4 + 0.08j, 2.5 + 0.05j, 0.25 - 0.15j, -1.4 - 0.08j):
        row = (states[0] / (z - energies)) @ states.T
        # Above the real axis every continuation is on the physical sheet, below it those through a gap.
        for interval in range(5) if z.imag > 0 else (0, 2, 4):
            np.testing.assert_allclose(bath.greens(z, x, interval), [row[2 * x], row[2 * x + 1]], atol=1e-12)


@pytest.mark.parametrize("separation, parity", [(0, None), (-2, 1), (-1, -1), (0, 1), (1, -1)])
def test_decay_matches_a_ring(separation, parity):
    """Bound states, unstable poles and branch cuts of one emitter and of pairs, in both topological phases."""
    n, g, t = 60, 0.4, np.array([0.0, 2.0, 8.0, 40.0])
    state = np.array([1.0]) if parity is None else np.array([1, parity]) / np.sqrt(2)
    start = jnp.zeros(2 * n + state.size, complex).at[: state.size].set(state)
    for delta in (0.5, -0.5):
        for detuning in (-2.5, 0.0, 1.5):
            sites = [n, n + 2 * separation + 1][: state.size]
            ring = ssh_hamiltonian(SSHBath(delta=delta), n, [(site, detuning, g) for site in sites], periodic=True)
            exact = fock.evolve(ring, start, t)[:, : state.size] @ state
            parts = resolvent.decompose(SSHBath(1.0, delta, separation, parity), detuning, g)
            np.testing.assert_allclose(parts.amplitude(t), exact, atol=1e-10)


def test_disorder_and_the_protected_middle_state():
    """Disorder of the bonds keeps the middle state at zero energy, on one side of the emitter and on one sublattice."""
    n, cell, bath, noise = 41, 20, SSHBath(delta=0.2), np.random.default_rng(7).uniform(-0.25, 0.25, 82)
    H = ssh_hamiltonian(bath, n, [(2 * cell, 0.1, 0.4)], onsite=noise)
    np.testing.assert_array_equal(jnp.diag(H), [0.1, *noise])

    energies, states = np.linalg.eigh(ssh_hamiltonian(bath, n, [(2 * cell, 0.0, 0.4)], bonds=noise))
    middle = np.argmax(np.abs(states[0]))
    a, b = states[1::2, middle], states[2::2, middle]
    np.testing.assert_allclose([energies[middle], *a, *b[:cell]], 0, atol=1e-13)
    # The amplitudes of the two bonds of every cavity A cancel.
    within, between = noise[::2] - 1.2, noise[1::2] - 0.8
    np.testing.assert_allclose(b[cell + 1 :] * within[cell + 1 :], -b[cell:-1] * between[cell:-1], atol=1e-13)
    np.testing.assert_allclose(b[cell] * within[cell], -0.4 * states[0, middle], atol=1e-13)


def test_critical_detunings_of_a_pair():
    """Where the divergence of the Green's function cancels at a band edge, the state exists on one side (S18, S19)."""
    g = 0.8
    for delta, x in ((0.5, 0), (-0.5, 0), (0.5, 1)):
        pair, denominator = SSHBath(1.0, delta, x, parity=1), 2 * (1 - delta**2)
        outer = 2 - g**2 * (2 * x + 1 - delta) / denominator
        middle = (-1) ** x * (2 * delta + g**2 * ((2 * x + 1) * delta - 1) / denominator)
        _, above = resolvent.bound_states(pair, outer + 0.01, g)
        _, below = resolvent.bound_states(pair, outer - 0.01, g)
        assert above[2] > 0 == below[2]
        # The divergence that vanishes is the one at 2 (-1)^x delta.
        exists = np.array([resolvent.bound_states(pair, middle + shift, g)[1][1] > 0 for shift in (-0.01, 0.01)])
        np.testing.assert_array_equal(exists, [True, False] if (-1) ** x * delta > 0 else [False, True])


def test_power_law_at_a_band_edge():
    """The cut of the band edge at the detuning gives the slowest part of the decay, which falls as t^-3 (Sec. S2)."""
    g, delta, t = 0.2, 0.5, np.array([200.0, 1000.0])
    cut = resolvent.decompose(SSHBath(delta=delta), -2.0, g).cuts(t)[:, 0]
    np.testing.assert_allclose(jnp.abs(cut) ** 2 * t**3, (1 - delta**2) / (np.pi * g**4), rtol=2e-3)


def test_collective_decay_depends_on_the_topological_phase():
    """Eq. (19): the phase of the Bloch wave enters the collective decay of emitters on different sublattices."""
    energy = np.array([1.3, 1.65, -1.2, -1.8])
    for delta in (0.5, -0.5):
        k = np.arccos((energy**2 - 2 * (1 + delta**2)) / (2 * (1 - delta**2)))
        phase = jnp.angle(SSHBath(delta=delta).bloch(k))
        single = resolvent.retarded(SSHBath(delta=delta), energy).imag
        for x in range(-2, 3):
            plus, minus = (resolvent.retarded(SSHBath(1.0, delta, x, p), energy).imag for p in (1, -1))
            np.testing.assert_allclose((plus + minus) / 2, single, atol=1e-13)
            np.testing.assert_allclose((plus - minus) / 2, single * np.sign(energy) * np.cos(k * x - phase), atol=1e-13)


@pytest.mark.parametrize("delta", [0.5, -0.5])
@pytest.mark.parametrize("band", [1, -1])
def test_scattering_matches_the_published_formulas(delta, band):
    """Eqs. (20) and (21), which hold for photons that move to the right, and the conservation of the probability.

    One emitter reflects every photon at the edges of the bands.
    """
    J, detuning = 1.3, 1.9 * band
    k = np.concatenate([np.linspace(0.3, np.pi - 0.3, 9), -np.linspace(0.3, np.pi - 0.3, 9)])
    right = band * np.sin(k) < 0
    f = np.asarray(SSHBath(J, delta).bloch(k))
    omega, phase, resonance = np.abs(f), np.angle(f), band * np.abs(f) - detuning

    g = 0.4
    for alpha in (0.0, 0.3, 1.0):
        mixed = alpha * (1 - alpha)
        t, r = scattering(SSHBath(J, delta), k, detuning, [[g * alpha, g * (1 - alpha)]], band=band)
        numerator = 2j * J * (1 - delta) * np.sin(k) * (J * (1 + delta) * resonance - g**2 * mixed)
        denominator = 2j * J**2 * (1 - delta**2) * resonance * np.sin(k)
        denominator += g**2 * omega * (2 * mixed * (np.exp(-1j * phase) - band) + band)
        np.testing.assert_allclose(t[right], (numerator / denominator)[right], atol=1e-12)
        np.testing.assert_allclose(jnp.abs(t) ** 2 + jnp.abs(r) ** 2, 1, atol=1e-12)
    t, r = scattering(SSHBath(J, delta), np.array([0.0, np.pi]), detuning, [[g, 0.0]], band=band)
    np.testing.assert_allclose([jnp.abs(t), jnp.abs(r)], [[0, 0], [1, 1]], atol=1e-12)

    g, free = 0.1, 2 * J**2 * (1 - delta**2) * resonance * np.sin(k)
    for x in (0, 2, 3):
        t, r = scattering(SSHBath(J, delta, separation=x), k, detuning, g * np.eye(2), band=band)
        decay = (g**2 * omega) ** 2 * np.exp(2j * (k * x - phase))
        np.testing.assert_allclose(
            t[right], (free**2 / (decay - (g**2 * omega + 1j * band * free) ** 2))[right], atol=1e-12
        )
        np.testing.assert_allclose(jnp.abs(t) ** 2 + jnp.abs(r) ** 2, 1, atol=1e-12)


def test_complex_couplings():
    """The scattering conserves the probability, and the matrix of a finite waveguide is Hermitian."""
    k, coupling = np.linspace(0.3, 2.8, 5), [[0.3 + 0.2j, -0.4j], [0.1, 0.5j]]
    t, r = scattering(SSHBath(separation=1), k, 1.3, coupling)
    np.testing.assert_allclose(jnp.abs(t) ** 2 + jnp.abs(r) ** 2, 1, atol=1e-12)
    H = ssh_hamiltonian(SSHBath(), 2, [(1, 0.1, 0.3j)])
    np.testing.assert_array_equal(H[0], [0.1, 0, 0.3j, 0, 0])
    np.testing.assert_array_equal(H, H.conj().T)


@pytest.mark.parametrize("delta", [0.3, -0.3])
def test_dipolar_spin_chain(delta):
    """Eq. (16) with Pauli matrices, and its couplings (15) from the Green's function in the middle of the gap."""
    n, g, bath = 3, 0.4, SSHBath(1.3, delta)
    H = fock.to_dense(dipolar_spin_chain(bath, n, g), fock.SpinFock(2 * n))
    x, y, _ = (np.stack(op) for op in fock.SpinFock(2 * n).spin_ops(pauli=True))
    expected = 0
    for i in range(n):
        for j in range(n):
            coupling = g**2 * bath.greens(0j, j - i, 2)[1].real
            expected = expected + coupling / 2 * (x[2 * i] @ x[2 * j + 1] + y[2 * i] @ y[2 * j + 1])
    np.testing.assert_allclose(H, expected, atol=1e-15)
