"""Site order, path weights and energy conventions across lattice models."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx import fock, operator, transformations, vqs
from gaussianx.lattice import Lattice, PeriodicLattice
from gaussianx.models.vmg_trajectories import DrivenBoseHubbardSpec
from gaussianx.models.wigner_vmg import KerrLatticeSpec


def _star():
    return Lattice.from_unit_cell(
        [[1.0]],
        (1,),
        basis=[[0], [0.25], [0.5], [0.75]],
        bonds=[(0, j, (0,)) for j in (1, 2, 3)],
    )


def test_kitaev_star_has_three_anticommuting_bonds():
    star = _star()
    strengths = np.array([0.3, -0.5, 0.7])
    exchange = np.stack([np.diag(row) for row in np.diag(strengths)])
    H = operator.SpinHamiltonian.from_lattice(star, exchange=exchange)
    matrix = fock.to_dense(H, fock.SpinFock(4))
    # X, Y and Z anticommute on the central spin. Each bond squares to K_a².
    energy = np.linalg.norm(strengths)
    assert_allclose(
        np.linalg.eigvalsh(matrix), [-energy] * 8 + [energy] * 8, rtol=0, atol=1e-14
    )


def test_chiral_exchange_reverses_the_spin_wave_velocity():
    n = 5
    wave_number = 2 * np.pi * np.arange(n) / n
    waves = np.exp(1j * np.outer(np.arange(n), wave_number)) / np.sqrt(n)
    # D (S_i^x S_j^y - S_i^y S_j^x) moves one flipped spin from i to j with -iD/2.
    exchange = np.array([[0, -0.6, 0], [0.6, 0, 0], [0, 0, 0]])
    for step in (1, -1):
        ring = Lattice.from_unit_cell([[1]], (n,), bonds=[(0, 0, (step,))])
        H = operator.SpinHamiltonian.from_lattice(ring, exchange=exchange, pauli=False)
        matrix = fock.to_dense(H, fock.SpinFock(n, n_up=1))
        band = -0.6 * np.sin(step * wave_number)
        assert_allclose(matrix @ waves, waves * band, rtol=0, atol=2e-15)


def test_chiral_energy_measures_the_relative_spin_angle():
    dimer = Lattice.from_unit_cell([[1]], (2,), pbc=False, bonds=[(0, 0, (1,))])
    exchange = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    H = operator.SpinHamiltonian.from_lattice(dimer, exchange=exchange)
    ref = vqs.SpinCoherent.aligned(2, "+x")

    def energy(angles):
        rotation = transformations.CartanPhase(jnp.zeros((2, 2)), ell=angles)
        return vqs.NonGaussian(ref, rotation).expect(H)

    # X₀Y₁ - Y₀X₁ is the sine of the relative angle in the xy plane.
    value, gradient = jax.value_and_grad(energy)(jnp.array([-0.2, 0.7]))
    assert_allclose(value, np.sin(0.9), rtol=0, atol=1e-14)
    assert_allclose(gradient, [-np.cos(0.9), np.cos(0.9)], rtol=0, atol=1e-14)


def test_frustrated_four_spin_ring():
    # Opposite sites form spins A and B. The four nearest-neighbor bonds
    # give A.B and the two diagonals give (A² + B² - 3)/2.
    ring = Lattice.rectangular((4,), shells=2)
    J, J2, field = 1.0, 0.37, 0.11
    exchange = (-J, -J2)
    H = operator.SpinHamiltonian.from_lattice(
        ring, J_xy=exchange, J_zz=exchange, h=(0, 0, field), pauli=False
    )
    expected = []
    for a in (0, 1):
        for b in (0, 1):
            pair = a * (a + 1) + b * (b + 1)
            for s in range(abs(a - b), a + b + 1):
                energy = (J * (s * (s + 1) - pair) + J2 * (pair - 3)) / 2
                expected.extend(energy - field * np.arange(-s, s + 1))
    energies = np.linalg.eigvalsh(fock.to_dense(H, fock.SpinFock(4)))
    assert_allclose(energies, sorted(expected), rtol=0, atol=2e-14)


def test_open_spring_chain_has_a_translation_mode():
    n = 7
    chain = Lattice.rectangular((n,), pbc=False)
    H = operator.Harmonic.from_lattice(chain, omega_sq=0.0, coupling=0.7)
    # Free ends give standing waves with k = pi m / n.
    expected = 4 * 0.7 * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2
    assert_allclose(np.linalg.eigvalsh(H.h_b[:n, :n]), expected, rtol=0, atol=1e-14)
    assert_allclose(H.h_b[n:, n:], np.eye(n))


def test_complex_hopping_shifts_the_ring_momenta():
    ring = PeriodicLattice.chain(5)
    q = 2 * np.pi * np.arange(5) / 5
    phase, twist = 0.4, -0.15
    t = 0.8 * np.exp(1j * phase)
    waves = np.exp(1j * np.outer(np.arange(5), q)) / np.sqrt(5)
    band = -1.6 * np.cos(q - phase - twist)
    for hopping in (t, (t, t.conjugate()), (t + 0.1, t.conjugate() - 0.1)):
        H = operator.BoseHubbard.from_lattice(ring, U=0, t=hopping, A_vec=twist)
        assert_allclose(H.t @ waves, waves * band, rtol=0, atol=2e-15)
        assert_allclose(ring.dispersion(hopping, A_vec=twist), band, rtol=0, atol=2e-15)

    # A single bond has no flux. Two periodic paths interfere on a two-site ring.
    dimer = PeriodicLattice.dimer()
    pair = PeriodicLattice.hypercube((2,))
    for lat, energy in ((dimer, 0.8), (pair, 1.6 * np.cos(phase))):
        H = operator.QuadraticFermion.from_lattice(lat, t=t)
        assert_allclose(H.H_f, H.H_f.conj().T)
        assert_allclose(
            np.linalg.eigvalsh(H.H_f[:2, :2]), [-energy, energy], atol=1e-15
        )
        assert_allclose(lat.dispersion(t), [-energy, energy], atol=1e-15)


def test_oriented_pairing_and_normal_ordering_in_fock_space():
    dimer = Lattice.rectangular((2,), pbc=False)
    delta = 0.4 + 0.2j
    h = -0.8 * np.exp(0.3j)
    H = operator.QuadraticFermion.from_lattice(
        dimer, t=0.8, A_vec=[0.3], pairing=delta, mu=[0.2, 0.3]
    )
    # |00>, |01>, |10>, |11>. The empty state has zero diagonal energy.
    expected = [
        [0, 0, 0, delta.conjugate()],
        [0, -0.3, h, 0],
        [0, h.conj(), -0.2, 0],
        [delta, 0, 0, -0.5],
    ]
    assert_allclose(fock.to_dense(H, fock.FermionFock(2)), expected, rtol=0, atol=1e-15)
    chain = Lattice.rectangular((6,), pbc=False)
    kitaev = operator.QuadraticFermion.from_lattice(chain, t=1.0, pairing=1.0)
    assert_allclose(
        np.linalg.eigvalsh(kitaev.H_f), [-2] * 5 + [0, 0] + [2] * 5, rtol=0, atol=1e-14
    )


def test_local_phase_rotation_of_a_paired_ring():
    ring = Lattice.from_unit_cell([[1]], (4,), bonds=[(0, 0, (1,))])
    model = operator.QuadraticFermion.from_lattice
    uniform = model(ring, t=0.8, pairing=0.3)
    # A hop creates one particle and removes one. A pair creates both.
    u = np.exp(1j * np.array([0.3, -0.5, 0.1, 0.7]))
    v = np.roll(u, -1)
    rotated = model(
        ring, t=(0.8 * v * u.conj())[:, None], pairing=(0.3 * u * v)[:, None]
    )
    gauge = np.diag(np.r_[u, u.conj()])
    assert_allclose(
        rotated.H_f, gauge @ uniform.H_f @ gauge.conj().T, rtol=0, atol=1e-15
    )


def test_density_interaction_retains_the_background_energy():
    dimer = Lattice.rectangular((2,))
    H = operator.spinless_t_v(dimer, V=2.0, t=0.7, offset=-0.5)
    # Empty and full configurations have energy V/4. The one-particle
    # sector has diagonal -V/4 and one hopping across the periodic pair.
    matrix = fock.to_dense(H, fock.FermionFock(2))
    assert_allclose(np.linalg.eigvalsh(matrix), [-1.2, 0.2, 0.5, 0.5], atol=1e-15)


def test_sublattice_interactions_in_a_hubbard_sweep():
    lat = Lattice.from_unit_cell([[1.0]], (2,), basis=[[0.0], [0.5]])
    occupied = jnp.eye(4)[:, :3]
    state = vqs.SpinSlater(down=occupied, up=occupied)

    def energy(u):
        H = operator.Hubbard.from_lattice(lat, U=(u, 2 * u), mu=(0.3, -0.25))
        return state.expect(H)

    # Two doubly occupied A sites and one doubly occupied B site.
    u = jnp.array([-0.5, 0.0, 1.0])
    assert_allclose(jax.jit(jax.vmap(energy))(u), 4 * u - 0.7, rtol=0, atol=1e-14)


def test_bosons_in_an_alternating_potential():
    lat = Lattice.from_unit_cell([[1.0]], (2,), basis=[[0.0], [0.5]], pbc=False)
    alpha = np.array([0.3j, 0.5, -0.1 + 0.2j, 0.7])
    state = vqs.BosonGaussian.coherent(jnp.asarray(alpha))
    interaction = (2.0, 1.0)

    def energy(mu):
        return state.expect(
            operator.BoseHubbard.from_lattice(lat, U=interaction, mu=mu, t=0.6)
        )

    mu = np.array([0.1, -0.4])
    energy_value, gradient = jax.jit(jax.value_and_grad(energy))(mu)
    n = np.abs(alpha) ** 2
    hopping = -1.2 * np.vdot(alpha[1:], alpha[:-1]).real
    expected = hopping + (np.tile(interaction, 2) * n / 2 - np.tile(mu, 2)) @ n
    assert_allclose(energy_value, expected, rtol=0, atol=1e-15)
    assert_allclose(gradient, -n.reshape(2, 2).sum(axis=0), rtol=0, atol=1e-15)
    for size in (1, 2, 5):
        ring = operator.BoseHubbard.ring_1d(size, J=0.6, mu=0.1)
        band = -1.2 * np.cos(2 * np.pi * np.arange(size) / size) - 0.1
        assert_allclose(np.linalg.eigvalsh(ring.t), np.sort(band), rtol=0, atol=1e-14)


def test_holstein_energy_includes_spring_fluctuations():
    lat = Lattice.rectangular((3,), pbc=False)
    x = np.array([0.4, -0.1, 0.9])
    # One electron in the bonding orbital of sites 0 and 1, the other at site 2.
    electrons = vqs.FermionGaussian.fermi_sea(
        jnp.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -2.0]]), 2
    )
    state = vqs.ProductGaussian(
        vqs.BosonGaussian.coherent(jnp.asarray(x / 2)), electrons
    )
    H = operator.DensityPhonon.from_lattice(
        lat, t=0.7, omega_b=1.3, g=0.2, V=0.4, springs=0.6
    )
    # Each difference x_i-x_j has vacuum variance two.
    phonons = 1.3 * (x @ x / 4 + 1.5) + 0.6 * np.sum(np.diff(x) ** 2 + 2) / 4
    expected = -0.7 + 0.4 / 2 + phonons + 0.2 * x @ np.array([0.5, 0.5, 1.0])
    assert_allclose(state.expect(H), expected, rtol=0, atol=2e-15)


def test_spinful_holstein_counts_each_doublon_once():
    dimer = Lattice.rectangular((2,), pbc=False)
    H = operator.DensityPhonon.from_lattice(
        dimer, omega_b=1.2, g=0.2, V=0.4, U=(2.0, -3.0), spinful=True
    )
    # Down on site 0, up on both. The phonon sees total densities (2, 1).
    electrons = vqs.FermionGaussian.from_density(
        jnp.diag(jnp.array([1.0, 0.0, 1.0, 1.0]))
    )
    alpha = jnp.array([0.3, -0.25])
    state = vqs.ProductGaussian(vqs.BosonGaussian.coherent(alpha), electrons)
    expected = 1.2 * (1 + alpha @ alpha) + 0.2 * (2 * 0.6 - 0.5) + 2 * 0.4 + 2.0
    assert_allclose(state.expect(H), expected, rtol=0, atol=1e-14)


def test_spin_boson_normal_modes_under_a_hopping_sweep():
    lat = Lattice.rectangular((2,))

    def system(t):
        return operator.SpinBosonSystem.from_lattice(
            lat, t=t, omega_b=1.5, omega_0=[1.0, 1.2], g=[0.2, 0.3]
        )

    t = jnp.array([0.0, 0.3, 0.7])
    models = jax.jit(jax.vmap(system))(t)
    assert_allclose(
        np.linalg.eigvalsh(models.Omega), np.stack([1.5 - t, 1.5 + t], axis=-1)
    )
    assert_allclose(models.coupling[1], np.diag([0.2, 0.3]))


def test_collective_loss_has_a_dark_staggered_mode():
    qutip = pytest.importorskip("qutip")
    star = _star()
    a = qutip.enr_destroy([2] * 4, excitations=1)
    driven = DrivenBoseHubbardSpec.from_lattice(star, J=0.6)
    kerr = KerrLatticeSpec.from_lattice(star, J_hop=0.6, kappa=0.15)
    # The central cavity couples to the symmetric mode of the three leaves.
    H_driven, local = driven.lindblad_operators(a)
    H_kerr, collective = kerr.lindblad_operators(a)
    for H in (H_driven, H_kerr):
        expected = 0.6 * np.sqrt(3) * np.array([-1, 0, 0, 0, 1])
        assert_allclose(H.eigenenergies(), expected, rtol=0, atol=1e-14)
    # Each collective jump annihilates the staggered creation mode on vacuum.
    loss = sum(jump.dag() * jump for jump in collective)
    assert_allclose(loss.eigenenergies(), [0, 0, 0.15, 0.15, 0.6], rtol=0, atol=1e-14)
    staggered = sum(
        s * op.dag() for s, op in zip(driven.sublattice_signs, a, strict=True)
    )
    assert_allclose((loss * staggered).full(), 0, atol=1e-14)
    uniform = sum(jump.dag() * jump for jump in local)
    assert_allclose((uniform * staggered).full(), staggered.full(), atol=1e-14)
