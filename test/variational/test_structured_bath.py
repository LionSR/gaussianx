"""Unit tests for `gaussianx.models.structured_bath` (arXiv:1705.06673 & arXiv:1705.06677)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special

from gaussianx import fock, lattice, operator
from gaussianx.models import structured_bath as sb
from gaussianx.observable import resolvent


def test_greens_functions_match_brillouin_zone_sums():
    """Every continuation is the momentum sum above the real axis, and that through a gap also below it."""
    with jax.enable_x64():
        J = 1.3
        q = 2 * np.pi * np.arange(256) / 256
        chain = -2 * J * np.cos(q)
        square = np.add.outer(chain, chain)
        cases = [(sb.ChainBath(J), chain, 1.0), (sb.SquareBath(J), square, 1.0)]
        for parity in (1, -1):
            cases += [(sb.ChainBath(J, r, parity), chain, 1 + parity * np.cos(r * q)) for r in (1, -4)]
            cases += [(sb.SquareBath(J, None, parity), square, 1 + parity * np.cos(q))]
            cases += [
                (sb.SquareBath(J, n, parity), square, 1 + parity * np.cos(n * np.add.outer(q, q))) for n in (0, 1, -3)
            ]
        z = J * np.array([-4.6 + 0.2j, -1.9 + 0.3j, 1.1 + 0.25j, 5.0 + 0.1j])
        for bath, energies, weight in cases:
            exact = np.array([(weight / (x - energies)).mean() for x in z])
            for interval in range(len(bath.edges) + 1):
                np.testing.assert_allclose(bath.green(z, interval), exact, rtol=1e-11)
                if interval not in bath.bands:
                    np.testing.assert_allclose(bath.green(z.conj(), interval), exact.conj(), rtol=1e-11)


def test_density_of_states_at_the_edges_and_the_centre_of_the_square_band():
    """The step 1/(4 pi J) at the band edges and the logarithm at the centre.

    Eq. (3) of 1705.06673 prints the logarithm with the opposite sign, which would give a negative decay rate.
    """
    with jax.enable_x64():
        J = 1.3
        edge = resolvent.retarded(sb.SquareBath(J), 4 * J * (1 - 1e-10))
        np.testing.assert_allclose(-edge.imag / np.pi, 1 / (4 * np.pi * J), rtol=1e-6)
        E = J * np.array([1e-4, 1e-6])
        centre = (1 - 2j / np.pi * np.log(16 * J / E)) / (4 * J)
        np.testing.assert_allclose(resolvent.retarded(sb.SquareBath(J), E), centre, rtol=1e-4)


def test_bound_states_in_the_square_lattice():
    """Pole equation and normalization as momentum sums, and the gap close to the band edge."""
    with jax.enable_x64():
        q = 2 * np.pi * np.arange(64) / 64
        band = -2 * np.add.outer(np.cos(q), np.cos(q))
        g = 3.5
        energies, residues = resolvent.bound_states(sb.SquareBath(), 0.0, g)
        assert energies[0] < -4 and energies[1] > 4
        for energy, residue in zip(energies, residues, strict=True):
            np.testing.assert_allclose(energy, g**2 * (1 / (energy - band)).mean(), rtol=1e-12)
            np.testing.assert_allclose(1 / residue, 1 + g**2 * (1 / (energy - band) ** 2).mean(), rtol=1e-12)

        # Eq. (37) of 1705.06677v3 for Delta = -3 and g = 1
        energies, _ = resolvent.bound_states(sb.SquareBath(), -3.0, 1.0)
        gap = scipy.special.lambertw(128 * np.pi * np.exp(-4 * np.pi)).real / (4 * np.pi)
        np.testing.assert_allclose(-4 - energies[0], gap, rtol=1e-3)


@pytest.mark.slow
def test_contour_sum_rule():
    """Poles and cuts add up to C(0) = 1, also where an unstable pole comes within 0.03 J of a cut."""
    with jax.enable_x64():
        near_1d, near_2d = [-2.5, -2.3, -2.1, 2.4], [-3.6, -0.6, -0.4, 0.4, 3.6]
        chain = [(sb.ChainBath(separation=r, parity=p), 0.4) for r, p in ((0, None), (1, 1), (2, 1))]
        square = [(sb.SquareBath(diagonal=n, parity=p), 1.0) for n, p in ((None, None), (None, 1), (1, -1))]
        for cases, detunings in (
            (chain, [-3.0, -1.5, 0.0, 1.5, 3.0, *near_1d]),
            (square, [-5.0, -3.5, -2.0, -0.5, -0.2, 0.2, 0.5, 2.0, 5.0, *near_2d]),
        ):
            for bath, coupling in cases:
                total = jax.vmap(lambda d: resolvent.decompose(bath, d, coupling).amplitude(0.0))(jnp.array(detunings))
                np.testing.assert_allclose(total, 1.0, atol=1e-11)

        # At the band centre both half-bands hold an unstable pole, with equal weights.
        dec = resolvent.decompose(sb.SquareBath(), 0.0, 1.0)
        np.testing.assert_allclose(dec.amplitude(0.0), 1.0, atol=1e-11)
        np.testing.assert_allclose(dec.poles[1], -dec.poles[2].conj(), rtol=1e-12)
        np.testing.assert_allclose(dec.residues[1], dec.residues[2].conj(), rtol=1e-12)


@pytest.mark.parametrize(("separation", "parity", "coupling", "start"), [(2, -1, 1.0, 1.0), (25, 1, 0.1, 120.0)])
def test_two_emitters_on_a_finite_chain(separation, parity, coupling, start):
    r"""The amplitude agrees with a finite chain until light returns from its ends.

    Deep below the band $g^2 G_b$ approaches $z$ in the first case and overflows in the second, where the faster poles
    have decayed at the first time.
    """
    with jax.enable_x64():
        n = 500
        H = np.zeros((n + 1, n + 1))
        H[:n, :n] = -np.eye(n, k=1) - np.eye(n, k=-1)
        sites = [n // 2, n // 2 + separation]
        H[sites, n] = H[n, sites] = coupling * np.array([1, parity]) / np.sqrt(2)
        energies, states = np.linalg.eigh(H)
        t = start + np.linspace(0.0, 60.0, 8)
        exact = np.exp(-1j * np.outer(t, energies)) @ states[n] ** 2
        dec = resolvent.decompose(sb.ChainBath(separation=separation, parity=parity), 0.0, coupling)
        np.testing.assert_allclose(dec.amplitude(t), exact, atol=1e-12)


def test_one_emitter_at_the_van_hove_singularity():
    """An emitter in a finite lattice decays as in the infinite one until its light returns."""
    with jax.enable_x64():
        run = sb.evolve_emitters((256, 256), (128, 128), [1.0], 0.1, dt=0.1, n_steps=560)
        exact = resolvent.decompose(sb.SquareBath(), 0.0, 0.1).amplitude(run.times)
        np.testing.assert_allclose(run.amplitudes[:, 0], exact, atol=2e-5)


@pytest.mark.parametrize(("n", "kappa"), [(8, 0.0), (1, 0.01)])
def test_subradiant_state_of_four_emitters(n, kappa):
    """The transform of the spectral function agrees with a finite lattice, also with loss in the bath."""
    with jax.enable_x64():
        g, J, start = 0.1, 1.3, np.array([1, -1, 1, -1]) / 2
        corners = 64 + 2 * n * np.array([(0, -1), (-1, 0), (0, 1), (1, 0)])
        run = sb.evolve_emitters((128, 128), corners, start, g, J=J, dt=0.05, n_steps=600, bath_loss=kappa)
        exact = sb.evolve_four_emitter_subradiant_exact(n, g, run.times, J=J, kappa=kappa)
        np.testing.assert_allclose(run.amplitudes @ start, exact, atol=1e-4)


@pytest.mark.parametrize("kappa", [1e-3, 1e-2])
def test_late_loss_of_the_subradiant_state(kappa):
    """The loss grows monotonically, and to first order in kappa the late decay rate is kappa (1 - R_4)."""
    with jax.enable_x64():
        t = np.geomspace(10.0, 1e4, 200)
        population = np.abs(sb.evolve_four_emitter_subradiant_exact(1, 0.1, t, kappa=kappa)) ** 2
        assert np.all(np.diff(population) < 0.0)
        rate = np.log(population[-40] / population[-1]) / (t[-1] - t[-40])
        residue = sb.four_emitter_subradiant_steady_amplitude(1, 0.1)
        np.testing.assert_allclose(rate, kappa * (1 - residue), rtol=2e-2)


def _fock_evolution(shape, J, positions, amplitudes, coupling, detuning, t_grid, cutoff):
    """Emitter populations and final bath occupations of the many-body Hamiltonian on `SpinFock x BosonFock`."""
    n_e, n_b = len(positions), math.prod(shape)
    space = fock.ProductSpace((fock.SpinFock(n_e), fock.BosonFock(n_b, cutoff, total_cutoff=True)))
    sx, sy, sz = jnp.array([[0, 1], [1, 0]]), jnp.array([[0, -1j], [1j, 0]]), jnp.diag(jnp.array([1.0, -1.0]))

    def spin(j, op):
        return operator.local_spin_word(jnp.array([[j]]), op[None, None], jnp.ones(1))

    # A periodic axis of length two has two bonds between its sites, as in -2J cos(k).
    hopping = lattice.rectangular_hopping(shape, J, pbc=True, double_bonds=True)
    H = operator.factor_word(1, operator.boson_quadratic_word(hopping), sector=space.sector)
    for j, site in enumerate(positions):
        # g (a sigma_eg + h.c.) = (g / 2)(x sigma_x - p sigma_y); Delta sigma_ee = (Delta / 2)(1 + sigma_z)
        field = jnp.zeros(2 * n_b).at[np.ravel_multi_index(site, shape)].set(0.5 * coupling[j])
        H = H + operator.product_word((spin(j, sx), operator.boson_linear_word(field)))
        H = H + operator.product_word((spin(j, sy), operator.boson_linear_word(jnp.roll(-field, n_b))))
        H = H + operator.product_word((spin(j, sz), None), 0.5 * detuning[j])
    # Spin up is the excited state: emitter j excited alone clears bit j of the all-down index.
    excited = 2**n_e - 1 - 2 ** (n_e - 1 - np.arange(n_e))
    psi0 = jnp.zeros(space.dim, complex).reshape(2**n_e, -1).at[excited, 0].set(amplitudes)
    psi = fock.evolve(fock.compile_operator(H, space), psi0.ravel(), t_grid).reshape(len(t_grid), 2**n_e, -1)
    prob = jnp.abs(psi) ** 2
    up = 1 - (np.arange(2**n_e)[:, None] >> np.arange(n_e)[::-1] & 1)
    return prob.sum(axis=2) @ up, (prob[-1].sum(axis=0) @ space.factors[1].occupations).reshape(shape)


@pytest.mark.parametrize(("shape", "cutoff"), [((5,), 1), ((2, 2), 2), ((3, 3), 1), ((2, 1, 3), 1)])
def test_exact_fock_crosscheck(shape, cutoff):
    """Two different emitters and the light evolve as in the many-body problem of `gaussianx.fock`.

    An equal loss of the emitters and of the bath only multiplies all probabilities by exp(-kappa t).
    """
    with jax.enable_x64():
        J, kappa, positions = 1.3, 0.2, [(0,) * len(shape), tuple(L - 1 for L in shape)]
        amplitudes, coupling, detuning = np.array([0.6, -0.8j]), np.array([0.45, 0.65]), np.array([0.2, -0.7])
        loss = {"detuning": detuning - 0.5j * kappa, "bath_loss": kappa}
        run = sb.evolve_emitters(shape, positions, amplitudes, coupling, J=J, dt=0.002, n_steps=2000, **loss)
        gain = jnp.exp(kappa * run.times)
        populations = gain[:, None] * jnp.abs(run.amplitudes) ** 2
        exact, light = _fock_evolution(shape, J, positions, amplitudes, coupling, detuning, run.times[::100], cutoff)
        np.testing.assert_allclose(populations[::100], exact, atol=1e-6)
        np.testing.assert_allclose(gain[-1] * jnp.abs(run.bath(-1)) ** 2, light, atol=1e-6)
        for step in (0, 700, 2000):  # the splitting is unitary
            total = populations[step].sum() + gain[step] * jnp.linalg.norm(run.bath(step)) ** 2
            np.testing.assert_allclose(total, 1, rtol=1e-12)


def test_wrong_input_of_the_evolution():
    """The rotation between an emitter and its site assumes that no other emitter couples to it."""
    with pytest.raises(ValueError, match="same site"):
        sb.evolve_emitters((4, 4), [(0, 1), (4, 1)], [1.0, 0.0], 0.1, dt=0.1, n_steps=1)
    with pytest.raises(ValueError, match="one amplitude"):
        sb.evolve_emitters((4, 4), [(0, 1)], [0.6, 0.8], 0.1, dt=0.1, n_steps=1)
    with pytest.raises(IndexError):
        sb.evolve_emitters((4, 4), [(0, 1)], [1.0], 0.1, dt=0.1, n_steps=1).bath(2)


def test_subradiant_diagonal_pole():
    """The subradiant pole of two emitters on a diagonal approaches the asymptotic logarithmic formula."""
    with jax.enable_x64():
        g = 1e-3
        gam_exact, r_sb = sb.subradiant_pole_2d_diagonal(40, g, J=1.0)
        gam_asymp = sb.subradiant_rate_2d_asymptotic(20, g, J=1.0)
        np.testing.assert_allclose(gam_exact, gam_asymp, rtol=0.03)
        assert 0.99 < float(r_sb) <= 1.0
