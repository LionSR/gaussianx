"""Cylindrical dipolar Bose gases in Gaussian states (`2002.11298`)."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from gaussianx.models import dipolar_bec as db

DY164 = db.DipolarSpecies.from_moment(163.929 * db.ATOMIC_MASS, 9.93)


def test_gaussian_cloud_has_its_exact_density_and_dipolar_energy():
    """A long cloud of 1000 atoms, 30% of them condensed, against closed formulas."""
    s_r, s_z = 0.08, 0.80
    grid = db.CylindricalDipolarGrid.create(Nr=14, Nz_half=18, R_max=0.50, Z_max=3.6)
    state = db.DipolarGSTState.gaussian(grid, 1000.0, f_c=0.3, sigma_r=s_r, sigma_z=s_z)
    r, z = np.array([0.0, 0.03, 0.1]), np.array([-0.5, 0.0, 1.1])
    exact = 1000.0 * np.exp(-((r / s_r) ** 2) - (z / s_z) ** 2) / (math.pi**1.5 * s_r**2 * s_z)
    np.testing.assert_allclose(db.densities(grid, state, r, z), [0.3 * exact, 0.7 * exact], rtol=1e-6)
    np.testing.assert_allclose(jnp.sum(state.atoms()), 1000.0, rtol=1e-12)
    np.testing.assert_allclose(grid.spread(state.atoms()), [s_r, s_z / math.sqrt(2.0)], rtol=1e-6)

    k = s_r / s_z
    f = (1.0 + 2.0 * k**2) / (1.0 - k**2) - 3.0 * k**2 * math.atanh(math.sqrt(1.0 - k**2)) / (1.0 - k**2) ** 1.5
    n = grid.gaussian(s_r, s_z) ** 2
    energy = -f / (6.0 * (2.0 * math.pi) ** 1.5 * s_r**2 * s_z)
    np.testing.assert_allclose(0.5 * n @ grid.U_dd[0, 0] @ n, energy, rtol=1e-7)


@pytest.mark.parametrize("beta, xi", [(2.5, 0.8), (2.5, -0.6), (0.0, 1.1)])
def test_one_mode_against_fock_space(beta, xi):
    """The number distribution of a displaced squeezed mode fixes its number moments and all interaction energies."""
    b = np.diag(np.sqrt(np.arange(1.0, 120.0)), 1)
    fock = (expm(beta * (b.T - b)) @ expm(0.5 * xi * (b.T @ b.T - b @ b)))[:, 0]
    state = db.DipolarGSTState(jnp.array([beta]), jnp.array([math.sinh(xi), 0.0]).reshape(2, 1, 1, 1))
    P = db.particle_number_distribution(state, 256)
    np.testing.assert_allclose(P[:40], fock[:40] ** 2, atol=1e-12)

    n = np.arange(256.0)
    np.testing.assert_allclose([P.sum(), P @ n], [1.0, state.total_number()], rtol=1e-12)
    np.testing.assert_allclose(P @ n**2 - (P @ n) ** 2, state.number_variance(), rtol=1e-10)

    grid = db.CylindricalDipolarGrid(
        rho=jnp.zeros(1), z=jnp.zeros(1), volume=jnp.array([0.5]),
        K=jnp.array([1.3, 9.0]).reshape(2, 1, 1, 1), U_dd=jnp.array([0.7, 9.0]).reshape(2, 1, 1, 1),
        radial_basis=jnp.ones((1, 1, 1)), axial_basis=jnp.ones((2, 1, 1)), R_max=1.0, Z_max=1.0,
    )  # fmt: skip
    pairs, triples = P @ (n * (n - 1)), P @ (n * (n - 1) * (n - 2))
    exact = [1.3 * P @ n, 0.5 * (2.0 * 0.7 + 1.0 / 0.5) * pairs, 0.6 / 6.0 / 0.5**2 * triples]
    np.testing.assert_allclose(db.gst_energies(grid, state, 1.0, 2.0, 0.6), exact, rtol=1e-8)


def test_two_body_energy_and_number_moments_in_position_space():
    r"""Sectors with $|m| \le 1$ and both parities against $\frac12 \sum U(x, x')\,[n n' + \rho^2 + \kappa^2 - 2 \phi^2 \phi'^2]$."""
    g0, c_dd = 0.8, 1.7
    side, angle = np.repeat([1.0, -1.0], 5), np.tile(2.0 * np.pi / 5.0 * np.arange(5), 2)

    def in_space(X):
        """Matrix between positions from the matrices of all parities and angular momenta."""
        return sum(
            (2.0 if m else 1.0) * np.kron(X[p, m], np.outer(side, side) ** p * np.cos(m * (angle[:, None] - angle)))
            for p, m in np.ndindex(X.shape[:2])
        )

    grid = db.CylindricalDipolarGrid.create(Nr=4, Nz_half=4, R_max=0.5, Z_max=2.5, m_max=1)
    rng = np.random.default_rng(7)
    A = rng.normal(size=grid.K.shape)
    state = db.DipolarGSTState(jnp.asarray(rng.normal(size=grid.D)), jnp.asarray(0.15 * (A + A.swapaxes(-1, -2))))
    two_body = db.gst_energies(grid, state, g0, c_dd, 0.0)[1]

    # Each node stands for ten points, five angles on both sides of z = 0.
    phi = np.kron(state.phi, np.ones(10)) / math.sqrt(10.0)
    rho, kappa = (np.outer(phi, phi) + in_space(np.asarray(X)) / 10.0 for X in state.correlations())
    n = np.diag(rho)
    pairs = np.outer(n, n) + rho**2 + kappa**2 - 2.0 * np.outer(phi, phi) ** 2
    U = in_space(np.asarray(c_dd * grid.U_dd + g0 * jnp.diag(1.0 / grid.volume)))
    np.testing.assert_allclose(two_body, 0.5 * np.sum(U * pairs), rtol=1e-12)

    # The number of atoms counts the sectors m and -m, too.
    G, F = rho - np.outer(phi, phi), kappa - np.outer(phi, phi)
    moments = [np.trace(rho), np.trace(rho) + 2.0 * phi @ (G + F) @ phi + np.sum(G**2 + F**2)]
    np.testing.assert_allclose([state.total_number(), state.number_variance()], moments, rtol=1e-12)
    P, number = db.particle_number_distribution(state, 512), np.arange(512)
    np.testing.assert_allclose([P @ number, P @ (number - moments[0]) ** 2], moments, rtol=1e-9)


def _solve(N, eps_dd, f_c, sigma_r, sigma_z, scale=1.0):
    """Ground state of 164Dy: the grid, the state, its energy and the atoms per squeezed mode."""
    grid = db.CylindricalDipolarGrid.create(Nr=10, Nz_half=14, R_max=0.65 * scale, Z_max=3.6 * scale)
    init = db.DipolarGSTState.gaussian(grid, N, f_c=f_c, sigma_r=sigma_r, sigma_z=sigma_z)
    found = db.solve_dipolar_gst(grid, init, N, *DY164.couplings(eps_dd)).checked()
    np.testing.assert_allclose(found.value.total_number(), N, rtol=1e-12)
    return grid, found.value, float(found.objective), np.asarray(found.value.squeezed_occupations())


def test_energy_in_a_larger_box_follows_from_the_virial_sum():
    """A box s times as large scales the three energies by 1/s², 1/s³ and 1/s⁶. All boxes share one compiled program."""
    cloud = (1000.0, 1.5, 0.3, 0.13, 1.2)
    grid, state, _, _ = _solve(*cloud)
    kinetic, two_body, three_body = db.gst_energies(grid, state, *DY164.couplings(1.5))
    programs = db.solve_dipolar_gst._cache_size()
    slope = (_solve(*cloud, scale=1.01)[2] - _solve(*cloud, scale=0.99)[2]) / 0.02
    np.testing.assert_allclose(slope, -(2.0 * kinetic + 3.0 * two_body + 6.0 * three_body), rtol=1e-2)
    assert db.solve_dipolar_gst._cache_size() == programs


def test_dipolar_gas_expands_or_binds_as_a_squeezed_vacuum():
    """400 atoms at eps_dd = 1 are unbound; 700 atoms at 1.33 bind in one squeezed mode without a condensate."""
    assert _solve(400.0, 1.0, 0.5, 0.09, 0.85)[2] > 0.0

    _, state, energy, occupations = _solve(700.0, 1.33, 0.2, 0.14, 1.2)
    assert energy < 0.0
    assert state.coherent_fraction() < 1e-3
    assert occupations[0] > 0.99 * 700.0


def test_dipolar_gas_forms_a_self_bound_liquid():
    """1000 atoms at eps_dd = 2.25 condense into a dense droplet; more squeezed modes lower the energy."""
    grid, state, energy, occupations = _solve(1000.0, 2.25, 0.9, 0.07, 0.75)
    assert energy < 0.0
    assert state.coherent_fraction() > 0.85
    assert np.sum(occupations > 0.005 * occupations.sum()) >= 4
    assert db.densities(grid, state, 0.0, 0.0).sum() > 3e4  # per cubic micrometer

    psi, couplings = grid.gaussian(0.10, 0.90), DY164.couplings(2.25)
    one_mode = db.solve_squeezed_coherent_gpe(grid, (30.0 * psi, 10.0 * psi), 1000.0, *couplings).checked()
    condensate = db.DipolarGSTState.gaussian(grid, 1000.0, f_c=1.0, sigma_r=0.07, sigma_z=0.75)
    assert energy < one_mode.objective < jnp.sum(db.gst_energies(grid, condensate, *couplings))


def test_quantum_fluctuations_stabilize_a_droplet():
    """8000 atoms of 162Dy in the extended Gross-Pitaevskii equation: virial theorem and chemical potential."""
    np.testing.assert_allclose(DY164.a_dd, 130.8, atol=0.05)
    species = db.DipolarSpecies(161.927 * db.ATOMIC_MASS, 131.0)
    eps_dd = species.a_dd / 90.0
    g0, c_dd, _ = species.couplings(eps_dd)
    gamma = species.lhy_coupling(eps_dd)
    a_s = species.a_dd * db.BOHR_RADIUS  # eps_dd = 1, where Q5 is the integral of (3 u^2)^(5/2)
    exact = 32.0 / 3.0 * 4.0 * math.pi * a_s * math.sqrt(a_s**3 / math.pi) * 3.0**2.5 / 6.0
    np.testing.assert_allclose(species.lhy_coupling(1.0), exact, rtol=1e-12)
    grid = db.CylindricalDipolarGrid.create(Nr=12, Nz_half=20, R_max=2.8, Z_max=18.0)

    def solve(N):
        return db.solve_egpe(grid, grid.gaussian(0.45, 4.0), N, g0, c_dd, gamma).checked()

    found = solve(8000.0)
    assert found.objective < 0.0
    slope = (solve(8010.0).objective - solve(7990.0).objective) / 20.0
    np.testing.assert_allclose(found.aux["mu"], slope, rtol=1e-5)

    # Stretching all lengths by s scales the three energies by s^-2, s^-3 and s^-9/2.
    kinetic = db.egpe_energy(grid, found.value, 0.0, 0.0, 0.0)
    fluctuations = db.egpe_energy(grid, found.value, 0.0, 0.0, gamma) - kinetic
    interaction = found.objective - kinetic - fluctuations
    np.testing.assert_allclose(2.0 * kinetic + 4.5 * fluctuations, -3.0 * interaction, rtol=1e-3)

    # The Gaussian state without squeezed modes has the same mean-field energy.
    condensate = db.DipolarGSTState(found.value, jnp.zeros_like(grid.K))
    energies = db.gst_energies(grid, condensate, g0, c_dd, 0.0)
    np.testing.assert_allclose(energies, [kinetic, interaction, 0.0], rtol=1e-12)
