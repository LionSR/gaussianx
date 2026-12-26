"""Functional determinants of fermions, and the static impurity in a Fermi sea (arXiv:1702.08587v2)."""

import math

import jax
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from scipy.special import wofz

from gaussianx import fock
from gaussianx.models.fermi_polaron import heavy_fda as fp
from gaussianx.observable import fermion_fda as fda, spectra


def _many_body(h):
    """Matrix of the one-body operator `h` in Fock space."""
    c, c_dag = map(np.stack, fock.FermionFock(n_modes=len(h)).fermion_ops())
    return np.einsum("ab,aij,bjk->ik", h, c_dag, c, optimize=True)


def _evolution(H, t):
    return np.asarray(fock.expm_herm(H, -1j * t))


def _gibbs(H, number, temperature):
    """Grand-canonical density matrix up to its trace, with the chemical potential of the free gas."""
    mu = fda.chemical_potential_free_fermi(temperature)
    return np.asarray(fock.expm_herm(H - mu * number, -1.0 / temperature))


def test_determinants_are_traces_in_fock_space():
    with jax.enable_x64():
        rng = np.random.default_rng(2026)
        a = rng.normal(size=(2, 5, 5)) + 1j * rng.normal(size=(2, 5, 5))
        h_i, h_f = a + a.conj().swapaxes(1, 2)
        H_i, H_f = _many_body(h_i), _many_body(h_f)
        rho = _gibbs(H_i, _many_body(np.eye(5)), 0.7)
        times = np.array([0.0, 0.37, 1.25])
        ramsey, echo = [], []
        for t in times:
            ramsey.append(np.trace(rho @ _evolution(H_i, -t) @ _evolution(H_f, t)))
            half_i, half_f = _evolution(H_i, t / 2), _evolution(H_f, t / 2)
            echo.append(np.trace(rho @ half_i.conj().T @ half_f.conj().T @ half_i @ half_f))
        (e_i, v_i), (e_f, v_f) = np.linalg.eigh(h_i), np.linalg.eigh(h_f)
        occupation = fda.fermi_dirac(e_i, fda.chemical_potential_free_fermi(0.7), 0.7)
        quench = e_i, e_f, v_i.conj().T @ v_f, occupation, times
        assert_allclose(fda.fda_ramsey_overlap(*quench), np.array(ramsey) / np.trace(rho), atol=1e-13)
        assert_allclose(fda.fda_spin_echo_overlap(*quench), np.array(echo) / np.trace(rho), atol=1e-13)


@pytest.mark.parametrize("r_star", [0.0, 0.8])
def test_overlaps_with_a_molecule_are_traces_in_fock_space(r_star):
    """The free Fermi sea has no molecule, and a pulse flips the atom but no molecule, so it projects that out."""
    with jax.enable_x64():
        grid = fp.build_radial_box_grid(box_radius=4.0, k_dense=2.0, k_max=20.0, n_uv=2)
        temperature, t = 0.3, 1.7
        h_i, h_f = (fp.build_anderson_fano_hamiltonian(grid, inv_a, r_star) for inv_a in (-0.5, 0.7))
        n_molecule = len(h_f) - grid.n_points
        assert n_molecule == (r_star > 0.0)
        h_0 = np.diag(np.r_[np.zeros(n_molecule), grid.nodes**2])
        molecule = np.diag(np.r_[np.ones(n_molecule), np.zeros(grid.n_points)])
        H_0, H_i, H_f, number = map(_many_body, (h_0, h_i, h_f, np.eye(len(h_f))))
        identity = np.eye(len(number))
        no_molecule = identity - _many_body(molecule)

        def traces(rho, H, projector):
            half, half_f = _evolution(H, t / 2), _evolution(H_f, t / 2)
            ramsey = rho @ _evolution(H, -t) @ _evolution(H_f, t)
            echo = rho @ half.conj().T @ half_f.conj().T @ projector @ half @ half_f
            return np.array([np.trace(ramsey), np.trace(echo)]) / np.trace(rho)

        def determinants(**initial):
            overlaps = fp.heavy_polaron_ramsey, fp.heavy_polaron_spin_echo
            return np.concatenate([overlap(grid, 0.7, r_star, temperature, [t], **initial) for overlap in overlaps])

        rho_0, rho_i = _gibbs(H_0, number, temperature), _gibbs(H_i, number, temperature)
        assert_allclose(determinants(), traces(no_molecule @ rho_0, H_0, no_molecule), atol=1e-12)
        assert_allclose(determinants(inv_a_init=-0.5), traces(rho_i, H_i, identity), atol=1e-12)
        switched_off = np.trace(rho_i @ _evolution(H_i, -t) @ no_molecule @ _evolution(H_0, t)) / np.trace(rho_i)
        standard = fp.heavy_polaron_standard_ramsey(grid, -0.5, r_star, temperature, [t])
        assert_allclose(standard, [switched_off], atol=1e-12)


def test_chemical_potential_gives_the_density():
    with jax.enable_x64():
        for dim in (1, 2, 3):
            mu = fda.chemical_potential_free_fermi(0.4, dim=dim)
            density = quad(lambda k: 2.0 * k ** (dim - 1) * float(fda.fermi_dirac(k**2, mu, 0.4)), 0.0, 6.0)[0]
            assert_allclose(density, 2.0 / dim, rtol=1e-9)
        assert fda.chemical_potential_free_fermi(0.0) == 1.0
        # Sommerfeld expansion
        assert_allclose(fda.chemical_potential_free_fermi(0.01), 1.0 - math.pi**2 / 12.0 * 0.01**2, atol=2e-8)


def test_energies_in_a_box():
    """A box of the radius n pi has n levels below the Fermi momentum, which lies midway to the next one."""
    r_star, errors = 0.71, []
    for n in (50, 100):
        grid = fp.build_radial_box_grid(box_radius=n * math.pi, k_dense=2.0, k_max=2500.0, n_uv=80)
        for inv_a in (-0.91, -0.1, 1.0):
            energies = np.linalg.eigvalsh(fp.build_anderson_fano_hamiltonian(grid, inv_a, r_star))[:n]
            shift = np.sum(energies) - np.sum(grid.nodes[:n] ** 2)
            errors.append(abs(shift - fp.fumi_energy(inv_a, r_star, include_bound_state=True)))
        assert_allclose(energies[0], fp.bound_state_energy(inv_a, r_star), rtol=2e-4)
    assert max(errors[3:]) < 0.02
    assert np.all(np.array(errors[3:]) < 0.55 * np.array(errors[:3]))  # they vanish as 1 / n


def test_contact_from_the_momentum_distribution_and_the_spectrum():
    """The contact of the adiabatic theorem is also the tail n(k) k^4, Eq. (42), and gives that of spectra, Eq. (44)."""
    n = 160
    grid = fp.build_radial_box_grid(box_radius=n * math.pi, k_dense=2.0, k_max=2000.0, n_uv=60)
    for inv_a in (-0.5, 0.7):
        modes = np.linalg.eigh(fp.build_anderson_fano_hamiltonian(grid, inv_a))[1][:, :n]
        tail = 2.0 * math.pi**2 * np.sum(modes**2, axis=1) * grid.nodes**2 / grid.weights
        assert_allclose(np.interp(30.0, grid.nodes, tail), fp.tan_contact_heavy_impurity(inv_a), rtol=0.005)
    with jax.enable_x64():
        grid = fp.build_radial_box_grid(box_radius=40 * math.pi, k_dense=8.0, k_max=2000.0, n_uv=60)
        t, omega = 6.0 * np.linspace(0.0, 1.0, 1000) ** 2, np.array([30.0])
        overlap = fp.heavy_polaron_ramsey(grid, -4.0, 0.0, 0.0, t, inv_a_init=-0.5)
        spectrum = math.pi * spectra.absorption(overlap, t, omega, sigma=1.0)
        assert_allclose(spectrum, fp.tan_ope_rf_tail(omega, -0.5, -4.0), rtol=0.03)


def test_rates_of_the_toeplitz_determinant():
    temperature = 0.05
    # At unitarity delta = pi / 2 at all energies: the largest rate, Eq. (15)
    assert_allclose(fp.toeplitz_rates(0.0, 0.0, temperature).gamma_leading, math.pi * temperature / 4.0, rtol=1e-7)
    for inv_a in (-1.5, -0.5, 0.5):  # Eq. (39), in the attractive, the mixed and the repulsive regime
        rates = fp.toeplitz_rates(inv_a, 0.8, temperature)
        assert rates.gamma_subleading > rates.gamma_leading > 0.0
        scaled = math.sqrt(rates.gamma_leading) + math.sqrt(rates.gamma_subleading)
        assert_allclose(scaled, math.sqrt(math.pi * temperature), rtol=0.02)
    # Without temperature nothing decays, and the frequency is the energy shift of Fumi's theorem.
    cold = fp.toeplitz_rates(-1.5, 0.8, 0.0)
    assert_allclose([cold.gamma_leading, cold.omega_leading], [0.0, fp.fumi_energy(-1.5, 0.8)], atol=1e-10)
    # The phase of the symbol falls below -pi at low energies in the mixed regime (Fig. 14).
    log_symbol = fp.toeplitz_log_symbol_unwrapped(np.linspace(0.0, 1.6, 800), -0.5, 0.8, 0.114)
    assert abs(log_symbol[-1].imag) < 0.05 and log_symbol[1].imag < -math.pi


def test_overlaps_at_long_times():
    with jax.enable_x64():
        grid = fp.build_radial_box_grid(box_radius=80 * math.pi, k_dense=2.2, k_max=1500.0, n_uv=80)

        def rate(overlap, times):
            early, late = np.abs(np.asarray(overlap))
            return math.log(early / late) / (times[1] - times[0])

        # Ramsey signal and spin echo decay with the same rate, that of the Toeplitz determinant.
        times = [80.0, 120.0]
        expected = fp.toeplitz_rates(-0.9, 0.8, 0.05).gamma_leading
        assert_allclose(rate(fp.heavy_polaron_ramsey(grid, -0.9, 0.8, 0.05, times), times), expected, rtol=0.002)
        assert_allclose(rate(fp.heavy_polaron_spin_echo(grid, -0.9, 0.8, 0.05, times), times), expected, rtol=0.02)

        # At weak coupling the Fermi surface alone gives amplitude and phase, up to a constant factor.
        times = np.array([10.0, 40.0])
        phase_shift = float(fp.scattering_phase_shift(1.0, -2.0))
        branch = fp.bosonization_fs_branch(times, phase_shift, fp.fumi_energy(-2.0), 0.05)
        factor = np.asarray(fp.heavy_polaron_ramsey(grid, -2.0, 0.0, 0.05, times)) / branch
        assert_allclose(factor[1], factor[0], rtol=0.005)

        # In the mixed regime a fast decay turns into the slow one of the bottom of the band, with the factor t^(-3/2).
        early, late = [10.0, 25.0], [60.0, 95.0]
        fast, slow = (rate(fp.heavy_polaron_ramsey(grid, -0.61, 1.1, 0.2, t), t) for t in (early, late))
        power_law = 1.5 * math.log(late[1] / late[0]) / (late[1] - late[0])
        assert_allclose(slow, fp.toeplitz_rates(-0.61, 1.1, 0.2).gamma_leading + power_law, rtol=0.005)
        assert fast > 2.0 * slow


def test_integral_over_the_bottom_of_the_band():
    """Partial fractions of sin^2(delta) in E = k^2 lead to Faddeeva functions."""
    times = np.geomspace(0.01, 1000.0, 25)
    s = np.sqrt(times) * np.exp(-0.25j * math.pi)
    for inv_a, r_star in ((-0.5, 0.8), (0.7, 0.8), (-2.0, 0.3), (-5.0, 5.0)):
        k = np.sqrt(np.roots([r_star**2, 2.0 * r_star * inv_a + 1.0, inv_a**2]).astype(complex))
        first, second = (1j * math.pi * q * wofz(q * s) for q in np.where(k.imag < 0.0, -k, k))
        exact = (first - second) / (r_star**2 * (k[0] ** 2 - k[1] ** 2))
        assert_allclose(fp.bosonization_fb_integral(times, inv_a, r_star), exact, rtol=1e-8)
