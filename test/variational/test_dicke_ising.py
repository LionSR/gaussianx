"""The Dicke–Ising chain: closed forms, the variational state, exact solvers and DMRG (`arXiv:2607.17934`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from gaussianx import fock, vqs
from gaussianx.models import dicke_ising as di
from gaussianx.models.ising import OpenIsingChain

OBSERVABLES = ("n_photons", "mz", "ms2")


def _tilted_field(eps, h, J):
    return {"Sz": eps, "Sx": 2 * h, "Sx2": 0.0, "zz": -J, "yy": 0.0}


def test_critical_couplings_follow_from_the_ising_ring():
    r"""A static photon field costs $\omega h^2 / (4 g^2)$ per spin and gains $e(h) - e(0) = -\chi h^2 + b h^4$.

    The normal phase is unstable for $\chi > \omega / (4 g^2)$, and the transition turns first order where $b < 0$.
    """
    omega, eps, h = 1.3, 0.9, 0.01
    with jax.enable_x64():
        ring = di.exact_dicke_ising_spin_solver(6)

        def series(J):
            e0, e1, e2 = (ring(_tilted_field(eps, x, J)).objective / 6 for x in (0.0, h, 2 * h))
            return -(16 * (e1 - e0) - (e2 - e0)) / (12 * h**2), ((e2 - e0) - 4 * (e1 - e0)) / (12 * h**4)

        for J, critical in (
            (0.0, di.dicke_ising_fm_critical_g),
            (0.4, di.dicke_ising_fm_critical_g),
            (-0.5, di.dicke_ising_afm_spinodal_g),
        ):
            chi, _ = series(J)
            np.testing.assert_allclose(critical(J, omega=omega, eps=eps), np.sqrt(omega / (4 * chi)), rtol=1e-6)

        J_tri, g_tri = di.dicke_ising_tricritical_point(omega=omega, eps=eps)
        np.testing.assert_allclose(g_tri, di.dicke_ising_fm_critical_g(J_tri, omega=omega, eps=eps))
        below, at, above = (series(x * J_tri)[1] for x in (0.9, 1.0, 1.1))
        assert below > 1e-3 and abs(at) < 1e-4 and above < -1e-3


def test_mean_field_theory_of_the_dicke_model():
    """Closed forms, the minimum over the photon field, and the solver without dressing agree."""
    g, h = np.array([0.0, 0.3, 0.6, 0.8]), np.linspace(0.0, 2.5, 2501)
    scales = dict(omega=1.3, eps=0.9)
    with jax.enable_x64():
        energy, photons, mz = di.dicke_mft_observables(g, **scales)
        spin_energy = -np.sqrt(scales["eps"] ** 2 + 4 * h**2) / 2
        _, _, e_curve, n_curve = di.gaussian_effective_energy_curve(h, spin_energy, g, omega=scales["omega"])
        np.testing.assert_allclose(e_curve, energy, atol=1e-6)
        np.testing.assert_allclose(n_curve, photons, atol=2e-3)

        spins = di.exact_dicke_spin_solver(5)
        for i in range(1, 4):
            model = di.DickeIsingModel(5, g=g[i], **scales)
            result = di.solve_dicke_ising_ngs(model, spins, dressed=False, x_tol=1e-7).checked()
            found = result.objective / 5, result.aux["n_photons"] / 5, result.aux["mz"]
            np.testing.assert_allclose(found, (energy[i], photons[i], mz[i]), atol=1e-6)


@pytest.mark.parametrize(("n", "pbc", "J", "g"), [(4, True, -0.8, 0.95), (3, False, 0.3, 0.9)])
def test_variational_state_in_fock_space(n, pbc, J, g):
    r"""Energy and observables are averages in $U_\lambda |\delta, \xi\rangle |\phi\rangle$, also before convergence."""
    omega, n_max = 1.2, 39
    with jax.enable_x64():
        model = di.DickeIsingModel(n, g=g, J=J, omega=omega, eps=0.8, pbc=pbc)
        spin_solver = di.exact_dicke_ising_spin_solver(n, pbc=pbc)
        result = di.solve_dicke_ising_ngs(model, spin_solver, di.DickeIsingNGS(0.2, 0.1, 0.4 * n), max_steps=1)
        lam, xi, Sx, spin = result.value
        assert min(abs(lam), abs(xi), abs(Sx)) > 0.02

        shift = 2 * g / (np.sqrt(n) * omega)
        spins, mode = fock.SpinFock(n), fock.BosonFock(1, n_max + 1)
        photons = vqs.BosonGaussian(
            jnp.array([-2 * (1 - lam) * shift * Sx, 0.0]), jnp.diag(jnp.exp(jnp.array([2 * xi, -2 * xi])))
        )
        a = np.diag(np.sqrt(np.arange(1, n_max + 1)), 1)
        flips = [np.kron(np.kron(np.eye(2**i), [[0, 1], [1, 0]]), np.eye(2 ** (n - 1 - i))) for i in range(n)]
        U = expm(-lam * shift * np.kron(sum(flips) / 2, a.T - a))
        psi = U @ np.kron(spin, fock.state_vector(photons, mode))

        H = fock.compile_operator(model.to_operator_sum(), fock.ProductSpace((spins, mode)))
        np.testing.assert_allclose(fock.expect(H, jnp.asarray(psi)), result.objective, rtol=1e-12)
        probability = np.abs(psi.reshape(2**n, n_max + 1)) ** 2
        sz, signs = np.asarray(spins.cartan_diag()), (-1.0) ** np.arange(n)
        expected = (
            probability.sum(axis=0) @ np.arange(n_max + 1),
            probability.sum(axis=1) @ sz.sum(axis=1) / n,
            probability.sum(axis=1) @ (2 * sz @ signs / n) ** 2,
        )
        np.testing.assert_allclose([result.aux[name] for name in OBSERVABLES], expected, atol=1e-12)


@pytest.mark.parametrize("g", [0.3, 0.8])
def test_collective_spin_of_the_dicke_model(g):
    """For J = 0 a spin N/2 replaces N spins 1/2, in the exact and in the variational ground state."""
    with jax.enable_x64():
        model = di.DickeIsingModel(4, g=g, omega=1.1, eps=0.9)
        exact = di.solve_dicke_exact(model, n_max=36)
        all_spins = di.solve_dicke_ising_fock_exact(model, n_max=36)
        assert exact.aux["cutoff_tail"] < 1e-10
        np.testing.assert_allclose(exact.objective, all_spins.objective, atol=1e-11)
        for name in ("n_photons", "mz"):
            np.testing.assert_allclose(exact.aux[name], all_spins.aux[name], atol=1e-10)

        one, many = (
            di.solve_dicke_ising_ngs(model, solver, tol=1e-13, x_tol=1e-6).checked()
            for solver in (di.exact_dicke_spin_solver(4), di.exact_dicke_ising_spin_solver(4))
        )
        np.testing.assert_allclose(one.objective, many.objective, atol=1e-11)
        for name in ("n_photons", "mz"):
            np.testing.assert_allclose(one.aux[name], many.aux[name], atol=1e-8)


@pytest.mark.parametrize(("J", "g"), [(0.0, 0.6), (0.4, 0.9), (-0.8, 0.85)])
def test_dressing_lowers_the_energy_towards_the_exact_one(J, g):
    with jax.enable_x64():
        model = di.DickeIsingModel(4, g=g, J=J)
        spins = di.exact_dicke_ising_spin_solver(4)
        exact = di.solve_dicke_ising_fock_exact(model, n_max=30)
        assert exact.aux["cutoff_tail"] < 1e-9
        dressed, undressed = (
            di.solve_dicke_ising_ngs(model, spins, dressed=flag).checked().objective for flag in (True, False)
        )
        assert exact.objective < dressed < undressed
        assert dressed - exact.objective < 0.5 * (undressed - exact.objective)


@pytest.mark.parametrize(("J", "energy", "mz", "ms2"), [(0.4, -0.9, -0.5, 0.0), (-0.8, -0.8, 0.0, 1.0)])
def test_decoupled_photons_leave_a_classical_ising_ring(J, energy, mz, ms2):
    with jax.enable_x64():
        result = di.solve_dicke_ising_ngs(di.DickeIsingModel(4, g=0.0, J=J), di.exact_dicke_ising_spin_solver(4))
        np.testing.assert_allclose(result.objective / 4, energy, atol=1e-12)
        np.testing.assert_allclose([result.aux[name] for name in OBSERVABLES], [0.0, mz, ms2], atol=1e-12)


def test_start_state_with_many_photons():
    """Its unnormalized weights alpha^2n / n! exceed the range of double precision."""
    pytest.importorskip("quimb")
    from gaussianx import tn

    for alpha, mean in ((-30.0, 900.0), (0.0, 0.0)):
        start = tn.MPSTransfer.from_mps(tn.make_spin_boson_seed_mps(1, 1300, alpha=alpha))
        np.testing.assert_allclose(start.local([[np.arange(1301.0), None]])[0, 0], mean, rtol=1e-12)


def test_dmrg_agrees_with_exact_solvers():
    pytest.importorskip("quimb")
    from gaussianx.tn import dicke_ising as tn

    sweeps = dict(max_bond=32, cutoffs=1e-13, tol=1e-12, max_sweeps=25)
    with jax.enable_x64():
        coefficients = {"Sz": 0.86, "Sx": -0.74, "Sx2": -0.24, "zz": 0.62, "yy": 0.18}
        for pbc in (True, False):
            exact = di.exact_dicke_ising_spin_solver(6, pbc=pbc)(coefficients)
            mps = tn.make_dicke_ising_dmrg_spin_solver(6, pbc=pbc, **sweeps)(coefficients).checked()
            np.testing.assert_allclose(mps.objective, exact.objective, atol=1e-10)
            for name, value in exact.aux.items():
                np.testing.assert_allclose(mps.aux[name], value, atol=1e-8, err_msg=name)

        chain = OpenIsingChain(L=8, J=0.65, h=0.55)
        fermions = -float(jnp.sum(chain.singular_values()))
        ising = tn.solve_ising_mixed_field_dmrg(8, 0.65, 0.55, eps=0.0, pbc=False, **sweeps).checked()
        np.testing.assert_allclose(ising.objective, fermions, atol=1e-10)

        for J, g, kind in ((-0.8, 0.85, "afm"), (0.4, 0.9, "sx_plus")):
            model = di.DickeIsingModel(4, g=g, J=J)
            exact = di.solve_dicke_ising_fock_exact(model, n_max=30)
            start = tn.make_spin_boson_seed_mps(4, 30, kind, alpha=-1.5)
            mps = tn.solve_dicke_ising_reference_dmrg(model, n_max=30, p0=start, **sweeps).checked()
            np.testing.assert_allclose(mps.objective, exact.objective, atol=1e-10)
            for name, value in exact.aux.items():
                np.testing.assert_allclose(mps.aux[name], value, atol=1e-8, err_msg=name)

        model = di.DickeIsingModel(6, g=0.85, J=-0.8)
        exact, mps = (
            di.solve_dicke_ising_ngs(model, solver, tol=1e-12, x_tol=1e-6).checked()
            for solver in (di.exact_dicke_ising_spin_solver(6), tn.make_dicke_ising_dmrg_spin_solver(6, **sweeps))
        )
        np.testing.assert_allclose(mps.objective, exact.objective, atol=1e-9)
        for name in OBSERVABLES:
            np.testing.assert_allclose(mps.aux[name], exact.aux[name], atol=1e-7, err_msg=name)
        assert mps.aux["spins_converged"]

        # No sweep meets a tolerance of zero.
        spins = tn.make_dicke_ising_dmrg_spin_solver(6, **sweeps | dict(tol=0.0, max_sweeps=4))
        assert not di.solve_dicke_ising_ngs(model, spins).aux["spins_converged"]
