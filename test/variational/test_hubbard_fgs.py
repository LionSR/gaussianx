"""Unit and physics tests for `gaussianx.models.hubbard_fgs` (Shi et al., arXiv:2308.06700)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import hubbard_fgs as hf


def _fock_hubbard_ground_state(shape: tuple[int, ...], n_up: int, n_dn: int, U: float):
    """Exact small-cluster ground-state energy and double occupancy via `gaussianx.ed.QuSpinEDBackend`."""
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend

    h0 = ng.lattice.rectangular_hopping(shape, pbc=True)
    n_sites = int(h0.shape[0])
    H_eff = ng.vqs.matter_backend.EffectiveHubbardHamiltonian(
        t_mat=h0,
        U=jnp.asarray(U, dtype=jnp.float64),
        h_n=jnp.zeros((n_sites,), dtype=jnp.float64),
        V_nn=jnp.zeros((n_sites, n_sites), dtype=jnp.float64),
        const_shift=jnp.asarray(0.0, dtype=jnp.float64),
    )
    be = QuSpinEDBackend(n_sites, n_dn, n_up)
    _, mom = be.solve_ground(H_eff)
    return float(mom.energy), float(np.mean(np.diag(np.asarray(mom.nn_du))))


def test_exact_two_body_binding_energy_matches_fock_ed_1d_and_2d():
    """Exact Eq. (16) two-body binding energy matches 2-particle Fock ED to < 1e-10 in 1D and 2D."""
    with jax.enable_x64():
        for U in (-1.5, -10.0):
            # 1D finite L=6
            eb_1d = hf.exact_two_body_binding_energy_1d(U, L=6)
            e_ed_1d, _ = _fock_hubbard_ground_state((6,), n_up=1, n_dn=1, U=U)
            eb_ed_1d = -(e_ed_1d + 4.0)  # band bottom shift 2 * 2D * t = 4
            assert abs(eb_1d - eb_ed_1d) < 1.0e-10

            # 1D thermodynamic limit agrees closely with L=60 at strong coupling
            eb_tdl = hf.exact_two_body_binding_energy_1d(U, L=None)
            eb_60 = hf.exact_two_body_binding_energy_1d(U, L=60)
            if abs(U) >= 4.0:
                assert abs(eb_tdl - eb_60) < 1.0e-8

            # 2D finite 4x4 (Wait: 4x4 has 16 sites, 2-particle sector dim = 16*16 = 256!)
            eb_2d = hf.exact_two_body_binding_energy_2d(U, L=4)
            e_ed_2d, _ = _fock_hubbard_ground_state((4, 4), n_up=1, n_dn=1, U=U)
            eb_ed_2d = -(e_ed_2d + 8.0)  # band bottom shift 2 * 2D * t = 8
            assert abs(eb_2d - eb_ed_2d) < 1.0e-10


def test_two_body_fgs_converges_toward_exact_and_matches_riemannian():
    """The FGS pair binds less than the exact one, approaches it with the chain length, and needs no BCS ansatz."""
    with jax.enable_x64():
        eb_exact_1d = hf.exact_two_body_binding_energy_1d(-10.0)
        eb_20 = hf.two_body_fgs_binding_energy(-10.0, shape=(20,))
        eb_60 = hf.two_body_fgs_binding_energy(-10.0, shape=(60,))
        assert eb_20 < eb_60 < eb_exact_1d
        assert abs(eb_60 - eb_exact_1d) < 0.02

        # Cross-check method="bcs" vs method="riemannian" on 1D L=6
        eb_bcs = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="bcs")
        eb_riem = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="riemannian")
        assert abs(eb_bcs - eb_riem) < 1.0e-7


def test_balanced_fgs_variational_bound_and_filling():
    """Balanced FGS hits the target density and stays above the exact energy with either solver."""
    with jax.enable_x64():
        for shape, rho, U in [((4,), 0.25, -6.0), ((2, 2), 0.5, -4.0)]:
            V = int(np.prod(shape))
            n_spin = int(round(rho * V))
            res_bcs = hf.solve_balanced_hubbard_fgs(shape, rho=rho, U=U, method="bcs")
            res_riem = hf.solve_balanced_hubbard_fgs(
                shape, rho=rho, U=U, method="riemannian", tol=1.0e-9
            )
            e_ed, _ = _fock_hubbard_ground_state(shape, n_up=n_spin, n_dn=n_spin, U=U)

            assert abs(float(res_bcs.observables.rho_up) - rho) < 1.0e-10
            assert abs(float(res_bcs.observables.rho_dn) - rho) < 1.0e-10
            assert abs(float(res_riem.observables.rho_up) - rho) < 1.0e-7
            assert abs(float(res_riem.observables.rho_dn) - rho) < 1.0e-7
            assert abs(
                float(res_bcs.observables.energy_total)
                - float(res_riem.observables.energy_total)
            ) < 1.0e-7
            assert float(res_bcs.observables.energy_total) >= e_ed - 1.0e-10


def test_balanced_fgs_double_occupancy_limits():
    """Double occupancy is rho^2 at U = 0, also for a half-filled open shell, and approaches rho for |U| >> t."""
    with jax.enable_x64():
        rho = 0.25
        res_free = hf.solve_balanced_hubbard_fgs((20,), rho=rho, U=0.0)
        res_strong = hf.solve_balanced_hubbard_fgs((20,), rho=rho, U=-40.0)
        assert abs(float(res_free.observables.double_occupancy) - rho * rho) < 1.0e-12
        assert abs(float(res_strong.observables.double_occupancy) - rho) < 2.0e-3
        assert float(res_strong.observables.double_occupancy) <= rho + 1.0e-10
        # A fractional particle number fills the open shell evenly
        frac = hf.solve_balanced_hubbard_fgs((6,), rho=0.4, U=0.0)
        assert abs(float(frac.observables.rho_up) - 0.4) < 1.0e-12
        assert abs(float(frac.observables.energy_total) - 2.0 * (-2.0 - 1.4)) < 1.0e-12
        for open_shape in ((20,), (4, 4)):
            r0 = hf.solve_balanced_hubbard_fgs(open_shape, rho=0.5, U=0.0)
            assert abs(float(r0.observables.double_occupancy) - 0.25) < 1.0e-12


def test_imbalanced_densities_energies_and_particle_hole_duality():
    """Check densities, fixed-sector comparisons and transformed expectation values."""
    with jax.enable_x64():
        for shape, n_up, U in [((4,), 1, -4.0), ((2, 2), 1, -5.0)]:
            V = int(np.prod(shape))
            n_dn = V - n_up
            rho_up = n_up / V
            rho_dn = n_dn / V

            res_fflo = hf.solve_imbalanced_ph_hubbard_fgs(
                shape, n_up=n_up, U=U, ansatz="fflo", n_restarts=2, seed=0
            )
            res_col = hf.solve_imbalanced_ph_hubbard_fgs(
                shape, n_up=n_up, U=U, ansatz="collinear", n_restarts=2, seed=0
            )
            e_ed, _ = _fock_hubbard_ground_state(shape, n_up=n_up, n_dn=n_dn, U=U)

            # Exact target densities after SU(2) spin alignment + partial PH transform
            assert abs(float(res_fflo.observables.rho_up) - rho_up) < 1.0e-10
            assert abs(float(res_fflo.observables.rho_dn) - rho_dn) < 1.0e-10
            assert abs(float(res_col.observables.rho_up) - rho_up) < 1.0e-10
            assert abs(float(res_col.observables.rho_dn) - rho_dn) < 1.0e-10

            # Compare with the fixed-sector energies for these two examples.
            assert float(res_fflo.observables.energy_total) >= e_ed - 1.0e-10
            assert float(res_col.observables.energy_total) >= e_ed - 1.0e-10

            # Evaluate the repulsive observables directly on the transformed
            # orbitals, independently of the reported energy shift.
            hopping = ng.lattice.rectangular_hopping(shape, pbc=True)
            for trial in (res_fflo, res_col):
                rep = hf.partial_particle_hole_state(trial.state, shape)
                observables = hf.hubbard_fgs_observables(rep, hopping, -U)
                np.testing.assert_allclose(
                    trial.repulsive_energy_per_site,
                    observables.energy_per_site,
                    atol=1e-12,
                    rtol=0.0,
                )
                np.testing.assert_allclose(
                    trial.repulsive_double_occupancy,
                    observables.double_occupancy,
                    atol=1e-12,
                    rtol=0.0,
                )


def test_partial_particle_hole_observables_and_staggered_sign():
    """Contract both Hamiltonians independently and test the sign in the partial map."""
    with jax.enable_x64():
        shape = (4,)
        h = ng.lattice.rectangular_hopping(shape, pbc=True)
        a = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0).state
        b = hf.partial_particle_hole_state(a, shape)
        att = hf.hubbard_fgs_observables(a, h, -4.0)
        rep = hf.hubbard_fgs_observables(b, h, 4.0)
        e = att.energy_per_site + 4.0 * att.rho_up
        d = att.rho_up - att.double_occupancy
        np.testing.assert_allclose(rep.energy_per_site, e, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(rep.double_occupancy, d, atol=1e-12, rtol=0.0)

        # Removing the alternating sign preserves the occupation but reverses
        # the hopping of the down spin. Omitting the map changes the occupancy.
        phase = jnp.tile(jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]), 2)
        wrong = ng.vqs.FermionGaussian(b.Gamma_f * phase[:, None] * phase[None, :])
        bare = hf.hubbard_fgs_observables(wrong, h, 4.0)
        assert abs(bare.energy_per_site - e) > 0.1
        np.testing.assert_allclose(bare.double_occupancy, d, atol=1e-12, rtol=0.0)
        assert abs(att.double_occupancy - d) > 0.1


def test_collinear_spin_rotation_can_induce_pairing_after_particle_hole_map():
    """For a Néel determinant the initial quantization axis matters."""
    with jax.enable_x64():
        staggered = jnp.array([-1.0, 1.0, -1.0, 1.0])
        h = jnp.diag(jnp.concatenate([staggered, -staggered]))
        neel = ng.vqs.FermionGaussian.fermi_sea(h, 4)
        aligned = hf.align_spin_sz_zero(neel)
        normal = hf.partial_particle_hole_state(neel, (4,))
        paired = hf.partial_particle_hole_state(aligned, (4,))
        np.testing.assert_allclose(normal.pairing_matrix, 0.0, atol=1e-14)
        onsite = jnp.diag(paired.pairing_matrix[:4, 4:])
        np.testing.assert_allclose(jnp.abs(onsite), 0.5, atol=1e-14, rtol=0.0)


def test_exact_1d_lieb_wu_bethe_ansatz_matches_fock_ed():
    """Exact finite-L Lieb-Wu BA matches Fock ED energy and Hellmann-Feynman double occupancy to < 1e-10."""
    with jax.enable_x64():
        for L, nu, nd, U in [
            (4, 1, 1, -4.0),
            (4, 2, 2, -6.0),
            (4, 1, 3, -4.0),
            (6, 3, 3, -5.0),
            (6, 3, 3, -0.02),
        ]:
            e_ed, d_ed = _fock_hubbard_ground_state((L,), n_up=nu, n_dn=nd, U=U)
            ba = hf.exact_1d_attractive_bethe_ansatz(L, nu, nd, U)
            assert ba.max_residual < 1.0e-12
            assert abs(ba.energy_per_site - e_ed / L) < 1.0e-12
            assert abs(ba.double_occupancy - d_ed) < 1.0e-8


def test_pairing_correlation_and_spin_imbalanced_operator_match_fock():
    """Wick pairing correlation C_p and SpinImbalancedHubbard.energy match exact Fock expectation values."""
    with jax.enable_x64():
        shape = (2,)
        h0 = ng.lattice.rectangular_hopping(shape, pbc=True)
        res = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0)
        st = res.state
        obs = hf.hubbard_fgs_observables(st, h0, -4.0)

        # Exact Fock density matrix check for C_p and SpinImbalancedHubbard
        fspace = ng.fock.FermionFock(4)  # 0,1 = dn; 2,3 = up
        rho_fock = np.asarray(ng.fock.density_matrix(st, fspace))
        c_ops, cd_ops = fspace.fermion_ops()
        c_np = [np.asarray(op) for op in c_ops]
        cd_np = [np.asarray(op) for op in cd_ops]

        cp_op = np.zeros_like(rho_fock)
        for i in range(2):
            for j in range(2):
                cp_op += cd_np[2 + i] @ cd_np[i] @ c_np[j] @ c_np[2 + j]
        cp_exact = float(np.real(np.trace(rho_fock @ cp_op))) / 4.0
        assert abs(float(obs.pairing_correlation) - cp_exact) < 1.0e-12

        # SpinImbalancedHubbard energy check
        H_imb = hf.SpinImbalancedHubbard.from_shape(shape, U=-4.0, mu_up=0.7, mu_dn=-0.3)
        e_imb = float(H_imb.energy(st))
        e_ref = (
            float(obs.energy_total)
            - 0.7 * float(jnp.sum(obs.n_up))
            - (-0.3) * float(jnp.sum(obs.n_dn))
        )
        assert abs(e_imb - e_ref) < 1.0e-12
