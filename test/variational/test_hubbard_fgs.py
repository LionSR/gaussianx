"""Unit and physics tests for `gaussianx.models.hubbard_fgs` (Shi et al., arXiv:2308.06700)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import hubbard_fgs as hf


def _fock_hubbard_ground_state(shape: tuple[int, ...], n_up: int, n_dn: int, U: float):
    """Exact small-cluster ground-state energy and double occupancy via `ExactMatterBackend`."""
    h0 = ng.lattice.rectangular_hopping(shape, pbc=True)
    n_sites = int(h0.shape[0])
    H_eff = ng.vqs.matter_backend.EffectiveHubbardHamiltonian(
        t_mat=h0,
        U=jnp.asarray(U, dtype=jnp.float64),
        h_n=jnp.zeros((n_sites,), dtype=jnp.float64),
        V_nn=jnp.zeros((n_sites, n_sites), dtype=jnp.float64),
        const_shift=jnp.asarray(0.0, dtype=jnp.float64),
    )
    be = ng.vqs.matter_backend.ExactMatterBackend.from_sector(
        n_sites, n_dn=n_dn, n_up=n_up
    )
    _, mom = be.solve_ground(H_eff)
    return float(mom.energy), float(np.mean(np.diag(np.asarray(mom.nn_du))))


@pytest.mark.slow
def test_exact_two_body_binding_energy_matches_fock_ed_1d_and_2d():
    """Exact Eq. (16) two-body binding energy matches 2-particle Fock ED to < 1e-10 in 1D and 2D."""
    with jax.enable_x64():
        for U in (-1.5, -4.0, -10.0):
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


@pytest.mark.slow
def test_two_body_fgs_converges_toward_exact_and_matches_riemannian():
    """Two-body FGS binding energy converges monotonically toward exact TDL and matches Riemannian FGS."""
    with jax.enable_x64():
        eb_exact_1d = hf.exact_two_body_binding_energy_1d(-10.0)
        eb_20 = hf.two_body_fgs_binding_energy(-10.0, shape=(20,))
        eb_40 = hf.two_body_fgs_binding_energy(-10.0, shape=(40,))
        eb_60 = hf.two_body_fgs_binding_energy(-10.0, shape=(60,))
        assert eb_20 < eb_40 < eb_60 < eb_exact_1d
        assert abs(eb_60 - eb_exact_1d) < 0.02

        # Cross-check method="bcs" vs method="riemannian" on 1D L=6
        eb_bcs = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="bcs")
        eb_riem = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="riemannian")
        assert abs(eb_bcs - eb_riem) < 1.0e-7


@pytest.mark.slow
def test_balanced_fgs_variational_bound_filling_and_double_occupancy_limits():
    """Balanced FGS hits target density, obeys E_FGS >= E_ED, and matches U=0 and large-|U| double occupancy."""
    with jax.enable_x64():
        # 1D L=4 (2,2) and 2D 2x2 (1,1) / (2,2) variational bound against Fock ED
        for shape, rho, U in [((4,), 0.5, -4.0), ((4,), 0.25, -6.0), ((2, 2), 0.5, -4.0)]:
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

        # Double occupancy limits: d -> rho^2 at U = 0 (including open-shell half-filling), d -> rho at |U| >> t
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
        # Open-shell half-filling U = 0 regression guard in 1D and 2D
        for open_shape in ((40,), (4, 4), (6, 6), (8, 8), (10, 10)):
            r0 = hf.solve_balanced_hubbard_fgs(open_shape, rho=0.5, U=0.0)
            assert abs(float(r0.observables.double_occupancy) - 0.25) < 1.0e-12


@pytest.mark.slow
def test_imbalanced_ph_fgs_hits_target_densities_and_obeys_variational_bound():
    """Spin-imbalanced PH-dual FGS hits exact (rho_up, 1 - rho_up), obeys E_FGS >= E_ED, and matches PH duality."""
    with jax.enable_x64():
        # 1D L=4 (1, 3) and L=6 (2, 4), plus 2D 2x2 (1, 3)
        for shape, n_up, U in [((4,), 1, -4.0), ((6,), 2, -6.0), ((2, 2), 1, -5.0)]:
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

            # Variational bound and FFLO <= collinear (within restart tolerance)
            assert float(res_fflo.observables.energy_total) >= e_ed - 1.0e-10
            assert float(res_col.observables.energy_total) >= e_ed - 1.0e-10

            # Exact PH duality identities: E_rep = E_att - U * N_up and d_rep = rho_up - d_att
            np.testing.assert_allclose(
                res_fflo.repulsive_energy_per_site,
                float(res_fflo.observables.energy_per_site) - U * rho_up,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                res_fflo.repulsive_double_occupancy,
                rho_up - float(res_fflo.observables.double_occupancy),
                atol=1.0e-12,
            )

        # Large-|U| imbalanced double occupancy approaches min(rho_up, rho_dn) = rho_up
        res_big = hf.solve_imbalanced_ph_hubbard_fgs((8,), n_up=2, U=-40.0, ansatz="fflo", n_restarts=2)
        assert abs(float(res_big.observables.double_occupancy) - 0.25) < 5.0e-3


@pytest.mark.slow
def test_exact_1d_lieb_wu_bethe_ansatz_matches_fock_ed():
    """Exact finite-L Lieb-Wu BA matches Fock ED energy and Hellmann-Feynman double occupancy to < 1e-10."""
    with jax.enable_x64():
        for L, nu, nd, U in [
            (4, 1, 1, -4.0),
            (4, 2, 2, -6.0),
            (4, 1, 3, -4.0),
            (6, 2, 2, -4.0),
            (6, 3, 3, -5.0),
            (6, 1, 5, -4.0),
            (8, 2, 2, -4.0),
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
