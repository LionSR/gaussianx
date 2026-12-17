"""End-to-end ground-state NGSMPS and real-time TD-NGSMPS tests for `QuimbMPSBackend`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vargaussx.lattice import PeriodicLattice
from vargaussx.models.ngsed import (
    HubbardHolsteinNGSState,
    effective_hamiltonian_params,
    evolve_td_ngsed,
    ngsed_observables,
    solve_ngsed_ground,
    solve_ngsmps_realspace_ground,
)
from vargaussx.vqs import EffectiveHubbardHamiltonian, ExactMatterBackend


def _open_cylinder_hopping(Lx: int, Ly: int, *, t: float = 1.0, pbc_y: bool = False) -> jnp.ndarray:
    """Build `(Lx*Ly, Lx*Ly)` nearest-neighbor hopping matrix (open in x, optional PBC in y)."""
    N = Lx * Ly
    H = np.zeros((N, N), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            if x + 1 < Lx:
                j = (x + 1) * Ly + y
                H[i, j] = H[j, i] = -t
            if y + 1 < Ly:
                j = x * Ly + (y + 1)
                H[i, j] = H[j, i] = -t
            elif pbc_y and Ly > 2:
                j = x * Ly + 0
                H[i, j] = H[j, i] = -t
    return jnp.asarray(H, dtype=jnp.float64)


def test_quimb_ground_state_ngsmps_2x2_with_peierls():
    """Ground-state NGSMPS matches ExactKet on 2x2 (including complex Peierls flux) to < 1e-10."""
    pytest.importorskip("quimb")
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig

    with jax.enable_x64():
        lat = PeriodicLattice.square(2, 2)
        U_val, om_val, g_val = 2.5, 2.0, 1.2
        A_vec = jnp.array([0.23, -0.17], dtype=jnp.float64)

        st_ed = solve_ngsed_ground(lat, 2, 2, U=U_val, omega=om_val, g=g_val, A_vec=A_vec, tol=1e-12)
        obs_ed = ngsed_observables(lat, st_ed, U=U_val, omega=om_val, g=g_val, A_vec=A_vec)

        mps_be = QuimbMPSBackend(
            lat.n_sites,
            2,
            2,
            config=QuimbMPSConfig(
                max_bond=32,
                cutoff=1e-13,
                mpo_cutoff=1e-13,
                max_sweeps=14,
                dmrg_tol=1e-12,
                penalty=20.0,
                max_number_var=1e-10,
                local_eig_tol=1e-11,
                local_eig_ncv=24,
            ),
        )
        st_mps = solve_ngsed_ground(
            lat, 2, 2, U=U_val, omega=om_val, g=g_val, A_vec=A_vec, tol=1e-11, backend=mps_be
        )
        obs_mps = ngsed_observables(
            lat, st_mps, U=U_val, omega=om_val, g=g_val, A_vec=A_vec, backend=mps_be
        )

        assert abs(float(obs_mps["E"]) - float(obs_ed["E"])) < 1e-10
        var_dn, var_up = mps_be.number_variance(st_mps.matter_state)
        assert var_dn + var_up < 1e-12

        for key in ("N_pi", "S_pi", "n_d", "m_z2", "n_ph", "P_s", "P_d", "E_kin"):
            np.testing.assert_allclose(float(obs_mps[key]), float(obs_ed[key]), atol=1e-8, err_msg=key)


def test_quimb_ground_state_ngsmps_tilted_8():
    """Ground-state NGSMPS matches ExactKet on tilted_8 (3,3) to < 1e-8 in energy and < 1e-7 in observables."""
    pytest.importorskip("quimb")
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig

    with jax.enable_x64():
        lat = PeriodicLattice.tilted_8()
        U_val, om_val, g_val = 2.0, 2.0, 1.4

        st_ed = solve_ngsed_ground(lat, 3, 3, U=U_val, omega=om_val, g=g_val, tol=1e-11)
        obs_ed = ngsed_observables(lat, st_ed, U=U_val, omega=om_val, g=g_val)

        mps_be = QuimbMPSBackend(
            lat.n_sites,
            3,
            3,
            config=QuimbMPSConfig(
                max_bond=144,
                cutoff=1e-12,
                mpo_cutoff=1e-12,
                max_sweeps=12,
                dmrg_tol=1e-10,
                penalty=15.0,
                max_number_var=1e-8,
                local_eig_tol=1e-8,
                local_eig_ncv=16,
            ),
        )
        st_mps = solve_ngsed_ground(
            lat, 3, 3, U=U_val, omega=om_val, g=g_val, tol=1e-10, multi_start=False, backend=mps_be
        )
        obs_mps = ngsed_observables(lat, st_mps, U=U_val, omega=om_val, g=g_val, backend=mps_be)

        assert abs(float(obs_mps["E"]) - float(obs_ed["E"])) < 1e-8
        var_dn, var_up = mps_be.number_variance(st_mps.matter_state)
        assert var_dn + var_up < 1e-10

        for key in ("N_pi", "S_pi", "n_d", "m_z2", "n_ph", "P_s", "P_d"):
            np.testing.assert_allclose(float(obs_mps[key]), float(obs_ed[key]), atol=1e-7, err_msg=key)


def test_quimb_realspace_inhomogeneous_2x4_cylinder():
    """Inhomogeneous open-boundary 2x4 real-space WeylLangFirsov NGSMPS matches ExactMatterBackend."""
    pytest.importorskip("quimb")
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig, snake_order_2d

    with jax.enable_x64():
        Lx, Ly = 4, 2
        N = Lx * Ly
        # Open-boundary 4x2 ladder with mild inhomogeneous onsite disorder / edge pinning
        t_bare = _open_cylinder_hopping(Lx, Ly, t=1.0, pbc_y=False)
        t_bare = t_bare + jnp.diag(jnp.linspace(-0.15, 0.15, N))
        U_val, om_val, g_val = 3.0, 2.0, 1.3
        order = snake_order_2d(Lx, Ly)

        ed_be = ExactMatterBackend.from_sector(N, 3, 3, lanczos_m=45)
        mps_be = QuimbMPSBackend(
            N,
            3,
            3,
            config=QuimbMPSConfig(
                max_bond=144,
                cutoff=1e-12,
                mpo_cutoff=1e-12,
                max_sweeps=12,
                dmrg_tol=1e-10,
                penalty=15.0,
                max_number_var=1e-8,
                local_eig_tol=1e-8,
                local_eig_ncv=16,
                site_order=order,
            ),
        )

        res_ed = solve_ngsmps_realspace_ground(
            t_bare, U_val, g_val, om_val, ed_be, max_iter=35, tol=1e-10, squeezing="diagonal", multi_start=False
        )
        res_mps = solve_ngsmps_realspace_ground(
            t_bare, U_val, g_val, om_val, mps_be, max_iter=35, tol=1e-9, squeezing="diagonal", multi_start=False
        )

        assert abs(res_mps.energy - res_ed.energy) < 1e-8
        var_dn, var_up = mps_be.number_variance(res_mps.matter_state)
        assert var_dn + var_up < 1e-10
        np.testing.assert_allclose(
            np.asarray(res_mps.moments.density), np.asarray(res_ed.moments.density), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(res_mps.moments.density_density),
            np.asarray(res_ed.moments.density_density),
            atol=1e-6,
        )
        # Verify genuine inhomogeneous phonon dressing and displacement (x0 != 0 due to open ends!)
        assert float(jnp.max(jnp.abs(res_mps.bosons.Delta_R[:N]))) > 1e-3
        assert float(jnp.max(jnp.abs(res_mps.weyl.W_x))) > 0.1


def test_quimb_tdvp_and_td_ngsmps_2x2():
    """Real-time TD-NGSMPS matches ExactKet on 2x2 to < 1e-6 with energy drift < 1e-7 and |det Gamma - 1| < 1e-12."""
    pytest.importorskip("quimb")
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig, exact_ket_to_mps, mps_to_exact_ket

    with jax.enable_x64():
        lat = PeriodicLattice.square(2, 2)
        U_val, om_val, g_val = 4.0, 2.0, 1.2
        mps_be = QuimbMPSBackend(
            lat.n_sites,
            2,
            2,
            config=QuimbMPSConfig(
                max_bond=32,
                cutoff=1e-13,
                mpo_cutoff=1e-13,
                tdvp_cutoff=1e-13,
                tdvp_krylov_m=20,
                penalty=60.0,
                max_number_var=1e-10,
            ),
        )
        ed_be = ExactMatterBackend.from_sector(lat.n_sites, 2, 2, krylov_m=20)

        # 1. Standalone 2-site TDVP step with complex Peierls flux matches ExactKet.krylov_step to < 1e-12
        st_hub_ed = solve_ngsed_ground(lat, 2, 2, U=U_val, omega=om_val, g=0.0, tol=1e-12)
        params_t = effective_hamiltonian_params(
            lat,
            jnp.array([0.5, 0.2, -0.1, 0.2]),
            jnp.array([0.0, 0.1, 0.15, 0.1]),
            jnp.broadcast_to(jnp.eye(2), (4, 2, 2)),
            jnp.zeros((2,)),
            U=U_val,
            omega=om_val,
            g=g_val,
        )
        H_test = EffectiveHubbardHamiltonian.from_ngsed_params(
            lat, params_t, U=U_val, A_vec=jnp.array([0.3, -0.2])
        )
        mps0 = exact_ket_to_mps(st_hub_ed.psi_e, cutoff=1e-14)
        ket_step, _ = ed_be.step_real_time(st_hub_ed.psi_e, H_test, 0.05)
        mps_step, _ = mps_be.step_real_time(mps0, H_test, 0.05)
        ket_from_mps = mps_to_exact_ket(mps_step, st_hub_ed.psi_e.space)
        np.testing.assert_allclose(np.asarray(ket_from_mps.psi), np.asarray(ket_step.psi), atol=1e-12)

        # 2. Coupled real-time TD-NGSMPS quench (g = 0 -> g = 1.2) matching ExactKet to < 1e-6
        st_mps0 = HubbardHolsteinNGSState(
            matter_state=mps0,
            u_q=st_hub_ed.u_q,
            v_q=st_hub_ed.v_q,
            Gamma_q=st_hub_ed.Gamma_q,
            Delta_R0=st_hub_ed.Delta_R0,
            lattice=lat,
            n_dn=2,
            n_up=2,
        )

        def obs_ed_fn(t_val, st):
            o = ngsed_observables(lat, st, U=U_val, omega=om_val, g=g_val)
            return (o["E"], o["N_pi"], o["S_pi"], o["P_d"])

        def obs_mps_fn(t_val, st):
            o = ngsed_observables(lat, st, U=U_val, omega=om_val, g=g_val, backend=mps_be)
            dets = st.Gamma_q[:, 0, 0] * st.Gamma_q[:, 1, 1] - st.Gamma_q[:, 0, 1] ** 2
            return (o["E"], o["N_pi"], o["S_pi"], o["P_d"], jnp.max(jnp.abs(dets - 1.0)))

        fin_ed, _, traj_ed = evolve_td_ngsed(
            lat, st_hub_ed, U=U_val, omega=om_val, g=g_val, dt=0.005, n_steps=40, stride=4,
            observe=obs_ed_fn, integrator="gl4",
        )
        fin_mps, _, traj_mps = evolve_td_ngsed(
            lat, st_mps0, U=U_val, omega=om_val, g=g_val, dt=0.005, n_steps=40, stride=4,
            observe=obs_mps_fn, backend=mps_be,
        )

        E_mps = np.asarray(traj_mps[0])
        N_mps = np.asarray(traj_mps[1])
        S_mps = np.asarray(traj_mps[2])
        Pd_mps = np.asarray(traj_mps[3])
        det_err = np.asarray(traj_mps[4])

        assert float(np.max(np.abs(E_mps - E_mps[0]))) < 1e-7
        assert float(np.max(det_err)) < 1e-12
        np.testing.assert_allclose(E_mps, np.asarray(traj_ed[0]), atol=1e-6)
        np.testing.assert_allclose(N_mps, np.asarray(traj_ed[1]), atol=1e-6)
        np.testing.assert_allclose(S_mps, np.asarray(traj_ed[2]), atol=1e-6)
        np.testing.assert_allclose(Pd_mps, np.asarray(traj_ed[3]), atol=1e-6)
        # Confirm nontrivial polaron quench dynamics
        assert float(jnp.max(jnp.abs(fin_mps.u_q[1:]))) > 0.005
        np.testing.assert_allclose(np.asarray(fin_mps.u_q), np.asarray(fin_ed.u_q), atol=1e-6)

        # 3. Also verify Strang-split TD-NGSMPS matches ExactMatterBackend Strang to < 1e-11
        st_ed_wrap = HubbardHolsteinNGSState(
            matter_state=st_hub_ed.psi_e,
            u_q=st_hub_ed.u_q,
            v_q=st_hub_ed.v_q,
            Gamma_q=st_hub_ed.Gamma_q,
            Delta_R0=st_hub_ed.Delta_R0,
            lattice=lat,
            n_dn=2,
            n_up=2,
        )
        fin_str_ed, _, _ = evolve_td_ngsed(
            lat, st_ed_wrap, U=U_val, omega=om_val, g=g_val, dt=0.005, n_steps=10,
            integrator="strang", backend=ed_be,
        )
        fin_str_mps, _, _ = evolve_td_ngsed(
            lat, st_mps0, U=U_val, omega=om_val, g=g_val, dt=0.005, n_steps=10,
            integrator="strang", backend=mps_be,
        )
        np.testing.assert_allclose(np.asarray(fin_str_mps.u_q), np.asarray(fin_str_ed.u_q), atol=1e-11)
        np.testing.assert_allclose(np.asarray(fin_str_mps.v_q), np.asarray(fin_str_ed.v_q), atol=1e-11)
        dets_str = fin_str_mps.Gamma_q[:, 0, 0] * fin_str_mps.Gamma_q[:, 1, 1] - fin_str_mps.Gamma_q[:, 0, 1] ** 2
        assert float(jnp.max(jnp.abs(dets_str - 1.0))) < 1e-12
