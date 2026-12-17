"""Fast exact-ED, conservation, reduction, and PyTree tests for `vargaussx.models.anderson_holstein`."""

from __future__ import annotations

import ast
import functools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vargaussx import driver
from vargaussx.models import anderson_holstein as ah
from vargaussx.models import kondo_parity as kp
from vargaussx.operator.schwinger import _dense_fermion_ops, _expm_herm


def test_g_zero_exact_reduction_to_anderson_parity():
    """At g=0 with vacuum phonon and lam=0, AndersonHolstein reduces identically to AndersonParity."""
    with jax.enable_x64():
        L = 2
        H_pure = kp.anderson_chain(N_bath=L, eps_d=-0.5, U=1.0, V=0.4, hz=0.12, gamma=1.0)
        H_ah = ah.anderson_holstein_chain(
            N_bath=L, eps_d=-0.5, U=1.0, V=0.4, omega_b=1.3, g=0.0, hz=0.12, gamma=1.0
        )
        seed_f = kp.anderson_seed(H_pure.h_bath, f_occ=1.0, gamma=1.0)
        st_ah = ah.AndersonHolsteinState.vacuum_phonon(seed_f.Gamma_f)

        # Exact energy, observables, and both real/imaginary TDVP fermion tangents match to <1e-13:
        np.testing.assert_allclose(H_ah.energy(st_ah), H_pure.energy(seed_f), atol=1e-13)
        np.testing.assert_allclose(
            H_ah.impurity_occupancy(st_ah), H_pure.impurity_occupancy(seed_f), atol=1e-13
        )
        np.testing.assert_allclose(
            H_ah.impurity_mz(st_ah), H_pure.impurity_mz(seed_f), atol=1e-13
        )
        np.testing.assert_allclose(
            st_ah.imaginary_time_rhs(H_ah.with_static_frame(True).with_real_equilibrium(True)).Gamma_f,
            seed_f.imaginary_time_rhs(H_pure).Gamma_f,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            st_ah.real_time_rhs(H_ah.with_static_frame(True)).Gamma_f,
            seed_f.real_time_rhs(H_pure).Gamma_f,
            atol=1e-13,
        )
        np.testing.assert_allclose(H_ah.phonon_number(st_ah), 0.0, atol=1e-14)


def test_exact_fock_ed_observables_and_atomic_limit_moving_frame():
    """Verify energy & all lab-frame observables to <1e-11 vs Fock ED, plus exact V=0 quench."""
    with jax.enable_x64():
        L = 2
        N_ph = 24
        b_mat = np.diag(np.sqrt(np.arange(1, N_ph, dtype=np.float64)), 1).astype(np.complex128)
        bd_mat = b_mat.conj().T
        x_mat = bd_mat + b_mat
        p_mat = 1j * (bd_mat - b_mat)
        nb_mat = bd_mat @ b_mat
        I_ph = np.eye(N_ph, dtype=np.complex128)
        R_vec = [x_mat, p_mat]
        sigma_2 = np.array([[0.0, 1.0], [-1.0, 0.0]])

        n_full = 2 + 2 * L
        cf, cfd = _dense_fermion_ops(n_full)
        d_dn, dd_dn, d_up, dd_up = cf[0], cfd[0], cf[1], cfd[1]
        c_dn, cd_dn = cf[2 : 2 + L], cfd[2 : 2 + L]
        c_up, cd_up = cf[2 + L :], cfd[2 + L :]
        dim_f = 1 << n_full
        I_f = np.eye(dim_f, dtype=np.complex128)
        n_d_op = dd_up @ d_up + dd_dn @ d_dn
        docc_op = (dd_up @ d_up) @ (dd_dn @ d_dn)
        mz_op = dd_up @ d_up - dd_dn @ d_dn
        N_L_op = cd_dn[0] @ c_dn[0] + cd_up[0] @ c_up[0]
        N_R_op = cd_dn[1] @ c_dn[1] + cd_up[1] @ c_up[1]
        N_up_bath = sum(cd_up[j] @ c_up[j] for j in range(L))

        eps_d, U, V_L, V_R = -0.41, 0.77, 0.29, 0.23
        mu_L, mu_R, hz, omega_b, g_ep, n_0, gamma = 0.11, -0.18, 0.14, 1.12, 0.35, 2.0, 1.0
        h_bath = np.array([[-mu_L, 0.0], [0.0, -mu_R]], dtype=np.float64)

        H_f = (
            eps_d * n_d_op
            + U * docc_op
            - hz * mz_op
            - mu_L * N_L_op
            - mu_R * N_R_op
            + V_L * (cd_dn[0] @ d_dn + dd_dn @ c_dn[0] + cd_up[0] @ d_up + dd_up @ c_up[0])
            + V_R * (cd_dn[1] @ d_dn + dd_dn @ c_dn[1] + cd_up[1] @ d_up + dd_up @ c_up[1])
        )
        H_full = (
            np.kron(H_f, I_ph)
            + np.kron(I_f, omega_b * nb_mat)
            + g_ep * np.kron(n_0 * I_f - n_d_op, x_mat)
        )

        # Build exact parity embedding U_A @ W_gamma:
        n_red = 1 + 2 * L
        cr, crd = _dense_fermion_ops(n_red)
        fd_r = crd[0]
        dim_r = 1 << n_red
        C_ops = cr + crd
        vac_full = np.zeros(dim_f, dtype=np.complex128)
        vac_full[0] = 1.0
        Sigma_y = (
            1j * (d_dn @ d_up)
            - 1j * (dd_up @ dd_dn)
            - 1j * (dd_up @ d_dn)
            + 1j * (dd_dn @ d_up)
        )
        U_A = (I_f + 1j * Sigma_y @ _expm_herm(N_up_bath, 1j * np.pi)) / math.sqrt(2.0)
        ket_gs = (dd_up + gamma * dd_dn) @ vac_full / math.sqrt(2.0)
        ket_gc = (I_f + gamma * (dd_up @ dd_dn)) @ vac_full / math.sqrt(2.0)
        W_g = np.zeros((dim_f, dim_r), dtype=np.complex128)
        vac_r = np.zeros(dim_r, dtype=np.complex128)
        vac_r[0] = 1.0
        for mask in range(1 << (2 * L)):
            v_r0, v_fs, v_fc, pop = vac_r.copy(), ket_gs.copy(), ket_gc.copy(), 0
            for k in range(2 * L - 1, -1, -1):
                if (mask >> k) & 1:
                    v_r0 = crd[1 + k] @ v_r0
                    v_fs = cfd[2 + k] @ v_fs
                    v_fc = cfd[2 + k] @ v_fc
                    pop += 1
            idx0 = int(np.argmax(np.abs(v_r0)))
            W_g[:, idx0] = v_fs / v_r0[idx0]
            v_r1 = fd_r @ v_r0
            idx1 = int(np.argmax(np.abs(v_r1)))
            W_g[:, idx1] = ((-1.0 if pop % 2 else 1.0) * v_fc) / v_r1[idx1]

        # Random complex paired fermion state + displaced squeezed boson + 2-quadrature lam:
        rng = np.random.default_rng(42)
        Af = rng.normal(size=(n_red, n_red)) + 1j * rng.normal(size=(n_red, n_red))
        Af = 0.5 * (Af + Af.conj().T)
        Bf = rng.normal(size=(n_red, n_red)) + 1j * rng.normal(size=(n_red, n_red))
        Bf = 0.5 * (Bf - Bf.T)
        Om_f = np.block([[Af, Bf], [Bf.conj().T, -Af.T]])
        K_f = sum(
            0.5 * Om_f[a, b] * (C_ops[a].conj().T @ C_ops[b])
            for a in range(2 * n_red)
            for b in range(2 * n_red)
        )
        _, evecs_f = np.linalg.eigh(0.5 * (K_f + K_f.conj().T))
        ket_f = evecs_f[:, 0]
        Gamma_f = np.array(
            [
                [np.vdot(ket_f, C_ops[a] @ C_ops[b].conj().T @ ket_f) for b in range(2 * n_red)]
                for a in range(2 * n_red)
            ]
        )

        Delta_R = np.array([0.32, -0.21])
        r_sq, phi_sq = 0.18, 0.55
        cp, sp = math.cos(0.5 * phi_sq), math.sin(0.5 * phi_sq)
        Rot = np.array([[cp, -sp], [sp, cp]])
        S_b = Rot @ np.diag([math.exp(r_sq), math.exp(-r_sq)]) @ Rot.T
        Gamma_b = S_b @ S_b.T
        xi_b = -sigma_2 @ (Rot @ np.diag([r_sq, -r_sq]) @ Rot.T)
        xi_b = 0.5 * (xi_b + xi_b.T)
        gen_sq = sum(0.25 * xi_b[a, b] * (R_vec[a] @ R_vec[b]) for a in range(2) for b in range(2))
        gen_disp = 0.5 * (Delta_R[1] * x_mat - Delta_R[0] * p_mat)
        vac_b = np.zeros(N_ph, dtype=np.complex128)
        vac_b[0] = 1.0
        ket_b = _expm_herm(gen_disp, 1j) @ _expm_herm(gen_sq, -1j) @ vac_b

        lam = np.array([0.19, 0.34])
        U_ph = _expm_herm(np.kron(n_0 * I_f - n_d_op, lam[0] * x_mat + lam[1] * p_mat), 1j)
        ket_orig = U_ph @ np.kron(U_A @ W_g @ ket_f, ket_b)

        H_ah = ah.AndersonHolsteinHamiltonian.create(
            jnp.asarray(h_bath),
            eps_d=eps_d,
            U=U,
            V_L=V_L,
            V_R=V_R,
            omega_b=omega_b,
            g=g_ep,
            n_0=n_0,
            hz=hz,
            gamma=gamma,
            left_contact=0,
            right_contact=1,
            n_left=1,
        )
        st = ah.AndersonHolsteinState(
            Delta_R=jnp.asarray(Delta_R),
            Gamma_b=jnp.asarray(Gamma_b),
            Gamma_f=jnp.asarray(Gamma_f),
            lam=jnp.asarray(lam),
        )
        obs = H_ah.observables(st)
        NL_full, NR_full = np.kron(N_L_op, I_ph), np.kron(N_R_op, I_ph)

        np.testing.assert_allclose(obs.energy, np.vdot(ket_orig, H_full @ ket_orig).real, atol=1e-11)
        np.testing.assert_allclose(
            obs.n_d, np.vdot(ket_orig, np.kron(n_d_op, I_ph) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.docc, np.vdot(ket_orig, np.kron(docc_op, I_ph) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.m_z, np.vdot(ket_orig, np.kron(mz_op, I_ph) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.x, np.vdot(ket_orig, np.kron(I_f, x_mat) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.p, np.vdot(ket_orig, np.kron(I_f, p_mat) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.n_b, np.vdot(ket_orig, np.kron(I_f, nb_mat) @ ket_orig).real, atol=1e-11
        )
        np.testing.assert_allclose(
            obs.I_L,
            (-1j * np.vdot(ket_orig, (H_full @ NL_full - NL_full @ H_full) @ ket_orig)).real,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            obs.I_R,
            (+1j * np.vdot(ket_orig, (H_full @ NR_full - NR_full @ H_full) @ ket_orig)).real,
            atol=1e-11,
        )

        # Atomic limit V_L = V_R = 0 exact driven oscillator quench (shares compiled L_lead=1 scan!):
        H_atom = ah.anderson_holstein_two_leads(
            L_lead=1, eps_d=-0.2, U=0.4, V_L=0.0, omega_b=1.2, g=0.45, n_0=2.0, gamma=1.0
        )
        st_atom0 = ah.AndersonHolsteinState.vacuum_phonon(jnp.asarray(Gamma_f))
        tr_atom = ah.evolve_anderson_holstein(H_atom, st_atom0, dt=0.02, n_steps=50, stride=5)
        t_end = 1.0
        wb, g_a = 1.2, 0.45
        np.testing.assert_allclose(
            tr_atom.lam_x[-1], -(g_a / wb) * math.sin(wb * t_end), atol=1e-8
        )
        np.testing.assert_allclose(
            tr_atom.lam_p[-1], (g_a / wb) * (1.0 - math.cos(wb * t_end)), atol=1e-8
        )
        np.testing.assert_allclose(tr_atom.energy, tr_atom.energy[0], atol=1e-11)


def test_ground_state_conservation_and_pulse_vs_fock_ed_L1():
    """Verify ground state, constant-bias energy conservation, and voltage pulse vs Fock ED (L=1)."""
    with jax.enable_x64():
        eps_d, U, V, omega_b, g_val = -0.5, 0.05, 0.25, 1.0, 0.4
        H = ah.anderson_holstein_two_leads(
            L_lead=1, eps_d=eps_d, U=U, V_L=V, omega_b=omega_b, g=g_val, n_0=2.0, gamma=1.0
        )
        seed = ah.anderson_holstein_seed(H, f_occ=1.0)
        res_bb = ah.solve_anderson_holstein_ground(H, seed, tol=1e-9, max_steps=600, method="riemannian_bb")
        assert res_bb.residual <= 1e-8
        assert bool(res_bb.state.is_pure())

        # Pure Gaussian (lam=0) baseline (via fast direct RK4 steps without extra BB compile):
        H_gauss = H.with_static_frame(True).with_real_equilibrium(True)
        st_g = ah.anderson_holstein_seed(H_gauss, f_occ=1.0, lam_init=(0.0, 0.0))
        E_g_init = float(H_gauss.energy(st_g))
        # Also verify static-frame imaginary-time descent strictly lowers energy:
        v_g = st_g.imaginary_time_rhs(H_gauss)
        st_g1 = st_g.retract()
        E_g1 = float(H_gauss.energy(jax.tree.map(lambda y, dy: y + 0.05 * dy, st_g1, v_g).retract()))
        assert E_g1 < E_g_init

        # 1. Constant-bias energy conservation (moving frame & static frame, reuses L_lead=1 scan!):
        H_const = H.with_bias(0.0, 0.35)
        tr_mov = ah.evolve_anderson_holstein(H_const, res_bb.state, dt=0.02, n_steps=50, stride=5)
        assert float(jnp.max(jnp.abs(tr_mov.energy - tr_mov.energy[0]))) < 1e-10
        assert float(jnp.max(jnp.abs(tr_mov.lam_x))) > 1e-3, "Moving frame must evolve lam_x!"

        H_stat = H_const.with_static_frame(True)
        tr_stat = ah.evolve_anderson_holstein(H_stat, res_bb.state, dt=0.02, n_steps=50, stride=5)
        assert float(jnp.max(jnp.abs(tr_stat.energy - tr_stat.energy[0]))) < 1e-10
        np.testing.assert_allclose(tr_stat.lam_x, float(res_bb.state.lam[0]), atol=1e-15)
        np.testing.assert_allclose(tr_stat.lam_p, float(res_bb.state.lam[1]), atol=1e-15)

        # Direct VarGaussX driver.RealTime contract check (no extra scan compilation):
        rt_driver = driver.RealTime(H_const, res_bb.state, dt=0.02, integrator="rk4")
        assert rt_driver.hamiltonian is H_const

        # 2. Exact Fock ED ground state & voltage-pulse dynamics (n_ph_max = 10):
        pulse = functools.partial(ah.thz_voltage_pulse, V0=1.0, t_c=3.0, alpha=1.0, omega_d=1.0)
        ed = ah.exact_anderson_holstein_fock_ed(
            L_lead=1,
            eps_d=eps_d,
            U=U,
            V_L=V,
            omega_b=omega_b,
            g=g_val,
            n_0=2.0,
            n_ph_max=10,
            V_bias_fn=lambda tv: float(pulse(tv)),
            dt=0.04,
            n_steps=120,
            stride=4,
        )
        E_ed0 = float(ed.energy[0])
        E_ngs0 = float(H.energy(res_bb.state))
        assert E_ngs0 >= E_ed0 - 1e-10
        assert (E_ngs0 - E_ed0) < 1e-3
        np.testing.assert_allclose(H.impurity_occupancy(res_bb.state), ed.n_d[0], atol=2e-3)
        np.testing.assert_allclose(H.phonon_displacement(res_bb.state), ed.x[0], atol=2e-3)
        np.testing.assert_allclose(H.phonon_number(res_bb.state), ed.n_b[0], atol=2e-3)

        tr = ah.evolve_anderson_holstein(
            H, res_bb.state, dt=0.04, n_steps=120, V_bias_fn=pulse, stride=4
        )
        assert float(jnp.max(jnp.abs(tr.n_d - ed.n_d))) < 0.05
        assert float(jnp.max(jnp.abs(tr.x - ed.x))) < 0.06
        assert float(jnp.max(jnp.abs(tr.n_b - ed.n_b))) < 0.03
        np.testing.assert_allclose(tr.Q_R, tr.N_R - tr.N_R[0], atol=2e-3)


def test_pytree_jit_vmap_and_zero_forbidden_imports():
    """Verify PyTree jit/vmap/grad compatibility and zero SciPy/forbidden imports in src."""
    with jax.enable_x64():
        H = ah.anderson_holstein_two_leads(
            L_lead=1, eps_d=-0.5, U=0.1, V_L=0.25, omega_b=1.0, g=0.35
        )
        st = ah.anderson_holstein_seed(H, f_occ=1.0, complex_state=True)
        assert bool(st.is_pure())

        leaves, treedef = jax.tree.flatten(st)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, rebuilt))

        val, grad = jax.jit(jax.value_and_grad(H.energy))(st)
        assert jnp.isfinite(val)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grad))

        gs = jnp.array([0.0, 0.25, 0.5])
        Hs = jax.vmap(
            lambda gv: ah.AndersonHolsteinHamiltonian.create(
                H.h_bath,
                eps_d=-0.5,
                U=0.1,
                V_L=0.25,
                V_R=0.25,
                omega_b=1.0,
                g=gv,
                left_contact=0,
                right_contact=1,
                n_left=1,
            )
        )(gs)
        energies = jax.jit(jax.vmap(lambda H_i: H_i.energy(st)))(Hs)
        assert energies.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(energies)))

        # Zero forbidden top-level imports in src/vargaussx/models/anderson_holstein.py
        forbidden = {"scipy", "netket", "feedforwardtns", "diffrax", "fermix", "pfapack"}
        mod_path = Path(__file__).resolve().parents[2] / "src/vargaussx/models/anderson_holstein.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
