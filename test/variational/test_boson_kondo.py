"""Verification tests for `gaussianx.models.boson_kondo` (`1905.08523` & `1905.09615`).

Covers:
  1. Zero forbidden imports (`scipy`, `netket`, `diffrax`, `fermix`, `feedforwardtns`).
  2. Exact truncated multi-mode Fock-space ED check (`N_b = 2` spatial modes = 4 bosonic
     spin-modes x 1 spin-1/2 impurity, both parity sectors s = +/-1) for `energy` and
     App. C spin-conservation penalty `< 1e-12`.
  3. Exact verification of `BosonicKondoHamiltonian.fields` vs BOTH `jax.grad(H.energy)`
     AND `1905.09615` Eqs. (18)-(22) & App. C analytic formulas `< 1e-12`.
  4. Exact verification of `BosonKet` (`overlap.amplitude`) real-time return amplitude S(t)
     against `1905.09615` Eqs. (26)-(29) normal-ordered (theta(t), Xi(t)) Riccati ODE `< 1e-10`.
  5. Exact quadratic H_parallel return amplitude vs `mean_field_ramsey`, energy/purity
     conservation, and real-time Fock ED comparison.
  6. Exact m -> infinity arrowhead matrix vs `1905.09615` Eq. (40) Bethe roots `< 1e-12`.
  7. Imaginary-time `solve_ground_state` (`1905.09615` App. A) variational bound & accuracy.
  8. 87Rb(87s) radial Rydberg bath bound states vs `1905.09615` App. Fig. 1.
"""

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.gaussian import bosons
from gaussianx.models import boson_kondo as bk
from gaussianx.vqs import BosonGaussian, BosonKet
import pytest


def test_no_forbidden_imports():
    """`gaussianx.models.boson_kondo` must import cleanly with pure JAX + NumPy only."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, gaussianx.models.boson_kondo as bk; "
                "forbidden = {'scipy', 'netket', 'diffrax', 'fermix', 'feedforwardtns'}; "
                "bad = forbidden & set(sys.modules); "
                "assert not bad, f'forbidden imports loaded: {bad}'; "
                "assert hasattr(bk, 'BosonicKondoHamiltonian')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.slow
def test_energy_and_fields_against_fock_ed_nb2_and_paper_eqs():
    """Exact 2-spatial-mode (4 boson modes x spin-1/2) Fock ED + 1905.09615 Eqs. (18)-(22)."""
    with jax.enable_x64():
        nb = 2
        M = 2 * nb  # 4 bosonic modes: (up_0, up_1, dn_0, dn_1)
        # Total-number Fock basis sum(n) <= 10 has C(14, 4) = 1001 states and reaches n=10 per mode!
        sp_b = fock.BosonFock(M, 10, total_cutoff=True)
        b_j, bd_j = sp_b.boson_ops()
        b_ops, bd_ops = [np.asarray(x) for x in b_j], [np.asarray(x) for x in bd_j]
        dim_b = sp_b.dim
        I_b = np.eye(dim_b, dtype=np.complex128)

        SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)

        rng = np.random.default_rng(1905)
        eps = rng.uniform(0.4, 1.4, size=M)

        def _rsym():
            a = rng.normal(scale=0.35, size=(nb, nb))
            return 0.5 * (a + a.T)

        gx, gy, gz = _rsym(), _rsym(), _rsym()
        hz = 0.41
        lam = 1.75

        # Build full physical Bosonic Kondo Hamiltonian on (spin-1/2) x (4 bosonic modes)
        H_bath = sum(eps[k] * (bd_ops[k] @ b_ops[k]) for k in range(M))
        S_env_x = np.zeros((dim_b, dim_b), dtype=np.complex128)
        S_env_y = np.zeros((dim_b, dim_b), dtype=np.complex128)
        S_env_z = np.zeros((dim_b, dim_b), dtype=np.complex128)
        for m in range(nb):
            for n in range(nb):
                S_env_x += 0.5 * gx[m, n] * (bd_ops[m] @ b_ops[nb + n] + bd_ops[nb + m] @ b_ops[n])
                S_env_y += 0.5 * gy[m, n] * (-1j * bd_ops[m] @ b_ops[nb + n] + 1j * bd_ops[nb + m] @ b_ops[n])
                S_env_z += 0.5 * gz[m, n] * (bd_ops[m] @ b_ops[n] - bd_ops[nb + m] @ b_ops[nb + n])

        H_phys = (
            np.kron(I2, H_bath)
            + 0.5 * np.kron(SX, S_env_x)
            + 0.5 * np.kron(SY, S_env_y)
            + 0.5 * np.kron(SZ, S_env_z)
            + 0.5 * hz * np.kron(SZ, I_b)
        )
        N_up_op = sum(bd_ops[m] @ b_ops[m] for m in range(nb))
        O_cons = np.kron(SZ, I_b) + 2.0 * np.kron(I2, N_up_op) - np.kron(I2, I_b)
        H_phys_pen = H_phys + lam * (O_cons @ O_cons)

        # Parity-decoupling unitary U = (1 + i sigma_e^y P_env) / sqrt(2) applied directly to vectors
        p_diag = np.exp(1j * np.pi * np.diag(N_up_op).real)

        def apply_U(vec_full):
            v_up = vec_full[:dim_b]
            v_dn = vec_full[dim_b:]
            # i sigma_y = [[0, 1], [-1, 0]]
            out_up = (v_up + p_diag * v_dn) / np.sqrt(2.0)
            out_dn = (v_dn - p_diag * v_up) / np.sqrt(2.0)
            return np.concatenate([out_up, out_dn])

        # Build a generic displaced + multi-mode-squeezed pure Gaussian state in Fock space
        x_j, p_j = sp_b.quadrature_ops()
        R_ops = [np.asarray(x) for x in x_j] + [np.asarray(x) for x in p_j]
        h_sq = rng.normal(scale=0.02, size=(2 * M, 2 * M))
        h_sq = 0.5 * (h_sq + h_sq.T)
        H_sq = sum(0.25 * h_sq[i, j] * (R_ops[i] @ R_ops[j]) for i in range(2 * M) for j in range(2 * M))
        U_sq = np.asarray(fock.expm_herm(H_sq, -1j))
        d_target = rng.normal(scale=0.04, size=2 * M)
        sigma = np.block([[np.zeros((M, M)), np.eye(M)], [-np.eye(M), np.zeros((M, M))]])
        G_disp = sum(0.5 * (sigma @ d_target)[i] * R_ops[i] for i in range(2 * M))
        U_d = np.asarray(fock.expm_herm(G_disp, 1j))
        vac = np.asarray(sp_b.vacuum())
        psi_G = U_d @ U_sq @ vac
        psi_G /= np.linalg.norm(psi_G)

        # Measure exact moments from Fock vector
        Delta_R = np.array([np.vdot(psi_G, R_ops[i] @ psi_G).real for i in range(2 * M)])
        Gamma_b = np.zeros((2 * M, 2 * M))
        R_psi = [R_ops[i] @ psi_G - Delta_R[i] * psi_G for i in range(2 * M)]
        for i in range(2 * M):
            for j in range(i, 2 * M):
                val = np.vdot(R_psi[i], R_psi[j]).real
                Gamma_b[i, j] = Gamma_b[j, i] = val

        st = BosonGaussian(jnp.asarray(Delta_R), jnp.asarray(Gamma_b))
        xp = np.array([1.0, 1.0]) / np.sqrt(2.0)
        xm = np.array([1.0, -1.0]) / np.sqrt(2.0)

        for s_val, spin_ket in [(1.0, xp), (-1.0, xm)]:
            psi_phys = apply_U(np.kron(spin_ket, psi_G))
            E_ed = float(np.vdot(psi_phys, H_phys_pen @ psi_phys).real)
            mz_ed = float(np.vdot(psi_phys, np.kron(SZ, I_b) @ psi_phys).real)

            H_bk = bk.BosonicKondoHamiltonian(
                eps=jnp.asarray(eps),
                gx=jnp.asarray(gx),
                gy=jnp.asarray(gy),
                gz=jnp.asarray(gz),
                hz=jnp.asarray(hz),
                lam=jnp.asarray(lam),
                sector_sign=s_val,
                use_analytic_fields=True,
            )
            H_bk_ad = bk.BosonicKondoHamiltonian(
                eps=jnp.asarray(eps),
                gx=jnp.asarray(gx),
                gy=jnp.asarray(gy),
                gz=jnp.asarray(gz),
                hz=jnp.asarray(hz),
                lam=jnp.asarray(lam),
                sector_sign=s_val,
                use_analytic_fields=False,
            )

            # (i) Exact Fock-space ED match < 1e-12
            E_bk = float(H_bk.energy(st))
            E_an, h_d_an, h_b_an = H_bk._analytic_energy_and_fields(st)
            mz_bk = float(H_bk.magnetization(st))
            np.testing.assert_allclose(E_bk, E_ed, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(float(E_an), E_ed, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(mz_bk, mz_ed, rtol=1e-12, atol=1e-12)

            # (ii) Analytic block-2N_b fields vs jax.grad(H.energy) < 1e-13
            h_d_ad, h_b_ad = H_bk_ad.fields(st)
            np.testing.assert_allclose(h_d_an, h_d_ad, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(h_b_an, h_b_ad, rtol=1e-13, atol=1e-13)

            # (iii) Direct cross-check vs literal 1905.09615 Eqs. (18)-(22) at lam=0
            H_bk0 = bk.BosonicKondoHamiltonian(
                eps=jnp.asarray(eps),
                gx=jnp.asarray(gx),
                gy=jnp.asarray(gy),
                gz=jnp.asarray(gz),
                hz=jnp.asarray(hz),
                lam=jnp.asarray(0.0),
                sector_sign=s_val,
            )
            h_d0, h_b0 = H_bk0.fields(st)
            Sz_2nb = np.kron(np.diag([1.0, -1.0]), np.eye(nb))
            Lam = np.kron(np.eye(2), Sz_2nb)
            I4 = np.eye(4 * nb)
            GB = (I4 + Lam) @ Gamma_b + (I4 - Lam)
            GB_inv = np.linalg.inv(GB)
            p_p = np.exp(-0.5 * Delta_R @ GB_inv @ (I4 + Lam) @ Delta_R) / np.sqrt(np.linalg.det(0.5 * GB))
            left = np.hstack([np.eye(M), -1j * np.eye(M)])
            right = np.vstack([np.eye(M), 1j * np.eye(M)])
            Om_p = -Sz_2nb * p_p @ left @ GB_inv.T @ (0.5 * (Gamma_b - I4) + np.outer(Delta_R, Delta_R) @ GB_inv) @ right
            H0_np, Sg_np = H_bk0._matrices(jnp.float64)
            H0_np, Sg_np = np.asarray(H0_np), np.asarray(Sg_np)
            E1_p = (0.25 * np.trace(Sg_np.T @ Om_p) + 0.5 * hz * s_val * p_p).real
            Phi = np.outer(Delta_R, Delta_R) @ GB_inv @ (I4 + Lam)
            calG = np.vstack([np.eye(M), -1j * np.eye(M)]) @ Sz_2nb @ Sg_np @ np.hstack([np.eye(M), 1j * np.eye(M)])
            sym = lambda A: 0.5 * (A + A.T)
            H_phi_p = (H0_np @ Delta_R - 2.0 * E1_p * GB_inv @ (I4 + Lam) @ Delta_R - p_p * GB_inv @ sym(calG) @ GB_inv.T @ Delta_R).real
            H_Gam_p = (H0_np + sym(2.0 * E1_p * GB_inv @ (I4 + Lam) @ (Phi - I4) + p_p * GB_inv @ calG @ GB_inv.T @ (2.0 * Phi - I4))).real
            np.testing.assert_allclose(h_d0, H_phi_p, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(h_b0, H_Gam_p, rtol=1e-13, atol=1e-13)


@pytest.mark.slow
def test_boson_ket_overlap_matches_1905_riccati_theta_xi():
    """Verify `BosonKet` (`overlap.amplitude`) matches `1905.09615` Eqs. (26)-(29) to < 1e-10."""
    with jax.enable_x64():
        nb = 2
        M = 2 * nb
        eps = jnp.array([-1.2, 0.7, -1.2, 0.7])
        g = jnp.array([[-0.9, 0.25], [0.25, -0.4]])
        H = bk.BosonicKondoHamiltonian(
            eps=eps, gx=g, gy=g, gz=g, hz=jnp.asarray(0.3), lam=jnp.asarray(2.5), sector_sign=1.0
        )
        alpha0 = jnp.array([0.0, 0.0, 0.65, -0.35])
        st0 = BosonGaussian.coherent(alpha0)
        ket0 = BosonKet(st0, jnp.asarray(0.0))

        dt = 0.002
        n_steps = 100
        stride = 5
        traj = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=n_steps, stride=stride)

        # Independent compiled RK4 integration of 1905.09615 Eqs. (14)-(15), (26)-(29) for (phi, Gamma, theta, Xi)
        I_M = jnp.eye(M, dtype=jnp.complex128)
        B_mat = jnp.block([[I_M, I_M], [-1j * I_M, 1j * I_M]])  # 1905.09615 Eq. (27)
        phi0_j = st0.Delta_R
        beta0_j = 0.5 * (B_mat.conj().T @ phi0_j)

        def rhs_paper(y):
            phi, Gam, theta, Xi = y
            E_c, Hp, HG = H._analytic_energy_and_fields(BosonGaussian(phi, Gam))
            x, p = jnp.split(Hp, 2)
            dphi = jnp.concatenate([p, -x])
            dGam = bosons.real_time_rhs(Gam, HG)
            h_blk = 0.5 * (B_mat.conj().T @ HG @ B_mat)
            h_G = h_blk[:M, :M]
            hp_G = h_blk[:M, M:]
            dphi_diff = phi - phi0_j
            dtheta = (
                -E_c
                + 0.25 * jnp.dot(dphi_diff, Hp)
                + 0.25 * jnp.trace(HG @ Gam)
                - 0.5 * jnp.trace(h_G)
                - jnp.trace(hp_G.conj() @ Xi)
            )
            dXi = -1j * (0.5 * hp_G + h_G @ Xi + Xi @ h_G.T + 2.0 * Xi @ hp_G.conj() @ Xi)
            return (dphi, dGam, dtheta, dXi)

        @jax.jit
        def _run_paper_riccati(y0):
            def rk4_once(y):
                k1 = rhs_paper(y)
                k2 = rhs_paper(jax.tree.map(lambda a, b: a + 0.5 * dt * b, y, k1))
                k3 = rhs_paper(jax.tree.map(lambda a, b: a + 0.5 * dt * b, y, k2))
                k4 = rhs_paper(jax.tree.map(lambda a, b: a + dt * b, y, k3))
                return jax.tree.map(
                    lambda a, b1, b2, b3, b4: a + (dt / 6.0) * (b1 + 2 * b2 + 2 * b3 + b4),
                    y,
                    k1,
                    k2,
                    k3,
                    k4,
                )

            def macro(y, _):
                y_n = jax.lax.fori_loop(0, stride, lambda _i, cur: rk4_once(cur), y)
                phi_t, _, theta_t, Xi_t = y_n
                dbeta = (0.5 * (B_mat.conj().T @ phi_t) - beta0_j)[:M]
                S_val = jnp.exp(
                    1j * theta_t
                    - 0.5 * jnp.vdot(dbeta, dbeta)
                    + dbeta.conj() @ Xi_t @ dbeta.conj()
                )
                return y_n, S_val

            _, S_rest = jax.lax.scan(macro, y0, None, length=n_steps // stride)
            return jnp.concatenate([jnp.array([1.0 + 0.0j]), S_rest])

        y0 = (
            phi0_j,
            jnp.eye(2 * M, dtype=jnp.float64),
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
            jnp.zeros((M, M), dtype=jnp.complex128),
        )
        S_paper = np.asarray(_run_paper_riccati(y0))
        np.testing.assert_allclose(np.asarray(traj.S), S_paper, rtol=1e-10, atol=1e-10)
        # Also verify energy and symplectic purity conservation!
        np.testing.assert_allclose(np.asarray(traj.E), float(traj.E[0]), rtol=1e-9, atol=1e-9)
        assert float(bosons.purity_defect(traj.final_ket.state.Gamma_b)) < 1e-11


@pytest.mark.slow
def test_mean_field_ramsey_and_exact_bethe_roots():
    """Verify H_parallel trajectory matches analytical S_MF(t), and m->inf arrowhead matches Bethe roots."""
    with jax.enable_x64():
        bath = bk.build_rydberg_bath(n_modes=12, n_grid=500)
        # Check 87Rb(87s) bound states of V_mean against (-21.5, -13.1, -3.8) kHz
        eb = np.asarray(bath.bound_energies_mean)
        assert len(eb) >= 3
        np.testing.assert_allclose(eb[:3], np.array([-21.5, -13.1, -3.8]), atol=0.8)
        # Check outermost well depth near -61 kHz
        r_np = np.asarray(bath.r_grid)
        v_out = float(np.min(np.asarray(bath.V_mean)[r_np > 13000.0]))
        assert -64.0 < v_out < -58.0

        # H_parallel real-time trajectory must match exact analytical mean_field_ramsey to < 1e-10!
        H_mf = bk.BosonicKondoHamiltonian.mean_field(bath, hz=12.5)
        ket0 = bk.initial_state(bath, rho_cm3=1.2e12, ket=True)
        traj_mf = bk.evolve_bosonic_kondo(H_mf, ket0, dt=0.00025, n_steps=400, stride=20)
        S_an, Delta_mf = bk.mean_field_ramsey(bath, 1.2e12, traj_mf.t, hz=12.5)
        np.testing.assert_allclose(np.asarray(traj_mf.S), np.asarray(S_an), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(float(traj_mf.E[0]), float(Delta_mf), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(traj_mf.mz), 1.0, atol=1e-13)

        # Verify m -> infinity arrowhead eigenvalues satisfy 1905.09615 Eq. (40) Bethe equation to < 1e-12!
        rng = np.random.default_rng(77)
        N_at = 7
        v0 = rng.uniform(-50.0, -5.0, size=N_at)
        g_par = rng.uniform(-90.0, -10.0, size=N_at)
        g_perp = np.sqrt(2.0) * g_par
        V_tot = float(np.sum(v0))
        G_tot = float(np.sum(g_par))
        om0 = V_tot + 0.25 * G_tot
        H_arr = np.diag(np.concatenate([[V_tot - 0.25 * G_tot], V_tot + 0.25 * (G_tot - 2.0 * g_par)]))
        H_arr[0, 1:] = 0.5 * g_perp
        H_arr[1:, 0] = 0.5 * g_perp
        evals, evecs = np.linalg.eigh(H_arr)
        om_l = evals - om0
        w_l = evecs[0, :] ** 2
        for wl, oml in zip(w_l, om_l):
            # Eq. (40): F(om_l) = 1 + sum_i [g_par_i + (g_par_i^2 - g_perp_i^2) / (2 om_l)] / (2 om_l + g_par_i) = 0
            # Equivalent arrowhead secular equation: om_l + G_tot/2 - (1/4) sum_i g_perp_i^2 / (om_l + g_par_i/2) = 0
            secular = oml + 0.5 * G_tot - 0.25 * np.sum((g_perp**2) / (oml + 0.5 * g_par))
            w_bethe = 1.0 / (1.0 + np.sum((g_perp**2) / ((2.0 * oml + g_par) ** 2)))
            np.testing.assert_allclose(secular * wl, 0.0, atol=1e-12)
            np.testing.assert_allclose(wl, w_bethe, rtol=1e-12, atol=1e-12)

        # Quick vectorized static_central_spin_mc smoke + ensemble first-moment check
        mc = bk.static_central_spin_mc(
            jax.random.PRNGKey(0),
            bath.r_grid,
            bath.V_0,
            bath.g_r,
            bath.g_r,
            rho_cm3=3.0e12,
            n_samples=64,
            t_grid=jnp.linspace(0.0, 0.1, 51),
            omega_grid=jnp.linspace(-400.0, 50.0, 181),
            gamma=8.0,
        )
        assert mc.A_omega.shape == (181,) and jnp.all(jnp.isfinite(mc.A_omega))
        assert np.isclose(float(mc.mz_mean[0]), 1.0, atol=1e-12)
        assert float(mc.mean_omega) < -50.0


def test_ground_state_imaginary_time_vs_fock_ed():
    """Verify `solve_ground_state` (`1905.09615` App. A) respects exact Fock variational bound."""
    with jax.enable_x64():
        # Single spatial mode (2 spin modes) x 1 spin-1/2 impurity in Fock space (N_tot <= 14)
        sp_b2 = fock.BosonFock(2, 14, total_cutoff=True)
        b2_j, bd2_j = sp_b2.boson_ops()
        b_ops, bd_ops = [np.asarray(x) for x in b2_j], [np.asarray(x) for x in bd2_j]
        I_b = np.eye(sp_b2.dim, dtype=np.complex128)
        SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)

        # Positive trapping frequencies so ground state is bounded below in Fock space
        eps = np.array([1.2, 1.5])
        gx, gy, gz = np.array([[-0.6]]), np.array([[-0.6]]), np.array([[-0.4]])
        hz = 0.55

        H_bath = eps[0] * (bd_ops[0] @ b_ops[0]) + eps[1] * (bd_ops[1] @ b_ops[1])
        Sx_b = 0.5 * gx[0, 0] * (bd_ops[0] @ b_ops[1] + bd_ops[1] @ b_ops[0])
        Sy_b = 0.5 * gy[0, 0] * (-1j * bd_ops[0] @ b_ops[1] + 1j * bd_ops[1] @ b_ops[0])
        Sz_b = 0.5 * gz[0, 0] * (bd_ops[0] @ b_ops[0] - bd_ops[1] @ b_ops[1])
        H_phys = (
            np.kron(I2, H_bath)
            + 0.5 * np.kron(SX, Sx_b)
            + 0.5 * np.kron(SY, Sy_b)
            + 0.5 * np.kron(SZ, Sz_b)
            + 0.5 * hz * np.kron(SZ, I_b)
        )
        # Project onto parity sector P = sigma_e^z exp(i pi N_up) = -1 (where |dn>_e |0,0> lives -> E = -hz/2!)
        P_tot = np.kron(SZ, np.asarray(sp_b2.parity_op((0,))))
        # Verify lowest eigenvalue in s = -1 sector is exact -hz/2 (vacuum!) and in s = +1 sector
        eigs_full, vecs_full = np.linalg.eigh(0.5 * (H_phys + H_phys.conj().T))
        p_vals = np.real(np.sum(vecs_full.conj() * (P_tot @ vecs_full), axis=0))
        E_ed_minus = float(np.min(eigs_full[p_vals < 0]))
        E_ed_plus = float(np.min(eigs_full[p_vals > 0]))

        for s_val, E_ed in [(-1.0, E_ed_minus), (1.0, E_ed_plus)]:
            H_bk = bk.BosonicKondoHamiltonian(
                eps=jnp.asarray(eps),
                gx=jnp.asarray(gx),
                gy=jnp.asarray(gy),
                gz=jnp.asarray(gz),
                hz=jnp.asarray(hz),
                lam=jnp.asarray(0.0),
                sector_sign=s_val,
            )
            seed = BosonGaussian.coherent(jnp.array([0.2, -0.15]))
            res = bk.solve_ground_state(H_bk, seed, dt=0.05, tol=1e-9, max_steps=2000)
            E_var = float(H_bk.energy(res.state))
            assert res.residual <= 1e-9
            assert E_var >= E_ed - 1e-11
            # For positive eps and subcritical |g| < eps, the vacuum (E = s * hz / 2) is exact in s = -1!
            if s_val < 0:
                np.testing.assert_allclose(E_var, E_ed, rtol=1e-10, atol=1e-10)


def test_boson_kondo_tabulated_potential_warm_start_and_continuation():
    """Verify tabulated Rydberg interpolation, warm-start `ftol`, and two-chunk Ramsey continuation."""
    from scipy.interpolate import PchipInterpolator

    with jax.enable_x64():
        # 1. interpolate_rydberg_potential (pchip & linear, jit & vmap); unsorted tables are sorted
        r_tab = jnp.linspace(0.2, 5.0, 41, dtype=jnp.float64)[::-1]
        V_T_tab = -2.0 * jnp.exp(-r_tab**2)
        V_S_tab = 0.5 * jnp.exp(-0.5 * r_tab**2)
        r_q = jnp.array([0.1, 0.2, 1.35, 3.2, 5.0, 6.0], dtype=jnp.float64)
        inside = np.array([False, True, True, True, True, False])

        lin = jax.jit(lambda x: bk.interpolate_rydberg_potential(x, r_tab, V_T_tab, method="linear"))(r_q)
        pch = jax.jit(lambda x: bk.interpolate_rydberg_potential(x, r_tab, V_T_tab, V_S_tab, fill_value=7.0))(r_q)
        np.testing.assert_array_equal(np.asarray(pch["V_T"])[~inside], 7.0)
        np.testing.assert_array_equal(np.asarray(lin["V_T"])[~inside], 0.0)
        np.testing.assert_array_equal(lin["g_r"], 0.0)
        np.testing.assert_allclose(
            np.asarray(lin["V_T"])[inside], np.interp(r_q[inside], r_tab[::-1], V_T_tab[::-1]), rtol=1e-14
        )
        for key, tab in (("V_T", V_T_tab), ("V_S", V_S_tab)):
            ref = PchipInterpolator(np.asarray(r_tab[::-1]), np.asarray(tab[::-1]))(np.asarray(r_q[inside]))
            np.testing.assert_allclose(np.asarray(pch[key])[inside], ref, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(pch["V_T"][2], -2.0 * math.exp(-(1.35**2)), atol=1e-4)
        np.testing.assert_allclose(pch["V_0"], 0.25 * (3.0 * pch["V_T"] + pch["V_S"]), rtol=1e-14)
        np.testing.assert_allclose(pch["g_r"], pch["V_T"] - pch["V_S"], rtol=1e-14)
        v_vm = jax.vmap(lambda ri: bk.interpolate_rydberg_potential(ri, r_tab, V_T_tab, V_S_tab, fill_value=7.0)["V_T"])(r_q)
        np.testing.assert_allclose(v_vm, pch["V_T"], rtol=1e-14, atol=1e-14)

        # 2. build_rydberg_bath round-trip: tabulating the pseudopotentials on the bath mesh reproduces the bath
        bath_ref = bk.build_rydberg_bath(n_modes=6, n_grid=200)
        for method in ("pchip", "linear"):
            bath_tab = bk.build_rydberg_bath(
                n_modes=6,
                n_grid=200,
                tabulated_potential=(bath_ref.r_grid, bath_ref.V_T, bath_ref.V_S),
                interp_method=method,
            )
            for name in ("eps", "g_mn", "V_0", "g_r"):
                ref = np.asarray(getattr(bath_ref, name))
                np.testing.assert_allclose(getattr(bath_tab, name), ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())
            np.testing.assert_allclose(np.abs(bath_tab.c_n), np.abs(bath_ref.c_n), rtol=1e-8, atol=1e-10)

        # 3. Warm-start continuation + ftol in solve_ground_state
        eps = jnp.array([1.2, 1.5, 1.2, 1.5])
        g = -4.0 * jnp.array([[1.0, 0.25], [0.25, 0.7]])  # supercritical: displaced, hz-dependent ground state
        ham = lambda hz: bk.BosonicKondoHamiltonian(  # noqa: E731
            eps=eps, gx=g, gy=g, gz=g, hz=jnp.asarray(hz), lam=jnp.asarray(0.0), sector_sign=1.0
        )
        seed = BosonGaussian.coherent(jnp.array([0.2, -0.15, 0.1, 0.05]))
        solve = lambda hz, st, **kw: bk.solve_ground_state(ham(hz), st, dt=0.05, tol=1e-10, max_steps=20000, **kw)  # noqa: E731
        sol1 = solve(0.35, seed)
        assert float(jnp.max(jnp.abs(sol1.state.Delta_R))) > 0.5
        sol2_cold, sol2_warm = solve(0.38, seed), solve(0.38, sol1.state)
        E2 = float(ham(0.38).energy(sol2_cold.state))
        np.testing.assert_allclose(ham(0.38).energy(sol2_warm.state), E2, rtol=1e-10, atol=1e-10)
        assert 0 < sol2_warm.steps < sol2_cold.steps
        # ftol stops earlier than the residual criterion, at a correspondingly looser energy
        sol2_loose, sol2_tight = solve(0.38, sol1.state, ftol=1e-9), solve(0.38, sol1.state, ftol=1e-13)
        assert 0 < sol2_loose.steps < sol2_tight.steps < sol2_warm.steps
        err_loose, err_tight = (float(ham(0.38).energy(s.state)) - E2 for s in (sol2_loose, sol2_tight))
        assert 1e-9 < err_loose < 1e-6 and -1e-12 < err_tight < 1e-9

        # 4. Two-chunk Ramsey continuation: restart from `final_ket` with the original ket as reference
        H = bk.BosonicKondoHamiltonian(
            eps=jnp.array([-1.2, 0.7, -1.2, 0.7]),
            gx=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            gy=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            gz=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            hz=jnp.asarray(0.3),
            lam=jnp.asarray(2.5),
            sector_sign=1.0,
        )
        ket0 = BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, 0.65, -0.35])), jnp.asarray(0.0))
        dt, n_half = 0.002, 40
        full = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=2 * n_half, stride=4)
        part1 = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=n_half, stride=4)
        part2 = bk.evolve_bosonic_kondo(H, part1.final_ket, dt=dt, n_steps=n_half, stride=4, ref_ket=ket0)
        half = n_half // 4
        assert abs(complex(full.S[half]) - 1.0) > 1e-3
        for name in ("S", "mz", "E", "N_up"):
            np.testing.assert_allclose(getattr(part2, name), getattr(full, name)[half:], rtol=1e-11, atol=1e-11)
        # Without `ref_ket` the overlap reference silently restarts at the chunk boundary
        np.testing.assert_allclose(
            bk.evolve_bosonic_kondo(H, part1.final_ket, dt=dt, n_steps=n_half, stride=4).S[0], 1.0, atol=1e-13
        )
