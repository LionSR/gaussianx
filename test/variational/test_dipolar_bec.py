"""Unit and physics tests for cylindrical dipolar BEC Gaussian-state theory (`2002.11298`)."""

import math

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.models import dipolar_bec as db
import pytest


def test_bessel_pure_identities_and_zeros():
    """Pure-NumPy Bessel functions and zeros satisfy recurrence and zero identities to ~1e-14."""
    x = np.linspace(0.5, 40.0, 200)
    j0 = db.bessel_jn_array(0, x)
    j1 = db.bessel_jn_array(1, x)
    j2 = db.bessel_jn_array(2, x)
    # Recurrence: J_0(x) + J_2(x) == (2 / x) J_1(x)
    np.testing.assert_allclose(j0 + j2, (2.0 / x) * j1, atol=1e-14, rtol=1e-14)
    for m in (0, 1, 2):
        zeros = db.bessel_jn_zeros(m, 15)
        assert np.all(np.diff(zeros) > 2.5)
        np.testing.assert_allclose(db.bessel_jn_array(m, zeros), 0.0, atol=1e-13)


def test_zero_aliasing_dipolar_kernel_matches_analytic_gaussian():
    """Continuum-k dipolar kernel reproduces exact 3D prolate Gaussian dipolar energy to < 1e-7."""
    with jax.enable_x64():
        grid = db.CylindricalDipolarGrid.create(Nr=14, Nz_half=18, R_max=0.50, Z_max=3.6)
        s_r, s_z = 0.08, 0.80
        kappa = s_r / s_z
        f_kap = (1.0 + 2.0 * kappa ** 2) / (1.0 - kappa ** 2) - (
            3.0 * (kappa ** 2) * math.atanh(math.sqrt(1.0 - kappa ** 2)) / ((1.0 - kappa ** 2) ** 1.5)
        )
        E_dd_exact = -f_kap / (6.0 * ((2.0 * math.pi) ** 1.5) * (s_r ** 2) * s_z)

        rho = np.asarray(grid.rho)
        z_pos = np.asarray(grid.z_pos)
        W = np.asarray(grid.W)
        n3d = np.exp(-(rho[:, None] ** 2) / (s_r ** 2) - (z_pos[None, :] ** 2) / (s_z ** 2)) / (
            (math.pi ** 1.5) * (s_r ** 2) * s_z
        )
        phi2 = (2.0 * math.pi * n3d.reshape(grid.D)) * W
        np.testing.assert_allclose(np.sum(phi2), 1.0, rtol=1e-8)

        E_dd_num = 0.5 * float(phi2 @ np.asarray(grid.U_dd_e[0]) @ phi2)
        np.testing.assert_allclose(E_dd_num, E_dd_exact, rtol=1e-7)


@pytest.mark.slow
def test_gst_purity_gradients_and_coherent_reduction():
    """Sphere-S chart preserves exact purity, matches jax.grad mean fields, and reduces to GPE at S=0."""
    with jax.enable_x64():
        grid = db.CylindricalDipolarGrid.create(Nr=6, Nz_half=6, R_max=0.5, Z_max=2.5, m_max=1)
        D = grid.D
        species = db.DipolarSpecies.dy164()
        g0 = species.g0_from_eps_dd(1.9)

        rng = np.random.default_rng(7)
        phi = jnp.asarray(rng.normal(size=D))
        A = rng.normal(size=(2, D, D))
        S_e = jnp.asarray(0.15 * (A + np.swapaxes(A, -1, -2)))
        B = rng.normal(size=(2, D, D))
        S_o = jnp.asarray(0.10 * (B + np.swapaxes(B, -1, -2)))
        state = db.DipolarGSTState(phi=phi, S_e=S_e, S_o=S_o)

        # Symplectic purity and positivity on every block
        for m in range(grid.m_max + 1):
            for S_blk in (state.S_e[m], state.S_o[m]):
                Gamma_b = db.boson_covariance_block(S_blk)
                assert float(ng.gaussian.bosons.purity_defect(Gamma_b)) < 1e-12
                eigs = np.linalg.eigvalsh(np.asarray(Gamma_b))
                assert float(np.min(eigs)) > 0.0

        # Pack/unpack exact N conservation
        N_target = 500.0
        x = db.pack_gst_state(state)
        st_n = db.unpack_gst_state(x, D, grid.m_max, N_target)
        np.testing.assert_allclose(float(st_n.total_number()), N_target, rtol=1e-13)

        # Mean-field (eta, E_e, D_e, E_o, D_o) matches jax.grad wrt (phi, G, F)
        def energy_from_pgf(p, ge, fe, go, fo):
            m_max = grid.m_max
            mult = jnp.asarray([1.0] + [2.0] * m_max)
            E_kin = jnp.einsum("i,ij,j->", p, grid.K_e[0], p) + jnp.sum(
                mult * (jnp.sum(grid.K_e * ge, axis=(-2, -1)) + jnp.sum(grid.K_o * go, axis=(-2, -1)))
            )
            U_e = g0 * grid.U_c[None, :, :] + species.c_dd * grid.U_dd_e
            U_o = g0 * grid.U_c[None, :, :] + species.c_dd * grid.U_dd_o
            p2 = p ** 2
            gd = jnp.einsum("m,mi->i", mult, jnp.diagonal(ge, axis1=-2, axis2=-1) + jnp.diagonal(go, axis1=-2, axis2=-1))
            fd = jnp.einsum("m,mi->i", mult, jnp.diagonal(fe, axis1=-2, axis2=-1) + jnp.diagonal(fo, axis1=-2, axis2=-1))
            E_2B = 0.5 * jnp.dot(p2 + gd, U_e[0] @ (p2 + gd))
            po = jnp.outer(p, p)
            for m in range(m_max + 1):
                gm = 1.0 if m == 0 else 2.0
                E_2B = E_2B + gm * (jnp.sum(U_e[m] * ((ge[m] + fe[m]) * po)) + jnp.sum(U_o[m] * ((go[m] + fo[m]) * po)))
            for m1 in range(-m_max, m_max + 1):
                for m2 in range(-m_max, m_max + 1):
                    am1, am2, dm = abs(m1), abs(m2), abs(m1 - m2)
                    E_2B = E_2B + 0.5 * (
                        jnp.sum(U_e[dm] * (ge[am1] * ge[am2] + go[am1] * go[am2] + fe[am1] * fe[am2] + fo[am1] * fo[am2]))
                        + jnp.sum(U_o[dm] * (ge[am1] * go[am2] + go[am1] * ge[am2] + fe[am1] * fo[am2] + fo[am1] * fe[am2]))
                    )
            c3 = species.g3 * grid.c3_base
            E_3B = jnp.sum(
                c3
                * (
                    (1.0 / 6.0) * p2 ** 3
                    + 1.5 * p2 ** 2 * gd
                    + p2 ** 2 * fd
                    + 3.0 * p2 * fd * gd
                    + 3.0 * p2 * gd ** 2
                    + 1.5 * fd ** 2 * p2
                    + gd ** 3
                    + 1.5 * fd ** 2 * gd
                )
            )
            return E_kin + E_2B + E_3B

        G_e, F_e, G_o, F_o = st_n.correlations()
        gp, gge, gfe, ggo, gfo = jax.grad(energy_from_pgf, argnums=(0, 1, 2, 3, 4))(st_n.phi, G_e, F_e, G_o, F_o)
        eta, E_e, D_e, E_o, D_o = db.gst_mean_field(grid, st_n, g0, species.c_dd, species.g3)
        np.testing.assert_allclose(0.5 * gp, eta, rtol=1e-11, atol=1e-11)
        mult = jnp.asarray([1.0, 2.0])[:, None, None]
        np.testing.assert_allclose(gge / mult, E_e, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gfe / mult, D_e, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ggo / mult, E_o, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gfo / mult, D_o, rtol=1e-11, atol=1e-11)

        # Imaginary-time RHS conserves N instantaneously (dN/dtau == 0)
        dphi, dXe, dXo, _ = db.gst_imaginary_time_rhs(grid, st_n, g0, species.c_dd, species.g3)
        eye = jnp.eye(D)
        P_e = eye[None, :, :] + 2.0 * G_e - 2.0 * F_e
        P_o = eye[None, :, :] + 2.0 * G_o - 2.0 * F_o
        # dN = 2 phi . dphi + 0.25 sum_m g_m tr((I - P^2) dX)
        dN = 2.0 * jnp.dot(st_n.phi, dphi) + 0.25 * jnp.sum(
            jnp.asarray([1.0, 2.0])
            * (
                jnp.sum((eye[None, :, :] - jnp.matmul(P_e, P_e)) * dXe, axis=(-2, -1))
                + jnp.sum((eye[None, :, :] - jnp.matmul(P_o, P_o)) * dXo, axis=(-2, -1))
            )
        )
        assert abs(float(dN)) < 1e-12 * max(float(jnp.linalg.norm(dphi)) * N_target, 1.0)

        # Pure coherent limit (S_e = S_o = 0, g3 = 0) equals eGPE with gamma_qf = 0
        coh = db.initial_gst_state(grid, N_target, fc_init=1.0)
        Etot_gst, _, _, E3B_gst = db.gst_energy_components(grid, coh, g0, species.c_dd, 0.0)
        Etot_gpe, _ = db.egpe_energy_and_mu(grid, coh.phi, g0, species.c_dd, 0.0)
        assert abs(float(E3B_gst)) == 0.0
        np.testing.assert_allclose(float(Etot_gst), float(Etot_gpe), rtol=1e-13)


def test_pnd_exact_fock_and_wick_variance():
    """FFT PND matches exact Fock-space overlaps to < 1e-12 and matches Wick Var(N) identically."""
    with jax.enable_x64():
        # Single-mode displaced squeezed state verified against exact Fock matrix exponential
        dim = 120
        a = np.diag(np.sqrt(np.arange(1, dim)), 1)
        ad = a.T
        for beta, xi in [(2.5, 0.8), (2.5, -0.6), (0.0, 1.1)]:
            G_s = 0.5 * xi * (ad @ ad - a @ a)
            G_d = beta * (ad - a)
            S_op = np.asarray(jax.scipy.linalg.expm(jnp.asarray(G_s)))
            D_op = np.asarray(jax.scipy.linalg.expm(jnp.asarray(G_d)))
            vac = np.zeros(dim)
            vac[0] = 1.0
            p_fock = np.abs(D_op @ (S_op @ vac))[:40] ** 2

            st = db.DipolarGSTState(
                phi=jnp.array([beta]),
                S_e=jnp.array([[[math.sinh(xi)]]]),
                S_o=jnp.array([[[0.0]]]),
            )
            n_arr, p_fft = db.particle_number_distribution(st, convention="exact", n_fft=512)
            np.testing.assert_allclose(p_fft[:40], p_fock, atol=1e-12)
            mean_exact = beta ** 2 + math.sinh(xi) ** 2
            var_exact = (beta ** 2) * math.exp(2.0 * xi) + 2.0 * (math.sinh(xi) * math.cosh(xi)) ** 2
            np.testing.assert_allclose(float(np.sum(n_arr * p_fft)), mean_exact, rtol=1e-12)
            np.testing.assert_allclose(
                float(np.sum(((n_arr - mean_exact) ** 2) * p_fft)), var_exact, rtol=1e-9
            )

        # Contrast exact Eq. (6) vs Gerry-Knight Eq. (7) sign convention when beta > 0, xi > 0
        st_pos = db.DipolarGSTState(
            phi=jnp.array([math.sqrt(700.0)]),
            S_e=jnp.array([[[math.sqrt(90.0)]]]),
            S_o=jnp.array([[[0.0]]]),
        )
        n_ex, p_ex = db.particle_number_distribution(st_pos, convention="exact", n_fft=4096)
        n_gk, p_gk = db.particle_number_distribution(st_pos, convention="gerry_knight_eq7", n_fft=4096)
        # Both preserve exact mean N = 790
        np.testing.assert_allclose(float(np.sum(n_ex * p_ex)), 790.0, rtol=2e-3)
        np.testing.assert_allclose(float(np.sum(n_gk * p_gk)), 790.0, rtol=1e-4)
        # Gerry-Knight amplitude-squeezed convention suppresses left tail sharply at n < 650
        assert float(np.sum(p_gk[:650])) < 0.005
        assert float(np.sum(p_ex[:650])) > 0.30


@pytest.mark.slow
def test_dipolar_bec_phases_eg_sbg_sbl():
    """GST reproduces unbound EG (E > 0), squeezed-vacuum SBG (E < 0, fc ~ 0), and SBL (E < 0, fc > 0.85)."""
    with jax.enable_x64():
        grid = db.CylindricalDipolarGrid.create(Nr=10, Nz_half=14, R_max=0.65, Z_max=3.6)
        species = db.DipolarSpecies.dy164()
        solver = db.make_dipolar_gst_solver(grid, gtol=1e-4, max_steps=250)

        # 1. Expanding gas (EG): small eps_dd = 1.0, N = 400 -> positive energy (unbound)
        _, st_eg = db.solve_dipolar_gst(
            grid, 400.0, species.g0_from_eps_dd(1.0), species.c_dd, species.g3,
            fc_init=0.5, compiled_solver=solver,
        )
        obs_eg = db.dipolar_observables(grid, st_eg, species, 1.0)
        assert obs_eg["E_tot"] > 0.0

        # 2. Pure squeezed-vacuum SBG: eps_dd = 1.33, N = 700 -> E < 0, fc ~ 0, NPSM == 1
        _, st_sbg = db.solve_dipolar_gst(
            grid, 700.0, species.g0_from_eps_dd(1.33), species.c_dd, species.g3,
            fc_init=0.2, sigma_r=0.14, sigma_z=1.2, compiled_solver=solver,
        )
        obs_sbg = db.dipolar_observables(grid, st_sbg, species, 1.33)
        assert obs_sbg["E_tot"] < 0.0
        assert obs_sbg["f_c"] < 0.05
        assert obs_sbg["npsm_count"] == 1
        assert obs_sbg["N_s"] > 650.0

        # 3. Self-bound liquid (SBL): eps_dd = 2.25, N = 1000 -> E < 0, fc > 0.85, NPSM >= 4, n_s > 0
        _, st_sbl = db.solve_dipolar_gst(
            grid, 1000.0, species.g0_from_eps_dd(2.25), species.c_dd, species.g3,
            fc_init=0.9, sigma_r=0.07, sigma_z=0.75, compiled_solver=solver,
        )
        obs_sbl = db.dipolar_observables(grid, st_sbl, species, 2.25)
        assert obs_sbl["E_tot"] < 0.0
        assert obs_sbl["f_c"] > 0.85
        assert obs_sbl["N_s"] > 20.0
        assert obs_sbl["npsm_count"] >= 4
        assert obs_sbl["n_peak_m3"] > 3e22
        assert obs_sbl["sigma_rho_um"] < 0.13

        # Variational ordering: full multimode GST <= SM3 single-mode <= pure coherent GPE
        sol_sm3, _, _ = db.solve_squeezed_coherent_gpe(
            grid, 1000.0, species.g0_from_eps_dd(2.25), species.c_dd, species.g3, fc_init=0.9
        )
        assert obs_sbl["E_tot"] <= float(sol_sm3.value) + 1e-3

        # PyTree roundtrip
        leaves, treedef = jax.tree.flatten(st_sbl)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        np.testing.assert_allclose(np.asarray(rebuilt.phi), np.asarray(st_sbl.phi), atol=0.0)
