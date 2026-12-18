"""Deterministic unit tests for globally and locally U(1)-gauge-invariant GfPEPS (arXiv:1507.08837)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.geometry.krylov import lanczos_extremal_eigs
from gaussianx.models import gauged_gfpeps as gpeps
from gaussianx.vqs import GaussianFPEPS


# ---------------------------------------------------------------------------
# Part I — Globally U(1)-invariant Matter GfPEPS (reusing vqs.GaussianFPEPS)
# ---------------------------------------------------------------------------


def test_u1_matter_gfpeps_purity_bloch_and_c4_symmetry():
    """u1_matter_gfpeps returns a pure GaussianFPEPS matching Statement 6 and exact C4 symmetry."""
    with jax.enable_x64():
        t, y, z = 0.2785, 0.5469, 0.9575
        state = gpeps.u1_matter_gfpeps(t, y, z, reg=1e-14)
        assert isinstance(state, GaussianFPEPS)
        assert state.n_phys == 1 and state.chi == 4 and state.dim == 2 and state.pure
        assert float(state.purity_error()) < 1e-13

        k1 = jnp.linspace(-jnp.pi, jnp.pi, 17, endpoint=False)
        kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
        R_gp, P_gp, I_gp = gpeps.u1_bloch_components(state, kx, ky)

        # Compare against closed-form Statement 6 (alpha, beta)
        E_k, R0, P0, I0 = gpeps.u1_parent_dispersion(t, y, z, kx, ky)
        np.testing.assert_allclose(R_gp, R0 / E_k, atol=1e-13)
        np.testing.assert_allclose(P_gp, P0 / E_k, atol=1e-13)
        np.testing.assert_allclose(I_gp, I0 / E_k, atol=1e-13)

        # Verify unit norm R^2 + P^2 + I^2 = 1 and exact C4 rotation Lambda(k1, k2) = (-k2, k1)
        np.testing.assert_allclose(R_gp**2 + P_gp**2 + I_gp**2, 1.0, atol=1e-13)
        R_rot, P_rot, I_rot = gpeps.u1_bloch_components(state, -ky, kx)
        np.testing.assert_allclose(R_rot, R_gp, atol=1e-13)
        np.testing.assert_allclose(I_rot, P_gp, atol=1e-13)
        np.testing.assert_allclose(P_rot, -I_gp, atol=1e-13)


def test_u1_magic_point_realspace_gauge_invariance_and_locality():
    """At the magic point y=1, z=sqrt(2), non-gauge-invariant correlators vanish to <1e-13."""
    with jax.enable_x64():
        t = 0.6324
        state = gpeps.u1_matter_gfpeps(t, 1.0, math.sqrt(2.0), reg=1e-15)
        N = 20
        corr_n, corr_p = gpeps.u1_realspace_correlators(state, N, N, bc="PBC")
        xs, ys = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        odd_mask = ((xs + ys) % 2) == 1
        even_mask = ~odd_mask

        # <psi_x^dag psi_0> vanishes identically on odd sublattice; <psi_x^dag psi_0^dag> on even sublattice
        assert float(jnp.max(jnp.abs(corr_n[odd_mask]))) < 1e-13
        assert float(jnp.max(jnp.abs(corr_p[even_mask]))) < 1e-13

        # Exponential decay with distance along axes
        c_near = float(jnp.abs(corr_n[2, 0]))
        c_mid = float(jnp.abs(corr_n[6, 0]))
        c_far = float(jnp.abs(corr_n[10, 0]))
        assert c_near > c_mid > c_far > 0.0
        assert c_far < 1e-6 * c_near


def test_u1_gapless_phase_boundaries_and_chern_numbers():
    """Gap closes along analytical lines (A)-(E) with exact Chern numbers (0, -2, +2, -2, 0)."""
    with jax.enable_x64():
        t = 0.7
        bounds = gpeps.u1_gapless_phase_boundaries()
        assert set(bounds.keys()) == {"A", "B", "C", "D", "E"}

        # Check gap closing at exact touching momenta for representative points on (A)-(E)
        cases = [
            ("gapped", 0.3, 0.4, False, False, 0),
            ("A", 0.6, 1.6, True, False, 0),            # z = y + 1
            ("B", 0.4, 0.6, True, False, -2),           # z = -y + 1
            ("C", 1.5, math.sqrt(1.25), False, True, 2), # y^2 - z^2 = 1
            ("D", 0.0, 1.0, True, False, -2),           # (0, 1)
            ("E", 1.0, 0.0, True, True, 0),             # (1, 0)
        ]
        k0 = jnp.array([0.0, math.pi])
        kpi_x = jnp.array([0.0, math.pi])
        kpi_y = jnp.array([math.pi, 0.0])
        for name, y, z, close_0, close_pi, expected_c in cases:
            e0 = gpeps.u1_parent_dispersion(t, y, z, k0, k0)[0]
            epi = gpeps.u1_parent_dispersion(t, y, z, kpi_x, kpi_y)[0]
            if close_0:
                assert float(jnp.max(jnp.abs(e0))) < 1e-13, f"{name} should close at (0,0),(pi,pi)"
            else:
                assert float(jnp.min(e0)) > 1e-3, f"{name} should be gapped at (0,0),(pi,pi)"
            if close_pi:
                assert float(jnp.max(jnp.abs(epi))) < 1e-13, f"{name} should close at (0,pi),(pi,0)"
            else:
                assert float(jnp.min(epi)) > 1e-3, f"{name} should be gapped at (0,pi),(pi,0)"

            chern = float(gpeps.u1_chern_number_bcs(t, y, z, n_grid=48, bc="APBC"))
            assert abs(chern - expected_c) < 1e-6, f"{name}: got C={chern}, expected {expected_c}"


# ---------------------------------------------------------------------------
# Part II — Local U(1) Gauged fPEPS: Gauss Law, Fock Audit & Transfer Matrix
# ---------------------------------------------------------------------------


def test_exact_2x2_gauss_law_and_mpo_fock_equivalence():
    """Exact 2x2 Fock state obeys G_x |psi_b> = 0 (<1e-13) and matches MPO observables to <1e-13."""
    with jax.enable_x64():
        t, y, z = 0.85, 0.7, 1.3
        ket = gpeps.exact_fock_cylinder_state(t, y, z, L1=2, L2=2)
        assert gpeps.verify_gauss_law(ket, L1=2, L2=2) < 1e-13

        # Also verify pure-gauge Gauss law at t = 0
        ket0 = gpeps.exact_fock_cylinder_state(0.0, 1.32, 1.77, L1=2, L2=2)
        assert gpeps.verify_gauss_law(ket0, L1=2, L2=2) < 1e-13

        norm2_fock = sum(abs(v) ** 2 for v in ket.values())

        # Compute 5 physical observables directly in exact Fock space
        wnc_fock = 0.0j
        w11_fock = 0.0j
        m1_fock = 0.0j
        mh_fock = 0.0j
        th_fock = 0.0j
        for (p, s, tv), amp in ket.items():
            p00, p10, p01, p11 = p
            s00, s10, s01, s11 = s
            t00, t10, t01, t11 = tv
            if s00 < 1 and s10 < 1:
                kn = (p, (s00 + 1, s10 + 1, s01, s11), tv)
                if kn in ket:
                    wnc_fock += np.conj(ket[kn]) * amp
            if s00 > -1 and t00 < 1 and s01 < 1 and t10 > -1:
                kn = (p, (s00 - 1, s10, s01 + 1, s11), (t00 + 1, t10 - 1, t01, t11))
                if kn in ket:
                    w11_fock += np.conj(ket[kn]) * amp
            if p00 == 0 and p01 == 0 and t00 < 1:
                kn = ((1, p10, 1, p11), s, (t00 + 1, t10, t01, t11))
                if kn in ket:
                    m1_fock += np.conj(ket[kn]) * ((-1) ** (1 + p10)) * amp
            if p00 == 0 and p01 == 0 and s10 > -1 and t10 < 1 and s11 < 1:
                kn = ((1, p10, 1, p11), (s00, s10 - 1, s01, s11 + 1), (t00, t10 + 1, t01, t11))
                if kn in ket:
                    mh_fock += np.conj(ket[kn]) * ((-1) ** (1 + p10)) * amp
            th_fock += (abs(amp) ** 2) * np.exp(1.0j * math.pi * (s00 + t00 - s10))

        # Now compute the exact same 6 quantities via our graded double-layer MPO!
        Ae, Ao = gpeps.gauged_site_tensors(t, y, z)
        I2 = np.eye(2, dtype=np.complex128)
        psi_dag = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
        v0 = jnp.zeros((6, 6), dtype=jnp.complex128).at[0, 0].set(1.0)

        W0 = gpeps.build_gauged_row_mpo([Ae, Ao], [0, 0], [0, 0], [0, 0], include_V_on_top=True)
        W1 = gpeps.build_gauged_row_mpo([Ao, Ae], [0, 0], [0, 0], [0, 0], include_V_on_top=False)
        norm2_mpo = complex(gpeps.apply_gauged_row_mpo(W1, gpeps.apply_gauged_row_mpo(W0, v0))[0, 0])
        np.testing.assert_allclose(norm2_mpo.real, norm2_fock, rtol=1e-13, atol=1e-13)

        W0_nc = gpeps.build_gauged_row_mpo([Ae, Ao], [0, 0], [0, 0], [+1, +1], include_V_on_top=True)
        wnc_mpo = complex(gpeps.apply_gauged_row_mpo(W1, gpeps.apply_gauged_row_mpo(W0_nc, v0))[0, 0]) / norm2_mpo
        np.testing.assert_allclose(wnc_mpo, wnc_fock / norm2_fock, atol=1e-13)

        W0_w = gpeps.build_gauged_row_mpo([Ae, Ao], [0, 0], [+1, -1], [-1, 0], include_V_on_top=True)
        W1_w = gpeps.build_gauged_row_mpo([Ao, Ae], [+1, -1], [0, 0], [+1, 0], include_V_on_top=False)
        w11_mpo = complex(gpeps.apply_gauged_row_mpo(W1_w, gpeps.apply_gauged_row_mpo(W0_w, v0))[0, 0]) / norm2_mpo
        np.testing.assert_allclose(w11_mpo, w11_fock / norm2_fock, atol=1e-13)

        W0_m = gpeps.build_gauged_row_mpo(
            [Ae, Ao], [0, 0], [+1, 0], [0, 0], op_p_list=[psi_dag, I2], fermion_parity_sign_p=[0, 1], include_V_on_top=True
        )
        W1_m = gpeps.build_gauged_row_mpo(
            [Ao, Ae], [+1, 0], [0, 0], [0, 0], op_p_list=[psi_dag, I2], fermion_parity_sign_p=[0, 0], include_V_on_top=False
        )
        m1_mpo = -complex(gpeps.apply_gauged_row_mpo(W1_m, gpeps.apply_gauged_row_mpo(W0_m, v0))[0, 0]) / norm2_mpo
        np.testing.assert_allclose(m1_mpo, m1_fock / norm2_fock, atol=1e-13)

        W0_h = gpeps.build_gauged_row_mpo(
            [Ae, Ao], [0, 0], [0, +1], [0, -1], op_p_list=[psi_dag, I2], fermion_parity_sign_p=[0, 1], include_V_on_top=True
        )
        W1_h = gpeps.build_gauged_row_mpo(
            [Ao, Ae], [0, +1], [0, 0], [0, +1], op_p_list=[psi_dag, I2], fermion_parity_sign_p=[0, 0], include_V_on_top=False
        )
        mh_mpo = -complex(gpeps.apply_gauged_row_mpo(W1_h, gpeps.apply_gauged_row_mpo(W0_h, v0))[0, 0]) / norm2_mpo
        np.testing.assert_allclose(mh_mpo, mh_fock / norm2_fock, atol=1e-13)

        ph_p = np.array([-1.0, 1.0, -1.0])
        ph_1 = np.array([1.0, 1.0, 1.0])
        W0_t = gpeps.build_gauged_row_mpo(
            [Ae, Ao], [0, 0], [0, 0], [0, 0], phase_s_list=[ph_p, ph_p], phase_t_list=[ph_p, ph_1], include_V_on_top=True
        )
        th_mpo = complex(gpeps.apply_gauged_row_mpo(W1, gpeps.apply_gauged_row_mpo(W0_t, v0))[0, 0]) / norm2_mpo
        np.testing.assert_allclose(th_mpo, th_fock / norm2_fock, atol=1e-13)


def test_transfer_matrix_hermiticity_psd_and_lanczos_extremal():
    """T_odd = T_even^dag => T_2 is Hermitian PSD; lanczos_extremal_eigs matches dense eigh."""
    with jax.enable_x64():
        L1 = 4
        # Check lanczos_extremal_eigs on a complex Hermitian matrix first
        rng = np.random.default_rng(123)
        A = rng.normal(size=(16, 16)) + 1.0j * rng.normal(size=(16, 16))
        H = jnp.asarray(A + A.conj().T)
        v0 = jnp.asarray(rng.normal(size=(16,)) + 1.0j * rng.normal(size=(16,)))
        ev_top, vec_top = lanczos_extremal_eigs(lambda x: H @ x, v0, k=2, m=16, largest=True)
        exact = jnp.linalg.eigvalsh(H)[::-1]
        np.testing.assert_allclose(ev_top, exact[:2], atol=1e-12)
        np.testing.assert_allclose(H @ vec_top[0], ev_top[0] * vec_top[0], atol=1e-12)

        # Verify T_odd = T_even^dag on L1=4 for t=1
        We, Wo = gpeps.gauged_double_site_tensors(1.0, 0.65, 1.5)
        Ws_e = [We if x % 2 == 0 else Wo for x in range(L1)]
        Ws_o = [Wo if x % 2 == 0 else We for x in range(L1)]
        u = jnp.asarray(rng.normal(size=(6,) * L1) + 1.0j * rng.normal(size=(6,) * L1))
        v = jnp.asarray(rng.normal(size=(6,) * L1) + 1.0j * rng.normal(size=(6,) * L1))
        lhs = jnp.vdot(u, gpeps.apply_gauged_row_mpo(Ws_e, v))
        rhs = jnp.conj(jnp.vdot(v, gpeps.apply_gauged_row_mpo(Ws_o, u)))
        assert float(jnp.abs(lhs - rhs) / jnp.abs(lhs)) < 1e-13

        # Check positive gapped spectrum across all four phases at L1=4
        for t, y, z in [(0.0, 1.32, 1.77), (0.0, 0.1, 0.1), (0.0, 5.0, 0.1), (1.0, 1.0, 1.5)]:
            res = gpeps.gauged_transfer_spectrum(t, y, z, L1=4, krylov_m=24, return_eigenvectors=True)
            assert isinstance(res, gpeps.GaugedTransferResult)
            assert float(res.lam1) > float(res.lam2) >= 0.0
            assert 0.5 < float(res.gap) < 1.0
            assert float(jnp.abs(jnp.linalg.norm(res.v_even) - 1.0)) < 1e-13
            np.testing.assert_allclose(res.scale_even, res.scale_odd, rtol=1e-10)
            np.testing.assert_allclose(res.scale_even**2, res.lam1, rtol=1e-10)

        # Verify (y, z) <-> (-y, -z) inversion symmetry at t=1
        r_pos = gpeps.gauged_transfer_spectrum(1.0, 0.65, 1.5, L1=4, krylov_m=24)
        r_neg = gpeps.gauged_transfer_spectrum(1.0, -0.65, -1.5, L1=4, krylov_m=24)
        np.testing.assert_allclose(r_pos.gap, r_neg.gap, atol=1e-12)


def test_pure_gauge_wilson_area_vs_perimeter_and_thooft_unity():
    """At t=0 (L1=6), Phase B obeys area law (chi ~ 0.67), Phases C & D perimeter law, and t Hooft = 1."""
    with jax.enable_x64():
        L1 = 6
        # Phase B (confining): (y=1.32, z=1.77) -> Creutz ratio chi ~ 0.67
        fp_B = gpeps.gauged_cylinder_fixed_point(0.0, 1.32, 1.77, L1)
        W_B = jnp.stack([gpeps.rectangular_wilson_loop(0.0, 1.32, 1.77, L1, l1, [1, 2, 3, 4], fixed_point=fp_B) for l1 in [1, 2, 3]])
        # Near-exact C4 symmetry W(l1, l2) == W(l2, l1) up to O(exp(-L1/xi)) finite-circumference wrap (~4e-9)
        np.testing.assert_allclose(W_B[:, :3], W_B[:, :3].T, rtol=1e-7)
        chi_B = gpeps.creutz_ratio(W_B)
        assert abs(float(chi_B[-1, -1]) - 0.67) < 0.01

        # Phase C (deconfined): (0.1, 0.1) and Phase D (deconfined): (5.0, 0.1) -> chi ~ 0
        for y, z, chi_tol in [(0.1, 0.1, 1e-4), (5.0, 0.1, 1e-6)]:
            fp = gpeps.gauged_cylinder_fixed_point(0.0, y, z, L1)
            W = jnp.stack([gpeps.rectangular_wilson_loop(0.0, y, z, L1, l1, [1, 2, 3, 4], fixed_point=fp) for l1 in [1, 2, 3]])
            chi = gpeps.creutz_ratio(W)
            assert abs(float(chi[-1, -1])) < chi_tol

        # Pure gauge contractible 't Hooft loop equals 1 identically (zero static charge)
        th0 = gpeps.thooft_loop_expectation(0.0, 1.32, 1.77, L1, l1=2, l2=3, q=1.0, fixed_point=fp_B)
        np.testing.assert_allclose(th0, 1.0, atol=1e-13)


def test_dynamical_matter_meson_decay_and_horseshoe_screening():
    """At t=1 (L1=6), mesons decay exponentially and horseshoe rho saturates in C, D vs decays in B."""
    with jax.enable_x64():
        L1 = 6
        lengths = [1, 3, 5]
        # Phase B (1.32, 1.77): rho decays monotonically
        fp_B = gpeps.gauged_cylinder_fixed_point(1.0, 1.32, 1.77, L1)
        m_B = gpeps.meson_string_expectation(1.0, 1.32, 1.77, L1, lengths, fixed_point=fp_B)
        assert float(jnp.abs(m_B[0])) > float(jnp.abs(m_B[1])) > float(jnp.abs(m_B[2])) > 0.0
        _, _, rho_B = gpeps.fredenhagen_marcu_horseshoe(1.0, 1.32, 1.77, L1, lengths, width=4, fixed_point=fp_B)
        assert float(rho_B[0]) > 5.0 * float(rho_B[1]) > 20.0 * float(rho_B[2])

        # Phase C (0.1, 0.1): screening -> rho(l) saturates at a finite constant ~ e^{-1.05}
        fp_C = gpeps.gauged_cylinder_fixed_point(1.0, 0.1, 0.1, L1)
        _, _, rho_C = gpeps.fredenhagen_marcu_horseshoe(1.0, 0.1, 0.1, L1, lengths, width=4, fixed_point=fp_C)
        assert abs(float(jnp.log(rho_C[1])) - float(jnp.log(rho_C[2]))) < 0.02
        assert -1.2 < float(jnp.log(rho_C[2])) < -0.9

        # PyTree round-trip of U1GfPEPSParams and GaugedTransferResult
        params = gpeps.U1GfPEPSParams(t=jnp.asarray(1.0), y=jnp.asarray(0.1), z=jnp.asarray(0.1))
        leaves, treedef = jax.tree.flatten(params)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b), params, rebuilt))
