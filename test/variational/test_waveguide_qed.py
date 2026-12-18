r"""Unit and physics tests for `gaussianx.models.waveguide_qed` (`arXiv:2105.08833`)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models import waveguide_qed as wq


def test_exact_harmonic_polariton_and_gauge_invariance():
    """Exact analytical polariton spectrum and three-gauge equivalence on M=1."""
    with jax.enable_x64():
        w0 = 0.85
        wc = 1.0
        for g in (0.3, 1.1):
            p = wq.waveguide_qed_bath(
                1, g=g, omega_c=wc, v=w0, potential_kind="harmonic"
            )
            # Exact analytical polariton frequencies
            tr = w0**2 + wc**2 + 2.0 * g**2
            disc = math.sqrt((w0**2 - wc**2 + 2.0 * g**2) ** 2 + 8.0 * g**2 * wc**2)
            w_plus = math.sqrt(0.5 * (tr + disc))
            w_minus = math.sqrt(0.5 * (tr - disc))
            e_gs_exact = 0.5 * (w_plus + w_minus - wc)
            e_ex1_exact = w_minus

            ref_c = wq.solve_waveguide_coulomb_reference(
                p, n_photon_cutoff=22, alpha_cutoff=24, n_grid=121, x_max=7.5, frame="coulomb"
            )
            ref_d = wq.solve_waveguide_coulomb_reference(
                p, n_photon_cutoff=22, alpha_cutoff=24, n_grid=121, x_max=7.5, frame="dipole"
            )
            st_ad = wq.solve_waveguide_qed_ground(
                p,
                n_photon_cutoff=18,
                alpha_cutoff=20,
                n_grid=121,
                x_max=7.5,
                include_zp_shift=True,
            )

            assert abs(float(ref_c["energies"][0]) - e_gs_exact) < 1e-11
            assert abs(float(ref_d["energies"][0]) - e_gs_exact) < 1e-11
            assert abs(float(st_ad.ed_energies[0]) - e_gs_exact) < 1e-11
            assert abs(float(st_ad.ed_energies[1] - st_ad.ed_energies[0]) - e_ex1_exact) < 1e-11
            assert abs(float(st_ad.photon_number_coulomb) - float(ref_c["photon_number"])) < 1e-10


@pytest.mark.slow
def test_double_well_gauge_invariance_and_ad_superiority():
    """Exact gauge invariance on M=1,2 double well, plus AD N_c=0 beating naive Coulomb/PZW at large g."""
    with jax.enable_x64():
        # Machine-precision M=1 three-gauge equivalence for double well
        p1 = wq.waveguide_qed_bath(1, g=0.4, v=0.5, d=1.0)
        rc1 = wq.solve_waveguide_coulomb_reference(
            p1, n_photon_cutoff=14, alpha_cutoff=36, n_grid=81, x_max=4.0, frame="coulomb"
        )
        rd1 = wq.solve_waveguide_coulomb_reference(
            p1, n_photon_cutoff=14, alpha_cutoff=36, n_grid=81, x_max=4.0, frame="dipole"
        )
        ad1 = wq.solve_waveguide_qed_ground(
            p1, n_photon_cutoff=14, alpha_cutoff=36, n_grid=81, x_max=4.0, include_zp_shift=True
        )
        assert abs(float(ad1.ed_energies[0]) - float(rc1["energies"][0])) < 1e-10
        assert abs(float(rc1["energies"][0]) - float(rd1["energies"][0])) < 1e-12
        assert abs(float(ad1.photon_number_coulomb) - float(rc1["photon_number"])) < 1e-9

        # Multimode M=2 gauge invariance at intermediate DSC crossover g=0.9
        p2 = wq.waveguide_qed_bath(2, g=0.9, bandwidth=0.2, v=0.5, d=1.0)
        ref_c = wq.solve_waveguide_coulomb_reference(
            p2, n_photon_cutoff=10, alpha_cutoff=18, n_grid=81, x_max=4.0, frame="coulomb"
        )
        ref_d = wq.solve_waveguide_coulomb_reference(
            p2, n_photon_cutoff=10, alpha_cutoff=18, n_grid=81, x_max=4.0, frame="dipole"
        )
        st_ad = wq.solve_waveguide_qed_ground(
            p2,
            n_photon_cutoff=8,
            alpha_cutoff=18,
            n_grid=81,
            x_max=4.0,
            include_zp_shift=True,
        )
        assert abs(float(st_ad.ed_energies[0]) - float(ref_c["energies"][0])) < 1e-5
        assert abs(float(ref_c["energies"][0]) - float(ref_d["energies"][0])) < 1e-6
        assert abs(float(st_ad.photon_number_coulomb) - float(ref_c["photon_number"])) < 3e-5

        # Extreme coupling g=6.0: AD with N_c=0 strictly beats Coulomb & PZW truncated at N_c=2
        p_esc = wq.waveguide_qed_bath(1, g=6.0, v=0.5, d=0.87)
        st_ad0 = wq.solve_waveguide_qed_ground(
            p_esc, n_photon_cutoff=0, alpha_cutoff=10, n_grid=101, x_max=3.5, include_zp_shift=True
        )
        st_ad4 = wq.solve_waveguide_qed_ground(
            p_esc, n_photon_cutoff=4, alpha_cutoff=12, n_grid=101, x_max=3.5, include_zp_shift=True
        )
        ref_c2 = wq.solve_waveguide_coulomb_reference(
            p_esc, n_photon_cutoff=2, alpha_cutoff=12, n_grid=101, x_max=3.5, frame="coulomb"
        )
        ref_d2 = wq.solve_waveguide_coulomb_reference(
            p_esc, n_photon_cutoff=2, alpha_cutoff=12, n_grid=101, x_max=3.5, frame="dipole"
        )
        st_ad2 = wq.solve_waveguide_qed_ground(
            p_esc, n_photon_cutoff=2, alpha_cutoff=12, n_grid=101, x_max=3.5, include_zp_shift=True
        )
        e_exact = float(st_ad4.ed_energies[0])
        err_ad0 = abs(float(st_ad0.ed_energies[0]) - e_exact)
        err_ad2 = abs(float(st_ad2.ed_energies[0]) - e_exact)
        err_c2 = abs(float(ref_c2["energies"][0]) - e_exact)
        err_d2 = abs(float(ref_d2["energies"][0]) - e_exact)
        assert err_ad0 < 6e-3
        assert err_ad2 < 5e-4
        assert err_ad0 < 1e-2 * err_c2
        assert err_ad0 < 2e-2 * err_d2
        assert err_ad2 < 1e-3 * err_d2


def test_effective_potential_gauss_hermite_and_barrier_collapse():
    """Gauss-Hermite V_eff matches analytic quartic formula to < 1e-13 and captures barrier collapse."""
    with jax.enable_x64():
        v, d = 0.5, 0.6
        xs = jnp.linspace(-2.0, 2.0, 81)
        V_fn = lambda q: v * (1.0 - (q / d) ** 2) ** 2

        for xi_sq in (0.0, 0.05, 0.12, 0.25):
            v_gh = wq.waveguide_effective_potential(V_fn, xs, xi_sq, n_quad=12)
            v_eff, d_eff = wq.double_well_effective_barrier(v, d, xi_sq)
            # Exact analytic shift + renormalized barrier
            v_min_analytic = float(jnp.min(v_gh))
            v_zero_gh = float(wq.waveguide_effective_potential(V_fn, jnp.array(0.0), xi_sq))
            v_at_deff = float(wq.waveguide_effective_potential(V_fn, d_eff, xi_sq))
            assert abs((v_zero_gh - v_at_deff) - float(v_eff)) < 1e-13
            if xi_sq >= d**2 / 3.0:
                assert float(v_eff) == 0.0
                assert float(d_eff) == 0.0
                assert abs(v_zero_gh - v_min_analytic) < 1e-13


def test_multimode_continuum_bath_and_lbfgs_polaron():
    """Continuum N_b=100 bath, Sherman-Morrison m_eff, parity splitting, and L-BFGS variational polaron."""
    with jax.enable_x64():
        p_cca = wq.waveguide_qed_bath(10, g=1.2, bandwidth=0.1, v=0.5, d=0.87)
        ad = wq.waveguide_ad_diagonalize(p_cca)
        assert float(ad["omega_dressed"][0]) > float(ad["omega_dressed"][1])
        # Exact Sherman-Morrison mass check: m_eff / m = 1 + 2 * sum_p (g_p / w_p)^2
        expected_m = 1.0 + 2.0 * float(jnp.sum((p_cca.g_k / p_cca.omega_k) ** 2))
        assert abs(float(ad["m_eff"]) - expected_m) < 1e-13

        # Parity splitting matches full ED to machine precision
        st_full = wq.solve_waveguide_qed_ground(
            p_cca, n_photon_cutoff=1, alpha_cutoff=6, n_grid=81, parity_sector=None
        )
        st_even = wq.solve_waveguide_qed_ground(
            p_cca, n_photon_cutoff=1, alpha_cutoff=6, n_grid=81, parity_sector="even"
        )
        st_odd = wq.solve_waveguide_qed_ground(
            p_cca, n_photon_cutoff=1, alpha_cutoff=6, n_grid=81, parity_sector="odd"
        )
        assert abs(float(st_full.ed_energies[0]) - float(st_even.ed_energies[0])) < 1e-12
        assert abs(float(st_full.ed_energies[1]) - float(st_odd.ed_energies[0])) < 1e-12
        assert abs(float(st_full.photon_number_coulomb) - float(st_even.photon_number_coulomb)) < 1e-12

        # N_b=100 continuum variational polaron via L-BFGS strictly lowers or equals canonical N_c=0 energy
        p_cont = wq.waveguide_qed_bath(
            100, alpha=0.4, omega_uv=4.0, omega_min=0.05, bath_kind="continuum", v=0.5, d=1.0
        )
        st_can = wq.solve_waveguide_qed_ground(
            p_cont, n_photon_cutoff=0, alpha_cutoff=6, n_grid=81, optimize_polaron=False
        )
        st_opt = wq.solve_waveguide_qed_ground(
            p_cont, n_photon_cutoff=0, alpha_cutoff=6, n_grid=81, optimize_polaron=True
        )
        assert float(st_opt.ed_energies[0]) <= float(st_can.ed_energies[0]) + 1e-12
        assert float(st_opt.photon_number_coulomb) > 0.0
        assert jnp.all(st_opt.mode_occupations_coulomb >= -1e-14)


def test_single_photon_scattering_unitarity_and_regimes():
    """Exact unitarity T+R=1 to < 1e-13, weak-coupling Wigner-Weisskopf limit, and strong-coupling suppression."""
    with jax.enable_x64():
        # Weak coupling: AD matches Wigner-Weisskopf / RWA closely
        p_weak = wq.waveguide_qed_bath(15, g=0.01, bandwidth=0.3, v=0.5, d=0.87)
        st_weak = wq.solve_waveguide_qed_ground(p_weak, n_photon_cutoff=0, n_grid=101)
        freqs = jnp.linspace(0.75, 1.25, 201)
        sc_weak = wq.waveguide_single_photon_scattering(st_weak, freqs)
        assert float(jnp.max(jnp.abs(sc_weak["T"] + sc_weak["R"] - 1.0))) < 1e-13
        assert float(jnp.max(jnp.abs(sc_weak["T_rwa"] + sc_weak["R_rwa"] - 1.0))) < 1e-13
        # On bare resonance, Gamma_ad matches Wigner-Weisskopf Gamma_ww to < 5e-4
        sc_res = wq.waveguide_single_photon_scattering(
            st_weak, jnp.array([sc_weak["resonance_rwa"]])
        )
        rel_gamma = abs(float(sc_res["Gamma_ad"][0] - sc_res["Gamma_ww"][0])) / float(
            sc_res["Gamma_ww"][0]
        )
        assert rel_gamma < 5e-4

        # Strong coupling: unitarity preserved, red-shifted resonance, linewidth strongly suppressed vs WW
        p_strong = wq.waveguide_qed_bath(15, g=1.0, bandwidth=0.3, v=0.5, d=0.87)
        st_strong = wq.solve_waveguide_qed_ground(p_strong, n_photon_cutoff=0, n_grid=101)
        sc_strong = wq.waveguide_single_photon_scattering(st_strong, freqs)
        assert float(jnp.max(jnp.abs(sc_strong["T"] + sc_strong["R"] - 1.0))) < 1e-13
        assert float(sc_strong["resonance_ad"]) < float(sc_strong["resonance_rwa"]) - 0.1
        assert float(jnp.max(sc_strong["Gamma_ad"])) < 0.2 * float(jnp.max(sc_strong["Gamma_ww"]))


@pytest.mark.slow
def test_two_level_models_quench_multi_emitter_and_circuit_qed():
    """Verify two-level models, GL4 quench accuracy, multi-emitter couplings, and circuit-QED cusp."""
    with jax.enable_x64():
        # Two-level models at ESC g=5: AD-Rabi stays close to ED while Coulomb-RWA collapses negative
        p_esc = wq.waveguide_qed_bath(6, g=5.0, bandwidth=0.1, v=0.5, d=0.87)
        st_esc = wq.solve_waveguide_qed_ground(
            p_esc, n_photon_cutoff=2, alpha_cutoff=8, n_grid=101, parity_sector=None
        )
        tl = wq.solve_waveguide_two_level_models(
            st_esc, n_rabi_photons=2, use_veff_derivative=False
        )
        e_ex_ed = float(st_esc.ed_energies[1] - st_esc.ed_energies[0])
        assert float(tl["E_rabi_ad"]) > 0.0
        assert abs(float(tl["E_rabi_ad"]) - e_ex_ed) / e_ex_ed < 0.12
        assert float(tl["E_jc_coulomb"]) < 0.0

        # Real-time quench: GL4 matches exact eigendecomposition to < 1e-8
        p_i = wq.waveguide_qed_bath(5, g=1.2, bandwidth=0.1, v=0.5, d=0.6)
        p_f = wq.waveguide_qed_bath(5, g=1.2, bandwidth=0.1, v=0.5, d=0.87)
        times = jnp.linspace(0.0, 2.0, 21)
        q_exact = wq.evolve_waveguide_quench(
            p_i, p_f, times, n_photon_cutoff=1, alpha_cutoff=6, n_grid=81, integrator="exact"
        )
        q_gl4 = wq.evolve_waveguide_quench(
            p_i, p_f, times, n_photon_cutoff=1, alpha_cutoff=6, n_grid=81, integrator="gl4", substeps=8
        )
        assert float(jnp.max(jnp.abs(q_gl4["n_x_t"] - q_exact["n_x_t"]))) < 1e-8
        assert float(q_gl4["energy_drift"]) < 1e-11
        assert float(q_gl4["norm_drift"]) < 1e-11
        assert float(jnp.sum(q_exact["weights"] ** 2)) == pytest.approx(1.0, abs=1e-12)

        # The matrix-free Krylov path applies the same Hamiltonian without forming it.
        kw2 = dict(n_photon_cutoff=3, alpha_cutoff=8, n_grid=81)
        q_dense = wq.evolve_waveguide_quench(p_i, p_f, times, integrator="exact", **kw2)
        q_krylov = wq.evolve_waveguide_quench(
            p_i, p_f, times, integrator="krylov", krylov_dim=20, **kw2
        )
        assert float(q_krylov["ground_residual"]) < 1e-8
        assert float(q_krylov["initial_norm"]) == pytest.approx(
            float(q_dense["initial_norm"]), abs=1e-9
        )
        assert float(jnp.max(jnp.abs(q_krylov["n_x_t"] - q_dense["n_x_t"]))) < 1e-8
        assert float(q_krylov["energy_drift"]) < 1e-9

        # Without a quench the Coulomb-gauge occupancies are stationary, and their sum over
        # the three cavities equals the photon number of an independent Coulomb-gauge ED.
        p2 = wq.waveguide_qed_bath(2, g=0.9, bandwidth=0.2, v=0.5, d=1.0)
        kw = dict(alpha_cutoff=18, n_grid=81, x_max=4.0)
        ref = wq.solve_waveguide_coulomb_reference(p2, n_photon_cutoff=10, frame="coulomb", **kw)
        q_still = wq.evolve_waveguide_quench(
            p2, p2, jnp.array([0.0, 3.0, 11.0]), n_photon_cutoff=8, integrator="exact", **kw
        )
        assert q_still["n_x_t"].shape == (3, 3)
        assert float(q_still["initial_norm"]) == pytest.approx(1.0, abs=1e-12)
        assert float(jnp.max(jnp.abs(q_still["n_x_t"] - q_still["n_x_t"][0]))) < 1e-10
        assert float(jnp.sum(q_still["n_x_t"][0])) == pytest.approx(
            float(ref["photon_number"]), abs=3e-5
        )
        # Too few emitter levels lose part of the initial state, which the norm reports.
        p_far = wq.waveguide_qed_bath(2, g=0.9, bandwidth=0.2, v=1.0, d=2.7)
        q_lossy = wq.evolve_waveguide_quench(
            p2, p_far, jnp.array([0.0]), n_photon_cutoff=1, alpha_cutoff=4, n_grid=81, x_max=5.5
        )
        assert float(q_lossy["initial_norm"]) < 0.999

        # Two-emitter & multi-emitter consistency
        rs = jnp.array([0.0, 1.0, 2.0, 5.0])
        te = wq.two_emitter_waveguide_parameters(rs, g=2.0, J=0.2)
        assert float(te["mu_21"][0]) < 0.0
        assert float(te["m_eff"][-1]) > float(te["m_eff"][0])
        me = wq.multi_emitter_waveguide_parameters(jnp.array([0.0, 2.0]), g=2.0, J=0.2)
        assert abs(float(me["mu"][1, 0]) - float(te["mu_21"][2])) < 1e-12
        assert abs(float(me["m_eff"][0]) - float(te["m_eff"][2])) < 1e-12

        # Circuit-QED reentrant phase boundary cusp at eta = 1.0
        etas = jnp.array([0.3, 0.7, 1.0, 1.2, 1.4])
        cq = wq.circuit_qed_reentrant_phase(etas, e_c=1.0, W=30.0, phi0=1.0)
        assert float(cq["ec_eff_exact"][1]) == 0.0
        assert float(cq["ec_eff_exact"][2]) == 0.0
        assert float(cq["ec_eff_exact"][3]) > 0.0
        inv_vc = np.asarray(cq["inv_v_c"])
        assert np.all(np.isfinite(inv_vc))
        assert inv_vc[2] > inv_vc[1] and inv_vc[2] > inv_vc[3]


def test_pytree_jit_vmap_and_autodiff_smoothness():
    """PyTree roundtrip, jax.jit, jax.vmap, and finite-difference-verified jax.grad."""
    with jax.enable_x64():
        p = wq.waveguide_qed_bath(5, g=1.0, bandwidth=0.1, v=0.5, d=0.9)
        leaves, treedef = jax.tree_util.tree_flatten(p)
        p2 = jax.tree_util.tree_unflatten(treedef, leaves)
        assert jnp.allclose(p.omega_k, p2.omega_k)
        assert p.bath_kind == p2.bath_kind

        def _e0_of_g(g_val):
            par = wq.waveguide_qed_bath(5, g=g_val, bandwidth=0.1, v=0.5, d=0.9)
            st = wq.solve_waveguide_qed_ground(
                par, n_photon_cutoff=1, alpha_cutoff=6, n_grid=61, parity_sector="even"
            )
            return st.ed_energies[0]

        jitted_e0 = jax.jit(_e0_of_g)
        grad_e0 = jax.jit(jax.grad(_e0_of_g))
        gs = jnp.array([0.5, 1.2, 2.5])
        e_vals = jax.vmap(jitted_e0)(gs)
        assert e_vals.shape == (3,)
        assert jnp.all(jnp.isfinite(e_vals))

        g0 = jnp.array(1.2)
        dg_ad = float(grad_e0(g0))
        eps = 1e-6
        dg_fd = (float(jitted_e0(g0 + eps)) - float(jitted_e0(g0 - eps))) / (2.0 * eps)
        assert abs(dg_ad - dg_fd) < 1e-6
