"""Tests for Ashida, Imamoglu & Demler (arXiv:2010.03583) asymptotically decoupled cavity QED."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.models import cavity_qed


def test_ad_frame_params_linear_circular_and_multimode():
    """Verify exact linear/circular peaks at g=1, asymptotic scalings, and multimode reduction."""
    with jax.enable_x64():
        p_lin = cavity_qed.ad_frame_params(1.0, polarization="linear")
        p_circ = cavity_qed.ad_frame_params(1.0, polarization="circular")
        np.testing.assert_allclose(p_lin.omega_dressed, math.sqrt(3.0), rtol=1e-13)
        np.testing.assert_allclose(p_lin.xi_g, 3.0 ** (-0.75), rtol=1e-13)
        np.testing.assert_allclose(p_lin.m_eff, 3.0, rtol=1e-13)
        np.testing.assert_allclose(p_circ.omega_dressed, 2.0, rtol=1e-13)
        np.testing.assert_allclose(p_circ.xi_g, 0.5, rtol=1e-13)
        np.testing.assert_allclose(p_circ.m_eff, 2.0, rtol=1e-13)

        # Asymptotic large-g scalings: xi_lin ~ (2g)^(-1/2) / 2^(1/4), xi_circ ~ 1/g
        g_big = 1000.0
        pl = cavity_qed.ad_frame_params(g_big, polarization="linear")
        pc = cavity_qed.ad_frame_params(g_big, polarization="circular")
        np.testing.assert_allclose(pl.xi_g, 2.0 ** (-0.75) * g_big ** (-0.5), rtol=1e-5)
        np.testing.assert_allclose(pc.xi_g, 1.0 / g_big, rtol=1e-5)

        # Single-mode multimode_ad_params matches ad_frame_params exactly
        mm1 = cavity_qed.multimode_ad_params(
            jnp.array([1.2]), jnp.array([2.5]), jnp.array([[1.0, 0.0]])
        )
        sm1 = cavity_qed.ad_frame_params(2.5, omega_c=1.2, polarization="linear")
        np.testing.assert_allclose(mm1.omega_dressed[0], sm1.omega_dressed, rtol=1e-13)
        np.testing.assert_allclose(abs(mm1.xi[0, 0]), sm1.xi_g, rtol=1e-13)
        np.testing.assert_allclose(mm1.inv_mass_tensor[0, 0], 1.0 / sm1.m_eff, rtol=1e-13)
        np.testing.assert_allclose(mm1.inv_mass_tensor[1, 1], 1.0, rtol=1e-13)

        # Two orthogonal + oblique modes yield SPD inverse-mass tensor
        mm2 = cavity_qed.multimode_ad_params(
            jnp.array([1.0, 1.7, 2.3]),
            jnp.array([0.8, 1.4, 0.5]),
            jnp.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]),
        )
        eigs = jnp.linalg.eigvalsh(mm2.inv_mass_tensor)
        assert bool(jnp.all(eigs > 0.0)) and bool(jnp.all(eigs <= 1.0 + 1e-12))


def test_periodic_ad_coulomb_unitary_equivalence_and_esc_narrowing():
    """AD and Coulomb frames agree identically at moderate g; ESC exhibits flat 1/g harmonic bands."""
    with jax.enable_x64():
        for g in (0.3, 1.0):
            for k in (0.0, 0.31, math.pi / 4.0):
                ev_ad = cavity_qed.periodic_cavity_spectrum(
                    k, g, v=5.0 / 16.0, d=4.0, m_cut=18, n_c=30, frame="ad", n_states=6
                )
                ev_c = cavity_qed.periodic_cavity_spectrum(
                    k, g, v=5.0 / 16.0, d=4.0, m_cut=18, n_c=30, frame="coulomb", n_states=6
                )
                np.testing.assert_allclose(ev_ad, ev_c, rtol=1e-10, atol=1e-10)

        # ESC limit (g = 100): bands flatten and level spacing approaches harmonic omega_ho ~ 1/g
        g_esc = 100.0
        v_fig = 5.0 / 16.0
        ev_k0 = cavity_qed.periodic_cavity_spectrum(
            0.0, g_esc, v=v_fig, d=4.0, m_cut=36, n_c=10, frame="ad", n_states=6
        )
        ev_kpi = cavity_qed.periodic_cavity_spectrum(
            math.pi / 4.0, g_esc, v=v_fig, d=4.0, m_cut=36, n_c=10, frame="ad", n_states=6
        )
        # Flat bands across the entire Brillouin zone
        np.testing.assert_allclose(ev_k0, ev_kpi, atol=1e-7)
        # Harmonic spacing at potential minimum: V(x) ~ (1/2) v K^2 (x - d/2)^2
        ad_esc = cavity_qed.ad_frame_params(g_esc)
        K = 2.0 * math.pi / 4.0
        omega_ho = math.sqrt(v_fig * K * K / float(ad_esc.m_eff))
        spacings = np.diff(np.asarray(ev_k0[:5]))
        np.testing.assert_allclose(spacings, omega_ho, rtol=2e-2)


def test_periodic_ad_vs_coulomb_tight_binding_and_boson_gaussian_bound():
    """AD tight-binding tracks exact lowest band across all g; BosonGaussian gives strict upper bound."""
    with jax.enable_x64():
        ks = jnp.linspace(-math.pi / 4.0, math.pi / 4.0, 9)
        v_fig = 5.0 / 16.0
        for g in (0.1, 1.0, 10.0):
            exact = jax.vmap(
                lambda k: cavity_qed.periodic_cavity_spectrum(
                    k, g, v=v_fig, d=4.0, m_cut=18, n_c=16, frame="ad", n_states=1
                )[0]
            )(ks)
            ad_tb = cavity_qed.periodic_ad_tight_binding_spectrum(
                ks, g, v=v_fig, d=4.0, m_cut=18, n_c=16, n_k=48
            )
            c_tb = cavity_qed.periodic_coulomb_tight_binding_spectrum(
                ks, g, v=v_fig, d=4.0, m_cut=18, n_k=48
            )
            max_ad_err = float(jnp.max(jnp.abs(ad_tb - exact)))
            max_c_err = float(jnp.max(jnp.abs(c_tb - exact)))
            assert max_ad_err < 2.0e-2
            if g >= 10.0:
                assert max_ad_err < 2e-3
                assert max_c_err > 0.2

            # BosonGaussian variational bound at k=0
            var_res = cavity_qed.ad_gaussian_photon_periodic(g, k=0.0, v=v_fig, d=4.0, m_cut=18)
            e_exact_k0 = float(exact[len(ks) // 2])
            assert float(var_res.energy) >= e_exact_k0 - 1e-12
            np.testing.assert_allclose(jnp.linalg.det(var_res.photon_state.Gamma_b), 1.0, atol=1e-13)
            if g >= 10.0:
                assert float(var_res.energy) - e_exact_k0 < 1e-3
                assert float(var_res.mean_photon_number) < 1e-3


def test_double_well_three_frame_equivalence_and_pzw_cutoff_breakdown():
    """AD, PZW, and Coulomb frames match at moderate g; AD converges by n_c=6 at g=50 where PZW fails."""
    with jax.enable_x64():
        # Shallow double well (lam=3, mu=3.85): bare gap = 1.0 = omega_c
        ev_bare, _, _, _, _, _, _ = cavity_qed.double_well_matter_eigenbasis(
            lam=3.0, mu=3.85, n_m=6, n_grid=200
        )
        np.testing.assert_allclose(float(ev_bare[1] - ev_bare[0]), 1.0, atol=2e-2)

        # Deep double well (lam=50, mu=95): bare gap = 1.0 = omega_c
        ev_deep, _, _, _, _, _, _ = cavity_qed.double_well_matter_eigenbasis(
            lam=50.0, mu=95.0, n_m=6, n_grid=240
        )
        np.testing.assert_allclose(float(ev_deep[1] - ev_deep[0]), 1.0, atol=2e-2)

        # Exact 3-frame unitary equivalence at g = 0.8 (converges exponentially with n_m)
        g_mod = 0.8
        e_ad = cavity_qed.double_well_cavity_spectrum(
            g_mod, lam=3.0, mu=3.85, n_m=48, n_c=30, frame="ad", n_states=6, n_grid=200
        )
        e_pzw = cavity_qed.double_well_cavity_spectrum(
            g_mod, lam=3.0, mu=3.85, n_m=48, n_c=30, frame="pzw", n_states=6, n_grid=200
        )
        e_c = cavity_qed.double_well_cavity_spectrum(
            g_mod, lam=3.0, mu=3.85, n_m=48, n_c=30, frame="coulomb", n_states=6, n_grid=200
        )
        # Excitation energies match across all three frames to < 1e-6
        np.testing.assert_allclose(e_ad - e_ad[0], e_pzw - e_pzw[0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(e_ad - e_ad[0], e_c - e_c[0], rtol=1e-6, atol=1e-6)
        # Absolute energies match between AD and Coulomb (same dressed zero-point), and differ from PZW by 0.5*(Omega - omega_c)
        ad_p = cavity_qed.ad_frame_params(g_mod)
        np.testing.assert_allclose(e_ad, e_c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            e_ad + 0.5 * (float(ad_p.omega_dressed) - 1.0), e_pzw, rtol=1e-6, atol=1e-6
        )

        # At g = 50 (ESC): AD converges by n_c=6, shows double degeneracy + 1/g harmonic spacing,
        # while PZW at n_c=50 fails catastrophically.
        e_ad_6 = cavity_qed.double_well_cavity_spectrum(
            50.0, lam=3.0, mu=3.85, n_m=24, n_c=6, frame="ad", n_states=6, n_grid=240
        )
        e_ad_20 = cavity_qed.double_well_cavity_spectrum(
            50.0, lam=3.0, mu=3.85, n_m=24, n_c=20, frame="ad", n_states=6, n_grid=240
        )
        e_pzw_50 = cavity_qed.double_well_cavity_spectrum(
            50.0, lam=3.0, mu=3.85, n_m=24, n_c=50, frame="pzw", n_states=6, n_grid=240
        )
        gaps_ad_6 = e_ad_6 - e_ad_6[0]
        gaps_ad_20 = e_ad_20 - e_ad_20[0]
        gaps_pzw_50 = e_pzw_50 - e_pzw_50[0]
        np.testing.assert_allclose(gaps_ad_6, gaps_ad_20, atol=1e-6)
        assert float(gaps_ad_20[1]) < 1e-6  # doubly degenerate two-well ground state
        omega_well = math.sqrt(2.0 * 3.0 / float(cavity_qed.ad_frame_params(50.0).m_eff))
        np.testing.assert_allclose(float(gaps_ad_20[2]), omega_well, rtol=3e-2)
        assert float(jnp.max(jnp.abs(gaps_pzw_50 - gaps_ad_20))) > 2e-2
