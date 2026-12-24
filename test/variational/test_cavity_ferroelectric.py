"""Unit tests for `gaussianx.models.cavity_ferroelectric` (Ashida et al., PRX 10, 041027, 2020)."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models import cavity_ferroelectric as cf


def test_bulk_decoupling_limit_g_zero():
    """Exact g -> 0 decoupling recovers bare photon ck and bare phonon omega_0(k) to < 1e-13."""
    with jax.enable_x64():
        params = cf.ashida_default_params(r=2.25, g=0.0, c=1.3, c_s=0.15)
        k = jnp.array([0.0, 0.25, 1.0, 1.5, 3.0, 10.0])
        disp = cf.bulk_polariton_dispersion(params, k)

        w_photon = params.c * k
        w_phonon = jnp.sqrt(params.r + (params.c_s * k) ** 2)
        np.testing.assert_allclose(disp.lower, jnp.minimum(w_photon, w_phonon), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(disp.upper, jnp.maximum(w_photon, w_phonon), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(disp.longitudinal, w_phonon, atol=1e-13, rtol=1e-13)

        # At k = 1.5 the uncoupled branches cross, and only the phonon depends on r.
        def frequency_sum(r):
            crossing = cf.bulk_polariton_dispersion(copy.replace(params, r=r, c=1.0, c_s=0.0), 1.5)
            return crossing.lower + crossing.upper

        np.testing.assert_allclose(jax.grad(frequency_sum)(2.25), 1.0 / 3.0, rtol=1e-13)


def test_cavity_polariton_bands_degeneracy_asymptotes_and_roton():
    """Verify Fig. 6 band roots, q=0 TM-TE degeneracy, q->inf surface asymptote, and Fig. 12 roton."""
    with jax.enable_x64():
        params = cf.ashida_default_params(r=1.0, g=3.5, omega_p=5.0)
        q_grid = jnp.array([0.01, 0.1, 3.0, 7.0])
        bands = cf.cavity_band_structure(params, q_grid, L_cavity=1.0, n_res_per_parity=3)

        # Every returned root satisfies the exact Maxwell residual to < 1e-11
        for idx, q in enumerate(q_grid):
            r_rtm0 = cf.cavity_dispersion_residual(
                bands.rtm_even[0, idx], q, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=1
            )
            r_ss = cf.cavity_dispersion_residual(
                bands.ss[idx], q, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=1
            )
            r_as1 = cf.cavity_dispersion_residual(
                bands.as1[idx], q, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=-1
            )
            r_as2 = cf.cavity_dispersion_residual(
                bands.as2[idx], q, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=-1
            )
            r_te0 = cf.cavity_dispersion_residual(
                bands.te0[idx], q, 1.0, 1.0, 3.5, 5.0, pol="TE", parity=1
            )
            r_te1 = cf.cavity_dispersion_residual(
                bands.te1[idx], q, 1.0, 1.0, 3.5, 5.0, pol="TE", parity=-1
            )
            assert max(abs(float(x)) for x in (r_rtm0, r_ss, r_as1, r_as2, r_te0, r_te1)) < 1e-11

        # Exact q -> 0 rotational degeneracy between TM and TE (same parity)
        disp_tm0 = cf.cavity_polariton_dispersion(params, jnp.array([1e-5]), n_z=0, L_cavity=1.0, pol="TM")
        disp_te0 = cf.cavity_polariton_dispersion(params, jnp.array([1e-5]), n_z=0, L_cavity=1.0, pol="TE")
        np.testing.assert_allclose(disp_tm0.lower, disp_te0.lower, atol=1e-9)
        np.testing.assert_allclose(disp_tm0.upper, disp_te0.upper, atol=1e-9)

        # High-q surface polariton asymptote eps_p(w_inf) + xi(w_inf) = 0
        # 2 w^4 - (2 Omega^2 + wp^2 + g^2) w^2 + wp^2 Omega^2 = 0
        b_coef = 2.0 + 25.0 + 3.5**2
        w_inf_lo = np.sqrt((b_coef - np.sqrt(b_coef**2 - 8.0 * 25.0)) / 4.0)
        w_inf_hi = np.sqrt((b_coef + np.sqrt(b_coef**2 - 8.0 * 25.0)) / 4.0)
        disp_hi_q = cf.cavity_polariton_dispersion(params, jnp.array([200.0]), n_z=0, L_cavity=1.0, pol="TM")
        np.testing.assert_allclose(float(disp_hi_q.lower[0]), w_inf_lo, atol=2e-4)
        np.testing.assert_allclose(float(disp_hi_q.upper[0]), w_inf_hi, atol=2e-4)

        # At q = 0 the RTM_0 root satisfies Eq. (40) of the paper, cot(kappa d/2) = sqrt(xi/|eps_p|),
        # with kappa = sqrt(xi) omega / c from Eq. (41). This does not use the library residual.
        w0 = float(cf.cavity_polariton_dispersion(params, jnp.array([0.0]), n_z=0, L_cavity=1.0).lower[0])
        xi0 = 1.0 + 3.5**2 / (1.0 - w0**2)
        np.testing.assert_allclose(
            1.0 / np.tan(0.5 * np.sqrt(xi0) * w0), np.sqrt(xi0 / (25.0 / w0**2 - 1.0)), rtol=1e-10
        )

        # TM_2 approaches the metal light line sqrt(omega_p^2 + c^2 q^2) from below as q -> 0
        q_small = jnp.array([0.02, 0.05, 0.5])
        tm2 = cf.cavity_band_structure(params, q_small, L_cavity=1.0, n_res_per_parity=1).tm2
        gap = np.sqrt(25.0 + np.asarray(q_small) ** 2) - np.asarray(tm2)
        assert np.all(gap > 0.0) and np.all(np.diff(gap) > 0.0) and gap[0] < 1e-9

        # Fig. 12 roton minimum at low plasma frequency omega_p = 2, g = 0.5
        p_roton = cf.ashida_default_params(r=1.0, g=0.5, omega_p=2.0)
        qs_r = jnp.linspace(0.05, 4.0, 40)
        w_r = cf.cavity_polariton_dispersion(p_roton, qs_r, n_z=0, L_cavity=1.0, pol="TM").lower
        imin = int(jnp.argmin(w_r))
        assert 0 < imin < len(qs_r) - 1
        assert float(w_r[imin]) < float(w_r[0]) - 2e-3


@pytest.mark.parametrize("q", [0.4, 3.0])
@pytest.mark.parametrize(
    "settings",
    [
        dict(r=1.0, g=3.5, omega_p=5.0),
        dict(r=0.7, g=2.0, omega_p=5.0, c=1.3, c_s=0.3, eps_inf=2.5),
        dict(r=4.0, g=1.0, omega_p=1.5),
    ],
    ids=["paper", "dispersive phonon", "plasma frequency below the phonon"],
)
def test_guided_modes_are_all_roots_of_the_matching_conditions(settings, q):
    """A scan of the matching conditions along both bulk branches finds the modes of each sector and no others."""
    params, d = cf.ashida_default_params(**settings), 0.8
    bands = cf.cavity_band_structure(params, jnp.array([q]), L_cavity=d, n_res_per_parity=2)
    kappa2 = np.concatenate([-(np.linspace(q, 0.0, 20_001)[1:-1] ** 2), np.linspace(0.0, 4 * np.pi / d, 200_001)[1:] ** 2])
    kappa, K = np.sqrt(kappa2 + 0j), q**2 + kappa2
    cos, sin = np.cos(0.5 * kappa * d), np.sin(0.5 * kappa * d)
    bulk = cf.bulk_polariton_dispersion(params, np.sqrt(K))

    # Polarization, parity and bulk branch of a sector, its modes, and the bound of kappa d / pi below the next mode.
    for pol, parity, branch, bound, modes in (
        ("TM", 1, "lower", 3, bands.rtm_even),
        ("TM", -1, "lower", 4, (bands.as1, *bands.rtm_odd)),
        ("TM", 1, "upper", 3, (bands.ss, bands.tm2)),
        ("TM", -1, "upper", 2, (bands.as2, bands.tm1)),
        ("TE", 1, "lower", 4, bands.rte_even),
        ("TE", -1, "lower", 4, bands.rte_odd),
        ("TE", 1, "upper", 2, (bands.te0,)),
        ("TE", -1, "upper", 3, (bands.te1,)),
    ):
        omega = np.asarray(getattr(bulk, branch))
        metal, slab = (1 - (params.omega_p / omega) ** 2, params.c**2 * K / omega**2) if pol == "TM" else (1.0, 1.0)
        nu2 = q**2 - (omega**2 - params.omega_p**2) / params.c**2
        nu = np.sqrt(np.maximum(nu2, 0.0))
        if (parity == 1) == (pol == "TM"):
            condition = metal * cos + slab * nu * sin / kappa
        else:
            condition = metal * kappa * sin - slab * nu * cos
        guided = (nu2 > 0) & (kappa2 < (bound * np.pi / d) ** 2)
        crossing = np.flatnonzero(guided[1:] & (np.diff(np.sign(np.real(condition))) != 0))
        found = np.sort(np.ravel(modes))
        np.testing.assert_allclose(found[np.isfinite(found)], omega[crossing], rtol=1e-3)


def test_mode_profile_normalization_and_boundary_continuity():
    """Table II TM/TE spatial profiles satisfy L^2 normalization = 1 and Maxwell continuity."""
    with jax.enable_x64():
        params = cf.ashida_default_params(r=1.0, g=3.5, omega_p=5.0)
        for q_val in (0.1, 7.0):
            disp = cf.cavity_polariton_dispersion(params, jnp.array([q_val]), n_z=0, L_cavity=1.0, pol="TM")
            w_rtm0 = float(disp.lower[0])
            # Check L^2 norm via fine trapezoid integral on [-8, 8], without a point on the faces z = +-0.5,
            # where the profile jumps and rounding decides which side a point belongs to.
            z = jnp.linspace(-8.0, 8.0, 8017)
            ux, iuz = cf.cavity_mode_profile(z, w_rtm0, q_val, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=1)
            norm = float(jnp.trapezoid(ux**2 + iuz**2, z))
            np.testing.assert_allclose(norm, 1.0, atol=1e-4)

            # Check continuity of E_x and D_z = eps * E_z across z = +d/2 = 0.5
            eps_z = 1e-9
            ux_l, iuz_l = cf.cavity_mode_profile(
                jnp.array([0.5 - eps_z]), w_rtm0, q_val, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=1
            )
            ux_r, iuz_r = cf.cavity_mode_profile(
                jnp.array([0.5 + eps_z]), w_rtm0, q_val, 1.0, 1.0, 3.5, 5.0, pol="TM", parity=1
            )
            ep = 1.0 - (5.0 / w_rtm0) ** 2
            xi = 1.0 + 3.5**2 / (1.0 - w_rtm0**2)
            np.testing.assert_allclose(float(ux_l[0]), float(ux_r[0]), atol=1e-7)
            np.testing.assert_allclose(float(xi * iuz_l[0]), float(ep * iuz_r[0]), rtol=1e-7, atol=1e-6)

        # Modes with many nodes in the slab.
        z = jnp.linspace(-4.0, 4.0, 80017)
        for pol, n in (("TM", 60), ("TM", 61), ("TE", 60), ("TE", 61)):
            omega = cf.cavity_polariton_dispersion(params, 1.0, n_z=n, L_cavity=1.0, pol=pol).lower[0]
            profile = cf.cavity_mode_profile(z, omega, 1.0, 1.0, 1.0, 3.5, 5.0, pol=pol, parity=1 - 2 * (n % 2))
            np.testing.assert_allclose(jnp.trapezoid(sum(u**2 for u in profile), z), 1.0, atol=1e-4)


def test_cavity_loss_self_energy_and_diverging_lifetime():
    """Drude cavity loss Eq. (D1) solves to < 1e-12 and satisfies Im(omega) -> 0 as Omega -> 0."""
    with jax.enable_x64():
        params = cf.ashida_default_params(r=1.0, g=3.5, omega_p=5.0)
        res0 = cf.cavity_loss_self_energy(params, omega_bare=1.0, gamma=0.0, L_cavity=1.0)
        assert float(res0.residual) < 1e-12
        np.testing.assert_allclose(float(jnp.real(res0.omega)), float(res0.omega_lossless), atol=1e-12)
        np.testing.assert_allclose(float(jnp.imag(res0.omega)), 0.0, atol=1e-12)

        res1 = cf.cavity_loss_self_energy(params, omega_bare=1.0, gamma=1.0, L_cavity=1.0)
        res_soft = cf.cavity_loss_self_energy(params, omega_bare=0.01, gamma=1.0, L_cavity=1.0)
        assert float(res1.residual) < 1e-12 and float(res_soft.residual) < 1e-12
        assert float(jnp.imag(res1.omega)) < -0.05
        # Diverging lifetime near the ferroelectric transition (Omega -> 0)
        assert abs(float(jnp.imag(res_soft.omega))) < 2e-3
        assert abs(float(jnp.imag(res_soft.omega))) < 0.02 * abs(float(jnp.imag(res1.omega)))


def test_cavity_converges_to_3d_bulk_as_L_to_infinity():
    """Cavity fluctuation sum converges to exact 3D bulk integral to < 1e-4 as L_cavity -> inf."""
    with jax.enable_x64():
        for norm_mode in ("l2", "drude"):
            params = cf.ashida_default_params(r=-4.0, U=1.5, c_s=0.08, norm_mode=norm_mode, n_q=48, n_k_bulk=160)
            sig_bulk = float(cf.fluctuation_variance(params, r_eff=2.0, T=1.0, L_cavity=None))
            sig_L10 = float(cf.fluctuation_variance(params, r_eff=2.0, T=1.0, L_cavity=10.0))
            sig_L100 = float(cf.fluctuation_variance(params, r_eff=2.0, T=1.0, L_cavity=1e4))
            rel_err_large = abs(sig_L100 - sig_bulk) / sig_bulk
            assert rel_err_large < 1e-4, f"norm_mode={norm_mode}: rel_err={rel_err_large:.2e}"
            # Monotonic approach from below as L grows
            assert sig_L10 < sig_L100 or abs(sig_L10 - sig_bulk) / sig_bulk < 1e-3


def test_variational_free_energy_stationarity_against_jax_grad():
    """Variational stationarity dF/d(omega_eff) = 0 and dF/dP0 = 0 verified via jax.grad to < 1e-10."""
    with jax.enable_x64():
        # 1. Paraelectric (P0 = 0) & Ferroelectric (P0 > 0) in uniaxial Wick mode (both bulk & cavity)
        p_pe = cf.ashida_default_params(r=-1.0, U=1.5, c_s=0.08, wick_mode="uniaxial", n_q=20, n_k_bulk=96)
        p_fe = cf.ashida_default_params(r=-18.0, U=1.5, c_s=0.08, wick_mode="uniaxial", n_q=20, n_k_bulk=96)

        for params, L_cav, expect_fe in [
            (p_pe, None, False),
            (p_pe, 1.0, False),
            (p_fe, None, True),
            (p_fe, 1.0, True),
        ]:
            st = cf.solve_ferroelectric_self_consistent(params, T=1.0, L_cavity=L_cav)
            assert bool(st.is_ferroelectric) is expect_fe
            if expect_fe:
                assert float(st.P0) > 0.1
                assert float(st.free_energy_fe) < float(st.free_energy_pe)
            else:
                assert float(st.P0) == 0.0

            # Independent jax.grad check with respect to (omega_eff, P0)
            def fv_of_omega(w_eff, p0):
                return cf.variational_free_energy(params, w_eff * w_eff, p0, T=1.0, L_cavity=L_cav)

            g_w, g_p0 = jax.grad(fv_of_omega, argnums=(0, 1))(st.omega_eff, st.P0)
            assert abs(float(g_w)) < 1e-10, f"dF/dw_eff={float(g_w):.3e}"
            assert abs(float(g_p0)) < 1e-10, f"dF/dP0={float(g_p0):.3e}"
            assert float(st.residual) < 1e-10

        # 2. Spherical Wick mode (PE branch in the slab)
        p_sph = cf.ashida_default_params(r=-1.0, U=1.5, c_s=0.08, wick_mode="spherical", n_q=20, n_k_bulk=96)
        st_sph = cf.solve_ferroelectric_self_consistent(p_sph, T=1.0, L_cavity=1.0)
        assert not bool(st_sph.is_ferroelectric)
        assert float(st_sph.residual) < 1e-10


def test_thin_slab_raises_critical_temperature_and_order():
    """In the standing-wave estimate, a thinner slab and a higher mirror plasma frequency raise T_c."""
    # The bulk is close to its quantum critical point, so its T_c is low.
    params = cf.ashida_default_params(
        r=-6.0, g=3.5, omega_p=5.0, U=1.5, c_s=0.06, norm_mode="drude", wick_mode="spherical", n_q=20, n_k_bulk=96
    )

    @jax.jit
    def critical_temperature(L_cavity, omega_p):
        p = copy.replace(params, omega_p=omega_p)
        return cf.find_critical_temperature(p, L_cavity=L_cavity, T_min=1e-3, T_max=20.0).T_c

    @jax.jit
    def solve(T, L_cavity):
        state = cf.solve_ferroelectric_self_consistent(params, T=T, L_cavity=L_cavity)
        return state.is_ferroelectric, state.P0

    bulk, thick, thin = (critical_temperature(L, 5.0) for L in (None, 3.0, 1.0))
    assert thin > thick > bulk > 0.0
    assert critical_temperature(1.0, 15.0) > thin

    # Between the two critical temperatures the bulk is paraelectric and the thin slab ferroelectric.
    T = 0.5 * (bulk + thin)
    ordered, P0 = solve(T, None)
    assert not ordered and P0 == 0.0
    ordered, P0 = solve(T, 1.0)
    assert ordered and P0 > 0.0


@pytest.mark.parametrize("L_cavity", [None, 1.0])
def test_free_energy_derivatives_in_the_parameters(L_cavity):
    """dF/dr = M (P0^2 + sigma^2) / 2 at fixed variational parameters, and dF/dT agrees with a difference quotient."""
    params = cf.ashida_default_params(r=-2.0, g=3.5, omega_p=5.0, U=1.5, c_s=0.06, n_k_bulk=96)

    def free_energy(params, T):
        return cf.variational_free_energy(params, r_eff=1.5, P0=0.2, T=T, L_cavity=L_cavity)

    slope, entropy = jax.grad(free_energy, argnums=(0, 1))(params, 1.0)
    sigma2 = cf.fluctuation_variance(params, 1.5, 1.0, L_cavity)
    np.testing.assert_allclose(slope.r, 0.5 * params.mass * (0.2**2 + sigma2), rtol=1e-12)
    difference = (free_energy(params, 1.0 + 1e-4) - free_energy(params, 1.0 - 1e-4)) / 2e-4
    np.testing.assert_allclose(entropy, difference, rtol=1e-7)


def test_te_profiles_are_smooth_across_the_interfaces():
    """TE modes solve u'' = -kappa^2 u with u and u' continuous at z = d/2.

    The printed Eqs. (C36) and (C37) of arXiv:2003.13695v3 invert nu/kappa. Their
    roots give a kink in u_y at the interface, which the last assertion excludes.
    """
    with jax.enable_x64():
        params = cf.ashida_default_params(r=1.0, g=3.5, omega_p=5.0)
        q = 0.7
        bands = cf.cavity_band_structure(params, jnp.array([q]), L_cavity=1.0, n_res_per_parity=2)
        for omega, parity in (
            (bands.rte_even[0, 0], 1),
            (bands.rte_odd[1, 0], -1),
            (bands.te0[0], 1),
            (bands.te1[0], -1),
        ):
            def uy(z):
                return cf.cavity_mode_profile(z, omega, q, 1.0, 1.0, 3.5, 5.0, pol="TE", parity=parity)[0]

            slope = jax.grad(uy)
            inside, outside = jnp.asarray(0.5 - 1e-9), jnp.asarray(0.5 + 1e-9)
            scale = float(jnp.abs(slope(inside))) + float(jnp.abs(uy(inside)))
            np.testing.assert_allclose(float(uy(inside)), float(uy(outside)), atol=1e-7 * scale)
            np.testing.assert_allclose(float(slope(inside)), float(slope(outside)), atol=1e-6 * scale)

            # Inside: Helmholtz equation with kappa^2 = xi omega^2 - q^2. Outside: decay rate nu.
            xi = 1.0 + 3.5**2 / (1.0 - float(omega) ** 2)
            kappa2 = xi * float(omega) ** 2 - q**2
            z_in = jnp.asarray(0.21)
            np.testing.assert_allclose(
                float(jax.grad(slope)(z_in)), -kappa2 * float(uy(z_in)), rtol=1e-9, atol=1e-12
            )
            nu = np.sqrt(q**2 - float(omega) ** 2 + 25.0)
            z_out = jnp.asarray(0.9)
            np.testing.assert_allclose(float(slope(z_out)), -nu * float(uy(z_out)), rtol=1e-9)

            # The printed condition, kappa cos = -nu sin (P = +) or kappa sin = nu cos (P = -), fails.
            kappa, th = np.sqrt(kappa2), 0.5 * np.sqrt(kappa2)
            printed = kappa * np.cos(th) + nu * np.sin(th) if parity == 1 else kappa * np.sin(th) - nu * np.cos(th)
            assert abs(printed) > 1e-2 * (kappa + nu)
