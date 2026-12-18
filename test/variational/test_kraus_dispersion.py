"""Verification tests for Kraus & Osborne (arXiv:1205.5113) dispersion & fermionic RPA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import fermions
from gaussianx.models.kraus_dispersion import (
    _bcs_4mode_majorana_G0_h6,
    _four_mode_majorana_tensors,
    hubbard_rpa_path,
    kraus_osborne_k_block_modes,
    verify_tdvp_rpa_equivalence,
)
from gaussianx.models.kraus_hubbard import (
    kraus_hubbard_hamiltonian,
    solve_ghft_ground_state,
)
from gaussianx.observable.fermion_rpa import (
    afm_rpa_woodbury,
    afm_spinwave_mode,
    bcs_rpa_collective_mode,
    bcs_rpa_two_qp_edge,
    bcs_rpa_woodbury,
    critical_beta,
    fermion_majorana_linearized_generator,
    fermion_majorana_tdvp_rhs,
    hubbard_afm_gap_equation,
    hubbard_bcs_gap_equation,
    solve_hubbard_afm,
    solve_hubbard_bcs,
    thermal_gap,
)
from gaussianx.observable.tangent import linearize

jax.config.update("jax_enable_x64", True)


def test_thermal_gap_opens_at_critical_beta_and_reaches_ground_state_gap():
    """The bisected gap vanishes below `critical_beta`, opens above it, and tends to the T=0 Néel gap."""
    u = 4.0
    afm = solve_hubbard_afm((6, 6), u=u)
    eps = afm.eps_k.reshape(-1)
    beta_c = critical_beta(eps, 0.5 * u)
    assert float(thermal_gap(eps, 0.5 * u, 0.999 * beta_c)) == 0.0
    assert float(thermal_gap(eps, 0.5 * u, 1.001 * beta_c)) > 0.0
    np.testing.assert_allclose(thermal_gap(eps, 0.5 * u, 200.0), afm.gap, rtol=1e-10)
    assert np.isinf(critical_beta(jnp.array([1.0, -1.0]), 0.5))


def test_majorana_tdvp_matches_fock_wick_and_fermions_rhs():
    """Verify 1205.5113 Eq. (1)-(3) Majorana TDVP against Fock Wick & fermions.real_time_rhs."""
    U_unit, _, _ = _four_mode_majorana_tensors()
    G0, h6 = _bcs_4mode_majorana_G0_h6(xi_up=-1.7, xi_dn=-1.7, gap=0.8)
    # Stationarity of G0 under h6
    assert np.max(np.abs(h6 @ G0 - G0 @ h6)) < 1.0e-14
    # Pure-state condition G0^2 = -I
    assert np.max(np.abs(G0 @ G0 + np.eye(8))) < 1.0e-14

    # Check Majorana TDVP RHS agrees with Nambu fermions.real_time_rhs on a rotated state
    rng = np.random.default_rng(42)
    A = rng.normal(size=(8, 8))
    A = 0.25 * (A - A.T)
    orth = np.asarray(jax.scipy.linalg.expm(jnp.asarray(A)))
    G_rot = orth @ G0 @ orth.T
    T_zero = h6
    U_zero = np.zeros_like(U_unit)
    rhs_maj = np.asarray(fermion_majorana_tdvp_rhs(jnp.asarray(G_rot), jnp.asarray(T_zero), jnp.asarray(U_zero)))
    # Convert Kraus Majorana (c_j = a^dag + a, c_{j+4} = -i(a^dag - a)) to gaussianx Majorana
    # (a1 = c + c^dag, a2 = i(c^dag - c)): flip the sign of the second block via S = diag(I, -I).
    S_flip = np.diag([1.0] * 4 + [-1.0] * 4)
    G_rot_gx = S_flip @ G_rot @ S_flip
    h6_gx = S_flip @ h6 @ S_flip
    rhs_maj_gx = S_flip @ rhs_maj @ S_flip
    # Convert to gaussianx Nambu Gamma_f = <C C^dag> and h_f (where H = 1/2 C^dag h_f C):
    # With W_m C = a, a = W_m C => i a^T h6_gx a = i C^dag (W_m^dag h6_gx W_m) C,
    # Wait: fermions.nambu_covariance uses Gamma_f = 1/2 I - i/4 W_m^dag Gamma_m W_m
    # so dGamma_f/dt = -i/4 W_m^dag (dGamma_m/dt) W_m, and h_f = 4i * (W_m^dag h6_gx W_m) / 2?
    # Check directly using W_m = [[I, I], [-iI, iI]] (since a1 = c+c^dag, a2 = i(c^dag-c) = -i c + i c^dag):
    eye4 = np.eye(4, dtype=np.complex128)
    W_m = np.block([[eye4, eye4], [-1j * eye4, 1j * eye4]])
    Gamma_f = np.asarray(fermions.nambu_covariance(jnp.asarray(G_rot_gx)))
    # H = i a^T h6_gx a = i C^dag (W_m^dag h6_gx W_m) C = (1/2) C^dag (2i W_m^dag h6_gx W_m) C;
    # in gaussianx fermions.real_time_rhs(Gamma_f, h_f) = -i [h_f, Gamma_f] where H = (1/2) C^dag h_f C?
    # Note: W_m^dag W_m = 2 I, so [2i W_m^dag h6 W_m, -i/4 W_m^dag G W_m] = (1/2) W_m^dag [h6, G] W_m * 2 = W_m^dag [h6, G] W_m!
    # Therefore -i [h_f, Gamma_f] = -i * (1/4) * W_m^dag (4 [h6, G]) W_m -> h_f = 2i W_m^dag h6_gx W_m!
    h_f = 2j * (W_m.conj().T @ h6_gx @ W_m)
    rhs_nambu = np.asarray(fermions.real_time_rhs(jnp.asarray(Gamma_f), jnp.asarray(h_f)))
    rhs_from_maj = -0.25j * (W_m.conj().T @ rhs_maj_gx @ W_m)
    assert np.max(np.abs(rhs_nambu - rhs_from_maj)) < 1.0e-13

    # Check linearized generator factor4=True vs factor4=False scaling is exactly 4x
    gen4, _ = fermion_majorana_linearized_generator(
        jnp.asarray(G0), jnp.asarray(h6), jnp.asarray(0.01 * U_unit), factor4=True
    )
    gen1, _ = fermion_majorana_linearized_generator(
        jnp.asarray(G0), jnp.asarray(h6), jnp.asarray(0.01 * U_unit), factor4=False
    )
    assert np.max(np.abs(np.asarray(gen4) - 4.0 * np.asarray(gen1))) < 1.0e-14


@pytest.mark.slow
@pytest.mark.parametrize("shape", [(2, 2), (2, 3)])
def test_bcs_rpa_matches_exact_tangent_linearize(shape):
    """Exact momentum-space generalized RPA matches dense observable.tangent.linearize."""
    report = verify_tdvp_rpa_equivalence(shape, u=-4.0, mu=1.0)
    assert report["energy_diff"] < 1.0e-12
    assert report["kahler_defect"] < 1.0e-13
    # (2, 2) has Delta=0 (strictly gapped); (2, 3) has Delta>0 (Goldstone nilpotent block ~sqrt(stationarity))
    tol = 1.0e-12 if shape == (2, 2) else 5.0e-5
    assert report["max_freq_diff"] < tol
    if shape == (2, 3):
        assert report["goldstone_det"] < 1.0e-13


def test_bcs_goldstone_sound_mode_on_31x31():
    """Verify exact gapless Anderson-Bogoliubov mode below 2*Delta on 31x31."""
    st = solve_hubbard_bcs((31, 31), u=-4.0, mu=1.0, shifted_interaction=False)
    assert abs(st.n_per_spin - 0.8280) < 1.0e-3
    assert st.gap > 0.85

    # Exact Q=(0,0) Goldstone determinant vanishes identically by BCS gap equation
    K4_0, _ = bcs_rpa_woodbury(st, (0, 0), 0.0)
    assert abs(float(jnp.linalg.det(K4_0[:3, :3]))) < 1.0e-12
    assert np.max(np.abs(np.asarray(K4_0[:3, 3]))) < 1.0e-14
    assert bcs_rpa_collective_mode(st, (0, 0)) == 0.0

    # Small Q = (1, 0) and (2, 0): linear acoustic dispersion omega(Q) = c_s |Q| < 2*Delta
    w1 = bcs_rpa_collective_mode(st, (1, 0))
    w2 = bcs_rpa_collective_mode(st, (2, 0))
    edge1 = bcs_rpa_two_qp_edge(st, (1, 0))
    assert 0.0 < w1 < w2 < edge1
    # Linear sound speed check: w2 / w1 should be close to 2 (within dispersion curvature)
    assert 1.85 < w2 / w1 < 2.05


@pytest.mark.slow
def test_afm_spinwave_matches_tangent_linearize_and_heisenberg_limit():
    """Verify 2x2 SWZ AFM spin-wave RPA against dense linearize on (2, 4) and Heisenberg limit."""
    shape = (2, 4)
    u = 4.0
    mu = -2.0
    H, _ = kraus_hubbard_hamiltonian(shape, u=u, mu=mu, shifted_interaction=False)
    res = solve_ghft_ground_state(H, shape, u=u, tol=1.0e-12, max_steps=1200)
    lin = linearize(H, res.x)
    modes = lin.modes(zero_rtol=1.0e-7)

    eps_ex = np.fft.fft2(np.asarray(H.hopping[0]).reshape(shape)).real - mu
    st_afm = solve_hubbard_afm(shape, u=u, eps_k=eps_ex)

    # Goldstone modes at Q=(0,0) and Q=(1,2)=(pi,pi)
    assert afm_spinwave_mode(st_afm, (0, 0)) == 0.0
    assert afm_spinwave_mode(st_afm, (1, 2)) == 0.0
    K0, _ = afm_rpa_woodbury(st_afm, (0, 0), 0.0)
    assert abs(float(jnp.linalg.det(K0))) < 1.0e-12

    # Nonzero spin-wave mode at Q=(0, 1) matches exact dense tangent linearization
    w_sw = afm_spinwave_mode(st_afm, (0, 1))
    assert abs(w_sw - float(modes.frequencies.real[0])) < 1.0e-7

    # Large-u Heisenberg limit on 24x24: omega_sw(Q) -> 2 J sqrt(1 - gamma_Q^2), J = 4 t^2 / u
    u_big = 20.0
    st_big = solve_hubbard_afm((24, 24), u=u_big)
    J_eff = 4.0 / u_big
    for qx, qy in [(2, 0), (6, 0), (12, 0), (6, 6)]:
        w_rpa = afm_spinwave_mode(st_big, (qx, qy))
        gam = 0.5 * (np.cos(2.0 * np.pi * qx / 24) + np.cos(2.0 * np.pi * qy / 24))
        w_heis = 2.0 * J_eff * np.sqrt(max(1.0 - gam * gam, 0.0))
        assert abs(w_rpa - w_heis) / w_heis < 0.04


@pytest.mark.slow
def test_kraus_osborne_tables_and_channel_classification():
    """Verify 1205.5113 Tables I, II, IV fillings, degeneracies, and channel classification."""
    # Table I fillings on 31x31 (attractive)
    expected_n = {(-4.0, 1.0): 0.828, (-2.0, 2.0): 0.241, (-4.0, 3.0): 0.172}
    for (u, mu), n_exp in expected_n.items():
        res = kraus_osborne_k_block_modes(
            (31, 31), u=u, mu=mu, factor4=False, k_indices=[(15, 0)]
        )
        assert abs(res.n_per_spin - n_exp) < 2.0e-3
        w = res.omegas[15, 0]
        # Exact (1, 2, 3) multiplicity ordering: w1 < w2 = w3 < w4 = w5 = w6
        assert w[0] < w[1] - 1.0e-6
        assert abs(w[1] - w[2]) < 1.0e-10
        assert w[2] < w[3] - 1.0e-6
        assert abs(w[3] - w[4]) < 1.0e-10
        assert abs(w[4] - w[5]) < 1.0e-10
        # Table II channels: w1 carries C & Delta_k0; w2-3 carry Delta_k; w4-6 carry Delta_S & S_z
        assert res.channel_weights["C"][15, 0, 0] > 1.0e-2
        assert res.channel_weights["Delta_k0"][15, 0, 0] > 1.0e-3
        assert np.max(res.channel_weights["Delta_k"][15, 0, 1:3]) > 1.0e-3
        assert np.max(res.channel_weights["Delta_S"][15, 0, 3:6]) > 1.0e-3

    # Table IV reversed (3, 2, 1) ordering for u > 0 (paramagnetic)
    res_pos = kraus_osborne_k_block_modes(
        (31, 31), u=4.0, mu=0.0, factor4=False, k_indices=[(15, 0)]
    )
    wp = res_pos.omegas[15, 0]
    assert abs(wp[0] - wp[1]) < 1.0e-10 and abs(wp[1] - wp[2]) < 1.0e-10
    assert wp[2] < wp[3] - 1.0e-6
    assert abs(wp[3] - wp[4]) < 1.0e-10
    assert wp[4] < wp[5] - 1.0e-6

    # Nonzero spin imbalance lifts 4 flat spin-flip branches (Table IV w_{7-10})
    res_mz = kraus_osborne_k_block_modes(
        (31, 31), u=4.0, mu=-4.0, factor4=False, m_z=0.04, k_indices=[(0, 0), (15, 0)]
    )
    assert res_mz.omegas.shape[-1] == 10
    # Lowest 4 branches are the flat spin-flip modes with omega ~ u*|m_z|/2 = 0.08
    flat_0 = res_mz.omegas[0, 0, :4]
    flat_pi = res_mz.omegas[15, 0, :4]
    assert np.max(np.abs(flat_0 - flat_pi)) < 1.0e-3
    assert np.all(np.abs(flat_0 - 0.08) < 1.0e-2)

    # Smoke test high-level BZ path helper for both BCS and AFM
    p_bcs = hubbard_rpa_path((16, 16), u=-4.0, mu=1.0, omegas_grid=np.linspace(0.1, 4.0, 20))
    assert p_bcs.omega_collective[0] == 0.0
    assert p_bcs.spectral_phase.shape == (len(p_bcs.q_indices), 20)
    p_afm = hubbard_rpa_path((16, 16), u=4.0, mu=-2.0, phase="afm", omegas_grid=np.linspace(0.1, 4.0, 20))
    assert p_afm.omega_collective[0] == 0.0
    assert p_afm.omega_collective[16] == 0.0  # M = (pi, pi)


def test_hubbard_gap_equations_zero_and_finite_temperature():
    """Check the shared BCS and Néel gap solvers against their defining equations."""
    eps = np.asarray(solve_hubbard_afm((6, 6), u=4.0).eps_k).ravel()

    # Zero temperature reproduces the fixed points used by solve_hubbard_bcs / solve_hubbard_afm.
    st = solve_hubbard_bcs((6, 6), u=-4.0, mu=1.0)
    n_s, gap, ok = hubbard_bcs_gap_equation(eps, u=-4.0, mu=1.0, gap0=1.2)
    assert ok and n_s == st.n_per_spin and gap == st.gap
    gap_af, ok_af = hubbard_afm_gap_equation(eps, u=4.0, gap0=2.0)
    assert ok_af and gap_af == solve_hubbard_afm((6, 6), u=4.0).gap

    # Finite temperature: residuals of the thermal equations, and a smaller gap than at T = 0.
    beta = 3.0
    n_t, gap_t, ok_t = hubbard_bcs_gap_equation(eps, u=-4.0, mu=1.0, gap0=0.8, beta=beta)
    xi = eps + 1.0 - 4.0 * n_t
    E = np.sqrt(xi * xi + gap_t * gap_t)
    th = np.tanh(0.5 * beta * E)
    assert ok_t and 0.0 < gap_t < gap
    assert abs(0.5 * np.mean(1.0 - xi / E * th) - n_t) < 1.0e-12
    assert abs(2.0 * np.mean(th / E) - 1.0) < 1.0e-11
    gap_at, ok_at = hubbard_afm_gap_equation(eps, u=4.0, gap0=2.0, beta=beta)
    E_af = np.sqrt(eps * eps + gap_at * gap_at)
    assert ok_at and 0.0 < gap_at < gap_af
    assert abs(2.0 * np.mean(np.tanh(0.5 * beta * E_af) / E_af) - 1.0) < 1.0e-11

    # A zero gap seed stays normal; an exhausted budget is reported as not converged.
    assert hubbard_bcs_gap_equation(eps, u=-4.0, mu=1.0, gap0=0.0)[1] == 0.0
    assert not hubbard_bcs_gap_equation(eps, u=-4.0, mu=1.0, gap0=1.2, max_iter=5)[2]
    assert not hubbard_afm_gap_equation(eps, u=4.0, gap0=2.0, max_iter=5)[1]
