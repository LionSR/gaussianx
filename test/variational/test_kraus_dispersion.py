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
    _channel_projections,
    hubbard_rpa_path,
    kraus_osborne_k_block_modes,
    tdvp_rpa_spectra,
)
from gaussianx.models.kraus_hubbard import (
    exact_homogeneous_ghft_2d,
    kraus_hubbard_hamiltonian,
    solve_ghft_ground_state,
)
from gaussianx.observable.fermion_rpa import (
    afm_rpa_woodbury,
    afm_spinwave_mode,
    bcs_rpa_collective_mode,
    bcs_rpa_sector_spectrum,
    bcs_rpa_two_qp_edge,
    bcs_rpa_woodbury,
    fermion_majorana_linearized_generator,
    fermion_majorana_tdvp_rhs,
    solve_hubbard_afm,
    solve_hubbard_bcs,
)
from gaussianx.observable.mean_field import bcs_at_filling, bcs_at_potential, critical_beta, thermal_gap
from gaussianx.observable.tangent import linearize

@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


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
def test_bcs_rpa_matches_exact_tangent_linearize():
    """Momentum-space RPA frequencies of a paired 2x3 cluster equal those of the dense linearized flow."""
    tangent, rpa, report = tdvp_rpa_spectra((2, 3), u=-4.0, mu=1.0)
    assert tangent.shape == rpa.shape == (66,)
    np.testing.assert_allclose(tangent, rpa, rtol=0, atol=5e-5)
    assert report["max_freq_diff"] == np.max(abs(tangent - rpa))
    assert report["energy_diff"] < 1.0e-12
    assert report["kahler_defect"] < 1.0e-13
    # The Goldstone mode is a nilpotent block, so its frequency is as small as the square root of the residual.
    assert report["max_freq_diff"] < 5.0e-5
    assert report["goldstone_det"] < 1.0e-13


@pytest.mark.parametrize(("u", "mu"), [(-4.0, 1.0), (-2.0, 2.0), (-4.0, 3.0)])
def test_bcs_pairing_identity_requires_purity(u, mu):
    """Contracting a pure covariance by one half leaves a defect of 3/16."""
    st = solve_hubbard_bcs((31, 31), u=u, mu=mu, shifted_interaction=False)
    n = np.asarray(st.v_k) ** 2
    f = st.gap / (2 * np.asarray(st.E_k))
    np.testing.assert_allclose(n * (1 - n), abs(f) ** 2, rtol=0, atol=1e-13)
    # Both ordered spin pairs at equal sites already contribute this much.
    onsite = (st.gap / u) ** 2 / n.mean()
    full = np.mean(abs(f) ** 2) / n.mean()
    np.testing.assert_allclose(onsite, abs(np.fft.ifft2(f)[0, 0]) ** 2 / n.mean(), rtol=0, atol=1e-13)
    assert onsite <= full <= 1 - n.mean()
    # Dropping one spin order even from the full sum violates this bound
    # at both strong-coupling points. The weaker bound at u = -2 misses it.
    one_order = np.sum(abs(np.fft.ifft2(f)) ** 2) / (2 * n.mean())
    assert (one_order < onsite) == (u == -4)
    mixed = (n + 0.5) / 2
    defect = mixed * (1 - mixed) - abs(f / 2) ** 2
    np.testing.assert_allclose(defect, 3 / 16, rtol=0, atol=1e-13)


def test_afm_response_changes_when_only_one_side_counts_the_short_bond_twice():
    """The length-two direction has a single distinct nearest neighbor."""
    shape = (2, 4)
    H, _ = kraus_hubbard_hamiltonian(shape, u=4.0, mu=-2.0, shifted_interaction=False)
    eps = np.fft.fft2(np.asarray(H.hopping[0]).reshape(shape)).real + 2.0
    single = solve_hubbard_afm(shape, u=4.0, eps_k=eps)
    double = solve_hubbard_afm(shape, u=4.0)
    q = (0, 1)
    w = afm_spinwave_mode(single, q)
    matched, _ = afm_rpa_woodbury(single, q, w)
    changed, _ = afm_rpa_woodbury(double, q, w)
    assert abs(float(jnp.linalg.det(matched))) < 1e-9
    assert abs(float(jnp.linalg.det(changed))) > 0.05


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


def test_afm_spinwave_matches_tangent_linearize():
    """The Neel state of a plaquette has Goldstone modes at (0, 0) and (pi, pi) and the dense spin-wave frequency."""
    shape = (2, 2)
    u = 4.0
    mu = -2.0
    H, _ = kraus_hubbard_hamiltonian(shape, u=u, mu=mu, shifted_interaction=False)
    res = solve_ghft_ground_state(H, shape, u=u, tol=1.0e-12, max_steps=1200)
    lin = linearize(H, res.value)
    modes = lin.modes(zero_rtol=1.0e-7)

    eps_ex = np.fft.fft2(np.asarray(H.hopping[0]).reshape(shape)).real - mu
    st_afm = solve_hubbard_afm(shape, u=u, eps_k=eps_ex)

    assert afm_spinwave_mode(st_afm, (0, 0)) == 0.0
    assert afm_spinwave_mode(st_afm, (1, 1)) == 0.0
    K0, _ = afm_rpa_woodbury(st_afm, (0, 0), 0.0)
    assert abs(float(jnp.linalg.det(K0))) < 1.0e-12

    w_sw = afm_spinwave_mode(st_afm, (0, 1))
    assert w_sw > 0.5
    assert np.min(np.abs(modes.frequencies.real - w_sw)) < 1.0e-7


def test_afm_spinwave_reaches_the_heisenberg_limit():
    """For large u the dispersion is 2 J sqrt(1 - gamma_Q^2) with J = 4 t^2 / u."""
    u_big = 20.0
    st_big = solve_hubbard_afm((24, 24), u=u_big)
    J_eff = 4.0 / u_big
    for qx, qy in [(2, 0), (6, 6)]:
        w_rpa = afm_spinwave_mode(st_big, (qx, qy))
        gam = 0.5 * (np.cos(2.0 * np.pi * qx / 24) + np.cos(2.0 * np.pi * qy / 24))
        w_heis = 2.0 * J_eff * np.sqrt(max(1.0 - gam * gam, 0.0))
        assert abs(w_rpa - w_heis) / w_heis < 0.04


def test_spin_split_reference_and_order_of_contracted_indices():
    """Compare the batched generator with the derivative of the nonlinear Wick equation."""
    shape = (7, 7)
    u, mu = 4.0, -3.0
    eps = np.asarray(solve_hubbard_bcs(shape, u=u, mu=mu).eps_k)
    occ = np.stack([eps < a for a in (0.25, 1.75)])
    n_dn, n_up = occ.mean(axis=(1, 2))
    assert n_dn < n_up
    sample = [(1, 1), (2, 1), (3, 2)]
    result = kraus_osborne_k_block_modes(
        shape, u=u, mu=mu, spin_occupations=occ, k_indices=sample, factor4=True
    )
    assert result.n_per_spin == pytest.approx((n_dn + n_up) / 2)
    U, _, pairs = _four_mode_majorana_tensors()
    U = U * (u / eps.size)
    i, j = np.asarray(pairs).T
    X = np.zeros((28, 8, 8))
    X[np.arange(28), i, j] = 1
    X -= X.swapaxes(1, 2)
    for k in sample:
        e = eps[k] + mu
        G, h = _bcs_4mode_majorana_G0_h6(e + u * n_dn, e + u * n_up, 0, (occ[1][k], occ[0][k]))
        T = h + 6 * np.einsum("ijab,ab->ij", U, G)
        _, derivative = jax.linearize(lambda A: fermion_majorana_tdvp_rhs(A, T, U), jnp.asarray(G))
        D = np.asarray(jax.vmap(derivative)(jnp.asarray(X)))[:, i, j]
        w = np.linalg.eigvals(D).imag
        np.testing.assert_allclose(result.omegas[k], np.sort(w[w > 1e-9]), atol=2e-13)
    reverse = kraus_osborne_k_block_modes(
        shape, u=u, mu=mu, spin_occupations=occ, k_indices=sample, response_u=-u, factor4=True
    )
    assert np.max(np.abs(reverse.omegas - result.omegas)) > 1e-3
    with pytest.raises(ValueError, match="Expected finite"):
        kraus_osborne_k_block_modes(shape, u=u, mu=mu, spin_occupations=occ + 1.)
    with pytest.raises(ValueError, match="single normal"):
        kraus_osborne_k_block_modes(shape, u=u, mu=mu, spin_occupations=occ, non_sc_t_sea=True)


def test_frequency_space_projections_are_basis_independent():
    rng = np.random.default_rng(42)
    modes = rng.normal(size=(2, 28, 6)) + 1j * rng.normal(size=(2, 28, 6))
    obs = rng.normal(size=(2, 28)) + 1j * rng.normal(size=(2, 28))
    omega = np.array([[1.0, 1.0, 2.0, 3.0, 3.0, 3.0]] * 2)
    strength = _channel_projections(modes, omega, obs)
    for region in [slice(0, 2), slice(2, 3), slice(3, 6)]:
        V = modes[:, :, region]
        Q, _ = np.linalg.qr(np.concatenate([V, V.conj()], axis=2))
        target = np.linalg.norm(obs @ Q, axis=-1, keepdims=True)
        np.testing.assert_allclose(strength[:, :, region], np.broadcast_to(target, strength[:, :, region].shape))
        V[:] = V @ (rng.normal(size=(V.shape[-1], V.shape[-1])) + 1j * np.eye(V.shape[-1]))
    np.testing.assert_allclose(_channel_projections(modes, omega, obs), strength, atol=1e-12)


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


@pytest.mark.parametrize("mu,rank", [(0, 274), (-3, 593), (-4, 681)])
def test_partial_shell_occupations_and_purity_constraint(mu, rank):
    """The rank minimizing the discrete energy must also enter the covariance."""
    shape = 31, 31
    state = solve_hubbard_bcs(shape, u=4., mu=mu)
    eps = np.asarray(state.eps_k)
    n = np.asarray(state.v_k)**2
    assert n.sum() == rank
    np.testing.assert_array_equal(n, n**2)
    assert np.max(eps[n == 1]) < np.min(eps[n == 0]) + 1e-12
    e = 2*np.mean((eps+mu)*n) + 4*np.mean(n)**2
    np.testing.assert_allclose(e, state.energy_per_site, atol=1e-13, rtol=0)
    down = np.roll(n[::-1, ::-1], (1, 1), axis=(0, 1))
    occ = np.stack([down, n])
    pts = [(i, 1) for i in range(1, 31)] + [(1, 2)] + list(zip(*np.nonzero(down != n)))
    kw = dict(shape=shape, u=4., mu=mu, k_indices=pts)
    ref = kraus_osborne_k_block_modes(**kw)
    explicit = kraus_osborne_k_block_modes(**kw, spin_occupations=occ)
    np.testing.assert_allclose(ref.omegas, explicit.omegas, atol=5e-14)
    if mu != 0:
        b = eps + mu + 2
        split = np.stack([b < 0, b < .02])
        for response in (-4., 4.):
            spec = kraus_osborne_k_block_modes(**kw, spin_occupations=split, response_u=response)
            i, j = np.asarray(pts[:31]).T
            np.testing.assert_allclose(spec.tangent_defect[i, j, :4], 2., atol=2e-13, rtol=0)
            np.testing.assert_allclose(spec.tangent_defect[i, j, 4:], 0., atol=2e-13, rtol=0)


def test_response_of_discrete_spin_balanced_determinant():
    r"""A hole on the last occupied level can have negative Hartree energy."""
    eps = np.array([-1.0, 1.0])
    state = solve_hubbard_bcs((2,), u=3.0, mu=0.0, eps_k=eps)
    np.testing.assert_array_equal(state.v_k**2, [1.0, 0.0])
    np.testing.assert_array_equal(state.xi_k, [0.5, 2.5])
    np.testing.assert_array_equal(state.E_k, [-0.5, 2.5])
    assert bcs_rpa_two_qp_edge(state, (0,)) == -1.0
    assert np.isnan(bcs_rpa_collective_mode(state, (0,)))
    # At zero frequency the bare amplitude response is (1/(-1) + 1/5)/2.
    _, bubble = bcs_rpa_woodbury(state, (0,), 0.0)
    assert bubble[0, 0] == pytest.approx(-0.4)
    # Opposite pair sectors have the roots of w² + 6w - 1 and its reflection.
    modes, _ = bcs_rpa_sector_spectrum(state, (0,))
    np.testing.assert_allclose(modes, np.sqrt(10) + np.array([-3.0, 3.0]), atol=1e-13)
    # Particle-hole conjugation gives an empty level with negative energy.
    conjugate = solve_hubbard_bcs((2,), u=3.0, mu=-3.0, eps_k=eps)
    np.testing.assert_array_equal(conjugate.E_k, state.E_k[::-1])
    # At weaker repulsion the discrete occupations agree with the sign test.
    ordinary = solve_hubbard_bcs((2,), u=1.0, mu=0.0, eps_k=eps)
    np.testing.assert_array_equal(ordinary.E_k, abs(ordinary.xi_k))


def test_open_shell_resolves_both_equal_spin_sectors():
    r"""On a three-site ring, reflection exchanges the two spin spectra."""
    state = solve_hubbard_bcs((3,), u=3.0, mu=-3.1, eps_k=np.array([-2., 1., 1.]))
    np.testing.assert_array_equal(state.v_k**2, [1., 1., 0.])
    # At Q=1 the pair {0,1} has two holes, so the spin-flip matrix
    # element vanishes. At -Q the pair {0,2} is a particle and a hole.
    # Its transverse eigenvalues satisfy w² = 3 (3 - 2 U/3).
    for q in (1, -1):
        _, modes = bcs_rpa_sector_spectrum(state, (q,))
        np.testing.assert_allclose(modes, [np.sqrt(3), 3.2], atol=1e-13, rtol=0)


def test_balanced_determinant_with_asymmetric_momentum_occupations():
    r"""In this block the six tangent modes interlace four other roots."""
    occupation = np.zeros((2, 3, 3))
    occupation[:, 1, 0] = 1
    modes = kraus_osborne_k_block_modes(
        (3, 3), u=4.0, mu=10.0, spin_occupations=occupation,
        k_indices=[(1, 0), (0, 0)], eigenspace_weights=True,
    )
    # xi/2 = (-1 + 10 + 4/9)/2. The exchange splitting is u/(4V).
    centre, shift = 85 / 18, 1 / 9
    expected = [shift] * 4 + [centre - shift] + [centre] * 4 + [centre + shift]
    np.testing.assert_allclose(modes.omegas[1, 0], expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        modes.tangent_defect[1, 0], [0.0]*5 + [2.0]*4 + [0.0], atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(modes.channel_weights["Delta_S"][1, 0, 5:9], 1, atol=1e-13)
    assert np.count_nonzero(modes.omegas[0, 0]) == 6
    for data in [modes.omegas, modes.tangent_defect, *modes.channel_weights.values()]:
        np.testing.assert_array_equal(data[0, 0, 6:], 0)
        np.testing.assert_array_equal(data[0, 1], 0)


def test_rpa_path_starts_and_ends_at_goldstone_modes():
    """Along the Brillouin-zone path the collective mode vanishes at Gamma, and for the antiferromagnet also at M."""
    p_bcs = hubbard_rpa_path((4, 4), u=-4.0, mu=1.0, omegas_grid=np.linspace(0.1, 4.0, 20))
    assert p_bcs.omega_collective[0] == 0.0
    assert p_bcs.spectral_phase.shape == (len(p_bcs.q_indices), 20)
    p_afm = hubbard_rpa_path((4, 4), u=4.0, mu=-2.0, phase="afm", omegas_grid=np.linspace(0.1, 4.0, 20))
    assert p_afm.omega_collective[0] == 0.0
    assert p_afm.omega_collective[p_afm.q_indices.index((2, 2))] == 0.0


def test_bcs_at_potential_and_filling_solve_the_gap_and_density_equations():
    """Both fixed-potential and fixed-filling BCS states satisfy the thermal gap and density equations."""
    eps = np.asarray(solve_hubbard_afm((6, 6), u=4.0).eps_k).ravel()
    u, mu = -4.0, -1.0
    gaps = []
    for beta in (np.inf, 3.0):
        gap, n, nu = map(float, bcs_at_potential(eps, u, mu, beta))
        xi = eps - nu
        E = np.sqrt(xi * xi + gap * gap)
        th = np.tanh(0.5 * beta * E)
        assert abs(nu - (mu - u * n)) < 1.0e-14
        assert abs(0.5 * np.mean(1.0 - xi / E * th) - n) < 1.0e-13
        assert abs(0.5 * abs(u) * np.mean(th / E) - 1.0) < 1.0e-13
        np.testing.assert_allclose(bcs_at_filling(eps, u, n, beta), (gap, nu), rtol=1.0e-11)
        gaps.append(gap)
    assert 0.0 < gaps[1] < gaps[0]
    # A closed shell pairs only above a critical coupling; an empty band has no pairs.
    closed = np.array([-1.0, 1.0])
    assert float(bcs_at_filling(closed, -1.9, 0.5)[0]) == 0.0
    assert float(bcs_at_filling(closed, -2.1, 0.5)[0]) > 0.0
    assert tuple(map(float, bcs_at_potential(eps, u, -20.0)))[:2] == (0.0, 0.0)


def test_exact_ghft_gap_follows_square_root_law_at_transition():
    """The gHFT gap closes as sqrt(1 - T/T_c) arbitrarily close to T_c, for both signs of the coupling."""
    shape = (6, 6)
    eps = np.asarray(solve_hubbard_afm(shape, u=4.0).eps_k).ravel()
    beta_c = float(critical_beta(eps, 2.0))
    for u in (-4.0, 4.0):
        gaps = [exact_homogeneous_ghft_2d(shape, u=u, beta=beta_c * (1.0 + x)).gap for x in (-1e-6, 1e-8, 1e-6, 1e-4)]
        assert gaps[0] == 0.0
        np.testing.assert_allclose(np.array(gaps[2:]) / gaps[1:-1], 10.0, rtol=1.0e-3)
