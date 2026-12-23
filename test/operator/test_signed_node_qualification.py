"""Tests for Issue #18: Fock force estimators, lift Gram, and qualification of sampled supports with nodes."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.observable.fock_estimators import (
    UNSUPPORTED_DERIVATIVE_REGIMES,
    FockSamples,
    enumerate_fock_support,
    fock_collapsed_kernel_force,
    fock_connected_ket_force,
    fock_covariance_force,
    fock_importance_force,
    fock_lift_gram,
    qualify_node_support,
)
from gaussianx.transformations import SpinControlledRotation


# ---------------------------------------------------------------------------
# Helpers and independent oracles
# ---------------------------------------------------------------------------


def _random_unitary(rng: np.random.Generator, n: int, *, complex_entries: bool = True) -> jnp.ndarray:
    mat = rng.normal(size=(n, n))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    phase = np.where(np.abs(diag) > 0, diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0), 1.0)
    return jnp.asarray(q * phase[None, :])


def _dense_hubbard_matrix(H: operator.Hubbard, n_dn: int, n_up: int) -> jnp.ndarray:
    """Exact dense Hubbard Hamiltonian in down-then-up Fock ordering for independent verification."""
    h = np.asarray(H.hopping)
    L = h.shape[0]
    U_arr = np.broadcast_to(np.asarray(H.U), (L,))
    dn_all = list(itertools.combinations(range(L), n_dn))
    up_all = list(itertools.combinations(range(L), n_up))
    dn_pos = {c: i for i, c in enumerate(dn_all)}
    up_pos = {c: i for i, c in enumerate(up_all)}
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            row = idn * len(up_all) + iup
            mat[row, row] += np.sum(np.diag(h).real * (d_bits + u_bits)) + np.sum(
                U_arr * d_bits * u_bits
            )
            for i in range(L):
                for j in range(L):
                    if i == j or abs(h[i, j]) == 0.0:
                        continue
                    if d_bits[i] == 1 and d_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(d_bits[lo + 1 : hi]) % 2) else 1.0
                        dp = tuple(sorted((set(d_comb) - {i}) | {j}))
                        mat[row, dn_pos[dp] * len(up_all) + iup] += h[i, j] * sgn
                    if u_bits[i] == 1 and u_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(u_bits[lo + 1 : hi]) % 2) else 1.0
                        up = tuple(sorted((set(u_comb) - {i}) | {j}))
                        mat[row, idn * len(up_all) + up_pos[up]] += h[i, j] * sgn
    return jnp.asarray(mat)


# ---------------------------------------------------------------------------
# Criterion 2: Force estimators, second moments, moving Fock node, off-support tangent
# ---------------------------------------------------------------------------


_SITES = 3


def _random_rotation_family(kind):
    """`theta -> state` on a three-site ring: a random controlled rotation on a pure or a thermal reference."""
    rng = np.random.default_rng(1831)
    L = _SITES
    V_dn, V_up = _random_unitary(rng, L), _random_unitary(rng, L)
    G = jnp.asarray(0.3 * (rng.normal(size=(2, L, L, L)) + 1j * rng.normal(size=(2, L, L, L))))
    phases, levels = jnp.array([0.4, -0.3, 0.5]), jnp.array([0.5, -0.2, -0.3])

    def state(theta):
        if kind == "pure":
            reference = vqs.SpinSlater(down=V_dn[:, :1], up=V_up[:, :1])
        else:
            x_dn, x_up = jnp.array([-0.7, 0.1, 0.6]), jnp.array([-0.5, 0.2, 0.3])
            x_dn, x_up = x_dn + theta[1] * levels, x_up - 0.6 * theta[1] * levels
            reference = vqs.CanonicalSpinSlater(V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=x_up, n_dn=1, n_up=1)
        rotation = SpinControlledRotation(B_k=theta[0] * G[0] + 0.4 * G[1], chi_1=theta[1] * phases, chi_0=theta[2])
        return vqs.NonGaussian(reference, rotation)

    return state, jnp.array([0.6, -0.4, 0.5])


def _purified(state, support):
    """Amplitudes sqrt(p_a) <s|U|a> of a pure or purified thermal state."""
    reference = state.reference
    labels = (support.s_dn_idx, support.s_up_idx)
    if isinstance(reference, vqs.SpinSlater):
        return state.transformation.amplitude(reference, *labels)
    log_p = 0.0
    for a, x in ((support.a_dn_idx, reference.x_dn), (support.a_up_idx, reference.x_up)):
        log_p += -(fock_slater.indices_to_bits(a, _SITES) @ x) - canonical.canonical_log_partition(x, 1)
    return jnp.exp(0.5 * log_p) * state.transformation.amplitude(reference, *labels, support.a_dn_idx, support.a_up_idx)


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_force_estimators_match_dense_fock(kind):
    """With exact weights each estimator returns the exact energy, gradient, and <H^2> of a complex Hubbard ring."""
    hops = -jnp.exp(0.37j) * jnp.roll(jnp.eye(_SITES), 1, axis=1)
    h = hops + hops.conj().T + jnp.diag(jnp.array([0.2, -0.35, 0.15]))
    H = operator.Hubbard(h, jnp.array([2.4, 3.1, 1.9]))
    H_dense = _dense_hubbard_matrix(H, 1, 1)
    state, theta = _random_rotation_family(kind)
    physical = enumerate_fock_support(_SITES, 1, 1)
    joint = enumerate_fock_support(_SITES, 1, 1, include_labels=kind == "thermal")

    def by_state(theta):
        return _purified(state(theta), joint).reshape(physical.s_dn_idx.shape[0], -1)

    @jax.jit
    def evaluate(theta):
        def energy(theta):
            psi = by_state(theta)
            return jnp.vdot(psi, H_dense @ psi).real

        psi = by_state(theta)
        probabilities = jnp.abs(psi) ** 2
        born = joint._replace(weights=probabilities.ravel())
        down = fock_slater.indices_to_bits(jnp.arange(_SITES, dtype=jnp.int32)[:, None], _SITES)
        uniform = jnp.full(physical.s_dn_idx.shape[0], -math.log(physical.s_dn_idx.shape[0]))
        if kind == "pure":
            collapsed = fock_collapsed_kernel_force(H, state, theta, down, kernel="down_marginal", mode="exact_support")
        else:
            marginal = physical._replace(weights=jnp.sum(probabilities, axis=1))
            collapsed = fock_collapsed_kernel_force(H, state, theta, marginal, kernel="full_fock", mode="sampled")
        exact = jax.value_and_grad(energy)(theta), jnp.sum(jnp.abs(H_dense @ psi) ** 2)
        return exact, {
            "connected": fock_connected_ket_force(H, state, theta, joint, mode="exact_support"),
            "covariance": fock_covariance_force(H, state, theta, born),
            "importance": fock_importance_force(H, state, theta, physical, uniform),
            "collapsed": collapsed,
        }

    ((energy, gradient), second_moment), estimates = evaluate(theta)
    assert jnp.linalg.norm(gradient) > 0.01
    for name, estimate in estimates.items():
        assert_allclose(estimate.energy, energy, atol=1e-12, err_msg=name)
        assert_allclose(estimate.force, gradient, atol=1e-12, err_msg=name)
    for name in ("connected", "covariance"):
        assert_allclose(estimates[name].second_moment, second_moment, atol=1e-12, err_msg=name)
    assert_allclose(estimates["importance"].estimated_norm, 1.0, atol=1e-12)


@pytest.mark.slow
def test_criterion2_moving_fock_node_divergence_and_division_free_recovery():
    """At a moving Fock node psi(x0)=0 with dpsi(x0)!=0, covariance force fails/blows up while connected-ket & importance are exact."""
    # Exact 2-site Hubbard dimer:
    # U(alpha)|+,+> = cos(alpha)(|0,0>+|1,1>)/sqrt(2) + sin(alpha)(|0,1>+|1,0>)/sqrt(2)
    # E(alpha) = U cos^2(alpha) - 2t sin(2 alpha), dE/dalpha = -U sin(2 alpha) - 4t cos(2 alpha).
    # At alpha* = pi/2: |0,0> and |1,1> are exact moving nodes (psi = 0, dpsi = -1/sqrt(2), Hpsi = -sqrt(2) t != 0),
    # exact force is +4t = +4.0, and exact <H^2> = 4 t^2 = 4.0
    t_val, U_val = 1.0, 4.0
    H_dimer = operator.Hubbard(jnp.array([[0.0, -t_val], [-t_val, 0.0]], dtype=jnp.float64), U_val)
    bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
    ref_dimer = vqs.SpinSlater(down=bonding, up=bonding)

    def dimer_state_fn(alpha):
        return vqs.NonGaussian(ref_dimer, SpinControlledRotation.dimer(alpha))

    full_sup = enumerate_fock_support(2, 1, 1)  # [(0,0), (0,1), (1,0), (1,1)]
    alpha_node = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    exact_force_node = 4.0 * t_val
    exact_H2_node = 4.0 * (t_val**2)

    # Active Born support at alpha* = pi/2: only |0,1> and |1,0> (|0,0> and |1,1> have zero probability)
    active_sup = FockSamples(
        s_dn_idx=jnp.array([[0], [1]], dtype=jnp.int32),
        s_up_idx=jnp.array([[1], [0]], dtype=jnp.int32),
        weights=jnp.array([0.5, 0.5], dtype=jnp.float64),
    )

    log_q_unif = jnp.full((4,), -math.log(4.0), dtype=jnp.float64)

    @jax.jit
    def at_node(a):
        return (
            fock_covariance_force(H_dimer, dimer_state_fn, a, active_sup),
            fock_connected_ket_force(H_dimer, dimer_state_fn, a, full_sup, mode="exact_support"),
            fock_connected_ket_force(H_dimer, dimer_state_fn, a, active_sup, mode="sampled"),
            fock_importance_force(H_dimer, dimer_state_fn, a, full_sup, log_q_unif),
        )

    cov_node, ck_full, ck_born, imp_node = at_node(alpha_node)
    # The covariance estimator does not see the nodes and misses the whole force.
    assert_allclose(cov_node.force, 0.0, atol=1e-14)
    assert_allclose(cov_node.second_moment, 0.0, atol=1e-14)
    # The connected ket needs no division, also when the samples leave out the nodes.
    assert float(ck_full.min_abs_amp) < 1e-15
    assert_allclose(ck_full.force, exact_force_node, atol=1e-13)
    assert_allclose(ck_full.second_moment, exact_H2_node, atol=1e-13)
    assert_allclose(ck_born.force, exact_force_node, atol=1e-13)
    # Uniform importance samples cover the nodes.
    assert_allclose(imp_node.force, exact_force_node, atol=1e-13)
    assert_allclose(imp_node.second_moment, exact_H2_node, atol=1e-13)
    assert_allclose(imp_node.nodal_fraction, 0.5, atol=1e-14)
    assert_allclose(imp_node.ess, 2.0, atol=1e-13)

    # 4. Near-node variance blowup scaling: as delta -> 0, covariance force_var diverges as ~1/delta^2,
    #    while sampled connected-ket force_var stays O(1) bounded (also verifies outer jax.jit compatibility)
    @jax.jit
    def _eval_near_node(a):
        st_a = dimer_state_fn(a)
        probs_a = jnp.abs(
            st_a.transformation.amplitude(st_a.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
        ) ** 2
        born_a = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs_a)
        return (
            fock_covariance_force(H_dimer, dimer_state_fn, a, born_a),
            fock_connected_ket_force(H_dimer, dimer_state_fn, a, born_a, mode="sampled"),
        )

    cov_vars = []
    ck_vars = []
    for delta in (1e-1, 1e-4):
        a = jnp.asarray(0.5 * math.pi - delta, dtype=jnp.float64)
        c_res, k_res = _eval_near_node(a)
        exact_g = -U_val * math.sin(2.0 * float(a)) - 4.0 * t_val * math.cos(2.0 * float(a))
        assert_allclose(c_res.force, exact_g, atol=1e-10)
        assert_allclose(k_res.force, exact_g, atol=1e-10)
        cov_vars.append(float(c_res.force_var[0]))
        ck_vars.append(float(k_res.force_var[0]))

    # Covariance variance grows by ~100x per decade in delta (>1e7 at delta=1e-4),
    # while connected-ket variance converges to the exact finite limit 4*U^2 = 64.0
    assert cov_vars[-1] > 1e7
    assert cov_vars[-1] / cov_vars[0] > 1e5
    assert max(ck_vars) < 100.0
    assert_allclose(ck_vars[-1], 4.0 * (U_val**2), atol=0.1)

    # 5. qualify_node_support reports the moving node.
    rep = qualify_node_support(
        H_dimer, dimer_state_fn, alpha_node, active_sup, full_support=full_sup, strict=False
    )
    assert not rep.passed
    assert rep.has_moving_node
    assert rep.max_nodal_tangent_norm > 0.5
    assert rep.max_nodal_force_leak > 3.5
    assert rep.force_abs_diff > 3.5


@pytest.mark.slow
def test_criterion2_off_support_tangent_direction_caught_by_qualification():
    """A tangent outside the sampled support has finite zero log-score yet misses true force & triggers strict stop."""
    rng = np.random.default_rng(1840)
    L, n_dn, n_up = 3, 1, 1
    h = jnp.array(
        [[0.0, -1.0, -0.8], [-1.0, 0.0, -1.0], [-0.8, -1.0, 0.0]], dtype=jnp.float64
    )
    H = operator.Hubbard(h, jnp.array([2.0, 3.0, 2.5], dtype=jnp.float64))

    # Down/up orbitals with nonzero amplitude on all 3 sites
    V_dn = _random_unitary(rng, L, complex_entries=False)
    V_up = _random_unitary(rng, L, complex_entries=False)
    sl_ref = vqs.SpinSlater(down=V_dn[:, :1], up=V_up[:, :1])

    # Parameter 0 rotates up orbitals only when down-spin occupies site 0 (d = [1, 0, 0]).
    # Parameter 1 rotates up orbitals only when down-spin occupies site 2 (d = [0, 0, 1]).
    J01 = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)
    J12 = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)

    def state_fn(th):
        B_k = jnp.stack(
            [th[0] * J01, jnp.zeros((3, 3), dtype=jnp.float64), th[1] * J12], axis=0
        )
        return vqs.NonGaussian(sl_ref, SpinControlledRotation(B_k=B_k))

    params = jnp.array([0.4, 0.5], dtype=jnp.float64)
    full_sup = enumerate_fock_support(L, n_dn, n_up)
    st0 = state_fn(params)
    amps_full = st0.transformation.amplitude(st0.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    probs_full = jnp.abs(amps_full) ** 2

    # Partial sampled support: only configurations with down-spin at site 0 or 1 (omits site 2)
    keep = full_sup.s_dn_idx[:, 0] != 2
    partial_probs = probs_full[keep]
    partial_probs = partial_probs / jnp.sum(partial_probs)
    partial_samp = FockSamples(
        s_dn_idx=full_sup.s_dn_idx[keep],
        s_up_idx=full_sup.s_up_idx[keep],
        weights=partial_probs,
    )

    # Sampled log-score for parameter 1 is finite and identically zero on every sampled config,
    # so covariance force returns 0.0 while true full-support force in direction 1 is nonzero
    cov_partial, ck_full = jax.jit(
        lambda p: (
            fock_covariance_force(H, state_fn, p, partial_samp),
            fock_connected_ket_force(H, state_fn, p, full_sup, mode="exact_support"),
        )
    )(params)
    assert_allclose(cov_partial.score[:, 1], 0.0, atol=1e-15)
    assert_allclose(cov_partial.force_flat[1], 0.0, atol=1e-15)
    assert abs(float(ck_full.force_flat[1])) > 0.05

    with pytest.raises(ValueError, match="missing|misses|nullspace"):
        qualify_node_support(H, state_fn, params, partial_samp, full_support=full_sup, strict=True)

    # With a zero Hamiltonian the force gives no warning, but the Gram matrix still does.
    H_zero = operator.Hubbard(jnp.zeros((L, L), dtype=jnp.float64), 0.0)
    rep_geom = qualify_node_support(H_zero, state_fn, params, partial_samp, full_support=full_sup, strict=False)
    assert not rep_geom.passed
    assert rep_geom.force_abs_diff < 1e-14
    assert rep_geom.missing_tangent_directions == 1
    assert rep_geom.nullspace_leakage > 1e-2


# ---------------------------------------------------------------------------
# Criterion 3: Independent lift Gram, gauge invariance, unsupported regimes & strict gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_lift_gram_matches_dense_geometry(kind):
    """The Gram matrices of the purified and Hilbert-Schmidt lifts match dense derivatives; the global phase drops out."""
    state, theta = _random_rotation_family(kind)
    physical = enumerate_fock_support(_SITES, 1, 1)
    joint = enumerate_fock_support(_SITES, 1, 1, include_labels=kind == "thermal")
    size = physical.s_dn_idx.shape[0]

    def ket(theta):
        return _purified(state(theta), joint)

    def density(theta):
        psi = ket(theta).reshape(size, -1)
        return psi @ psi.conj().T

    @jax.jit
    def evaluate(theta):
        psi, dpsi = ket(theta), jax.jacfwd(ket)(theta)
        drho = jax.jacfwd(density)(theta).reshape(size**2, -1)
        connection = dpsi.conj().T @ psi
        exact = dpsi.conj().T @ dpsi - jnp.outer(connection, connection.conj()), 0.5 * (drho.conj().T @ drho)
        born = joint._replace(weights=jnp.abs(psi) ** 2)
        return exact, (
            fock_lift_gram(state, theta, joint, mode="exact_support", lift="purified"),
            fock_lift_gram(state, theta, born, mode="sampled", lift="purified"),
            fock_lift_gram(state, theta, physical, mode="exact_support", lift="hilbert_schmidt"),
        )

    (purified, hilbert_schmidt), (by_support, by_samples, by_density) = evaluate(theta)
    assert_allclose(by_support.qgt, purified, atol=1e-13)
    assert_allclose(by_support.gram, purified.real, atol=1e-13)
    assert_allclose(by_samples.gram, purified.real, atol=1e-13)
    assert_allclose(by_density.gram, hilbert_schmidt.real, atol=1e-13)
    assert int(by_support.rank) == 2
    for result in (by_support, by_density):
        assert_allclose(result.gram[2], 0.0, atol=1e-14)
        assert jnp.min(result.eigenvalues) >= -1e-13


def test_hilbert_schmidt_gram_from_two_sample_copies():
    """Two independent sample sets estimate the Hilbert-Schmidt Gram matrix of a thermal state without bias."""
    state, theta = _random_rotation_family("thermal")
    physical = enumerate_fock_support(_SITES, 1, 1)

    @jax.jit
    def evaluate(theta, *keys):
        s = state(theta)
        first, second = (s.transformation.sample_joint(key, s.reference, n_samples=2500) for key in keys)
        return (
            fock_lift_gram(state, theta, first, mode="sampled", lift="hilbert_schmidt", samples_copy2=second),
            fock_lift_gram(state, theta, physical, mode="exact_support", lift="hilbert_schmidt"),
        )

    sampled, exact = evaluate(theta, *jax.random.split(jax.random.key(1851)))
    assert jnp.min(sampled.eigenvalues) >= -1e-13
    assert_allclose(sampled.gram, exact.gram, atol=0.06)


@pytest.mark.slow
def test_criterion3_qualification_passes_regular_and_stops_on_unqualified():
    """qualify_node_support passes regular supports, documents unsupported regimes, and strictly blocks unqualified cases."""
    rng = np.random.default_rng(1860)
    L, n_dn, n_up = 2, 1, 1
    H = operator.Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]], dtype=jnp.float64), 3.0)
    bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
    ref = vqs.SpinSlater(down=bonding, up=bonding)

    def dimer_fn(alpha):
        return vqs.NonGaussian(ref, SpinControlledRotation.dimer(alpha))

    full_sup = enumerate_fock_support(L, n_dn, n_up)

    # Unqualified exact node inside samples -> raises ValueError
    alpha_node = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    with pytest.raises(ValueError, match="Exact nodal"):
        qualify_node_support(H, dimer_fn, alpha_node, full_sup, strict=True)

    # Unqualified near-zero amplitude inside samples (delta = 1e-6 -> |psi| ~ 7e-7 < near_zero_tol) -> raises ValueError
    alpha_near = jnp.asarray(0.5 * math.pi - 1e-6, dtype=jnp.float64)
    st_near = dimer_fn(alpha_near)
    probs_near = jnp.abs(
        st_near.transformation.amplitude(st_near.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    ) ** 2
    near_samp = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs_near)
    with pytest.raises(ValueError, match="Near-zero"):
        qualify_node_support(H, dimer_fn, alpha_near, near_samp, strict=True)

    # Qualified regular mixed CanonicalSpinSlater (physical collapsed support without eigenlabels)
    V_dn = _random_unitary(rng, L, complex_entries=True)
    V_up = _random_unitary(rng, L, complex_entries=True)

    def can_dimer_fn(th):
        c_ref = vqs.CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=jnp.array([-0.5, 0.5]) + th[1] * jnp.array([0.4, -0.4]),
            x_up=jnp.array([-0.3, 0.3]),
            n_dn=1,
            n_up=1,
        )
        return vqs.NonGaussian(c_ref, SpinControlledRotation.dimer(th[0]))

    th_can_ok = jnp.array([0.65, 0.2], dtype=jnp.float64)
    st_can_ok = can_dimer_fn(th_can_ok)
    labels = (full_sup.s_dn_idx, full_sup.s_up_idx)
    diag_probs = st_can_ok.transformation.collapsed_density_element(st_can_ok.reference, *labels, *labels).real
    phys_samp = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=diag_probs)
    report_can_ok = qualify_node_support(H, can_dimer_fn, th_can_ok, phys_samp, strict=True)
    assert report_can_ok.passed
    assert report_can_ok.force_abs_diff < 1e-12
    assert report_can_ok.missing_tangent_directions == 0
    assert not report_can_ok.has_moving_node and report_can_ok.reasons == ()
    assert report_can_ok.unsupported_regimes == UNSUPPORTED_DERIVATIVE_REGIMES
