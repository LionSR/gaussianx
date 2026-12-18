"""Tests for Issue #19: SpinSymmetricControlLayer and generalized pre-layer Wick contractions."""

import functools
import itertools
import math
import os
import tempfile
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.operator import fock_hubbard
from gaussianx.transformations import FastPathCertificate, SpinSymmetricControlLayer


# ---------------------------------------------------------------------------
# Independent small-Fock dense oracles (zero shared code with pre-layer engine)
# ---------------------------------------------------------------------------


def _all_sector_indices(n_sites: int, n_occ: int) -> jnp.ndarray:
    combs = list(itertools.combinations(range(n_sites), n_occ))
    if n_occ == 0:
        return jnp.empty((1, 0), dtype=jnp.int32)
    return jnp.asarray(combs, dtype=jnp.int32)


def _random_unitary(rng: np.random.Generator, n: int, *, complex_entries: bool = True) -> jnp.ndarray:
    mat = rng.normal(size=(n, n))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    phase = np.where(np.abs(diag) > 0, diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0), 1.0)
    return jnp.asarray(q * phase[None, :])


def _sector_basis(L: int, n_dn: int, n_up: int):
    dn_all = list(itertools.combinations(range(L), n_dn))
    up_all = list(itertools.combinations(range(L), n_up))
    dn_pos = {c: i for i, c in enumerate(dn_all)}
    up_pos = {c: i for i, c in enumerate(up_all)}
    return dn_all, up_all, dn_pos, up_pos


def _dense_hubbard_matrix(H: operator.Hubbard, n_dn: int, n_up: int) -> np.ndarray:
    h = np.asarray(H.hopping)
    L = h.shape[0]
    U_arr = np.broadcast_to(np.asarray(H.U), (L,))
    dn_all, up_all, dn_pos, up_pos = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            row = idn * len(up_all) + iup
            mat[row, row] += np.sum(np.diag(h).real * (d_bits + u_bits)) + np.sum(U_arr * d_bits * u_bits)
            for i in range(L):
                for j in range(L):
                    if i == j or abs(h[i, j]) == 0.0:
                        continue
                    if d_bits[i] == 1 and d_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(d_bits[lo + 1 : hi]) % 2) else 1.0
                        dp = tuple(sorted((set(d_comb) - {i}) | {j}))
                        col = dn_pos[dp] * len(up_all) + iup
                        mat[row, col] += h[i, j] * sgn
                    if u_bits[i] == 1 and u_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(u_bits[lo + 1 : hi]) % 2) else 1.0
                        up = tuple(sorted((set(u_comb) - {i}) | {j}))
                        col = idn * len(up_all) + up_pos[up]
                        mat[row, col] += h[i, j] * sgn
    return mat


def _dense_one_body_op(L: int, n_dn: int, n_up: int, p: int, q: int, spin: str) -> np.ndarray:
    """Exact dense matrix of c_{p, spin}^dag c_{q, spin} in down-then-up Fock basis."""
    dn_all, up_all, dn_pos, up_pos = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            col = idn * len(up_all) + iup
            bits = d_bits if spin == "dn" else u_bits
            comb = d_comb if spin == "dn" else u_comb
            if p == q:
                if bits[p] == 1:
                    mat[col, col] = 1.0
            else:
                if bits[q] == 1 and bits[p] == 0:
                    lo, hi = min(p, q), max(p, q)
                    sgn = -1.0 if (np.sum(bits[lo + 1 : hi]) % 2) else 1.0
                    new_comb = tuple(sorted((set(comb) - {q}) | {p}))
                    if spin == "dn":
                        row = dn_pos[new_comb] * len(up_all) + iup
                    else:
                        row = idn * len(up_all) + up_pos[new_comb]
                    mat[row, col] = sgn
    return mat


def _dense_total_spin_squared_matrix(L: int, n_dn: int, n_up: int) -> np.ndarray:
    """Exact dense many-body S^2 = (S^z)^2 + 1/2 (S^+ S^- + S^- S^+) in down-then-up ordering."""
    dn_all, up_all, dn_pos, up_pos = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    # Build S^2 = (Sz)^2 + (N_up + N_dn)/2 - sum_{i,j} (c_{i,dn}^dag c_{j,dn})(c_{j,up}^dag c_{i,up})
    # AND independently verify via explicit S^+ acting to (n_dn-1, n_up+1) and S^- to (n_dn+1, n_up-1)!
    sz_val = 0.5 * (n_up - n_dn)
    mat = (sz_val**2) * np.eye(dim, dtype=np.complex128)

    # S^+ maps (n_dn, n_up) -> (n_dn - 1, n_up + 1): S^+ = sum_i c_{i,up}^dag c_{i,dn}
    if n_dn > 0 and n_up < L:
        dn_m, up_p, dn_m_pos, up_p_pos = _sector_basis(L, n_dn - 1, n_up + 1)
        S_plus = np.zeros((len(dn_m) * len(up_p), dim), dtype=np.complex128)
        for idn, d_comb in enumerate(dn_all):
            d_bits = np.zeros(L, dtype=np.int32)
            d_bits[list(d_comb)] = 1
            for iup, u_comb in enumerate(up_all):
                u_bits = np.zeros(L, dtype=np.int32)
                u_bits[list(u_comb)] = 1
                col = idn * len(up_all) + iup
                for site in range(L):
                    if d_bits[site] == 1 and u_bits[site] == 0:
                        # Down-then-up ordering: modes 0..L-1 are down, L..2L-1 are up.
                        # c_{site, up}^dag c_{site, dn} moves across down sites > site and up sites < site.
                        n_between = int(np.sum(d_bits[site + 1 :]) + np.sum(u_bits[:site]))
                        sgn = -1.0 if (n_between % 2) else 1.0
                        new_d = tuple(sorted(set(d_comb) - {site}))
                        new_u = tuple(sorted(set(u_comb) | {site}))
                        row = dn_m_pos[new_d] * len(up_p) + up_p_pos[new_u]
                        S_plus[row, col] += sgn
        mat = mat + 0.5 * (S_plus.conj().T @ S_plus)

    # S^- maps (n_dn, n_up) -> (n_dn + 1, n_up - 1): S^- = sum_i c_{i,dn}^dag c_{i,up}
    if n_up > 0 and n_dn < L:
        dn_p, up_m, dn_p_pos, up_m_pos = _sector_basis(L, n_dn + 1, n_up - 1)
        S_minus = np.zeros((len(dn_p) * len(up_m), dim), dtype=np.complex128)
        for idn, d_comb in enumerate(dn_all):
            d_bits = np.zeros(L, dtype=np.int32)
            d_bits[list(d_comb)] = 1
            for iup, u_comb in enumerate(up_all):
                u_bits = np.zeros(L, dtype=np.int32)
                u_bits[list(u_comb)] = 1
                col = idn * len(up_all) + iup
                for site in range(L):
                    if u_bits[site] == 1 and d_bits[site] == 0:
                        n_between = int(np.sum(d_bits[site + 1 :]) + np.sum(u_bits[:site]))
                        sgn = -1.0 if (n_between % 2) else 1.0
                        new_d = tuple(sorted(set(d_comb) | {site}))
                        new_u = tuple(sorted(set(u_comb) - {site}))
                        row = dn_p_pos[new_d] * len(up_m) + up_m_pos[new_u]
                        S_minus[row, col] += sgn
        mat = mat + 0.5 * (S_minus.conj().T @ S_minus)

    return mat


@jax.jit
def _jitted_collapsed_density(U, ref, s1, s2, t1, t2):
    return U.collapsed_density_element(ref, s1, s2, t1, t2)


@functools.partial(jax.jit, static_argnums=(6,))
def _jitted_hamiltonian_action_can(H, state, s1, s2, a1, a2, stale_control: bool):
    return fock_hubbard.hamiltonian_action(
        H, state, s1, s2, a1, a2, stale_control=stale_control
    )


def _dense_state_rho(state) -> tuple[np.ndarray, jnp.ndarray, jnp.ndarray, int, int, int]:
    """Build exact dense Fock density matrix rho = U rho_0 U^dag via amplitude / collapsed_density_element."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    U = state.transformation if isinstance(state, vqs.NonGaussian) else None
    if isinstance(ref, vqs.SpinSlater):
        L, n_dn, n_up = ref.down.shape[0], ref.down.shape[1], ref.up.shape[1]
    else:
        L, n_dn, n_up = ref.n_sites, ref.n_dn, ref.n_up

    dn_all = _all_sector_indices(L, n_dn)
    up_all = _all_sector_indices(L, n_up)
    n_d, n_u = dn_all.shape[0], up_all.shape[0]
    sd = jnp.repeat(dn_all, n_u, axis=0)
    su = jnp.tile(up_all, (n_d, 1))
    dim = n_d * n_u

    if U is None:
        U = SpinSymmetricControlLayer(n_sites=L, control_sites=(), target_sites=())

    if isinstance(ref, vqs.SpinSlater):
        psi = np.asarray(U.amplitude(ref, sd, su))
        rho = np.outer(psi, psi.conj())
        return rho, sd, su, L, n_dn, n_up

    sd_2d = jnp.broadcast_to(sd[:, None, :], (dim, dim, n_dn))
    su_2d = jnp.broadcast_to(su[:, None, :], (dim, dim, n_up))
    td_2d = jnp.broadcast_to(sd[None, :, :], (dim, dim, n_dn))
    tu_2d = jnp.broadcast_to(su[None, :, :], (dim, dim, n_up))
    rho = np.asarray(_jitted_collapsed_density(U, ref, sd_2d, su_2d, td_2d, tu_2d))
    return rho, sd, su, L, n_dn, n_up


def _dense_1rdm_and_covs(rho: np.ndarray, sd: jnp.ndarray, su: jnp.ndarray, L: int, n_dn: int, n_up: int):
    """Exact 1-RDMs and density covariances directly from dense Fock rho."""
    P_dn = np.zeros((L, L), dtype=np.complex128)
    P_up = np.zeros((L, L), dtype=np.complex128)
    for i in range(L):
        for j in range(L):
            op_dn = _dense_one_body_op(L, n_dn, n_up, i, j, "dn")
            op_up = _dense_one_body_op(L, n_dn, n_up, i, j, "up")
            P_dn[j, i] = np.trace(rho @ op_dn)
            P_up[j, i] = np.trace(rho @ op_up)

    probs = np.real(np.diag(rho))
    d_bits = np.asarray(fock_slater.indices_to_bits(sd, L), dtype=np.float64)
    u_bits = np.asarray(fock_slater.indices_to_bits(su, L), dtype=np.float64)
    mean_d = probs @ d_bits
    mean_u = probs @ u_bits
    cd = d_bits - mean_d[None, :]
    cu = u_bits - mean_u[None, :]
    cov_dn = (cd * probs[:, None]).T @ cd
    cov_up = (cu * probs[:, None]).T @ cu
    cov_dn_up = (cd * probs[:, None]).T @ cu
    return P_dn, P_up, cov_dn, cov_up, cov_dn_up


def _exact_full_fock_energy_via_action(H, state, *, stale_control: bool = False):
    """Exact energy summed over all Fock configs (and eigenlabels) via hamiltonian_action."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    L = H.hopping.shape[0]
    if isinstance(ref, vqs.SpinSlater):
        n_dn, n_up = ref.down.shape[1], ref.up.shape[1]
        dn_all = _all_sector_indices(L, n_dn)
        up_all = _all_sector_indices(L, n_up)
        sd = jnp.repeat(dn_all, up_all.shape[0], axis=0)
        su = jnp.tile(up_all, (dn_all.shape[0], 1))
        psi, Hpsi = fock_hubbard.hamiltonian_action(H, state, sd, su, stale_control=stale_control)
        return jnp.sum(jnp.conj(psi) * Hpsi)

    dn_all = _all_sector_indices(L, ref.n_dn)
    up_all = _all_sector_indices(L, ref.n_up)
    sd = jnp.repeat(dn_all, up_all.shape[0], axis=0)
    su = jnp.tile(up_all, (dn_all.shape[0], 1))
    dim = sd.shape[0]
    log_Z_dn = canonical.canonical_log_partition(ref.x_dn, ref.n_dn)
    log_Z_up = canonical.canonical_log_partition(ref.x_up, ref.n_up)
    p_dn = jnp.exp(-(fock_slater.indices_to_bits(dn_all, L).astype(ref.x_dn.dtype) @ ref.x_dn) - log_Z_dn)
    p_up = jnp.exp(-(fock_slater.indices_to_bits(up_all, L).astype(ref.x_up.dtype) @ ref.x_up) - log_Z_up)
    w_all = jnp.outer(p_dn, p_up).ravel()
    sd_grid = jnp.broadcast_to(sd[:, None, :], (dim, dim, ref.n_dn))
    su_grid = jnp.broadcast_to(su[:, None, :], (dim, dim, ref.n_up))
    ad_grid = jnp.broadcast_to(sd[None, :, :], (dim, dim, ref.n_dn))
    au_grid = jnp.broadcast_to(su[None, :, :], (dim, dim, ref.n_up))
    psi, Hpsi = _jitted_hamiltonian_action_can(
        H, state, sd_grid, su_grid, ad_grid, au_grid, stale_control
    )
    per_label = jnp.sum(jnp.conj(psi) * Hpsi, axis=0)
    return jnp.sum(w_all * per_label)


# ---------------------------------------------------------------------------
# Criterion 1: 4-site singlet +1/8 positive-covariance witness, unitarity,
# entropy invariance, S^2 = 0, non-Slater proof, opposite_spin mode & sampler
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion1_four_site_singlet_positive_covariance_witness_and_symmetries():
    """Recover exact +1/8 4-site singlet positive covariance, S^2=0, unitarity, entropy, non-Slater & sampling."""
    with jax.enable_x64():
        # 1. Exact 4-site closed-shell SU(2)-singlet reference: two bonding dimers on (0,1) and (2,3).
        W_singlet = jnp.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            dtype=jnp.float64,
        ) / math.sqrt(2.0)
        ref_singlet = vqs.SpinSlater(down=W_singlet, up=W_singlet)

        U_wit = SpinSymmetricControlLayer.singlet_witness(theta=-0.125 * math.pi)
        st_wit = vqs.NonGaussian(ref_singlet, U_wit)

        # Unitarity of R(n_A) on all control charge states and in full 36-dim Fock space
        V_full = jnp.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
            ],
            dtype=jnp.float64,
        ) / math.sqrt(2.0)
        can_4 = vqs.CanonicalSpinSlater(
            V_dn=V_full,
            V_up=V_full,
            x_dn=jnp.array([-1.2, -0.4, 0.5, 1.1]),
            x_up=jnp.array([-1.2, -0.4, 0.5, 1.1]),
            n_dn=2,
            n_up=2,
        )
        dn_all = _all_sector_indices(4, 2)
        up_all = _all_sector_indices(4, 2)
        sd = jnp.repeat(dn_all, up_all.shape[0], axis=0)
        su = jnp.tile(up_all, (dn_all.shape[0], 1))
        dim36 = sd.shape[0]
        Psi = jax.jit(lambda s1, s2, a1, a2: U_wit.amplitude(can_4, s1, s2, a1, a2))(
            jnp.broadcast_to(sd[:, None, :], (dim36, dim36, 2)),
            jnp.broadcast_to(su[:, None, :], (dim36, dim36, 2)),
            jnp.broadcast_to(sd[None, :, :], (dim36, dim36, 2)),
            jnp.broadcast_to(su[None, :, :], (dim36, dim36, 2)),
        )
        assert_allclose(Psi.conj().T @ Psi, jnp.eye(dim36), atol=1e-13)
        assert_allclose(Psi @ Psi.conj().T, jnp.eye(dim36), atol=1e-13)

        # Exact entropy invariance (pure & thermal, cross-checked against dense eigenvalues)
        assert float(st_wit.entropy()) == 0.0
        st_can_wit = vqs.NonGaussian(can_4, U_wit)
        assert_allclose(st_can_wit.entropy(), can_4.entropy(), atol=1e-15)
        rho_can, _, _, _, _, _ = _dense_state_rho(st_can_wit)
        evals_can = np.linalg.eigvalsh(rho_can)
        S_dense = -np.sum(np.where(evals_can > 1e-15, evals_can * np.log(np.maximum(evals_can, 1e-30)), 0.0))
        assert_allclose(S_dense, float(st_can_wit.entropy()), atol=1e-12)

        # 2. Exact +1/8 positive same-spin covariance witness (both down & up) + dense oracle check!
        cov_dn, cov_up, cov_dn_up = fock_hubbard.prelayer_density_correlations(st_wit)
        rho_wit, sd_w, su_w, _, _, _ = _dense_state_rho(st_wit)
        P_dn_d, P_up_d, cov_dn_d, cov_up_d, cov_du_d = _dense_1rdm_and_covs(rho_wit, sd_w, su_w, 4, 2, 2)

        assert_allclose(cov_dn, cov_dn_d, atol=1e-13)
        assert_allclose(cov_up, cov_up_d, atol=1e-13)
        assert_allclose(cov_dn_up, cov_du_d, atol=1e-13)
        assert_allclose(cov_dn, cov_up, atol=1e-14)
        # Exact +1/8 witness entries!
        assert_allclose(cov_dn[0, 2], 0.125, atol=1e-13)
        assert_allclose(cov_up[0, 2], 0.125, atol=1e-13)
        assert_allclose(cov_dn[1, 3], 0.125, atol=1e-13)
        assert_allclose(cov_up[1, 3], 0.125, atol=1e-13)
        assert_allclose(cov_dn_up[2, 2], 0.125, atol=1e-13)
        # Conservation sum rules: row/col sums vanish identically
        assert_allclose(jnp.sum(cov_dn, axis=-1), 0.0, atol=1e-13)
        assert_allclose(jnp.sum(cov_up, axis=-1), 0.0, atol=1e-13)
        assert_allclose(jnp.sum(cov_dn_up, axis=-1), 0.0, atol=1e-13)

        # Analytic sweep Cov(n_{0,sigma}, n_{2,sigma}) = -(1/8) sin(4*theta) + smooth AD gradient!
        def cov02_of_theta(th):
            st = vqs.NonGaussian(ref_singlet, SpinSymmetricControlLayer.singlet_witness(theta=th))
            c_dn, _, _ = fock_hubbard.prelayer_density_correlations(st)
            return c_dn[0, 2]

        for th_val in (-0.31, -math.pi / 8.0, 0.0, 0.27, math.pi / 8.0):
            assert_allclose(cov02_of_theta(th_val), -0.125 * math.sin(4.0 * th_val), atol=1e-13)
        assert_allclose(jax.grad(cov02_of_theta)(0.27), -0.5 * math.cos(4.0 * 0.27), atol=1e-12)

        # 3. Exact S^2 = 0 singlet preservation & spin-balance diagnostics!
        S2_dense_mat = _dense_total_spin_squared_matrix(4, 2, 2)
        s2_ref = fock_hubbard.total_spin_squared(ref_singlet)
        s2_wit = fock_hubbard.total_spin_squared(st_wit)
        s2_wit_dense = np.trace(rho_wit @ S2_dense_mat).real
        assert_allclose(s2_ref, 0.0, atol=1e-13)
        assert_allclose(s2_wit, 0.0, atol=1e-13)
        assert_allclose(s2_wit_dense, 0.0, atol=1e-13)

        diag = fock_hubbard.spin_balance_diagnostics(st_wit)
        assert_allclose(diag.n_dn, 2.0, atol=1e-13)
        assert_allclose(diag.n_up, 2.0, atol=1e-13)
        assert_allclose(diag.sz, 0.0, atol=1e-14)
        assert_allclose(diag.spin_imbalance, 0.0, atol=1e-14)
        assert_allclose(diag.total_spin_squared, 0.0, atol=1e-13)

        # 4. Explicit proof that post-layer state is NOT a single Slater determinant!
        P_dn, P_up = fock_hubbard.prelayer_one_body_density(st_wit)
        assert_allclose(P_dn, P_dn_d, atol=1e-13)
        assert_allclose(P_up, P_up_d, atol=1e-13)
        evals_P = jnp.sort(jnp.linalg.eigvalsh(P_dn))
        assert_allclose(evals_P, jnp.array([0.25, 0.25, 0.75, 0.75]), atol=1e-13)
        assert_allclose(diag.one_rdm_idempotency_defect_dn, 0.75, atol=1e-13)
        assert_allclose(diag.one_rdm_idempotency_defect_up, 0.75, atol=1e-13)
        # Gaussian Wick from P_dn predicts Cov_Wick(n_{0,dn}, n_{2,dn}) = -|P_{02}|^2 = 0, violated by +1/8!
        wick_pred_02 = -float(jnp.abs(P_dn[0, 2]) ** 2)
        assert_allclose(wick_pred_02, 0.0, atol=1e-14)
        assert float(cov_dn[0, 2]) - wick_pred_02 > 0.12

        # 5. General random complex charge-mode layer still preserves SU(2) S^2 identically (pure & thermal)!
        rng = np.random.default_rng(1901)
        W_rand_singlet = _random_unitary(rng, 4, complex_entries=True)[:, :2]
        ref_cplx_singlet = vqs.SpinSlater(down=W_rand_singlet, up=W_rand_singlet)
        B_k_cplx = jnp.asarray(
            rng.normal(scale=0.8, size=(2, 2, 2)) + 1j * rng.normal(scale=0.8, size=(2, 2, 2))
        )
        B_0_cplx = jnp.asarray(
            rng.normal(scale=0.5, size=(2, 2)) + 1j * rng.normal(scale=0.5, size=(2, 2))
        )
        chi_1 = jnp.array([0.37, -0.52], dtype=jnp.float64)
        chi_0 = jnp.asarray(0.21, dtype=jnp.float64)

        U_charge = SpinSymmetricControlLayer(
            B_k=B_k_cplx,
            B_0=B_0_cplx,
            chi_1=chi_1,
            chi_0=chi_0,
            control_sites=(0, 1),
            target_sites=(2, 3),
            n_sites=4,
            control_mode="charge",
        )
        st_charge = vqs.NonGaussian(ref_cplx_singlet, U_charge)
        rho_ch, _, _, _, _, _ = _dense_state_rho(st_charge)
        assert_allclose(fock_hubbard.total_spin_squared(st_charge), 0.0, atol=1e-12)
        assert_allclose(np.trace(rho_ch @ S2_dense_mat).real, 0.0, atol=1e-12)

        # Thermal CanonicalSpinSlater preserves <S^2>_{U rho_0 U^dag} == <S^2>_{rho_0} identically in charge mode!
        st_can_ch = vqs.NonGaussian(can_4, U_charge)
        s2_can_ref = fock_hubbard.total_spin_squared(can_4)
        s2_can_ch = fock_hubbard.total_spin_squared(st_can_ch)
        rho_can_ch, _, _, _, _, _ = _dense_state_rho(st_can_ch)
        assert_allclose(s2_can_ch, s2_can_ref, atol=1e-12)
        assert_allclose(s2_can_ch, np.trace(rho_can_ch @ S2_dense_mat).real, atol=1e-12)

        # 6. Opposite-spin mode: preserves unitarity, entropy, and spin-exchange symmetry (P_dn == P_up, cov_dn == cov_up)
        # while explicitly breaking SU(2) (<S^2> > 0), matching dense oracle to < 1e-12!
        U_opp = SpinSymmetricControlLayer(
            B_k=B_k_cplx,
            B_0=B_0_cplx,
            chi_1=chi_1,
            chi_0=chi_0,
            control_sites=(0, 1),
            target_sites=(2, 3),
            n_sites=4,
            control_mode="opposite_spin",
        )
        st_opp = vqs.NonGaussian(ref_cplx_singlet, U_opp)
        P_dn_o, P_up_o = fock_hubbard.prelayer_one_body_density(st_opp)
        cov_dn_o, cov_up_o, _ = fock_hubbard.prelayer_density_correlations(st_opp)
        assert_allclose(P_dn_o, P_up_o, atol=1e-13)
        assert_allclose(cov_dn_o, cov_up_o, atol=1e-13)
        s2_opp = fock_hubbard.total_spin_squared(st_opp)
        rho_opp, _, _, _, _, _ = _dense_state_rho(st_opp)
        assert_allclose(s2_opp, np.trace(rho_opp @ S2_dense_mat).real, atol=1e-12)
        assert float(s2_opp) > 0.05

        # Opposite-spin mode also achieves strictly positive intra-target same-spin covariance on 6 sites!
        # Control A={0,1} (1 electron per spin delocalized on {0,1}), Target B={2,3,4,5} (2 electrons per spin on {2,3}).
        # When opposite-spin occupies site 1, swap (2,3) <-> (4,5) => Cov(n_{2,sigma}, n_{3,sigma}) = +1/4 for BOTH spins!
        W6 = jnp.zeros((6, 3), dtype=jnp.float64)
        W6 = W6.at[0, 0].set(1.0 / math.sqrt(2.0)).at[1, 0].set(1.0 / math.sqrt(2.0))
        W6 = W6.at[2, 1].set(1.0).at[3, 2].set(1.0)
        ref6 = vqs.SpinSlater(down=W6, up=W6)
        B_k6 = jnp.zeros((2, 4, 4), dtype=jnp.float64)
        hp = 0.5 * math.pi
        B_k6 = B_k6.at[1, 2, 0].set(hp).at[1, 0, 2].set(-hp).at[1, 3, 1].set(hp).at[1, 1, 3].set(-hp)
        U_opp6 = SpinSymmetricControlLayer(
            B_k=B_k6, control_sites=(0, 1), target_sites=(2, 3, 4, 5), n_sites=6, control_mode="opposite_spin"
        )
        cov_dn6, cov_up6, _ = fock_hubbard.prelayer_density_correlations(vqs.NonGaussian(ref6, U_opp6))
        assert_allclose(cov_dn6[2, 3], 0.25, atol=1e-13)
        assert_allclose(cov_up6[2, 3], 0.25, atol=1e-13)

        # 7. Exact Born sampler sample_joint (pure SpinSlater & thermal CanonicalSpinSlater, complex frames)
        for label, ref_s, U_s in [
            ("pure_charge", ref_cplx_singlet, U_charge),
            ("pure_opp", ref_cplx_singlet, U_opp),
            ("can_charge", can_4, U_charge),
        ]:
            n_samp = 20_000
            draws = jax.jit(lambda k: U_s.sample_joint(k, ref_s, n_samples=n_samp))(
                jax.random.PRNGKey(1902 if label == "pure_charge" else 1903)
            )
            assert draws.s_dn_idx.shape == (n_samp, 2)
            assert draws.s_up_idx.shape == (n_samp, 2)
            assert bool(jnp.all(jnp.diff(draws.s_dn_idx, axis=-1) > 0))
            assert bool(jnp.all(jnp.diff(draws.s_up_idx, axis=-1) > 0))

            if isinstance(ref_s, vqs.SpinSlater):
                amps = U_s.amplitude(ref_s, draws.s_dn_idx, draws.s_up_idx)
                assert_allclose(draws.log_prob, 2.0 * jnp.log(jnp.abs(amps)), atol=1e-11)
            else:
                amps = U_s.amplitude(
                    ref_s, draws.s_dn_idx, draws.s_up_idx, draws.a_dn_idx, draws.a_up_idx
                )
                log_Zd = canonical.canonical_log_partition(ref_s.x_dn, ref_s.n_dn)
                log_Zu = canonical.canonical_log_partition(ref_s.x_up, ref_s.n_up)
                lp_a = (
                    -(fock_slater.indices_to_bits(draws.a_dn_idx, 4) @ ref_s.x_dn)
                    - log_Zd
                    - (fock_slater.indices_to_bits(draws.a_up_idx, 4) @ ref_s.x_up)
                    - log_Zu
                )
                assert_allclose(draws.log_prob, lp_a + 2.0 * jnp.log(jnp.abs(amps)), atol=1e-11)

            # Empirical configuration frequencies match exact Born probabilities
            rho_s, sd_s, su_s, _, _, _ = _dense_state_rho(vqs.NonGaussian(ref_s, U_s))
            exact_p = np.real(np.diag(rho_s))
            lookup = {
                (tuple(d), tuple(u)): idx
                for idx, (d, u) in enumerate(zip(np.asarray(sd_s), np.asarray(su_s), strict=True))
            }
            counts = np.zeros(len(exact_p), dtype=np.float64)
            for d_row, u_row in zip(np.asarray(draws.s_dn_idx), np.asarray(draws.s_up_idx), strict=True):
                counts[lookup[(tuple(d_row), tuple(u_row))]] += 1.0
            assert_allclose(counts / n_samp, exact_p, atol=0.015)

        # 8. PyTree, jit, vmap, grad, and Equinox checkpoint round-trip
        for st_rt in (st_charge, st_can_ch, st_opp):
            leaves, treedef = jax.tree.flatten(st_rt)
            rebuilt = jax.tree.unflatten(treedef, leaves)
            assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st_rt, rebuilt))
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "sym_layer.eqx")
                eqx.tree_serialise_leaves(path, st_rt)
                restored = eqx.tree_deserialise_leaves(path, st_rt)
                assert jax.tree.all(
                    jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st_rt, restored)
                )

        batched_U = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), U_charge)
        c_probe = jnp.array([1, 2], dtype=jnp.int32)
        R_vm = jax.jit(jax.vmap(lambda u: u.rotation_matrix(c_probe)))(batched_U)
        assert_allclose(R_vm[0], U_charge.rotation_matrix(c_probe), atol=1e-14)
        assert_allclose(R_vm[1], U_charge.rotation_matrix(c_probe), atol=1e-14)


# ---------------------------------------------------------------------------
# Criterion 2: Complex Peierls hops, control-changing terms, doublons,
# exact dense match, JW signs, AD gradients, and conditional vs independent
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion2_prelayer_peierls_hops_doublons_and_conditional_vs_independent():
    """Verify exact pre-layer contractions vs dense Fock (pure & thermal, interleaved JW, Peierls) & independent comparator."""
    with jax.enable_x64():
        rng = np.random.default_rng(1904)
        L = 4

        def make_peierls_hubbard(phi):
            t_nn = -jnp.exp(1j * phi)
            t_nnn = -0.35 * jnp.exp(-0.5j * phi)
            h = jnp.zeros((L, L), dtype=jnp.complex128)
            for i in range(L):
                j = (i + 1) % L
                h = h.at[i, j].add(t_nn).at[j, i].add(jnp.conj(t_nn))
            # Add NNN complex bonds (0<->2 and 1<->3) to stress Jordan-Wigner signs!
            h = (
                h.at[0, 2].add(t_nnn).at[2, 0].add(jnp.conj(t_nnn))
                .at[1, 3].add(jnp.conj(t_nnn)).at[3, 1].add(t_nnn)
            )
            h = h + jnp.diag(jnp.array([0.25, -0.35, 0.45, -0.15], dtype=jnp.complex128))
            U_site = jnp.array([2.4, 3.1, 1.7, 2.8], dtype=jnp.float64)
            return operator.Hubbard(h, U_site)

        phi0 = jnp.asarray(0.58, dtype=jnp.float64)
        H = make_peierls_hubbard(phi0)

        # Build generic complex reference states (pure SpinSlater + thermal CanonicalSpinSlater)
        V_dn = _random_unitary(rng, L, complex_entries=True)
        V_up = _random_unitary(rng, L, complex_entries=True)
        x_dn = jnp.array([-1.1, -0.2, 0.5, 1.4], dtype=jnp.float64)
        x_up = jnp.array([-0.7, 0.1, 0.6, 1.6], dtype=jnp.float64)

        # Test across multiple partitions (contiguous, interleaved/unsorted, spectator) and both control modes!
        configs = [
            ((0, 1), (2, 3), "charge", 2, 2),
            ((2, 0), (3, 1), "charge", 2, 1),        # interleaved & unsorted JW stress test!
            ((2, 0), (3, 1), "opposite_spin", 2, 2), # interleaved + opposite_spin!
            ((1,), (0, 3), "charge", 2, 2),          # non-empty spectator site {2}!
            ((0, 1), (2, 3), "charge", 0, 2),        # empty down sector edge case!
            ((0, 1), (2, 3), "charge", 4, 2),        # full down sector edge case!
        ]

        for ctrl, targ, mode, n_dn, n_up in configs:
            nc, nt = len(ctrl), len(targ)
            B_k = jnp.asarray(
                rng.normal(scale=0.65, size=(nc, nt, nt))
                + 1j * rng.normal(scale=0.55, size=(nc, nt, nt))
            )
            B_0 = jnp.asarray(
                rng.normal(scale=0.4, size=(nt, nt))
                + 1j * rng.normal(scale=0.35, size=(nt, nt))
            )
            chi_1 = jnp.asarray(rng.normal(scale=0.5, size=(nc,)))
            chi_0 = jnp.asarray(0.23, dtype=jnp.float64)
            U = SpinSymmetricControlLayer(
                B_k=B_k,
                B_0=B_0,
                chi_1=chi_1,
                chi_0=chi_0,
                control_sites=ctrl,
                target_sites=targ,
                n_sites=L,
                control_mode=mode,
            )

            sl_ref = vqs.SpinSlater(down=V_dn[:, :n_dn], up=V_up[:, :n_up])
            can_ref = vqs.CanonicalSpinSlater(
                V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=x_up, n_dn=n_dn, n_up=n_up
            )

            H_dense = _dense_hubbard_matrix(H, n_dn, n_up)
            S2_dense = _dense_total_spin_squared_matrix(L, n_dn, n_up)

            # Build dense matrices for EVERY individual term category in PrelayerHubbardBreakdown!
            h_np = np.asarray(H.hopping)
            U_np = np.asarray(H.U)
            ctrl_set = set(ctrl)
            targ_set = set(targ)

            def _sub_H_dense(hop_filter, onsite_filter, u_filter):
                h_sub = np.zeros_like(h_np)
                for i in range(L):
                    if onsite_filter(i):
                        h_sub[i, i] = h_np[i, i]
                    for j in range(i + 1, L):
                        if hop_filter(i, j):
                            h_sub[i, j] = h_np[i, j]
                            h_sub[j, i] = h_np[j, i]
                u_sub = np.array([U_np[i] if u_filter(i) else 0.0 for i in range(L)])
                return _dense_hubbard_matrix(operator.Hubbard(jnp.asarray(h_sub), jnp.asarray(u_sub)), n_dn, n_up)

            M_onsite_ctrl = _sub_H_dense(lambda i, j: False, lambda i: i in ctrl_set, lambda i: False)
            M_targ_hops = _sub_H_dense(
                lambda i, j: i not in ctrl_set and j not in ctrl_set,
                lambda i: i not in ctrl_set,
                lambda i: False,
            )
            M_cc_hops = _sub_H_dense(
                lambda i, j: i in ctrl_set and j in ctrl_set, lambda i: False, lambda i: False
            )
            M_ct_hops = _sub_H_dense(
                lambda i, j: (i in ctrl_set) != (j in ctrl_set), lambda i: False, lambda i: False
            )
            M_doub_ctrl = _sub_H_dense(lambda i, j: False, lambda i: False, lambda i: i not in targ_set)
            M_doub_targ = _sub_H_dense(lambda i, j: False, lambda i: False, lambda i: i in targ_set)

            for ref_cur in (sl_ref, can_ref):
                st = vqs.NonGaussian(ref_cur, U)
                rho, sd, su, _, _, _ = _dense_state_rho(st)

                # 1. Term-by-term breakdown match vs dense Fock (< 1e-12)
                bd = fock_hubbard.prelayer_hubbard_expectation(H, st, return_breakdown=True)
                assert_allclose(bd.total, np.trace(rho @ H_dense).real, atol=1e-12)
                assert_allclose(bd.onsite_control, np.trace(rho @ M_onsite_ctrl).real, atol=1e-12)
                assert_allclose(bd.target_hops_and_onsite, np.trace(rho @ M_targ_hops).real, atol=1e-12)
                assert_allclose(bd.control_control_hops, np.trace(rho @ M_cc_hops).real, atol=1e-12)
                assert_allclose(bd.control_target_hops, np.trace(rho @ M_ct_hops).real, atol=1e-12)
                assert_allclose(bd.doublons_control, np.trace(rho @ M_doub_ctrl).real, atol=1e-12)
                assert_allclose(bd.doublons_target, np.trace(rho @ M_doub_targ).real, atol=1e-12)

                # 2. Full 1-RDM, density covariances, and total spin S^2 vs dense Fock (< 1e-12)
                P_dn, P_up = fock_hubbard.prelayer_one_body_density(st)
                cov_dn, cov_up, cov_du = fock_hubbard.prelayer_density_correlations(st)
                P_dn_d, P_up_d, cov_dn_d, cov_up_d, cov_du_d = _dense_1rdm_and_covs(
                    rho, sd, su, L, n_dn, n_up
                )
                assert_allclose(P_dn, P_dn_d, atol=1e-12)
                assert_allclose(P_up, P_up_d, atol=1e-12)
                assert_allclose(cov_dn, cov_dn_d, atol=1e-12)
                assert_allclose(cov_up, cov_up_d, atol=1e-12)
                assert_allclose(cov_du, cov_du_d, atol=1e-12)
                # Kinetic + onsite self-consistency: Tr(h (P_dn + P_up)) == sum of one-body terms!
                one_body_from_P = jnp.sum(H.hopping * (P_dn + P_up).mT).real
                one_body_from_bd = (
                    bd.onsite_control
                    + bd.target_hops_and_onsite
                    + bd.control_control_hops
                    + bd.control_target_hops
                )
                assert_allclose(one_body_from_P, one_body_from_bd, atol=1e-12)

                s2_got = fock_hubbard.total_spin_squared(st)
                assert_allclose(s2_got, np.trace(rho @ S2_dense).real, atol=1e-12)

                # 3. hamiltonian_action & local_energy match dense (< 1e-12), stale_control fails!
                if n_dn in (1, 2) and n_up in (1, 2):
                    if isinstance(ref_cur, vqs.SpinSlater) or (ctrl == (2, 0) and n_up == 1):
                        E_act = _exact_full_fock_energy_via_action(H, st, stale_control=False)
                        assert_allclose(E_act.real, bd.total, atol=1e-12)
                        assert abs(float(E_act.imag)) < 1e-12
                    if isinstance(ref_cur, vqs.SpinSlater):
                        psi_v, Hpsi_v = fock_hubbard.hamiltonian_action(H, st, sd, su)
                        eloc_v = fock_hubbard.local_energy(H, st, sd, su)
                        assert_allclose(eloc_v * psi_v, Hpsi_v, atol=1e-12)
                        E_stale = _exact_full_fock_energy_via_action(H, st, stale_control=True)
                        assert float(jnp.abs(E_stale - E_act)) > 0.05

        # 4. Conditional vs Independent contraction comparison (null control == 0 error; active control > 0 error!)
        sl_22 = vqs.SpinSlater(down=V_dn[:, :2], up=V_up[:, :2])
        can_22 = vqs.CanonicalSpinSlater(
            V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=x_up, n_dn=2, n_up=2
        )
        B_0_nz = jnp.asarray(rng.normal(scale=0.6, size=(2, 2)) + 1j * rng.normal(scale=0.6, size=(2, 2)))
        U_null = SpinSymmetricControlLayer(
            B_k=jnp.zeros((2, 2, 2), dtype=jnp.complex128),
            B_0=B_0_nz,
            chi_1=jnp.zeros((2,), dtype=jnp.float64),
            chi_0=jnp.asarray(0.41, dtype=jnp.float64),
            control_sites=(2, 0),
            target_sites=(3, 1),
            n_sites=L,
            control_mode="charge",
        )
        U_active = SpinSymmetricControlLayer(
            B_k=jnp.asarray(
                rng.normal(scale=0.9, size=(2, 2, 2)) + 1j * rng.normal(scale=0.7, size=(2, 2, 2))
            ),
            B_0=B_0_nz,
            chi_1=jnp.array([0.45, -0.35], dtype=jnp.float64),
            chi_0=jnp.asarray(0.41, dtype=jnp.float64),
            control_sites=(2, 0),
            target_sites=(3, 1),
            n_sites=L,
            control_mode="charge",
        )

        for ref_cur in (sl_22, can_22):
            # Null control (R_B independent of n_A, even with B_0 != 0): EXACT agreement on every term!
            cmp_null = fock_hubbard.compare_conditional_vs_independent(H, vqs.NonGaussian(ref_cur, U_null))
            for field_name in cmp_null.difference._fields:
                assert_allclose(getattr(cmp_null.difference, field_name), 0.0, atol=1e-13)

            # Active control: exact conditional matches dense Fock, while independent shows quantitative error!
            st_act = vqs.NonGaussian(ref_cur, U_active)
            cmp_act = fock_hubbard.compare_conditional_vs_independent(H, st_act)
            rho_act, _, _, _, _, _ = _dense_state_rho(st_act)
            H_d22 = _dense_hubbard_matrix(H, 2, 2)
            assert_allclose(cmp_act.conditional.total, np.trace(rho_act @ H_d22).real, atol=1e-12)
            assert abs(float(cmp_act.difference.total)) > 0.05
            assert abs(float(cmp_act.difference.target_hops_and_onsite)) > 1e-3
            assert abs(float(cmp_act.difference.control_target_hops)) > 1e-3
            assert abs(float(cmp_act.difference.doublons_target)) > 1e-3

        # 5. Smooth AD gradients through prelayer_hubbard_expectation (Peierls phase phi & generator B_k)
        st_ad_sl = vqs.NonGaussian(sl_22, U_active)
        st_ad_can = vqs.NonGaussian(can_22, U_active)

        @jax.jit
        def E_sl_phi(phi):
            return fock_hubbard.prelayer_hubbard_expectation(make_peierls_hubbard(phi), st_ad_sl)

        @jax.jit
        def E_can_phi(phi):
            return fock_hubbard.prelayer_hubbard_expectation(make_peierls_hubbard(phi), st_ad_can)

        h_fd = 1e-6
        for fn in (E_sl_phi, E_can_phi):
            g_ad = jax.grad(fn)(phi0)
            g_fd = (fn(phi0 + h_fd) - fn(phi0 - h_fd)) / (2.0 * h_fd)
            assert jnp.isfinite(g_ad)
            assert abs(float(g_ad)) > 0.05
            assert_allclose(g_ad, g_fd, atol=1e-8)

        # Gradient w.r.t. real parameter scaling B_k
        @jax.jit
        def E_of_scale(lam):
            U_s = SpinSymmetricControlLayer(
                B_k=lam * U_active.B_k,
                B_0=U_active.B_0,
                chi_1=lam * U_active.chi_1,
                chi_0=U_active.chi_0,
                control_sites=U_active.control_sites,
                target_sites=U_active.target_sites,
                n_sites=L,
                control_mode="charge",
            )
            return fock_hubbard.prelayer_hubbard_expectation(H, vqs.NonGaussian(can_22, U_s))

        lam0 = jnp.asarray(0.7, dtype=jnp.float64)
        g_lam_ad = jax.grad(E_of_scale)(lam0)
        g_lam_fd = (E_of_scale(lam0 + h_fd) - E_of_scale(lam0 - h_fd)) / (2.0 * h_fd)
        assert jnp.isfinite(g_lam_ad)
        assert_allclose(g_lam_ad, g_lam_fd, atol=1e-8)


# ---------------------------------------------------------------------------
# Criterion 3: Guardrails, fast_path_certificate, and larger-lattice cross-checks
# (9-site chain and 2x7 = 14-site Hubbard ladder with ZERO dense Fock space)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion3_guardrails_fast_path_certificate_and_large_lattice_crosscheck():
    """Verify disjoint-support guardrails, fast_path_certificate, and 9-site chain + 2x7 ladder cross-checks."""
    with jax.enable_x64():
        # 1. Explicit guardrails rejecting invalid supports, modes, shapes, and API misuse
        with pytest.raises(ValueError, match="strictly disjoint"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(1, 2))
        with pytest.raises(ValueError, match="duplicate"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 0), target_sites=(2, 3))
        with pytest.raises(ValueError, match="duplicate"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(2, 2))
        with pytest.raises(ValueError, match="out of range"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 4), target_sites=(2, 3))
        with pytest.raises(ValueError, match="out of range"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(-1, 3))
        with pytest.raises(ValueError, match="control_mode"):
            SpinSymmetricControlLayer(
                n_sites=4, control_sites=(0, 1), target_sites=(2, 3), control_mode="invalid"
            )
        with pytest.raises(ValueError, match="B_k must have trailing shape"):
            SpinSymmetricControlLayer(
                B_k=jnp.zeros((2, 3, 3)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).target_rotation_matrix(jnp.array([1, 0]))
        with pytest.raises(ValueError, match="B_0 must have trailing shape"):
            SpinSymmetricControlLayer(
                B_0=jnp.zeros((3, 3)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).target_rotation_matrix(jnp.array([1, 0]))
        with pytest.raises(ValueError, match="chi_1 must have trailing axis"):
            SpinSymmetricControlLayer(
                chi_1=jnp.zeros((3,)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).phase_from_control(jnp.array([1, 0]), jnp.array([0, 1]))

        # Misuse guardrails: directed-only routines reject SpinSymmetricControlLayer; large |A| guard fires!
        W4 = jnp.eye(4, 2, dtype=jnp.float64)
        st4 = vqs.NonGaussian(vqs.SpinSlater(W4, W4), SpinSymmetricControlLayer.singlet_witness())
        H4 = operator.Hubbard(jnp.zeros((4, 4)), 1.0)
        with pytest.raises(TypeError, match="prelayer_hubbard_expectation"):
            fock_hubbard.down_marginal_energy(H4, st4, jnp.array([1, 1, 0, 0]))
        with pytest.raises(TypeError, match="prelayer_density_correlations"):
            fock_hubbard.exact_density_correlations_down(st4)
        with pytest.raises(ValueError, match="max_exact_control_sites"):
            fock_hubbard.prelayer_hubbard_expectation(H4, st4, max_exact_control_sites=1)

        # 2. fast_path_certificate accuracy across zero, singlet_witness, and opposite_spin layers
        U_z = SpinSymmetricControlLayer.zero(6, control_sites=(0, 1), target_sites=(2, 3, 4))
        cert_z = U_z.fast_path_certificate()
        assert isinstance(cert_z, FastPathCertificate)
        assert cert_z.control_sites == (0, 1)
        assert cert_z.target_sites == (2, 3, 4)
        assert cert_z.spectator_sites == (5,)
        assert cert_z.disjoint_supports is True
        assert cert_z.control_mode == "charge"
        assert cert_z.n_sites == 6 and cert_z.n_control == 2 and cert_z.n_target == 3
        assert cert_z.generator_rank == 0
        assert cert_z.control_coupling_rank == 0
        assert cert_z.is_unitary is True
        assert cert_z.preserves_entropy is True
        assert cert_z.preserves_particle_numbers is True
        assert cert_z.preserves_spin_exchange is True
        assert cert_z.preserves_su2_spin is True
        assert cert_z.post_layer_is_single_determinant is False
        assert cert_z.supports_exact_prelayer_pullback is True
        assert cert_z.supports_exact_joint_sampling is True

        cert_wit = SpinSymmetricControlLayer.singlet_witness().fast_path_certificate()
        assert cert_wit.generator_rank == 2
        assert cert_wit.control_coupling_rank == 1
        assert cert_wit.preserves_su2_spin is True
        assert cert_wit.post_layer_is_single_determinant is False

        cert_opp = SpinSymmetricControlLayer.singlet_witness(
            control_mode="opposite_spin"
        ).fast_path_certificate()
        assert cert_opp.preserves_spin_exchange is True
        assert cert_opp.preserves_su2_spin is False
        assert cert_opp.post_layer_is_single_determinant is False

        # 3. Larger-lattice pre-layer cross-check #1: 9-site complex Peierls Hubbard chain (|A|=2, |B|=7)
        L9 = 9
        t_bond = -jnp.exp(0.25j)
        h9 = jnp.zeros((L9, L9), dtype=jnp.complex128)
        for i in range(L9 - 1):
            h9 = h9.at[i, i + 1].set(t_bond).at[i + 1, i].set(jnp.conj(t_bond))
        H9 = operator.Hubbard(h9, 4.0)

        # Closed-shell SU(2) singlet Slater (n_dn=n_up=4) AND thermal CanonicalSpinSlater on 9 sites
        _, V9 = jnp.linalg.eigh(h9)
        sl9 = vqs.SpinSlater(down=V9[:, :4], up=V9[:, :4])
        can9 = vqs.CanonicalSpinSlater.thermal_fermi_sea(h9, n_dn=4, n_up=4, beta=1.5)

        ctrl9 = (0, 1)
        targ9 = tuple(range(2, L9))
        U9_zero = SpinSymmetricControlLayer.zero(L9, ctrl9, targ9)
        assert_allclose(
            fock_hubbard.prelayer_hubbard_expectation(H9, vqs.NonGaussian(sl9, U9_zero)),
            sl9.expect(H9),
            atol=1e-12,
        )
        assert_allclose(
            fock_hubbard.prelayer_hubbard_expectation(H9, vqs.NonGaussian(can9, U9_zero)),
            can9.expect(H9),
            atol=1e-12,
        )

        # Build a charge-controlled layer mixing target orbitals strongly to induce positive same-spin covariance
        B_k9 = jnp.zeros((2, 7, 7), dtype=jnp.complex128)
        th9 = 0.55
        for k in range(6):
            val = th9 * jnp.exp(0.15j * k)
            B_k9 = B_k9.at[0, k, k + 1].set(val).at[0, k + 1, k].set(-jnp.conj(val))
            B_k9 = B_k9.at[1, k, k + 1].set(-val).at[1, k + 1, k].set(jnp.conj(val))
        U9 = SpinSymmetricControlLayer(
            B_k=B_k9,
            chi_1=jnp.array([0.2, -0.2], dtype=jnp.float64),
            control_sites=ctrl9,
            target_sites=targ9,
            n_sites=L9,
            control_mode="charge",
        )
        st9_sl = vqs.NonGaussian(sl9, U9)
        st9_can = vqs.NonGaussian(can9, U9)

        # Exact symmetry, non-Slater defect, positive same-spin covariance, and MC cross-check on 9 sites!
        diag9 = fock_hubbard.spin_balance_diagnostics(st9_sl)
        assert_allclose(diag9.n_dn, 4.0, atol=1e-12)
        assert_allclose(diag9.n_up, 4.0, atol=1e-12)
        assert_allclose(diag9.spin_imbalance, 0.0, atol=1e-13)
        assert_allclose(diag9.total_spin_squared, 0.0, atol=1e-12)
        assert float(diag9.one_rdm_idempotency_defect_dn) > 0.05

        cov_dn9, cov_up9, cov_du9 = fock_hubbard.prelayer_density_correlations(st9_sl)
        assert_allclose(cov_dn9, cov_up9, atol=1e-13)
        assert_allclose(jnp.sum(cov_dn9, axis=-1), 0.0, atol=1e-12)
        assert_allclose(jnp.sum(cov_du9, axis=-1), 0.0, atol=1e-12)
        off9 = ~jnp.eye(L9, dtype=jnp.bool_)
        assert float(jnp.max(jnp.where(off9, cov_dn9, -jnp.inf))) > 0.01

        cmp9_sl = fock_hubbard.compare_conditional_vs_independent(H9, st9_sl)
        cmp9_can = fock_hubbard.compare_conditional_vs_independent(H9, st9_can)
        assert abs(float(cmp9_sl.difference.total)) > 0.01
        assert abs(float(cmp9_can.difference.total)) > 0.01
        assert_allclose(
            fock_hubbard.total_spin_squared(st9_can),
            fock_hubbard.total_spin_squared(can9),
            atol=1e-12,
        )

        # Independent Monte Carlo cross-check via sample_joint + local_energy on 9-site chain!
        mc_draws = jax.jit(lambda k: U9.sample_joint(k, sl9, n_samples=2500))(jax.random.PRNGKey(1909))
        elocs = jax.jit(lambda sd, su: fock_hubbard.local_energy(H9, st9_sl, sd, su))(
            mc_draws.s_dn_idx, mc_draws.s_up_idx
        )
        mc_mean = float(jnp.mean(elocs.real))
        mc_se = float(jnp.std(elocs.real) / math.sqrt(2500))
        assert abs(mc_mean - float(cmp9_sl.conditional.total)) < 4.0 * max(mc_se, 1e-2)

        # 4. Larger-lattice pre-layer cross-check #2: 2x7 = 14-site Hubbard ladder (Fock dim > 1.1e7!)
        nx, ny = 7, 2
        L14 = nx * ny
        h14 = jnp.zeros((L14, L14), dtype=jnp.complex128)
        for x in range(nx):
            for y in range(ny):
                idx = 2 * x + y
                if x + 1 < nx:
                    nbr = 2 * (x + 1) + y
                    t_x = -jnp.exp(0.15j * (1 if y == 0 else -1))
                    h14 = h14.at[idx, nbr].set(t_x).at[nbr, idx].set(jnp.conj(t_x))
                if y + 1 < ny:
                    nbr = 2 * x + (y + 1)
                    h14 = h14.at[idx, nbr].set(-1.0).at[nbr, idx].set(-1.0)
        H14 = operator.Hubbard(h14, 4.0)
        _, V14 = jnp.linalg.eigh(h14)
        sl14 = vqs.SpinSlater(down=V14[:, :7], up=V14[:, :7])

        ctrl14 = (0, 1)
        targ14 = tuple(range(2, L14))
        U14_zero = SpinSymmetricControlLayer.zero(L14, ctrl14, targ14)
        assert_allclose(
            fock_hubbard.prelayer_hubbard_expectation(H14, vqs.NonGaussian(sl14, U14_zero)),
            sl14.expect(H14),
            atol=1e-12,
        )

        # Charge-controlled rung & leg mixing on the 12-site target block B=(2..13)
        B_k14 = jnp.zeros((2, 12, 12), dtype=jnp.complex128)
        for rung in range(6):
            a, b = 2 * rung, 2 * rung + 1
            val = 0.65 * jnp.exp(0.1j * rung)
            B_k14 = B_k14.at[0, a, b].set(val).at[0, b, a].set(-jnp.conj(val))
            B_k14 = B_k14.at[1, a, b].set(-val).at[1, b, a].set(jnp.conj(val))
        U14 = SpinSymmetricControlLayer(
            B_k=B_k14,
            control_sites=ctrl14,
            target_sites=targ14,
            n_sites=L14,
            control_mode="charge",
        )
        st14 = vqs.NonGaussian(sl14, U14)

        bd14 = fock_hubbard.prelayer_hubbard_expectation(H14, st14, return_breakdown=True)
        P_dn14, P_up14 = fock_hubbard.prelayer_one_body_density(st14)
        one_body_P14 = jnp.sum(H14.hopping * (P_dn14 + P_up14).mT).real
        one_body_bd14 = (
            bd14.onsite_control
            + bd14.target_hops_and_onsite
            + bd14.control_control_hops
            + bd14.control_target_hops
        )
        assert_allclose(one_body_P14, one_body_bd14, atol=1e-12)
        assert_allclose(P_dn14, P_up14, atol=1e-13)

        diag14 = fock_hubbard.spin_balance_diagnostics(st14)
        assert_allclose(diag14.n_dn, 7.0, atol=1e-12)
        assert_allclose(diag14.n_up, 7.0, atol=1e-12)
        assert_allclose(diag14.spin_imbalance, 0.0, atol=1e-13)
        assert_allclose(diag14.total_spin_squared, 0.0, atol=1e-12)
        assert float(diag14.one_rdm_idempotency_defect_dn) > 0.05

        cov_dn14, cov_up14, _ = fock_hubbard.prelayer_density_correlations(st14)
        assert_allclose(cov_dn14, cov_up14, atol=1e-13)
        assert_allclose(jnp.sum(cov_dn14, axis=-1), 0.0, atol=1e-12)
        off14 = ~jnp.eye(L14, dtype=jnp.bool_)
        assert float(jnp.max(jnp.where(off14, cov_dn14, -jnp.inf))) > 0.01

        # Verify warm 14-site ladder pre-layer evaluation (zero dense Fock) completes in < 2s on CPU!
        t_warm = time.perf_counter()
        e14_warm = fock_hubbard.prelayer_hubbard_expectation(H14, st14)
        s2_14_warm = fock_hubbard.total_spin_squared(st14)
        cov14_warm = fock_hubbard.prelayer_density_correlations(st14)
        jax.block_until_ready((e14_warm, s2_14_warm, cov14_warm))
        assert time.perf_counter() - t_warm < 2.0
