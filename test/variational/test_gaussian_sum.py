"""Fock-space ED verification of LCGS Phase 2: GaussianSum, GaussianMixture, SymmetryProjectedState, and VarPro/FED minimizers."""

from __future__ import annotations

import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import flowngs as ng
from flowngs.minimizers import _border_hermitian, minimize_gaussian_sum, solve_generalized_eigen
from flowngs.operator import (
    BoseHubbard,
    Harmonic,
    Hubbard,
    QuadraticFermion,
    boson_density_density_word,
    boson_linear_word,
    boson_quadratic_word,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from flowngs.vqs import (
    BosonGaussian,
    BosonKet,
    Coherent,
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SpinSlater,
    SymmetryProjectedState,
    branch_overlap,
    project_parity,
    project_translation,
    project_u1_number,
)


# ---------------------------------------------------------------------------
# Exact Fock-space ED helpers (pure NumPy reference)
# ---------------------------------------------------------------------------


def _kron_all(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _boson_cov(X, K):
    X = np.asarray(X, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    return np.block([[X, X @ K], [K @ X, np.linalg.inv(X) + K @ X @ K]])


def _boson_fock_ops(n_max: int):
    """Exact 2-mode bosonic Fock operators in FlowNGS convention x = b + b†, p = i(b† - b)."""
    b1 = np.diag(np.sqrt(np.arange(1, n_max, dtype=np.float64)), 1).astype(np.complex128)
    bd1 = b1.conj().T
    I1 = np.eye(n_max, dtype=np.complex128)
    b = [np.kron(b1, I1), np.kron(I1, b1)]
    bd = [np.kron(bd1, I1), np.kron(I1, bd1)]
    n_ops = [bd[i] @ b[i] for i in range(2)]
    R = [b[i] + bd[i] for i in range(2)] + [1j * (bd[i] - b[i]) for i in range(2)]
    p1 = np.diag((-1.0) ** np.arange(n_max)).astype(np.complex128)
    parity = np.kron(p1, p1)
    return b, bd, n_ops, R, parity


def _boson_fock_ket(Delta_R, X, K, phase: float, n_max: int) -> np.ndarray:
    """Project `overlap.py` position wavefunction onto 2-mode Fock basis via Gauss-Hermite quadrature."""
    q, p = np.split(np.asarray(Delta_R, dtype=np.float64), 2)
    X = np.asarray(X, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    width = np.linalg.inv(X) - 1j * K

    y, w = np.polynomial.hermite.hermgauss(64)
    x = np.sqrt(2.0) * y
    phi = np.zeros((n_max, len(y)), dtype=np.float64)
    phi[0] = (2.0 * np.pi) ** (-0.25) * np.exp(-0.5 * y**2)
    if n_max > 1:
        phi[1] = x * phi[0]
    for n in range(1, n_max - 1):
        phi[n + 1] = (x * phi[n] - np.sqrt(n) * phi[n - 1]) / np.sqrt(n + 1)

    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    z = grid - q
    exponent = -0.25 * np.einsum("abi,ij,abj->ab", z, width, z) + 0.5j * np.einsum(
        "abi,i->ab", grid - 0.5 * q, p
    )
    psi_x = np.linalg.det(2.0 * np.pi * X) ** (-0.25) * np.exp(exponent + 1j * phase)
    w_x = np.sqrt(2.0) * w * np.exp(y**2)
    phi_w = phi * w_x[None, :]
    return (phi_w @ psi_x @ phi_w.T).reshape(-1)


def _fermion_fock_ops(N: int):
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sm = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    c = [_kron_all([sz] * j + [sm] + [I2] * (N - 1 - j)) for j in range(N)]
    cd = [op.conj().T for op in c]
    n_ops = [cd[j] @ c[j] for j in range(N)]
    vac = np.zeros(2**N, dtype=np.complex128)
    vac[0] = 1.0
    return c, cd, n_ops, vac


def _slater_ket_ed(U: np.ndarray, cd, vac: np.ndarray) -> np.ndarray:
    N, K = U.shape
    psi = vac.copy()
    for k in reversed(range(K)):
        dk_dag = sum(U[i, k] * cd[i] for i in range(N))
        psi = dk_dag @ psi
    return psi


def _hfb_ket_ed(U: np.ndarray, V: np.ndarray, cd, vac: np.ndarray) -> np.ndarray:
    N = U.shape[0]
    Z = (V @ np.linalg.inv(U)).conj()
    Z = 0.5 * (Z - Z.T)
    op = sum(0.5 * Z[i, j] * (cd[i] @ cd[j]) for i in range(N) for j in range(N))
    psi = vac.copy()
    term = vac.copy()
    for k in range(1, N // 2 + 2):
        term = (op @ term) / k
        psi = psi + term
    det_U = np.linalg.det(U)
    return (det_U.conj() / np.sqrt(abs(det_U))) * psi


def _density_matrix_ed(probs: np.ndarray, kets: list[np.ndarray]) -> np.ndarray:
    return sum(float(p) * np.outer(psi, psi.conj()) for p, psi in zip(probs, kets, strict=True))


def _vn_entropy_ed(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def _renyi2_entropy_ed(rho: np.ndarray) -> float:
    return float(-np.log(np.real(np.trace(rho @ rho))))


def _random_unitary(rng: np.random.Generator, n: int, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


# ---------------------------------------------------------------------------
# 1. Bosonic GaussianSum, GaussianMixture, and Parity Projection (N=2, n_max=16)
# ---------------------------------------------------------------------------


def test_boson_gaussian_sum_mixture_and_parity_vs_fock_ed():
    """Verify bosonic GaussianSum, GaussianMixture entropies, and parity projection against Fock ED."""
    with jax.enable_x64():
        n_max = 16
        b_ops, bd_ops, n_ops, R_ops, parity_ed = _boson_fock_ops(n_max)
        I_fock = np.eye(n_max**2, dtype=np.complex128)

        branch_specs = [
            (
                np.array([0.38, -0.27, 0.24, -0.31]),
                np.array([[1.18, 0.14], [0.14, 0.89]]),
                np.array([[0.18, -0.11], [-0.11, -0.15]]),
                0.45,
            ),
            (
                np.array([-0.33, 0.29, -0.21, 0.35]),
                np.array([[0.87, -0.13], [-0.13, 1.16]]),
                np.array([[-0.14, 0.19], [0.19, 0.12]]),
                -0.82,
            ),
            (
                np.array([0.14, 0.36, -0.34, -0.16]),
                np.array([[1.05, 0.09], [0.09, 0.94]]),
                np.array([[0.08, 0.15], [0.15, -0.21]]),
                1.17,
            ),
        ]

        kets_ed = []
        kets_ng = []
        for delta, X, K, phase in branch_specs:
            psi = _boson_fock_ket(delta, X, K, phase, n_max)
            assert abs(np.linalg.norm(psi) - 1.0) < 1e-11
            kets_ed.append(psi)
            kets_ng.append(
                BosonKet(
                    BosonGaussian(jnp.asarray(delta), jnp.asarray(_boson_cov(X, K))),
                    jnp.asarray(phase),
                )
            )

        coeffs = jnp.array([0.6 + 0.2j, -0.4 + 0.5j, 0.3 - 0.35j], dtype=jnp.complex128)
        gsum = GaussianSum.from_branches(coeffs, kets_ng)
        psi_sum_ed = sum(complex(coeffs[a]) * kets_ed[a] for a in range(3))

        h_quad = np.array(
            [
                [1.4, 0.18, 0.05, -0.07],
                [0.18, 1.1, -0.04, 0.06],
                [0.05, -0.04, 1.25, 0.12],
                [-0.07, 0.06, 0.12, 0.95],
            ]
        )
        f_lin = np.array([0.22, -0.19, 0.15, 0.27])
        g_cre = np.array([0.11 + 0.08j, -0.14 + 0.06j])
        t_hop = np.array([[0.3, -0.45 + 0.12j], [-0.45 - 0.12j, -0.2]])
        W_norm = np.array([[0.7, 0.25], [0.25, 0.5]])
        W_dd = np.array([[0.15, 0.3], [0.3, 0.2]])
        const = 0.41
        U_bh = np.array([0.85, 0.62])

        H_op = (
            boson_quadratic_word(jnp.asarray(h_quad), kind="boson_quadrature")
            + boson_linear_word(jnp.asarray(f_lin), kind="boson_quadrature_linear")
            + boson_linear_word(jnp.asarray(g_cre), kind="boson_creation")
            + boson_quadratic_word(jnp.asarray(t_hop), kind="boson_hopping")
            + boson_density_density_word(jnp.asarray(W_norm), normal_ordered=True)
            + boson_density_density_word(jnp.asarray(W_dd), normal_ordered=False)
            + const
        )
        H_harm = Harmonic(jnp.asarray(h_quad), jnp.asarray(f_lin), const)
        H_bh = BoseHubbard(jnp.asarray(t_hop), jnp.asarray(U_bh))

        H_ed = (
            sum(0.25 * h_quad[i, j] * (R_ops[i] @ R_ops[j]) for i in range(4) for j in range(4))
            + sum(f_lin[i] * R_ops[i] for i in range(4))
            + sum(g_cre[i] * bd_ops[i] + np.conj(g_cre[i]) * b_ops[i] for i in range(2))
            + sum(t_hop[i, j] * (bd_ops[i] @ b_ops[j]) for i in range(2) for j in range(2))
            + sum(
                0.5 * W_norm[i, j] * (bd_ops[i] @ bd_ops[j] @ b_ops[j] @ b_ops[i])
                for i in range(2)
                for j in range(2)
            )
            + sum(0.5 * W_dd[i, j] * (n_ops[i] @ n_ops[j]) for i in range(2) for j in range(2))
            + const * I_fock
        )
        H_harm_ed = (
            sum(0.25 * h_quad[i, j] * (R_ops[i] @ R_ops[j]) for i in range(4) for j in range(4))
            + sum(f_lin[i] * R_ops[i] for i in range(4))
            + const * I_fock
        )
        H_bh_ed = sum(
            t_hop[i, j] * (bd_ops[i] @ b_ops[j]) for i in range(2) for j in range(2)
        ) + sum(0.5 * U_bh[i] * (bd_ops[i] @ bd_ops[i] @ b_ops[i] @ b_ops[i]) for i in range(2))

        # Single compiled evaluation bundle for GaussianSum + chunked cross-check
        @jax.jit
        def eval_sum_bundle(st):
            S, H_mat = contraction.hamiltonian_matrix(H_op, st)
            S_c, H_c = contraction.hamiltonian_matrix(H_op, st, chunk_size=2)
            return (
                S,
                H_mat,
                S_c,
                H_c,
                st.norm_squared(),
                st.effective_rank(),
                st.normalize().norm_squared(),
                st.expect(H_op),
                st.expect(H_harm),
                st.expect(H_bh),
            )

        S_ng, H_ng, S_c, H_c, norm2, rank, norm2_n, E_op, E_harm, E_bh = eval_sum_bundle(gsum)
        S_ed = np.array([[np.vdot(kets_ed[a], kets_ed[b]) for b in range(3)] for a in range(3)])
        H_mat_ed = np.array(
            [[np.vdot(kets_ed[a], H_ed @ kets_ed[b]) for b in range(3)] for a in range(3)]
        )
        assert_allclose(S_ng, S_ed, atol=1e-11)
        assert_allclose(H_ng, H_mat_ed, atol=1e-10)
        assert_allclose(S_c, S_ng, atol=1e-15)
        assert_allclose(H_c, H_ng, atol=1e-14)
        assert_allclose(norm2, np.vdot(psi_sum_ed, psi_sum_ed).real, atol=1e-11)
        assert int(rank) == 3
        assert_allclose(norm2_n, 1.0, atol=1e-14)

        psi_n2 = np.vdot(psi_sum_ed, psi_sum_ed)
        assert_allclose(E_op, np.real(np.vdot(psi_sum_ed, H_ed @ psi_sum_ed) / psi_n2), atol=1e-10)
        assert_allclose(
            E_harm, np.real(np.vdot(psi_sum_ed, H_harm_ed @ psi_sum_ed) / psi_n2), atol=1e-10
        )
        assert_allclose(
            E_bh, np.real(np.vdot(psi_sum_ed, H_bh_ed @ psi_sum_ed) / psi_n2), atol=1e-10
        )

        # Duplicate branch drops effective rank from 3 -> 2
        gsum_dup = GaussianSum.from_branches(coeffs, [kets_ng[0], kets_ng[1], kets_ng[0]])
        assert int(eval_sum_bundle(gsum_dup)[5]) == 2

        # Coherent fast path matches general BosonGaussian at Gamma_b = I to < 1e-14
        coh_kets = [BosonKet(Coherent(jnp.asarray(sp[0])), jnp.asarray(sp[3])) for sp in branch_specs]
        gau_kets = [
            BosonKet(BosonGaussian(jnp.asarray(sp[0]), jnp.eye(4)), jnp.asarray(sp[3]))
            for sp in branch_specs
        ]
        assert_allclose(
            jax.jit(lambda s: s.expect(H_bh))(GaussianSum.from_branches(coeffs, coh_kets)),
            eval_sum_bundle(GaussianSum.from_branches(coeffs, gau_kets))[9],
            atol=1e-14,
        )

        # GaussianMixture: exact von Neumann entropy, Renyi-2 entropy, expectation, and finite grad
        weights = np.array([0.52, 0.31, 0.17])
        mix = GaussianMixture.from_weights(jnp.asarray(weights), kets_ng)
        assert not bool(mix.is_pure())

        @jax.jit
        def eval_mix_bundle(m):
            vn, g_vn = jax.value_and_grad(lambda x: x.entropy())(m)
            r2, g_r2 = jax.value_and_grad(lambda x: x.renyi2_entropy())(m)
            return vn, r2, m.expect(H_bh), m.expect(H_op), g_vn, g_r2

        vn, r2, E_mix_bh, E_mix_op, g_vn, g_r2 = eval_mix_bundle(mix)
        rho_ed = _density_matrix_ed(weights, kets_ed)
        assert_allclose(vn, _vn_entropy_ed(rho_ed), atol=1e-12)
        assert_allclose(r2, _renyi2_entropy_ed(rho_ed), atol=1e-12)
        assert_allclose(E_mix_bh, np.real(np.trace(rho_ed @ H_bh_ed)), atol=1e-10)
        assert_allclose(E_mix_op, np.real(np.trace(rho_ed @ H_ed)), atol=1e-10)
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(g_vn))
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(g_r2))

        # Bosonic Z2 parity projection (compile once, test both even & odd cat states)
        eval_parity = jax.jit(lambda st: (st.norm_squared(), st.expect(H_bh)))
        ket0, psi0_ed = kets_ng[0], kets_ed[0]
        for sector in (1, -1):
            proj = project_parity(ket0, sector=sector)
            norm_p, E_p = eval_parity(proj)
            psi_p = (0.5 * (I_fock + sector * parity_ed)) @ psi0_ed
            norm2_ed = np.real(np.vdot(psi_p, psi_p))
            E_p_ed = np.real(np.vdot(psi_p, H_bh_ed @ psi_p) / norm2_ed)
            assert_allclose(norm_p, norm2_ed, atol=1e-12)
            assert_allclose(E_p, E_p_ed, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Fermionic SlaterKet & SpinSlater GaussianSum + VarPro + Translation ED
# ---------------------------------------------------------------------------


def test_slater_and_spin_slater_gaussian_sum_varpro_and_translation_vs_fock_ed():
    """Verify SlaterKet (including rank-1/2 zero overlap), SpinSlater Hubbard + VarPro, and translation projection vs Fock ED."""
    with jax.enable_x64():
        # --- Part A: 4-site spinless t-V chain with M=4 SlaterKets (rank-1 & rank-2 orthogonal pairs!) ---
        N, K = 4, 2
        c, cd, n_ops, vac = _fermion_fock_ops(N)
        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128)
        V_mat = 1.6 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        V_full = V_mat + np.diag([0.3, -0.2, 0.4, -0.1])
        offset = np.array([-0.5, 0.25, -0.25, 0.5])

        H_tv_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_full), offset=jnp.asarray(offset))
            + 0.35
        )
        I16 = np.eye(2**N, dtype=np.complex128)
        H_tv_ed = (
            sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N))
            + sum(
                0.5 * V_full[i, j] * ((n_ops[i] + offset[i] * I16) @ (n_ops[j] + offset[j] * I16))
                for i in range(N)
                for j in range(N)
            )
            + 0.35 * I16
        )

        rng = np.random.default_rng(42)
        Q_orth = _random_unitary(rng, N, complex_val=True)
        U0 = Q_orth[:, [0, 1]]
        U1 = Q_orth[:, [0, 2]] @ _random_unitary(rng, K, complex_val=True)  # rank-1 S_{01} = 0
        U2 = Q_orth[:, [2, 3]] @ _random_unitary(rng, K, complex_val=True)  # rank-2 S_{02} = 0
        U3 = _random_unitary(rng, N, complex_val=True)[:, :K]

        slater_branches = [SlaterKet(jnp.asarray(U)) for U in (U0, U1, U2, U3)]
        kets_ed = [_slater_ket_ed(U, cd, vac) for U in (U0, U1, U2, U3)]
        coeffs = jnp.array([0.7, -0.5 + 0.3j, 0.4j, -0.6 - 0.2j], dtype=jnp.complex128)
        gsum_s = GaussianSum.from_branches(coeffs, slater_branches)

        H_bdg_mat = np.block([[t_mat, np.zeros((N, N))], [np.zeros((N, N)), -t_mat.T]])
        H_qf = QuadraticFermion(jnp.asarray(H_bdg_mat), constant=0.25)

        @jax.jit
        def eval_slater_bundle(st):
            S, H_m = contraction.hamiltonian_matrix(H_tv_op, st)
            S_c, H_c = contraction.hamiltonian_matrix(H_tv_op, st, chunk_size=3)
            return S, H_m, S_c, H_c, st.expect(H_tv_op), st.expect(H_qf)

        S_ng, H_ng, S_c, H_c, E_tv_ng, E_qf_ng = eval_slater_bundle(gsum_s)
        assert abs(complex(S_ng[0, 1])) < 1e-14
        assert abs(complex(S_ng[0, 2])) < 1e-14

        S_ed = np.array([[np.vdot(kets_ed[a], kets_ed[b]) for b in range(4)] for a in range(4)])
        H_ed_mat = np.array(
            [[np.vdot(kets_ed[a], H_tv_ed @ kets_ed[b]) for b in range(4)] for a in range(4)]
        )
        assert_allclose(S_ng, S_ed, atol=1e-13)
        assert_allclose(H_ng, H_ed_mat, atol=1e-13)
        assert_allclose(S_c, S_ng, atol=1e-15)
        assert_allclose(H_c, H_ng, atol=1e-15)

        psi_s_ed = sum(complex(coeffs[a]) * kets_ed[a] for a in range(4))
        psi_n2 = np.vdot(psi_s_ed, psi_s_ed)
        assert_allclose(E_tv_ng, np.real(np.vdot(psi_s_ed, H_tv_ed @ psi_s_ed) / psi_n2), atol=1e-13)
        H_qf_ed = (
            sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N))
            + (0.25 - 0.5 * np.trace(t_mat)) * I16
        )
        assert_allclose(E_qf_ng, np.real(np.vdot(psi_s_ed, H_qf_ed @ psi_s_ed) / psi_n2), atol=1e-13)

        # --- Part B: 4-site periodic ring translation projection (compiled once across all k) ---
        H_ring_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_mat))
        )
        H_ring_ed = sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N)) + sum(
            0.5 * V_mat[i, j] * (n_ops[i] @ n_ops[j]) for i in range(N) for j in range(N)
        )
        eval_trans = jax.jit(lambda st: (st.norm_squared(), st.expect(H_ring_op)))
        ket_ref, U_ref = slater_branches[3], U3
        for k_idx in range(N):
            proj_k = project_translation(ket_ref, lat, k_index=k_idx)
            norm_k, E_k = eval_trans(proj_k)
            k_val = float(lat.q_grid[k_idx, 0])
            psi_k_ed = np.zeros(2**N, dtype=np.complex128)
            for a in range(N):
                U_shift = np.roll(U_ref, shift=a, axis=0)
                psi_k_ed = psi_k_ed + (np.exp(1j * k_val * a) / N) * _slater_ket_ed(U_shift, cd, vac)
            norm2_ed = np.real(np.vdot(psi_k_ed, psi_k_ed))
            assert_allclose(norm_k, norm2_ed, atol=1e-13)
            if norm2_ed > 1e-10:
                E_k_ed = np.real(np.vdot(psi_k_ed, H_ring_ed @ psi_k_ed) / norm2_ed)
                assert_allclose(E_k, E_k_ed, atol=1e-13)

        # --- Part C: 4-site repulsive Hubbard (U=4) SpinSlater GaussianSum & VarPro ---
        c8, cd8, n8, vac8 = _fermion_fock_ops(2 * N)
        t_hub = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.float64)
        U_hub = 4.0
        H_hub = Hubbard(jnp.asarray(t_hub), U_hub)
        t_spin = np.block([[t_hub, np.zeros((N, N))], [np.zeros((N, N)), t_hub]])
        V_hub = np.zeros((2 * N, 2 * N), dtype=np.float64)
        for i in range(N):
            V_hub[i, N + i] = U_hub
            V_hub[N + i, i] = U_hub
        H_hub_sum = fermion_quadratic_word(jnp.asarray(t_spin)) + fermion_density_density_word(
            jnp.asarray(V_hub)
        )
        H_hub_ed = sum(
            t_hub[i, j] * (cd8[i] @ c8[j] + cd8[N + i] @ c8[N + j])
            for i in range(N)
            for j in range(N)
        ) + sum(U_hub * (n8[i] @ n8[N + i]) for i in range(N))

        spin_branches = []
        spin_kets_ed = []
        for _ in range(3):
            Ud = _random_unitary(rng, N, complex_val=False)[:, :2]
            Uu = _random_unitary(rng, N, complex_val=False)[:, :2]
            spin_branches.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))
            U_full = np.block([[Ud, np.zeros((N, 2))], [np.zeros((N, 2)), Uu]])
            spin_kets_ed.append(_slater_ket_ed(U_full, cd8, vac8))

        c_spin = jnp.array([0.8, -0.5, 0.4], dtype=jnp.float64)
        gsum_hub = GaussianSum.from_branches(c_spin, spin_branches)
        psi_hub_ed = sum(float(c_spin[a]) * spin_kets_ed[a] for a in range(3))
        E_hub_ed = np.real(np.vdot(psi_hub_ed, H_hub_ed @ psi_hub_ed) / np.vdot(psi_hub_ed, psi_hub_ed))

        eval_hub = jax.jit(lambda st: (st.expect(H_hub), st.expect(H_hub_sum)))
        E_h1, E_h2 = eval_hub(gsum_hub)
        assert_allclose(E_h1, E_hub_ed, atol=1e-13)
        assert_allclose(E_h2, E_hub_ed, atol=1e-13)

        # Single-Slater UHF baseline vs M=3 VarPro optimization
        uhf_init = GaussianSum.from_branches(jnp.array([1.0]), [spin_branches[0]])
        uhf_sol = jax.jit(
            lambda st: minimize_gaussian_sum(H_hub, st, strategy="varpro", tol=1e-9, max_steps=150)
        )(uhf_init)
        E_uhf = float(uhf_sol.value)

        varpro_sol = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_hub, st, strategy="varpro", tol=1e-7, max_steps=120, lr=0.15
            )
        )(gsum_hub)
        E_varpro = float(varpro_sol.value)
        assert_allclose(eval_hub(varpro_sol.x)[0], E_varpro, atol=1e-13)
        assert E_varpro < float(E_h1)
        assert E_varpro < E_uhf - 0.1

        # Verify SpinSlater branches stayed strictly orthonormal
        dn_opt, up_opt = varpro_sol.x.branches.down, varpro_sol.x.branches.up
        I2_b = jnp.broadcast_to(jnp.eye(2), (3, 2, 2))
        assert_allclose(dn_opt.conj().mT @ dn_opt, I2_b, atol=1e-13)
        assert_allclose(up_opt.conj().mT @ up_opt, I2_b, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Paired HFBKet GaussianSum, U(1) / Parity / Translation, & GaussianMixture ED
# ---------------------------------------------------------------------------


def test_hfb_gaussian_sum_u1_parity_translation_and_mixture_vs_fock_ed():
    """Verify paired HFBKet GaussianSum, O(Q) U(1)/parity/translation projections, and GaussianMixture vs Fock ED."""
    with jax.enable_x64():
        N = 4
        c, cd, n_ops, vac = _fermion_fock_ops(N)
        I16 = np.eye(2**N, dtype=np.complex128)
        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128) - 0.3 * np.eye(N)
        V_mat = 1.4 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        Delta = np.array(
            [
                [0.0, 0.35 + 0.1j, 0.0, -0.35 - 0.1j],
                [-0.35 - 0.1j, 0.0, 0.35 + 0.1j, 0.0],
                [0.0, -0.35 - 0.1j, 0.0, 0.35 + 0.1j],
                [0.35 + 0.1j, 0.0, -0.35 - 0.1j, 0.0],
            ],
            dtype=np.complex128,
        )

        H_tv_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_mat))
        )
        H_tv_ed = sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N)) + sum(
            0.5 * V_mat[i, j] * (n_ops[i] @ n_ops[j]) for i in range(N) for j in range(N)
        )
        H_pair_op = H_tv_op + fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing")
        H_pair_ed = H_tv_ed + 0.5 * sum(
            Delta[i, j] * (cd[i] @ cd[j]) + np.conj(Delta[i, j]) * (c[j] @ c[i])
            for i in range(N)
            for j in range(N)
        )

        rng = np.random.default_rng(77)
        hfb_branches = []
        hfb_kets_ed = []
        for _ in range(3):
            A = rng.normal(scale=0.65, size=(N, N)) + 1j * rng.normal(scale=0.55, size=(N, N))
            ket = HFBKet.from_thouless(jnp.asarray(0.5 * (A - A.T)))
            hfb_branches.append(ket)
            hfb_kets_ed.append(_hfb_ket_ed(np.asarray(ket.U), np.asarray(ket.V), cd, vac))

        coeffs = jnp.array([0.65 - 0.2j, -0.45 + 0.35j, 0.5 + 0.4j], dtype=jnp.complex128)
        gsum_hfb = GaussianSum.from_branches(coeffs, hfb_branches)
        weights = np.array([0.45, 0.35, 0.20])
        mix_hfb = GaussianMixture.from_weights(jnp.asarray(weights), hfb_branches)

        # Compile HFB sum + mixture bundle ONCE
        @jax.jit
        def eval_hfb_sum_and_mix(gs, gm):
            S, H_m = contraction.hamiltonian_matrix(H_pair_op, gs)
            return (
                S,
                H_m,
                gs.expect(H_tv_op),
                gs.expect(H_pair_op),
                gm.entropy(),
                gm.renyi2_entropy(),
                gm.expect(H_tv_op),
                gm.expect(H_pair_op),
            )

        S_ng, H_ng, E_tv_ng, E_pair_ng, vn_ng, r2_ng, E_mix_tv, E_mix_pair = eval_hfb_sum_and_mix(
            gsum_hfb, mix_hfb
        )
        S_ed = np.array(
            [[np.vdot(hfb_kets_ed[a], hfb_kets_ed[b]) for b in range(3)] for a in range(3)]
        )
        H_pair_mat_ed = np.array(
            [
                [np.vdot(hfb_kets_ed[a], H_pair_ed @ hfb_kets_ed[b]) for b in range(3)]
                for a in range(3)
            ]
        )
        assert_allclose(S_ng, S_ed, atol=1e-13)
        assert_allclose(H_ng, H_pair_mat_ed, atol=1e-13)

        psi_ed = sum(complex(coeffs[a]) * hfb_kets_ed[a] for a in range(3))
        psi_n2 = np.vdot(psi_ed, psi_ed)
        assert_allclose(E_tv_ng, np.real(np.vdot(psi_ed, H_tv_ed @ psi_ed) / psi_n2), atol=1e-13)
        assert_allclose(E_pair_ng, np.real(np.vdot(psi_ed, H_pair_ed @ psi_ed) / psi_n2), atol=1e-13)

        rho_ed = _density_matrix_ed(weights, hfb_kets_ed)
        assert_allclose(vn_ng, _vn_entropy_ed(rho_ed), atol=1e-13)
        assert_allclose(r2_ng, _renyi2_entropy_ed(rho_ed), atol=1e-13)
        assert_allclose(E_mix_tv, np.real(np.trace(rho_ed @ H_tv_ed)), atol=1e-13)
        assert_allclose(E_mix_pair, np.real(np.trace(rho_ed @ H_pair_ed)), atol=1e-13)

        # O(Q) U(1) particle-number projection on N=4 (compile ONCE, verify n_target=0, 2, 4)
        N_op_ed = sum(n_ops)
        diag_n = np.round(np.real(np.diag(N_op_ed))).astype(int)
        ket0, psi0_ed = hfb_branches[0], hfb_kets_ed[0]
        eval_sym_tv = jax.jit(lambda st: (st.norm_squared(), st.expect(H_tv_op)))
        for n_target in (0, 2, 4):
            proj_n = project_u1_number(ket0, n_target=n_target, n_quad=16)
            norm_n, E_n = eval_sym_tv(proj_n)
            psi_n_ed = np.diag((diag_n == n_target).astype(np.complex128)) @ psi0_ed
            norm2_ed = np.real(np.vdot(psi_n_ed, psi_n_ed))
            E_n_ed = np.real(np.vdot(psi_n_ed, H_tv_ed @ psi_n_ed) / norm2_ed)
            assert_allclose(norm_n, norm2_ed, atol=1e-13)
            assert_allclose(E_n, E_n_ed, atol=1e-13)

        # Also verify U(1) particle-number projection on ODD mode count N=3 (no e^{-i N phi} defect!)
        N_odd = 3
        c3, cd3, n3, vac3 = _fermion_fock_ops(N_odd)
        A3 = rng.normal(scale=0.7, size=(N_odd, N_odd)) + 1j * rng.normal(scale=0.5, size=(N_odd, N_odd))
        ket3 = HFBKet.from_thouless(jnp.asarray(0.5 * (A3 - A3.T)))
        psi3_ed = _hfb_ket_ed(np.asarray(ket3.U), np.asarray(ket3.V), cd3, vac3)
        lat3 = ng.lattice.PeriodicLattice.chain(N_odd)
        t3 = np.asarray(lat3.hopping_matrix(t=1.0), dtype=np.complex128)
        V3 = 1.2 * np.asarray(lat3.adjacency_matrix(), dtype=np.float64)
        H3_op = fermion_quadratic_word(jnp.asarray(t3)) + fermion_density_density_word(jnp.asarray(V3))
        H3_ed = sum(t3[i, j] * (cd3[i] @ c3[j]) for i in range(N_odd) for j in range(N_odd)) + sum(
            0.5 * V3[i, j] * (n3[i] @ n3[j]) for i in range(N_odd) for j in range(N_odd)
        )
        diag_n3 = np.round(np.real(np.diag(sum(n3)))).astype(int)
        eval_sym3 = jax.jit(lambda st: (st.norm_squared(), st.expect(H3_op)))
        for n_t in (0, 2):
            proj3 = project_u1_number(ket3, n_target=n_t, n_quad=12)
            norm3, E3 = eval_sym3(proj3)
            psi3_p = np.diag((diag_n3 == n_t).astype(np.complex128)) @ psi3_ed
            norm3_ed = np.real(np.vdot(psi3_p, psi3_p))
            E3_ed = np.real(np.vdot(psi3_p, H3_ed @ psi3_p) / norm3_ed)
            assert_allclose(norm3, norm3_ed, atol=1e-13)
            assert_allclose(E3, E3_ed, atol=1e-13)

        # O(Q) Z2 parity projection on HFBKet (Q=2)
        parity_ed = np.diag((-1.0) ** diag_n).astype(np.complex128)
        proj_p = project_parity(ket0, sector=1)
        norm_p, E_p = eval_sym_tv(proj_p)
        psi_p_ed = (0.5 * (I16 + parity_ed)) @ psi0_ed
        assert_allclose(norm_p, np.real(np.vdot(psi_p_ed, psi_p_ed)), atol=1e-13)
        assert_allclose(
            E_p,
            np.real(np.vdot(psi_p_ed, H_tv_ed @ psi_p_ed) / np.vdot(psi_p_ed, psi_p_ed)),
            atol=1e-13,
        )
        assert_allclose(project_parity(ket0, sector=-1).norm_squared(), 0.0, atol=1e-14)

        # O(Q) Translation projection on HFBKet (even N=4 where shift a=1 has det(P_1) = -1!)
        U0_np, V0_np = np.asarray(ket0.U), np.asarray(ket0.V)
        for k_idx in (0, 1, 2):
            proj_t = project_translation(ket0, lat, k_index=k_idx)
            norm_t, E_t = eval_sym_tv(proj_t)
            k_val = float(lat.q_grid[k_idx, 0])
            psi_tk_ed = np.zeros(2**N, dtype=np.complex128)
            for a in range(N):
                idx = (np.arange(N) - a) % N
                U_a = U0_np[np.ix_(idx, idx)]
                V_a = V0_np[np.ix_(idx, idx)]
                psi_tk_ed = psi_tk_ed + (np.exp(1j * k_val * a) / N) * _hfb_ket_ed(U_a, V_a, cd, vac)
            norm_tk_ed = np.real(np.vdot(psi_tk_ed, psi_tk_ed))
            assert_allclose(norm_t, norm_tk_ed, atol=1e-13)
            if norm_tk_ed > 1e-10:
                E_tk_ed = np.real(np.vdot(psi_tk_ed, H_tv_ed @ psi_tk_ed) / norm_tk_ed)
                assert_allclose(E_t, E_tk_ed, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Incremental row_matrix_elements, greedy_fed, solve_generalized_eigen, & Contracts
# ---------------------------------------------------------------------------


def test_incremental_row_update_greedy_fed_and_generalized_eigen():
    """Verify O(M) incremental updates (<1e-14), monotonic greedy_fed growth, and jit-safe generalized eigen."""
    with jax.enable_x64():
        # --- Generalized eigenvalue solver under jit (positive & rank-deficient S) ---
        jit_geig = jax.jit(solve_generalized_eigen)
        S_def = jnp.array(
            [[1.0, 0.4, 1.0], [0.4, 1.0, 0.4], [1.0, 0.4, 1.0]], dtype=jnp.float64
        )
        H_pos = jnp.array(
            [[3.5, 1.1, 3.5], [1.1, 2.8, 1.1], [3.5, 1.1, 3.5]], dtype=jnp.float64
        )
        E_pos, c_pos = jit_geig(H_pos, S_def)
        E_ref, _ = jit_geig(H_pos[:2, :2], S_def[:2, :2])
        assert_allclose(E_pos, E_ref, atol=1e-13)
        assert_allclose(jnp.real(jnp.vdot(c_pos, S_def @ c_pos)), 1.0, atol=1e-13)
        assert_allclose(jnp.real(jnp.vdot(c_pos, H_pos @ c_pos)), E_pos, atol=1e-13)

        # --- Incremental row_matrix_elements vs full hamiltonian_matrix (<1e-14) ---
        N, K = 6, 3
        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = lat.hopping_matrix(t=1.0)
        V_mat = 2.5 * lat.adjacency_matrix()
        H_tv = fermion_quadratic_word(t_mat) + fermion_density_density_word(V_mat)

        rng = np.random.default_rng(123)
        b_list = [
            SlaterKet(jnp.asarray(_random_unitary(rng, N, complex_val=True)[:, :K]))
            for _ in range(4)
        ]
        st_3 = GaussianSum.from_branches(jnp.ones((3,), dtype=jnp.complex128), b_list[:3])
        st_4 = GaussianSum.from_branches(jnp.ones((4,), dtype=jnp.complex128), b_list)

        @jax.jit
        def check_inc(s3, s4, nb):
            S_3, H_3 = contraction.hamiltonian_matrix(H_tv, s3)
            s_vec, h_vec = contraction.row_matrix_elements(H_tv, s3, nb)
            s_diag = branch_overlap(nb, nb)
            h_diag = contraction.matrix_element(H_tv, nb, nb)
            S_inc = _border_hermitian(S_3, s_vec, s_diag)
            H_inc = _border_hermitian(H_3, h_vec, h_diag)
            S_full, H_full = contraction.hamiltonian_matrix(H_tv, s4)
            return S_inc, H_inc, S_full, H_full, s3.row_overlap(nb), s_vec

        S_inc, H_inc, S_full, H_full, row_ov, s_vec = check_inc(st_3, st_4, b_list[3])
        assert_allclose(S_inc, S_full, atol=1e-14)
        assert_allclose(H_inc, H_full, atol=1e-14)
        assert_allclose(row_ov, s_vec, atol=1e-14)

        # --- Greedy FED monotonic decrease M=1 -> 2 -> 3 on 6-site interacting t-V chain ---
        fs = SlaterKet.fermi_sea(t_mat, n_occ=K)
        sol_1 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_tv, st, strategy="greedy_fed", tol=1e-8, max_steps=100, lr=0.15
            )
        )(GaussianSum.from_branches(jnp.array([1.0]), [fs]))
        sol_2 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_tv,
                st,
                strategy="greedy_fed",
                target_branches=2,
                freeze_init=True,
                tol=1e-8,
                max_steps=100,
                lr=0.15,
                seed=5,
            )
        )(sol_1.x)
        sol_3 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_tv,
                st,
                strategy="greedy_fed",
                target_branches=3,
                freeze_init=True,
                tol=1e-8,
                max_steps=100,
                lr=0.15,
                seed=11,
            )
        )(sol_2.x)

        E1, E2, E3 = float(sol_1.value), float(sol_2.value), float(sol_3.value)
        assert sol_3.x.n_branches == 3
        assert_allclose(jax.jit(lambda s: s.expect(H_tv))(sol_3.x), E3, atol=1e-13)
        assert E2 < E1 - 1e-3, f"Expected E2 ({E2}) < E1 ({E1})"
        assert E3 < E2 - 1e-4, f"Expected E3 ({E3}) < E2 ({E2})"

        # Verify BosonKet VarPro on 1-mode anharmonic Bose-Hubbard lowers energy & preserves symplectic purity
        H_anharm = BoseHubbard(jnp.array([[1.0]]), jnp.array([0.8]))
        bk1 = BosonKet(
            BosonGaussian(jnp.array([0.8, 0.2]), jnp.array([[1.3, 0.1], [0.1, 1.01 / 1.3]])),
            jnp.asarray(0.0),
        )
        bk2 = BosonKet(
            BosonGaussian(jnp.array([-0.6, -0.3]), jnp.array([[0.8, -0.1], [-0.1, 1.01 / 0.8]])),
            jnp.asarray(0.2),
        )
        gsum_bos = GaussianSum.from_branches(jnp.array([1.0 + 0.0j, 0.7 + 0.1j]), [bk1, bk2])
        E_bos_0 = float(jax.jit(lambda s: s.expect(H_anharm))(gsum_bos))
        sol_bos = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_anharm, st, strategy="varpro", tol=1e-6, max_steps=40, lr=0.1
            )
        )(gsum_bos)
        assert float(sol_bos.value) < E_bos_0 - 1e-2
        assert_allclose(ng.bosons.purity_defect(sol_bos.x.branches.state.Gamma_b), 0.0, atol=1e-11)


def test_pytree_jit_vmap_and_equinox_roundtrip_for_lcgs_states():
    """SlaterKet, HFBKet, GaussianSum, GaussianMixture, and SymmetryProjectedState pass full JAX/Equinox contracts."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        h = lat.hopping_matrix(t=1.0)
        sl1 = SlaterKet.fermi_sea(h, n_occ=2)
        sl2 = SlaterKet(sl1.orbitals.at[0, 0].add(0.2)).orthonormalize()

        Z1 = jnp.array(
            [[0.0, 0.3, 0.0, -0.2], [-0.3, 0.0, 0.4, 0.0], [0.0, -0.4, 0.0, 0.1], [0.2, 0.0, -0.1, 0.0]],
            dtype=jnp.complex128,
        )
        hfb1 = HFBKet.from_thouless(Z1)
        hfb2 = HFBKet.vacuum(4, dtype=jnp.complex128)

        gsum = GaussianSum.from_branches(jnp.array([0.8, -0.4], dtype=jnp.complex128), [sl1, sl2])
        gmix = GaussianMixture.from_weights(jnp.array([0.6, 0.4]), [hfb1, hfb2])
        sym_u1 = project_u1_number(hfb1, n_target=2, n_quad=8)
        sym_tr = project_translation(sl1, lat, k_index=0)
        bk = BosonKet(BosonGaussian.coherent(jnp.array([0.4, -0.3])), jnp.asarray(0.1))
        sym_par = project_parity(bk, sector=1)

        states = [
            ("SlaterKet", sl1),
            ("HFBKet", hfb1),
            ("GaussianSum", gsum),
            ("GaussianMixture", gmix),
            ("SymmetryProjected_U1", sym_u1),
            ("SymmetryProjected_Trans", sym_tr),
            ("SymmetryProjected_Parity", sym_par),
        ]

        def l2_norm(st):
            return sum(jnp.sum(jnp.real(x.conj() * x)) for x in jax.tree.leaves(st))

        for name, state in states:
            leaves, treedef = jax.tree.flatten(state)
            rebuilt = jax.tree.unflatten(treedef, leaves)
            assert jax.tree.all(
                jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, rebuilt)
            ), f"PyTree roundtrip failed for {name}"

            val, grad = jax.jit(jax.value_and_grad(l2_norm))(state)
            assert jnp.isfinite(val), f"Non-finite value for {name}"
            assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad)), f"Non-finite grad for {name}"

            batched = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), state)
            vals = jax.jit(jax.vmap(l2_norm))(batched)
            assert_allclose(vals, jnp.array([val, val]), rtol=1e-12)

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, f"{name}.eqx")
                eqx.tree_serialise_leaves(path, state)
                restored = eqx.tree_deserialise_leaves(path, state)
                assert jax.tree.all(
                    jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, restored)
                ), f"Equinox roundtrip failed for {name}"
