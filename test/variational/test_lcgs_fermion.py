"""Exact Fock-space ED verification of LCGS Phase 3: fermionic energy variance and variational convergence."""

from __future__ import annotations

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import flowngs as ng
from flowngs.minimizers import minimize_gaussian_sum
from flowngs.operator import (
    Hubbard,
    QuadraticFermion,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from flowngs.vqs import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SpinSlater,
    project_translation,
)


# ---------------------------------------------------------------------------
# Pure-NumPy exact Fock-space ED helpers (full Fock and fixed-N sector)
# ---------------------------------------------------------------------------


def _kron_all(mats: list[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _fermion_fock_ops(n_modes: int):
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sm = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    c = [_kron_all([sz] * j + [sm] + [i2] * (n_modes - 1 - j)) for j in range(n_modes)]
    cd = [op.conj().T for op in c]
    n_ops = [cd[j] @ c[j] for j in range(n_modes)]
    vac = np.zeros(2**n_modes, dtype=np.complex128)
    vac[0] = 1.0
    return c, cd, n_ops, vac


def _slater_ket_ed(U: np.ndarray, cd: list[np.ndarray], vac: np.ndarray) -> np.ndarray:
    n_modes, n_occ = U.shape
    psi = vac.copy()
    for k in reversed(range(n_occ)):
        dk_dag = sum(U[i, k] * cd[i] for i in range(n_modes))
        psi = dk_dag @ psi
    return psi


def _hfb_ket_ed(
    U: np.ndarray, V: np.ndarray, cd: list[np.ndarray], vac: np.ndarray
) -> np.ndarray:
    n = U.shape[0]
    Z = (V @ np.linalg.inv(U)).conj()
    Z = 0.5 * (Z - Z.T)
    op = sum(0.5 * Z[i, j] * (cd[i] @ cd[j]) for i in range(n) for j in range(n))
    psi = vac.copy()
    term = vac.copy()
    for k in range(1, n // 2 + 2):
        term = (op @ term) / k
        psi = psi + term
    det_u = np.linalg.det(U)
    return (det_u.conj() / np.sqrt(abs(det_u))) * psi


def _sector_basis(n_modes: int, n_occ: int) -> list[tuple[int, ...]]:
    return list(combinations(range(n_modes), n_occ))


def _slater_sector_vec(U: np.ndarray, basis: list[tuple[int, ...]]) -> np.ndarray:
    """Exact projection of Slater ket |U> onto the fixed-N basis |i_0 < ... < i_{K-1}>."""
    out = np.empty(len(basis), dtype=np.complex128)
    for idx, occ in enumerate(basis):
        out[idx] = np.linalg.det(U[list(occ), :])
    return out


def _tv_sector_hamiltonian(
    t_mat: np.ndarray,
    V_mat: np.ndarray,
    basis: list[tuple[int, ...]],
    *,
    offset: np.ndarray | None = None,
    constant: float = 0.0,
) -> np.ndarray:
    """Exact dense spinless t-V Hamiltonian in the fixed-N sector basis."""
    dim = len(basis)
    idx_map = {occ: k for k, occ in enumerate(basis)}
    n_modes = t_mat.shape[0]
    off = np.zeros(n_modes, dtype=np.complex128) if offset is None else np.asarray(offset, dtype=np.complex128)
    H = np.zeros((dim, dim), dtype=np.complex128)

    for col, occ in enumerate(basis):
        occ_set = set(occ)
        n_vec = np.zeros(n_modes, dtype=np.complex128)
        for site in occ:
            n_vec[site] = 1.0
        q_vec = n_vec + off
        # Diagonal: density-density + diagonal hopping + constant
        diag = constant + 0.5 * float(np.real(q_vec @ V_mat @ q_vec))
        for site in occ:
            diag += t_mat[site, site]
        H[col, col] += diag

        # Off-diagonal hopping t_{ij} c_i^\dagger c_j (i != j)
        for pos_j, j in enumerate(occ):
            for i in range(n_modes):
                if i == j or i in occ_set or abs(t_mat[i, j]) == 0.0:
                    continue
                rem = list(occ)
                rem.pop(pos_j)
                # Sign of removing j from pos_j is (-1)^pos_j
                # Insert i in sorted position pos_i -> sign (-1)^pos_i
                pos_i = 0
                while pos_i < len(rem) and rem[pos_i] < i:
                    pos_i += 1
                rem.insert(pos_i, i)
                sign = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                row = idx_map[tuple(rem)]
                H[row, col] += sign * t_mat[i, j]
    return H


def _random_unitary(rng: np.random.Generator, n: int, *, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


# ---------------------------------------------------------------------------
# 1. Spinless t-V Exact Variance vs Fock ED (N=4 K=2 and N=8 K=4)
# ---------------------------------------------------------------------------


def test_slater_tv_variance_n4_k2_vs_fock_ed():
    """Verify SlaterKet t-V energy_variance (<1e-12 vs 16-dim Fock ED) for M=1, M=3, M=4, mixture, and translation."""
    with jax.enable_x64():
        N, K = 4, 2
        c, cd, n_ops, vac = _fermion_fock_ops(N)
        i16 = np.eye(2**N, dtype=np.complex128)
        rng = np.random.default_rng(101)

        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128)
        t_mat = t_mat + 0.17j * (np.roll(np.eye(N), 1, axis=1) - np.roll(np.eye(N), -1, axis=1))
        t_mat = 0.5 * (t_mat + t_mat.conj().T)
        V_mat = 1.8 * np.asarray(lat.adjacency_matrix(), dtype=np.float64) + np.diag(
            [0.25, -0.15, 0.35, -0.2]
        )
        offset = np.array([-0.5, 0.25, -0.25, 0.5])
        const = 0.42

        H_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_mat), offset=jnp.asarray(offset))
            + const
        )
        H_ed = (
            sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N))
            + sum(
                0.5 * V_mat[i, j] * ((n_ops[i] + offset[i] * i16) @ (n_ops[j] + offset[j] * i16))
                for i in range(N)
                for j in range(N)
            )
            + const * i16
        )
        H2_ed = H_ed @ H_ed

        Q = _random_unitary(rng, N, complex_val=True)
        U0 = Q[:, [0, 1]]
        U1 = Q[:, [0, 2]] @ _random_unitary(rng, K)  # rank-1 S_{01} = 0
        U2 = Q[:, [2, 3]] @ _random_unitary(rng, K)  # rank-2 S_{02} = 0
        U3 = _random_unitary(rng, N)[:, :K]
        branches = [SlaterKet(jnp.asarray(U)) for U in (U0, U1, U2, U3)]
        kets_ed = [_slater_ket_ed(U, cd, vac) for U in (U0, U1, U2, U3)]

        # M = 1 single SlaterKet
        psi0 = kets_ed[3]
        var1_ed = float(np.real(np.vdot(psi0, H2_ed @ psi0) - np.vdot(psi0, H_ed @ psi0) ** 2))
        var1_ng = jax.jit(lambda s: contraction.energy_variance(H_op, s))(branches[3])
        var1_fn = contraction.slater_tv_variance(
            jnp.asarray(t_mat), jnp.asarray(V_mat), branches[3], offset=jnp.asarray(offset), constant=const
        )
        assert_allclose(var1_ng, var1_ed, atol=1e-12)
        assert_allclose(var1_fn, var1_ed, atol=1e-12)
        assert_allclose(contraction.variance(H_op, branches[3]), var1_ed, atol=1e-12)

        # M = 3 and M = 4 GaussianSum (including exact rank-1 and rank-2 zero-overlap pairs!)
        for m_count in (3, 4):
            coeffs_np = np.array([0.7, -0.5 + 0.3j, 0.45j, -0.6 - 0.25j], dtype=np.complex128)[:m_count]
            gsum = GaussianSum.from_branches(jnp.asarray(coeffs_np), branches[:m_count])
            psi = sum(coeffs_np[a] * kets_ed[a] for a in range(m_count))
            n2 = np.real(np.vdot(psi, psi))
            e_ed = np.real(np.vdot(psi, H_ed @ psi) / n2)
            e2_ed = np.real(np.vdot(psi, H2_ed @ psi) / n2)
            var_ed = float(e2_ed - e_ed**2)

            S_m, H_m, H2_m = jax.jit(lambda s: contraction.hamiltonian_squared_matrix(H_op, s))(gsum)
            H2_mat_ed = np.array(
                [[np.vdot(kets_ed[a], H2_ed @ kets_ed[b]) for b in range(m_count)] for a in range(m_count)]
            )
            assert_allclose(H2_m, H2_mat_ed, atol=1e-12)
            var_ng = jax.jit(lambda s: contraction.energy_variance(H_op, s))(gsum)
            var_c = jax.jit(lambda s: contraction.energy_variance(H_op, s, chunk_size=2))(gsum)
            assert_allclose(var_ng, var_ed, atol=1e-12)
            assert_allclose(var_c, var_ed, atol=1e-12)

        # GaussianMixture of SlaterKet
        probs = np.array([0.45, 0.30, 0.15, 0.10])
        mix = GaussianMixture.from_weights(jnp.asarray(probs), branches)
        rho_ed = sum(probs[a] * np.outer(kets_ed[a], kets_ed[a].conj()) for a in range(4))
        var_mix_ed = float(
            np.real(np.trace(rho_ed @ H2_ed) - np.trace(rho_ed @ H_ed) ** 2)
        )
        var_mix_ng = jax.jit(lambda s: contraction.energy_variance(H_op, s))(mix)
        assert_allclose(var_mix_ng, var_mix_ed, atol=1e-12)

        # SymmetryProjectedState translation projection on translation-invariant t-V ring
        t_ring = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128)
        V_ring = 2.0 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        H_ring_op = fermion_quadratic_word(jnp.asarray(t_ring)) + fermion_density_density_word(
            jnp.asarray(V_ring)
        )
        H_ring_ed = sum(t_ring[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N)) + sum(
            0.5 * V_ring[i, j] * (n_ops[i] @ n_ops[j]) for i in range(N) for j in range(N)
        )
        proj = project_translation(branches[3], lat, k_index=0)
        psi_p = sum(
            (1.0 / N) * _slater_ket_ed(np.roll(U3, shift=a, axis=0), cd, vac) for a in range(N)
        )
        n2_p = np.real(np.vdot(psi_p, psi_p))
        e_p = np.real(np.vdot(psi_p, H_ring_ed @ psi_p) / n2_p)
        e2_p = np.real(np.vdot(psi_p, (H_ring_ed @ H_ring_ed) @ psi_p) / n2_p)
        var_p_ng = jax.jit(lambda s: contraction.energy_variance(H_ring_op, s))(proj)
        assert_allclose(var_p_ng, float(e2_p - e_p**2), atol=1e-12)


def test_slater_tv_variance_n8_k4_all_4body_fast_and_singular_vs_ed():
    """Exercise ALL 1/2/3/4-body terms (N=8, K=4, 70-dim ED) across fast R-path and rank-1..4 zero-overlap Löwdin path."""
    with jax.enable_x64():
        N, K = 8, 4
        rng = np.random.default_rng(2026)
        basis = _sector_basis(N, K)

        # Non-sparse Hermitian hopping + dense symmetric interaction to stress every 3-body and 4-body topology
        A_h = rng.normal(scale=0.5, size=(N, N)) + 1j * rng.normal(scale=0.3, size=(N, N))
        t_mat = 0.5 * (A_h + A_h.conj().T)
        A_v = rng.normal(scale=0.6, size=(N, N))
        V_mat = 0.5 * (A_v + A_v.T)
        offset = rng.normal(scale=0.3, size=(N,))
        const = -0.37

        H_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_mat), offset=jnp.asarray(offset))
            + const
        )
        H_sec = _tv_sector_hamiltonian(t_mat, V_mat, basis, offset=offset, constant=const)
        H2_sec = H_sec @ H_sec

        # Construct branches spanning well-conditioned AND exact rank-1, rank-2, rank-3, rank-4 zero overlaps!
        Q = _random_unitary(rng, N, complex_val=True)
        U_base = Q[:, [0, 1, 2, 3]]
        U_r1 = Q[:, [0, 1, 2, 4]] @ _random_unitary(rng, K)  # 1 zero singular value
        U_r2 = Q[:, [0, 1, 4, 5]] @ _random_unitary(rng, K)  # 2 zero singular values
        U_r3 = Q[:, [0, 4, 5, 6]] @ _random_unitary(rng, K)  # 3 zero singular values
        U_r4 = Q[:, [4, 5, 6, 7]] @ _random_unitary(rng, K)  # 4 zero singular values (full 4-body!)
        U_wc = _random_unitary(rng, N, complex_val=True)[:, :K]

        Us = [U_base, U_r1, U_r2, U_r3, U_r4, U_wc]
        branches = [SlaterKet(jnp.asarray(U)) for U in Us]
        vecs_ed = [_slater_sector_vec(U, basis) for U in Us]

        # Direct equivalence between fast R-path and singular Löwdin c^(1..4) path on well-conditioned pair
        tr_wc = ng.gaussian.transition.slater_transition(branches[0].orbitals, branches[5].orbitals)
        assert float(tr_wc.singular_vals[-1]) > 0.1
        _, h_c, W_c = contraction._extract_slater_canonical(H_op, N, jnp.complex128)
        v_fast = contraction._slater_htilde2_fast(tr_wc, h_c, W_c)
        v_sing = contraction._slater_htilde2_singular(tr_wc, h_c, W_c)
        assert_allclose(v_fast, v_sing, atol=1e-12)

        # Verify EVERY pairwise <a | H^2 | b> across all 6x6 pairs (including rank-1..4 zero overlap!)
        coeffs = jnp.array([0.6, -0.4 + 0.2j, 0.5 - 0.3j, -0.35j, 0.45 + 0.15j, -0.5 + 0.4j])
        gsum = GaussianSum.from_branches(coeffs, branches)
        S_ng, H_ng, H2_ng = jax.jit(lambda s: contraction.hamiltonian_squared_matrix(H_op, s))(gsum)

        H2_ed_mat = np.array(
            [[np.vdot(vecs_ed[a], H2_sec @ vecs_ed[b]) for b in range(6)] for a in range(6)]
        )
        assert_allclose(H2_ng, H2_ed_mat, atol=1e-12)
        # Confirm rank-4 zero-overlap pair (0, 4) has genuinely nonzero 4-body <0|H^2|4>!
        assert abs(complex(H2_ed_mat[0, 4])) > 1e-3
        assert abs(complex(S_ng[0, 4])) < 1e-14

        psi = sum(complex(coeffs[a]) * vecs_ed[a] for a in range(6))
        n2 = np.real(np.vdot(psi, psi))
        var_ed = float(
            np.real(np.vdot(psi, H2_sec @ psi) / n2) - np.real(np.vdot(psi, H_sec @ psi) / n2) ** 2
        )
        var_ng = jax.jit(lambda s: contraction.energy_variance(H_op, s))(gsum)
        assert_allclose(var_ng, var_ed, atol=1e-12)

        # Regression guard: real-valued M=8 GaussianSum mixing well-conditioned (s_min >= 0.1)
        # and near-singular (0 < s_min < 0.1) pairs under double-vmap jit vs eager vs exact ED!
        Q_r = _random_unitary(rng, N, complex_val=False)
        U_r_base = Q_r[:, [0, 1, 2, 3]]
        U_r_near = np.column_stack(
            [
                Q_r[:, 0],
                Q_r[:, 1],
                Q_r[:, 2],
                0.05 * Q_r[:, 3] + np.sqrt(1.0 - 0.05**2) * Q_r[:, 4],
            ]
        )
        Us_r = [U_r_base, U_r_near] + [_random_unitary(rng, N, complex_val=False)[:, :K] for _ in range(6)]
        t_real = 0.5 * (t_mat.real + t_mat.real.T)
        H_real_op = fermion_quadratic_word(jnp.asarray(t_real)) + fermion_density_density_word(
            jnp.asarray(V_mat)
        )
        H_real_sec = _tv_sector_hamiltonian(t_real, V_mat, basis)
        H2_real_sec = H_real_sec @ H_real_sec
        vecs_r = [_slater_sector_vec(U, basis) for U in Us_r]
        H2_r_ed = np.array([[np.vdot(vecs_r[a], H2_real_sec @ vecs_r[b]) for b in range(8)] for a in range(8)])
        gsum_r8 = GaussianSum.from_branches(
            jnp.asarray([0.5, -0.4, 0.3, -0.25, 0.35, -0.2, 0.45, -0.3]),
            [SlaterKet(jnp.asarray(U)) for U in Us_r],
        )
        _, _, H2_r_eager = contraction.hamiltonian_squared_matrix(H_real_op, gsum_r8)
        _, _, H2_r_jit = jax.jit(lambda s: contraction.hamiltonian_squared_matrix(H_real_op, s))(gsum_r8)
        assert_allclose(H2_r_jit, H2_r_eager, atol=1e-13)
        assert_allclose(H2_r_jit, H2_r_ed.real, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Spinful Hubbard Exact Variance vs 256-dim Fock ED (M=1, M=3, M=4)
# ---------------------------------------------------------------------------


def test_hubbard_spin_slater_variance_vs_fock_ed():
    """Verify Hubbard SpinSlater energy_variance (<1e-12 vs 256-dim Fock ED) for M=1, M=3, M=4, and rank-deficient pairs."""
    with jax.enable_x64():
        N, K_dn, K_up = 4, 2, 2
        c8, cd8, n8, vac8 = _fermion_fock_ops(2 * N)
        rng = np.random.default_rng(303)

        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128)
        t_mat = t_mat + 0.12j * (np.roll(np.eye(N), 1, axis=1) - np.roll(np.eye(N), -1, axis=1))
        t_mat = 0.5 * (t_mat + t_mat.conj().T)
        U_vec = np.array([4.0, 3.2, 4.5, 3.8], dtype=np.float64)

        H_hub = Hubbard(jnp.asarray(t_mat), jnp.asarray(U_vec))
        t_spin = np.block([[t_mat, np.zeros((N, N))], [np.zeros((N, N)), t_mat]])
        V_hub = np.zeros((2 * N, 2 * N), dtype=np.float64)
        for i in range(N):
            V_hub[i, N + i] = U_vec[i]
            V_hub[N + i, i] = U_vec[i]
        H_hub_sum = fermion_quadratic_word(jnp.asarray(t_spin)) + fermion_density_density_word(
            jnp.asarray(V_hub)
        )
        H_ed = sum(
            t_mat[i, j] * (cd8[i] @ c8[j] + cd8[N + i] @ c8[N + j])
            for i in range(N)
            for j in range(N)
        ) + sum(U_vec[i] * (n8[i] @ n8[N + i]) for i in range(N))
        H2_ed = H_ed @ H_ed

        Qd = _random_unitary(rng, N, complex_val=True)
        Qu = _random_unitary(rng, N, complex_val=True)
        pairs_du = [
            (Qd[:, [0, 1]], Qu[:, [0, 1]]),
            (Qd[:, [0, 2]] @ _random_unitary(rng, 2), Qu[:, [0, 2]] @ _random_unitary(rng, 2)),  # S_dn=0 & S_up=0!
            (Qd[:, [2, 3]] @ _random_unitary(rng, 2), Qu[:, [2, 3]] @ _random_unitary(rng, 2)),  # rank-2 both spins!
            (_random_unitary(rng, N)[:, :K_dn], _random_unitary(rng, N)[:, :K_up]),
        ]
        branches = [SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)) for Ud, Uu in pairs_du]
        kets_ed = [
            _slater_ket_ed(
                np.block([[Ud, np.zeros((N, K_up))], [np.zeros((N, K_dn)), Uu]]),
                cd8,
                vac8,
            )
            for Ud, Uu in pairs_du
        ]

        # M = 1 single SpinSlater: matches Fock ED AND Hubbard.slater_variance!
        psi0 = kets_ed[3]
        var1_ed = float(np.real(np.vdot(psi0, H2_ed @ psi0) - np.vdot(psi0, H_ed @ psi0) ** 2))
        var1_ng = jax.jit(lambda s: contraction.energy_variance(H_hub, s))(branches[3])
        var1_fn = contraction.hubbard_variance(jnp.asarray(t_mat), jnp.asarray(U_vec), branches[3])
        var1_op = jax.jit(lambda s: contraction.energy_variance(H_hub_sum, s))(branches[3])
        var1_ref = H_hub.slater_variance(branches[3])
        assert_allclose(var1_ng, var1_ed, atol=1e-12)
        assert_allclose(var1_fn, var1_ed, atol=1e-12)
        assert_allclose(var1_op, var1_ed, atol=1e-12)
        assert_allclose(var1_ref, var1_ed, atol=1e-12)

        # M = 3 and M = 4 GaussianSum (including simultaneous S_dn = 0 and S_up = 0!)
        for m_count in (3, 4):
            coeffs_np = np.array([0.8, -0.5 + 0.25j, 0.35 - 0.4j, -0.6 + 0.15j])[:m_count]
            gsum = GaussianSum.from_branches(jnp.asarray(coeffs_np), branches[:m_count])
            psi = sum(coeffs_np[a] * kets_ed[a] for a in range(m_count))
            n2 = np.real(np.vdot(psi, psi))
            var_ed = float(
                np.real(np.vdot(psi, H2_ed @ psi) / n2) - np.real(np.vdot(psi, H_ed @ psi) / n2) ** 2
            )
            _, _, H2_ng = jax.jit(lambda s: contraction.hamiltonian_squared_matrix(H_hub, s))(gsum)
            H2_ed_mat = np.array(
                [[np.vdot(kets_ed[a], H2_ed @ kets_ed[b]) for b in range(m_count)] for a in range(m_count)]
            )
            assert_allclose(H2_ng, H2_ed_mat, atol=1e-12)
            assert_allclose(
                jax.jit(lambda s: contraction.energy_variance(H_hub, s))(gsum),
                var_ed,
                atol=1e-12,
            )
            assert_allclose(
                jax.jit(lambda s: contraction.energy_variance(H_hub_sum, s))(gsum),
                var_ed,
                atol=1e-12,
            )

        # Translation-projected SpinSlater on periodic 4-site Hubbard ring
        t_ring = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.float64)
        U_const = 4.0
        H_ring = Hubbard(jnp.asarray(t_ring), U_const)
        H_ring_ed = sum(
            t_ring[i, j] * (cd8[i] @ c8[j] + cd8[N + i] @ c8[N + j])
            for i in range(N)
            for j in range(N)
        ) + sum(U_const * (n8[i] @ n8[N + i]) for i in range(N))
        Ud3, Uu3 = pairs_du[3]
        proj = project_translation(branches[3], lat, k_index=0)
        psi_p = np.zeros(2 ** (2 * N), dtype=np.complex128)
        for a in range(N):
            U_full = np.block(
                [
                    [np.roll(Ud3, shift=a, axis=0), np.zeros((N, K_up))],
                    [np.zeros((N, K_dn)), np.roll(Uu3, shift=a, axis=0)],
                ]
            )
            psi_p += (1.0 / N) * _slater_ket_ed(U_full, cd8, vac8)
        n2_p = np.real(np.vdot(psi_p, psi_p))
        var_p_ed = float(
            np.real(np.vdot(psi_p, (H_ring_ed @ H_ring_ed) @ psi_p) / n2_p)
            - np.real(np.vdot(psi_p, H_ring_ed @ psi_p) / n2_p) ** 2
        )
        assert_allclose(
            jax.jit(lambda s: contraction.energy_variance(H_ring, s))(proj),
            var_p_ed,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 3. Paired HFBKet & GaussianMixture[HFBKet] Exact Variance vs Fock ED
# ---------------------------------------------------------------------------


def test_hfb_single_mixture_and_quadratic_sum_variance_vs_fock_ed():
    """Verify HFBKet (H^{20} + H^{40}) and GaussianMixture[HFBKet] variance to <1e-12 vs Fock ED."""
    with jax.enable_x64():
        N = 4
        c, cd, n_ops, vac = _fermion_fock_ops(N)
        rng = np.random.default_rng(404)

        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128) - 0.35 * np.eye(N)
        V_mat = 1.6 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        Delta = np.array(
            [
                [0.0, 0.3 + 0.1j, 0.0, -0.3 - 0.1j],
                [-0.3 - 0.1j, 0.0, 0.3 + 0.1j, 0.0],
                [0.0, -0.3 - 0.1j, 0.0, 0.3 + 0.1j],
                [0.3 + 0.1j, 0.0, -0.3 - 0.1j, 0.0],
            ],
            dtype=np.complex128,
        )
        H_quad_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing")
            + 0.25
        )
        H_int_op = H_quad_op + fermion_density_density_word(jnp.asarray(V_mat))

        i16 = np.eye(2**N, dtype=np.complex128)
        H_quad_ed = (
            sum(t_mat[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N))
            + 0.5
            * sum(
                Delta[i, j] * (cd[i] @ cd[j]) + np.conj(Delta[i, j]) * (c[j] @ c[i])
                for i in range(N)
                for j in range(N)
            )
            + 0.25 * i16
        )
        H_int_ed = H_quad_ed + sum(
            0.5 * V_mat[i, j] * (n_ops[i] @ n_ops[j]) for i in range(N) for j in range(N)
        )

        branches = []
        kets_ed = []
        for _ in range(3):
            A = rng.normal(scale=0.6, size=(N, N)) + 1j * rng.normal(scale=0.4, size=(N, N))
            ket = HFBKet.from_thouless(jnp.asarray(0.5 * (A - A.T)))
            branches.append(ket)
            kets_ed.append(_hfb_ket_ed(np.asarray(ket.U), np.asarray(ket.V), cd, vac))

        # Single HFBKet interacting variance (tests BOTH H^{20} and H^{40}!)
        psi0 = kets_ed[0]
        var_single_ed = float(
            np.real(np.vdot(psi0, (H_int_ed @ H_int_ed) @ psi0) - np.vdot(psi0, H_int_ed @ psi0) ** 2)
        )
        var_single_ng = jax.jit(lambda s: contraction.energy_variance(H_int_op, s))(branches[0])
        assert_allclose(var_single_ng, var_single_ed, atol=1e-12)

        # GaussianMixture of HFBKet interacting variance
        probs = np.array([0.5, 0.3, 0.2])
        mix = GaussianMixture.from_weights(jnp.asarray(probs), branches)
        rho_ed = sum(probs[a] * np.outer(kets_ed[a], kets_ed[a].conj()) for a in range(3))
        var_mix_ed = float(
            np.real(np.trace(rho_ed @ (H_int_ed @ H_int_ed)) - np.trace(rho_ed @ H_int_ed) ** 2)
        )
        var_mix_ng = jax.jit(lambda s: contraction.energy_variance(H_int_op, s))(mix)
        assert_allclose(var_mix_ng, var_mix_ed, atol=1e-12)

        # GaussianSum of HFBKet on quadratic BdG Hamiltonian
        coeffs = np.array([0.7, -0.45 + 0.3j, 0.35 - 0.2j], dtype=np.complex128)
        gsum = GaussianSum.from_branches(jnp.asarray(coeffs), branches)
        psi_sum = sum(coeffs[a] * kets_ed[a] for a in range(3))
        n2_sum = np.real(np.vdot(psi_sum, psi_sum))
        var_sum_ed = float(
            np.real(np.vdot(psi_sum, (H_quad_ed @ H_quad_ed) @ psi_sum) / n2_sum)
            - np.real(np.vdot(psi_sum, H_quad_ed @ psi_sum) / n2_sum) ** 2
        )
        var_sum_ng = jax.jit(lambda s: contraction.energy_variance(H_quad_op, s))(gsum)
        assert_allclose(var_sum_ng, var_sum_ed, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Variational Energy & Exact Variance Convergence on 1D t-V Chain
# ---------------------------------------------------------------------------


def test_lcgs_tv_greedy_fed_and_varpro_reduces_energy_and_variance():
    """Greedy FED + VarPro monotonically lowers energy and reduces exact variance toward ED on L=6 t-V chain."""
    with jax.enable_x64():
        L, K = 6, 3
        lat = ng.lattice.PeriodicLattice.chain(L)
        t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.float64)
        V_mat = 2.0 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        H_op = fermion_quadratic_word(jnp.asarray(t_mat)) + fermion_density_density_word(
            jnp.asarray(V_mat)
        )

        basis = _sector_basis(L, K)
        H_sec = _tv_sector_hamiltonian(t_mat, V_mat, basis)
        E_ed = float(np.linalg.eigvalsh(H_sec)[0])

        fs = SlaterKet.fermi_sea(jnp.asarray(t_mat), n_occ=K)
        sol1 = minimize_gaussian_sum(
            H_op,
            GaussianSum.from_branches(jnp.array([1.0]), [fs]),
            strategy="varpro",
            tol=1e-9,
            max_steps=120,
            lr=0.15,
        )
        E1 = float(sol1.value)
        var1 = float(contraction.energy_variance(H_op, sol1.x))

        sol4_fed = minimize_gaussian_sum(
            H_op,
            sol1.x,
            strategy="greedy_fed",
            target_branches=4,
            freeze_init=True,
            tol=1e-8,
            max_steps=120,
            lr=0.15,
            seed=7,
        )
        sol4 = minimize_gaussian_sum(
            H_op,
            sol4_fed.x,
            strategy="varpro",
            tol=1e-8,
            max_steps=120,
            lr=0.15,
        )
        E4 = float(sol4.value)
        var4 = float(contraction.energy_variance(H_op, sol4.x))

        assert E4 >= E_ed - 1e-12
        assert E4 < E1 - 0.1
        assert var4 < 0.5 * var1
        assert var4 >= -1e-12
