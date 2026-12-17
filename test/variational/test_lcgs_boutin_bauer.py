"""Exact Fock-space ED verification of PR #77: spin-exchange, Rényi-2 entropy, Boutin–Bauer LCGS, and symmetry-projected VAP."""

from __future__ import annotations

from functools import partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import vargaussx as ng
from vargaussx.minimizers import (
    minimize_gaussian_sum,
    minimize_projected_gaussian_sum,
)
from vargaussx.observable.entanglement import (
    gaussian_sum_renyi2_entropy,
    gaussian_sum_renyi2_purity,
)
from vargaussx.operator import (
    Harmonic,
    Hubbard,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)
from vargaussx.vqs import (
    BosonKet,
    Coherent,
    FermionGaussian,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SpinSlater,
    project_symmetry,
    project_translation,
    space_group_perms,
    square_d4_perms,
    translation_perms,
)


# ---------------------------------------------------------------------------
# Pure-NumPy exact Fock-space ED helpers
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


def _spin_slater_ket_ed(
    Ud: np.ndarray, Uu: np.ndarray, cd: list[np.ndarray], vac: np.ndarray
) -> np.ndarray:
    n_sites, k_dn = Ud.shape
    k_up = Uu.shape[1]
    U_blk = np.block(
        [[Ud, np.zeros((n_sites, k_up), dtype=Ud.dtype)], [np.zeros((n_sites, k_dn), dtype=Uu.dtype), Uu]]
    )
    return _slater_ket_ed(U_blk, cd, vac)


def _spin_ops_ed(n_sites: int, c: list[np.ndarray], cd: list[np.ndarray]):
    """Build exact (Sx, Sy, Sz) spin operators in VarGaussX (dn_0..dn_{N-1}, up_0..up_{N-1}) order."""
    sx, sy, sz = [], [], []
    for i in range(n_sites):
        d, u = i, n_sites + i
        sp = cd[u] @ c[d]
        sm = cd[d] @ c[u]
        sx.append(0.5 * (sp + sm))
        sy.append(-0.5j * (sp - sm))
        sz.append(0.5 * (cd[u] @ c[u] - cd[d] @ c[d]))
    return sx, sy, sz


def _spin_exchange_ed(J: np.ndarray, sx, sy, sz) -> np.ndarray:
    n_sites = J.shape[0]
    dim = sx[0].shape[0]
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n_sites):
        for j in range(n_sites):
            if J[i, j] != 0.0:
                H = H + 0.5 * J[i, j] * (sx[i] @ sx[j] + sy[i] @ sy[j] + sz[i] @ sz[j])
    return H


def _random_unitary(rng: np.random.Generator, n: int, *, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


def _fock_partial_trace_renyi2_from_orbitals(
    coeffs: np.ndarray,
    orbitals_list: list[np.ndarray],
    n_modes: int,
    keep_modes: list[int],
) -> float:
    """Exact dense fermionic Fock partial trace purity -> Rényi-2 entropy in nats.

    Reorders single-particle modes so `keep_modes` precede complement modes before
    building the Jordan–Wigner Fock state, avoiding artificial Jordan–Wigner string
    phases across non-contiguous cuts.
    """
    keep = sorted(keep_modes)
    rest = [m for m in range(n_modes) if m not in set(keep)]
    perm = keep + rest
    _, cd, _, vac = _fermion_fock_ops(n_modes)
    psi = sum(
        complex(coeffs[a]) * _slater_ket_ed(U[perm, :], cd, vac)
        for a, U in enumerate(orbitals_list)
    )
    psi_n = psi / np.linalg.norm(psi)
    mat = psi_n.reshape(1 << len(keep), 1 << len(rest))
    rho_a = mat @ mat.conj().T
    purity = float(np.real(np.trace(rho_a @ rho_a)))
    return float(-np.log(purity))


def _sector_spin_ed(
    t_mat: np.ndarray,
    U_vec: np.ndarray | None,
    J_mat: np.ndarray | None,
    k_dn: int,
    k_up: int,
):
    """Exact diagonalization in fixed (k_dn, k_up) spin sector (up to 6 sites -> dim <= 400)."""
    n_sites = t_mat.shape[0]
    b_dn = list(combinations(range(n_sites), k_dn))
    b_up = list(combinations(range(n_sites), k_up))
    idx_dn = {b: i for i, b in enumerate(b_dn)}
    idx_up = {b: i for i, b in enumerate(b_up)}
    d_dn, d_up = len(b_dn), len(b_up)

    def _hop_mat(basis, idx_map):
        d = len(basis)
        M = np.zeros((d, d), dtype=np.float64)
        for col, occ in enumerate(basis):
            occ_set = set(occ)
            for s in occ:
                M[col, col] += t_mat[s, s]
            for pos_j, j in enumerate(occ):
                for i in range(n_sites):
                    if i == j or i in occ_set or t_mat[i, j] == 0.0:
                        continue
                    rem = list(occ)
                    rem.pop(pos_j)
                    pos_i = 0
                    while pos_i < len(rem) and rem[pos_i] < i:
                        pos_i += 1
                    rem.insert(pos_i, i)
                    sgn = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                    M[idx_map[tuple(rem)], col] += sgn * t_mat[i, j]
        return M

    H1_dn = _hop_mat(b_dn, idx_dn)
    H1_up = _hop_mat(b_up, idx_up)
    H = np.kron(H1_dn, np.eye(d_up)) + np.kron(np.eye(d_dn), H1_up)

    occ_dn = np.zeros((d_dn, n_sites), dtype=np.float64)
    for r, occ in enumerate(b_dn):
        occ_dn[r, list(occ)] = 1.0
    occ_up = np.zeros((d_up, n_sites), dtype=np.float64)
    for r, occ in enumerate(b_up):
        occ_up[r, list(occ)] = 1.0

    sz_dn = -0.5 * occ_dn  # (d_dn, N)
    sz_up = +0.5 * occ_up  # (d_up, N)
    sz_full = sz_dn[:, None, :] + sz_up[None, :, :]  # (d_dn, d_up, N)

    if U_vec is not None:
        diag_u = np.einsum("ai,bi,i->ab", occ_dn, occ_up, U_vec).ravel()
        H = H + np.diag(diag_u)

    if J_mat is not None:
        J_sym = 0.5 * (J_mat + J_mat.T)
        # S^z_i S^z_j diagonal part
        diag_zz = 0.5 * np.einsum("abi,ij,abj->ab", sz_full, J_sym, sz_full).ravel()
        H = H + np.diag(diag_zz)

        # Flip-flop part: 0.5 * sum_{i != j} J_ij * 0.5 * (S_i^+ S_j^- + S_i^- S_j^+)
        # = -0.5 * sum_{i != j} J_sym[i, j] (c^\dagger_{i,up} c_{j,up})(c^\dagger_{j,dn} c_{i,dn})
        def _c_dag_c(basis, idx_map, i, j):
            d = len(basis)
            M = np.zeros((d, d), dtype=np.float64)
            for col, occ in enumerate(basis):
                if j not in occ:
                    continue
                if i == j:
                    M[col, col] = 1.0
                    continue
                if i in occ:
                    continue
                pos_j = occ.index(j)
                rem = list(occ)
                rem.pop(pos_j)
                pos_i = 0
                while pos_i < len(rem) and rem[pos_i] < i:
                    pos_i += 1
                rem.insert(pos_i, i)
                sgn = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                M[idx_map[tuple(rem)], col] = sgn
            return M

        for i in range(n_sites):
            for j in range(n_sites):
                if i == j or abs(J_sym[i, j]) == 0.0:
                    continue
                M_dn_ji = _c_dag_c(b_dn, idx_dn, j, i)
                M_up_ij = _c_dag_c(b_up, idx_up, i, j)
                H = H - 0.5 * J_sym[i, j] * np.kron(M_dn_ji, M_up_ij)

    evals, evecs = np.linalg.eigh(H)
    psi0 = evecs[:, 0]

    # Exact observables in ground state: n_0, var(n_0), and C(r) = <S_0 . S_r>
    n0_diag = (occ_dn[:, None, 0] + occ_up[None, :, 0]).ravel()
    p0 = psi0 * psi0
    n0_mean = float(np.sum(p0 * n0_diag))
    n0_var = float(np.sum(p0 * (n0_diag - n0_mean) ** 2))

    # C(r) = <S_0 . S_r>
    C_ed = np.zeros(n_sites, dtype=np.float64)
    for r in range(n_sites):
        if r == 0:
            n_u0 = occ_up[None, :, 0]
            n_d0 = occ_dn[:, None, 0]
            s0_sq = (0.75 * (n_u0 + n_d0 - 2.0 * n_u0 * n_d0)).ravel()
            C_ed[0] = float(np.sum(p0 * s0_sq))
        else:
            zz_diag = (sz_full[:, :, 0] * sz_full[:, :, r]).ravel()
            val = float(np.sum(p0 * zz_diag))
            # -0.5 * (<(c^\dagger_{0,up} c_{r,up})(c^\dagger_{r,dn} c_{0,dn})> + (0 <-> r))
            def _op_pair(a, b):
                d_op = np.zeros((d_dn, d_dn), dtype=np.float64)
                for col, occ in enumerate(b_dn):
                    if a in occ and b not in occ:
                        pos_a = occ.index(a)
                        rem = list(occ)
                        rem.pop(pos_a)
                        pos_b = 0
                        while pos_b < len(rem) and rem[pos_b] < b:
                            pos_b += 1
                        rem.insert(pos_b, b)
                        d_op[idx_dn[tuple(rem)], col] = -1.0 if ((pos_a + pos_b) % 2) else 1.0
                u_op = np.zeros((d_up, d_up), dtype=np.float64)
                for col, occ in enumerate(b_up):
                    if b in occ and a not in occ:
                        pos_b = occ.index(b)
                        rem = list(occ)
                        rem.pop(pos_b)
                        pos_a = 0
                        while pos_a < len(rem) and rem[pos_a] < a:
                            pos_a += 1
                        rem.insert(pos_a, a)
                        u_op[idx_up[tuple(rem)], col] = -1.0 if ((pos_a + pos_b) % 2) else 1.0
                psi_mat = psi0.reshape(d_dn, d_up)
                return float(np.sum(psi_mat * (d_op @ psi_mat @ u_op.T)))

            val -= 0.5 * (_op_pair(0, r) + _op_pair(r, 0))
            C_ed[r] = val

    return float(evals[0]), n0_mean, n0_var, C_ed


def _build_siam_hamiltonian(L: int, U: float, t_prime: float, t: float = 1.0):
    """Particle-hole symmetric SIAM (2105.01088 Eqs. 362-372)."""
    t_mat = np.zeros((L, L), dtype=np.float64)
    t_mat[0, 0] = -0.5 * U
    t_mat[0, 1] = t_mat[1, 0] = -t_prime
    for r in range(2, L):
        t_mat[r - 1, r] = t_mat[r, r - 1] = -t
    U_vec = np.zeros((L,), dtype=np.float64)
    U_vec[0] = U
    return Hubbard(jnp.asarray(t_mat), jnp.asarray(U_vec)), t_mat, U_vec


def _build_2ck_hamiltonian(L: int, J: float, t: float = 0.5):
    """Symmetric Two-Channel Kondo on 2L sites (2105.01088 Eqs. 577-600)."""
    n_sites = 2 * L
    t_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    # Channel 1: sites 1 .. L-1; Channel 2: sites L .. 2L-2; Boundary: site 2L-1
    for r in range(1, L - 1):
        t_mat[r, r + 1] = t_mat[r + 1, r] = -t
        t_mat[L + r - 1, L + r] = t_mat[L + r, L + r - 1] = -t
    b_site = n_sites - 1
    t_mat[L - 1, b_site] = t_mat[b_site, L - 1] = -t
    t_mat[2 * L - 2, b_site] = t_mat[b_site, 2 * L - 2] = -t

    J_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    J_mat[0, 1] = J_mat[1, 0] = J
    J_mat[0, L] = J_mat[L, 0] = J
    H_op = fermion_quadratic_word(jnp.asarray(t_mat)) + fermion_spin_exchange_word(
        jnp.asarray(J_mat)
    )
    return H_op, t_mat, J_mat


# ---------------------------------------------------------------------------
# 1. Spin-Exchange Operator & Spin-Spin Correlations vs Dense Fock ED (< 1e-13)
# ---------------------------------------------------------------------------


@jax.jit
def _jit_ham_mat_and_expect(word, st):
    S_mat, H_mat = contraction.hamiltonian_matrix(word, st)
    return S_mat, H_mat, st.expect(word)


@jax.jit
def _jit_expect(word, st):
    return st.expect(word)


@partial(jax.jit, static_argnames=("source_site",))
def _jit_spin_corr(st, *, source_site: int):
    return contraction.spin_spin_correlations(st, source_site=source_site)


@partial(jax.jit, static_argnames=("cut", "units"))
def _jit_renyi2(st, *, cut: tuple[int, ...], units: str = "nats"):
    return gaussian_sum_renyi2_entropy(st, cut, units=units)


def test_spin_exchange_word_and_correlations_vs_fock_ed():
    """Verify fermion_spin_exchange_word and spin_spin_correlations to < 1e-13 on SpinSlater, SlaterKet, and FermionGaussian."""
    with jax.enable_x64():
        N = 4
        c, cd, _, vac = _fermion_fock_ops(2 * N)
        sx, sy, sz = _spin_ops_ed(N, c, cd)
        rng = np.random.default_rng(7701)

        A = rng.normal(scale=0.7, size=(N, N))
        J_off = 0.5 * (A + A.T)
        np.fill_diagonal(J_off, 0.0)
        J_full = J_off + np.diag([0.3, -0.2, 0.4, -0.1])

        for J_np in (J_off, J_full):
            word = fermion_spin_exchange_word(jnp.asarray(J_np))
            H_ed = _spin_exchange_ed(J_np, sx, sy, sz)

            # --- A. SpinSlater with exact rank-1 and rank-2 zero overlaps in BOTH spins ---
            Qd = _random_unitary(rng, N, complex_val=True)
            Qu = _random_unitary(rng, N, complex_val=True)
            pairs_du = [
                (Qd[:, [0, 1]], Qu[:, [0, 1]]),
                (Qd[:, [0, 2]] @ _random_unitary(rng, 2), Qu[:, [0, 2]] @ _random_unitary(rng, 2)),
                (Qd[:, [2, 3]] @ _random_unitary(rng, 2), Qu[:, [2, 3]] @ _random_unitary(rng, 2)),
                (_random_unitary(rng, N)[:, :2], _random_unitary(rng, N)[:, :2]),
            ]
            sp_branches = [SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)) for Ud, Uu in pairs_du]
            sp_kets_ed = [_spin_slater_ket_ed(Ud, Uu, cd, vac) for Ud, Uu in pairs_du]
            coeffs = jnp.array([0.65, -0.45 + 0.3j, 0.35j, -0.5 - 0.25j], dtype=jnp.complex128)
            gsum_sp = GaussianSum.from_branches(coeffs, sp_branches)

            S_ng, H_ng, E_sp_ng = _jit_ham_mat_and_expect(word, gsum_sp)
            H_ed_mat = np.array(
                [[np.vdot(sp_kets_ed[a], H_ed @ sp_kets_ed[b]) for b in range(4)] for a in range(4)]
            )
            assert abs(complex(S_ng[0, 1])) < 1e-14  # simultaneous rank-1 zero overlap!
            assert abs(complex(H_ed_mat[0, 1])) > 1e-3  # genuinely nonzero flip-flop element!
            assert abs(complex(S_ng[0, 2])) < 1e-14  # simultaneous rank-2 zero overlap!
            assert_allclose(H_ng, H_ed_mat, atol=1e-13)

            psi_sp = sum(complex(coeffs[a]) * sp_kets_ed[a] for a in range(4))
            E_sp_ed = float(np.real(np.vdot(psi_sp, H_ed @ psi_sp) / np.vdot(psi_sp, psi_sp)))
            assert_allclose(E_sp_ng, E_sp_ed, atol=1e-13)

            # --- B. 2N-mode SlaterKet with spin-mixing AND rank-1/rank-2 zero overlaps ---
            Q2 = _random_unitary(rng, 2 * N, complex_val=True)
            U2_list = [
                Q2[:, [0, 1, 2, 3]],
                Q2[:, [0, 1, 2, 4]] @ _random_unitary(rng, 4),  # rank-1 zero overlap
                Q2[:, [0, 1, 4, 5]] @ _random_unitary(rng, 4),  # rank-2 zero overlap
                _random_unitary(rng, 2 * N, complex_val=True)[:, :4],
            ]
            sl_branches = [SlaterKet(jnp.asarray(U)) for U in U2_list]
            sl_kets_ed = [_slater_ket_ed(U, cd, vac) for U in U2_list]
            gsum_sl = GaussianSum.from_branches(coeffs, sl_branches)

            S_sl, H_sl, _ = _jit_ham_mat_and_expect(word, gsum_sl)
            H_sl_ed = np.array(
                [[np.vdot(sl_kets_ed[a], H_ed @ sl_kets_ed[b]) for b in range(4)] for a in range(4)]
            )
            assert abs(complex(S_sl[0, 1])) < 1e-14
            assert abs(complex(S_sl[0, 2])) < 1e-14
            assert abs(complex(H_sl_ed[0, 2])) > 1e-3  # nonzero rank-2 element!
            assert_allclose(H_sl, H_sl_ed, atol=1e-13)

            # --- C. Single FermionGaussian (general spin-mixed + paired thermal state) ---
            M_h = rng.normal(scale=0.4, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.25, size=(2 * N, 2 * N))
            h1 = 0.5 * (M_h + M_h.conj().T)
            M_d = rng.normal(scale=0.3, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.2, size=(2 * N, 2 * N))
            Delta = 0.5 * (M_d - M_d.T)
            H_bdg = np.block([[h1, Delta], [Delta.conj().T, -h1.T]])
            fg = FermionGaussian.thermal(jnp.asarray(H_bdg))

            # Build exact Fock thermal density matrix rho = exp(-K) / Z, K = 0.5 C^\dagger H_bdg C
            C_fock = c + cd
            K_ed = sum(
                0.5 * H_bdg[p, q] * (C_fock[p].conj().T @ C_fock[q])
                for p in range(4 * N)
                for q in range(4 * N)
            )
            evals_k, evecs_k = np.linalg.eigh(K_ed)
            w_k = np.exp(-(evals_k - evals_k[0]))
            w_k /= np.sum(w_k)
            rho_fg = (evecs_k * w_k[None, :]) @ evecs_k.conj().T
            E_fg_ed = float(np.real(np.trace(rho_fg @ H_ed)))
            assert_allclose(_jit_expect(word, fg), E_fg_ed, atol=1e-13)

        # --- D. spin_spin_correlations(state, source_site) vs ED across all state types ---
        psi_sl = sum(complex(coeffs[a]) * sl_kets_ed[a] for a in range(4))
        for src in (0, 2):
            C_sp_ed = np.array(
                [
                    np.real(
                        np.vdot(psi_sp, (sx[src] @ sx[r] + sy[src] @ sy[r] + sz[src] @ sz[r]) @ psi_sp)
                        / np.vdot(psi_sp, psi_sp)
                    )
                    for r in range(N)
                ]
            )
            C_sp_ng = _jit_spin_corr(gsum_sp, source_site=src)
            assert_allclose(C_sp_ng, C_sp_ed, atol=1e-13)

            C_sl_ed = np.array(
                [
                    np.real(
                        np.vdot(psi_sl, (sx[src] @ sx[r] + sy[src] @ sy[r] + sz[src] @ sz[r]) @ psi_sl)
                        / np.vdot(psi_sl, psi_sl)
                    )
                    for r in range(N)
                ]
            )
            C_sl_ng = _jit_spin_corr(gsum_sl, source_site=src)
            assert_allclose(C_sl_ng, C_sl_ed, atol=1e-13)

            C_fg_ed = np.array(
                [
                    np.real(np.trace(rho_fg @ (sx[src] @ sx[r] + sy[src] @ sy[r] + sz[src] @ sz[r])))
                    for r in range(N)
                ]
            )
            C_fg_ng = _jit_spin_corr(fg, source_site=src)
            assert_allclose(C_fg_ng, C_fg_ed, atol=1e-13)

        # --- E. Smooth jax.grad at exact rank-1 and rank-2 zero overlaps (finite-difference check) ---
        word_off = fermion_spin_exchange_word(jnp.asarray(J_off))
        eps_fd = 1.0e-6

        # SpinSlater grad through simultaneous rank-1 zero overlap
        @jax.jit
        def _loss_sp(Ud_b, Uu_b):
            return jnp.real(
                contraction.matrix_element(word_off, sp_branches[0], SpinSlater(Ud_b, Uu_b))
            )

        g_dn, g_up = jax.jit(jax.grad(_loss_sp, argnums=(0, 1)))(sp_branches[1].down, sp_branches[1].up)
        assert bool(jnp.all(jnp.isfinite(g_dn))) and bool(jnp.all(jnp.isfinite(g_up)))
        dU_dn = jnp.asarray(rng.normal(size=(N, 2)) + 1j * rng.normal(size=(N, 2)))
        dU_up = jnp.asarray(rng.normal(size=(N, 2)) + 1j * rng.normal(size=(N, 2)))
        fd_sp = (
            _loss_sp(sp_branches[1].down + eps_fd * dU_dn, sp_branches[1].up + eps_fd * dU_up)
            - _loss_sp(sp_branches[1].down - eps_fd * dU_dn, sp_branches[1].up - eps_fd * dU_up)
        ) / (2.0 * eps_fd)
        ad_sp = jnp.real(jnp.sum(g_dn * dU_dn) + jnp.sum(g_up * dU_up))
        assert_allclose(ad_sp, fd_sp, atol=1e-8)

        # 2N-mode SlaterKet grad through exact rank-1 AND rank-2 zero overlaps (shared compiled kernel!)
        @jax.jit
        def _loss_sl(Ub):
            return jnp.real(contraction.matrix_element(word_off, sl_branches[0], SlaterKet(Ub)))

        _grad_sl = jax.jit(jax.grad(_loss_sl))
        for b_idx in (1, 2):
            g_sl = _grad_sl(sl_branches[b_idx].orbitals)
            assert bool(jnp.all(jnp.isfinite(g_sl)))
            dU_sl = jnp.asarray(rng.normal(size=(2 * N, 4)) + 1j * rng.normal(size=(2 * N, 4)))
            fd_sl = (
                _loss_sl(sl_branches[b_idx].orbitals + eps_fd * dU_sl)
                - _loss_sl(sl_branches[b_idx].orbitals - eps_fd * dU_sl)
            ) / (2.0 * eps_fd)
            ad_sl = jnp.real(jnp.sum(g_sl * dU_sl))
            assert_allclose(ad_sl, fd_sl, atol=1e-7)


# ---------------------------------------------------------------------------
# 2. Exact Subsystem Rényi-2 Entanglement Entropy vs Dense Fock Partial Trace
# ---------------------------------------------------------------------------


def test_gaussian_sum_renyi2_entropy_vs_fock_partial_trace():
    """Verify gaussian_sum_renyi2_entropy to < 1e-13 against dense Fock partial trace, including S_ab=0 and duality."""
    with jax.enable_x64():
        rng = np.random.default_rng(7702)

        # --- A. Multi-branch SlaterKet (N=6, K=3), including exact orthogonal pair S_{01} = 0 ---
        N_sl, K_sl = 6, 3
        Q6 = _random_unitary(rng, N_sl, complex_val=True)
        Us = [
            Q6[:, [0, 1, 2]],
            Q6[:, [3, 4, 5]] @ _random_unitary(rng, K_sl),  # completely orthogonal to branch 0!
            Q6[:, [0, 1, 4]] @ _random_unitary(rng, K_sl),  # rank-1 orthogonal to branch 0!
            _random_unitary(rng, N_sl, complex_val=True)[:, :K_sl],
        ]
        coeffs_np = np.array([0.55 + 0.1j, -0.4 + 0.35j, 0.3 - 0.2j, -0.5 + 0.15j], dtype=np.complex128)
        coeffs = jnp.asarray(coeffs_np)
        gsum_sl = GaussianSum.from_branches(coeffs, [SlaterKet(jnp.asarray(U)) for U in Us])
        S_gram = gsum_sl.gram_matrix()
        assert abs(complex(S_gram[0, 1])) < 1e-14
        assert abs(complex(S_gram[0, 2])) < 1e-14

        for cut in ([0], [0, 1], [0, 2, 4], [1, 3, 5], [0, 1, 2, 3, 4]):
            s2_ed = _fock_partial_trace_renyi2_from_orbitals(coeffs_np, Us, N_sl, cut)
            s2_ng = _jit_renyi2(gsum_sl, cut=tuple(cut))
            assert_allclose(s2_ng, s2_ed, atol=1e-13)
            # Pure-state duality S_2(A) == S_2(B)
            comp = tuple(i for i in range(N_sl) if i not in set(cut))
            s2_comp = _jit_renyi2(gsum_sl, cut=comp)
            assert_allclose(s2_ng, s2_comp, atol=1e-13)

        # Bits unit conversion
        s2_nats = _jit_renyi2(gsum_sl, cut=(0, 1, 2), units="nats")
        s2_bits = _jit_renyi2(gsum_sl, cut=(0, 1, 2), units="bits")
        assert_allclose(s2_bits, s2_nats / np.log(2.0), atol=1e-14)
        # Empty / full subsystem -> S_2 = 0
        assert_allclose(gaussian_sum_renyi2_entropy(gsum_sl, []), 0.0, atol=1e-15)
        assert_allclose(gaussian_sum_renyi2_entropy(gsum_sl, list(range(N_sl))), 0.0, atol=1e-15)

        # --- B. Multi-branch SpinSlater (N=4 sites = 8 spin-orbitals, K_dn=2, K_up=2) ---
        N_sp, K_sp = 4, 2
        Qd = _random_unitary(rng, N_sp, complex_val=True)
        Qu = _random_unitary(rng, N_sp, complex_val=True)
        du_pairs = [
            (Qd[:, [0, 1]], Qu[:, [0, 1]]),
            (Qd[:, [2, 3]] @ _random_unitary(rng, K_sp), Qu[:, [0, 2]] @ _random_unitary(rng, K_sp)),
            (Qd[:, [0, 2]] @ _random_unitary(rng, K_sp), Qu[:, [2, 3]] @ _random_unitary(rng, K_sp)),
            (_random_unitary(rng, N_sp, complex_val=True)[:, :K_sp], _random_unitary(rng, N_sp, complex_val=True)[:, :K_sp]),
        ]
        gsum_sp = GaussianSum.from_branches(
            coeffs, [SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)) for Ud, Uu in du_pairs]
        )
        U_blk_list = [
            np.block(
                [[Ud, np.zeros((N_sp, K_sp), dtype=Ud.dtype)], [np.zeros((N_sp, K_sp), dtype=Uu.dtype), Uu]]
            )
            for Ud, Uu in du_pairs
        ]
        for site_cut in ([0], [0, 1], [0, 2], [1, 2, 3]):
            mode_cut = list(site_cut) + [N_sp + i for i in site_cut]
            s2_ed = _fock_partial_trace_renyi2_from_orbitals(coeffs_np, U_blk_list, 2 * N_sp, mode_cut)
            s2_ng = _jit_renyi2(gsum_sp, cut=tuple(site_cut))
            assert_allclose(s2_ng, s2_ed, atol=1e-13)
            comp = tuple(i for i in range(N_sp) if i not in set(site_cut))
            assert_allclose(s2_ng, _jit_renyi2(gsum_sp, cut=comp), atol=1e-13)

        # --- C. Exact 2-site spin singlet: orthogonal branches with S_{01} = 0, S_2({0}) = ln(2) ---
        singlet = GaussianSum.from_branches(
            jnp.array([1.0, 1.0]),
            [
                SpinSlater(down=jnp.array([[0.0], [1.0]]), up=jnp.array([[1.0], [0.0]])),
                SpinSlater(down=jnp.array([[1.0], [0.0]]), up=jnp.array([[0.0], [1.0]])),
            ],
        )
        assert_allclose(gaussian_sum_renyi2_purity(singlet, [0]), 0.5, atol=1e-14)
        assert_allclose(gaussian_sum_renyi2_entropy(singlet, [0]), np.log(2.0), atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Boutin–Bauer strategy="boutin_bauer" on SIAM, 2CK, SlaterKet, HFBKet, BosonKet
# ---------------------------------------------------------------------------


def test_boutin_bauer_siam_l4_vs_ed():
    """Verify strategy='boutin_bauer' monotone descent, < 1e-5 accuracy, and Sigma(L-1) -> 0 on L=4 SIAM."""
    with jax.enable_x64():
        L, U, t_prime = 4, 2.0, 0.6
        H_siam, t_mat, U_vec = _build_siam_hamiltonian(L, U=U, t_prime=t_prime, t=1.0)
        E_ed, _, _, C_ed = _sector_spin_ed(t_mat, U_vec, None, k_dn=L // 2, k_up=L // 2)

        # Spin-broken M=1 initial seed (magnetic moment on impurity site 0)
        h_dn = t_mat.copy()
        h_up = t_mat.copy()
        h_dn[0, 0] -= 0.4
        h_up[0, 0] += 0.4
        b0 = SpinSlater(
            down=jnp.asarray(np.linalg.eigh(h_dn)[1][:, : L // 2]),
            up=jnp.asarray(np.linalg.eigh(h_up)[1][:, : L // 2]),
        )
        init1 = GaussianSum.from_branches(jnp.array([1.0]), [b0])

        # Monotone energy decrease across target ranks M = 1 -> 2 -> 4 -> 6 via boutin_bauer rank growth
        energies = []
        st_cur = init1
        for m_target in (1, 2, 4, 6):
            sol = jax.jit(
                lambda st, m=m_target: minimize_gaussian_sum(
                    H_siam,
                    st,
                    strategy="boutin_bauer",
                    target_branches=m,
                    grow_every=25,
                    perturb_scale=0.35,
                    max_steps=200,
                    tol=1e-9,
                    lr=0.25,
                    seed=17,
                )
            )(st_cur)
            energies.append(float(sol.value))
            st_cur = sol.x
        assert energies[1] < energies[0]
        assert energies[2] <= energies[1] + 1e-10
        assert energies[-1] - E_ed < 1e-5
        assert energies[-1] >= E_ed - 1e-12

        # Screening cloud sum rule Sigma(L-1) -> 0 and C(r) matching ED
        C_ng = np.asarray(_jit_spin_corr(st_cur, source_site=0))
        assert_allclose(C_ng, C_ed, atol=2e-3)
        sigma_end = 1.0 + float(np.sum(C_ng[1:]) / C_ng[0])
        assert abs(sigma_end) < 2e-3


def _build_2ck_l3_seed():
    L, t, J = 3, 0.5, 1.0
    n_sites = 2 * L
    H_2ck, t_mat, J_mat = _build_2ck_hamiltonian(L, J=J, t=t)
    h_bath = t_mat[1:, 1:]
    _, v_bath = np.linalg.eigh(h_bath)
    # Branch 0: site 0 occupied in down (L-1 bath modes + site 0), empty in up (L bath modes)
    Ud0 = np.zeros((n_sites, L), dtype=np.float64)
    Ud0[0, 0] = 1.0
    Ud0[1:, 1:] = v_bath[:, : L - 1]
    Uu0 = np.zeros((n_sites, L), dtype=np.float64)
    Uu0[1:, :] = v_bath[:, :L]
    return L, n_sites, H_2ck, t_mat, J_mat, Ud0, Uu0


def test_boutin_bauer_2ck_l3_rank_growth():
    """Verify monotone gradual rank growth M=2 -> M=4 via strategy='boutin_bauer' on 6-site 2CK."""
    with jax.enable_x64():
        _, _, H_2ck, _, _, Ud0, Uu0 = _build_2ck_l3_seed()
        b0 = SpinSlater(down=jnp.asarray(Ud0), up=jnp.asarray(Uu0))
        b1 = SpinSlater(down=jnp.asarray(Uu0), up=jnp.asarray(Ud0))
        init2 = GaussianSum.from_branches(jnp.array([1.0, 1.0]), [b0, b1])

        sol2 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_2ck, st, strategy="boutin_bauer", max_steps=80, tol=1e-9, lr=0.25, seed=23
            )
        )(init2)
        sol4 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_2ck,
                st,
                strategy="boutin_bauer",
                target_branches=4,
                grow_every=20,
                perturb_scale=0.30,
                max_steps=80,
                tol=1e-9,
                lr=0.25,
                seed=23,
            )
        )(init2)
        E2 = float(sol2.value)
        E4 = float(sol4.value)
        assert E2 < float(_jit_expect(H_2ck, init2))
        assert E4 < E2 - 1e-2


def test_boutin_bauer_2ck_l3_6sites_vs_ed():
    """Verify strategy='boutin_bauer' on 2L=6 symmetric Two-Channel Kondo vs exact ED (< 1e-5, n_0=1, Var(n_0)<1e-10)."""
    with jax.enable_x64():
        L, n_sites, H_2ck, t_mat, J_mat, Ud0, Uu0 = _build_2ck_l3_seed()
        E_ed, n0_ed, var_n0_ed, C_ed = _sector_spin_ed(t_mat, None, J_mat, k_dn=L, k_up=L)
        assert abs(n0_ed - 1.0) < 1e-12
        assert var_n0_ed < 1e-12

        # High-accuracy M=16 SpinSlater GaussianSum via boutin_bauer (< 1e-5 vs ED, n_0=1, Var(n_0)<1e-10)
        rng = np.random.default_rng(7)
        branches16: list[SpinSlater] = []
        for k in range(8):
            Ud = Ud0.copy()
            Uu = Uu0.copy()
            if k > 0:
                Ad = rng.normal(scale=0.35, size=(n_sites - 1, n_sites - 1))
                Ad = Ad - Ad.T
                Au = rng.normal(scale=0.35, size=(n_sites - 1, n_sites - 1))
                Au = Au - Au.T
                Qd = np.linalg.solve(np.eye(n_sites - 1) - 0.5 * Ad, np.eye(n_sites - 1) + 0.5 * Ad)
                Qu = np.linalg.solve(np.eye(n_sites - 1) - 0.5 * Au, np.eye(n_sites - 1) + 0.5 * Au)
                Ud[1:, 1:] = Qd @ Ud0[1:, 1:]
                Uu[1:, :] = Qu @ Uu0[1:, :]
            branches16.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))
            branches16.append(SpinSlater(down=jnp.asarray(Uu), up=jnp.asarray(Ud)))
        init16 = GaussianSum.from_branches(jnp.ones(16), branches16)
        sol16 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_2ck,
                st,
                strategy="boutin_bauer",
                max_steps=300,
                tol=1e-10,
                lr=0.3,
            )
        )(init16)
        E16 = float(sol16.value)
        assert E16 - E_ed < 1e-5
        assert E16 >= E_ed - 1e-12

        # Exact impurity occupation <n_0> = 1 and Var(n_0) < 1e-10
        n0_mat = jnp.zeros((n_sites, n_sites)).at[0, 0].set(1.0)
        n0_op = fermion_quadratic_word(n0_mat)
        # n_0^2 = (n_{0,dn} + n_{0,up})^2 = n_0 + 2 n_{0,dn} n_{0,up}
        V_2n = jnp.zeros((2 * n_sites, 2 * n_sites)).at[0, n_sites].set(2.0).at[n_sites, 0].set(2.0)
        n0_sq_op = n0_op + fermion_density_density_word(V_2n)
        n0_val, n0_sq_val, C_ng_j = jax.jit(
            lambda st: (st.expect(n0_op), st.expect(n0_sq_op), contraction.spin_spin_correlations(st, source_site=0))
        )(sol16.x)
        n0_val = float(n0_val)
        var_n0 = max(float(n0_sq_val) - n0_val * n0_val, 0.0)
        assert_allclose(n0_val, 1.0, atol=1e-9)
        assert var_n0 < 1e-10

        # Channel-summed spin-spin correlation K(r) matches exact ED!
        C_ng = np.asarray(C_ng_j)
        K_ed = np.array([C_ed[r] + C_ed[L + r - 1] for r in range(1, L)])
        K_ng = np.array([C_ng[r] + C_ng[L + r - 1] for r in range(1, L)])
        assert_allclose(K_ng, K_ed, atol=5e-4)
        assert_allclose(C_ng[0], 0.75, atol=1e-9)


def test_boutin_bauer_uniform_slater():
    """Verify strategy='boutin_bauer' (including rank growth) works on SlaterKet."""
    with jax.enable_x64():
        lat4 = ng.lattice.PeriodicLattice.chain(4)
        H_tv = fermion_quadratic_word(lat4.hopping_matrix(t=1.0)) + fermion_density_density_word(
            2.0 * lat4.adjacency_matrix()
        )
        ket_sl = SlaterKet.fermi_sea(
            lat4.hopping_matrix(t=1.0) + jnp.diag(jnp.array([0.2, -0.2, 0.2, -0.2])), n_occ=2
        )
        init_sl = GaussianSum.from_branches(jnp.array([1.0]), [ket_sl])
        e0_sl = float(_jit_expect(H_tv, init_sl))
        sol_sl = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_tv, st, strategy="boutin_bauer", target_branches=3, grow_every=15, max_steps=60, lr=0.2, seed=3
            )
        )(init_sl)
        assert sol_sl.x.n_branches == 3
        assert float(sol_sl.value) < e0_sl - 1e-3


def test_boutin_bauer_uniform_hfb():
    """Verify strategy='boutin_bauer' (including rank growth) works on HFBKet."""
    with jax.enable_x64():
        lat4 = ng.lattice.PeriodicLattice.chain(4)
        t4 = lat4.hopping_matrix(t=1.0)
        Delta = jnp.array(
            [[0.0, 0.4, 0.0, -0.4], [-0.4, 0.0, 0.4, 0.0], [0.0, -0.4, 0.0, 0.4], [0.4, 0.0, -0.4, 0.0]]
        )
        H_hfb = (
            fermion_quadratic_word(t4)
            + fermion_quadratic_word(Delta, kind="fermion_pairing")
            + fermion_density_density_word(1.0 * lat4.adjacency_matrix())
        )
        Z0 = 0.2 * Delta
        ket_hfb = HFBKet.from_thouless(Z0)
        init_hfb = GaussianSum.from_branches(jnp.array([1.0]), [ket_hfb])
        e0_hfb = float(_jit_expect(H_hfb, init_hfb))
        sol_hfb = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_hfb, st, strategy="boutin_bauer", target_branches=2, grow_every=10, max_steps=50, lr=0.15, seed=5
            )
        )(init_hfb)
        assert sol_hfb.x.n_branches == 2
        assert float(sol_hfb.value) < e0_hfb


def test_boutin_bauer_uniform_boson():
    """Verify strategy='boutin_bauer' (including rank growth) works on BosonKet."""
    with jax.enable_x64():
        H_harm = Harmonic(jnp.diag(jnp.array([2.0, 2.0])), jnp.array([0.8, -0.4]))
        ket_b = BosonKet(Coherent(jnp.array([0.5, 0.5])), jnp.asarray(0.0))
        init_b = GaussianSum.from_branches(jnp.array([1.0]), [ket_b])
        e0_b = float(_jit_expect(H_harm, init_b))
        sol_b = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_harm, st, strategy="boutin_bauer", target_branches=2, grow_every=10, max_steps=60, lr=0.2, seed=7
            )
        )(init_b)
        assert sol_b.x.n_branches == 2
        assert float(sol_b.value) < e0_b


# ---------------------------------------------------------------------------
# 4. Symmetry Permutation Helpers & minimize_projected_gaussian_sum vs ED
# ---------------------------------------------------------------------------


def test_symmetry_perms_and_projected_vap_hubbard_2x2():
    """Verify square_d4_perms, space_group_perms, spin_flip=True, and minimize_projected_gaussian_sum on 2x2 Hubbard."""
    with jax.enable_x64():
        # Group closure and adjacency invariance across 1D, 2x2, 2x4, 4x4, tilted_8
        for lat, expected_q in [
            (ng.lattice.PeriodicLattice.chain(4), 8),
            (ng.lattice.PeriodicLattice.hypercube((2, 2)), 8),
            (ng.lattice.PeriodicLattice.hypercube((2, 4)), 16),
            (ng.lattice.PeriodicLattice.hypercube((4, 4)), 128),
            (ng.lattice.PeriodicLattice.tilted_8(), 64),
        ]:
            sg = np.asarray(space_group_perms(lat))
            assert sg.shape == (expected_q, lat.n_sites)
            assert np.array_equal(sg[0], np.arange(lat.n_sites))  # identity first
            adj = np.asarray(lat.adjacency_matrix())
            for p in sg:
                assert_allclose(adj[p[:, None], p[None, :]], adj, atol=1e-12)
            # Closure under composition
            sg_set = {tuple(row.tolist()) for row in sg}
            for p in sg[: min(8, len(sg))]:
                for q in sg[: min(8, len(sg))]:
                    assert tuple(p[q].tolist()) in sg_set

        assert square_d4_perms(4, 4).shape == (8, 16)
        assert square_d4_perms(2, 2, unique=False).shape == (8, 4)
        assert square_d4_perms(2, 2, unique=True).shape == (2, 4)
        assert square_d4_perms(2, 4, unique=True).shape == (2, 8)

        # Verify M=1 projected_hamiltonian_matrix matches SymmetryProjectedState identically
        lat22 = ng.lattice.PeriodicLattice.hypercube((2, 2))
        H_hub = Hubbard.square((2, 2), U=4.0, t=1.0, pbc=True)
        E_ed, _, _, _ = _sector_spin_ed(
            np.asarray(H_hub.hopping), np.full(4, 4.0), None, k_dn=2, k_up=2
        )

        rng = np.random.default_rng(7704)
        t_np = np.asarray(H_hub.hopping, dtype=np.float64)
        stagger = np.array([1.0, -1.0, -1.0, 1.0])
        nd = 0.08 * rng.normal(size=(4, 4))
        nd = 0.5 * (nd + nd.T)
        nu = 0.08 * rng.normal(size=(4, 4))
        nu = 0.5 * (nu + nu.T)
        ket0 = SpinSlater(
            down=jnp.asarray(np.linalg.eigh(t_np + np.diag(0.9 * stagger) + nd)[1][:, :2]),
            up=jnp.asarray(np.linalg.eigh(t_np - np.diag(0.9 * stagger) + nu)[1][:, :2]),
        )

        perms_t = translation_perms(lat22)
        perms_sg = space_group_perms(lat22)

        # Match project_translation vs project_symmetry vs projected_hamiltonian_matrix
        st_tr = project_translation(ket0, lat22, k_index=0)
        st_sym = project_symmetry(ket0, perms_t)
        st_sg_sf = project_symmetry(ket0, perms_sg, spin_flip=True)
        g1 = GaussianSum.from_branches(jnp.array([1.0]), [ket0])

        @jax.jit
        def _check_proj_identities(tr, sym, sg_sf, g_in):
            e_tr = tr.expect(H_hub)
            e_sym = sym.expect(H_hub)
            e_sg = sg_sf.expect(H_hub)
            S1_, H1_ = contraction.projected_hamiltonian_matrix(H_hub, g_in, perms_sg, spin_flip=True)
            v_ref = contraction.energy_variance(H_hub, sg_sf)
            v_proj = contraction.projected_energy_variance(H_hub, g_in, perms_sg, spin_flip=True)
            return e_tr, e_sym, e_sg, S1_, H1_, v_ref, v_proj

        e_tr, e_sym, e_sg, S1, H1, var_ref, var_proj = _check_proj_identities(st_tr, st_sym, st_sg_sf, g1)
        assert_allclose(e_sym, e_tr, atol=1e-13)
        assert_allclose(H1[0, 0] / S1[0, 0], e_sg, atol=1e-13)
        assert_allclose(var_proj, var_ref, atol=1e-13)

        # Verify minimize_projected_gaussian_sum across all three strategies vs 2x2 Hubbard ED!
        # On 2x2 Hubbard at half filling (U=4), the ground state has k=0, B_1 (d-wave: C_4=-1),
        # and spin-singlet (+1) symmetry; the lowest A_1 (C_4=+1) eigenstate lies at E_A1.
        t_set = {tuple(row.tolist()) for row in np.asarray(perms_t)}
        w_b1 = jnp.asarray(
            [1.0 / len(perms_sg) if tuple(row.tolist()) in t_set else -1.0 / len(perms_sg) for row in np.asarray(perms_sg)],
            dtype=jnp.float64,
        )

        sol_varpro = jax.jit(
            lambda st: minimize_projected_gaussian_sum(
                H_hub,
                st,
                perms_t,
                spin_flip=True,
                strategy="varpro",
                max_steps=100,
                tol=1e-9,
                lr=0.2,
            )
        )(g1)
        sol_fed = jax.jit(
            lambda st: minimize_projected_gaussian_sum(
                H_hub,
                st,
                perms_t,
                spin_flip=True,
                strategy="greedy_fed",
                target_branches=2,
                max_steps=100,
                tol=1e-9,
                lr=0.2,
                seed=11,
            )
        )(g1)
        sol_bb_b1 = jax.jit(
            lambda st: minimize_projected_gaussian_sum(
                H_hub,
                st,
                perms_sg,
                weights=w_b1,
                spin_flip=True,
                strategy="boutin_bauer",
                target_branches=2,
                grow_every=20,
                max_steps=120,
                tol=1e-9,
                lr=0.2,
                seed=13,
            )
        )(g1)
        sol_bb_a1 = jax.jit(
            lambda st: minimize_projected_gaussian_sum(
                H_hub,
                st,
                perms_sg,
                spin_flip=True,
                strategy="boutin_bauer",
                max_steps=120,
                tol=1e-9,
                lr=0.2,
            )
        )(g1)
        E_uhf = float(
            jax.jit(
                lambda st: minimize_gaussian_sum(H_hub, st, strategy="varpro", max_steps=100, lr=0.2)
            )(g1).value
        )
        assert float(sol_varpro.value) < E_uhf - 0.1
        assert float(sol_fed.value) <= float(sol_varpro.value) + 1e-6
        # Exact ground state in k=0, B_1 (d-wave), spin-singlet sector (machine precision!)
        assert_allclose(sol_bb_b1.value, E_ed, atol=1e-11)
        var_b1 = float(
            jax.jit(
                lambda st: contraction.projected_energy_variance(
                    H_hub, st, perms_sg, weights=w_b1, spin_flip=True
                )
            )(sol_bb_b1.x)
        )
        assert var_b1 < 1e-10
        # Trivial A_1 irrep (weights=None) stays strictly variational above E_ed with tiny variance
        assert float(sol_bb_a1.value) > E_ed + 0.5
        var_a1 = float(
            jax.jit(
                lambda st: contraction.projected_energy_variance(H_hub, st, perms_sg, spin_flip=True)
            )(sol_bb_a1.x)
        )
        assert var_a1 < 5e-3
