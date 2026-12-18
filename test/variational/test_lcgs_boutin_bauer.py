"""Exact Fock-space ED verification of PR #77: spin-exchange, Rényi-2 entropy, Boutin–Bauer LCGS, and symmetry-projected VAP."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import fock
from gaussianx.minimizers import (
    BoutinBauer,
    minimize_gaussian_sum,
    minimize_projected_gaussian_sum,
    perturb_sites,
    spin_flip_pair,
)
from gaussianx.observable.entanglement import (
    gaussian_sum_renyi2_entropy,
    gaussian_sum_renyi2_profile,
    gaussian_sum_renyi2_purity,
)
from gaussianx.operator import (
    Harmonic,
    Hubbard,
    OperatorWord,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)
from gaussianx.vqs import (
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


def _random_unitary(rng: np.random.Generator, n: int, *, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


def _sector_spin_ed(
    t_mat: np.ndarray,
    U_vec: np.ndarray | None,
    J_mat: np.ndarray | None,
    k_dn: int,
    k_up: int,
):
    """Exact diagonalization in fixed (k_dn, k_up) spin sector via `gaussianx.fock`."""
    n_sites = t_mat.shape[0]
    sp = fock.FermionFock(2 * n_sites, (k_dn, k_up))
    H_op = fermion_quadratic_word(jnp.asarray(t_mat))
    if U_vec is not None:
        H_op = H_op + OperatorWord("hubbard_onsite", "fermion", jnp.asarray(U_vec))
    if J_mat is not None:
        H_op = H_op + fermion_spin_exchange_word(jnp.asarray(J_mat))

    H_fock = fock.compile_operator(H_op, sp)
    e0, psi0 = fock.ground_state(H_fock)

    occ = sp.occupations
    n0_diag = occ[:, 0] + occ[:, n_sites]
    p0 = jnp.abs(psi0) ** 2
    n0_mean = float(jnp.sum(p0 * n0_diag))
    n0_var = float(jnp.sum(p0 * (n0_diag - n0_mean) ** 2))

    # C(r) = <S_0 . S_r>
    C_ed = np.zeros(n_sites, dtype=np.float64)
    for r in range(n_sites):
        J_probe = np.zeros((n_sites, n_sites), dtype=np.float64)
        J_probe[0, r] = 1.0
        J_probe[r, 0] = 1.0
        scale = 2.0 if r == 0 else 1.0
        op_r = fock.compile_operator(
            fermion_spin_exchange_word(jnp.asarray(scale * J_probe)), sp, mode="matvec"
        )
        C_ed[r] = float(jnp.real(fock.expect(op_r, psi0)))

    return float(e0), n0_mean, n0_var, C_ed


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


@pytest.mark.slow
def test_spin_exchange_word_and_correlations_vs_fock_ed():
    """Verify fermion_spin_exchange_word and spin_spin_correlations to < 1e-13 on SpinSlater, SlaterKet, and FermionGaussian."""
    with jax.enable_x64():
        N = 4
        sp_full = fock.FermionFock(2 * N, spinful=True)
        sx_j, sy_j, sz_j = sp_full.spin_ops()
        sx = [np.asarray(x) for x in sx_j]
        sy = [np.asarray(x) for x in sy_j]
        sz = [np.asarray(x) for x in sz_j]
        rng = np.random.default_rng(7701)

        A = rng.normal(scale=0.7, size=(N, N))
        J_off = 0.5 * (A + A.T)
        np.fill_diagonal(J_off, 0.0)
        J_full = J_off + np.diag([0.3, -0.2, 0.4, -0.1])

        for J_np in (J_off, J_full):
            word = fermion_spin_exchange_word(jnp.asarray(J_np))
            H_ed = np.asarray(fock.to_dense(word, sp_full))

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
            sp_kets_ed = [np.asarray(fock.state_vector(b, sp_full)) for b in sp_branches]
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

            psi_sp = np.asarray(fock.state_vector(gsum_sp, sp_full))
            assert_allclose(E_sp_ng, fock.expect(H_ed, psi_sp).real, atol=1e-13)

            # --- B. 2N-mode SlaterKet with spin-mixing AND rank-1/rank-2 zero overlaps ---
            Q2 = _random_unitary(rng, 2 * N, complex_val=True)
            U2_list = [
                Q2[:, [0, 1, 2, 3]],
                Q2[:, [0, 1, 2, 4]] @ _random_unitary(rng, 4),  # rank-1 zero overlap
                Q2[:, [0, 1, 4, 5]] @ _random_unitary(rng, 4),  # rank-2 zero overlap
                _random_unitary(rng, 2 * N, complex_val=True)[:, :4],
            ]
            sl_branches = [SlaterKet(jnp.asarray(U)) for U in U2_list]
            sl_kets_ed = [np.asarray(fock.state_vector(b, sp_full)) for b in sl_branches]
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
            rho_fg = np.asarray(fock.density_matrix(fg, sp_full))
            assert_allclose(_jit_expect(word, fg), fock.expect(H_ed, rho_fg).real, atol=1e-13)

        # --- D. spin_spin_correlations(state, source_site) vs ED across all state types ---
        psi_sl = np.asarray(fock.state_vector(gsum_sl, sp_full))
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


@pytest.mark.slow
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

        sp_sl = fock.FermionFock(N_sl)
        psi_sl_fock = fock.state_vector(gsum_sl, sp_sl, normalize=True)
        for cut in ([0], [0, 1], [0, 2, 4], [1, 3, 5], [0, 1, 2, 3, 4]):
            s2_ed = float(fock.renyi2_entropy(fock.partial_trace(psi_sl_fock, sp_sl, cut)))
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
        sp_2n = fock.FermionFock(2 * N_sp, spinful=True)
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
        psi_sp_fock = fock.state_vector(gsum_sp, sp_2n, normalize=True)
        for site_cut in ([0], [0, 1], [0, 2], [1, 2, 3]):
            mode_cut = list(site_cut) + [N_sp + i for i in site_cut]
            s2_ed = float(fock.renyi2_entropy(fock.partial_trace(psi_sp_fock, sp_2n, mode_cut)))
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
def test_sparse_spin_exchange_matches_dense_across_ansatze():
    """Verify sparse-support fermion_spin_exchange matches dense contraction to < 1e-14 under JIT."""
    from gaussianx.gaussian import transition

    with jax.enable_x64():
        rng = np.random.default_rng(7709)
        N = 12
        # Sparse 2-bond Kondo coupling (only 3 active sites out of 12):
        J_np = np.zeros((N, N), dtype=np.float64)
        J_np[0, 1] = J_np[1, 0] = 1.35
        J_np[0, 6] = J_np[6, 0] = -0.85
        J_np[0, 0] = 0.4
        J_j = jnp.asarray(J_np)
        w_sparse = fermion_spin_exchange_word(J_j)
        w_dense = OperatorWord("fermion_spin_exchange", "fermion", J_j)  # no sparse sites support
        assert tuple(int(i) for i in np.asarray(w_sparse.sites)) == (0, 1, 6)

        # (a) SlaterKet: well-conditioned, rank-1 zero overlap, rank-2 zero overlap, plus jax.grad:
        Q2 = _random_unitary(rng, 2 * N, complex_val=True)
        K = 6
        sl_a = SlaterKet(jnp.asarray(Q2[:, :K]))
        sl_b_wc = SlaterKet(jnp.asarray(_random_unitary(rng, 2 * N, complex_val=True)[:, :K]))
        sl_b_r1 = SlaterKet(jnp.asarray(Q2[:, [0, 1, 2, 3, 4, K]] @ _random_unitary(rng, K)))
        sl_b_r2 = SlaterKet(jnp.asarray(Q2[:, [0, 1, 2, 3, K, K + 1]] @ _random_unitary(rng, K)))

        jit_me = jax.jit(lambda w, a, b: contraction.matrix_element(w, a, b))
        for sl_b in (sl_b_wc, sl_b_r1, sl_b_r2):
            v_sp = jit_me(w_sparse, sl_a, sl_b)
            v_dn = jit_me(w_dense, sl_a, sl_b)
            assert_allclose(v_sp, v_dn, atol=1e-14)
            # Also verify direct transition.slater_spin_exchange sparse vs dense:
            tr_ab = transition.slater_transition(sl_a.orbitals, sl_b.orbitals)
            t_sp = transition.slater_spin_exchange(tr_ab, J_j, active_sites=jnp.array([0, 1, 6]))
            t_dn = transition.slater_spin_exchange(tr_ab, J_j, active_sites=None)
            assert_allclose(t_sp, t_dn, atol=1e-14)

        g_sp = jax.jit(jax.grad(lambda U: jnp.real(contraction.matrix_element(w_sparse, sl_a, SlaterKet(U)))))(
            sl_b_r2.orbitals
        )
        g_dn = jax.jit(jax.grad(lambda U: jnp.real(contraction.matrix_element(w_dense, sl_a, SlaterKet(U)))))(
            sl_b_r2.orbitals
        )
        assert_allclose(g_sp, g_dn, atol=1e-13)

        # (b) SpinSlater (well-conditioned + simultaneous rank-1 zero overlap + grad):
        Qd = _random_unitary(rng, N, complex_val=True)
        Qu = _random_unitary(rng, N, complex_val=True)
        sp_a = SpinSlater(down=jnp.asarray(Qd[:, :4]), up=jnp.asarray(Qu[:, :4]))
        sp_b_wc = SpinSlater(
            down=jnp.asarray(_random_unitary(rng, N, complex_val=True)[:, :4]),
            up=jnp.asarray(_random_unitary(rng, N, complex_val=True)[:, :4]),
        )
        sp_b_r1 = SpinSlater(
            down=jnp.asarray(Qd[:, [0, 1, 2, 5]] @ _random_unitary(rng, 4)),
            up=jnp.asarray(Qu[:, [0, 1, 2, 5]] @ _random_unitary(rng, 4)),
        )
        for sp_b in (sp_b_wc, sp_b_r1):
            assert_allclose(jit_me(w_sparse, sp_a, sp_b), jit_me(w_dense, sp_a, sp_b), atol=1e-14)

        # (c) HFBKet & FermionGaussian:
        Z1 = rng.normal(scale=0.15, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.15, size=(2 * N, 2 * N))
        Z1 = 0.5 * (Z1 - Z1.T)
        Z2 = rng.normal(scale=0.15, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.15, size=(2 * N, 2 * N))
        Z2 = 0.5 * (Z2 - Z2.T)
        hfb_a, hfb_b = HFBKet.from_thouless(jnp.asarray(Z1)), HFBKet.from_thouless(jnp.asarray(Z2))
        assert_allclose(jit_me(w_sparse, hfb_a, hfb_b), jit_me(w_dense, hfb_a, hfb_b), atol=1e-13)

        Mh = rng.normal(scale=0.3, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.2, size=(2 * N, 2 * N))
        h1 = 0.5 * (Mh + Mh.conj().T)
        Md = rng.normal(scale=0.2, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.15, size=(2 * N, 2 * N))
        D1 = 0.5 * (Md - Md.T)
        fg = FermionGaussian.thermal(jnp.asarray(np.block([[h1, D1], [D1.conj().T, -h1.T]])))
        assert_allclose(_jit_expect(w_sparse, fg), _jit_expect(w_dense, fg), atol=1e-14)


@pytest.mark.slow
def test_gaussian_sum_renyi2_profile_compiled_scan():
    """Verify compiled lax.scan gaussian_sum_renyi2_profile matches per-cut evaluator to < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(7710)
        coeffs = jnp.array([0.6 + 0.1j, -0.45 + 0.3j, 0.35 - 0.25j], dtype=jnp.complex128)

        # (a) SlaterKet with exact orthogonal pair S_{01} = 0:
        N_sl, K_sl = 8, 4
        Q = _random_unitary(rng, N_sl, complex_val=True)
        gsum_sl = GaussianSum.from_branches(
            coeffs,
            [
                SlaterKet(jnp.asarray(Q[:, :K_sl])),
                SlaterKet(jnp.asarray(Q[:, K_sl:] @ _random_unitary(rng, K_sl))),
                SlaterKet(jnp.asarray(_random_unitary(rng, N_sl, complex_val=True)[:, :K_sl])),
            ],
        )
        prof_sl = jax.jit(gaussian_sum_renyi2_profile)(gsum_sl)
        ref_sl = jnp.array([gaussian_sum_renyi2_entropy(gsum_sl, range(k)) for k in range(1, N_sl)])
        assert_allclose(prof_sl, ref_sl, atol=1e-13)

        # Custom cut_sizes, site_order, units="bits", and return_purity=True:
        order = (0, 4, 2, 6, 1, 5, 3, 7)
        cuts = (0, 2, 5, N_sl)
        s2_bits, pur = jax.jit(
            lambda st: gaussian_sum_renyi2_profile(
                st, cut_sizes=cuts, site_order=order, units="bits", return_purity=True
            )
        )(gsum_sl)
        ref_bits = jnp.array(
            [gaussian_sum_renyi2_entropy(gsum_sl, order[:k], units="bits") for k in cuts]
        )
        ref_pur = jnp.array([gaussian_sum_renyi2_purity(gsum_sl, order[:k]) for k in cuts])
        assert_allclose(s2_bits, ref_bits, atol=1e-13)
        assert_allclose(pur, ref_pur, atol=1e-13)

        # (b) SpinSlater all-cuts profile:
        N_sp, K_sp = 6, 3
        Qd = _random_unitary(rng, N_sp, complex_val=True)
        Qu = _random_unitary(rng, N_sp, complex_val=True)
        gsum_sp = GaussianSum.from_branches(
            coeffs,
            [
                SpinSlater(down=jnp.asarray(Qd[:, :K_sp]), up=jnp.asarray(Qu[:, :K_sp])),
                SpinSlater(
                    down=jnp.asarray(Qd[:, K_sp:] @ _random_unitary(rng, K_sp)),
                    up=jnp.asarray(Qu[:, [0, 2, 4]] @ _random_unitary(rng, K_sp)),
                ),
                SpinSlater(
                    down=jnp.asarray(_random_unitary(rng, N_sp, complex_val=True)[:, :K_sp]),
                    up=jnp.asarray(_random_unitary(rng, N_sp, complex_val=True)[:, :K_sp]),
                ),
            ],
        )
        prof_sp = jax.jit(gaussian_sum_renyi2_profile)(gsum_sp)
        ref_sp = jnp.array([gaussian_sum_renyi2_entropy(gsum_sp, range(k)) for k in range(1, N_sp)])
        assert_allclose(prof_sp, ref_sp, atol=1e-13)


def test_lcgs_perturb_sites_and_spin_flip_pair():
    """Verify `perturb_sites` exact locality/orthonormality and `spin_flip_pair` escaping RHF saddle."""
    with jax.enable_x64():
        L, K = 8, 4
        rng = np.random.default_rng(55)
        Ud = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)))[0], dtype=jnp.float64)
        Uu = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)))[0], dtype=jnp.float64)
        st_spin = SpinSlater(down=Ud, up=Uu)
        st_slater = SlaterKet(orbitals=Ud)
        sites = [0, 1, 2, 3]
        outside, inside = np.arange(4, 8), np.arange(4)
        key = jax.random.PRNGKey(123)

        # 1. perturb_sites on SpinSlater under jit (spin="both", "down", "up", "same")
        p_both = jax.jit(lambda s, k: perturb_sites(s, sites, k, scale=0.4, spin="both"))(st_spin, key)
        np.testing.assert_array_equal(p_both.down[outside], Ud[outside])
        np.testing.assert_array_equal(p_both.up[outside], Uu[outside])
        np.testing.assert_allclose(p_both.down.T @ p_both.down, np.eye(K), atol=1e-14)
        np.testing.assert_allclose(p_both.up.T @ p_both.up, np.eye(K), atol=1e-14)
        assert float(jnp.linalg.norm(p_both.down[inside] - Ud[inside])) > 1e-2

        p_down = perturb_sites(st_spin, slice(0, 4), key, scale=0.4, spin="down")
        np.testing.assert_array_equal(p_down.up, Uu)
        np.testing.assert_array_equal(p_down.down[outside], Ud[outside])

        p_up = perturb_sites(st_spin, sites, key, scale=0.4, spin="up")
        np.testing.assert_array_equal(p_up.down, Ud)
        np.testing.assert_array_equal(p_up.up[outside], Uu[outside])

        # spin="same" applies identical rotation to down and up
        st_eq = SpinSlater(down=Ud, up=Ud)
        p_same = perturb_sites(st_eq, sites, key, scale=0.4, spin="same")
        np.testing.assert_allclose(p_same.down, p_same.up, rtol=1e-14, atol=1e-14)

        # Complex SlaterKet + GaussianSum batching
        Uc = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)) + 1j * rng.normal(size=(L, K)))[0], dtype=jnp.complex128)
        p_sl = perturb_sites(SlaterKet(orbitals=Uc), sites, key, scale=0.3)
        np.testing.assert_array_equal(p_sl.orbitals[outside], Uc[outside])
        np.testing.assert_allclose(p_sl.orbitals.conj().T @ p_sl.orbitals, np.eye(K), atol=1e-14)
        assert float(jnp.linalg.norm(p_sl.orbitals[inside] - Uc[inside])) > 1e-2

        # Real SlaterKet: the row rotation is orthogonal with a generator of Frobenius norm `scale`
        p_real = perturb_sites(st_slater, sites, key, scale=0.3)
        assert isinstance(p_real, SlaterKet)
        np.testing.assert_array_equal(p_real.orbitals[outside], Ud[outside])
        Q, *_ = np.linalg.lstsq(np.asarray(Ud[inside]).T, np.asarray(p_real.orbitals[inside]).T, rcond=None)
        Q = Q.T
        np.testing.assert_allclose(Q.T @ Q, np.eye(len(sites)), atol=1e-13)
        A_gen = 2.0 * np.linalg.solve(Q + np.eye(len(sites)), Q - np.eye(len(sites)))
        np.testing.assert_allclose(A_gen, -A_gen.T, atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(A_gen), 0.3, rtol=1e-12)

        # Batched branches of a GaussianSum receive independent rotations; invalid selections raise
        gs_b = perturb_sites(GaussianSum.from_branches(jnp.ones(2), [st_spin, st_spin]), sites, key, scale=0.4)
        np.testing.assert_array_equal(gs_b.branches.down[:, outside], jnp.stack([Ud, Ud])[:, outside])
        np.testing.assert_allclose(gs_b.branches.up.mT @ gs_b.branches.up, np.broadcast_to(np.eye(K), (2, K, K)), atol=1e-14)
        assert float(jnp.linalg.norm(gs_b.branches.down[0] - gs_b.branches.down[1])) > 1e-2
        for bad in ([0, 0, 1], [], [L]):
            with pytest.raises((ValueError, IndexError)):
                perturb_sites(st_spin, bad, key)

        # 2. spin_flip_pair construction & expansion
        gs2 = spin_flip_pair(st_spin)
        assert gs2.n_branches == 2
        np.testing.assert_array_equal(gs2.branch(0).down, Ud)
        np.testing.assert_array_equal(gs2.branch(0).up, Uu)
        np.testing.assert_array_equal(gs2.branch(1).down, Uu)
        np.testing.assert_array_equal(gs2.branch(1).up, Ud)

        gs4 = spin_flip_pair(gs2)
        np.testing.assert_array_equal(gs4.branches.down, jnp.stack([Ud, Uu, Uu, Ud]))
        np.testing.assert_array_equal(gs4.branches.up, jnp.stack([Uu, Ud, Ud, Uu]))
        with pytest.raises(ValueError, match="key"):
            spin_flip_pair(st_spin, target_branches=4)

        gs6 = spin_flip_pair(st_spin, target_branches=6, sites=sites, key=key, scale=0.35)
        assert gs6.n_branches == 6
        # Branch pairs (0,1), (2,3), (4,5) are exact spin-flip partners and preserve rows outside `sites`
        for p_idx in range(3):
            ba, bb_s = gs6.branch(2 * p_idx), gs6.branch(2 * p_idx + 1)
            np.testing.assert_array_equal(ba.down, bb_s.up)
            np.testing.assert_array_equal(ba.up, bb_s.down)
            np.testing.assert_array_equal(ba.down[outside], Ud[outside])
            np.testing.assert_allclose(ba.down.T @ ba.down, np.eye(K), atol=1e-14)

        # 3. Physics check: 6-site SIAM where R=1 RHF is stuck at a saddle point, while spin_flip_pair escapes!
        L_s, K_s = 6, 3
        U_imp, t_hop, u_over_gamma = 2.0, 1.0, 6.0
        t_prime = math.sqrt((U_imp / u_over_gamma) * t_hop)
        t_mat = np.zeros((L_s, L_s), dtype=np.float64)
        t_mat[0, 0] = -0.5 * U_imp
        t_mat[0, 1] = t_mat[1, 0] = -t_prime
        for r in range(2, L_s):
            t_mat[r - 1, r] = t_mat[r, r - 1] = -t_hop
        U_vec = np.zeros((L_s,), dtype=np.float64)
        U_vec[0] = U_imp
        H_siam = Hubbard(jnp.asarray(t_mat), jnp.asarray(U_vec))

        # R=1 spin-symmetric RHF seed
        _, V_rhf = np.linalg.eigh(t_mat)
        U_rhf = jnp.asarray(V_rhf[:, :K_s], dtype=jnp.float64)
        gs_rhf = GaussianSum.from_branches(jnp.array([1.0]), [SpinSlater(U_rhf, U_rhf)])
        sol_rhf = minimize_gaussian_sum(H_siam, gs_rhf, strategy="varpro", max_steps=120, tol=1e-9)

        # Broken-symmetry UHF seed paired via spin_flip_pair -> R=2 singlet strictly below RHF!
        hd, hu = t_mat.copy(), t_mat.copy()
        hd[0, 0] -= 0.6
        hu[0, 0] += 0.6
        uhf_branch = SpinSlater(
            down=jnp.asarray(np.linalg.eigh(hd)[1][:, :K_s], dtype=jnp.float64),
            up=jnp.asarray(np.linalg.eigh(hu)[1][:, :K_s], dtype=jnp.float64),
        )
        gs_pair = spin_flip_pair(uhf_branch)
        sol_pair = BoutinBauer(max_steps=150, tol=1e-9, lr=0.25).minimize_state(H_siam, gs_pair)
        sol_uhf = minimize_gaussian_sum(
            H_siam, GaussianSum.from_branches(jnp.array([1.0]), [uhf_branch]), max_steps=300, tol=1e-9
        )
        # RHF converges to a spin-symmetric stationary point; UHF lowers it; the pair lowers both
        b_rhf = sol_rhf.x.branch(0)
        assert float(sol_rhf.gradient) < 1e-6
        np.testing.assert_allclose(b_rhf.down @ b_rhf.down.T, b_rhf.up @ b_rhf.up.T, atol=1e-10)
        assert float(sol_uhf.value) < float(sol_rhf.value) - 0.02
        assert float(sol_pair.objective) < float(sol_uhf.value) - 0.05


def test_two_channel_kondo_seed_has_unit_impurity_occupation():
    """Every seed branch has orthonormal orbitals and exactly one electron on the impurity site."""
    from gaussianx.models import lcgs_impurity

    with jax.enable_x64():
        L, R = 4, 5
        st = lcgs_impurity.two_channel_kondo_seed(lcgs_impurity.two_channel_kondo_hopping(L), R)
        down, up = np.asarray(st.branches.down), np.asarray(st.branches.up)
        eye = np.broadcast_to(np.eye(L), (R, L, L))
        assert_allclose(np.swapaxes(down, -1, -2) @ down, eye, atol=1e-12)
        assert_allclose(np.swapaxes(up, -1, -2) @ up, eye, atol=1e-12)
        n0 = np.sum(down[:, 0, :] ** 2, axis=-1) + np.sum(up[:, 0, :] ** 2, axis=-1)
        assert_allclose(n0, np.ones(R), atol=1e-12)


def test_two_channel_kondo_keeps_sparse_exchange_with_traced_coupling():
    """A coupling traced under `jit` keeps the three-site exchange support and the concrete-J energy."""
    from gaussianx.models import lcgs_impurity

    with jax.enable_x64():
        L = 6
        t_mat = lcgs_impurity.two_channel_kondo_hopping(L)
        st = lcgs_impurity.two_channel_kondo_seed(t_mat, 4)

        def energy(J):
            H = lcgs_impurity.two_channel_kondo(t_mat, J)
            assert H.terms[1].sites.shape == (3,)
            return st.expect(H)

        assert_allclose(np.asarray(lcgs_impurity.two_channel_kondo(t_mat, 1.3).terms[1].sites), [0, 1, L])
        assert_allclose(jax.jit(energy)(1.3), energy(1.3), rtol=1e-13)
        H_dense = fermion_quadratic_word(jnp.asarray(t_mat)) + fermion_spin_exchange_word(
            jnp.asarray(lcgs_impurity.two_channel_kondo_exchange(L, 1.3))
        )
        assert_allclose(energy(1.3), st.expect(H_dense), rtol=1e-13)
