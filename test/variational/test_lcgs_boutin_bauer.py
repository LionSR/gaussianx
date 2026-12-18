"""Exact Fock-space ED verification of PR #77: spin-exchange, Rényi-2 entropy, Boutin–Bauer LCGS, and symmetry-projected VAP."""

from __future__ import annotations

import functools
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


_N_SPIN = 4


@functools.cache
def _spin_space():
    sp = fock.FermionFock(2 * _N_SPIN, spinful=True)
    return sp, [[np.asarray(op) for op in ops] for ops in sp.spin_ops()]


@functools.cache
def _random_spin_states():
    """Four `SpinSlater` and four spin-mixing `SlaterKet` branches with exact rank-1 and rank-2 zero overlaps,
    and one paired thermal state."""
    N, sp = _N_SPIN, _spin_space()[0]
    rng = np.random.default_rng(7701)
    Qd, Qu, Q2 = (_random_unitary(rng, n) for n in (N, N, 2 * N))
    spin_branches = [
        SpinSlater(*(jnp.asarray(Q[:, columns] @ _random_unitary(rng, 2)) for Q in (Qd, Qu)))
        for columns in ([0, 1], [0, 2], [2, 3])
    ]
    spin_branches.append(SpinSlater(*(jnp.asarray(_random_unitary(rng, N)[:, :2]) for _ in range(2))))
    slater_branches = [
        SlaterKet(jnp.asarray(Q2[:, columns] @ _random_unitary(rng, 4)))
        for columns in ([0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 4, 5])
    ]
    slater_branches.append(SlaterKet(jnp.asarray(_random_unitary(rng, 2 * N)[:, :4])))

    M_h, M_d = (rng.normal(scale=0.4, size=(2, 2 * N, 2 * N)) for _ in range(2))
    M_h, M_d = M_h[0] + 1j * M_h[1], M_d[0] + 1j * M_d[1]
    h1, Delta = 0.5 * (M_h + M_h.conj().T), 0.5 * (M_d - M_d.T)
    thermal = FermionGaussian.thermal(jnp.asarray(np.block([[h1, Delta], [Delta.conj().T, -h1.T]])))

    coeffs = jnp.array([0.65, -0.45 + 0.3j, 0.35j, -0.5 - 0.25j])
    sums = [GaussianSum.from_branches(coeffs, branches) for branches in (spin_branches, slater_branches)]
    kets = [np.array([fock.state_vector(b, sp) for b in branches]) for branches in (spin_branches, slater_branches)]
    return sums, kets, thermal, np.asarray(fock.density_matrix(thermal, sp))


def _random_exchange(rng, n):
    A = rng.normal(scale=0.5, size=(n, n))
    return A + A.T


def test_spin_exchange_vs_fock_ed():
    """The exchange energy matches Fock space, also between orthogonal branches where the element stays finite."""
    with jax.enable_x64():
        sums, kets, thermal, rho = _random_spin_states()
        word = fermion_spin_exchange_word(jnp.asarray(_random_exchange(np.random.default_rng(1), _N_SPIN)))
        H_ed = np.asarray(fock.to_dense(word, _spin_space()[0]))
        for state, ket in zip(sums, kets, strict=True):
            overlap, matrix, energy = _jit_ham_mat_and_expect(word, state)
            exact = ket.conj() @ H_ed @ ket.T
            assert max(abs(overlap[0, 1]), abs(overlap[0, 2])) < 1e-14
            assert max(abs(exact[0, 1]), abs(exact[0, 2])) > 1e-3
            assert_allclose(matrix, exact, atol=1e-13)
            assert_allclose(energy, fock.expect(H_ed, np.asarray(state.coeffs) @ ket).real, atol=1e-13)
        assert_allclose(_jit_expect(word, thermal), fock.expect(H_ed, rho).real, atol=1e-13)


def test_spin_spin_correlations_vs_fock_ed():
    """Correlations from one source site match Fock space for both Slater sums and a paired thermal state."""
    with jax.enable_x64():
        sums, kets, thermal, rho = _random_spin_states()
        source = 2
        spins = _spin_space()[1]
        products = [sum(S[source] @ S[r] for S in spins) for r in range(_N_SPIN)]
        for state, ket in zip(sums, kets, strict=True):
            psi = np.asarray(state.coeffs) @ ket
            exact = [fock.expect(op, psi).real for op in products]
            assert_allclose(_jit_spin_corr(state, source_site=source), exact, atol=1e-13)
        exact = [np.trace(rho @ op).real for op in products]
        assert_allclose(_jit_spin_corr(thermal, source_site=source), exact, atol=1e-13)


def test_spin_exchange_gradient_at_zero_overlap():
    """The gradient of an exchange matrix element matches finite differences at rank-1 and rank-2 zero overlaps."""
    with jax.enable_x64():
        rng = np.random.default_rng(7703)
        word = fermion_spin_exchange_word(jnp.asarray(_random_exchange(rng, _N_SPIN)))

        @jax.jit
        def element(bra, ket):
            return jnp.real(contraction.matrix_element(word, bra, ket))

        gradient = jax.jit(jax.grad(element, argnums=1))
        step = 1e-6
        for branches, others in zip(_random_spin_states()[0], ((1,), (1, 2)), strict=True):
            for b in others:
                bra, ket = branches.branch(0), branches.branch(b)
                direction = jax.tree.map(
                    lambda U: jnp.asarray(rng.normal(size=U.shape) + 1j * rng.normal(size=U.shape)), ket
                )
                up, down = (jax.tree.map(lambda U, dU: U + s * dU, ket, direction) for s in (step, -step))
                slope = jax.tree.reduce(
                    jnp.add, jax.tree.map(lambda g, dU: jnp.sum(g * dU).real, gradient(bra, ket), direction)
                )
                assert_allclose(slope, (element(bra, up) - element(bra, down)) / (2 * step), atol=1e-8)


# ---------------------------------------------------------------------------
# 2. Exact Subsystem Rényi-2 Entanglement Entropy vs Dense Fock Partial Trace
# ---------------------------------------------------------------------------


def test_gaussian_sum_renyi2_entropy_vs_fock_partial_trace():
    """Verify gaussian_sum_renyi2_entropy to < 1e-13 against dense Fock partial traces, including orthogonal branches."""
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
        for cut in ([0], [0, 2, 4]):
            s2_ed = float(fock.renyi2_entropy(fock.partial_trace(psi_sl_fock, sp_sl, cut)))
            assert_allclose(_jit_renyi2(gsum_sl, cut=tuple(cut)), s2_ed, atol=1e-13)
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
        site_cut = [0, 2]
        mode_cut = site_cut + [N_sp + i for i in site_cut]
        s2_ed = float(fock.renyi2_entropy(fock.partial_trace(psi_sp_fock, sp_2n, mode_cut)))
        assert_allclose(_jit_renyi2(gsum_sp, cut=tuple(site_cut)), s2_ed, atol=1e-13)

        # --- C. Exact 2-site spin singlet: orthogonal branches with S_{01} = 0, S_2({0}) = ln(2) ---
        singlet = GaussianSum.from_branches(
            jnp.array([1.0, 1.0]),
            [
                SpinSlater(down=jnp.array([[0.0], [1.0]]), up=jnp.array([[1.0], [0.0]])),
                SpinSlater(down=jnp.array([[1.0], [0.0]]), up=jnp.array([[0.0], [1.0]])),
            ],
        )
        assert_allclose(_jit_renyi2(singlet, cut=(0,)), np.log(2.0), atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Boutin–Bauer strategy="boutin_bauer" on SIAM, 2CK, SlaterKet, HFBKet, BosonKet
# ---------------------------------------------------------------------------


def test_boutin_bauer_siam_l4_vs_ed():
    """Growing from one to two branches reaches the exact energy and screening cloud of the L=4 SIAM."""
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

        sol = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_siam,
                st,
                strategy="boutin_bauer",
                target_branches=2,
                grow_every=20,
                perturb_scale=0.35,
                max_steps=60,
                tol=1e-9,
                lr=0.25,
                seed=17,
            )
        )(init1)
        # One determinant alone stays 0.12 above the exact energy.
        assert -1e-12 < float(sol.value) - E_ed < 1e-3

        # Screening cloud sum rule Sigma(L-1) -> 0 and C(r) matching ED
        C_ng = np.asarray(_jit_spin_corr(sol.x, source_site=0))
        assert_allclose(C_ng, C_ed, atol=2e-2)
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


def test_boutin_bauer_2ck_l3_6sites_vs_ed():
    """Eight Slater branches reproduce the two-channel Kondo energy, screening, and exact single occupation."""
    with jax.enable_x64():
        L, n_sites, H_2ck, t_mat, J_mat, Ud0, Uu0 = _build_2ck_l3_seed()
        E_ed, n0_ed, var_n0_ed, C_ed = _sector_spin_ed(t_mat, None, J_mat, k_dn=L, k_up=L)
        assert abs(n0_ed - 1.0) < 1e-12
        assert var_n0_ed < 1e-12

        # Spin-flip pairs with randomly rotated baths
        rng = np.random.default_rng(7)
        branches8: list[SpinSlater] = []
        for k in range(4):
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
            branches8.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))
            branches8.append(SpinSlater(down=jnp.asarray(Uu), up=jnp.asarray(Ud)))
        init8 = GaussianSum.from_branches(jnp.ones(8), branches8)
        sol8 = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_2ck,
                st,
                strategy="boutin_bauer",
                max_steps=150,
                tol=1e-10,
                lr=0.3,
            )
        )(init8)
        E8 = float(sol8.value)
        assert -1e-12 < E8 - E_ed < 1e-3

        # Exact impurity occupation <n_0> = 1 and Var(n_0) < 1e-10
        n0_mat = jnp.zeros((n_sites, n_sites)).at[0, 0].set(1.0)
        n0_op = fermion_quadratic_word(n0_mat)
        # n_0^2 = (n_{0,dn} + n_{0,up})^2 = n_0 + 2 n_{0,dn} n_{0,up}
        V_2n = jnp.zeros((2 * n_sites, 2 * n_sites)).at[0, n_sites].set(2.0).at[n_sites, 0].set(2.0)
        n0_sq_op = n0_op + fermion_density_density_word(V_2n)
        n0_val, n0_sq_val, C_ng_j = jax.jit(
            lambda st: (st.expect(n0_op), st.expect(n0_sq_op), contraction.spin_spin_correlations(st, source_site=0))
        )(sol8.x)
        n0_val = float(n0_val)
        var_n0 = max(float(n0_sq_val) - n0_val * n0_val, 0.0)
        assert_allclose(n0_val, 1.0, atol=1e-9)
        assert var_n0 < 1e-10

        # Channel-summed spin-spin correlation K(r) matches exact ED!
        C_ng = np.asarray(C_ng_j)
        K_ed = np.array([C_ed[r] + C_ed[L + r - 1] for r in range(1, L)])
        K_ng = np.array([C_ng[r] + C_ng[L + r - 1] for r in range(1, L)])
        assert_allclose(K_ng, K_ed, atol=5e-3)
        assert_allclose(C_ng[0], 0.75, atol=1e-9)


def test_boutin_bauer_uniform_slater():
    """Two Slater kets grown from a Fermi sea reach the exact t-V ground state on four sites."""
    with jax.enable_x64():
        lat4 = ng.lattice.PeriodicLattice.chain(4)
        H_tv = fermion_quadratic_word(lat4.hopping_matrix(t=1.0)) + fermion_density_density_word(
            2.0 * lat4.adjacency_matrix()
        )
        ket_sl = SlaterKet.fermi_sea(
            lat4.hopping_matrix(t=1.0) + jnp.diag(jnp.array([0.2, -0.2, 0.2, -0.2])), n_occ=2
        )
        init_sl = GaussianSum.from_branches(jnp.array([1.0]), [ket_sl])
        sol_sl = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_tv, st, strategy="boutin_bauer", target_branches=2, grow_every=15, max_steps=100, lr=0.2, seed=3
            )
        )(init_sl)
        assert sol_sl.x.n_branches == 2
        E_ed, _ = fock.ground_state(fock.compile_operator(H_tv, fock.FermionFock(4, 2)))
        assert_allclose(sol_sl.value, E_ed, rtol=0, atol=1e-8)


@pytest.mark.slow
def test_boutin_bauer_uniform_hfb():
    """Grown paired kets reach the exact ground state of the even-parity sector."""
    with jax.enable_x64():
        lat4 = ng.lattice.PeriodicLattice.chain(4)
        potential = jnp.diag(jnp.array([0.9, 0.4, 0.7, 0.5]))
        Delta = 0.4 * (jnp.eye(4, k=1) - jnp.eye(4, k=-1))
        H_hfb = (
            fermion_quadratic_word(lat4.hopping_matrix(t=1.0) + potential)
            + fermion_quadratic_word(Delta, kind="fermion_pairing")
            + fermion_density_density_word(1.0 * lat4.adjacency_matrix())
        )
        Z0 = 0.2 * Delta
        ket_hfb = HFBKet.from_thouless(Z0)
        init_hfb = GaussianSum.from_branches(jnp.array([1.0]), [ket_hfb])
        sol_hfb = jax.jit(
            lambda st: minimize_gaussian_sum(
                H_hfb, st, strategy="boutin_bauer", target_branches=2, grow_every=15, max_steps=100, lr=0.15, seed=5
            )
        )(init_hfb)
        assert sol_hfb.x.n_branches == 2
        space = fock.FermionFock(4)
        H_ed = np.asarray(fock.to_dense(H_hfb, space))
        even = np.array([n.bit_count() % 2 == 0 for n in range(16)])
        assert np.all(H_ed[np.ix_(even, ~even)] == 0.0)
        # One paired ket alone stays 7e-4 above the exact energy.
        assert_allclose(sol_hfb.value, np.linalg.eigvalsh(H_ed[np.ix_(even, even)])[0], rtol=0, atol=1e-6)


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


def test_space_group_permutations():
    """Space-group permutations start at the identity, keep the adjacency matrix, and close under composition."""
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


def _hubbard_2x2_and_neel_ket():
    """The 2x2 Hubbard model and one determinant near the Neel state."""
    H = Hubbard.square((2, 2), U=4.0, t=1.0, pbc=True)
    rng = np.random.default_rng(7704)
    stagger = np.diag([0.9, -0.9, -0.9, 0.9])
    orbitals = []
    for sign in (1.0, -1.0):
        noise = 0.08 * rng.normal(size=(4, 4))
        h = np.asarray(H.hopping) + sign * stagger + 0.5 * (noise + noise.T)
        orbitals.append(jnp.asarray(np.linalg.eigh(h)[1][:, :2]))
    return ng.lattice.PeriodicLattice.hypercube((2, 2)), H, SpinSlater(*orbitals)


def test_projected_matrices_match_symmetry_projected_states():
    """The projected energy and variance of one branch equal those of `SymmetryProjectedState`."""
    with jax.enable_x64():
        lat22, H_hub, ket0 = _hubbard_2x2_and_neel_ket()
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


def test_symmetry_projected_minimization_reaches_the_hubbard_2x2_ground_state():
    """Two branches projected on the d-wave singlet sector give the exact energy with zero variance."""
    with jax.enable_x64():
        lat22, H_hub, ket0 = _hubbard_2x2_and_neel_ket()
        E_ed, _, _, _ = _sector_spin_ed(np.asarray(H_hub.hopping), np.full(4, 4.0), None, k_dn=2, k_up=2)
        perms_t, perms_sg = translation_perms(lat22), space_group_perms(lat22)
        g1 = GaussianSum.from_branches(jnp.array([1.0]), [ket0])
        # On 2x2 Hubbard at half filling (U=4), the ground state has k=0, B_1 (d-wave: C_4=-1),
        # and spin-singlet (+1) symmetry.
        t_set = {tuple(row.tolist()) for row in np.asarray(perms_t)}
        w_b1 = jnp.asarray(
            [1.0 / len(perms_sg) if tuple(row.tolist()) in t_set else -1.0 / len(perms_sg) for row in np.asarray(perms_sg)],
            dtype=jnp.float64,
        )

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
        # Exact ground state in k=0, B_1 (d-wave), spin-singlet sector (machine precision!)
        assert_allclose(sol_bb_b1.value, E_ed, rtol=0, atol=1e-9)
        var_b1 = float(
            jax.jit(
                lambda st: contraction.projected_energy_variance(
                    H_hub, st, perms_sg, weights=w_b1, spin_flip=True
                )
            )(sol_bb_b1.x)
        )
        assert var_b1 < 1e-10


def test_sparse_spin_exchange_matches_dense_across_ansatze():
    """Restricting the exchange to its three coupled sites leaves every matrix element unchanged."""
    with jax.enable_x64():
        rng = np.random.default_rng(7709)
        N = 6
        J = np.zeros((N, N))
        J[0, 1] = J[1, 0] = 1.35
        J[0, 4] = J[4, 0] = -0.85
        J[0, 0] = 0.4
        sparse = fermion_spin_exchange_word(jnp.asarray(J))
        dense = OperatorWord("fermion_spin_exchange", "fermion", jnp.asarray(J))
        assert tuple(np.asarray(sparse.sites)) == (0, 1, 4)

        @jax.jit
        def elements(bra, ket):
            return [contraction.matrix_element(word, bra, ket) for word in (sparse, dense)]

        # Well-conditioned, rank-1, and rank-2 zero overlaps
        Q, Qd, Qu = (_random_unitary(rng, n) for n in (2 * N, N, N))
        slater = [SlaterKet(jnp.asarray(Q[:, c])) for c in ([0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 4, 5])]
        slater.append(SlaterKet(jnp.asarray(_random_unitary(rng, 2 * N)[:, :4])))
        spin = [SpinSlater(jnp.asarray(Qd[:, c]), jnp.asarray(Qu[:, c])) for c in ([0, 1, 2], [0, 1, 4])]
        spin.append(SpinSlater(*(jnp.asarray(_random_unitary(rng, N)[:, :3]) for _ in range(2))))
        paired = []
        for _ in range(2):
            Z = rng.normal(scale=0.15, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.15, size=(2 * N, 2 * N))
            paired.append(HFBKet.from_thouless(jnp.asarray(0.5 * (Z - Z.T))))
        for bra, *kets in (slater, spin, paired):
            for ket in kets:
                by_sites, by_matrix = elements(bra, ket)
                assert abs(by_matrix) > 1e-6
                assert_allclose(by_sites, by_matrix, atol=1e-13)

        M_h, M_d = (rng.normal(scale=0.3, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.2, size=(2 * N, 2 * N)) for _ in range(2))
        h1, D1 = 0.5 * (M_h + M_h.conj().T), 0.5 * (M_d - M_d.T)
        thermal = FermionGaussian.thermal(jnp.asarray(np.block([[h1, D1], [D1.conj().T, -h1.T]])))
        assert_allclose(_jit_expect(sparse, thermal), _jit_expect(dense, thermal), atol=1e-13)


def test_gaussian_sum_renyi2_profile_compiled_scan():
    """Verify compiled lax.scan gaussian_sum_renyi2_profile matches per-cut evaluator to < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(7710)
        coeffs = jnp.array([0.6 + 0.1j, -0.45 + 0.3j, 0.35 - 0.25j], dtype=jnp.complex128)

        # (a) SlaterKet with exact orthogonal pair S_{01} = 0:
        N_sl, K_sl = 6, 3
        Q = _random_unitary(rng, N_sl, complex_val=True)
        gsum_sl = GaussianSum.from_branches(
            coeffs,
            [
                SlaterKet(jnp.asarray(Q[:, :K_sl])),
                SlaterKet(jnp.asarray(Q[:, K_sl:] @ _random_unitary(rng, K_sl))),
                SlaterKet(jnp.asarray(_random_unitary(rng, N_sl, complex_val=True)[:, :K_sl])),
            ],
        )
        # Custom cut_sizes, site_order, units="bits", and return_purity=True:
        order = (0, 4, 2, 1, 5, 3)
        cuts = (0, 2, 5, N_sl)
        s2_bits, pur = jax.jit(
            lambda st: gaussian_sum_renyi2_profile(
                st, cut_sizes=cuts, site_order=order, units="bits", return_purity=True
            )
        )(gsum_sl)
        ref_pur = np.array([gaussian_sum_renyi2_purity(gsum_sl, order[:k]) for k in cuts])
        assert_allclose(s2_bits, -np.log2(ref_pur), atol=1e-13)
        assert_allclose(pur, ref_pur, atol=1e-13)

        # (b) SpinSlater all-cuts profile:
        N_sp, K_sp = 4, 2
        Qd = _random_unitary(rng, N_sp, complex_val=True)
        Qu = _random_unitary(rng, N_sp, complex_val=True)
        gsum_sp = GaussianSum.from_branches(
            coeffs,
            [
                SpinSlater(down=jnp.asarray(Qd[:, :K_sp]), up=jnp.asarray(Qu[:, :K_sp])),
                SpinSlater(
                    down=jnp.asarray(Qd[:, K_sp:] @ _random_unitary(rng, K_sp)),
                    up=jnp.asarray(Qu[:, [0, 2]] @ _random_unitary(rng, K_sp)),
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
    """`perturb_sites` rotates only the chosen rows and keeps orthonormality; `spin_flip_pair` builds exact partners."""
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


def test_spin_flip_pair_lowers_the_siam_energy_below_uhf():
    """On a 6-site SIAM the spin-symmetric determinant is a saddle; one broken-spin determinant and its pair go below."""
    with jax.enable_x64():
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
        minimize = jax.jit(lambda st: minimize_gaussian_sum(H_siam, st, strategy="varpro", max_steps=300, tol=1e-9))
        sol_rhf = minimize(gs_rhf)

        # Broken-symmetry UHF seed paired via spin_flip_pair -> R=2 singlet strictly below RHF!
        hd, hu = t_mat.copy(), t_mat.copy()
        hd[0, 0] -= 0.6
        hu[0, 0] += 0.6
        uhf_branch = SpinSlater(
            down=jnp.asarray(np.linalg.eigh(hd)[1][:, :K_s], dtype=jnp.float64),
            up=jnp.asarray(np.linalg.eigh(hu)[1][:, :K_s], dtype=jnp.float64),
        )
        gs_pair = spin_flip_pair(uhf_branch)
        sol_pair = jax.jit(BoutinBauer(max_steps=150, tol=1e-9, lr=0.25).minimize_state)(H_siam, gs_pair)
        sol_uhf = minimize(GaussianSum.from_branches(jnp.array([1.0]), [uhf_branch]))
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
