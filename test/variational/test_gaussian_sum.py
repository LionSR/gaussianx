"""Fock-space ED verification of LCGS Phase 2: GaussianSum, GaussianMixture, SymmetryProjectedState, and VarPro/FED minimizers."""

from __future__ import annotations

import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import fock
from gaussianx.minimizers import _border_hermitian, minimize_gaussian_sum, solve_generalized_eigen
from gaussianx.operator import (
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
from gaussianx.vqs.gaussian_sum import _pairwise_map
from gaussianx.vqs import (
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
import pytest


def _boson_cov(X, K):
    X = np.asarray(X, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    return np.block([[X, X @ K], [K @ X, np.linalg.inv(X) + K @ X @ K]])


def _random_unitary(rng: np.random.Generator, n: int, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


# ---------------------------------------------------------------------------
# Hoisted JIT evaluators (shared across tests to avoid repeated lambda compiles)
# ---------------------------------------------------------------------------

_JIT_EXPECT = jax.jit(lambda H, st: st.expect(H))
_JIT_NORM_AND_EXPECT = jax.jit(lambda H, st: (st.norm_squared(), st.expect(H)))
_JIT_VARPRO = jax.jit(
    lambda H, st, tol, max_steps, lr: minimize_gaussian_sum(
        H, st, strategy="varpro", tol=tol, max_steps=max_steps, lr=lr
    )
)
_JIT_GREEDY_FED = jax.jit(
    lambda H, st, target_branches, freeze_init, tol, max_steps, lr, seed: minimize_gaussian_sum(
        H,
        st,
        strategy="greedy_fed",
        target_branches=target_branches,
        freeze_init=freeze_init,
        tol=tol,
        max_steps=max_steps,
        lr=lr,
        seed=seed,
    ),
    static_argnames=("target_branches", "freeze_init", "seed"),
)


def _l2_norm(st):
    return sum(jnp.sum(jnp.real(x.conj() * x)) for x in jax.tree.leaves(st))


_JIT_VG_L2 = jax.jit(jax.value_and_grad(_l2_norm))
_JIT_VMAP_L2 = jax.jit(jax.vmap(_l2_norm))


def _boson_test_fixture(n_max: int = 16):
    sp_b = fock.BosonFock(2, n_max)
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
        ket_ng = BosonKet(
            BosonGaussian(jnp.asarray(delta), jnp.asarray(_boson_cov(X, K))),
            jnp.asarray(phase),
        )
        psi = np.asarray(fock.state_vector(ket_ng, sp_b))
        assert abs(np.linalg.norm(psi) - 1.0) < 1e-11
        kets_ed.append(psi)
        kets_ng.append(ket_ng)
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

    H_ed = np.asarray(fock.to_dense(H_op, sp_b))
    H_harm_ed = np.asarray(fock.to_dense(H_harm, sp_b))
    H_bh_ed = np.asarray(fock.to_dense(H_bh, sp_b))
    return (
        sp_b,
        branch_specs,
        kets_ed,
        kets_ng,
        H_op,
        H_harm,
        H_bh,
        H_ed,
        H_harm_ed,
        H_bh_ed,
    )


# ---------------------------------------------------------------------------
# 1. Bosonic GaussianSum, GaussianMixture, and Parity Projection (N=2, n_max=16)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_boson_gaussian_sum_vs_fock_ed():
    """Verify bosonic GaussianSum overlap, Hamiltonian matrix, chunking, and coherent fast path vs Fock ED."""
    with jax.enable_x64():
        (
            _,
            branch_specs,
            kets_ed,
            kets_ng,
            H_op,
            H_harm,
            H_bh,
            H_ed,
            H_harm_ed,
            H_bh_ed,
        ) = _boson_test_fixture()

        coeffs = jnp.array([0.6 + 0.2j, -0.4 + 0.5j, 0.3 - 0.35j], dtype=jnp.complex128)
        gsum = GaussianSum.from_branches(coeffs, kets_ng)
        psi_sum_ed = sum(complex(coeffs[a]) * kets_ed[a] for a in range(3))

        @jax.jit
        def eval_boson_all(st):
            S_m, H_m = contraction.hamiltonian_matrix(H_op, st)
            S_ck, H_ck = contraction.hamiltonian_matrix(H_op, st, chunk_size=2)
            return S_m, H_m, S_ck, H_ck, st.norm_squared(), st.expect(H_op), st.expect(H_harm), st.expect(H_bh)

        S_ng, H_ng, S_c, H_c, norm2, E_op, E_harm, E_bh = eval_boson_all(gsum)

        S_ed = np.array([[np.vdot(kets_ed[a], kets_ed[b]) for b in range(3)] for a in range(3)])
        H_mat_ed = np.array(
            [[np.vdot(kets_ed[a], H_ed @ kets_ed[b]) for b in range(3)] for a in range(3)]
        )
        assert_allclose(S_ng, S_ed, atol=1e-11)
        assert_allclose(H_ng, H_mat_ed, atol=1e-10)
        assert_allclose(S_c, S_ng, atol=1e-15)
        assert_allclose(H_c, H_ng, atol=1e-14)
        assert_allclose(norm2, np.vdot(psi_sum_ed, psi_sum_ed).real, atol=1e-11)
        assert int(gsum.effective_rank()) == 3
        assert_allclose(gsum.normalize().norm_squared(), 1.0, atol=1e-14)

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
        assert int(gsum_dup.effective_rank()) == 2

        # Coherent fast path matches general BosonGaussian at Gamma_b = I to < 1e-14
        coh_kets = [BosonKet(Coherent(jnp.asarray(sp[0])), jnp.asarray(sp[3])) for sp in branch_specs]
        gau_kets = [
            BosonKet(BosonGaussian(jnp.asarray(sp[0]), jnp.eye(4)), jnp.asarray(sp[3]))
            for sp in branch_specs
        ]
        assert_allclose(
            _JIT_EXPECT(H_bh, GaussianSum.from_branches(coeffs, coh_kets)),
            _JIT_EXPECT(H_bh, GaussianSum.from_branches(coeffs, gau_kets)),
            atol=1e-14,
        )


@pytest.mark.slow
def test_boson_mixture_and_parity_vs_fock_ed():
    """Verify bosonic GaussianMixture entropies/expectations and Z2 parity projection against Fock ED."""
    with jax.enable_x64():
        sp_b, _, kets_ed, kets_ng, H_op, _, H_bh, H_ed, _, H_bh_ed = _boson_test_fixture()

        weights = np.array([0.52, 0.31, 0.17])
        mix = GaussianMixture.from_weights(jnp.asarray(weights), kets_ng)
        assert not bool(mix.is_pure())

        @jax.jit
        def eval_mix_bundle(m):
            vn, g_vn = jax.value_and_grad(lambda x: x.entropy())(m)
            r2, g_r2 = jax.value_and_grad(lambda x: x.renyi2_entropy())(m)
            return vn, r2, m.expect(H_bh), m.expect(H_op), g_vn, g_r2

        vn, r2, E_mix_bh, E_mix_op, g_vn, g_r2 = eval_mix_bundle(mix)
        rho_ed = fock.density_matrix(mix, sp_b)
        assert_allclose(vn, fock.vn_entropy(rho_ed), atol=1e-12)
        assert_allclose(r2, fock.renyi2_entropy(rho_ed), atol=1e-12)
        assert_allclose(E_mix_bh, fock.expect(H_bh_ed, rho_ed).real, atol=1e-10)
        assert_allclose(E_mix_op, fock.expect(H_ed, rho_ed).real, atol=1e-10)
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(g_vn))
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(g_r2))

        ket0, psi0_ed = kets_ng[0], kets_ed[0]
        I_fock = np.eye(sp_b.dim, dtype=np.complex128)
        parity_ed = np.asarray(sp_b.parity_op())
        for sector in (1, -1):
            proj = project_parity(ket0, sector=sector)
            norm_p, E_p = _JIT_NORM_AND_EXPECT(H_bh, proj)
            psi_p = (0.5 * (I_fock + sector * parity_ed)) @ psi0_ed
            norm2_ed = np.real(np.vdot(psi_p, psi_p))
            E_p_ed = np.real(np.vdot(psi_p, H_bh_ed @ psi_p) / norm2_ed)
            assert_allclose(norm_p, norm2_ed, atol=1e-12)
            assert_allclose(E_p, E_p_ed, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Fermionic SlaterKet & SpinSlater GaussianSum + VarPro + Translation ED
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_slater_gaussian_sum_and_translation_vs_fock_ed():
    """Verify SlaterKet (including rank-1/2 zero overlap) and translation projection vs Fock ED."""
    with jax.enable_x64():
        N, K = 4, 2
        sp_f = fock.FermionFock(N)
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
        H_tv_ed = np.asarray(fock.to_dense(H_tv_op, sp_f))

        rng = np.random.default_rng(42)
        Q_orth = _random_unitary(rng, N, complex_val=True)
        U0 = Q_orth[:, [0, 1]]
        U1 = Q_orth[:, [0, 2]] @ _random_unitary(rng, K, complex_val=True)  # rank-1 S_{01} = 0
        U2 = Q_orth[:, [2, 3]] @ _random_unitary(rng, K, complex_val=True)  # rank-2 S_{02} = 0
        U3 = _random_unitary(rng, N, complex_val=True)[:, :K]

        slater_branches = [SlaterKet(jnp.asarray(U)) for U in (U0, U1, U2, U3)]
        kets_ed = [np.asarray(fock.state_vector(b, sp_f)) for b in slater_branches]
        coeffs = jnp.array([0.7, -0.5 + 0.3j, 0.4j, -0.6 - 0.2j], dtype=jnp.complex128)
        gsum_s = GaussianSum.from_branches(coeffs, slater_branches)

        H_bdg_mat = np.block([[t_mat, np.zeros((N, N))], [np.zeros((N, N)), -t_mat.T]])
        H_qf = QuadraticFermion(jnp.asarray(H_bdg_mat), constant=0.25)

        @jax.jit
        def eval_slater_all(st):
            S_m, H_m = contraction.hamiltonian_matrix(H_tv_op, st)
            S_ck, H_ck = contraction.hamiltonian_matrix(H_tv_op, st, chunk_size=3)
            return S_m, H_m, S_ck, H_ck, st.expect(H_tv_op), st.expect(H_qf)

        S_ng, H_ng, S_c, H_c, E_tv_ng, E_qf_ng = eval_slater_all(gsum_s)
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

        psi_s_ed = np.asarray(fock.state_vector(gsum_s, sp_f))
        assert_allclose(E_tv_ng, fock.expect(H_tv_ed, psi_s_ed).real, atol=1e-13)
        H_qf_ed = np.asarray(fock.to_dense(H_qf, sp_f))
        assert_allclose(E_qf_ng, fock.expect(H_qf_ed, psi_s_ed).real, atol=1e-13)

        H_ring_op = (
            fermion_quadratic_word(jnp.asarray(t_mat))
            + fermion_density_density_word(jnp.asarray(V_mat))
        )
        H_ring_ed = np.asarray(fock.to_dense(H_ring_op, sp_f))
        ket_ref = slater_branches[3]
        for k_idx in range(N):
            proj_k = project_translation(ket_ref, lat, k_index=k_idx)
            norm_k, E_k = _JIT_NORM_AND_EXPECT(H_ring_op, proj_k)
            psi_k_ed = np.asarray(fock.state_vector(proj_k, sp_f))
            norm2_ed = np.real(np.vdot(psi_k_ed, psi_k_ed))
            assert_allclose(norm_k, norm2_ed, atol=1e-13)
            if norm2_ed > 1e-10:
                assert_allclose(E_k, fock.expect(H_ring_ed, psi_k_ed).real, atol=1e-13)


@pytest.mark.slow
def test_spin_slater_hubbard_varpro_vs_fock_ed():
    """Verify 4-site repulsive Hubbard SpinSlater GaussianSum & VarPro optimization vs Fock ED."""
    with jax.enable_x64():
        N = 4
        lat = ng.lattice.PeriodicLattice.chain(N)
        rng = np.random.default_rng(42)
        sp_hub = fock.FermionFock(2 * N, (2, 2))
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
        H_hub_ed = fock.compile_operator(H_hub, sp_hub)

        spin_branches = []
        for _ in range(3):
            Ud = _random_unitary(rng, N, complex_val=False)[:, :2]
            Uu = _random_unitary(rng, N, complex_val=False)[:, :2]
            spin_branches.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))

        c_spin = jnp.array([0.8, -0.5, 0.4], dtype=jnp.float64)
        gsum_hub = GaussianSum.from_branches(c_spin, spin_branches)
        psi_hub_ed = fock.state_vector(gsum_hub, sp_hub)
        E_hub_ed = float(fock.expect(H_hub_ed, psi_hub_ed).real)

        @jax.jit
        def eval_hub(st):
            return st.expect(H_hub), st.expect(H_hub_sum)

        E_h1, E_h2 = eval_hub(gsum_hub)
        assert_allclose(E_h1, E_hub_ed, atol=1e-13)
        assert_allclose(E_h2, E_hub_ed, atol=1e-13)

        uhf_init = GaussianSum.from_branches(jnp.array([1.0]), [spin_branches[0]])
        uhf_sol = _JIT_VARPRO(H_hub, uhf_init, 1e-9, 120, 0.15)
        E_uhf = float(uhf_sol.value)

        varpro_sol = _JIT_VARPRO(H_hub, gsum_hub, 1e-7, 100, 0.15)
        E_varpro = float(varpro_sol.value)
        assert_allclose(_JIT_EXPECT(H_hub, varpro_sol.x), E_varpro, atol=1e-13)
        assert E_varpro < float(E_h1)
        assert E_varpro < E_uhf - 0.1

        dn_opt, up_opt = varpro_sol.x.branches.down, varpro_sol.x.branches.up
        I2_b = jnp.broadcast_to(jnp.eye(2), (3, 2, 2))
        assert_allclose(dn_opt.conj().mT @ dn_opt, I2_b, atol=1e-13)
        assert_allclose(up_opt.conj().mT @ up_opt, I2_b, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Paired HFBKet GaussianSum, U(1) / Parity / Translation, & GaussianMixture ED
# ---------------------------------------------------------------------------


def _hfb_n4_fixture():
    N = 4
    sp_f = fock.FermionFock(N)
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
    H_tv_ed = np.asarray(fock.to_dense(H_tv_op, sp_f))
    H_pair_op = H_tv_op + fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing")
    H_pair_ed = np.asarray(fock.to_dense(H_pair_op, sp_f))
    rng = np.random.default_rng(77)
    hfb_branches = []
    hfb_kets_ed = []
    for _ in range(3):
        A = rng.normal(scale=0.65, size=(N, N)) + 1j * rng.normal(scale=0.55, size=(N, N))
        ket = HFBKet.from_thouless(jnp.asarray(0.5 * (A - A.T)))
        hfb_branches.append(ket)
        hfb_kets_ed.append(np.asarray(fock.state_vector(ket, sp_f)))
    return N, sp_f, lat, H_tv_op, H_tv_ed, H_pair_op, H_pair_ed, hfb_branches, hfb_kets_ed


@pytest.mark.slow
def test_hfb_gaussian_sum_and_mixture_vs_fock_ed():
    """Verify paired HFBKet GaussianSum and GaussianMixture entropies/expectations vs Fock ED."""
    with jax.enable_x64():
        _, sp_f, _, H_tv_op, H_tv_ed, H_pair_op, H_pair_ed, hfb_branches, hfb_kets_ed = (
            _hfb_n4_fixture()
        )
        coeffs = jnp.array([0.65 - 0.2j, -0.45 + 0.35j, 0.5 + 0.4j], dtype=jnp.complex128)
        gsum_hfb = GaussianSum.from_branches(coeffs, hfb_branches)
        weights = np.array([0.45, 0.35, 0.20])
        mix_hfb = GaussianMixture.from_weights(jnp.asarray(weights), hfb_branches)

        @jax.jit
        def eval_hfb(gs, mx):
            S_m, H_m = contraction.hamiltonian_matrix(H_pair_op, gs)
            return (
                S_m,
                H_m,
                gs.expect(H_tv_op),
                gs.expect(H_pair_op),
                mx.entropy(),
                mx.renyi2_entropy(),
                mx.expect(H_tv_op),
                mx.expect(H_pair_op),
            )

        S_ng, H_ng, E_tv_ng, E_pair_ng, vn_ng, r2_ng, E_mix_tv, E_mix_pair = eval_hfb(gsum_hfb, mix_hfb)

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

        psi_ed = fock.state_vector(gsum_hfb, sp_f)
        assert_allclose(E_tv_ng, fock.expect(H_tv_ed, psi_ed).real, atol=1e-13)
        assert_allclose(E_pair_ng, fock.expect(H_pair_ed, psi_ed).real, atol=1e-13)

        rho_ed = fock.density_matrix(mix_hfb, sp_f)
        assert_allclose(vn_ng, fock.vn_entropy(rho_ed), atol=1e-13)
        assert_allclose(r2_ng, fock.renyi2_entropy(rho_ed), atol=1e-13)
        assert_allclose(E_mix_tv, fock.expect(H_tv_ed, rho_ed).real, atol=1e-13)
        assert_allclose(E_mix_pair, fock.expect(H_pair_ed, rho_ed).real, atol=1e-13)


@pytest.mark.slow
def test_hfb_u1_parity_and_translation_vs_fock_ed():
    """Verify O(Q) U(1) (even & odd N), Z2 parity, and translation projections on HFBKet vs Fock ED."""
    with jax.enable_x64():
        N, sp_f, lat, H_tv_op, H_tv_ed, _, _, hfb_branches, hfb_kets_ed = _hfb_n4_fixture()
        diag_n = np.round(np.sum(np.asarray(sp_f.occupations), axis=1)).astype(int)
        ket0, psi0_ed = hfb_branches[0], hfb_kets_ed[0]

        for n_target in (0, 2, 4):
            proj_n = project_u1_number(ket0, n_target=n_target, n_quad=16)
            norm_n, E_n = _JIT_NORM_AND_EXPECT(H_tv_op, proj_n)
            psi_n_ed = np.where(diag_n == n_target, psi0_ed, 0.0)
            norm2_ed = np.real(np.vdot(psi_n_ed, psi_n_ed))
            assert_allclose(norm_n, norm2_ed, atol=1e-13)
            assert_allclose(E_n, fock.expect(H_tv_ed, psi_n_ed).real, atol=1e-13)

        # Odd mode count N=3 (no e^{-i N phi} defect)
        rng = np.random.default_rng(79)
        N_odd = 3
        sp_3 = fock.FermionFock(N_odd)
        A3 = rng.normal(scale=0.7, size=(N_odd, N_odd)) + 1j * rng.normal(scale=0.5, size=(N_odd, N_odd))
        ket3 = HFBKet.from_thouless(jnp.asarray(0.5 * (A3 - A3.T)))
        psi3_ed = np.asarray(fock.state_vector(ket3, sp_3))
        lat3 = ng.lattice.PeriodicLattice.chain(N_odd)
        t3 = np.asarray(lat3.hopping_matrix(t=1.0), dtype=np.complex128)
        V3 = 1.2 * np.asarray(lat3.adjacency_matrix(), dtype=np.float64)
        H3_op = fermion_quadratic_word(jnp.asarray(t3)) + fermion_density_density_word(jnp.asarray(V3))
        H3_ed = np.asarray(fock.to_dense(H3_op, sp_3))
        diag_n3 = np.round(np.sum(np.asarray(sp_3.occupations), axis=1)).astype(int)
        for n_t in (0, 2):
            proj3 = project_u1_number(ket3, n_target=n_t, n_quad=12)
            norm3, E3 = _JIT_NORM_AND_EXPECT(H3_op, proj3)
            psi3_p = np.where(diag_n3 == n_t, psi3_ed, 0.0)
            norm3_ed = np.real(np.vdot(psi3_p, psi3_p))
            assert_allclose(norm3, norm3_ed, atol=1e-13)
            assert_allclose(E3, fock.expect(H3_ed, psi3_p).real, atol=1e-13)

        # O(Q) Z2 parity projection on HFBKet
        proj_p = project_parity(ket0, sector=1)
        norm_p, E_p = _JIT_NORM_AND_EXPECT(H_tv_op, proj_p)
        psi_p_ed = 0.5 * (1.0 + (-1.0) ** diag_n) * psi0_ed
        assert_allclose(norm_p, np.real(np.vdot(psi_p_ed, psi_p_ed)), atol=1e-13)
        assert_allclose(E_p, fock.expect(H_tv_ed, psi_p_ed).real, atol=1e-13)
        assert_allclose(project_parity(ket0, sector=-1).norm_squared(), 0.0, atol=1e-14)

        # O(Q) Translation projection on HFBKet (even N=4 where shift a=1 has det(P_1) = -1)
        for k_idx in (0, 1, 2):
            proj_t = project_translation(ket0, lat, k_index=k_idx)
            norm_t, E_t = _JIT_NORM_AND_EXPECT(H_tv_op, proj_t)
            psi_tk_ed = np.asarray(fock.state_vector(proj_t, sp_f))
            norm_tk_ed = np.real(np.vdot(psi_tk_ed, psi_tk_ed))
            assert_allclose(norm_t, norm_tk_ed, atol=1e-13)
            if norm_tk_ed > 1e-10:
                assert_allclose(E_t, fock.expect(H_tv_ed, psi_tk_ed).real, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Incremental row_matrix_elements, greedy_fed, solve_generalized_eigen, & Contracts
# ---------------------------------------------------------------------------


def test_incremental_row_update_and_generalized_eigen():
    """Verify O(M) incremental updates (<1e-14) and jit-safe generalized eigen solver."""
    with jax.enable_x64():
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


@pytest.mark.slow
def test_chunked_hamiltonian_matrix_gradient_memory():
    """Chunked pair evaluation gives the same gradient and bounds reverse-mode memory by the chunk."""
    with jax.enable_x64():
        N, K, M = 40, 20, 8
        t_mat = jnp.asarray(ng.lattice.PeriodicLattice.chain(N).hopping_matrix(t=1.0))
        H_op = Hubbard(t_mat, 2.0)
        rng = np.random.default_rng(5)
        branches = jax.tree.map(
            lambda *xs: jnp.stack(xs),
            *[
                SpinSlater(
                    down=jnp.asarray(_random_unitary(rng, N)[:, :K]),
                    up=jnp.asarray(_random_unitary(rng, N)[:, :K]),
                )
                for _ in range(M)
            ],
        )

        def grad_fn(chunk_size):
            def f(b):
                st = GaussianSum(coeffs=jnp.ones((M,)), branches=b)
                S_m, H_m = contraction.hamiltonian_matrix(H_op, st, chunk_size=chunk_size)
                return jnp.sum(H_m.real) + jnp.sum(S_m.real)

            return jax.jit(jax.grad(f)).lower(branches).compile()

        full, chunked = grad_fn(None), grad_fn(4)
        for g_full, g_chunk in zip(
            jax.tree.leaves(full(branches)), jax.tree.leaves(chunked(branches)), strict=True
        ):
            assert_allclose(g_chunk, g_full, rtol=1e-11, atol=1e-11)
        temp_full = full.memory_analysis().temp_size_in_bytes
        temp_chunk = chunked.memory_analysis().temp_size_in_bytes
        assert temp_chunk < 0.2 * temp_full, (temp_chunk, temp_full)


@pytest.mark.slow
def test_hermitian_pair_matrices_match_full_evaluation():
    """Upper-triangle evaluation of Hermitian pair matrices equals the full one, with gradients."""
    with jax.enable_x64():
        N, K, M = 8, 4, 5
        t_mat = jnp.asarray(ng.lattice.PeriodicLattice.chain(N).hopping_matrix(t=1.0))
        H_op = Hubbard(t_mat, 2.0)
        rng = np.random.default_rng(11)
        branches = jax.tree.map(
            lambda *xs: jnp.stack(xs),
            *[
                SpinSlater(
                    down=jnp.asarray(_random_unitary(rng, N)[:, :K]),
                    up=jnp.asarray(_random_unitary(rng, N)[:, :K]),
                )
                for _ in range(M)
            ],
        )
        st = GaussianSum(coeffs=jnp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M)), branches=branches)

        for chunk in (None, 4):
            S_full, H_full = contraction.hamiltonian_matrix(H_op, st, chunk_size=chunk)
            S_herm, H_herm = contraction.hamiltonian_matrix(H_op, st, chunk_size=chunk, hermitian=True)
            assert_allclose(S_herm, S_full, atol=1e-14)
            assert_allclose(H_herm, H_full, atol=1e-13)

        def energy(b, hermitian):
            S_m, H_m = contraction.hamiltonian_matrix(
                H_op, GaussianSum(coeffs=st.coeffs, branches=b), chunk_size=4, hermitian=hermitian
            )
            c = st.coeffs
            return jnp.real(jnp.vdot(c, H_m @ c) / jnp.vdot(c, S_m @ c))

        g_full = jax.grad(energy)(branches, False)
        g_herm = jax.grad(energy)(branches, True)
        for a, b in zip(jax.tree.leaves(g_herm), jax.tree.leaves(g_full), strict=True):
            assert_allclose(a, b, atol=1e-12)

        for chunk in (None, 4):
            S2, H1, H2 = contraction.hamiltonian_squared_matrix(H_op, st, chunk_size=chunk)
            ref = _pairwise_map(
                lambda a, b: contraction._overlap_h_h2_pair(H_op, a, b), branches, chunk_size=chunk
            )
            for x, y in zip((S2, H1, H2), ref, strict=True):
                assert_allclose(x, y, atol=1e-12)


@pytest.mark.slow
def test_greedy_fed_growth_and_boson_varpro():
    """Verify monotonic greedy_fed M=1->2->3 growth on 6-site t-V chain and BosonKet VarPro purity."""
    with jax.enable_x64():
        N, K = 6, 3
        lat = ng.lattice.PeriodicLattice.chain(N)
        t_mat = lat.hopping_matrix(t=1.0)
        V_mat = 2.5 * lat.adjacency_matrix()
        H_tv = fermion_quadratic_word(t_mat) + fermion_density_density_word(V_mat)

        fs = SlaterKet.fermi_sea(t_mat, n_occ=K)
        sol_1 = _JIT_VARPRO(H_tv, GaussianSum.from_branches(jnp.array([1.0]), [fs]), 1e-8, 60, 0.15)
        sol_2 = _JIT_GREEDY_FED(H_tv, sol_1.x, 2, True, 1e-7, 60, 0.15, 5)
        sol_3 = _JIT_GREEDY_FED(H_tv, sol_2.x, 3, True, 1e-7, 60, 0.15, 11)

        E1, E2, E3 = float(sol_1.value), float(sol_2.value), float(sol_3.value)
        assert sol_3.x.n_branches == 3
        assert_allclose(_JIT_EXPECT(H_tv, sol_3.x), E3, atol=1e-13)
        assert E2 < E1 - 1e-3, f"Expected E2 ({E2}) < E1 ({E1})"
        assert E3 < E2 - 1e-4, f"Expected E3 ({E3}) < E2 ({E2})"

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
        E_bos_0 = float(_JIT_EXPECT(H_anharm, gsum_bos))
        sol_bos = _JIT_VARPRO(H_anharm, gsum_bos, 1e-6, 40, 0.1)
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

        for name, state in states:
            leaves, treedef = jax.tree.flatten(state)
            rebuilt = jax.tree.unflatten(treedef, leaves)
            assert jax.tree.all(
                jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, rebuilt)
            ), f"PyTree roundtrip failed for {name}"

            val, grad = _JIT_VG_L2(state)
            assert jnp.isfinite(val), f"Non-finite value for {name}"
            assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad)), f"Non-finite grad for {name}"

            batched = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), state)
            vals = _JIT_VMAP_L2(batched)
            assert_allclose(vals, jnp.array([val, val]), rtol=1e-12)

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, f"{name}.eqx")
                eqx.tree_serialise_leaves(path, state)
                restored = eqx.tree_deserialise_leaves(path, state)
                assert jax.tree.all(
                    jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, restored)
                ), f"Equinox roundtrip failed for {name}"
