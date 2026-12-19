"""Fock-space ED verification of LCGS Phase 2: GaussianSum, GaussianMixture, SymmetryProjectedState, and VarPro/FED minimizers."""

from __future__ import annotations

import functools
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import fock
from gaussianx.minimizers import _border_hermitian, minimize_gaussian_sum, rayleigh_ritz_energy, solve_generalized_eigen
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
from gaussianx.vqs.gaussian_sum import _pairwise_map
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

def _l2_norm(st):
    return sum(jnp.sum(jnp.real(x.conj() * x)) for x in jax.tree.leaves(st))


_JIT_VG_L2 = jax.jit(jax.value_and_grad(_l2_norm))
_JIT_VMAP_L2 = jax.jit(jax.vmap(_l2_norm))


@functools.cache
def _boson_test_fixture(n_max: int = 10):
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
        assert abs(np.linalg.norm(psi) - 1.0) < 1e-6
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
# 1. Bosonic GaussianSum, GaussianMixture, and Parity Projection (N=2, n_max=10)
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
            energies = st.expect(H_op), st.expect(H_harm), st.expect(H_bh)
            return S_m, H_m, S_ck, H_ck, st.norm_squared(), *energies, st.effective_rank(), st.normalize().norm_squared()

        S_ng, H_ng, S_c, H_c, norm2, E_op, E_harm, E_bh, rank, unit = eval_boson_all(gsum)

        S_ed = np.array([[np.vdot(kets_ed[a], kets_ed[b]) for b in range(3)] for a in range(3)])
        H_mat_ed = np.array(
            [[np.vdot(kets_ed[a], H_ed @ kets_ed[b]) for b in range(3)] for a in range(3)]
        )
        assert_allclose(S_ng, S_ed, atol=2e-7)
        assert_allclose(H_ng, H_mat_ed, atol=2e-5)
        assert_allclose(S_c, S_ng, atol=1e-15)
        assert_allclose(H_c, H_ng, atol=1e-14)
        assert_allclose(norm2, np.vdot(psi_sum_ed, psi_sum_ed).real, atol=2e-7)
        assert int(rank) == 3
        assert_allclose(unit, 1.0, atol=1e-14)

        psi_n2 = np.vdot(psi_sum_ed, psi_sum_ed)
        assert_allclose(E_op, np.real(np.vdot(psi_sum_ed, H_ed @ psi_sum_ed) / psi_n2), atol=2e-5)
        assert_allclose(
            E_harm, np.real(np.vdot(psi_sum_ed, H_harm_ed @ psi_sum_ed) / psi_n2), atol=2e-5
        )
        assert_allclose(
            E_bh, np.real(np.vdot(psi_sum_ed, H_bh_ed @ psi_sum_ed) / psi_n2), atol=2e-5
        )

        # Duplicate branch drops effective rank from 3 -> 2
        gsum_dup = GaussianSum.from_branches(coeffs, [kets_ng[0], kets_ng[1], kets_ng[0]])
        assert int(eval_boson_all(gsum_dup)[-2]) == 2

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
        assert_allclose(vn, fock.vn_entropy(rho_ed), atol=2e-7)
        assert_allclose(r2, fock.renyi2_entropy(rho_ed), atol=2e-7)
        assert_allclose(E_mix_bh, fock.expect(H_bh_ed, rho_ed).real, atol=2e-5)
        assert_allclose(E_mix_op, fock.expect(H_ed, rho_ed).real, atol=2e-5)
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
            assert_allclose(norm_p, norm2_ed, atol=2e-7)
            assert_allclose(E_p, E_p_ed, atol=2e-5)


# ---------------------------------------------------------------------------
# 2. Fermionic SlaterKet & SpinSlater GaussianSum + VarPro + Translation ED
# ---------------------------------------------------------------------------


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
        E_uhf = float(uhf_sol.objective)

        varpro_sol = _JIT_VARPRO(H_hub, gsum_hub, 1e-7, 100, 0.15)
        E_varpro = float(varpro_sol.objective)
        assert_allclose(_JIT_EXPECT(H_hub, varpro_sol.value), E_varpro, atol=1e-13)
        assert E_varpro < float(E_h1)
        assert E_varpro < E_uhf - 0.1

        dn_opt, up_opt = varpro_sol.value.branches.down, varpro_sol.value.branches.up
        I2_b = jnp.broadcast_to(jnp.eye(2), (3, 2, 2))
        assert_allclose(dn_opt.conj().mT @ dn_opt, I2_b, atol=1e-13)
        assert_allclose(up_opt.conj().mT @ up_opt, I2_b, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Paired HFBKet GaussianSum, U(1) / Parity / Translation, & GaussianMixture ED
# ---------------------------------------------------------------------------


@functools.cache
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


def test_hfb_gaussian_sum_vs_fock_ed():
    """Overlaps, Hamiltonian matrix, and energy of a sum of paired kets match Fock space."""
    with jax.enable_x64():
        _, _, _, _, _, H_op, H_ed, branches, kets = _hfb_n4_fixture()
        kets = np.array(kets)
        coeffs = jnp.array([0.65 - 0.2j, -0.45 + 0.35j, 0.5 + 0.4j])
        overlap, matrix = jax.jit(contraction.hamiltonian_matrix)(H_op, GaussianSum.from_branches(coeffs, branches))
        assert_allclose(overlap, kets.conj() @ kets.T, atol=1e-13)
        assert_allclose(matrix, kets.conj() @ H_ed @ kets.T, atol=1e-13)
        energy = _JIT_EXPECT(H_op, GaussianSum.from_branches(coeffs, branches))
        assert_allclose(energy, fock.expect(H_ed, np.asarray(coeffs) @ kets).real, atol=1e-13)


def test_hfb_gaussian_mixture_vs_fock_ed():
    """Energy and entropies of a mixture of paired kets match Fock space."""
    with jax.enable_x64():
        _, sp_f, _, _, _, H_op, H_ed, branches, _ = _hfb_n4_fixture()
        mix = GaussianMixture.from_weights(jnp.array([0.45, 0.35, 0.20]), branches)
        rho = fock.density_matrix(mix, sp_f)
        energy, entropy, renyi2 = jax.jit(lambda m: (m.expect(H_op), m.entropy(), m.renyi2_entropy()))(mix)
        assert_allclose(energy, fock.expect(H_ed, rho).real, atol=1e-13)
        assert_allclose(entropy, fock.vn_entropy(rho), atol=1e-13)
        assert_allclose(renyi2, fock.renyi2_entropy(rho), atol=1e-13)


def _assert_projection_matches(H_op, H_ed, projected, psi):
    """Squared norm and energy of a projected ket against its Fock vector."""
    norm, energy = _JIT_NORM_AND_EXPECT(H_op, projected)
    assert np.linalg.norm(psi) > 1e-2
    assert_allclose(norm, np.linalg.norm(psi) ** 2, atol=1e-13)
    assert_allclose(energy, fock.expect(H_ed, psi).real, atol=1e-13)


def test_hfb_number_projection_vs_fock_ed():
    """Number projection of a paired ket, also for an odd mode count, where a phase e^{-i N phi} would show."""
    with jax.enable_x64():
        _, sp, _, H_op, H_ed, _, _, branches, kets = _hfb_n4_fixture()
        number = np.sum(np.asarray(sp.occupations), axis=1)
        for n in (0, 2):
            projected = project_u1_number(branches[0], n_target=n, n_quad=16)
            _assert_projection_matches(H_op, H_ed, projected, np.where(number == n, kets[0], 0.0))

        A = np.random.default_rng(79).normal(scale=0.6, size=(2, 3, 3))
        A = A[0] + 1j * A[1]
        sp, lat = fock.FermionFock(3), ng.lattice.PeriodicLattice.chain(3)
        ket = HFBKet.from_thouless(jnp.asarray(0.5 * (A - A.T)))
        H_op = fermion_quadratic_word(lat.hopping_matrix(t=1.0)) + fermion_density_density_word(1.2 * lat.adjacency_matrix())
        psi = np.where(np.sum(np.asarray(sp.occupations), axis=1) == 2, fock.state_vector(ket, sp), 0.0)
        projected = project_u1_number(ket, n_target=2, n_quad=12)
        _assert_projection_matches(H_op, np.asarray(fock.to_dense(H_op, sp)), projected, psi)


def test_hfb_parity_and_translation_projection_vs_fock_ed():
    """Parity keeps an even ket, and translation projection matches Fock space although one shift is an odd permutation."""
    with jax.enable_x64():
        _, sp, lat, H_op, H_ed, _, _, branches, kets = _hfb_n4_fixture()
        _assert_projection_matches(H_op, H_ed, project_parity(branches[0], sector=1), kets[0])
        assert_allclose(project_parity(branches[0], sector=-1).norm_squared(), 0.0, atol=1e-14)

        for k in (0, 1):
            projected = project_translation(branches[0], lat, k_index=k)
            _assert_projection_matches(H_op, H_ed, projected, np.asarray(fock.state_vector(projected, sp)))


# ---------------------------------------------------------------------------
# 4. Incremental row_matrix_elements, greedy_fed, solve_generalized_eigen, & Contracts
# ---------------------------------------------------------------------------


def test_rayleigh_ritz_energy_has_finite_derivatives_on_a_rank_deficient_overlap():
    """Three of six vectors are dependent; the derivative matches finite differences of the energy."""
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        A, H = rng.normal(size=(6, 3)), rng.normal(size=(6, 6))
        V = jnp.asarray(np.concatenate([A, A[:, :2], A[:, :1] + A[:, 2:]], axis=1))

        def matrices(x):
            W = V.at[:, -1].add(x)
            return W.T @ (H + H.T) @ W, W.T @ W

        grad = jax.grad(lambda x: rayleigh_ritz_energy(*matrices(x), rtol=1e-9))(jnp.zeros(6))
        energy = lambda x: solve_generalized_eigen(*matrices(x), rtol=1e-9)[0]
        fd = [(energy(1e-6 * e) - energy(-1e-6 * e)) / 2e-6 for e in jnp.eye(6)]
        assert_allclose(grad, fd, atol=1e-8)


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


def test_chunked_hamiltonian_matrix_gradient_memory():
    """Chunked pair evaluation keeps the gradient and bounds reverse-mode memory by the chunk."""
    with jax.enable_x64():
        N, K, M = 40, 20, 8
        H_op = Hubbard(jnp.asarray(ng.lattice.PeriodicLattice.chain(N).hopping_matrix(t=1.0)), 2.0)
        rng = np.random.default_rng(5)
        st = GaussianSum.from_branches(
            jnp.ones((M,), dtype=jnp.complex128),
            [SpinSlater(*(jnp.asarray(_random_unitary(rng, N)[:, :K]) for _ in range(2))) for _ in range(M)],
        )

        def compiled(chunk_size):
            def f(s):
                S_m, H_m = contraction.hamiltonian_matrix(H_op, s, chunk_size=chunk_size)
                return jnp.sum(H_m.real) + jnp.sum(S_m.real)

            return jax.jit(jax.grad(f)).lower(st).compile()

        full, chunked = compiled(None), compiled(4)
        jax.tree.map(functools.partial(assert_allclose, rtol=1e-11, atol=1e-11), chunked(st), full(st))
        temp = [c.memory_analysis().temp_size_in_bytes for c in (full, chunked)]
        assert temp[1] < 0.2 * temp[0], temp


@pytest.mark.slow
def test_hermitian_pair_matrices_match_full_evaluation():
    """Upper-triangle evaluation of Hermitian pair matrices equals the full one, with gradients."""
    with jax.enable_x64():
        N, K, M = 8, 4, 5
        H_op = Hubbard(jnp.asarray(ng.lattice.PeriodicLattice.chain(N).hopping_matrix(t=1.0)), 2.0)
        rng = np.random.default_rng(11)
        st = GaussianSum.from_branches(
            jnp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M)),
            [SpinSlater(*(jnp.asarray(_random_unitary(rng, N)[:, :K]) for _ in range(2))) for _ in range(M)],
        )
        close = functools.partial(assert_allclose, atol=1e-12)

        for chunk in (None, 4):
            jax.tree.map(
                close,
                contraction.hamiltonian_matrix(H_op, st, chunk_size=chunk, hermitian=True),
                contraction.hamiltonian_matrix(H_op, st, chunk_size=chunk),
            )
            ref = _pairwise_map(
                lambda a, b: contraction._overlap_h_h2_pair(H_op, a, b), st.branches, chunk_size=chunk
            )
            jax.tree.map(close, contraction.hamiltonian_squared_matrix(H_op, st, chunk_size=chunk), ref)

        def energy(b, hermitian):
            S_m, H_m = contraction.hamiltonian_matrix(
                H_op, GaussianSum(coeffs=st.coeffs, branches=b), chunk_size=4, hermitian=hermitian
            )
            return jnp.real(jnp.vdot(st.coeffs, H_m @ st.coeffs) / jnp.vdot(st.coeffs, S_m @ st.coeffs))

        jax.tree.map(close, jax.grad(energy)(st.branches, True), jax.grad(energy)(st.branches, False))


def test_boson_varpro_approaches_the_vacuum():
    """Two squeezed branches relax toward the vacuum of an anharmonic oscillator and stay pure."""
    with jax.enable_x64():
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
        assert E_bos_0 > 0.05
        assert 0.0 <= float(sol_bos.objective) < 3e-3
        assert_allclose(ng.bosons.purity_defect(sol_bos.value.branches.state.Gamma_b), 0.0, atol=1e-11)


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
