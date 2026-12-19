"""Exact Fock-space ED verification of LCGS Phase 3: fermionic energy variance and variational convergence."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import fock
from gaussianx.minimizers import minimize_gaussian_sum
from gaussianx.operator import (
    Hubbard,
    QuadraticFermion,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from gaussianx.vqs import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SpinSlater,
    project_translation,
)


def _random_unitary(rng: np.random.Generator, n: int, *, complex_val: bool = True) -> np.ndarray:
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_val else 0.0)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.where(np.abs(d) > 0, np.abs(d), 1.0))


# ---------------------------------------------------------------------------
# Hoisted JIT evaluators (eliminating throwaway per-test lambda compiles)
# ---------------------------------------------------------------------------

_JIT_ENERGY_VARIANCE = jax.jit(lambda H, st: contraction.energy_variance(H, st))
_JIT_H2_AND_VAR = jax.jit(
    lambda H, st: (contraction.hamiltonian_squared_matrix(H, st), contraction.energy_variance(H, st))
)
_JIT_H2_AND_TWO_VARS = jax.jit(
    lambda H1, H2, st: (
        contraction.hamiltonian_squared_matrix(H1, st),
        contraction.energy_variance(H1, st),
        contraction.energy_variance(H2, st),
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


# ---------------------------------------------------------------------------
# 1. Spinless t-V Exact Variance vs Fock ED (N=4 K=2 and N=8 K=4)
# ---------------------------------------------------------------------------


def test_slater_tv_variance_n4_k2_vs_fock_ed():
    """Verify SlaterKet t-V energy_variance (<1e-12 vs 16-dim Fock ED) for one ket, a sum, a mixture, and a projection."""
    with jax.enable_x64():
        N, K = 4, 2
        sp_f = fock.FermionFock(N)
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
        H_ed = np.asarray(fock.to_dense(H_op, sp_f))

        Q = _random_unitary(rng, N, complex_val=True)
        U0 = Q[:, [0, 1]]
        U1 = Q[:, [0, 2]] @ _random_unitary(rng, K)  # rank-1 S_{01} = 0
        U2 = Q[:, [2, 3]] @ _random_unitary(rng, K)  # rank-2 S_{02} = 0
        U3 = _random_unitary(rng, N)[:, :K]
        branches = [SlaterKet(jnp.asarray(U)) for U in (U0, U1, U2, U3)]

        # M = 1 single SlaterKet
        var1_ed = float(fock.variance(H_ed, fock.state_vector(branches[3], sp_f)))
        var1_ng = _JIT_ENERGY_VARIANCE(H_op, branches[3])
        var1_fn = contraction.slater_tv_variance(
            jnp.asarray(t_mat), jnp.asarray(V_mat), branches[3], offset=jnp.asarray(offset), constant=const
        )
        assert_allclose(var1_ng, var1_ed, atol=1e-12)
        assert_allclose(var1_fn, var1_ed, atol=1e-12)
        assert_allclose(contraction.variance(H_op, branches[3]), var1_ed, atol=1e-12)

        # GaussianSum including exact rank-1 and rank-2 zero-overlap pairs, with and without chunking
        gsum = GaussianSum.from_branches(jnp.array([0.7, -0.5 + 0.3j, 0.45j, -0.6 - 0.25j]), branches)
        var_ed = float(fock.variance(H_ed, fock.state_vector(gsum, sp_f)))
        assert_allclose(_JIT_ENERGY_VARIANCE(H_op, gsum), var_ed, atol=1e-12)
        chunked = jax.jit(lambda st: contraction.energy_variance(H_op, st, chunk_size=2))
        assert_allclose(chunked(gsum), var_ed, atol=1e-12)

        # GaussianMixture of SlaterKet
        probs = np.array([0.45, 0.30, 0.15, 0.10])
        mix = GaussianMixture.from_weights(jnp.asarray(probs), branches)
        rho_ed = fock.density_matrix(mix, sp_f)
        var_mix_ed = float(fock.variance(H_ed, rho_ed))
        assert_allclose(_JIT_ENERGY_VARIANCE(H_op, mix), var_mix_ed, atol=1e-12)

        # SymmetryProjectedState translation projection on translation-invariant t-V ring
        t_ring = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.complex128)
        V_ring = 2.0 * np.asarray(lat.adjacency_matrix(), dtype=np.float64)
        H_ring_op = fermion_quadratic_word(jnp.asarray(t_ring)) + fermion_density_density_word(
            jnp.asarray(V_ring)
        )
        H_ring_ed = fock.to_dense(H_ring_op, sp_f)
        proj = project_translation(branches[3], lat, k_index=0)
        psi_p = fock.state_vector(proj, sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_ring_op, proj), float(fock.variance(H_ring_ed, psi_p)), atol=1e-12)


def test_slater_tv_variance_n8_k4_all_4body_fast_and_singular_vs_ed():
    """Exercise ALL 1/2/3/4-body terms (N=8, K=4, 70-dim ED) across fast R-path and rank-1..4 zero-overlap Löwdin path."""
    with jax.enable_x64():
        N, K = 8, 4
        rng = np.random.default_rng(2026)
        sp_sec = fock.FermionFock(N, K)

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
        H_sec = np.asarray(fock.to_dense(H_op, sp_sec))
        H2_sec = H_sec @ H_sec

        Q = _random_unitary(rng, N, complex_val=True)
        U_base = Q[:, [0, 1, 2, 3]]
        U_r1 = Q[:, [0, 1, 2, 4]] @ _random_unitary(rng, K)
        U_r2 = Q[:, [0, 1, 4, 5]] @ _random_unitary(rng, K)
        U_r3 = Q[:, [0, 4, 5, 6]] @ _random_unitary(rng, K)
        U_r4 = Q[:, [4, 5, 6, 7]] @ _random_unitary(rng, K)
        U_wc = _random_unitary(rng, N, complex_val=True)[:, :K]

        Us = [U_base, U_r1, U_r2, U_r3, U_r4, U_wc]
        branches = [SlaterKet(jnp.asarray(U)) for U in Us]
        vecs_ed = [np.asarray(fock.state_vector(b, sp_sec)) for b in branches]

        tr_wc = ng.gaussian.transition.slater_transition(branches[0].orbitals, branches[5].orbitals)
        assert float(tr_wc.singular_vals[-1]) > 0.1
        _, h_c, W_c = contraction._extract_slater_canonical(H_op, N, jnp.complex128)
        v_fast, v_sing = jax.jit(
            lambda *args: (contraction._slater_htilde2_fast(*args), contraction._slater_htilde2_singular(*args))
        )(tr_wc, h_c, W_c)
        assert_allclose(v_fast, v_sing, atol=1e-12)

        coeffs = jnp.array([0.6, -0.4 + 0.2j, 0.5 - 0.3j, -0.35j, 0.45 + 0.15j, -0.5 + 0.4j])
        gsum = GaussianSum.from_branches(coeffs, branches)
        (S_ng, _, H2_ng), var_ng = _JIT_H2_AND_VAR(H_op, gsum)

        H2_ed_mat = np.array(
            [[np.vdot(vecs_ed[a], H2_sec @ vecs_ed[b]) for b in range(6)] for a in range(6)]
        )
        assert_allclose(H2_ng, H2_ed_mat, atol=1e-12)
        assert abs(complex(H2_ed_mat[0, 4])) > 1e-3
        assert abs(complex(S_ng[0, 4])) < 1e-14

        psi = fock.state_vector(gsum, sp_sec)
        var_ed = float(fock.variance(H_sec, psi))
        assert_allclose(var_ng, var_ed, atol=1e-12)


def test_slater_tv_variance_n8_k4_real_mixed_conditioning_vs_ed():
    """Real branches that mix well-conditioned and nearly singular pairs match ED in one compiled batch."""
    with jax.enable_x64():
        N, K = 8, 4
        rng = np.random.default_rng(2027)
        sp_sec = fock.FermionFock(N, K)

        A_h = rng.normal(scale=0.5, size=(N, N))
        t_real = 0.5 * (A_h + A_h.T)
        A_v = rng.normal(scale=0.6, size=(N, N))
        V_mat = 0.5 * (A_v + A_v.T)
        H_real_op = fermion_quadratic_word(jnp.asarray(t_real)) + fermion_density_density_word(
            jnp.asarray(V_mat)
        )
        H_real_sec = np.asarray(fock.to_dense(H_real_op, sp_sec))
        H2_real_sec = H_real_sec @ H_real_sec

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
        Us_r = [U_r_base, U_r_near] + [_random_unitary(rng, N, complex_val=False)[:, :K] for _ in range(2)]
        branches_r = [SlaterKet(jnp.asarray(U)) for U in Us_r]
        vecs_r = [np.asarray(fock.state_vector(b, sp_sec)) for b in branches_r]
        H2_r_ed = np.array([[np.vdot(vecs_r[a], H2_real_sec @ vecs_r[b]) for b in range(4)] for a in range(4)])
        gsum_r = GaussianSum.from_branches(
            jnp.asarray([0.5, -0.4, 0.3, -0.25]),
            branches_r,
        )
        _, _, H2_r = jax.jit(contraction.hamiltonian_squared_matrix)(H_real_op, gsum_r)
        assert_allclose(H2_r, H2_r_ed.real, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Spinful Hubbard Exact Variance vs Sector Fock ED (M=1, M=3, M=4)
# ---------------------------------------------------------------------------


def test_hubbard_spin_slater_variance_vs_fock_ed():
    """Verify Hubbard SpinSlater energy_variance (<1e-12 vs exact Fock ED) for one ket, a sum with rank-deficient pairs, and a projection."""
    with jax.enable_x64():
        N, K_dn, K_up = 4, 2, 2
        sp_hub = fock.FermionFock(2 * N, (K_dn, K_up))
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
        H_ed = np.asarray(fock.to_dense(H_hub, sp_hub))
        H2_ed = H_ed @ H_ed

        Qd = _random_unitary(rng, N, complex_val=True)
        Qu = _random_unitary(rng, N, complex_val=True)
        pairs_du = [
            (Qd[:, [0, 1]], Qu[:, [0, 1]]),
            (Qd[:, [0, 2]] @ _random_unitary(rng, 2), Qu[:, [0, 2]] @ _random_unitary(rng, 2)),
            (Qd[:, [2, 3]] @ _random_unitary(rng, 2), Qu[:, [2, 3]] @ _random_unitary(rng, 2)),
            (_random_unitary(rng, N)[:, :K_dn], _random_unitary(rng, N)[:, :K_up]),
        ]
        branches = [SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)) for Ud, Uu in pairs_du]
        kets_ed = [np.asarray(fock.state_vector(b, sp_hub)) for b in branches]

        psi0 = kets_ed[3]
        var1_ed = float(fock.variance(H_ed, psi0))
        assert_allclose(_JIT_ENERGY_VARIANCE(H_hub, branches[3]), var1_ed, atol=1e-12)
        assert_allclose(
            contraction.hubbard_variance(jnp.asarray(t_mat), jnp.asarray(U_vec), branches[3]),
            var1_ed,
            atol=1e-12,
        )
        assert_allclose(_JIT_ENERGY_VARIANCE(H_hub_sum, branches[3]), var1_ed, atol=1e-12)
        assert_allclose(H_hub.slater_variance(branches[3]), var1_ed, atol=1e-12)

        gsum = GaussianSum.from_branches(jnp.array([0.8, -0.5 + 0.25j, 0.35 - 0.4j, -0.6 + 0.15j]), branches)
        var_ed = float(fock.variance(H_ed, fock.state_vector(gsum, sp_hub)))
        (_, _, H2_ng), var_hub, var_sum = _JIT_H2_AND_TWO_VARS(H_hub, H_hub_sum, gsum)
        H2_ed_mat = np.array([[np.vdot(a, H2_ed @ b) for b in kets_ed] for a in kets_ed])
        assert_allclose(H2_ng, H2_ed_mat, atol=1e-12)
        assert_allclose(var_hub, var_ed, atol=1e-12)
        assert_allclose(var_sum, var_ed, atol=1e-12)

        t_ring = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.float64)
        U_const = 4.0
        H_ring = Hubbard(jnp.asarray(t_ring), U_const)
        H_ring_ed = fock.to_dense(H_ring, sp_hub)
        proj = project_translation(branches[3], lat, k_index=0)
        psi_p = fock.state_vector(proj, sp_hub)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_ring, proj), float(fock.variance(H_ring_ed, psi_p)), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Paired HFBKet & GaussianMixture[HFBKet] Exact Variance vs Fock ED
# ---------------------------------------------------------------------------


def test_hfb_single_mixture_and_quadratic_sum_variance_vs_fock_ed():
    """Verify HFBKet (H^{20} + H^{40}) and GaussianMixture[HFBKet] variance to <1e-12 vs Fock ED."""
    with jax.enable_x64():
        N = 4
        sp_f = fock.FermionFock(N)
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

        H_quad_ed = fock.to_dense(H_quad_op, sp_f)
        H_int_ed = fock.to_dense(H_int_op, sp_f)

        branches = []
        for _ in range(3):
            A = rng.normal(scale=0.6, size=(N, N)) + 1j * rng.normal(scale=0.4, size=(N, N))
            branches.append(HFBKet.from_thouless(jnp.asarray(0.5 * (A - A.T))))

        psi0 = fock.state_vector(branches[0], sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_int_op, branches[0]), float(fock.variance(H_int_ed, psi0)), atol=1e-12)

        probs = np.array([0.5, 0.3, 0.2])
        mix = GaussianMixture.from_weights(jnp.asarray(probs), branches)
        rho_ed = fock.density_matrix(mix, sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_int_op, mix), float(fock.variance(H_int_ed, rho_ed)), atol=1e-12)

        coeffs = np.array([0.7, -0.45 + 0.3j, 0.35 - 0.2j], dtype=np.complex128)
        gsum = GaussianSum.from_branches(jnp.asarray(coeffs), branches)
        psi_sum = fock.state_vector(gsum, sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_quad_op, gsum), float(fock.variance(H_quad_ed, psi_sum)), atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Variational Energy & Exact Variance Convergence on 1D t-V Chain
# ---------------------------------------------------------------------------


def test_lcgs_tv_greedy_fed_reaches_the_exact_ground_state():
    """Adding one Slater ket to the Fermi sea reaches the exact ground state of the L=4 t-V ring, with zero variance."""
    with jax.enable_x64():
        L, K = 4, 2
        lat = ng.lattice.PeriodicLattice.chain(L)
        hopping = lat.hopping_matrix(t=1.0)
        H_op = fermion_quadratic_word(hopping) + fermion_density_density_word(2.0 * lat.adjacency_matrix())
        E_ed, _ = fock.ground_state(fock.compile_operator(H_op, fock.FermionFock(L, K)))

        fermi_sea = GaussianSum.from_branches(jnp.array([1.0]), [SlaterKet.fermi_sea(hopping, n_occ=K)])
        sol = _JIT_GREEDY_FED(H_op, fermi_sea, 2, True, 1e-7, 100, 0.15, 7)
        assert float(fermi_sea.expect(H_op) - E_ed) > 0.1
        assert -1e-10 < float(sol.objective - E_ed) < 1e-8
        assert abs(float(_JIT_ENERGY_VARIANCE(H_op, sol.value))) < 1e-8
