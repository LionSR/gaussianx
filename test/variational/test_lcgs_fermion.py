"""Exact Fock-space ED verification of LCGS Phase 3: fermionic energy variance and variational convergence."""

from __future__ import annotations

import copy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import ortho_group, unitary_group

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


# ---------------------------------------------------------------------------
# Hoisted JIT evaluators (eliminating throwaway per-test lambda compiles)
# ---------------------------------------------------------------------------

_JIT_ENERGY_VARIANCE = jax.jit(lambda H, st: contraction.energy_variance(H, st))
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


@jax.jit
def _moments(H, state, direction):
    r"""The matrices of $1$, $H$ and $H^2$ between the branches of a sum, and their derivatives along `direction`."""

    def matrices(branches):
        return contraction.hamiltonian_squared_matrix(H, copy.replace(state, branches=branches))

    return jax.jvp(matrices, (state.branches,), (direction,))


def _exact_moments(H_ed, space, branches, direction):
    """The same from Fock vectors, which are polynomials in the orbitals of a degree below nine."""

    def kets(z):
        moved = jax.tree.map(lambda x, dx: x + z * dx, branches, direction)
        return np.asarray(jax.vmap(lambda b: fock.state_vector(b, space))(moved))

    circle = 0.5 * np.exp(2j * np.pi * np.arange(8) / 8)
    ket, slope = kets(0), sum(kets(z) / z for z in circle) / 8
    powers = np.eye(len(H_ed)), H_ed, H_ed @ H_ed
    values = tuple(ket.conj() @ P @ ket.T for P in powers)
    return values, tuple(slope.conj() @ P @ ket.T + ket.conj() @ P @ slope.T for P in powers)


def _random_direction(rng, branches):
    def like(x):
        real, imag = rng.normal(size=(2, *x.shape))
        return jnp.asarray(real + 1j * imag if jnp.iscomplexobj(x) else real)

    return jax.tree.map(like, branches)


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

        Q = unitary_group.rvs(N, random_state=rng)
        U0 = Q[:, [0, 1]]
        U1 = Q[:, [0, 2]] @ unitary_group.rvs(K, random_state=rng)  # rank-1 S_{01} = 0
        U2 = Q[:, [2, 3]] @ unitary_group.rvs(K, random_state=rng)  # rank-2 S_{02} = 0
        U3 = unitary_group.rvs(N, random_state=rng)[:, :K]
        branches = [SlaterKet(jnp.asarray(U)) for U in (U0, U1, U2, U3)]

        # M = 1 single SlaterKet
        var1_ed = float(fock.variance(H_ed, fock.state_vector(branches[3], sp_f)))
        var1_ng = _JIT_ENERGY_VARIANCE(H_op, branches[3])
        var1_fn = contraction.slater_tv_variance(
            jnp.asarray(t_mat), jnp.asarray(V_mat), branches[3], offset=jnp.asarray(offset), constant=const
        )
        assert_allclose(var1_ng, var1_ed, atol=1e-12)
        assert_allclose(var1_fn, var1_ed, atol=1e-12)
        assert_allclose(contraction.energy_variance(H_op, branches[3]), var1_ed, atol=1e-12)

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


def test_slater_squared_interaction_and_its_slope_at_every_nullity():
    """H^2 of a density interaction holds four-body terms; four particles have overlap matrices of rank zero to four."""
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

        Q = unitary_group.rvs(N, random_state=rng)
        U_base = Q[:, [0, 1, 2, 3]]
        U_r1 = Q[:, [0, 1, 2, 4]] @ unitary_group.rvs(K, random_state=rng)
        U_r2 = Q[:, [0, 1, 4, 5]] @ unitary_group.rvs(K, random_state=rng)
        U_r3 = Q[:, [0, 4, 5, 6]] @ unitary_group.rvs(K, random_state=rng)
        U_r4 = Q[:, [4, 5, 6, 7]] @ unitary_group.rvs(K, random_state=rng)
        U_wc = unitary_group.rvs(N, random_state=rng)[:, :K]

        Us = [U_base, U_r1, U_r2, U_r3, U_r4, U_wc]
        branches = [SlaterKet(jnp.asarray(U)) for U in Us]

        coeffs = jnp.array([0.6, -0.4 + 0.2j, 0.5 - 0.3j, -0.35j, 0.45 + 0.15j, -0.5 + 0.4j])
        gsum = GaussianSum.from_branches(coeffs, branches)
        direction = _random_direction(rng, gsum.branches)
        exact = _exact_moments(H_sec, sp_sec, gsum.branches, direction)
        jax.tree.map(partial(assert_allclose, atol=1e-10), _moments(H_op, gsum, direction), exact)
        assert abs(exact[0][2][0, 4]) > 1e-3  # H^2 connects determinants without a common orbital

        var_ed = float(fock.variance(H_sec, fock.state_vector(gsum, sp_sec)))
        assert_allclose(_JIT_ENERGY_VARIANCE(H_op, gsum), var_ed, atol=1e-12)


def test_real_slater_squared_interaction_and_its_slope_near_a_singular_overlap():
    """Real branches, of which one pair has an overlap matrix with the singular value 0.05."""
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

        Q_r = ortho_group.rvs(N, random_state=rng)
        U_r_base = Q_r[:, [0, 1, 2, 3]]
        U_r_near = np.column_stack(
            [
                Q_r[:, 0],
                Q_r[:, 1],
                Q_r[:, 2],
                0.05 * Q_r[:, 3] + np.sqrt(1.0 - 0.05**2) * Q_r[:, 4],
            ]
        )
        Us_r = [U_r_base, U_r_near] + [ortho_group.rvs(N, random_state=rng)[:, :K] for _ in range(2)]
        gsum_r = GaussianSum.from_branches(
            jnp.asarray([0.5, -0.4, 0.3, -0.25]), [SlaterKet(jnp.asarray(U)) for U in Us_r]
        )
        direction = _random_direction(rng, gsum_r.branches)
        exact = _exact_moments(H_real_sec, sp_sec, gsum_r.branches, direction)
        jax.tree.map(partial(assert_allclose, atol=1e-10), _moments(H_real_op, gsum_r, direction), exact)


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

        Qd = unitary_group.rvs(N, random_state=rng)
        Qu = unitary_group.rvs(N, random_state=rng)
        pairs_du = [
            (Qd[:, [0, 1]], Qu[:, [0, 1]]),
            (
                Qd[:, [0, 2]] @ unitary_group.rvs(2, random_state=rng),
                Qu[:, [0, 2]] @ unitary_group.rvs(2, random_state=rng),
            ),
            (
                Qd[:, [2, 3]] @ unitary_group.rvs(2, random_state=rng),
                Qu[:, [2, 3]] @ unitary_group.rvs(2, random_state=rng),
            ),
            (unitary_group.rvs(N, random_state=rng)[:, :K_dn], unitary_group.rvs(N, random_state=rng)[:, :K_up]),
        ]
        branches = [SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)) for Ud, Uu in pairs_du]

        var1_ed = float(fock.variance(H_ed, fock.state_vector(branches[3], sp_hub)))
        assert_allclose(_JIT_ENERGY_VARIANCE(H_hub, branches[3]), var1_ed, atol=1e-12)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_hub_sum, branches[3]), var1_ed, atol=1e-12)
        assert_allclose(H_hub.slater_variance(branches[3]), var1_ed, atol=1e-12)

        gsum = GaussianSum.from_branches(jnp.array([0.8, -0.5 + 0.25j, 0.35 - 0.4j, -0.6 + 0.15j]), branches)
        var_ed = float(fock.variance(H_ed, fock.state_vector(gsum, sp_hub)))
        direction = _random_direction(rng, gsum.branches)
        exact = _exact_moments(H_ed, sp_hub, gsum.branches, direction)
        for H in (H_hub, H_hub_sum):
            jax.tree.map(partial(assert_allclose, atol=1e-10), _moments(H, gsum, direction), exact)
            assert_allclose(_JIT_ENERGY_VARIANCE(H, gsum), var_ed, atol=1e-12)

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
    """Variances of one paired ket, of a mixture, and of a sum with two orthogonal kets match Fock ED."""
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

        # Two quasiparticles above the first ket: orthogonal to it, but not to H and H^2 acting on it.
        U, V = branches[0].U, branches[0].V
        branches.append(HFBKet(U.at[:, :2].set(V[:, :2].conj()), V.at[:, :2].set(U[:, :2].conj())))

        probs = np.array([0.4, 0.3, 0.2, 0.1])
        mix = GaussianMixture.from_weights(jnp.asarray(probs), branches)
        rho_ed = fock.density_matrix(mix, sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_int_op, mix), float(fock.variance(H_int_ed, rho_ed)), atol=1e-12)

        coeffs = np.array([0.7, -0.45 + 0.3j, 0.35 - 0.2j, 0.5 + 0.1j], dtype=np.complex128)
        gsum = GaussianSum.from_branches(jnp.asarray(coeffs), branches)
        psi_sum = fock.state_vector(gsum, sp_f)
        assert_allclose(_JIT_ENERGY_VARIANCE(H_quad_op, gsum), float(fock.variance(H_quad_ed, psi_sum)), atol=1e-12)


def _random_nambu(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random Nambu matrix with hopping between all modes (hence spin flips) and pairing."""
    A, B = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(2))
    h, D = A + A.conj().T, B - B.T
    return np.block([[h, D], [D.conj().T, -h.T]])


def _two_quasiparticles(ket: HFBKet) -> HFBKet:
    """The ket with quasiparticles 0 and 1 added, which is orthogonal to `ket`."""
    swap = jnp.array([1, 0])
    return HFBKet(
        U=ket.U.at[:, swap].set(ket.V[:, :2].conj() * jnp.array([-1, 1])),
        V=ket.V.at[:, swap].set(ket.U[:, :2].conj() * jnp.array([-1, 1])),
    )


def test_variance_of_terms_that_the_branches_do_not_conserve():
    """Pairing and spin flips add to the variance of Slater and paired states, also between orthogonal branches."""
    with jax.enable_x64():
        N = 4
        sp_f = fock.FermionFock(N)
        rng = np.random.default_rng(505)
        H_quad = QuadraticFermion(H_f=jnp.asarray(_random_nambu(rng, N)), constant=0.3)
        V = rng.normal(size=(N, N))
        H_int = H_quad.to_operator_sum() + fermion_density_density_word(jnp.asarray(V + V.T))

        Q = unitary_group.rvs(N, random_state=rng)
        other = unitary_group.rvs(N, random_state=rng)
        slater = [SlaterKet(jnp.asarray(U)) for U in (Q[:, :2], Q[:, [0, 2]], Q[:, 2:], other[:, :2])]
        A, B = unitary_group.rvs(2, random_state=rng), unitary_group.rvs(2, random_state=rng)
        spinful = [SpinSlater(down=jnp.asarray(A[:, [i]]), up=jnp.asarray(B[:, [j]])) for i, j in ((0, 0), (1, 0), (1, 1))]
        Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        paired = HFBKet.from_thouless(jnp.asarray(0.5 * (Z - Z.T)))
        coeffs = jnp.array([0.7, -0.5 + 0.3j, 0.45j, -0.6])
        states = [
            SlaterKet(jnp.zeros((N, 0), dtype=complex)),
            GaussianSum.from_branches(coeffs, slater),
            GaussianSum.from_branches(coeffs[:3], spinful),
            GaussianSum.from_branches(coeffs[:2], [paired, _two_quasiparticles(paired)]),
        ]
        for H, some in ((H_quad, states), (H_int, states[:3])):
            H_ed = np.asarray(fock.to_dense(H, sp_f))
            for state in some:
                exact = float(fock.variance(H_ed, fock.state_vector(state, sp_f)))
                assert_allclose(_JIT_ENERGY_VARIANCE(H, state), exact, rtol=1e-12)


def test_variance_derivative_between_orthogonal_branches():
    """Derivatives of the variance match finite differences when the two branches are orthogonal."""
    with jax.enable_x64():
        N = 4
        rng = np.random.default_rng(606)
        nambu = _random_nambu(rng, N)
        H_quad = QuadraticFermion(H_f=jnp.asarray(nambu)).to_operator_sum()
        H_int = H_quad + fermion_density_density_word(jnp.asarray(np.ones((N, N))))
        H_hub = Hubbard(jnp.asarray(nambu[:N, :N]), 3.0)
        X = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        X = jnp.asarray(X - X.conj().T)
        a, b = (jnp.asarray(unitary_group.rvs(N, random_state=rng)) for _ in range(2))
        Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        paired = HFBKet.from_thouless(jnp.asarray(0.5 * (Z - Z.T)))
        excited = _two_quasiparticles(paired)

        def slater(rot):
            return SlaterKet(a[:, :2]), SlaterKet(rot @ a[:, 1:3])

        def spinful(rot):
            return SpinSlater(a[:, :2], b[:, :2]), SpinSlater(rot @ a[:, 1:3], b[:, 1:3])

        def hfb(rot):
            return paired, HFBKet(U=rot @ excited.U, V=rot.conj() @ excited.V)

        for H, branches in ((H_int, slater), (H_hub, spinful), (H_quad, hfb)):

            @jax.jit
            def variance(t):
                kets = branches(jax.scipy.linalg.expm(t * X))
                return contraction.energy_variance(H, GaussianSum.from_branches(jnp.array([0.8, 0.6j]), kets))

            step = 1e-5
            assert_allclose(jax.grad(variance)(0.0), (variance(step) - variance(-step)) / (2 * step), rtol=1e-7)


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
