"""Number twists of Gaussian states and Cartan-phase expectations against Fock space."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.gaussian import boson_twist, fermion_twist, fermions
from gaussianx.group import su2
from gaussianx.transformations import CartanPhase, LocalRotation
from gaussianx.vqs import Coherent, FermionGaussian
import pytest


def _majorana_cov_ed(rho, sp_f: fock.FermionFock):
    a1_j, a2_j = sp_f.majorana_ops()
    A = [np.asarray(x) for x in a1_j] + [np.asarray(x) for x in a2_j]
    n2 = len(A)
    Gm = np.zeros((n2, n2), dtype=np.float64)
    for p in range(n2):
        for q in range(n2):
            Gm[p, q] = (0.5j * np.trace(rho @ (A[p] @ A[q] - A[q] @ A[p]))).real
    return Gm


@functools.cache
def _squeezed_bosons():
    """Two-mode squeezed vacuum, its displacement, and the Fock matrices that define them."""
    rng = np.random.default_rng(11)
    N, n_cut = 2, 20
    sp_b = fock.BosonFock(N, n_cut)
    b_ops = [np.asarray(x) for x in sp_b.boson_ops()[0]]
    x_j, p_j = sp_b.quadrature_ops()
    R_ops = [np.asarray(x) for x in x_j] + [np.asarray(x) for x in p_j]
    b1, bd1 = (np.asarray(x) for x in sp_b.single_mode_ops()[:2])
    sigma = np.block([[np.zeros((N, N)), np.eye(N)], [-np.eye(N), np.zeros((N, N))]])

    # Squeezed and beam-split symplectic S2 = exp(sigma h_sym)
    h_raw = rng.normal(scale=0.16, size=(2 * N, 2 * N))
    h_sym = 0.5 * (h_raw + h_raw.T)
    S2 = np.asarray(jax.scipy.linalg.expm(jnp.asarray(sigma @ h_sym))).real
    H_sq = sum(0.25 * h_sym[a, b] * (R_ops[a] @ R_ops[b]) for a in range(2 * N) for b in range(2 * N))
    U_sq = np.asarray(fock.expm_herm(H_sq, -1j))

    Delta_R = np.array([0.24, -0.19, -0.17, 0.22])
    D_sites = []
    for j in range(N):
        alpha_j = 0.5 * (Delta_R[j] + 1j * Delta_R[N + j])
        D_sites.append(np.asarray(fock.expm_herm(1j * (alpha_j * bd1 - alpha_j.conjugate() * b1), -1j)))
    return b_ops, np.asarray(sp_b.occupations).T, S2, U_sq, Delta_R, np.kron(*D_sites)


def test_squeezed_vacuum_twist_follows_the_metaplectic_branch():
    """The number twist of a squeezed vacuum stays on the continuous branch for angles up to 4 pi."""
    _, (n0, n1), S2, U_sq, _, _ = _squeezed_bosons()
    psi = U_sq[:, 0]
    Gamma_b = jnp.asarray(S2 @ S2.T)
    angles = np.linspace(0.0, 4.0 * math.pi, 41)[:, None] * np.array([1.0, 0.65])
    exact = [np.vdot(psi, np.exp(1j * (b0 * n0 + b1 * n1)) * psi) for b0, b1 in angles]
    twist = jax.jit(jax.vmap(lambda b: boson_twist.boson_twisted_expect(jnp.zeros(4), Gamma_b, b)))
    np.testing.assert_allclose(twist(jnp.asarray(angles)), exact, atol=1e-9)

    # A full turn is the identity for n and a sign for n + 1/2.
    full_turn = jnp.array([2.0 * math.pi, 0.0])
    for zero_point, sign in ((False, 1.0), (True, -1.0)):
        value = boson_twist.boson_twisted_expect(jnp.zeros(4), Gamma_b, full_turn, metaplectic_zpe=zero_point)
        np.testing.assert_allclose(value, sign, atol=1e-12)


@pytest.mark.parametrize("mode", ["pure", "thermal"])
def test_boson_cartan_phase_expectations(mode):
    """Moments after a density-density phase, and the twist restricted to one mode, match Fock space."""
    b_ops, (n0, n1), S2, U_sq, Delta_R, D_ed = _squeezed_bosons()
    M = jnp.array([[0.45, -0.73], [-0.73, 0.52]])
    V_diag = np.exp(-0.5j * (0.45 * n0**2 - 2 * 0.73 * n0 * n1 + 0.52 * n1**2))
    if mode == "pure":
        weights, nu = np.ones(1), np.ones(2)
    else:
        D_b = np.array([2.5, 2.9])
        weights = np.exp(-D_b[0] * n0 - D_b[1] * n1) * np.prod(1.0 - np.exp(-D_b))
        nu = 1.0 / np.tanh(0.5 * D_b)
    Gamma_b = jnp.asarray(S2 @ np.diag(np.concatenate([nu, nu])) @ S2.T)
    kets = D_ed @ U_sq[:, : len(weights)]
    phased = V_diag[:, None] * kets

    @jax.jit
    def moments(Dr, Gamma):
        U = CartanPhase(M)
        pi_twist = jnp.array([math.pi, 0.0])
        return (
            U.expect_boson(Dr, Gamma, (0,), (False,)),
            U.expect_boson(Dr, Gamma, (0, 1), (True, False)),
            U.expect_boson(Dr, Gamma, (0, 1), (False, False)),
            boson_twist.boson_twisted_expect(Dr, Gamma, pi_twist),
            boson_twist.boson_twisted_expect(Dr, Gamma, pi_twist, active=(0,)),
        )

    b0, b1 = b_ops
    parity = np.sum(weights * np.sum(np.abs(kets) ** 2 * ((-1.0) ** n0)[:, None], axis=0))
    exact = [np.sum(weights * np.sum(phased.conj() * (O @ phased), axis=0)) for O in (b0, b0.T @ b1, b0 @ b1)]
    np.testing.assert_allclose(moments(jnp.asarray(Delta_R), Gamma_b), [*exact, parity, parity], atol=1e-9)


def test_boson_twist_at_small_angles():
    """The twist keeps full precision for |alpha|^2 = 2.5e11 at angle 1e-8, and its Hessian at zero is -<n_i n_j>."""
    _, occupations, S2, U_sq, Delta_R, D_ed = _squeezed_bosons()
    # |<exp(i b n)>| = exp(-(q^2 / 2) sin^2(b / 2)) for a coherent state displaced by q
    chi = boson_twist.boson_twisted_expect(jnp.array([1e6, 0.0]), jnp.eye(2), jnp.array([1e-8]))
    np.testing.assert_allclose(jnp.abs(chi), np.exp(-0.5 * 1e12 * np.sin(0.5e-8) ** 2), rtol=1e-11)

    Gamma_b = jnp.asarray(S2 @ S2.T)
    twist = lambda b: boson_twist.boson_twisted_expect(jnp.asarray(Delta_R), Gamma_b, b).real
    probabilities = np.abs(D_ed @ U_sq[:, 0]) ** 2
    exact = (occupations * probabilities) @ occupations.T
    np.testing.assert_allclose(-jax.jit(jax.hessian(twist))(jnp.zeros(2)), exact, atol=1e-9)


@functools.cache
def _paired_fermions():
    """Paired thermal two-mode state, an SO(4) rotation, and the Fock matrices that define them."""
    rng = np.random.default_rng(12)
    N = 2
    sp_f = fock.FermionFock(N)
    c_ops = [np.asarray(x) for x in sp_f.fermion_ops()[0]]
    n_ops = [np.asarray(x) for x in sp_f.number_ops()]
    a1_j, a2_j = sp_f.majorana_ops()
    A_ops = [np.asarray(x) for x in a1_j] + [np.asarray(x) for x in a2_j]

    def rand_so2n_unitary(scale):
        K = rng.normal(scale=scale, size=(2 * N, 2 * N))
        K = 0.5 * (K - K.T)
        H = sum(0.25j * K[p, q] * (A_ops[p] @ A_ops[q]) for p in range(2 * N) for q in range(2 * N))
        U = np.asarray(fock.expm_herm(H, -1j))
        O = np.zeros((2 * N, 2 * N))
        for p in range(2 * N):
            rot = U.conj().T @ A_ops[p] @ U
            for q in range(2 * N):
                O[p, q] = (0.5 * np.trace(rot @ A_ops[q]) / (2 ** (N - 1))).real
        return U, O

    U_G2, _ = rand_so2n_unitary(0.75)
    U_G1, O1 = rand_so2n_unitary(0.6)
    rho0 = np.asarray(fock.expm_herm(0.55 * n_ops[0] - 0.75 * n_ops[1], 1.0))
    rho0 = rho0 / np.trace(rho0)
    rho_G = U_G2 @ rho0 @ U_G2.conj().T
    Gm = jnp.asarray(_majorana_cov_ed(rho_G, sp_f))
    return c_ops, n_ops, rho_G, Gm, U_G1, O1


def _density_phase(M, charges):
    """Dense exp(-(i/2) sum_ab M_ab Q_a Q_b)."""
    n = len(charges)
    return np.asarray(fock.expm_herm(sum(M[a, b] * (charges[a] @ charges[b]) for a in range(n) for b in range(n)), -0.5j))


def test_fermion_cartan_phase_and_parity():
    """Hopping after a density-density phase and an SO(4) rotation, parity, and one-mode twists match Fock space."""
    c_ops, n_ops, rho_G, Gm, U_G1, O1 = _paired_fermions()
    M = np.array([[0.3, -0.8], [-0.8, 0.5]])
    U_ed = U_G1 @ _density_phase(M, n_ops)
    parity = np.trace(rho_G @ np.asarray(fock.expm_herm(math.pi * (n_ops[0] + n_ops[1]), 1j)))
    twist = np.trace(rho_G @ np.asarray(fock.expm_herm(1.23 * n_ops[0], 1j)))
    exact = [np.trace(U_ed @ rho_G @ U_ed.conj().T @ c_ops[0].T @ c_ops[1]), parity, parity, twist, twist]

    @jax.jit
    def evaluate(Gm):
        U = CartanPhase(jnp.asarray(M), outer=LocalRotation(jnp.asarray(O1), group="so2n"))
        one_mode = jnp.array([1.23, 0.0])
        return (
            U.expect_fermion(fermions.nambu_covariance(Gm), (0, 1), (True, False), is_majorana=False),
            fermion_twist.fermion_parity_expect(Gm, subset=(0, 1)),
            fermion_twist.fermion_twisted_expect(Gm, jnp.array([math.pi, math.pi])),
            fermion_twist.fermion_twisted_expect(Gm, one_mode),
            fermion_twist.fermion_twisted_expect(Gm, one_mode, active=(0,)),
        )

    np.testing.assert_allclose(evaluate(Gm), exact, atol=1e-12)


@pytest.mark.parametrize("partner", ["spin", "boson"])
def test_cartan_phase_couples_fermions_to_spins_and_bosons(partner):
    """A Cartan phase between fermion densities and S_z (S = 1) or a boson number gives the exact joint moment."""
    c_ops, n_ops, rho_G, Gm, _, _ = _paired_fermions()
    if partner == "spin":
        spin_lam = 0.65
        _, _, Sz, Sp, _ = (np.asarray(x) for x in su2.spin_matrices(1.0))
        u = jnp.asarray(su2.euler_to_su2(0.7, 1.1, -0.4))
        U = np.asarray(su2.su2_to_spin_S(u, 1.0))
        thermal = np.asarray(fock.expm_herm(Sz, spin_lam))
        rho, charge, op, shift = U @ thermal @ U.conj().T / np.trace(thermal), Sz, Sp, 1.0
        factor = lambda th: su2.su2_single_site_twisted(u, th[0], S=1.0, lam=jnp.asarray(spin_lam), ops=("+",))
    else:
        space, displacement = fock.BosonFock(1, 16), jnp.array([0.22, -0.18])
        psi = np.asarray(fock.state_vector(Coherent(displacement), space))
        op = np.asarray(space.boson_ops()[0][0])
        rho, charge, shift = np.outer(psi, psi.conj()), op.T @ op, -1.0
        row = boson_twist.boson_row_b(1, 0, dagger=False)[None, :]
        factor = lambda th: boson_twist.boson_twisted_expect(displacement, jnp.eye(2), th, row)

    M = np.random.default_rng(13).normal(scale=0.7, size=(3, 3))
    M = 0.5 * (M + M.T)
    one = np.eye(len(charge))
    V = _density_phase(M, [np.kron(charge, np.eye(4)), np.kron(one, n_ops[0]), np.kron(one, n_ops[1])])
    exact = np.trace(V @ np.kron(rho, rho_G) @ V.conj().T @ np.kron(op, c_ops[0].T @ c_ops[1]))

    @jax.jit
    def evaluate(Gm):
        hop = jnp.stack(
            [fermion_twist.majorana_row_c(2, 0, dagger=True), fermion_twist.majorana_row_c(2, 1, dagger=False)]
        )
        fermion = lambda th: fermion_twist.fermion_twisted_expect(Gm, th, hop, is_majorana=True)
        return CartanPhase(jnp.asarray(M)).expect_product(jnp.array([shift, 1.0, -1.0]), (1, 2), (factor, fermion))

    assert abs(exact) > 1e-3
    np.testing.assert_allclose(evaluate(Gm), exact, atol=1e-12)


def test_fermion_twist_is_smooth_where_it_vanishes():
    """For (|00> + |11>) / sqrt(2) the twist (1 + exp(i (a0 + a1))) / 2 vanishes at (pi, 0) with regular derivatives."""
    space = fock.FermionFock(2)
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
    Gm = jnp.asarray(_majorana_cov_ed(np.outer(psi, psi), space))
    alpha = jnp.array([math.pi, 0.0])
    c0, c1 = (fermion_twist.majorana_row_c(2, j, dagger=False) for j in (0, 1))
    c0_dagger = fermion_twist.majorana_row_c(2, 0, dagger=True)

    def pair(value):
        return jnp.stack([value.real, value.imag])

    def with_derivatives(f):
        real = lambda a: pair(f(a))
        return jax.jit(lambda a: (real(a), jax.jacfwd(real)(a), jax.hessian(lambda b: f(b).real)(a)))(alpha)

    # <exp(i a.n)> = (1 + e) / 2 and <exp(i a.n) c0^dag c0> = e / 2 with e = exp(i (a0 + a1)) = -1
    for f, value in (
        (lambda a: fermion_twist.fermion_twisted_expect(Gm, a), 0.0),
        (lambda a: fermion_twist.fermion_twisted_2pt(Gm, a, c0_dagger, c0), -0.5),
    ):
        f_value, slope, curvature = with_derivatives(f)
        np.testing.assert_allclose(f_value, [value, 0.0], atol=1e-13)
        np.testing.assert_allclose(slope, [[0.0, 0.0], [-0.5, -0.5]], atol=1e-12)
        np.testing.assert_allclose(curvature, np.full((2, 2), 0.5), atol=1e-11)

    # The anomalous moment stays finite at the zero of the overlap.
    c_ops, n_ops = space.fermion_ops()[0], space.number_ops()
    exact = psi @ np.asarray(fock.expm_herm(math.pi * np.asarray(n_ops[0]), 1j) @ c_ops[0] @ c_ops[1]) @ psi
    np.testing.assert_allclose(fermion_twist.fermion_twisted_expect(Gm, alpha, jnp.stack([c0, c1])), exact, atol=1e-13)
    np.testing.assert_allclose(fermion_twist.fermion_twisted_2pt(Gm, alpha, c0, c1), exact, atol=1e-13)


def test_fermion_twist_with_batch_axes():
    """Batches of states and angles hold the single values, also at a vanishing twist, and may be empty."""
    pair = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
    paired = jnp.asarray(_majorana_cov_ed(np.outer(pair, pair), fock.FermionFock(2)))
    states = jnp.stack([paired, _paired_fermions()[3]])
    angles = jnp.array([[math.pi, 0.0], [0.4, -1.1], [0.0, 0.0]])
    for rows in (None, fermion_twist.mode_majorana_rows(2, (0, 1))):
        batch = fermion_twist.fermion_twisted_expect(states[:, None], angles, rows)
        single = [[fermion_twist.fermion_twisted_expect(Gm, a, rows) for a in angles] for Gm in states]
        mapped = jax.vmap(lambda Gm: fermion_twist.fermion_twisted_expect(Gm, angles, rows))(states)
        np.testing.assert_allclose(batch, single, atol=1e-13)
        np.testing.assert_allclose(mapped, single, atol=1e-13)
        assert fermion_twist.fermion_twisted_expect(states[:0, None], angles, rows).shape == (0, 3)
    assert jnp.isnan(fermion_twist.fermion_twisted_expect(paired.at[0, 1].set(jnp.nan), angles[1]))


def test_fermion_twist_derivatives_at_zero_angle():
    """At alpha = 0 the slopes of <exp(i alpha n_1)> and <exp(i alpha n_1) C C^dag> are i <n_1> and i <n_1 C C^dag>."""
    space = fock.FermionFock(3)
    A, B = np.random.default_rng(14).normal(size=(2, 3, 3, 2)) @ np.array([1.0, 1j])
    h, d = 0.5 * (A + A.conj().T), 0.5 * (B - B.T)
    state = FermionGaussian.thermal(jnp.asarray(np.block([[h, d], [d.conj().T, -h.T]])))
    rho = np.asarray(fock.density_matrix(state, space))
    c, cd = space.fermion_ops()
    C = np.array([*c, *cd])
    rows = fermion_twist.nambu_majorana_rows(3, dtype=jnp.complex128, doubled=True)

    def moments(angle):
        alpha = jnp.array([0.0, angle, 0.0])
        norm = fermion_twist.fermion_twisted_expect(state.Gamma_f, alpha, is_majorana=False)
        return norm, fermion_twist.fermion_twisted_2pt(state.Gamma_f, alpha, *rows, is_majorana=False)

    (norm, _), (slope, slope_2pt) = jax.jvp(moments, (0.0,), (1.0,))
    rho_n = rho @ C[4] @ C[1]
    np.testing.assert_allclose(norm, 1.0, atol=1e-13)
    np.testing.assert_allclose(slope, 1j * np.trace(rho_n), atol=1e-12)
    np.testing.assert_allclose(slope_2pt, 1j * np.einsum("ab,ibc,jac->ij", rho_n, C, C.conj()), atol=1e-12)


def test_twist_matrix_pfaffian_matches_ed():
    """perm_sign * Pf(B) of the public twist matrix equals the ED value of exp(i alpha . n)."""
    from gaussianx.gaussian import pfaffian

    with jax.enable_x64():
        sp_f = fock.FermionFock(3)
        a1, a2 = sp_f.majorana_ops()
        A = [np.asarray(x) for x in (*a1, *a2)]
        K = np.random.default_rng(7).normal(size=(6, 6))
        rho = np.array(fock.expm_herm(sum(0.25j * (K - K.T)[p, q] * (A[p] @ A[q]) for p in range(6) for q in range(6)), -0.6))
        rho /= np.trace(rho)
        alpha = jnp.array([0.4, -1.3, 2.9])
        B, _, perm_sign = fermion_twist.twist_matrix(jnp.asarray(_majorana_cov_ed(rho, sp_f)), alpha)
        twist = fock.expm_herm(sum(a * np.asarray(n) for a, n in zip(np.asarray(alpha), sp_f.number_ops())), 1j)
        np.testing.assert_allclose(perm_sign * pfaffian.pf(B), np.trace(rho @ np.asarray(twist)), atol=1e-12)


@pytest.mark.parametrize("zero", [False, True])
def test_twisted_pair_products_match_fock(zero):
    """Products of pairs, omitted pairs and shifts, also where the bare twist vanishes."""
    with jax.enable_x64():
        space = fock.FermionFock(4)
        A = np.array(sum(space.majorana_ops(), []))
        if zero:
            # (|00> + |11>)/sqrt(2) on modes 0, 1 and vacuum elsewhere: <exp(i pi n_0)> = 0.
            psi = np.zeros(16, dtype=complex)
            psi[[0, 12]] = 2**-0.5
            rho, alpha = np.outer(psi, psi), jnp.array([[math.pi, 0.0, 0.0, 0.0]])
        else:
            K = np.random.default_rng(3).normal(size=(8, 8))
            rho = np.asarray(fock.expm_herm(jnp.asarray(np.einsum("pq,pij,qjk->ik", 0.25j * (K - K.T), A, A)), -0.6))
            rho, alpha = rho / np.trace(rho), jnp.array([[0.4, -1.3, 2.9, 0.2]])
        Gm = jnp.asarray(_majorana_cov_ed(rho, space))
        L = np.random.default_rng(4).normal(size=(6, 8, 2)) @ [1.0, 1j]
        C = np.eye(8) - 1j * np.asarray(Gm)
        keep, shift = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 0]]), np.array([[0, 0, 0], [0, 1, 0], [0.5, 0.3, 1]])
        values = fermion_twist.twisted_pair_products(
            Gm, alpha, (C @ L.T)[None, None], (L @ C @ L.T)[None, None], keep=keep, shift=shift
        )[0, 0]
        ops = np.einsum("ap,pij->aij", L, A)
        twist = np.asarray(fock.expm_herm(sum(a * n for a, n in zip(alpha[0], space.number_ops())), 1j))
        for value, w, s in zip(values, keep, shift):
            factors = [w[k] * ops[2 * k] @ ops[2 * k + 1] + s[k] * np.eye(16) for k in range(3)]
            exact = np.trace(rho @ twist @ factors[0] @ factors[1] @ factors[2])
            np.testing.assert_allclose(value, exact, atol=1e-11)


def test_small_pfaffian_squares_to_the_determinant():
    from gaussianx.gaussian import pfaffian

    with jax.enable_x64():
        A = np.random.default_rng(5).normal(size=(3, 8, 8))
        A = A - A.swapaxes(-1, -2)
        np.testing.assert_allclose(pfaffian.pf_small(jnp.asarray(A)) ** 2, np.linalg.det(A), rtol=1e-10)
        J = jnp.asarray(np.kron(np.eye(4), [[0.0, 1.0], [-1.0, 0.0]]))
        assert pfaffian.pf_small(J) == 1.0
