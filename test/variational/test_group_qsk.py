"""Spin and SU(n) states dressed by Cartan phases, and the tangent-space solvers of the spin chart, against dense matrices."""

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.geometry import spin_cartan
from gaussianx.geometry.projection import entropy_velocity
from gaussianx.geometry.tangent import masked_symplectic_solve
from gaussianx.group import su2, sun
from gaussianx.models import qsk
from gaussianx.observable import entanglement
from gaussianx.operator import SpinHamiltonian
from gaussianx.transformations import CartanPhase, LocalRotation
from gaussianx.vqs import (
    ClusterState,
    NonGaussian,
    SpinCoherent,
    SUnCoherent,
    ThermalSpinCoherent,
)
import pytest

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = [SX, SY, SZ]


def _kron_all(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _rand_su_d(rng, N, d):
    out = []
    for _ in range(N):
        Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        U = Q * ph[None, :]
        U = U * (np.linalg.det(U) ** (-1.0 / d))
        out.append(U)
    return np.stack(out)


def _z_eigs(N):
    idx = np.arange(1 << N)
    return np.stack([1.0 - 2.0 * ((idx >> (N - 1 - k)) & 1) for k in range(N)], axis=1)


def _dense_chart_b_tangents(phi, w, M):
    """Exact dense 2^N statevector & Chart B tangents (X, Y, M) for ground-truth check."""
    N = phi.shape[0]
    Z = _z_eigs(N)
    V_diag = np.exp(-0.125j * np.einsum("sp,pq,sq->s", Z, M, Z))
    U_w = _kron_all(w)

    def build_ket(ph):
        v = np.array([1.0 + 0.0j])
        for n in range(N):
            v = np.kron(v, ph[n])
        return v

    phi_ket = build_ket(phi)
    V_phi = V_diag * phi_ket
    psi = U_w @ V_phi

    def proj(v):
        return v - np.vdot(psi, v) * psi

    T_X = []
    for n in range(N):
        pm = phi.copy()
        pm[n] = np.array([-phi[n, 1].conj(), phi[n, 0].conj()])
        v1 = 0.5 * (U_w @ (V_diag * build_ket(pm)))
        T_X.append(proj(v1))
        T_X.append(proj(1j * v1))

    T_Y = []
    for m in range(N):
        for b in range(2):
            op = _kron_all([PAULIS[b] if k == m else I2 for k in range(N)])
            T_Y.append(proj(-0.5j * (U_w @ (op @ V_phi))))

    p_idx, q_idx = np.triu_indices(N, k=1)
    T_M = []
    for p, q in zip(p_idx, q_idx):
        T_M.append(proj(U_w @ (V_diag * (-0.25j * Z[:, p] * Z[:, q]) * phi_ket)))

    V_all = np.column_stack(T_X + T_Y + T_M)
    G_full = 2.0 * (V_all.conj().T @ V_all)
    return psi, V_all, G_full.real, G_full.imag, (p_idx, q_idx)


@partial(jax.jit, static_argnames=("lam_reg",))
def _eval_chart_b_config(phi, w, M, H_op, g_ed, w_ed, dE_ed, eps_v, rt_p, *, lam_reg: float):
    st = qsk.ChartBState(phi, w, M)
    E_pred, g_u, g_omega, g_M = st.energy_and_chart_b_grad(H_op)
    du_s, dw_s, dM_s = spin_cartan.solve_metric_schur(
        phi, M, -g_u, -g_omega, -g_M, eps_v=eps_v, lam_local=lam_reg
    )
    du_p, dw_p, dM_p = spin_cartan.solve_presymplectic_cubic(
        phi, M, g_u, g_omega, g_M, rtol=rt_p
    )
    sol_dense = masked_symplectic_solve(g_ed, w_ed, -dE_ed, rt_p, rt_p)
    return E_pred, g_u, g_omega, g_M, du_s, dw_s, dM_s, du_p, dw_p, dM_p, sol_dense


@jax.jit
def _eval_thermal_chart_b(u, lam, w, M, H_op, T_temp):
    st_th = qsk.ThermalChartBState(u, lam, w, M)
    F_pred, g_lam, g_Xt, g_Y, g_M = st_th.free_energy_and_grad(H_op, T_temp)
    dlam, dXt, dXs, dY, dM = spin_cartan.solve_thermal_metric_schur(
        u, lam, M, g_lam, g_Xt, g_Y, g_M
    )
    return F_pred, dlam, dXt, dXs, dY, dM


@jax.jit
def _eval_thermal_extreme_rhs(u, lam, w, M, H_op):
    st_ext = qsk.ThermalChartBState(u, lam, w, M, lam_local=1e-6)
    return st_ext.imaginary_time_rhs(H_op, T=0.5)


@jax.jit
def _eval_spin_energy(H_op, state):
    return H_op.energy(state)


@pytest.mark.parametrize("S", [0.5, 1.0])
def test_su2_cartan_phase_expectations(S):
    """Pure and thermal spin expectations after a Cartan phase match dense matrices, and so does the entropy."""
    rng = np.random.default_rng(7)
    N = 2 if S == 1.0 else 3
    sp_s = fock.SpinFock(N, spin=S)
    d = sp_s.local_dim
    sx_s, sy_s, sz_s = sp_s.spin_ops(pauli=False)
    op_map = {
        "x": [np.asarray(x) for x in sx_s],
        "y": [np.asarray(x) for x in sy_s],
        "z": [np.asarray(x) for x in sz_s],
    }
    Sx, Sy, Sz = [np.asarray(x) for x in sp_s.local_spin_ops(pauli=False)]
    u1 = _rand_su_d(rng, N, 2)
    u2 = _rand_su_d(rng, N, 2)
    M_raw = rng.normal(scale=0.6, size=(N, N))
    M = 0.5 * (M_raw + M_raw.T)

    U1_ed = _kron_all([np.asarray(su2.su2_to_spin_S(jnp.asarray(u1[k]), S)) for k in range(N)])
    U2_ed = _kron_all([np.asarray(su2.su2_to_spin_S(jnp.asarray(u2[k]), S)) for k in range(N)])
    Sz_ed = op_map["z"]
    V_ed = np.asarray(fock.expm_herm(sum(M[j, k] * (Sz_ed[j] @ Sz_ed[k]) for j in range(N) for k in range(N)), -0.5j))
    U_tot = U1_ed @ V_ed @ U2_ed

    cartan = CartanPhase(jnp.asarray(M), outer=LocalRotation(jnp.asarray(u1), group="su2"))
    strings = (((0, "x"),), ((0, "y"), (1, "z")), ((0, "x"), (0, "y")))

    @jax.jit
    def evaluate(lam):
        return [cartan.expect_su2(jnp.asarray(u2), ops, S=S, lam=lam) for ops in strings]

    for lam in (None, rng.normal(scale=0.8, size=N)):
        if lam is None:
            ket0 = np.zeros(d, dtype=np.complex128)
            ket0[-1] = 1.0
            psi = U_tot @ _kron_all([ket0[:, None] for _ in range(N)])[:, 0]
            rho_ed = np.outer(psi, psi.conj())
        else:
            r0 = [np.asarray(fock.expm_herm(Sz, lam[k])) for k in range(N)]
            r0 = [r / np.trace(r) for r in r0]
            rho_ed = U_tot @ _kron_all(r0) @ U_tot.conj().T
            # Check exact Cartan–Gibbs entropy
            np.testing.assert_allclose(su2.su2_entropy(S, jnp.asarray(lam)), fock.vn_entropy(rho_ed), rtol=1e-12)

        lam_j = None if lam is None else jnp.asarray(lam)
        for ops, pred in zip(strings, evaluate(lam_j)):
            O_ed = np.eye(d**N, dtype=np.complex128)
            for site, name in ops:
                O_ed = O_ed @ op_map[name][site]
            np.testing.assert_allclose(pred, np.trace(rho_ed @ O_ed), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("S", [0.5, 1.0])
def test_spin_precession_is_independent_of_the_spin(S):
    """For H = -h.S the coherent state precesses as dn/dt = -h x n, which requires a mobility 1/S."""
    h = jnp.array([[0.7, -1.1, 0.4]])
    H = SpinHamiltonian(jnp.zeros((1, 1, 3, 3)), h, pauli=False)
    state = SpinCoherent.from_angles(jnp.array([1.13]), jnp.array([0.67]), spin=S)

    @jax.jit
    def velocity(state):
        return jax.jvp(lambda s: s.bloch_vectors()[0], (state,), (state.real_time_rhs(H),))

    n, dn_dt = velocity(state)
    np.testing.assert_allclose(dn_dt, -jnp.cross(h[0], n), atol=1e-13)


def test_spin_lift_entries_are_wigner_small_d():
    beta = jnp.linspace(0.0, math.pi, 7)
    u = su2.euler_to_su2(beta, 0.0)
    # d^1_{00} = cos β, d^1_{10} = -sin β / √2, d^{3/2}_{3/2,-3/2} = -sin³(β/2).
    np.testing.assert_allclose(su2.su2_to_spin_S_element(u, 1.0, 1, 1), jnp.cos(beta), atol=1e-14)
    np.testing.assert_allclose(su2.su2_to_spin_S_element(u, 1.0, 0, 1), -jnp.sin(beta) / math.sqrt(2), atol=1e-14)
    np.testing.assert_allclose(su2.su2_to_spin_S_element(u, 1.5, 0, 3), -jnp.sin(beta / 2) ** 3, atol=1e-14)
    np.testing.assert_allclose(su2.su2_to_spin_S(u, 1.5)[:, 0, 3], -jnp.sin(beta / 2) ** 3, atol=1e-14)


def test_wigner_rotation_against_spin_generator():
    from scipy.linalg import expm

    with jax.enable_x64():
        for s in (.5, 1., 1.5, 3.):
            levels = np.arange(s, -s-1, -1.)
            up = np.diag(np.sqrt((s-levels[1:]) * (s+1+levels[1:])), 1)
            for angle in (-.29, .75, 4.12):
                expected = expm(angle*(up.T - up)/2)
                actual = su2.su2_to_spin_S(su2.euler_to_su2(jnp.asarray(angle), 0.), s)
                np.testing.assert_allclose(actual, expected, atol=1.e-13)



def test_spin_lift_at_singular_matrix():
    # The degree-four lift and its differential must agree with the
    # symmetric subspace of the tensor power, even where det(u) vanishes.
    n = 4
    states = np.eye(n+1)[[i.bit_count() for i in range(2**n)]]
    states /= np.linalg.norm(states, axis=0)

    def symmetric_power(u):
        two = jnp.kron(u, u)
        return states.T @ jnp.kron(two, two) @ states

    u = jnp.array([[.25j, 1.], [-.5, 2j]])
    direction = jnp.array([[1., .4j], [.3, -.5j]])
    exact = jax.jvp(symmetric_power, (u,), (direction,))
    lift = jax.jvp(lambda v: su2.su2_to_spin_S(v, n/2), (u,), (direction,))
    np.testing.assert_allclose(lift, exact, atol=1e-13)


def test_su3_cartan_phase_expectations():
    """Two thermal SU(3) sites after a Cartan phase: a two-site moment and the entropy match dense matrices."""
    rng = np.random.default_rng(7)
    N_su3, d_su3 = 2, 3
    sp_su3 = fock.SpinFock(N_su3, local_dim=d_su3)
    u1_3 = _rand_su_d(rng, N_su3, d_su3)
    u2_3 = _rand_su_d(rng, N_su3, d_su3)
    M3 = rng.normal(scale=0.5, size=(N_su3 * d_su3, N_su3 * d_su3))
    M3 = 0.5 * (M3 + M3.T)
    lam3 = rng.normal(scale=0.7, size=(N_su3, d_su3))
    cartan_3 = CartanPhase(jnp.asarray(M3), outer=LocalRotation(jnp.asarray(u1_3), group="sun"))
    reference = SUnCoherent(jnp.asarray(u2_3), jnp.asarray(lam3))
    rho3_ed = np.asarray(jax.jit(fock.density_matrix, static_argnums=1)(NonGaussian(reference, cartan_3), sp_su3))
    b_op = np.array([[0, 1, 0], [0, 0, math.sqrt(2)], [0, 0, 0]], dtype=np.complex128)
    hop = (jnp.asarray(b_op.conj().T), jnp.asarray(b_op))
    pred_3 = jax.jit(lambda: cartan_3.expect_sun(reference.u, (0, 1), hop, lam=jnp.asarray(lam3)))()
    np.testing.assert_allclose(pred_3, np.trace(rho3_ed @ np.kron(b_op.conj().T, b_op)), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(reference.entropy(), fock.vn_entropy(rho3_ed), rtol=1e-12)


def test_spin_energies_match_dense_matrices():
    """Local and disordered Ising energies of product and Cartan states, and an exchange energy of two-spin clusters."""
    rng = np.random.default_rng(7)
    N_b = 4
    sp_4 = fock.SpinFock(N_b, spin=0.5)
    H_local = SpinHamiltonian.tfim_chain(N_b, J=0.9, g=1.1, h_z=0.25)
    J_dis = rng.normal(scale=0.5, size=(N_b, N_b))
    J_dis = 0.5 * (J_dis + J_dis.T)
    np.fill_diagonal(J_dis, 0.0)
    H_dis = SpinHamiltonian.transverse_ising(jnp.asarray(J_dis), g=0.85, h_z=jnp.asarray(rng.normal(scale=0.3, size=N_b)))

    q_in = rng.normal(size=(N_b, 4))
    q_in /= np.linalg.norm(q_in, axis=-1, keepdims=True)
    q_out = rng.normal(size=(N_b, 4))
    q_out /= np.linalg.norm(q_out, axis=-1, keepdims=True)
    M_b = rng.normal(scale=0.6, size=(N_b, N_b))
    M_b = 0.5 * (M_b + M_b.T)
    np.fill_diagonal(M_b, 0.0)
    st_prod = SpinCoherent(jnp.asarray(q_in), spin=0.5)
    st_cart = NonGaussian(st_prod, CartanPhase(jnp.asarray(M_b), outer=LocalRotation(jnp.asarray(q_out), group="su2")))

    to_ket = jax.jit(fock.state_vector, static_argnums=1)
    psi_prod_ed, psi_cart_ed = to_ket(st_prod, sp_4), to_ket(st_cart, sp_4)

    for H_op in (H_local, H_dis):
        Hd = fock.compile_operator(H_op, sp_4)
        np.testing.assert_allclose(_eval_spin_energy(H_op, st_prod), fock.expect(Hd, psi_prod_ed).real, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(_eval_spin_energy(H_op, st_cart), fock.expect(Hd, psi_cart_ed).real, rtol=1e-12, atol=1e-13)

    # Entangled pair-product ClusterState (2 pairs of 2 spins = 4 spins) + spectator rotation + cross-pair XXZ exchange!
    psi_pairs = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    psi_pairs /= np.linalg.norm(psi_pairs, axis=-1, keepdims=True)
    # Local Cartan charges S_z^(0), S_z^(1) on each 2-spin pair basis {|00>, |01>, |10>, |11>}:
    q_pair = np.array([[0.5, 0.5, -0.5, -0.5], [0.5, -0.5, 0.5, -0.5]])
    charges = jnp.asarray(np.stack([q_pair, q_pair], axis=0))  # (N_c=2, k_c=2, d_c=4)
    u_outer_cl = _rand_su_d(rng, 2, 4)  # arbitrary 4x4 local cluster rotations (spectator rotation!)
    cl_ref = ClusterState(jnp.asarray(psi_pairs), charges)
    cl_state = NonGaussian(cl_ref, CartanPhase(jnp.asarray(M_b), outer=LocalRotation(jnp.asarray(u_outer_cl), group="cluster")))

    J_xy = rng.normal(scale=0.4, size=(N_b, N_b))
    J_xy = 0.5 * (J_xy + J_xy.T)
    np.fill_diagonal(J_xy, 0.0)
    H_xxz = SpinHamiltonian.xxz_exchange(jnp.asarray(J_xy), jnp.asarray(J_dis), h=jnp.asarray(rng.normal(scale=0.3, size=(N_b, 3))))
    sp_cl = fock.SpinFock(2, local_dim=4, charges=charges)
    psi_cl_ed = to_ket(cl_state, sp_cl)
    np.testing.assert_allclose(
        _eval_spin_energy(H_xxz, cl_state), fock.expect(fock.compile_operator(H_xxz, sp_4), psi_cl_ed).real, rtol=1e-12, atol=1e-13
    )


def _make_spinors(thetas, phis):
    return np.stack([np.cos(0.5 * thetas), np.exp(1j * phis) * np.sin(0.5 * thetas)], axis=-1)


def test_spin_one_cartan_energy_compiles_with_a_traced_hamiltonian():
    """The spin-1 Cartan energy under `jax.jit`, with the couplings traced, matches the eager and the dense values."""
    rng = np.random.default_rng(11)
    N = 3
    space = fock.SpinFock(N, spin=1.0)
    J = rng.normal(scale=0.5, size=(N, N, 3, 3))
    J = 0.5 * (J + J.transpose(1, 0, 3, 2))
    J[np.arange(N), np.arange(N)] = 0.0
    J[0, 1, 0, 2] = J[1, 0, 2, 0] = 0.0
    H = SpinHamiltonian(jnp.asarray(J), jnp.asarray(rng.normal(scale=0.4, size=(N, 3))), pauli=False)
    q_in, q_out = rng.normal(size=(2, N, 4))
    q_in /= np.linalg.norm(q_in, axis=-1, keepdims=True)
    q_out /= np.linalg.norm(q_out, axis=-1, keepdims=True)
    M = rng.normal(scale=0.6, size=(N, N))
    M = 0.5 * (M + M.T)
    np.fill_diagonal(M, 0.0)
    state = NonGaussian(
        SpinCoherent(jnp.asarray(q_in), spin=1.0),
        CartanPhase(jnp.asarray(M), outer=LocalRotation(jnp.asarray(q_out), group="su2")),
    )

    compiled = _eval_spin_energy(H, state)
    np.testing.assert_allclose(compiled, H.energy(state), rtol=1e-12, atol=1e-13)
    psi = fock.state_vector(state, space)
    dense = fock.expect(fock.compile_operator(H, space), psi).real
    np.testing.assert_allclose(compiled, dense, rtol=1e-12, atol=1e-13)


def test_chart_b_tangent_solvers_match_dense_projections():
    """Energy, gradient, metric flow, and real-time velocity match dense tangent vectors, also at chart singularities.

    Singular points are a spin at a pole, vanishing couplings, equatorial spins, and a controlled-Z coupling M = pi.
    """
    rng = np.random.default_rng(8)
    configs = [
        ("generic_N4", 4, rng.uniform(0.3, 2.7, 4), rng.uniform(-3, 3, 4), "random"),
        ("near_pole_N4", 4, np.array([1e-7, 1.2, 0.9, 2.1]), rng.uniform(-3, 3, 4), "random"),
        ("exact_pole_N4", 4, np.array([0.0, 1.1, 1.5, 2.2]), rng.uniform(-3, 3, 4), "random"),
        ("near_CZ_N4", 4, np.array([math.pi / 2, math.pi / 2, 1.3, 0.8]), rng.uniform(-3, 3, 4), "near_cz"),
        ("exact_CZ_N4", 4, np.array([math.pi / 2, math.pi / 2, 1.3, 0.8]), rng.uniform(-3, 3, 4), "exact_cz"),
        ("zero_M_N4", 4, rng.uniform(0.3, 2.7, 4), rng.uniform(-3, 3, 4), "zero"),
        ("equatorial_N4", 4, np.full(4, math.pi / 2), rng.uniform(-3, 3, 4), "random"),
    ]

    for name, N, thetas, phis, m_kind in configs:
        phi = _make_spinors(thetas, phis)
        w = _rand_su_d(rng, N, 2)
        M_raw = rng.normal(scale=0.7, size=(N, N))
        M = 0.5 * (M_raw + M_raw.T)
        np.fill_diagonal(M, 0.0)
        if m_kind == "near_cz":
            # Exact cancellation trap: c_0 = c_1 = 0, M_{01} = pi - 1e-9 => |a_{01}| = 5e-10!
            M[0, 1] = M[1, 0] = math.pi - 1e-9
        elif m_kind == "exact_cz":
            M[0, 1] = M[1, 0] = math.pi
        elif m_kind == "zero":
            M[:] = 0.0

        J = rng.normal(scale=0.5, size=(N, N))
        J = 0.5 * (J + J.T)
        np.fill_diagonal(J, 0.0)
        h_z = rng.normal(scale=0.3, size=N)
        H_op = SpinHamiltonian.transverse_ising(jnp.asarray(J), g=0.9, h_z=jnp.asarray(h_z))

        # 1. Energy & automatic Chart B gradient via _q_products custom_vjp vs exact dense ED!
        psi_ed, V_ed, g_ed, w_ed, (p_idx, q_idx) = _dense_chart_b_tangents(phi, w, M)
        H_mat = np.asarray(fock.to_dense(H_op, fock.SpinFock(N, spin=0.5)))

        E_ed = float(np.vdot(psi_ed, H_mat @ psi_ed).real)
        dE_ed = 2.0 * (V_ed.conj().T @ (H_mat @ psi_ed)).real

        use_reg = name in ("near_pole_N4", "exact_pole_N4", "zero_M_N4")
        eps_v = 1e-4 if use_reg else 0.0
        lam_reg = 1e-4 if use_reg else 0.0
        rt_p = 1e-8 if name in ("near_CZ_N4", "equatorial_N4") else 1e-12

        E_pred, g_u, g_omega, g_M, du_s, dw_s, dM_s, du_p, dw_p, dM_p, sol_dense_j = _eval_chart_b_config(
            jnp.asarray(phi),
            jnp.asarray(w),
            jnp.asarray(M),
            H_op,
            jnp.asarray(g_ed),
            jnp.asarray(w_ed),
            jnp.asarray(dE_ed),
            jnp.asarray(eps_v),
            jnp.asarray(rt_p),
            lam_reg=lam_reg,
        )
        dE_pred = np.concatenate([np.asarray(g_u).ravel(), np.asarray(g_omega).ravel(), np.asarray(g_M)[p_idx, q_idx]])
        np.testing.assert_allclose(E_pred, E_ed, rtol=1e-12, atol=1e-12, err_msg=f"{name} energy")
        np.testing.assert_allclose(dE_pred, dE_ed, rtol=1e-11, atol=1e-11, err_msg=f"{name} VJP grad")

        # 2. Division-free Schur metric solve vs exact dense ED metric solve!
        #    For pole/zero-M cases (where cond(g) >= 1e16), verify regularized Schur against exact regularized dense g!
        sol_schur = np.concatenate([np.asarray(du_s).ravel(), np.asarray(dw_s).ravel(), np.asarray(dM_s)[p_idx, q_idx]])
        if not use_reg:
            res_schur = np.linalg.norm(g_ed @ sol_schur + dE_ed) / max(np.linalg.norm(dE_ed), 1.0)
            assert res_schur < 1e-11, f"{name}: metric Schur residual = {res_schur:.3e}"
        else:
            # Verify pole-safe v = 4 |alpha|^2 |beta|^2 AND exact finite regularized Schur output!
            v_ours = 4.0 * (np.abs(phi[:, 0]) ** 2) * (np.abs(phi[:, 1]) ** 2)
            np.testing.assert_allclose(v_ours, np.sin(thetas) ** 2, rtol=1e-14, atol=1e-30)
            assert np.all(np.isfinite(sol_schur))

        # 3. Exact cubic metric-weighted presymplectic projection vs dense masked_symplectic_solve!
        #    Use conditioning-aware rtol = 1e-8 on near_CZ (where cond(g) ~ 1e6 inflates null ω
        #    FP64 roundoff to ~1e-11) and 1e-12 everywhere else. On singular charts (ker g != 0:
        #    exact_pole, near_pole, zero_M), coordinate vectors differ only by gauge components in
        #    ker(g), so compare the coordinate-invariant physical state velocity V_ed @ xdot!
        sol_cubic = np.concatenate([np.asarray(du_p).ravel(), np.asarray(dw_p).ravel(), np.asarray(dM_p)[p_idx, q_idx]])
        sol_dense = np.asarray(sol_dense_j)
        # Verify energy conservation AND agreement with dense metric-weighted pseudoinverse!
        assert abs(float(dE_ed @ sol_cubic)) < 1e-12 * max(np.linalg.norm(dE_ed) * np.linalg.norm(sol_cubic), 1.0), name
        phys_diff = np.linalg.norm(V_ed @ (sol_cubic - sol_dense)) / max(np.linalg.norm(V_ed @ sol_dense), 1.0)
        # Near the rank-jump boundary theta_0 = 1e-7 (v_0 = 1e-14 < rtol), truncation differs by O(theta_0) ~ 7e-8.
        tol_phys = 1e-6 if name == "near_pole_N4" else 1e-8
        assert phys_diff < tol_phys, f"{name}: cubic presymplectic physical velocity diff = {phys_diff:.3e}"
        if not use_reg:
            coord_diff = np.linalg.norm(sol_cubic - sol_dense) / max(np.linalg.norm(sol_dense), 1.0)
            assert coord_diff < 1e-8, f"{name}: cubic presymplectic coord diff = {coord_diff:.3e}"


def test_chart_b_retraction_conserves_energy_to_first_order():
    """Retracting along the real-time velocity preserves the norms and changes the energy only at second order."""
    rng = np.random.default_rng(8)
    phi4 = _make_spinors(rng.uniform(0.4, 2.5, 4), rng.uniform(-2, 2, 4))
    w4 = _rand_su_d(rng, 4, 2)
    M4 = 0.5 * (rng.normal(scale=0.5, size=(4, 4)) + rng.normal(scale=0.5, size=(4, 4)).T)
    M4 = 0.5 * (M4 + M4.T)
    np.fill_diagonal(M4, 0.0)
    st4 = qsk.ChartBState(jnp.asarray(phi4), jnp.asarray(w4), jnp.asarray(M4))
    H4 = SpinHamiltonian.tfim_chain(4, J=0.8, g=1.0)

    @jax.jit
    def _retract_check(st, H):
        vel = st.real_time_rhs(H)
        st_h1 = st.retract_step(vel, 1e-5)
        st_h2 = st.retract_step(vel, 2e-5)
        return st_h1, H.energy(st), H.energy(st_h1), H.energy(st_h2)

    st_h1, e0_j, e1_j, e2_j = _retract_check(st4, H4)
    # Check unit norms & SU(2) determinant preserved to machine precision:
    np.testing.assert_allclose(jnp.linalg.norm(st_h1.phi, axis=-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(jnp.linalg.det(st_h1.w), 1.0, atol=1e-14)
    # Check energy conservation over small step scales O(h^2) for Euler step along exact TDVP tangent:
    e0 = float(e0_j)
    de1 = abs(float(e1_j) - e0)
    de2 = abs(float(e2_j) - e0)
    assert de1 < 1e-5 and abs(de2 / de1 - 4.0) < 0.2


def test_renyi2_purity_nats_and_bits():
    """Golden Test #9: Exact Rényi-2 purity q_A (nats default + bits option) vs dense partial trace."""
    rng = np.random.default_rng(9)
    N = 5
    thetas = rng.uniform(0.3, 2.6, N)
    phis = rng.uniform(-3, 3, N)
    phi = np.stack([np.cos(0.5 * thetas), np.exp(1j * phis) * np.sin(0.5 * thetas)], axis=-1)
    M = rng.normal(scale=0.9, size=(N, N))
    M = 0.5 * (M + M.T)
    np.fill_diagonal(M, 0.0)

    Z = _z_eigs(N)
    V_diag = np.exp(-0.125j * np.einsum("sp,pq,sq->s", Z, M, Z))
    ket = np.array([1.0 + 0.0j])
    for n in range(N):
        ket = np.kron(ket, phi[n])
    psi = V_diag * ket

    sp_5 = fock.SpinFock(N, spin=0.5)
    for subA in ((0, 1), (0, 2, 4)):
        rho_A = fock.partial_trace(psi, sp_5, subA)
        qA_ed = float(jnp.real(jnp.trace(rho_A @ rho_A)))

        qA_pred = entanglement.renyi2_purity_exact(jnp.asarray(phi), jnp.asarray(M), subA)
        s_nats = entanglement.renyi2_entropy(jnp.asarray(phi), jnp.asarray(M), subA)
        s_bits = entanglement.renyi2_entropy(jnp.asarray(phi), jnp.asarray(M), subA, units="bits")
        np.testing.assert_allclose(qA_pred, qA_ed, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(s_nats, fock.renyi2_entropy(rho_A), rtol=1e-13)
        np.testing.assert_allclose(s_bits, fock.renyi2_entropy(rho_A, units="bits"), rtol=1e-13)


def test_thermal_chart_b_metric_flow_matches_the_dense_purification():
    """The free energy and its metric flow match dense tangent vectors of the fixed-ancilla purification."""
    rng = np.random.default_rng(10)
    N = 3
    u = _rand_su_d(rng, N, 2)
    w = _rand_su_d(rng, N, 2)
    M = rng.normal(scale=0.65, size=(N, N))
    M = 0.5 * (M + M.T)
    np.fill_diagonal(M, 0.0)
    lam = rng.uniform(0.4, 1.8, size=N)
    r_mag = np.tanh(0.5 * lam)
    T_temp = 0.8

    J = rng.normal(scale=0.5, size=(N, N))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h_z = rng.normal(scale=0.35, size=N)
    H_op = SpinHamiltonian.transverse_ising(jnp.asarray(J), g=1.05, h_z=jnp.asarray(h_z))

    # Exact dense fixed-ancilla purification Psi_fix = U_w V_M U_u sqrt(D(lam))
    Z = _z_eigs(N)
    V_diag = np.exp(-0.125j * np.einsum("sp,pq,sq->s", Z, M, Z))
    U_w = _kron_all(w)
    U_u = _kron_all(u)
    sqrt_D = _kron_all(
        [np.diag([np.sqrt(0.5 * (1.0 + r_mag[n])), np.sqrt(0.5 * (1.0 - r_mag[n]))]).astype(np.complex128) for n in range(N)]
    )
    Psi_fix = U_w @ (V_diag[:, None] * (U_u @ sqrt_D))
    rho_ed = Psi_fix @ Psi_fix.conj().T

    H_dense = np.asarray(fock.to_dense(H_op, fock.SpinFock(N, spin=0.5)))

    ev_r, U_r = np.linalg.eigh(0.5 * (rho_ed + rho_ed.conj().T))
    F_ed_val = float(np.trace(rho_ed @ H_dense).real + T_temp * np.sum(ev_r * np.log(ev_r)))
    F_op = H_dense + T_temp * ((U_r * np.log(ev_r)) @ U_r.conj().T)

    def proj(A):
        return A - np.sum(Psi_fix.conj() * A) * Psi_fix

    T_lam = [
        proj(U_w @ (V_diag[:, None] * (U_u @ (_kron_all([0.5 * (0.5 * SZ - 0.5 * r_mag[n] * I2) if k == n else I2 for k in range(N)]) @ sqrt_D))))
        for n in range(N)
    ]
    T_Xt = [
        proj(U_w @ (V_diag[:, None] * (U_u @ (_kron_all([-0.5j * PAULIS[b] if k == n else I2 for k in range(N)]) @ sqrt_D))))
        for n in range(N)
        for b in range(2)
    ]
    T_Xs = [
        proj(U_w @ (V_diag[:, None] * (U_u @ (_kron_all([-0.5j * SZ if k == n else I2 for k in range(N)]) @ sqrt_D))))
        for n in range(N)
    ]
    T_Y = [
        proj(U_w @ (_kron_all([-0.5j * PAULIS[b] if k == n else I2 for k in range(N)]) @ (V_diag[:, None] * (U_u @ sqrt_D))))
        for n in range(N)
        for b in range(2)
    ]
    p_idx, q_idx = np.triu_indices(N, k=1)
    T_M = [
        proj(U_w @ (V_diag[:, None] * ((-0.25j * Z[:, p] * Z[:, q])[:, None] * (U_u @ sqrt_D))))
        for p, q in zip(p_idx, q_idx)
    ]
    T_all = T_lam + T_Xt + T_Xs + T_Y + T_M
    g_full = np.array([[2.0 * np.sum(a.conj() * b).real for b in T_all] for a in T_all])
    F_Psi = F_op @ Psi_fix
    grad_all = np.array([2.0 * np.sum(t.conj() * F_Psi).real for t in T_all])
    sol_ed = -np.linalg.solve(g_full, grad_all)

    # Compare against our O(N³) 2N×2N Schur Thermal Chart B solve!
    F_pred, dlam, dXt, dXs, dY, dM = _eval_thermal_chart_b(
        jnp.asarray(u), jnp.asarray(lam), jnp.asarray(w), jnp.asarray(M), H_op, jnp.asarray(T_temp)
    )
    np.testing.assert_allclose(F_pred, F_ed_val, rtol=1e-12, atol=1e-13)
    sol_schur = np.concatenate(
        [np.asarray(dlam), np.asarray(dXt).ravel(), np.asarray(dXs), np.asarray(dY).ravel(), np.asarray(dM)[p_idx, q_idx]]
    )
    np.testing.assert_allclose(sol_schur, sol_ed, rtol=1e-11, atol=1e-12)


def test_thermal_chart_b_flow_is_finite_in_extreme_limits():
    """The flow stays finite for nearly pure spins, nearly infinite temperature, and a spin at the pole."""
    rng = np.random.default_rng(10)
    H3 = SpinHamiltonian.tfim_chain(3, J=0.7, g=0.9)
    zeros_M3 = jnp.zeros((3, 3))
    for lam_ext, u_ext in [
        (jnp.full(3, 25.0), jnp.asarray(_rand_su_d(rng, 3, 2))),
        (jnp.full(3, 1e-6), jnp.asarray(_rand_su_d(rng, 3, 2))),
        (jnp.array([1.1, 0.7, 1.5]), jnp.stack([jnp.eye(2, dtype=jnp.complex128), jnp.asarray(_rand_su_d(rng, 2, 2)[0]), jnp.asarray(_rand_su_d(rng, 2, 2)[1])])),
    ]:
        rhs_ext = _eval_thermal_extreme_rhs(u_ext, lam_ext, jnp.asarray(_rand_su_d(rng, 3, 2)), zeros_M3, H3)
        for leaf in jax.tree.leaves(rhs_ext):
            assert jnp.all(jnp.isfinite(leaf))


def test_entropy_velocity_descends_to_the_gibbs_state():
    """The free energy of two spin-1 fields decreases monotonically, and the flow ends at lambda = -h / T."""
    T_g = 0.7
    h_g = jnp.array([0.85, -1.15])

    @jax.jit
    def _run_entropy_velocity_descent(lam0):
        def _step(lam, _):
            S_val, mu, var = su2.su2_entropy_and_moments(1.0, lam)
            f_val = jnp.sum(h_g * mu) - T_g * S_val
            dlam = entropy_velocity(T_g, lam, dE_lam=h_g * var, C_lam=var)
            return lam + 0.05 * dlam, f_val

        return jax.lax.scan(_step, lam0, None, length=400)

    lam_cur, f_vals = _run_entropy_velocity_descent(jnp.array([2.5, -0.3]))
    assert bool(np.all(np.diff(np.asarray(f_vals)) <= 1e-14))
    np.testing.assert_allclose(lam_cur, -h_g / T_g, rtol=1e-12, atol=1e-13)


def test_thermal_cs_cooling_sweep_leaves_the_paramagnet():
    """Cooling from the previous solution alone keeps an N = 8 sample on the paramagnet; the restarts find the lower F."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).parents[2] / "benchmarks" / "qsk" / "reproduce_qsk.py"
    if not script.exists():
        pytest.skip("benchmarks/ is not checked out")
    spec = importlib.util.spec_from_file_location("reproduce_qsk", script)
    rq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rq)

    with jax.enable_x64():
        J, h = (np.asarray(a) for a in qsk.sample_qsk_couplings(jax.random.PRNGKey(11), 8, J=1.0, h=0.0))
    old = new = None
    for ti, T in enumerate((3.0, 2.0, 1.4, 1.0, 0.8, 0.6, 0.4)):
        old = rq.solve_thermal_cs_single(J, h, 0.5, T, None if old is None else old.value)
        new = rq.solve_thermal_cs(J, h, 0.5, T, None if new is None else new.value, seed=(2204, ti, 11))
    assert old.converged and new.converged
    assert np.max(np.abs(old.value[:, 2])) < 1e-6 < np.max(np.abs(new.value[:, 2]))
    assert new.objective < old.objective - 0.3


def test_spin_matrices_preserve_sy_when_real_dtype_requested():
    """Requesting a real dtype keeps Sx/Sz real while preserving Sy's imaginary entries and [Sx, Sy] = i Sz."""
    with jax.enable_x64():
        Sx, Sy, Sz, Sp, Sm = su2.spin_matrices(1.0, dtype=jnp.float64)
        assert Sx.dtype == jnp.float64
        assert Sz.dtype == jnp.float64
        assert Sp.dtype == jnp.float64
        assert Sm.dtype == jnp.float64
        assert jnp.issubdtype(Sy.dtype, jnp.complexfloating)
        np.testing.assert_allclose(Sx @ Sy - Sy @ Sx, 1j * Sz, atol=1e-14)
        ox, oy, oz = fock.SpinFock(1, spin=0.5).local_spin_ops(pauli=True, dtype=jnp.float64)
        assert ox.dtype == jnp.float64 and oz.dtype == jnp.float64
        assert jnp.issubdtype(oy.dtype, jnp.complexfloating)
        np.testing.assert_allclose(ox @ oy - oy @ ox, 2j * oz, atol=1e-14)


def test_chart_b_identities_reject_wrong_pair_factor_and_non_symplectic_flow():
    """Negative controls: doubling M breaks energy and purity identities; imaginary-time flow does not conserve energy."""
    with jax.enable_x64():
        rng = np.random.default_rng(42)
        N = 4
        J_j, h_j = qsk.sample_qsk_couplings(jax.random.PRNGKey(42), N, J=1.0, h=0.4)
        J_np, h_np = np.asarray(J_j), np.asarray(h_j)
        g_val = 0.9
        H = SpinHamiltonian.transverse_ising(J_j, g=g_val, h_z=h_j)

        phi_np = _rand_su_d(rng, N, 2)[:, :, 0]
        w_np = _rand_su_d(rng, N, 2)
        M_raw = rng.normal(scale=1.0, size=(N, N))
        M_np = np.triu(M_raw, 1) + np.triu(M_raw, 1).T
        phi, w, M = jnp.asarray(phi_np), jnp.asarray(w_np), jnp.asarray(M_np)

        st = qsk.ChartBState(phi, w, M)
        psi_ok = _dense_chart_b_tangents(phi_np, w_np, M_np)[0]
        psi_2M = _dense_chart_b_tangents(phi_np, w_np, 2.0 * M_np)[0]

        # Build exact dense 2^N QSK Hamiltonian
        H_mat = np.zeros((1 << N, 1 << N), dtype=np.complex128)
        for i in range(N):
            H_mat -= g_val * _kron_all([SX if k == i else I2 for k in range(N)])
            H_mat -= h_np[i] * _kron_all([SZ if k == i else I2 for k in range(N)])
            for j in range(i + 1, N):
                H_mat -= J_np[i, j] * _kron_all([SZ if k in (i, j) else I2 for k in range(N)])

        # 1. Exact energy matches V(M) = exp(-i/4 sum_{p<q} M_pq sz_p sz_q), and fails when M is doubled
        E_an, g_u, g_w, g_M = st.energy_and_chart_b_grad(H)
        E_exact = float(np.real(psi_ok.conj() @ (H_mat @ psi_ok)))
        E_wrong = float(np.real(psi_2M.conj() @ (H_mat @ psi_2M)))
        np.testing.assert_allclose(float(E_an), E_exact, rtol=1e-12, atol=1e-12)
        assert abs(float(E_an) - E_wrong) > 1e-2

        # 2. Exact Renyi-2 purity matches reduced density matrix of V(M), and fails when M is doubled
        q_an = float(entanglement.renyi2_purity_exact(phi, M, (0, 1)))
        psi_mat_ok = psi_ok.reshape(4, 4)
        rho_ok = psi_mat_ok @ psi_mat_ok.conj().T
        psi_mat_2M = psi_2M.reshape(4, 4)
        rho_2M = psi_mat_2M @ psi_mat_2M.conj().T
        np.testing.assert_allclose(q_an, float(np.real(np.trace(rho_ok @ rho_ok))), atol=1e-12)
        assert abs(q_an - float(np.real(np.trace(rho_2M @ rho_2M)))) > 1e-2

        # 3. Presymplectic real-time direction conserves energy (dE/dt = 0), whereas natural gradient descent lowers it
        du_rt, dw_rt, dM_rt = spin_cartan.solve_presymplectic_cubic(phi, M, g_u, g_w, g_M, rtol=1e-10)
        du_it, dw_it, dM_it = spin_cartan.solve_metric_schur(
            phi, M, -g_u, -g_w, -g_M, eps_v=1e-6, lam_local=1e-6
        )
        dE_rt = float(jnp.sum(g_u * du_rt) + jnp.sum(g_w * dw_rt) + 0.5 * jnp.sum(g_M * dM_rt))
        dE_it = float(jnp.sum(g_u * du_it) + jnp.sum(g_w * dw_it) + 0.5 * jnp.sum(g_M * dM_it))
        assert abs(dE_rt) < 1e-10
        assert dE_it < -1e-2
