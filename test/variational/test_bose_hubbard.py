"""Golden Tests #5–6: O(N) Bose–Hubbard Wick/Bloch solver & 3-moment pure/thermal Woodbury."""

import math
import numpy as np
import jax
import jax.numpy as jnp

from gaussianx.gaussian import bosons, wick
from gaussianx.models import bose_hubbard as bh_model
from gaussianx.observable import linear_response, tangent
from gaussianx.observable.low_rank import MomentumSector
from gaussianx.operator import BoseHubbard
from gaussianx.operator.bose_hubbard import hopping_to_h0
from gaussianx.vqs import BosonGaussian
import pytest


def _matrix_exp_herm_or_anti(A: np.ndarray) -> np.ndarray:
    if np.allclose(A, A.conj().T, atol=1e-12):
        w, V = np.linalg.eigh(A)
        return (V * np.exp(w)[None, :]) @ V.conj().T
    w, V = np.linalg.eigh(1j * A)
    return (V * np.exp(-1j * w)[None, :]) @ V.conj().T


def _real_space_site_jacobians(N: int, state_rs: BosonGaussian, probes: list[str], J: float = 1.0) -> dict[str, jax.Array]:
    """Exact site-resolved Jacobians in `real_chart(state_rs)` coords so momentum-k covectors are `phase @ J`."""
    x0, restore = tangent.real_chart(state_rs)
    out: dict[str, jax.Array] = {}
    if "density" in probes:
        def n_vec(x):
            st = restore(x)
            dx, dp = st.Delta_R[:N], st.Delta_R[N:]
            gxx = jnp.diagonal(st.Gamma_b[:N, :N])
            gpp = jnp.diagonal(st.Gamma_b[N:, N:])
            return 0.25 * (dx * dx + dp * dp + gxx + gpp - 2.0)

        out["density"] = jax.jit(jax.jacrev(n_vec))(x0)
    if "kinetic" in probes:
        idx = jnp.arange(N)
        nxt = (idx + 1) % N
        prv = (idx - 1) % N

        def kin_vec(x):
            st = restore(x)
            dx, dp = st.Delta_R[:N], st.Delta_R[N:]
            Gxx, Gpp = st.Gamma_b[:N, :N], st.Gamma_b[N:, N:]
            bond = -0.25 * J * (
                dx[idx] * dx[nxt]
                + dp[idx] * dp[nxt]
                + 0.5 * (Gxx[idx, nxt] + Gxx[nxt, idx])
                + 0.5 * (Gpp[idx, nxt] + Gpp[nxt, idx])
            )
            return bond + bond[prv]

        out["kinetic"] = jax.jit(jax.jacrev(kin_vec))(x0)
    if "x" in probes:
        out["x"] = jax.jit(jax.jacrev(lambda x: restore(x).Delta_R[:N]))(x0)
    return out


@pytest.mark.slow
def test_bose_hubbard_wick_fields_and_bloch_branches():
    """Golden Test #5: O(N) quartic Wick & fields vs Fock ED (pure/thermal) + Bloch branch selection."""
    rng = np.random.default_rng(5)

    # 1. O(N) quartic Wick energy & AD-free fields vs general Wick recursion & jax.grad (N = 3, pure & thermal)
    N = 3
    A_r = rng.normal(size=(2 * N, 2 * N))
    Omega_th = jnp.asarray(A_r @ A_r.T + 0.9 * np.eye(2 * N))
    Gamma_th = bosons.thermal_covariance(Omega_th)

    # Random pure symplectic Gamma_pure = S S^T via exp(sigma H_sym):
    H_sym = rng.normal(size=(2 * N, 2 * N))
    H_sym = 0.2 * (H_sym + H_sym.T)
    sigma = np.block([[np.zeros((N, N)), np.eye(N)], [-np.eye(N), np.zeros((N, N))]])
    G_gen = sigma @ H_sym
    S_sp = np.eye(2 * N)
    term = np.eye(2 * N)
    for k in range(1, 30):
        term = term @ G_gen / k
        S_sp = S_sp + term
    Gamma_pure = jnp.asarray(S_sp @ S_sp.T)
    Delta_R = jnp.asarray(rng.normal(scale=0.5, size=2 * N))

    t_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    t_mat = jnp.asarray(0.5 * (t_raw + t_raw.conj().T))
    U_vec = jnp.array([1.3, 0.7, 2.1])
    H = BoseHubbard(t_mat, U_vec)

    @jax.jit
    def _eval_bh_energy_fields_grad(H_op, st):
        E = H_op.energy(st)
        h_D, h_b = H_op.fields(st)
        g_st = jax.grad(H_op.energy)(st)
        return E, h_D, h_b, g_st

    for label, Gb in [("pure", Gamma_pure), ("thermal", Gamma_th)]:
        st = BosonGaussian(Delta_R, Gb)
        E_fast, h_D, h_b, g_st = _eval_bh_energy_fields_grad(H, st)
        E_wick = 0.0 + 0.0j
        for i in range(N):
            row_bi = np.zeros(2 * N, dtype=np.complex128)
            row_bi[i] = 0.5
            row_bi[N + i] = 0.5j
            row_bdi = row_bi.conj()
            q_i = wick.boson_moment(Delta_R, Gb, jnp.asarray(np.vstack([row_bdi, row_bdi, row_bi, row_bi])))
            E_wick = E_wick + 0.5 * U_vec[i] * q_i
            for j in range(N):
                row_bj = np.zeros(2 * N, dtype=np.complex128)
                row_bj[j] = 0.5
                row_bj[N + j] = 0.5j
                E_wick = E_wick + t_mat[i, j] * wick.boson_moment(Delta_R, Gb, jnp.asarray(np.vstack([row_bdi, row_bj])))
        np.testing.assert_allclose(E_fast, E_wick.real, rtol=1e-13, atol=1e-13, err_msg=label)

        np.testing.assert_allclose(h_D, 2.0 * g_st.Delta_R, rtol=1e-13, atol=1e-13, err_msg=label)
        np.testing.assert_allclose(h_b, 2.0 * (g_st.Gamma_b + g_st.Gamma_b.T), rtol=1e-13, atol=1e-13, err_msg=label)

    # 2. Exact 2-site truncated Fock-space ED (pure displaced+squeezed AND thermal displaced+squeezed)
    n_max = 20
    d1 = n_max + 1
    b1 = np.diag(np.sqrt(np.arange(1, d1, dtype=float)), 1)
    I1 = np.eye(d1)
    b_ops = [np.kron(b1, I1), np.kron(I1, b1)]
    bd_ops = [op.T for op in b_ops]
    R_ops = [b + bd for b, bd in zip(b_ops, bd_ops)] + [1j * (bd - b) for b, bd in zip(b_ops, bd_ops)]

    t_dimer = np.array([[-0.4, -0.9 + 0.2j], [-0.9 - 0.2j, -0.2]])
    U_dimer = np.array([1.2, 0.9])
    H_fock = np.zeros((d1 * d1, d1 * d1), dtype=np.complex128)
    for i in range(2):
        H_fock += 0.5 * U_dimer[i] * (bd_ops[i] @ bd_ops[i] @ b_ops[i] @ b_ops[i])
        for j in range(2):
            H_fock += t_dimer[i, j] * (bd_ops[i] @ b_ops[j])
    H2 = BoseHubbard(jnp.asarray(t_dimer), jnp.asarray(U_dimer))

    # Pure state in Fock space
    alpha_2 = np.array([0.3 - 0.15j, -0.2 + 0.25j])
    Lam = np.array([[0.15 + 0.1j, -0.12 + 0.06j], [-0.12 + 0.06j, -0.12 + 0.08j]])
    G_disp = sum(alpha_2[i] * bd_ops[i] - np.conj(alpha_2[i]) * b_ops[i] for i in range(2))
    G_sq = 0.5 * sum(
        Lam[i, j] * (bd_ops[i] @ bd_ops[j]) - np.conj(Lam[i, j]) * (b_ops[i] @ b_ops[j])
        for i in range(2) for j in range(2)
    )
    vac = np.zeros(d1 * d1, dtype=np.complex128)
    vac[0] = 1.0
    psi = _matrix_exp_herm_or_anti(G_disp) @ (_matrix_exp_herm_or_anti(G_sq) @ vac)
    psi /= np.linalg.norm(psi)
    R_psi = [op @ psi for op in R_ops]
    Delta_fock = np.array([np.vdot(psi, R_psi[a]).real for a in range(4)])
    dR_psi = [R_psi[a] - Delta_fock[a] * psi for a in range(4)]
    Gamma_fock = np.zeros((4, 4))
    for a in range(4):
        for b in range(a, 4):
            val = np.vdot(dR_psi[a], dR_psi[b]).real
            Gamma_fock[a, b] = Gamma_fock[b, a] = val
    E_ed_pure = float(np.vdot(psi, H_fock @ psi).real)
    np.testing.assert_allclose(H2.energy(BosonGaussian(jnp.asarray(Delta_fock), jnp.asarray(Gamma_fock))), E_ed_pure, atol=1e-10)

    # Thermal state in Fock space
    Omega_2 = np.array(
        [[3.2, 0.3, 0.25, -0.15], [0.3, 3.5, -0.2, 0.3], [0.25, -0.2, 3.4, 0.2], [-0.15, 0.3, 0.2, 3.1]]
    )
    Delta_2 = np.array([0.35, -0.25, -0.15, 0.3])
    R_shift = [R_ops[a] - Delta_2[a] * np.eye(d1 * d1) for a in range(4)]
    K_fock = sum(0.25 * Omega_2[a, b] * (R_shift[a] @ R_shift[b]) for a in range(4) for b in range(4))
    K_fock = 0.5 * (K_fock + K_fock.conj().T)
    evals_K, evecs_K = np.linalg.eigh(K_fock)
    w_boltz = np.exp(-(evals_K - evals_K[0]))
    w_boltz /= np.sum(w_boltz)
    rho_fock = (evecs_K * w_boltz[None, :]) @ evecs_K.conj().T
    E_ed_th = float(np.trace(rho_fock @ H_fock).real)
    st_th = BosonGaussian(jnp.asarray(Delta_2), bosons.thermal_covariance(jnp.asarray(Omega_2)))
    np.testing.assert_allclose(H2.energy(st_th), E_ed_th, atol=1e-10)

    # 3. Bloch equilibrium solver: real-space stationarity (T=0, T=0.5 SF, T=6.0 normal)
    #    AND first-order finite-T branch free-energy comparison (catching T=2.2 wrong-branch bug!)
    for N_r, U_r, mu_r, T_r, expected_phase in [
        (6, 0.8, 0.0, 0.0, "superfluid"),
        (7, 1.2, 0.3, 0.0, "superfluid"),
        (6, 1.0, 0.0, 0.5, "superfluid"),
        (6, 1.0, 0.0, 6.0, "normal"),
    ]:
        eps_k = bh_model.dispersion_cubic((N_r,), mu=mu_r, J=1.0)
        sol = bh_model.solve_bloch(eps_k, (N_r,), U=U_r, T=T_r)
        assert sol.phase == expected_phase
        st_rs = sol.to_real_space_1d()
        H_r = BoseHubbard.ring_1d(N_r, J=1.0, U=U_r, mu=mu_r)
        np.testing.assert_allclose(H_r.energy(st_rs), sol.energy_from_dispersion(eps_k, U_r), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(bosons.entropy(st_rs.Gamma_b), sol.entropy(), rtol=1e-12, atol=1e-12)
        rt = st_rs.real_time_rhs(H_r)
        assert max(float(jnp.max(jnp.abs(rt.Delta_R))), float(jnp.max(jnp.abs(rt.Gamma_b)))) < 1e-12
        if T_r == 0.0:
            it = st_rs.imaginary_time_rhs(H_r)
            assert max(float(jnp.max(jnp.abs(it.Delta_R))), float(jnp.max(jnp.abs(it.Gamma_b)))) < 1e-12

    # First-order coexistence test: find a finite-T point where BOTH superfluid & normal branches exist,
    # and verify `solve_bloch` strictly selects the branch with LOWER free energy F = E - T S!
    eps_coex = bh_model.dispersion_cubic((16,), mu=0.0, J=1.0)
    coex_checked = False
    for T_try in [1.5, 2.0, 2.2, 2.5, 2.8, 3.0, 3.2]:
        branches = bh_model.solve_bloch_branches(eps_coex, (16,), U=1.0, T=T_try)
        if "superfluid" in branches and "normal" in branches:
            F_sf = float(branches["superfluid"].free_energy(eps_coex, 1.0, T_try))
            F_nm = float(branches["normal"].free_energy(eps_coex, 1.0, T_try))
            chosen = bh_model.solve_bloch(eps_coex, (16,), U=1.0, T=T_try)
            assert float(chosen.free_energy(eps_coex, 1.0, T_try)) == min(F_sf, F_nm)
            if F_nm < F_sf - 1e-6:
                assert chosen.phase == "normal", "Must prefer lower-F normal branch over metastable SF!"
                coex_checked = True
                break
    assert coex_checked, "Expected a finite-T coexistence point where metastable SF has higher F than normal!"

    # 4. Canonical fixed-density Bloch solver (exercises `_solve_normal_canonical_u0` via `solvers.expand_bracket`)
    for shape_c, U_c, n_c, T_c, exp_phase in [
        ((8,), 1.0, 1.0, 0.0, "superfluid"),
        ((8,), 1.0, 1.0, 5.0, "normal"),
        ((8,), 1.5, 1e-4, 2.0, "normal"),
        ((8,), 0.5, 8.0, 6.0, "superfluid"),
        ((8,), 0.5, 8.0, 40.0, "normal"),
    ]:
        st_c, mu_c = bh_model.solve_bloch_fixed_density(shape_c, U=U_c, n=n_c, T=T_c)
        assert st_c.phase == exp_phase
        np.testing.assert_allclose(float(st_c.density), n_c, rtol=1e-11, atol=1e-12)
        eps_c = bh_model.dispersion_cubic(shape_c, mu=mu_c, J=1.0)
        branches_c = bh_model.solve_bloch_branches(eps_c, shape_c, U=U_c, T=T_c)
        assert exp_phase in branches_c
        np.testing.assert_allclose(float(branches_c[exp_phase].density), n_c, rtol=1e-10, atol=1e-11)


def _verify_woodbury_ring_cases(cases, z_grid):
    """Compare O(N) 3-moment Woodbury susceptibility, Goldstone, Ward ID & secular det vs dense real space."""
    sols = {}
    for N, U, mu, T, probes in cases:
        eps_k = bh_model.dispersion_cubic((N,), mu=mu, J=1.0)
        sol = bh_model.solve_bloch(eps_k, (N,), U=U, T=T)
        sols[(N, U, mu, T)] = sol
        H_r = BoseHubbard.ring_1d(N, J=1.0, U=U, mu=mu)
        st_rs = sol.to_real_space_1d()
        lin_dense = linear_response.linearize(H_r, st_rs)
        J_map = _real_space_site_jacobians(N, st_rs, probes, J=1.0)
        r = jnp.arange(N, dtype=jnp.float64)

        for k_idx in range(N):
            lin_k = linear_response.linearize(H_r, sol, tangent=MomentumSector(k_idx), J=1.0)
            phase = jnp.exp(1j * 2.0 * jnp.pi * k_idx * r / N) / math.sqrt(N)
            for kind in probes:
                chi_wb = lin_k.susceptibility(kind, z=z_grid)
                dB_full = phase @ J_map[kind]
                dB_t = lin_dense.basis.T @ dB_full
                dA_t = jnp.conj(dB_t)
                chi_dense = lin_dense.susceptibility(dA_t, dB_t, z_grid)
                np.testing.assert_allclose(
                    chi_wb,
                    chi_dense,
                    rtol=1e-11,
                    atol=1e-11,
                    err_msg=f"N={N}, T={T}, k={k_idx}, probe={kind}",
                )

        # Verify Goldstone zero mode & U(1) Ward identity χ_nn(k=0, z) == 0 on superfluid rings:
        if sol.phase == "superfluid":
            lin_0 = linear_response.linearize(H_r, sol, tangent=MomentumSector(0))
            g_info = lin_0.goldstone_mode()
            assert float(g_info["residual"]) < 1e-12, f"Goldstone residual = {g_info['residual']}"
            chi_ward = lin_0.susceptibility("density", z=z_grid)
            assert float(jnp.max(jnp.abs(chi_ward))) < 1e-11, f"Ward violation = {chi_ward}"

            # Check secular determinant vanishes at dense collective mode frequencies (N=6, T=0, k=1):
            if N == 6 and T == 0.0:
                modes = lin_dense.modes()
                # Every nonzero frequency of k=1 must make det M_{k=1}(w) == 0 (check smallest k=1 mode!):
                lin_1 = linear_response.linearize(H_r, sol, tangent=MomentumSector(1))
                # Evaluate min singular value of M_1(w) across dense modes; at least 2 distinct k=1 modes exist!
                sv_mins = [float(jnp.min(jnp.linalg.svd(lin_1.secular_matrix(w), compute_uv=False))) for w in modes.frequencies]
                assert sum(s < 1e-9 for s in sv_mins) >= 2, f"Expected k=1 collective modes in secular det, got {sv_mins}"
    return sols


@pytest.mark.slow
def test_bose_hubbard_woodbury_pure_thermal_goldstone():
    """Golden Test #6a: Pure & thermal (T=0, 0.5 SF, 6.0 normal) 3-moment Woodbury, Ward ID & Goldstone on N=5, 6."""
    z_grid = jnp.array([0.4 + 0.15j, 1.7 + 0.2j, 4.2 + 0.25j, 7.5 + 0.3j])
    cases = [
        (5, 1.0, 0.2, 0.0, ["density", "kinetic", "x"]),
        (6, 1.0, 0.0, 0.0, ["density", "kinetic"]),
        (6, 1.0, 0.0, 0.5, ["density", "kinetic"]),  # Thermal SF (includes Landau scattering E_p - E_q!)
        (6, 1.0, 0.0, 6.0, ["density", "kinetic"]),  # Thermal normal phase
    ]
    _verify_woodbury_ring_cases(cases, z_grid)


@pytest.mark.slow
def test_bose_hubbard_woodbury_larger_rings_3d_lanczos_and_response():
    """Golden Test #6b: N=7, 8 rings, 3D 15^3 O(N) Ward ID, BdG Lanczos, flow_susceptibility & branch_derivative."""
    z_grid = jnp.array([0.4 + 0.15j, 1.7 + 0.2j, 4.2 + 0.25j, 7.5 + 0.3j])

    # 1. Odd & even rings N = 7, 8 (reusing N=7 solution for Lanczos below!)
    sols = _verify_woodbury_ring_cases(
        [
            (7, 0.9, 0.1, 0.0, ["density"]),
            (8, 1.1, 0.0, 0.0, ["density"]),
        ],
        z_grid,
    )

    # 2. 3D 15^3 = 3,375 sites O(N) Ward identity & pure/thermal Woodbury check (zero N^2 memory!)
    shape_3d = (15, 15, 15)
    eps_3d = bh_model.dispersion_cubic(shape_3d, mu=0.0, J=1.0)
    sol_3d = bh_model.solve_bloch(eps_3d, shape_3d, U=2.0, T=0.5)
    assert sol_3d.phase == "superfluid"
    lin_3d_0 = linear_response.linearize(2.0, sol_3d, tangent=MomentumSector((0, 0, 0)))
    chi_3d_ward = lin_3d_0.susceptibility("density", z=z_grid)
    assert float(jnp.max(jnp.abs(chi_3d_ward))) < 1e-11
    lin_3d_1 = linear_response.linearize(2.0, sol_3d, tangent=MomentumSector((1, 0, 0)))
    chi_3d_k1 = lin_3d_1.susceptibility("density", z=z_grid)
    assert jnp.all(jnp.isfinite(chi_3d_k1)) and float(jnp.max(jnp.abs(chi_3d_k1))) > 1e-3

    # 3. Matrix-free BdG Lanczos (`geometry.krylov.g_skew_tridiagonal`) vs exact Woodbury on N = 7, k = 1!
    sol_7 = sols[(7, 0.9, 0.1, 0.0)]
    lin_7_1 = linear_response.linearize(0.9, sol_7, tangent=MomentumSector(1))
    lanc = lin_7_1.lanczos_spectrum(probe="density", steps=20)
    w_L, W_L = lanc["frequencies"], lanc["weights"]
    chi_lanc = jnp.sum((2.0 * w_L * W_L)[None, :] / (z_grid[:, None] ** 2 - w_L[None, :] ** 2), axis=-1)
    chi_wb_7 = lin_7_1.susceptibility("density", z=z_grid)
    np.testing.assert_allclose(chi_lanc, chi_wb_7, rtol=1e-11, atol=1e-11)

    # 4. Unified `flow_susceptibility` (forced oscillator) & `branch_derivative` (explicit ∂_h m diamagnetic check!)
    def osc_rhs(x, h):
        # H = (x^2 + p^2)/4 - h x => x_dot = p, p_dot = -x + 2 h
        return jnp.array([x[1], -x[0] + 2.0 * h])

    chi_osc = linear_response.flow_susceptibility(osc_rhs, lambda x, h: x[0], jnp.zeros(2), z_grid)
    np.testing.assert_allclose(chi_osc, 2.0 / (1.0 - z_grid**2), rtol=1e-13, atol=1e-13)

    # 2-site phase-twisted bond: H(phi) = -j (e^{i phi} c_L^dag c_R + h.c.)
    # In bonding orbital angle theta, E(theta, phi) = -2 j cos(theta - phi), I = -dH/dphi = 2 j sin(theta - phi).
    # Stationary condition R(theta, phi) = dE/dtheta = 2 j sin(theta - phi) = 0 -> theta_* = phi!
    # Total derivative d<I>/dphi = (dI/dtheta)(dtheta/dphi) + dI/dphi = +2j - 2j = 0!
    j_hop = 1.7
    du, da, res, conv = linear_response.branch_derivative(
        lambda theta, phi: 2.0 * j_hop * jnp.sin(theta - phi),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(1.0),
        readouts={"current": lambda theta, phi: 2.0 * j_hop * jnp.sin(theta - phi)},
        method="dense",
    )
    assert bool(conv) and float(res) < 1e-13
    np.testing.assert_allclose(du, 1.0, atol=1e-13)
    np.testing.assert_allclose(da["current"], 0.0, atol=1e-13)
