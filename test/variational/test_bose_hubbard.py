"""Bose-Hubbard mean-field energies, Bloch solutions, and their linear response."""

import math
import numpy as np
import jax
import jax.numpy as jnp

from gaussianx.gaussian import bosons, wick
from gaussianx.lattice import Lattice
from gaussianx.models import bose_hubbard as bh_model
from gaussianx.observable import low_rank, response, tangent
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


def test_energy_and_fields_match_wick_recursion():
    """The energy equals the general Wick recursion, and the fields equal its gradient, for pure and thermal states."""
    rng = np.random.default_rng(5)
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


def test_energy_matches_fock_space_on_two_sites():
    """The energies of displaced squeezed states, pure and thermal, match truncated Fock space."""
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


@pytest.mark.parametrize("T_r, expected_phase", [(0.0, "superfluid"), (0.5, "superfluid"), (6.0, "normal")])
def test_bloch_solution_is_stationary_in_real_space(T_r, expected_phase):
    """The Bloch solution has the right phase, energy, and entropy, and it does not evolve in real time."""
    N_r, U_r, mu_r = 6, 1.0, 0.1
    eps_k = bh_model.dispersion_cubic((N_r,), mu=mu_r, J=1.0)
    sol = bh_model.solve_bloch(eps_k, (N_r,), U=U_r, T=T_r)
    assert sol.phase == expected_phase
    st_rs = sol.to_real_space_1d()
    H_r = BoseHubbard.ring_1d(N_r, J=1.0, U=U_r, mu=mu_r)
    np.testing.assert_allclose(H_r.energy(st_rs), sol.energy_from_dispersion(eps_k, U_r), rtol=1e-12)
    np.testing.assert_allclose(bosons.entropy(st_rs.Gamma_b), sol.entropy(), rtol=1e-12, atol=1e-12)
    rt = st_rs.real_time_rhs(H_r)
    assert max(float(jnp.max(jnp.abs(rt.Delta_R))), float(jnp.max(jnp.abs(rt.Gamma_b)))) < 1e-12
    if T_r == 0.0:
        it = st_rs.imaginary_time_rhs(H_r)
        assert max(float(jnp.max(jnp.abs(it.Delta_R))), float(jnp.max(jnp.abs(it.Gamma_b)))) < 1e-12


def test_bloch_expectation_on_an_open_chain():
    # A homogeneous state can probe an inhomogeneous Hamiltonian.
    shape = (6,)
    eps = bh_model.dispersion_cubic(shape, mu=0.1)
    state = bh_model.solve_bloch(eps, shape, U=1.0, T=0.5)
    chain = Lattice.from_unit_cell([[1.0]], (3,), basis=[[0.0], [0.5]], pbc=False)
    H = BoseHubbard.from_lattice(
        chain, t=0.7, U=(0.6, 1.2), mu=(0.1, -0.2), A_vec=[0.35]
    )
    np.testing.assert_allclose(
        state.expect(H), state.to_real_space_1d().expect(H), rtol=1e-13
    )


def test_bloch_solver_selects_the_lower_free_energy():
    """Where superfluid and normal solutions coexist, the solver returns the one with the lower free energy."""
    shape, U = (16,), 1.0
    eps_k = bh_model.dispersion_cubic(shape, mu=0.0, J=1.0)
    for T, stable in ((2.0, "superfluid"), (2.5, "normal")):
        branches = bh_model.solve_bloch_branches(eps_k, shape, U=U, T=T)
        assert set(branches) == {"superfluid", "normal"}
        assert min(branches, key=lambda phase: branches[phase].free_energy(eps_k, U, T)) == stable
        assert bh_model.solve_bloch(eps_k, shape, U=U, T=T).phase == stable


@pytest.mark.parametrize(
    "U, n, T, phase",
    [(1.0, 1.0, 0.0, "superfluid"), (1.0, 1.0, 5.0, "normal"), (1.5, 1e-4, 2.0, "normal"), (0.5, 8.0, 6.0, "superfluid")],
)
def test_bloch_solver_at_fixed_density(U, n, T, phase):
    """The canonical solver finds the chemical potential at which the grand-canonical solution has density n."""
    state, mu = bh_model.solve_bloch_fixed_density((8,), U=U, n=n, T=T)
    branches = bh_model.solve_bloch_branches(bh_model.dispersion_cubic((8,), mu=mu, J=1.0), (8,), U=U, T=T)
    assert state.phase == phase
    np.testing.assert_allclose([state.density, branches[phase].density], n, rtol=1e-9)


Z_GRID = jnp.array([0.4 + 0.15j, 1.7 + 0.2j, 4.2 + 0.25j, 7.5 + 0.3j])


@pytest.mark.parametrize("T", [0.0, 0.5, 6.0])
def test_momentum_response_matches_the_dense_linearization(T):
    """The O(N) susceptibility at each momentum equals the dense one; superfluids obey the Ward identity.

    The temperatures cover a pure superfluid, a thermal superfluid with Landau damping, and the normal phase.
    """
    N, U, mu = 5, 1.0, 0.1
    probes = ["density", "x"] if T == 6.0 else ["density", "kinetic"]
    solution = bh_model.solve_bloch(bh_model.dispersion_cubic((N,), mu=mu, J=1.0), (N,), U=U, T=T)
    H = BoseHubbard.ring_1d(N, J=1.0, U=U, mu=mu)
    real_space = solution.to_real_space_1d()
    dense = response.linearize(H, real_space)
    jacobians = _real_space_site_jacobians(N, real_space, probes, J=1.0)
    dense_susceptibility = jax.jit(lambda covector: dense.susceptibility(jnp.conj(covector), covector, Z_GRID))
    for k in range(N):
        sector = response.linearize(H, solution, tangent=MomentumSector(k), J=1.0)
        phase = jnp.exp(2j * jnp.pi * k * jnp.arange(N) / N) / math.sqrt(N)
        for kind in probes:
            chi = sector.susceptibility(kind, z=Z_GRID)
            expected = dense_susceptibility(dense.basis.T @ (phase @ jacobians[kind]))
            np.testing.assert_allclose(chi, expected, atol=1e-11, err_msg=f"{kind} {k}")
            if k == 0 and kind == "density" and solution.phase == "superfluid":
                np.testing.assert_allclose(chi, 0.0, atol=1e-11)


def test_goldstone_mode_and_collective_frequencies():
    """The uniform sector of a superfluid has a zero mode; a secular matrix is singular at its collective frequencies."""
    N, U = 5, 1.0
    solution = bh_model.solve_bloch(bh_model.dispersion_cubic((N,), mu=0.1, J=1.0), (N,), U=U, T=0.0)
    uniform, finite = (response.linearize(U, solution, tangent=MomentumSector(k)) for k in (0, 1))
    assert uniform.goldstone_mode()["residual"] < 1e-12

    H = BoseHubbard.ring_1d(N, J=1.0, U=U, mu=0.1)
    frequencies = response.linearize(H, solution.to_real_space_1d()).modes().frequencies
    smallest = jax.vmap(lambda w: jnp.linalg.svd(finite.secular_matrix(w), compute_uv=False)[-1])(frequencies)
    assert 2 <= jnp.sum(smallest < 1e-9) < len(frequencies)


def test_lanczos_spectrum_reproduces_the_susceptibility():
    """Lanczos frequencies and weights of the density probe sum to the momentum-space susceptibility."""
    N, U = 5, 0.9
    solution = bh_model.solve_bloch(bh_model.dispersion_cubic((N,), mu=0.1, J=1.0), (N,), U=U, T=0.0)
    sector = response.linearize(U, solution, tangent=MomentumSector(1))
    spectrum = sector.lanczos_spectrum(probe="density", steps=20)
    w, weight = spectrum["frequencies"], spectrum["weights"]
    chi = jnp.sum(2.0 * w * weight / (Z_GRID[:, None] ** 2 - w**2), axis=-1)
    np.testing.assert_allclose(chi, sector.susceptibility("density", z=Z_GRID), atol=1e-11)


def test_ward_identity_in_three_dimensions():
    """The uniform density response of a thermal superfluid vanishes on a 5^3 lattice, unlike that at finite momentum."""
    shape = (5, 5, 5)
    solution = bh_model.solve_bloch(bh_model.dispersion_cubic(shape, mu=0.0, J=1.0), shape, U=2.0, T=0.5)
    assert solution.phase == "superfluid"
    uniform, finite = (
        response.linearize(2.0, solution, tangent=MomentumSector(k)).susceptibility("density", z=Z_GRID)
        for k in ((0, 0, 0), (1, 0, 0))
    )
    np.testing.assert_allclose(uniform, 0.0, atol=1e-11)
    assert jnp.max(jnp.abs(finite)) > 1e-3


def test_flow_susceptibility_of_a_forced_oscillator():
    """H = (x^2 + p^2) / 4 - h x gives the response 2 / (1 - z^2)."""
    chi = response.flow_susceptibility(
        lambda x, h: jnp.array([x[1], -x[0] + 2.0 * h]), lambda x, h: x[0], jnp.zeros(2), Z_GRID
    )
    np.testing.assert_allclose(chi, 2.0 / (1.0 - Z_GRID**2), atol=1e-13)


def test_branch_derivative_includes_the_explicit_part():
    """A phase-twisted bond follows its twist, so paramagnetic and diamagnetic currents cancel along the branch."""
    current = lambda theta, phi: 3.4 * jnp.sin(theta - phi)  # noqa: E731
    du, readouts, residual, converged = response.branch_derivative(
        current, jnp.array(0.0), jnp.array(0.0), jnp.array(1.0), readouts={"current": current}, method="dense"
    )
    assert converged and residual < 1e-13
    np.testing.assert_allclose([du, readouts["current"]], [1.0, 0.0], atol=1e-13)


@pytest.mark.parametrize("N, k, t_max", [(41, 6, 60.0), (101, 15, 300.0)])
def test_survival_probability_matches_the_dense_propagator(N, k, t_max):
    """The Krylov survival probability equals the dense matrix exponential, in one shot (N = 41) and in substeps (N = 101)."""
    from scipy.linalg import expm

    U = 0.05
    solution = bh_model.solve_bloch(bh_model.dispersion_cubic((N,), mu=0.0, J=1.0), (N,), U=U, T=0.0)
    times = np.linspace(0.0, t_max, 13)
    survival = low_rank.bh_beliaev_survival(solution, U, k, times)

    K_op, _, _, h_op, s_p, _, k_flat = low_rank._pure_tangent_ops(solution, U, (k,))
    basis = jnp.eye(2 + 2 * N, dtype=solution.u_k.dtype)
    K, h = (np.asarray(jax.vmap(op)(basis)).T for op in (K_op, h_op))
    s_k = float(s_p[k_flat])
    start = np.zeros(2 + 2 * N, dtype=complex)
    start[0], start[1] = s_k, -1j / s_k
    overlaps = np.array([start.conj() @ h @ expm(K * t) @ start for t in times])
    dense = np.abs(overlaps / overlaps[0]) ** 2

    assert 0.05 < float(np.min(dense)) < 0.95
    np.testing.assert_allclose(survival, dense, atol=1e-10)
