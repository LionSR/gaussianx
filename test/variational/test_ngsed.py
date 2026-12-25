"""Ground states, evolution and observables of `gaussianx.models.ngsed` against Fock space and exact limits."""

from __future__ import annotations

import math
from copy import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.ed import QuSpinEDBackend, plan
from gaussianx.lattice import PeriodicLattice, open_chain_hopping, rectangular_hopping
from gaussianx.models.ngsed import (
    HubbardHolsteinNGSState,
    evolve_td_ngsed,
    exact_hubbard_holstein_ed,
    gaussian_peierls_pulse,
    ngsed_excitation_gap,
    ngsed_observables,
    ngsmps_realspace_seeds,
    peierls_test_field,
    solve_ngsed_ground,
    solve_ngsmps_realspace_ground,
)
from gaussianx.operator import DensityPhonon
from gaussianx.transformations import WeylLangFirsov
from gaussianx.vqs import BosonGaussian, EffectiveHubbardHamiltonian, SpinSectorSpace
from gaussianx.vqs.exact_sector import ExactKet, annihilation_tables


def _quspin_backend(lat: PeriodicLattice, n_up: int, n_dn: int, *, A_vec=None) -> QuSpinEDBackend:
    """Use the symmetries of the hopping at the specified vector potential."""
    pytest.importorskip("quspin")
    H = EffectiveHubbardHamiltonian.from_hopping(lat.hopping_matrix(A_vec=A_vec))
    sectors = plan(H, lattice=lat, n_particles=(n_dn, n_up))
    return QuSpinEDBackend(lat.n_sites, n_dn, n_up, sectors=sectors)


def _electrons_and_phonons(hopping, U, K, B) -> DensityPhonon:
    """Coupled Hamiltonian with the zero-point energy, for the spin orbitals of both spins."""
    repulsion = jnp.kron(jnp.array([[0, 1], [1, 0]]), U * jnp.eye(len(hopping)))
    return DensityPhonon(jnp.kron(jnp.eye(2), hopping), K, K, jnp.tile(B, (1, 2)), V=repulsion)


def test_effective_hamiltonian_is_the_average_over_the_phonons():
    """Any `WeylLangFirsov` gate and phonon covariance give the energy of the state in Fock space, with all phases."""
    rng = np.random.default_rng(3)
    hopping = jnp.array([[0.2, -0.8 + 0.5j], [-0.8 - 0.5j, -0.1]])
    K, B = jnp.array([[1.3, 0.2], [0.2, 1.1]]), jnp.asarray(rng.normal(scale=0.5, size=(2, 2)))
    weyl = WeylLangFirsov(*jnp.asarray(rng.normal(scale=0.2, size=(2, 2, 2))))
    generator = rng.normal(scale=0.1, size=(4, 4))
    sigma = np.kron([[0, 1], [-1, 0]], np.eye(2))
    squeezing = jax.scipy.linalg.expm(sigma @ (generator + generator.T))
    bosons = BosonGaussian(jnp.asarray(rng.normal(scale=0.2, size=4)), squeezing @ squeezing.T)
    psi = jnp.asarray(rng.normal(size=4) + 1j * rng.normal(size=4))
    psi = psi / jnp.linalg.norm(psi)

    H = EffectiveHubbardHamiltonian.from_weyl(
        weyl, bosons.Delta_R, bosons.Gamma_b, hopping, K, K, B, U=1.7, subtract_zpe=False
    )
    assert jnp.max(jnp.abs(H.peierls_omega)) > 0.02
    energy = fock.expect(fock.compile_operator(H, SpinSectorSpace.create(2, 1, 1), mode="matvec"), psi)

    phonons = fock.BosonFock(2, 18)
    space = fock.ProductSpace((fock.FermionFock(4, n_particles=(1, 1)), phonons))
    state = fock.apply_transformation(weyl, jnp.kron(psi, fock.state_vector(bosons, phonons)), space)
    exact = fock.expect(fock.compile_operator(_electrons_and_phonons(hopping, 1.7, K, B), space), state)
    np.testing.assert_allclose(energy, exact, atol=1e-7)


def test_exact_solver_without_the_uniform_mode_matches_the_full_fock_space():
    """The solver treats the mode q = 0 in closed form and keeps one mode of the dimer."""
    dimer, U, omega, g = PeriodicLattice.dimer(), 2.0, 1.5, 0.8
    space = fock.ProductSpace((fock.FermionFock(4, n_particles=(1, 1)), fock.BosonFock(2, 14)))
    H = _electrons_and_phonons(dimer.hopping_matrix(), U, omega * jnp.eye(2), g * jnp.eye(2))
    full, _ = fock.ground_state(fock.compile_operator(H, space, mode="matvec"))
    reduced = exact_hubbard_holstein_ed(dimer, 1, 1, U=U, omega=omega, g=g, n_ph_max=14)["E"]
    np.testing.assert_allclose(reduced, full - omega, atol=1e-9)


def test_observables_match_fock_space_on_four_sites():
    """Energy, phonon number, and dressed s, d and extended s pairs match the explicit state U_NGS |psi_e> |psi_ph>."""
    pytest.importorskip("quspin")
    rng = np.random.default_rng(2026)
    lat4 = PeriodicLattice.square(2, 2)
    space4 = SpinSectorSpace.create(4, 2, 2)
    N = 4

    # Displacements and squeezing are small enough for a truncation at 18 levels per mode (`n_cut`)
    u_q = np.array([0.14, 0.11, -0.09, 0.12], dtype=np.float64)
    v_q = np.array([-0.08, 0.10, 0.07, -0.11], dtype=np.float64)
    r_q = np.array([0.08, -0.06, 0.07, 0.09], dtype=np.float64)
    th_q = np.array([0.3, -0.5, 0.7, 0.2], dtype=np.float64)
    Gamma_q = np.zeros((N, 2, 2), dtype=np.float64)
    for q in range(N):
        c, s = math.cos(th_q[q]), math.sin(th_q[q])
        R = np.array([[c, -s], [s, c]])
        Gamma_q[q] = R @ np.diag([math.exp(2.0 * r_q[q]), math.exp(-2.0 * r_q[q])]) @ R.T
    Delta_R0 = np.array([0.12, -0.09], dtype=np.float64)
    psi_e = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    psi_e /= np.linalg.norm(psi_e)

    ket4 = ExactKet(jnp.asarray(psi_e), space4)
    backend4 = QuSpinEDBackend(ket4.space.n_sites, ket4.space.n_dn, ket4.space.n_up)
    sector_ket = backend4.sector_state(ket4.psi, ket4.space.occ_dn, ket4.space.occ_up)
    state4 = HubbardHolsteinNGSState(
        sector_ket,
        jnp.asarray(u_q),
        jnp.asarray(v_q),
        jnp.asarray(Gamma_q),
        jnp.asarray(Delta_R0),
        lat4,
        2,
        2,
    )
    U_val, om_val, g_val, t_val = 2.3, 1.7, 0.65, 1.0
    A_vec = np.array([0.27, -0.19], dtype=np.float64)
    obs = ngsed_observables(lat4, state4, backend=backend4, U=U_val, omega=om_val, g=g_val, t=t_val, A_vec=jnp.asarray(A_vec))

    # Build exact 4-mode momentum-space phonon Fock space (every q in 2x2 is self-conjugate: q = -q)
    n_cut = 18
    sp_1 = fock.BosonFock(1, n_cut)
    (a1_j,), (ad1_j,) = sp_1.boson_ops()
    (x1_j,), (p1_j,) = sp_1.quadrature_ops()
    a1, ad1 = np.asarray(a1_j), np.asarray(ad1_j)
    x1, p1 = np.asarray(x1_j), np.asarray(p1_j)
    n1 = ad1 @ a1

    # Single-mode Gaussian phonon kets |ψ_{ph, q}⟩ (note Δ_R0 enters only q = 0 with factor √N)
    kets_q = []
    for q in range(N):
        xq = math.sqrt(N) * Delta_R0[0] if q == lat4.q_idx_zero else 0.0
        pq = math.sqrt(N) * Delta_R0[1] if q == lat4.q_idx_zero else 0.0
        kets_q.append(
            np.asarray(
                fock.state_vector(
                    BosonGaussian(jnp.array([xq, pq]), jnp.asarray(Gamma_q[q])), sp_1, normalize=True
                )
            )
        )

    # Electronic eigenvalues of O_q = (1/√N) ∑_j e^{-i q·r_j} n_j (all real on 2x2)
    F_real = np.real(np.asarray(lat4.F_qr))  # (4, 4) orthogonal
    od = np.asarray(space4.occ_dn)
    ou = np.asarray(space4.occ_up)
    O_q_e = np.zeros((N, 36), dtype=np.float64)
    for q in range(N):
        O_q_e[q] = ((od @ F_real[q])[:, None] + (ou @ F_real[q])[None, :]).ravel()

    # Exact U_NGS = ∏_q exp(i (u_q p_q - v_q x_q) O_q) acting on each electronic basis state e separately
    # For each electronic configuration e the phonon state is a product over q, so every inner product factorizes.
    phi_eq = np.zeros((N, 36, n_cut), dtype=np.complex128)
    for q in range(N):
        gen_q = u_q[q] * p1 - v_q[q] * x1  # Hermitian
        values, vectors = np.linalg.eigh(gen_q)
        rotated = vectors.conj().T @ kets_q[q]
        for e in range(36):
            phi_eq[q, e] = vectors @ (np.exp(1j * O_q_e[q, e] * values) * rotated)

    # Precompute 36 x 36 exact phonon overlap matrix S[e1, e2] = ∏_q ⟨φ_{e1, q} | φ_{e2, q}⟩
    ov_q = np.einsum("qen,qfn->qef", phi_eq.conj(), phi_eq)  # (4, 36, 36)
    S_ph = np.prod(ov_q, axis=0)  # (36, 36)

    # 1. Exact energy ⟨Ψ | H_HH(A) | Ψ⟩ in Fock space:
    psi_flat = psi_e.ravel()
    # (a) Kinetic energy: ∑_{e1, e2} ψ_{e1}^* ψ_{e2} (H_kin)_{e1, e2} S_ph[e1, e2]
    t_bare = lat4.hopping_matrix(jnp.full((4,), t_val), A_vec=jnp.asarray(A_vec))
    H_kin = EffectiveHubbardHamiltonian.from_hopping(t_bare)
    H_kin_e = np.asarray(fock.to_dense(H_kin, space4))
    E_kin_fock = float(np.real(np.einsum("i,ij,ij,j->", psi_flat.conj(), H_kin_e, S_ph, psi_flat)))

    # (b) Hubbard U energy (diagonal in e, phonon overlaps = 1)
    U_e = (U_val * (od @ ou.T)).ravel()
    E_U_fock = float(np.sum(np.abs(psi_flat) ** 2 * U_e))

    # (c) Phonon energy ω ∑_q ⟨a_q† a_q⟩ and e-ph coupling g ∑_q ⟨x_q O_q⟩
    n_ph_fock = 0.0
    E_ep_fock = 0.0
    for q in range(N):
        n_q_e = np.einsum("en,nm,em->e", phi_eq[q].conj(), n1, phi_eq[q]).real
        x_q_e = np.einsum("en,nm,em->e", phi_eq[q].conj(), x1, phi_eq[q]).real
        n_ph_fock += float(np.sum(np.abs(psi_flat) ** 2 * n_q_e))
        E_ep_fock += float(g_val * np.sum(np.abs(psi_flat) ** 2 * O_q_e[q] * x_q_e))
    E_tot_fock = E_kin_fock + E_U_fock + om_val * n_ph_fock + E_ep_fock

    np.testing.assert_allclose(float(obs["E"]), E_tot_fock, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(obs["E_kin"]), E_kin_fock, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(obs["n_ph"]), n_ph_fock / N, rtol=1e-13, atol=1e-13)

    # 2. Exact Fock-space dressed s-wave pairing P^{(s)}_q and d-wave pairing P^{(d)}_k
    # For any electronic pair operator pair(d, u) = c_{d↓} c_{u↑}:
    # ⟨Ψ | c_{u1↑}† c_{d1↓}† c_{d2↓} c_{u2↑} | Ψ⟩
    # = ∑_{e1, e2} ψ_{e1}^* ψ_{e2} ⟨e1 | c_{u1↑}† c_{d1↓}† c_{d2↓} c_{u2↑} | e2⟩ S_ph[e1, e2]
    idx_dn, sgn_dn = idx_up, sgn_up = tuple(map(np.asarray, annihilation_tables(4, 2)))

    def pair_op_matrix(d_site: int, u_site: int) -> np.ndarray:
        """Return (D_m1, 36) sparse matrix representing c_{d↓} c_{u↑} on 36-dim basis."""
        D_m1_dn, D_m1_up = idx_dn.shape[1], idx_up.shape[1]
        M = np.zeros((D_m1_dn * D_m1_up, 36), dtype=np.float64)
        for a_m1 in range(D_m1_dn):
            sd = sgn_dn[d_site, a_m1]
            if sd == 0.0:
                continue
            a_src = idx_dn[d_site, a_m1]
            for b_m1 in range(D_m1_up):
                su = sgn_up[u_site, b_m1]
                if su == 0.0:
                    continue
                b_src = idx_up[u_site, b_m1]
                M[a_m1 * D_m1_up + b_m1, a_src * 6 + b_src] = sd * su
        return M

    # s-wave matrix in full Fock space
    A_s = [pair_op_matrix(i, i) for i in range(N)]
    P_s_ij_fock = np.zeros((N, N), dtype=np.complex128)
    for i in range(N):
        for j in range(N):
            op_ij = A_s[i].T @ A_s[j]  # (36, 36) matrix of Δ_i^{(s)†} Δ_j^{(s)}
            P_s_ij_fock[i, j] = np.einsum("a,ab,ab,b->", psi_flat.conj(), op_ij, S_ph, psi_flat)
    P_s_q_fock = np.asarray(lat4.real_to_momentum_corr(jnp.asarray(P_s_ij_fock)))
    np.testing.assert_allclose(np.asarray(obs["P_s_q"]), P_s_q_fock, rtol=1e-13, atol=1e-13)

    # Site-centered pairs Δ_i = ½ (b_{i,+x} + b_{i,-x} ± b_{i,+y} ± b_{i,-y}), - for d wave and + for extended s wave
    def singlet_bond_mat(s1: int, s2: int) -> np.ndarray:
        return (pair_op_matrix(s1, s2) + pair_op_matrix(s2, s1)) / math.sqrt(2.0)

    def pair_spectrum(sign: float) -> np.ndarray:
        pairs = [
            0.5 * sum(
                weight * singlet_bond_mat(i, int(ends[i, axis]))
                for axis, weight in enumerate((1.0, sign))
                for ends in (lat4.pos_neighbors, lat4.neg_neighbors)
            )
            for i in range(N)
        ]
        correlations = [
            [np.einsum("a,ab,ab,b->", psi_flat.conj(), left.T @ right, S_ph, psi_flat) for right in pairs]
            for left in pairs
        ]
        return np.asarray(lat4.real_to_momentum_corr(jnp.asarray(correlations)))

    np.testing.assert_allclose(np.asarray(obs["P_d_k"]), pair_spectrum(-1.0), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(obs["P_sstar"], pair_spectrum(1.0)[lat4.q_idx_zero], rtol=1e-13, atol=1e-13)


def test_dimer_energy_is_a_tight_upper_bound():
    """The alternating solver lowers the energy monotonically and ends about one percent above the exact value."""
    dimer = PeriodicLattice.dimer()
    ed2 = _quspin_backend(dimer, 1, 1)
    U, omega, g = 2.0, 0.5, math.sqrt(1.5 * 0.5)
    exact = exact_hubbard_holstein_ed(dimer, 1, 1, U=U, omega=omega, g=g, n_ph_max=28)["E"]
    result = solve_ngsed_ground(dimer, 1, 1, U=U, omega=omega, g=g, backend=ed2).checked()
    state = result.value
    energy = float(ngsed_observables(dimer, state, U=U, omega=omega, g=g, backend=ed2)["E"])
    assert exact - 1e-11 <= energy < exact + 0.02 * abs(exact)
    assert np.all(np.diff(result.aux["history"]) <= 1e-11)


def test_ground_state_is_stationary_in_the_phonon_parameters():
    """On 2x2 sites the energy has zero gradient in the displacements and squeezings, and the gap is positive."""
    lat4 = PeriodicLattice.square(2, 2)
    sectors4 = _quspin_backend(lat4, 2, 2)
    U4, om4 = 2.0, 2.0
    g4 = math.sqrt(1.5 * om4)
    st4 = solve_ngsed_ground(lat4, 2, 2, U=U4, omega=om4, g=g4, tol=1e-12, backend=sectors4).checked().value

    # Check exact phonon stationarity ∂E/∂λ_q == 0 and ∂E/∂(log s_q) == 0 via jax.grad
    def energy_wrt_phonons(lam_vec, log_s_vec):
        s_vec = jnp.exp(log_s_vec)
        Gq = jnp.zeros((4, 2, 2), dtype=jnp.float64)
        Gq = Gq.at[:, 0, 0].set(1.0 / s_vec).at[:, 1, 1].set(s_vec)
        st_tmp = replace(st4, u_q=lam_vec, Gamma_q=Gq)
        return ngsed_observables(lat4, st_tmp, U=U4, omega=om4, g=g4, backend=sectors4)["E"]

    gl, gs = jax.jit(jax.grad(energy_wrt_phonons, argnums=(0, 1)))(st4.u_q, jnp.log(st4.Gamma_q[:, 1, 1]))
    np.testing.assert_allclose(np.asarray(gl), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(gs), 0.0, atol=1e-7)

    gap = ngsed_excitation_gap(lat4, st4, U=U4, omega=om4, g=g4, backend=sectors4)
    assert 0.0 < gap < math.inf


def test_antiadiabatic_particle_hole_duality():
    """For omega -> infinity phonons only shift U by 2 lambda, so U = 2 lambda +- delta exchange spin and charge."""
    lat4, omega, lam, delta = PeriodicLattice.square(2, 2), 500.0, 2.0, 0.5
    g = math.sqrt(lam * omega)
    backend = _quspin_backend(lat4, 2, 2)
    S_pi, N_pi = [], []
    for U in (2.0 * lam + delta, 2.0 * lam - delta):
        state = solve_ngsed_ground(lat4, 2, 2, U=U, omega=omega, g=g, backend=backend).checked().value
        obs = ngsed_observables(lat4, state, U=U, omega=omega, g=g, backend=backend)
        S_pi.append(obs["S_pi"])
        N_pi.append(obs["N_pi"])
    assert S_pi[0] > 1.5 * N_pi[0]
    np.testing.assert_allclose(S_pi, N_pi[::-1], rtol=2e-3)


def test_quench_from_zero_displacement_conserves_energy():
    """Switching on the coupling from u_q = v_q = 0, a pole of polar coordinates, conserves energy and purity."""
    lat4 = PeriodicLattice.square(2, 2)
    ed4 = _quspin_backend(lat4, 2, 2)
    U_val, om_val, g_val = 4.0, 2.0, 1.2
    # Start from pure Hubbard ground state (u_q = 0, v_q = 0 for q ≠ 0) and quench on g = 1.2
    st_hub = solve_ngsed_ground(lat4, 2, 2, U=U_val, omega=om_val, g=0.0, backend=ed4).checked().value

    def obs_fn(t_val, st):
        o = ngsed_observables(lat4, st, U=U_val, omega=om_val, g=g_val, backend=ed4)
        dets = st.Gamma_q[:, 0, 0] * st.Gamma_q[:, 1, 1] - st.Gamma_q[:, 0, 1] ** 2
        return o["E"], jnp.max(jnp.abs(dets - 1.0)), jnp.linalg.norm(st.matter_state.psi)

    final_st, times, traj = evolve_td_ngsed(
        lat4, st_hub, backend=ed4, U=U_val, omega=om_val, g=g_val, A_fn=None, dt=0.005, n_steps=100, observe=obs_fn, stride=10
    )
    E_traj, det_err, nrm_traj = [np.asarray(x) for x in traj]
    assert np.all(np.isfinite(E_traj))
    assert float(np.max(np.abs(E_traj - E_traj[0]))) < 1e-9
    assert float(np.max(det_err)) < 1e-13
    np.testing.assert_allclose(nrm_traj, 1.0, atol=1e-13)
    # Confirm nontrivial quench dynamics actually happened (u_q grew away from 0)
    assert float(np.max(np.abs(final_st.u_q[1:]))) > 1e-2


def test_driven_run_requires_a_sector_preserved_by_the_field():
    """The field vanishes initially but breaks inversion on the four-site ring at later times."""
    lat = PeriodicLattice.chain(4)
    params = dict(U=4.0, omega=2.0, g=0.0)

    def field(t):
        return jnp.array([jnp.sin(10.0 * t)])

    static = _quspin_backend(lat, 2, 2)
    state = solve_ngsed_ground(lat, 2, 2, backend=static, **params).checked().value
    assert (0, 3, 2, 1) in dict(state.matter_state.sector.blocks)  # j -> -j mod 4
    with pytest.raises(ValueError, match="uses a symmetry that the hopping lacks"):
        evolve_td_ngsed(lat, state, backend=static, A_fn=field, n_steps=2, **params)

    driven = _quspin_backend(lat, 2, 2, A_vec=peierls_test_field(lat))
    initial = solve_ngsed_ground(lat, 2, 2, backend=driven, **params).checked().value
    final, _, _ = evolve_td_ngsed(lat, initial, backend=driven, A_fn=field, n_steps=2, **params)
    np.testing.assert_allclose(np.linalg.norm(final.matter_state.psi), 1.0, atol=1e-12, rtol=0)
    assert abs(np.vdot(initial.matter_state.psi, final.matter_state.psi)) < 1 - 1e-6


def test_driven_dimer_matches_fock_space():
    """Under a Peierls pulse the dimer is exact without phonons and close to exact at moderate coupling."""
    dimer = PeriodicLattice.dimer()
    # Exchanging the sites conjugates the Peierls phase on the single bond.
    with pytest.warns(UserWarning, match="1 of 2 translations"):
        backend = _quspin_backend(dimer, 1, 1, A_vec=peierls_test_field(dimer))
    A_fn = gaussian_peierls_pulse(A0=0.4, Omega=5.0, sigma=1.5, t0=2.5, pol=(1.0,))
    time = dict(A_fn=A_fn, dt=0.01, n_steps=400, stride=20)

    def errors(n_ph_max, **model):
        """Largest errors of the spin and pair correlations during the pulse."""
        state = solve_ngsed_ground(dimer, 1, 1, **model, backend=backend).checked().value

        def observe(t, state):
            values = ngsed_observables(dimer, state, **model, A_vec=A_fn(t), backend=backend)
            return values["S_pi"], values["P_s"]

        samples = evolve_td_ngsed(dimer, state, **model, **time, observe=observe, backend=backend)[2]
        exact = exact_hubbard_holstein_ed(dimer, 1, 1, **model, **time, n_ph_max=n_ph_max)["traj"]
        exact = np.array([(row["S_pi"], row["P_s"]) for row in exact])
        return np.max(np.abs(np.transpose(samples) - exact), axis=0)

    assert max(errors(2, U=4.0, omega=5.0, g=0.0)) < 1e-7
    # `2101.03495`, Fig. 5: the spin correlation is about 1.9, the pair correlation between 0.035 and 0.071.
    spin, pair = errors(16, U=8.0, omega=5.0, g=1.0)
    assert spin < 0.015 and pair < 0.007


def test_evolution_stepped_from_python_has_fourth_order():
    """A backend without `sector_matrices` reaches the compiled evolution of a driven dimer as dt^4."""

    class Stepped(QuSpinEDBackend):
        @property
        def sector_matrices(self):
            raise AttributeError("sector_matrices")

    dimer, coupling = PeriodicLattice.dimer(), dict(U=4.0, omega=2.0, g=1.2)
    with pytest.warns(UserWarning, match="1 of 2 translations"):
        compiled = _quspin_backend(dimer, 1, 1, A_vec=peierls_test_field(dimer))
    pulse = gaussian_peierls_pulse(A0=0.4, Omega=5.0, sigma=0.5, t0=0.2, pol=(1.0,))

    def evolve(backend, n_steps):
        start = solve_ngsed_ground(dimer, 1, 1, U=4.0, omega=2.0, g=0.5, backend=backend).checked().value
        final, times, energies = evolve_td_ngsed(
            dimer, start, backend=backend, A_fn=pulse, dt=0.4 / n_steps, n_steps=n_steps, stride=n_steps // 4,
            observe=lambda t, state: ngsed_observables(dimer, state, backend=backend, A_vec=pulse(t), **coupling)["E"],
            **coupling,
        )
        np.testing.assert_allclose(times, [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-14)
        return np.concatenate([energies, final.u_q, final.v_q, final.Gamma_q.ravel(), final.Delta_R0])

    reference = evolve(compiled, 160)
    coarse, fine = (np.max(np.abs(evolve(Stepped(2, 1, 1), n) - reference)) for n in (8, 16))
    assert fine < 5e-6 and coarse > 12.0 * fine


def test_starts_of_the_momentum_space_solver():
    """The lowest solution on a ring can have different displacements at every momentum or strongly squeezed phonons."""
    pytest.importorskip("quspin")
    lat, backend = PeriodicLattice.chain(6), QuSpinEDBackend(6, 3, 3)
    # Starts with equal fractions and without squeezing end in other solutions.
    for U, omega, lam, fractions in ((7.0, 0.5, 4.0, (0.05, 0.5, 0.95)), (0.0, 0.1, 2.0, (0.5, 0.95))):
        solve = partial(solve_ngsed_ground, lat, 3, 3, U=U, omega=omega, g=(lam * omega) ** 0.5, backend=backend)
        lowest = solve().checked().objective
        for fraction in fractions:
            assert solve(init_lam_frac=fraction).checked().objective > lowest + 0.3


def test_symmetric_sectors_find_the_lower_of_two_symmetric_solutions():
    """The phonons couple more strongly either at (π, 0) and (0, π) or, with lower energy, at (±π/2, ±π/2)."""
    lat = PeriodicLattice.tilted_8()
    solve = partial(solve_ngsed_ground, lat, 3, 3, U=8.0, omega=5.0, g=1.0)
    symmetric, free = (
        solve(backend=_quspin_backend(lat, 3, 3, A_vec=A_vec)).checked().objective
        for A_vec in (None, peierls_test_field(lat))
    )
    np.testing.assert_allclose(symmetric, free, rtol=1e-9)


def test_momentum_space_solution_keeps_the_symmetries_of_the_sectors():
    """The phonons distort a plaquette with three electrons (Jahn–Teller), unless the sectors use its symmetry."""
    lat = PeriodicLattice.square(2, 2)
    distorted, symmetric = (
        solve_ngsed_ground(
            lat, 2, 1, U=4.0, omega=0.5, g=2.0**0.5, backend=_quspin_backend(lat, 2, 1, A_vec=A_vec)
        ).checked()
        for A_vec in (peierls_test_field(lat), None)
    )
    assert distorted.objective < symmetric.objective - 0.3
    x, y = (lat.momentum_index(np.array(q)) for q in ((np.pi, 0.0), (0.0, np.pi)))
    assert abs(distorted.value.u_q[x] - distorted.value.u_q[y]) > 1.0
    np.testing.assert_allclose(symmetric.value.u_q[x], symmetric.value.u_q[y], rtol=1e-9)


@pytest.mark.parametrize(
    "start, n_sites, pbc, U, omega, lam, reach",
    [
        ("strong", 6, True, 4.0, 0.3, 2.0, 0),
        ("strong, not squeezed", 4, False, 8.0, 0.12, 2.0, 1),
        ("one side", 4, True, 0.0, 1.0, 1.0, 1),
        ("cdw", 4, False, 0.0, 0.12, 2.0, 0),
    ],
)
def test_each_real_space_start_is_needed(start, n_sites, pbc, U, omega, lam, reach):
    """Four electrons on a small ring or chain, where only one of the starts leads to the lowest energy.

    The phonons couple to the sites up to the distance `reach`.
    """
    pytest.importorskip("quspin")
    distance = np.abs(np.subtract.outer(np.arange(n_sites), np.arange(n_sites)))
    if pbc:
        distance = np.minimum(distance, n_sites - distance)
    coupling = jnp.asarray(np.where(distance <= reach, np.sqrt(lam * omega / (1.0 + distance**2)), 0.0))
    hopping = rectangular_hopping((n_sites,), pbc=pbc)
    solve = partial(solve_ngsmps_realspace_ground, hopping, U, coupling, omega, QuSpinEDBackend(n_sites, 2, 2))
    starts = ngsmps_realspace_seeds(hopping, coupling, omega, 4 / n_sites)
    energies = {name: solve(**options).checked().objective for name, options in starts.items()}
    lowest = energies.pop(start)
    assert min(energies.values()) > lowest + 0.1
    np.testing.assert_allclose(solve().objective, lowest, rtol=1e-9)


def test_real_space_starts_break_the_symmetry_of_the_lattice():
    """The phonons trap the hole of a doped ring on one site, which no start with equal sites finds."""
    pytest.importorskip("quspin")
    solve = partial(
        solve_ngsmps_realspace_ground, rectangular_hopping((4,), pbc=True), 8.0, 2.0, 1.0, QuSpinEDBackend(4, 1, 2)
    )
    best = solve().checked().value
    np.testing.assert_allclose(np.sort(best.moments.density), [0.05, 0.98, 0.98, 0.99], atol=0.01)
    for scale in (0.05, 0.5, 0.95):
        assert solve(init_W_x=scale * 2.0 * jnp.eye(4)).checked().objective > best.energy + 0.1


def test_real_space_ground_state_solves_its_fixed_point_equations():
    r"""With a coupling of finite range the phonon parameters are stationary, and `2607.08176`, Eq. (9) holds.

    With the softening $\kappa = 2 \sum_{ij} \Lambda_{ij} \Lambda_{ij}^T \tilde t_{ij} \rho_{ij}$ and
    $\Lambda_{ij} = W_{\cdot i} - W_{\cdot j}$, the equation reads $\Gamma_{pp} (\omega - \kappa) \Gamma_{pp} = \omega$.
    Here $\tilde t$ is the dressed hopping and $\rho$ the one-body density matrix summed over the spins.
    """
    pytest.importorskip("quspin")
    L, U, omega = 4, 2.0, 1.0
    distance = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    B = jnp.asarray(np.where(distance <= 2, 0.65 / np.sqrt(1.0 + distance**2), 0.0))
    hopping, K = open_chain_hopping(L), omega * jnp.eye(L)
    backend = QuSpinEDBackend(L, 2, 2)
    state = solve_ngsmps_realspace_ground(hopping, U, B, omega, backend, squeezing="full").checked().value

    def energy(W_x, Delta_x, squeezing):
        squeezed = squeezing @ G_xx @ squeezing.T
        H = EffectiveHubbardHamiltonian.from_weyl(
            WeylLangFirsov(W_x, jnp.zeros_like(W_x)), jnp.append(Delta_x, jnp.zeros(L)),
            jax.scipy.linalg.block_diag(squeezed, jnp.linalg.inv(squeezed)), hopping, K, K, B, U=U,
        )
        return replace(H, peierls_omega=None).expect_from_moments(state.moments)

    W, G_xx, G_pp = state.weyl.W_x, state.bosons.Gamma_b[:L, :L], state.bosons.Gamma_b[L:, L:]
    point = W, state.bosons.Delta_R[:L], jnp.eye(L)
    np.testing.assert_allclose(energy(*point), state.energy, atol=1e-12)
    for gradient in jax.grad(energy, argnums=(0, 1, 2))(*point):
        np.testing.assert_allclose(gradient, 0.0, atol=1e-7)

    dressed = hopping * state.weyl.hopping_dressing(state.bosons.Delta_R, state.bosons.Gamma_b)
    steps = W[:, :, None] - W[:, None, :]
    softening = 2.0 * jnp.einsum("aij,bij,ij->ab", steps, steps, jnp.real(dressed * state.moments.one_rdm))
    assert jnp.max(jnp.abs(softening)) > 0.05
    np.testing.assert_allclose(G_pp @ (K - softening) @ G_pp, K, atol=1e-7)


def test_spinless_fermions_are_a_sector_of_one_spin():
    """Two spinless fermions on an open chain of four sites lie less than 0.1 percent above the exact energy."""
    pytest.importorskip("quspin")
    hopping, omega, g, backend = open_chain_hopping(4), 1.5, math.sqrt(0.75), QuSpinEDBackend(4, 2, 0)
    energy = solve_ngsmps_realspace_ground(hopping, 0.0, g, omega, backend, squeezing="full").checked().objective
    H = DensityPhonon(hopping, omega * jnp.eye(4), omega * jnp.eye(4), g * jnp.eye(4), constant=-2.0 * omega)
    space = fock.ProductSpace((fock.FermionFock(4, n_particles=2), fock.BosonFock(4, 8)))
    exact, _ = fock.ground_state(fock.compile_operator(H, space, mode="matvec"), dense_threshold=0, tol=1e-9)
    assert 0.0 < energy - exact < 1e-3 * abs(exact)


def test_coupling_that_depends_on_the_momentum():
    """A coupling per momentum contains the Holstein coupling, bounds the exact energy and conserves it in time."""
    lat, U, omega = PeriodicLattice.square(2, 2), 2.0, 1.5
    backend = _quspin_backend(lat, 2, 2)

    def ground(g):
        state = solve_ngsed_ground(lat, 2, 2, U=U, omega=omega, g=g, tol=1e-10, backend=backend).checked().value
        return state, ngsed_observables(lat, state, U=U, omega=omega, g=g, backend=backend)["E"]

    np.testing.assert_allclose(ground(jnp.full(4, 0.75))[1], ground(0.75)[1], rtol=1e-11)

    g_q = jnp.full(4, 0.6).at[lat.q_idx_zero].set(0.35).at[lat.q_idx_pi].set(1.05)
    state, energy = ground(g_q)
    exact = exact_hubbard_holstein_ed(lat, 2, 2, U=U, omega=omega, g=g_q, n_ph_max=6)["E"]
    assert exact < energy < exact + 2e-3
    quenched = dict(U=U, omega=omega, g=0.8 * g_q, backend=backend)
    observe = lambda _, state: ngsed_observables(lat, state, **quenched)["E"]
    energies = evolve_td_ngsed(lat, state, dt=0.02, n_steps=10, observe=observe, **quenched)[2]
    np.testing.assert_allclose(energies, energies[0], rtol=1e-7)
