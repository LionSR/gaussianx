"""Tests for Kraus–Cirac–Osborne Hubbard primitives: lindblad, QuartetGaussian, pairing, Gibbs, and models.kraus_hubbard."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm

from gaussianx import fock
from gaussianx.gaussian import lindblad
from gaussianx.lattice import PeriodicLattice
from gaussianx.minimizers import fermion_gibbs_fixed_point, minimize
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable import (
    gaussian_pairing,
    gaussian_pairing_per_particle,
    pair_wavefunction_momentum,
    pairing_witness,
)
from gaussianx.vqs import QuartetGaussian
import pytest


def _random_mixed_gaussian_fock(m_modes: int, seed: int):
    """Build a random mixed paired Gaussian density matrix and its exact Nambu covariance."""
    c_jax, cd_jax = fock.FermionFock(m_modes).fermion_ops()
    a_ops = [np.asarray(op, dtype=np.complex128) for op in c_jax]
    ad_ops = [np.asarray(op, dtype=np.complex128) for op in cd_jax]
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(m_modes, m_modes)) + 1j * rng.normal(size=(m_modes, m_modes))
    h_r = 0.5 * (R + R.conj().T)
    D = rng.normal(size=(m_modes, m_modes)) + 1j * rng.normal(size=(m_modes, m_modes))
    D = 0.25 * (D - D.T)
    K = np.zeros((1 << m_modes, 1 << m_modes), dtype=np.complex128)
    for i in range(m_modes):
        for j in range(m_modes):
            K += h_r[i, j] * (ad_ops[i] @ a_ops[j])
            K += 0.5 * D[i, j] * (ad_ops[i] @ ad_ops[j]) + 0.5 * D[i, j].conj() * (a_ops[j] @ a_ops[i])
    rho = np.array(expm(-jnp.asarray(K)))
    rho = rho / np.trace(rho)
    C = np.array([[np.trace(rho @ ad_ops[i] @ a_ops[j]) for j in range(m_modes)] for i in range(m_modes)])
    F = np.array([[np.trace(rho @ a_ops[i] @ a_ops[j]) for j in range(m_modes)] for i in range(m_modes)])
    Gf = jnp.asarray(np.block([[np.eye(m_modes) - C.T, F], [-F.conj(), C]]))
    return rho, Gf, a_ops, ad_ops


def test_lindblad_dissipators_match_exact_fock():
    """Verify linear, dephasing, and quadratic-jump Lindblad dissipators against exact Fock space."""
    with jax.enable_x64():
        m_modes = 4
        rho, Gf, a_ops, ad_ops = _random_mixed_gaussian_fock(m_modes, seed=13)
        rng = np.random.default_rng(14)

        def _nambu_deriv(drho):
            dC = np.array([[np.trace(drho @ ad_ops[i] @ a_ops[j]) for j in range(m_modes)] for i in range(m_modes)])
            dF = np.array([[np.trace(drho @ a_ops[i] @ a_ops[j]) for j in range(m_modes)] for i in range(m_modes)])
            return np.block([[-dC.T, dF], [-dF.conj(), dC]])

        # 1) Linear jumps
        u_c = rng.normal(size=(3, m_modes)) + 1j * rng.normal(size=(3, m_modes))
        v_cd = rng.normal(size=(3, m_modes)) + 1j * rng.normal(size=(3, m_modes))
        rates = np.array([0.3, 0.7, 1.2])
        drho_lin = np.zeros_like(rho)
        for a in range(3):
            L_op = sum(u_c[a, k] * a_ops[k] + v_cd[a, k] * ad_ops[k] for k in range(m_modes))
            drho_lin += rates[a] * (
                L_op @ rho @ L_op.conj().T
                - 0.5 * (L_op.conj().T @ L_op @ rho + rho @ L_op.conj().T @ L_op)
            )
        dG_lin = np.asarray(
            lindblad.linear_dissipator_rhs(Gf, jnp.asarray(u_c), jnp.asarray(v_cd), jnp.asarray(rates))
        )
        assert np.max(np.abs(dG_lin - _nambu_deriv(drho_lin))) < 1e-13

        # 2) Dephasing jumps j_k = n_k
        g_dep = np.array([0.2, 0.4, 0.9, 1.1])
        drho_dep = np.zeros_like(rho)
        for k in range(m_modes):
            nk = ad_ops[k] @ a_ops[k]
            drho_dep += g_dep[k] * (nk @ rho @ nk - 0.5 * (nk @ nk @ rho + rho @ nk @ nk))
        dG_dep = np.asarray(lindblad.dephasing_dissipator_rhs(Gf, jnp.asarray(g_dep)))
        assert np.max(np.abs(dG_dep - _nambu_deriv(drho_dep))) < 1e-14

        # 3) Quadratic jumps j_a = a^dag_{p_a} a_{q_a}
        p_idx = np.array([2, 3])
        q_idx = np.array([0, 1])
        q_rates = np.array([0.8, 1.3])
        drho_q = np.zeros_like(rho)
        for p, q, r in zip(p_idx, q_idx, q_rates):
            j_op = ad_ops[p] @ a_ops[q]
            drho_q += r * (
                j_op @ rho @ j_op.conj().T
                - 0.5 * (j_op.conj().T @ j_op @ rho + rho @ j_op.conj().T @ j_op)
            )
        dG_q = np.asarray(
            lindblad.quadratic_jump_dissipator_rhs(
                Gf, jnp.asarray(p_idx), jnp.asarray(q_idx), jnp.asarray(q_rates)
            )
        )
        assert np.max(np.abs(dG_q - _nambu_deriv(drho_q))) < 1e-14

        # 4) Exact Fock Gaussian density reconstruction roundtrip via `gaussianx.fock`
        rho_rec = kh.gaussian_density_matrix_fock(Gf)
        assert np.max(np.abs(rho_rec - rho)) < 1e-13


def test_1206_3102_theorem1_alpha_metric_independence():
    """Verify Theorem 1 of Kraus & Osborne (1206.3102) across alpha in {0, 0.25, 0.5}."""
    with jax.enable_x64():
        errs = kh.verify_alpha_metric_independence(L=2, alphas=(0.0, 0.25, 0.5), seed=7)
        for alpha, err in errs.items():
            assert err < 1e-13, f"alpha={alpha} mismatch: {err}"


@pytest.mark.slow
def test_quartet_gaussian_exact_fock_and_h4_limits():
    """Verify QuartetGaussian 1-body, 4-body, pair condensate, and H_4 limits against exact Fock space."""
    with jax.enable_x64():
        n_sites = 4
        m_modes = 2 * n_sites
        m_q = 2
        c_jax, cd_jax = fock.FermionFock(m_modes).fermion_ops()
        a_ops = [np.asarray(op, dtype=np.complex128) for op in c_jax]
        ad_ops = [np.asarray(op, dtype=np.complex128) for op in cd_jax]
        c_ops = [op for r in range(m_modes) for op in (ad_ops[r] + a_ops[r], -1j * (ad_ops[r] - a_ops[r]))]

        rng = np.random.default_rng(42)
        betas = rng.uniform(-0.8, 0.8, size=(m_q,))
        psi0 = np.zeros(1 << m_modes, dtype=np.complex128)
        psi0[0] = 1.0
        for n in range(m_q):
            q_op = ad_ops[4 * n] @ ad_ops[4 * n + 1] @ ad_ops[4 * n + 2] @ ad_ops[4 * n + 3]
            psi0 = np.cos(betas[n]) * psi0 + np.sin(betas[n]) * (q_op @ psi0)

        G_r = rng.normal(size=(2 * m_modes, 2 * m_modes))
        g_skew = 0.2 * (G_r - G_r.T)
        X_fock = sum(0.25 * g_skew[a, b] * (c_ops[a] @ c_ops[b]) for a in range(2 * m_modes) for b in range(2 * m_modes) if a != b)
        U_fock = np.asarray(expm(jnp.asarray(X_fock)))
        O_mat = np.asarray(expm(jnp.asarray(g_skew)))
        psi = U_fock @ psi0

        q_state = QuartetGaussian(O=jnp.asarray(O_mat), beta=jnp.asarray(betas))

        # 4-Majorana expectations
        quads = np.array([rng.choice(2 * m_modes, size=4, replace=False) for _ in range(12)], dtype=np.int32)
        vals_form = np.asarray(q_state.expect_four_majorana(jnp.asarray(quads)))
        vals_ex = np.array([
            np.real(np.vdot(psi, c_ops[q[0]] @ c_ops[q[1]] @ c_ops[q[2]] @ c_ops[q[3]] @ psi))
            for q in quads
        ])
        assert np.max(np.abs(vals_form - vals_ex)) < 1e-13

        # Passive-transformed pair condensate
        R = rng.normal(size=(m_modes, m_modes)) + 1j * rng.normal(size=(m_modes, m_modes))
        U_p = np.asarray(expm(1j * jnp.asarray(0.5 * (R + R.conj().T))))
        b_ops = [sum(U_p[k, j] * a_ops[j] for j in range(m_modes)) for k in range(m_modes)]
        bd_ops = [b.conj().T for b in b_ops]
        Delta_dag = sum(bd_ops[n_sites + x] @ bd_ops[x] for x in range(n_sites))
        P_exact = float(np.real(np.vdot(psi, Delta_dag @ Delta_dag.conj().T @ psi)))
        P_form = float(q_state.expect_pair_condensate(jnp.asarray(U_p)))
        assert abs(P_form - P_exact) < 1e-13

        # Exact H_4 control model limits (1305.4577 Eq. 12)
        q_t0 = QuartetGaussian(O=jnp.eye(2 * m_modes), beta=jnp.full((m_q,), -0.25 * jnp.pi))
        assert abs(float(q_t0.expect_quartic_h4(jnp.zeros((m_modes, m_modes)), 2.5)) - (-5.0)) < 1e-13


def test_1005_5284_homogeneous_gs_thermal_and_ramp():
    """Verify 1005.5284 ground state, thermal Gibbs free energy, and real-time ramp conservation."""
    with jax.enable_x64():
        shape = (4, 4)
        # Attractive ground & thermal vs exact Bach-Lieb-Solovej gHFT
        H_att, ec_att = kh.kraus_hubbard_hamiltonian(shape, u=-6.0, mu=0.5, pbc=True, shifted_interaction=True)
        sol_gs = kh.solve_ghft_ground_state(H_att, shape, u=-6.0, tol=1e-11, max_steps=600)
        ex_gs = kh.exact_homogeneous_ghft_2d(shape, u=-6.0, mu=0.5, beta=None)
        assert abs((float(sol_gs.value) + ec_att) - ex_gs.energy) < 1e-10
        assert abs(float(gaussian_pairing(sol_gs.x)) - ex_gs.pairing) < 1e-9
        assert float(gaussian_pairing_per_particle(sol_gs.x)) > 0.0
        assert pair_wavefunction_momentum(sol_gs.x, shape).shape == (4, 4, 4, 4)

        res_th = fermion_gibbs_fixed_point(H_att, 1.2, sol_gs.x, e_const=ec_att, tol=1e-11, max_steps=400)
        ex_th = kh.exact_homogeneous_ghft_2d(shape, u=-6.0, mu=0.5, beta=1.2)
        assert bool(res_th.converged)
        assert abs(float(res_th.objective) - ex_th.free_energy) < 1e-10

        # Repulsive half-filled AFM vs exact gHFT
        H_rep, ec_rep = kh.kraus_hubbard_hamiltonian(shape, u=6.0, mu=0.0, pbc=True, shifted_interaction=True)
        sol_af = kh.solve_ghft_ground_state(H_rep, shape, u=6.0, tol=1e-11, max_steps=600)
        ex_af = kh.exact_homogeneous_ghft_2d(shape, u=6.0, mu=0.0, beta=None)
        assert abs((float(sol_af.value) + ec_rep) - ex_af.energy) < 1e-10

        # Constant-H real-time evolution conserves energy and purity
        traj = kh.evolve_ghft_ramp(
            sol_gs.x,
            lambda _t: (H_att, jnp.asarray(ec_att, dtype=jnp.float64)),
            t_final=1.0,
            n_steps=20,
            method="rk4",
        )
        assert float(jnp.max(jnp.abs(traj.energies - traj.energies[0]))) < 1e-10
        assert bool(traj.final_state.is_pure())


def test_1005_5284_spin_axis_rotation_matches_fock_and_keeps_energy():
    """Tilting a Néel axis keeps E and C(0,0) and mixes C(y) as cos^2 zz + sin^2 xx, as exact Fock says."""
    with jax.enable_x64():
        shape = (2, 2)
        H, _ = kh.kraus_hubbard_hamiltonian(shape, u=4.0, mu=0.0, pbc=True, shifted_interaction=True)
        # Collinear half-filled Néel Slater state: two lowest orbitals of h -+ staggered field per spin.
        stag = PeriodicLattice.hypercube(shape).sublattice_signs()
        occ = [jnp.linalg.eigh(H.hopping + sign * jnp.diag(stag))[1][:, :2] for sign in (1.0, -1.0)]
        neel = kh.FermionGaussian.from_density(jax.scipy.linalg.block_diag(*(v @ v.T for v in occ)))
        c_ops, cd_ops = fock.FermionFock(8).fermion_ops()
        mag = [np.asarray(cd_ops[4 + i] @ c_ops[4 + i] - cd_ops[i] @ c_ops[i]) for i in range(4)]
        obs = {}
        for theta in (0.0, 0.7, 0.5 * np.pi):
            state = kh.rotate_spin_axis(neel, theta)
            rho = kh.gaussian_density_matrix_fock(state.Gamma_f)
            # Sites run x-major with y fastest, matching the (dx, dy) layout of C_y.
            fock_c = np.array([np.trace(rho @ mag[j] @ mag[0]).real for j in range(4)]).reshape(2, 2)
            obs[theta] = np.asarray(kh.hubbard_ghft_observables(state, shape).C_y)
            assert np.max(np.abs(obs[theta] - fock_c)) < 1e-12
            assert abs(float(H.energy(state) - H.energy(neel))) < 1e-12
        c0, c90 = obs[0.0], obs[0.5 * np.pi]
        assert abs(c0[0, 0] - c90[0, 0]) < 1e-12
        assert c0[1, 1] > 0.1 and abs(c0[1, 1] - c90[1, 1]) > 0.1
        assert np.max(np.abs(obs[0.7] - (np.cos(0.7) ** 2 * c0 + np.sin(0.7) ** 2 * c90))) < 1e-12


@pytest.mark.slow
def test_1305_4577_quartet_beats_ghft_and_breaks_unpaired_bound_on_2x2():
    """Verify unified minimizers.minimize on QuartetGaussian beats gHFT with pairing witness M > 1."""
    with jax.enable_x64():
        H22, _ = kh.kraus_hubbard_hamiltonian((2, 2), u=6.0, mu=-1.5, pbc=True, shifted_interaction=False)
        sol_g = kh.solve_ghft_ground_state(H22, (2, 2), u=6.0, tol=1e-11, max_steps=600)
        q_emb = QuartetGaussian.from_gaussian(sol_g.x)
        assert abs(float(H22.energy(q_emb)) - float(sol_g.value)) < 1e-12

        q0 = QuartetGaussian.dimer_tiling((2, 2), n_occ_dimers=2, beta=-0.35, bog_scale=0.15)
        res_q = minimize(H22, q0, solver="riemannian_bb", tol=1e-9, max_steps=300)
        assert float(res_q.objective) < float(sol_g.value) - 0.1
        assert float(jnp.max(jnp.abs(res_q.value.O.T @ res_q.value.O - jnp.eye(16)))) < 1e-12

        M_g = float(pairing_witness(sol_g.x, key=jax.random.PRNGKey(0)).M_value)
        M_q = float(pairing_witness(res_q.value, key=jax.random.PRNGKey(0)).M_value)
        assert M_g <= 1.0 + 1e-5
        assert M_q > 1.2
