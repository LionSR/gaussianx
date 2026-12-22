"""Tests for Kraus–Cirac–Osborne Hubbard primitives: lindblad, QuartetGaussian, pairing, Gibbs, and models.kraus_hubbard."""

from __future__ import annotations

import functools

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
from gaussianx.vqs import FermionGaussian, QuartetGaussian


def test_pairing_normalizations():
    """Both orders contribute to the anomalous norm of a single pair."""
    with jax.enable_x64():
        for p in (0.25, 0.5, 0.75):
            amplitude = np.sqrt(p * (1 - p))
            state = FermionGaussian.from_spin_block(
                jnp.array([[1 - p, amplitude], [amplitude, p]])
            )
            np.testing.assert_allclose(gaussian_pairing(state), 2 * p * (1 - p), atol=1e-14)
            np.testing.assert_allclose(gaussian_pairing_per_particle(state), 2 * (1 - p), atol=1e-14)
            np.testing.assert_allclose(gaussian_pairing_per_particle(state) / 2, 1 - p, atol=1e-14)
        vacuum = FermionGaussian.vacuum(2)
        assert gaussian_pairing_per_particle(vacuum) == 0
        assert gaussian_pairing(vacuum) == 0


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
        rho_rec = fock.density_matrix(FermionGaussian(Gf), fock.FermionFock(Gf.shape[-1] // 2))
        np.testing.assert_allclose(rho_rec, rho, atol=1e-13)


def test_1206_3102_theorem1_alpha_metric_independence():
    """Theorem 1 of Kraus & Osborne (1206.3102): the alpha-metric projection equals Gaussification.

    The tangent vectors come from differentiating the Gaussian density matrix, so the check
    fails outside the theorem's premise; the quartic control asserts that it does.
    """
    with jax.enable_x64():
        errs = kh.verify_alpha_metric_independence(L=2, alphas=(0.0, 0.25, 0.5), seed=7)
        for alpha, err in errs.items():
            assert err < 1e-11, f"alpha={alpha} mismatch: {err}"
        control = kh.verify_alpha_metric_independence(L=2, alphas=(0.0, 0.25, 0.5), seed=7, non_gaussian=0.5)
        for alpha, err in control.items():
            assert err > 1e-2, f"alpha={alpha}: non-Gaussian control passed ({err})"
        assert control[0.0] > 2.0 * control[0.5], "control residual should depend on alpha"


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

        weights = rng.normal(size=m_modes)
        number_psi = sum(weights[i] * (ad_ops[i] @ (a_ops[i] @ psi)) for i in range(m_modes))
        var_exact = np.vdot(number_psi, number_psi).real - abs(np.vdot(psi, number_psi))**2
        np.testing.assert_allclose(q_state.number_variance(weights), var_exact, atol=1e-13)
        pair_vectors = np.stack([b_ops[i] @ (b_ops[i+n_sites] @ psi) for i in range(n_sites)])
        pair_matrix = q_state.pair_density_matrix(jnp.asarray(U_p))
        np.testing.assert_allclose(pair_matrix, pair_vectors.conj() @ pair_vectors.T, atol=1e-13)
        np.testing.assert_allclose(pair_matrix.sum(), P_form, atol=1e-13)

        # Exact H_4 control model limits (1305.4577v2 Eq. 76)
        q_t0 = QuartetGaussian(O=jnp.eye(2 * m_modes), beta=jnp.full((m_q,), -0.25 * jnp.pi))
        np.testing.assert_allclose(q_t0.number_variance(), 4 * m_q, atol=1e-13)
        assert abs(float(q_t0.expect_quartic_h4(jnp.zeros((m_modes, m_modes)), 2.5)) - (-5.0)) < 1e-13


def test_1005_5284_homogeneous_gs_thermal_and_ramp():
    """Verify 1005.5284 ground state, thermal Gibbs free energy, and real-time ramp conservation."""
    with jax.enable_x64():
        shape = (4, 4)
        # Attractive ground & thermal vs exact Bach-Lieb-Solovej gHFT
        H_att, ec_att = kh.kraus_hubbard_hamiltonian(shape, u=-6.0, mu=0.5, pbc=True, shifted_interaction=True)
        sol_gs = kh.solve_ghft_ground_state(H_att, shape, u=-6.0, tol=1e-11, max_steps=600)
        ex_gs = kh.exact_homogeneous_ghft_2d(shape, u=-6.0, mu=0.5, beta=None)
        assert abs((float(sol_gs.objective) + ec_att) - ex_gs.energy) < 1e-10
        assert abs(float(gaussian_pairing(sol_gs.value)) - ex_gs.pairing) < 1e-9
        assert float(gaussian_pairing_per_particle(sol_gs.value)) > 0.0
        assert pair_wavefunction_momentum(sol_gs.value, shape).shape == (4, 4, 4, 4)

        res_th = fermion_gibbs_fixed_point(H_att, 1.2, sol_gs.value, e_const=ec_att, tol=1e-11, max_steps=400)
        ex_th = kh.exact_homogeneous_ghft_2d(shape, u=-6.0, mu=0.5, beta=1.2)
        assert bool(res_th.converged)
        assert abs(float(res_th.objective) - ex_th.free_energy) < 1e-10

        # Repulsive half-filled AFM vs exact gHFT
        H_rep, ec_rep = kh.kraus_hubbard_hamiltonian(shape, u=6.0, mu=0.0, pbc=True, shifted_interaction=True)
        sol_af = kh.solve_ghft_ground_state(H_rep, shape, u=6.0, tol=1e-11, max_steps=600)
        ex_af = kh.exact_homogeneous_ghft_2d(shape, u=6.0, mu=0.0, beta=None)
        assert abs((float(sol_af.objective) + ec_rep) - ex_af.energy) < 1e-10

        # Constant-H real-time evolution conserves energy and purity
        traj = kh.evolve_ghft_ramp(
            sol_gs.value,
            lambda _t: (H_att, jnp.asarray(ec_att, dtype=jnp.float64)),
            t_final=1.0,
            n_steps=20,
            method="rk4",
        )
        assert float(jnp.max(jnp.abs(traj.energies - traj.energies[0]))) < 1e-10
        assert bool(traj.final_state.is_pure())


@functools.cache
def _doped_plaquette():
    """Gaussian ground state and optimized quartet state of a repulsive 2x2 cluster."""
    H, _ = kh.kraus_hubbard_hamiltonian((2, 2), u=6.0, mu=-1.5, pbc=True, shifted_interaction=False)
    gaussian = kh.solve_ghft_ground_state(H, (2, 2), u=6.0, tol=1e-11, max_steps=600)
    seed = QuartetGaussian.dimer_tiling((2, 2), n_occ_dimers=2, beta=-0.35, bog_scale=0.15)
    return H, gaussian, minimize(H, seed, solver="lbfgs", tol=1e-9, max_steps=300)


def test_quartets_improve_on_hartree_fock():
    with jax.enable_x64():
        H, gaussian, quartet = _doped_plaquette()
        embedded = QuartetGaussian.from_gaussian(gaussian.value)
        assert abs(float(H.energy(embedded)) - float(gaussian.objective)) < 1e-11
        assert float(quartet.objective) < float(gaussian.objective) - 0.1
        np.testing.assert_allclose(quartet.value.O.T @ quartet.value.O, np.eye(16), atol=1e-12)


def test_quartets_exceed_the_unpaired_bound():
    """Unpaired states have a pairing witness M <= 1 (arXiv:1305.4577)."""
    with jax.enable_x64():
        _, _, quartet = _doped_plaquette()
        assert pairing_witness(quartet.value, key=jax.random.PRNGKey(0)).M_value > 1.2


def test_tilting_the_neel_axis_mixes_the_spin_correlations():
    """C(y) = cos^2 C_z + sin^2 C_xy at the same energy, as in exact Fock (arXiv:1005.5284 Fig. 10)."""
    with jax.enable_x64():
        shape = (2, 2)
        H, _ = kh.kraus_hubbard_hamiltonian(shape, u=4.0, mu=0.0, pbc=True, shifted_interaction=True)
        stag = PeriodicLattice.hypercube(shape).sublattice_signs()
        occ = [jnp.linalg.eigh(H.hopping + sign * jnp.diag(stag))[1][:, :2] for sign in (1.0, -1.0)]
        neel = kh.FermionGaussian.from_density(jax.scipy.linalg.block_diag(*(v @ v.T for v in occ)))
        c_ops, cd_ops = fock.FermionFock(8).fermion_ops()
        mag = [np.asarray(cd_ops[4 + i] @ c_ops[4 + i] - cd_ops[i] @ c_ops[i]) for i in range(4)]
        corr = {}
        for theta in (0.0, 0.7, 0.5 * np.pi):
            state = kh.rotate_spin_axis(neel, theta)
            rho = np.asarray(fock.density_matrix(state, fock.FermionFock(8)))
            exact = np.array([np.trace(rho @ m @ mag[0]).real for m in mag]).reshape(2, 2)
            corr[theta] = np.asarray(kh.hubbard_ghft_observables(state, shape).C_y)
            np.testing.assert_allclose(corr[theta], exact, atol=1e-12)
            assert abs(float(H.energy(state) - H.energy(neel))) < 1e-12
        z, xy = corr[0.0], corr[0.5 * np.pi]
        assert abs(z[1, 1] - xy[1, 1]) > 0.1
        np.testing.assert_allclose(corr[0.7], np.cos(0.7) ** 2 * z + np.sin(0.7) ** 2 * xy, atol=1e-12)


def test_geminal_product_derivative_at_a_passive_frame():
    """Differentiate the fit along an exact family of products, including its phases."""
    from gaussianx.observable import geminal_pairing
    from gaussianx.vqs.quartet import passive_unitary_to_majorana_orthogonal

    with jax.enable_x64():
        q = QuartetGaussian.dimer_tiling((1, 2), beta=0.28)
        flags = jnp.array([True])
        h = jnp.array([[1., 1j, 0., 0.], [-1j, 0., 0., 0.],
                       [0., 0., 0., 1.], [0., 0., 1., 0.]])
        generator = passive_unitary_to_majorana_orthogonal(1j * h)
        velocity = generator @ q.O

        def fit(frame):
            m = geminal_pairing(QuartetGaussian(frame, q.beta), flags)
            return m.state.O, m.U_passive

        (O, U), (dO, dU) = jax.jvp(fit, (q.O,), (velocity,))
        np.testing.assert_allclose(O, q.O, atol=1e-14)
        np.testing.assert_allclose(dO, velocity, rtol=0, atol=1e-13)
        np.testing.assert_allclose(dU, -1j * U @ h, rtol=0, atol=1e-13)

        def loss(frame):
            return jnp.vdot(fit(frame)[0], velocity)

        gradient = jax.grad(loss)(q.O)
        np.testing.assert_allclose(gradient, velocity, rtol=0, atol=1e-13)


def test_geminal_fit_can_complete_a_singular_frame():
    """Reversing the particle-hole flags makes the first two columns vanish."""
    with jax.enable_x64():
        q = QuartetGaussian.dimer_tiling((1, 2), beta=0.28)
        fitted, U = q.geminal_product(jnp.array([False]))
        np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-13)
        np.testing.assert_allclose(fitted.n_particles(), 0, atol=1e-13)
        np.testing.assert_allclose(jnp.linalg.norm(q.O - fitted.O)**2, 8, atol=1e-13)


def test_geminal_pairing_bound_and_dimer_sign():
    """Both signs of a geminal angle and complex orbital rotations."""
    from gaussianx.observable import geminal_pairing
    from gaussianx.vqs.quartet import passive_unitary_to_majorana_orthogonal

    rng = np.random.default_rng(42)
    with jax.enable_x64():
        for angle in (-0.3, 0.3):
            q = QuartetGaussian.dimer_tiling((1, 2), beta=angle)
            np.testing.assert_allclose(
                q.expect_hubbard_doublons().sum(), (1 - np.sin(2*angle)) / 2, atol=1e-14
            )
        q = QuartetGaussian.dimer_tiling((2, 3), n_occ_dimers=2, empty_beta=0)
        U = np.linalg.qr(rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12)))[0]
        q = QuartetGaussian(
            passive_unitary_to_majorana_orthogonal(U) @ q.O, jnp.array([0.24, 0., -0.37])
        )
        m = geminal_pairing(q, jnp.array([True,False,True]))
        np.testing.assert_allclose(m.state.O, q.O, atol=1e-14)
        np.testing.assert_allclose(m.state.n_particles(), 4, atol=1e-13)
        np.testing.assert_allclose(m.state.number_variance(), 0, atol=1e-13)
        expected = 1+(np.sin(0.48)+np.sin(0.74))/2
        np.testing.assert_allclose(m.M_value, expected, atol=1e-14)
        pairs = q.pair_density_matrix(m.U_passive)
        np.testing.assert_allclose(pairs.sum()/2, expected, atol=1e-13)
        np.testing.assert_allclose(abs(pairs).sum()/2, expected, atol=1e-13)
        assert abs(q.pair_density_matrix()).sum()/2 <= expected+1e-13


def test_quartet_frame_and_angle_steps():
    """Each substep has the negative squared gradient as its initial slope."""
    with jax.enable_x64():
        h, _ = kh.kraus_hubbard_hamiltonian((2, 2), u=4., mu=-1., pbc=True)
        q = QuartetGaussian.dimer_tiling(
            (2, 2), n_occ_dimers=1, beta=0.15,
            bog_scale=0.1, key=jax.random.PRNGKey(9),
        )
        grad = q.riemannian_grad(jax.grad(h.energy)(q))
        assert np.linalg.norm(grad.O) > 0.1 and np.linalg.norm(grad.beta) > 0.1
        eps = 1.e-6
        plus, ep = kh.quartet_alternating_step(h, q, eps, 0.)
        minus, em = kh.quartet_alternating_step(h, q, -eps, 0.)
        np.testing.assert_array_equal(plus.beta, q.beta)
        np.testing.assert_allclose((ep-em)/(2*eps), -np.linalg.norm(grad.O)**2, rtol=2.e-8)
        np.testing.assert_allclose((plus.O-minus.O)/(2*eps), -grad.O, atol=1.e-9)
        frame, energy = kh.quartet_alternating_step(h, q, 0.03, 0.)
        final, intermediate = kh.quartet_alternating_step(h, q, 0.03, 0.01)
        np.testing.assert_allclose(final.O.T @ final.O, np.eye(len(q.O)), atol=1.e-12)
        np.testing.assert_allclose(intermediate, energy, atol=1.e-12)
        np.testing.assert_allclose(final.beta, q.beta-0.01*jax.grad(h.energy)(frame).beta)
        assert float(h.energy(final)) < float(energy) < float(h.energy(q))



def test_quartet_polar_derivatives_at_orthogonal_frames():
    """The differential of the real polar factor at I is the skew projection."""
    from gaussianx.vqs import CollinearGeminals

    with jax.enable_x64():
        beta = jnp.array([0.123])

        def collinear(x):
            return CollinearGeminals(x, beta, (True, False)).retract().orbitals

        def full(x):
            return QuartetGaussian(x, beta).retract().O

        rng = np.random.default_rng(16)
        frames = jnp.broadcast_to(jnp.eye(4), (2, 4, 4))
        for retract, identity in ((collinear, frames), (full, jnp.eye(8))):
            direction = jnp.array(rng.standard_normal(identity.shape))
            expected = 0.5 * (direction - direction.mT)
            value, tangent = jax.jvp(retract, (identity,), (direction,))
            _, pullback = jax.vjp(retract, identity)
            np.testing.assert_allclose(value, identity, atol=1e-14)
            np.testing.assert_allclose(tangent, expected, rtol=0, atol=1e-14)
            np.testing.assert_allclose(pullback(direction)[0], expected, rtol=0, atol=1e-14)

            # Away from the manifold, compare to the SVD definition.
            x = identity + 0.1 * direction
            u, _, vh = np.linalg.svd(x, full_matrices=False)
            np.testing.assert_allclose(retract(x), u @ vh, rtol=0, atol=1e-13)


def test_collinear_geminal_embedding():
    """Compare energy, induced metric and both coordinate updates to the full frame."""
    from gaussianx.vqs import CollinearGeminals

    with jax.enable_x64():
        h, _ = kh.kraus_hubbard_hamiltonian((2, 4), u=5., mu=-0.7, pbc=True)
        generator = np.random.default_rng(108)
        frames = np.linalg.qr(generator.normal(size=(2, 8, 8)))[0]
        x = CollinearGeminals(jnp.asarray(frames), jnp.array([.22, -.31, .12]),
                              (True, False, True, True))
        full = x.to_quartet()
        other = CollinearGeminals.from_quartet(full, x.occupied)
        np.testing.assert_array_equal(other.orbitals, x.orbitals)
        np.testing.assert_allclose(full.n_particles(), 6., atol=1.e-13)
        np.testing.assert_allclose(full.number_variance(), 0., atol=1.e-13)
        np.testing.assert_allclose(h.energy(full), h.energy(x), atol=1.e-13)
        g = x.riemannian_grad(jax.grad(h.energy)(x))
        t = full.riemannian_grad(jax.grad(h.energy)(full))
        np.testing.assert_allclose(x.tangent_inner(g,g), full.tangent_inner(t,t), rtol=2.e-13)
        u, e = kh.quartet_alternating_step(h,x,.07,.02)
        v, f = kh.quartet_alternating_step(h,full,.07,.02)
        np.testing.assert_allclose(e, f, atol=1.e-13)
        np.testing.assert_allclose(u.to_quartet().O, v.O, atol=1.e-13)
        np.testing.assert_allclose(u.to_quartet().beta, v.beta, atol=1.e-13)
        with np.testing.assert_raises(ValueError):
            CollinearGeminals.from_quartet(full, (True, True, False, True))
