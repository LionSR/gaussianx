"""Unit and physics tests for `gaussianx.models.hubbard_fgs` (Shi et al., arXiv:2308.06700)."""

from itertools import combinations_with_replacement

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import hubbard_fgs as hf


def _fock_hubbard_ground_state(shape: tuple[int, ...], n_up: int, n_dn: int, U: float):
    """Exact small-cluster ground-state energy and double occupancy via `gaussianx.ed.QuSpinEDBackend`."""
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend

    h0 = ng.lattice.rectangular_hopping(shape, pbc=True)
    n_sites = int(h0.shape[0])
    H_eff = ng.vqs.matter_backend.EffectiveHubbardHamiltonian(
        t_mat=h0,
        U=jnp.asarray(U, dtype=jnp.float64),
        h_n=jnp.zeros((n_sites,), dtype=jnp.float64),
        V_nn=jnp.zeros((n_sites, n_sites), dtype=jnp.float64),
        const_shift=jnp.asarray(0.0, dtype=jnp.float64),
    )
    be = QuSpinEDBackend(n_sites, n_dn, n_up)
    _, mom = be.solve_ground(H_eff)
    return float(mom.energy), float(np.mean(np.diag(np.asarray(mom.nn_du))))


def test_exact_two_body_binding_energy_matches_fock_ed_1d_and_2d():
    """The two-body energy in Eq. (23) agrees with exact diagonalization on a ring and a square."""
    with jax.enable_x64():
        for U in (-1.5, -10.0):
            # 1D finite L=6
            eb_1d = hf.exact_two_body_binding_energy_1d(U, L=6)
            e_ed_1d, _ = _fock_hubbard_ground_state((6,), n_up=1, n_dn=1, U=U)
            eb_ed_1d = -(e_ed_1d + 4.0)  # band bottom shift 2 * 2D * t = 4
            assert abs(eb_1d - eb_ed_1d) < 1.0e-10

            # 1D thermodynamic limit agrees closely with L=60 at strong coupling
            eb_tdl = hf.exact_two_body_binding_energy_1d(U, L=None)
            eb_60 = hf.exact_two_body_binding_energy_1d(U, L=60)
            if abs(U) >= 4.0:
                assert abs(eb_tdl - eb_60) < 1.0e-8

            # 2D finite 4x4: 16 sites, 2-particle sector dim = 16*16 = 256
            eb_2d = hf.exact_two_body_binding_energy_2d(U, L=4)
            e_ed_2d, _ = _fock_hubbard_ground_state((4, 4), n_up=1, n_dn=1, U=U)
            eb_ed_2d = -(e_ed_2d + 8.0)  # band bottom shift 2 * 2D * t = 8
            assert abs(eb_2d - eb_ed_2d) < 1.0e-10


def test_two_body_fgs_converges_toward_exact_and_matches_riemannian():
    """The FGS pair binds less than the exact one, approaches it with the chain length, and needs no BCS ansatz."""
    with jax.enable_x64():
        eb_exact_1d = hf.exact_two_body_binding_energy_1d(-10.0)
        eb_20 = hf.two_body_fgs_binding_energy(-10.0, shape=(20,))
        eb_60 = hf.two_body_fgs_binding_energy(-10.0, shape=(60,))
        assert eb_20 < eb_60 < eb_exact_1d
        assert abs(eb_60 - eb_exact_1d) < 0.02

        # Cross-check method="bcs" vs method="riemannian" on 1D L=6
        eb_bcs = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="bcs")
        eb_riem = hf.two_body_fgs_binding_energy(-4.0, shape=(6,), method="riemannian")
        assert abs(eb_bcs - eb_riem) < 1.0e-7


def test_paired_start_with_one_interaction_per_site():
    """Without hopping, a site with energy 1 and pairing d has the amplitude d / (2 sqrt(1 + d^2))."""
    with jax.enable_x64():
        d = np.array([0.25, 0.5, 1.0, 2.0])
        start = hf.mean_field_start(ng.operator.Hubbard(jnp.eye(4), jnp.asarray(-4 * d)), (2, 2), "bcs")
        amplitude = np.abs(start.pairing_matrix[:4, 4:])
        np.testing.assert_allclose(amplitude, np.diag(d / (2 * np.hypot(1, d))), atol=1e-14)


def test_balanced_fgs_variational_bound_and_filling():
    """Balanced FGS hits the target density and stays above the exact energy with either solver."""
    with jax.enable_x64():
        for shape, rho, U in [((4,), 0.25, -6.0), ((2, 2), 0.5, -4.0)]:
            V = int(np.prod(shape))
            n_spin = int(round(rho * V))
            res_bcs = hf.solve_balanced_hubbard_fgs(shape, rho=rho, U=U, method="bcs")
            res_riem = hf.solve_balanced_hubbard_fgs(
                shape, rho=rho, U=U, method="riemannian", tol=1.0e-9
            )
            e_ed, _ = _fock_hubbard_ground_state(shape, n_up=n_spin, n_dn=n_spin, U=U)

            assert abs(float(res_bcs.observables.rho_up) - rho) < 1.0e-10
            assert abs(float(res_bcs.observables.rho_dn) - rho) < 1.0e-10
            assert abs(float(res_riem.observables.rho_up) - rho) < 1.0e-7
            assert abs(float(res_riem.observables.rho_dn) - rho) < 1.0e-7
            assert abs(
                float(res_bcs.observables.energy_total)
                - float(res_riem.observables.energy_total)
            ) < 1.0e-7
            assert float(res_bcs.observables.energy_total) >= e_ed - 1.0e-10


def test_balanced_fgs_double_occupancy_limits():
    """Double occupancy is rho^2 at U = 0, also for a half-filled open shell, and approaches rho for |U| >> t."""
    with jax.enable_x64():
        rho = 0.25
        res_free = hf.solve_balanced_hubbard_fgs((20,), rho=rho, U=0.0)
        res_strong = hf.solve_balanced_hubbard_fgs((20,), rho=rho, U=-40.0)
        assert abs(float(res_free.observables.double_occupancy) - rho * rho) < 1.0e-12
        assert abs(float(res_strong.observables.double_occupancy) - rho) < 2.0e-3
        assert float(res_strong.observables.double_occupancy) <= rho + 1.0e-10
        # A fractional particle number fills the open shell evenly
        frac = hf.solve_balanced_hubbard_fgs((6,), rho=0.4, U=0.0)
        assert abs(float(frac.observables.rho_up) - 0.4) < 1.0e-12
        assert abs(float(frac.observables.energy_total) - 2.0 * (-2.0 - 1.4)) < 1.0e-12
        for open_shape in ((20,), (4, 4)):
            r0 = hf.solve_balanced_hubbard_fgs(open_shape, rho=0.5, U=0.0)
            assert abs(float(r0.observables.double_occupancy) - 0.25) < 1.0e-12


def test_imbalanced_densities_energies_and_particle_hole_duality():
    """Check densities, fixed-sector comparisons and transformed expectation values."""
    with jax.enable_x64():
        for shape, n_up, U in [((4,), 1, -4.0), ((2, 2), 1, -5.0)]:
            V = int(np.prod(shape))
            n_dn = V - n_up
            rho_up = n_up / V
            rho_dn = n_dn / V

            res_fflo = hf.solve_imbalanced_ph_hubbard_fgs(
                shape, n_up=n_up, U=U, ansatz="fflo", n_restarts=2, seed=0
            )
            res_col = hf.solve_imbalanced_ph_hubbard_fgs(
                shape, n_up=n_up, U=U, ansatz="collinear", n_restarts=2, seed=0
            )
            e_ed, _ = _fock_hubbard_ground_state(shape, n_up=n_up, n_dn=n_dn, U=U)

            # Exact target densities after SU(2) spin alignment + partial PH transform
            assert abs(float(res_fflo.observables.rho_up) - rho_up) < 1.0e-10
            assert abs(float(res_fflo.observables.rho_dn) - rho_dn) < 1.0e-10
            assert abs(float(res_col.observables.rho_up) - rho_up) < 1.0e-10
            assert abs(float(res_col.observables.rho_dn) - rho_dn) < 1.0e-10

            # Compare with the fixed-sector energies for these two examples.
            assert float(res_fflo.observables.energy_total) >= e_ed - 1.0e-10
            assert float(res_col.observables.energy_total) >= e_ed - 1.0e-10

            # Evaluate the repulsive observables directly on the transformed
            # orbitals, independently of the reported energy shift.
            hopping = ng.lattice.rectangular_hopping(shape, pbc=True)
            for trial in (res_fflo, res_col):
                rep = hf.partial_particle_hole_state(trial.state, shape)
                observables = hf.hubbard_fgs_observables(rep, hopping, -U)
                np.testing.assert_allclose(
                    trial.repulsive_energy_per_site,
                    observables.energy_per_site,
                    atol=1e-12,
                    rtol=0.0,
                )
                np.testing.assert_allclose(
                    trial.repulsive_double_occupancy,
                    observables.double_occupancy,
                    atol=1e-12,
                    rtol=0.0,
                )


def test_partial_particle_hole_observables_and_staggered_sign():
    """Contract both Hamiltonians independently and test the sign in the partial map."""
    with jax.enable_x64():
        shape = (4,)
        h = ng.lattice.rectangular_hopping(shape, pbc=True)
        a = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0).state
        b = hf.partial_particle_hole_state(a, shape)
        att = hf.hubbard_fgs_observables(a, h, -4.0)
        rep = hf.hubbard_fgs_observables(b, h, 4.0)
        e = att.energy_per_site + 4.0 * att.rho_up
        d = att.rho_up - att.double_occupancy
        np.testing.assert_allclose(rep.energy_per_site, e, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(rep.double_occupancy, d, atol=1e-12, rtol=0.0)

        # Removing the alternating sign preserves the occupation but reverses
        # the hopping of the down spin. Omitting the map changes the occupancy.
        phase = jnp.tile(jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]), 2)
        wrong = ng.vqs.FermionGaussian(b.Gamma_f * phase[:, None] * phase[None, :])
        bare = hf.hubbard_fgs_observables(wrong, h, 4.0)
        assert abs(bare.energy_per_site - e) > 0.1
        np.testing.assert_allclose(bare.double_occupancy, d, atol=1e-12, rtol=0.0)
        assert abs(att.double_occupancy - d) > 0.1


def test_collinear_spin_rotation_can_induce_pairing_after_particle_hole_map():
    """For a Néel determinant the initial quantization axis matters."""
    with jax.enable_x64():
        staggered = jnp.array([-1.0, 1.0, -1.0, 1.0])
        h = jnp.diag(jnp.concatenate([staggered, -staggered]))
        neel = ng.vqs.FermionGaussian.fermi_sea(h, 4)
        aligned = hf.align_spin_sz_zero(neel)
        normal = hf.partial_particle_hole_state(neel, (4,))
        paired = hf.partial_particle_hole_state(aligned, (4,))
        np.testing.assert_allclose(normal.pairing_matrix, 0.0, atol=1e-14)
        onsite = jnp.diag(paired.pairing_matrix[:4, 4:])
        np.testing.assert_allclose(jnp.abs(onsite), 0.5, atol=1e-14, rtol=0.0)


def test_exact_1d_lieb_wu_bethe_ansatz_matches_fock_ed():
    """Exact finite-L Lieb-Wu BA matches Fock ED energy and Hellmann-Feynman double occupancy to < 1e-10."""
    with jax.enable_x64():
        for L, nu, nd, U in [
            (4, 1, 1, -4.0),
            (4, 2, 2, -6.0),
            (4, 1, 3, -4.0),
            (4, 3, 1, -4.0),
            (6, 3, 3, -5.0),
            (6, 3, 3, -0.02),
        ]:
            e_ed, d_ed = _fock_hubbard_ground_state((L,), n_up=nu, n_dn=nd, U=U)
            ba = hf.exact_1d_attractive_bethe_ansatz(L, nu, nd, U)
            assert ba.max_residual < 1.0e-12
            assert abs(ba.energy_per_site - e_ed / L) < 1.0e-12
            assert abs(ba.double_occupancy - d_ed) < 1.0e-8

        # In every sector of a ring of five sites the repulsive solution is right, or refused.
        solved = []
        for nd, nu in combinations_with_replacement(range(1, 6), 2):
            try:
                ba = hf.exact_1d_repulsive_bethe_ansatz(5, nd + nu, nd, 3.0)
            except ValueError:
                continue
            solved.append((nd, nu))
            e_ed, d_ed = _fock_hubbard_ground_state((5,), n_up=nu, n_dn=nd, U=3.0)
            np.testing.assert_allclose([5 * ba.energy_per_site, ba.double_occupancy], [e_ed, d_ed], atol=1e-8)
        assert solved == [(1, 1), (1, 3), (1, 4), (2, 3)]


def test_pairing_correlation_and_spin_imbalanced_operator_match_fock():
    """Wick pairing correlation C_p and SpinImbalancedHubbard.energy match exact Fock expectation values."""
    with jax.enable_x64():
        shape = (2,)
        h0 = ng.lattice.rectangular_hopping(shape, pbc=True)
        res = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0)
        st = res.state
        obs = hf.hubbard_fgs_observables(st, h0, -4.0)

        # Exact Fock density matrix check for C_p and SpinImbalancedHubbard
        fspace = ng.fock.FermionFock(4)  # 0,1 = dn; 2,3 = up
        rho_fock = np.asarray(ng.fock.density_matrix(st, fspace))
        c_ops, cd_ops = fspace.fermion_ops()
        c_np = [np.asarray(op) for op in c_ops]
        cd_np = [np.asarray(op) for op in cd_ops]

        cp_op = np.zeros_like(rho_fock)
        for i in range(2):
            for j in range(2):
                cp_op += cd_np[2 + i] @ cd_np[i] @ c_np[j] @ c_np[2 + j]
        cp_exact = float(np.real(np.trace(rho_fock @ cp_op))) / 4.0
        assert abs(float(obs.pairing_correlation) - cp_exact) < 1.0e-12

        # SpinImbalancedHubbard energy check
        H_imb = hf.SpinImbalancedHubbard.from_shape(shape, U=-4.0, mu_up=0.7, mu_dn=-0.3)
        e_imb = float(H_imb.energy(st))
        e_ref = (
            float(obs.energy_total)
            - 0.7 * float(jnp.sum(obs.n_up))
            - (-0.3) * float(jnp.sum(obs.n_dn))
        )
        assert abs(e_imb - e_ref) < 1.0e-12


def test_fermi_sea_occupancy_sweep():
    with jax.enable_x64():
        h = jnp.array([[1.0, -0.5j, 0.3], [0.5j, 0.2, 0.1], [0.3, 0.1, -2.0]])
        sea = ng.vqs.FermionGaussian.fermi_sea
        sweep = jax.jit(jax.vmap(lambda n: sea(h, n).density_matrix))
        C = sweep(jnp.arange(4))
        direct = jnp.stack([sea(h, n).density_matrix for n in range(4)])
        np.testing.assert_allclose(C, direct, atol=1e-14)
        np.testing.assert_allclose(C @ C, C, atol=1e-14)
        np.testing.assert_allclose(jnp.trace(C, axis1=-2, axis2=-1), jnp.arange(4), atol=1e-14)


def test_fermi_sea_derivative_only_uses_the_gap_between_subspaces():
    """Equal energies within either subspace allow arbitrary basis rotations."""
    with jax.enable_x64():
        sea = ng.vqs.FermionGaussian.fermi_sea
        h = jnp.diag(jnp.array([-2.0, -2.0, 1.0, 1.0]))
        x = jnp.array([[2.0, 0.3j], [1 + 2j, -0.5]])
        r = jnp.array([[1.0, 0.2j], [-0.2j, 0.0]])
        dh = jnp.block([[r, x], [x.conj().T, -r]])
        z = jnp.zeros_like(r)
        expected = -jnp.block([[z, x], [x.conj().T, z]]).T / 3

        def density(t, rank):
            return sea(h + t * dh, rank).density_matrix

        def tangent(rank):
            return jax.jvp(lambda t: density(t, rank), (0.0,), (1.0,))[1]

        result = jax.jit(jax.vmap(tangent))(jnp.array([0, 2, 4]))
        np.testing.assert_allclose(result, jnp.stack([0 * expected, expected, 0 * expected]), atol=1e-14)
        slope = jax.grad(lambda t: jnp.vdot(expected, density(t, 2)).real)(0.0)
        np.testing.assert_allclose(slope, jnp.vdot(expected, expected).real, atol=1e-14)

        # A small but resolved gap must not be smoothed into a repeated level.
        gap = 2.0 ** -30
        levels = jnp.diag(jnp.array([1.0, 1.0 + gap]))
        link = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        _, dp = jax.jvp(lambda a: sea(a, 1).density_matrix, (levels,), (link,))
        np.testing.assert_allclose(gap * dp, -link, atol=1e-14)


def test_particle_hole_permutation_batched_and_involutive():
    with jax.enable_x64():
        state = ng.vqs.FermionGaussian
        shape = (2, 4)
        V = 8
        rng = np.random.default_rng(456)
        A = rng.normal(size=(2, 16, 16)) + 1j * rng.normal(size=(2, 16, 16))
        x = jax.vmap(lambda h: state.fermi_sea(h + h.conj().T, 6))(jnp.asarray(A))
        signs = (-1.)**np.indices(shape).sum(axis=0).ravel()
        S, I, Z = np.diag(signs), np.eye(V), np.zeros((V,V))
        W = np.block([[Z,Z,S,Z],[Z,I,Z,Z],[S,Z,Z,Z],[Z,Z,Z,I]])
        ph = jax.jit(lambda x: hf.partial_particle_hole_state(x, shape))
        actual = ph(x)
        np.testing.assert_allclose(actual.Gamma_f,W@x.Gamma_f@W.T,atol=1e-14)
        np.testing.assert_allclose(ph(actual).Gamma_f,x.Gamma_f,atol=1e-14)


def test_spinor_orbital_flow_agrees_with_full_nambu():
    """The horizontal orbital velocity induces the full covariance derivative."""
    with jax.enable_x64():
        h = ng.lattice.rectangular_hopping((6,), pbc=True)
        for dtype in (jnp.float64, jnp.complex128):
            x = jnp.linalg.qr(jax.random.normal(
                jax.random.PRNGKey(300), (12, 4), dtype=dtype,
            ))[0]
            H = ng.operator.Hubbard(h, jnp.linspace(-2.0, 3.0, len(h)))

            def covariance(x):
                return ng.vqs.FermionGaussian.from_density(x.conj() @ x.mT)

            dx = hf.orbital_imaginary_time_rhs(x, H)
            state, velocity = jax.jvp(covariance, (x,), (dx,))
            np.testing.assert_allclose(x.conj().T @ dx, 0, atol=1e-13)
            np.testing.assert_allclose(H.orbital_energy(x), H.energy(state), atol=1e-13)
            np.testing.assert_allclose(
                velocity.Gamma_f, state.imaginary_time_rhs(H).Gamma_f, atol=1e-13,
            )


def test_determinant_flow_preserves_spin_blocks_and_reports_cutoff():
    with jax.enable_x64():
        h = ng.lattice.rectangular_hopping((6,), pbc=True)
        H = ng.operator.Hubbard(h, 4.0)
        x = hf.repulsive_hubbard_trial(h, (6,), 2, 4.0, 1, ansatz="collinear")
        m = jax.scipy.linalg.block_diag(x.down, x.up)
        ys = [
            hf.relax_hubbard_determinant(H, x0, dt=0.075, max_steps=20, tol=1e-10)
            for x0 in (x, m)
        ]
        for y in ys:
            assert not y.converged and y.steps == 20
            assert y.objective < H.energy(x)
            C = y.value.density_matrix
            np.testing.assert_allclose(C @ C, C, atol=2e-14)
            np.testing.assert_allclose(jnp.trace(C[:6, :6]), 2.0, atol=2e-14)
        np.testing.assert_allclose(ys[0].value.Gamma_f, ys[1].value.Gamma_f, atol=2e-13)
        H0 = ng.operator.Hubbard(h, 0.0)
        y = hf.relax_hubbard_determinant(H0, m, dt=0.15, max_steps=1000, tol=1e-10)
        assert y.converged
        np.testing.assert_allclose(y.objective, -6.0, atol=2e-12)



def test_two_body_pole_below_an_absolute_root_tolerance():
    """For weak attraction the normalized binding tends to one over the volume."""
    with jax.enable_x64():
        for solve, side, volume in [
            (hf.exact_two_body_binding_energy_1d, 6, 6),
            (hf.exact_two_body_binding_energy_2d, 4, 16),
        ]:
            g = 1.e-14
            eb = solve(-g, L=side)
            np.testing.assert_allclose(eb / g, 1 / volume, rtol=1.e-13, atol=0)
            np.testing.assert_allclose(solve(-g, t=0., L=side), g, rtol=1.e-14, atol=0)

        # A two-site ring counts its single bond once. The band bottom
        # of the pair is -2t, while the paper shifts the energy by 4t.
        g = 1.0
        dimer = 0.5 * (g + np.hypot(g, 4.0))
        np.testing.assert_allclose(
            hf.exact_two_body_binding_energy_1d(-g, L=2), dimer - 4.0,
            atol=2.e-15, rtol=0,
        )


def test_square_binding_infinite_volume_and_weak_attraction():
    """The band edge is logarithmic on a square and a pole on any finite mesh."""
    with jax.enable_x64():
        for g in (4.0, 8.0, 12.0):
            exact = hf.exact_two_body_binding_energy_2d(-g)
            mesh = hf.exact_two_body_binding_energy_2d(-g, n_quad=256)
            np.testing.assert_allclose(exact, mesh, atol=1e-12, rtol=0)
        weak = hf.exact_two_body_binding_energy_2d(-1.0)
        np.testing.assert_allclose(weak, 64*np.exp(-8*np.pi), rtol=3e-9, atol=0)
        assert hf.exact_two_body_binding_energy_2d(-1.0, n_quad=256) > 1000*weak
        np.testing.assert_allclose(hf.exact_two_body_binding_energy_2d(-2.0, t=2.0),2*weak,rtol=2e-13,atol=0)
        assert hf.exact_two_body_binding_energy_2d(-3.0,t=0.0) == 3.0
        # The elliptic parameter has rounded to one long before this pole.
        deep = hf.exact_two_body_binding_energy_2d(-.04)
        np.testing.assert_allclose(deep, 64*np.exp(-8*np.pi/.04), rtol=3e-13, atol=0)
        assert hf.exact_two_body_binding_energy_2d(-.01) == 0.


def test_paired_frame_flow_at_fixed_spin_imbalance():
    """A determinant of down particles and up holes represents a paired state."""
    with jax.enable_x64():
        for dtype in (jnp.float64,jnp.complex128):
            h, q = jax.random.split(jax.random.PRNGKey(192))
            a = jax.random.normal(h,(4,4),dtype=dtype)
            H = ng.operator.Hubbard(a+a.conj().T,jnp.linspace(-2.,3.,4))
            x = jnp.linalg.qr(jax.random.normal(q,(8,5),dtype=dtype))[0]
            def state(y):
                return ng.vqs.FermionGaussian.from_spin_block(jnp.eye(8)-y @ y.conj().T)
            dx = hf.orbital_imaginary_time_rhs(x,H,up_holes=True)
            ini, deriv = jax.jvp(state,(x,),(dx,))
            np.testing.assert_allclose(H.orbital_energy(x,up_holes=True),ini.expect(H),atol=2e-13)
            np.testing.assert_allclose(deriv.Gamma_f,ini.imaginary_time_rhs(H).Gamma_f,atol=3e-13)
            y = hf.relax_hubbard_determinant(H,x,dt=0.01,max_steps=12,up_holes=True)
            assert y.objective < ini.expect(H)
            a = y.value.spin_block
            np.testing.assert_allclose(a@a,a,atol=1e-14)
            np.testing.assert_allclose(jnp.trace(a),3,atol=1e-13)


def test_collinear_wave_respects_site_and_bond_reflections():
    with jax.enable_x64():
        h = ng.lattice.rectangular_hopping((12,), pbc=True)
        for offset in (0.0, 0.5):
            x = hf.repulsive_hubbard_trial(
                h, (12,), 3, 5.0, 0, ansatz="collinear", offset=offset
            )
            spin = np.diag(x.down @ x.down.T - x.up @ x.up.T)
            mirror = (round(2 * offset) - np.arange(12)) % 12
            np.testing.assert_allclose(spin, spin[mirror], atol=2e-14)
            np.testing.assert_allclose(spin, -np.roll(spin, 2), atol=2e-14)
            assert abs(spin[0]) > 0.2


def test_conical_spiral_projector_and_axial_sign():
    """With zero hopping each occupied orbital opposes its local field."""
    with jax.enable_x64():
        phase = jnp.array([0.0, 0.3, 1.8, 3.2])
        h = jnp.zeros((4, 4))
        planar = hf.spin_spiral_determinant(h, 4, phase, 3.0)
        assert not jnp.iscomplexobj(planar.Gamma_f)

        @jax.jit
        def density(axial):
            return hf.spin_spiral_determinant(h, 4, phase, 3.0, axial=axial).density_matrix

        np.testing.assert_allclose(density(0.), planar.density_matrix, atol=1e-14)
        c = density(4.)
        z = np.diag(3 * np.cos(phase))
        x = np.diag(3 * np.sin(phase) + 4j)
        # C_ij = <c_i^dagger c_j> is the transpose of the occupied projector.
        expected = (np.eye(8) - np.block([[z, x], [x.conj(), -z]]).T / 5) / 2
        np.testing.assert_allclose(c, expected, atol=1e-14)
        np.testing.assert_allclose(density(-4.), c.conj(), atol=1e-14)
        # Im C[0,4] = A / (2 sqrt(9 + A^2)) for the occupied local spinor.
        slope = jax.grad(lambda a: density(a)[0, 4].imag)(4.0)
        np.testing.assert_allclose(slope, 9.0 / 250, atol=1e-14)
