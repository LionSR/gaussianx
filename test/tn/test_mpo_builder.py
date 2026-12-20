"""Tests for Layer-1 `MatterBackend` contract (pure JAX) and `gaussianx.tn` MPO/observable accuracy."""

from __future__ import annotations

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.ngsed import (
    HubbardHolsteinNGSState,
    effective_hamiltonian_params,
    evolve_td_ngsed,
    ngsed_observables,
    solve_ngsed_ground,
)
from gaussianx.operator.terms import (
    OperatorSum,
    OperatorWord,
    bose_fermi_density_word,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from gaussianx.transformations.displacement import WeylLangFirsov
from gaussianx.vqs import (
    BosonGaussian,
    EffectiveHubbardHamiltonian,
    ExactKet,
    MatterBackend,
    ProductState,
    SpinSectorSpace,
)
from gaussianx.vqs.exact_sector import ngsed_effective_matvec


def _random_squeezed_gamma_q(
    lat: PeriodicLattice, rng: np.random.Generator, scale: float = 0.25
) -> jnp.ndarray:
    N = lat.n_sites
    r_q = np.asarray(lat.symmetrize_q(jnp.asarray(rng.uniform(-scale, scale, size=N))))
    th_q = np.asarray(lat.symmetrize_q(jnp.asarray(rng.uniform(-0.6, 0.6, size=N))))
    Gq = np.zeros((N, 2, 2), dtype=np.float64)
    for q in range(N):
        c, s = math.cos(float(th_q[q])), math.sin(float(th_q[q]))
        R = np.array([[c, -s], [s, c]])
        D = np.diag([math.exp(2.0 * float(r_q[q])), math.exp(-2.0 * float(r_q[q]))])
        Gq[q] = R @ D @ R.T
    return jnp.asarray(Gq, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Test 1 (Pure JAX — ALWAYS runs even without optional `quimb`)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_stepped_and_compiled_ngsed_agree():
    """The Python-stepped loop in the full space matches the compiled loop in symmetry sectors to < 1e-11 on 2x2."""
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend, plan

    class SteppedED(QuSpinEDBackend):
        """Without `sector_matrices`, `evolve_td_ngsed` steps this backend from Python."""

        @property
        def sector_matrices(self):
            raise AttributeError("sector_matrices")

    with jax.enable_x64():
        lat = PeriodicLattice.square(2, 2)
        U_val, om_val, g_val = 3.0, 2.0, 1.3
        A_vec = jnp.array([0.21, -0.17], dtype=jnp.float64)

        backend = SteppedED(lat.n_sites, 2, 2)
        H = EffectiveHubbardHamiltonian.from_hopping(lat.hopping_matrix(A_vec=A_vec), U=U_val)
        sectors = QuSpinEDBackend(lat.n_sites, 2, 2, sectors=plan(H, lattice=lat, n_particles=(2, 2)))
        assert isinstance(backend, MatterBackend) and isinstance(sectors, MatterBackend)

        # 1. Ground state
        kw = dict(U=U_val, omega=om_val, g=g_val, A_vec=A_vec)
        st_ed = solve_ngsed_ground(lat, 2, 2, **kw, tol=1e-12, backend=sectors).checked().value
        st_be = solve_ngsed_ground(lat, 2, 2, **kw, tol=1e-12, backend=backend).checked().value
        assert isinstance(st_be, HubbardHolsteinNGSState)

        obs_ed = ngsed_observables(lat, st_ed, **kw, backend=sectors)
        obs_be = ngsed_observables(lat, st_be, **kw, backend=backend)
        np.testing.assert_allclose(float(obs_be["E"]), float(obs_ed["E"]), atol=1e-12)
        np.testing.assert_allclose(np.asarray(st_be.u_q), np.asarray(st_ed.u_q), atol=1e-11)
        np.testing.assert_allclose(np.asarray(st_be.Gamma_q), np.asarray(st_ed.Gamma_q), atol=1e-11)
        for key in ("N_pi", "S_pi", "n_d", "m_z2", "n_ph", "P_s", "P_d", "E_kin", "E_U"):
            np.testing.assert_allclose(float(obs_be[key]), float(obs_ed[key]), atol=1e-11, err_msg=key)

        # 2. Real time with the CF4-Krylov integrator
        st_hub_ed = solve_ngsed_ground(lat, 2, 2, U=4.0, omega=2.0, g=0.0, tol=1e-12, backend=sectors).checked().value
        st_hub_be = solve_ngsed_ground(lat, 2, 2, U=4.0, omega=2.0, g=0.0, tol=1e-12, backend=backend).checked().value

        def observe(be):
            def obs_fn(t_val, st):
                o = ngsed_observables(lat, st, U=4.0, omega=2.0, g=1.2, backend=be)
                return (o["E"], o["N_pi"], o["S_pi"], o["P_d"])

            return obs_fn

        obs_ed_fn, obs_be_fn = observe(sectors), observe(backend)
        fin_ed, t_ed, traj_ed = evolve_td_ngsed(
            lat, st_hub_ed, U=4.0, omega=2.0, g=1.2, dt=0.005, n_steps=8, stride=4,
            observe=obs_ed_fn, integrator="krylov", krylov_m=16, backend=sectors,
        )
        fin_be, t_be, traj_be = evolve_td_ngsed(
            lat, st_hub_be, U=4.0, omega=2.0, g=1.2, dt=0.005, n_steps=8, stride=4,
            observe=obs_be_fn, integrator="krylov", backend=backend,
        )
        np.testing.assert_allclose(np.asarray(t_be), np.asarray(t_ed), atol=1e-14)
        for arr_be, arr_ed in zip(traj_be, traj_ed, strict=True):
            np.testing.assert_allclose(np.asarray(arr_be), np.asarray(arr_ed), atol=1e-11)
        np.testing.assert_allclose(np.asarray(fin_be.u_q), np.asarray(fin_ed.u_q), atol=1e-11)
        np.testing.assert_allclose(np.asarray(fin_be.v_q), np.asarray(fin_ed.v_q), atol=1e-11)

        # Also check Strang splitting in the stepped loop: bounded O(dt^2) drift < 1e-6, match GL4 < 1e-6
        _, _, traj_gl4 = evolve_td_ngsed(
            lat, st_hub_ed, U=4.0, omega=2.0, g=1.2, dt=0.0025, n_steps=8, stride=4,
            observe=obs_ed_fn, integrator="gl4", backend=sectors,
        )
        fin_str, _, traj_str = evolve_td_ngsed(
            lat, st_hub_be, U=4.0, omega=2.0, g=1.2, dt=0.0025, n_steps=8, stride=4,
            observe=obs_be_fn, integrator="strang", backend=backend,
        )
        E_str = np.asarray(traj_str[0])
        assert float(np.max(np.abs(E_str - E_str[0]))) < 1e-7
        np.testing.assert_allclose(np.asarray(traj_str[1]), np.asarray(traj_gl4[1]), atol=1e-6)
        np.testing.assert_allclose(np.asarray(traj_str[3]), np.asarray(traj_gl4[3]), atol=1e-6)
        dets = fin_str.Gamma_q[:, 0, 0] * fin_str.Gamma_q[:, 1, 1] - fin_str.Gamma_q[:, 0, 1] ** 2
        assert float(jnp.max(jnp.abs(dets - 1.0))) < 1e-13


def test_effective_hamiltonian_from_operator_sum_and_composite_guard():
    """EffectiveHubbardHamiltonian.from_operator_sum matches ngsed_effective_matvec to < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        N = 4
        lat = PeriodicLattice.square(2, 2)
        space = SpinSectorSpace.create(N, 2, 2)

        # Build random WeylLangFirsov (W_p = 0 for untwisted OperatorSum match)
        W_x = jnp.asarray(rng.normal(scale=0.3, size=(N, N)))
        W_p = jnp.zeros((N, N), dtype=jnp.float64)
        weyl = WeylLangFirsov(W_x, W_p)
        Delta_R = jnp.asarray(rng.normal(scale=0.2, size=(2 * N,)))
        Gamma_b = jnp.eye(2 * N, dtype=jnp.float64)
        t_bare = lat.hopping_matrix(1.1, A_vec=jnp.array([0.25, -0.3]))
        K_x = 1.8 * jnp.eye(N)
        K_p = 1.8 * jnp.eye(N)
        B_x = 0.75 * jnp.eye(N)
        U_val = 2.6

        H_weyl = EffectiveHubbardHamiltonian.from_weyl(
            weyl, Delta_R, Gamma_b, t_bare, K_x, K_p, B_x, U=U_val, subtract_zpe=False
        )
        mv_ref = ngsed_effective_matvec(space, Delta_R, Gamma_b, weyl, t_bare, K_x, K_p, B_x, U=U_val)

        # Equivalent spin-orbital OperatorSum (including hubbard_onsite, fermion_hopping, density_density, constant)
        op_sum = OperatorSum(
            (
                fermion_quadratic_word(H_weyl.t_mat + jnp.diag(H_weyl.h_n)),
                OperatorWord(kind="hubbard_onsite", sector="exact_fermion", coeff=jnp.asarray(U_val)),
                fermion_density_density_word(H_weyl.V_nn),
            ),
            constant=H_weyl.const_shift,
        )
        H_from_sum = EffectiveHubbardHamiltonian.from_operator_sum(op_sum, N)

        psi = jnp.asarray(rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
        psi = psi / jnp.linalg.norm(psi)
        ket = ExactKet(psi, space)

        H_psi = fock.compile_operator(H_from_sum, space, mode="matvec").matvec(psi.ravel())
        np.testing.assert_allclose(np.asarray(H_psi).reshape(space.shape), np.asarray(mv_ref(psi)), atol=1e-13)
        np.testing.assert_allclose(
            float(jnp.real(jnp.vdot(psi.ravel(), H_psi))),
            float(jnp.real(jnp.vdot(psi, mv_ref(psi)))),
            atol=1e-13,
        )

        # Also test spin-orbital (2N, 2N) fermion_density_density & composite.py partial_contract guard on ExactKet
        bos = BosonGaussian(Delta_R, Gamma_b)
        prod = ProductState((bos, ket))
        H_bf = (
            fermion_quadratic_word(t_bare, sector="exact_fermion")
            + bose_fermi_density_word(B_x)
        )
        eff_sum = prod.partial_contract_terms(H_bf, keep_index=1)
        H_pc = EffectiveHubbardHamiltonian.from_operator_sum(eff_sum, N)
        expected_h = Delta_R[:N] @ B_x
        np.testing.assert_allclose(
            np.asarray(jnp.real(jnp.diag(H_pc.t_mat)) + H_pc.h_n),
            np.asarray(jnp.real(jnp.diag(t_bare)) + expected_h),
            atol=1e-13,
        )


def test_tn_import_is_lazy_without_quimb_loaded():
    """Importing gaussianx and gaussianx.tn must NOT import quimb or cotengra at import time."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, gaussianx, gaussianx.tn; "
                "bad = {'quimb', 'cotengra', 'scipy'} & set(sys.modules); "
                "assert not bad, f'unexpected top-level imports: {bad}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# Test 2 (MPO builder & observable accuracy vs ExactKet — guarded by importorskip)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,sector,use_snake",
    [
        ((2, 2), (2, 2), False),
        ((2, 2), (2, 2), True),
        ((2, 4), (3, 3), True),
    ],
)
def test_mpo_action_and_observables_match_exact_ket(shape, sector, use_snake):
    """MPO action (pre- and post-compression) matches `fock`, and all MPS observables match QuSpin, to < 1e-12."""
    pytest.importorskip("quimb")
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend
    from gaussianx.tn import (
        QuimbMPSBackend,
        QuimbMPSConfig,
        build_effective_hubbard_mpo,
        exact_ket_to_mps,
        mps_to_exact_ket,
        snake_order_2d,
    )

    with jax.enable_x64():
        Lx, Ly = shape
        n_dn, n_up = sector
        lat = PeriodicLattice.square(Lx, Ly)
        N = lat.n_sites
        site_order = snake_order_2d(Lx, Ly) if use_snake else tuple(range(N))

        rng = np.random.default_rng(314 + N + (17 if use_snake else 0))
        space = SpinSectorSpace.create(N, n_dn, n_up)

        # Random nonlocal u_q, v_q, squeezed Gamma_q, nonzero Peierls A_vec
        u_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.3, size=N)))
        v_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.25, size=N)))
        Gamma_q = _random_squeezed_gamma_q(lat, rng)
        Delta_R0 = jnp.asarray([0.18, -0.13], dtype=jnp.float64)
        A_vec = jnp.asarray([0.31, -0.22], dtype=jnp.float64)

        params = effective_hamiltonian_params(
            lat, u_q, v_q, Gamma_q, Delta_R0, U=3.1, omega=1.7, g=0.95, t=1.05
        )
        H_eff = EffectiveHubbardHamiltonian.from_ngsed_params(lat, params, U=3.1, A_vec=A_vec)

        # Random normalized complex ket
        psi = jnp.asarray(rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
        psi = psi / jnp.linalg.norm(psi)
        ket = ExactKet(psi, space)
        ed_be = QuSpinEDBackend(ket.space.n_sites, ket.space.n_dn, ket.space.n_up)
        sector_ket = ed_be.sector_state(ket.psi, ket.space.occ_dn, ket.space.occ_up)

        mps = exact_ket_to_mps(ket, site_order=site_order, cutoff=1e-14)
        ket_rt = mps_to_exact_ket(mps, space, site_order=site_order)
        np.testing.assert_allclose(np.asarray(ket_rt.psi), np.asarray(ket.psi), atol=1e-13)

        # 1. Exact H_mpo |psi> vs to_mps(H_ed |psi>) BEFORE and AFTER compress
        Hpsi_ed = ExactKet(fock.compile_operator(H_eff, space, mode="matvec").matvec(psi.ravel()).reshape(space.shape), space)
        Hpsi_ed_dense = np.asarray(
            exact_ket_to_mps(Hpsi_ed, site_order=site_order, cutoff=0.0).to_dense()
        ).ravel()

        for mpo_cut in (0.0, 1e-12):
            H_mpo = build_effective_hubbard_mpo(
                H_eff, site_order=site_order, penalty=0.0, mpo_cutoff=mpo_cut
            )
            Hpsi_mps = H_mpo.apply(mps)
            diff = np.linalg.norm(np.asarray(Hpsi_mps.to_dense()).ravel() - Hpsi_ed_dense)
            assert diff < 1e-12, f"MPO apply diff={diff} (cutoff={mpo_cut}, shape={shape})"

        # 2. Verify observables (one_rdm, nn_dd/uu/du, P_s_ij, P_bond, dC_ij) match ExactKet to < 1e-12
        mps_be = QuimbMPSBackend(
            N,
            n_dn,
            n_up,
            config=QuimbMPSConfig(max_bond=256, site_order=site_order, mpo_cutoff=1e-13),
        )
        mom_ed = ed_be.moments(sector_ket, H_eff=H_eff)
        mom_mps = mps_be.moments(mps, H_eff=H_eff)

        np.testing.assert_allclose(float(mom_mps.energy), float(mom_ed.energy), atol=1e-12)
        np.testing.assert_allclose(
            float(mps_be.expect_operator(mps, H_eff)), float(mom_ed.energy), atol=1e-12
        )
        np.testing.assert_allclose(np.asarray(mom_mps.one_rdm_dn), np.asarray(mom_ed.one_rdm_dn), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.one_rdm_up), np.asarray(mom_ed.one_rdm_up), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.nn_dd), np.asarray(mom_ed.nn_dd), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.nn_uu), np.asarray(mom_ed.nn_uu), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.nn_du), np.asarray(mom_ed.nn_du), atol=1e-12)

        bonds = [
            (i, int(lat.pos_neighbors[i, alpha]))
            for alpha in range(lat.pos_bond_dirs.shape[0])
            for i in range(N)
        ]
        pairs_ed = ed_be.pair_correlations(sector_ket, bonds=bonds)
        pairs_mps = mps_be.pair_correlations(mps, bonds=bonds)
        np.testing.assert_allclose(np.asarray(pairs_mps.P_s_ij), np.asarray(pairs_ed.P_s_ij), atol=1e-12)
        np.testing.assert_allclose(np.asarray(pairs_mps.P_bond), np.asarray(pairs_ed.P_bond), atol=1e-12)

        dC_ed = ed_be.density_density_time_derivative(sector_ket, H_eff)
        dC_mps = mps_be.density_density_time_derivative(mps, H_eff)
        np.testing.assert_allclose(np.asarray(dC_mps), np.asarray(dC_ed), atol=1e-12)


def test_mpo_noncommuting_weyl_peierls_omega_and_penalty():
    """Exact rank-1 Peierls-omega MPO and quadratic particle-number penalty match `fock` to < 1e-12."""
    pytest.importorskip("quimb")
    from gaussianx.tn import (
        QuimbMPSBackend,
        QuimbMPSConfig,
        build_effective_hubbard_mpo,
        exact_ket_to_mps,
        snake_order_2d,
    )

    with jax.enable_x64():
        rng = np.random.default_rng(777)
        lat = PeriodicLattice.square(2, 2)
        N = lat.n_sites
        site_order = snake_order_2d(2, 2)
        space = SpinSectorSpace.create(N, 2, 2)

        # Non-commuting real-space WeylLangFirsov -> nonzero skew symplectic area peierls_omega!
        W_x = jnp.asarray(rng.normal(scale=0.35, size=(N, N)))
        W_p = jnp.asarray(rng.normal(scale=0.35, size=(N, N)))
        weyl = WeylLangFirsov(W_x, W_p)
        assert float(jnp.max(jnp.abs(weyl.symplectic_area()))) > 0.1

        Delta_R = jnp.asarray(rng.normal(scale=0.2, size=(2 * N,)))
        Gamma_b = jnp.eye(2 * N, dtype=jnp.float64)
        t_bare = lat.hopping_matrix(1.0, A_vec=jnp.array([0.19, -0.27]))
        K = 1.6 * jnp.eye(N)
        B_x = 0.8 * jnp.eye(N)
        H_eff = EffectiveHubbardHamiltonian.from_weyl(
            weyl, Delta_R, Gamma_b, t_bare, K, K, B_x, U=2.4
        )

        psi = jnp.asarray(rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
        psi = psi / jnp.linalg.norm(psi)
        mps = exact_ket_to_mps(ExactKet(psi, space), site_order=site_order, cutoff=1e-14)

        H_psi = fock.compile_operator(H_eff, space, mode="matvec").matvec(psi.ravel()).reshape(space.shape)
        e0 = float(jnp.real(jnp.vdot(psi, H_psi)))
        Hpsi_ed = ExactKet(H_psi, space)
        Hpsi_ed_dense = np.asarray(
            exact_ket_to_mps(Hpsi_ed, site_order=site_order, cutoff=0.0).to_dense()
        ).ravel()

        for mpo_cut in (0.0, 1e-12):
            H_mpo = build_effective_hubbard_mpo(
                H_eff, site_order=site_order, penalty=0.0, mpo_cutoff=mpo_cut
            )
            diff = np.linalg.norm(np.asarray(H_mpo.apply(mps).to_dense()).ravel() - Hpsi_ed_dense)
            assert diff < 1e-12, f"peierls_omega MPO apply diff={diff} (cutoff={mpo_cut})"

        mps_be = QuimbMPSBackend(
            N, 2, 2, config=QuimbMPSConfig(max_bond=64, site_order=site_order, mpo_cutoff=1e-13)
        )
        np.testing.assert_allclose(float(mps_be.expect_operator(mps, H_eff)), e0, atol=1e-12)

        # d<n_i n_j>/dt = 2 Im <psi| n_i n_j T |psi>, where the hopping T carries the density-dependent phases
        zeros = jnp.zeros((N,))
        hopping = EffectiveHubbardHamiltonian(
            t_mat=H_eff.t_mat - jnp.diag(jnp.diag(H_eff.t_mat)), U=jnp.zeros(()), h_n=zeros, V_nn=jnp.zeros((N, N)),
            const_shift=jnp.zeros(()), peierls_omega=H_eff.peierls_omega,
        )
        T_psi = fock.compile_operator(hopping, space, mode="matvec").matvec(psi.ravel()).reshape(space.shape)
        n_tot = space.occ_dn[:, None, :] + space.occ_up[None, :, :]
        dC = jnp.einsum("ab,abi,abj->ij", 2.0 * jnp.imag(jnp.conj(psi) * T_psi), n_tot, n_tot)
        np.testing.assert_allclose(np.asarray(mps_be.density_density_time_derivative(mps, H_eff)), np.asarray(dC), atol=1e-12)

        # Verify quadratic penalty adds exact Lambda * [(N_up - target_up)^2 + (N_dn - target_dn)^2]
        lam_pen = 17.5
        H_pen_same = build_effective_hubbard_mpo(
            H_eff, site_order=site_order, n_dn=2, n_up=2, penalty=lam_pen, mpo_cutoff=1e-13
        )
        H_pen_shift = build_effective_hubbard_mpo(
            H_eff, site_order=site_order, n_dn=1, n_up=3, penalty=lam_pen, mpo_cutoff=1e-13
        )
        from gaussianx.tn.observables import mps_expect_mpo

        np.testing.assert_allclose(mps_expect_mpo(mps, H_pen_same), e0, atol=1e-12)
        np.testing.assert_allclose(mps_expect_mpo(mps, H_pen_shift), e0 + 2.0 * lam_pen, atol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
def test_random_mps_is_normalized_on_long_chains(is_complex):
    """Unscaled Gaussian site tensors overflow the norm past about 500 sites; the state must stay finite and unit."""
    pytest.importorskip("quimb")
    from gaussianx import tn

    mps = tn.random_mps([2, 3] * 600, bond_dim=16, is_complex=is_complex, seed=5)
    assert all(np.isfinite(t.data).all() for t in mps)
    assert abs(mps.norm() - 1.0) < 1e-12
