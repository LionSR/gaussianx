r"""Unit tests for Layer-3 non-Gaussianity diagnostics, `dephasing_wire` (`2004.07797`), and `impurity_rank` (`1609.00735`)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx import fock, operator, vqs
from gaussianx.models import dephasing_wire as dw
from gaussianx.models import impurity_rank as ir
from gaussianx.observable import non_gaussianity as ng_obs


def _slater_rho0_from_C(C0: jax.Array, space: fock.FermionFock) -> jax.Array:
    """Build exact pure Fock density matrix rho0 = |psi><psi| matching normal projector C0."""
    evals, U = jnp.linalg.eigh(0.5 * (C0 + C0.conj().T))
    occ_orb = U[:, evals > 0.5].conj()
    psi = fock.state_vector(vqs.SlaterKet(occ_orb), space)
    return jnp.outer(psi, psi.conj())


def _exact_wire(params: dw.DephasingWireParams, rho0: jax.Array, times: np.ndarray | None):
    """Exact two-point functions, cumulants and relative entropies; without `times`, those of the steady state."""
    qutip = pytest.importorskip("qutip")
    L = params.n_sites
    H, jumps = params.lindblad_operators([qutip.fdestroy(L, j) for j in range(L)])
    if times is None:
        states = [qutip.steadystate(H, jumps)]
    else:
        options = {"method": "vern9", "atol": 1e-14, "rtol": 1e-13}
        states = qutip.mesolve(H, qutip.Qobj(np.asarray(rho0), dims=H.dims), times, jumps, options=options).states
    results = [
        ng_obs.fock_non_gaussianity_diagnostics(jnp.asarray(rho.full()), fock.FermionFock(L), normal_only=True)
        for rho in states
    ]
    return (
        np.stack([d.two_pt for d in results]),
        np.stack([d.cumulant.cumulant for d in results]),
        np.stack([d.relative_entropy for d in results]),
    )


def test_relative_entropy_and_wick_cumulant_on_pure_and_mixed_gaussian_states():
    """S(rho || rho_G) = 0 (< 1e-13) and G = 0 (< 1e-14) on pure Slater, pure paired HFB, and thermal Gaussian states."""
    with jax.enable_x64():
        L = 4
        space = fock.FermionFock(L)

        # 1. Pure normal Slater determinant
        C0 = dw.fermi_sea_initial_C(L, k_F=math.pi / 2.0, periodic=True)
        rho_slater = _slater_rho0_from_C(C0, space)
        d_sl = ng_obs.fock_non_gaussianity_diagnostics(rho_slater, space)
        assert float(d_sl.relative_entropy) < 1.0e-13
        assert float(d_sl.state_entropy) < 1.0e-13
        assert d_sl.cumulant is not None
        assert float(d_sl.cumulant.frobenius_norm) < 1.0e-14
        np.testing.assert_allclose(d_sl.two_pt, C0, atol=1.0e-14)

        # 2. Pure paired HFB state (exact ground state of critical Majorana chain H_0)
        ket_hfb = ir.critical_majorana_free_hfb_ket(L)
        psi_hfb = fock.state_vector(ket_hfb, space)
        d_hfb = ng_obs.fock_non_gaussianity_diagnostics(psi_hfb, space, normal_only=False)
        assert float(d_hfb.relative_entropy) < 1.0e-13
        assert d_hfb.cumulant is not None
        assert float(d_hfb.cumulant.frobenius_norm) < 1.0e-14
        assert float(jnp.max(d_hfb.majorana_excitation_spectrum)) < 1.0e-13

        # 3. Mixed thermal Gaussian state rho_G = exp(-beta H_0) / Z
        h_mat = jnp.array(
            [
                [0.2, -1.0, 0.0, -0.4],
                [-1.0, -0.3, -1.0, 0.0],
                [0.0, -1.0, 0.5, -1.0],
                [-0.4, 0.0, -1.0, -0.1],
            ],
            dtype=jnp.float64,
        )
        H0_fock = fock.compile_operator(operator.fermion_quadratic_word(h_mat), space)
        beta = 1.3
        rho_th = fock.expm_herm(H0_fock, -beta)
        rho_th = rho_th / jnp.trace(rho_th)
        d_th = ng_obs.fock_non_gaussianity_diagnostics(rho_th, space, normal_only=True)
        assert float(d_th.state_entropy) > 0.5
        assert float(d_th.relative_entropy) < 1.0e-13
        assert d_th.cumulant is not None
        assert float(d_th.cumulant.frobenius_norm) < 1.0e-14


@pytest.mark.parametrize("L", [3, 4])
def test_dephasing_wire_local_hierarchy_matches_exact_fock_lindblad(L: int):
    """2-point and 4-point cumulant hierarchy match exact Fock Lindblad to < 1e-11 on L=3,4."""
    with jax.enable_x64():
        params = dw.DephasingWireParams.local_dephasing_chain(
            L, J=1.0, gamma=1.4, impurity_site=0, periodic=True
        )
        C0 = dw.fermi_sea_initial_C(L, k_F=math.pi / 2.0, periodic=True)
        space = fock.FermionFock(L)
        rho0 = _slater_rho0_from_C(C0, space)

        dt = 0.0025
        n_steps = 200
        times = dt * np.arange(0, n_steps + 1, 50)
        C_exact, G_exact, relative_entropy = _exact_wire(params, rho0, times)
        _, C_hier, G_hier = dw.evolve_four_point_cumulant(
            params, C0, None, dt, n_steps, stride=50, integrator="gl4"
        )

        np.testing.assert_allclose(C_hier, C_exact, atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(G_hier, G_exact, atol=1.0e-11, rtol=1.0e-11)

        # Dephasing strictly generates non-Gaussianity from a Gaussian initial state
        assert float(relative_entropy[0]) < 1.0e-13
        assert float(relative_entropy[-1]) > 1.0e-3
        assert np.linalg.norm(G_exact[-1]) > 1.0e-2

        # Fast O(L^2) and O(L^4) chain propagators match general hierarchy to < 1e-14
        _, _, C_fast = dw.evolve_local_dephasing_chain_two_point(
            L, 1.4, C0, dt, n_steps, stride=n_steps, integrator="gl4"
        )
        _, _, G_fast = dw.evolve_local_dephasing_chain_four_point(
            L, 1.4, C0, dt, n_steps, stride=n_steps, integrator="gl4"
        )
        np.testing.assert_allclose(C_fast, C_hier[-1], atol=1.0e-14)
        np.testing.assert_allclose(G_fast, G_hier[-1], atol=1.0e-14)


def test_boundary_driven_dephasing_wire_dynamics_and_exact_ness():
    """Boundary-driven bulk-dephasing hierarchy and NESS match exact L=3 Fock Lindblad."""
    with jax.enable_x64():
        L = 3
        params = dw.DephasingWireParams.boundary_driven_chain(
            L,
            J=1.0,
            gamma=1.2,
            gamma_L_plus=1.1,
            gamma_L_minus=0.2,
            gamma_R_plus=0.25,
            gamma_R_minus=0.95,
        )
        C0 = dw.fermi_sea_initial_C(L, k_F=math.pi / 2.0, periodic=False)
        space = fock.FermionFock(L)
        rho0 = _slater_rho0_from_C(C0, space)

        # Short-time dynamics match (< 1e-11)
        C_exact, G_exact, _ = _exact_wire(params, rho0, 0.0025 * np.arange(0, 121, 40))
        _, C_dyn, G_dyn = dw.evolve_four_point_cumulant(
            params, C0, None, 0.0025, 120, stride=40, integrator="gl4"
        )
        np.testing.assert_allclose(C_dyn, C_exact, atol=1.0e-12)
        np.testing.assert_allclose(G_dyn, G_exact, atol=1.0e-11)

        # Exact NESS solvers (2-point & 4-point cumulant) match stationary Fock Lindblad
        C_ness = dw.solve_two_point_ness(params)
        G_ness = dw.solve_four_point_cumulant_ness(params, C_ness)
        assert float(jnp.linalg.norm(dw.two_point_rhs(C_ness, params))) < 1.0e-13
        assert (
            float(jnp.linalg.norm(dw.four_point_cumulant_rhs((C_ness, G_ness), params)[1]))
            < 1.0e-11
        )
        C_steady, G_steady, relative_entropy = _exact_wire(params, rho0, None)
        np.testing.assert_allclose(C_ness, C_steady[0], atol=1.0e-10)
        np.testing.assert_allclose(G_ness, G_steady[0], atol=1.0e-10)
        assert float(relative_entropy[0]) > 1.0e-4

        # Uniform current across all bonds in bulk NESS
        currents = dw.bond_current(C_ness, params.h)
        np.testing.assert_allclose(currents, currents[0], atol=1.0e-12)
        assert float(currents[0]) > 0.0


def test_dolgirev_analytic_ness_and_spectral_sum_rule():
    """Exact analytic Eq. (S18)-(S19) consistency and local DOS normalization sum rule."""
    with jax.enable_x64():
        for gamma in (0.5, 1.0, 4.0, 15.0):
            n0_eq18 = float(dw.local_dephasing_ness_density_origin(gamma, k_F=math.pi / 4.0))
            n0_eq19 = float(
                dw.local_dephasing_ness_density_profile(
                    jnp.array([0.0]), gamma=gamma, k_F=math.pi / 4.0, n_quad=160
                )[0]
            )
            np.testing.assert_allclose(n0_eq19, n0_eq18, atol=1.0e-6)

        # Spectral sum rule: int_{-infty}^{infty} nu_0(omega) d omega = 1
        # Split cleanly at band edges omega = +-2J to remove square-root kinks:
        #   in-band: omega = 2 sin(u), u in [-pi/2, pi/2]
        #   out-of-band tails (symmetric): omega = 2 cosh(v), v = tan(theta), theta in [0, pi/2)
        gl_in = ng.quadrature.QuadratureGrid.gauss_legendre(128, -0.5 * math.pi, 0.5 * math.pi)
        w_in = 2.0 * jnp.sin(gl_in.nodes)
        int_in = float(
            jnp.sum(
                gl_in.weights * 2.0 * jnp.cos(gl_in.nodes) * dw.local_dephasing_local_dos(w_in, gamma=1.5, J=1.0, mu=0.0)
            )
        )
        gl_out = ng.quadrature.QuadratureGrid.gauss_legendre(128, 1.0e-7, 0.5 * math.pi - 1.0e-5)
        v = jnp.tan(gl_out.nodes)
        dv = gl_out.weights / (jnp.cos(gl_out.nodes) ** 2)
        v_safe = jnp.minimum(v, 100.0)
        w_out = 2.0 * jnp.cosh(v_safe)
        dw_dv = 2.0 * jnp.sinh(v_safe)
        dos_out = jnp.where(v > 80.0, 0.0, dw.local_dephasing_local_dos(w_out, gamma=1.5, J=1.0, mu=0.0))
        int_out = 2.0 * float(jnp.sum(dv * dw_dv * dos_out))
        np.testing.assert_allclose(int_in + int_out, 1.0, atol=1.0e-10)


def test_momentum_strang_matches_rk4_and_batches_over_dephasing_rate():
    """The split-step momentum distribution follows the RK4 master equation, conserves particles and batches over gamma."""
    with jax.enable_x64():
        # Twenty sites at k_F = pi/4 fill the closed shell |m| <= 2, so the Fermi sea is unique.
        N, dt, n_steps, stride = 20, 0.01, 400, 100
        gammas = jnp.asarray([0.0, 1.0, 6.0])
        sweep = jax.jit(jax.vmap(lambda g: dw.evolve_local_dephasing_momentum_strang(N, g, dt, n_steps, stride=stride)))
        times, n0, ks, nk = sweep(gammas)
        assert nk.shape == (3, n_steps // stride + 1, N)
        np.testing.assert_allclose(np.asarray(nk.sum(axis=-1)), 5.0, atol=1e-11)
        # Without dephasing the Fermi sea is stationary.
        np.testing.assert_allclose(np.asarray(nk[0]), np.asarray(nk[0, :1]).repeat(nk.shape[1], axis=0), atol=1e-12)

        C0 = dw.fermi_sea_initial_C(N, periodic=True)
        fourier = jnp.exp(-1j * jnp.outer(jnp.arange(N), ks[0])) / math.sqrt(N)
        for i, g in enumerate(np.asarray(gammas)):
            _, diag, C_end = dw.evolve_local_dephasing_chain_two_point(N, float(g), C0, dt, n_steps, stride=stride)
            np.testing.assert_allclose(np.asarray(n0[i]), np.asarray(diag[:, 0]), atol=2e-5)
            nk_end = jnp.real(jnp.sum(fourier.conj() * (C_end @ fourier), axis=0))
            np.testing.assert_allclose(np.asarray(nk[i, -1]), np.asarray(nk_end), atol=2e-5)
        # Dephasing moves weight out of the Fermi pocket.
        pocket = np.asarray(nk[0, 0]) > 0.5
        assert float(nk[1, -1][pocket].sum()) < 5.0 - 0.05


def test_stochastic_unraveling_is_exact_without_noise_and_compiles_once():
    """The trajectory average is Gaussian at gamma = 0, matches the master equation, and reuses one compiled kernel."""
    with jax.enable_x64():
        N, dt, n_steps = 20, 0.05, 80
        free = dw.evolve_local_dephasing_sse(N, 0.0, dt, n_steps, 8, stride=20, chunk_size=4)
        np.testing.assert_allclose(np.asarray(free.n0_mean), 0.25, atol=1e-12)
        np.testing.assert_allclose(np.asarray(free.delta_lr_mean), np.asarray(free.delta_lr_gauss), atol=1e-12)
        assert float(jnp.max(free.pi_norm_traj)) < 1e-12

        compiled = dw._sse_moments._cache_size()
        C0 = dw.fermi_sea_initial_C(N, periodic=True)
        for seed, gamma in enumerate((0.5, 1.0, 2.0)):
            sse = dw.evolve_local_dephasing_sse(N, gamma, dt, n_steps, 4096, stride=20, chunk_size=512, seed=seed)
            _, diag, _ = dw.evolve_local_dephasing_chain_two_point(N, gamma, C0, dt / 2, 2 * n_steps, stride=40)
            # The standard error of the noise average over 4096 trajectories is below 3e-3.
            np.testing.assert_allclose(np.asarray(sse.n0_mean), np.asarray(diag[:, 0]), atol=1.2e-2)
            assert float(sse.pi_norm_traj[-1]) > 1e-2
        assert dw._sse_moments._cache_size() == compiled + 1


def test_zolotarev_rational_sqrt_accuracy_and_bounds():
    """Pure-JAX AGM/Landen Zolotarev approximation equioscillates and obeys Lemma 2 bounds."""
    with jax.enable_x64():
        for omega in (1.0e-6, 1.0e-4, 1.0e-2):
            for d in (4, 8, 12):
                p = ir.zolotarev_sqrt_params(omega, d)
                # Equioscillation at endpoints x = omega and x = 1
                val_w = float(ir.zolotarev_sqrt_eval(jnp.asarray(omega), p))
                val_1 = float(ir.zolotarev_sqrt_eval(jnp.asarray(1.0), p))
                err_w = abs(1.0 - val_w / math.sqrt(omega))
                err_1 = abs(1.0 - val_1)
                np.testing.assert_allclose(err_w, err_1, rtol=1.0e-6, atol=1.0e-13)

                r_emp = float(ir.zolotarev_sqrt_error(omega, d))
                r_bnd = float(ir.zolotarev_theoretical_bound(omega, d, tight=True))
                assert r_emp <= r_bnd * (1.0 + 1.0e-9)
        assert float(ir.zolotarev_sqrt_error(1.0e-2, 12)) < 1.0e-13


@pytest.mark.slow
def test_bravyi_gosset_bath_compression_and_gaussian_sum_rank_convergence():
    """Exact bath_natural_orbitals reconstruction, exponential decay, and monotonic GaussianSum convergence."""
    with jax.enable_x64():
        # 1. Bravyi-Gosset Eq. (175) exact Fock verification for n=8
        sp8 = fock.FermionFock(8)
        for U, ref_e in ((1.0, -10.009325), (8.0, -9.890108), (64.0, -9.812209)):
            H_bg = ir.critical_majorana_impurity_hamiltonian(8, U)
            E_ex, _ = fock.ground_state(fock.compile_operator(H_bg, sp8))
            np.testing.assert_allclose(float(E_ex), ref_e, atol=1.0e-6)

        # 2. SIAM L=5 bath_natural_orbitals exact reconstruction & exponential spectrum decay
        L = 5
        h_s, V_s, H_s = ir.siam_chain_hamiltonian(L, U=4.0, V=0.6)
        sp_s = fock.FermionFock(2 * L, n_particles=(2, 2))
        E_siam, psi_siam = fock.ground_state(fock.compile_operator(H_s, sp_s))
        diag_s = ng_obs.fock_non_gaussianity_diagnostics(
            psi_siam, sp_s, impurity_indices=(0, L), compute_four_point=False
        )
        assert float(diag_s.relative_entropy) > 1.0e-2

        bno = ng_obs.bath_natural_orbitals(diag_s.two_pt, impurity_indices=(0, L), tol=1.0e-12)
        exc = np.asarray(bno.excitation_spectrum)
        # Sorted descending and decaying by > 3 orders of magnitude across bath modes
        assert np.all(exc[:-1] >= exc[1:] - 1.0e-14)
        assert exc[0] > 1.0e-2 and exc[-1] < 1.0e-4

        # Compressed ground-state energy converges monotonically to exact energy (< 1e-13 at full k)
        errs_k = [
            float(ir.compressed_impurity_fock_energy(h_s, V_s, bno, k, n_particles_total=4) - E_siam)
            for k in (0, 2, 4, 6, 8)
        ]
        assert errs_k[0] > errs_k[2] > errs_k[4]
        assert abs(errs_k[-1]) < 1.0e-13

        # 3. Monotonic GaussianSum variational error decrease across ranks M = 1, 2, 4
        bench_m = ir.bravyi_gosset_impurity_benchmark(
            6,
            8.0,
            ranks=(1, 2, 4),
            model="majorana",
            max_steps=80,
            seed=3,
            compute_exact_fock=True,
        )
        assert bench_m.aux["exact_energy"] is not None
        errs_m = np.asarray(bench_m.aux["rank_energies"]) - bench_m.aux["exact_energy"]
        assert errs_m[0] > 1.0e-3
        assert errs_m[1] < 1.0e-2 * errs_m[0]
        assert errs_m[2] <= errs_m[1] + 1.0e-12
        assert errs_m[2] < 1.0e-7

        bench_s = ir.bravyi_gosset_impurity_benchmark(
            8,
            4.0,
            ranks=(1, 2, 4),
            model="siam",
            V_hyb=0.6,
            max_steps=80,
            seed=5,
            compute_exact_fock=True,
        )
        assert bench_s.aux["exact_energy"] is not None
        errs_s = np.asarray(bench_s.aux["rank_energies"]) - bench_s.aux["exact_energy"]
        assert errs_s[0] >= errs_s[1] - 1.0e-12 >= errs_s[2] - 1.0e-12
        assert errs_s[2] < 1.0e-3
