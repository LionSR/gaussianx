"""Fast `quimb`-backed TN unit tests for Spin–Boson NGSMPS & TD-NGSMPS on the Rabi–Hubbard model (`arXiv:2110.03227`).

Skipped automatically when `quimb` is absent; runs in `< 35 s` when installed:
- Exact conditional Weyl pullback energy, MPO expectation, observables, and Z2 parity projection vs `gaussianx.fock` (< 1e-12) on N=2;
- Equilibrium `solve_spin_boson_ngsmps_ground` variational bound & accuracy vs `fock` on N=2, 4 across g/g_c^mf in {0.5, 1.0, 1.8};
- Real-time moving-frame `evolve_spin_boson_td_ngsmps` energy/purity conservation & accuracy vs `fock` and HP on N=2, 4 (with negative delta_k < 0), plus N=16 unbounded-phonon smoke test.
"""

from functools import partial

import pytest

qtn = pytest.importorskip("quimb.tensor")

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx import fock
from gaussianx.tn import (
    SpinBosonNGSMPSState,
    evolve_spin_boson_td_ngsmps,
    mps_expect_mpo,
    pullback_spin_hamiltonian_mpo,
    solve_spin_boson_ngsmps_ground,
    spin_boson_observables,
    z2_projected_observables,
)

rh = ng.rabi_hubbard


def _two_ions(g_khz):
    """Two ions 5.266 um apart, driven so that the collective modes have opposite signs."""
    return rh.rabi_hubbard_ion_chain((5.266,), 2.4422, 31.25, -27.25, rh.TWO_PI * g_khz)


def test_exact_conditional_weyl_pullback_and_z2_projection_vs_fock_n2():
    """Exact conditional Weyl pullback and Z2 parity projection match `gaussianx.fock` to < 1e-12 on N=2."""
    with jax.enable_x64():
        sys2 = _two_ions(5.0)
        rng = np.random.default_rng(77)

        # 1. General complex non-TRS state (displaced, squeezed, nonlocal lam_x & lam_p -> omega != 0)
        psi_s_vec = rng.normal(size=4) + 1j * rng.normal(size=4)
        psi_s_vec /= np.linalg.norm(psi_s_vec)
        mps2 = qtn.MatrixProductState.from_dense(psi_s_vec, dims=[2, 2])
        DR = jnp.array(rng.normal(scale=0.10, size=4))
        A = rng.normal(scale=0.08, size=(4, 4))
        sig = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
        S_sp = np.asarray(jax.scipy.linalg.expm(0.5 * (A + A.T) @ sig))
        Gb = jnp.array(S_sp @ S_sp.T)
        lx = jnp.array(rng.normal(scale=0.08, size=(2, 2)))
        lp = jnp.array(rng.normal(scale=0.08, size=(2, 2)))

        st2 = SpinBosonNGSMPSState(mps2, DR, Gb, lx, lp, 0.0)
        obs2 = spin_boson_observables(st2, sys2)
        e_mpo2 = mps_expect_mpo(mps2, pullback_spin_hamiltonian_mpo(sys2, DR, Gb, lx, lp))

        bos_sp = fock.BosonFock(2, 20)
        spin_sp = fock.SpinFock(2)
        psi_b_fock = fock.state_vector(ng.vqs.BosonGaussian(DR, Gb), bos_sp)
        x_ops, p_ops = bos_sp.quadrature_ops()
        sx_ops, _, sz_ops = spin_sp.spin_ops(pauli=True)
        S_gen = sum(
            0.5 * jnp.kron(sx_ops[j], float(lx[l, j]) * p_ops[l] - float(lp[l, j]) * x_ops[l])
            for l in range(2)
            for j in range(2)
        )
        U_fock = jax.scipy.linalg.expm(-1j * S_gen)
        Psi_f = U_fock @ jnp.kron(jnp.asarray(psi_s_vec), psi_b_fock)
        _, H_fock, cuts, V_m = rh.rabi_hubbard_fock_operator(sys2, cutoff=20, mode_basis="local")
        e_fock = float(jnp.real(fock.expect(H_fock, Psi_f)))
        sz_f, sx_f, cxx_f, nloc_f, ncol_f, tail_f, _ = rh.rabi_hubbard_fock_observables(
            Psi_f, 2, cuts, V_m, "local", compute_corr=True
        )
        assert tail_f < 1e-13
        np.testing.assert_allclose(obs2.energy, e_fock, atol=1e-12)
        np.testing.assert_allclose(e_mpo2, e_fock, atol=1e-12)
        np.testing.assert_allclose(obs2.sigma_z, sz_f, atol=1e-12)
        np.testing.assert_allclose(obs2.sigma_x, sx_f, atol=1e-12)
        np.testing.assert_allclose(obs2.corr_xx, cxx_f, atol=1e-12)
        np.testing.assert_allclose(obs2.n_local, nloc_f, atol=1e-12)
        np.testing.assert_allclose(obs2.n_collective, ncol_f, atol=1e-12)

        # 2. Exact TRS Z2 parity projection matches Fock (I + P_tot)|Psi> to < 1e-12
        psi_r = rng.normal(size=4)
        psi_r /= np.linalg.norm(psi_r)
        mps_r = qtn.MatrixProductState.from_dense(psi_r, dims=[2, 2])
        dx = jnp.array(rng.normal(scale=0.20, size=2))
        L = rng.normal(scale=0.12, size=(2, 2))
        Gpp = jnp.array(np.eye(2) + 0.15 * (L @ L.T))
        Gxx = jnp.linalg.inv(Gpp)
        DR_trs = jnp.concatenate([dx, jnp.zeros(2)])
        Gb_trs = jnp.block([[Gxx, jnp.zeros((2, 2))], [jnp.zeros((2, 2)), Gpp]])
        lp_zero = jnp.zeros((2, 2))
        st_trs = SpinBosonNGSMPSState(mps_r, DR_trs, Gb_trs, lx, lp_zero, 0.0)
        obs_ev, ov = z2_projected_observables(st_trs, sys2)

        psi_b_trs = fock.state_vector(ng.vqs.BosonGaussian(DR_trs, Gb_trs), bos_sp)
        S_trs = sum(
            0.5 * jnp.kron(sx_ops[j], float(lx[l, j]) * p_ops[l])
            for l in range(2)
            for j in range(2)
        )
        Psi_sb = jax.scipy.linalg.expm(-1j * S_trs) @ jnp.kron(
            jnp.asarray(psi_r, dtype=jnp.complex128), psi_b_trs
        )
        P_tot = jnp.kron((-sz_ops[0]) @ (-sz_ops[1]), bos_sp.parity_op().astype(jnp.complex128))
        Psi_even = Psi_sb + P_tot @ Psi_sb
        Psi_even = Psi_even / jnp.linalg.norm(Psi_even)
        e_ev_f = float(jnp.real(fock.expect(H_fock, Psi_even)))
        sz_ev_f, _, cxx_ev_f, nloc_ev_f, ncol_ev_f, _, _ = rh.rabi_hubbard_fock_observables(
            Psi_even, 2, cuts, V_m, "local", compute_corr=True
        )
        np.testing.assert_allclose(obs_ev.energy, e_ev_f, atol=1e-12)
        np.testing.assert_allclose(obs_ev.sigma_z, sz_ev_f, atol=1e-12)
        np.testing.assert_allclose(obs_ev.corr_xx, cxx_ev_f, atol=1e-12)
        np.testing.assert_allclose(obs_ev.n_local, nloc_ev_f, atol=1e-12)
        np.testing.assert_allclose(obs_ev.n_collective, ncol_ev_f, atol=1e-12)
        assert abs(ov) < 1.0


def test_phonons_follow_one_ion_at_strong_coupling_and_even_parity():
    """The other ions then keep the energy of their transverse fields. The start for weak coupling ends 5% higher."""
    with jax.enable_x64():
        chain = rh.rabi_hubbard_uniform_chain(4, 0.0)
        solve = partial(
            solve_spin_boson_ngsmps_ground, chain.with_g(1.6 * chain.g_c_mf), max_bond=16, z2_symmetric=True
        )
        state = solve().checked().value
        displacements = jnp.sort(jnp.linalg.norm(state.lam_x, axis=0))
        assert displacements[-1] > 50.0 * displacements[-2]
        assert state.energy < 1.04 * solve(multi_start=False).checked().objective


def test_equilibrium_ngsmps_ground_variational_bound_and_accuracy_n2_n4():
    """Equilibrium NGSMPS satisfies variational bound and tracks exact Fock on N=2 and N=4 across QPT."""
    with jax.enable_x64():
        # N=2 ion chain across g / g_c^mf in {0.5, 1.0, 1.8}
        base2 = rh.rabi_hubbard_ion_chain((5.262,), 2.4577, 88.0, -32.5, 0.0)
        gc2 = base2.g_c_mf
        for ratio in (0.5, 1.0, 1.8):
            sys = base2.with_g(ratio * gc2)
            ex = rh.exact_rabi_hubbard_fock_ground(
                sys, mode_basis="collective", mode_cutoffs=(56, 8)
            )
            st = solve_spin_boson_ngsmps_ground(
                sys, max_bond=16, z2_symmetric=False, multi_start=True, tol=1e-7
            ).checked().value
            obs_ev, _ = z2_projected_observables(st, sys)
            # Variational bound (accounting for negligible Fock tail when converged)
            assert obs_ev.energy >= ex.energy - 1e-4
            assert st.energy >= obs_ev.energy - 1e-10
            rel_err = abs(obs_ev.energy - ex.energy) / abs(ex.energy)
            assert rel_err < 5e-4, f"N=2 g/gc={ratio}: rel_err={rel_err:.2e}"
            np.testing.assert_allclose(obs_ev.sigma_z, ex.sigma_z, atol=0.02)

        # N=4 uniform chain across QPT (below & above g_c^mf)
        u4 = rh.rabi_hubbard_uniform_chain(4, 0.0)
        gc4 = u4.g_c_mf
        for ratio, cuts in ((0.5, (14, 4, 4, 4)), (1.0, (18, 4, 4, 4))):
            sys = u4.with_g(ratio * gc4)
            ex = rh.exact_rabi_hubbard_fock_ground(sys, mode_basis="collective", mode_cutoffs=cuts)
            st = solve_spin_boson_ngsmps_ground(
                sys, max_bond=16, z2_symmetric=False, multi_start=True, tol=1e-7
            ).checked().value
            obs_ev, _ = z2_projected_observables(st, sys)
            assert obs_ev.energy >= ex.energy - 1e-3
            rel_err = abs(obs_ev.energy - ex.energy) / abs(ex.energy)
            assert rel_err < 5e-4, f"N=4 g/gc={ratio}: rel_err={rel_err:.2e}"
            np.testing.assert_allclose(
                np.abs(obs_ev.corr_xx[1, 2]), np.abs(ex.corr_xx[1, 2]), atol=0.015
            )


def test_realtime_td_ngsmps_n2_n4_and_n16_smoke():
    """TD-NGSMPS conserves energy/purity with negative delta_k < 0, beats HP at strong coupling, and runs N=16 cleanly."""
    with jax.enable_x64():
        # 1. N=2 strong coupling g = 2*pi*7 kHz (negative delta_0 = -29.25 kHz) vs exact Fock
        s2 = _two_ions(7.0)
        ex2 = rh.exact_rabi_hubbard_fock_dynamics(
            s2, t_max=0.2, n_steps=100, cutoff=10, mode_basis="local"
        )
        td2 = evolve_spin_boson_td_ngsmps(
            s2, t_max=0.2, n_steps=100, max_bond=8, boson_substeps=4, integrator="midpoint"
        )
        assert float(jnp.max(td2.purity_defect)) < 1e-12
        assert float(jnp.max(jnp.abs(td2.energy - td2.energy[0]))) < 0.08
        np.testing.assert_allclose(td2.sigma_z[:, 0], ex2.sigma_z[:, 0], atol=0.08)
        np.testing.assert_allclose(td2.n_local[:, 0], ex2.n_local[:, 0], atol=0.03)

        # 2. N=4 strong coupling g = 2*pi*6 kHz (two negative modes delta_0, delta_1 < 0):
        #    TD-NGSMPS stays physical & tracks exact Fock while HP diverges past -1 by t = 50 us
        s4 = rh.rabi_hubbard_ion_chain(
            (6.536, 6.113, 6.536), 2.4607, 31.28, -27.28, rh.TWO_PI * 6.0
        )
        ex4 = rh.exact_rabi_hubbard_fock_dynamics(
            s4, t_max=0.1, n_steps=50, mode_basis="collective", mode_cutoffs=(4, 16, 6, 4)
        )
        td4 = evolve_spin_boson_td_ngsmps(
            s4, t_max=0.1, n_steps=50, max_bond=16, boson_substeps=4, integrator="strang"
        )
        hp4 = rh.holstein_primakoff_dynamics(s4, td4.times)
        assert float(jnp.max(td4.purity_defect)) < 1e-12
        assert float(jnp.max(jnp.abs(td4.energy - td4.energy[0]))) < 0.2
        assert float(jnp.min(td4.sigma_z)) >= -1.0 - 1e-9
        assert float(jnp.max(td4.sigma_z)) <= 1.0 + 1e-9
        err_td = float(jnp.mean(jnp.abs(td4.sigma_z - ex4.sigma_z)))
        err_hp = float(jnp.mean(jnp.abs(hp4.sigma_z - ex4.sigma_z)))
        assert err_td < 0.06
        assert err_td < 0.05 * err_hp

        # 3. N=16 unbounded-phonon smoke test (zero phonon cutoff, modes of both signs)
        s16 = rh.rabi_hubbard_ion_chain((5.6,) * 15, 2.47, 65.0, -61.0, rh.TWO_PI * 6.0)
        assert float(s16.delta_k[0]) < 0.0 < float(s16.delta_k[-1])
        td16 = evolve_spin_boson_td_ngsmps(
            s16, t_max=0.008, n_steps=4, max_bond=16, mpo_cutoff=1e-9, boson_substeps=4
        )
        assert td16.sigma_z.shape == (5, 16)
        assert td16.n_collective.shape == (5, 16)
        assert bool(jnp.all(jnp.isfinite(td16.sigma_z)))
        assert bool(jnp.all(jnp.isfinite(td16.n_collective)))
        assert float(jnp.max(td16.purity_defect)) < 1e-12
        # Central ions depolarize faster than strongly detuned edge ions
        assert float(td16.sigma_z[-1, 7]) < float(td16.sigma_z[-1, 0])


def test_dicke_pullback_mpo_matches_dressed_energy():
    """One shared mode (N_b = 1): the pullback MPO and the dressed observables give one energy."""
    with jax.enable_x64():
        system = ng.operator.SpinBosonSystem(
            jnp.array([1.0, 0.8, 1.2]), jnp.array([[0.9]]), jnp.array([[0.3, -0.2, 0.5]])
        )
        rng = np.random.default_rng(5)
        psi = rng.normal(size=8) + 1j * rng.normal(size=8)
        mps = qtn.MatrixProductState.from_dense(psi / np.linalg.norm(psi), dims=[2, 2, 2])
        DR = jnp.array([0.2, -0.1])
        Gb = jnp.array([[1.3, 0.2], [0.2, (1 + 0.2**2) / 1.3]])
        lx, lp = jnp.array([[0.3, -0.4, 0.1]]), jnp.array([[0.2, 0.1, -0.3]])
        state = SpinBosonNGSMPSState(mps, DR, Gb, lx, lp, 0.0)
        energy = mps_expect_mpo(mps, pullback_spin_hamiltonian_mpo(system, DR, Gb, lx, lp))
        np.testing.assert_allclose(energy, spin_boson_observables(state, system).energy, atol=1e-12)
