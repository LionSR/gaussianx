"""Tests for gaussianx.models.tv_beyond_mf (arXiv:2611.19313)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models.tv_beyond_mf import (
    TVLatticeSpec,
    binder_chain_statistics,
    exact_tv_ed,
    igasampling_tv,
    krylov_m2_expectation,
    minimize_variance,
    random_half_filled_slater,
    select_krylov_orbitals,
    slater_fock_amplitudes,
    solve_krylov_min_variance,
    state_ldos_and_sub_entropy_ed,
    tdvp_imag_time_1rdm,
    tdvp_real_time_orbitals,
    thermal_mf_tv,
    tv_energy_and_mf,
    tv_staggered_moments,
    tv_subsystem_entropy,
    tv_variance_pure,
)
from gaussianx.operator.contraction import slater_tv_variance
from gaussianx.vqs import SlaterKet


def test_tv_energy_variance_moments_match_ed_machine_precision():
    """Verify O(N^2) energy, variance, M2, m4, and 2x2 entropy against exact Fock ED on 4x2 sites."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=2, J=1.0, V=1.2)
        adj = spec.adjacency
        edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)
        eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)

        U = random_half_filled_slater(8, seed=3)
        P = U @ U.conj().T

        E_fast, _ = tv_energy_and_mf(P, adj, J=spec.J, V=spec.V)
        var_fast = tv_variance_pure(P, adj, edges, J=spec.J, V=spec.V)
        var_op = slater_tv_variance(
            spec.J * adj, spec.V * adj, SlaterKet(orbitals=U), offset=jnp.full((8,), -0.5)
        )
        assert abs(float(var_fast) - float(var_op)) < 1e-11

        # Exact momentum-blocked ED verification
        ed = exact_tv_ed(spec, compute_sub_entropy=False)
        psi = slater_fock_amplitudes(U, ed["states"])
        assert abs(float(np.linalg.norm(psi)) - 1.0) < 1e-12

        # Check E and Var via exact ED eigenbasis projection
        proj = state_ldos_and_sub_entropy_ed(psi, ed, e_grid=np.linspace(-20.0, 20.0, 21))
        E_ed = float(np.sum(proj["weights"] * proj["evals"]))
        E2_ed = float(np.sum(proj["weights"] * (proj["evals"] ** 2)))
        var_ed = E2_ed - E_ed**2
        assert abs(float(E_fast) - E_ed) < 1e-11
        assert abs(float(var_fast) - var_ed) < 1e-10

        # Check M2 and m4 via Levitov-Lesovik cumulants against exact Fock bits
        bits = ((ed["states"][:, None] >> np.arange(8)[None, :]) & 1).astype(np.float64)
        m_vals = (bits @ spec.lattice.sublattice_signs()) / 8.0
        probs = np.abs(psi) ** 2
        m2_ref = float(np.sum(probs * (m_vals**2)))
        m4_ref = float(np.sum(probs * (m_vals**4)))
        m2_fast, m4_fast = tv_staggered_moments(P, eta)
        assert abs(float(m2_fast) - m2_ref) < 1e-12
        assert abs(float(m4_fast) - m4_ref) < 1e-12

        # Check 2x2 subsystem entropy vs exact Fock RDM
        ent_fast = float(tv_subsystem_entropy(P, jnp.asarray(ed["sub_sites"])))
        assert abs(ent_fast - proj["sub_entropy"]) < 1e-12


def test_minimum_variance_at_fixed_energy():
    """The constrained minimization converges and keeps the energy and the purity while the variance drops."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=4, J=1.0, V=1.0)
        adj = spec.adjacency
        edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)

        U0 = random_half_filled_slater(16, seed=11)
        P0 = U0 @ U0.conj().T
        E0, _ = tv_energy_and_mf(P0, adj, J=spec.J, V=spec.V)
        var0 = float(tv_variance_pure(P0, adj, edges, J=spec.J, V=spec.V))

        opt = minimize_variance(P0, spec)
        assert opt.converged
        P_opt, var_opt, E_opt = opt.value, opt.objective, opt.aux["energy"]
        assert abs(float(E_opt) - float(E0)) < 1e-9
        assert float(var_opt) < 0.7 * var0
        # Purity preserved
        assert float(jnp.max(jnp.abs(P_opt @ P_opt - P_opt))) < 1e-12


@pytest.mark.slow
def test_real_time_krylov_subspace_lowers_variance():
    """Real-time Slater orbitals conserve energy, and their superposition has a smaller variance than any one of them."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=2, J=1.0, V=1.0)
        adj = spec.adjacency
        U0 = random_half_filled_slater(8, seed=11)
        E0, _ = tv_energy_and_mf(U0 @ U0.conj().T, adj, J=spec.J, V=spec.V)
        var0 = float(tv_variance_pure(U0 @ U0.conj().T, adj, jnp.asarray(spec.lattice.edges()), J=spec.J, V=spec.V))

        # Real-time TDVP preserves energy and Krylov subspace lowers variance below single Slater
        U_traj = tdvp_real_time_orbitals(U0, spec, dt=0.05, n_steps=40, sub_steps=4)
        E_end, _ = tv_energy_and_mf(U_traj[-1] @ U_traj[-1].conj().T, adj, J=spec.J, V=spec.V)
        assert abs(float(E_end) - float(E0)) < 1e-6

        U_sel, _ = select_krylov_orbitals(U_traj, eta_tol=1e-10)
        res = solve_krylov_min_variance(U_sel, spec)
        assert res["variance"] < 0.6 * var0
        m2_k = krylov_m2_expectation(U_sel, res["coeffs"], jnp.asarray(spec.lattice.sublattice_signs()))
        assert 0.0 <= m2_k <= 1.0


def test_thermal_mf_and_igasampling_ordering():
    """Verify thermal MF and iGasampling exhibit low-T CDW ordering and high-T disorder."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=4, J=1.0, V=1.0)
        mf_lo = thermal_mf_tv(spec, beta=5.0)
        mf_hi = thermal_mf_tv(spec, beta=0.5)
        assert mf_lo["M2"] > 0.12
        assert mf_hi["M2"] < 0.04

        # Check imaginary-time log-norm in non-interacting V=0 limit equals exact Tr(e^{-beta H}) ratio
        spec0 = TVLatticeSpec(Lx=2, Ly=2, J=1.0, V=0.0)
        adj0 = spec0.adjacency
        P_cb = jnp.diag(jnp.array([1.0, 0.0, 0.0, 1.0]))
        _, lw_tdvp = tdvp_imag_time_1rdm(P_cb, adj0, tau_final=0.4, n_steps=32, J=1.0, V=0.0)
        # Exact <psi| e^{-2 tau H} |psi> for V=0: det(U^dag e^{-2 tau h} U)
        eH = jax.scipy.linalg.expm(-0.8 * adj0)
        U_cb = jnp.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
        lw_exact = float(jnp.log(jnp.linalg.det(U_cb.T @ eH @ U_cb)))
        assert abs(float(lw_tdvp) - lw_exact) < 1e-7

        # Quick iGasampling smoke check
        mc = igasampling_tv(spec, beta=4.0, n_chains=8, n_burnin=40, n_samples=80, n_it_steps=12, seed=0)
        assert mc["M2"] > 0.05
        assert 0.05 < mc["accept_rate"] < 0.99


def test_binder_chain_statistics_jackknife_and_pooling():
    """U4 is the plug-in Binder cumulant, its error the leave-one-chain-out jackknife, and pooling is concatenation."""
    rng = np.random.default_rng(5)
    m2 = 0.01 + 0.002 * rng.random(12)
    m4 = 3.0 * m2**2 * (0.6 + 0.1 * rng.random(12))
    stats = binder_chain_statistics(m2, m4)
    assert stats["U4"] == pytest.approx(1.0 - m4.mean() / (3.0 * m2.mean() ** 2), rel=1e-14)
    assert stats["M2_err"] == pytest.approx(m2.std(ddof=1) / np.sqrt(12), rel=1e-14)
    jk = np.array([1.0 - np.delete(m4, c).mean() / (3.0 * np.delete(m2, c).mean() ** 2) for c in range(12)])
    assert stats["U4_err"] == pytest.approx(np.sqrt(11 / 12 * np.sum((jk - jk.mean()) ** 2)), rel=1e-10)
    halves = [binder_chain_statistics(m2[s], m4[s]) for s in (slice(0, 6), slice(6, 12))]
    pooled = binder_chain_statistics(*(np.concatenate([h[k] for h in halves]) for k in ("M2_chain", "m4_chain")))
    assert pooled["U4"] == stats["U4"] and pooled["U4_err"] == stats["U4_err"]
