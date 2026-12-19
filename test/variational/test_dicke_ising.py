"""Unit and physics-contract tests for `gaussianx.models.dicke_ising` and `gaussianx.tn.dicke_ising`."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import dicke_ising as di
from gaussianx.models.ising import OpenIsingChain


def test_dicke_model_pytree_and_analytical_boundaries():
    """Verify PyTree round-trip, exact MFT observables, and analytical phase boundaries."""
    with jax.enable_x64():
        m = di.DickeIsingModel(n_sites=10, g=0.8, J=-0.3, omega=1.0, eps=1.0, pbc=True)
        leaves, treedef = jax.tree.flatten(m)
        m2 = jax.tree.unflatten(treedef, leaves)
        assert m2.n_sites == 10 and m2.pbc is True
        np.testing.assert_allclose(float(m2.g), 0.8)
        np.testing.assert_allclose(float(m2.J), -0.3)
        assert len(m.bonds) == 10

        # Exact MFT observables at g = 0.25 (normal) and g = 0.8 (superradiant)
        e_n, n_n, mz_n = di.dicke_mft_observables(0.25)
        np.testing.assert_allclose(float(e_n), -0.5, atol=1e-14)
        np.testing.assert_allclose(float(n_n), 0.0, atol=1e-14)
        np.testing.assert_allclose(float(mz_n), -0.5, atol=1e-14)

        e_s, n_s, mz_s = di.dicke_mft_observables(0.8)
        np.testing.assert_allclose(float(e_s), -(0.8**4 + 0.5**4) / (0.8**2), atol=1e-14)
        # Exact prefactor 1/omega^2 (flags App. A Eq. (A2) factor-of-1/2 typo)
        np.testing.assert_allclose(float(n_s), 0.8**2 - (0.5**4) / (0.8**2), atol=1e-14)
        np.testing.assert_allclose(float(mz_s), -0.5 * (0.5 / 0.8) ** 2, atol=1e-14)

        # FM critical coupling Eq. (19) & exact tricritical point
        np.testing.assert_allclose(float(di.dicke_ising_fm_critical_g(0.0)), 0.5, atol=1e-14)
        np.testing.assert_allclose(float(di.dicke_ising_fm_critical_g(0.4)), math.sqrt(0.65), atol=1e-14)
        J_tri, g_tri = di.dicke_ising_tricritical_point(omega=1.0, eps=1.0)
        np.testing.assert_allclose(J_tri, 0.5, atol=1e-14)
        np.testing.assert_allclose(g_tri, math.sqrt(0.75), atol=1e-14)
        np.testing.assert_allclose(float(di.dicke_ising_fm_critical_g(J_tri)), g_tri, atol=1e-14)

        # AFM spinodal boundary
        np.testing.assert_allclose(float(di.dicke_ising_afm_spinodal_g(-0.2500001)), 0.0, atol=1e-3)
        np.testing.assert_allclose(
            float(di.dicke_ising_afm_spinodal_g(-0.30)),
            math.sqrt(0.30 - 1.0 / (16.0 * 0.30)),
            atol=1e-14,
        )

        # gaussian_effective_energy_curve matches analytical Dicke MFT
        hxs = jnp.linspace(0.0, 2.5, 2501)
        es = -0.5 * jnp.sqrt(1.0 + 4.0 * hxs**2)
        gs = jnp.array([0.0, 0.3, 0.5, 0.65, 0.8])
        _, _, e_curve, n_curve = di.gaussian_effective_energy_curve(hxs, es, gs, omega=1.0)
        e_ref, n_ref, _ = di.dicke_mft_observables(gs)
        np.testing.assert_allclose(e_curve, e_ref, atol=1e-6)
        np.testing.assert_allclose(n_curve, n_ref, atol=2e-3)


@pytest.mark.parametrize("n_sites", [2, 4])
@pytest.mark.parametrize("g", [0.25, 0.55, 0.80])
def test_pure_dicke_ngs_vs_exact_fock_and_mft(n_sites, g):
    """Verify exact Dicke Fock ED == symmetric-S ED, and E_exact <= E_NGS <= E_GS == E_MFT."""
    with jax.enable_x64():
        model = di.DickeIsingModel(n_sites=n_sites, g=g, J=0.0, omega=1.0, eps=1.0)
        ex_sym = di.solve_dicke_exact(n_sites, g, n_max=36)
        ex_full = di.solve_dicke_ising_fock_exact(model, n_max=36)

        assert ex_sym.cutoff_tail < 1e-10
        np.testing.assert_allclose(ex_sym.energy, ex_full.energy, atol=1e-11)
        np.testing.assert_allclose(ex_sym.n_photons, ex_full.n_photons, atol=1e-10)
        np.testing.assert_allclose(ex_sym.mz, ex_full.mz, atol=1e-10)

        spin_sym = di.exact_dicke_spin_solver(n_sites)
        res_gs = di.solve_dicke_ising_ngs(model, spin_sym, mode="gs", multi_start=True, tol=1e-12)
        res_ngs = di.solve_dicke_ising_ngs(model, spin_sym, mode="ngs", multi_start=True, tol=1e-12)

        # Strict variational hierarchy: E_exact <= E_NGS <= E_GS
        assert ex_sym.energy <= res_ngs.energy + 1e-11
        assert res_ngs.energy <= res_gs.energy + 1e-11

        # GS matches analytical MFT on energy, photon density, and magnetization
        e_mft, n_mft, mz_mft = di.dicke_mft_observables(g)
        np.testing.assert_allclose(res_gs.energy_per_spin, float(e_mft), atol=1e-9)
        np.testing.assert_allclose(res_gs.n_per_spin, float(n_mft), atol=1e-6)
        np.testing.assert_allclose(res_gs.mz, float(mz_mft), atol=1e-6)


@pytest.mark.slow
def test_dicke_ising_exact_limits_and_variational_bounds():
    """Verify J=0 -> Dicke, g=0 -> classical Ising, eps=0 OBC -> OpenIsingChain, and E_exact <= E_NGS <= E_GS."""
    with jax.enable_x64():
        # 1. J=0 Dicke-Ising exact spin solver matches pure Dicke symmetric solver
        m_j0 = di.DickeIsingModel(n_sites=4, g=0.75, J=0.0, omega=1.0, eps=1.0)
        r_sym = di.solve_dicke_ising_ngs(
            m_j0, di.exact_dicke_spin_solver(4), mode="ngs", multi_start=True, tol=1e-12
        )
        r_full = di.solve_dicke_ising_ngs(
            m_j0, di.exact_dicke_ising_spin_solver(4, pbc=True), mode="ngs", multi_start=True, tol=1e-12
        )
        np.testing.assert_allclose(r_full.energy, r_sym.energy, atol=1e-11)
        np.testing.assert_allclose(r_full.n_photons, r_sym.n_photons, atol=1e-10)
        np.testing.assert_allclose(r_full.mz, r_sym.mz, atol=1e-10)

        # 2. g=0 reduction: FM (J = 0.4: |down...down> has ms = 0) and AFM (J = -0.8: Neel has ms^2 = 1)
        for J, e_exp, mz_exp, ms2_exp in [
            (0.4, -0.5 - 0.4, -0.5, 0.0),
            (-0.8, -0.8, 0.0, 1.0),
        ]:
            m_g0 = di.DickeIsingModel(n_sites=4, g=0.0, J=J, omega=1.0, eps=1.0, pbc=True)
            r_g0 = di.solve_dicke_ising_ngs(
                m_g0, di.exact_dicke_ising_spin_solver(4, pbc=True), mode="ngs", tol=1e-12
            )
            np.testing.assert_allclose(r_g0.energy_per_spin, e_exp, atol=1e-12)
            np.testing.assert_allclose(r_g0.mz, mz_exp, atol=1e-12)
            np.testing.assert_allclose(r_g0.ms2, ms2_exp, atol=1e-12)

        # 3. OBC eps=0 fixed transverse field matches gaussianx.models.ising.OpenIsingChain
        chain = OpenIsingChain(L=6, J=0.7, h=0.45)
        e_ising_exact = -float(jnp.sum(chain.singular_values()))
        eff_tfim = di.EffectiveSpinParameters(
            n_sites=6,
            pbc=False,
            hz=0.0,
            hx=-0.45,
            cxx=0.0,
            Jzz=0.7,
            Jyy=0.0,
            E_const=0.0,
            Delta_x=0.0,
            alpha1=1.0,
            alpha4=1.0,
            lam=0.0,
            xi=0.0,
        )
        mom_tfim = di.exact_dicke_ising_spin_solver(6, pbc=False)(eff_tfim, None)
        np.testing.assert_allclose(mom_tfim.energy, e_ising_exact, atol=1e-12)

        # 4. Variational upper bound E_exact <= E_NGS <= E_GS across FM and AFM Dicke-Ising
        spin4 = di.exact_dicke_ising_spin_solver(4, pbc=True)
        for J, g in [(0.4, 0.9), (0.8, 1.05), (-0.3, 0.35), (-0.8, 0.85)]:
            m = di.DickeIsingModel(n_sites=4, g=g, J=J, omega=1.0, eps=1.0, pbc=True)
            ex = di.solve_dicke_ising_fock_exact(m, n_max=36)
            r_gs = di.solve_dicke_ising_ngs(m, spin4, mode="gs", multi_start=True, tol=1e-11)
            r_ngs = di.solve_dicke_ising_ngs(m, spin4, mode="ngs", multi_start=True, tol=1e-11)
            assert ex.cutoff_tail < 1e-9
            assert ex.energy <= r_ngs.energy + 1e-10
            assert r_ngs.energy <= r_gs.energy + 1e-10


def test_tn_dicke_ising_dmrg_matches_exact_fock_and_moments():
    """Verify optional gaussianx.tn.dicke_ising MPOs, O(N chi^3) moments, NGS-DMRG, and Reference DMRG."""
    pytest.importorskip("quimb")
    from gaussianx.tn import dicke_ising as tn_di

    with jax.enable_x64():
        # 1. Exact agreement of ALL 7 O(N chi^3) MPS moments vs exact 2^N spin ED (PBC & OBC, with Jyy != 0)
        for pbc in (True, False):
            eff = di.EffectiveSpinParameters(
                n_sites=6,
                pbc=pbc,
                hz=0.43,
                hx=-0.37,
                cxx=-0.12,
                Jzz=-0.62,
                Jyy=-0.18,
                E_const=0.25,
                Delta_x=0.3,
                alpha1=0.86,
                alpha4=0.55,
                lam=0.35,
                xi=0.1,
            )
            mom_ex = di.exact_dicke_ising_spin_solver(6, pbc=pbc)(eff, None)
            dmrg_solver = tn_di.make_dicke_ising_dmrg_spin_solver(
                6, pbc=pbc, max_bond=32, cutoff=1e-13, tol=1e-12, max_sweeps=25
            )
            mom_tn = dmrg_solver(eff, None)
            np.testing.assert_allclose(mom_tn.energy, mom_ex.energy, atol=1e-10)
            np.testing.assert_allclose(mom_tn.Sx, mom_ex.Sx, atol=1e-8)
            np.testing.assert_allclose(mom_tn.Sz, mom_ex.Sz, atol=1e-8)
            np.testing.assert_allclose(mom_tn.Sx2, mom_ex.Sx2, atol=1e-8)
            np.testing.assert_allclose(mom_tn.nn_zz, mom_ex.nn_zz, atol=1e-8)
            np.testing.assert_allclose(mom_tn.nn_yy, mom_ex.nn_yy, atol=1e-8)
            np.testing.assert_allclose(mom_tn.ms2_z, mom_ex.ms2_z, atol=1e-8)
            np.testing.assert_allclose(mom_tn.ms2_y, mom_ex.ms2_y, atol=1e-8)

        # 2. Full NGS-DMRG vs exact-spin NGS on N=6 AFM Dicke-Ising
        m6 = di.DickeIsingModel(n_sites=6, g=0.85, J=-0.8, omega=1.0, eps=1.0, pbc=True)
        r_ex_ngs = di.solve_dicke_ising_ngs(
            m6, di.exact_dicke_ising_spin_solver(6, pbc=True), mode="ngs", multi_start=True, tol=1e-11
        )
        r_tn_ngs = di.solve_dicke_ising_ngs(
            m6,
            tn_di.make_dicke_ising_dmrg_spin_solver(6, pbc=True, max_bond=32, cutoff=1e-12, tol=1e-11),
            mode="ngs",
            multi_start=True,
            tol=1e-11,
        )
        np.testing.assert_allclose(r_tn_ngs.energy, r_ex_ngs.energy, atol=1e-9)
        np.testing.assert_allclose(r_tn_ngs.n_photons, r_ex_ngs.n_photons, atol=1e-7)
        np.testing.assert_allclose(r_tn_ngs.ms2, r_ex_ngs.ms2, atol=1e-7)

        # 3. Reference spin-boson DMRG matches exact Fock ED on N=4 across FM and AFM
        for J, g in [(-0.8, 0.85), (0.4, 0.9)]:
            m4 = di.DickeIsingModel(n_sites=4, g=g, J=J, omega=1.0, eps=1.0, pbc=True)
            ex4 = di.solve_dicke_ising_fock_exact(m4, n_max=30)
            ref4 = tn_di.solve_dicke_ising_reference_dmrg(
                4, g=g, J=J, n_max=30, pbc=True, max_bond=64, cutoff=1e-12, tol=1e-11, max_sweeps=25
            )
            np.testing.assert_allclose(ref4.energy, ex4.energy, atol=1e-10)
            np.testing.assert_allclose(ref4.n_photons, ex4.n_photons, atol=1e-8)
            np.testing.assert_allclose(ref4.mz, ex4.mz, atol=1e-8)
            np.testing.assert_allclose(ref4.ms2, ex4.ms2, atol=1e-8)

        # 4. Mixed-field Ising DMRG matches OpenIsingChain (OBC, eps=0)
        chain8 = OpenIsingChain(L=8, J=0.65, h=0.55)
        e_open = -float(jnp.sum(chain8.singular_values()))
        mf8 = tn_di.solve_ising_mixed_field_dmrg(8, J=0.65, h_x=0.55, eps=0.0, pbc=False, max_bond=32)
        np.testing.assert_allclose(mf8.energy, e_open, atol=1e-10)


def test_tn_dicke_ising_dmrg_reports_convergence():
    """DMRG solves with `min_sweeps` report whether they converged before the sweep cap."""
    pytest.importorskip("quimb")
    from gaussianx.tn import dicke_ising as tn_di

    with jax.enable_x64():
        kw = dict(g=0.85, J=-0.8, n_max=20, pbc=True, max_bond=32, cutoff=1e-12, min_sweeps=2)
        assert tn_di.solve_dicke_ising_reference_dmrg(4, tol=1e-10, max_sweeps=30, **kw).converged is True
        # A tolerance below rounding cannot be met, so the solve stops at its cap.
        assert tn_di.solve_dicke_ising_reference_dmrg(4, tol=0.0, max_sweeps=4, **kw).converged is False
        assert tn_di.solve_dicke_ising_reference_dmrg(4, tol=1e-10, max_sweeps=30, **(kw | {"min_sweeps": None})).converged is None

        m6 = di.DickeIsingModel(n_sites=6, g=0.85, J=-0.8, omega=1.0, eps=1.0, pbc=True)
        solver = tn_di.make_dicke_ising_dmrg_spin_solver(6, max_bond=32, cutoff=1e-12, tol=1e-11, max_sweeps=30, min_sweeps=2)
        res = di.solve_dicke_ising_ngs(m6, solver, mode="ngs", tol=1e-10)
        assert res.converged and res.spin_solves_converged is True and res.boson_solves_converged is True
        res = di.solve_dicke_ising_ngs(m6, di.exact_dicke_ising_spin_solver(6, pbc=True), mode="ngs", tol=1e-10)
        assert res.spin_solves_converged is None
