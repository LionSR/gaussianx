"""Unit and physics tests for Layer-1 `GaussianFPEPS` and Layer-4 `gaussianx.models.gfpeps`."""

from __future__ import annotations

import math
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import gfpeps
from gaussianx.vqs import GaussianFPEPS


def test_gfpeps_pytree_jit_vmap_grad_equinox_and_manifold():
    """GaussianFPEPS is a smooth JAX PyTree supporting jit, vmap, grad at singular points, Equinox IO, and SO(2n) retraction."""
    with jax.enable_x64():
        st = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)

        # PyTree flatten / unflatten
        leaves, treedef = jax.tree.flatten(st)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, rebuilt))

        # Equinox serialization roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gfpeps.eqx")
            eqx.tree_serialise_leaves(path, st)
            restored = eqx.tree_deserialise_leaves(path, st)
            assert jax.tree.all(
                jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, restored)
            )

        # Smooth jit + grad RIGHT ON TOP of the singular band-touching point k=(0, 0)!
        def singular_loss(state: GaussianFPEPS):
            G00 = state.bloch_covariance(0.0, 0.0)
            Ggen = state.bloch_covariance(0.4, -0.7)
            return jnp.real(jnp.sum(jnp.abs(G00) ** 2) + jnp.sum(jnp.abs(Ggen) ** 2))

        val, grad = jax.jit(jax.value_and_grad(singular_loss))(st)
        assert jnp.isfinite(val)
        assert bool(jnp.all(jnp.isfinite(grad.M)))

        # vmap over leading batch axis
        st2 = gfpeps.wahl_chiral_superconductor_gfpeps(0.35)
        batched = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), st, st2)
        vals = jax.jit(jax.vmap(singular_loss))(batched)
        np.testing.assert_allclose(vals[0], val, rtol=1e-12)
        np.testing.assert_allclose(vals[1], singular_loss(st2), rtol=1e-12)

        # Manifold retraction and Cayley geodesic preserve antisymmetry & purity M^2 = -I
        rgrad = st.riemannian_grad(grad)
        np.testing.assert_allclose(rgrad.M, -rgrad.M.T, atol=1e-14)
        np.testing.assert_allclose(rgrad.M @ st.M + st.M @ rgrad.M, 0.0, atol=1e-13)
        moved = st.retract_step(rgrad, 0.15)
        assert float(moved.purity_error()) < 1e-13
        np.testing.assert_allclose(moved.M, -moved.M.T, atol=1e-14)
        retracted = moved.retract()
        assert float(retracted.purity_error()) < 1e-13
        np.testing.assert_allclose(retracted.M, moved.M, atol=1e-12)


@pytest.mark.parametrize(
    "name,factory,bc_x,bc_y",
    [
        ("wahl_sc_apbc", lambda: gfpeps.wahl_chiral_superconductor_gfpeps(0.5), "APBC", "APBC"),
        ("kraus_crit_pbc", lambda: gfpeps.kraus_critical_gfpeps(chi=1), "PBC", "PBC"),
        ("wahl_triv_pbc", lambda: gfpeps.wahl_trivial_gfpeps(0.45), "PBC", "PBC"),
        ("kraus_gapped_pbc", lambda: gfpeps.kraus_gapped_gfpeps(0.6), "PBC", "PBC"),
    ],
)
def test_exact_2x2_fock_projection_matches_schur_and_fft(name, factory, bc_x, bc_y):
    """Real-space FFT, lattice Schur complement, and exact 2^12-dim Fock projection agree to < 1e-12."""
    del name
    with jax.enable_x64():
        st = factory()
        G_fft = st.realspace_covariance(2, 2, bc_x=bc_x, bc_y=bc_y, method="fft")
        G_schur = st.realspace_schur_covariance(2, 2, bc_x=bc_x, bc_y=bc_y)
        G_fock, proj_norm = gfpeps.fock_project_gfpeps(st, 2, 2, bc_x=bc_x, bc_y=bc_y)

        assert float(proj_norm) > 1e-3
        np.testing.assert_allclose(G_fft, G_schur, atol=1e-12)
        np.testing.assert_allclose(G_fft, G_fock, atol=1e-12)

        # Verify NOTATION.md FermionGaussian conversion preserves purity and exact Fock Nambu covariance
        fg = st.to_fermion_gaussian(2, 2, bc_x=bc_x, bc_y=bc_y)
        np.testing.assert_allclose(fg.Gamma_f @ fg.Gamma_f, fg.Gamma_f, atol=1e-12)
        np.testing.assert_allclose(fg.Gamma_f, fg.Gamma_f.conj().T, atol=1e-12)


def test_1d_gfmps_exact_fock_projection():
    """1D Gaussian fMPS (dim=1) matches exact FermionFock projection on a 4-site ring to < 1e-12."""
    with jax.enable_x64():
        key = jax.random.PRNGKey(19)
        K = 0.4 * jax.random.normal(key, (4, 4), dtype=jnp.float64)
        st_1d = GaussianFPEPS.from_generator(K, n_phys=1, chi=1, dim=1)
        assert float(st_1d.purity_error()) < 1e-14

        G_fft = st_1d.realspace_covariance(4, bc_x="APBC", method="fft")
        G_schur = st_1d.realspace_schur_covariance(4, bc_x="APBC")
        G_fock, proj_norm = gfpeps.fock_project_gfpeps(st_1d, 4, bc_x="APBC")
        assert float(proj_norm) > 1e-3
        np.testing.assert_allclose(G_fft, G_schur, atol=1e-12)
        np.testing.assert_allclose(G_fft, G_fock, atol=1e-12)


def test_kraus_0904_critical_vs_gapped_and_erratum_fix():
    """Kraus 0904.4667 chi=1 and chi=2 (with B[1,7]=+1/2 fix) match analytical p/d, q/d and asymptotic power laws."""
    with jax.enable_x64():
        st1 = gfpeps.kraus_critical_gfpeps(chi=1)
        st2 = gfpeps.kraus_critical_gfpeps(chi=2)
        assert float(st1.purity_error()) < 1e-14
        assert float(st2.purity_error()) < 1e-14

        kx, ky = jnp.array(0.37), jnp.array(0.81)
        G1 = st1.bloch_covariance(kx, ky)
        G2 = st2.bloch_covariance(kx, ky)
        np.testing.assert_allclose(G1, G2, atol=1e-12)

        denom = -1.0 + jnp.sin(kx) * jnp.sin(ky)
        p_ref = (jnp.sin(kx) - jnp.sin(ky)) / denom
        q_ref = (jnp.cos(kx) * jnp.cos(ky)) / denom
        G_ref = jnp.array([[1.0j * p_ref, -q_ref], [q_ref, -1.0j * p_ref]])
        np.testing.assert_allclose(G1, G_ref, atol=1e-12)

        # Asymptotic real-space correlation check on 129x129 odd lattice vs Appendix B formula
        Gamma_r, tn_crit = st1.realspace_correlations(129, 129, bc_x="PBC", bc_y="PBC")
        p_exact = jnp.abs(Gamma_r[15, 0, 0, 0])  # n1=15, n2=0 (odd parity)
        p_as, _ = gfpeps.kraus_critical_asymptotics(15, 0)
        assert abs(float(p_exact / jnp.abs(p_as)) - 1.0) < 0.02

        # Gapped deformation reduces identically to critical at mass=0 and decays exponentially for mass>0
        np.testing.assert_allclose(gfpeps.kraus_gapped_gfpeps(mass=0.0).M, st1.M, atol=1e-14)
        st_gap = gfpeps.kraus_gapped_gfpeps(mass=0.5)
        _, tn_gap = st_gap.realspace_correlations(65, 65, bc_x="PBC", bc_y="PBC")
        assert float(tn_gap[21, 0]) < 1e-3 * float(tn_crit[21, 0])


def test_wahl_1308_chiral_chern_c4_and_cubic_decay():
    """Wahl 1308.0316 Eq. (6) has exact C = -1, C4 symmetry, gapless local parent at (pi, pi), and 1/r^3 decay."""
    with jax.enable_x64():
        st = gfpeps.wahl_analytical_chiral_gfpeps(lam=1.0 / math.sqrt(2.0))
        assert float(st.purity_error()) < 1e-14

        # Exact integer Chern number C = -1 (fermionic) and -2 (Majorana BdG)
        c_ferm = float(st.chern_number(32, particle_conserving=True))
        c_bdg = float(st.chern_number(32, particle_conserving=False))
        assert abs(c_ferm - (-1.0)) < 1e-10
        assert abs(c_bdg - (-2.0)) < 1e-10

        # Local parent determinant vanishes at (pi, pi)
        q_pipi, _, e_flat = st.parent_dispersion(jnp.pi, jnp.pi)
        assert abs(float(q_pipi)) < 1e-14
        np.testing.assert_allclose(e_flat, jnp.array([-1.0, -1.0, 1.0, 1.0]), atol=1e-12)

        # C4 symmetry (axis x == axis y) and 1/r^3 algebraic decay on 128x128
        _, tn = st.realspace_correlations(128, 128, bc_x="APBC", bc_y="APBC")
        np.testing.assert_allclose(tn[1:32, 0], tn[0, 1:32], rtol=1e-12, atol=1e-14)
        ds = np.array([8.0, 16.0, 32.0])
        vals = np.array([float(tn[int(d), 0]) for d in ds])
        slope = np.polyfit(np.log(ds), np.log(vals), 1)[0]
        assert -3.25 < slope < -2.75


def test_wahl_1405_single_particle_bands_and_separation():
    """Fig. 3 plots two energies. Their separation has twice the positive energy."""
    with jax.enable_x64():
        k = jnp.linspace(-math.pi, math.pi, 17)
        kx, ky = jnp.meshgrid(k, k, indexing="ij")
        x, y = jnp.cos(kx), jnp.cos(ky)
        q = (3 - 2 * x - 2 * y + x * y) / 2
        _, bands = gfpeps.wahl_frustration_free_hamiltonian_k(kx, ky, lam=0.5)
        np.testing.assert_allclose(bands[..., 0], -q, atol=1e-12, rtol=0)
        np.testing.assert_allclose(bands[..., 1], q, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            bands[..., 1] - bands[..., 0], 2 * q, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(bands[0, 0], [-4, 4], atol=1e-12, rtol=0)


def test_wahl_1405_symmetry_classes():
    """The families of arXiv:1405.0447 reach Chern numbers 0, +-1, +-2 without, and +-1 with, particle conservation."""
    with jax.enable_x64():
        for c_target, cls in [(-1, "D"), (1, "D"), (0, "D"), (2, "D"), (-2, "D"), (-1, "A"), (1, "A")]:
            st = gfpeps.wahl_symmetric_chiral_gfpeps(c_target, param=0.5, symmetry_class=cls)
            assert float(st.purity_error()) < 1e-13
            c_val = float(st.chern_number(16, particle_conserving=(cls == "A")))
            assert abs(c_val - c_target) < 1e-10


def test_wahl_1405_chiral_edge_mode():
    """The boundary dispersion diverges at ky = 0 and crosses zero from above at ky = pi."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        ky_test = jnp.array([0.08, 0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi - 0.08])
        spec = st_sc.cylinder_entanglement_spectrum(5, ky_grid=ky_test, n_doublings=16)
        h_R = np.asarray(spec["boundary_H_R_eigs"][:, 0])
        assert h_R[0] > 5.0
        assert h_R[1] > 0.5
        assert abs(h_R[2]) < 1e-10
        assert h_R[3] < -0.5
        assert h_R[4] < -5.0


def test_wahl_1405_area_law():
    """S_vN / N_v tends to 0.49401, S_0 = (N_v - 1) ln 2, and a finite cylinder has the same entropy."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        s8 = st_sc.cylinder_entanglement_spectrum(8, n_doublings=18, bc_y="PBC")
        s16 = st_sc.cylinder_entanglement_spectrum(16, n_doublings=18, bc_y="PBC")
        assert abs(float(s16["S_vN"]) / 16.0 - 0.49401) < 5e-4
        np.testing.assert_allclose(float(s8["S_0"]), 7.0 * math.log(2.0), atol=1e-12)
        np.testing.assert_allclose(float(s16["S_0"]), 15.0 * math.log(2.0), atol=1e-12)
        # Near-pure modes at k_y = ±2π/N_v (1 - |ev| ≈ 9e-7 at N_v = 4600) still count in the rank.
        s4600 = st_sc.cylinder_entanglement_spectrum(4600, n_doublings=18, bc_y="PBC")
        np.testing.assert_allclose(float(s4600["S_0"]), 4599.0 * math.log(2.0), atol=1e-9)
        _, S_peschel = st_sc.peschel_cylinder_entanglement(32, 8, 16, bc_x="APBC", bc_y="PBC")
        np.testing.assert_allclose(float(s8["S_vN"]), float(S_peschel), rtol=1e-5)


def test_wahl_1405_parent_hamiltonian_phases():
    """Small perturbations of the frustration-free Hamiltonian open phases with C = -1, -2 and 0."""
    with jax.enable_x64():
        k1 = 2.0 * jnp.pi * (jnp.arange(32, dtype=jnp.float64) + 0.5) / 32.0
        kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
        for mu0, nu0, c_exp in [(-0.08, 0.08, -1.0), (-0.08, -0.08, -1.0), (0.08, 0.08, -2.0), (0.08, -0.08, 0.0)]:
            H_k, _ = gfpeps.wahl_frustration_free_hamiltonian_k(kx, ky, lam=0.5, mu0=mu0, nu0=nu0)
            # H_k = -i G_eff up to positive scale -> G_eff = i H_k / |E|
            c_phase = float(ng.vqs.fhs_chern_number(1.0j * H_k, particle_conserving=False))
            assert abs(c_phase - c_exp) < 1e-10


def test_flat_band_disorder_gap():
    """The matrix-free Lanczos gap of a disordered flat band equals that of dense diagonalization."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        g_dense = gfpeps.flat_band_disorder_gap(st_sc, 6, n_samples=2, seed=7, method="dense")
        g_lanc = gfpeps.flat_band_disorder_gap(st_sc, 6, n_samples=2, seed=7, method="fft_lanczos")
        np.testing.assert_allclose(g_dense, g_lanc, atol=1e-11)
        assert 0.5 < float(jnp.min(g_dense)) < 2.0

def test_thermal_gfpeps_leaves_the_pure_atomic_ground_state():
    """For levels ±1 the thermal minimum has F = -log(2 cosh(1)) at T = 1."""
    with jax.enable_x64():
        vacuum = GaussianFPEPS.product_vacuum(1, 1)

        def h(kx, ky):
            return jnp.broadcast_to(-0.5j * vacuum.M[:2, :2], kx.shape + (2, 2))

        def solve(steps):
            return gfpeps.optimize_gfpeps_ground(
                h, vacuum, nkx=4, bc="APBC", T=1.0, chart="cayley", max_steps=steps
            )

        assert not solve(0).converged
        result = solve(50)
        assert result.converged and result.steps > 0
        assert abs(result.objective + math.log(2 * math.cosh(1))) < 1e-12


def test_optimized_gfpeps_of_a_chern_insulator():
    """Optimization over quaternion-symmetric states stays above the exact energy and keeps the Chern number -1."""
    with jax.enable_x64():
        init_ci = gfpeps.wahl_analytical_chiral_gfpeps(0.4)
        kx, ky, _ = init_ci.bloch_grid(10, 10, bc_x="PBC", bc_y="PBC")
        _, h_maj = gfpeps.qwz_chern_hamiltonian_k(kx, ky, e_S=1.0)
        E_init = float(init_ci.bloch_energy(h_maj, kx, ky))

        res_ci = gfpeps.optimize_gfpeps_ground(
            lambda x, y: gfpeps.qwz_chern_hamiltonian_k(x, y, e_S=1.0)[1],
            init_ci,
            nkx=10,
            T=0.0,
            pure=True,
            symmetry="quaternion",
            max_steps=150,
        )
        ex = gfpeps.qwz_exact_observables(10, e_S=1.0, T=0.0)
        E_ex = float(ex["energy_per_site"])
        assert res_ci.aux["energy_per_site"] < E_init - 0.05
        assert res_ci.aux["energy_per_site"] >= E_ex - 1e-12
        rel_err = (res_ci.aux["energy_per_site"] - E_ex) / abs(E_ex)
        assert rel_err < 0.043
        assert float(res_ci.value.purity_error()) < 1e-12
        assert abs(float(res_ci.value.chern_number(20, particle_conserving=True)) - (-1.0)) < 1e-6


def test_optimized_gfpeps_of_a_chiral_superconductor():
    """The Riemannian optimizer lowers the energy of a p + ip superconductor without leaving the pure states."""
    with jax.enable_x64():
        init_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.35)
        kx_s, ky_s, _ = init_sc.bloch_grid(8, 8, bc_x="APBC", bc_y="APBC")
        _, h_pwave = gfpeps.chiral_p_wave_hamiltonian_k(kx_s, ky_s, t=1.0, mu=2.0, delta=1.0)
        E_sc_init = float(init_sc.bloch_energy(h_pwave, kx_s, ky_s))
        res_sc = gfpeps.optimize_gfpeps_ground(
            lambda x, y: gfpeps.chiral_p_wave_hamiltonian_k(x, y, t=1.0, mu=2.0, delta=1.0)[1],
            init_sc,
            nkx=8,
            bc="APBC",
            T=0.0,
            pure=True,
            symmetry="none",
            chart="cayley",
            max_steps=80,
        )
        assert res_sc.aux["energy_per_site"] < E_sc_init
        assert float(res_sc.value.purity_error()) < 1e-12
