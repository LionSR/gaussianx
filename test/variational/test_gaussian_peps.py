"""Unit and physics tests for Layer-1 `GaussianFPEPS` and Layer-4 `gaussianx.models.gfpeps`."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian.pfaffian import pf
from gaussianx.models import gfpeps
from gaussianx.vqs import GaussianFPEPS, bloch_energy, bloch_momenta, fhs_chern_number


def test_gradient_at_the_band_touching_point_and_retraction():
    """The gradient is finite where the bands touch, and steps along it keep the tensor pure and antisymmetric."""
    with jax.enable_x64():
        st = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)

        # Smooth jit + grad right on top of the singular band-touching point k=(0, 0)
        def singular_loss(state: GaussianFPEPS):
            G00 = state.bloch_covariance(0.0, 0.0)
            Ggen = state.bloch_covariance(0.4, -0.7)
            return jnp.real(jnp.sum(jnp.abs(G00) ** 2) + jnp.sum(jnp.abs(Ggen) ** 2))

        val, grad = jax.jit(jax.value_and_grad(singular_loss))(st)
        assert jnp.isfinite(val)
        assert bool(jnp.all(jnp.isfinite(grad.M)))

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
    "state,lengths,bc",
    [
        (lambda: gfpeps.wahl_chiral_superconductor_gfpeps(0.5), (2, 2), "APBC"),
        (lambda: gfpeps.kraus_critical_gfpeps(), (2, 2), "PBC"),
        (lambda: gfpeps.wahl_trivial_gfpeps(0.45), (2, 2), "PBC"),
        (lambda: gfpeps.kraus_gapped_gfpeps(0.6), (2, 2), ("PBC", "APBC")),
        (lambda: GaussianFPEPS.random(jax.random.key(0), 1, 1, dim=1), (4,), "APBC"),
        (lambda: GaussianFPEPS.random(jax.random.key(1), 2, 2, dim=1), (3,), "PBC"),
    ],
    ids=["chiral", "critical", "trivial", "gapped", "chain-1", "chain-2"],
)
def test_covariance_agrees_with_the_projection_in_fock_space(state, lengths, bc):
    """The Fourier transform, the Schur complement of the lattice and the projection in Fock space agree."""
    with jax.enable_x64():
        st = state()
        assert float(st.purity_error()) < 1e-13
        Gamma, norm = gfpeps.fock_project_gfpeps(st, *lengths, bc=bc)
        assert float(norm) > 1e-3
        np.testing.assert_allclose(st.realspace_covariance(*lengths, bc=bc), Gamma, atol=1e-12)
        np.testing.assert_allclose(st.realspace_schur_covariance(*lengths, bc=bc), Gamma, atol=1e-12)

        # The converted state is pure and Hermitian in the conventions of NOTATION.md.
        fg = st.to_fermion_gaussian(*lengths, bc=bc)
        np.testing.assert_allclose(fg.Gamma_f @ fg.Gamma_f, fg.Gamma_f, atol=1e-12)
        np.testing.assert_allclose(fg.Gamma_f, fg.Gamma_f.conj().T, atol=1e-12)


def test_kraus_0904_critical_vs_gapped_and_erratum_fix():
    """Kraus 0904.4667 chi=1 and chi=2 (with B[1,7]=+1/2 fix) match analytical p/d, q/d and asymptotic power laws."""
    with jax.enable_x64():
        st1 = gfpeps.kraus_critical_gfpeps()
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
        critical = st1.realspace_correlations(129, 129)
        p_exact = jnp.abs(critical[15, 0, 0, 0])  # n1=15, n2=0 (odd parity)
        p_as, _ = gfpeps.kraus_critical_asymptotics(15, 0)
        assert abs(float(p_exact / jnp.abs(p_as)) - 1.0) < 0.02

        # A mass makes the correlations decay exponentially.
        gapped = gfpeps.kraus_gapped_gfpeps(0.5).realspace_correlations(65, 65)
        assert float(jnp.max(jnp.abs(gapped[21, 0]))) < 1e-3 * float(jnp.max(jnp.abs(critical[21, 0])))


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
        assert abs(float(st.parent_symbol(jnp.pi, jnp.pi))) < 1e-14

        # C4 symmetry (axis x == axis y) and 1/r^3 algebraic decay on 128x128
        tn = jnp.linalg.norm(st.realspace_correlations(128, 128, bc="APBC"), "nuc", axis=(-2, -1))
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


def test_wahl_1405_chern_numbers():
    """The chiral families of arXiv:1405.0447 have Chern numbers -1, 0 and 2, and a reflection reverses the sign."""
    with jax.enable_x64():
        for st, chern in (
            (gfpeps.wahl_chiral_superconductor_gfpeps(0.3), -1),
            (gfpeps.wahl_trivial_gfpeps(0.5), 0),
            (gfpeps.wahl_chern2_gfpeps(), 2),
        ):
            assert float(st.purity_error()) < 1e-13
            np.testing.assert_allclose(st.chern_number(16), chern, atol=1e-10)
            kx, ky = bloch_momenta(16, 16, bc="APBC")
            np.testing.assert_allclose(fhs_chern_number(st.bloch_covariance(-kx, ky)), -chern, atol=1e-10)


def test_wahl_1405_chiral_edge_mode():
    """The boundary dispersion diverges at ky = 0 and crosses zero from above at ky = pi."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        ky = math.pi * jnp.array([0.025, 0.5, 1.0, 1.5, 1.975])
        h_R = st_sc.cylinder_edge_spectra(ky)["hamiltonian"][:, 0]
        np.testing.assert_allclose(h_R, -h_R[::-1], atol=1e-10)
        assert h_R[0] > 5.0
        assert h_R[1] > 0.5


def test_wahl_1405_area_law():
    """S_vN / N_v tends to 0.49401, S_0 = (N_v - 1) ln 2, and a finite cylinder has the same entropy."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        # Near-pure modes at k_y = ±2π/N_v (1 - |ev| ≈ 9e-7 at N_v = 4600) still count in the rank.
        for Ly in (8, 16, 4600):
            S_vN, S_0 = st_sc.cylinder_entropies(Ly)
            np.testing.assert_allclose(S_0, (Ly - 1) * math.log(2.0), rtol=1e-12)
            assert Ly == 8 or abs(float(S_vN) / Ly - 0.49401) < 5e-4
        np.testing.assert_allclose(
            st_sc.peschel_cylinder_entropy(32, 8, 16), st_sc.cylinder_entropies(8)[0], rtol=1e-5
        )


def test_edge_spectra_are_finite_where_a_mode_is_pure():
    """At ky = pi/2 one edge mode of the critical state is pure, and every covariance eigenvalue stays in [-1, 1]."""
    with jax.enable_x64():
        for n_cols in (1, 2, 3, 5):
            spectra = gfpeps.kraus_critical_gfpeps().cylinder_edge_spectra(jnp.array([0.5 * math.pi]), n_cols=n_cols)
            assert float(jnp.max(jnp.abs(spectra["covariance"]))) <= 1.0


def test_wahl_1405_parent_hamiltonian_phases():
    """Small perturbations of the frustration-free Hamiltonian open phases with C = -1, -2 and 0."""
    with jax.enable_x64():
        kx, ky = bloch_momenta(32, 32, bc="APBC")
        for mu0, nu0, c_exp in [(-0.08, 0.08, -1.0), (-0.08, -0.08, -1.0), (0.08, 0.08, -2.0), (0.08, -0.08, 0.0)]:
            H_k, _ = gfpeps.wahl_frustration_free_hamiltonian_k(kx, ky, lam=0.5, mu0=mu0, nu0=nu0)
            # H_k = -i G_eff up to positive scale -> G_eff = i H_k / |E|
            c_phase = float(fhs_chern_number(1.0j * H_k))
            assert abs(c_phase - c_exp) < 1e-10


def test_flat_band_disorder_gap():
    """The matrix-free Lanczos gap of a disordered flat band equals that of dense diagonalization."""
    with jax.enable_x64():
        st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
        g_dense = gfpeps.flat_band_disorder_gap(st_sc, 6, n_samples=2, seed=7, method="dense")
        g_lanc = gfpeps.flat_band_disorder_gap(st_sc, 6, n_samples=2, seed=7, method="fft_lanczos")
        np.testing.assert_allclose(g_dense, g_lanc, atol=1e-11)
        assert 0.5 < float(jnp.min(g_dense)) < 2.0


def test_exact_chern_insulator_observables():
    """The band energies, the energy of the covariance and the free energy -T sum log(2 cosh) of QWZ agree."""
    with jax.enable_x64():
        kx, ky = bloch_momenta(6, 6)
        h_k, h_maj_k = gfpeps.qwz_chern_hamiltonian_k(kx, ky, e_S=0.7)
        for T in (0.0, 0.4):
            exact = gfpeps.qwz_exact_observables(kx, ky, e_S=0.7, T=T)
            np.testing.assert_allclose(bloch_energy(h_maj_k, exact["G_exact_k"]), exact["energy_per_site"], rtol=1e-12)
        band = jnp.linalg.eigvalsh(h_k)[..., 1]
        np.testing.assert_allclose(
            exact["free_energy_per_site"], -2 * T * jnp.mean(jnp.log(2 * jnp.cosh(band / (2 * T)))), rtol=1e-12
        )


def test_thermal_gfpeps_leaves_the_pure_atomic_ground_state():
    """For levels ±1 the thermal minimum has F = -log(2 cosh(1)) at T = 1."""
    with jax.enable_x64():
        vacuum = GaussianFPEPS.product_vacuum(1, 1)
        momenta = bloch_momenta(4, 4, bc="APBC")
        h = jnp.broadcast_to(-0.5j * vacuum.A, (4, 4, 2, 2))
        assert not gfpeps.minimize_free_energy(h, momenta, vacuum, T=1.0, max_steps=0).converged
        result = gfpeps.minimize_free_energy(h, momenta, vacuum, T=1.0, max_steps=50)
        assert result.converged and result.steps > 0
        assert abs(result.objective + math.log(2 * math.cosh(1))) < 1e-12


def test_symmetric_gfpeps_of_a_chern_insulator():
    """States with the symmetry of the Chern insulator keep it, reach the energy of 1308.0316 and have C = -1."""
    with jax.enable_x64():
        momenta = bloch_momenta(10, 10)
        _, h = gfpeps.qwz_chern_hamiltonian_k(*momenta)
        exact = float(gfpeps.qwz_exact_observables(*momenta)["energy_per_site"])
        symmetry = gfpeps.traceless_charge_symmetry(2)
        start = GaussianFPEPS.random(jax.random.key(0), 2, 2)
        result = gfpeps.minimize_free_energy(h, momenta, start, symmetry=symmetry).checked()
        assert 0 < (result.objective - exact) / abs(exact) < 0.043
        state = result.value
        assert float(state.purity_error()) < 1e-12
        np.testing.assert_allclose(state.symmetrized(symmetry).M, state.M, atol=1e-12)
        np.testing.assert_allclose(state.chern_number(20, particle_conserving=True), -1.0, atol=1e-6)


def test_random_tensors_of_both_parities_approach_a_chiral_superconductor():
    """The parity of the tensor is conserved, and for p + ip the odd tensors with chi = 1 reach the lower energy."""
    with jax.enable_x64():
        momenta = bloch_momenta(8, 8, bc="APBC")
        H_bdg, h = gfpeps.chiral_p_wave_hamiltonian_k(*momenta)
        exact = 0.5 * float(jnp.mean(jnp.linalg.eigvalsh(H_bdg)[..., 0]))
        energy = {}
        for seed in range(4):
            start = GaussianFPEPS.random(jax.random.key(seed), 1, 1)
            result = gfpeps.minimize_free_energy(h, momenta, start).checked()
            parity = round(float(pf(result.value.M)))
            assert parity == round(float(pf(start.M)))
            energy[parity] = min(result.objective, energy.get(parity, 0.0))
        assert exact < energy[-1] < energy[1] - 0.1


def test_fit_recovers_a_covariance_in_the_manifold():
    """Fitting the covariance of a chiral state from a nearby state returns the state's covariance."""
    with jax.enable_x64():
        momenta = bloch_momenta(6, 6, bc="APBC")
        target = gfpeps.wahl_chiral_superconductor_gfpeps(0.5).bloch_covariance(*momenta)
        result = gfpeps.fit_covariance(target, momenta, gfpeps.wahl_chiral_superconductor_gfpeps(0.35))
        assert result.aux["trace_distance"] < 1e-5
