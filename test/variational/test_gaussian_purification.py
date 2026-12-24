"""Unit and physics tests for Gaussian purification optimization (`arXiv:2009.11884`)."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import numpy as np
import pytest

from gaussianx.gaussian import bosons, fermions, metaplectic
from gaussianx.geometry import manifolds
from gaussianx.models import gaussian_purification as gp
from gaussianx.observable import purification as pur


def test_canonical_purifications_purity_and_restriction():
    """Bosonic and fermionic canonical purifications are pure and restrict exactly to AB."""
    with jax.enable_x64():
        rng = np.random.default_rng(2009)

        # Bosons (N_AB = 2, test minimal n_anc=2 and extended n_anc=3)
        A = rng.normal(size=(4, 4))
        Gb_ab = jnp.asarray(A @ A.T + 2.2 * np.eye(4))
        for n_anc in (2, 3):
            Gb_pure, S_ab, nu = pur.boson_canonical_purification(Gb_ab, n_anc=n_anc)
            assert Gb_pure.shape == (2 * (2 + n_anc), 2 * (2 + n_anc))
            assert float(bosons.purity_defect(Gb_pure)) < 1e-12
            _, Gb_res = metaplectic.restrict_boson_covariance(
                jnp.zeros(Gb_pure.shape[0]), Gb_pure, (0, 1)
            )
            np.testing.assert_allclose(Gb_res, Gb_ab, atol=1e-12)
            assert bool(jnp.all(nu >= 1.0 - 1e-12))
            # Check Williamson reconstruction
            sig = bosons.symplectic_matrix(2, jnp.float64)
            np.testing.assert_allclose(S_ab @ sig @ S_ab.T, sig, atol=1e-12)

        # Fermions (N_AB = 2, test minimal n_anc=2 and extended n_anc=3)
        B = rng.normal(size=(4, 4))
        O, _ = np.linalg.qr(B)
        sig2 = np.asarray(bosons.symplectic_matrix(2, jnp.float64))
        c = np.array([0.35, 0.78])
        Gm_ab = jnp.asarray(O @ (-sig2 @ np.diag([c[0], c[1], c[0], c[1]])) @ O.T)
        for n_anc in (2, 3):
            Gm_pure, O_ab, lam = pur.fermion_canonical_purification(Gm_ab, n_anc=n_anc)
            assert Gm_pure.shape == (2 * (2 + n_anc), 2 * (2 + n_anc))
            np.testing.assert_allclose(Gm_pure + Gm_pure.T, 0.0, atol=1e-14)
            np.testing.assert_allclose(Gm_pure @ Gm_pure, -jnp.eye(Gm_pure.shape[0]), atol=1e-13)
            Gm_res = metaplectic.restrict_covariance(Gm_pure, (0, 1))
            np.testing.assert_allclose(Gm_res, Gm_ab, atol=1e-13)
            np.testing.assert_allclose(jnp.sort(lam), c, atol=1e-12)
            np.testing.assert_allclose(O_ab @ O_ab.T, jnp.eye(4), atol=1e-13)


def test_smooth_custom_vjp_gradients_and_degeneracies():
    """Bosonic/fermionic entropy and complexity custom VJPs match finite differences, including degeneracies."""
    with jax.enable_x64():
        rng = np.random.default_rng(42)
        eps = 1e-6

        # 1. Bosonic entropy (generic & exact degenerate 1.7 * I_4)
        for Gb in (
            jnp.asarray(rng.normal(size=(6, 6)) @ rng.normal(size=(6, 6)).T + 8.0 * np.eye(6)),
            1.7 * jnp.eye(4),
        ):
            Gb = 0.5 * (Gb + Gb.T)
            dG = rng.normal(size=Gb.shape)
            dG = jnp.asarray(0.5 * (dG + dG.T))
            val, grad = jax.jit(jax.value_and_grad(pur.boson_gaussian_entropy))(Gb)
            fd = float(
                (pur.boson_gaussian_entropy(Gb + eps * dG) - pur.boson_gaussian_entropy(Gb - eps * dG))
                / (2.0 * eps)
            )
            an = float(jnp.sum(grad * dG))
            assert jnp.isfinite(val)
            np.testing.assert_allclose(an, fd, rtol=1e-6, atol=1e-8)

        # 2. Fermionic entropy (generic & exact degenerate 0.5 * (-sigma))
        sig2 = bosons.symplectic_matrix(2, jnp.float64)
        O, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        Gm_gen = jnp.asarray(O @ (-np.asarray(sig2) @ np.diag([0.3, 0.7, 0.3, 0.7])) @ O.T)
        for Gm in (Gm_gen, -0.5 * sig2):
            dG = rng.normal(size=Gm.shape)
            dG = jnp.asarray(0.5 * (dG - dG.T))
            def entropy(G):
                return fermions.entropy(fermions.nambu_covariance(G))

            val, grad = jax.jit(jax.value_and_grad(entropy))(Gm)
            fd = float((entropy(Gm + eps * dG) - entropy(Gm - eps * dG)) / (2.0 * eps))
            an = float(jnp.sum(grad * dG))
            assert jnp.isfinite(val)
            np.testing.assert_allclose(an, fd, rtol=1e-6, atol=1e-8)

        # 3. Bosonic complexity squared gradient along symplectic perturbation
        K_b = manifolds.SymplecticGroupManifold.project_algebra(jnp.asarray(rng.normal(size=(4, 4)) * 0.4))
        S_b = expm(K_b)
        Gb_R = jnp.eye(4)
        H_b = manifolds.SymplecticGroupManifold.project_algebra(jnp.asarray(rng.normal(size=(4, 4)) * 0.3))

        def f_b(M):
            return pur.boson_gaussian_complexity_sq(M @ M.T, Gb_R)

        g_M = jax.jit(jax.grad(f_b))(S_b)
        an_b = float(jnp.sum(g_M * (S_b @ H_b)))
        fd_b = float((f_b(S_b @ expm(eps * H_b)) - f_b(S_b @ expm(-eps * H_b))) / (2.0 * eps))
        np.testing.assert_allclose(an_b, fd_b, rtol=1e-6, atol=1e-8)

        # 4. Fermionic complexity squared gradient along orthogonal perturbation
        K_f = manifolds.OrthogonalGroupManifold.project_algebra(jnp.asarray(rng.normal(size=(6, 6)) * 0.6))
        O_f = expm(K_f)
        Gm_R = -bosons.symplectic_matrix(3, jnp.float64)
        H_f = manifolds.OrthogonalGroupManifold.project_algebra(jnp.asarray(rng.normal(size=(6, 6)) * 0.3))

        def f_f(M):
            return pur.fermion_gaussian_complexity_sq(M @ Gm_R @ M.T, Gm_R)

        g_O = jax.jit(jax.grad(f_f))(O_f)
        an_f = float(jnp.sum(g_O * (O_f @ H_f)))
        fd_f = float((f_f(O_f @ expm(eps * H_f)) - f_f(O_f @ expm(-eps * H_f))) / (2.0 * eps))
        np.testing.assert_allclose(an_f, fd_f, rtol=1e-6, atol=1e-8)

        # Zero complexity when target == reference
        assert float(pur.boson_gaussian_complexity_sq(Gb_R, Gb_R)) < 1e-26
        assert float(pur.fermion_gaussian_complexity_sq(Gm_R, Gm_R)) < 1e-26


def test_lattice_model_covariances_match_notebook_references():
    """Klein-Gordon and XY ring covariance builders match Windt et al. ancillary references."""
    with jax.enable_x64():
        # Klein-Gordon ring L=20 purity
        Gb20 = gp.klein_gordon_ring_covariance(20, mass=0.1, spacing=1.0)
        assert float(bosons.purity_defect(Gb20)) < 1e-12

        # Exact match against GaussianOptimizationExamples.nb Output 4: L=1000, l=1e-3, m=1e-3
        Gb_nb = gp.klein_gordon_interval_covariance(1000, 1, 1, 0, mass=1e-3, spacing=1e-3)
        # Note: our order is (x, p) = (phi, pi), whereas notebook KGcm puts (pi, phi)
        np.testing.assert_allclose(float(Gb_nb[0, 0]), 1.002238796961234, rtol=1e-11)
        np.testing.assert_allclose(float(Gb_nb[0, 1]), 1.001602177712466, rtol=1e-11)
        np.testing.assert_allclose(float(Gb_nb[2, 2]), 1273.238498538559, rtol=1e-11)
        np.testing.assert_allclose(float(Gb_nb[2, 3]), -424.414227777377, rtol=1e-11)

        # XY/Ising ring L=10 even & odd purity and match against notebook XYcm[{10, 1, 1, 1}]
        Gm_even = gp.xy_ring_covariance(10, J=1.0, h=1.0, gamma=1.0, sector="even")
        np.testing.assert_allclose(Gm_even @ Gm_even, -jnp.eye(20), atol=1e-12)
        # Gamma_m = -Omega_Windt, so -Gm_even[0, 10:13] matches notebook first row
        np.testing.assert_allclose(
            -np.asarray(Gm_even[0, 10:13]),
            [0.639245322150, -0.220268926459, 0.141421356237],
            atol=1e-11,
        )

        Gm_odd = gp.xy_ring_covariance(10, J=1.0, h=1.0, gamma=1.0, sector="odd")
        np.testing.assert_allclose(Gm_odd @ Gm_odd, -jnp.eye(20), atol=1e-12)

        # Notebook erratum sector is strictly mixed (sigma_min < 1)
        Gm_err = gp.xy_ring_covariance(20, J=1.0, h=1.0, gamma=1.0, sector="odd_notebook_erratum")
        sv_err = jnp.linalg.svd(Gm_err[:20, 20:], compute_uv=False)
        assert float(jnp.min(sv_err)) < 0.85 and float(jnp.max(sv_err)) <= 1.0 + 1e-12


@functools.cache
def _ising_interval_eop(sector):
    """Covariance and Gaussian entanglement of purification of two sites at distance 10 in the critical Ising ring."""
    Gm = gp.xy_interval_covariance(100, 1, 1, 10, J=1.0, h=1.0, sector=sector)
    return Gm, pur.gaussian_eop_fermion(Gm, 1, 1, 1, 1, n_restarts=2, tol=1e-10, max_steps=300, seed=1).objective


@pytest.mark.parametrize(
    "sector, mode, published",
    [
        ("odd_notebook_erratum", "parity_preserving", 0.00306101),
        ("odd_notebook_erratum", "full_u4_pinched", 0.00306101),
        ("even", "full_u4_qubit", 0.00288040),
    ],
)
def test_non_gaussian_purifications_do_not_beat_gaussian_ones(sector, mode, published):
    """Minimizing over all Fock-space purifications gives the Gaussian value of Tables V and VI."""
    with jax.enable_x64():
        Gm, gaussian = _ising_interval_eop(sector)
        exact = gp.exact_fermion_nongaussian_eop(Gm, mode=mode, n_restarts=2, tol=1e-10, max_steps=300, seed=2)
        np.testing.assert_allclose(gaussian, published, atol=5e-8)
        np.testing.assert_allclose(exact.objective, gaussian, atol=1e-8)


def test_boson_entanglement_of_purification():
    """Klein-Gordon intervals of one and two sites: Table VI values for two ancilla splits, and analytic bounds."""
    with jax.enable_x64():
        Gb = gp.klein_gordon_interval_covariance(100, 1, 2, 10, mass=0.1, spacing=1.0)
        best, swapped = (
            pur.gaussian_eop_boson(Gb, 1, 2, *split, n_restarts=2, tol=1e-10, max_steps=400, seed=1).objective
            for split in ((1, 2), (2, 1))
        )
        np.testing.assert_allclose([best, swapped], [0.02073452, 0.11482986], atol=5e-7)
        bounds = pur.eop_analytical_bounds_boson(Gb, 1, 2)
        assert max(bounds["mutual_info_half"], bounds["hashing_bound"]) <= best
        assert best <= min(bounds["symmetric_upper"], bounds["min_marginal_upper"])


def test_boson_entanglement_of_purification_is_locally_invariant():
    """Symplectic maps acting on A and on B separately do not change the optimum."""
    with jax.enable_x64():
        rng = np.random.default_rng(99)
        S = jnp.zeros((4, 4))
        for modes in (jnp.array([0, 2]), jnp.array([1, 3])):
            generator = manifolds.SymplecticGroupManifold.project_algebra(jnp.asarray(0.25 * rng.normal(size=(2, 2))))
            S = S.at[jnp.ix_(modes, modes)].set(expm(generator))
        Gb = gp.klein_gordon_interval_covariance(100, 1, 1, 4, mass=0.1, spacing=1.0)
        values = [
            pur.gaussian_eop_boson(G, 1, 1, 1, 1, n_restarts=2, tol=1e-10, max_steps=400, seed=1).objective
            for G in (Gb, S @ Gb @ S.T)
        ]
        assert values[0] > 1e-3
        np.testing.assert_allclose(values[1], values[0], atol=1e-7)


def test_boson_complexity_of_purification():
    """Klein-Gordon intervals of one and three sites at distance 5, compared with the published notebook."""
    with jax.enable_x64():
        Gb = gp.klein_gordon_interval_covariance(100, 1, 3, 5, mass=0.1, spacing=1.0)
        result = pur.gaussian_cop_boson(Gb, n_anc=4, n_restarts=1, tol=1e-10, max_steps=400, seed=7)
        np.testing.assert_allclose(result.objective, 0.9804720651, atol=5e-7)


def test_fermion_complexity_of_purification():
    """Intervals of one and three sites of an XY ring; the notebook value is Eq. (180) divided by sqrt(2)."""
    with jax.enable_x64():
        Gm = gp.xy_interval_covariance(100, 1, 3, 5, J=2.5, h=2.0, gamma=1.0, sector="even")
        result = pur.gaussian_cop_fermion(Gm, n_anc=4, n_restarts=2, tol=1e-10, max_steps=400, seed=8)
        np.testing.assert_allclose(result.objective / math.sqrt(2.0), 1.0433954041, atol=5e-6)


def test_fermion_minimization_covers_both_components_of_the_orthogonal_group():
    r"""One mode of occupation $n = 0.6$: the closest purification $\cos\varphi|00\rangle + \sin\varphi|11\rangle$ needs $\det M = -1$."""
    with jax.enable_x64():
        n = 0.6
        result = pur.gaussian_cop_fermion((2 * n - 1) * bosons.symplectic_matrix(1), n_restarts=2)
        np.testing.assert_allclose(result.objective, math.sqrt(2.0) * math.asin(math.sqrt(n)), atol=1e-9)
