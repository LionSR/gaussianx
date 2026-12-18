"""Unit tests for Kähler Gaussian spectra (2010.15518), Mp(2N)/Spin(2N) lifts (2409.11628),
U_3 parity-filter interference (1707.05902), and two-impurity Kondo parity decoupling.

All checks run under scoped `with jax.enable_x64():` and complete in < 10 s on CPU.
"""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.gaussian import boson_twist, bosons, fermion_twist, fermions, metaplectic as mp
from gaussianx.operator import Harmonic, QuadraticFermion
from gaussianx.transformations import ParityFilter, TwoSpinParityDecoupling
import pytest

SRC_METAPLECTIC = Path(__file__).resolve().parents[2] / "src" / "gaussianx" / "gaussian" / "metaplectic.py"


def _random_bdg(n_modes: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    h = 0.5 * (A + A.conj().T)
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    D = 0.5 * (B - B.T)
    return np.block([[h, D], [D.conj().T, -h.T]])


# ---------------------------------------------------------------------------
# 1. Strict Layer-0 AST purity guard
# ---------------------------------------------------------------------------


def test_metaplectic_strict_layer0_ast_purity():
    """`gaussian/metaplectic.py` must import ONLY stdlib, jax, numpy, and sibling `gaussianx.gaussian.*`."""
    tree = ast.parse(SRC_METAPLECTIC.read_text(encoding="utf-8"), filename=str(SRC_METAPLECTIC))
    allowed_top = {"__future__", "dataclasses", "heapq", "math", "typing", "functools", "jax", "numpy"}
    forbidden_pkgs = {"vqs", "operator", "driver", "models", "observable", "transformations", "scipy", "fermix", "diffrax"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_top, f"Disallowed import `{alias.name}` in Layer-0 metaplectic.py"
                assert root not in forbidden_pkgs
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module is not None
                root = node.module.split(".")[0]
                if root == "gaussianx":
                    parts = node.module.split(".")
                    assert len(parts) >= 2 and parts[1] == "gaussian", (
                        f"Layer-0 metaplectic.py may only import sibling gaussianx.gaussian.*, got {node.module}"
                    )
                else:
                    assert root in allowed_top, f"Disallowed from-import `{node.module}`"
                    assert root not in forbidden_pkgs
            else:
                assert node.level == 1, f"Relative import escapes `gaussianx.gaussian`: level={node.level}"


# ---------------------------------------------------------------------------
# 2. Hackl & Bianchi (2010.15518): Kähler subsystem restriction, normal forms & Schmidt spectra
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_kahler_boson_bipartition_schmidt_and_williamson():
    """Driven pure bosonic Gaussian bipartition: A & B Schmidt spectra & entropies match to < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(2010)
        n = 5
        A_mat = rng.normal(scale=0.35, size=(2 * n, 2 * n))
        h_q = 0.5 * (A_mat + A_mat.T) + 1.4 * np.eye(2 * n)
        d_l = rng.normal(scale=0.3, size=2 * n)

        g = mp.metaplectic_from_generator(jnp.asarray(h_q), jnp.asarray(d_l), t=1.3)
        Delta_R, Gamma_b = g.ket_moments()
        assert float(bosons.purity_defect(Gamma_b)) < 1.0e-13

        # Unequal bipartition |A| = 2, |B| = 3
        sites_A = (0, 3)
        sites_B = mp.complement_sites(n, sites_A)
        assert sites_B == (1, 2, 4)

        Delta_A, Gamma_A = mp.restrict_boson_covariance(Delta_R, Gamma_b, sites_A)
        Delta_B, Gamma_B = mp.restrict_boson_covariance(Delta_R, Gamma_b, sites_B)
        assert Delta_A.shape == (4,) and Gamma_A.shape == (4, 4)
        assert Delta_B.shape == (6,) and Gamma_B.shape == (6, 6)

        # Williamson normal form check on both subsystems
        for G_sub in (Gamma_A, Gamma_B):
            S, nu = mp.williamson_decomposition(G_sub)
            m = G_sub.shape[-1] // 2
            sigma_m = mp._sigma(m, G_sub.dtype)
            D_nu = jnp.diag(jnp.concatenate((nu, nu)))
            np.testing.assert_allclose(S @ D_nu @ S.T, G_sub, atol=1.0e-13)
            np.testing.assert_allclose(S @ sigma_m @ S.T, sigma_m, atol=1.0e-13)
            np.testing.assert_allclose(jnp.linalg.det(S), 1.0, atol=1.0e-13)

        # Exact Schmidt spectrum agreement across sides A and B (< 1e-13)
        spec_A = mp.boson_schmidt_spectrum(Gamma_A)
        spec_B = mp.boson_schmidt_spectrum(Gamma_B)
        k = len(sites_A)
        np.testing.assert_allclose(spec_A.symplectic_eigenvalues, spec_B.symplectic_eigenvalues[:k], atol=1.0e-13)
        np.testing.assert_allclose(spec_B.symplectic_eigenvalues[k:], jnp.ones(n - 2 * k), atol=1.0e-13)
        np.testing.assert_allclose(spec_A.entanglement_weights, spec_B.entanglement_weights[:k], atol=1.0e-13)
        np.testing.assert_allclose(spec_A.squeezing_parameters, spec_B.squeezing_parameters[:k], atol=1.0e-13)
        np.testing.assert_allclose(spec_A.von_neumann_entropy, spec_B.von_neumann_entropy, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.renyi2_entropy, spec_B.renyi2_entropy, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.von_neumann_entropy, bosons.entropy(Gamma_A), atol=1.0e-13)
        np.testing.assert_allclose(spec_A.renyi2_entropy, -bosons.log_purity(Gamma_A), atol=1.0e-13)

        p_A = mp.many_body_schmidt_probabilities(spec_A, max_states=12)
        p_B = mp.many_body_schmidt_probabilities(spec_B, max_states=12)
        np.testing.assert_allclose(p_A, p_B, atol=1.0e-13)


@pytest.mark.slow
def test_kahler_fermion_bipartition_schmidt_schur_and_ed():
    """Driven paired fermionic bipartition: A & B Schmidt spectra match to < 1e-13 and match Fock ED."""
    with jax.enable_x64():
        rng = np.random.default_rng(2011)
        n = 4
        H_bdg = _random_bdg(n, rng)
        g = mp.spin_from_generator(jnp.asarray(H_bdg), t=1.45)
        Gamma_f = g.nambu_covariance()
        np.testing.assert_allclose(Gamma_f @ Gamma_f, Gamma_f, atol=1.0e-13)

        sites_A = (0, 2)
        sites_B = mp.complement_sites(n, sites_A)
        Gamma_A = mp.restrict_fermion_covariance(Gamma_f, sites_A)
        Gamma_B = mp.restrict_fermion_covariance(Gamma_f, sites_B)

        spec_A = mp.fermion_schmidt_spectrum(Gamma_A)
        spec_B = mp.fermion_schmidt_spectrum(Gamma_B)
        np.testing.assert_allclose(spec_A.mode_entanglement, spec_B.mode_entanglement, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.kahler_eigenvalues, spec_B.kahler_eigenvalues, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.von_neumann_entropy, spec_B.von_neumann_entropy, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.renyi2_entropy, spec_B.renyi2_entropy, atol=1.0e-13)
        np.testing.assert_allclose(spec_A.von_neumann_entropy, fermions.entropy(Gamma_A), atol=1.0e-13)
        np.testing.assert_allclose(spec_A.renyi2_entropy, -fermions.log_purity(Gamma_A), atol=1.0e-13)

        # Majorana Schur normal form (including exact maximally mixed zero-mode case!)
        Gamma_m_A = fermions.majorana_covariance(Gamma_A)
        O_A, lam_A = mp.majorana_schur_decomposition(Gamma_m_A, special_orthogonal=True)
        m = len(sites_A)
        D_lam = jnp.diag(jnp.concatenate((lam_A, lam_A)))
        np.testing.assert_allclose(O_A @ O_A.T, jnp.eye(2 * m), atol=1.0e-13)
        np.testing.assert_allclose(jnp.linalg.det(O_A), 1.0, atol=1.0e-13)
        np.testing.assert_allclose(O_A @ (-mp._sigma(m, Gamma_m_A.dtype) @ D_lam) @ O_A.T, Gamma_m_A, atol=1.0e-13)

        # Exact zero-mode Schur check (maximally entangled subsystem Gamma_m = 0)
        O_zero, lam_zero = mp.majorana_schur_decomposition(jnp.zeros((4, 4)), special_orthogonal=True)
        np.testing.assert_allclose(O_zero @ O_zero.T, jnp.eye(4), atol=1.0e-14)
        np.testing.assert_allclose(jnp.linalg.det(O_zero), 1.0, atol=1.0e-14)
        np.testing.assert_allclose(lam_zero, jnp.zeros(2), atol=1.0e-14)

        # Verify exact many-body Schmidt probabilities against 2^4 dense Fock ED reduced density matrix
        sp_f = fock.FermionFock(n)
        H_f = fock.to_dense(QuadraticFermion(jnp.asarray(H_bdg)), sp_f)
        psi_ed = fock.expm_step(H_f, sp_f.vacuum(), 1.45, imag=True)
        rho_A = fock.partial_trace(psi_ed, sp_f, sites_A)
        sv_sq = np.sort(np.linalg.eigvalsh(np.asarray(rho_A)).real)[::-1]
        p_A = np.asarray(mp.many_body_schmidt_probabilities(spec_A, max_states=4))
        np.testing.assert_allclose(p_A, sv_sq, atol=1.0e-13)


# ---------------------------------------------------------------------------
# 3. Guaita, Hackl & Quella (2409.11628): Mp(2N) & Spin(2N) double-cover lifts vs Fock ED
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_metaplectic_2pi_sign_flip_and_cocycle_vs_fock_ed():
    """Bosonic 2pi rotation flips ket sign to -1 while returning covariance identically; cocycle matches ED < 1e-12."""
    with jax.enable_x64():
        # 1a. Pure 2pi and 4pi rotations of H = n + 1/2 on vacuum AND on squeezed+displaced state
        g_2pi = mp.metaplectic_from_generator(jnp.eye(2), t=2.0 * jnp.pi)
        g_4pi = mp.metaplectic_from_generator(jnp.eye(2), t=4.0 * jnp.pi)
        np.testing.assert_allclose(g_2pi.M, jnp.eye(2), atol=1.0e-13)
        np.testing.assert_allclose(g_2pi.phase, -1.0 + 0.0j, atol=1.0e-12)
        np.testing.assert_allclose(mp.metaplectic_vacuum_amplitude(g_2pi), -1.0 + 0.0j, atol=1.0e-12)
        np.testing.assert_allclose(mp.metaplectic_vacuum_amplitude(g_4pi), 1.0 + 0.0j, atol=1.0e-12)

        # Apply 2pi rotation to a nontrivial squeezed & displaced state |psi0> = g0 |0>
        h_sq = jnp.array([[0.0, 0.55], [0.55, 0.0]])
        g0 = mp.metaplectic_compose(
            mp.MetaplecticElement.displacement(jnp.array([0.8, -0.5])),
            mp.metaplectic_from_generator(h_sq, t=0.7),
        )
        g_rot = mp.metaplectic_compose(g_2pi, g0)
        d0, G0 = g0.ket_moments()
        d1, G1 = g_rot.ket_moments()
        np.testing.assert_allclose(d1, d0, atol=1.0e-13)
        np.testing.assert_allclose(G1, G0, atol=1.0e-13)
        np.testing.assert_allclose(mp.metaplectic_overlap(g0, g_rot), -1.0 + 0.0j, atol=1.0e-12)

        # 1b. Elliptic, hyperbolic, nilpotent, displaced generators + 3-way composition vs 1-mode Fock ED
        dim = 70
        sp_b1 = fock.BosonFock(1, dim)
        vac = np.asarray(sp_b1.vacuum())

        cases = [
            (np.array([[1.7, 0.4], [0.4, 1.3]]), np.array([0.35, -0.25]), 1.9),
            (np.array([[0.3, 0.5], [0.5, -0.2]]), np.array([0.1, 0.15]), 0.55),
            (np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([0.2, -0.1]), 0.8),
        ]
        U_prod = np.eye(dim, dtype=np.complex128)
        g_prod = mp.MetaplecticElement.identity(1)
        for h_q, d_l, t_val in cases:
            H_k = fock.to_dense(Harmonic(jnp.asarray(h_q), jnp.asarray(d_l)), sp_b1)
            U_k = np.asarray(fock.expm_herm(H_k, -1j * t_val))
            g_k = mp.metaplectic_from_generator(jnp.asarray(h_q), jnp.asarray(d_l), t=t_val)
            np.testing.assert_allclose(
                complex(mp.metaplectic_vacuum_amplitude(g_k)),
                complex(vac.conj() @ U_k @ vac),
                atol=1.0e-12,
            )
            U_prod = U_k @ U_prod
            g_prod = mp.metaplectic_compose(g_k, g_prod)

        np.testing.assert_allclose(
            complex(mp.metaplectic_vacuum_amplitude(g_prod)),
            complex(vac.conj() @ U_prod @ vac),
            atol=1.0e-11,
        )

        # 1c. Group associativity & 2-mode overlap vs Fock ED
        rng = np.random.default_rng(2409)
        d1 = 20
        sp_b2 = fock.BosonFock(2, d1)
        vac2 = np.asarray(sp_b2.vacuum())

        A1 = rng.normal(scale=0.18, size=(4, 4))
        h1 = 0.5 * (A1 + A1.T) + np.eye(4)
        A2 = rng.normal(scale=0.18, size=(4, 4))
        h2 = 0.5 * (A2 + A2.T) + 1.2 * np.eye(4)
        dv1 = rng.normal(scale=0.12, size=4)
        dv2 = rng.normal(scale=0.12, size=4)

        U1 = np.asarray(fock.expm_herm(fock.to_dense(Harmonic(jnp.asarray(h1), jnp.asarray(dv1)), sp_b2), -1j * 1.3))
        U2 = np.asarray(fock.expm_herm(fock.to_dense(Harmonic(jnp.asarray(h2), jnp.asarray(dv2)), sp_b2), -1j * 2.5))
        g1 = mp.metaplectic_from_generator(jnp.asarray(h1), jnp.asarray(dv1), 1.3)
        g2 = mp.metaplectic_from_generator(jnp.asarray(h2), jnp.asarray(dv2), 2.5)
        np.testing.assert_allclose(
            complex(mp.metaplectic_overlap(g1, g2)),
            complex(vac2.conj() @ U1.conj().T @ U2 @ vac2),
            atol=1.0e-12,
        )

        g3 = mp.metaplectic_from_generator(jnp.asarray(h1 + 0.3 * h2), jnp.asarray(dv1 - dv2), 0.7)
        lhs = mp.metaplectic_compose(mp.metaplectic_compose(g1, g2), g3)
        rhs = mp.metaplectic_compose(g1, mp.metaplectic_compose(g2, g3))
        np.testing.assert_allclose(lhs.M, rhs.M, atol=1.0e-12)
        np.testing.assert_allclose(lhs.d, rhs.d, atol=1.0e-12)
        np.testing.assert_allclose(lhs.phase, rhs.phase, atol=1.0e-12)


@pytest.mark.slow
def test_spin_group_2pi_sign_flip_cocycle_and_quasi_boundary_vs_fock_ed():
    """Fermionic Spin(2N) lift: 2pi sign flip, multi-step cocycle, and det(C)=0 quasi-boundary match ED < 1e-12."""
    with jax.enable_x64():
        n = 3
        sp_f3 = fock.FermionFock(n)
        vac = np.asarray(sp_f3.vacuum())

        # 2pi & 4pi fermion rotation on mode 0: H = n_0 - 1/2
        H_rot = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        H_rot[0, 0] = 1.0
        H_rot[n, n] = -1.0
        g_2pi = mp.spin_from_generator(jnp.asarray(H_rot), 2.0 * np.pi)
        g_4pi = mp.spin_from_generator(jnp.asarray(H_rot), 4.0 * np.pi)
        np.testing.assert_allclose(g_2pi.M, jnp.eye(2 * n), atol=1.0e-13)
        np.testing.assert_allclose(mp.spin_vacuum_amplitude(g_2pi), -1.0 + 0.0j, atol=1.0e-12)
        np.testing.assert_allclose(mp.spin_vacuum_amplitude(g_4pi), 1.0 + 0.0j, atol=1.0e-12)

        # Random paired BdG 4-way composition & overlap vs exact 2^3 Fock ED
        rng = np.random.default_rng(2410)
        U_prod = np.eye(1 << n, dtype=np.complex128)
        g_prod = mp.SpinGroupElement.identity(n)
        gs, Us = [], []
        for k in range(4):
            Hb = _random_bdg(n, rng)
            tk = 0.85 + 1.15 * k
            Uk = np.asarray(fock.expm_herm(fock.to_dense(QuadraticFermion(jnp.asarray(Hb)), sp_f3), -1j * tk))
            gk = mp.spin_from_generator(jnp.asarray(Hb), tk)
            np.testing.assert_allclose(
                complex(mp.spin_vacuum_amplitude(gk)),
                complex(vac.conj() @ Uk @ vac),
                atol=1.0e-12,
            )
            gs.append(gk)
            Us.append(Uk)
            U_prod = Uk @ U_prod
            g_prod = mp.spin_compose(gk, g_prod)

        np.testing.assert_allclose(
            complex(mp.spin_vacuum_amplitude(g_prod)),
            complex(vac.conj() @ U_prod @ vac),
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            complex(mp.spin_overlap(gs[0], gs[2])),
            complex(vac.conj() @ Us[0].conj().T @ Us[2] @ vac),
            atol=1.0e-12,
        )

        # Exact quasi-boundary B_G test: particle-hole pair flip |000> -> -i |110> (<0|U|0> = 0!)
        H_flip = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        H_flip[0, n + 1] = 1.0
        H_flip[1, n + 0] = -1.0
        H_flip[n + 1, 0] = 1.0
        H_flip[n + 0, 1] = -1.0
        U_fl = np.asarray(
            fock.expm_herm(fock.to_dense(QuadraticFermion(jnp.asarray(H_flip)), sp_f3), -0.5j * np.pi)
        )
        g_fl = mp.spin_from_generator(jnp.asarray(H_flip), np.pi / 2.0)
        np.testing.assert_allclose(complex(mp.spin_vacuum_amplitude(g_fl)), 0.0, atol=1.0e-12)
        g_fl2 = mp.spin_compose(g_fl, g_fl)
        np.testing.assert_allclose(
            complex(mp.spin_vacuum_amplitude(g_fl2)),
            complex(vac.conj() @ (U_fl @ U_fl) @ vac),
            atol=1.0e-12,
        )


@pytest.mark.slow
def test_spin_group_pure_jax_jit_and_vmap_vs_ed():
    """Verify Spin(2N) lift runs natively under jax.jit & jax.vmap including quasi-boundary zeros."""
    with jax.enable_x64():
        n = 3
        sp_f3 = fock.FermionFock(n)
        vac = np.asarray(sp_f3.vacuum())

        # (a) Random paired BdG sweep under jax.jit(jax.vmap(...)):
        rng = np.random.default_rng(202606)
        Hb = _random_bdg(n, rng)
        H_dense = fock.to_dense(QuadraticFermion(jnp.asarray(Hb)), sp_f3)
        ts = jnp.linspace(0.0, 4.5, 12)

        lift_vmap = jax.jit(jax.vmap(lambda t: mp.spin_from_generator(jnp.asarray(Hb), t)))
        amp_vmap = jax.jit(jax.vmap(mp.spin_vacuum_amplitude))
        gs_batch = lift_vmap(ts)
        amps_batch = amp_vmap(gs_batch)

        amps_ed = np.array(
            [complex(vac.conj() @ np.asarray(fock.expm_herm(H_dense, -1j * float(t))) @ vac) for t in np.asarray(ts)]
        )
        np.testing.assert_allclose(np.asarray(amps_batch), amps_ed, atol=1.0e-12)

        # (b) Batched spin_compose & spin_overlap under jax.jit(jax.vmap(...)):
        g_ref = jax.jit(mp.spin_from_generator)(jnp.asarray(Hb), jnp.asarray(1.25))
        U_ref = np.asarray(fock.expm_herm(H_dense, -1.25j))
        comp_amps = jax.jit(jax.vmap(lambda g: mp.spin_vacuum_amplitude(mp.spin_compose(g, g_ref))))(gs_batch)
        ov_amps = jax.jit(jax.vmap(lambda g: mp.spin_overlap(g_ref, g)))(gs_batch)
        comp_ed = np.array(
            [
                complex(vac.conj() @ np.asarray(fock.expm_herm(H_dense, -1j * float(t))) @ U_ref @ vac)
                for t in np.asarray(ts)
            ]
        )
        ov_ed = np.array(
            [
                complex(vac.conj() @ U_ref.conj().T @ np.asarray(fock.expm_herm(H_dense, -1j * float(t))) @ vac)
                for t in np.asarray(ts)
            ]
        )
        np.testing.assert_allclose(np.asarray(comp_amps), comp_ed, atol=1.0e-12)
        np.testing.assert_allclose(np.asarray(ov_amps), ov_ed, atol=1.0e-12)

        # (c) Quasi-boundary pair-flip sweep crossing exact det(C)=0 zeros at t = pi/2, 3*pi/2:
        H_flip = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        H_flip[0, n + 1] = 1.0
        H_flip[1, n + 0] = -1.0
        H_flip[n + 1, 0] = 1.0
        H_flip[n + 0, 1] = -1.0
        H_fl_dense = fock.to_dense(QuadraticFermion(jnp.asarray(H_flip)), sp_f3)
        ts_fl = jnp.array([0.0, 0.25 * np.pi, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi])
        gs_fl = jax.jit(jax.vmap(lambda t: mp.spin_from_generator(jnp.asarray(H_flip), t)))(ts_fl)
        amps_fl = jax.jit(jax.vmap(mp.spin_vacuum_amplitude))(gs_fl)
        assert bool(jnp.all(jnp.isfinite(amps_fl)))
        amps_fl_ed = np.array(
            [
                complex(vac.conj() @ np.asarray(fock.expm_herm(H_fl_dense, -1j * float(t))) @ vac)
                for t in np.asarray(ts_fl)
            ]
        )
        np.testing.assert_allclose(np.asarray(amps_fl), amps_fl_ed, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 4. 1707.05902 U_3 ParityFilter superposition interference vs dense Fock ED
# ---------------------------------------------------------------------------


def test_u3_parity_filter_superposition_interference_vs_ed():
    """Verify U_3 = cosh(alpha) + sinh(alpha) P norm & observable interference vs exact Fock ED."""
    with jax.enable_x64():
        dim = 70
        sp_b1 = fock.BosonFock(1, dim)
        (a_j,), (ad_j,) = sp_b1.boson_ops()
        (x_j,), _ = sp_b1.quadrature_ops()
        a_op, ad_op, x_op = np.asarray(a_j), np.asarray(ad_j), np.asarray(x_j)
        n_op = ad_op @ a_op
        P_op = np.asarray(sp_b1.parity_op())
        vac = sp_b1.vacuum()

        # Prepare displaced + squeezed Gaussian state via metaplectic_from_generator
        h_q = np.array([[1.4, 0.35], [0.35, 0.85]])
        d_l = np.array([0.45, -0.25])
        t_prep = 0.9
        g_plus = mp.metaplectic_from_generator(jnp.asarray(h_q), jnp.asarray(d_l), t=t_prep)
        H_prep = fock.to_dense(Harmonic(jnp.asarray(h_q), jnp.asarray(d_l)), sp_b1)
        psi_G = np.asarray(fock.expm_step(H_prep, vac, t_prep, imag=True))

        Delta_R, Gamma_b = g_plus.ket_moments()
        # Parity-reflected Gaussian component P |psi_G> has (-Delta_R, Gamma_b)
        g_minus = mp.MetaplecticElement(M=g_plus.M, d=-g_plus.d, phase=g_plus.phase)
        p_via_mp = complex(mp.metaplectic_overlap(g_plus, g_minus))
        p_val, P_bdb = boson_twist.boson_parity_2pt(Delta_R, Gamma_b, (0,))
        np.testing.assert_allclose(p_via_mp, complex(p_val), atol=1.0e-12)

        # Gaussian expectations <n> and <P n>
        n_G = 0.25 * (float(Gamma_b[0, 0] + Gamma_b[1, 1] + Delta_R[0] ** 2 + Delta_R[1] ** 2) - 2.0)
        Pn_G = float(jnp.real(P_bdb[0, 0]))
        x_G = float(Delta_R[0])

        for alpha in (-2.5, -0.7, 0.0, 0.7, 2.5):
            filt = ParityFilter(weight=jnp.tanh(2.0 * alpha), sign=1)
            assert not filt.is_unitary
            norm_ratio = float(jnp.real(filt.expectation(1.0, p_val)))
            norm_sq = float(np.cosh(2.0 * alpha)) * norm_ratio
            n_u3 = float(jnp.real(filt.expectation(n_G, Pn_G))) / norm_ratio
            x_u3 = x_G / norm_sq

            psi_u3 = (np.cosh(alpha) * np.eye(dim) + np.sinh(alpha) * P_op) @ psi_G
            norm_sq_ed = float(np.vdot(psi_u3, psi_u3).real)
            n_ed = float(np.vdot(psi_u3, n_op @ psi_u3).real) / norm_sq_ed
            x_ed = float(np.vdot(psi_u3, x_op @ psi_u3).real) / norm_sq_ed

            np.testing.assert_allclose(norm_sq, norm_sq_ed, atol=1.0e-12)
            np.testing.assert_allclose(n_u3, n_ed, atol=1.0e-12)
            np.testing.assert_allclose(x_u3, x_ed, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 5. Two-impurity Kondo TwoSpinParityDecoupling (normal & paired SC bath) vs ED
# ---------------------------------------------------------------------------


def test_two_impurity_kondo_spin_rotation_decoupling_normal_and_sc_vs_ed():
    """Verify R_x/R_y/R_z TwoSpinParityDecoupling on BOTH normal & BCS-paired states against dense ED."""
    with jax.enable_x64():
        L = 2
        n_modes = 2 * L  # gaussianx ordering: (dn_0, dn_1, up_0, up_1)
        sp_k = fock.FermionFock(n_modes, spinful=True)
        c_j, cd_j = sp_k.fermion_ops()
        c_ops, cd_ops = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
        c_dn, cd_dn = c_ops[:L], cd_ops[:L]
        c_up, cd_up = c_ops[L:], cd_ops[L:]
        dim_f = sp_k.dim
        I_f = np.eye(dim_f, dtype=np.complex128)

        # Bath spin operators s_j^a and global pi-rotations R_a = exp(i pi S_bath^a)
        sx_j_t, sy_j_t, sz_j_t = sp_k.spin_ops()
        sx_j = [np.asarray(x) for x in sx_j_t]
        sy_j = [np.asarray(x) for x in sy_j_t]
        sz_j = [np.asarray(x) for x in sz_j_t]
        S_bath = [sum(sx_j), sum(sy_j), sum(sz_j)]

        Rx, Ry, Rz = [np.asarray(fock.expm_herm(S_bath[a], 1j * np.pi)) for a in range(3)]
        N_tot = sum(cd_dn[j] @ c_dn[j] + cd_up[j] @ c_up[j] for j in range(L))
        even_mask = (np.round(np.diag(N_tot).real).astype(int) % 2) == 0

        # Check R_a are commuting Hermitian involutions on the ENTIRE even-N subspace & commute with s-wave BCS pairing!
        pair_op = sum(cd_up[j] @ cd_dn[j] + c_dn[j] @ c_up[j] for j in range(L))
        for Ra in (Rx, Ry, Rz):
            np.testing.assert_allclose(Ra @ pair_op - pair_op @ Ra, 0.0, atol=1.0e-13)
            Ra_e = Ra[np.ix_(even_mask, even_mask)]
            np.testing.assert_allclose(Ra_e @ Ra_e, np.eye(Ra_e.shape[0]), atol=1.0e-13)
            np.testing.assert_allclose(Ra_e, Ra_e.conj().T, atol=1.0e-13)
        np.testing.assert_allclose(
            (Rz @ Rx)[np.ix_(even_mask, even_mask)],
            Ry[np.ix_(even_mask, even_mask)],
            atol=1.0e-13,
        )

        # Full two-impurity Kondo + attractive Hubbard + BCS pairing Hamiltonian in (spin1 x spin2 x bath)
        SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)
        I4 = np.eye(4, dtype=np.complex128)
        sig1 = [np.kron(SX, I2), np.kron(SY, I2), np.kron(SZ, I2)]
        sig2 = [np.kron(I2, SX), np.kron(I2, SY), np.kron(I2, SZ)]

        U_attr, Delta_sc, J_k = 1.8, 0.35, 1.3
        H_bath = -(cd_dn[0] @ c_dn[1] + cd_dn[1] @ c_dn[0] + cd_up[0] @ c_up[1] + cd_up[1] @ c_up[0])
        H_bath += (U_attr / 2.0) * N_tot - U_attr * sum(
            cd_up[j] @ c_up[j] @ cd_dn[j] @ c_dn[j] for j in range(L)
        )
        H_bath += Delta_sc * pair_op

        H_full = np.kron(I4, H_bath)
        for a, s_list in enumerate((sx_j, sy_j, sz_j)):
            H_full += 0.5 * J_k * (np.kron(sig1[a], s_list[0]) + np.kron(sig2[a], s_list[1]))

        # Exact TwoSpinParityDecoupling U = V1 V2 using (Rz, Rx)
        V1 = (np.kron(I4, I_f) + 1j * np.kron(sig1[1] @ sig2[2], Rz)) / np.sqrt(2.0)
        V2 = (np.kron(I4, I_f) + 1j * np.kron(sig2[1], Rx)) / np.sqrt(2.0)
        U_dec = V1 @ V2
        H_rot = U_dec.conj().T @ H_full @ U_dec

        # Project onto TwoSpinParityDecoupling singlet sector (s1_x=-1, s2_z=-1) and even bath parity
        dec = TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0)
        s1, s2 = float(dec.s1_x), float(dec.s2_z)
        v_s1 = np.array([1.0, s1], dtype=np.complex128) / np.sqrt(2.0)  # |sigma_1^x = s1>
        v_s2 = np.array([1.0, 0.0] if s2 > 0 else [0.0, 1.0], dtype=np.complex128)  # |sigma_2^z = s2>
        v_spin = np.kron(v_s1, v_s2)

        # Analytic decoupled bath Hamiltonian in (s1, s2) sector
        H_dec_sec = (
            H_bath
            + 0.5 * J_k * (s1 * sx_j[0] - 1j * s2 * (Rz @ sy_j[0]) + s1 * s2 * (Rz @ sz_j[0]))
            + 0.5 * J_k * (-s2 * (Rx @ sx_j[1]) - 1j * (Rx @ sy_j[1]) + s2 * sz_j[1])
        )

        # Compare matrix blocks on even-N subspace to < 1e-13!
        P_spin = np.kron(v_spin.conj()[None, :], I_f)
        H_rot_sec = P_spin @ H_rot @ P_spin.conj().T
        np.testing.assert_allclose(
            H_rot_sec[np.ix_(even_mask, even_mask)],
            H_dec_sec[np.ix_(even_mask, even_mask)],
            atol=1.0e-13,
        )

        # Verify exact singlet ground-state redistribution identity <S1.S2> + sum_j <S1.s_j> == -3/4!
        H_even = H_dec_sec[np.ix_(even_mask, even_mask)]
        _, vecs = np.linalg.eigh(H_even)
        gs_even = vecs[:, 0]
        gs_full = np.zeros(dim_f, dtype=np.complex128)
        gs_full[even_mask] = gs_even

        S1S2_op = 0.25 * (-s1 * s2 * Rx + s2 * Ry + s1 * Rz)
        S1sb_op = 0.5 * (s1 * sum(sx_j) - 1j * s2 * (Rz @ sum(sy_j)) + s1 * s2 * (Rz @ sum(sz_j)))
        val_12 = float(np.vdot(gs_full, S1S2_op @ gs_full).real)
        val_1b = float(np.vdot(gs_full, S1sb_op @ gs_full).real)
        np.testing.assert_allclose(val_12 + val_1b, -0.75, atol=1.0e-13)

        # Also verify our gaussianx fermion_twist Gaussian evaluator matches dense ED on a random paired Gaussian state!
        rng = np.random.default_rng(777)
        Hb = _random_bdg(n_modes, rng)
        g_f = mp.spin_from_generator(jnp.asarray(Hb), 1.1)
        Gamma_f = g_f.nambu_covariance()
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        psi_f = np.asarray(
            fock.expm_step(fock.to_dense(QuadraticFermion(jnp.asarray(Hb)), sp_k), sp_k.vacuum(), 1.1, imag=True)
        )

        theta_z = jnp.concatenate([jnp.full(L, -0.5 * jnp.pi), jnp.full(L, 0.5 * jnp.pi)])
        rz_gauss = complex(fermion_twist.fermion_twisted_expect(Gamma_m, theta_z, is_majorana=True))
        rz_ed = complex(np.vdot(psi_f, Rz @ psi_f))
        np.testing.assert_allclose(rz_gauss, rz_ed, atol=1.0e-12)
