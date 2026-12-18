"""Tests for Layer-0 wigner primitives, Layer-1 WignerGaussianSum, and Layer-4 wigner_vmg."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import wigner
from gaussianx.models.wigner_vmg import (
    KerrLatticeSpec,
    evolve_wigner_vmg,
    exact_kerr_1mode_ed,
    exact_kerr_multimode_ed,
    fock_wigner_1mode,
    kerr_fock_lindblad_rhs,
    vmg_metric_and_force,
    vmg_tdvp_rhs,
)
from gaussianx.vqs import WignerGaussianSum


def _squeezed_coherent_fock(n_cut: int, alpha_c: complex, r: float, phi: float) -> np.ndarray:
    a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
    ad = a.conj().T
    D = np.asarray(jax.scipy.linalg.expm(jnp.asarray(alpha_c * ad - np.conj(alpha_c) * a)))
    z = r * np.exp(1j * phi)
    S = np.asarray(jax.scipy.linalg.expm(jnp.asarray(0.5 * (np.conj(z) * (a @ a) - z * (ad @ ad)))))
    ket = D @ S @ np.eye(n_cut, 1)
    return ket @ ket.conj().T


def test_wigner_lindblad_matches_fock_ed_machine_precision():
    """Verify 1-mode local & 2-mode hopping/nonlocal Wigner Lindblad kernels against Fock ED."""
    with jax.enable_x64():
        n_cut = 52
        a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
        ad = a.conj().T
        a2, ad2 = a @ a, ad @ ad

        rho1 = _squeezed_coherent_fock(n_cut, 0.30 - 0.20j, 0.20, 0.65)
        rho2 = _squeezed_coherent_fock(n_cut, -0.18 + 0.32j, 0.16, -0.95)
        mu1 = jnp.asarray([0.30, -0.20], dtype=jnp.float64) * math.sqrt(2.0)
        mu2 = jnp.asarray([-0.18, 0.32], dtype=jnp.float64) * math.sqrt(2.0)
        S1_b = wigner.squeezed_covariance_blocks(jnp.array([0.20]), jnp.array([0.65]))
        S2_b = wigner.squeezed_covariance_blocks(jnp.array([0.16]), jnp.array([-0.95]))
        S1_d = S1_b[0]
        S2_d = S2_b[0]

        U, Delta, G, gamma, eta = 1.3, 0.4, 0.7 - 0.5j, 0.8, 0.6
        H = 0.5 * U * (ad2 @ a2) + 0.5 * G * ad2 + 0.5 * np.conj(G) * a2 - Delta * (ad @ a)
        L_rho2 = (
            -1j * (H @ rho2 - rho2 @ H)
            + gamma * (a @ rho2 @ ad - 0.5 * (ad @ a @ rho2 + rho2 @ ad @ a))
            + eta * (a2 @ rho2 @ ad2 - 0.5 * (ad2 @ a2 @ rho2 + rho2 @ ad2 @ a2))
        )
        fock_ref = float(np.real(np.trace(rho1 @ L_rho2)))

        val_b = float(
            2.0
            * math.pi
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_block(
                    mu1, S1_b, mu2, S2_b, U=U, Delta=Delta, G_re=G.real, G_im=G.imag, gamma=gamma, eta=eta
                )
            )
        )
        val_d = float(
            2.0
            * math.pi
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_dense(
                    mu1, S1_d, mu2, S2_d, U=U, Delta=Delta, G_re=G.real, G_im=G.imag, gamma=gamma, eta=eta
                )
            )
        )
        assert abs(val_b - fock_ref) < 1e-12
        assert abs(val_d - fock_ref) < 1e-12
        assert abs(val_b - val_d) < 1e-14

        # Two-mode hopping + nonlocal jump operator (a_1 + a_2)
        n2 = 20
        a_s = np.diag(np.sqrt(np.arange(1, n2, dtype=np.float64)), k=1).astype(np.complex128)
        a1 = np.kron(a_s, np.eye(n2))
        a2m = np.kron(np.eye(n2), a_s)
        ad1, ad2m = a1.conj().T, a2m.conj().T

        rA = np.kron(
            _squeezed_coherent_fock(n2, 0.22 - 0.10j, 0.14, 0.4),
            _squeezed_coherent_fock(n2, -0.14 + 0.18j, 0.11, -0.5),
        )
        rB = np.kron(
            _squeezed_coherent_fock(n2, -0.10 + 0.20j, 0.09, 1.0),
            _squeezed_coherent_fock(n2, 0.18 - 0.12j, 0.13, 0.25),
        )
        muA = jnp.asarray([0.22, -0.10, -0.14, 0.18], dtype=jnp.float64) * math.sqrt(2.0)
        muB = jnp.asarray([-0.10, 0.20, 0.18, -0.12], dtype=jnp.float64) * math.sqrt(2.0)
        SA_b = wigner.squeezed_covariance_blocks(jnp.array([0.14, 0.11]), jnp.array([0.4, -0.5]))
        SB_b = wigner.squeezed_covariance_blocks(jnp.array([0.09, 0.13]), jnp.array([1.0, 0.25]))
        SA_d = wigner.blocks_to_dense(SA_b)
        SB_d = wigner.blocks_to_dense(SB_b)

        J_hop, kappa = 0.75, 0.45
        H_J = -J_hop * (ad1 @ a2m + ad2m @ a1)
        L_nl = math.sqrt(kappa) * (a1 + a2m)
        L_rB = -1j * (H_J @ rB - rB @ H_J) + (
            L_nl @ rB @ L_nl.conj().T - 0.5 * (L_nl.conj().T @ L_nl @ rB + rB @ L_nl.conj().T @ L_nl)
        )
        ref2 = float(np.real(np.trace(rA @ L_rB)))
        edges = jnp.array([[0, 1]], dtype=jnp.int32)
        v2_b = float(
            (2.0 * math.pi) ** 2
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_block(
                    muA, SA_b, muB, SB_b, hop_edges=edges, J_hop=J_hop, nonlocal_edges=edges, kappa=kappa
                )
            )
        )
        v2_d = float(
            (2.0 * math.pi) ** 2
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_dense(
                    muA, SA_d, muB, SB_d, hop_edges=edges, J_hop=J_hop, nonlocal_edges=edges, kappa=kappa
                )
            )
        )
        assert abs(v2_b - ref2) < 1e-11
        assert abs(v2_d - ref2) < 1e-11


def test_wigner_generating_function_and_cptp_channel():
    """Verify generating function AD derivatives and Gaussian CPTP map."""
    with jax.enable_x64():
        mu1 = jnp.array([0.4 + 0.2j, -0.3 + 0.1j])
        mu2 = jnp.array([-0.2 + 0.15j, 0.5 - 0.25j])
        S1 = wigner.squeezed_covariance_blocks(jnp.array([0.2]), jnp.array([0.5]))[0]
        S2 = wigner.squeezed_covariance_blocks(jnp.array([0.15]), jnp.array([-0.7]))[0]
        z0 = wigner.wigner_generating_function(jnp.zeros(2), jnp.zeros(2), mu1, S1, mu2, S2)
        ov = wigner.pair_overlap_dense(mu1, S1, mu2, S2)
        assert abs(complex(z0) - complex(ov)) < 1e-14

        # Pure loss Gaussian CPTP channel on vacuum preserves vacuum covariance 0.5 * I
        eta_tr = 0.7
        X = math.sqrt(eta_tr) * jnp.eye(2)
        Y = 0.5 * (1.0 - eta_tr) * jnp.eye(2)
        mu_out, S_out = wigner.gaussian_cptp_channel(jnp.array([1.0, -0.5]), 0.5 * jnp.eye(2), X, Y)
        assert np.allclose(np.asarray(mu_out), math.sqrt(eta_tr) * np.array([1.0, -0.5]), atol=1e-14)
        assert np.allclose(np.asarray(S_out), 0.5 * np.eye(2), atol=1e-14)


@pytest.mark.slow
def test_vmg_1mode_kerr_matches_fock_ed():
    """Verify VMG Lindblad TDVP vs exact Fock ED on 2507.14076 Fig. 3 parameters."""
    with jax.enable_x64():
        spec = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.0)
        ed = exact_kerr_1mode_ed(spec, n_cutoff=36, t_final=2.5, n_save=25, dt=0.005)
        st0 = WignerGaussianSum.from_vacuum_spectators(
            1, 8, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, seed=7
        )
        st_fin, ts, obs = evolve_wigner_vmg(
            st0,
            spec,
            t_final=2.5,
            dt=0.005,
            n_save=25,
            reg=1e-11,
            integrator="rk4",
            observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"], s.observables()["parity"]),
        )
        tr_t, n_t, par_t = obs
        assert float(jnp.max(jnp.abs(tr_t - 1.0))) < 1e-13
        assert float(jnp.max(jnp.abs(n_t - ed["n_t"]))) < 5e-3
        assert float(jnp.max(jnp.abs(par_t - ed["parity_t"]))) < 5e-3

        # Also check Wigner evaluation matches exact Fock Wigner function
        qs = np.linspace(-2.5, 2.5, 11)
        W_ed = fock_wigner_1mode(ed["rho_final"], qs, qs)
        Q, P = np.meshgrid(qs, qs)
        xi = jnp.asarray(np.stack([Q, P], axis=-1))
        W_vmg = np.asarray(st_fin.eval(xi))
        assert float(np.max(np.abs(W_vmg - W_ed))) < 5e-3


@pytest.mark.slow
def test_vmg_relative_reg_multimode_and_tensor_shift_fock_ed():
    """Verify scale-invariant relative_reg on M=4 peak_normalized VMG and O(M n_c^{2M}) Lindblad RHS."""
    with jax.enable_x64():
        # (a) Tensor-shift kerr_fock_lindblad_rhs vs explicit dense Kronecker Lindbladian on 1, 2, 3 modes:
        rng = np.random.default_rng(250714)

        def _kron_ops(n_modes: int, n_cut: int):
            a1 = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
            I1 = np.eye(n_cut, dtype=np.complex128)
            ops = []
            for m in range(n_modes):
                mat = np.array([[1.0 + 0.0j]])
                for k in range(n_modes):
                    mat = np.kron(mat, a1 if k == m else I1)
                ops.append(mat)
            return ops

        def _dense_lindblad_rhs(rho: np.ndarray, spec: KerrLatticeSpec, n_cut: int) -> np.ndarray:
            a_list = _kron_ops(spec.n_modes, n_cut)
            ad_list = [a.conj().T for a in a_list]
            D = n_cut**spec.n_modes
            H = np.zeros((D, D), dtype=np.complex128)
            out = np.zeros((D, D), dtype=np.complex128)
            for m in range(spec.n_modes):
                a, ad = a_list[m], ad_list[m]
                n_op = ad @ a
                a2, ad2 = a @ a, ad @ ad
                H += (
                    0.5 * spec.U * (ad2 @ a2)
                    - spec.Delta * n_op
                    + 0.5 * spec.G * ad2
                    + 0.5 * np.conj(spec.G) * a2
                )
                if spec.gamma != 0.0:
                    out += spec.gamma * (a @ rho @ ad - 0.5 * (n_op @ rho + rho @ n_op))
                if spec.eta != 0.0:
                    ad2a2 = ad2 @ a2
                    out += spec.eta * (a2 @ rho @ ad2 - 0.5 * (ad2a2 @ rho + rho @ ad2a2))
            for i, j in spec.hop_edges:
                H += -spec.J_hop * (ad_list[i] @ a_list[j] + ad_list[j] @ a_list[i])
            for i, j in spec.nonlocal_edges:
                L = math.sqrt(spec.kappa) * (a_list[i] + a_list[j])
                LdL = L.conj().T @ L
                out += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
            return out - 1j * (H @ rho - rho @ H)

        cases = [
            (
                KerrLatticeSpec(n_modes=1, U=0.7, Delta=0.25, G=0.4 - 0.3j, gamma=0.9, eta=0.35),
                7,
            ),
            (
                KerrLatticeSpec(
                    n_modes=2,
                    U=0.6,
                    Delta=-0.2,
                    G=0.3 + 0.25j,
                    gamma=0.8,
                    eta=0.25,
                    hop_edges=((0, 1),),
                    J_hop=0.55,
                    nonlocal_edges=((0, 1),),
                    kappa=0.4,
                ),
                5,
            ),
            (
                KerrLatticeSpec(
                    n_modes=3,
                    U=0.5,
                    Delta=0.1,
                    G=0.25 + 0.2j,
                    gamma=0.7,
                    eta=0.2,
                    hop_edges=((0, 1), (1, 2), (2, 0)),
                    J_hop=0.45,
                    nonlocal_edges=((0, 1), (1, 2), (2, 0)),
                    kappa=0.35,
                ),
                4,
            ),
        ]
        for spec, n_cut in cases:
            D = n_cut**spec.n_modes
            A_r = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
            rho = A_r @ A_r.conj().T
            rho /= np.trace(rho)
            rhs_ref = _dense_lindblad_rhs(rho, spec, n_cut)
            rhs_ts = np.asarray(jax.jit(kerr_fock_lindblad_rhs, static_argnames=("spec",))(jnp.asarray(rho), spec))
            np.testing.assert_allclose(rhs_ts, rhs_ref, atol=1e-13)

        # (b) exact_kerr_multimode_ed matches exact_kerr_1mode_ed on 1-mode & preserves trace on 2-mode:
        spec1 = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.1)
        ed1_ref = exact_kerr_1mode_ed(spec1, n_cutoff=14, t_final=0.4, n_save=5, dt=0.01)
        ed1_mm = exact_kerr_multimode_ed(spec1, n_cutoff=14, t_final=0.4, n_save=5, dt=0.01)
        np.testing.assert_allclose(ed1_mm["n_t"], ed1_ref["n_t"], atol=1e-13)
        np.testing.assert_allclose(ed1_mm["parity_t"], ed1_ref["parity_t"], atol=1e-13)
        np.testing.assert_allclose(ed1_mm["rho_final"], ed1_ref["rho_final"], atol=1e-13)

        spec2 = KerrLatticeSpec(
            n_modes=2, U=0.4, Delta=0.0, G=0.25 + 0.1j, gamma=0.8, hop_edges=((0, 1),), J_hop=0.4,
            nonlocal_edges=((0, 1),), kappa=0.3,
        )
        ed2 = exact_kerr_multimode_ed(spec2, n_cutoff=6, t_final=0.2, n_save=4, dt=0.01)
        rho2_mat = np.asarray(ed2["rho_final"]).reshape((36, 36))
        np.testing.assert_allclose(np.trace(rho2_mat), 1.0, atol=1e-13)
        np.testing.assert_allclose(rho2_mat, rho2_mat.conj().T, atol=1e-13)
        assert ed2["n_t"].shape == (5,) and ed2["parity_t"].shape == (5,)

        # (c) Scale-invariant relative_reg=True on M=4 with peak_normalized=True:
        M4 = 4
        ring4 = tuple((i, (i + 1) % M4) for i in range(M4))
        spec4 = KerrLatticeSpec(
            n_modes=M4, U=0.2, Delta=0.0, G=0.5 + 0.5j, gamma=1.0, hop_edges=ring4, J_hop=0.3
        )
        st4 = WignerGaussianSum.from_vacuum_spectators(
            M4, 4, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, seed=11
        )
        # Verify vmg_tdvp_rhs with relative_reg=True equals relative_reg=False at matched absolute scale:
        T4, _ = vmg_metric_and_force(st4, spec4)
        scale4 = float(jnp.maximum(jnp.trace(T4) / T4.shape[0], 1e-30))
        rhs_rel = vmg_tdvp_rhs(st4, spec4, reg=1e-8, relative_reg=True)
        rhs_abs = vmg_tdvp_rhs(st4, spec4, reg=1e-8 * scale4, relative_reg=False)
        for a, b in zip(jax.tree.leaves(rhs_rel), jax.tree.leaves(rhs_abs)):
            np.testing.assert_allclose(a, b, atol=1e-12)

        # Short M=4 evolution with peak_normalized=True & relative_reg=True stays finite with trace = 1:
        st4_fin, _, obs4 = evolve_wigner_vmg(
            st4,
            spec4,
            t_final=0.3,
            dt=0.01,
            n_save=5,
            reg=1e-9,
            peak_normalized=True,
            relative_reg=True,
            observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"]),
        )
        tr4, n4 = obs4
        assert bool(jnp.all(jnp.isfinite(tr4))) and bool(jnp.all(jnp.isfinite(n4)))
        assert float(jnp.max(jnp.abs(tr4 - 1.0))) < 1e-13
        assert float(n4[-1]) > 0.01


def test_vmg_integrators_agree_on_single_gaussian():
    """Fixed-step RK4 and adaptive Dormand–Prince / Tsitouras runs give the same observables."""
    with jax.enable_x64():
        spec = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.1)
        # One Gaussian without parity images: a well-conditioned metric, so the trajectory
        # is insensitive to roundoff and the integrators can be compared tightly.
        st0 = WignerGaussianSum.from_vacuum_spectators(
            1, 1, cov_kind="squeezed_cartesian", even_parity=False, seed=7
        )
        runs = {}
        for integrator in ("rk4", "dopri5", "tsit5"):
            _, ts, obs = evolve_wigner_vmg(
                st0,
                spec,
                t_final=0.3,
                dt=0.002,
                n_save=3,
                peak_normalized=True,
                integrator=integrator,
                rtol=1e-9,
                atol=1e-11,
                observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"]),
            )
            assert ts.shape == (4,)
            runs[integrator] = np.stack([np.asarray(o) for o in obs])
        assert runs["rk4"][1, -1] > 1e-2  # the squeezing drive populates the mode
        np.testing.assert_allclose(runs["rk4"][0], 1.0, atol=1e-13)
        for integrator in ("dopri5", "tsit5"):
            np.testing.assert_allclose(runs[integrator], runs["rk4"], atol=1e-10)

        with pytest.raises(ValueError, match="Unknown integrator"):
            evolve_wigner_vmg(st0, spec, t_final=0.3, integrator="euler")
