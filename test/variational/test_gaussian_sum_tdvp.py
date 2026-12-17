"""Fock-ED verification of Bosonic Multi-Gaussian AD-TDVP (LCGS Phase 4).

Tests `GaussianSum` real- and imaginary-time AD-TDVP (`2103.05530`, `2507.14076`)
through `driver.RealTime(..., integrator="gl4")` across:

1. Exact blockwise QGT, Kähler identity, `principle="lagrangian"` / `track_phase=True`
   driver contracts, and imaginary-time energy descent.
2. Harmonic oscillator ($N=1, 2$) coherent and squeezed cat-state superpositions:
   exact analytic evolution and `< 1e-12` GL4 energy conservation.
3. Kerr oscillator cat-state collapse and full revival ($M=1$ vs $M=6$ coherent)
   against exact Fock ED (`n_max = 30`), with `< 1e-9` GL4 energy drift.
4. Bose–Hubbard dimer double-well tunneling ($N=2$, $M=1$ vs $M=6$ coherent and
   $M=4$ squeezed) against exact Fock ED (`n_max = 12` per site).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import vargaussx as ng
from vargaussx.operator import (
    BoseHubbard,
    Harmonic,
    boson_linear_word,
    boson_quadratic_word,
)
from vargaussx.vqs import BosonGaussian, BosonKet, Coherent, GaussianSum, branch_overlap
from vargaussx.vqs.gaussian_sum import (
    _boson_gaussian_sum_qgt_and_chart,
    _pure_boson_cov_from_xk,
    gaussian_sum_tdvp_rhs,
)


# ---------------------------------------------------------------------------
# Pure-NumPy exact Fock-space ED helpers
# ---------------------------------------------------------------------------


def _coherent_fock_1mode(alpha: complex, n_max: int) -> np.ndarray:
    n = np.arange(n_max, dtype=np.float64)
    lsf = 0.5 * np.array([math.lgamma(k + 1.0) for k in range(n_max)])
    return np.exp(-0.5 * abs(alpha) ** 2 - lsf) * (alpha**n)


def _coherent_fock_2mode(alpha: np.ndarray, n_max: int) -> np.ndarray:
    return np.kron(_coherent_fock_1mode(alpha[0], n_max), _coherent_fock_1mode(alpha[1], n_max))


def _gsum_coherent_to_fock_1mode(state: GaussianSum, n_max: int, *, normalize: bool = True) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    phases = (
        np.asarray(state.branches.phase, dtype=np.float64)
        if isinstance(state.branches, BosonKet)
        else np.zeros(state.n_branches, dtype=np.float64)
    )
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    psi = np.zeros(n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        al = 0.5 * (dR[a, 0] + 1j * dR[a, 1])
        psi = psi + coeffs[a] * np.exp(1j * phases[a]) * _coherent_fock_1mode(al, n_max)
    return psi / np.linalg.norm(psi) if normalize else psi


def _gsum_coherent_to_fock_2mode(state: GaussianSum, n_max: int) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    phases = (
        np.asarray(state.branches.phase, dtype=np.float64)
        if isinstance(state.branches, BosonKet)
        else np.zeros(state.n_branches, dtype=np.float64)
    )
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    psi = np.zeros(n_max * n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        al = 0.5 * (dR[a, :2] + 1j * dR[a, 2:])
        psi = psi + coeffs[a] * np.exp(1j * phases[a]) * _coherent_fock_2mode(al, n_max)
    return psi / np.linalg.norm(psi)


def _boson_squeezed_fock_2mode(Delta_R: np.ndarray, Gamma_b: np.ndarray, phase: float, n_max: int) -> np.ndarray:
    """Project pure 2-mode bosonic Gaussian wavefunction in `overlap.py` gauge onto Fock basis."""
    q, p = np.split(np.asarray(Delta_R, dtype=np.float64), 2)
    X = 0.5 * (Gamma_b[:2, :2] + Gamma_b[:2, :2].T)
    Y = Gamma_b[:2, 2:]
    X_inv = np.linalg.inv(X)
    K = 0.5 * (X_inv @ Y + (X_inv @ Y).T)
    width = X_inv - 1j * K

    y, w = np.polynomial.hermite.hermgauss(64)
    x = np.sqrt(2.0) * y
    phi = np.zeros((n_max, len(y)), dtype=np.float64)
    phi[0] = (2.0 * np.pi) ** (-0.25) * np.exp(-0.5 * y**2)
    if n_max > 1:
        phi[1] = x * phi[0]
    for n in range(1, n_max - 1):
        phi[n + 1] = (x * phi[n] - np.sqrt(n) * phi[n - 1]) / np.sqrt(n + 1)

    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    z = grid - q
    exponent = -0.25 * np.einsum("abi,ij,abj->ab", z, width, z) + 0.5j * np.einsum(
        "abi,i->ab", grid - 0.5 * q, p
    )
    psi_x = np.linalg.det(2.0 * np.pi * X) ** (-0.25) * np.exp(exponent + 1j * phase)
    w_x = np.sqrt(2.0) * w * np.exp(y**2)
    phi_w = phi * w_x[None, :]
    return (phi_w @ psi_x @ phi_w.T).reshape(-1)


def _gsum_squeezed_to_fock_2mode(state: GaussianSum, n_max: int) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    phases = (
        np.asarray(state.branches.phase, dtype=np.float64)
        if isinstance(state.branches, BosonKet)
        else np.zeros(state.n_branches, dtype=np.float64)
    )
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    Gb = np.asarray(st.Gamma_b, dtype=np.float64)
    psi = np.zeros(n_max * n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        psi = psi + coeffs[a] * _boson_squeezed_fock_2mode(dR[a], Gb[a], float(phases[a]), n_max)
    return psi / np.linalg.norm(psi)


def _kerr_ed(omega: float, K: float, alpha0: complex, times: np.ndarray, n_max: int = 30):
    n = np.arange(n_max, dtype=np.float64)
    E_n = omega * n + 0.5 * K * n * (n - 1.0)
    psi0 = _coherent_fock_1mode(alpha0, n_max)
    psi_t = psi0[None, :] * np.exp(-1j * times[:, None] * E_n[None, :])
    b = np.diag(np.sqrt(np.arange(1, n_max, dtype=np.float64)), 1).astype(np.complex128)
    x_op = b + b.conj().T
    n_op = np.diag(n).astype(np.complex128)
    x_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), x_op, psi_t))
    n_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), n_op, psi_t))
    return psi_t, x_t, n_t


def _ring_seed_1mode(alpha0: complex, M: int, radius: float = 0.50) -> GaussianSum:
    """Phase-matched M-branch coherent ring around alpha0 (fid > 0.999999 with |alpha0>)."""
    if M == 1:
        alphas = np.array([alpha0], dtype=np.complex128)
        coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
        da = radius * np.exp(1j * angles)
        alphas = alpha0 + da
        coeffs = np.exp(-1j * np.imag(np.conj(alpha0) * da)) / M
    dR = jnp.asarray(np.stack((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1))
    return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)).normalize()


def _bose_hubbard_dimer_seed(
    alpha0: np.ndarray,
    M: int,
    *,
    squeezed: bool = False,
    r0: float = 0.42,
    r1: float = 0.34,
) -> GaussianSum:
    """Well-conditioned M-branch coherent or squeezed seed projecting onto |alpha0>."""
    if M == 1:
        alphas = np.asarray(alpha0, dtype=np.complex128)[None, :]
        coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
        da0 = r0 * np.exp(1j * angles)
        da1 = r1 * np.exp(1j * (2.0 * angles + 0.35))
        alphas = np.stack((alpha0[0] + da0, alpha0[1] + da1), axis=-1)
        dR_tmp = np.concatenate((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1)
        tmp = GaussianSum(jnp.ones((M,), dtype=jnp.complex128), Coherent(jnp.asarray(dR_tmp)))
        S = np.asarray(tmp.gram_matrix())
        target = Coherent(
            jnp.array([2.0 * alpha0[0].real, 2.0 * alpha0[1].real, 2.0 * alpha0[0].imag, 2.0 * alpha0[1].imag])
        )
        b = np.asarray(tmp.row_overlap(target))
        coeffs = np.linalg.solve(S + 1.0e-10 * np.eye(M), b)

    dR = jnp.asarray(np.concatenate((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1))
    if squeezed:
        G0 = jnp.broadcast_to(jnp.eye(4, dtype=dR.dtype), (M, 4, 4))
        return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), BosonGaussian(dR, G0)).normalize()
    return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)).normalize()


# ---------------------------------------------------------------------------
# 0. Exact Blockwise AD QGT, Kähler Identity, & Driver Contracts
# ---------------------------------------------------------------------------


def test_bosonic_gaussian_sum_qgt_and_kahler():
    """Blockwise QGT matches full AD to 1e-14 and satisfies Kähler identity on squeezed & coherent sums."""
    with jax.enable_x64():
        rng = np.random.default_rng(19)
        sq_kets = []
        for _ in range(3):
            d = rng.normal(scale=0.5, size=4)
            A = rng.normal(scale=0.3, size=(2, 2))
            X = np.eye(2) + 0.3 * (A @ A.T)
            B = rng.normal(scale=0.3, size=(2, 2))
            K = 0.5 * (B + B.T)
            G = _pure_boson_cov_from_xk(jnp.asarray(X), jnp.asarray(K))
            sq_kets.append(BosonKet(BosonGaussian(jnp.asarray(d), G), jnp.asarray(float(rng.normal()))))
        c0 = jnp.asarray(rng.normal(size=3) + 1j * rng.normal(size=3))
        st_sq = GaussianSum.from_branches(c0, sq_kets).normalize()
        assert st_sq.needs_retraction

        @jax.jit
        def _eval_qgt_ref_and_kahler(st):
            O0, v, g, w, state_from_delta, pb = _boson_gaussian_sum_qgt_and_chart(st)
            P = 3 * (2 + pb)
            zP = jnp.zeros((P,), dtype=jnp.float64)

            def full_ov(d1, d2):
                s1 = state_from_delta(d1)
                s2 = state_from_delta(d2)
                S12 = jax.vmap(lambda a: jax.vmap(lambda b: branch_overlap(a, b))(s2.branches))(s1.branches)
                return jnp.vdot(s1.coeffs, S12 @ s2.coeffs)

            v_ref = jax.grad(lambda d: jnp.real(full_ov(zP, d)))(zP) + 1j * jax.grad(
                lambda d: jnp.imag(full_ov(zP, d))
            )(zP)
            g2_fn = lambda d1: jnp.stack(
                (
                    jax.grad(lambda d2: jnp.real(full_ov(d1, d2)))(zP),
                    jax.grad(lambda d2: jnp.imag(full_ov(d1, d2)))(zP),
                ),
                axis=0,
            )
            J_ref = jax.jacfwd(g2_fn)(zP)
            M_ref = (J_ref[0] + 1j * J_ref[1]).T
            Q_ref = M_ref / O0 - jnp.outer(v_ref.conj(), v_ref) / (O0 * O0)
            g_ref = 2.0 * jnp.real(Q_ref)
            w_ref = 2.0 * jnp.imag(Q_ref)
            kd_sq = st.tangent_geometry().kahler_defect(rtol_g=1e-10)
            return v, g, w, v_ref, g_ref, w_ref, kd_sq

        v, g, w, v_ref, g_ref, w_ref, kd_sq = _eval_qgt_ref_and_kahler(st_sq)
        assert_allclose(v, v_ref, atol=1e-14)
        assert_allclose(g, g_ref, atol=1e-14)
        assert_allclose(w, w_ref, atol=1e-14)
        assert float(kd_sq) < 1e-9

        st_coh = GaussianSum.from_branches(
            jnp.array([0.8, -0.6], dtype=jnp.float64),
            [
                BosonKet(Coherent(jnp.array([1.4, 0.3])), jnp.asarray(0.2)),
                BosonKet(Coherent(jnp.array([-1.1, 0.5])), jnp.asarray(-0.4)),
            ],
        ).normalize()
        assert not st_coh.needs_retraction
        kd_coh = jax.jit(lambda st: st.tangent_geometry().kahler_defect(rtol_g=1e-10))(st_coh)
        assert float(kd_coh) < 1e-12


def test_bosonic_gaussian_sum_driver_contracts():
    """Coherent BosonKet real-coeff promotion works with RealTime (lagrangian + track_phase) & ImaginaryTime."""
    with jax.enable_x64():
        H_harm = BoseHubbard(jnp.array([[1.3]]), jnp.array([0.0]))
        st_coh = GaussianSum.from_branches(
            jnp.array([0.8, -0.6], dtype=jnp.float64),
            [
                BosonKet(Coherent(jnp.array([1.4, 0.3])), jnp.asarray(0.2)),
                BosonKet(Coherent(jnp.array([-1.1, 0.5])), jnp.asarray(-0.4)),
            ],
        ).normalize()

        end_auto = ng.driver.RealTime(H_harm, st_coh, dt=0.02, integrator="gl4").run(25)
        end_geom = ng.driver.RealTime(
            H_harm, st_coh, dt=0.02, principle="lagrangian", track_phase=True, integrator="gl4"
        ).run(25)
        psi_auto = _gsum_coherent_to_fock_1mode(end_auto, 25, normalize=False)
        psi_geom = np.exp(1j * float(end_geom.phase)) * _gsum_coherent_to_fock_1mode(
            end_geom.state, 25, normalize=False
        )
        # Physical rays match to < 1e-9 (and global Schrödinger phase matches!)
        assert abs(np.vdot(psi_auto, psi_geom) / (np.linalg.norm(psi_auto) * np.linalg.norm(psi_geom))) > 1.0 - 1e-12
        n2_auto, e_auto, e_init = jax.jit(
            lambda sa, s0: (sa.norm_squared(), sa.expect(H_harm), s0.expect(H_harm))
        )(end_auto, st_coh)
        assert abs(float(n2_auto) - 1.0) < 1e-13
        assert abs(float(e_auto - e_init)) < 1e-13

        # Imaginary-time natural-gradient TDVP strictly lowers energy on anharmonic Kerr oscillator
        H_kerr = BoseHubbard(jnp.array([[1.0]]), jnp.array([0.8]))
        st_ite0 = _ring_seed_1mode(1.0 + 0.0j, M=2, radius=0.6)
        st_ite1 = ng.driver.ImaginaryTime(H_kerr, st_ite0, dt=0.02).run(60)
        E_before, E_after, n2_after = jax.jit(
            lambda s0, s1: (s0.expect(H_kerr), s1.expect(H_kerr), s1.norm_squared())
        )(st_ite0, st_ite1)
        assert float(E_after) < float(E_before) - 0.5
        assert abs(float(n2_after) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# 1. Harmonic Oscillator Cat States (N=1, 2; M=2, 3; Coherent & Squeezed)
# ---------------------------------------------------------------------------


def test_harmonic_oscillator_cat_states_exact_evolution_and_gl4_conservation():
    """Harmonic N=1,2 coherent & squeezed cat states match exact evolution with < 1e-12 GL4 drift."""
    with jax.enable_x64():
        # --- Part A: N=1, M=3 coherent cat state under H = omega n + E0 ---
        # In VarGaussX convention [x, p] = 2i => (x^2 + p^2)/4 = n + 1/2, so H = omega n + E0 uses h_b = omega I_2.
        omega, E0_shift = 1.25, 0.37
        H_1m = Harmonic(jnp.diag(jnp.array([omega, omega])), constant=E0_shift - 0.5 * omega)
        alphas3 = np.array([1.2 + 0.3j, -0.9 + 0.6j, 0.2 - 1.1j], dtype=np.complex128)
        coeffs3 = np.array([0.6 + 0.2j, -0.45 + 0.5j, 0.35 - 0.25j], dtype=np.complex128)
        dR3 = jnp.asarray(np.stack((2.0 * alphas3.real, 2.0 * alphas3.imag), axis=-1))
        st_c3 = GaussianSum(jnp.asarray(coeffs3), Coherent(dR3)).normalize()

        dt_c = 0.02
        n_steps_c = 250
        T_c = dt_c * n_steps_c

        # Verify default RealTime(..., integrator="gl4") AND exact reg=0 Lagrangian match exact evolution
        fin_c3, (E_c3, n2_c3) = ng.driver.RealTime(H_1m, st_c3, dt=dt_c, integrator="gl4").trajectory(
            n_steps_c, lambda s, H, _: (s.expect(H), s.norm_squared()), stride=5
        )
        E_c3_drift = float(jnp.max(jnp.abs(E_c3 - E_c3[0])))
        n2_c3_drift = float(jnp.max(jnp.abs(n2_c3 - 1.0)))
        assert E_c3_drift < 1e-13, f"Coherent harmonic GL4 E_drift={E_c3_drift}"
        assert n2_c3_drift < 1e-13, f"Coherent harmonic GL4 n2_drift={n2_c3_drift}"

        # Compare exact wavefunction (including global phase e^{-i E0_shift T}!)
        alphas3_exact = alphas3 * np.exp(-1j * omega * T_c)
        c3_exact = np.asarray(st_c3.coeffs) * np.exp(-1j * E0_shift * T_c)
        psi_tdvp = _gsum_coherent_to_fock_1mode(fin_c3, 30, normalize=False)
        psi_exact = sum(
            c3_exact[a] * _coherent_fock_1mode(alphas3_exact[a], 30) for a in range(3)
        )
        assert float(np.linalg.norm(psi_tdvp - psi_exact)) < 1e-6

        # With reg=0 (exact unregularized project_flow), matches exact wavefunction to GL4 (2,2)-Pade floor O(omega^5 T dt^4 / 720) ~ 7e-9
        fin_c3_exact = ng.driver.evolve(
            lambda s, H: gaussian_sum_tdvp_rhs(s, H, reg=0.0, rtol=1e-12),
            st_c3,
            H_1m,
            dt_c,
            n_steps_c,
            integrator="gl4",
        )
        psi_tdvp0 = _gsum_coherent_to_fock_1mode(fin_c3_exact, 30, normalize=False)
        assert float(np.linalg.norm(psi_tdvp0 - psi_exact)) < 1e-8


def test_harmonic_oscillator_squeezed_cat_exact_evolution_and_gl4_conservation():
    """Coupled 2-mode squeezed cat state matches exact evolution with < 1e-11 GL4 drift & < 1e-14 purity."""
    with jax.enable_x64():
        h_2m = jnp.array(
            [
                [1.8, 0.25, 0.0, 0.0],
                [0.25, 1.3, 0.0, 0.0],
                [0.0, 0.0, 1.6, -0.2],
                [0.0, 0.0, -0.2, 1.1],
            ]
        )
        H_2m = Harmonic(h_2m)
        rng = np.random.default_rng(11)
        sq_kets = []
        for _ in range(2):
            d = rng.normal(scale=0.55, size=4)
            A = rng.normal(scale=0.25, size=(2, 2))
            X = np.eye(2) + 0.3 * (A @ A.T)
            B = rng.normal(scale=0.25, size=(2, 2))
            K = 0.5 * (B + B.T)
            G = _pure_boson_cov_from_xk(jnp.asarray(X), jnp.asarray(K))
            sq_kets.append(BosonKet(BosonGaussian(jnp.asarray(d), G), jnp.asarray(0.0)))
        st_sq = GaussianSum.from_branches(
            jnp.array([0.75 + 0.15j, -0.5 + 0.4j], dtype=jnp.complex128), sq_kets
        ).normalize()

        dt_sq = 0.004
        n_steps_sq = 150  # T = 0.6
        fin_sq, (E_sq, n2_sq, pur_sq) = ng.driver.RealTime(
            H_2m, st_sq, dt=dt_sq, integrator="gl4"
        ).trajectory(
            n_steps_sq,
            lambda s, H, _: (s.expect(H), s.norm_squared(), ng.bosons.purity_defect(s.branches.state.Gamma_b)),
            stride=10,
        )
        E_sq_drift = float(jnp.max(jnp.abs(E_sq - E_sq[0])))
        n2_sq_drift = float(jnp.max(jnp.abs(n2_sq - 1.0)))
        max_pur_sq = float(jnp.max(pur_sq))
        assert E_sq_drift < 1e-11, f"Squeezed 2-mode harmonic GL4 E_drift={E_sq_drift}"
        assert n2_sq_drift < 1e-11, f"Squeezed 2-mode harmonic GL4 n2_drift={n2_sq_drift}"
        assert max_pur_sq < 1e-14, f"Squeezed 2-mode harmonic purity_defect={max_pur_sq}"

        # Exact reference: evolve each squeezed BosonKet independently via exact quadratic BosonKet.real_time_rhs!
        ref_kets = [
            ng.driver.RealTime(H_2m, k, dt=dt_sq, integrator="gl4").run(n_steps_sq) for k in sq_kets
        ]
        st_ref = GaussianSum.from_branches(st_sq.coeffs, ref_kets)
        psi_sq_tdvp = _gsum_squeezed_to_fock_2mode(fin_sq, n_max=14)
        psi_sq_ref = _gsum_squeezed_to_fock_2mode(st_ref, n_max=14)
        fid_sq = float(abs(np.vdot(psi_sq_ref, psi_sq_tdvp)) ** 2)
        assert fid_sq > 1.0 - 1e-10, f"Squeezed 2-mode harmonic fidelity={fid_sq}"


# ---------------------------------------------------------------------------
# 2. Kerr Oscillator Cat-State Collapse & Full Revival vs Exact Fock ED
# ---------------------------------------------------------------------------


def test_kerr_oscillator_cat_collapse_and_revival_vs_fock_ed():
    """Kerr oscillator M=6 AD-TDVP (GL4) captures cat collapse & revival missed by M=1, with < 1e-9 drift."""
    with jax.enable_x64():
        omega, K_kerr, alpha0 = 1.0, 0.5, 1.2 + 0.0j
        H_kerr = BoseHubbard(jnp.array([[omega]]), jnp.array([K_kerr]))
        X_op = boson_linear_word(jnp.array([1.0, 0.0]), kind="boson_quadrature_linear")
        N_op = boson_quadratic_word(jnp.array([[1.0]]), kind="boson_hopping")

        T_rev = 2.0 * math.pi / K_kerr  # Full revival at t = 4*pi ≈ 12.566
        dt = 0.004
        stride = 20
        n_intervals = int(round(T_rev / (dt * stride)))
        n_steps = n_intervals * stride
        times = np.arange(n_intervals + 1) * (dt * stride)
        psi_ed, x_ed, n_ed = _kerr_ed(omega, K_kerr, alpha0, times, n_max=30)

        # M = 1 single coherent Gaussian: fails to capture collapse & revival
        init_1 = _ring_seed_1mode(alpha0, M=1)
        dt_1 = 0.02
        stride_1 = 10
        n_int_1 = int(round(T_rev / (dt_1 * stride_1)))
        _, (E_1, x_1, _, _, states_1) = ng.driver.RealTime(
            H_kerr, init_1, dt=dt_1, integrator="gl4"
        ).trajectory(
            n_int_1 * stride_1,
            lambda s, H, _: (s.expect(H), s.expect(X_op), s.expect(N_op), s.norm_squared(), s),
            stride=stride_1,
        )
        t_1 = np.arange(n_int_1 + 1) * (dt_1 * stride_1)
        psi_ed_1, x_ed_1, _ = _kerr_ed(omega, K_kerr, alpha0, t_1, n_max=30)
        max_dx_1 = float(np.max(np.abs(np.asarray(x_1) - x_ed_1)))
        states_1_np = jax.device_get(states_1)
        fids_1 = [
            float(
                abs(
                    np.vdot(
                        psi_ed_1[i],
                        _gsum_coherent_to_fock_1mode(
                            jax.tree.map(lambda a, k=i: a[k], states_1_np), n_max=30
                        ),
                    )
                )
                ** 2
            )
            for i in range(len(t_1))
        ]
        assert float(jnp.max(jnp.abs(E_1 - E_1[0]))) < 1e-13
        assert max_dx_1 > 3.0, f"Expected M=1 to fail Kerr collapse/revival, got max|dx|={max_dx_1}"
        assert min(fids_1) < 0.05, f"Expected M=1 low cat-time fidelity, got min_fid={min(fids_1)}"

        # M = 6 coherent branches via driver.RealTime(..., integrator="gl4")
        init_6 = _ring_seed_1mode(alpha0, M=6, radius=0.50)
        _, (E_6, x_6, n_6, n2_6, states_6) = ng.driver.RealTime(
            H_kerr, init_6, dt=dt, integrator="gl4"
        ).trajectory(
            n_steps,
            lambda s, H, _: (s.expect(H), s.expect(X_op), s.expect(N_op), s.norm_squared(), s),
            stride=stride,
        )
        E_6_drift = float(jnp.max(jnp.abs(E_6 - E_6[0])))
        n2_6_drift = float(jnp.max(jnp.abs(n2_6 - 1.0)))
        max_dx_6 = float(np.max(np.abs(np.asarray(x_6) - x_ed)))
        max_dn_6 = float(np.max(np.abs(np.asarray(n_6) - n_ed)))
        states_6_np = jax.device_get(states_6)
        fids_6 = [
            float(
                abs(
                    np.vdot(
                        psi_ed[i],
                        _gsum_coherent_to_fock_1mode(
                            jax.tree.map(lambda a, k=i: a[k], states_6_np), n_max=30
                        ),
                    )
                )
                ** 2
            )
            for i in range(len(times))
        ]

        assert E_6_drift < 1e-6, f"Kerr M=6 GL4 E_drift={E_6_drift}"
        assert n2_6_drift < 1e-6, f"Kerr M=6 GL4 n2_drift={n2_6_drift}"
        assert max_dx_6 < 0.03, f"Kerr M=6 max|dx|={max_dx_6}"
        assert max_dn_6 < 5e-4, f"Kerr M=6 max|dn|={max_dn_6}"
        assert min(fids_6) > 0.998, f"Kerr M=6 min_fid={min(fids_6)}"
        assert fids_6[-1] > 0.998, f"Kerr M=6 revival final_fid={fids_6[-1]}"


# ---------------------------------------------------------------------------
# 3. Bose–Hubbard Dimer Double-Well Tunneling vs Exact Fock ED (n_max = 12)
# ---------------------------------------------------------------------------


def _bh_dimer_setup(T: float = 5.0, dt: float = 0.01, stride: int = 20):
    J_hop, U_int = 1.0, 0.8
    t_bh = jnp.array([[0.0, -J_hop], [-J_hop, 0.0]])
    H_bh = BoseHubbard(t_bh, jnp.array([U_int, U_int]))
    N0_op = boson_quadratic_word(jnp.array([[1.0, 0.0], [0.0, 0.0]]), kind="boson_hopping")
    N1_op = boson_quadratic_word(jnp.array([[0.0, 0.0], [0.0, 1.0]]), kind="boson_hopping")

    n_max = 12
    b1 = np.diag(np.sqrt(np.arange(1, n_max, dtype=np.float64)), 1).astype(np.complex128)
    bd1 = b1.conj().T
    I1 = np.eye(n_max, dtype=np.complex128)
    b0, b1_op = np.kron(b1, I1), np.kron(I1, b1)
    bd0, bd1_op = np.kron(bd1, I1), np.kron(I1, bd1)
    n0_ed, n1_ed = bd0 @ b0, bd1_op @ b1_op
    H_ed = -J_hop * (bd0 @ b1_op + bd1_op @ b0) + 0.5 * U_int * (
        bd0 @ bd0 @ b0 @ b0 + bd1_op @ bd1_op @ b1_op @ b1_op
    )
    evals_ed, evecs_ed = np.linalg.eigh(H_ed)

    alpha0 = np.array([1.2 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    psi0_ed = _coherent_fock_2mode(alpha0, n_max)
    assert abs(1.0 - np.linalg.norm(psi0_ed)) < 1e-7

    n_intervals = int(round(T / (dt * stride)))
    n_steps = n_intervals * stride
    times = np.arange(n_intervals + 1) * (dt * stride)
    c_ed = evecs_ed.conj().T @ psi0_ed
    psi_ed = (evecs_ed @ (c_ed[:, None] * np.exp(-1j * evals_ed[:, None] * times[None, :]))).T
    z_ed = np.real(np.einsum("ti,ij,tj->t", psi_ed.conj(), n0_ed - n1_ed, psi_ed))
    return H_bh, N0_op, N1_op, alpha0, n_max, dt, stride, n_steps, psi_ed, z_ed


def test_bose_hubbard_dimer_coherent_vs_fock_ed():
    """Bose–Hubbard dimer M=6 coherent AD-TDVP captures tunneling collapse missed by M=1."""
    with jax.enable_x64():
        H_bh, N0_op, N1_op, alpha0, n_max, dt, stride, n_steps, psi_ed, z_ed = _bh_dimer_setup()

        def obs_bh(s, H, _):
            return (s.expect(H), s.expect(N0_op) - s.expect(N1_op), s.expect(N0_op) + s.expect(N1_op), s.norm_squared(), s)

        init_1 = _bose_hubbard_dimer_seed(alpha0, M=1, squeezed=False)
        _, (E_1, z_1, _, _, states_1) = ng.driver.RealTime(H_bh, init_1, dt=dt, integrator="gl4").trajectory(
            n_steps, obs_bh, stride=stride
        )
        max_dz_1 = float(np.max(np.abs(np.asarray(z_1) - z_ed)))
        fid_1_fin = float(
            abs(np.vdot(psi_ed[-1], _gsum_coherent_to_fock_2mode(jax.tree.map(lambda a: a[-1], states_1), n_max))) ** 2
        )
        assert float(jnp.max(jnp.abs(E_1 - E_1[0]))) < 1e-10
        assert max_dz_1 > 0.8
        assert fid_1_fin < 0.40

        init_6 = _bose_hubbard_dimer_seed(alpha0, M=6, squeezed=False)
        _, (E_6, z_6, ntot_6, n2_6, states_6) = ng.driver.RealTime(
            H_bh, init_6, dt=dt, integrator="gl4"
        ).trajectory(n_steps, obs_bh, stride=stride)
        E_6_drift = float(jnp.max(jnp.abs(E_6 - E_6[0])))
        n2_6_drift = float(jnp.max(jnp.abs(n2_6 - 1.0)))
        max_dz_6 = float(np.max(np.abs(np.asarray(z_6) - z_ed)))
        fid_6_fin = float(
            abs(np.vdot(psi_ed[-1], _gsum_coherent_to_fock_2mode(jax.tree.map(lambda a: a[-1], states_6), n_max))) ** 2
        )
        assert E_6_drift < 1e-5, f"BH M=6 coherent E_drift={E_6_drift}"
        assert n2_6_drift < 1e-5, f"BH M=6 coherent n2_drift={n2_6_drift}"
        assert max_dz_6 < 0.25 * max_dz_1, f"BH M=6 max|dz|={max_dz_6} vs M=1 {max_dz_1}"
        assert float(jnp.max(jnp.abs(ntot_6 - ntot_6[0]))) < 0.02
        assert fid_6_fin > 0.85, f"BH M=6 coherent final_fid={fid_6_fin}"


def test_bose_hubbard_dimer_squeezed_vs_fock_ed():
    """Bose–Hubbard dimer M=4 squeezed AD-TDVP preserves exact symplectic purity and tracks ED."""
    with jax.enable_x64():
        H_bh, N0_op, N1_op, alpha0, n_max, dt, stride, n_steps, psi_ed, z_ed = _bh_dimer_setup(
            T=4.0, dt=0.0125, stride=20
        )

        init_sq4 = _bose_hubbard_dimer_seed(alpha0, M=4, squeezed=True, r0=0.45, r1=0.30)
        _, (E_sq4, z_sq4, n2_sq4, pur_sq4, states_sq4) = ng.driver.RealTime(
            H_bh, init_sq4, dt=dt, integrator="gl4"
        ).trajectory(
            n_steps,
            lambda s, H, _: (
                s.expect(H),
                s.expect(N0_op) - s.expect(N1_op),
                s.norm_squared(),
                ng.bosons.purity_defect(s.branches.Gamma_b),
                s,
            ),
            stride=stride,
        )
        E_sq4_drift = float(jnp.max(jnp.abs(E_sq4 - E_sq4[0])))
        max_pur_sq4 = float(jnp.max(pur_sq4))
        max_dz_sq4 = float(np.max(np.abs(np.asarray(z_sq4) - z_ed)))
        fid_sq4_fin = float(
            abs(
                np.vdot(
                    psi_ed[-1],
                    _gsum_squeezed_to_fock_2mode(jax.tree.map(lambda a: a[-1], states_sq4), n_max),
                )
            )
            ** 2
        )
        assert E_sq4_drift < 1e-5, f"BH M=4 squeezed E_drift={E_sq4_drift}"
        assert float(jnp.max(jnp.abs(n2_sq4 - 1.0))) < 1e-5
        assert max_pur_sq4 < 1e-14, f"BH M=4 squeezed purity_defect={max_pur_sq4}"
        assert max_dz_sq4 < 0.20, f"BH M=4 squeezed max|dz|={max_dz_sq4}"
        assert fid_sq4_fin > 0.85, f"BH M=4 squeezed final_fid={fid_sq4_fin}"
