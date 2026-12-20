"""Fock-space verification of multi-Gaussian TDVP on `GaussianSum` (`2103.05530`, `2507.14076`).

1. Blockwise quantum geometric tensor, Kähler identity, and driver contracts.
2. Harmonic oscillator: a cat of coherent states evolves exactly, and GL4 conserves energy and norm.
3. Kerr oscillator: collapse into a two-component cat and full revival.
4. Bose–Hubbard dimer tunneling with coherent and with squeezed branches.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import fock
from gaussianx.operator import (
    BoseHubbard,
    Harmonic,
)
from gaussianx.vqs import BosonGaussian, BosonKet, Coherent, GaussianSum, branch_overlap
from gaussianx.vqs.gaussian_sum import gaussian_sum_tdvp_rhs
from gaussianx.vqs.gaussian_sum.siegel import _pure_boson_cov_from_xk
from gaussianx.vqs.gaussian_sum.superposition import _boson_gaussian_sum_qgt_and_chart


_normalize = jax.jit(GaussianSum.normalize)
_energy_and_norm = jax.jit(lambda state, H: (state.expect(H), state.norm_squared()))


def _two_coherent_branches() -> GaussianSum:
    """Superposition of two coherent kets with real coefficients."""
    kets = [
        BosonKet(Coherent(jnp.array([1.4, 0.3])), jnp.asarray(0.2)),
        BosonKet(Coherent(jnp.array([-1.1, 0.5])), jnp.asarray(-0.4)),
    ]
    return _normalize(GaussianSum.from_branches(jnp.array([0.8, -0.6]), kets))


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
    return _normalize(GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)))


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
        branches = Coherent(jnp.asarray(dR_tmp))
        target = Coherent(
            jnp.array([2.0 * alpha0[0].real, 2.0 * alpha0[1].real, 2.0 * alpha0[0].imag, 2.0 * alpha0[1].imag])
        )
        S, b = jax.jit(lambda s, t: (s.gram_matrix(), s.row_overlap(t)))(
            GaussianSum(jnp.ones((M,), dtype=jnp.complex128), branches), target
        )
        coeffs = np.linalg.solve(np.asarray(S) + 1.0e-10 * np.eye(M), np.asarray(b))

    dR = jnp.asarray(np.concatenate((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1))
    if squeezed:
        G0 = jnp.broadcast_to(jnp.diag(jnp.exp(jnp.array([0.2, -0.3, -0.2, 0.3]))), (M, 4, 4))
        return _normalize(GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), BosonGaussian(dR, G0)))
    return _normalize(GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)))


# ---------------------------------------------------------------------------
# 0. Exact Blockwise AD QGT, Kähler Identity, & Driver Contracts
# ---------------------------------------------------------------------------


def test_bosonic_gaussian_sum_qgt_and_kahler():
    """Blockwise QGT matches full AD and satisfies the Kähler identity on squeezed & coherent sums."""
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
        st_sq = _normalize(GaussianSum.from_branches(c0, sq_kets))
        assert st_sq.needs_retraction

        @jax.jit
        def qgt_and_reference(st):
            O0, v, g, w, state_from_delta, pb = _boson_gaussian_sum_qgt_and_chart(st)
            zP = jnp.zeros((3 * (2 + pb),), dtype=jnp.float64)

            def full_ov(d1, d2):
                s1, s2 = state_from_delta(d1), state_from_delta(d2)
                S12 = jax.vmap(lambda a: jax.vmap(lambda b: branch_overlap(a, b))(s2.branches))(s1.branches)
                return jnp.vdot(s1.coeffs, S12 @ s2.coeffs)

            v_ref = jax.jacfwd(full_ov, argnums=1)(zP, zP)
            M_ref = jax.jacfwd(jax.jacfwd(full_ov, argnums=1), argnums=0)(zP, zP).T
            Q_ref = M_ref / O0 - jnp.outer(v_ref.conj(), v_ref) / (O0 * O0)
            return (v, g, w), (v_ref, 2.0 * Q_ref.real, 2.0 * Q_ref.imag), st.tangent_geometry().kahler_defect(rtol_g=1e-10)

        blockwise, reference, kd_sq = qgt_and_reference(st_sq)
        for got, want in zip(blockwise, reference, strict=True):
            assert_allclose(got, want, atol=1e-13)
        assert float(kd_sq) < 1e-9

        st_coh = _two_coherent_branches()
        assert not st_coh.needs_retraction
        kd_coh = jax.jit(lambda st: st.tangent_geometry().kahler_defect(rtol_g=1e-10))(st_coh)
        assert float(kd_coh) < 1e-12


def test_bosonic_gaussian_sum_driver_contracts():
    """Real coefficients are promoted in real time, and the tracked phase completes the Schrödinger ray."""
    with jax.enable_x64():
        H_harm = BoseHubbard(jnp.array([[1.3]]), jnp.array([0.0]))
        st_coh = _two_coherent_branches()

        end_auto = ng.driver.RealTime(H_harm, st_coh, dt=0.02).run(5)
        end_geom = ng.driver.RealTime(H_harm, st_coh, dt=0.02, principle="lagrangian", track_phase=True).run(5)
        sp = fock.BosonFock(1, 20)
        psi_auto = np.asarray(fock.state_vector(end_auto, sp, normalize=False))
        psi_geom = np.exp(1j * float(end_geom.phase)) * np.asarray(
            fock.state_vector(end_geom.state, sp, normalize=False)
        )
        assert_allclose(psi_geom, psi_auto, atol=1e-8)


def test_bosonic_gaussian_sum_imaginary_time_lowers_energy():
    """Natural-gradient imaginary time lowers the anharmonic energy and keeps the norm."""
    with jax.enable_x64():
        H_kerr = BoseHubbard(jnp.array([[1.0]]), jnp.array([0.8]))
        st_ite0 = _ring_seed_1mode(1.0 + 0.0j, M=2, radius=0.6)
        st_ite1 = ng.driver.ImaginaryTime(H_kerr, st_ite0, dt=0.05).run(10)
        (E0, _), (E1, n2) = _energy_and_norm(st_ite0, H_kerr), _energy_and_norm(st_ite1, H_kerr)
        assert E1 < E0 - 0.5
        assert_allclose(n2, 1.0, atol=2e-3)


# ---------------------------------------------------------------------------
# 1. Exact evolution of a coherent cat in a harmonic well
# ---------------------------------------------------------------------------


def test_harmonic_oscillator_cat_states_exact_evolution_and_gl4_conservation():
    r"""Under $H = \omega n + E_0$ every branch rotates rigidly, including the global phase $e^{-iE_0t}$."""
    with jax.enable_x64():
        # (x^2 + p^2)/4 = n + 1/2, so H = omega n + E0 uses h_b = omega I_2.
        omega, E0_shift = 1.25, 0.37
        H = Harmonic(jnp.diag(jnp.array([omega, omega])), constant=E0_shift - 0.5 * omega)
        alphas = np.array([1.2 + 0.3j, -0.9 + 0.6j, 0.2 - 1.1j], dtype=np.complex128)
        coeffs = np.array([0.6 + 0.2j, -0.45 + 0.5j, 0.35 - 0.25j], dtype=np.complex128)

        def cat(c, a):
            return GaussianSum(jnp.asarray(c), Coherent(jnp.asarray(np.stack((2.0 * a.real, 2.0 * a.imag), axis=-1))))

        st0 = cat(coeffs, alphas).normalize()
        dt, n_steps = 0.02, 100
        T = dt * n_steps
        fin, (E, n2) = ng.driver.RealTime(H, st0, dt=dt, integrator="gl4").trajectory(
            n_steps, lambda s, H, _: (s.expect(H), s.norm_squared()), stride=25
        )
        assert_allclose(E, E[0], atol=1e-12)
        assert_allclose(n2, 1.0, atol=1e-12)

        exact = cat(np.asarray(st0.coeffs) * np.exp(-1j * E0_shift * T), alphas * np.exp(-1j * omega * T))
        sp = fock.BosonFock(1, 30)
        assert_allclose(
            fock.state_vector(fin, sp, normalize=False), fock.state_vector(exact, sp, normalize=False), atol=1e-6
        )


# ---------------------------------------------------------------------------
# 2. Kerr oscillator: cat-state collapse and full revival
# ---------------------------------------------------------------------------


def test_kerr_oscillator_cat_collapse_and_revival_vs_fock_ed():
    r"""Six coherent branches follow the collapse to a two-component cat at half period and the revival at $2\pi/K$."""
    with jax.enable_x64():
        omega, K, alpha0 = 1.0, 2.0, 0.8
        H = BoseHubbard(jnp.array([[omega]]), jnp.array([K]))
        n_half = 160
        dt = math.pi / K / n_half

        sp = fock.BosonFock(1, 20)
        n = np.asarray(sp.occupations[:, 0], dtype=np.float64)
        E_n = omega * n + 0.5 * K * n * (n - 1.0)
        state = _ring_seed_1mode(alpha0 + 0.0j, M=6)
        psi0 = np.asarray(fock.state_vector(state, sp))
        for half_periods in (1, 2):
            state = ng.driver.RealTime(H, state, dt=dt, integrator="gl4").run(n_half)
            psi_ed = np.exp(-1j * E_n * half_periods * math.pi / K) * psi0
            assert fock.fidelity(psi_ed, fock.state_vector(state, sp, normalize=True)) > 0.99


# ---------------------------------------------------------------------------
# 3. Bose–Hubbard dimer tunneling
# ---------------------------------------------------------------------------


_DIMER_HOPPING = jnp.array([[0.0, -1.0], [-1.0, 0.0]])


def _dimer_ket(state: GaussianSum, cutoff: int = 10) -> np.ndarray:
    """Normalized Fock vector of a sum of two-site coherent states."""
    n = np.arange(cutoff)
    norm = np.sqrt([float(math.factorial(k)) for k in n])
    x, p = np.split(np.asarray(state.branches.Delta_R), 2, axis=-1)
    alpha = 0.5 * (x + 1j * p)
    site = np.exp(-0.5 * np.abs(alpha[..., None]) ** 2) * alpha[..., None] ** n / norm
    psi = np.einsum("a,am,an->mn", np.asarray(state.coeffs), site[:, 0], site[:, 1]).ravel()
    return psi / np.linalg.norm(psi)


def _dimer_ed(H, state: GaussianSum, t: float, cutoff: int = 10) -> np.ndarray:
    """Exact evolution for time `t` of a sum of coherent states."""
    evals, evecs = np.linalg.eigh(fock.compile_operator(H, fock.BosonFock(2, cutoff)).to_dense())
    return evecs @ (np.exp(-1j * t * evals) * (evecs.conj().T @ _dimer_ket(state)))


def test_bose_hubbard_dimer_coherent_vs_fock_ed():
    """Six coherent branches follow interacting tunneling through a full population transfer."""
    with jax.enable_x64():
        H = BoseHubbard(_DIMER_HOPPING, jnp.array([0.8, 0.8]))
        state0 = _bose_hubbard_dimer_seed(np.array([1.2 + 0.0j, 0.0j]), M=6)
        n_steps, dt = 50, 0.04
        state = ng.driver.RealTime(H, state0, dt=dt).run(n_steps)
        assert abs(np.vdot(_dimer_ed(H, state0, n_steps * dt), _dimer_ket(state))) ** 2 > 0.93
        assert_allclose(_energy_and_norm(state, H), _energy_and_norm(state0, H), atol=1e-2)


def test_bose_hubbard_dimer_squeezed_vs_fock_ed():
    """Squeezed branches rotate exactly at $U=0$, track the interacting dimer, and stay symplectically pure."""
    with jax.enable_x64():
        # Stepping eagerly over one compiled velocity avoids compiling the velocity once per Runge–Kutta stage.
        velocity = jax.jit(gaussian_sum_tdvp_rhs)
        n_steps, dt = 25, 0.04
        T = n_steps * dt

        def evolve(state, U):
            H = BoseHubbard(_DIMER_HOPPING, jnp.array([U, U]))
            for _ in range(n_steps):
                state = ng.dynamics.rk4_step(velocity, state, dt, H).retract()
            assert float(jnp.max(ng.bosons.purity_defect(state.branches.Gamma_b))) < 1e-13
            return H, state

        seed = _bose_hubbard_dimer_seed(np.array([1.2 + 0.0j, 0.0j]), M=4, squeezed=True, r0=0.45, r1=0.30)

        # Free tunneling acts on the quadratures as the orthogonal symplectic matrix of exp(-i h T).
        squeezing = jnp.exp(jnp.array([0.2, -0.3, -0.2, 0.3]))
        Gamma0 = jnp.broadcast_to(jnp.diag(squeezing), seed.branches.Gamma_b.shape)
        displacements = jnp.array([[2.0, 0.0, 0.5, 0.0], [-2.0, 0.5, 0.0, 0.5], [0.0, 2.0, 0.0, -1.0], [0.0, -2.0, -0.5, 1.0]])
        free0 = _normalize(GaussianSum(jnp.array([0.6, 0.5j, -0.4, 0.3 + 0.2j]), BosonGaussian(displacements, Gamma0)))
        _, free = evolve(free0, 0.0)
        u = math.cos(T) * jnp.eye(2) + 1j * math.sin(T) * jnp.array([[0.0, 1.0], [1.0, 0.0]])
        S = jnp.block([[u.real, -u.imag], [u.imag, u.real]])
        assert_allclose(free.branches.Delta_R, free0.branches.Delta_R @ S.T, atol=2e-3)
        assert_allclose(free.branches.Gamma_b, S @ Gamma0 @ S.T, atol=2e-3)
        assert_allclose(jnp.abs(free.coeffs), jnp.abs(free0.coeffs), atol=2e-3)

        H, state = evolve(seed, 0.8)
        density = np.abs(_dimer_ed(H, seed, T).reshape(10, 10)) ** 2
        occupations = [density.sum(1) @ np.arange(10), density.sum(0) @ np.arange(10)]
        number = jax.jit(lambda s, h: s.expect(BoseHubbard(h, jnp.zeros(2))))
        measured = [float(number(state, jnp.diag(jnp.eye(2)[j]))) for j in range(2)]
        assert_allclose(measured, occupations, atol=0.1)
