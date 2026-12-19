"""Contracts of states, frames and solvers, and derivatives at singular points."""

import math
import subprocess
import sys
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx import dynamics, solvers
from gaussianx.gaussian import overlap, pfaffian
from gaussianx.operator import InFrame
from gaussianx.transformations import Filter, LangFirsov
from gaussianx.vqs import (
    FermionGaussian,
    NonGaussian,
    SpinSlater,
    TransformedState,
)


def _skew(rng, n, rank=None):
    """Build a random n x n complex skew-symmetric matrix with specified even rank."""
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    if rank is not None and rank < n:
        Q, _ = np.linalg.qr(A)
        blocks = np.zeros((n, n), dtype=np.complex128)
        for k in range(rank // 2):
            v = rng.normal() + 1j * rng.normal()
            blocks[2 * k, 2 * k + 1] = v
            blocks[2 * k + 1, 2 * k] = -v
        return jnp.asarray(Q @ blocks @ Q.T)
    return jnp.asarray(A - A.T)


def test_singlet_flow_is_smooth_at_zero_pairing():
    """The covariance and flow of a singlet pair have regular values and gradients as |q| vanishes."""
    Delta, xi, T = 0.7, -0.4, 0.3

    @jax.jit
    def evaluate(q):
        s, r = dynamics.singlet_covariance(q)
        gradient = jax.grad(lambda x: jnp.sum(dynamics.singlet_covariance(x)[1] ** 2))(q)
        in_s = jax.grad(lambda x: jnp.sum(dynamics.singlet_rhs(q, x, Delta, xi, T)))(s)
        return s, r, dynamics.singlet_rhs(q, s, Delta, xi, T), gradient, in_s

    for s_val in (0.0, 1e-8, 1e-4, 0.5):
        q = jnp.array([s_val * 0.6, s_val * 0.8])
        s, r, rhs, gradient, in_s = evaluate(q)
        np.testing.assert_allclose(s, s_val, rtol=1e-13, atol=1e-15)
        assert jnp.all(jnp.isfinite(gradient)) and jnp.isfinite(in_s)
        if s_val <= 1e-4:
            # Leading orders: r = q (1 - s^2 / 3) and a transverse factor 4/3.
            np.testing.assert_allclose(r, q * (1.0 - s_val**2 / 3.0), rtol=1e-12, atol=1e-15)
            cross = 4.0 / 3.0 * (Delta * q[1] - xi * q[0])
            expected = jnp.stack([Delta + cross * q[1], xi - cross * q[0]]) - 2 * T * q
            np.testing.assert_allclose(rhs, expected, rtol=1e-12)


def test_core_import_stays_light():
    code = (
        "import sys, gaussianx; "
        "import gaussianx.vqs, gaussianx.driver, gaussianx.operator, gaussianx.observable.tangent; "
        "forbidden = {'scipy', 'netket', 'diffrax', 'fermix', 'feedforwardtns', 'quimb', 'cotengra'}; "
        "bad = forbidden & set(sys.modules); "
        "assert not bad, f'unexpected top-level imports: {bad}'; "
        "assert gaussianx.vqs.LangFirsov is gaussianx.holstein.uniform.State"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_complex_frames_promote_imaginary_time_states():
    """A Lang-Firsov frame makes a real fermion state complex; a real Hamiltonian alone keeps it real."""
    fer = FermionGaussian(jnp.diag(jnp.array([1.0, 1.0, 0.0, 0.0])))
    h_hop = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    zero = jnp.zeros_like(h_hop)
    H = ng.operator.QuadraticFermion(jnp.block([[h_hop, zero], [zero, -h_hop.T]]))
    frame = InFrame(H, LangFirsov(jnp.zeros((2, 2))))
    assert frame.complex_frame
    assert jnp.iscomplexobj(fer.evolution_state(frame, real_time=False).Gamma_f)
    assert not jnp.iscomplexobj(fer.evolution_state(H, real_time=False).Gamma_f)
    assert jnp.iscomplexobj(fer.real_time_rhs(H).Gamma_f)


def test_filters_are_not_unitary_transformations():
    """A filtered state has no Gaussian entropy, and `NonGaussian` accepts unitaries only."""

    @dataclass(frozen=True)
    class Scale(Filter):
        scale: jax.Array

    fer = FermionGaussian(jnp.diag(jnp.array([1.0, 0.0])))
    with pytest.raises(TypeError):
        TransformedState(fer, Scale(jnp.asarray(1.0))).entropy()
    with pytest.raises(TypeError):
        NonGaussian(fer, Scale(jnp.asarray(1.0)))


def test_slater_retraction_gradient_with_a_zero_qr_diagonal():
    orbitals = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    gradient = jax.grad(lambda u: jnp.sum(jnp.abs(SpinSlater(u, u).retract().up) ** 2))(orbitals)
    assert jnp.all(jnp.isfinite(gradient))


def test_newton_accepts_a_traced_tolerance():
    solve = jax.jit(lambda tol: solvers._newton(lambda x: x**2 - 2.0, jnp.asarray(1.5), atol=tol, max_steps=30))
    root, _, error = solve(jnp.asarray(1e-12))
    np.testing.assert_allclose(root, np.sqrt(2.0), rtol=1e-11)
    assert error < 1e-10


def test_continuous_logdet_derivatives_of_a_real_matrix():
    M = jnp.array([[2.0, 0.3], [0.3, 1.5]])
    V = jnp.array([[0.1, -0.2], [-0.2, 0.4]])
    value, tangent = jax.jvp(overlap.continuous_logdet, (M,), (V,))
    np.testing.assert_allclose(value, jnp.log(jnp.linalg.det(M)), rtol=1e-13)
    np.testing.assert_allclose(tangent, jnp.trace(jnp.linalg.solve(M, V)), rtol=1e-13)
    gradient = jax.grad(lambda A: overlap.continuous_logdet(A).real)(M)
    np.testing.assert_allclose(gradient, jnp.linalg.inv(M).T, rtol=1e-13)


def test_pfaffian_derivatives_of_singular_matrices():
    """Along a line the 6 x 6 Pfaffian is a cubic, whose coefficients give its derivatives at any rank."""
    rng = np.random.default_rng(7)
    n = 6
    X, W = _skew(rng, n), _skew(rng, n)
    ts = np.array([0.0, 1.0, -1.0, 2.0])
    V = np.vander(ts, N=4, increasing=True)

    def with_adjugate(A):
        p, G = pfaffian.pf_and_adjugate(A)
        return p + jnp.sum(W * G)

    def derivatives(f, order):
        @jax.jit
        def evaluate(A):
            line = [lambda t: f(A + t * X)]
            for _ in range(order):
                line.append(lambda t, g=line[-1]: jax.jvp(g, (t,), (1.0,))[1])
            reverse = jax.grad(lambda B: f(B).real)(A), jax.grad(lambda B: f(B).imag)(A)
            directional = jnp.sum(reverse[0] * X).real + 1j * jnp.sum(reverse[1] * X).real
            return jax.vmap(line[0])(jnp.asarray(ts)), [g(0.0) for g in line[1:]], directional

        return evaluate

    for evaluate in (derivatives(pfaffian.pf, 3), derivatives(with_adjugate, 2)):
        for rank in (0, 2, 4, 6):
            values, forward, reverse = evaluate(_skew(rng, n, rank=rank))
            coefficients = np.linalg.solve(V, values)
            for k, derivative in enumerate(forward, 1):
                np.testing.assert_allclose(derivative, math.factorial(k) * coefficients[k], rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(reverse, forward[0], rtol=1e-10, atol=1e-11)


def test_pf_and_adjugate_tracked_takes_sign_from_hint():
    with jax.enable_x64():
        A = _skew(np.random.default_rng(3), 8)
        pf_ref = pfaffian.pf(A)
        p, G = pfaffian.pf_and_adjugate_tracked(A, 0.9 * pf_ref)
        np.testing.assert_allclose(p * p, jnp.linalg.det(A), rtol=1e-12)
        np.testing.assert_allclose(G @ A, p * jnp.eye(8), atol=1e-12)
        np.testing.assert_allclose(p, pf_ref, rtol=1e-12)
        # The LU branch has no sign of its own; without a usable hint the exact Pfaffian is returned.
        np.testing.assert_allclose(pfaffian.pf_and_adjugate_tracked(A, -0.9 * pf_ref)[0], -pf_ref, rtol=1e-12)
        np.testing.assert_allclose(pfaffian.pf_and_adjugate_tracked(A, 0.0 * pf_ref)[0], pf_ref, rtol=1e-12)


def test_continuous_logdet_batches_real_and_complex_widths(monkeypatch):
    """A batch mixing real matrices (zero imaginary part) with complex ones matches the dense determinant.

    The real members reduce the internal eigenproblem to the zero matrix, for which the batched GPU
    eigensolver returned NaN beyond 32 rows (V100, JAX 0.12). The eigensolver is replaced here by one
    with that failure, so that the check also guards the GPU path on a CPU.
    """
    eigvalsh = jnp.linalg.eigvalsh

    def gpu_like_eigvalsh(a):
        return jnp.where(jnp.any(a != 0, axis=(-2, -1))[..., None], eigvalsh(a), jnp.nan)

    monkeypatch.setattr(jnp.linalg, "eigvalsh", gpu_like_eigvalsh)
    with jax.enable_x64():
        rng = np.random.default_rng(11)
        n = 36
        R = rng.normal(size=(3, n, n))
        re = np.eye(n) + 0.05 * (R + R.transpose(0, 2, 1))
        im = np.zeros_like(re)
        S = rng.normal(size=(n, n))
        im[1] = 0.2 * (S + S.T)
        M = jnp.asarray(re + 1j * im)
        got = jax.jit(jax.vmap(overlap.continuous_logdet))(M)
        sign, logabs = np.linalg.slogdet(np.asarray(M))
        assert bool(jnp.all(jnp.isfinite(got)))
        np.testing.assert_allclose(got.real, logabs, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.exp(1j * np.asarray(got.imag)), sign, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(got.imag)[[0, 2]], 0.0, atol=1e-13)
