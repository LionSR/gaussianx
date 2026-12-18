"""Golden Test #1: Stage-I core contracts, Slice-0 fixes, and singular AD primitives."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx import dynamics, solvers
from gaussianx.gaussian import overlap, pfaffian
from gaussianx.operator import InFrame, contraction, terms
from gaussianx.transformations import Filter, LangFirsov
from gaussianx.vqs import (
    BosonGaussian,
    BosonKet,
    Coherent,
    FermionGaussian,
    NonGaussian,
    ProductGaussian,
    ProductState,
    SpinSlater,
    TransformedState,
    VariationalState,
)
import pytest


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


@pytest.mark.slow
def test_core_contracts():
    # 1. singlet_rhs / singlet_covariance small-s Taylor stability and smooth AD.
    for s_val in [0.0, 1e-12, 1e-8, 1e-4, 0.5]:
        q = jnp.array([s_val * 0.6, s_val * 0.8], dtype=jnp.float64)
        s_out, r_out = dynamics.singlet_covariance(q)
        assert jnp.isfinite(s_out) and jnp.all(jnp.isfinite(r_out))
        np.testing.assert_allclose(s_out, s_val, rtol=1e-13, atol=1e-15)
        if s_val <= 1e-8:
            np.testing.assert_allclose(r_out, q * (1.0 - s_val**2 / 3.0), rtol=1e-13, atol=1e-15)
        Delta = jnp.asarray(0.7)
        xi = jnp.asarray(-0.4)
        T = jnp.asarray(0.3)
        rhs = dynamics.singlet_rhs(q, s_out, Delta, xi, T)
        assert jnp.all(jnp.isfinite(rhs))
        if s_val == 1e-8:
            # Verify the transverse factor matches 4/3 - 16/45 s^2 (not catastrophic cancellation!).
            expected_cross = (4.0 / 3.0 - (16.0 / 45.0) * s_val**2) * (Delta * q[1] - xi * q[0])
            expected_rhs = jnp.stack([Delta + expected_cross * q[1], xi - expected_cross * q[0]]) - 2 * T * q
            np.testing.assert_allclose(rhs, expected_rhs, rtol=1e-14, atol=1e-15)
        g_cov = jax.grad(lambda qq: jnp.sum(dynamics.singlet_covariance(qq)[1] ** 2))(q)
        g_rhs = jax.grad(lambda qq: jnp.sum(dynamics.singlet_rhs(qq, jnp.sqrt(jnp.sum(qq**2) + 0.0), Delta, xi, T) ** 2))(q)
        assert jnp.all(jnp.isfinite(g_cov))
        if s_val > 0:
            assert jnp.all(jnp.isfinite(g_rhs))
    # Also check jax.grad through singlet_rhs at exact s=0 (passing s directly).
    g_rhs_s0 = jax.grad(lambda ss: jnp.sum(dynamics.singlet_rhs(jnp.array([1e-5, 2e-5]), ss, 0.7, -0.4, 0.3)))(jnp.asarray(0.0))
    assert jnp.isfinite(g_rhs_s0) and abs(float(g_rhs_s0)) < 1e-14

    # 2. vqs/__init__ PEP 562 alias preservation & zero cycle / bare-import check.
    assert ng.vqs.LangFirsov is ng.holstein.uniform.State
    assert issubclass(BosonKet, VariationalState)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, gaussianx; "
                "import gaussianx.vqs, gaussianx.driver, gaussianx.operator, gaussianx.observable.tangent; "
                "forbidden = {'scipy', 'netket', 'diffrax', 'fermix', 'feedforwardtns', 'quimb', 'cotengra'}; "
                "bad = forbidden & set(sys.modules); "
                "assert not bad, f'unexpected top-level imports: {bad}'; "
                "assert gaussianx.vqs.LangFirsov is gaussianx.holstein.uniform.State"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # 3. TransformedState / ProductState / InFrame complex_frame & Filter entropy guard.
    bos = BosonGaussian.vacuum(2)
    fer = FermionGaussian(jnp.diag(jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)))
    prod_g = ProductGaussian(bos, fer)
    prod_s = ProductState((bos, fer))
    assert bool(prod_g.is_pure()) and bool(prod_s.is_pure())
    assert prod_s.factors == (bos, fer) and prod_s.sector == ("boson", "fermion")

    lf = LangFirsov(jnp.zeros((2, 2)))
    assert lf.is_unitary and lf.complex_frame
    psi_lf = NonGaussian(prod_g, lf)
    assert isinstance(psi_lf, TransformedState)
    # Moving-frame ITE must preserve complex promotion on LangFirsov!
    h_hop = jnp.array([[0.0, -1.0], [-1.0, 0.0]], dtype=jnp.float64)
    H_quad = ng.operator.QuadraticFermion(
        jnp.block([[h_hop, jnp.zeros_like(h_hop)], [jnp.zeros_like(h_hop), -h_hop.T]])
    )
    H_in_lf = InFrame(H_quad, lf)
    assert H_in_lf.complex_frame
    fer_evolved = fer.evolution_state(H_in_lf, real_time=False)
    assert jnp.iscomplexobj(fer_evolved.Gamma_f)
    # Real-frame ITE on FermionGaussian stays real float64!
    fer_real = fer.evolution_state(H_quad, real_time=False)
    assert not jnp.iscomplexobj(fer_real.Gamma_f)
    assert fer_real.Gamma_f.dtype == jnp.float64

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _DummyFilter(Filter):
        scale: jax.Array

    flt = _DummyFilter(jnp.asarray(1.0))
    assert not flt.is_unitary and not flt.complex_frame
    psi_flt = TransformedState(fer, flt)
    try:
        psi_flt.entropy()
    except TypeError:
        pass
    else:
        raise AssertionError("Filter-transformed state must reject entropy().")
    try:
        NonGaussian(fer, flt)
    except TypeError:
        pass
    else:
        raise AssertionError("NonGaussian must enforce Unitary.")

    # 4. FermionGaussian.real_time_rhs real input & SpinSlater QR zero guard.
    d_fer = fer.real_time_rhs(H_quad)
    assert jnp.iscomplexobj(d_fer.Gamma_f) and jnp.all(jnp.isfinite(d_fer.Gamma_f))

    # SpinSlater QR retract with zero diagonal entry on a column must yield finite grad.
    def _slater_retract_norm(u):
        s = SpinSlater(u, u)
        r = s.retract()
        return jnp.sum(jnp.abs(r.up) ** 2)

    u_zero_diag = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    g_slater = jax.grad(_slater_retract_norm)(u_zero_diag)
    assert jnp.all(jnp.isfinite(g_slater))

    # 5. Traced atol in solvers._newton works inside jax.jit.
    @jax.jit
    def _solve_traced(tol):
        return solvers._newton(lambda x: x**2 - 2.0, jnp.asarray(1.5), atol=tol, max_steps=30)

    root, steps, err = _solve_traced(jnp.asarray(1e-12))
    np.testing.assert_allclose(root, np.sqrt(2.0), rtol=1e-11)
    assert int(steps) > 0 and float(err) < 1e-10

    # 6. continuous_logdet real-input custom_jvp forward and reverse AD.
    M_real = jnp.array([[2.0, 0.3], [0.3, 1.5]], dtype=jnp.float64)
    V_real = jnp.array([[0.1, -0.2], [-0.2, 0.4]], dtype=jnp.float64)
    val_ld, tan_ld = jax.jvp(overlap.continuous_logdet, (M_real,), (V_real,))
    np.testing.assert_allclose(val_ld, jnp.log(jnp.linalg.det(M_real)), rtol=1e-13)
    np.testing.assert_allclose(tan_ld, jnp.trace(jnp.linalg.solve(M_real, V_real)), rtol=1e-13)
    grad_ld = jax.grad(lambda A: overlap.continuous_logdet(A).real)(M_real)
    np.testing.assert_allclose(grad_ld, jnp.linalg.inv(M_real).T, rtol=1e-13)

    # 7. Order-1, order-2, order-3 singular Pfaffian & pf_and_adjugate custom_jvp (forward + reverse).
    rng = np.random.default_rng(7)
    n = 6
    X1 = _skew(rng, n)
    W = _skew(rng, n)  # probe for pf_and_adjugate contraction

    def pf_and_adj_scalar(A):
        p, G = pfaffian.pf_and_adjugate(A)
        return p + jnp.sum(W * G)

    @jax.jit
    def pf_derivs(A0):
        def pf_dir(t):
            return pfaffian.pf(A0 + t * X1)

        d1 = jax.jvp(pf_dir, (0.0,), (1.0,))[1]
        d2 = jax.jvp(lambda s: jax.jvp(pf_dir, (s,), (1.0,))[1], (0.0,), (1.0,))[1]
        d3 = jax.jvp(
            lambda u: jax.jvp(lambda s: jax.jvp(pf_dir, (s,), (1.0,))[1], (u,), (1.0,))[1],
            (0.0,),
            (1.0,),
        )[1]
        g_re = jax.grad(lambda A: pfaffian.pf(A).real)(A0)
        g_im = jax.grad(lambda A: pfaffian.pf(A).imag)(A0)
        return d1, d2, d3, g_re, g_im

    @jax.jit
    def adj_derivs(A0):
        def adj_dir(t):
            return pf_and_adj_scalar(A0 + t * X1)

        ad1 = jax.jvp(adj_dir, (0.0,), (1.0,))[1]
        ad2 = jax.jvp(lambda s: jax.jvp(adj_dir, (s,), (1.0,))[1], (0.0,), (1.0,))[1]
        g_re = jax.grad(lambda A: pf_and_adj_scalar(A).real)(A0)
        g_im = jax.grad(lambda A: pf_and_adj_scalar(A).imag)(A0)
        return ad1, ad2, g_re, g_im

    ts = np.array([0.0, 1.0, -1.0, 2.0])
    V = np.vander(ts, N=4, increasing=True)

    for rank in (0, 2, 4, 6):
        A0 = _skew(rng, n, rank=rank)
        d1_fwd, d2_fwd, d3_fwd, g_pf_re, g_pf_im = pf_derivs(A0)
        vals = np.array([complex(pfaffian.pf(A0 + float(t) * X1)) for t in ts])
        _, c1, c2, c3 = np.linalg.solve(V, vals)
        np.testing.assert_allclose(d1_fwd, c1, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(d2_fwd, 2.0 * c2, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(d3_fwd, 6.0 * c3, rtol=1e-10, atol=1e-11)

        d1_rev = jnp.sum(g_pf_re * X1).real + 1j * jnp.sum(g_pf_im * X1).real
        np.testing.assert_allclose(d1_rev, d1_fwd, rtol=1e-11, atol=1e-12)

        ad1_fwd, ad2_fwd, g_adj_re, g_adj_im = adj_derivs(A0)
        vals_adj = np.array([complex(pf_and_adj_scalar(A0 + float(t) * X1)) for t in ts])
        _, ac1, ac2, _ = np.linalg.solve(V, vals_adj)
        np.testing.assert_allclose(ad1_fwd, ac1, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(ad2_fwd, 2.0 * ac2, rtol=1e-10, atol=1e-11)

        ad1_rev = jnp.sum(g_adj_re * X1).real + 1j * jnp.sum(g_adj_im * X1).real
        np.testing.assert_allclose(ad1_rev, ad1_fwd, rtol=1e-11, atol=1e-12)
        assert jnp.all(jnp.isfinite(g_adj_re)) and jnp.all(jnp.isfinite(g_adj_im))

    # 8. Compact OperatorSum / OperatorWord IR and transformation unwrapping.
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]])
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    w1 = terms.local_spin_word(jnp.array([[0]]), sz[None, None], jnp.array([0.5]))
    w2 = terms.local_spin_word(jnp.array([[1]]), sx[None, None], jnp.array([-1.0]))
    h_ir = terms.OperatorSum((w1, w2), constant=0.25)
    assert len(h_ir.terms) == 2 and h_ir.constant == 0.25
    assert isinstance(h_ir + w1, terms.OperatorSum)
    ref, layers = contraction.unwrap_transformations(psi_lf)
    assert ref is prod_g and layers == (lf,)
    # Check Coherent._project and BosonGaussian._project are pure and finite.
    coh = Coherent(jnp.array([0.3, -0.2]))
    assert jnp.all(jnp.isfinite(coh._project(coh, real_time=False).Delta_R))
    assert jnp.all(jnp.isfinite(bos._project(bos, real_time=False).Gamma_b))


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
