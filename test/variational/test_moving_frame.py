"""Independent horizontal tangent check using a one-particle wavefunction."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs import driver, operator, transformations, vqs


def _ket(params, grid):
    """Two orbital components sampled on the oscillator coordinate grid."""
    q, p, X, K, theta, phi, a = params
    v = np.array([np.cos(theta), np.exp(1j * phi) * np.sin(theta)])
    x = grid[:, None] + 2 * np.array([a, -0.13])
    W = 1 / X - 1j * K
    return v * np.exp(-W * (x - q) ** 2 / 4 + 0.5j * p * x) / (2 * np.pi * X) ** 0.25


def _state(params):
    q, p, X, K, theta, phi, a = params
    v = jnp.array([jnp.cos(theta), jnp.exp(1j * phi) * jnp.sin(theta)])
    rho = jnp.outer(v.conj(), v)
    Z = jnp.zeros_like(rho)
    G = jnp.block([[jnp.eye(2) - rho.T, Z], [Z, rho]])
    b = vqs.BosonGaussian(
        jnp.array([q, p]), jnp.array([[X, X * K], [X * K, 1 / X + X * K**2]])
    )
    U = transformations.LangFirsov(jnp.array([[a, -0.13]]), fixed_number=True)
    return vqs.NonGaussian(vqs.ProductGaussian(b, vqs.FermionGaussian(G)), U)


def test_complex_projected_velocity():
    # Differentiate the normalized wavefunction independently of Wick, the
    # connection and the energy gradient. No oscillator Fock cutoff.
    params = np.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.55, 0.29])
    q, p, X, K, _, _, a = params
    t = np.array([[0.2, -0.7 + 0.3j], [-0.7 - 0.3j, -0.4]])
    B = np.array([0.4, -0.23])
    H = operator.DensityPhonon(
        jnp.asarray(t), jnp.array([[1.1]]), jnp.array([[0.86]]), jnp.asarray(B[None, :])
    )
    grid, dx = np.linspace(-14.0, 14.0, 1025, retstep=True)
    psi = _ket(params, grid)
    derivative = (
        -(1 / X - 1j * K) * (grid[:, None] + 2 * np.array([a, -0.13]) - q) / 2
        + 0.5j * p
    )
    kinetic = 0.86 * ((1 / X - 1j * K) / 2 - derivative**2)
    Hpsi = (
        psi @ t.T + (kinetic + 1.1 * grid[:, None] ** 2 / 4 + grid[:, None] * B) * psi
    )
    psi, Hpsi = psi.ravel(), Hpsi.ravel()
    eps = 1.0e-5
    J = np.stack(
        [
            ((_ket(params + h, grid) - _ket(params - h, grid)) / (2 * eps)).ravel()
            for h in eps * np.eye(7)
        ],
        axis=1,
    )
    J -= psi[:, None] * (psi.conj() @ J * dx)
    metric = (J.conj().T @ J).real * dx
    projected = -np.linalg.solve(metric, (J.conj().T @ Hpsi).real * dx)
    state, expected = jax.jvp(_state, (jnp.asarray(params),), (jnp.asarray(projected),))
    actual = state.imaginary_time_rhs(H)
    assert_allclose(state.expect(H), np.vdot(psi, Hpsi) * dx, atol=2e-13, rtol=0)
    for r, s in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(r, s, atol=3e-9, rtol=0)


def test_fixed_frame_dynamics():
    y = _state(jnp.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.55, 0.29]))
    H = operator.DensityPhonon(
        jnp.array([[0.0, -0.7j], [0.7j, 0.0]]),
        jnp.eye(1),
        jnp.eye(1),
        jnp.array([[0.4, -0.23]]),
    )
    dressed = operator.InFrame(H, y.transformation)
    evolved = driver.RealTime(dressed, y.reference, 0.01).run(15)
    assert_allclose(evolved.expect(dressed), y.expect(H), atol=2e-9, rtol=0)
    with pytest.raises(TypeError, match="real time"):
        driver.RealTime(H, y, 0.01)
    with pytest.raises(TypeError, match="unitary"):
        replace(y, transformation=None)


def test_real_input_complex_connection():
    s = _state(jnp.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.0, 0.29]))
    H = operator.DensityPhonon(
        jnp.array([[0.2, -0.7 + 0.3j], [-0.7 - 0.3j, -0.4]]),
        jnp.eye(1),
        jnp.eye(1),
        jnp.array([[0.4, -0.23]]),
    )
    real = replace(
        s,
        reference=replace(
            s.reference, fermions=vqs.FermionGaussian(s.reference.fermions.Gamma_f.real)
        ),
    )
    out = jax.jit(type(s).imaginary_time_rhs)(real, H)
    assert jnp.linalg.norm(out.reference.fermions.Gamma_f.imag) > 0.01
    jax.tree.map(assert_allclose, out, s.imaginary_time_rhs(H))


def test_thermal_atomic_force():
    # With no hopping the physical density displacement can be eliminated
    # exactly: P λdot = B - K_x λ, independent of the mean x or p.
    I = jnp.eye(2)
    P = jnp.array([[1.7, -0.12], [-0.12, 1.4]])
    Z = jnp.zeros_like(I)
    b = vqs.BosonGaussian(
        jnp.array([0.1, 0.3, -0.4, 0.5]), jnp.block([[1.8 * I, Z], [Z, P]])
    )
    f = vqs.FermionGaussian(jnp.diag(jnp.array([0.15, 0.82, 0.85, 0.18])))
    lam = jnp.array([[0.18, -0.21], [0.1, 0.15]])
    U = transformations.LangFirsov(lam)
    y = vqs.NonGaussian(vqs.ProductGaussian(b, f), U)
    K = jnp.array([[1.3, 0.1], [0.1, 1.0]])
    H = operator.DensityPhonon(Z, K, I, 0.6 * I)
    v = y.imaginary_time_rhs(H, 0.5)
    assert_allclose(P @ v.transformation.lam, H.B_x - K @ lam, atol=1.0e-12)
    assert_allclose(y.entropy(), b.entropy() + f.entropy())
    assert_allclose(y.expect(H), y.reference.expect(operator.InFrame(H, U)))
    assert jnp.isfinite(v.reference.fermions.Gamma_f).all()
