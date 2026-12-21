"""Phase-sensitive checks: no optimal phase alignment or Fock renormalization."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.gaussian import metaplectic, overlap
from gaussianx.gaussian.boson_branch import vacuum_branch, vacuum_grid
from gaussianx.vqs.bargmann import boson_ket_from_branch


def _coupled():
    return (
        0.73,
        jnp.array([[1.1, 0.19], [0.19, 0.84]]),
        jnp.array([[0.15, -0.09], [-0.09, -0.08]]),
        jnp.array([0.19, -0.12]),
    )


def test_fock_interference():
    H = _coupled()
    e, A, B, f = H
    times = jnp.array([0.0, 0.3, -0.65, 0.8])
    branch = vacuum_branch(H, times)
    ket = boson_ket_from_branch(branch)
    space = fock.BosonFock(2, 20, total_cutoff=True)
    a, ad = space.boson_ops()
    a, ad = jnp.stack(a), jnp.stack(ad)
    pair = jnp.einsum("ij,iab,jbc->ac", B, ad, ad)
    dense = (
        e * jnp.eye(space.dim)
        + jnp.einsum("i,iab->ab", f, a + ad)
        + jnp.einsum("ij,iab,jbc->ac", A, ad, a)
        + (pair + pair.conj().T) / 2
    )
    exact = fock.evolve(dense, jnp.eye(space.dim)[0], times)
    lifted = jax.jit(jax.vmap(lambda k: fock.state_vector(k, space)))(ket)
    assert_allclose(lifted, exact, atol=2e-10, rtol=0)
    assert_allclose(jnp.exp(branch.c), exact[:, 0], atol=2e-13, rtol=0)
    assert_allclose(ket.overlap(ket), 1, atol=1e-13, rtol=0)


def test_sparse_winding_and_batch():
    # At t=2*pi*m, the slow oscillator has completed m turns, whereas
    # the passive trace advances 5*m/4 turns per mode. Include odd sheets.
    n = 6
    I = jnp.eye(n)
    t = 2 * jnp.pi * jnp.array([5.0, -2.0, 0.0, 1.0, 1.0])
    e = jnp.array([0.21, -0.35])[:, None]
    B = jnp.array([0.75, 0.0])[:, None, None] * I
    out = vacuum_branch((e, 1.25 * I, B, jnp.zeros(n)), t)
    assert out.Z.shape == (5, 2, 2, n, n)
    expected = 1j * t[:, None, None] * (jnp.array([0.125 * n, 0.0]) - e)
    assert_allclose(out.c, expected, atol=2e-12, rtol=0)
    assert_allclose(out.Z, 0.0, atol=1e-13)
    assert_allclose(out.u, 0.0, atol=1e-13)


def test_forced_oscillator_and_free_drive():
    omega, f, e = 2.4, 0.74, 1.3
    dt = 0.82
    t = dt * jnp.arange(17)
    w = jnp.array([omega, 0.0])[:, None, None]
    out = vacuum_grid((e, w, jnp.zeros((1, 1)), jnp.array([f])), dt, len(t))
    alpha = f / omega * jnp.expm1(-1j * omega * t)
    phase = -e * t + (f / omega) ** 2 * (omega * t - jnp.sin(omega * t))
    assert_allclose(out.Z, 0.0, atol=1e-13)
    assert_allclose(out.u[:, 0, 0], alpha, atol=1e-13)
    assert_allclose(
        out.c[:, 0], 1j * phase - 0.5 * jnp.abs(alpha) ** 2, atol=1e-13, rtol=0
    )
    assert_allclose(out.u[:, 1, 0], -1j * f * t, atol=1e-13)
    assert_allclose(out.c[:, 1], -1j * e * t - 0.5 * (f * t) ** 2, atol=1e-13, rtol=0)


def test_metaplectic_gauge_and_grid():
    H = _coupled()
    e, A, B, f = H
    zero = jnp.zeros_like(A)
    h = jnp.block([[A + B, zero], [zero, A - B]])
    g = metaplectic.metaplectic_from_generator(
        h, jnp.pad(f, (0, 2)), t=2.7, constant=e - jnp.trace(A) / 2, n_steps=16
    )
    grid = vacuum_grid(H, 0.03, 91)
    direct = vacuum_branch(H, jnp.array([2.7]))
    assert_allclose(grid.Z[-1], direct.Z[0], atol=1e-13, rtol=0)
    assert_allclose(grid.u[-1], direct.u[0], atol=1e-13, rtol=0)
    assert_allclose(grid.c[-1], direct.c[0], atol=1e-13, rtol=0)
    ket = boson_ket_from_branch(direct)
    assert_allclose(ket.state.Delta_R[0], g.d, atol=1e-13, rtol=0)
    assert_allclose(ket.state.Gamma_b[0], g.M @ g.M.T, atol=1e-13, rtol=0)
    assert_allclose(
        jnp.exp(direct.c[0]),
        metaplectic.metaplectic_vacuum_amplitude(g),
        atol=1e-13,
        rtol=0,
    )
    log_amp = overlap.log_amplitude(
        jnp.zeros(4), jnp.eye(4), ket.state.Delta_R, ket.state.Gamma_b, 0.0, ket.phase
    )
    assert_allclose(log_amp, direct.c, atol=1e-13, rtol=0)


def test_time_jvp_riccati():
    H = _coupled()
    e, A, B, f = H
    t = jnp.array([0.0, 0.31, 13.0])

    def run(t):
        return vacuum_branch(H, t)

    (Z, u, c), tangent = jax.jvp(run, (t,), (jnp.ones_like(t),))
    AZ = A @ Z
    Bu = jnp.matvec(B, u)
    assert_allclose(tangent.Z, -1j * (B + AZ + AZ.mT + Z @ B @ Z), atol=3e-13, rtol=0)
    assert_allclose(
        tangent.u,
        -1j * (f + jnp.matvec(A, u) + jnp.matvec(Z, f + Bu)),
        atol=3e-13,
        rtol=0,
    )
    assert_allclose(
        tangent.c,
        -1j * (e + u @ f + (jnp.linalg.trace(B @ Z) + jnp.sum(u * Bu, axis=-1)) / 2),
        atol=3e-13,
        rtol=0,
    )


def test_parameter_gradient():
    H = _coupled()

    def loss(x):
        e, A, B, f = H
        Z, u, c = vacuum_grid((e + x, A + x * B, B * x, f * x), 2.1, 4)
        return Z.real.sum() + u.imag.sum() + c.imag.sum() + c.real.sum()

    derivative = jax.jit(jax.grad(loss))
    x, h = 5.0, 1e-5
    assert_allclose(derivative(x), (loss(x + h) - loss(x - h)) / (2 * h), rtol=2e-8)
    assert jnp.isfinite(derivative(0.0))


def test_predictor_across_many_turns():
    # At dt=.15 the residual argument moves by more than pi in some
    # intervals. The slope bound, not nearest-phase unwrapping, applies.
    n = 48
    eye = jnp.eye(n)
    t = 0.15 * jnp.arange(42)
    branch = vacuum_grid((0.0, 1.25 * eye, 0.75 * eye, jnp.zeros(n)), 0.15, len(t))
    C = jnp.cos(t) + 1.25j * jnp.sin(t)
    arg = t + jnp.angle(C * jnp.exp(-1j * t))
    expected = -0.5 * n * (jnp.log(jnp.abs(C)) + 1j * (arg - 1.25 * t))
    assert jnp.max(jnp.abs(jnp.diff(expected.imag))) > jnp.pi / 2
    assert_allclose(branch.c, expected, rtol=0, atol=1e-12)


def test_hyperbolic_grid_and_symplectic_purity():
    I = jnp.eye(2)
    t = -0.08 * jnp.arange(15)
    branch = vacuum_grid((0.0, 0.0 * I, I, jnp.zeros(2)), -0.08, len(t))
    assert_allclose(branch.Z, -1j * jnp.tanh(t)[:, None, None] * I, atol=1e-13)
    assert_allclose(branch.c, -jnp.log(jnp.cosh(t)), atol=1e-13)
    ket = boson_ket_from_branch(branch)
    gamma = ket.state.Gamma_b
    sigma = jnp.block([[0.0 * I, I], [-I, 0.0 * I]])
    assert_allclose(
        gamma @ sigma @ gamma - jnp.broadcast_to(sigma, gamma.shape), 0.0, atol=1e-12
    )
