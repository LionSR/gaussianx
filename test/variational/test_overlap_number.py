"""Independent checks of complex number-sector matrix elements."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply

from gaussianx.fock import BosonFock, state_vector
from gaussianx.gaussian import bosons, overlap
from gaussianx.vqs import BosonGaussian, BosonKet, Coherent
from gaussianx.gaussian.overlap_number import bargmann_parameters, number_overlaps


def _sample(seed, n=3):
    rng = np.random.default_rng(seed)

    def draw(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    z = draw(n, n)
    return 0.065 * (z + z.T), 0.32 * draw(n), 0.4 * draw()


def _fock_exp(ket, dmax):
    # Direct sparse operator exponential in a complete total-cutoff space.
    # All terms raise, so higher sectors cannot feed back at the boundary.
    z, u, c = ket
    space = BosonFock(len(u), dmax, total_cutoff=True)
    bd = [
        csr_matrix(
            (np.asarray(val), (np.asarray(dst), np.asarray(src))),
            shape=(space.dim, space.dim),
        )
        for src, dst, val in space.raise_tables
    ]
    generator = sum(ui * op for ui, op in zip(u, bd))
    generator += sum(
        0.5 * z[i, j] * (a @ b) for i, a in enumerate(bd) for j, b in enumerate(bd)
    )
    vacuum = np.zeros(space.dim, complex)
    vacuum[0] = np.exp(c)
    return np.asarray(space.occupations).sum(axis=1), expm_multiply(generator, vacuum)


def _reference(a, b, D):
    d, x = _fock_exp(a, D)
    _, y = _fock_exp(b, D)
    return np.array([np.vdot(x[d == k], y[d == k]) for k in range(D + 1)])


def test_exact_fock_all_prefixes_and_phase():
    a, b = _sample(10), _sample(1)
    ref = _reference(a, b, 9)
    for D in (0, 1, 2, 3, 8, 9):
        assert_allclose(number_overlaps(a, b, D), ref[: D + 1], rtol=2e-12, atol=2e-15)
    assert_allclose(number_overlaps(b, a, 9), ref.conj(), atol=2e-15)
    x, y = -0.27 + 3.1j, 0.45 - 7.9j
    got = number_overlaps((*a[:2], a[2] + x), (*b[:2], b[2] + y), 9)
    assert_allclose(got, np.exp(x.conjugate() + y) * ref, atol=2e-15, rtol=1e-12)


def test_broadcast_and_nested_vmap():
    left = [_sample(i) for i in range(2)]
    right = [_sample(i + 3) for i in range(3)]
    a, b = (tuple(map(jnp.stack, zip(*group))) for group in (left, right))
    fn = jax.vmap(jax.vmap(lambda l, r: number_overlaps(l, r, 6), (None, 0)), (0, None))
    grid = jax.jit(fn)(a, b)
    ref = np.array([[_reference(l, r, 6) for r in right] for l in left])
    assert_allclose(grid, ref, atol=2e-14)
    for D in (0, 1, 6):
        result = number_overlaps(tuple(t[:, None] for t in a), b, D)
        assert result.shape == (2, 3, D + 1)
        assert_allclose(result, ref[..., : D + 1], atol=2e-14)
    # Batches may also reside only on the matrices or log amplitudes.
    shared = (a[0][:, None], a[1][0], b[2])
    assert number_overlaps(shared, right[0], 5).shape == (2, 3, 6)


def test_real_direction_complex_inputs_forward_reverse():
    a, b, x, y = map(_sample, (1, 2, 3, 4))

    def path(t):
        return tuple(v + t * w for v, w in zip(a, x)), tuple(
            v + t * w for v, w in zip(b, y)
        )

    def fn(t):
        return number_overlaps(*path(t), 7)

    weights = np.exp(0.7j * np.arange(8))
    h = 2.0e-5
    deriv = (_reference(*path(h), 7) - _reference(*path(-h), 7)) / (2 * h)
    _, tangent = jax.jvp(fn, (0.0,), (1.0,))
    assert_allclose(tangent, deriv, rtol=2e-8, atol=2e-10)
    grad = jax.jit(jax.grad(lambda t: jnp.vdot(weights, fn(t)).real))(0.0)
    assert_allclose(grad, np.vdot(weights, deriv).real, rtol=2e-8, atol=2e-10)


def test_squeezed_vacuum_repeated_spectrum_and_parity():
    # Two equal squeezed modes give a geometric distribution on even d.
    r = 0.998
    ket = (r * jnp.eye(2), jnp.zeros(2), 0.5 * np.log1p(-r * r) + 2.4j)
    got = number_overlaps(ket, ket, 129)
    assert_allclose(got[::2], (1 - r * r) * r ** np.arange(0, 130, 2), rtol=1e-13)
    assert_allclose(got[1::2], 0, atol=0)

    def pair(t):
        return number_overlaps(ket, (t * jnp.eye(2), ket[1], 0.0), 8)[2].real

    assert_allclose(jax.grad(pair)(0.0), r * np.exp(ket[2]).real, atol=1e-14)


def test_bright_coherent_underflow_and_grad():
    # The peak remains resolvable even though exp(-900) rounds to zero.
    def prob(x):
        ket = (jnp.zeros((1, 1)), jnp.array([jnp.sqrt(x)]), -x / 2)
        return number_overlaps(ket, ket, 905)[905].real

    val, grad = jax.jit(jax.value_and_grad(prob))(900.0)
    exact = math.exp(-900 + 905 * math.log(900) - math.lgamma(906))
    assert_allclose(val, exact, rtol=5e-12)
    assert_allclose(grad, exact * (905 / 900 - 1), rtol=5e-10)


def _parameters(ket):
    s = ket.state
    return bargmann_parameters(
        s.Delta_R, None if isinstance(s, Coherent) else s.Gamma_b, ket.phase
    )


def test_position_gauge_against_bosonket_lift_and_overlap():
    space = BosonFock(2, 7, total_cutoff=True)
    d = np.asarray(space.occupations).sum(axis=1)

    def ket(qp, X, K, phase):
        gb = bosons.pure_covariance_from_xk(jnp.array(X), jnp.array(K))
        return BosonKet(BosonGaussian(jnp.array(qp), gb), phase)

    a = ket(
        [0.3, -0.4, 0.7, -0.1],
        [[1.3, 0.24], [0.24, 0.8]],
        [[0.3, 0.22], [0.22, -0.1]],
        4.7,
    )
    b = ket(
        [-0.4, 0.1, 0.6, 0.8],
        [[0.8, -0.2], [-0.2, 1.1]],
        [[-0.2, 0.15], [0.15, 0.42]],
        -3.1,
    )
    co = BosonKet(Coherent(jnp.array([-0.7, 0.5, 0.4, 0.3])), 0.62)
    x = np.asarray(state_vector(a, space, normalize=False))
    for other in (b, co):
        y = np.asarray(state_vector(other, space, normalize=False))
        ref = [np.vdot(x[d == k], y[d == k]) for k in range(8)]
        g = number_overlaps(_parameters(a), _parameters(other), 48)
        assert_allclose(g[:8], ref, rtol=2e-12, atol=3e-15)
        full = overlap.amplitude(
            a.state.Delta_R,
            a.state.Gamma_b,
            other.state.Delta_R,
            other.state.Gamma_b,
            a.phase,
            other.phase,
        )
        assert_allclose(g.sum(), full, rtol=1e-13, atol=1e-14)


def test_batched_gauge_unwrapped_and_vacuum_ad():
    n = 8
    gb = bosons.pure_covariance_from_xk(jnp.eye(n), 3 * jnp.eye(n))
    dr = jnp.zeros((2, 2 * n))
    phase = jnp.array([-0.4, 12.0])
    z, u, c = jax.jit(bargmann_parameters)(dr, gb, phase)
    assert_allclose(c, 1j * phase - n / 2 * np.log(1 - 1.5j), atol=1e-14)
    assert_allclose(u, 0.0)
    assert_allclose(z, jnp.eye(n) * (1 / (1 - 1.5j) - 1), atol=1e-14)

    def phase_shift(t):
        gb = bosons.pure_covariance_from_xk(jnp.eye(2), t * jnp.eye(2))
        ket = bargmann_parameters(jnp.zeros(4), gb)
        return number_overlaps(ket, ket, 4)[0].real + ket[2].imag

    assert_allclose(jax.jit(jax.grad(phase_shift))(0.0), 0.5, atol=1e-14)


def test_precision_and_invalid_input():
    a = (jnp.eye(2, dtype=jnp.float32) * 0.2, jnp.ones(2, dtype=jnp.float32), 0.0)
    assert number_overlaps(a, a, 5).dtype == jnp.complex64
    with pytest.raises(ValueError):
        number_overlaps(a, a, -1)
    with pytest.raises(TypeError):
        number_overlaps(a, a, 2.1)
    with pytest.raises(ValueError):
        number_overlaps((jnp.eye(3), a[1], 0.0), a, 1)


def test_batched_number_rotation_derivatives():
    # exp(i theta N) acts on the source with charge 1, pair with charge 2.
    a = _sample(43)
    z, u, c = _sample(41)
    d = jnp.arange(12)
    angles = jnp.array([[0.25], [-0.81]])
    phase = jnp.array([0.5, 0.2, -0.3])

    def rotate(t):
        e = jnp.exp(1j * t)
        ket = (e[..., None, None] ** 2 * z, e[..., None] * u, c + 1j * phase)
        return number_overlaps(a, ket, 11)

    value, tangent = jax.jvp(rotate, (angles,), (jnp.ones_like(angles),))
    assert value.shape == (2, 3, 12)
    assert_allclose(tangent, 1j * d * value, rtol=1e-11, atol=2e-14)
    grad = jax.jit(jax.grad(lambda t: rotate(t).imag.sum()))(angles)
    assert_allclose(grad, (d * value.real).sum(axis=(-1, -2))[:, None], atol=2e-14)
