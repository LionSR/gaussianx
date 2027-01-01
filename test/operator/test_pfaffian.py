"""Pivoted Pfaffian: signed values, inverses, and derivatives at rank deficiency."""

import functools
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec
from numpy.testing import assert_allclose

from gaussianx.gaussian import pfaffian
from gaussianx.gaussian.low_rank import occupy
from gaussianx.gaussian.pfaffian import det_and_adjugate, det_smooth, pf, pf_and_adjugate, pf_small, slogdet, slogpf


def _delete(A, *rows):
    return np.delete(np.delete(A, rows, 0), rows, 1)


def _expansion(A):
    """Laplace expansion along the first row."""
    if len(A) == 0:
        return 1.0
    return sum(
        (-1) ** (j - 1) * A[0, j] * _expansion(_delete(A, 0, j))
        for j in range(1, len(A))
    )


def _minors(A):
    """∂Pf/∂A_ab for a < b as signed Pfaffians of the deleted matrices."""
    n = len(A)
    return np.array(
        [
            [
                (-1) ** (a + b + 1) * _expansion(_delete(A, a, b)) if a < b else 0.0
                for b in range(n)
            ]
            for a in range(n)
        ]
    )


def _skew(rng, n, *, complex_=False, batch=()):
    A = rng.normal(size=(*batch, n, n))
    if complex_:
        A = A + 1j * rng.normal(size=A.shape)
    return A - np.swapaxes(A, -1, -2)


def _with_pfaffian(rng, n, *, complex_=False, batch=()):
    """Skew matrices `A = Q T Q^T` and `Pf(A) = det(Q) prod(t)`, for `T` the direct sum of the blocks `[[0, t], [-t, 0]]`."""
    Q = np.linalg.qr(rng.normal(size=(*batch, n, n)) + (1j * rng.normal(size=(*batch, n, n)) if complex_ else 0))[0]
    t = rng.choice([-1, 1], size=(*batch, n // 2)) * rng.uniform(0.5, 2, size=(*batch, n // 2))
    half = Q[..., ::2] * t[..., None, :] @ np.swapaxes(Q[..., 1::2], -1, -2)
    return jnp.array(half - np.swapaxes(half, -1, -2)), np.linalg.det(Q) * np.prod(t, axis=-1)


@pytest.mark.parametrize("complex_", [False, True])
def test_signed_values(complex_):
    rng = np.random.default_rng(5)
    A = _skew(rng, 8, complex_=complex_)
    assert_allclose(pf(jnp.array(A)), _expansion(A), rtol=1e-13)
    # Exchanging two indices reverses the orientation; nothing is conjugated.
    swapped = A[[1, 0, *range(2, 8)]][:, [1, 0, *range(2, 8)]]
    assert_allclose(pf(jnp.array(swapped)), -_expansion(A), rtol=1e-13)

    batch, expected = _with_pfaffian(rng, 30, complex_=complex_, batch=(2, 3))
    assert_allclose(jax.jit(pf)(batch), expected, rtol=1e-12)
    assert_allclose(pf(batch, offdiag=True), expected, rtol=1e-12)  # their diagonal blocks do not vanish
    # Only the upper triangle is read.
    assert_allclose(pf(jnp.triu(batch)), pf(batch), rtol=1e-13)
    assert pf(batch[..., :5, :5]).shape == (2, 3) and not pf(batch[..., :5, :5]).any()
    assert_allclose(pf(batch[..., :0, :0]), 1)


@pytest.mark.parametrize("complex_", [False, True])
def test_elimination_in_panels(complex_):
    """Seventy rows take three panels, whose last step is idle for the inverse and which end with six rows for the value."""
    A, expected = _with_pfaffian(np.random.default_rng(6), 70, complex_=complex_, batch=(2,))
    value, adjugate = pf_and_adjugate(A)
    assert_allclose(pf(A), expected, rtol=1e-12)
    assert_allclose(value, expected, rtol=1e-12)
    assert_allclose(adjugate @ A / expected[:, None, None], jnp.broadcast_to(jnp.eye(70), A.shape), atol=1e-12)

    # With two equal rows and columns the Pfaffian vanishes and its slope does not.
    copy = jnp.arange(70).at[41].set(3)
    singular, direction = A[0][copy][:, copy], A[1]
    slope = jax.jvp(pf, (singular,), (direction,))[1]
    step = 1e-4
    difference = (pf(singular + step * direction) - pf(singular - step * direction)) / (2 * step)
    assert abs(pf(singular)) < 1e-10 * abs(slope)
    assert_allclose(slope, difference, rtol=1e-4)


def test_pivots_where_a_row_grows():
    """Value and inverse stay exact where pivots from the first free row would let the entries grow as 1.9^n."""
    n = 60
    K = np.eye(n) - 0.9 * np.triu(np.ones((n, n)), 1)
    K[-1] = 1
    A = jnp.array(np.block([[np.zeros((n, n)), K], [-K.T, np.zeros((n, n))]]))
    expected = (-1) ** (n * (n - 1) // 2) * 1.9 ** (n - 1)
    value, adjugate = pf_and_adjugate(A)
    assert_allclose([value, pf(A)], expected, rtol=1e-12)
    assert_allclose(adjugate @ A / expected, np.eye(2 * n), atol=1e-12)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("n", [4, 34])
def test_logarithm(n, complex_):
    """Phase and logarithm are right where the Pfaffian overflows, and have the derivatives of ln Pf."""
    A, expected = _with_pfaffian(np.random.default_rng(12), n, complex_=complex_, batch=(2,))
    for scale in np.full(n, 1e-100), np.full(n, 1e100), np.geomspace(1e-100, 1e100, n):
        phase, logabs = slogpf(scale[:, None] * A * scale)
        assert_allclose(phase, expected / abs(expected), rtol=1e-12)
        assert_allclose(logabs, np.log(abs(expected)) + np.log(scale).sum(), rtol=0, atol=1e-11)
    # Only the upper triangle is read, and a singular matrix gives (0, -inf).
    assert_allclose(slogpf(jnp.triu(A)), slogpf(A), rtol=1e-12)
    phase, logabs = slogpf(A[0].at[1].set(0).at[:, 1].set(0))
    assert phase == 0 and logabs == -np.inf
    assert slogpf(A[0, :0, :0]) == (1, 0)

    def second(f):
        first = lambda t: jax.jvp(f, (A[0] + t * A[1],), (A[1],))
        return jax.jvp(first, (0.0,), (1.0,))

    def through_pf(A):
        value = pf(A)
        return value / abs(value), jnp.log(abs(value))

    jax.tree.map(lambda x, y: assert_allclose(x, y, rtol=1e-9, atol=1e-10), second(slogpf), second(through_pf))


def test_inverse_of_the_occupied_block():
    """The cached inverse is right for badly scaled rows, and zero for an odd block or an empty row."""
    scale = np.geomspace(1e-60, 1e60, 40)
    F = jnp.array(scale[:, None] * _skew(np.random.default_rng(7), 40, complex_=True) * scale)
    state = occupy(F, jnp.arange(40), paired=True)
    assert_allclose(scale[:, None] * state.inverse @ F / scale, np.eye(40), atol=1e-10)

    odd = occupy(F, jnp.arange(35), paired=True)
    empty_row = occupy(F.at[7].set(0).at[:, 7].set(0), jnp.arange(40), paired=True)
    for singular in (odd, empty_row):
        assert singular.amplitude == 0 and not singular.inverse.any()


def _sharded(f, mesh):
    return jax.shard_map(f, mesh=mesh, in_specs=PartitionSpec("batch"), out_specs=PartitionSpec("batch"))


def test_eager_calls_compile_once():
    A = jnp.array(_skew(np.random.default_rng(9), 34))
    kernels = pfaffian._sweep, pfaffian._shrinking_sweep, pfaffian._fermix_call
    pf(A), occupy(A, jnp.arange(34), paired=True), pfaffian._fermix_det(A)
    compiled = [f._cache_size() for f in kernels]
    pf(2 * A), occupy(2 * A, jnp.arange(34), paired=True), pfaffian._fermix_det(2 * A)
    assert [f._cache_size() for f in kernels] == compiled


@pytest.mark.parametrize(
    "platform, capability, runs",
    [("gpu", "8.0", True), ("gpu", "12.0", True), ("gpu", "7.0", False), ("gpu", "gfx942", False), ("cpu", None, False)],
)
def test_fermix_kernels_need_ampere(monkeypatch, platform, capability, runs):
    """Triton cannot compile the kernels for a V100, and fermix would send that card to them."""
    device = SimpleNamespace(platform=platform, compute_capability=capability)
    mesh = Mesh(np.array(jax.devices()[:1]), ("batch",))
    monkeypatch.setattr(jax, "devices", lambda: [device])
    assert pfaffian._has_fermix_kernels() is runs
    # jax.shard_map rejects the output types of the kernels.
    inside = []
    _sharded(lambda x: inside.append(pfaffian._has_fermix_kernels()) or x, mesh)(jnp.zeros(1))
    assert inside == [False]


@pytest.mark.parametrize("n", [4, 6, 34, 70])
def test_inside_shard_map(n):
    """A scan rejects an initial value that is equal on all devices if the matrix is not."""
    A = jnp.array(_skew(np.random.default_rng(10), n, complex_=True, batch=(2,)))
    mesh = Mesh(np.array(jax.devices()[:1]), ("batch",))

    def slope(f):
        return jax.vmap(jax.grad(lambda A: abs(f(A))))

    slopes = slope(pf), slope(functools.partial(pf, offdiag=True))
    for f in (pf, pf_and_adjugate, slogpf, det_smooth, *slopes):
        jax.tree.map(lambda x, y: assert_allclose(x, y, rtol=1e-11), _sharded(f, mesh)(A), f(A))


def test_logarithm_of_determinant_and_inverse():
    """One factorization gives both, also where the determinant overflows and inside `jax.shard_map`."""
    with jax.enable_x64():
        M = 1e3 * jnp.asarray(np.random.default_rng(4).normal(size=(2, 120, 120)))
        call = functools.partial(slogdet, return_inv=True)
        mesh = Mesh(np.array(jax.devices()[:1]), ("batch",))
        phase, logabs, inverse = call(M)
        assert np.all(logabs > 710)  # exp(710) overflows
        for got, expected in zip((phase, logabs), jnp.linalg.slogdet(M), strict=True):
            assert_allclose(got, expected, rtol=1e-12)
        assert_allclose(M @ inverse, np.broadcast_to(np.eye(120), M.shape), atol=1e-9)
        for got, expected in zip(_sharded(call, mesh)(M), (phase, logabs, inverse), strict=True):
            assert_allclose(got, expected, rtol=1e-9)


def test_gradient_without_inverse():
    # Rank n − 2: Pf = 0 and A has no inverse, but the adjugate has rank two.
    rng = np.random.default_rng(8)
    B = rng.normal(size=(8, 6))
    A = B @ np.kron(np.eye(3), [[0, 1], [-1, 0]]) @ B.T
    value, grad = jax.value_and_grad(pf)(jnp.array(A))
    minors = _minors(A)
    assert abs(value) < 1e-12 and abs(minors).max() > 1
    assert_allclose(grad, minors, atol=1e-12)
    # At rank n − 4 every such minor vanishes as well.
    A = B[:, :4] @ np.kron(np.eye(2), [[0, 1], [-1, 0]]) @ B[:, :4].T
    assert_allclose(jax.grad(pf)(jnp.array(A)), 0, atol=1e-12)


@pytest.mark.parametrize("count", [2, 7, 48])
@pytest.mark.parametrize("kind", ["general", "skew", "offdiag"])
def test_third_derivatives_of_sums_of_minors_at_every_rank(kind, count):
    r"""A determinant times a minor of the inverse is the complementary minor, a polynomial in the matrix.

    This is Jacobi's identity, which holds for Pfaffians up to a sign. The matrices have `count` singular
    values, or pairs of them. The small ones are found by another method in large matrices.
    """
    rng = np.random.default_rng(11)
    skew, offdiag = kind != "general", kind == "offdiag"
    rows = 2 if skew else 1  # for each singular value
    n = count * rows
    # Zero, one, ... singular values that vanish or are tiny, and singular values of every size.
    # The product of the others is about the same for any number of them.
    regular = np.arange(count) >= np.arange(8)[:, None]
    s = [np.where(regular, np.linspace(0.3, 1, count) ** min(1, 7 / count), small) for small in (0.0, 1e-6)]
    s = np.vstack([*s, 10.0 ** -np.arange(count)])
    # Random singular vectors, and matrices with one entry in each row and column.
    vectors, direction = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    pair = np.array([[0, 1], [-1, 0]])
    if offdiag:  # the two vectors of a pair have no common rows
        vectors = vectors * np.kron(np.eye(2), np.ones((count, count)))
        s, middle = np.tile(s, 2), np.kron(pair, np.eye(count))
    elif skew:
        s, middle = np.repeat(s, 2, axis=-1), np.kron(np.eye(count), pair)
    left = np.stack([np.linalg.qr(vectors)[0], np.diag(1j ** np.arange(n))])
    if skew:
        right = middle @ left.mT
        direction = direction - direction.T
    else:
        right = left[::-1].conj()
    M = ((left[:, None] * s[:, None]) @ right[:, None]).reshape(-1, n, n)
    direction = direction / np.sqrt(4 * n)
    degrees = (1, 2) if skew else (1, 2, 4)

    def sums(t):
        A = M + t * direction
        factors = pfaffian.factorize(A, skew=skew, offdiag=offdiag, scale=1.0)
        minor = pf_small if skew else det_smooth
        value, adjugate = pfaffian.adjugate(factors)
        return {
            "value": pf(A, offdiag=offdiag) if skew else det_smooth(A),
            "value of the pair": value,
            "adjugate": adjugate,
        } | {
            f"minors of size {d}": pfaffian.minor_sum(
                factors, lambda value, inverse: value * minor(inverse[..., : rows * d, : rows * d]), degree=d
            )
            for d in degrees
        }

    def exact(t):  # at points where the matrices are regular
        A = M + t * direction
        value = (lambda A: np.asarray(pf(A))) if skew else np.linalg.det
        return {
            "value": value(A),
            "value of the pair": value(A),
            "adjugate": value(A)[:, None, None] * np.linalg.inv(A),
        } | {f"minors of size {d}": (-1) ** (d * skew) * value(A[:, rows * d :, rows * d :]) for d in degrees}

    def with_slope(f):
        return lambda t: jax.jvp(f, (t,), (1.0,))

    @jax.jit
    def orders(t):
        x = with_slope(with_slope(with_slope(sums)))(t)
        return x[0][0][0], x[0][0][1], x[0][1][1], x[1][1][1]  # each index adds one derivative

    points = count + 5  # more than the degree of the polynomials in t
    circle = 0.5 * np.exp(2j * np.pi * np.arange(points) / points)
    values = [exact(t) for t in circle]
    for order, derivative in enumerate(orders(0.0)):
        for name, x in derivative.items():
            taylor = sum(v[name] / t**order for v, t in zip(values, circle)) / points
            assert_allclose(x, math.factorial(order) * taylor, rtol=0, atol=1e-12, err_msg=f"{name}, {order}")


def test_repair_of_mapped_matrices(monkeypatch):
    """`jax.vmap` gives the derivatives of a batch, and decomposes matrices only if one of them is singular."""
    decompositions, solver = [], jnp.linalg.eigh

    def counted(A):
        jax.debug.callback(lambda: decompositions.append(A.shape))
        return solver(A)

    monkeypatch.setattr(jnp.linalg, "eigh", counted)
    rng = np.random.default_rng(13)
    regular = rng.normal(size=(2, 3, 6, 6)) + 1j * rng.normal(size=(2, 3, 6, 6))
    singular = regular.copy()
    singular[1, 1, :, 0] = 0

    gradient = jax.grad(lambda M: jnp.sum(det_and_adjugate(M)[1].real))
    kernels = [jax.jit(f) for f in (gradient, jax.vmap(gradient), jax.vmap(jax.vmap(gradient)))]
    for M in (regular, singular):
        values = []
        for kernel in kernels:
            decompositions.clear()
            values.append(jax.block_until_ready(kernel(M)))
            jax.effects_barrier()
            assert bool(decompositions) == (M is singular)
        assert_allclose(values[1], values[0], rtol=1e-12)
        assert_allclose(values[2], values[0], rtol=1e-12)


def test_gradient_at_zero_pivot():
    # Pf = x, whose matrix has a zero first column at x = 0. An elimination that stops there gives the slope 0.
    def value(x):
        A = jnp.zeros((8, 8)).at[0, 2].set(x)
        return pf(A.at[1, 4].set(1.0).at[3, 5].set(1.0).at[6, 7].set(1.0))

    for x in (-1.0, 0.0, 1.0):
        assert_allclose(jax.jit(jax.value_and_grad(value))(x), (x, 1.0), atol=1e-15)

    # Twelve pairs in a row, the middle one cut: the slope is the product of
    # the others and the elimination meets its zero pivot halfway.
    t = np.linspace(0.5, 1.6, 12)

    def chain(x):
        A = jnp.zeros((24, 24), complex)
        return pf(
            A.at[jnp.arange(0, 24, 2), jnp.arange(1, 24, 2)].set(t).at[10, 11].set(x)
        )

    value, slope = jax.jvp(chain, (0j,), (1 + 0j,))
    assert value == 0
    assert_allclose(slope, np.prod(np.delete(t, 5)), rtol=1e-13)
