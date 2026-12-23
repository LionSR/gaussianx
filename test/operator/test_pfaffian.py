"""Pivoted Pfaffian: signed values and derivatives at rank deficiency."""

import fermix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.gaussian.low_rank import init_pfaffian_cache
from gaussianx.gaussian.pfaffian import pf, pf_and_adjugate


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


@pytest.mark.parametrize("complex_", [False, True])
def test_signed_values(complex_):
    rng = np.random.default_rng(5)
    A = _skew(rng, 8, complex_=complex_)
    assert_allclose(pf(jnp.array(A)), _expansion(A), rtol=1e-13)
    # Exchanging two indices reverses the orientation; nothing is conjugated.
    swapped = A[[1, 0, *range(2, 8)]][:, [1, 0, *range(2, 8)]]
    assert_allclose(pf(jnp.array(swapped)), -_expansion(A), rtol=1e-13)

    batch = jnp.array(_skew(rng, 30, complex_=complex_, batch=(2, 3)))
    assert_allclose(jax.jit(pf)(batch), fermix.pf(batch), rtol=1e-11)
    # Only the upper triangle is read.
    assert_allclose(pf(jnp.triu(batch)), pf(batch), rtol=1e-13)
    assert pf(batch[..., :5, :5]).shape == (2, 3) and not pf(batch[..., :5, :5]).any()
    assert_allclose(pf(batch[..., :0, :0]), 1)


@pytest.mark.parametrize("complex_", [False, True])
def test_blocked_elimination(complex_):
    """Above 32 rows a CPU eliminates in panels; the last of these three panels has 6 rows."""
    A = jnp.array(_skew(np.random.default_rng(6), 70, complex_=complex_, batch=(2,))) / 8
    expected = fermix.pf(A)
    value, adjugate = pf_and_adjugate(A)
    assert_allclose(pf(A), expected, rtol=1e-11)
    assert_allclose(value, expected, rtol=1e-11)
    assert_allclose(adjugate @ A / expected[:, None, None], jnp.broadcast_to(jnp.eye(70), A.shape), atol=1e-11)

    assert init_pfaffian_cache(A[0], jnp.arange(35)).amp == 0  # an odd size

    # With two equal rows and columns the Pfaffian vanishes and its slope does not.
    copy = jnp.arange(70).at[41].set(3)
    singular, direction = A[0][copy][:, copy], A[1]
    slope = jax.jvp(pf, (singular,), (direction,))[1]
    step = 1e-4
    difference = (pf(singular + step * direction) - pf(singular - step * direction)) / (2 * step)
    assert abs(pf(singular)) < 1e-10 * abs(slope)
    assert_allclose(slope, difference, rtol=1e-4)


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


def test_gradient_at_zero_pivot():
    # Pf = x with an identically zero first column at x = 0; see
    # benchmarks/pfaffian/README.md for a backend that returns slope 0 there.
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


def test_second_derivative_of_real_pfaffian():
    # The LAPACK reduction has no derivative rule; its adjugate is differentiated
    # through the elimination. Pf of order 4 is quadratic with known Hessian.
    A = jnp.array(_skew(np.random.default_rng(3), 4, complex_=False))
    hessian = jax.hessian(pf)(A)
    assert_allclose(hessian[0, 1, 2, 3], 1, atol=1e-13)
    assert_allclose(hessian[0, 2, 1, 3], -1, atol=1e-13)
    assert jnp.isfinite(
        jax.hessian(pf)(jnp.array(_skew(np.random.default_rng(4), 10, complex_=False)))
    ).all()
