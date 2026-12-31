"""The forward Laplacian against one pair of nested derivatives per direction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.geometry import forward_laplacian

RNG = np.random.default_rng(3)
X, WEIGHTS = RNG.normal(size=4), np.array([0.3, 1.0, 0.0, 2.0])
A = RNG.normal(size=(4, 3, 3)) + 1j * RNG.normal(size=(4, 3, 3))


def matrix(x):
    return 2 * jnp.eye(3) + jnp.tensordot(jnp.exp(1j * x), A, 1)


def determinant(x):
    """A complex logarithm, through derivatives that JAX defines by hand."""
    sign, logabs = jnp.linalg.slogdet(matrix(x) @ matrix(x**2))
    return logabs + jnp.log(sign)


def loop(x):
    """A carry that is constant at first, an input per step, an output per step, and an integer in the carry."""
    step = lambda c, y: ((c[0] * jnp.sin(y) + x, c[1] + 1), jnp.sum(c[0] ** 2) / (1 + c[1]))
    (last, _), outputs = jax.lax.scan(step, (jnp.ones(4), 0), jnp.outer(x, x))
    return jnp.concatenate((last, outputs))


def network(x):
    """Convolutions of the input with constants and with itself."""
    image, kernel = x.reshape(1, 1, 2, 2), jnp.arange(4.0).reshape(1, 1, 2, 2)
    convolve = lambda a, b: jax.lax.conv_general_dilated(a, b, (1, 1), "SAME")
    return jnp.tanh(convolve(jnp.tanh(convolve(image, kernel)), image)).ravel()


def solves(x):
    """Factorizations and branches."""
    gram = matrix(x).conj().T @ matrix(x)
    lower = jnp.linalg.cholesky(gram)
    solved = jax.scipy.linalg.solve_triangular(lower, matrix(x), lower=True)
    return jax.lax.cond(x[0] > 0, jnp.sum, lambda v: jnp.sum(v**2), solved) / jnp.where(x[1] > 0, x[1], 3.0)


def elimination(x):
    """A unitary that counts as a constant, although the derivatives of its factorization are not finite."""
    columns = jnp.concatenate((jnp.eye(4)[:, :2], jnp.outer(x, jnp.eye(4)[1])[:, :2]), axis=1)
    Q = jnp.linalg.qr(jax.lax.stop_gradient(columns), mode="complete")[0]
    return jnp.sin(Q.T @ columns)


def equations(x):
    """A solution of linear equations up to second order around a constant, with products of two matrices that are zero."""
    M = jax.lax.optimization_barrier(matrix(x))
    fixed = jax.lax.stop_gradient(M)
    change = jnp.linalg.inv(fixed) @ (M - fixed)
    solved = jnp.linalg.solve(fixed, matrix(x**2))
    solved = solved - change @ solved + change @ (change @ solved)
    return jnp.append(solved, jnp.trace(change @ change))


@pytest.mark.parametrize("f", [determinant, loop, network, solves, elimination, equations, lambda x: jnp.ones(2)])
def test_forward_laplacian_agrees_with_nested_derivatives(f):
    with jax.enable_x64():
        x, weights = jnp.asarray(X), jnp.asarray(WEIGHTS)
        first = lambda x, v: jax.jvp(f, (x,), (v,))[1]
        slopes, second = jax.vmap(lambda v: jax.jvp(lambda x: first(x, v), (x,), (v,)))(jnp.eye(4))
        value, gradient, laplacian = jax.jit(lambda x: forward_laplacian(f, x, weights))(x)
        np.testing.assert_allclose(value, f(x), rtol=1e-12)
        np.testing.assert_allclose(gradient, slopes, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(laplacian, jnp.tensordot(weights, second, 1), rtol=1e-10, atol=1e-12)


def test_stop_gradient_holds_for_derivatives_of_the_laplacian():
    laplacian = lambda x: forward_laplacian(lambda y: jax.lax.stop_gradient(y[0]) * y[0] ** 2, x, jnp.ones(1))[2]
    np.testing.assert_array_equal(jax.grad(laplacian)(jnp.ones(1)), 0)


def test_derivatives_of_the_laplacian_with_factors_of_value_zero():
    with jax.enable_x64():
        x, weights = jnp.asarray(X), jnp.asarray(WEIGHTS)

        def f(x):
            M = matrix(x)
            change = M - jax.lax.stop_gradient(M)
            return jnp.trace(change @ matrix(x**2) + M @ change @ change).real

        nested = lambda x: weights @ jnp.diagonal(jax.jacfwd(jax.jacfwd(f))(x))
        laplacian = lambda x: forward_laplacian(f, x, weights)[2]
        np.testing.assert_allclose(jax.grad(laplacian)(x), jax.grad(nested)(x), rtol=1e-10)
