"""Spectral functions of real symmetric blocks, shared by the Holstein charts."""

from functools import partial

import jax
import jax.numpy as jnp

from ...gaussian import bosons


@jax.custom_jvp
def _rotation(A):
    """Eigenvalues and Jacobi rotation of real symmetric 2×2 blocks, elementwise."""
    a, b, d = A[..., 0, 0], (A[..., 1, 0] + A[..., 0, 1]) / 2, A[..., 1, 1]
    mean, radius = (a + d) / 2, jnp.hypot((a - d) / 2, b)
    theta = jnp.arctan2(2 * b, a - d) / 2
    c, s = jnp.cos(theta), jnp.sin(theta)
    vectors = jnp.stack((jnp.stack((-s, c), -1), jnp.stack((c, s), -1)), -2)
    return jnp.stack((mean - radius, mean + radius), -1), vectors


# The closed form has no derivative at a degenerate block; LAPACK's rule has.
@_rotation.defjvp
def _rotation_jvp(primals, tangents):
    return tuple(map(tuple, jax.jvp(jnp.linalg.eigh, primals, tangents)))


def _eigh(A):
    """jnp.linalg.eigh, in closed form for the real 2×2 blocks of the Bloch chart.

    One LAPACK call per block dominates a batch of small blocks.
    """
    closed = A.shape[-1] == 2 and jnp.isrealobj(A)
    return (_rotation if closed else jnp.linalg.eigh)(A)


def _spectral(O, values):
    return (O * values[..., None, :]) @ O.mT


def _symmetric(A):
    return (A + A.mT) / 2


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _function(f, A, *params):
    """Eigenvalues of a real symmetric block A and f(A); first derivatives only.

    f(e, *params) acts elementwise and returns an array or a tuple of arrays,
    one matrix function each. The derivative uses divided differences of f,
    so it stays finite at degenerate levels and for a step function across a
    gap, where that of the eigenvectors does not exist.
    """
    e, U = _eigh(A)
    return e, jax.tree.map(partial(_spectral, U), f(e, *params))


@_function.defjvp
def _function_jvp(f, primals, tangents):
    A, *params = primals
    dA, *dparams = tangents
    e, U = _eigh(A)
    y, dy = jax.jvp(lambda *p: f(e, *p), tuple(params), tuple(dparams))
    # Fréchet derivative in the eigenbasis. The midpoint limit has O(gap²)
    # error; switch where subtractive cancellation costs as much accuracy.
    a, b = e[..., :, None], e[..., None, :]
    scale = jnp.maximum(jnp.abs(a), jnp.abs(b))
    near = jnp.abs(a - b) <= jnp.finfo(e.dtype).eps ** (1 / 3) * scale
    mid = (a + b) / 2
    _, limit = jax.jvp(lambda x: f(x, *params), (mid,), (jnp.ones_like(mid),))
    dH = U.mT @ _symmetric(dA) @ U

    def tangent(y, dy, limit):
        quotient = (y[..., :, None] - y[..., None, :]) / jnp.where(near, 1, a - b)
        dY = jnp.where(near, limit, quotient) * dH
        return (U @ dY + U * dy[..., None, :]) @ U.mT

    primal = e, jax.tree.map(partial(_spectral, U), y)
    return primal, (jnp.linalg.diagonal(dH), jax.tree.map(tangent, y, dy, limit))


def _occupation(e, beta, T):
    """Centered Fermi function tanh(βe/2) of a BdG level, a sign at T = 0."""
    return jnp.where(T == 0, jnp.sign(e), jnp.tanh(beta * e / 2))


def _modes(k, omega, beta, T):
    """Mode scales √(k/ω), thermal variances and βΩ from the eigenvalues of K_p."""
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    return scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _variances(k, beta, omega, T):
    """Position and momentum variances of a mode, as functions of K_p."""
    scale, nu, _ = _modes(k, omega, beta, T)
    return nu * scale, nu / scale
