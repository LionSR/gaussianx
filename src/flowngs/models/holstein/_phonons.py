"""Thermal phonon modes shared by the dense and Bloch Holstein charts."""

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
_rotation.defjvp(lambda primals, tangents: jax.jvp(jnp.linalg.eigh, primals, tangents))


def _eigh(A):
    """jnp.linalg.eigh, in closed form for the real 2×2 blocks of the Bloch chart.

    One LAPACK call per block dominates a batch of small blocks.
    """
    closed = A.shape[-1] == 2 and jnp.isrealobj(A)
    return (_rotation if closed else jnp.linalg.eigh)(A)


def _modes(K_p, omega, beta, T):
    """Eigenvectors of K_p, mode scales √(k/ω), thermal variances and βΩ."""
    k, O = _eigh(K_p)
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    return O, scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _spectral(O, values):
    return (O * values[..., None, :]) @ O.mT
