"""Periodic helium pair functions. Use one length unit throughout; no tail terms."""

import jax.numpy as jnp
from jax import Array


def minimum_image_distances(x: Array, box: Array | float) -> Array:
    """From (..., N, d) positions return (..., N*(N-1)//2) distances in i<j order.

    The periodic box has a positive scalar side or d orthorhombic side lengths.
    Coordinate derivatives require distinct images and no half-box ties.
    """
    i, j = jnp.triu_indices(x.shape[-2], k=1)
    delta = x[..., i, :] - x[..., j, :]
    delta = delta - box * jnp.floor(delta / box + 0.5)
    return jnp.linalg.norm(delta, axis=-1)


def mcmillan_log_psi(r: Array, b: float) -> Array:
    """Unnormalized log amplitude -Σ (b/r)^5 over the last (pair) axis, b > 0."""
    return -jnp.sum((b / r) ** 5, axis=-1)


def lennard_jones(r: Array, epsilon: float, sigma: float) -> Array:
    """Total 12-6 energy over the last axis; depth epsilon, zero at sigma."""
    q = (sigma / r) ** 6
    return 4 * epsilon * jnp.sum(q * (q - 1), axis=-1)
