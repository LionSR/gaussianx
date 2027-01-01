r"""Selected inverse contraction for finite, inhomogeneous Gaussian fMPS.

The virtual bonds use exactly the GfPEPS Majorana convention. Local covariance
blocks can be obtained without constructing either the virtual or physical
covariance of the entire chain.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .bloch import virtual_links


@partial(jax.jit, static_argnames=("reg",))
def open_chain_blocks(A: Array, B: Array, D: Array, ends: Array, *, reg: float = 1e-12) -> tuple[Array, Array]:
    r"""Contract all on-site and adjacent-site covariance blocks.

    A, B and D are site-stacked fiducial blocks as in GaussianFPEPS with
    dim=1. Ends has shape (2, chi, chi), the two independent terminal
    covariances on R of site 0 and L of site N-1, respectively.

    For the shifted virtual matrix, write its diagonal blocks as X_i
    and upper and lower blocks as C and -C.T. Left/right elimination gives
    P_i = X_i + C.T P_{i-1}^{-1} C and Q_i = X_i + C Q_{i+1}^{-1} C.T.
    The inverse diagonal is (P_i + Q_i - X_i)^{-1}; obtaining adjacent
    inverse blocks from the same elimination requires only local solves.
    Antisymmetrization implements the same regularized Schur complement
    as GaussianFPEPS, without solving for all physical columns.

    Returns on-site blocks (N, 2f, 2f) and cross blocks
    (N-1, 2f, 2f), with cross[i] = Gamma[site i, site i+1].
    Work is linear in N at fixed f and chi: O(N*(chi^3 + f*chi^2
    + f^2*chi)); storage O(N*(chi^2 + f*chi + f^2)).
    As with the dense contraction, vanishing projection or near-zero
    virtual pivots require care; regularization is not a certificate of
    projection probability or physical-state accuracy.
    """
    v = D.shape[-1]
    chi = v // 2
    c = -jnp.asarray(virtual_links(1, chi)[0], dtype=D.dtype)
    X = D + reg * jnp.eye(v, dtype=D.dtype)
    X = X.at[0, chi:, chi:].add(-ends[0])
    X = X.at[-1, :chi, :chi].add(-ends[1])

    def left(correction, x):
        p = x + correction
        f = jnp.linalg.solve(p, c)
        return c.T @ f, (p, f)

    def right(correction, x):
        q = x + correction
        return c @ jnp.linalg.solve(q, c.T), q

    zero = jnp.zeros_like(c)
    _, (P, F) = jax.lax.scan(left, zero, X)
    _, Q = jax.lax.scan(right, zero, X, reverse=True)
    E = jnp.linalg.solve(P + Q - X, jnp.broadcast_to(jnp.eye(v, dtype=D.dtype), X.shape))
    onsite = A + B @ E @ B.mT
    onsite = (onsite - onsite.mT) / 2
    # Inverse upper block is -P[i]^-1 C E[i+1]; the transpose
    # of the lower block is P[i]^-T C E[i+1]^T.
    T = jnp.linalg.solve(P[:-1].mT, jnp.broadcast_to(c, P[:-1].shape))
    cross = -B[:-1] @ (F[:-1] @ E[1:] + T @ E[1:].mT) @ B[1:].mT / 2
    return onsite, cross
