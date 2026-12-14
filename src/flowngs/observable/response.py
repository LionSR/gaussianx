"""Matrix-free first response of a stationary branch."""

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres

from ..dynamics import max_abs


def _norm(tree):
    return jnp.sqrt(sum(jnp.vdot(a, a).real for a in jax.tree.leaves(tree)))


def implicit_jvp(
    residual, x, p, dp, *, tol=1e-10, restart=24, maxiter=4, root_tol=1e-9
):
    """Return (dx, relative linear residual, converged) for F(x, p) = 0.

    Supply a stationary x and a tangent dp to p (both may be PyTrees).
    F must match x's structure, shapes and floating dtype, with nonsingular
    F_x on this branch. JIT with the caller; use x64 for these defaults.

    Check converged before using dx. It requires finite data, ||F||∞ ≤
    root_tol and ||F_x dx + F_p dp||₂ ≤ tol ||F_p dp||₂. The reported
    error is absolute for a zero RHS. This does not certify conditioning.
    """
    value, push = jax.linearize(residual, x, p)
    rhs = push(jax.tree.map(jnp.zeros_like, x), jax.tree.map(jnp.negative, dp))
    zero = jax.tree.map(jnp.zeros_like, p)

    def matvec(v):
        return push(v, zero)

    # Allow a decade between the internal stopping criterion and our check.
    dx, info = gmres(
        matvec,
        rhs,
        tol=tol / 10,
        restart=restart,
        maxiter=maxiter,
        solve_method="incremental",
    )
    # JAX can return info == 0 even after exhausting the restart budget.
    error = _norm(jax.tree.map(jnp.subtract, matvec(dx), rhs))
    scale = _norm(rhs)
    relative = error / jnp.where(scale == 0, 1, scale)
    root_error = max_abs(value)
    converged = (
        (info == 0)
        & (root_error <= root_tol)
        & jnp.isfinite(max_abs((x, p, dp, dx, root_error, scale, error)))
        & (error <= tol * scale)
    )
    return dx, relative, converged
