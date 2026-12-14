"""Host-side SciPy interfaces for real JAX residuals; not time integrators."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree


@jax.jit(static_argnums=(0, 1))
def _flat(fun, unravel, vector, args):
    return ravel_pytree(fun(unravel(vector), *args))[0]


def krylov_root(fun, x0, *args, atol, maxiter, rdiff=None):
    """Solve fun(x, *args) = 0 on a real floating-point PyTree with SciPy.

    Return (root, number of residual calls). Supply a stable callable with
    the same tree and shape for input and output. Only its residual runs on
    device. SciPy's Newton–Krylov search transfers a vector per evaluation;
    use on CPU, outside jit. atol bounds the maximum absolute residual;
    rdiff is SciPy's relative Jacobian difference step, not a physical field.

    This is not a minimizer. Verify unscaled stationarity and the desired
    branch separately when solving rescaled or preconditioned equations.
    """
    from scipy.optimize import root

    flat, unpack = ravel_pytree(x0)
    if not jnp.issubdtype(flat.dtype, jnp.floating):
        raise TypeError("Expected real floating point coordinates.")

    def residual(z):
        return np.asarray(_flat(fun, unpack, z, args))

    # At a converged continuation seed a differencing step can be undefined.
    if np.max(abs(residual(flat))) <= atol:
        return x0, 1
    sol = root(
        residual,
        np.asarray(flat),
        method="krylov",
        options={"fatol": atol, "maxiter": maxiter, "jac_options": {"rdiff": rdiff}},
    )
    error = np.max(abs(sol.fun))
    if not (sol.success and error <= atol):
        raise RuntimeError(
            f"SciPy Krylov: {sol.message} after {sol.nfev + 1} calls, residual={error:.3g}"
        )
    return unpack(jnp.asarray(sol.x)), sol.nfev + 1
