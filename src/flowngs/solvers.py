"""Matrix-free Newton roots of real JAX equations; not time integrators."""

import equinox as eqx
import jax
import lineax as lx
import optimistix as optx

from . import dynamics


def newton(fun, x0, *args, atol: float, max_steps: int, restart: int = 30):
    """Newton–GMRES for fun(x, *args) = 0 on a real floating-point PyTree.

    Return (x, Newton steps, max |fun(x)|). The Jacobian acts through exact
    forward derivatives of fun, which must map the tree of x to itself; no
    matrix is formed. Each step backtracks until |fun|² decreases, and plain
    Newton steps finish at the root. Pure: usable under jit, vmap and grad,
    where the implicit adjoint reuses the same matrix-free solve. Nothing
    raises: compare the returned residual with atol.

    This is not a minimizer. Verify unscaled stationarity and the desired
    branch separately when solving rescaled or preconditioned equations.
    """
    # At most ten restart cycles: an inexact step is still searched and corrected.
    gmres = lx.GMRES(rtol=1e-9, atol=atol / 10, restart=restart, max_steps=10)
    plain = optx.Newton(0.0, atol, optx.max_norm, linear_solver=gmres)
    # Gauss–Newton on a square system is Newton; the search acts on |fun|².
    searched = eqx.tree_at(
        lambda s: s.search,
        optx.GaussNewton(0.0, atol, optx.max_norm, linear_solver=gmres),
        optx.BacktrackingArmijo(),
    )

    def equations(x, args):
        return fun(x, *args)

    frozen = jax.lax.stop_gradient((x0, args))
    found = optx.least_squares(
        equations, searched, *frozen, max_steps=max_steps, throw=False
    )
    # Derivatives enter here only: the implicit adjoint of a least-squares
    # problem would solve with the squared Jacobian.
    polished = optx.root_find(
        equations,
        plain,
        found.value,
        args,
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(linear_solver=gmres),
        throw=False,
    )
    x = polished.value
    steps = found.stats["num_steps"] + polished.stats["num_steps"]
    return x, steps, dynamics.max_abs(fun(x, *args))


_newton = jax.jit(newton, static_argnums=0, static_argnames=("atol", "max_steps"))


def root(fun, x0, *args, atol: float, max_steps: int):
    """Compiled newton on the host: return (x, steps) or raise above atol.

    Pass a stable callable, so that repeated calls reuse one compilation.
    """
    x, steps, residual = _newton(fun, x0, *args, atol=atol, max_steps=max_steps)
    if not residual <= atol:
        raise RuntimeError(f"Newton: residual={residual:.3g} after {steps} steps")
    return x, int(steps)
