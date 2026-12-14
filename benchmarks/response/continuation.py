"""A positive-T branch step using Optimistix directly; no dense linear solve."""

import jax
import lineax as lx
import numpy as np
import optimistix as optx

from benchmarks.temperature import cuts
from benchmarks.timing import timed
from flowngs import dynamics
from flowngs.models.holstein import two_sublattice as two
from flowngs.models.holstein.branch import measure


def equations(x, args):
    state, mu = x
    model, T, nu = args
    return two.constrained_residual(state, model, T, mu, nu, coordinate="filling")


@jax.jit
def newton(x, model, T, nu):
    # Specifying both solves also keeps implicit differentiation matrix-free.
    gmres = lx.GMRES(rtol=1e-9, atol=1e-13, restart=24, max_steps=8)
    sol = optx.root_find(
        equations,
        optx.Newton(rtol=1e-10, atol=1e-11, linear_solver=gmres),
        x,
        args=(model, T, nu),
        adjoint=optx.ImplicitAdjoint(linear_solver=gmres),
        max_steps=35,
    )
    return sol.value, sol.stats["num_steps"]


support = jax.jit(two.support)


def validate(x, model, T, nu):
    """Check physical stationarity independently and return the observed order."""
    row = measure(x, model, T)
    a, k = support(x[0], model, T, x[1])
    if not (
        row["residual"] < 1e-9 and abs(row["filling"] - nu) < 1e-11 and a > 0 and k > 0
    ):
        raise RuntimeError(f"Invalid root: {row}, min support={a}, min K={k}")
    return row["rho_s"], row["Delta_pi"]


def main():
    model, scipy, (_, mixed, uniform) = next(cuts.anchors())
    for branch, x in [("mixed", mixed), ("SC", uniform)]:
        for T, nu in [(0.2, 0.60002), (0.2, 0.601), (0.21, 0.60)]:
            (ref, _), t_host = timed(3, scipy, x, model, T, nu)
            (y, steps), t_jit = timed(3, newton, x, model, T, nu)
            r, d = validate(y, model, T, nu)
            if branch == "mixed":
                assert r > 0.1 and d < -0.1
            else:
                np.testing.assert_allclose([r, d], 0, atol=1e-7)
            error = dynamics.max_abs(jax.tree.map(lambda a, b: a - b, y, ref))
            assert error < 1e-9
            print(
                f"{branch:5} T={T} ν={nu} Δfields={error:.2g} steps={steps} SciPy={t_host:.1f}ms JIT={t_jit:.1f}ms"
            )

        def chemical(nu, x=x):
            y, _ = newton(x, model, 0.2, nu)
            return y[1]

        _, forward = jax.jvp(chemical, (0.6,), (1.0,))
        backward = jax.grad(chemical)(0.6)
        np.testing.assert_allclose(forward, backward, rtol=1e-8)
        print(f"{branch}: forward={forward:.10g} reverse={backward:.10g}")

    # The mixed branch terminates near ν=.60464. Expose a successful but
    # physically different root instead of silently continuing from it.
    x = mixed
    for nu in (0.60002, 0.601, 0.605):
        x, _ = newton(x, model, 0.2, nu)
        r, d = validate(x, model, 0.2, nu)
        print(f"ν={nu} ρ_s={r:.6g} Δπ={d:.6g}")
        if abs(r) < 1e-7 and abs(d) < 1e-7:
            sc, _ = newton(uniform, model, 0.2, nu)
            assert dynamics.max_abs(jax.tree.map(lambda a, b: a - b, x, sc)) < 1e-8
            print("Converged to uniform SC. End of mixed continuation.")
            break


if __name__ == "__main__":
    with jax.enable_x64():
        main()
