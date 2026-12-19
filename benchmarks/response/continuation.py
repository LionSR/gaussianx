"""A positive-T branch step on the physical residual, against the preconditioned root."""

import jax
import numpy as np

from benchmarks.temperature import cuts
from gaussianx import dynamics, solvers
from gaussianx.experiment import timed
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.models.holstein.branch import measure


def equations(x, model, T, nu):
    state, mu = x
    return two.constrained_residual(state, model, T, mu, nu, coordinate="filling")


@jax.jit
def newton(x, model, T, nu):
    # Leaving the end of the mixed branch for uniform SC at ν=.605 takes 44 steps.
    y, steps, _ = solvers.newton(equations, x, model, T, nu, atol=1e-11, max_steps=100)
    return y, steps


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
    model, preconditioned, (_, mixed, uniform) = next(cuts.anchors())
    for branch, x in [("mixed", mixed), ("SC", uniform)]:
        for T, nu in [(0.2, 0.60002), (0.2, 0.601), (0.21, 0.60)]:
            (ref, _), t_ref = timed(3, preconditioned, x, model, T, nu)
            (y, steps), t_raw = timed(3, newton, x, model, T, nu)
            r, d = validate(y, model, T, nu)
            if branch == "mixed":
                assert r > 0.1 and d < -0.1
            else:
                np.testing.assert_allclose([r, d], 0, atol=1e-7)
            error = dynamics.max_abs(jax.tree.map(lambda a, b: a - b, y, ref))
            assert error < 1e-9
            print(
                f"{branch:5} T={T} ν={nu} Δfields={error:.2g} steps={steps} preconditioned={t_ref:.1f}ms physical={t_raw:.1f}ms"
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
