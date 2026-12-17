"""Solver interoperability, not tests of the upstream integrators themselves."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, operator, solvers, vqs


def test_newton_pytree():
    def equations(x, scale):
        a, b = x["vector"], x["scalar"]
        return {"vector": a + b - scale, "scalar": b - 2}

    seed = {"vector": jnp.zeros(2), "scalar": 1.0}
    target = jnp.array([3.0, 5.0])
    root, n = solvers.root(equations, seed, target, atol=1e-10, max_steps=10)
    assert n >= 1
    assert_allclose(root["vector"], [1.0, 3.0], atol=1e-10)
    assert_allclose(root["scalar"], 2.0, atol=1e-10)
    with pytest.raises(RuntimeError, match="residual"):
        solvers.root(
            lambda x, _: jax.tree.map(jnp.exp, x), seed, target, atol=1e-10, max_steps=3
        )


def _cubic(x, shift):
    return x**3 - 2 * x - shift


def test_bracketed_root():
    exact = 2.0945514815423265  # x³ − 2x − 5 = 0
    x, n, value = solvers.zero(_cubic, 2.0, 3.0, 5.0, xtol=1e-12)
    assert_allclose(x, exact, rtol=0, atol=1e-12)
    # Bisection would need 40 evaluations for this interval.
    assert n <= 10 and abs(value) < 1e-11

    def root(shift):
        return solvers.bracketed(_cubic, 2.0, 3.0, shift, xtol=1e-13)[0]

    shifts = jnp.array([5.0, 6.0, 20.0])
    roots = jax.vmap(root)(shifts)
    assert_allclose(_cubic(roots, shifts), 0, atol=1e-11)
    # d(root)/d(shift) = 1 / (3x² − 2) by the implicit function theorem.
    for derivative in (jax.grad, jax.jacfwd):
        assert_allclose(derivative(root)(5.0), 1 / (3 * exact**2 - 2), rtol=1e-12)
    # A triple root defeats interpolation: at most twice the bisection count.
    x, n, _ = solvers.zero(lambda x: (x - 0.7) ** 3, 0.0, 3.0, xtol=1e-9)
    assert abs(x - 0.7) < 1e-9 and n <= 2 * 34
    x, n, value, aux = solvers.zero(
        lambda x: (x - 0.25, {"twice": 2 * x}), 0.0, 1.0, xtol=1e-12, has_aux=True
    )
    assert (x, value, float(aux["twice"])) == (0.25, 0.0, 0.5)


def test_bracketed_failures():
    def unresolved(fun, **options):
        x, n, _ = solvers.bracketed(fun, 0.0, 1.0, xtol=1e-12, **options)
        return bool(jnp.isnan(x)), int(n)

    assert unresolved(lambda x: x * x + 1) == (True, 2)
    assert unresolved(lambda x: jnp.where(x > 0.4, jnp.nan, x - 0.9))[0]
    assert unresolved(lambda x: jnp.cos(x) - x, max_steps=5) == (True, 5)
    with pytest.raises(RuntimeError, match="No root"):
        solvers.zero(lambda x: x + 1, 0.0, 1.0, xtol=1e-12)


def test_host_function_in_compiled_search():
    seen = []

    def checked(x):
        seen.append(x)
        if x > 0.9:
            raise ValueError("lost the branch")
        return np.cos(x) - x

    x, n, _ = solvers.zero(solvers.host(checked), 0.0, 0.9, xtol=1e-12)
    assert_allclose(x, 0.7390851332151607, rtol=0, atol=1e-12)
    assert len(seen) == n and all(type(v) is float for v in seen)
    with pytest.raises(RuntimeError, match="ValueError: lost the branch"):
        solvers.zero(solvers.host(checked), 0.0, 1.0, xtol=1e-12)


def test_golden_minimum():
    def well(x, centre):
        return 1e-3 + 0.4 * (x - centre) ** 2 + 0.3 * (x - centre) ** 3

    # The interval does not start at zero.
    x, n, value = solvers.minimum(well, 0.5, 0.57, 0.5379, xtol=1e-7)
    assert_allclose(x, 0.5379, rtol=0, atol=2e-7)
    assert_allclose(value, 1e-3, rtol=0, atol=1e-13)
    assert n < 30
    centres = jnp.array([0.51, 0.55])
    found = jax.vmap(lambda c: solvers.minimum(well, 0.5, 0.57, c, xtol=1e-7)[0])
    assert_allclose(found(centres), centres, rtol=0, atol=2e-7)
    assert jnp.isnan(
        solvers.minimum(well, 0.5, 0.57, 0.5379, xtol=1e-7, max_steps=5)[0]
    )


def test_diffrax_observer_and_step_limit():
    H = operator.Harmonic(jnp.eye(2))
    ket = vqs.BosonKet(vqs.Coherent(jnp.array([1.0, 0.0])))
    run = driver.RealTime(H, ket, dt=0.01)
    ts = jnp.linspace(0, 2 * jnp.pi, 33)
    sol = run.diffeqsolve(
        dfx.Tsit5(),
        t1=ts[-1],
        stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-12),
        saveat=dfx.SaveAt(ts=ts, fn=lambda t, y, args: args[1].overlap(y)),
    )
    assert sol.result == dfx.RESULTS.successful
    assert_allclose(
        sol.ys, np.exp(-0.5j * ts + 0.25 * (np.exp(-1j * ts) - 1)), rtol=0, atol=2e-9
    )
    failed = run.diffeqsolve(dfx.Tsit5(), t1=1.0, max_steps=1, throw=False)
    assert failed.result == dfx.RESULTS.max_steps_reached


def test_diffrax_descents_and_constraint():
    H = operator.Harmonic(jnp.eye(2))
    state = vqs.Coherent(jnp.array([1.0, -2.0]))
    sol = driver.ImaginaryTime(H, state, 0.02).diffeqsolve(dfx.Tsit5(), t1=0.5)
    assert_allclose(sol.ys.Delta_R[0], state.Delta_R * np.exp(-0.5), rtol=0, atol=1e-10)
    G = vqs.BosonGaussian(jnp.zeros(2), 2 * jnp.eye(2))
    descent = driver.FreeEnergy(H, G, 0.01, T=0.8)
    end = descent.diffeqsolve(dfx.Tsit5(), t1=0.1).ys
    assert_allclose(end.Gamma_b[0], descent.run(10).Gamma_b, atol=1e-8, rtol=0)
    spin = vqs.SpinSlater(jnp.ones((1, 1)), jnp.ones((1, 1)))
    with pytest.raises(TypeError, match="retraction"):
        driver.RealTime(
            operator.Hubbard(jnp.zeros((1, 1)), 1.0), spin, 0.1
        ).diffeqsolve(dfx.Tsit5(), t1=1.0)
