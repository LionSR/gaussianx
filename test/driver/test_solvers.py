"""Solver interoperability, not tests of the upstream integrators themselves."""

import diffrax as dfx
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs import driver, operator, solvers, vqs


def test_krylov_pytree():
    def equations(x, scale):
        a, b = x["vector"], x["scalar"]
        return {"vector": a + b - scale, "scalar": b - 2}

    seed = {"vector": jnp.zeros(2), "scalar": 1.0}
    target = jnp.array([3.0, 5.0])
    root, n = solvers.krylov_root(equations, seed, target, atol=1e-10, maxiter=10)
    assert n > 1
    assert_allclose(root["vector"], [1.0, 3.0], atol=1e-10)
    assert_allclose(root["scalar"], 2.0, atol=1e-10)
    assert solvers.krylov_root(equations, root, target, atol=1e-10, maxiter=10)[1] == 1
    with pytest.raises(RuntimeError, match="residual"):
        solvers.krylov_root(equations, seed, target, atol=1e-10, maxiter=1)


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
