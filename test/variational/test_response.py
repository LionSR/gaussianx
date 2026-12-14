"""Implicit slopes vs re-solving the original, preconditioned equations."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from numpy.testing import assert_allclose
from scipy.optimize import root

from flowngs import holstein
from flowngs import two_sublattice as two
from flowngs.observable.response import implicit_jvp


def test_implicit_jvp():
    def equations(x, p):
        a, b = x
        return a**2 + b - p["u"], 2 * b - p["v"]

    x = (1.0, 2.0)
    p = {"u": 3.0, "v": 4.0}
    dp = {"u": 2.0, "v": -4.0}
    dx, err, ok = implicit_jvp(equations, x, p, dp)
    assert ok and err < 1e-12
    assert_allclose(dx, (2.0, -2.0))
    dx, err, ok = implicit_jvp(equations, x, p, {"u": 0.0, "v": 0.0})
    assert ok and err == 0
    assert_allclose(dx, (0.0, 0.0))

    # One Arnoldi vector cannot solve this system; JAX can still report info=0.
    _, err, ok = implicit_jvp(equations, x, p, dp, restart=1, maxiter=1)
    assert not ok and err > 0.1
    assert not implicit_jvp(equations, (0.5, 2.0), p, dp)[2]
    assert not implicit_jvp(lambda y, t: y - jnp.sqrt(t), 0.0, 0.0, 1.0)[2]


def test_repeated_thermal_blocks():
    # Split an exact tie with a non-diagonal perturbation and also vary T, ω.
    model = holstein.nearest_neighbor((4, 4), 2.0, 1.0)
    state = two.initial_state(model, -1.0, pairing=0.5)
    delta = jnp.array([[0.3, 0.7], [0.7, -0.2]])

    def equations(t):
        m = model._replace(omega_b=2.0 + 0.2 * t)
        s = replace(state, h=state.h + t * delta, K_p=state.K_p - t * delta)
        result = two.constrained_residual(
            s, m, 0.8 - 0.3 * t, -1.0, 0.5, coordinate="rho_s"
        )
        return ravel_pytree(result)[0]

    h = 1e-5
    for t in (0.0, 1e-13):
        _, tangent = jax.jvp(equations, (t,), (1.0,))
        fd = (equations(t + h) - equations(t - h)) / (2 * h)
        assert_allclose(tangent, fd, rtol=0, atol=2e-9)


def test_stationary_response():
    model = holstein.nearest_neighbor((4, 4), 10.0, 5.0)
    T, nu, mu = 0.2, 0.60, -4.70102
    sc = two.solve(model, T, mu, pairing=1.0, tol=1e-11)[0]
    cdw = two.solve(model, T, mu, pairing=0.0, staggered=1.0, tol=1e-11)[0]
    mixed = jax.tree.map(lambda a, b: 0.6 * a + 0.4 * b, cdw, sc)
    mixed = replace(mixed, Delta=0.55 * sc.Delta + jnp.diag(jnp.array([-0.48, 0.48])))
    _, unpack = ravel_pytree((sc, mu))

    @jax.jit
    def equations(z, target):
        s, m = unpack(z)
        step = two.constrained_correction(s, model, T, m, target, coordinate="filling")
        return ravel_pytree(step)[0]

    def solve(z, target):
        sol = root(
            equations,
            z,
            args=(target,),
            method="krylov",
            options={"fatol": 1e-12, "maxiter": 35, "jac_options": {"rdiff": 1e-6}},
        )
        assert sol.success
        s, m = unpack(sol.x)
        assert two.correction(s, model, T, m)[1] < 1e-9
        assert abs(two.observables(s, model, T, m)["filling"] - target) < 1e-11
        return sol.x

    @jax.jit
    def response(x):
        def residual(y, target):
            s, m = y
            return two.constrained_residual(
                s, model, T, m, target, coordinate="filling"
            )

        return implicit_jvp(residual, x, nu, 1.0)

    for seed, slope in ((sc, 1.567678083), (mixed, -6.612804029)):
        z = ravel_pytree((seed, mu))[0]
        if seed is mixed:
            for i in range(56, 60):
                z = solve(z, i / 100)
        s, m = unpack(solve(z, nu))
        if seed is sc:
            # At (0,π), square and A/B symmetry force a scalar block.
            # Remove roundoff on the root only; do not project its tangent.
            s = jax.tree.map(lambda a: a.at[0, 2].set(a[0, 2, 0, 0] * jnp.eye(2)), s)
            assert two.correction(s, model, T, m)[1] < 1e-9
            for a in (two._bdg(s), s.K_p):
                assert jnp.any(jnp.diff(jnp.linalg.eigvalsh(a)) == 0)
        else:
            obs = two.observables(s, model, T, m)
            assert obs["rho_s"] > 0.2 and obs["Delta_pi"] < -0.3
        dx, err, ok = response((s, m))
        assert ok and err < 1e-10
        assert_allclose(dx[1], slope, rtol=1e-8)
        z = ravel_pytree((s, m))[0]
        h = 5e-6
        fd = (solve(z, nu + h) - solve(z, nu - h)) / (2 * h)
        assert_allclose(dx[1], fd[-1], rtol=3e-7)
        assert np.linalg.norm(ravel_pytree(dx)[0] - fd) < 1e-6 * np.linalg.norm(fd)
