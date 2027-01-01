"""Solver interoperability, not tests of the upstream integrators themselves."""

import math
from collections import deque
from functools import partial

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, operator, solvers, vqs
from gaussianx.results import NotConverged, SolveResult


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


def test_scan_roots_orders_truncates_and_pads():
    with jax.enable_x64():
        grid = jnp.linspace(0.0, 10.0, 41)  # the root at 0 lies on a grid point
        roots = solvers.scan_roots(lambda x, w: jnp.sin(w * x), grid, 1.0, max_roots=6, xtol=1e-13)
        np.testing.assert_allclose(roots[:4], np.pi * np.arange(4), atol=1e-12)
        assert np.isnan(roots[4:]).all()
        np.testing.assert_allclose(
            solvers.scan_roots(lambda x: x - 10.0, grid, max_roots=1), [10.0], atol=1e-12
        )


def test_bracketed_failures():
    def unresolved(fun, **options):
        x, n, _ = solvers.bracketed(fun, 0.0, 1.0, xtol=1e-12, **options)
        return bool(jnp.isnan(x)), int(n)

    assert unresolved(lambda x: x * x + 1) == (True, 2)
    assert unresolved(lambda x: jnp.where(x > 0.4, jnp.nan, x - 0.9))[0]
    assert unresolved(lambda x: jnp.cos(x) - x, max_steps=5) == (True, 5)
    with pytest.raises(RuntimeError, match="No root"):
        solvers.zero(lambda x: x + 1, 0.0, 1.0, xtol=1e-12)


def test_bracketed_keeps_every_root_of_a_small_batch():
    """XLA repeats a cheap function for each use of its value, and the copies can differ in sign at a root."""

    def well(x, k):
        return x * jnp.tan(x) - k * jnp.sqrt(4 - x * x)

    def growth(x, k):
        return x * jnp.exp(x) - k * (2 - x * x)

    with jax.enable_x64():
        k = jnp.linspace(0.3, 0.9, 480)
        for fun in (well, growth):
            solve = jax.jit(jax.vmap(lambda k: solvers.bracketed(fun, 0.01, 1.55, k)[0]))
            for size in (4, 8, 10):
                roots = jnp.concatenate([solve(batch) for batch in k.reshape(-1, size)])
                assert_allclose(fun(roots, k), 0, atol=1e-12)


def test_sign_changes_of_tiny_values():
    with jax.enable_x64(False):

        def tiny(x):
            return 1e-20 * (x**3 - 0.3)

        root = 0.3 ** (1 / 3)
        assert_allclose(solvers.bracketed(tiny, 0.0, 2.0)[0], root, rtol=1e-6)
        lower, upper, found = solvers.expand_bracket(tiny, 0.0, 0.1)
        assert found and lower <= root <= upper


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


def test_solvers_newton_expand_bracket_fixed_point_and_least_squares():
    """Verify solvers.newton (direct JIT), expand_bracket, fixed_point, and least_squares."""
    with jax.enable_x64():
        # 1. solvers.newton composes with an outer jax.jit and a traced tolerance.
        @jax.jit
        def _traced_newton(shift, tol):
            return solvers.newton(lambda x, s: x**3 - s, jnp.asarray(1.5), shift, atol=tol, max_steps=30)

        x_n, steps_n, res_n = _traced_newton(jnp.asarray(8.0), jnp.asarray(1e-12))
        assert_allclose(x_n, 2.0, atol=1e-12)
        assert int(steps_n) > 0 and float(res_n) < 1e-11

        # Complex unknown, including a map that is not holomorphic.
        z, _, res_z = solvers.newton(
            lambda z, s: {"z": z["z"] ** 2 + 0.1 * jnp.conj(z["z"]) - s},
            {"z": jnp.asarray(1.0 + 1.0j)}, 2.0j, atol=1e-12, max_steps=30,
        )
        assert float(res_z) <= 1e-12
        assert_allclose(z["z"] ** 2 + 0.1 * jnp.conj(z["z"]), 2.0j, atol=1e-11)

        # 2. expand_bracket: right expansion, left expansion, vmap + bracketed composition.
        @jax.jit
        def find_shifted_root(shift):
            lo, hi, ok = solvers.expand_bracket(lambda x, s: x**3 - s, 0.0, 1.0, shift)
            root, _, _ = solvers.bracketed(lambda x, s: x**3 - s, lo, hi, shift, xtol=1e-12)
            return root, ok

        shifts = jnp.array([27.0, -64.0, 125.0])
        roots, oks = jax.vmap(find_shifted_root)(shifts)
        assert bool(jnp.all(oks))
        assert_allclose(roots, jnp.array([3.0, -4.0, 5.0]), atol=1e-11)

        # Unsolvable function returns found=False without raising.
        _, _, ok_no = solvers.expand_bracket(lambda x: x * x + 1.0, 0.0, 1.0, max_expansions=5)
        assert not bool(ok_no)

        # 2b. solvers.bracketed: decreasing roots, known endpoint values, vmap and implicit AD.
        @jax.jit
        def bisect_cube_root(shift):
            return solvers.bracketed(lambda x, s: x**3 - s, -10.0, 10.0, shift, xtol=0.0)

        b_roots, _, b_vals = jax.vmap(bisect_cube_root)(shifts)
        assert_allclose(b_roots, jnp.array([3.0, -4.0, 5.0]), atol=1e-13)
        assert_allclose(b_vals, 0.0, atol=1e-12)

        # Implicit derivative d(s^(1/3))/ds = 1 / (3 s^(2/3))
        db_ds = jax.grad(lambda s: solvers.bracketed(lambda x, sv: x**3 - sv, 0.0, 10.0, s, xtol=0.0)[0])(
            jnp.asarray(27.0)
        )
        assert_allclose(db_ds, 1.0 / 27.0, rtol=1e-12)

        # Decreasing function + cached endpoints (f_lower/f_upper) must skip evaluating fun at lo/hi
        seen: list[float] = []

        def _host_decreasing(x: float) -> float:
            seen.append(x)
            return 1.0 if x < 0.37 else -1.0

        r_dec, n_dec, _ = solvers.bracketed(
            solvers.host(_host_decreasing),
            0.0,
            1.0,
            xtol=1e-4,
            max_steps=32,
            f_lower=1.0,
            f_upper=-1.0,
        )
        assert abs(float(r_dec) - 0.37) <= 1e-4
        assert 0.0 not in seen and 1.0 not in seen
        assert int(n_dec) == len(seen)

        # Non-bracketing endpoints return NaN cleanly.
        r_bad, _, _ = solvers.bracketed(lambda x: x * x + 1.0, -1.0, 1.0, xtol=1e-6)
        assert bool(jnp.isnan(r_bad))

        # 3. fixed_point: damped map, vmap, and a budget too small to converge.
        def cosine(a, max_steps=200):
            return solvers.fixed_point(
                lambda x, a: jnp.cos(a * x), 0.5, a, mixing=0.7, tol=1e-12, max_steps=max_steps
            )

        found = jax.jit(jax.vmap(cosine))(jnp.array([1.0, 0.5]))
        assert bool(found.converged.all()) and float(found.residual.max()) <= 1e-12
        assert_allclose(found.value, jnp.cos(jnp.array([1.0, 0.5]) * found.value), atol=1e-12)
        assert_allclose(cosine(1.0).checked().value, 0.7390851332151607, atol=1e-11)
        short = cosine(1.0, max_steps=2)
        assert not short.converged and short.steps == 2
        with pytest.raises(RuntimeError, match="after 2 steps: residual="):
            short.checked()

        # 4. least_squares: nonlinear exponential fit under jit and vmap.
        ts = jnp.linspace(0.0, 2.0, 25)
        true_p = jnp.array([2.3, 1.4])
        ys = true_p[0] * jnp.exp(-true_p[1] * ts)

        @jax.jit
        def fit_exp(y_obs):
            return solvers.least_squares(
                lambda p, t, y: p[0] * jnp.exp(-p[1] * t) - y,
                jnp.array([1.0, 0.5]),
                ts,
                y_obs,
                rtol=1e-10,
                atol=1e-10,
            )

        p_fit, steps_ls, res_ls = fit_exp(ys)
        assert_allclose(p_fit, true_p, atol=1e-9)
        assert int(steps_ls) > 0 and float(res_ls) < 1e-9


def test_alternate_minimizes_a_coupled_quadratic():
    """For x.M x/2 + |y|^2/2 - x.D y - b.x, each step alone multiplies the error of x by M^-1 D D^T.

    Its eigenvalues are at most 0.98. The entries of the diagonal matrix M range from 1 to 64.
    """
    with jax.enable_x64():
        root = 2.0 ** jnp.arange(4)
        rotation = np.linalg.qr(np.random.default_rng(1).normal(size=(4, 4)))[0]
        M, D = root**2, root[:, None] * rotation * jnp.array([0.2, 0.8, 0.95, 0.99])
        b = jnp.array([1.0, -2.0, 0.5, 0.1])

        def step(x, _, accelerate=True):
            y = D.T @ x
            energy, gradient = float(0.5 * x @ (M * x) + 0.5 * y @ y - x @ D @ y - b @ x), M * x - D @ y - b
            return (D @ y + b) / M, y, energy, gradient if accelerate else None

        def solve(step):
            return solvers.alternate(step, jnp.zeros(4), tol=1e-14, max_steps=40)

        exact = jnp.linalg.solve(jnp.diag(M) - D @ D.T, b)
        result = solve(step).checked()
        assert_allclose(result.value[0], exact, atol=1e-6)
        assert_allclose(result.objective, -0.5 * b @ exact, atol=1e-12)
        plain = solve(partial(step, accelerate=False))
        assert not plain.converged and np.all(np.diff(plain.aux["history"]) <= 1e-14)
        # parameters that no step changes are final
        assert solvers.alternate(lambda x, s: (x, s, 1.0, 0.0 * x), b, tol=0.0, max_steps=9).steps == 1
        failed = solvers.alternate(lambda x, s: (x, s, math.nan, None), b, tol=0.0, max_steps=9)
        assert not failed.converged and solvers.lowest([failed, result]) is result


def test_alternate_ignores_the_motion_of_a_parameter_without_effect():
    """The second parameter does not enter the energy, and every step gives it another value."""
    values = iter(np.random.default_rng(0).normal(size=20))

    def step(x, _):
        return jnp.array([0.5 * x[0], next(values)]), None, float(x[0] ** 2), jnp.array([2.0 * x[0], 0.0])

    with jax.enable_x64():
        result = solvers.alternate(step, jnp.ones(2), tol=1e-12, max_steps=20).checked()
        assert_allclose(result.value[0][0], 0.0, atol=1e-7)


def test_alternate_returns_from_a_bad_prediction():
    """The energy log cosh x is flat far away from its minimum, so that the first prediction overshoots."""

    def step(x, _, limit=math.inf):
        assert abs(x) < 10.0  # The curvature at the first two points suggests a step by 30, but the first one was 1.
        if abs(x) > limit:
            raise NotConverged("The state cannot be found this far away.")
        return x - jnp.tanh(x), None, float(jnp.log(jnp.cosh(x))), jnp.tanh(x)

    with jax.enable_x64():
        result = solvers.alternate(step, jnp.asarray(3.0), tol=1e-12, max_steps=30).checked()
        assert np.any(np.diff(result.aux["history"]) > 1.0)
        assert_allclose(result.value[0], 0.0, atol=1e-6)
        result = solvers.alternate(partial(step, limit=4.0), jnp.asarray(3.0), tol=1e-12, max_steps=30).checked()
        assert np.any(np.isinf(result.aux["history"]))
        assert_allclose(result.value[0], 0.0, atol=1e-6)
        with pytest.raises(NotConverged):
            solvers.alternate(partial(step, limit=1.0), jnp.asarray(3.0), tol=1e-12, max_steps=30)


def test_to_host_fetches_everything_but_the_value():
    value = jnp.ones(2)
    result = SolveResult(value, jnp.asarray(0.5), jnp.asarray(3), jnp.asarray(True), jnp.asarray(-1.0), {"gap": jnp.arange(2.0)})
    host = result.to_host()
    assert host.value is value
    assert (host.residual, host.steps, host.converged, host.objective) == (0.5, 3, True, -1.0)
    assert type(host.steps) is int and type(host.converged) is bool
    assert isinstance(host.aux["gap"], np.ndarray)


def test_lowest_start_drops_a_start_that_does_not_converge():
    def solve(energy, converged):
        return lambda: SolveResult(energy, 0.0, 1, converged, energy).checked()

    best = solvers.lowest_start({"a": solve(2.0, True), "b": solve(1.0, False), "c": solve(3.0, True)})
    assert best.objective == 2.0 and list(best.aux["failed_starts"]) == ["b"]
    with pytest.raises(NotConverged):
        solvers.lowest_start({"b": solve(1.0, False)})

    raw = {
        "a": lambda: SolveResult(2.0, 0.0, 1, True, 2.0),
        "b": lambda: SolveResult(1.0, 0.5, 10, False, 1.0),
    }
    assert solvers.lowest_start(raw).objective == 1.0
    assert solvers.lowest_start(raw, prefer_converged=True).objective == 2.0
    unconv = {"b": raw["b"], "c": lambda: SolveResult(3.0, 0.5, 10, False, 3.0)}
    assert solvers.lowest_start(unconv, prefer_converged=True).objective == 1.0


def test_lowest_from_neighbors_passes_the_lower_minimum_along_a_line():
    """x⁴ − 2x² + ax: only the last tilt has a single minimum, at x < 0, and the other points learn it from there."""
    tilts = [0.1, 0.6, 1.2, 1.6]

    def solve(i, x):
        for _ in range(400):
            x -= 0.05 * (4 * x**3 - 4 * x + tilts[i])
        return SolveResult(x, 0.0, 400, True, x**4 - 2 * x**2 + tilts[i] * x)

    found = {i: solve(i, 1.0) for i in range(4)}
    assert [r.value > 0 for r in found.values()] == [True, True, True, False]
    found[1] = SolveResult(math.nan, math.nan, 400, False, math.nan)  # a failed solve loses against any number
    neighbors = lambda i: [j for j in (i - 1, i + 1) if j in found]
    best = solvers.lowest_from_neighbors(found, neighbors, solve)
    assert all(-1.3 < r.value < -0.9 for r in best.values())
    assert found[0].value > 0  # the argument is not changed

    part, waiting = found, deque(found)
    for _ in range(3):
        part = solvers.lowest_from_neighbors(part, neighbors, solve, waiting=waiting, max_points=1)
    assert waiting and part[0].value > 0  # stopped before the lower minimum reaches the first point
    part = solvers.lowest_from_neighbors(part, neighbors, solve, waiting=waiting)
    assert not waiting and [r.value for r in part.values()] == [r.value for r in best.values()]


def test_start_sensitivity_exposes_degenerate_minima():
    """E = (m₀² − 1)² + m₁² has minima at m₀ = ±1: the start picks the sign, not the energy."""

    def energy(m):
        return (m[0] ** 2 - 1) ** 2 + m[1] ** 2

    def descend(m):
        m = jax.lax.fori_loop(0, 400, lambda _, m: m - 0.1 * jax.grad(energy)(m), m)
        return {"energy": energy(m), "order": m[0]}

    with jax.enable_x64():
        start = jnp.array([1e-14, 0.5])  # on the ridge, to within the applied change
        moves = [solvers.start_sensitivity(descend, start, seed=seed) for seed in range(8)]
        assert max(move["order"] for move in moves) > 1.9
        assert max(move["energy"] for move in moves) < 1e-20
