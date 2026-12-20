import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, dynamics, minimizers, operator, vqs


@pytest.fixture(params=[driver.RealTime, driver.ImaginaryTime])
def evolution(request):
    return request.param


def _trajectory(evolution, H, initial):
    solver = evolution(H, initial, dt=0.01)
    energy = initial.expect(H)
    for steps in (5, 20):
        state = solver.run(steps)
        if evolution is driver.RealTime:
            assert_allclose(state.expect(H), energy, atol=1e-10, rtol=0)
        else:
            assert state.expect(H) < energy
            energy = state.expect(H)
        yield steps * solver.dt, state


def test_harmonic_trajectory(evolution):
    omega = 1.3
    H = operator.Harmonic(omega * jnp.eye(2))
    initial = vqs.BosonGaussian(jnp.array([1.0, 0.0]), jnp.eye(2))

    for t, state in _trajectory(evolution, H, initial):
        if evolution is driver.RealTime:
            expected = [np.cos(omega * t), -np.sin(omega * t)]
        else:
            expected = [np.exp(-omega * t), 0.0]
        assert_allclose(state.Delta_R, expected, atol=1e-10, rtol=0)
        assert_allclose(state.Gamma_b, np.eye(2), atol=1e-12)


def test_quadratic_trajectory(evolution):
    # One occupied orbital, initially an equal superposition of the two modes.
    energies = np.array([-0.5, 0.5])
    H = operator.QuadraticFermion(jnp.diag(np.concatenate([energies, -energies])))
    rho = jnp.full((2, 2), 0.5)
    zero = jnp.zeros_like(rho)
    initial = vqs.FermionGaussian(jnp.block([[jnp.eye(2) - rho, zero], [zero, rho]]))

    for t, state in _trajectory(evolution, H, initial):
        time = 1j * t if evolution is driver.RealTime else t
        orbital = np.exp(-time * energies)
        orbital /= np.linalg.norm(orbital)
        projector = np.outer(orbital, orbital.conj())
        expected = np.block([[np.eye(2) - projector, zero], [zero, projector.T]])
        assert_allclose(state.Gamma_f, expected, atol=1e-10, rtol=0)


def test_spin_boson_trajectory(evolution):
    H = operator.SpinBoson(jnp.array([1.0]), jnp.array([0.4]), Delta=0.6)
    initial = vqs.BosonGaussian.vacuum(1)

    for _, state in _trajectory(evolution, H, initial):
        assert state.is_pure()
        # The force drives p in real time and x in imaginary time. Nonzero
        # tunnelling also deforms the parity-frame vacuum covariance.
        component = 1 if evolution is driver.RealTime else 0
        assert state.Delta_R[component] > 0
        assert not np.allclose(state.Gamma_b, np.eye(2), rtol=0, atol=1e-9)


@pytest.mark.parametrize("T", [0.6, 1.2])
def test_harmonic_thermal_endpoint(T):
    omega = 1.3
    H = operator.Harmonic(omega * jnp.eye(2))
    initial = vqs.BosonGaussian(jnp.zeros(2), 2 * jnp.eye(2))
    state = driver.FreeEnergy(H, initial, dt=0.1, T=T).run(240)

    variance = 1 / np.tanh(omega / (2 * T))
    assert_allclose(state.Gamma_b, variance * np.eye(2), atol=1e-9, rtol=0)


@pytest.mark.parametrize("T", [0.6, 1.2])
def test_quadratic_thermal_endpoint(T):
    epsilon = 0.8
    H = operator.QuadraticFermion(jnp.diag(jnp.array([epsilon, -epsilon])))
    initial = vqs.FermionGaussian(0.5 * jnp.eye(2))
    state = driver.FreeEnergy(H, initial, dt=0.1, T=T).run(240)

    occupation = 1 / (np.exp(epsilon / T) + 1)
    expected = np.diag([1 - occupation, occupation])
    assert_allclose(state.Gamma_f, expected, atol=1e-9, rtol=0)


def test_oscillator_scalar_phase():
    vacuum = vqs.BosonGaussian.vacuum(1)
    ket = vqs.BosonKet(vacuum)
    for constant, sign in ((0.0, -1.0), (-0.5, 1.0)):
        H = operator.Harmonic(jnp.eye(2), constant=constant)
        out = driver.RealTime(H, ket, dt=np.pi / 20).run(40)
        assert_allclose(out.state.Gamma_b, vacuum.Gamma_b, atol=1.0e-13)
        assert_allclose(ket.overlap(out), sign, atol=1.0e-13)


def test_imaginary_time_flow_minimum():
    H = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])))
    initial = vqs.BosonGaussian.vacuum(1)
    point = minimizers.minimize(H, initial, "flow", dt=0.02, tol=1.0e-9, max_steps=1000).checked()
    assert point.residual <= 1.0e-9
    assert_allclose(point.value.expect(H), np.sqrt(2) / 2, atol=1.0e-9, rtol=0.0)
    mixed = vqs.BosonGaussian(jnp.zeros(2), 2 * jnp.eye(2))
    point = minimizers.minimize(H, mixed, "flow", T=0.8, dt=0.02, tol=1.0e-9, max_steps=1000).checked()
    assert_allclose(
        point.value.expect(H),
        np.sqrt(2) / 2 / np.tanh(np.sqrt(2) / 1.6),
        atol=1.0e-9,
        rtol=0.0,
    )


def test_trajectory_records_only_observables():
    state = vqs.BosonGaussian(jnp.array([0.5, 0.1]), jnp.eye(2))
    flow = driver.RealTime(operator.Harmonic(jnp.eye(2)), state, 0.01)
    last, obs = flow.trajectory(
        60,
        lambda y, H, y0: {"x": y.Delta_R[0], "diff": y.expect(H) - y0.expect(H)},
        stride=6,
    )
    assert obs["x"].shape == (11,)
    assert_allclose(last.Delta_R, flow.run(60).Delta_R, atol=1e-14)
    assert_allclose(obs["diff"], 0, atol=1e-10)
    t = np.arange(11) * 0.06
    assert_allclose(obs["x"], 0.5 * np.cos(t) + 0.1 * np.sin(t), atol=1e-10)
    with pytest.raises(ValueError, match="stride"):
        flow.trajectory(10, lambda y, _, __: y.Delta_R, stride=3)


@pytest.mark.parametrize("integrator", ["heun", "rk4", "midpoint", "gl4"])
def test_non_autonomous_realtime_driven_oscillator(integrator):
    """driver.RealTime(H_of_t, state0, dt=...) matches exact analytical driven harmonic oscillator."""
    with jax.enable_x64():
        omega = 1.5
        drive_amp = 0.7
        drive_freq = 0.9
        h_b = jnp.diag(jnp.array([omega, omega]))

        def H_of_t(t):
            # H(t) = (omega/4)(x^2 + p^2) + f(t) x  =>  dx/dt = omega p, dp/dt = -omega x - 2 f(t).
            return operator.Harmonic(h_b, jnp.array([drive_amp * jnp.cos(drive_freq * t), 0.0]))

        c0 = vqs.Coherent(jnp.array([0.5, -0.3]))
        dt = 0.01
        n_steps = 100
        T_end = dt * n_steps

        # Exact closed-form analytical solution for dx/dt = w p, dp/dt = -w x - 2 A cos(nu t):
        # z(t) = x(t) + i p(t) obeys dz/dt = -i w z - 2 i A cos(nu t).
        # Particular solution: x_p = C cos(nu t), p_p = D sin(nu t) with
        #   -nu C = w D, nu D = -w C - 2 A => (w^2 - nu^2) C = -2 A w => C = -2 A w / (w^2 - nu^2),
        #   D = (2 A nu) / (w^2 - nu^2).
        denom = omega**2 - drive_freq**2
        C_p = -2.0 * drive_amp * omega / denom
        D_p = 2.0 * drive_amp * drive_freq / denom
        x_hom0 = float(c0.Delta_R[0]) - C_p
        p_hom0 = float(c0.Delta_R[1])

        def exact_xp(t):
            xh = x_hom0 * np.cos(omega * t) + p_hom0 * np.sin(omega * t)
            ph = -x_hom0 * np.sin(omega * t) + p_hom0 * np.cos(omega * t)
            return np.array([xh + C_p * np.cos(drive_freq * t), ph + D_p * np.sin(drive_freq * t)])

        drv = driver.RealTime(H_of_t, c0, dt=dt, integrator=integrator)
        end = drv.run(n_steps)
        tol = {"heun": 1e-4, "midpoint": 5e-5}.get(integrator, 1e-9)
        assert_allclose(end.Delta_R, exact_xp(T_end), atol=tol)

        # Trajectory with 3-arg observe(state, H_t, initial) AND 4-arg observe(state, t, H_t, initial).
        end3, energies3 = drv.trajectory(n_steps, lambda s, Ht, _: s.expect(Ht), stride=20)
        end4, (ts4, xs4) = drv.trajectory(n_steps, lambda s, t, Ht, _: (t, s.Delta_R), stride=20)
        assert_allclose(end3.Delta_R, end.Delta_R, atol=1e-14)
        assert_allclose(end4.Delta_R, end.Delta_R, atol=1e-14)
        assert energies3.shape == (6,)
        assert_allclose(ts4, np.linspace(0.0, T_end, 6), atol=1e-14)
        for k, tk in enumerate(np.asarray(ts4)):
            assert_allclose(xs4[k], exact_xp(float(tk)), atol=tol)


def test_recorder_samples_custom_steps_at_irregular_times():
    """A linear chirp is sampled on an irregular grid, and per-step increments accumulate in order."""
    with jax.enable_x64():
        times = np.array([0.5, 0.5, 0.6, 1.7, 1.9])
        xs, counts = dynamics.substeps(times, 0.02)
        assert np.all(xs[1] <= 0.02) and counts[0] == 0 and counts[2] >= 55
        last, (t, y) = dynamics.record_steps(
            lambda s, x: (x[0] + x[1], dynamics.rk4_step_t(lambda y, t: -1j * t * y, s[1], *x)),
            (0.5, jnp.exp(-0.125j)),
            xs,
            lambda s: s,
            counts=counts,
        )
        assert_allclose(t, times, atol=1e-14)
        assert_allclose(y, np.exp(-0.5j * times**2), atol=1e-8)
        assert_allclose(last[1], y[-1])

        noise = jax.random.normal(jax.random.key(0), (4, 3))
        _, walk = dynamics.record_steps(lambda w, dw: w + dw, jnp.zeros(()), noise, lambda w: w)
        assert_allclose(walk[1:], jnp.cumsum(noise.ravel())[2::3], atol=1e-14)

        # Steps after the last sample enter the final state only; scanned RK4 stages match unrolled ones.
        xs, tail = dynamics.strided(10, 4)
        last, sums = dynamics.record_steps(lambda w, i: w + i, 0, xs, lambda w: w, tail=tail)
        assert sums.tolist() == [0, 6, 28] and int(last) == 45
        f = lambda y, t: jnp.tanh(y) * jnp.cos(t)  # noqa: E731
        y0 = jnp.linspace(-1.0, 1.0, 5)
        assert_allclose(
            dynamics.rk4_step_t(f, y0, 0.3, 0.1, scan_stages=True), dynamics.rk4_step_t(f, y0, 0.3, 0.1), rtol=1e-15
        )


def test_heun_stepper_order_and_consistency():
    """`dynamics.heun_step_t` / `heun_step` is registered in `STEPPERS` and converges at order 2."""
    with jax.enable_x64():
        assert dynamics.stepper("heun") is dynamics.heun_step_t

        def rhs(y, t):
            return -1j * (1.0 + 0.4 * jnp.cos(t)) * y

        y0 = jnp.array(1.0 + 0.0j)
        k1 = rhs(y0, 0.25)
        assert_allclose(
            dynamics.heun_step_t(rhs, y0, 0.25, 0.05, k1=k1),
            dynamics.heun_step_t(rhs, y0, 0.25, 0.05),
            atol=1e-15,
        )
        # Autonomous wrapper matches explicit non-autonomous step.
        rhs_auto = lambda y: -0.7j * y  # noqa: E731
        assert_allclose(
            dynamics.heun_step(rhs_auto, y0, 0.05),
            dynamics.heun_step_t(lambda y, _t: rhs_auto(y), y0, 0.0, 0.05),
            atol=1e-15,
        )

        # Verify O(dt^2) global convergence against exact exp(-i (t + 0.4 sin t)).
        T = 2.0
        exact = np.exp(-1j * (T + 0.4 * np.sin(T)))
        errs = []
        for dt in (0.1, 0.05):
            n = int(round(T / dt))
            xs, _ = dynamics.strided(n, n)
            last, _ = dynamics.record_steps(
                lambda y, i, _dt=dt: dynamics.heun_step_t(rhs, y, i * _dt, _dt), y0, xs, lambda y: y
            )
            errs.append(float(jnp.abs(last - exact)))
        order = np.log2(errs[0] / errs[1])
        assert abs(order - 2.0) < 0.05


def test_yoshida4_weights_and_model_splitting():
    """`dynamics.yoshida4_weights` satisfies the 4th-order order conditions and drives impurity & Fermi-polaron splitting."""
    from gaussianx.models import fermi_polaron as fp, impurity

    with jax.enable_x64():
        w1, w0, w2 = dynamics.yoshida4_weights()
        assert w1 == w2
        assert_allclose(2.0 * w1 + w0, 1.0, atol=1e-15, rtol=0.0)
        assert_allclose(2.0 * w1**3 + w0**3, 0.0, atol=1e-15, rtol=0.0)

        # Scaling with float and traced JAX scalar dt.
        dt = 0.07
        a, b, c = dynamics.yoshida4_weights(dt)
        assert a == c
        assert_allclose(a + b + c, dt, atol=1e-15, rtol=0.0)
        assert_allclose(2.0 * a**3 + b**3, 0.0, atol=1e-15, rtol=0.0)
        a_j, b_j, c_j = jax.jit(dynamics.yoshida4_weights)(jnp.asarray(dt))
        assert_allclose([float(a_j), float(b_j), float(c_j)], [a, b, c], atol=1e-15, rtol=0.0)

        # Order-4 convergence composing a non-commuting 2nd-order Strang split exp(-i h A/2) exp(-i h B) exp(-i h A/2).
        A = jnp.array([[0.7, 0.0], [0.0, -0.7]], dtype=jnp.complex128)
        B = jnp.array([[0.0, 0.9], [0.9, 0.0]], dtype=jnp.complex128)

        def strang2(h):
            ea = jax.scipy.linalg.expm(-0.5j * h * A)
            eb = jax.scipy.linalg.expm(-1j * h * B)
            return ea @ eb @ ea

        errs = []
        for h in (0.2, 0.1):
            u_exact = jax.scipy.linalg.expm(-1j * h * (A + B))
            h1, h0, h2 = dynamics.yoshida4_weights(h)
            u_y4 = strang2(h2) @ strang2(h0) @ strang2(h1)
            errs.append(float(jnp.linalg.norm(u_y4 - u_exact)))
        # Single-step local error is O(h^5) -> ratio ~ 2^5 = 32.
        assert abs(np.log2(errs[0] / errs[1]) - 5.0) < 0.05

        # Impurity rotating_step matches explicit 3-stage Yoshida composition to machine roundoff.
        k, g = impurity.ohmic(8, alpha=0.25, omega_c=1.0)
        st0 = (jnp.linspace(-0.2, 0.2, 16), jnp.eye(16))
        st_lib = impurity.rotating_step(st0, k, g, 0.4, 0.3, dt)
        # Reference: three symmetric Strang substeps (tunnel h/2, shift h, tunnel h/2) with w1*dt, w0*dt, w1*dt.
        shift = lambda tv: jnp.concatenate((g / k * jnp.cos(tv * k), g / k * jnp.sin(tv * k)))  # noqa: E731
        st_ref, t_cur = st0, 0.3
        for sub_h in (w1 * dt, w0 * dt, w1 * dt):
            st_ref = impurity._tunnel(st_ref, 0.4, 0.5 * sub_h)
            st_ref = (st_ref[0] + (shift(t_cur + sub_h) - shift(t_cur)), st_ref[1])
            st_ref = impurity._tunnel(st_ref, 0.4, 0.5 * sub_h)
            t_cur += sub_h
        assert_allclose(st_lib[0], st_ref[0], atol=1e-14, rtol=1e-14)
        assert_allclose(st_lib[1], st_ref[1], atol=1e-14, rtol=1e-14)

        # Fermi-polaron 1D order=4 matches three sequential order=2 Yoshida substeps to machine roundoff.
        H1d = fp.FermiPolaron1D.ring(N=3, gamma=4.0, M=1.2, lam_mult=2.0, Q=0.7)
        X0 = H1d.fermi_sea_orbitals()
        dt_fp = 0.01 * H1d.t_F
        r4 = fp.evolve_1d_ramsey(H1d, X0, dt_fp, n_steps=1, order=4, n_fp=8)
        X_ref = X0
        for sub_h in (w1 * dt_fp, w0 * dt_fp, w1 * dt_fp):
            X_ref = fp.evolve_1d_ramsey(H1d, X_ref, sub_h, n_steps=1, order=2, n_fp=8).X_final
        assert_allclose(r4.X_final, X_ref, atol=1e-14, rtol=1e-14)


def test_evolve_until_stationary():
    """`dynamics.evolve_until_stationary` relaxes a host propagator until observables settle or caps cleanly."""
    from gaussianx.results import NotConverged

    # Exact relaxation y(t) = y_ss + (y0 - y_ss) * exp(-gamma * t)
    y_ss = np.array([1.25, -0.35])
    gamma = 1.0

    def advance(state, dt):
        return y_ss + (state - y_ss) * np.exp(-gamma * dt)

    res = dynamics.evolve_until_stationary(
        advance, np.array([0.0, 0.0]), lambda s: s, t_init=2.0, step_dt=1.0, tol=1e-5, max_time=30.0
    ).checked()
    state, obs = res.value
    assert res.converged
    assert res.residual < 1e-5
    assert_allclose(state, obs, atol=0.0)
    assert_allclose(obs, y_ss, atol=2e-5)
    assert res.aux["time"] == 2.0 + res.steps

    # Capped run with a short final truncated step (max_time - t_init = 2.5 with step_dt = 1.0):
    # scaling the final partial-interval change by step_dt / dt prevents false convergence.
    slow = dynamics.evolve_until_stationary(
        lambda s, dt: y_ss + (s - y_ss) * np.exp(-0.05 * dt),
        np.array([0.0, 0.0]),
        lambda s: s,
        t_init=1.0,
        step_dt=1.0,
        tol=0.05,
        max_time=3.5,
    )
    assert not slow.converged
    assert slow.steps == 3
    assert_allclose(slow.aux["time"], 3.5, atol=1e-14)
    with pytest.raises(NotConverged):
        slow.checked()

    # Non-finite leaf in a multi-leaf observable PyTree must propagate NaN and never report convergence.
    nan_res = dynamics.evolve_until_stationary(
        lambda s, dt: s,
        0.0,
        lambda s: (0.0, np.nan),
        step_dt=1.0,
        tol=1e-3,
        max_time=2.0,
    )
    assert not nan_res.converged
    assert np.isnan(nan_res.residual)
    with pytest.raises(NotConverged):
        nan_res.checked()

    for kwargs in (
        {"step_dt": 0.0},
        {"t_init": -1.0},
        {"t_init": 5.0, "max_time": 5.0},
        {"tol": 0.0},
    ):
        with pytest.raises(ValueError):
            dynamics.evolve_until_stationary(advance, np.zeros(2), lambda s: s, **kwargs)
