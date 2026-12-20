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


@pytest.mark.parametrize("integrator", ["rk4", "midpoint", "gl4"])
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
        tol = 5e-5 if integrator == "midpoint" else 1e-9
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
