"""Independent checks of the causal sign, weights, units and resolution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import spectra


@pytest.mark.parametrize("n_fft", [None, 32, 45])
def test_complex_trapezoid_and_area(n_fft):
    dt, eta = 0.13, 0.2
    t = np.arange(17) * dt
    C = np.array([np.exp(1.7j * t), 2.3 * np.exp(-0.2j * t)])
    omega, G = jax.jit(lambda c: spectra.retarded(c, dt, eta=eta, n_fft=n_fft))(
        jnp.asarray(C)
    )
    n = n_fft or t.size
    dw = 2 * np.pi / (n * dt)
    w = dw * (np.arange(n) - n // 2)
    assert_allclose(omega, w, atol=1e-14)
    integrand = -1j * np.exp((1j * w[:, None] - eta) * t) * C[:, None, :]
    assert_allclose(G, np.trapezoid(integrand, t), atol=1e-13)
    assert_allclose(-G.imag.sum(axis=-1) * dw / np.pi, C[:, 0], atol=1e-13)


def test_triangular_window_is_positive_for_passive_lines():
    # The triangular transform is a weighted sum of squared amplitudes from
    # an M-point train, including for lines falling between the FFT bins.
    m, dt = 51, 0.3
    energies, weights = np.array([-1.5, 0.2, 1.8]), np.array([0.3, 0.5, 0.2])
    t = np.arange(m + 1) * dt
    C = weights @ np.exp(-1j * np.outer(energies, t))
    w, G = spectra.retarded(jnp.asarray(C * (1 - t / t[-1])), dt, n_fft=128)
    detuning = np.asarray(w) - energies[:, None]
    train = np.exp(1j * detuning[..., None] * t[:-1]).sum(axis=-1)
    assert_allclose(-G.imag, dt / (2 * m) * (weights @ abs(train) ** 2), atol=1e-13)


def test_single_line_width_and_observation_time():
    # Hold the observation time fixed when padding. The undamped peak has
    # height T/π, with first zero at π/T, not at the first padded bin.
    dt, T = 0.01, 20.0
    t = jnp.arange(2001) * dt
    E = -10 * np.pi / T
    C = jnp.exp(-1j * E * t)
    omega, G = spectra.retarded(C, dt, n_fft=8000)
    i = int(jnp.argmax(-G.imag))
    assert_allclose(omega[i], E)
    assert_allclose(-G.imag[i : i + 3 : 2], [T, 0], atol=1e-13)
    # Exponential damping gives HWHM eta at infinite T. At finite T keep
    # the complex endpoint correction; quadrature error here is O(dt²).
    eta = 2 * np.pi / T
    _, damped = spectra.retarded(C, dt, eta=eta, n_fft=8000)
    z = np.asarray(omega[i - 8 : i + 9]) - E + 1j * eta
    exact = -np.expm1(1j * z * T) / z
    assert_allclose(damped[i - 8 : i + 9], exact, rtol=0, atol=6e-6)
    assert_allclose(damped.imag[i + 4] / damped.imag[i], 0.5, atol=1e-6)


@pytest.mark.parametrize(
    "m,dt,eta,n_fft",
    [(1, 1, 0, 4), (5, 1, 0, 4), (4, 0, 0, 4), (4, 1, -1, 4), (4, 1, np.nan, 4)],
)
def test_invalid_grid(m, dt, eta, n_fft):
    with pytest.raises(ValueError):
        spectra.retarded(jnp.ones(m), dt, eta=eta, n_fft=n_fft)


def test_coherent_ket_agrees_with_unsqueezed_gaussian():
    """A complex displacement and its phase follow a passive two-mode rotation."""
    from gaussianx import driver, operator, vqs

    K = jnp.array([[1.0, 0.4], [0.4, 1.0]])
    H = operator.Harmonic(
        jnp.kron(jnp.eye(2), K),
        linear=jnp.array([0.13, -0.05, 0.2, 0.11]),
        constant=0.75,
    )
    d = jnp.array([0.2, -0.7, 0.1, 0.4])
    coherent = vqs.BosonKet(vqs.Coherent(d), 0.2)
    gaussian = vqs.BosonKet(vqs.BosonGaussian(d, jnp.eye(4)), 0.2)

    def observed(y, H, start):
        return y.phase, start.overlap(y)

    a, x = driver.RealTime(H, coherent, 0.01).trajectory(150, observed, stride=5)
    b, y = driver.RealTime(H, gaussian, 0.01).trajectory(150, observed, stride=5)
    assert_allclose(x, y, atol=2e-13, rtol=0.0)
    assert_allclose(a.overlap(b), 1, atol=2e-13)
    assert_allclose(a.state.Delta_R, b.state.Delta_R, atol=2e-13)
    assert sum(np.size(x) for x in jax.tree.leaves(a)) == 5


def test_gram_and_lag_spectra_of_exact_lines():
    # Three orthogonal eigenvectors: the Gram matrix is the lag matrix and
    # both give weights times an M-point pulse train, also between FFT bins.
    m, dt, n_fft = 24, 0.3, 128
    energies, weights = np.array([-1.5, 0.2, 1.8]), np.array([0.3, 0.5, 0.2])
    t = np.arange(m) * dt
    kets = np.sqrt(weights) * np.exp(-1j * np.outer(t, energies))
    gram = kets.conj() @ kets.T
    lag = spectra.lag_matrix(jnp.asarray(gram[0]))
    assert_allclose(lag, gram, atol=1e-14)
    w, A = jax.jit(lambda g: spectra.fejer(g, dt, n_fft=n_fft))(jnp.asarray(gram))
    train = np.exp(1j * (np.asarray(w) - energies[:, None])[..., None] * t).sum(-1)
    assert_allclose(A, dt / (2 * np.pi * m) * (weights @ abs(train) ** 2), atol=1e-13)
    assert_allclose(A.sum() * 2 * np.pi / (n_fft * dt), 1, atol=1e-13)
    assert A.min() > -1e-15


def test_lag_matrix_detects_returns_without_a_positive_measure():
    # |C(dt)| ≤ 1 but C(2dt) is incompatible with C(dt): cos θ = 0.9 forces
    # Re C(2dt) ≥ 2·0.81 − 1. The Gram spectrum of any kets stays positive.
    C = jnp.array([1.0, 0.9, 0.2])
    assert np.linalg.eigvalsh(spectra.lag_matrix(C))[0] < -0.05
    assert spectra.fejer(spectra.lag_matrix(C), 0.5, n_fft=64)[1].min() < -0.005
    kets = np.linalg.qr(np.random.default_rng(0).normal(size=(5, 3)))[0].T
    assert spectra.fejer(jnp.asarray(kets @ kets.T), 0.5, n_fft=64)[1].min() > -1e-15


def test_absorption_spectrum():
    """`spectra.absorption` on FFT, uniform and non-uniform grids."""
    with jax.enable_x64():
        dt, eta = 0.08, 0.15
        t_u = np.arange(33, dtype=np.float64) * dt
        S_u = 0.6 * np.exp(-1j * 1.1 * t_u) + 0.4 * np.exp(1j * 0.7 * t_u)
        S_j = jnp.asarray(S_u)
        t_j = jnp.asarray(t_u)

        # 1. Default FFT grid matches -Im(G^R) / pi and -Im(G^R)
        om_fft, A_pi = spectra.absorption(S_j, dt, eta=eta, n_fft=64, pi_norm=True)
        om_ret, G_ret = spectra.retarded(S_j, dt, eta=eta, n_fft=64)
        assert_allclose(om_fft, om_ret, atol=1e-15)
        assert_allclose(A_pi, -G_ret.imag / np.pi, atol=1e-14)
        om_t, A_t = spectra.absorption(S_j, t_j, eta=eta, n_fft=64, pi_norm=False)
        assert_allclose(om_t, om_ret, atol=1e-15)
        assert_allclose(A_t, -G_ret.imag, atol=1e-14)

        # 2. Custom omega_grid under jax.jit on both uniform and non-uniform time grids
        om_custom = jnp.linspace(-2.5, 2.5, 41)
        _, A_cust = jax.jit(lambda s, om: spectra.absorption(s, dt, eta=eta, omega_grid=om, pi_norm=True))(
            S_j, om_custom
        )
        ref_u = np.real(
            np.trapezoid(np.exp((1j * np.asarray(om_custom)[:, None] - eta) * t_u[None, :]) * S_u[None, :], t_u, axis=1)
        ) / np.pi
        assert_allclose(A_cust, ref_u, atol=1e-13)

        t_nu = np.cumsum(np.concatenate(([0.0], np.linspace(0.05, 0.14, 24))))
        S_nu = 0.7 * np.exp(-1j * 0.9 * t_nu) + 0.3 * np.exp(-1j * (-1.3) * t_nu)
        _, A_nu = jax.jit(
            lambda s, tg, om: spectra.absorption(s, tg, eta=eta, omega_grid=om, pi_norm=False)
        )(jnp.asarray(S_nu), jnp.asarray(t_nu), om_custom)
        ref_nu = np.real(
            np.trapezoid(
                np.exp((1j * np.asarray(om_custom)[:, None] - eta) * t_nu[None, :]) * S_nu[None, :],
                t_nu,
                axis=1,
            )
        )
        assert_allclose(A_nu, ref_nu, atol=1e-13)


def test_hann_amplitude_peak_and_first_downward_zero():
    with jax.enable_x64():
        dt, m = 0.1, 256
        t = dt * jnp.arange(m)
        omega, amp = spectra.hann_amplitude(3.0 + jnp.cos(1.7 * t), dt, n_fft=4096)
        assert abs(float(omega[jnp.argmax(amp)]) - 1.7) < 0.02
        # The mean is removed, so a constant has no spectrum.
        assert_allclose(spectra.hann_amplitude(jnp.full(m, 3.0), dt)[1], 0.0, atol=1e-12)
    # Upward crossings are skipped; the zero is interpolated linearly.
    assert spectra.first_downward_zero([0.0, 1.0, 2.0, 3.0], [-1.0, 1.0, -1.0, 3.0]) == 1.5
    assert np.isnan(spectra.first_downward_zero([0.0, 1.0], [-1.0, 1.0]))


@pytest.mark.parametrize(
    "order, degree, exact",
    [(1, 1, slice(1, -1)), (3, 1, slice(None)), (3, 2, slice(1, -1)), (3, 3, slice(3, -3))],
)
def test_sorensen_filter_separates_smooth_and_alternating_parts(order, degree, exact):
    """The interpolation between sites of equal parity is exact for polynomials, of lower degree near the ends."""
    r = np.arange(12.0)
    smooth, amplitude = (r / 5 - 1) ** degree + r / 7, (0.9 - r / 9) ** degree - 0.3
    alternating = (-1) ** r * amplitude
    for kind, part in (("uniform", smooth), ("staggered", alternating)):
        filtered = spectra.sorensen_filter(smooth + alternating, kind=kind, order=order)
        assert_allclose(filtered[exact], part[exact], atol=1e-14)
