"""Independent checks of the positive spectral measure and both tail ratios."""

import jax
import numpy as np
import pytest

from gaussianx.models.ising_filter import quasiparticle_modes
from gaussianx.observable.tilted_filter import cosine_trace


def _dispersion(n, g, h):
    cosine = np.cos(2 * np.pi * np.arange(n) / n)
    gap = np.sqrt(g**2 + h**2 + 2 * h * g * cosine)
    return gap, (h + g * cosine) / gap


def _signed_sums(values):
    sums = np.zeros(1)
    for value in values:
        sums = np.concatenate((sums - value / 2, sums + value / 2))
    return sums


@pytest.mark.parametrize("g,h", [(1, 2), (2, 1)])
def test_positive_spectral_sum_20(g, h):
    # All 2**20 eigenstates, no Fourier series or parity projection.
    gap, direction = _dispersion(20, g, h)
    levels = _signed_sums(gap)
    occupations = 0.5 + _signed_sums(direction) / 20
    energies = [-30, -28.25, -25, -20.5, -12, 0]
    with jax.enable_x64():
        modes = quasiparticle_modes(20, g, h)
    for delta, power in [(1, 400), (4, 26)]:
        m, mass = cosine_trace(*modes, energies, delta)
        for i, energy in enumerate(energies):
            angle = (levels - energy) / 20
            weights = np.cos(angle) ** power
            np.testing.assert_allclose(mass[i], weights.mean(), rtol=5e-13)
            expected = (weights * occupations).sum() / weights.sum()
            np.testing.assert_allclose(m[i], expected, atol=2e-14, rtol=0)
            if energy == -30 and delta == 4:
                alias = weights[angle > np.pi / 2].sum() / weights.sum()
                np.testing.assert_allclose(alias, 0.04643327359665349, rtol=1e-12)


def _tilted_fft(g, h, power, beta):
    # Independent quadrature for N=100, E=-110. Sample the central lobe of
    # exp(beta*x) cos(x/N)^M on a padded interval covering x=H-E. Contract
    # against the characteristic function of the Gibbs-tilted signs, so
    # large terms do not have to cancel. The replica weighs <2e-158.
    gap, direction = _dispersion(100, g, h)
    x = np.arange(-1024, 1024) / 4
    kernel = np.zeros_like(x)
    inside = abs(x) < 50 * np.pi
    y = x[inside]
    logcos = np.log1p(-2 * np.sin(y / 200) ** 2)
    kernel[inside] = np.exp(beta * y + power * logcos)
    coefficients = np.fft.fft(np.fft.ifftshift(kernel)) / len(x)
    t = 2 * np.pi * np.fft.fftfreq(len(x), d=0.25)
    z = (1j * t[:, None] - beta) * gap / 2
    terms = coefficients * np.exp((1j * t - beta) * 110) * np.cosh(z).prod(axis=1)
    observable = 0.5 + (direction * np.tanh(z)).mean(axis=1) / 2
    mass = terms.real.sum()
    return (observable * terms).real.sum() / mass, mass


@pytest.mark.parametrize("g,h", [(1, 2), (2, 1)])
@pytest.mark.parametrize("delta,power,beta", [(1, 10000, 4), (4, 626, 1.2)])
def test_tail_100(g, h, delta, power, beta):
    with jax.enable_x64():
        modes = quasiparticle_modes(100, g, h)
    m, mass = cosine_trace(*modes, [-110, 0, 110], delta)
    expected, trace = _tilted_fft(g, h, power, beta)
    np.testing.assert_allclose(mass[[0, 2]], trace, rtol=5e-12)
    np.testing.assert_allclose(m, [expected, 0.5, 1 - expected], atol=2e-13, rtol=0)


def test_precision_and_period():
    with jax.enable_x64():
        modes = quasiparticle_modes(20, 1, 2)
    with pytest.raises(ArithmeticError, match="increase digits"):
        cosine_trace(*modes, -30, 1, digits=32)
    m, mass = cosine_trace(*modes, [-30, -30 + 20 * np.pi], 1)
    np.testing.assert_allclose(m[1], m[0], rtol=1e-13)
    np.testing.assert_allclose(mass[1], mass[0], rtol=1e-13)


@pytest.mark.parametrize("target", [{"energy": -3.0}, {"beta": 1.5}])
def test_spectral_importance_against_full_grid(target):
    from gaussianx.observable.mcmc import importance_statistics
    from gaussianx.observable.tilted_filter import spectral_draws

    gap, direction = _dispersion(6, 0.3, 0.8)
    levels = _signed_sums(gap)
    occupation = 0.5 + _signed_sums(direction) / 6
    grid = (
        np.arange(-6, 6.25, 0.5) if "beta" in target else np.array([target["energy"]])
    )
    weights = np.cos((levels[:, None] - grid) / 6) ** 36 @ np.exp(
        -target.get("beta", 0) * grid
    )
    exact = (occupation @ weights) / weights.sum()
    v, lw = spectral_draws(
        gap, direction, np.random.default_rng(128), 60000, delta=1, **target
    )
    result = importance_statistics(v, lw)
    assert result["ess"] > 10000
    assert abs(result["mean"] - exact) < 5 * result["mcse"]
