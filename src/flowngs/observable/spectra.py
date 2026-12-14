"""Causal observables from uniformly sampled, phase-resolved correlations."""

from math import isfinite

import jax.numpy as jnp
from jax import Array


def retarded(
    correlation: Array, dt: float, *, eta: float = 0.0, n_fft: int | None = None
) -> tuple[Array, Array]:
    """Return angular frequencies and the complex retarded Green function.

    Input (..., M) is C(0), C(dt), ..., C(T), *without* the -i step
    function. Use the trapezoid rule for -i ∫₀ᵀ dt exp[(iω-η)t] C(t).
    Frequencies ascend over one Nyquist interval. For particle addition,
    A = -G.imag / π; its periodic grid sum times Δω equals Re C(0).
    No normalization, positivity correction or extrapolation is applied.

    Keep dt (sample spacing), eta (inverse time) and n_fft static under jit.
    n_fft defaults to M. Padding samples the same finite-time integral more
    densely; it does not improve the physical resolution.
    """
    if not isfinite(dt) or dt <= 0 or not isfinite(eta) or eta < 0:
        raise ValueError("Require finite dt > 0 and eta >= 0.")
    if correlation.ndim < 1 or correlation.shape[-1] < 2:
        raise ValueError("Need at least two time samples, including t=0.")
    m = correlation.shape[-1]
    if n_fft is None:
        n_fft = m
    if n_fft < m:
        raise ValueError("n_fft cannot truncate the observation interval.")

    t = dt * jnp.arange(m)
    weights = jnp.exp(-eta * t).at[0].multiply(0.5).at[-1].multiply(0.5)
    # Unscaled positive-exponent sum, padding *after* weighting both ends.
    integral = jnp.fft.ifft(correlation * weights, n=n_fft, norm="forward")
    omega = 2 * jnp.pi * jnp.fft.fftfreq(n_fft, d=dt)
    return jnp.fft.fftshift(omega), -1j * dt * jnp.fft.fftshift(integral, axes=-1)
