"""Causal observables from uniformly sampled, phase-resolved correlations."""

from math import isfinite

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import toeplitz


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


def lag_matrix(correlation: Array) -> Array:
    """Hermitian Toeplitz matrix L[i, j] = C(t_j − t_i) with C(−t) = C(t)*.

    This is the Gram matrix ⟨ψ(t_i)|ψ(t_j)⟩ that the returns to the initial
    state alone would imply for one time-independent Hamiltonian. A negative
    eigenvalue shows, before any window or Fourier transform, that no
    nonnegative spectral measure reproduces the sampled returns.
    """
    return toeplitz(correlation.conj(), correlation)


def fejer(matrix: Array, dt: float, *, n_fft: int | None = None) -> tuple[Array, Array]:
    """Return angular frequencies and (dt/2πM) Σᵢⱼ exp[iω(t_j − t_i)] matrix[i, j].

    For an actual Gram matrix of M uniformly spaced kets this is
    ‖Σⱼ exp(iω t_j)|ψ(t_j)⟩‖² dt/(2πM): nonnegative, with periodic grid sum
    times Δω equal to the mean diagonal. Exact dynamics gives the spectral
    measure convolved with the Fejér kernel, which is also what `lag_matrix`
    of the returns gives (a triangular window). For projected dynamics the
    two differ; only the latter is the injection definition.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Require finite dt > 0.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square two-time matrix.")
    m = matrix.shape[0]
    n_fft = 2 * m - 1 if n_fft is None else n_fft
    if n_fft < 2 * m - 1:
        raise ValueError("n_fft cannot alias the 2M−1 lags.")
    i, j = jnp.indices((m, m))
    # Sum each diagonal into its lag, negative lags wrapped for the transform.
    lags = jnp.zeros(n_fft, matrix.dtype).at[(j - i) % n_fft].add(matrix)
    values = jnp.fft.ifft(lags, norm="forward").real * dt / (2 * jnp.pi * m)
    omega = 2 * jnp.pi * jnp.fft.fftfreq(n_fft, d=dt)
    return jnp.fft.fftshift(omega), jnp.fft.fftshift(values)
