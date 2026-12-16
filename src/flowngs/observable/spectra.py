"""Causal observables from uniformly sampled, phase-resolved correlations."""

from math import isfinite

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import toeplitz


def retarded(
    correlation: Array, dt: float, *, eta: float = 0.0, n_fft: int | None = None
) -> tuple[Array, Array]:
    r"""Return angular frequencies and the complex retarded Green function.

    Input of shape `(..., M)` holds $C(0), C(\Delta t), \dots, C(T)$, *without*
    the $-i$ step-function prefactor. Applies the trapezoid rule to

    $$
    G^R(\omega) = -i \int_0^T \mathrm{d}t\, \exp\bigl[(i\omega - \eta) t\bigr]\, C(t).
    $$

    Frequencies ascend over one Nyquist interval. For particle addition,
    $A(\omega) = -\operatorname{Im} G^R(\omega) / \pi$; its periodic grid sum
    times $\Delta\omega$ equals $\operatorname{Re} C(0)$. No normalization,
    positivity correction, or extrapolation is applied.

    Keep `dt` (sample spacing $\Delta t$), `eta` (broadening $\eta$), and
    `n_fft` static under `jax.jit`. `n_fft` defaults to $M$. Padding samples
    the same finite-time integral more densely; it does not improve the
    physical resolution.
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
    r"""Hermitian Toeplitz matrix $L_{ij} = C(t_j - t_i)$ with $C(-t) = C(t)^*$.

    This is the Gram matrix $\langle \psi(t_i) \mid \psi(t_j) \rangle$ that the
    returns to the initial state alone would imply for one time-independent
    Hamiltonian. A negative eigenvalue shows, before any window or Fourier
    transform, that no nonnegative spectral measure reproduces the sampled returns.
    """
    return toeplitz(correlation.conj(), correlation)


def fejer(matrix: Array, dt: float, *, n_fft: int | None = None) -> tuple[Array, Array]:
    r"""Return angular frequencies and $\frac{\Delta t}{2\pi M} \sum_{i,j} \exp\bigl[i\omega(t_j - t_i)\bigr]\, L_{ij}$.

    For an actual Gram matrix $L$ (`matrix`) of $M$ uniformly spaced kets, this is
    $\bigl\|\sum_j e^{i\omega t_j} |\psi(t_j)\rangle\bigr\|^2 \frac{\Delta t}{2\pi M}$:
    nonnegative, with periodic grid sum times $\Delta\omega$ equal to the mean
    diagonal. Exact dynamics gives the spectral measure convolved with the Fejér
    kernel, which is also what `lag_matrix` of the returns gives (a triangular
    window). For projected dynamics the two differ; only the latter is the
    injection definition.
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
