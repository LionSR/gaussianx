"""Causal observables from uniformly sampled, phase-resolved correlations."""

from math import isfinite, pi, sqrt
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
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
    $A(\omega) = -\mathrm{Im}\, G^R(\omega) / \pi$; its periodic grid sum
    times $\Delta\omega$ equals $\mathrm{Re}\, C(0)$. No normalization,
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


def absorption(
    correlation: Array,
    t_or_dt: float | Array,
    *,
    eta: float = 0.0,
    omega_grid: Array | None = None,
    n_fft: int | None = None,
    pi_norm: bool = True,
) -> tuple[Array, Array]:
    r"""Return angular frequencies and causal Ramsey absorption spectrum $A(\omega)$.

    Evaluates the one-sided trapezoid integral of a phase-resolved return amplitude
    $S(t)$ (of shape `(..., M)`) starting at $t = 0$:

    $$
    A(\omega) = c_\pi \mathrm{Re}\, \int_0^T \mathrm{d}t\, \exp\bigl[(i\omega - \eta) t\bigr]\, S(t),
    $$

    where $c_\pi = 1/\pi$ when `pi_norm=True` and $c_\pi = 1$ when `pi_norm=False`.

    Parameters
    ----------
    correlation : Array
        Complex or real return amplitude samples $S(t_0), \dots, S(t_{M-1})$ of
        shape `(..., M)` with $M \ge 2$.
    t_or_dt : float or Array
        Either a uniform positive sample spacing $\Delta t$ (scalar) or a 1D array
        of sample times $t_0, \dots, t_{M-1}$ (uniform or non-uniform).
    eta : float, optional
        Nonnegative Lorentzian broadening $\eta \ge 0$.
    omega_grid : Array or None, optional
        Optional 1D array of angular frequencies $\omega$. When `None`, delegates
        to `retarded` via $A(\omega) = -c_\pi \mathrm{Im}\, G^R(\omega)$
        (requiring a uniform grid starting at $t_0 = 0$).
    n_fft : int or None, optional
        FFT size forwarded to `retarded` when `omega_grid is None`.
    pi_norm : bool, optional
        If `True` (default), includes the $1/\pi$ spectral-function prefactor so
        $\int \mathrm{d}\omega\, A(\omega) = \mathrm{Re}\, S(0)$. If `False`,
        omits $1/\pi$.

    Returns
    -------
    tuple[Array, Array]
        `(omega, A)` where `omega` has shape `(N_omega,)` and `A` has shape
        `(..., N_omega)`.
    """
    corr = jnp.asarray(correlation)
    if corr.ndim < 1 or corr.shape[-1] < 2:
        raise ValueError("Need at least two time samples, including t=0.")
    if not isinstance(eta, jax.core.Tracer):
        eta_f = float(eta)
        if not isfinite(eta_f) or eta_f < 0.0:
            raise ValueError("Require finite eta >= 0.")

    is_scalar = isinstance(t_or_dt, (int, float)) or jnp.ndim(t_or_dt) == 0
    if is_scalar:
        if not isinstance(t_or_dt, jax.core.Tracer):
            dt_f = float(t_or_dt)
            if not isfinite(dt_f) or dt_f <= 0.0:
                raise ValueError("Require finite dt > 0.")
        if omega_grid is None:
            omega, G_R = retarded(corr, float(t_or_dt), eta=eta, n_fft=n_fft)
            A = (-G_R.imag / jnp.pi) if pi_norm else (-G_R.imag)
            return omega, A
        om = jnp.asarray(omega_grid)
        if om.ndim != 1:
            raise ValueError("omega_grid must be a 1D array of angular frequencies.")
        rdtype = jnp.result_type(corr.real, om, t_or_dt, eta)
        om = om.astype(rdtype)
        dt_arr = jnp.asarray(t_or_dt, dtype=rdtype)
        m = corr.shape[-1]
        t_arr = dt_arr * jnp.arange(m, dtype=rdtype)
        trap_w = jnp.full((m,), dt_arr, dtype=rdtype).at[0].multiply(0.5).at[-1].multiply(0.5)
    else:
        t_raw = jnp.asarray(t_or_dt)
        if t_raw.ndim != 1 or t_raw.shape[0] != corr.shape[-1]:
            raise ValueError(
                "t_or_dt must be a positive scalar dt or a 1D time grid matching correlation."
            )
        if omega_grid is None:
            if isinstance(t_raw, jax.core.Tracer):
                raise ValueError("Pass scalar dt or an explicit omega_grid under jax.jit.")
            t_np = np.asarray(t_raw, dtype=np.float64)
            diffs = np.diff(t_np)
            dt_f = float(diffs[0])
            if (
                not isfinite(dt_f)
                or dt_f <= 0.0
                or abs(float(t_np[0])) > 1.0e-12
                or not np.allclose(diffs, dt_f, rtol=1.0e-9, atol=1.0e-12)
            ):
                raise ValueError(
                    "Pass an explicit omega_grid for non-uniform or shifted time grids."
                )
            omega, G_R = retarded(corr, dt_f, eta=eta, n_fft=n_fft)
            A = (-G_R.imag / jnp.pi) if pi_norm else (-G_R.imag)
            return omega, A
        om = jnp.asarray(omega_grid)
        if om.ndim != 1:
            raise ValueError("omega_grid must be a 1D array of angular frequencies.")
        rdtype = jnp.result_type(corr.real, t_raw, om, eta)
        t_arr = t_raw.astype(rdtype)
        om = om.astype(rdtype)
        dt_steps = t_arr[1:] - t_arr[:-1]
        trap_w = jnp.zeros_like(t_arr).at[:-1].add(0.5 * dt_steps).at[1:].add(0.5 * dt_steps)

    A = jnp.real(_trapezoid_transform(corr, t_arr, trap_w, om, eta))
    if pi_norm:
        A = A / jnp.pi
    return om, A


def _trapezoid_transform(signal, t, trap_w, omega, eta, window=None):
    weights = jnp.exp(-jnp.asarray(eta, dtype=t.dtype) * t) * trap_w
    if window is not None:
        weights = weights * window
    return (signal * weights) @ jnp.exp(1j * jnp.outer(t, omega))


def transform(
    signal: Array, t: Array, omega: Array, *, eta: float = 0.0, window: Array | None = None
) -> Array:
    r"""Return the trapezoid Fourier transform of samples on any time grid.

    For samples $x(t_k)$ of shape `(..., M)` at increasing times $t_k$ and weights $w_k$,

    $$
    F(\omega) = \int_{t_0}^{t_{M-1}} \mathrm{d}t\, e^{(i\omega - \eta) t}\, w(t)\, x(t),
    $$

    evaluated with the trapezoid rule; `window` holds the $w_k$ (default 1). `absorption`
    is the real part of this transform over a correlation starting at $t_0 = 0$.

    Returns
    -------
    Array
        Complex $F(\omega)$ of shape `(..., N_omega)`.
    """
    t_arr = jnp.asarray(t)
    om = jnp.asarray(omega)
    if t_arr.ndim != 1 or om.ndim != 1:
        raise ValueError("t and omega must be 1D arrays.")
    dtype = jnp.result_type(jnp.asarray(signal).real, t_arr, om, eta)
    t_arr, om = t_arr.astype(dtype), om.astype(dtype)
    steps = t_arr[1:] - t_arr[:-1]
    trap_w = jnp.zeros_like(t_arr).at[:-1].add(0.5 * steps).at[1:].add(0.5 * steps)
    return _trapezoid_transform(jnp.asarray(signal), t_arr, trap_w, om, eta, window)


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


def hann_amplitude(signal: Array, dt: float, *, n_fft: int | None = None) -> tuple[Array, Array]:
    r"""Return angular frequencies $\omega \ge 0$ and the Hann-windowed Fourier amplitude of a real signal.

    For samples $x_0, \dots, x_{M-1}$ of shape `(..., M)` at spacing $\Delta t$ (`dt`),
    with mean $\bar{x}$ over the last axis and symmetric Hann weights $w_k$,

    $$
    S(\omega) = \Bigl|\sum_{k=0}^{M-1} w_k\, (x_k - \bar{x})\, e^{-i \omega k \Delta t}\Bigr|.
    $$

    The amplitude is not normalized. `n_fft` defaults to $M$; a larger value
    samples the same $S(\omega)$ on a finer grid and does not improve the
    resolution $\sim 4\pi / (M \Delta t)$ set by the window.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Require finite dt > 0.")
    m = signal.shape[-1]
    n_fft = m if n_fft is None else n_fft
    if n_fft < m:
        raise ValueError("n_fft cannot truncate the observation interval.")
    centered = signal - jnp.mean(signal, axis=-1, keepdims=True)
    amplitude = jnp.abs(jnp.fft.rfft(centered * jnp.hanning(m), n=n_fft))
    return 2 * jnp.pi * jnp.fft.rfftfreq(n_fft, d=dt), amplitude


def first_downward_zero(x, y, level: float = 0.0) -> float:
    r"""Return the first point where sampled $y(x)$ passes from $y \ge \ell$ to $y \le \ell$.

    The point is located by linear interpolation on the first interval with
    $y_i \ge \ell \ge y_{i+1}$, where $\ell$ is `level`. Returns NaN when no interval
    qualifies. `x` may be decreasing; the first crossing in array order is returned.
    Runs on the host with NumPy.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64) - level
    hits = np.flatnonzero((y[:-1] >= 0.0) & (y[1:] <= 0.0))
    if hits.size == 0:
        return float("nan")
    i = int(hits[0])
    dy = y[i + 1] - y[i]
    if abs(dy) < 1e-15:
        return float(x[i])
    return float(x[i] - y[i] * (x[i + 1] - x[i]) / dy)


def cosine_power(scale: float, delta: float) -> int:
    r"""Nearest even filter power, with odd integer ties rounded upward."""
    if not all(isfinite(v) and v > 0 for v in (scale, delta)):
        raise ValueError("scale and delta must be finite and positive")
    half = int(((scale / delta)**2 + 1) / 2)
    if not half:
        raise ValueError("resolution too broad: cosine power rounds to zero")
    return 2 * half


def _cosine_coefficients(half: int, end: int) -> np.ndarray:
    r"""Binomial probabilities for modes $0,\ldots,m_{\max}$ before folding."""
    from scipy.stats import binom

    # Start at the maximum. Computing the central probability by subtracting
    # logarithms of large gamma functions loses digits for narrow windows.
    modes = np.arange(1, end + 1, dtype=float)
    weights = np.empty(end + 1)
    weights[0] = binom.pmf(half, 2 * half, 0.5)
    weights[1:] = weights[0] * np.cumprod((half + 1 - modes) / (half + modes))
    return weights


def cosine_filter(scale: float, delta: float, *, x: float = 3.0) -> tuple[Array, Array]:
    r"""Nonnegative times and folded binomial weights for cosine energy filtering.

    For static energy scale $s$ and resolution $\delta$, expand
    $\cos^M((H-E)/s)$ with $M$ the nearest even integer (ties upward) to $(s/\delta)^2$.
    Keep $0\le m\le\min(M/2,\lfloor xs/\delta\rfloor)$, $t_m=2m/s$.
    Positive-time coefficients include their conjugate partners; the omitted
    tail is not renormalized. The filter repeats with period $\pi s$ in energy.
    See Lu et al., arXiv:2006.03032, Eqs. (7)–(12), (27).
    """
    if not isfinite(x) or x <= 0:
        raise ValueError("x must be finite and positive")
    half = cosine_power(scale, delta) // 2
    end = min(half, int(x * (scale / delta)))
    m = np.arange(end + 1, dtype=float)
    weights = _cosine_coefficients(half, end)
    weights[1:] *= 2
    return jnp.asarray(2 * m / scale), jnp.asarray(weights)


def filtered_moment(signal: Array, energy: Array, times: Array, weights: Array) -> Array:
    r"""Contract a phase-resolved signal with a folded cosine filter.

    For $a(t)=\langle A e^{-iHt}\rangle$ with $a(-t)=a(t)^*$, return
    $\mathrm{Re}\sum_m w_m e^{i E t_m} a(t_m)$. Use **total** target energies,
    broadcast against the batch axes of the signal; time is the last axis.
    """
    if times.ndim != 1 or times.shape != weights.shape or signal.shape[-1:] != times.shape:
        raise ValueError("signal must end in the common time and weight dimension")
    phase = jnp.exp(1j * jnp.asarray(energy)[..., None] * times)
    return jnp.sum(weights * (phase * signal).real, axis=-1)


def broadened_dos(
    omegas: Array,
    grid: Array,
    *,
    width: float = 0.03,
    kind: str = "gaussian",
) -> Array:
    r"""Evaluate broadened density of states $\nu(\omega) = \sum_i \delta_\eta(\omega - \omega_i)$.

    Supports `"gaussian"` (standard deviation `width`) and `"lorentzian"`
    (half-width at half-maximum `width`) broadening kernels on the 1D energy `grid`.
    """
    w = jnp.asarray(omegas)
    g = jnp.asarray(grid)
    diff = g[:, None] - w[None, :]
    if kind == "gaussian":
        return jnp.sum(jnp.exp(-0.5 * (diff / width) ** 2), axis=1) / (
            sqrt(2.0 * pi) * width
        )
    if kind == "lorentzian":
        return jnp.sum(width / (diff**2 + width**2), axis=1) / pi
    raise ValueError(f"Unknown broadening kind {kind!r}; use 'gaussian' or 'lorentzian'.")


def sorensen_filter(
    vals,
    *,
    kind: Literal["uniform", "staggered"] = "uniform",
    order: Literal[1, 3] = 1,
) -> np.ndarray:
    r"""Decompose a 1D spatial profile into uniform and alternating $(-1)^r$ parts (Sørensen–Affleck filter).

    With $v(r) = u(r) + (-1)^r a(r)$, the sites of the other parity carry $u - (-1)^r a$. Interpolated to the
    site $r$ and averaged with $v(r)$, they leave the uniform part $u(r)$.

    - `order=1` (default): the mean of the two neighbors, and the only neighbor at the two ends.
    - `order=3`: cubic interpolation through $r \pm 1$ and $r \pm 3$ with weights $\frac{9}{16}$ and
      $-\frac{1}{16}$, quadratic interpolation where one of these sites is missing, and linear extrapolation
      at the two ends. Profiles of fewer than six sites use `order=1`.
    - `kind="staggered"` returns `vals - sorensen_filter(vals, kind="uniform", order=order)`
      so the uniform and staggered parts sum identically to `vals`.
    """
    if kind not in ("uniform", "staggered"):
        raise ValueError(f"Unknown kind {kind!r}; expected 'uniform' or 'staggered'.")
    if order not in (1, 3):
        raise ValueError(f"Unknown order {order!r}; expected 1 or 3.")
    dtype = np.complex128 if np.iscomplexobj(vals) else np.float64
    v = np.asarray(vals, dtype=dtype)
    if v.ndim != 1:
        raise ValueError(f"sorensen_filter expects a 1D array, got shape {v.shape}.")
    other = v.copy()
    if order == 3 and v.size >= 6:
        other[3:-3] = (9 * (v[2:-4] + v[4:-2]) - v[:-6] - v[6:]) / 16
        other[1:3] = (3 * v[:2] + 6 * v[2:4] - v[4:6]) / 8
        other[-3:-1] = (3 * v[-2:] + 6 * v[-4:-2] - v[-6:-4]) / 8
        other[0], other[-1] = (3 * v[1] - v[3]) / 2, (3 * v[-2] - v[-4]) / 2
    elif v.size > 1:
        other[1:-1] = (v[:-2] + v[2:]) / 2
        other[0], other[-1] = v[1], v[-2]
    uniform = (v + other) / 2
    return uniform if kind == "uniform" else v - uniform


def extract_dos_peak(
    omegas,
    dos,
    *,
    w_lo: float | None = None,
    w_hi: float | None = None,
    half_window: int = 16,
    return_prominence: bool = False,
) -> float | tuple[float, float]:
    r"""Find the frequency of the most locally prominent peak in a broadened DOS curve.

    Inspects local maxima `dos[i] >= dos[i - 1]` and `dos[i] > dos[i + 1]`
    inside `[w_lo, w_hi]` (defaulting to the full ascending `omegas` grid),
    scoring each peak by prominence above the larger of the left and right
    minima inside a window of `half_window` grid points.
    """
    grid = np.asarray(omegas, dtype=np.float64)
    y = np.asarray(dos, dtype=np.float64)
    if grid.ndim != 1 or y.ndim != 1 or grid.shape != y.shape:
        raise ValueError(
            f"Expected 1D omegas and dos of matching shape, got {grid.shape} and {y.shape}."
        )
    n = grid.size
    if n == 0:
        raise ValueError("omegas and dos must be nonempty.")
    win = max(int(half_window), 1)
    i_lo = 0 if w_lo is None else int(np.searchsorted(grid, float(w_lo)))
    i_hi = n if w_hi is None else int(np.searchsorted(grid, float(w_hi)))
    best_w = float(grid[min(i_lo, n - 1)])
    best_prom = -1.0
    for i in range(max(i_lo, win), min(i_hi, n - win)):
        if y[i] >= y[i - 1] and y[i] > y[i + 1]:
            base = max(float(np.min(y[i - win : i])), float(np.min(y[i + 1 : i + win + 1])))
            prom = float(y[i]) - base
            if prom > best_prom:
                best_prom = prom
                best_w = float(grid[i])
    if return_prominence:
        return best_w, best_prom
    return best_w


__all__ = [
    "absorption",
    "broadened_dos",
    "cosine_filter",
    "cosine_power",
    "extract_dos_peak",
    "fejer",
    "filtered_moment",
    "first_downward_zero",
    "hann_amplitude",
    "lag_matrix",
    "retarded",
    "sorensen_filter",
    "transform",
]
