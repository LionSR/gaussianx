r"""Scattering lengths of Gaussian potentials from a 4th-order Numerov solver, and the couplings that give them."""

import numpy as np


def gaussian_scattering_length(
    alpha: np.ndarray,
    *,
    xmax: float = 6.5,
    nsteps: int = 400,
    inverse: bool = False,
) -> np.ndarray:
    r"""Integrate $u''(x) = \alpha e^{-x^2} u(x)$ on $[0, x_{\max}]$ via 4th-order Numerov.

    Evaluates the asymptotic linear tail $u(x) \propto x - a / L$ at the final midpoint
    $x_{\mathrm{mid}} = x_{\max} - h / 2$ and returns $L / a$ when `inverse=True`
    (pole-free across unitarity $a \to \infty$) or $a / L$ when `inverse=False`.
    """
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    h = xmax / nsteps
    xs = np.linspace(0.0, xmax, nsteps + 1)
    f = alpha_arr[:, None] * np.exp(-xs[None, :] ** 2)
    u = np.zeros_like(f)
    u[:, 1] = h + alpha_arr * (h**3) / 6.0 + alpha_arr * (alpha_arr - 2.0) * (h**5) / 120.0
    h2_12 = h * h / 12.0
    for i in range(1, nsteps):
        u[:, i + 1] = (
            (2.0 + 10.0 * h2_12 * f[:, i]) * u[:, i]
            - (1.0 - h2_12 * f[:, i - 1]) * u[:, i - 1]
        ) / (1.0 - h2_12 * f[:, i + 1])
    up = (u[:, -1] - u[:, -2]) / h
    xmid = xmax - 0.5 * h
    umid = 0.5 * (u[:, -1] + u[:, -2])
    return up / (xmid * up - umid) if inverse else xmid - umid / up


def interpolated_coupling(name: str, x: float | np.ndarray, table: tuple[np.ndarray, np.ndarray]) -> float | np.ndarray:
    r"""Coupling at `x`, called `name` in the error for values outside of the `table` of $x$ and couplings."""
    known, couplings = table
    if not np.all((known[0] <= np.asarray(x)) & (np.asarray(x) <= known[-1])):
        raise ValueError(f"{name} must lie between {known[0]:.3g} and {known[-1]:.3g}, got {x}.")
    coupling = np.interp(x, known, couplings)
    return float(coupling) if np.ndim(x) == 0 else coupling
