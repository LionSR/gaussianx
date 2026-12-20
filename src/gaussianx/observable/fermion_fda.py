r"""Finite-temperature Functional Determinant Approach (FDA) for quadratic fermions.

Implements the exact Levitov–Klich determinant reduction for grand-canonical
many-body dynamical overlaps of arbitrary quadratic fermionic Hamiltonians
$\hat{H}_i = \sum_{ab} (h_i)_{ab} \hat{c}_a^\dagger \hat{c}_b$ and
$\hat{H}_f = \sum_{ab} (h_f)_{ab} \hat{c}_a^\dagger \hat{c}_b$:

$$\operatorname{Tr}\!\left[\hat{\rho}_i\, e^{\hat{Y}_1}\cdots e^{\hat{Y}_M}\right]
  = \det\!\left[I - n_i + n_i\, e^{y_1}\cdots e^{y_M}\right],$$

where $\hat{\rho}_i = e^{-\beta(\hat{H}_i - \mu \hat{N})} / Z_i$ and
$n_i = (e^{\beta(h_i - \mu)} + I)^{-1}$ is the single-particle Fermi–Dirac
occupation operator.

All routines are pure JAX/NumPy, support zero and finite temperature, use
``jnp.linalg.slogdet`` so overlaps down to $|S(t)| \sim 10^{-300}$ never
underflow, and reduce the determinant to the thermally active subspace
$n_i > \text{active\_tol}$ whenever valid.
"""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import solvers
from ..quadrature import QuadratureGrid
from . import spectra


def fermi_dirac(
    energies: jax.Array,
    mu: float | jax.Array,
    temperature: float | jax.Array,
) -> jax.Array:
    """Numerically stable Fermi–Dirac occupation $n_F(E; \\mu, T)$ including $T = 0$."""
    e = jnp.asarray(energies, dtype=jnp.float64)
    mu_arr = jnp.asarray(mu, dtype=jnp.float64)
    temp = jnp.asarray(temperature, dtype=jnp.float64)
    zero_t = jnp.where(e < mu_arr, 1.0, jnp.where(e > mu_arr, 0.0, 0.5))
    safe_t = jnp.where(temp > 0.0, temp, 1.0)
    z = jnp.clip((e - mu_arr) / safe_t, -500.0, 500.0)
    finite_t = jax.nn.sigmoid(-z)
    return jnp.where(temp > 0.0, finite_t, zero_t)


def _density_excess(mu, nodes, measure, target, temperature):
    r"""Particle number at chemical potential `mu` minus its target, on the substituted grid $E = u^2$."""
    z = jnp.clip((nodes**2 - mu) / temperature, -500.0, 500.0)
    return jnp.sum(measure / (jnp.exp(z) + 1.0)) - target


def chemical_potential_free_fermi(
    temperature: float,
    *,
    dim: int = 3,
    ef: float = 1.0,
) -> float:
    """Exact chemical potential $\\mu(T)$ of a $d$-dimensional free Fermi gas.

    Solves $\\int_0^\\infty E^{d/2 - 1} n_F(E; \\mu, T)\\, dE = \\frac{2}{d} \\epsilon_F^{d/2}$
    to machine precision (for $d=2$ uses the closed-form identity
    $\\mu = T \\ln(e^{\\epsilon_F / T} - 1)$).
    """
    if temperature <= 1e-10 * ef:
        return float(ef)
    if dim == 2:
        x = ef / temperature
        if x > 500.0:
            return float(ef)
        return float(temperature * math.log(math.expm1(x)))

    # Panels narrow around the Fermi edge; E = u^2 removes the 1/sqrt(E) singularity for d = 1.
    edges = ef + temperature * np.array([-40.0, -12.0, 0.0, 12.0, 45.0])
    grid = QuadratureGrid.composite_gauss_legendre(np.sqrt(np.unique([0.0, *edges.clip(0.0)])), 64)
    args = (grid.nodes, 2.0 * grid.nodes ** (dim - 1) * grid.weights, (2.0 / dim) * ef ** (0.5 * dim), temperature)

    with jax.enable_x64():
        lo = ef - 25.0 * temperature
        while _density_excess(lo, *args) > 0.0:
            lo -= 25.0 * temperature
        return float(solvers.zero(_density_excess, lo, ef + 2.0 * temperature, *args, xtol=1e-15)[0])


@partial(jax.jit, static_argnames=("kernel", "batch_size"))
def _determinants(times: jax.Array, occ: jax.Array, args: tuple, *, kernel, batch_size: int) -> jax.Array:
    r"""$\det[1 - n + n K(t)]$ at each time, where `kernel(t, *args)` is $K(t)$ between the occupied modes."""

    def one(t: jax.Array) -> jax.Array:
        sign, logabs = jnp.linalg.slogdet(jnp.diag(1.0 - occ) + occ[:, None] * kernel(t, *args))
        return sign * jnp.exp(logabs)

    return jax.lax.map(one, times, batch_size=batch_size)


def _ramsey_kernel(t, e_act, u_act, e_f):
    evolved = (u_act * jnp.exp(-1j * e_f * t)) @ u_act.conj().T
    return jnp.exp(1j * e_act * t)[:, None] * evolved


def _spin_echo_kernel(t, e_act, u_act, e_f, e_i, u):
    half = 0.5 * t
    phase_f = jnp.exp(-1j * e_f * half)
    middle = jnp.exp(-1j * e_i * half)[:, None] * ((u * phase_f) @ u_act.conj().T)
    evolved = (u_act * phase_f.conj()) @ (u.conj().T @ middle)
    return jnp.exp(1j * e_act * half)[:, None] * evolved


def _active_modes(e_init, e_final, overlap_u, occ_init, active_tol):
    """Return `(occupations, energies, overlap rows, final energies)` of the modes occupied above `active_tol`."""
    occ = jnp.asarray(occ_init, dtype=jnp.float64)
    act = np.flatnonzero(np.asarray(occ) > active_tol)
    return (
        occ[act],
        jnp.asarray(e_init, dtype=jnp.float64)[act],
        jnp.asarray(overlap_u, dtype=jnp.complex128)[act],
        jnp.asarray(e_final, dtype=jnp.float64),
    )


def fda_ramsey_overlap(
    e_init: jax.Array,
    e_final: jax.Array,
    overlap_u: jax.Array,
    occ_init: jax.Array,
    times: jax.Array,
    *,
    active_tol: float = 1e-15,
    chunk_size: int = 64,
) -> jax.Array:
    r"""Exact Ramsey / Loschmidt overlap $S(t) = \mathrm{Tr}[\hat{\rho}_i e^{i\hat{H}_i t} e^{-i\hat{H}_f t}]$.

    `overlap_u[m, n]` is $\langle\phi^{(i)}_m|\phi^{(f)}_n\rangle$. It may be rectangular: modes that only
    $\hat{H}_f$ contains (such as an empty molecular state) have no row, and modes that only $\hat{H}_i$
    contains and that are projected out have no column.

    Only modes with $n_i$ above `active_tol` enter the determinant, and `slogdet` keeps overlaps far
    below $10^{-16}$ accurate. Times are evaluated in batches of `chunk_size`.
    """
    occ, *args = _active_modes(e_init, e_final, overlap_u, occ_init, active_tol)
    t = jnp.asarray(times, dtype=jnp.float64)
    return _determinants(t, occ, tuple(args), kernel=_ramsey_kernel, batch_size=chunk_size)


def fda_spin_echo_overlap(
    e_init: jax.Array,
    e_final: jax.Array,
    overlap_u: jax.Array,
    occ_init: jax.Array,
    times: jax.Array,
    *,
    active_tol: float = 1e-15,
    chunk_size: int = 32,
) -> jax.Array:
    r"""Exact spin-echo overlap $\langle e^{i\hat{H}_i t/2} e^{i\hat{H}_f t/2} e^{-i\hat{H}_i t/2} e^{-i\hat{H}_f t/2}\rangle_i$.

    The arguments are those of `fda_ramsey_overlap`. With a rectangular `overlap_u`, the middle
    evolution under $\hat{H}_i$ acts only in the modes that have a row.
    """
    occ, *args = _active_modes(e_init, e_final, overlap_u, occ_init, active_tol)
    args += [jnp.asarray(e_init, dtype=jnp.float64), jnp.asarray(overlap_u, dtype=jnp.complex128)]
    t = jnp.asarray(times, dtype=jnp.float64)
    return _determinants(t, occ, tuple(args), kernel=_spin_echo_kernel, batch_size=chunk_size)


def fda_rf_spectrum(
    times: jax.Array,
    overlap: jax.Array,
    omega: jax.Array,
    *,
    eta: float = 0.0,
    gaussian_sigma: float = 0.0,
) -> jax.Array:
    """Compute RF absorption spectrum $A(\\omega) = 2\\mathrm{Re}\\int_0^{t_{\\max}} dt\\, e^{(i\\omega - \\eta)t - \\frac{1}{2}\\sigma^2 t^2} S(t)$.

    Normalized so that $\\int_{-\\infty}^{\\infty} \\frac{d\\omega}{2\\pi} A(\\omega) = 1$,
    matching Eqs. (8), (9), and (32) of Schmidt et al. (arXiv:1702.08587).
    """
    t = jnp.asarray(times, dtype=jnp.float64)
    window = jnp.exp(-0.5 * (gaussian_sigma * t) ** 2)
    s = jnp.asarray(overlap, dtype=jnp.complex128)
    return 2.0 * jnp.real(spectra.transform(s, t, jnp.asarray(omega, dtype=jnp.float64), eta=eta, window=window))


__all__ = [
    "chemical_potential_free_fermi",
    "fda_ramsey_overlap",
    "fda_rf_spectrum",
    "fda_spin_echo_overlap",
    "fermi_dirac",
]
