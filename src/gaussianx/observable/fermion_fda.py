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

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class FDASystem(NamedTuple):
    """Diagonalized pair of single-particle quadratic fermionic Hamiltonians."""

    e_init: jax.Array
    v_init: jax.Array
    e_final: jax.Array
    v_final: jax.Array
    overlap_u: jax.Array  # U_{mn} = <phi_m^{(i)} | phi_n^{(f)}> = (v_init^H @ v_final)_{mn}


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

    target = (2.0 / dim) * (ef ** (0.5 * dim))
    # Composite Gauss-Legendre grid covering [0, E_max] accurately in sqrt(E)
    e_max = max(45.0 * temperature + 4.0 * ef, 20.0 * ef)
    xi, wi = np.polynomial.legendre.leggauss(256)
    # Substitute u = sqrt(E) -> E = u^2, dE = 2 u du (removes 1/sqrt(E) singularity for d=1)
    u_max = math.sqrt(e_max)
    u = 0.5 * u_max * (xi + 1.0)
    du = 0.5 * u_max * wi
    e_grid = u * u
    measure = 2.0 * (u ** (dim - 1)) * du

    def density_integral(mu_val: float) -> float:
        z = np.clip((e_grid - mu_val) / temperature, -500.0, 500.0)
        occ = 1.0 / (np.exp(z) + 1.0)
        return float(np.sum(measure * occ))

    lo = ef - 25.0 * temperature
    while density_integral(lo) > target:
        lo -= 25.0 * temperature
    hi = ef + 2.0 * temperature
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if density_integral(mid) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def diagonalize_fda_pair(
    h_init: jax.Array,
    h_final: jax.Array,
) -> FDASystem:
    """Diagonalize Hermitian single-particle Hamiltonians $(h_i, h_f)$ for FDA."""
    hi = jnp.asarray(h_init)
    hf = jnp.asarray(h_final)
    e_init, v_init = jnp.linalg.eigh(hi)
    e_final, v_final = jnp.linalg.eigh(hf)
    overlap_u = jnp.conj(v_init).T @ v_final
    return FDASystem(
        e_init=jnp.real(e_init),
        v_init=v_init,
        e_final=jnp.real(e_final),
        v_final=v_final,
        overlap_u=overlap_u,
    )


def _slogdet_to_complex(sign: jax.Array, logabs: jax.Array) -> jax.Array:
    return sign * jnp.exp(logabs)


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
    """Exact Ramsey / Loschmidt overlap $S(t) = \\operatorname{Tr}[\\hat{\\rho}_i e^{i\\hat{H}_i t} e^{-i\\hat{H}_f t}]$.

    Uses active-subspace reduction ($n_i > \\text{active\\_tol}$) and ``slogdet``
    to preserve accuracy down to $|S(t)| \\ll 10^{-16}$.
    """
    e_i = jnp.asarray(e_init, dtype=jnp.float64)
    e_f = jnp.asarray(e_final, dtype=jnp.float64)
    u = jnp.asarray(overlap_u, dtype=jnp.complex128)
    n_i = jnp.asarray(occ_init, dtype=jnp.float64)
    t_arr = jnp.asarray(times, dtype=jnp.float64)

    occ_np = np.asarray(n_i)
    act_idx = np.where(occ_np > active_tol)[0]
    if len(act_idx) == 0:
        return jnp.ones_like(t_arr, dtype=jnp.complex128)

    act = jnp.asarray(act_idx, dtype=jnp.int32)
    e_act = e_i[act]
    n_act = n_i[act]
    u_act = u[act, :]  # (K, M)
    u_act_h = jnp.conj(u_act).T  # (M, K)
    diag_base = jnp.diag(1.0 - n_act).astype(jnp.complex128)

    @jax.jit
    def _eval_batch(t_batch: jax.Array) -> jax.Array:
        def _one(t: jax.Array) -> jax.Array:
            phase_f = jnp.exp(-1j * e_f * t)
            # (U_act * e^{-i e_f t}) @ U_act^H -> (K, K)
            kern = (u_act * phase_f[None, :]) @ u_act_h
            row_scale = n_act * jnp.exp(1j * e_act * t)
            mat = diag_base + row_scale[:, None] * kern
            sign, logabs = jnp.linalg.slogdet(mat)
            return _slogdet_to_complex(sign, logabs)

        return jax.vmap(_one)(t_batch)

    n_t = int(t_arr.shape[0])
    if n_t <= chunk_size:
        return _eval_batch(t_arr)
    pieces = []
    for start in range(0, n_t, chunk_size):
        pieces.append(_eval_batch(t_arr[start : start + chunk_size]))
    return jnp.concatenate(pieces, axis=0)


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
    """Exact spin-echo overlap $S_{\\mathrm{SE}}(t) = \\langle e^{i\\hat{H}_i t/2} e^{i\\hat{H}_f t/2} e^{-i\\hat{H}_i t/2} e^{-i\\hat{H}_f t/2}\\rangle_i$."""
    e_i = jnp.asarray(e_init, dtype=jnp.float64)
    e_f = jnp.asarray(e_final, dtype=jnp.float64)
    u = jnp.asarray(overlap_u, dtype=jnp.complex128)
    u_h = jnp.conj(u).T
    n_i = jnp.asarray(occ_init, dtype=jnp.float64)
    t_arr = jnp.asarray(times, dtype=jnp.float64)

    occ_np = np.asarray(n_i)
    act_idx = np.where(occ_np > active_tol)[0]
    if len(act_idx) == 0:
        return jnp.ones_like(t_arr, dtype=jnp.complex128)

    act = jnp.asarray(act_idx, dtype=jnp.int32)
    e_act = e_i[act]
    n_act = n_i[act]
    u_act = u[act, :]  # (K, M)
    diag_base = jnp.diag(1.0 - n_act).astype(jnp.complex128)

    @jax.jit
    def _eval_batch(t_batch: jax.Array) -> jax.Array:
        def _one(t: jax.Array) -> jax.Array:
            half = 0.5 * t
            # P_full = U e^{-i e_f t/2} U^H restricted to columns in act:
            # P_{:, act} = (U * e^{-i e_f t/2}) @ U_act^H -> (M, K)
            phase_f_neg = jnp.exp(-1j * e_f * half)
            phase_f_pos = jnp.conj(phase_f_neg)
            p_right = (u * phase_f_neg[None, :]) @ jnp.conj(u_act).T  # (M, K)
            # Mid step e^{-i e_i t/2} P_right
            mid = jnp.exp(-1j * e_i * half)[:, None] * p_right  # (M, K)
            # Left step U_act e^{+i e_f t/2} U^H @ mid -> (K, K)
            tmp = u_h @ mid  # (M, K)
            kern = (u_act * phase_f_pos[None, :]) @ tmp  # (K, K)
            row_scale = n_act * jnp.exp(1j * e_act * half)
            mat = diag_base + row_scale[:, None] * kern
            sign, logabs = jnp.linalg.slogdet(mat)
            return _slogdet_to_complex(sign, logabs)

        return jax.vmap(_one)(t_batch)

    n_t = int(t_arr.shape[0])
    if n_t <= chunk_size:
        return _eval_batch(t_arr)
    pieces = []
    for start in range(0, n_t, chunk_size):
        pieces.append(_eval_batch(t_arr[start : start + chunk_size]))
    return jnp.concatenate(pieces, axis=0)


def fda_general_product(
    h_init: jax.Array,
    occ_init: jax.Array,
    operators: list[jax.Array],
) -> jax.Array:
    """Exact Levitov–Klich determinant $\\det[I - n_i + n_i \\prod_k U_k]$ in the eigenbasis of $h_i$.

    Parameters
    ----------
    h_init:
        Hermitian single-particle Hamiltonian defining the initial thermal state.
    occ_init:
        Initial eigenstate occupations in the ascending eigenbasis of ``h_init``.
    operators:
        Sequence of single-particle propagators $U_k$ expressed in the original
        (bare) basis, applied left-to-right as $U_1 U_2 \\cdots U_M$.
    """
    _, v_init = jnp.linalg.eigh(jnp.asarray(h_init))
    prod = jnp.eye(v_init.shape[0], dtype=jnp.complex128)
    for op in operators:
        prod = prod @ jnp.asarray(op, dtype=jnp.complex128)
    prod_eig = jnp.conj(v_init).T @ prod @ v_init
    n_i = jnp.asarray(occ_init, dtype=jnp.float64)
    mat = jnp.diag(1.0 - n_i).astype(jnp.complex128) + n_i[:, None] * prod_eig
    sign, logabs = jnp.linalg.slogdet(mat)
    return _slogdet_to_complex(sign, logabs)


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
    s = jnp.asarray(overlap, dtype=jnp.complex128)
    w = jnp.asarray(omega, dtype=jnp.float64)
    dt = jnp.diff(t)
    trap_w = jnp.zeros_like(t)
    trap_w = trap_w.at[0].set(0.5 * dt[0])
    trap_w = trap_w.at[-1].set(0.5 * dt[-1])
    trap_w = trap_w.at[1:-1].set(0.5 * (dt[:-1] + dt[1:]))
    damp = jnp.exp(-eta * t - 0.5 * (gaussian_sigma * t) ** 2)
    weighted_s = trap_w * damp * s
    # Compute 2 Re sum_j weighted_s_j exp(i w_m t_j)
    kernel = jnp.exp(1j * w[:, None] * t[None, :])
    return 2.0 * jnp.real(kernel @ weighted_s)


__all__ = [
    "FDASystem",
    "chemical_potential_free_fermi",
    "diagonalize_fda_pair",
    "fda_general_product",
    "fda_ramsey_overlap",
    "fda_rf_spectrum",
    "fda_spin_echo_overlap",
    "fermi_dirac",
]
