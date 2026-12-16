"""QSK-specific Eq. (6) entropy profile fitting & validation wrapping `flowngs.observable.entanglement`."""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.optimize import curve_fit

from flowngs.observable.entanglement import (
    renyi2_entropy,
    renyi2_mc as _lib_renyi2_mc,
    renyi2_profile_mc as _lib_renyi2_profile_mc,
    renyi2_purity_exact,
    renyi2_purity_profile_mc_jit as _mc_purity_profile_jit,
    renyi2_single_spin_exact as _lib_single_spin,
    spin_variance,
)

__all__ = [
    "_mc_purity_profile_jit",
    "eq6_entropy_model",
    "fit_entropy_profile",
    "renyi2_mc",
    "renyi2_profile_mc",
    "renyi2_single_spin_exact",
    "spin_variance",
]


def renyi2_mc(
    key: Array,
    phi: Array,
    M: Array,
    subsystem_A: Array | Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    warn_rel_se: float = 0.05,
) -> tuple[float, float, float, float]:
    """Spin-1 MC Rényi-2 entropy in bits (delegates to `flowngs.observable.entanglement.renyi2_mc`)."""
    return _lib_renyi2_mc(
        key,
        phi,
        M,
        subsystem_A,
        n_samples=n_samples,
        batch_size=batch_size,
        units="bits",
        warn_rel_se=warn_rel_se,
    )


def renyi2_single_spin_exact(phi: Array, M: Array, site: int = 0) -> tuple[float, float]:
    """Exact O(N) single-spin Rényi-2 entropy in bits and purity."""
    s, q = _lib_single_spin(phi, M, site=site, units="bits")
    return float(s), float(q)


def renyi2_profile_mc(
    key: Array,
    phi: Array,
    M: Array,
    L_values: Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    warn_rel_se: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous subsystem Rényi-2 profile in bits (delegates to `flowngs.observable.entanglement`)."""
    return _lib_renyi2_profile_mc(
        key,
        phi,
        M,
        L_values,
        n_samples=n_samples,
        batch_size=batch_size,
        units="bits",
        warn_rel_se=warn_rel_se,
    )


def eq6_entropy_model(L: np.ndarray, C: float, B: float, N: int) -> np.ndarray:
    """Empirical fit Eq. (6) of `2204.02923` in singularity-free `(C, B)` parameters."""
    s = np.sin(np.pi * np.asarray(L, dtype=np.float64) / float(N))
    if B < 1e-8:
        x = s / np.pi
        return C * N * x * (1.0 - 0.5 * B * x)
    return (C * N / B) * np.log1p((B / np.pi) * s)


def fit_entropy_profile(
    L_vals: Sequence[int] | np.ndarray,
    S2_vals: Sequence[float] | np.ndarray,
    N: int,
    se_vals: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit Eq. (6) to disorder-averaged `S_2(L; N)` (bits).

    Returns `(C, se_C, A, B, rmse)` where `C = A * B / N` is the small-L slope in bits/spin.
    """
    L_arr = np.asarray(L_vals, dtype=np.float64)
    y_arr = np.asarray(S2_vals, dtype=np.float64)
    mask = (L_arr > 0) & (L_arr < N) & np.isfinite(y_arr)
    L_fit = L_arr[mask]
    y_fit = y_arr[mask]

    if y_fit.size == 0 or float(np.max(y_fit)) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    i_min = int(np.argmin(L_fit))
    C0 = max(float(y_fit[i_min] / L_fit[i_min]), 1e-5)
    B0 = 2.0

    sigma = None
    if se_vals is not None:
        se_arr = np.asarray(se_vals, dtype=np.float64)[mask]
        if np.all(np.isfinite(se_arr)) and np.all(se_arr > 0):
            sigma = np.maximum(se_arr, 1e-6)

    def model(L, C, B):
        return eq6_entropy_model(L, C, B, N)

    try:
        popt, pcov = curve_fit(
            model,
            L_fit,
            y_fit,
            p0=[C0, B0],
            sigma=sigma,
            absolute_sigma=False,
            bounds=([0.0, 0.0], [5.0, 1e4]),
            maxfev=10000,
        )
        C_hat, B_hat = float(popt[0]), float(popt[1])
        se_C = float(np.sqrt(max(pcov[0, 0], 0.0))) if np.isfinite(pcov[0, 0]) else 0.0
    except RuntimeError:
        C_hat, B_hat, se_C = C0, 0.0, 0.0

    A_hat = (C_hat * N / B_hat) if B_hat > 1e-10 else float("nan")
    pred = model(L_fit, C_hat, B_hat)
    rmse = float(np.sqrt(np.mean((y_fit - pred) ** 2)))
    return C_hat, se_C, A_hat, B_hat, rmse


def validate_against_exact() -> None:
    """Validate spin-1 MC against `flowngs.observable.entanglement.renyi2_purity_exact` at N=10, 12."""
    print("Validating spin-1 MC estimator against exact partial-trace purity (N=10, 12)...")
    with jax.enable_x64():
        key = jax.random.PRNGKey(2026)
        max_q_err = 0.0
        max_s_err = 0.0

        for N in (10, 12):
            key, k1, k2, k3 = jax.random.split(key, 4)
            thetas = jax.random.uniform(k1, (N,), minval=0.35, maxval=2.75)
            phis = jax.random.uniform(k2, (N,), minval=-math.pi, maxval=math.pi)
            phi = jnp.stack(
                [jnp.cos(0.5 * thetas), jnp.exp(1j * phis) * jnp.sin(0.5 * thetas)],
                axis=-1,
            )
            M_raw = jax.random.normal(k3, (N, N)) / math.sqrt(N)
            M = jnp.triu(M_raw, 1)
            M = M + M.T

            for L in (1, 3, N // 2):
                subA = tuple(range(L))
                q_ex = float(renyi2_purity_exact(phi, M, subA))
                s_ex = float(renyi2_entropy(phi, M, subA, units="bits"))
                key, kmc = jax.random.split(key)
                s_mc, se_s, q_mc, se_q = renyi2_mc(
                    kmc, phi, M, subA, n_samples=524288, batch_size=16384
                )
                q_err = abs(q_mc - q_ex)
                s_err = abs(s_mc - s_ex)
                max_q_err = max(max_q_err, q_err)
                max_s_err = max(max_s_err, s_err)
                print(
                    f"  N={N:2d}, L={L}: q_exact={q_ex:.6f}, q_mc={q_mc:.6f}±{se_q:.5f} "
                    f"(|Δq|={q_err:.2e}) | S2_exact={s_ex:.6f}, S2_mc={s_mc:.6f}±{se_s:.5f} "
                    f"(|ΔS2|={s_err:.2e})"
                )
                assert q_err < 1e-3, f"Purity error {q_err:.3e} >= 1e-3 at N={N}, L={L}"
                assert s_err < 1e-3, f"Entropy error {s_err:.3e} >= 1e-3 at N={N}, L={L}"

        c_var_1 = -math.log2(0.5 * (1.0 + math.exp(-0.25)))
        c_var_half = -math.log2(0.5 * (1.0 + math.exp(-0.125)))
        print(
            f"  PASS! Max |Δq| = {max_q_err:.2e} < 1e-3, Max |ΔS2| = {max_s_err:.2e} < 1e-3.\n"
            f"  Analytic WGS L=1 slopes: Var=1/N -> C={c_var_1:.4f} bits/spin; "
            f"Var=1/(2N) (GOE) -> C={c_var_half:.4f} bits/spin."
        )


if __name__ == "__main__":
    validate_against_exact()
