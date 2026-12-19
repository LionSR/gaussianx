"""Subsystem entropies in bits and the Eq. (6) profile fit of `arXiv:2204.02923`, with a validation CLI."""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from gaussianx.observable.entanglement import (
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
    """Spin-1 MC Rényi-2 entropy in bits (delegates to `gaussianx.observable.entanglement.renyi2_mc`)."""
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
    """Contiguous subsystem Rényi-2 profile in bits (delegates to `gaussianx.observable.entanglement`)."""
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


def eq6_entropy_model(L: np.ndarray | Sequence[float] | Array, C: float, B: float, N: int) -> np.ndarray:
    r"""Empirical entanglement-profile model of `2204.02923` Eq. (6) in singularity-free $(C, B)$ form.

    Evaluates

    $$
    S_2(L; N) = \frac{C N}{B} \ln\!\left(1 + \frac{B}{\pi} \sin\!\frac{\pi L}{N}\right),
    $$

    using the smooth small-$B$ Taylor expansion $C N x (1 - \tfrac{1}{2} B x)$ with
    $x = \frac{1}{\pi}\sin(\pi L / N)$ for $B < 10^{-8}$.
    """
    s = np.sin(np.pi * np.asarray(L, dtype=np.float64) / float(N))
    if B < 1e-8:
        x = s / np.pi
        return C * N * x * (1.0 - 0.5 * B * x)
    return (C * N / B) * np.log1p((B / np.pi) * s)


def _eq6_basis_and_deriv(s: np.ndarray, B: float, N: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Evaluate $g(s; B) = S_2(L; N) / C$ and $\partial g / \partial B$ without small-$B$ cancellation."""
    x = s / np.pi
    bx = B * x
    small = bx < 1e-4
    g_small = N * x * (1.0 - 0.5 * bx + (bx**2) / 3.0 - (bx**3) / 4.0 + (bx**4) / 5.0)
    dg_small = N * (x**2) * (-0.5 + (2.0 / 3.0) * bx - 0.75 * (bx**2) + 0.8 * (bx**3))
    B_safe = np.where(small, 1.0, B)
    bx_safe = np.where(small, 1.0, bx)
    log1p_bx = np.log1p(bx_safe)
    g_gen = (N / B_safe) * log1p_bx
    dg_gen = (N / B_safe) * (x / (1.0 + bx_safe) - log1p_bx / B_safe)
    return np.where(small, g_small, g_gen), np.where(small, dg_small, dg_gen)


def fit_entropy_profile(
    L_vals: Sequence[int] | np.ndarray,
    S2_vals: Sequence[float] | np.ndarray,
    N: int,
    se_vals: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    r"""Fit `2204.02923` Eq. (6) to $S_2(L; N)$ via variable-projection least squares.

    Eliminates the linear parameter $C^*(B)$ analytically over $C \in [0, 5]$,
    then minimizes the reduced weighted residual over $B \in [0, 10^4]$ using a
    logarithmic grid search and golden-section refinement. Computes the
    Gauss–Newton parameter standard error $\mathrm{se}_C$ with residual-variance
    scaling $s^2 = \chi^2 / (n - 2)$ (matching `scipy.optimize.curve_fit` with
    `absolute_sigma=False`).

    Parameters
    ----------
    L_vals : sequence of int or np.ndarray
        Subsystem sizes $L \in (0, N)$.
    S2_vals : sequence of float or np.ndarray
        Measured subsystem Rényi-2 entropies $S_2(L; N)$ (typically in bits).
    N : int
        Total system size $N$.
    se_vals : sequence of float or np.ndarray or None, optional
        Optional standard errors for inverse-variance weighting.

    Returns
    -------
    tuple[float, float, float, float, float]
        `(C, se_C, A, B, rmse)` where $C = A B / N$ is the small-$L$ slope.
    """
    L_arr = np.asarray(L_vals, dtype=np.float64)
    y_arr = np.asarray(S2_vals, dtype=np.float64)
    mask = (L_arr > 0) & (L_arr < N) & np.isfinite(y_arr)
    L_fit = L_arr[mask]
    y_fit = y_arr[mask]

    if y_fit.size == 0 or float(np.max(y_fit)) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    s_fit = np.sin(np.pi * L_fit / float(N))
    inv_sig = np.ones_like(y_fit)
    if se_vals is not None:
        se_arr = np.asarray(se_vals, dtype=np.float64)[mask]
        if np.all(np.isfinite(se_arr)) and np.all(se_arr > 0):
            inv_sig = 1.0 / np.maximum(se_arr, 1e-6)
    w = inv_sig * inv_sig

    def _eval_B(B_val: float) -> tuple[float, float]:
        g, _ = _eq6_basis_and_deriv(s_fit, B_val, N)
        denom = float(np.sum(w * g * g))
        C_val = float(np.clip(np.sum(w * g * y_fit) / denom, 0.0, 5.0)) if denom > 0.0 else 0.0
        r = (y_fit - C_val * g) * inv_sig
        return float(np.dot(r, r)), C_val

    grid = np.concatenate([[0.0], np.geomspace(1e-7, 1e4, 256)])
    losses = np.array([_eval_B(float(b))[0] for b in grid], dtype=np.float64)
    k = int(np.argmin(losses))
    lo = float(grid[max(k - 1, 0)])
    hi = float(grid[min(k + 1, len(grid) - 1)])

    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = _eval_B(c)[0]
    fd = _eval_B(d)[0]
    for _ in range(90):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _eval_B(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _eval_B(d)[0]

    B_hat = 0.5 * (a + b)
    best_loss, C_hat = _eval_B(B_hat)
    for B_edge in (0.0, 1e4):
        loss_e, C_e = _eval_B(B_edge)
        if loss_e < best_loss:
            best_loss, C_hat, B_hat = loss_e, C_e, B_edge

    g, dg = _eq6_basis_and_deriv(s_fit, B_hat, N)
    se_C = 0.0
    if y_fit.size > 2:
        Jw = np.column_stack([g * inv_sig, C_hat * dg * inv_sig])
        _, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
        if sv[0] > 0.0 and sv[1] > 1e-12 * sv[0]:
            s_sq = best_loss / (y_fit.size - 2)
            cov_00 = s_sq * float(np.sum((Vt[:, 0] / sv) ** 2))
            se_C = float(np.sqrt(max(cov_00, 0.0)))

    A_hat = (C_hat * N / B_hat) if B_hat > 1e-10 else float("nan")
    pred = eq6_entropy_model(L_fit, C_hat, B_hat, N)
    rmse = float(np.sqrt(np.mean((y_fit - pred) ** 2)))
    return C_hat, se_C, A_hat, B_hat, rmse


def validate_against_exact() -> None:
    """Validate spin-1 MC against `gaussianx.observable.entanglement.renyi2_purity_exact` at N=10, 12."""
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
