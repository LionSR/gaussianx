r"""Pure bosonic Siegel / Cholesky chart helpers that do not depend on `GaussianSum`.

Holds the upper-triangle packing, the Cholesky extraction $(L, K)$ of a pure
covariance, the squeezed-branch overlap in chart coordinates, the branch-kind
check, and the smooth Tikhonov filter of the AD-TDVP solve.
"""

from __future__ import annotations

import math
from typing import Any

from jax import Array
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

from ...gaussian import bosons, overlap
from ..gaussian import BosonGaussian, BosonKet, Coherent


def _sym_from_triu(vec: Array, n: int) -> Array:
    r"""Map Frobenius-orthonormal upper-triangular coordinates `(..., n(n+1)/2)` to symmetric `(..., n, n)`."""
    ii, jj = np.triu_indices(n)
    scale = jnp.asarray(np.where(ii == jj, 1.0, 1.0 / math.sqrt(2.0)), dtype=vec.dtype)
    scaled = vec * scale
    mat = jnp.zeros((*vec.shape[:-1], n, n), dtype=vec.dtype)
    mat = mat.at[..., ii, jj].set(scaled)
    mat = mat.at[..., jj, ii].set(scaled)
    return mat


def _extract_pure_boson_lk(Gamma_b: Array) -> tuple[Array, Array, Array, Array]:
    r"""Extract Cholesky factor `L`, `L^{-1}`, symmetric chirp `K = X^{-1} Y`, and `log det X`."""
    n = Gamma_b.shape[-1] // 2
    X = 0.5 * (Gamma_b[..., :n, :n] + Gamma_b[..., :n, :n].mT)
    Y = Gamma_b[..., :n, n:]
    L = jnp.linalg.cholesky(X)
    eye = jnp.broadcast_to(jnp.eye(n, dtype=L.dtype), L.shape)
    Linv = solve_triangular(L, eye, lower=True)
    P = Linv.mT @ Linv
    K = P @ Y
    K = 0.5 * (K + K.mT)
    log_det_X = 2.0 * jnp.sum(jnp.log(jnp.linalg.diagonal(L)), axis=-1)
    return L, Linv, K, log_det_X


_pure_boson_cov_from_xk = bosons.pure_covariance_from_xk


def _fast_squeezed_overlap(
    da: Array,
    Pa: Array,
    log_Xa: Array,
    Ka: Array,
    pa: Array,
    db: Array,
    Pb: Array,
    log_Xb: Array,
    Kb: Array,
    pb: Array,
) -> Array:
    r"""Exact position-gauge overlap $\langle a | b \rangle$ directly from `(P = X^{-1}, log|X|, K)`."""
    qa, pa_m = jnp.split(da, 2, axis=-1)
    qb, pb_m = jnp.split(db, 2, axis=-1)
    return jnp.exp(
        overlap._log_amplitude_from_widths(
            qa, pa_m, Pa - 1j * Ka, log_Xa, qb, pb_m, Pb - 1j * Kb, log_Xb, pa, pb
        )
    )


def _boson_inner_kind(branches: Any) -> tuple[bool, bool, Any]:
    r"""Return `(is_ket, is_coherent, inner_state)` or raise `TypeError` for non-bosonic branches."""
    if isinstance(branches, BosonKet):
        st = branches.state
        is_ket = True
    elif isinstance(branches, (Coherent, BosonGaussian)):
        st = branches
        is_ket = False
    else:
        raise TypeError(
            f"Bosonic GaussianSum AD-TDVP requires BosonKet, Coherent, or BosonGaussian branches; "
            f"got {type(branches).__name__}."
        )
    if isinstance(st, Coherent):
        return is_ket, True, st
    if isinstance(st, BosonGaussian):
        return is_ket, False, st
    raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")


def _smooth_tikhonov_filter(evals_g: Array, reg: float) -> Array:
    r"""Smooth 2nd-order rational filter $F_2(\lambda) = \lambda / (\lambda^2 + \varepsilon^2)$ for $\lambda \ge 0$."""
    rdtype = evals_g.dtype
    g_scale = jnp.maximum(jnp.max(evals_g), jnp.asarray(1.0, dtype=rdtype))
    eps = jnp.asarray(reg, dtype=rdtype) * g_scale
    lam = jnp.maximum(evals_g, jnp.asarray(0.0, dtype=rdtype))
    big = lam > eps
    safe_lam = jnp.where(big, lam, eps)
    inv_r = eps / safe_lam
    r = lam / eps
    return jnp.where(
        big,
        1.0 / (safe_lam * (1.0 + inv_r * inv_r)),
        (r / (r * r + 1.0)) / eps,
    )
