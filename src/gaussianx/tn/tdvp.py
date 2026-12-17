r"""Pure-JAX symmetric 2-site TDVP integrator (real-time & imaginary-time).

Advances a pure-JAX `MPS` (or a `quimb` `MatrixProductState`, converted once at
entry/exit with zero `quimb` imports in pure-JAX mode) under an arbitrary
long-range compressed `MPO` via Haegeman et al.'s symmetric 2-site TDVP
splitting (`L -> R` half-step $\mathrm{d}t / 2$, `R -> L` half-step
$\mathrm{d}t / 2$).

Uses bucket-padded `@jax.jit` 2-site / 1-site Krylov kernels backed by
`gaussianx.geometry.krylov.krylov_expm_multiply` with zero NumPy$\leftrightarrow$JAX
host ping-pong per site.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..geometry.krylov import krylov_expm_multiply
from .mps import (
    MPO,
    MPS,
    _advance_left_env_jax,
    _advance_right_env_jax,
    _svd_truncate_jax,
)

# Discrete bond buckets avoid XLA recompilation thrashing as adaptive SVD ranks vary.
_BOND_BUCKETS: tuple[int, ...] = (8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_MPO_BUCKETS: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 128, 256)


@jax.jit
def _svd_jit(mat: Array) -> tuple[Array, Array, Array]:
    return jnp.linalg.svd(mat, full_matrices=False)


def _bucket(n: int, table: tuple[int, ...]) -> int:
    for b in table:
        if n <= b:
            return b
    b = table[-1]
    while b < n:
        b *= 2
    return b


def _pad_to(arr: Array, target_shape: tuple[int, ...]) -> Array:
    if arr.shape == target_shape:
        return arr
    pad_width = [(0, t - s) for s, t in zip(arr.shape, target_shape, strict=True)]
    return jnp.pad(arr, pad_width)


def _apply_h2_jax(L: Array, W1: Array, W2: Array, R: Array, theta_flat: Array, shape: tuple[int, ...]) -> Array:
    """Pure-JAX 2-site effective Hamiltonian action `H_2site @ theta`."""
    theta = theta_flat.reshape(shape)  # (kL, d1, d2, kR)
    x = jnp.einsum("awk,kstr->awstr", L, theta)
    x = jnp.einsum("awstr,wmus->amutr", x, W1)
    x = jnp.einsum("amutr,mvqt->avuqr", x, W2)
    out = jnp.einsum("avuqr,bvr->auqb", x, R)
    return out.reshape(-1)


def _apply_h1_jax(L: Array, W: Array, R: Array, c_flat: Array, shape: tuple[int, ...]) -> Array:
    """Pure-JAX 1-site effective Hamiltonian action `H_1site @ C`."""
    c = c_flat.reshape(shape)  # (kL, d, kR)
    x = jnp.einsum("awk,ksr->awsr", L, c)
    x = jnp.einsum("awsr,wvus->avur", x, W)
    out = jnp.einsum("avur,bvr->aub", x, R)
    return out.reshape(-1)


@jax.jit
def _advance_left_env_jit(L: Array, A: Array, W: Array) -> Array:
    return _advance_left_env_jax(L, A, W)


@jax.jit
def _advance_right_env_jit(R: Array, B: Array, W: Array) -> Array:
    return _advance_right_env_jax(R, B, W)


def _bond_pair_buckets(chi_L: int, chi_R: int) -> tuple[int, int]:
    """Bucket `(chi_L, chi_R)`: unify small bonds `<= 32` to cut compiles, preserve asymmetry above 32."""
    hi = max(chi_L, chi_R)
    if hi <= 32:
        p = _bucket(hi, _BOND_BUCKETS)
        return p, p
    return _bucket(chi_L, _BOND_BUCKETS), _bucket(chi_R, _BOND_BUCKETS)


def advance_left_env_bucketed(L: Array, A: Array, W: Array) -> Array:
    """Bucket-padded JIT left-environment update `(bL, wL, kL) -> (bR, wR, kR)`."""
    chi_L, d, chi_R = A.shape
    D_L, D_R = W.shape[0], W.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_R), _MPO_BUCKETS)
    out = _advance_left_env_jit(
        _pad_to(L, (pL, pD, pL)),
        _pad_to(A, (pL, d, pR)),
        _pad_to(W, (pD, pD, d, d)),
    )
    return out[:chi_R, :D_R, :chi_R]


def advance_right_env_bucketed(R: Array, B: Array, W: Array) -> Array:
    """Bucket-padded JIT right-environment update `(bR, wR, kR) -> (bL, wL, kL)`."""
    chi_L, d, chi_R = B.shape
    D_L, D_R = W.shape[0], W.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_R), _MPO_BUCKETS)
    out = _advance_right_env_jit(
        _pad_to(R, (pR, pD, pR)),
        _pad_to(B, (pL, d, pR)),
        _pad_to(W, (pD, pD, d, d)),
    )
    return out[:chi_L, :D_L, :chi_L]


@partial(jax.jit, static_argnums=(6, 7))
def _expm_h2_jit(
    L: Array,
    W1: Array,
    W2: Array,
    R: Array,
    theta: Array,
    tau: Array,
    m_eff: int,
    imag_time: bool,
) -> Array:
    shape = theta.shape
    v0 = theta.reshape(-1)
    if imag_time:
        # Subtract Rayleigh shift to prevent overflow/underflow; dropped by normalization.
        hv0 = _apply_h2_jax(L, W1, W2, R, v0, shape)
        nrm2 = jnp.real(jnp.vdot(v0, v0))
        e_shift = jnp.real(jnp.vdot(v0, hv0)) / jnp.where(nrm2 > 0.0, nrm2, 1.0)
        mv = lambda v: _apply_h2_jax(L, W1, W2, R, v, shape) - e_shift * v  # noqa: E731
        out = krylov_expm_multiply(mv, v0, tau, m=m_eff, imag=False, reorth=True)
        nrm = jnp.linalg.norm(out).real
        out = out / jnp.where(nrm > 0.0, nrm, 1.0)
    else:
        mv = lambda v: _apply_h2_jax(L, W1, W2, R, v, shape)  # noqa: E731
        out = krylov_expm_multiply(mv, v0, tau, m=m_eff, imag=True, reorth=True)
    return out.reshape(shape)


@partial(jax.jit, static_argnums=(5, 6))
def _expm_h1_jit(
    L: Array,
    W: Array,
    R: Array,
    c: Array,
    tau: Array,
    m_eff: int,
    imag_time: bool,
) -> Array:
    shape = c.shape
    v0 = c.reshape(-1)
    if imag_time:
        hv0 = _apply_h1_jax(L, W, R, v0, shape)
        nrm2 = jnp.real(jnp.vdot(v0, v0))
        e_shift = jnp.real(jnp.vdot(v0, hv0)) / jnp.where(nrm2 > 0.0, nrm2, 1.0)
        mv = lambda v: _apply_h1_jax(L, W, R, v, shape) - e_shift * v  # noqa: E731
        out = krylov_expm_multiply(mv, v0, tau, m=m_eff, imag=False, reorth=True)
        nrm = jnp.linalg.norm(out).real
        out = out / jnp.where(nrm > 0.0, nrm, 1.0)
    else:
        mv = lambda v: _apply_h1_jax(L, W, R, v, shape)  # noqa: E731
        out = krylov_expm_multiply(mv, v0, tau, m=m_eff, imag=True, reorth=True)
    return out.reshape(shape)


def _expm_h2_bucketed(
    L: Array,
    W1: Array,
    W2: Array,
    R: Array,
    theta: Array,
    tau: float,
    krylov_m: int,
    imag_time: bool,
) -> Array:
    chi_L, d1, d2, chi_R = theta.shape
    D_L, D_M = W1.shape[0], W1.shape[1]
    D_R = W2.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_M, D_R), _MPO_BUCKETS)
    m_eff = min(int(krylov_m), pL * d1 * d2 * pR)
    out = _expm_h2_jit(
        _pad_to(L, (pL, pD, pL)),
        _pad_to(W1, (pD, pD, d1, d1)),
        _pad_to(W2, (pD, pD, d2, d2)),
        _pad_to(R, (pR, pD, pR)),
        _pad_to(theta, (pL, d1, d2, pR)),
        jnp.asarray(tau, dtype=jnp.float64),
        m_eff,
        imag_time,
    )
    return out[:chi_L, :, :, :chi_R]


def _expm_h1_bucketed(
    L: Array,
    W: Array,
    R: Array,
    c: Array,
    tau: float,
    krylov_m: int,
    imag_time: bool,
) -> Array:
    chi_L, d, chi_R = c.shape
    D_L, D_R = W.shape[0], W.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_R), _MPO_BUCKETS)
    m_eff = min(int(krylov_m), pL * d * pR)
    out = _expm_h1_jit(
        _pad_to(L, (pL, pD, pL)),
        _pad_to(W, (pD, pD, d, d)),
        _pad_to(R, (pR, pD, pR)),
        _pad_to(c, (pL, d, pR)),
        jnp.asarray(tau, dtype=jnp.float64),
        m_eff,
        imag_time,
    )
    return out[:chi_L, :, :chi_R]


def _split_2site_jax(
    theta: Array,
    *,
    absorb: str,
    max_bond: int,
    cutoff: float,
) -> tuple[Array, Array, float]:
    """Pure-JAX bucketed truncated SVD split of `(chi_L, d1, d2, chi_R)`."""
    chi_L, d1, d2, chi_R = theta.shape
    m_raw, n_raw = chi_L * d1, d2 * chi_R
    mat = theta.reshape(m_raw, n_raw)

    if cutoff > 0.0:
        pL, pR = _bond_pair_buckets(chi_L, chi_R)
        U_p, s_p, Vh_p = _svd_jit(_pad_to(mat, (pL * d1, d2 * pR)))
        n_sv = min(m_raw, n_raw)
        s_arr = np.asarray(s_p[:n_sv], dtype=np.float64)
        w = s_arr * s_arr
        total = float(np.sum(w))
        if total <= 0.0:
            k = 1
            trunc_err = 0.0
        else:
            tail = np.cumsum(w[::-1])[::-1]
            eff_cut = max(float(cutoff), 1e-15)
            thresh = (eff_cut ** 2) * total
            k_cut = int(np.count_nonzero(tail > thresh))
            # Also exclude numerically zero singular values (so padded vectors never leak in)
            k_nz = int(np.count_nonzero(s_arr > 1e-15 * s_arr[0]))
            k = max(1, min(int(max_bond), n_sv, k_cut, max(1, k_nz)))
            trunc_err = float(np.sum(w[k:]) / total) if k < n_sv else 0.0
        U = U_p[:m_raw, :k]
        s = s_p[:k]
        Vh = Vh_p[:k, :n_raw]
    else:
        U, s, Vh, trunc_err = _svd_truncate_jax(mat, max_bond=max_bond, cutoff=cutoff)

    chi_m = int(s.shape[0])
    if absorb == "right":
        A = U.reshape(chi_L, d1, chi_m)
        B = (s[:, None] * Vh).reshape(chi_m, d2, chi_R)
    elif absorb == "left":
        A = (U * s[None, :]).reshape(chi_L, d1, chi_m)
        B = Vh.reshape(chi_m, d2, chi_R)
    else:
        raise ValueError(f"absorb must be 'right' or 'left', got {absorb!r}.")
    return A, B, trunc_err


def _tdvp2_step_jax(
    mps: MPS,
    H_mpo: MPO,
    dt: float,
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    krylov_m: int = 20,
    imag_time: bool = False,
) -> MPS:
    """Core pure-JAX symmetric 2-site TDVP step on canonical `MPS` & `MPO`."""
    N = mps.n_sites
    if H_mpo.n_sites != N:
        raise ValueError(f"MPS ({N}) and MPO ({H_mpo.n_sites}) length mismatch.")

    if imag_time:
        use_cplx = bool(
            jnp.issubdtype(mps.dtype, jnp.complexfloating)
            or jnp.issubdtype(H_mpo.dtype, jnp.complexfloating)
        )
        dtype = jnp.complex128 if use_cplx else jnp.float64
    else:
        dtype = jnp.complex128

    psi = mps.astype(dtype).canonicalize(0).normalize()
    W = [t.astype(dtype) for t in H_mpo.tensors]
    A = list(psi.tensors)
    tau = 0.5 * float(dt)

    if N == 1:
        L0 = jnp.ones((1, 1, 1), dtype=dtype)
        R0 = jnp.ones((1, 1, 1), dtype=dtype)
        A0 = _expm_h1_bucketed(L0, W[0], R0, A[0], float(dt), krylov_m, imag_time)
        return MPS((A0,), center=0).normalize()

    # Precompute right environments R_envs[k] covering sites k+1 .. N-1 (center is at 0)
    R_envs: list[Array] = [jnp.ones((1, 1, 1), dtype=dtype)] * N
    for k in range(N - 1, 0, -1):
        R_envs[k - 1] = advance_right_env_bucketed(R_envs[k], A[k], W[k])
    L_envs: list[Array] = [jnp.ones((1, 1, 1), dtype=dtype)] * N

    # 1. Left-to-right half-sweep (+tau on 2-site, -tau on 1-site)
    for i in range(N - 1):
        theta = jnp.einsum("lsa,atr->lstr", A[i], A[i + 1])
        theta = _expm_h2_bucketed(
            L_envs[i], W[i], W[i + 1], R_envs[i + 1], theta, +tau, krylov_m, imag_time
        )
        A_new, B_new, _ = _split_2site_jax(
            theta, absorb="right", max_bond=max_bond, cutoff=cutoff
        )
        A[i] = A_new
        L_envs[i + 1] = advance_left_env_bucketed(L_envs[i], A_new, W[i])
        if i < N - 2:
            B_new = _expm_h1_bucketed(
                L_envs[i + 1], W[i + 1], R_envs[i + 1], B_new, -tau, krylov_m, imag_time
            )
        A[i + 1] = B_new

    # 2. Right-to-left half-sweep (+tau on 2-site, -tau on 1-site)
    for i in range(N - 2, -1, -1):
        theta = jnp.einsum("lsa,atr->lstr", A[i], A[i + 1])
        theta = _expm_h2_bucketed(
            L_envs[i], W[i], W[i + 1], R_envs[i + 1], theta, +tau, krylov_m, imag_time
        )
        A_new, B_new, _ = _split_2site_jax(
            theta, absorb="left", max_bond=max_bond, cutoff=cutoff
        )
        A[i + 1] = B_new
        R_envs[i] = advance_right_env_bucketed(R_envs[i + 1], B_new, W[i + 1])
        if i > 0:
            A_new = _expm_h1_bucketed(
                L_envs[i], W[i], R_envs[i], A_new, -tau, krylov_m, imag_time
            )
        A[i] = A_new

    out = MPS(tuple(A), center=0)
    return out.normalize()


def tdvp2_step(
    mps: MPS | Any,
    H_mpo: MPO | Any,
    dt: float,
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    krylov_m: int = 20,
    imag_time: bool = False,
) -> MPS | Any:
    r"""Perform one symmetric 2-site TDVP step $\exp(-i\,\mathrm{d}t\,H)|\psi\rangle$ or $\exp(-\mathrm{d}\tau\,H)|\psi\rangle$.

    Accepts either pure-JAX `(MPS, MPO)` (returning a normalized pure-JAX `MPS`
    with `center=0`) or `quimb` `(MatrixProductState, MatrixProductOperator)`
    (converting once at entry/exit and returning a normalized `quimb` MPS).
    """
    is_jax = isinstance(mps, MPS)
    jmps = mps if is_jax else MPS.from_quimb(mps)
    jmpo = H_mpo if isinstance(H_mpo, MPO) else MPO.from_quimb(H_mpo)
    with jax.enable_x64():
        out = _tdvp2_step_jax(
            jmps,
            jmpo,
            dt,
            max_bond=max_bond,
            cutoff=cutoff,
            krylov_m=krylov_m,
            imag_time=imag_time,
        )
    if is_jax:
        return out
    q_out = out.to_quimb()
    q_out.canonicalize(0, inplace=True)
    return q_out


__all__ = [
    "_BOND_BUCKETS",
    "_MPO_BUCKETS",
    "_apply_h1_jax",
    "_apply_h2_jax",
    "_bond_pair_buckets",
    "_bucket",
    "_pad_to",
    "_split_2site_jax",
    "advance_left_env_bucketed",
    "advance_right_env_bucketed",
    "tdvp2_step",
]
