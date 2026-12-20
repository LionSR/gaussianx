r"""Thin symmetric 2-site TDVP integrator directly on `quimb` MPS/MPO + `gaussianx.geometry.krylov`.

Advances a `quimb.tensor.MatrixProductState` under an arbitrary long-range
compressed `quimb.tensor.MatrixProductOperator` (homogeneous or heterogeneous
local physical dimensions) in real time ($\exp(-i H_{\mathrm{eff}} \mathrm{d}t)$,
`imag_time=False`) or imaginary time ($\exp(-H_{\mathrm{eff}} \mathrm{d}\tau)$,
`imag_time=True`) via Haegeman et al.'s symmetric 2-site TDVP splitting (`L -> R`
half-step $\mathrm{d}t / 2$, `R -> L` half-step $\mathrm{d}t / 2$).

Uses bucket-padded `@jax.jit` local Krylov exponentials backed by
`gaussianx.geometry.krylov.krylov_expm_multiply(..., reorth=True)` and
`quimb.tensor.tensor_split` for SVD bond truncation.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..geometry.krylov import krylov_expm_multiply
from .mpo_builder import _require_quimb
from .observables import extract_mpo_arrays, extract_mps_arrays

# Discrete bond buckets avoid XLA recompilation thrashing as adaptive SVD ranks vary.
_BOND_BUCKETS: tuple[int, ...] = (8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_MPO_BUCKETS: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 128, 256)


def _bucket(n: int, table: tuple[int, ...]) -> int:
    for b in table:
        if n <= b:
            return b
    b = table[-1]
    while b < n:
        b *= 2
    return b


def _bond_pair_buckets(chi_L: int, chi_R: int) -> tuple[int, int]:
    hi = max(chi_L, chi_R)
    if hi <= 32:
        p = _bucket(hi, _BOND_BUCKETS)
        return p, p
    return _bucket(chi_L, _BOND_BUCKETS), _bucket(chi_R, _BOND_BUCKETS)


def _pad_np(arr: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    if arr.shape == target_shape:
        return arr
    out = np.zeros(target_shape, dtype=arr.dtype)
    slices = tuple(slice(0, s) for s in arr.shape)
    out[slices] = arr
    return out


def _apply_h2_jax(L, W1, W2, R, theta_flat, shape):
    """Pure-JAX 2-site effective Hamiltonian action `H_2site @ theta`."""
    theta = theta_flat.reshape(shape)  # (kL, d1, d2, kR)
    x = jnp.einsum("awk,kstr->awstr", L, theta)
    x = jnp.einsum("awstr,wmus->amutr", x, W1)
    x = jnp.einsum("amutr,mvqt->avuqr", x, W2)
    out = jnp.einsum("avuqr,bvr->auqb", x, R)
    return out.reshape(-1)


def _apply_h1_jax(L, W, R, c_flat, shape):
    """Pure-JAX 1-site effective Hamiltonian action `H_1site @ C`."""
    c = c_flat.reshape(shape)  # (kL, d, kR)
    x = jnp.einsum("awk,ksr->awsr", L, c)
    x = jnp.einsum("awsr,wvus->avur", x, W)
    out = jnp.einsum("avur,bvr->aub", x, R)
    return out.reshape(-1)


@partial(jax.jit, static_argnums=(6, 7))
def _expm_h2_jit(L, W1, W2, R, theta, tau, m_eff: int, imag_time: bool):
    shape = theta.shape
    v0 = theta.reshape(-1)
    if imag_time:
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
def _expm_h1_jit(L, W, R, c, tau, m_eff: int, imag_time: bool):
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


def _expm_h2(
    L_np: np.ndarray,
    W1_np: np.ndarray,
    W2_np: np.ndarray,
    R_np: np.ndarray,
    theta_np: np.ndarray,
    tau: float,
    krylov_m: int,
    imag_time: bool,
) -> np.ndarray:
    """Apply local 2-site real- or imaginary-time exponential via bucket-padded JAX Krylov."""
    chi_L, d1, d2, chi_R = theta_np.shape
    D_L, D_M, D_R = W1_np.shape[0], W1_np.shape[1], W2_np.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_M, D_R), _MPO_BUCKETS)
    m_eff = min(int(krylov_m), pL * d1 * d2 * pR)
    np_dtype = theta_np.dtype
    with jax.enable_x64():
        out = _expm_h2_jit(
            jnp.asarray(_pad_np(L_np, (pL, pD, pL))),
            jnp.asarray(_pad_np(W1_np, (pD, pD, d1, d1))),
            jnp.asarray(_pad_np(W2_np, (pD, pD, d2, d2))),
            jnp.asarray(_pad_np(R_np, (pR, pD, pR))),
            jnp.asarray(_pad_np(theta_np, (pL, d1, d2, pR))),
            jnp.asarray(tau, dtype=jnp.float64),
            m_eff,
            imag_time,
        )
    return np.asarray(out[:chi_L, :, :, :chi_R], dtype=np_dtype)


def _expm_h1(
    L_np: np.ndarray,
    W_np: np.ndarray,
    R_np: np.ndarray,
    c_np: np.ndarray,
    tau: float,
    krylov_m: int,
    imag_time: bool,
) -> np.ndarray:
    """Apply local 1-site real- or imaginary-time exponential via bucket-padded JAX Krylov."""
    chi_L, d, chi_R = c_np.shape
    D_L, D_R = W_np.shape[0], W_np.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_R), _MPO_BUCKETS)
    m_eff = min(int(krylov_m), pL * d * pR)
    np_dtype = c_np.dtype
    with jax.enable_x64():
        out = _expm_h1_jit(
            jnp.asarray(_pad_np(L_np, (pL, pD, pL))),
            jnp.asarray(_pad_np(W_np, (pD, pD, d, d))),
            jnp.asarray(_pad_np(R_np, (pR, pD, pR))),
            jnp.asarray(_pad_np(c_np, (pL, d, pR))),
            jnp.asarray(tau, dtype=jnp.float64),
            m_eff,
            imag_time,
        )
    return np.asarray(out[:chi_L, :, :chi_R], dtype=np_dtype)


def _advance_left_env(
    L_np: np.ndarray, A_np: np.ndarray, W_np: np.ndarray, *, einsum=np.einsum
) -> np.ndarray:
    """Contract one left-isometric site tensor `(chi_L, d, chi_R)` into `L_np(bL, wL, kL)`."""
    t = einsum("awk,ksr->awsr", L_np, A_np)
    t = einsum("awsr,wmus->amur", t, W_np)
    return einsum("aub,amur->bmr", A_np.conj(), t)


def _advance_right_env(
    R_np: np.ndarray, B_np: np.ndarray, W_np: np.ndarray, *, einsum=np.einsum
) -> np.ndarray:
    """Contract one right-isometric site tensor `(chi_L, d, chi_R)` into `R_np(bR, wR, kR)`."""
    t = einsum("ksr,bvr->ksbv", B_np, R_np)
    t = einsum("ksbv,mvus->kmbu", t, W_np)
    return einsum("aub,kmbu->amk", B_np.conj(), t)


def _svd_split_2site(
    theta: np.ndarray,
    *,
    absorb: str,
    max_bond: int,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Truncated SVD split of `(chi_L, d1, d2, chi_R)` via `quimb.tensor.tensor_split`."""
    qtn = _require_quimb()
    t = qtn.Tensor(theta, inds=("l", "d1", "d2", "r"))
    t_l, t_r = qtn.tensor_split(
        t,
        ("l", "d1"),
        absorb=absorb,
        max_bond=int(max_bond),
        cutoff=float(cutoff) * float(cutoff) if cutoff > 0.0 else 0.0,
        cutoff_mode="rsum2",
        bond_ind="m",
    )
    return (
        np.asarray(t_l.transpose("l", "d1", "m").data),
        np.asarray(t_r.transpose("m", "d2", "r").data),
    )


@partial(jax.jit, static_argnames=("krylov_m",))
def _tdvp2_scan(A, W, dt, krylov_m: int):
    r"""Symmetric real-time TDVP on a fixed-width, zero-padded open chain.

    A has shape (N, chi, 2, chi) and is right canonical about site zero;
    inactive bond sectors are zero. Both open state indices are zero.
    W has shape (N, D, D, 2, 2) with local (bra, ket) order, entering at
    zero and exiting at D-1. Return the normalized state in the same gauge.
    Only the Krylov dimension and array shapes are static.
    """
    n, chi, d, _ = A.shape
    D = W.shape[1]
    if (
        n < 1
        or chi < 1
        or D < 1
        or d != 2
        or A.shape[-1] != chi
        or W.shape != (n, D, D, d, d)
    ):
        raise ValueError("Expected (N, chi, 2, chi) and (N, D, D, 2, 2) padded chains")
    if krylov_m < 1:
        raise ValueError("krylov_m must be positive")
    dtype = jnp.result_type(A, W, 1j)
    A = jnp.asarray(A, dtype=dtype)
    W = jnp.asarray(W, dtype=dtype)
    dt = jnp.asarray(dt, dtype=A.real.dtype)
    edge = jnp.arange(chi) == 0
    empty = jnp.zeros((chi, D, chi), dtype=dtype)
    left = (empty.at[0, 0, 0].set(1), edge)
    right = (empty.at[0, -1, 0].set(1), edge)
    m1 = min(krylov_m, d * chi**2)
    m2 = min(krylov_m, d**2 * chi**2)
    if n == 1:
        center = _expm_h1_jit(left[0], W[0], right[0], A[0], dt, m1, False)
        return (center / jnp.linalg.norm(center))[None]

    qtn = _require_quimb()
    tau = dt / 2

    def build_right(env, site):
        b, w = site
        env = _advance_right_env(env, b, w, einsum=jnp.einsum)
        return env, env

    # Right bases outside bonds (i, i+1) include sites i+2 through n-1.
    _, envs = jax.lax.scan(build_right, right[0], (A[2:], W[2:]), reverse=True)
    bases = (
        jnp.concatenate((envs, right[0][None])),
        jnp.concatenate((jnp.any(A[2:] != 0, axis=(2, 3)), edge[None])),
    )

    def bond(carry, site, *, reverse):
        near, center = carry
        neighbor, w1, w2, far, last = site
        (L, lmask), (R, rmask) = (far, near) if reverse else (near, far)
        a, b = (neighbor, center) if reverse else (center, neighbor)
        theta = jnp.einsum("lsa,atr->lstr", a, b)
        theta = _expm_h2_jit(L, w1, w2, R, theta, tau, m2, False)
        tensor = qtn.Tensor(theta, inds=("l", "s", "t", "r"))
        u, s, vh = qtn.tensor_split(
            tensor,
            ("l", "s"),
            get="arrays",
            method="svd",
            absorb=None,
            cutoff=0.0,
            max_bond=chi,
        )
        # A padded SVD can complete its null space with vectors outside the
        # physical chain. Neither those vectors nor padding on the outer legs
        # may be projected into the next effective Hamiltonian.
        active = s > s[0] * (2 * chi * jnp.finfo(s.dtype).eps)
        u = jnp.where(lmask[:, None, None] & active[None, None, :], u, 0)
        vh = jnp.where(active[:, None, None] & rmask[None, None, :], vh, 0)
        if reverse:
            iso, center = vh, u * s
            env = _advance_right_env(R, iso, w2, einsum=jnp.einsum)
            args = L, w1, env
        else:
            iso, center = u, s[:, None, None] * vh
            env = _advance_left_env(L, iso, w1, einsum=jnp.einsum)
            args = env, w2, R
        center = jax.lax.cond(
            last, lambda c: c, lambda c: _expm_h1_jit(*args, c, -tau, m1, False), center
        )
        # Retain the environment *before* this split for the opposite pass.
        return ((env, active), center), (near, iso)

    i = jnp.arange(n - 1)
    (_, center), (bases, sites) = jax.lax.scan(
        partial(bond, reverse=False),
        (left, A[0]),
        (A[1:], W[:-1], W[1:], bases, i == n - 2),
    )
    (_, center), (_, sites) = jax.lax.scan(
        partial(bond, reverse=True),
        (right, center),
        (sites, W[:-1], W[1:], bases, i == 0),
        reverse=True,
    )
    return jnp.concatenate(((center / jnp.linalg.norm(center))[None], sites))


def tdvp2_step(
    mps: Any,
    H_mpo: Any,
    dt: float,
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    krylov_m: int = 20,
    krylov_dim: int | None = None,
    imag_time: bool = False,
) -> Any:
    r"""Perform one symmetric 2-site TDVP step directly on a `quimb` MPS and MPO.

    Computes $\exp(-i\,\mathrm{d}t\,H_{\mathrm{MPO}})|\psi\rangle$ when
    `imag_time=False` (real time) or renormalized
    $\exp(-\mathrm{d}\tau\,H_{\mathrm{MPO}})|\psi\rangle$ when `imag_time=True`
    (imaginary time), executing an `L -> R` half-step of $\mathrm{d}t / 2$
    followed by an `R -> L` half-step of $\mathrm{d}t / 2$. Supports arbitrary
    homogeneous or heterogeneous local physical dimensions without mutating inputs.
    """
    qtn = _require_quimb()
    N = mps.L
    if H_mpo.L != N:
        raise ValueError(f"MPS ({N}) and MPO ({H_mpo.L}) length mismatch.")

    m_krylov = int(krylov_m if krylov_dim is None else krylov_dim)
    A_raw = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    W_raw = extract_mpo_arrays(H_mpo)

    if imag_time:
        use_cplx = any(np.iscomplexobj(a) for a in A_raw) or any(
            np.iscomplexobj(w) for w in W_raw
        )
        np_dtype = np.complex128 if use_cplx else np.float64
    else:
        np_dtype = np.complex128

    A = [a.astype(np_dtype, copy=True) for a in A_raw]
    W = [w.astype(np_dtype, copy=False) for w in W_raw]

    if N == 1:
        L0 = np.ones((1, 1, 1), dtype=np_dtype)
        R0 = np.ones((1, 1, 1), dtype=np_dtype)
        A0 = _expm_h1(L0, W[0], R0, A[0], float(dt), m_krylov, imag_time)
        v0 = A0[0, :, 0]
        nrm = float(np.linalg.norm(v0))
        if nrm > 0.0:
            v0 = v0 / nrm
        return qtn.MatrixProductState([v0], shape="lrp")

    tau = 0.5 * float(dt)

    # Precompute right environments R_envs[k] covering sites k+1 .. N-1 (center starts at 0)
    R_envs: list[np.ndarray] = [np.ones((1, 1, 1), dtype=np_dtype)] * N
    for k in range(N - 1, 0, -1):
        R_envs[k - 1] = _advance_right_env(R_envs[k], A[k], W[k])
    L_envs: list[np.ndarray] = [np.ones((1, 1, 1), dtype=np_dtype)] * N

    # 1. Left-to-right half-sweep (+tau on 2-site, -tau on interior 1-site)
    for i in range(N - 1):
        theta = np.einsum("lsa,atr->lstr", A[i], A[i + 1])
        theta = _expm_h2(
            L_envs[i], W[i], W[i + 1], R_envs[i + 1], theta, +tau, m_krylov, imag_time
        )
        A_new, B_new = _svd_split_2site(
            theta, absorb="right", max_bond=max_bond, cutoff=cutoff
        )
        A[i] = A_new
        L_envs[i + 1] = _advance_left_env(L_envs[i], A_new, W[i])
        if i < N - 2:
            B_new = _expm_h1(
                L_envs[i + 1], W[i + 1], R_envs[i + 1], B_new, -tau, m_krylov, imag_time
            )
        A[i + 1] = B_new

    # 2. Right-to-left half-sweep (+tau on 2-site, -tau on interior 1-site)
    for i in range(N - 2, -1, -1):
        theta = np.einsum("lsa,atr->lstr", A[i], A[i + 1])
        theta = _expm_h2(
            L_envs[i], W[i], W[i + 1], R_envs[i + 1], theta, +tau, m_krylov, imag_time
        )
        A_new, B_new = _svd_split_2site(
            theta, absorb="left", max_bond=max_bond, cutoff=cutoff
        )
        A[i + 1] = B_new
        R_envs[i] = _advance_right_env(R_envs[i + 1], B_new, W[i + 1])
        if i > 0:
            A_new = _expm_h1(
                L_envs[i], W[i], R_envs[i], A_new, -tau, m_krylov, imag_time
            )
        A[i] = A_new

    # Normalize at orthogonality center 0 and wrap directly as quimb MatrixProductState
    nrm0 = float(np.linalg.norm(A[0]))
    if nrm0 > 0.0:
        A[0] = A[0] / nrm0

    q_arrays = [A[0][0].transpose(1, 0)]  # (chi_R, d_0) for shape='lrp'
    for k in range(1, N - 1):
        q_arrays.append(A[k].transpose(0, 2, 1))  # (chi_L, chi_R, d_k) for shape='lrp'
    q_arrays.append(A[N - 1][:, :, 0])  # (chi_L, d_{N-1}) for shape='lrp'

    out = qtn.MatrixProductState(q_arrays, shape="lrp")
    out.canonicalize(0, inplace=True)
    return out


__all__ = ["tdvp2_step"]
