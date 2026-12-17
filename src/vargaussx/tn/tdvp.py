r"""Symmetric 2-site TDVP integrator on `quimb.tensor.MovingEnvironment` + `vargaussx.geometry.krylov`.

Advances an MPS under an arbitrary long-range compressed MPO via Haegeman et al.'s
symmetric 2-site TDVP splitting (`L -> R` half-step $\mathrm{d}t / 2$, `R -> L`
half-step $\mathrm{d}t / 2$) using `vargaussx.geometry.krylov.krylov_expm_multiply`
for exact Krylov matrix-exponential actions with zero extra dependencies.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..geometry.krylov import krylov_expm_multiply
from .mpo_builder import _require_quimb, transpose_mpo_phys


def _extract_env_3(
    env_t: Any,
    b_ind: str | None,
    h_ind: str | None,
    k_ind: str | None,
) -> np.ndarray:
    """Return environment tensor of canonical shape `(chi_bra, D_mpo, chi_ket)`."""
    if b_ind is None or h_ind is None or k_ind is None:
        return np.ones((1, 1, 1), dtype=np.complex128)
    return np.asarray(env_t.transpose(b_ind, h_ind, k_ind).data, dtype=np.complex128)


def _extract_w_4(
    w_t: Any,
    h_l: str | None,
    h_r: str | None,
    b_p: str,
    k_p: str,
) -> np.ndarray:
    """Return MPO site tensor of canonical shape `(D_L, D_R, d_bra, d_ket)`."""
    perm = [ind for ind in (h_l, h_r, b_p, k_p) if ind is not None]
    arr = np.asarray(w_t.transpose(*perm).data, dtype=np.complex128)
    if h_l is None:
        arr = arr[None, :, :, :]
    if h_r is None:
        arr = arr[:, None, :, :]
    return arr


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


@partial(jax.jit, static_argnums=(6,))
def _expm_h2_jit(L, W1, W2, R, theta, tau, m_eff: int):
    shape = theta.shape
    out = krylov_expm_multiply(
        lambda v: _apply_h2_jax(L, W1, W2, R, v, shape),
        theta.reshape(-1),
        tau,
        m=m_eff,
        imag=True,
    )
    return out.reshape(shape)


@partial(jax.jit, static_argnums=(5,))
def _expm_h1_jit(L, W, R, c, tau, m_eff: int):
    shape = c.shape
    out = krylov_expm_multiply(
        lambda v: _apply_h1_jax(L, W, R, v, shape),
        c.reshape(-1),
        tau,
        m=m_eff,
        imag=True,
    )
    return out.reshape(shape)


def _expm_h2(L_np, W1_np, W2_np, R_np, theta_np, tau: float, krylov_m: int) -> np.ndarray:
    """Apply `exp(-i * tau * H_2site)` via compiled `vargaussx.geometry.krylov.krylov_expm_multiply`."""
    m_eff = min(int(krylov_m), int(theta_np.size))
    with jax.enable_x64():
        out = _expm_h2_jit(
            jnp.asarray(L_np, dtype=jnp.complex128),
            jnp.asarray(W1_np, dtype=jnp.complex128),
            jnp.asarray(W2_np, dtype=jnp.complex128),
            jnp.asarray(R_np, dtype=jnp.complex128),
            jnp.asarray(theta_np, dtype=jnp.complex128),
            jnp.asarray(tau, dtype=jnp.float64),
            m_eff,
        )
    return np.asarray(out, dtype=np.complex128)


def _expm_h1(L_np, W_np, R_np, c_np, tau: float, krylov_m: int) -> np.ndarray:
    """Apply `exp(-i * tau * H_1site)` via compiled `vargaussx.geometry.krylov.krylov_expm_multiply`."""
    m_eff = min(int(krylov_m), int(c_np.size))
    with jax.enable_x64():
        out = _expm_h1_jit(
            jnp.asarray(L_np, dtype=jnp.complex128),
            jnp.asarray(W_np, dtype=jnp.complex128),
            jnp.asarray(R_np, dtype=jnp.complex128),
            jnp.asarray(c_np, dtype=jnp.complex128),
            jnp.asarray(tau, dtype=jnp.float64),
            m_eff,
        )
    return np.asarray(out, dtype=np.complex128)


def _advance_left_env(L_np: np.ndarray, A_np: np.ndarray, W_np: np.ndarray) -> np.ndarray:
    """Contract one left-isometric site tensor `(chi_L, d, chi_R)` into `L_np(bL, wL, kL)`."""
    t = np.einsum("awk,ksr->awsr", L_np, A_np)
    t = np.einsum("awsr,wmus->amur", t, W_np)
    return np.einsum("aub,amur->bmr", A_np.conj(), t)


def _advance_right_env(R_np: np.ndarray, B_np: np.ndarray, W_np: np.ndarray) -> np.ndarray:
    """Contract one right-isometric site tensor `(chi_L, d, chi_R)` into `R_np(bR, wR, kR)`."""
    t = np.einsum("ksr,bvr->ksbv", B_np, R_np)
    t = np.einsum("ksbv,mvus->kmbu", t, W_np)
    return np.einsum("aub,kmbu->amk", B_np.conj(), t)


def _svd_split_2site(
    theta: np.ndarray,
    *,
    absorb: str,
    max_bond: int,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Truncated SVD split of `(chi_L, d1, d2, chi_R)` into `((chi_L, d1, chi_M), (chi_M, d2, chi_R))`."""
    chi_L, d1, d2, chi_R = theta.shape
    mat = theta.reshape(chi_L * d1, d2 * chi_R)
    U, s, Vh = np.linalg.svd(mat, full_matrices=False)
    if s.size > 1:
        s_norm2 = float(np.sum(s * s))
        if cutoff > 0.0 and s_norm2 > 0.0:
            # Keep smallest prefix whose discarded tail weight <= cutoff^2 * s_norm2 (or keep >= 1)
            cum_rev = np.cumsum((s[::-1]) ** 2)[::-1]
            # tail_err[k] = sum_{j >= k} s_j^2; keep up to k where tail <= cutoff * s_norm2
            keep_mask = s > cutoff * s[0]
            k_cut = int(np.sum(keep_mask))
            if k_cut < 1:
                k_cut = 1
            # Also check squared-weight criterion never drops significant norm
            if k_cut < s.size and cum_rev[k_cut] > (cutoff**2) * s_norm2:
                k_cut = int(np.searchsorted(-cum_rev, -((cutoff**2) * s_norm2), side="left")) + 1
            k_keep = min(max(k_cut, 1), max_bond, s.size)
        else:
            k_keep = min(max_bond, s.size)
    else:
        k_keep = 1

    U = U[:, :k_keep]
    s = s[:k_keep]
    Vh = Vh[:k_keep, :]

    if absorb == "right":
        L_arr = U.reshape(chi_L, d1, k_keep)
        R_arr = (s[:, None] * Vh).reshape(k_keep, d2, chi_R)
    else:
        L_arr = (U * s[None, :]).reshape(chi_L, d1, k_keep)
        R_arr = Vh.reshape(k_keep, d2, chi_R)
    return L_arr, R_arr


def _bond_ind(tn: Any, i: int, j: int) -> str:
    return next(iter(set(tn[i].inds) & set(tn[j].inds)))


def _tdvp2_half_sweep(
    k: Any,
    b: Any,
    ham_T: Any,
    tau: float,
    *,
    direction: str,
    max_bond: int,
    cutoff: float,
    krylov_m: int,
) -> None:
    """Perform one 2-site TDVP half-sweep (`direction='right'` or `'left'`) in place on `(k, b)`."""
    qtn = _require_quimb()
    N = k.L
    begin = "left" if direction == "right" else "right"
    me = qtn.MovingEnvironment(b | ham_T | k, begin=begin, bsz=2)
    sites = range(N - 1) if direction == "right" else range(N - 2, -1, -1)

    for i in sites:
        me.move_to(i)
        eff = me()

        k_l = _bond_ind(k, i - 1, i) if i > 0 else None
        b_l = _bond_ind(b, i - 1, i) if i > 0 else None
        h_l = _bond_ind(ham_T, i - 1, i) if i > 0 else None

        k_r = _bond_ind(k, i + 1, i + 2) if i < N - 2 else None
        b_r = _bond_ind(b, i + 1, i + 2) if i < N - 2 else None
        h_r = _bond_ind(ham_T, i + 1, i + 2) if i < N - 2 else None

        k_m = _bond_ind(k, i, i + 1)
        b_m = _bond_ind(b, i, i + 1)
        h_m = _bond_ind(ham_T, i, i + 1)

        k_p1, k_p2 = k.site_ind(i), k.site_ind(i + 1)
        b_p1, b_p2 = b.site_ind(i), b.site_ind(i + 1)

        L_env = _extract_env_3(eff["_LEFT"], b_l, h_l, k_l)
        R_env = _extract_env_3(eff["_RIGHT"], b_r, h_r, k_r)
        W1 = _extract_w_4(ham_T[i], h_l, h_m, b_p1, k_p1)
        W2 = _extract_w_4(ham_T[i + 1], h_m, h_r, b_p2, k_p2)

        # Extract current 2-site tensor theta of shape (chi_L, d1, d2, chi_R)
        t12 = k[i] @ k[i + 1]
        k_inds_2 = [ind for ind in (k_l, k_p1, k_p2, k_r) if ind is not None]
        theta = np.asarray(t12.transpose(*k_inds_2).data, dtype=np.complex128)
        if k_l is None:
            theta = theta[None, :, :, :]
        if k_r is None:
            theta = theta[:, :, :, None]

        # 1. Forward 2-site evolution by +tau
        theta_evolved = _expm_h2(L_env, W1, W2, R_env, theta, +tau, krylov_m)
        A_new, B_new = _svd_split_2site(
            theta_evolved, absorb=direction, max_bond=max_bond, cutoff=cutoff
        )

        # 2. Backward 1-site evolution by -tau on shared interior site
        if direction == "right" and i < N - 2:
            L_next = _advance_left_env(L_env, A_new, W1)
            B_new = _expm_h1(L_next, W2, R_env, B_new, -tau, krylov_m)
        elif direction == "left" and i > 0:
            R_next = _advance_right_env(R_env, B_new, W2)
            A_new = _expm_h1(L_env, W1, R_next, A_new, -tau, krylov_m)

        # 3. Write updated site tensors back into k and b (updating MovingEnvironment's virtual TN)
        k_inds_i = [ind for ind in (k_l, k_p1, k_m) if ind is not None]
        b_inds_i = [ind for ind in (b_l, b_p1, b_m) if ind is not None]
        A_store = A_new[0] if k_l is None else A_new

        k_inds_ip1 = [ind for ind in (k_m, k_p2, k_r) if ind is not None]
        b_inds_ip1 = [ind for ind in (b_m, b_p2, b_r) if ind is not None]
        B_store = B_new[:, :, 0] if k_r is None else B_new

        k[i].modify(data=A_store, inds=tuple(k_inds_i))
        b[i].modify(data=A_store.conj(), inds=tuple(b_inds_i))
        k[i + 1].modify(data=B_store, inds=tuple(k_inds_ip1))
        b[i + 1].modify(data=B_store.conj(), inds=tuple(b_inds_ip1))


def tdvp2_step(
    mps: Any,
    H_mpo: Any,
    dt: float,
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    krylov_m: int = 20,
) -> Any:
    r"""Perform one symmetric 2-site TDVP step $\exp(-i\,\mathrm{d}t\,H_{\mathrm{MPO}})|\psi\rangle$.

    Executes an `L -> R` half-step of $\mathrm{d}t / 2$ followed by an `R -> L`
    half-step of $\mathrm{d}t / 2$, returning a new right-canonical normalized
    `quimb.tensor.MatrixProductState` without mutating the input.
    """
    k = mps.copy()
    k.astype_("complex128")
    k.canonicalize(0, inplace=True)
    nrm0 = float(np.real(k.norm()))
    if nrm0 > 0.0:
        k[0].modify(data=k[0].data / nrm0)

    b = k.H
    ham_T = transpose_mpo_phys(H_mpo)
    ham_T.astype_("complex128")
    k.add_tag("_KET")
    b.add_tag("_BRA")
    ham_T.add_tag("_HAM")
    k.align_(ham_T, b)

    tau = 0.5 * float(dt)
    _tdvp2_half_sweep(
        k, b, ham_T, tau, direction="right", max_bond=max_bond, cutoff=cutoff, krylov_m=krylov_m
    )
    _tdvp2_half_sweep(
        k, b, ham_T, tau, direction="left", max_bond=max_bond, cutoff=cutoff, krylov_m=krylov_m
    )

    # Strip temporary TDVP tags and normalize
    out = k.copy()
    out.drop_tags("_KET")
    nrm_out = float(np.real(out.norm()))
    if nrm_out > 0.0:
        out[0].modify(data=out[0].data / nrm_out)
    return out


__all__ = ["tdvp2_step"]
