r"""Overlap and Hamiltonian matrices over the branches of a `GaussianSum`.

Holds the pairwise matrices $S_{ab}$ and $H_{ab}$ (`hamiltonian_matrix`), the
row of elements against one new branch (`row_matrix_elements`), and their
symmetry-projected variants summed over permutation images and an optional
spin flip (`projected_hamiltonian_matrix`, `projected_row_matrix_elements`).
"""

from __future__ import annotations

from typing import Any

import jax
from jax import Array, lax
import jax.numpy as jnp

from ...vqs.gaussian import BosonKet
from ...vqs.gaussian_sum import (
    GaussianSum,
    SlaterKet,
    _apply_symmetry_perms,
    _normalize_boson_ket,
    _normalize_symmetry_weights,
    _pairwise_batched,
    _pairwise_map,
)
from ...vqs.slater import SpinSlater
from .words import _overlap_and_matrix_element


def hamiltonian_matrix(
    operator: Any,
    state: GaussianSum,
    *,
    chunk_size: int | None = None,
    hermitian: bool = False,
) -> tuple[Array, Array]:
    r"""Compute the `(M, M)` overlap and operator matrices `(S_mat, H_mat)` for a `GaussianSum`.

    Evaluates the branch pairs in a single factorization pass via batched dispatch (for
    `SlaterKet`/`SpinSlater`, avoiding `vmap` over `lax.cond`) or `jax.vmap` (with optional
    `chunk_size` chunking). For a Hermitian `operator`, `hermitian=True` evaluates only the
    $M(M+1)/2$ pairs $a \le b$ and fills $H_{ba} = H_{ab}^*$.
    """
    mapper = _pairwise_batched if isinstance(state.branches, (SlaterKet, SpinSlater)) else _pairwise_map
    S_mat, H_mat = mapper(
        lambda a, b: _overlap_and_matrix_element(operator, a, b),
        state.branches,
        chunk_size=chunk_size,
        hermitian=hermitian,
    )
    S_mat = 0.5 * (S_mat + S_mat.conj().mT)
    return S_mat, H_mat


def row_matrix_elements(
    operator: Any,
    state: GaussianSum,
    new_branch: Any,
) -> tuple[Array, Array]:
    r"""Compute the `(M,)` overlap and operator column `(s_vec, h_vec)` against `new_branch` in $O(M)$ evaluations.

    Returns `s_vec[a] = <a | new_branch>` and `h_vec[a] = <a | operator | new_branch>`,
    enabling $O(M N^3)$ incremental subspace updates during greedy FED growth.
    """
    nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
    if isinstance(state.branches, (SlaterKet, SpinSlater)):
        nb_b = jax.tree.map(lambda x: x[None, ...], nb)
        return _overlap_and_matrix_element(operator, state.branches, nb_b)
    return jax.vmap(lambda a: _overlap_and_matrix_element(operator, a, nb))(state.branches)


def projected_hamiltonian_matrix(
    operator: Any,
    state: GaussianSum,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> tuple[Array, Array]:
    r"""Compute $O(M^2 Q)$ symmetry-projected overlap and operator matrices `(S_proj, H_proj)` for a `GaussianSum`.

    Using $\hat{P}_G = \sum_q \tilde{w}_q \hat{U}(g_q)$ with $\hat{P}_G^2 = \hat{P}_G = \hat{P}_G^\dagger$
    and $[H, \hat{U}(g_q)] = 0$:

    $$
    S^{\mathrm{proj}}_{ab} = \sum_q \tilde{w}_q \langle a | \hat{U}(g_q) | b \rangle,
    \qquad
    H^{\mathrm{proj}}_{ab} = \sum_q \tilde{w}_q \langle a | \hat{O} \hat{U}(g_q) | b \rangle.
    $$
    """
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    branches = state.branches
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(branches)))
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    transformed = jax.vmap(lambda b: _apply_symmetry_perms(b, p_arr, spin_flip=spin_flip))(branches)

    if isinstance(branches, (SlaterKet, SpinSlater)):
        m = state.n_branches
        q_n = int(w_q.shape[0])
        idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")
        ia, ib = idx_a.ravel(), idx_b.ravel()
        total = m * m

        def _eval_chunk(ia_c, ib_c):
            c_n = ia_c.shape[0]
            a_c = jax.tree.map(
                lambda x: jnp.broadcast_to(x[ia_c][:, None, ...], (c_n, q_n, *x.shape[1:])).reshape(
                    (c_n * q_n, *x.shape[1:])
                ),
                branches,
            )
            b_c = jax.tree.map(lambda x: x[ib_c].reshape((c_n * q_n, *x.shape[2:])), transformed)
            sq, hq = _overlap_and_matrix_element(operator, a_c, b_c)
            return jnp.sum(w_q * sq.reshape((c_n, q_n)), axis=-1), jnp.sum(
                w_q * hq.reshape((c_n, q_n)), axis=-1
            )

        if chunk_size is None or int(chunk_size) >= total:
            s_flat, h_flat = _eval_chunk(ia, ib)
        else:
            cs = int(chunk_size)
            if cs < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
            n_chunks = (total + cs - 1) // cs
            pad = n_chunks * cs - total
            if pad:
                z = jnp.zeros((pad,), dtype=ia.dtype)
                ia, ib = jnp.concatenate((ia, z)), jnp.concatenate((ib, z))
            _, (s_ch, h_ch) = lax.scan(
                lambda _, idx: (None, _eval_chunk(idx[0], idx[1])),
                None,
                (ia.reshape((n_chunks, cs)), ib.reshape((n_chunks, cs))),
            )
            s_flat = s_ch.reshape((n_chunks * cs,))[:total]
            h_flat = h_ch.reshape((n_chunks * cs,))[:total]
        S_p, H_p = s_flat.reshape((m, m)), h_flat.reshape((m, m))
        S_p = 0.5 * (S_p + S_p.conj().mT)
        H_p = 0.5 * (H_p + H_p.conj().mT)
        return S_p, H_p

    def _pair_sh(a, b_imgs):
        sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(b_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

    if chunk_size is None:
        S_p, H_p = jax.vmap(lambda a: jax.vmap(lambda bt: _pair_sh(a, bt))(transformed))(branches)
    else:
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        m = state.n_branches
        idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")

        def _eval_pair(pair):
            ia, ib = pair
            a = jax.tree.map(lambda x: x[ia], branches)
            bt = jax.tree.map(lambda x: x[ib], transformed)
            return _pair_sh(a, bt)

        s_flat, h_flat = jax.lax.map(_eval_pair, (idx_a.ravel(), idx_b.ravel()), batch_size=cs)
        S_p = s_flat.reshape((m, m))
        H_p = h_flat.reshape((m, m))

    S_p = 0.5 * (S_p + S_p.conj().mT)
    H_p = 0.5 * (H_p + H_p.conj().mT)
    return S_p, H_p


def projected_row_matrix_elements(
    operator: Any,
    state: GaussianSum,
    new_branch: Any,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
) -> tuple[Array, Array, Array, Array]:
    r"""Compute $O(M Q)$ symmetry-projected column `(s_vec, h_vec)` and diagonal `(s_diag, h_diag)` against `new_branch`."""
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(state.branches)))
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    nb_imgs = _apply_symmetry_perms(nb, p_arr, spin_flip=spin_flip)

    if isinstance(state.branches, (SlaterKet, SpinSlater)):
        m = state.n_branches
        q_n = int(w_q.shape[0])
        a_flat = jax.tree.map(
            lambda x: jnp.broadcast_to(x[:, None, ...], (m, q_n, *x.shape[1:])).reshape(
                (m * q_n, *x.shape[1:])
            ),
            state.branches,
        )
        b_flat = jax.tree.map(
            lambda x: jnp.broadcast_to(x[None, ...], (m, q_n, *x.shape[1:])).reshape(
                (m * q_n, *x.shape[1:])
            ),
            nb_imgs,
        )
        sq, hq = _overlap_and_matrix_element(operator, a_flat, b_flat)
        s_vec = jnp.sum(w_q * sq.reshape((m, q_n)), axis=-1)
        h_vec = jnp.sum(w_q * hq.reshape((m, q_n)), axis=-1)
        sd_q, hd_q = _overlap_and_matrix_element(
            operator, jax.tree.map(lambda x: x[None, ...], nb), nb_imgs
        )
        return s_vec, h_vec, jnp.sum(w_q * sd_q), jnp.sum(w_q * hd_q)

    def _pair_sh(a):
        sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(nb_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

    s_vec, h_vec = jax.vmap(_pair_sh)(state.branches)
    s_diag, h_diag = _pair_sh(nb)
    return s_vec, h_vec, s_diag, h_diag
