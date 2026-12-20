r"""Overlap and Hamiltonian matrices over the branches of a `GaussianSum`.

Holds the pairwise matrices $S_{ab}$ and $H_{ab}$ (`hamiltonian_matrix`), the
row of elements against one new branch (`row_matrix_elements`), and their
symmetry-projected variants summed over permutation images and an optional
spin flip (`projected_hamiltonian_matrix`, `projected_row_matrix_elements`).
"""

from __future__ import annotations

from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from ...vqs.gaussian import BosonKet
from ...vqs.gaussian_sum import GaussianSum, SlaterKet, SymmetryProjector
from ...vqs.gaussian_sum.branches import (
    _normalize_boson_ket,
    _pairwise_batched,
    _pairwise_map,
)
from ...vqs.gaussian_sum.projection import (
    _apply_symmetry_perms,
    _normalize_symmetry_weights,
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


def _symmetry_images(symmetry: Array | SymmetryProjector, weights, spin_flip: bool, ref_dtype):
    r"""Return `(images, w_q)`: the map from one branch to its `Q` images, and the projector weights."""
    if isinstance(symmetry, SymmetryProjector):
        if weights is not None or spin_flip:
            raise ValueError("A SymmetryProjector carries its own weights; pass neither `weights` nor `spin_flip`.")
        return symmetry.images, symmetry.weights.astype(jnp.result_type(symmetry.weights, ref_dtype))
    p_arr = jnp.asarray(symmetry, dtype=jnp.int32)
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    return (lambda b: _apply_symmetry_perms(b, p_arr, spin_flip=spin_flip)), w_q


def projected_hamiltonian_matrix(
    operator: Any,
    state: GaussianSum,
    perms: Array | SymmetryProjector,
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

    `perms` is an inverse site-permutation table `(Q, N)` with optional `weights` and
    `spin_flip`, or a `SymmetryProjector` (spin rotations times permutations).
    """
    branches = state.branches
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(branches)))
    images, w_q = _symmetry_images(perms, weights, spin_flip, ref_dtype)
    transformed = jax.vmap(images)(branches)

    if isinstance(branches, (SlaterKet, SpinSlater)):
        q_n = int(w_q.shape[0])

        def _pair_sh(a_c, b_imgs):
            # batched dispatch: flatten the (pair, image) axes into one batch, then sum over images
            c_n = jax.tree.leaves(a_c)[0].shape[0]
            a_q = jax.tree.map(
                lambda x: jnp.broadcast_to(x[:, None], (c_n, q_n, *x.shape[1:])).reshape(
                    (c_n * q_n, *x.shape[1:])
                ),
                a_c,
            )
            b_q = jax.tree.map(lambda x: x.reshape((c_n * q_n, *x.shape[2:])), b_imgs)
            sq, hq = _overlap_and_matrix_element(operator, a_q, b_q)
            return jnp.sum(w_q * sq.reshape((c_n, q_n)), axis=-1), jnp.sum(
                w_q * hq.reshape((c_n, q_n)), axis=-1
            )

        mapper = _pairwise_batched
    else:

        def _pair_sh(a, b_imgs):
            sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(b_imgs)
            return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

        mapper = _pairwise_map

    S_p, H_p = mapper(_pair_sh, branches, kets=transformed, chunk_size=chunk_size)
    S_p = 0.5 * (S_p + S_p.conj().mT)
    H_p = 0.5 * (H_p + H_p.conj().mT)
    return S_p, H_p


def _min_step_pairs() -> int:
    """Smallest number of (branch, image) pairs per scan step: GPUs need larger batches than CPUs."""
    return 65536 if jax.default_backend() == "gpu" else 1024


def _pad_blocks(x: Array, n_blocks: int, size: int) -> Array:
    """Reshape the leading axis of `x` into `(n_blocks, size)`, padded with copies of `x[0]`."""
    pad = n_blocks * size - x.shape[0]
    x = jnp.concatenate([x, jnp.broadcast_to(x[:1], (pad, *x.shape[1:]))])
    return x.reshape((n_blocks, size, *x.shape[1:]))


def projected_row_matrix_elements(
    operator: Any,
    state: GaussianSum,
    new_branch: Any,
    perms: Array | SymmetryProjector,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Compute $O(M Q)$ symmetry-projected column `(s_vec, h_vec)` and diagonal `(s_diag, h_diag)` against `new_branch`.

    `s_vec[a]` $= \sum_q \tilde{w}_q \langle a | \hat{U}(g_q) | \mathrm{new} \rangle$ and `s_diag` the same for
    the new branch itself; `h_vec`, `h_diag` insert the operator. `perms` is as in
    `projected_hamiltonian_matrix`. For `SlaterKet` and `SpinSlater` branches, the (branch, image)
    pairs are contracted in steps of a rematerialized scan, each with `min(chunk_size, Q)` images and
    as many branches as fit in `max(chunk_size, P)` pairs ($P = 1024$ on CPU, $65536$ on GPU), so that
    reverse-mode memory is set by `chunk_size` and not by the number of branches (`None`: all pairs at
    once). Each step picks the well-conditioned or the singular contraction for itself.
    """
    nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(state.branches)))
    images, w_q = _symmetry_images(perms, weights, spin_flip, ref_dtype)
    nb_imgs = images(nb)

    if isinstance(state.branches, (SlaterKet, SpinSlater)):
        m = state.n_branches
        q_n = int(w_q.shape[0])
        bras = jax.tree.map(lambda x, y: jnp.concatenate([x, y[None]], axis=0), state.branches, nb)
        if chunk_size is None:
            ci, bb = q_n, m + 1
        else:
            if int(chunk_size) < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
            ci = min(int(chunk_size), q_n)
            bb = min(m + 1, max(1, max(int(chunk_size), _min_step_pairs()) // ci))
        # Blocks of bras (padded with copies of the first) by chunks of images (padded at zero weight).
        n_blocks = -(-(m + 1) // bb)
        bb = -(-(m + 1) // n_blocks)
        n_chunks = -(-q_n // ci)
        blocks = jax.tree.map(lambda x: _pad_blocks(x, n_blocks, bb)[:, :, None], bras)
        chunks = jax.tree.map(lambda x: _pad_blocks(x, n_chunks, ci)[:, None], nb_imgs)
        w_chunks = jnp.pad(w_q, (0, n_chunks * ci - q_n)).reshape((n_chunks, ci))

        def _step(ij):
            i, j = ij
            block = jax.tree.map(lambda x: x[i], blocks)
            chunk = jax.tree.map(lambda x: x[j], chunks)
            sq, hq = _overlap_and_matrix_element(operator, block, chunk)
            return sq @ w_chunks[j], hq @ w_chunks[j]

        if n_blocks * n_chunks == 1:
            s_all, h_all = _step((0, 0))
        else:
            ij = jnp.divmod(jnp.arange(n_blocks * n_chunks), n_chunks)
            s_st, h_st = jax.lax.map(jax.checkpoint(_step), ij)
            s_all, h_all = (x.reshape((n_blocks, n_chunks, bb)).sum(axis=1).reshape(-1) for x in (s_st, h_st))
        return s_all[:m], h_all[:m], s_all[m], h_all[m]

    def _pair_sh(a):
        sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(nb_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

    s_vec, h_vec = jax.vmap(_pair_sh)(state.branches)
    s_diag, h_diag = _pair_sh(nb)
    return s_vec, h_vec, s_diag, h_diag
