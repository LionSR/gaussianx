r"""Overlap and Hamiltonian matrices over the branches of a `GaussianSum`.

Holds the pairwise matrices $S_{ab}$ and $H_{ab}$ (`hamiltonian_matrix`), the
row of elements against one new branch (`row_matrix_elements`), and their
symmetry-projected variants summed over permutation images and an optional
spin flip (`projected_hamiltonian_matrix`, `projected_row_matrix_elements`).
For spin scalars the same rotation grid serves several total-spin sectors
(`spin_projected_matrices`, `spin_projected_fock_rows`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
from jax import Array, lax
import jax.numpy as jnp

from ...gaussian import transition
from ...gaussian.fock_slater import slater_fock_amplitude
from ...quadrature import su2_spin_grid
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
    project_su2_spin,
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


def _spin_rotations(branches, spins, n_beta, permutations, characters):
    """Common quadrature for matrix elements and Fock rows of spin scalars."""
    if branches.down.ndim != 3 or not spins:
        raise ValueError("Supply a stack of SpinSlater kets and a nonempty tuple of spins.")
    if (permutations is None) != (characters is None):
        raise ValueError("Supply both lattice permutations and their normalized characters.")
    if permutations is not None and (
        permutations.ndim != 2 or permutations.shape[1] != branches.down.shape[-2]
        or characters.ndim != 2 or characters.shape[1] != permutations.shape[0]
    ):
        raise ValueError("Lattice permutations and characters have incompatible axes.")
    nd, nu = branches.down.shape[-1], branches.up.shape[-1]
    M = (nu - nd) / 2
    max_spin = min(nd + nu, 2 * branches.down.shape[-2] - nd - nu) / 2
    if any(s < abs(M) or s > max_spin or not float(s - M).is_integer() for s in spins):
        raise ValueError("Requested total spin is incompatible with the spin populations.")
    order = int((max_spin + max(spins)) // 2 + 1) if n_beta is None else n_beta
    weights = jnp.stack([jnp.asarray(su2_spin_grid(s, M, M, n_beta=order)[1].real)
                         for s in spins])
    real = not (jnp.iscomplexobj(branches.down) or jnp.iscomplexobj(branches.up))

    def rotate(ket):
        p = project_su2_spin(ket, S=spins[0], M=M, n_beta=order)
        a, b = p.reference.orbitals, p.transformed.orbitals
        return (a.real, b.real) if real else (a, b)

    return rotate, weights


@partial(jax.jit, static_argnames=("measure", "spins", "n_beta", "chunk_size"))
def spin_projected_matrices(
    branches: SpinSlater, measure, *, spins: tuple[float, ...],
    n_beta: int | None = None, chunk_size: int | None = None,
    permutations: Array | None = None, characters: Array | None = None,
    active: Array | None = None,
):
    r"""Project a family of spin scalars onto several total-spin sectors at once.

    All `branches` have the same $S_z=M$. For $K$ such Slater kets,
    `measure(tr)` accepts batched `SlaterTransition` data on the full
    spin-orbital space and returns unnormalized transition elements
    of Hermitian, rotation-invariant observables. Each output of shape
    `(pairs, angles, ...)` yields matrices of shape `(len(spins), ..., K, K)`
    with entries $\langle a|A P^S_{MM}|b\rangle$. Include `tr.overlap`
    to obtain the corresponding Gram matrices.

    Rotation nodes and pair contractions are shared across $S$. Only the
    weights depend on $S$. By default the Gauss–Legendre rule integrates
    all products of the rotation polynomials exactly. `chunk_size` bounds
    the number of simultaneous branch pairs. An optional boolean vector
    `active` specifies which branches to retain. Inactive rows and columns
    are zero and entirely inactive chunks need no Slater contractions.

    To project also onto lattice momenta, pass inverse site `permutations`
    of shape `(translations, sites)` and `characters` of shape
    `(momenta, translations)` including the group normalization. For
    example use `lattice.translation_perms(lattice)` and
    `lattice.F_qr.conj()/sqrt(lattice.n_sites)`. The results then have an
    extra leading momentum axis. Each weighted sum of permutations must
    be Hermitian and commute with the observables. One can thus sum over
    inverse-closed sets of translations separately. To resolve sectors,
    combine their matrix elements into the full projectors before
    diagonalizing or normalizing.
    """
    rotate, weights = _spin_rotations(branches, spins, n_beta, permutations, characters)

    def pair(a, b):
        # Form only the active images. In particular no array of shape
        # (all branches, all angles, 2 * sites, particles) is stored.
        left, _ = jax.vmap(rotate)(a)
        _, right = jax.vmap(rotate)(b)

        def elements(images):
            tr = transition.slater_transition(left[:, None], images)
            return jax.tree.map(lambda x: jnp.einsum("sq,pq...->ps...", weights, x), measure(tr))

        if permutations is None:
            return elements(right)
        sites = left.shape[-2] // 2
        indices = jnp.concatenate((permutations, permutations + sites), axis=-1)
        translated = jax.lax.map(lambda perm: elements(right[..., perm, :]), indices)
        return jax.tree.map(lambda x: jnp.einsum("ka,aps...->pks...", characters, x), translated)

    matrices = _pairwise_batched(pair, branches, chunk_size=chunk_size, hermitian=True, active=active)
    return jax.tree.map(lambda x: jnp.moveaxis(x, (0, 1), (-2, -1)), matrices)


@partial(jax.jit, static_argnames=("spins", "n_beta", "chunk_size"))
def spin_projected_fock_rows(
    branches: SpinSlater, indices: Array, coefficients: Array, *, spins: tuple[float, ...],
    n_beta: int | None = None, chunk_size: int = 16, permutations: Array | None = None,
    characters: Array | None = None, active: Array | None = None,
) -> Array:
    r"""One or more sparse Fock bras against a family of projected Slater kets.

    Suppose $\langle x|A_o=\sum_p c_{op}\langle I_p|$, with all $I_p$
    in the same magnetic sector as the kets. Supply `indices[p]` in
    fermion creation order and `coefficients[o,p]` equal to $c_{op}$.
    The result has axes `(spin, observable, branch)` and entries
    $\langle x|A_o P^S_{MM}|b\rangle$. Supplying translation projectors
    as in `spin_projected_matrices` adds a leading momentum axis.

    The cost depends on the number of Fock indices reached from $x$,
    even when the Hilbert space is too large to list. Entirely absent
    indices and inactive branches need no determinants. The integer
    `chunk_size` bounds the number of Fock configurations held at once
    per quadrature node.
    """
    rotate, weights = _spin_rotations(branches, spins, n_beta, permutations, characters)
    n = branches.down.shape[-1] + branches.up.shape[-1]
    k, sites = branches.down.shape[:2]
    p = indices.shape[0]
    if indices.ndim != 2 or not p or indices.shape[1] != n or chunk_size < 1:
        raise ValueError("Check occupied indices, particle number and chunk size.")
    if coefficients.ndim != 2 or coefficients.shape[1] != p:
        raise ValueError("Supply one column per Fock bra.")
    if active is not None and active.shape != (k,):
        raise ValueError("Supply a boolean for each branch.")
    size = min(chunk_size, p)
    total = ((p+size-1)//size)*size
    nz = jnp.nonzero(jnp.any(coefficients != 0, axis=0), size=total, fill_value=p)[0]
    labels = nz.reshape(-1, size)
    dtype = jnp.result_type(weights, coefficients, branches.down, branches.up)
    shape = (len(spins), coefficients.shape[0])

    def elements(orbitals):
        def block(i):
            ids = jnp.minimum(i, p-1)
            c = coefficients[:, ids] * (i < p)
            psi = slater_fock_amplitude(orbitals[:, None], indices[None, ids])
            return (weights @ psi @ c.T).astype(dtype)

        zero = jnp.zeros(shape, dtype=dtype)

        def step(value, i):
            return lax.cond(i[0] < p, lambda: value + block(i), lambda: value), None

        return lax.scan(step, zero, labels)[0]

    def evaluate(i):
        _, ket = rotate(jax.tree.map(lambda x: x[i], branches))
        if permutations is None:
            return elements(ket)
        orbit = jnp.concatenate((permutations, permutations + sites), axis=-1)
        translated = lax.map(lambda perm: elements(ket[:, perm, :]), orbit)
        return jnp.einsum("ka,aso->kso", characters, translated)

    def column(i):
        if active is None:
            return evaluate(i)
        if characters is None:
            zero = jnp.zeros(shape, dtype=dtype)
        else:
            zero = jnp.zeros((characters.shape[0], *shape), dtype=jnp.result_type(dtype, characters))
        return lax.cond(active[i], evaluate, lambda _: zero, i)

    return jnp.moveaxis(lax.map(column, jnp.arange(k)), 0, -1)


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
