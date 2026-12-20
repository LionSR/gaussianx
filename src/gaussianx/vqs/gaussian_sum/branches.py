r"""Branch PyTree utilities shared by the Gaussian-superposition containers.

Holds `BosonKet` phase normalization, stacking of single branches into a
batched PyTree, the chunked and `lax.map` pairwise evaluators over branch
pairs, and the bosonic moment extraction used by the overlap dispatch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from ..gaussian import BosonGaussian, BosonKet, Coherent


def _normalize_boson_ket(ket: BosonKet) -> BosonKet:
    r"""Ensure `BosonKet.phase` is a JAX array matching `Delta_R.dtype` for PyTree/vmap safety."""
    rdtype = ket.state.Delta_R.dtype
    phase = jnp.asarray(ket.phase, dtype=rdtype)
    return BosonKet(state=ket.state, phase=phase)


def _stack_branches(branches: Sequence[Any]) -> Any:
    r"""Stack a non-empty Python sequence of single branches along axis 0 into a batched PyTree."""
    items = list(branches)
    if not items:
        raise ValueError("Cannot stack an empty sequence of branches.")
    normed = [_normalize_boson_ket(b) if isinstance(b, BosonKet) else b for b in items]
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *normed)


def _pair_indices(branches: Any, hermitian: bool) -> tuple[int, np.ndarray, np.ndarray]:
    r"""Branch count $M$ and the pairs to evaluate: all $M^2$, or the $M(M+1)/2$ with $a \le b$."""
    leaves = jax.tree.leaves(branches)
    if not leaves:
        raise ValueError("branches PyTree has no array leaves.")
    m = int(leaves[0].shape[0])
    ia, ib = np.triu_indices(m) if hermitian else np.indices((m, m)).reshape(2, -1)
    return m, ia, ib


def _pair_matrices(flat: Any, m: int, ia: np.ndarray, ib: np.ndarray, hermitian: bool) -> Any:
    r"""Arrange per-pair results `(P, ...)` as `(M, M, ...)`, filling a Hermitian lower triangle by conjugation."""

    def place(arr):
        if not hermitian:
            return arr.reshape((m, m, *arr.shape[1:]))
        full = jnp.zeros((m, m, *arr.shape[1:]), dtype=arr.dtype)
        return full.at[ib, ia].set(arr.conj()).at[ia, ib].set(arr)

    return jax.tree.map(place, flat)


def _pairwise_batched(
    fn, branches: Any, *, kets: Any = None, chunk_size: int | None = None, hermitian: bool = False,
    active: Array | None = None,
):
    r"""Evaluate batch-capable `fn(a_batch, b_batch)` over branch pairs without wrapping `lax.cond` in `vmap`.

    The bra of pair $(a, b)$ is `branches[a]` and the ket is `kets[b]` (default `branches`), so
    `kets` may carry extra axes such as symmetry images. With `hermitian=True` every output
    satisfies $X_{ba} = X_{ab}^*$, so only the pairs $a \le b$ are evaluated. A `chunk_size`
    evaluates that many pairs per step of a rematerialized scan.
    An `active` mask zeros the rows and columns of inactive branches and skips
    the evaluation of fully masked chunks.
    """
    kets = branches if kets is None else kets
    m, ia, ib = _pair_indices(branches, hermitian)
    total = ia.shape[0]
    if active is not None:
        active = jnp.asarray(active, dtype=bool)
        if active.shape != (m,):
            raise ValueError("Supply a boolean for each branch.")
    if active is None and (chunk_size is None or int(chunk_size) >= total):
        a_all = jax.tree.map(lambda x: x[ia], branches)
        b_all = jax.tree.map(lambda x: x[ib], kets)
        return _pair_matrices(fn(a_all, b_all), m, ia, ib, hermitian)
    cs = total if chunk_size is None else min(int(chunk_size), total)
    if cs < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    n_chunks = -(-total // cs)
    pad = n_chunks * cs - total
    ia_c = np.pad(ia, (0, pad)).reshape((n_chunks, cs))
    ib_c = np.pad(ib, (0, pad)).reshape((n_chunks, cs))

    def evaluate(pair_idx):
        a_c = jax.tree.map(lambda x: x[pair_idx[0]], branches)
        b_c = jax.tree.map(lambda x: x[pair_idx[1]], kets)
        return fn(a_c, b_c)

    if active is not None:
        shape = jax.eval_shape(evaluate, (ia_c[0], ib_c[0]))

    @jax.checkpoint  # reverse mode keeps one chunk's residuals, not all of them
    def _step(_, pair_idx):
        if active is None:
            return None, evaluate(pair_idx)
        keep = active[pair_idx[0]] & active[pair_idx[1]]

        def nonempty(idx):
            def restrict(x):
                return jnp.where(keep.reshape((cs,) + (1,) * (x.ndim-1)), x, 0)
            return jax.tree.map(restrict, evaluate(idx))

        def empty(_):
            return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shape)

        return None, jax.lax.cond(jnp.any(keep), nonempty, empty, pair_idx)

    _, chunks = jax.lax.scan(_step, None, (ia_c, ib_c))
    flat = jax.tree.map(lambda arr: arr.reshape((n_chunks * cs, *arr.shape[2:]))[:total], chunks)
    return _pair_matrices(flat, m, ia, ib, hermitian)


def _pairwise_map(
    fn, branches: Any, *, kets: Any = None, chunk_size: int | None = None, hermitian: bool = False
):
    r"""Evaluate `fn(branch_a, ket_b)` over branch pairs via `vmap` or chunked `lax.map`.

    The bra of pair $(a, b)$ is `branches[a]` and the ket is `kets[b]` (default `branches`).
    With `hermitian=True` every output satisfies $X_{ba} = X_{ab}^*$, so only the pairs
    $a \le b$ are evaluated.
    """
    if chunk_size is not None and int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    kets = branches if kets is None else kets
    m, ia, ib = _pair_indices(branches, hermitian)

    def _eval_pair(pair):
        a = jax.tree.map(lambda x: x[pair[0]], branches)
        b = jax.tree.map(lambda x: x[pair[1]], kets)
        return fn(a, b)

    pairs = (jnp.asarray(ia), jnp.asarray(ib))
    if chunk_size is None:
        flat = jax.vmap(_eval_pair)(pairs)
    else:  # remat: reverse mode keeps one batch's residuals, not all of them
        flat = jax.lax.map(jax.checkpoint(_eval_pair), pairs, batch_size=int(chunk_size))
    return _pair_matrices(flat, m, ia, ib, hermitian)


def _extract_boson_moments(ket: BosonKet | Coherent | BosonGaussian):
    r"""Return `(Delta_R, Gamma_b_or_None, phase, is_coherent)` with batch-safe shapes."""
    if isinstance(ket, BosonKet):
        st = ket.state
        phase = ket.phase
    elif isinstance(ket, (Coherent, BosonGaussian)):
        st = ket
        phase = jnp.zeros(st.Delta_R.shape[:-1], dtype=st.Delta_R.dtype)
    else:
        raise TypeError(f"Expected BosonKet, Coherent, or BosonGaussian, got {type(ket).__name__}.")
    if isinstance(st, Coherent):
        return st.Delta_R, None, phase, True
    if isinstance(st, BosonGaussian):
        return st.Delta_R, st.Gamma_b, phase, False
    raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")


def _coherent_eye_like(Delta_R: Array) -> Array:
    r"""Return identity covariance $I_{2N}$ broadcast to `(*Delta_R.shape[:-1], 2*N, 2*N)`."""
    n2 = Delta_R.shape[-1]
    eye = jnp.eye(n2, dtype=Delta_R.dtype)
    return jnp.broadcast_to(eye, (*Delta_R.shape[:-1], n2, n2))
