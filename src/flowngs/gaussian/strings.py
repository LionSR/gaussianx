"""Jordan–Wigner strings in a paired fermionic Gaussian (2108.13730, S14–S39).

With σᶻ_l = 2 n_l − 1 and σ⁺_l = exp(iπ Σ_{k<l} n_k) c_l†, two spin flips
leave the parity P_ij = ∏_l (1 − 2 n_l) of the sites strictly between them:

    σ⁺_i σ⁻_j = c_i† P_ij c_j   for either order of i ≠ j,
    σ⁻_i σ⁻_j = P_ij c_j c_i    for i < j.

Each interior factor is the ordered product (c_l† + c_l)(c_l† − c_l), so a
string of length d = |i − j| is one ordered product of 2d linear forms and
its average is a single Pfaffian of their contractions. Nothing is divided
by ⟨P_ij⟩, which may vanish while the insertion does not.

Γ_f = ⟨C C†⟩ has shape (..., 2N, 2N), is Hermitian and may be mixed or
complex. All intervals of one length are batched: a full table costs
O(N⁵) work and its largest batch holds about 0.6 N³ entries.
"""

import jax.numpy as jnp
from jax import Array

from . import wick


def _forms(Gamma_f: Array) -> Array:
    """Contractions among (c, c†, c† + c, c† − c), each block in site order."""
    I = jnp.eye(Gamma_f.shape[-1] // 2, dtype=Gamma_f.dtype)
    O = jnp.zeros_like(I)
    return wick.fermion_pairs(Gamma_f, jnp.block([[I, O], [O, I], [I, I], [-I, I]]))


type _End = tuple[int, bool]  # block of the form table, and whether it sits at j


def _strings(pairs: Array, d: int, ends: tuple[_End, _End] | None) -> Array:
    """Average all strings i < j = i + d, optionally between two end forms."""
    N = pairs.shape[-1] // 4
    i = jnp.arange(N - d)[:, None]
    interior = i + jnp.arange(1, d)
    order = [jnp.stack((2 * N + interior, 3 * N + interior), -1).reshape(N - d, -1)]
    if ends is not None:
        (left, left_upper), (right, right_upper) = ends
        order = [left * N + i + d * left_upper, *order, right * N + i + d * right_upper]
    order = jnp.concatenate(order, -1)
    return wick.fermion_product(pairs[..., order[:, :, None], order[:, None, :]])


def _upper(Gamma_f: Array, ends: tuple[_End, _End] | None) -> Array:
    """Strictly upper triangular table of string averages."""
    pairs = _forms(Gamma_f)
    N = Gamma_f.shape[-1] // 2
    i = jnp.arange(N)
    table = jnp.zeros((*Gamma_f.shape[:-2], N, N), pairs.dtype)
    for d in range(1, N):
        table = table.at[..., i[:-d], i[d:]].set(_strings(pairs, d, ends))
    return table


_ANNIHILATE, _CREATE = 0, 1


def hopping(Gamma_f: Array) -> Array:
    """Return ⟨σ⁺_i σ⁻_j⟩ = ⟨c_i† P_ij c_j⟩, Hermitian, with ⟨n_i⟩ on the diagonal."""
    N = Gamma_f.shape[-1] // 2
    upper = _upper(Gamma_f, ((_CREATE, False), (_ANNIHILATE, True)))
    i = jnp.arange(N)
    n = jnp.linalg.diagonal(Gamma_f[..., N:, N:])
    return (upper + upper.conj().mT).at[..., i, i].set(n)


def pairing(Gamma_f: Array) -> Array:
    """Return ⟨σ⁻_i σ⁻_j⟩, symmetric with zero diagonal.

    For i < j this is ⟨P_ij c_j c_i⟩ = −⟨P_ij c_i c_j⟩, which is S39 with
    its factor sgn(m − n) and without the phonon dressing.
    """
    upper = _upper(Gamma_f, ((_ANNIHILATE, True), (_ANNIHILATE, False)))
    return upper + upper.mT


def parity(Gamma_f: Array) -> Array:
    """Return ⟨P_ij⟩, real symmetric; one on the diagonal and for adjacent sites."""
    upper = _upper(Gamma_f, None).real
    return upper + upper.mT + jnp.eye(upper.shape[-1])
