"""Jordan–Wigner strings in a paired fermionic Gaussian (2108.13730, S14–S39).

With σᶻ_l = 2 n_l − 1 and σ⁺_l = exp(iπ Σ_{k<l} n_k) c_l†, two spin flips
leave the parity P_ij = ∏_l (1 − 2 n_l) of the sites strictly between them:

    σ⁺_i σ⁻_j = c_i† P_ij c_j   for either order of i ≠ j,
    σ⁻_i σ⁻_j = P_ij c_j c_i    for i < j.

Each interior factor is the ordered product (c_l† + c_l)(c_l† − c_l), so a
string of length d = |i − j| is one ordered product of 2d linear forms and
its average is a single Pfaffian of their contractions. Nothing is divided
by ⟨P_ij⟩, which may vanish while the insertion does not.

The products are evaluated in the Majorana basis a = (c + c†, i(c† − c)),
where ⟨a_p a_q⟩ = δ_pq − i Γ_m[p, q] with real Γ_m for every state: an
interior factor is −i a_l a'_l and an end form c or c† is a complex pair of
Majorana operators, so every Pfaffian is real and an insertion is a fixed
combination of four of them. For real Γ_f only two of the four are nonzero.

Γ_f = ⟨C C†⟩ has shape (..., 2N, 2N), is Hermitian and may be mixed or
complex. All intervals of one length are batched: a full table costs
O(N⁵) work and its largest batch holds about 2.4 N³ real entries, or half
of that for real Γ_f.
"""

import jax.numpy as jnp
import numpy as np
from jax import Array

from . import fermions, wick

type _End = tuple[tuple[complex, complex], bool]  # Majorana pair, and whether at j

_ANNIHILATE, _CREATE = (0.5, 0.5j), (0.5, -0.5j)


def _strings(Gamma_m: Array, d: int, ends: tuple[_End, _End] | None, real: bool):
    """Average all strings i < j = i + d, optionally between two end forms."""
    N = Gamma_m.shape[-1] // 2
    i = jnp.arange(N - d)[:, None]
    interior = i + jnp.arange(1, d)
    interior = jnp.stack((interior, N + interior), -1).reshape(N - d, -1)
    if ends is None:
        orders, weights = interior[None], jnp.array([(-1.0) ** (d - 1)])
    else:
        (left, left_upper), (right, right_upper) = ends
        first, last = i + d * left_upper, i + d * right_upper
        # A real Γ_f contracts the two kinds of Majorana operator only with each other.
        kinds = [(a, b) for a in (0, 1) for b in (0, 1) if not (real and a == b)]
        orders = jnp.stack(
            [
                jnp.concatenate((a * N + first, interior, b * N + last), -1)
                for a, b in kinds
            ]
        )
        # 2d Majorana operators give (−i)ᵈ Pf(Γ_m) and the interior factors (−i)ᵈ⁻¹.
        weights = 1j * (-1) ** d * np.array([left[a] * right[b] for a, b in kinds])
        # The mixed kinds of c and c† have imaginary products, so these are real.
        weights = weights.real if real else weights
    products = wick.fermion_product(
        Gamma_m[..., orders[..., :, None], orders[..., None, :]]
    )
    return jnp.einsum("k,...kn->...n", weights, products)


def _upper(Gamma_f: Array, ends: tuple[_End, _End] | None) -> Array:
    """Strictly upper triangular table of string averages."""
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    real = jnp.isrealobj(Gamma_f)
    N = Gamma_f.shape[-1] // 2
    i = jnp.arange(N)
    dtype = Gamma_m.dtype if real or ends is None else Gamma_f.dtype
    table = jnp.zeros((*Gamma_f.shape[:-2], N, N), dtype)
    for d in range(1, N):
        table = table.at[..., i[:-d], i[d:]].set(_strings(Gamma_m, d, ends, real))
    return table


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
    upper = _upper(Gamma_f, None)
    return upper + upper.mT + jnp.eye(upper.shape[-1])
