r"""Jordan–Wigner strings in a paired fermionic Gaussian (`2108.13730`, S14–S39).

With $\sigma^z_l = 2 n_l - 1$ and $\sigma^+_l = \exp\!\big(i\pi \sum_{k < l} n_k\big) c_l^\dagger$,
two spin flips leave the parity $P_{ij} = \prod_l (1 - 2 n_l)$ of the sites
strictly between them:

$$
\sigma^+_i \sigma^-_j = c_i^\dagger P_{ij} c_j \quad (i \neq j), \qquad
\sigma^-_i \sigma^-_j = P_{ij} c_j c_i \quad (i < j).
$$

Each interior factor is the ordered product $(c_l^\dagger + c_l)(c_l^\dagger - c_l)$,
so a string of length $d = |i - j|$ is one ordered product of $2d$ linear forms and
its average is a single Pfaffian of their contractions. Nothing is divided by
$\langle P_{ij} \rangle$, which may vanish while the insertion does not.

The products are evaluated in the Majorana basis $A = (c + c^\dagger, i(c^\dagger - c))^{\mathsf{T}}$,
where $\langle a_p a_q \rangle = \delta_{pq} - i \Gamma_{m,pq}$ with real $\Gamma_m$
for every state: an interior factor is $-i a_{1,l} a_{2,l}$ and an end form $c$ or
$c^\dagger$ is a complex pair of Majorana operators, so every Pfaffian is real and an
insertion is a fixed combination of four of them. For real $\Gamma_f$ only two of the
four are nonzero.

$\Gamma_f = \langle C C^\dagger \rangle_G$ has shape `(..., 2*N, 2*N)`, is Hermitian,
and may be mixed or complex. All intervals of one length are batched: a full table
costs $O(N^5)$ work and its largest batch holds about $2.4\, N^3$ real entries, or
half of that for real $\Gamma_f$.
"""

import jax
import jax.numpy as jnp
from jax import Array

from . import fermions, wick

type _End = tuple[tuple[complex, complex], bool]  # Majorana pair, and whether at j

_ANNIHILATE, _CREATE = (0.5, 0.5j), (0.5, -0.5j)


def _strings(Gamma_m: Array, d: int, ends: tuple[_End, _End] | None, real: bool):
    r"""Average all strings $i < j = i + d$, optionally between two end forms."""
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
        weights = 1j * (-1) ** d * jnp.array([left[a] * right[b] for a, b in kinds])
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
    r"""Return $\langle \sigma^+_i \sigma^-_j \rangle = \langle c_i^\dagger P_{ij} c_j \rangle$, Hermitian, with $\langle n_i \rangle$ on the diagonal."""
    N = Gamma_f.shape[-1] // 2
    upper = _upper(Gamma_f, ((_CREATE, False), (_ANNIHILATE, True)))
    i = jnp.arange(N)
    n = jnp.linalg.diagonal(Gamma_f[..., N:, N:])
    return (upper + upper.conj().mT).at[..., i, i].set(n)


@jax.jit(static_argnames="fixed_number")
def pairing(Gamma_f: Array, *, fixed_number: bool = False) -> Array:
    r"""Return $\langle \sigma^-_i \sigma^-_j \rangle$, symmetric with zero diagonal.

    For $i < j$ this is $\langle P_{ij} c_j c_i \rangle = -\langle P_{ij} c_i c_j \rangle$,
    which is S39 with its factor $\mathrm{sgn}(m - n)$ and without the phonon dressing.
    When `fixed_number=True`, performs a fast $O(N^2)$ zero-anomalous check and skips
    the redundant $O(N^5)$ Pfaffian tables whenever the anomalous block vanishes.
    """
    N = Gamma_f.shape[-1] // 2
    if fixed_number:
        anom = Gamma_f[..., :N, N:]
        is_zero = jax.lax.stop_gradient(jnp.max(jnp.abs(anom)) <= 1.0e-14)
        return jax.lax.cond(
            is_zero,
            lambda G: jnp.zeros((*G.shape[:-2], N, N), G.dtype),
            lambda G: (lambda u: u + u.mT)(
                _upper(G, ((_ANNIHILATE, True), (_ANNIHILATE, False)))
            ),
            Gamma_f,
        )
    upper = _upper(Gamma_f, ((_ANNIHILATE, True), (_ANNIHILATE, False)))
    return upper + upper.mT


def parity(Gamma_f: Array) -> Array:
    r"""Return $\langle P_{ij} \rangle$, real symmetric; one on the diagonal and for adjacent sites."""
    upper = _upper(Gamma_f, None)
    return upper + upper.mT + jnp.eye(upper.shape[-1])


def _all_interval_zz_pfaffian(Gamma_m: Array) -> Array:
    r"""Batched Pfaffian tables of the closed-interval strings $\langle \prod_{l=i}^j \sigma_l^z \rangle$."""
    N = Gamma_m.shape[-1] // 2
    idx = jnp.arange(N)
    table = jnp.zeros((*Gamma_m.shape[:-2], N, N), dtype=Gamma_m.dtype)
    for d in range(N):
        i = jnp.arange(N - d)[:, None]
        sites = i + jnp.arange(d + 1)
        orders = jnp.stack((sites, N + sites), -1).reshape(N - d, -1)
        vals = wick.fermion_product(Gamma_m[..., orders[..., :, None], orders[..., None, :]])
        table = table.at[..., idx[: N - d], idx[d:]].set(vals)
    return table + jnp.triu(table, k=1).mT


def all_interval_zz_correlations(Gamma_f: Array) -> Array:
    r"""Return the closed-interval $Z$-strings $\langle \prod_{l=i}^j \sigma_l^z \rangle$, real symmetric.

    Entry `(..., i, j)` with $i \le j$ is $\langle \prod_{l=i}^j (2 n_l - 1) \rangle
    = \mathrm{Pf}(\Gamma_m[I_{[i,j]}, I_{[i,j]}])$, with $\langle \sigma_i^z \rangle = 2\langle n_i \rangle - 1$
    on the diagonal. All intervals of one length are one batched Pfaffian, $O(N^5)$ work in total.
    """
    return _all_interval_zz_pfaffian(fermions.majorana_covariance(Gamma_f))


__all__ = [
    "all_interval_zz_correlations",
    "hopping",
    "pairing",
    "parity",
]
