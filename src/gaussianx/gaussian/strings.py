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
and may be mixed or complex. A full table costs $O(N^5)$ work. Strings of similar length
are padded to one size and share a batched Pfaffian, so a table compiles about $N/8$
kernels instead of $N$; its largest batch holds about $20\, N^3$ real entries, or half of
that for real $\Gamma_f$.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import fermions, wick

type _End = tuple[tuple[complex, complex], bool]  # Majorana pair, and whether at j

_ANNIHILATE, _CREATE = (0.5, 0.5j), (0.5, -0.5j)


def _group(Gamma_m: Array, i: np.ndarray, j: np.ndarray, ends: tuple[_End, _End] | None, dtype) -> Array:
    r"""Average the strings strictly between the sites `i` and `j`, optionally between two end forms.

    A string shorter than the longest one is filled up with uncoupled pairs of Majorana operators
    of contraction one, which leave its Pfaffian unchanged.
    """
    N = Gamma_m.shape[-1] // 2
    d = j - i
    sites = i[:, None] + np.arange(1, d.max())
    inside = sites < j[:, None]
    sites = np.where(inside, sites, 0)
    orders = np.stack((sites, N + sites), -1).reshape(len(d), -1)[None]
    inside = np.repeat(inside, 2, -1)
    pairs = np.kron(np.eye(sites.shape[1]), [[0.0, 1.0], [-1.0, 0.0]])
    weights = (-1.0) ** (d - 1)[None]
    if ends is not None:
        (left, left_upper), (right, right_upper) = ends
        first, last = (j if left_upper else i)[:, None], (j if right_upper else i)[:, None]
        # A real Γ_f contracts the two kinds of Majorana operator only with each other.
        real = jnp.issubdtype(dtype, jnp.floating)
        kinds = [(a, b) for a in (0, 1) for b in (0, 1) if not (real and a == b)]
        orders = np.stack([np.concatenate((a * N + first, orders[0], b * N + last), -1) for a, b in kinds])
        inside, pairs = np.pad(inside, ((0, 0), (1, 1)), constant_values=True), np.pad(pairs, 1)
        # 2d Majorana operators give (−i)ᵈ Pf(Γ_m) and the interior factors (−i)ᵈ⁻¹.
        weights = -1j * weights * np.array([[left[a] * right[b]] for a, b in kinds])
        # The mixed kinds of c and c† have imaginary products, so these are real.
        weights = weights.real if real else weights
    contractions = Gamma_m[..., orders[..., :, None], orders[..., None, :]]
    both = inside[:, :, None] & inside[:, None, :]
    contractions = jnp.where(both, contractions, jnp.asarray(pairs, Gamma_m.dtype))
    return jnp.sum(jnp.asarray(weights, dtype) * wick.fermion_product(contractions), axis=-2)


def _table(Gamma_f: Array, i: np.ndarray, j: np.ndarray, ends: tuple[_End, _End] | None) -> Array:
    """Average the strings strictly between the sites `i` and `j`, in batches of up to eight lengths."""
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    dtype = Gamma_m.dtype if ends is None else jnp.result_type(Gamma_m, Gamma_f)
    # Here and below, entries are added to zeros: on a GPU, XLA runs `set` for complex128 as a loop over them.
    values = jnp.zeros((*Gamma_f.shape[:-2], len(i)), dtype)
    # `wick` expands the Pfaffians of up to eight Majorana operators.
    size = np.where(j - i <= 4, 0, np.ceil((j - i) / 8))
    for group in np.unique(size):
        k = np.flatnonzero(size == group)
        values = values.at[..., k].add(_group(Gamma_m, i[k], j[k], ends, dtype))
    return values


def _upper(Gamma_f: Array, ends: tuple[_End, _End] | None) -> Array:
    """Strictly upper triangular table of string averages."""
    N = Gamma_f.shape[-1] // 2
    i, j = np.triu_indices(N, 1)
    values = _table(Gamma_f, i, j, ends)
    return jnp.zeros((*Gamma_f.shape[:-2], N, N), values.dtype).at[..., i, j].add(values)


@jax.jit
def hopping(Gamma_f: Array) -> Array:
    r"""Return $\langle \sigma^+_i \sigma^-_j \rangle = \langle c_i^\dagger P_{ij} c_j \rangle$, Hermitian, with $\langle n_i \rangle$ on the diagonal."""
    N = Gamma_f.shape[-1] // 2
    upper = _upper(Gamma_f, ((_CREATE, False), (_ANNIHILATE, True)))
    i = jnp.arange(N)
    n = jnp.linalg.diagonal(Gamma_f[..., N:, N:])
    return (upper + upper.conj().mT).at[..., i, i].add(n)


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


@jax.jit
def parity(Gamma_f: Array) -> Array:
    r"""Return $\langle P_{ij} \rangle$, real symmetric; one on the diagonal and for adjacent sites."""
    upper = _upper(Gamma_f, None)
    return upper + upper.mT + jnp.eye(upper.shape[-1], dtype=upper.dtype)


@jax.jit
def all_interval_zz_correlations(Gamma_f: Array) -> Array:
    r"""Return the closed-interval $Z$-strings $\langle \prod_{l=i}^j \sigma_l^z \rangle$, real symmetric.

    Entry `(..., i, j)` with $i \le j$ is $\langle \prod_{l=i}^j (2 n_l - 1) \rangle
    = \mathrm{Pf}(\Gamma_m[I_{[i,j]}, I_{[i,j]}])$, with $\langle \sigma_i^z \rangle = 2\langle n_i \rangle - 1$
    on the diagonal. It is the parity of the sites between $i - 1$ and $j + 1$ up to the sign $(-1)^{j-i+1}$.
    """
    N = Gamma_f.shape[-1] // 2
    i, j = np.triu_indices(N)
    values = _table(Gamma_f, i - 1, j + 1, None)
    values = jnp.where((j - i) % 2, values, -values)
    table = jnp.zeros((*Gamma_f.shape[:-2], N, N), values.dtype).at[..., i, j].add(values)
    return table + jnp.triu(table, k=1).mT


__all__ = [
    "all_interval_zz_correlations",
    "hopping",
    "pairing",
    "parity",
]
