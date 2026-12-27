r"""Jordan–Wigner strings in a paired fermionic Gaussian (`2108.13730`, S14–S39).

With $\sigma^z_l = 2 n_l - 1$ and $\sigma^+_l = \exp\!\big(i\pi \sum_{k < l} n_k\big) c_l^\dagger$,
two spin flips leave the parity $P_{ij} = \prod_l (1 - 2 n_l)$ of the sites
strictly between them:

$$
\sigma^+_i \sigma^-_j = c_i^\dagger P_{ij} c_j \quad (i \neq j), \qquad
\sigma^-_i \sigma^-_j = P_{ij} c_j c_i \quad (i < j).
$$

In the Majorana basis $A = (c + c^\dagger, i(c^\dagger - c))^{\mathsf{T}}$ the contractions
$\langle a_p a_q \rangle = \delta_{pq} - i \Gamma_{pq}$ hold a real skew matrix $\Gamma$, and
$1 - 2 n_l = -i a_{1,l} a_{2,l}$. Integrating out the Majorana operators $S$ of the sites in
between gives, for $p$ on site $i$ and $q$ on site $j$,

$$
\langle P_{ij} \rangle = \pm \mathrm{Pf}(\Gamma_{SS}), \qquad
\langle a_p P_{ij} a_q \rangle = -i \langle P_{ij} \rangle
\left(\Gamma_{pq} - \Gamma_{pS} \Gamma_{SS}^{-1} \Gamma_{Sq}\right).
$$

A real $\Gamma_f$ contracts only $a_1$ with $a_2$. The block $\Gamma_{12}$ then replaces $\Gamma$, and a
determinant of half the size replaces the Pfaffian.

Both averages are sums of minors of $\Gamma$ and stay finite where $\Gamma_{SS}$ has no inverse. In a
half-filled chain with hopping between neighbors only, this is every string of odd length. Each
matrix therefore gets a border of fixed random numbers, one more row and column for a determinant
and two for a Pfaffian, which makes it regular in this case too. By Jacobi's identity the minors
without the border follow from the same inverse. `pfaffian.minor_sum` treats the matrices that stay
singular.

$\Gamma_f = \langle C C^\dagger \rangle_G$ has shape `(..., 2*N, 2*N)`, is Hermitian,
and may be mixed or complex. A table takes one factorization for each pair of sites and costs
$O(N^5)$ work. Strings of similar length are padded to one size and share a batch, so that a table
compiles about $N/8$ kernels. The largest batch holds about $N^3$ real entries for a real $\Gamma_f$
and four times as many for a complex one.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import fermions
from .pfaffian import factorize, minor_sum


def _strings(Gamma_f: Array, i: np.ndarray, j: np.ndarray) -> tuple[Array, Array, Array]:
    r"""Averages of $P_{ij}$, $c_i^\dagger P_{ij} c_j$ and $P_{ij} c_j c_i$ for the pairs of sites `i` < `j`."""
    N = Gamma_f.shape[-1] // 2
    real = not jnp.iscomplexobj(Gamma_f)
    Gamma = fermions.majorana_covariance(Gamma_f)
    # `kinds` operators for each site, with the contraction `unit` of an uncoupled site.
    if real:
        Gamma = Gamma[..., :N, N:]
        kinds, unit = 1, np.eye(1)
        first, last = np.stack((i, j), -1), np.stack((j, i), -1)
    else:
        kinds, unit = 2, np.array([[0.0, 1.0], [-1.0, 0.0]])
        first, last = np.stack((i, N + i), -1), np.stack((j, N + j), -1)

    # The first slot of each matrix, that of site i, holds the border. Uncoupled sites fill the end of a shorter string.
    site = i[:, None] + np.arange((j - i).max())
    inside = (site > i[:, None]) & (site < j[:, None])
    index = (np.where(inside, site, 0)[..., None] + N * np.arange(kinds)).reshape(len(i), -1)
    inside = np.repeat(inside, kinds, axis=-1)
    outside = np.tile(np.kron(np.eye(site.shape[1]), unit), (len(i), 1, 1))
    # In a Fock state the block W of the sites in between is orthogonal. Border vectors b and c that are shorter
    # than one then give |b W^-1 c| < 1, and the bordered matrix is regular.
    border = np.random.default_rng(0).normal(size=(len(i), 2, inside.shape[1])) * inside[:, None]
    border *= 0.95 / np.maximum(np.linalg.norm(border, axis=-1, keepdims=True), 1e-300)
    outside[:, :kinds] += border[:, :kinds]
    outside[:, :, :kinds] += border[:, 1:].mT if real else -border.mT
    matrix = jnp.where(
        inside[:, :, None] & inside[:, None, :],
        Gamma[..., index[:, :, None], index[:, None, :]],
        jnp.asarray(outside, Gamma.dtype),
    )
    left = Gamma[..., first[:, :, None], index[:, None, :]] * inside[:, None, :]
    right = Gamma[..., index[:, :, None], last[:, None, :]] * inside[:, :, None]
    corner = Gamma[..., first[:, :, None], last[:, None, :]]

    def without_border(value, inverse, left, right, corner):
        parity = value * jnp.sum(unit.T * inverse[..., :kinds, :kinds], axis=(-2, -1)) / kinds
        z_left, z_right = left @ inverse, inverse @ right
        ends = parity[..., None, None] * (corner - z_left @ right)
        return parity, ends + value[..., None, None] * (z_left[..., :kinds] @ unit @ z_right[..., :kinds, :])

    factors = factorize(matrix, skew=not real, scale=1.0)
    parity, ends = minor_sum(factors, without_border, left, right, corner, ndims=(2, 2, 2), degree=2)
    sign = jnp.asarray((-1.0) ** (j - i - 1), Gamma.dtype)
    parity, ends = sign * parity, sign[:, None, None] * ends / 4
    if real:
        forward, backward = ends[..., 0, 0], ends[..., 1, 1]
        return parity, forward + backward, backward - forward
    a11, a12, a21, a22 = (ends[..., p, q] for p, q in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return parity, a12 - a21 - 1j * (a11 + a22), 1j * (a11 - a22) - a12 - a21


def _tables(Gamma_f: Array) -> list[Array]:
    """Strictly upper triangular tables of the averages of `_strings`. Under `jit` an unused one costs nothing."""
    N = Gamma_f.shape[-1] // 2
    i, j = np.triu_indices(N, 1)
    size = np.ceil((j - i - 1) / 8)
    shape = (*Gamma_f.shape[:-2], N, N)
    tables = [jnp.zeros(shape, dtype) for dtype in (Gamma_f.real.dtype, Gamma_f.dtype, Gamma_f.dtype)]
    for group in np.unique(size):
        k = np.flatnonzero(size == group)
        averages = _strings(Gamma_f, i[k], j[k])
        # Add to zeros: on a GPU, XLA runs `set` for complex128 as a loop over the entries.
        tables = [table.at[..., i[k], j[k]].add(average) for table, average in zip(tables, averages)]
    return tables


@jax.jit
def parity(Gamma_f: Array) -> Array:
    r"""Return $\langle P_{ij} \rangle$, real symmetric; one on the diagonal and for adjacent sites."""
    upper, _, _ = _tables(Gamma_f)
    return upper + upper.mT + jnp.eye(upper.shape[-1], dtype=upper.dtype)


@jax.jit
def hopping(Gamma_f: Array) -> Array:
    r"""Return $\langle \sigma^+_i \sigma^-_j \rangle = \langle c_i^\dagger P_{ij} c_j \rangle$, Hermitian.

    The diagonal holds $\langle n_i \rangle$.
    """
    N = Gamma_f.shape[-1] // 2
    _, upper, _ = _tables(Gamma_f)
    i = jnp.arange(N)
    return (upper + upper.conj().mT).at[..., i, i].add(jnp.linalg.diagonal(Gamma_f[..., N:, N:]))


@jax.jit
def pairing(Gamma_f: Array) -> Array:
    r"""Return $\langle \sigma^-_i \sigma^-_j \rangle$, symmetric with zero diagonal.

    For $i < j$ this is $\langle P_{ij} c_j c_i \rangle = -\langle P_{ij} c_i c_j \rangle$,
    which is S39 with its factor $\mathrm{sgn}(m - n)$ and without the phonon dressing.
    """
    _, _, upper = _tables(Gamma_f)
    return upper + upper.mT


__all__ = ["hopping", "pairing", "parity"]
