r"""Matrix elements of ordered products between two Gaussian states (generalized Wick theorem).

For fermions both the overlap $S$ and every ordered product of linear forms
$L=\mathrm{row}\cdot C$, $C=(c,c^\dagger)^T$, are Pfaffians of one bordered matrix,

$$
S=z\,\mathrm{Pf}(A),\qquad
S\,\langle L_1\cdots L_k\rangle=z\,\mathrm{Pf}\begin{pmatrix}A&B\\-B^T&K\end{pmatrix},
$$

where $B$ is linear in the rows and $K_{ij}$, $i<j$, holds the anticommutators left over from
operator ordering. Nothing is divided by $S$, so orthogonal states need no special case.
Determinant states, thermal states and paired states differ only in $A$ and $B$.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import pfaffian, wick

__all__ = ["BosonTransition", "FermionTransition", "displaced", "orbitals", "pairs"]


class FermionTransition(NamedTuple):
    r"""Matrices $A$ and $B$ of the bordered Pfaffian for one pair of states on $N$ modes."""

    A: Array
    border: Array
    sign: int
    normal: bool
    r"""Whether $c^\dagger$ stands left of $c$ in the order that needs no anticommutator."""

    def _anticommutators(self, rows: Array) -> Array:
        """Constant left when the pair (i, j) is brought to the reference order."""
        c, cd = jnp.split(rows, 2, axis=-1)
        return c @ cd.mT if self.normal else cd @ c.mT

    def product(self, rows: Array) -> tuple[Array, Array]:
        r"""Return $(v,\ell)$ with $S\langle L_1\cdots L_k\rangle=ve^\ell$ for `rows` of shape `(k, 2N)`, $k$ even.

        The value and its derivatives stay finite where $S$ or the product vanishes.
        """
        if rows.shape[-2] % 2:
            raise ValueError("a product between even fermionic states needs an even number of rows")
        B = self.border @ rows.T
        K = jnp.triu(self._anticommutators(rows), 1)
        M = jnp.block([[self.A, B], [-B.T, K - K.T]])
        scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(jnp.abs(M)), jnp.finfo(M.real.dtype).tiny))
        return self.sign * pfaffian.pf(M / scale), len(M) / 2 * jnp.log(scale)

    def log_overlap(self) -> Array:
        r"""$\ln S$, which stays finite where $S$ itself would underflow."""
        phase, logabs = pfaffian.slogpf(self.A, skew_symmetrize=True)
        return logabs + jnp.log(self.sign * phase + 0j)

    def covariance(self) -> Array:
        r"""$\langle CC^\dagger\rangle$ normalized by $S$, for `gaussian.wick`; requires $S\ne0$."""
        n = self.border.shape[1]
        ordered = self._anticommutators(jnp.eye(n)) + self.border.T @ jnp.linalg.solve(self.A, self.border)
        return jnp.roll(ordered, n // 2, axis=1)

    def moments(self, rows: Array) -> Array:
        r"""Normalized products $\langle L_1\cdots L_k\rangle$ for `rows` of shape `(..., k, 2N)`; requires $S\ne0$."""
        return wick.fermion_moment(self.covariance(), rows)


def orbitals(left: Array, m: Array, right: Array) -> FermionTransition:
    r"""States with overlap $\det m$ and $\langle c_i^\dagger c_j\rangle=(\mathrm{left}\,m^{-1}\,\mathrm{right})_{ji}$.

    Two Slater determinants with frames $W_a,W_b$ have $m=W_b^\dagger W_a$, `left` $=W_a$
    and `right` $=W_b^\dagger$.
    """
    n, d = left.shape
    zero, gap = jnp.zeros((d, d)), jnp.zeros((d, n))
    A = jnp.block([[zero, m], [-m.T, zero]])
    return FermionTransition(A, jnp.block([[gap, right], [-left.T, gap]]), (-1) ** (d * (d - 1) // 2), True)


def pairs(F: Array, G: Array) -> FermionTransition:
    r"""$\langle F|\cdots|G\rangle$ for $|F\rangle=\exp(\frac12\sum_{ij}F_{ij}c_i^\dagger c_j^\dagger)|0\rangle$, not normalized."""
    n = len(F)
    one, zero = jnp.eye(n), jnp.zeros((n, n))
    A = jnp.block([[-G, one], [-one, F.conj()]])
    border = jnp.block([[zero, one], [one, zero]])
    return FermionTransition(A, border, (-1) ** (n * (n + 1) // 2 + n), False)


class BosonTransition(NamedTuple):
    r"""Logarithm of the overlap, and the complex mean and covariance of $R=(x,p)^T$ between two states."""

    log_overlap: Array
    mean: Array
    covariance: Array

    def product(self, rows: Array) -> tuple[Array, Array]:
        r"""Return $(v,\ell)$ with $S\langle L_1\cdots L_k\rangle=ve^\ell$, $L=\mathrm{row}\cdot R$."""
        return self.moments(rows), self.log_overlap

    def moments(self, rows: Array) -> Array:
        r"""Normalized products for `rows` of shape `(..., k, 2N)`."""
        return wick.boson_moment(self.mean, self.covariance, rows)


def displaced(a: Array, b: Array, x2: Array, p2: Array) -> BosonTransition:
    r"""$D(a)\rho D(b)^\dagger$ with $D(a)=e^{ip^Ta}$ and $\Gamma_b=\mathrm{diag}(x_2,p_2)$ without mean."""
    mean = jnp.concatenate((-(a + b) + 0j, 1j * p2 * (a - b)))
    return BosonTransition(-jnp.sum((a - b) ** 2 * p2) / 2, mean, jnp.diag(jnp.concatenate((x2, p2))))
