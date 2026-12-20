r"""Finite-cluster strong-coupling expansion of the Hubbard spin Hamiltonian."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ExchangeExpansion:
    r"""Hermitian spin Hamiltonian in the singly occupied occupation basis.

    The model is $K+UD$ with $D$ counting doubly occupied sites. The energy
    of a fully aligned state is zero. The three arrays multiply $U^{-1}$,
    $U^{-2}$ and $U^{-3}$, respectively. Their entries have dimensions of
    energy to the second, third and fourth powers.
    """

    second: Array
    third: Array
    fourth: Array

    def through_fourth(self, repulsion: Array) -> Array:
        r"""Evaluate all terms through fourth order for scalar or batched $U>0$."""
        inv = 1 / jnp.asarray(repulsion)[..., None, None]
        return inv * (self.second + inv * (self.third + inv * self.fourth))


def exchange_expansion(kinetic: Array, doublons: Array, single: Array) -> ExchangeExpansion:
    r"""Include every path through four hops on a finite half-filled cluster.

    Let $P$ denote the singly occupied subspace, $Q=1-P$, $A=QKP$ and
    $G=A^\dagger A$. As $DA=A$, the second- and third-order coefficients
    are $-G$ and $A^\dagger K A$. At fourth order, with
    $R=Q(D|_Q)^{-1}Q$, the coefficient is
    $G^2-(KA)^\dagger R(KA)$. The folded term $G^2$ cancels disconnected
    two-bond processes. In particular two simultaneous double occupations
    in the second term have weight $1/2$. Bipartite hopping gives zero
    third-order coefficient. The convention for the spin basis is the
    isometric embedding whose $P$ block is positive.

    Parameters
    ----------
    kinetic
        Hermitian matrix of the hopping operator $K$ in a half-filled
        many-body occupation basis, with no site-diagonal potential.
        The final two axes are basis indices. One fixed magnetization
        sector suffices for the corresponding spin block.
    doublons
        Diagonal entries of $D$, shape `(n,)`, in the same basis.
    single
        Indices of all basis states with $D=0$, shape `(m,)`. Their
        order defines the spin basis for the returned coefficients.

    Returns
    -------
    ExchangeExpansion
        Three coefficient matrices with shape `(..., m, m)`. The method is
        intended for checks on finite cells where $K$ is available densely.
    """
    k, d, p = map(jnp.asarray, (kinetic, doublons, single))
    if d.ndim != 1 or k.shape[-2:] != (len(d), len(d)):
        raise ValueError("Check the hopping matrix and the double occupation counts.")
    if p.ndim != 1 or not jnp.issubdtype(p.dtype, jnp.integer) or not 0 < len(p) <= len(d):
        raise ValueError("Provide the singly occupied indices in the desired spin basis.")
    a = k[..., :, p]
    g = a.conj().mT @ a
    b = k @ a
    inv = jnp.where(d > 0, 1 / jnp.maximum(d, 1), 0)
    return ExchangeExpansion(-g, a.conj().mT @ b, g @ g - b.conj().mT @ (inv[:, None] * b))
