r"""Spin observables after eliminating virtual charge fluctuations at half filling.

The input state lives in the singly occupied sector. These formulas transform
the observable only. They do not determine the thermal state or the exchange
couplings of a higher-order effective Hamiltonian.
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class SpinProducts(NamedTuple):
    r"""Contributions to $\langle m_i m_j\rangle$ through second order in hopping.

    Here $m_i=n_{i\uparrow}-n_{i\downarrow}$. The first term includes the
    zeroth-order correlation. The contact term accounts for intermediate
    states outside the singly occupied sector between the spin insertions.
    """

    intraband: Array
    contact: Array

    @property
    def equal_time(self) -> Array:
        r"""The full equal-time product, including the on-site moment."""
        return self.intraband + self.contact


def spin_products(
    correlations: Array, hopping_over_u: Array, *, origin: int | None = None
) -> SpinProducts:
    r"""Dress spin products of an SU(2)-invariant state at half filling.

    Let $C_{ij}=4\langle S_i^z S_j^z\rangle$ in the spin subspace, where
    $C_{ii}=1$. Set $W_{ij}=|t_{ij}/U|^2$ for distinct sites and
    $L(W)=\mathrm{diag}(W\mathbf 1)-W$. The product of two separately
    projected spin operators is $C-L(W)C-CL(W)$ through second order.
    Projecting the equal-time product gives an additional
    $L(W\odot(1+C))$, where $\odot$ denotes entrywise multiplication.
    Both expressions preserve the sum over all pairs.

    Parameters
    ----------
    correlations
        Array of shape `(..., n, n)`. With `origin` set, supply only its
        corresponding row of shape `(..., n)` for a translation-invariant
        state on a Bravais lattice with translation-invariant hopping.
    hopping_over_u
        Hermitian matrix of shape `(n, n)` of spin-independent hopping
        amplitudes divided by a common repulsion $U>0$. Diagonal entries
        are ignored. The model has no site-dependent potential.
    origin
        In the homogeneous case the two endpoint contributions coincide.
        The input may cover a finite displacement window with open edges.
        Use only outputs whose entire hopping neighbourhood is present,
        including the neighbourhood of the origin.

    Returns
    -------
    SpinProducts
        Low-energy product and contact correction, each with the shape of
        `correlations`. Their sum is the observable for equal-time imaging.
    """
    c, h = jnp.asarray(correlations), jnp.asarray(hopping_over_u)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError("Supply a square matrix of hopping amplitudes divided by U.")
    n = h.shape[0]
    shape = (n, n) if origin is None else (n,)
    if c.shape[-len(shape) :] != shape:
        raise ValueError(f"Expected trailing correlation shape {shape}.")
    w = jnp.where(jnp.eye(n, dtype=bool), 0.0, h.real**2 + h.imag**2)
    degree = w.sum(axis=-1)
    if origin is not None:
        if not 0 <= origin < n:
            raise ValueError("The origin must be a site in the supplied window.")
        intraband = c + 2 * (c @ w - c * degree)
        shared = w[origin] * (1 + c)
        contact = (-shared).at[..., origin].set(shared.sum(axis=-1))
    else:
        intraband = c + (w @ c - degree[:, None] * c) + (c @ w - c * degree)
        shared = w * (1 + c)
        ids = jnp.arange(n)
        contact = (-shared).at[..., ids, ids].set(shared.sum(axis=-1))
    return SpinProducts(intraband, contact)
