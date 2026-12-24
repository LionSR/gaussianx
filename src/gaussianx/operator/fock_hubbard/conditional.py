r"""Traces over one spin species of a reference state with given occupations of the control sites.

A `SpinSlater` or `CanonicalSpinSlater` reference is a product of one density matrix
$\rho_0$ for each spin. The pre-layer contractions in `prelayer` are sums of products of
the traces in this module, one for each spin.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ...gaussian import canonical, pfaffian
from ...transformations.fock_unitary import scaled_canonical_matrix
from ...vqs.slater import CanonicalSpinSlater, SpinSlater


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _SpinReference:
    r"""One spin species of a reference state, and the sites outside the control block.

    `matrix` holds the orbitals `(L, n)` of a Slater determinant or, if `thermal`, the
    matrix `(L, L)` whose $n$-th exterior power is the canonical density matrix.
    """

    matrix: Array
    free: Array
    n: int = field(metadata={"static": True})
    thermal: bool = field(metadata={"static": True})


def _spin_references(
    ref: SpinSlater | CanonicalSpinSlater, free: Array
) -> tuple[_SpinReference, _SpinReference]:
    """Both spins of `ref`. An empty or full thermal species is a Slater determinant."""
    if isinstance(ref, SpinSlater):
        down, up = (_SpinReference(W, free, W.shape[1], False) for W in (ref.down, ref.up))
        return down, up

    def species(V: Array, x: Array, n: int) -> _SpinReference:
        if n in (0, V.shape[0]):
            return _SpinReference(jnp.eye(V.shape[0], n, dtype=V.dtype), free, n, False)
        return _SpinReference(scaled_canonical_matrix(V, x, n), free, n, True)

    return species(ref.V_dn, ref.x_dn, ref.n_dn), species(ref.V_up, ref.x_up, ref.n_up)


def _concatenate(blocks: tuple[Array, ...], axis: int) -> Array:
    """Concatenate matrices along `axis` after broadcasting their batch axes."""
    batch = jnp.broadcast_shapes(*(x.shape[:-2] for x in blocks))
    return jnp.concatenate([jnp.broadcast_to(x, batch + x.shape[-2:]) for x in blocks], axis=axis)


@jax.jit
def _conditional_trace(
    ref: _SpinReference, M: Array, filled: Array, bras: Array | None = None, kets: Array | None = None
) -> Array:
    r"""$\mathrm{Tr}\bigl(\rho_0\, \psi_1^\dagger \cdots \psi_k^\dagger\, \Lambda(M)\, \phi_k \cdots \phi_1\bigr)$ for one spin species.

    The rows of `bras` and `kets`, of shape `(..., p, L)`, are the coefficients of the first `p` modes
    $\psi_a = \sum_s \mathrm{bras}_{as} c_s$ and $\phi_a = \sum_s \mathrm{kets}_{as} c_s$.
    The other modes, in both products, are the control sites `filled` of shape `(..., k - p)`.
    $\Lambda(M)$ transforms each of the other $n - k$ particles by the block of `M`, of shape
    `(..., L, L)`, on the free sites, and vanishes if one of them is on a control site.
    """
    dtype = jnp.result_type(ref.matrix, M, *(x for x in (bras, kets) if x is not None))
    W, free = ref.matrix.astype(dtype), ref.free
    sites = jnp.eye(W.shape[0], dtype=dtype)[filled]
    bras, kets = (sites if x is None else _concatenate((x.astype(dtype), sites), -2) for x in (bras, kets))
    k = kets.shape[-2]
    if not 0 <= ref.n - k <= len(free):
        return jnp.zeros(jnp.broadcast_shapes(*(x.shape[:-2] for x in (M, bras, kets))), dtype=dtype)

    destroyed = kets @ W
    rotated = M.astype(dtype)[..., free[:, None], free] @ W[free]
    if ref.thermal:
        created = bras.conj().mT
        corner, inner = destroyed @ created, rotated[..., free]
        blocks = ((corner, destroyed[..., free]), (rotated @ created, inner))
    else:
        created = (bras @ W).conj().mT
        corner, inner = jnp.zeros((k, k), dtype=dtype), W[free].conj().T @ rotated
        blocks = ((corner, -destroyed), (created, inner))
    bordered = _concatenate(tuple(_concatenate(row, -1) for row in blocks), -2)
    if ref.thermal:
        return canonical.exterior_trace_fourier(bordered, ref.n - k, border=k)
    return pfaffian.det_smooth(bordered)


@jax.jit
def _conditional_density(ref: _SpinReference, filled: Array) -> tuple[Array, Array]:
    r"""Probability $\mathrm{Tr}(\rho_0 P)$ and unnormalized density matrix $G_{sr} = \mathrm{Tr}(\rho_0 P c_r^\dagger c_s)$ of the free sites.

    $P$ projects on states in which exactly the control sites `filled` are occupied. $G$ is the
    derivative of $\mathrm{Tr}(\rho_0 P \Lambda(M))$ at $M = 1$.
    """
    eye = jnp.eye(ref.matrix.shape[0], dtype=ref.matrix.dtype)
    trace = jax.value_and_grad(_conditional_trace, argnums=1, holomorphic=jnp.iscomplexobj(eye))
    probability, slope = trace(ref, eye, filled)
    return probability.real, slope[ref.free[:, None], ref.free].T
