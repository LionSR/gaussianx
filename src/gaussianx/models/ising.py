r"""Exact thermal states of the open Ising chain in a transverse field, from free fermions.

$$
H = -J \sum_{i=0}^{L-2} Z_i Z_{i+1} - h \sum_{i=0}^{L-1} X_i
$$

With the Majorana operators $a_{1,j} = \bigl(\prod_{l<j} X_l\bigr) Z_j$ and
$a_{2,j} = -\bigl(\prod_{l<j} X_l\bigr) Y_j$ this is $H = i a_1^{\mathsf{T}} M a_2$, where $M$ has $h$ on the diagonal
and $-J$ below it. The singular values $s_k$ of $M = U \mathrm{diag}(s) V^{\mathsf{T}}$ belong to $L$ independent modes,

$$
H = -\sum_{k=0}^{L-1} s_k \sigma_k, \qquad \sigma_k = \pm 1.
$$

No bond closes the chain, so no sign depends on the fermion parity: the $2^L$ choices of the $\sigma_k$ are the whole
spectrum of the spins, and every average is a trace over all spin states.

Energies and entropies are per site, entropies are in nats, and $C_{zz}$ is the average over the $L - 1$ bonds.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array, nn

from .. import solvers
from ..fock import renyi2_weights
from ..gaussian import fermions


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class OpenIsingChain:
    r"""Open chain of $L \ge 2$ spins with the coupling $J$ and the transverse field $h$ of Pauli matrices."""

    L: int = field(metadata={"static": True})
    J: Array | float = 1.0
    h: Array | float = 1.0

    def __post_init__(self) -> None:
        if self.L < 2:
            raise ValueError("An open chain has at least two sites.")

    def coupling_matrix(self) -> Array:
        r"""The matrix $M$ with $h$ on the diagonal and $-J$ below it."""
        return self.h * jnp.eye(self.L) - self.J * jnp.eye(self.L, k=-1)

    def singular_values(self) -> Array:
        r"""Mode energies $s_k \ge 0$ in descending order. The gap above the ground state is $2 s_{L-1}$."""
        return jnp.linalg.svd(self.coupling_matrix(), compute_uv=False)


def _averages(u: Array, s: Array, vh: Array, sigma: Array) -> dict[str, Array]:
    r"""Energy, $m_x$ and $C_{zz}$ for the averages $\langle \sigma_k \rangle$ on the last axis of `sigma`."""
    cross = (u * sigma[..., None, :]) @ vh  # -i <a_1 a_2^T>
    return {
        "energy": -(sigma * s).mean(-1),
        "mx": jnp.diagonal(cross, axis1=-2, axis2=-1).mean(-1),
        "zz": -jnp.diagonal(cross, offset=-1, axis1=-2, axis2=-1).mean(-1),
    }


def gibbs_observables(chain: OpenIsingChain, beta: Array | float) -> dict[str, Array]:
    r"""Averages in the Gibbs state $e^{-\beta H} / Z$ at $\beta \in [0, \infty]$, in $O(L^3)$ operations.

    The keys are `beta`, `energy`, `mx`, `zz`, `entropy` (von Neumann), `renyi2` ($-\ln \mathrm{tr} \rho^2$) and
    `free_energy` ($e - s / \beta$). All arrays have the shape of `beta`.
    """
    beta = jnp.asarray(beta, float)
    u, s, vh = jnp.linalg.svd(chain.coupling_matrix())
    finite = jnp.minimum(beta, jnp.sqrt(jnp.finfo(beta.dtype).max))  # at beta = inf a mode with s = 0 stays free
    gap = 2.0 * finite[..., None] * s
    excited = nn.sigmoid(-gap)  # probability of sigma_k = -1
    out = _averages(u, s, vh, 1.0 - 2.0 * excited)
    entropy = fermions.mode_entropy(gap).mean(-1)
    renyi2 = -jnp.log1p(-2.0 * excited * (1.0 - excited)).mean(-1)
    return {"beta": beta, **out, "entropy": entropy, "renyi2": renyi2, "free_energy": out["energy"] - entropy / beta}


def renyi2_observables(chain: OpenIsingChain, beta: Array | float) -> dict[str, Array]:
    r"""Averages in the Rényi-2 state, which minimizes $\mathrm{tr}(\rho H) + \ln(\mathrm{tr} \rho^2) / \beta$.

    Its spectrum over the $2^L$ energies, $p_n \propto (E_c - E_n)_+$, is that of `fock.renyi2_weights`. It is not a
    Gibbs state, and it is the ground state once $2 / \beta$ is smaller than the gap. The keys are `beta`, `energy`,
    `mx`, `zz`, `renyi2`, `free_energy` ($e - s_2 / \beta$) and `support`, the number of energies with $p_n > 0$.
    """
    if chain.L > 16:
        raise ValueError("The Rényi-2 state takes the energies of all 2^L states, which is possible up to L = 16.")
    beta = jnp.asarray(beta, float)
    u, s, vh = jnp.linalg.svd(chain.coupling_matrix())
    excited = jnp.arange(2**chain.L)[:, None] >> jnp.arange(chain.L) & 1
    weights = jax.vmap(renyi2_weights, (None, 0))(2.0 * excited @ s, beta.ravel()).reshape(*beta.shape, 2**chain.L)
    out = _averages(u, s, vh, 1.0 - 2.0 * weights @ excited)
    renyi2 = -jnp.log((weights**2).sum(-1)) / chain.L
    support = jnp.count_nonzero(weights, axis=-1)
    return {"beta": beta, **out, "renyi2": renyi2, "free_energy": out["energy"] - renyi2 / beta, "support": support}


@jax.jit(static_argnames="observables")
def at_energy(
    observables: Callable[[OpenIsingChain, Array], dict[str, Array]], chain: OpenIsingChain, energy: Array | float
) -> dict[str, Array]:
    r"""The averages of `gibbs_observables` or `renyi2_observables` at the $\beta$ where the energy is `energy`.

    Energies below the ground state or above zero, as sampling can give them, are moved to the end of the range. The
    energy of the Rényi-2 state can jump at some $\beta$, for example without coupling. For an energy inside of such a
    jump the result is the state on one side of it.
    """
    lowest = -chain.singular_values().mean()  # at beta = inf; the energy is zero at beta = 0
    energy = jnp.clip(jnp.asarray(energy, float), lowest, 0.0)

    def excess(q: Array, target: Array) -> Array:  # beta = 1 / q - 1 covers [0, inf]
        return observables(chain, 1.0 / q - 1.0)["energy"] - target

    def solve(target: Array) -> Array:
        ends = dict(f_lower=lowest - target, f_upper=-target)
        return solvers.bracketed(excess, 0.0, 1.0, target, **ends)[0]

    q = jax.vmap(solve)(energy.ravel()).reshape(energy.shape)
    return observables(chain, 1.0 / q - 1.0)


__all__ = ["OpenIsingChain", "at_energy", "gibbs_observables", "renyi2_observables"]
