r"""Initial states for the $\mathrm{U}(1)$ and $\mathrm{SU}(2)$ gauge theories on a chain (`1805.05190`).

They are Slater determinants for the Hamiltonians `operator.Schwinger1D` and `operator.SU2Gauge1D`. From there,
`minimizers.minimize` finds the ground state and `driver.RealTime` the evolution of a string.
"""

import jax.numpy as jnp
import numpy as np

from ..operator.schwinger import SU2Gauge1D
from ..transformations.gauge_1d import staggered_chain
from ..vqs import SlaterKet


def _filled(n_modes: int, modes) -> SlaterKet:
    return SlaterKet(jnp.eye(n_modes)[:, np.asarray(modes)])


def u1_bare_vacuum(N: int) -> SlaterKet:
    r"""Vacuum of the $\mathrm{U}(1)$ theory without hopping: the sites 0, 2, ... are filled."""
    return _filled(N, range(0, N, 2))


def su2_bare_vacuum(N: int) -> SlaterKet:
    r"""Vacuum of the $\mathrm{SU}(2)$ theory without hopping: the sites 0, 2, ... are filled with both colors."""
    return _filled(2 * N, [*range(0, N, 2), *range(N, 2 * N, 2)])


def u1_string(state: SlaterKet, n1: int, n2: int) -> SlaterKet:
    r"""Normalized state $\phi_{n_1}^\dagger \phi_{n_2} |\psi\rangle$: a pair of charges and the string between them."""
    N = state.n_modes
    if not (0 <= n1 < N and 0 <= n2 < N) or n1 == n2:
        raise ValueError(f"The string needs two different sites of the {N}, not {n1} and {n2}.")
    # After the rotation only the first orbital has weight on n2, and the fermion of this orbital is removed.
    orbitals = state.orbitals
    if not jnp.linalg.norm(orbitals[n2]) > 1e-7:
        raise ValueError(f"The site {n2} is empty.")
    rotation, _ = jnp.linalg.qr(orbitals[n2].conj()[:, None], mode="complete")
    kept = (orbitals @ rotation)[:, 1:]
    added = jnp.eye(N, dtype=kept.dtype)[n1] - kept @ kept[n1].conj()
    if not jnp.linalg.norm(added) > 1e-7:
        raise ValueError(f"The site {n1} is already full.")
    return SlaterKet(jnp.column_stack([added / jnp.linalg.norm(added), kept]))


def u1_screened_charges(N: int, n1: int, n2: int, pairs: int) -> SlaterKet:
    r"""Bare vacuum with holes near `n1` and fermions near `n2`, which screen static charges $+Q$ and $-Q$ there.

    The holes are on the filled sites of the bare vacuum nearest to `n1`, the fermions on the empty ones nearest
    to `n2`, as many `pairs` of both. The static charges themselves belong to the Hamiltonian.
    """
    if not 0 <= pairs <= N // 2:
        raise ValueError(f"A chain of {N} sites has room for 0 to {N // 2} pairs, not {pairs}.")

    def nearest(sites, center):
        return sites[np.argsort(np.abs(sites - center), kind="stable")[:pairs]]

    filled, empty = np.arange(0, N, 2), np.arange(1, N, 2)
    return _filled(N, [*np.setdiff1d(filled, nearest(filled, n1)), *nearest(empty, n2)])


def su2_singlet_sector(number: int) -> tuple[float, float]:
    r"""Signs $(s_1, s_2) = (-i^{\mathcal{N}}, -1)$ of `SU2Gauge1D` for color singlets.

    The `number` $\mathcal{N}$ of fermions has to be even.
    """
    if number % 2:
        raise ValueError(f"Two static charges and {number} fermions have no color singlet.")
    return (1.0 if number % 4 else -1.0), -1.0


def su2_screened_charges(H: SU2Gauge1D, number: int) -> SlaterKet:
    r"""Two static charges in color singlets with one fermion each, on the sites `H.n1` and `H.n2`.

    In the frame of `H` the fermion on `n1` has the color $(|0\rangle - s_1 |1\rangle) / \sqrt{2}$, and the one on `n2`
    the color $|0\rangle$ for $s_2 = -1$ or $|1\rangle$ for $s_2 = 1$. The other `number` - 2 fermions fill the lowest
    levels of the chain without these two sites, the same ones for both colors.
    """
    N, sites = H.N, np.array([H.n1, H.n2])
    if number % 2 or not 2 <= number <= 2 * N - 2:
        raise ValueError(f"The number of fermions has to be even and from 2 to {2 * N - 2}, not {number}.")
    rest = np.delete(np.arange(N), sites)
    chain = staggered_chain(N, H.eps, H.mass)[np.ix_(rest, rest)]
    levels = jnp.zeros((N, number // 2 - 1)).at[rest].set(jnp.linalg.eigh(chain)[1][:, : number // 2 - 1])
    colors = jnp.array([[1.0, -H.s1], [np.sqrt(2.0) * (H.s2 < 0), np.sqrt(2.0) * (H.s2 > 0)]]) / np.sqrt(2.0)
    screening = jnp.zeros((2, N, 2)).at[:, sites, np.arange(2)].set(colors.T).reshape(2 * N, 2)
    return SlaterKet(jnp.hstack([screening, jnp.kron(jnp.eye(2), levels)]))


__all__ = [
    "su2_bare_vacuum",
    "su2_screened_charges",
    "su2_singlet_sector",
    "u1_bare_vacuum",
    "u1_screened_charges",
    "u1_string",
]
