"""Spinful Holstein Hamiltonian parameters shared by all spatial reductions."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


def nearest_neighbor(
    shape: tuple[int, ...], omega_b: float, g: float, t: float = 1.0
) -> Model:
    """Periodic hyperrectangle, counting a two-site direction as one bond."""
    if not 1 <= len(shape) <= 3 or any(L < 2 or L % 2 for L in shape) or omega_b <= 0:
        raise ValueError(
            "Require positive ω_b and one to three even lattice lengths ≥ 2."
        )
    hopping = jnp.zeros(shape)
    for axis in range(len(shape)):
        idx = [0] * len(shape)
        for offset in (-1, 1):
            idx[axis] = offset
            hopping = hopping.at[tuple(idx)].set(-t)
    return Model(hopping, omega_b, g)


class Model(NamedTuple):
    r"""Real inversion-even bipartite hopping $t_r$, phonon frequency $\omega_b$, and coupling $g$."""

    hopping: Array
    omega_b: float
    g: float
    sector = "lang_firsov"

    nearest_neighbor = staticmethod(nearest_neighbor)


def _check_mu(mu, sites):
    """Prevent a local source column from broadcasting into a hopping matrix."""
    if jnp.shape(mu) not in ((), (sites,)):
        raise ValueError(
            f"Expected scalar μ or a flat vector of {sites} local sources."
        )
