"""Spinful Holstein Hamiltonian parameters shared by all spatial reductions."""

from __future__ import annotations

import jax.numpy as jnp

from ...operator.coupled import (
    Holstein as Model,
    _holstein_nearest_neighbor as nearest_neighbor,
)


def _check_mu(mu, sites):
    """Prevent a local source column from broadcasting into a hopping matrix."""
    if jnp.shape(mu) not in ((), (sites,)):
        raise ValueError(
            f"Expected scalar μ or a flat vector of {sites} local sources."
        )


__all__ = ["Model", "nearest_neighbor"]
