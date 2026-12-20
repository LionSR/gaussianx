"""Metropolis–Hastings for batched PyTrees, with explicit proposal randomness."""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("propose", "measure"))
def metropolis_scan(initial, inputs, *, propose, measure):
    r"""Advance chains, returning the last state and a time-major measurement tree.

    Parameters
    ----------
    initial : PyTree
        A valid state, including caches and log weights. All leaves share the
        leading chain axes (none for one chain).
    inputs : PyTree
        Per-step keys or precomputed random variates with a leading time axis.
    propose : callable
        Given state and step input return (trial, log_ratio, log_uniform, aux).
        Include $\log q(x|y)-\log q(y|x)$ in log_ratio for asymmetric proposals.
        log_uniform must be the log of an independent uniform draw per chain.
        A forbidden trial has log_ratio equal to minus infinity.
    measure : callable
        Called as measure(next_state, accepted, aux) **after every attempt**.
        Use aux for proposal diagnostics; rejected trials leave all caches intact.

    Notes
    -----
    Define the callbacks once, or close over parameters inside an outer jit.
    Supply fresh inputs with the returned state to continue in bounded chunks.
    """

    def step(state, item):
        trial, ratio, log_u, aux = propose(state, item)
        accepted = log_u < jnp.minimum(0, ratio)

        def select(new, old):
            if old.shape[: accepted.ndim] != accepted.shape:
                raise ValueError("chain axes must be a prefix of each state leaf")
            mask = accepted.reshape(accepted.shape + (1,) * (old.ndim - accepted.ndim))
            return jnp.where(mask, new, old)

        state = jax.tree.map(select, trial, state)
        return state, measure(state, accepted, aux)

    return jax.lax.scan(step, initial, inputs)
