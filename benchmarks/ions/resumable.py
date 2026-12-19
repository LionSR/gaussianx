"""Resumable L-BFGS: the loop of `gaussianx.minimizers.lbfgs` cut into compiled chunks.

`start` evaluates the first point, `advance` runs the same Optax updates and zoom
searches as `lbfgs` until a given step count, and `minimum` reads the result. The
carry holds the whole optimizer state, including the curvature pairs, so a run cut
into chunks takes exactly the steps of an uncut one. `save` writes the carry
atomically and `load` restores it, so a job stopped by its time limit loses at most
one chunk. All functions are pure and work under `jax.vmap`, where a batch of starts
advances together; a member that has stopped is carried along unchanged.

Written against the minimizer of this branch so that it reproduces the stored runs;
it is meant to move into `gaussianx.minimizers` next to `lbfgs`.
"""

import os
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from optax._src.linesearch import zoom_linesearch

from gaussianx import dynamics
from gaussianx.solvers import Minimum


class Carry(NamedTuple):
    steps: jax.Array
    x: object
    state: object  # Optax L-BFGS state: the curvature pairs
    value: jax.Array
    grad: object
    searched: jax.Array  # False once a line search has failed


def _directions(memory):
    return optax.lbfgs(memory_size=memory, linesearch=None)


@partial(jax.jit, static_argnums=0, static_argnames="memory")
def start(fun, x0, *args, memory: int = 10) -> Carry:
    value, grad = jax.value_and_grad(lambda x: fun(x, *args))(x0)
    return Carry(jnp.asarray(0), x0, _directions(memory).init(x0), value, grad, jnp.asarray(True))


@partial(jax.jit, static_argnums=0, static_argnames=("memory", "zoom_steps"))
def advance(fun, carry: Carry, *args, gtol, until, memory: int = 10, zoom_steps: int = 53) -> Carry:
    """Continue until `until` accepted steps, a gradient component at most `gtol`, or a failed search."""
    directions = _directions(memory)
    start_search, advance_search, searching = zoom_linesearch(zoom_steps)
    evaluate = jax.value_and_grad(lambda x: fun(x, *args))

    def trial(search):
        ended = jnp.full_like(search.value, -jnp.inf), optax.tree.zeros_like(search.grad)
        located = advance_search(search, value_and_grad_fn=lambda _: ended, fn_kwargs={})
        found = evaluate(optax.tree.add_scale(search.params, located.stepsize, search.updates))
        return advance_search(search, value_and_grad_fn=lambda _: found, fn_kwargs={})

    def running(c):
        return c.searched & (c.steps < until) & (dynamics.max_abs(c.grad) > gtol)

    def step(c):
        updates, moved = directions.update(c.grad, c.state, c.x)
        search = jax.lax.while_loop(searching, trial, start_search(updates, c.x, value=c.value, grad=c.grad))
        searched = search.decrease_error == 0
        accepted = Carry(
            c.steps + 1, optax.tree.add_scale(c.x, search.stepsize, updates), moved, search.value, search.grad, searched
        )
        return optax.tree.where(searched, accepted, c._replace(searched=searched))

    return jax.lax.while_loop(running, step, carry)


def stopped(carry: Carry, gtol, until) -> jax.Array:
    """True where `advance` would not take another step."""
    return ~carry.searched | (carry.steps >= until) | (dynamics.max_abs(carry.grad) <= gtol)


def minimum(carry: Carry, gtol) -> Minimum:
    gradient = dynamics.max_abs(carry.grad)
    return Minimum(carry.x, carry.value, gradient, carry.steps, gradient <= gtol)


def save(path: Path, carry: Carry, **extra) -> None:
    """Write the carry's leaves (and `extra` arrays) to `path` atomically."""
    leaves = jax.tree.leaves(carry)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, *(np.asarray(leaf) for leaf in leaves), **extra)
    os.replace(tmp, path)


def load(path: Path, like: Carry) -> tuple[Carry, dict]:
    """The carry saved at `path`, with the structure of `like`, and the extra arrays."""
    with np.load(path) as stored:
        n = len(jax.tree.leaves(like))
        leaves = [jnp.asarray(stored[f"arr_{i}"]) for i in range(n)]
        extra = {k: stored[k] for k in stored.files if not k.startswith("arr_")}
    return jax.tree.unflatten(jax.tree.structure(like), leaves), extra
