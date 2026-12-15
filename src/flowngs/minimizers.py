"""Compiled quasi-Newton minima of real JAX functions; not root finders.

Needs Optax, from the `solvers` extra.
"""

from typing import NamedTuple

import jax
import optax
from jax import Array

from . import dynamics


class Minimum(NamedTuple):
    x: object  # PyTree of the end point
    value: Array
    gradient: Array  # largest absolute component at x
    steps: Array  # accepted line searches
    converged: Array  # gradient ≤ gtol


def lbfgs(fun, x0, *args, gtol: float, max_steps: int, memory: int = 10) -> Minimum:
    """L-BFGS with a zoom line search for fun(x, *args) on a real PyTree.

    One `lax.while_loop` of Optax updates; each search reuses the value and
    gradient of its accepted point. The loop ends when the largest gradient
    component is at most gtol, after max_steps searches, on a non-finite
    gradient, or when a search fails. A search accepts a step on sufficient
    decrease of the value or, where the values agree to a relative 1e-6, on
    the Hager–Zhang slope test, which resolves a minimum below the rounding
    of fun. It fails when both are lost in rounding; the trial step is then
    discarded. Pure: usable under jit and vmap, where a batch runs until its
    slowest member stops. Nothing raises: read `converged`, and certify the
    end point separately. A small gradient is a stationary point of this
    chart, not a global minimum.
    """
    # A search may halve a unit step down to its rounding: Optax's default of
    # 20 trials gives up where a chart needs steps near 1e-6.
    search = optax.scale_by_zoom_linesearch(53, initial_guess_strategy="one")
    optimizer = optax.lbfgs(memory_size=memory, linesearch=search)

    def loss(x):
        return fun(x, *args)

    evaluate = optax.value_and_grad_from_state(loss)

    def running(carry):
        steps, _, _, _, grad, searched = carry
        return searched & (steps < max_steps) & (dynamics.max_abs(grad) > gtol)

    def step(carry):
        steps, x, state, value, grad, _ = carry
        updates, moved = optimizer.update(
            grad, state, x, value=value, grad=grad, value_fn=loss
        )
        searched = optax.tree.get(moved, "info").decrease_error == 0
        trial = optax.apply_updates(x, updates)
        accepted = steps + 1, trial, moved, *evaluate(trial, state=moved), searched
        return optax.tree.where(
            searched, accepted, (steps, x, state, value, grad, searched)
        )

    start = optimizer.init(x0)
    steps, x, _, value, grad, _ = jax.lax.while_loop(
        running, step, (0, x0, start, *evaluate(x0, state=start), True)
    )
    gradient = dynamics.max_abs(grad)
    return Minimum(x, value, gradient, steps, gradient <= gtol)
