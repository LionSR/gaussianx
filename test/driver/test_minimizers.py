"""Stopping rules and batching of the compiled minimizer, not Optax itself."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

# Optax is in the `solvers` extra, not in `test`.
minimizers = pytest.importorskip("flowngs.minimizers")


def _valley(x, scale):
    """Rosenbrock valley on a PyTree, with its minimum at a = scale, b = scale²."""
    a, b = x["a"], x["b"]
    return jnp.sum((a - scale) ** 2 + 100 * (b - a**2) ** 2)


def test_lbfgs_pytree_budget_and_batch():
    scale = jnp.array([1.0, 0.5])
    seeds = {"a": jnp.array([[-1.2, 0.3], [2.0, -1.0]]), "b": jnp.ones((2, 2))}

    @jax.jit
    def solve(seed, max_steps):
        return minimizers.lbfgs(_valley, seed, scale, gtol=1e-9, max_steps=max_steps)

    seed = jax.tree.map(lambda leaf: leaf[0], seeds)
    found = solve(seed, 200)
    assert found.converged and found.gradient <= 1e-9 and found.steps < 200
    assert_allclose(found.x["a"], scale, atol=1e-9)
    assert_allclose(found.x["b"], scale**2, atol=1e-9)
    assert_allclose(found.value, 0, atol=1e-18)

    short = solve(seed, 3)
    assert short.steps == 3 and not short.converged
    assert short.value < _valley(seed, scale)

    batch = jax.vmap(solve, in_axes=(0, None))(seeds, 200)
    assert batch.converged.all() and batch.steps[0] == found.steps
    assert batch.steps[0] != batch.steps[1]
    assert_allclose(batch.x["a"], jnp.broadcast_to(scale, (2, 2)), atol=1e-9)
