"""Stopping rules and batching of the compiled minimizer, not Optax itself."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx import minimizers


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


def test_lbfgs_screened_finds_the_lowest_basin_and_batches():
    def wells(x, tilt):
        return jnp.sum((x**2 - 1) ** 2) + tilt * jnp.sum(x)

    axis = jnp.linspace(-2.0, 2.0, 9)
    candidates = jnp.stack([a.ravel() for a in jnp.meshgrid(axis, axis, indexing="ij")], axis=-1)

    @jax.jit
    def solve(tilt):
        return minimizers.lbfgs_screened(wells, candidates, tilt, n_starts=3, gtol=1e-10, max_steps=100)

    found = solve(0.3)
    every = jax.vmap(lambda x0: minimizers.lbfgs(wells, x0, 0.3, gtol=1e-10, max_steps=100))(candidates)
    assert found.converged and found.x.shape == (2,)
    assert_allclose(found.value, every.value.min(), atol=1e-12)
    assert (found.x < -1).all()

    batch = jax.vmap(solve)(jnp.array([0.3, -0.3]))
    assert batch.converged.all()
    assert_allclose(batch.x[1], -batch.x[0], atol=1e-8)
    assert_allclose(batch.value[1], batch.value[0], atol=1e-12)
