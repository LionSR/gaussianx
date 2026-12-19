"""Inspect state donation on the actual backend, with no transfer in the loop.

For CUDA use JAX_PLATFORMS=cuda; do not silently substitute a CPU backend.
Sizes are compiler estimates in bytes, not measured hardware peak memory.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import driver, operator, vqs


def measure(state, H):
    rhs = type(state).imaginary_time_rhs
    # Stage inputs once. Both paths compile the loop behind driver.run.
    args = jax.device_put((state, H, 0.001, 4))
    results = []
    for donate in (False, True):
        kernel = jax.jit(partial(driver.evolve, rhs), donate_argnums=0 if donate else ())
        compiled = kernel.lower(*args).compile()
        stats = compiled.memory_analysis()
        with jax.transfer_guard("disallow_explicit"):
            out = compiled(*args)
            jax.block_until_ready(out)
        results.append(out)
        print(
            type(H).__name__,
            donate,
            stats.argument_size_in_bytes,
            stats.output_size_in_bytes,
            stats.alias_size_in_bytes,
            stats.temp_size_in_bytes,
        )
    jax.tree.map(np.testing.assert_allclose, *results)


if __name__ == "__main__":
    print(jax.devices())
    print("model donated arguments output aliased temporary")
    with jax.enable_x64():
        measure(vqs.BosonGaussian.vacuum(64), operator.Harmonic(jnp.eye(128), 0.05))
        rho = jnp.diag(jnp.tile(jnp.array([1.0, 0.0]), 64))
        t = jnp.diag(jnp.ones(31), 1)
        measure(vqs.FermionGaussian(rho), operator.Hubbard(t + t.T, -1.5))
