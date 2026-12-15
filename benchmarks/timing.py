"""Common timing convention for CPU and accelerator comparisons."""

from time import perf_counter

import jax
import numpy as np


def timed(repeats, f, *args):
    """Return the last result and median synchronized milliseconds after warmup."""
    jax.block_until_ready(f(*args))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = jax.block_until_ready(f(*args))
        samples.append(perf_counter() - start)
    return result, 1000 * np.median(samples)
