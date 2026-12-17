"""Time and memory of the all-interval Jordan–Wigner string table."""

import resource
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx.gaussian import fermions, strings
from gaussianx.models import ions

HERE = Path(__file__).parent


def paired_state(N: int, seed: int = 0):
    """Random pure paired Gaussian: a real rotation of the Majorana vacuum."""
    A = np.random.default_rng(seed).normal(size=(2 * N, 2 * N)) / np.sqrt(N)
    O = jax.scipy.linalg.expm(jnp.asarray(A - A.T))
    vacuum = fermions.majorana_covariance(jnp.diag(jnp.repeat(jnp.array([1.0, 0]), N)))
    return fermions.nambu_covariance(O @ vacuum @ O.T)


def timed(function, argument, repeats):
    """Seconds for the first call (with compilation) and the best later call."""
    laps = []
    for _ in range(repeats + 1):
        start = perf_counter()
        jax.block_until_ready(function(argument))
        laps.append(perf_counter() - start)
    return laps[0], min(laps[1:])


def measure(N: int, repeats: int):
    Gamma_f = paired_state(N)
    weights = ions.dipolar(N)

    def kinetic(Gamma_f):
        return jnp.sum(weights * strings.hopping(Gamma_f)).real

    d = np.arange(1, N)
    # Four real Pfaffians of order 2d for each of the N − d intervals of length d.
    entries = 4 * (N - d) * (2 * d) ** 2
    first, value = timed(jax.jit(kinetic), Gamma_f, repeats)
    first_grad, grad = timed(jax.jit(jax.value_and_grad(kinetic)), Gamma_f, repeats)
    # ru_maxrss is in bytes on macOS and in kibibytes on Linux.
    unit = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**30
    return {
        "N": N,
        "pfaffian_work": int((4 * (N - d) * (2 * d) ** 3).sum()),
        "largest_batch_MiB": 8 * entries.max() / 2**20,
        "largest_batch_distance": int(d[entries.argmax()]),
        "compile_value_s": first - value,
        "value_s": value,
        "compile_gradient_s": first_grad - grad,
        "gradient_s": grad,
        "peak_rss_GiB": peak,
    }


def main(sizes: tuple[int, ...] = (16, 24, 32, 48, 64, 96), repeats: int = 3):
    """Profile ⟨σ⁺_i σ⁻_j⟩ for all pairs and its gradient on one process.

    Args:
        sizes: chain lengths, in ascending order so that the peak resident
            memory of each row is attained at that size.
        repeats: timed calls after the compiling one; the minimum is kept.
    """
    with jax.enable_x64():
        frame = pd.DataFrame([measure(N, repeats) for N in sorted(sizes)])
    frame.to_csv(
        HERE / "profile.csv", index=False, lineterminator="\n", float_format="%.4g"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    tyro.cli(main)
