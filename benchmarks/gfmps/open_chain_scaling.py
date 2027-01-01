"""CPU scaling of local open-chain GfMPS contractions, not state optimization.

Run with PYTHONPATH=src python benchmarks/gfmps/open_chain_scaling.py.
Print compilation+execution and median of three warm executions separately.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.vqs import GaussianFPEPS


def timings():
    with jax.enable_x64():
        # Two different pure fiducials alternating along the chain.
        M0, M1 = (
            GaussianFPEPS.random(jax.random.key(seed), 1, 2, dim=1).M
            for seed in (42, 43)
        )
        print("sites,first_seconds,warm_median_seconds,max_abs_onsite,max_abs_cross")
        for n in (100, 1000, 10000, 100000):
            M = jnp.where((jnp.arange(n) % 2 == 0)[:, None, None], M0, M1)
            st = GaussianFPEPS(M, 1, 2, dim=1)
            M.block_until_ready()
            durations = []
            for _ in range(4):
                start = time.perf_counter()
                onsite, cross = st.open_chain_covariances()
                jax.block_until_ready((onsite, cross))
                durations.append(time.perf_counter() - start)
            print(n, durations[0], np.median(durations[1:]), float(jnp.max(jnp.abs(onsite))),
                  float(jnp.max(jnp.abs(cross))), sep=",")


if __name__ == "__main__":
    timings()
