# Finite Gaussian fermionic MPS

The existing `GaussianFPEPS(dim=1)` describes uniform rings through the
Bloch symbol. The open-chain method uses the same fiducial convention
for a chain with independent Gaussian terminal states and optional
site-dependent tensors. It contracts one-site and neighboring-site
covariances, not a full physical covariance matrix or optimized state.

```python
import jax
import jax.numpy as jnp
from gaussianx.vqs import GaussianFPEPS

with jax.enable_x64():
    a = GaussianFPEPS.random(jax.random.key(42), 1, 2, dim=1)
    b = GaussianFPEPS.random(jax.random.key(43), 1, 2, dim=1)
    M = jnp.stack([a.M, b.M] * 500)
    chain = GaussianFPEPS(M, 1, 2, dim=1)
    onsite, cross = chain.open_chain_covariances()
```

The sweeps use the block-tridiagonal Schur complement with the existing
shift-and-antisymmetrize regularization. At fixed physical mode number
and virtual Majorana count, time and storage are linear in chain length.
Near singular projections the regularized answer need not equal the
unregularized physical state; the method does not certify projection
norms. The tests compare directly with a separately assembled dense
virtual solve, check pure fiducials, and differentiate through the
contraction.

## CPU benchmark

Run `PYTHONPATH=src python benchmarks/gfmps/open_chain_scaling.py`.
One CPU run, JAX 0.12.1, FP64, one orbital and two virtual Majoranas per
bond, alternating pure fiducials, independent vacuum ends:

| Sites | First call (s) | Median warm call (s) |
| ---: | ---: | ---: |
| 100 | 0.540 | 0.00189 |
| 1000 | 0.380 | 0.01010 |
| 10000 | 0.480 | 0.06297 |
| 100000 | 1.044 | 0.68103 |

The first call includes compilation; the warm median is three calls.
The full dense physical covariance at 100000 sites would alone contain
40 billion float64 entries (320 GB); the two selected block arrays
contain 799996 entries (6.4 MB). These are array sizes, not measured peak
memory. This demonstrates the contraction cost only.

For related algorithms and the limitation of fixed Gaussian bond
dimension in critical systems, see [Schuch and Bauer (2019)](https://arxiv.org/abs/1906.10144)
and [Gaussian matrix product states cannot efficiently describe critical systems](https://doi.org/10.1103/PhysRevB.106.235136).
