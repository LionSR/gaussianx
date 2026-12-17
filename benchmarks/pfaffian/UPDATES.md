# Local fermion moves: lrux vs full Fermix

CPU x64 microbenchmark comparing low-rank determinant (`det_lru`) and Pfaffian (`pf_lru`) updates in `lrux` (commit `e187f059256552b3a763afef1c300529864e28a3`, v0.2.2) against full batched `fermix` evaluations when one cached inverse serves repeated local hops on a fixed pairing table.

**Main results (batch of 8, float64 and complex128):**
- **Numerical accuracy:** Across 160 proposals, worst relative ratio error is $2.85\times 10^{-13}$ and worst inverse residual $|AA^{-1}-I|$ is $1.08\times 10^{-12}$ (threshold $10^{-10}$).
- **Break-even:** At order $n=64$, `lrux` amortizes its initial inverse in 2 batches of Pfaffian ratios (`0.0146` vs. `2.6657 ms` float64) or 3 batches of determinant ratios (`0.0056` vs. `0.1583 ms`), even when full Fermix reuses the old amplitude for free. At $n=4$, full Pfaffians stay faster (`0.0040` vs. `0.0058 ms`).

**Quick start:** See [Replay without changing the environment](#replay-without-changing-the-environment) to run [updates.py](updates.py) in a temporary directory.

## Replay without changing the environment

[updates.py](updates.py) pins the [upstream commit](https://github.com/ChenAo-Phys/lrux/commit/e187f059256552b3a763afef1c300529864e28a3) inspected on 2026-12-13 ([metadata](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/pyproject.toml): lrux 0.2.2, JAX >=0.7.1, Fermix >=0.2.0). From the repository root with the `pfaffian` extra installed in `.venv/`:

~~~sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
rev=e187f059256552b3a763afef1c300529864e28a3
d=$(mktemp -d /tmp/lrux.XXXXXX)
curl -fsSL "https://codeload.github.com/ChenAo-Phys/lrux/zip/$rev" -o "$d/src.zip"
uv pip install --python .venv/bin/python --target "$d" --no-deps "$d/src.zip"
PYTHONPATH="$d" .venv/bin/python -B benchmarks/pfaffian/updates.py
~~~

## What changes under a hop?

For even $n$, place $n$ spinless particles in $2n$ modes, one per adjacent pair, and hop one particle per walker to its empty partner. This preserves sorted creator order; moves crossing occupied modes additionally require tracking the permutation sign and matching inverse ordering. For sorted occupied indices $I$, Fock coefficients up to fixed factors are:

- **Thouless:** $\mathrm{Pf}(A)$ with principal occupied minor $A=F[I,I]$ for the fixed pairing state $\exp(\tfrac12\sum_{ab}F_{ab}c_a^\dagger c_b^\dagger)|0\rangle$ ($F^T=-F$).
- **Slater:** $\det(A)$ with $A=X[I,:]$ for fixed orbital columns $X$. Normalization cancels in either ratio.

Both minors are gathered independently from the same seeded Gaussian table. Let $d^T$ be new row $i$ minus old row $i$, let $e=e_i$, and let every transpose below be the **ordinary** transpose (for complex data as well); the integer `i` indexes the updated column in the minor (one-hot vector $e_i$).

- [`det_lru(inv, d, i)`](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/det_lru.py#L159-L186) applies the rank-1 update $A'=A+vu^T=A+ed^T$.
- [`pf_lru(inv, (d, i))`](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/pf_lru.py#L63-L111) applies the rank-2 update $A'=A-UJU^T=A+ed^T-de^T$ with $U=[d,e]$ and $J=\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$. The **minus** sign is mathematically required despite the plus printed in the upstream inverse docstring at line 109; the [implementation](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/pf_lru.py#L199-L233) evaluates $\mathrm{Pf}(J+U^T A^{-1}U)/\mathrm{Pf}(J)$.

Both routines return $f(A')/f(A)$, or both the ratio and $A'^{-1}$ when `return_update=True`, mapped over batches with `jax.vmap` inside `jax.jit` (keeping `return_update` static). `updates.py` verifies ratios (including sign/phase), setup values, and old/new inverse residuals against jitted batched Fermix calls.

Across 160 proposals, the worst relative ratio error is $2.85\times10^{-13}$ and the worst entry of $A A^{-1}-I$ is $1.08\times10^{-12}$ (limit $10^{-10}$). Verification covers single-step value and inverse accuracy on nonsingular matrices with nonzero representable amplitudes; derivatives, near-node conditioning, delayed updates, and chain-accumulated drift are outside this benchmark.

## CPU timings and break-even

Measured on an Apple M5 CPU (Python 3.14.10, JAX 0.12.1, NumPy 2.5.5, Fermix 0.2.0 using CPU XLA with `FermixFallbackWarning`) as median wall **ms per batch of eight** across nine synchronous calls after one warm-up on staged inputs. Timings include dispatch with implicit transfers disabled and exclude compilation, host readback, minor assembly, proposal generation, and acceptance logic.

- **S:** full Fermix `pf` or `det` with `return_inv=True` on the old batch.
- **F:** full Fermix on the proposed batch divided by cached old values.
- **R**, **U:** `lrux` ratio only, or ratio **including** the inverse update.
- **min:** smallest positive integer $m$ satisfying $S+mR<mF$ (dash when $R\ge F$). This models repeated proposals per walker from one cached inverse; for unconditional inverse updates replace $R$ by $U$. A second call after scoring adds extra cost, and masked batches may still compute rejected moves.

| op | dtype | n | S | F | R | U | min |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Pf | float64 | 4 | 0.0071 | 0.0040 | 0.0058 | 0.0073 | – |
| Pf | float64 | 8 | 0.0229 | 0.0144 | 0.0047 | 0.0057 | 3 |
| Pf | float64 | 32 | 0.3244 | 0.2088 | 0.0050 | 0.0275 | 2 |
| Pf | float64 | 64 | 3.5092 | 2.6657 | 0.0146 | 0.0457 | 2 |
| Pf | complex128 | 4 | 0.0085 | 0.0044 | 0.0050 | 0.0102 | – |
| Pf | complex128 | 8 | 0.0368 | 0.0183 | 0.0052 | 0.0206 | 3 |
| Pf | complex128 | 32 | 0.7406 | 0.4289 | 0.0407 | 0.0890 | 2 |
| Pf | complex128 | 64 | 4.9928 | 3.0997 | 0.0288 | 0.1338 | 2 |
| det | float64 | 4 | 0.0162 | 0.0058 | 0.0045 | 0.0053 | 13 |
| det | float64 | 8 | 0.0242 | 0.0381 | 0.0042 | 0.0058 | 1 |
| det | float64 | 32 | 0.0891 | 0.0536 | 0.0041 | 0.0148 | 2 |
| det | float64 | 64 | 0.3831 | 0.1583 | 0.0056 | 0.0451 | 3 |
| det | complex128 | 4 | 0.0341 | 0.0257 | 0.0043 | 0.0062 | 2 |
| det | complex128 | 8 | 0.0462 | 0.0248 | 0.0042 | 0.0059 | 3 |
| det | complex128 | 32 | 0.2009 | 0.1040 | 0.0042 | 0.0225 | 3 |
| det | complex128 | 64 | 0.6664 | 0.3355 | 0.0157 | 0.0817 | 3 |

The table lists selected orders (`updates.py` also verifies $n=16$). Because the shared CPU adds jitter to short calls—especially where $F-R$ is small—rebenchmark on the target device.

## Where the savings apply

Full dense factorization costs $O(n^3)$, while caching an inverse takes $O(n^2)$ storage per walker and dense rank-$k$ updates scale as $O(n^2 k+n k^2+k^3)$.

For single-particle hops, both ratios simplify to $1+d^T A^{-1}e$: the [determinant path](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/det_lru.py#L78-L129) gathers one column and dots in $O(n)$, whereas the pinned Pfaffian code forms $d^T A^{-1}$ before indexing ($O(n^2)$ absent compiler fusion). Writing either updated inverse costs $O(n^2)$, and long chains require residual monitoring and periodic refactorization.

**Locality requirement for low-rank updates.** Global backflow modifies entries across the entire pairing table beyond row $i$ and column $i$, so low-rank savings hold only when the full matrix change has proven low rank and inexpensive factors. Likewise, varying a Thouless ket inside a normalized two-state overlap modifies both cross and norm factors; these microbenchmarks apply strictly to fixed-table local proposals.
