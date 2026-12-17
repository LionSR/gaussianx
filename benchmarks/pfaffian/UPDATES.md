# Local fermion moves: lrux vs full Fermix

**Useful when one inverse serves many local proposals.** In this CPU run at
order 64, two batches of Pfaffian ratios or three of determinant ratios paid
for initialization, even giving full Fermix the old amplitude for free.
At order 4, full Pfaffians beat even cached ratios. These are measurements
of matrix operations, not a reason to replace general overlaps in gaussianx.

## Replay without changing the environment

[updates.py](updates.py) uses the [upstream commit](https://github.com/ChenAo-Phys/lrux/commit/e187f059256552b3a763afef1c300529864e28a3)
that was HEAD on inspection (2026-12-13). Its [metadata](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/pyproject.toml)
reports lrux 0.2.2, JAX >=0.7.1 and Fermix >=0.2.0. From the repository root with the `pfaffian` extra installed in `.venv/`:

~~~sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
rev=e187f059256552b3a763afef1c300529864e28a3
d=$(mktemp -d /tmp/lrux.XXXXXX)
curl -fsSL "https://codeload.github.com/ChenAo-Phys/lrux/zip/$rev" -o "$d/src.zip"
uv pip install --python .venv/bin/python --target "$d" --no-deps "$d/src.zip"
PYTHONPATH="$d" .venv/bin/python -B benchmarks/pfaffian/updates.py
~~~

## What changes under a hop?

For $n$ even, take $n$ spinless particles in $2n$ modes, one per adjacent
pair. Each walker hops one particle to its empty partner. This preserves
sorted creator order; for a move crossing occupied modes one must also
account for the permutation sign and keep the inverse in matching order.
For sorted occupied indices $I$, the Fock coefficients up to fixed factors are:

- **Thouless:** $\mathrm{Pf}(A)$ with $A=F[I,I]$ for the fixed state
  $\exp(\tfrac12\sum_{ab}F_{ab}c_a^\dagger c_b^\dagger)|0\rangle$,
  $F^T=-F$. This is an occupied minor, not a two-state overlap.
- **Slater:** $\det(A)$ with $A=X[I,:]$ for fixed orbital columns $X$.
  Normalization cancels in either ratio.

Gather both minors independently from the same seeded Gaussian table. Let
$d^T$ be new row $i$ minus old row $i$, and $e=e_i$. All transposes below
are **ordinary**, also for complex data. The integer `i` denotes a one-hot
column, not the physical mode number.

- [`det_lru(inv, d, i)`](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/det_lru.py#L159-L186)
  uses $A'=A+vu^T=A+ed^T$ (rank at most one).
- [`pf_lru(inv, (d, i))`](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/pf_lru.py#L63-L111)
  uses $U=[d,e]$, $J=\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$,
  $A'=A-UJU^T=A+ed^T-de^T$ (rank at most two). The **minus** sign is
  correct despite the plus in the inverse docstring at line 109.
  The [implementation](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/pf_lru.py#L199-L233)
  computes $\mathrm{Pf}(J+U^T A^{-1}U)/\mathrm{Pf}(J)$.

Both return $f(A')/f(A)$ or, with `return_update=True`, the ratio **and**
$A'^{-1}$. Map the single-matrix API with `jax.vmap` inside `jax.jit`,
keeping that flag static. The benchmark checks both results against jitted
batched Fermix value-only calls, including sign/phase. It checks the setup
value and both inverse residuals as well. Across 160 proposals the worst
relative ratio error was $2.85\times10^{-13}$ and the largest absolute
entry of $A A^{-1}-I$ (old or new) was $1.08\times10^{-12}$; limit $10^{-10}$.
These checks require nonzero representable amplitudes and nonsingular
matrices. No claims about derivatives, near-node conditioning, delayed
updates or accumulated drift over a chain.

## CPU timings and break-even

Apple M5, Python 3.14.10, JAX 0.12.1, NumPy 2.5.5, Fermix 0.2.0 (CPU
XLA, `FermixFallbackWarning`, not CUDA). Median **ms per batch of eight**,
one warm-up then nine synchronous calls on the same staged inputs. No
compilation, readback, minor assembly, proposal generation or acceptance
logic. Timings include dispatch, with implicit transfers disallowed.

- **S**: full Fermix `pf` or `det` with `return_inv=True` on the old batch.
- **F**: full Fermix on the proposed batch divided by cached old values.
- **R**, **U**: lrux ratio only, or ratio **including** inverse update.
- **min**: smallest positive integer $m$ with $S+mR<mF$; dash if $R\ge F$.
  This models repeated proposals per walker, not a measured chain. For an
  unconditional inverse update replace $R$ by $U$. A second call after
  scoring costs extra; masked batches need not save work on rejected moves.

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

Selected sizes; the script also checks 16. The shared CPU makes short
calls noisy, especially when $F-R$ is small. Rebenchmark on the target device.

## Where the savings apply

Full dense factorization costs $O(n^3)$; caching an inverse costs $O(n^2)$
storage per walker. Dense rank-$k$ corrections typically cost
$O(n^2 k+n k^2+k^3)$. For these hops both ratios reduce algebraically to
$1+d^T A^{-1}e$. The [determinant path](https://github.com/ChenAo-Phys/lrux/blob/e187f059256552b3a763afef1c300529864e28a3/lrux/det_lru.py#L78-L129)
gathers one column and dots in $O(n)$; the pinned Pfaffian code forms
$d^T A^{-1}$ before indexing, so budget $O(n^2)$ absent compiler optimization.
Writing either updated inverse is quadratic. In a long run, monitor residuals
and budget for refactorization.

**Local occupation change does not imply local matrix change.** Global
backflow can change the table itself and hence entries unrelated to row
$i$ or column $i$. Unless the entire difference has proven low rank and
cheap factors, recompute. Similarly, changing a Thouless ket in a normalized
overlap can change both cross and self factors. This benchmark does not
accelerate generic state evolution or establish an end-to-end speedup.
