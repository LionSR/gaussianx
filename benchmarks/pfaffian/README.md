# Batched Pfaffians: Fermix vs CPU PFAPACK

[compare.py](compare.py) checks the installed libraries directly, not a gaussianx wrapper.
**Dense values, signs, phases and first derivatives agreed in double precision.
At one exact zero the Fermix CPU derivative of the raw Pfaffian was wrong.**
PFAPACK is an optional external oracle for this experiment only, not a runtime
dependency, JAX callback or fallback.

## Using the library

Use `uv pip install -e '.[reference]'` (`fermix` is a core dependency). [Full even Thouless overlaps](../../src/gaussianx/gaussian/fermion_overlap.py) use one Fermix `slogpf` for the complex cross amplitude and two JAX QR factorizations for the positive norms. If $[F;I]=QR$, $\log\|F\|_{\mathrm{ket}}=\tfrac12\sum_i \log |R_{ii}|$. This avoids the branch ambiguity of taking a square root of the overlap determinant. In a separate interleaved CPU x64 comparison of four complex pairs of order 64, median time was 14.1 ms vs 38.2 ms for three Pfaffians; compiler temporary estimates were 3.15 vs 4.20 MB. The largest change in signed phase or log magnitude across orders 16, 32, 64 was below $8\times10^{-15}$. These are not GPU timings.

For repeatedly replacing one occupied orbital in a **fixed** pairing table see the separate [lrux benchmark](UPDATES.md). A global encoder change is not generally low rank. The update benchmark is not the algorithm used for normalized overlaps.

## Replay

From the gaussianx root, with the benchmark environment active (Python 3.14.10,
JAX 0.12.1, NumPy 2.5.5, Fermix 0.2.0, PFAPACK 1.1.1 here):

~~~sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B benchmarks/pfaffian/compare.py           # Python PFAPACK oracle
python -B benchmarks/pfaffian/compare.py --native  # also check/time native PFAPACK
~~~

The second command requires **both** PFAPACK bindings. On this macOS installation
`pfapack.ctypes` could not resolve the bundled `@rpath/libpfapack.dylib` by
default. For the native run below we used this process-local search path:

~~~sh
PF=$(python -B -c 'from pathlib import Path; import pfapack; print(Path(pfapack.__file__).parent)')
DYLD_LIBRARY_PATH="$PF" python -B benchmarks/pfaffian/compare.py --native
~~~

**Oracle precision matters.** With upper entry $1+2i$ in a skew $2\times2$
matrix, `pfapack.pfaffian.pfaffian(A, method="P")` returned `1.0` for
`complex64` (NumPy `ComplexWarning`) but `1+2j` for `complex128`. In 1.1.1,
`pfaffian_LTL` checks `type(A[0, 0]) != np.complex128` and casts to
`dtype=float` if true, discarding the imaginary part. The benchmark rejects
anything other than `float64` or `complex128` and verifies that pivot with
every selected oracle before comparing. No single-precision claim.

## CPU measurements

Apple M5, JAX `cpu:0`. Median wall **ms per batch of eight**, one warm-up then
nine synchronous calls per shape and dtype. Only the raw Pfaffian is timed:

- Fermix: `jax.jit(fermix.pf)(A).block_until_ready()`, one batched call with
  default skew projection. The input is staged and synchronized first; JAX's
  transfer guard disallows implicit transfers during timing. Compilation,
  host readback, `slogpf` and gradients are excluded.
- PFAPACK: a host loop over the same NumPy inputs, including per-matrix API
  overhead and result assembly. **Py** calls `pfapack.pfaffian.pfaffian`;
  **lib** calls `pfapack.ctypes.pfaffian`. Both use method P (Parlett–Reid).
  The native values also matched Py to relative tolerance $10^{-10}$.

| dtype | n | Fermix | Py | lib | rel. Pf | phase | log abs | rel. grad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float64 | 8 | 0.039 | 0.563 | 0.081 | 8.56e-16 | 0 | 8.88e-16 | 8.28e-16 |
| float64 | 32 | 0.608 | 2.586 | 0.133 | 6.61e-15 | 0 | 7.11e-15 | 7.94e-15 |
| float64 | 64 | 7.438 | 8.157 | 0.260 | 5.43e-15 | 0 | 7.11e-15 | 1.35e-14 |
| float64 | 128 | 33.297 | 26.032 | 1.274 | 3.27e-14 | 0 | 3.55e-14 | 4.93e-14 |
| complex128 | 8 | 0.039 | 0.649 | 0.137 | 6.36e-16 | 4.48e-16 | 4.44e-16 | 8.69e-16 |
| complex128 | 32 | 1.138 | 3.952 | 0.307 | 3.05e-14 | 8.25e-15 | 3.02e-14 | 3.51e-14 |
| complex128 | 64 | 5.544 | 7.926 | 0.531 | 1.62e-13 | 1.13e-13 | 1.17e-13 | 1.42e-13 |
| complex128 | 128 | 38.266 | 27.291 | 2.217 | 3.44e-14 | 3.42e-14 | 7.11e-15 | 3.25e-14 |

Fermix used generic XLA on CPU, **not** its CUDA kernels (`FermixFallbackWarning`).
Native PFAPACK was faster at $n\ge32$ here; comparing only with Py would miss
this. The CPU was shared: e.g. another run gave 14.729 rather than 33.297 ms
for real $n=128$ Fermix. These are sample latencies, not stable speedup ratios.
To test on a CUDA host set `JAX_PLATFORMS=cuda` and inspect placement and
warnings; PFAPACK remains on CPU. No GPU or end-to-end transfer timings here.

## Sign and derivative checks

For each even $n$, four seeded Gaussian skew matrices $A^T=-A$ with
$\mathbb E|A_{ij}|^2=1/n$ off diagonal are paired with simultaneous row and
column swaps of indices 0 and 1. This flips the Pfaffian, even for complex
entries. There is **no conjugation**. With $p$ from Py we check the full
`fermix.pf` against $p$, not just its square, and `fermix.slogpf` against
$(p/|p|,\log|p|)$. Phase error is absolute distance in the complex plane,
not a wrapped angle; log-modulus error is absolute. All errors are maxima
over the batch and must be below $10^{-10}$.

For nonsingular $A=U-U^T$, set $U=A/2$ and vary $U_{ij}$ independently:

$$
dp=\tfrac12 p\,\mathrm{tr}(A^{-1}dA),\qquad
\frac{\partial p}{\partial U_{ij}}=p(A^{-1})_{ji}.
$$

The factor of two comes from varying both skew entries. Compare
`jax.grad` of the batch sum (holomorphic for complex inputs) with the full
matrix from Py and `numpy.linalg.inv`, using relative Frobenius error. This
checks first derivatives only on the sampled, well-scaled dense batches;
it does not certify ill-conditioned matrices or higher derivatives.

## Exact zero: known failure

`check_sparse` isolates an exactly singular Pfaffian. Set the only
nonzero upper entries of a real $8\times8$ skew matrix to
$A_{02}=x$, $A_{14}=A_{35}=A_{67}=1$ (zero-based). The matching has two
crossings, so $p(x)=+x$, including at rank six when $x=0$. No inverse is
needed. Both libraries gave $(-1,0,1)$ at $x=(-1,0,1)$. The centered Fermix
difference with $h=10^{-5}$ was 0.9999999999999998; JIT `grad` gave 1 at
$10^{-8}$ but **0 instead of 1 at zero**. This concerns the raw polynomial,
not the undefined $\log|p(0)|$. The script labels that zero derivative
`KNOWN FAILURE` without failing the dense comparison; other unexpected
values raise. Do not rely on this CPU path for exact-node derivatives.
