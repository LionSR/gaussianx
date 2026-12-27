# Batched Pfaffians: Fermix vs CPU PFAPACK

Direct CPU x64 accuracy and latency comparison between installed `fermix` (generic XLA CPU path) and `PFAPACK` (Python and native `ctypes` Parlett–Reid bindings, used here solely as an external reference oracle) via [compare.py](compare.py).

**Main results (batch of 8, float64 and complex128, $n \in \lbrace8, 32, 64, 128\rbrace$):**
- **Dense accuracy:** Raw Pfaffians, signs, complex phases, and first derivatives agree to $\le 1.62\times 10^{-13}$ (all below the $10^{-10}$ check threshold).
- **Exact nodal zero bug:** On a rank-6 $8\times 8$ skew matrix with $p(x)=+x$, `jax.grad(fermix.pf)` on CPU returns `0` at $x=0$ where the exact derivative is `1`.
- **CPU latency:** Native `PFAPACK` (`lib`) is faster than CPU-XLA `fermix` for $n \ge 32$ (e.g., `1.274` vs. `33.297 ms` at float64 $n=128$).

**Quick start:** `python -B benchmarks/pfaffian/compare.py` (or `--native`; see [Replay](#replay)).

## Using the library

Install the PFAPACK reference with `uv pip install -e . pfapack==1.1.1` (`fermix` is a core dependency). [Full even Thouless overlaps](../../src/gaussianx/gaussian/fermion_overlap.py) combine one `slogpf` for the complex cross amplitude with two JAX QR factorizations for the positive norms: for $[F;I]=QR$, $\log\Vert F\Vert_{\mathrm{ket}}=\tfrac12\sum_i \log |R_{ii}|$, avoiding the branch ambiguity of taking a square root of the overlap determinant.

In a separate interleaved CPU x64 comparison of four complex pairs of order 64, median runtime was 14.1 ms versus 38.2 ms for three Pfaffians, with compiler temporary estimates of 3.15 versus 4.20 MB; signed phase and log-magnitude differences across orders 16, 32, and 64 stayed below $8\times10^{-15}$. For single-orbital updates in a fixed pairing table, see the microbenchmark [UPDATES.md](UPDATES.md) and the full end-to-end VMC chain, control-changing, backflow, and rank-crossover benchmark [CHAIN.md](CHAIN.md) (normalized full overlaps recompute cross and norm factors because global state changes are generally full rank).

## Replay

From the `gaussianx` root with the benchmark environment active (tested with Python 3.14.10, JAX 0.12.1, NumPy 2.5.5, Fermix 0.2.0, PFAPACK 1.1.1):

~~~sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B benchmarks/pfaffian/compare.py           # Python PFAPACK oracle
python -B benchmarks/pfaffian/compare.py --native  # also check/time native PFAPACK
~~~

The `--native` flag requires **both** PFAPACK bindings. On macOS, where `pfapack.ctypes` fails to resolve the bundled `@rpath/libpfapack.dylib` by default, pass a process-local library search path:

~~~sh
PF=$(python -B -c 'from pathlib import Path; import pfapack; print(Path(pfapack.__file__).parent)')
DYLD_LIBRARY_PATH="$PF" python -B benchmarks/pfaffian/compare.py --native
~~~

**Oracle precision check.** In PFAPACK 1.1.1, `pfaffian_LTL` tests `type(A[0, 0]) != np.complex128` and casts to `dtype=float` when true, discarding imaginary parts on `complex64` (e.g., upper entry $1+2i$ in a skew $2\times2$ matrix returns `1.0` with a NumPy `ComplexWarning`, versus `1+2j` in `complex128`). Accordingly, `compare.py` accepts only `float64` and `complex128` inputs and verifies that $2\times 2$ pivot on every selected oracle before running.

## CPU measurements

Measured on an Apple M5 CPU (`JAX cpu:0`) as median wall **ms per batch of eight** across nine synchronous calls after one warm-up, timing only the raw Pfaffian:

- **Fermix:** `jax.jit(fermix.pf)(A).block_until_ready()`, one batched call with default skew projection on staged, synchronized inputs with JAX's transfer guard active (excluding compilation, host readback, `slogpf`, and gradients).
- **PFAPACK:** Host loop over the same NumPy inputs (including per-matrix API overhead and result assembly) using method P (Parlett–Reid): **Py** calls `pfapack.pfaffian.pfaffian` and **lib** calls `pfapack.ctypes.pfaffian` (native values match **Py** within relative tolerance $10^{-10}$).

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

On CPU, Fermix uses its generic XLA fallback (`FermixFallbackWarning`) while native PFAPACK (`lib`) runs faster for $n\ge32$ (which comparing only against `Py` would hide). Because the host CPU was shared—a repeat run measured 14.729 ms compared to 33.297 ms for real $n=128$ Fermix—these timings represent single-run sample latencies. To test CUDA kernels on a GPU host, set `JAX_PLATFORMS=cuda` and inspect device placement and warnings (PFAPACK stays on CPU); GPU and host-device transfer timings are outside this benchmark.

## Sign and derivative checks

For each even $n$, four seeded Gaussian skew matrices $A^T=-A$ with off-diagonal variance $\mathbb{E}|A_{ij}|^2=1/n$ are paired with simultaneous swaps of rows and columns 0 and 1, which flip the Pfaffian sign for both real and complex entries under the ordinary transpose (without complex conjugation). Using $p$ from **Py**, we check signed `fermix.pf` directly against $p$ and `fermix.slogpf` against $(p/|p|,\log|p|)$. Phase error is Euclidean distance in the complex plane and log-modulus error is absolute; batch maxima must stay below $10^{-10}$.

For nonsingular $A=U-U^T$, setting $U=A/2$ and varying $U_{ij}$ independently yields

$$
dp=\tfrac12 p\thinspace\mathrm{tr}(A^{-1}dA),\qquad
\frac{\partial p}{\partial U_{ij}}=p(A^{-1})_{ji},
$$

where the factor of two reflects varying both skew entries. We compare `jax.grad` of the batch sum (holomorphic for complex inputs) against the full matrix from **Py** and `numpy.linalg.inv` in relative Frobenius norm. This verifies first derivatives on well-scaled dense batches; ill-conditioned matrices and higher derivatives are untested here.

## Exact zero: known failure

`check_sparse` tests an exactly singular Pfaffian on a real $8\times8$ skew matrix whose only nonzero upper entries are $A_{02}=x$ and $A_{14}=A_{35}=A_{67}=1$ (zero-based). Because the perfect matching has two crossings, $p(x)=+x$ holds identically, including at rank six ($x=0$), requiring no matrix inverse.

Both libraries return $(-1,0,1)$ at $x=(-1,0,1)$, and the centered Fermix finite difference with $h=10^{-5}$ gives `0.9999999999999998`. However, JIT `jax.grad` of the raw Pfaffian polynomial returns `1` at $x=10^{-8}$ and erroneously returns **`0`** (true derivative: `1`) at $x=0$. The script logs that zero derivative as `KNOWN FAILURE` while raising on any other mismatch; avoid this CPU fallback path when differentiating exact nodal zeros.
