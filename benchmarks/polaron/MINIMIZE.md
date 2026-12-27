# The LLP minimizer at N=50

Compiled Optax L-BFGS (`minimizers.lbfgs`, Hager–Zhang zoom line search inside one `lax.while_loop`) followed by dense Cholesky Newton polishing (`ground.polish`) for 1325-coordinate $N=50$ LLP polaron minimization, eliminating SciPy and host callbacks from the scan.

**Main results:**
- **Convergence across 100 scan starts (52 sectors):** Optax reaches gradient $10^{-8}$ on all 100 starts (vs. 49 for Optimistix and 19 for SciPy), cutting pre-polish E28 residual from $7.1\times 10^{-6}$ to $4.3\times 10^{-8}$.
- **Probe accuracy & runtime:** On six vacuum probes, Optax matches SciPy idle runtime (`14`–`374 ms` vs. `16`–`330 ms`) while delivering $4\times$ to $440\times$ smaller gradients; after Newton polish, all E28 residuals fall below $5\times 10^{-13}$ and re-run sectors match [bands.csv](bands.csv) to all 12 stored digits ($\le 4.5\times 10^{-12}$ in $E$).

**Quick start:** `.venv/bin/python -B -m benchmarks.polaron.minimize` (see [Reproduce the six vacuum probes](#reproduce-the-six-vacuum-probes)).

[`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py) · [`ground.polish`](ground.py) · [Probe script](minimize.py)

## Why this method

Near the minimum, a gradient $g$ changes the energy by roughly $g^2/\lambda$ with lowest Hessian eigenvalue $\lambda\approx0.2$ to $0.25$. At $|g|\sim10^{-7}$, this shift is $10^{-13}$ to $10^{-14}$, right at float64 rounding for energies of order 3 to 9, so energy-based line searches hit their rounding plateau early. The previous SciPy L-BFGS-B solver stopped on `ftol` in 81 of 100 scan starts with gradients up to $4\times10^{-6}$.

Optax's zoom line search switches to the Hager–Zhang slope test once trial energies agree to relative $10^{-6}$. Because slopes remain resolved to float64 rounding where energy differences saturate, Optax keeps contracting the gradient below the energy plateau (reaching $10^{-8}$ on five of the six probes below and $1.6\times10^{-8}$ on the sixth).

An earlier three-way benchmark (measured on a Xeon CPU with a now-removed script) tested SciPy, Optax, and Optimistix across all 100 starts of the 52-sector scan. All 300 end points were certified minima: Optax reached gradient $10^{-8}$ on 100/100 starts, Optimistix `LBFGS` (Armijo search, Cauchy parameter/energy test) on 49/100, and SciPy on 19/100.

Worst pre-polish E28 residuals were $4.3\times10^{-8}$ (Optax), $3.4\times10^{-6}$ (Optimistix), and $7.1\times10^{-6}$ (SciPy), with Optax and SciPy sector minima agreeing within $3.8\times10^{-12}$ across all 52 sectors; Optax was selected on this basis.

## Stopping rule

`ground.minimize` calls `minimizers.lbfgs` with `gtol=1e-8`, at most 1000 searches, and ten curvature pairs. The loop terminates when:

- the largest gradient component is at most `gtol` (`converged`),
- the 1000-search budget is reached,
- a non-finite gradient occurs, or
- a line search of up to 53 trial steps finds no acceptable decrease (the rounding plateau: the trial step is discarded and the loop returns the last accepted point with `converged = False`).

The loop continues past isolated curvature (second Wolfe) warnings (which caused two "stalls" at curvature error $10^{-15}$ in the earlier comparison script). Failed starts terminate without retries. `ground.solve` accepts a start when the loop finishes before the search limit **and** the polished point passes every certificate check below (evaluated independently of the L-BFGS exit flag).

## Certificate

Because a small gradient establishes only stationarity, `ground.polish` takes up to six Newton steps on the chart gradient (Optimistix `Newton` with a Lineax Cholesky solve of the 1325-dimensional Hessian) until both step size and gradient change fall below $10^{-13}$. An end point is **certified** when:

- the Hessian Cholesky factorization succeeds (positive definite; otherwise every output is NaN and the start is rejected),
- Newton shifts every coordinate by at most $10^{-4}$ and changes energy by at most $10^{-10}$, and
- the polished gradient is below $10^{-11}$ while all [physical checks](README.md#acceptance-and-replay) pass with both E28 residuals below $10^{-9}$.

## Reproduce the six vacuum probes

From the `gaussianx` root with the `benchmarks` extra installed:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
.venv/bin/python -B -m benchmarks.polaron.minimize
```

[minimize.py](minimize.py) does not write any files and exits nonzero unless all six end points are certified. Each probe starts from the vacuum in 1325 real coordinates; [`gaussianx.experiment.timed`](../../src/gaussianx/experiment/harness.py) runs one warm-up followed by the median of three synchronized minimizer calls and one Newton polish (excluding compilation). All timings in this table are CPU-only on an Apple M5 in float64 (Python 3.14, JAX 0.12.1, Optax 0.2.9, Optimistix 0.1.0).

| Model | g | k | L-BFGS ms | Searches | Stop | Max gradient | Max E28 residual | Newton ms | Newton shift | SciPy L-BFGS-B ms | its max gradient |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Holstein | 1 | 0.88 | 33 | 42 | gtol | 5.0e-9 | 1.0e-8 | 2080 | 2.2e-8 | 71 | 2.2e-8 |
| SSH | 1 | 0 | 91 | 127 | gtol | 6.3e-9 | 1.3e-8 | 1900 | 2.7e-8 | 254 | 1.9e-7 |
| SSH | 1 | 0.88 | 157 | 151 | plateau | 1.6e-8 | 3.3e-8 | 1880 | 1.9e-8 | 271 | 2.0e-7 |
| SSH | 2 | 0 | 650 | 540 | gtol | 8.6e-9 | 2.7e-8 | 2250 | 5.2e-8 | 1316 | 1.0e-6 |
| SSH | 2 | 0.88 | 785 | 584 | gtol | 8.7e-9 | 3.0e-8 | 2100 | 7.4e-9 | 1577 | 3.8e-6 |
| SSH | 1 | $3\pi/4$ | 203 | 264 | gtol | 9.5e-9 | 2.1e-8 | 2400 | 1.1e-7 | 874 | 1.1e-7 |

Listed gradients and residuals describe the L-BFGS end point prior to polishing; after Newton polish, every E28 residual is below $5\times10^{-13}$. The rightmost two columns report the removed SciPy path (`ftol=1e-14`, `gtol=1e-8`, 1000 iterations) run back to back from the parent commit, whose end points required Newton shifts of $9\times10^{-8}$ to $1.3\times10^{-6}$.

**Timing note:** Because the host was shared under heavy load, each table entry is the minimum of four runs and only ratios are reliable (one line search takes 0.8–1.3 ms; Newton polish takes 1.9–2.4 s in either solver, dominated by the dense Hessian). On an idle machine, the earlier comparison measured 14–374 ms for Optax versus 16–330 ms for SciPy across the same six probes—comparable speed for gradients $4\times$ to $440\times$ smaller, with SciPy's host callbacks losing more under contention.

**Local vs. global minima (last row):** From vacuum at SSH $g=1, k=3\pi/4$, the minimizer reaches $E=-1.7957627461$; continued from the preceding sector, it reaches $-2.7278454320$ (matching SciPy). Both are certified chart minima with positive-definite Hessians, so global branch selection requires multi-start continuation.

## Against the stored scan

The stored [bands](bands.csv) and [clouds](clouds.csv) were generated with SciPy L-BFGS-B plus Newton polish. Re-running 11 sectors with the compiled Optax minimizer (Holstein $g=1$ at $k=0,\pi/4,0.88$ and $g=1.375$ at $k=0$; SSH $g=1$ at $k=0,\pi/4,0.88,\pi/2,3\pi/4$ and $g=2$ at $k=0,0.88$; 20 starts with scan continuation) matches `bands.csv` to all twelve stored digits:

- Within $4.5\times10^{-12}$ in $E$, $4.8\times10^{-13}$ in $Z$, $3.2\times10^{-12}$ in squeezed occupation, $4.5\times10^{-13}$ in lowest Hessian eigenvalue, and $3.8\times10^{-13}$ in start spread.

Likewise, [weak.csv](weak.csv) and [atomic.csv](atomic.csv) match to all ten stored digits ($5\times10^{-10}$ in $E$); the full 52-sector scan and `minimum.py` were kept at their archived Newton-polished outputs.

## Batches

Because `minimizers.lbfgs` is pure JAX, same-shape starts can be minimized together under `jax.vmap`. On this CPU, vmapped batching runs slower than sequential starts—six starts of one Holstein sector take 0.83 s batched versus 0.19 s sequentially, and one SSH sector takes 11 s versus 0.71 s—because the batch iterates until its slowest start terminates and batched linear algebra has higher per-start overhead. The scan therefore runs its named starts sequentially.
