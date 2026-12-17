# The LLP minimizer at N=50

**One compiled loop of Optax L-BFGS with a zoom line search, then Cholesky Newton steps.** [`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py) runs the whole minimization as one `lax.while_loop`; [`ground.polish`](ground.py) certifies the end point with the dense chart Hessian. No SciPy and no host callback remain in the scan.

## Why this method

A line search that compares energies cannot certify a gradient of $10^{-8}$ here. Near the minimum a gradient $g$ changes the energy by about $g^2/\lambda$, with curvature $\lambda\approx0.2$–$0.25$ (the lowest Hessian eigenvalue of these sectors). At $|g|\sim10^{-7}$ that is $10^{-13}$–$10^{-14}$, the rounding of an energy of order 3–9. SciPy L-BFGS-B, used before, therefore stopped on its energy plateau (`ftol`) in 81 of the 100 starts of the scan, with gradients up to $4\times10^{-6}$.

Optax's zoom search switches to the slope test of Hager and Zhang once the trial energies agree to a relative $10^{-6}$. A slope is resolved to rounding where an energy difference is not, so the search keeps contracting the gradient below the plateau. On the six probes below it reaches $10^{-8}$ in five and stops at $1.6\times10^{-8}$ in the sixth.

An earlier version of this page compared SciPy, Optax and Optimistix on every start of the scan (a cluster Xeon node, the removed three-way script). All 300 end points were certified minima. Optax reached gradient $10^{-8}$ on all 100 starts, Optimistix `LBFGS` (Armijo search, Cauchy test on parameters and energy, no gradient test) on 49 and SciPy on 19. The largest E28 right-hand side before polishing was $4.3\times10^{-8}$ (Optax), $3.4\times10^{-6}$ (Optimistix) and $7.1\times10^{-6}$ (SciPy), and the sector minima of Optax agreed with those of SciPy within $3.8\times10^{-12}$ over 52 sectors. Hence Optax.

## Stopping rule

`ground.minimize` calls `minimizers.lbfgs` with `gtol=1e-8`, at most 1000 searches and ten curvature pairs. The loop ends

- when the largest gradient component is at most `gtol` (`converged`),
- at the search limit,
- on a non-finite gradient, or
- when a search of up to 53 trial steps finds no step that passes the decrease test. This is the rounding plateau: the trial step is discarded and the loop returns the last accepted point with `converged = False`.

The loop does not stop on a curvature (second Wolfe) error alone; the comparison script did, which produced its two "stalls" at curvature errors of $10^{-15}$. No retries. `ground.solve` accepts a start if the loop ended before the search limit **and** the polished point passes the checks below, which do not depend on the stopping rule.

## Certificate

A small gradient is not a minimum, and neither stopping reason selects a branch. From each end point `ground.polish` takes Newton steps on the chart gradient (Optimistix `Newton` with a Lineax Cholesky solve of the 1325-dimensional Hessian), at most six, until the step and the change of the gradient are below $10^{-13}$. An end point is **certified** when the Hessian is positive definite, Newton moves no coordinate by more than $10^{-4}$, the energy is unchanged within $10^{-10}$, the polished gradient is below $10^{-11}$ and the [physical checks](README.md#acceptance-and-replay) pass with both E28 right-hand sides below $10^{-9}$. Away from a chart minimum the factorization fails, every output is NaN and the start is rejected.

## Reproduce the six vacuum probes

From the gaussianx root with the `benchmarks` extra installed:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
.venv/bin/python -B -m benchmarks.polaron.minimize
```

[The script](minimize.py) writes no files and exits nonzero unless all six end points are certified. Each solve starts from the same vacuum in 1325 real coordinates. [timing.py](../timing.py) warms up once, then takes the median of three synchronized calls of the minimizer and one of the Newton polish; compilation is excluded. Apple M5, CPU x64, Python 3.14, JAX 0.12.1, Optax 0.2.9, Optimistix 0.1.0. No GPU measurements.

| Model | g | k | L-BFGS ms | Searches | Stop | Max gradient | Max E28 residual | Newton ms | Newton shift | SciPy L-BFGS-B ms | its max gradient |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Holstein | 1 | 0.88 | 33 | 42 | gtol | 5.0e-9 | 1.0e-8 | 2080 | 2.2e-8 | 71 | 2.2e-8 |
| SSH | 1 | 0 | 91 | 127 | gtol | 6.3e-9 | 1.3e-8 | 1900 | 2.7e-8 | 254 | 1.9e-7 |
| SSH | 1 | 0.88 | 157 | 151 | plateau | 1.6e-8 | 3.3e-8 | 1880 | 1.9e-8 | 271 | 2.0e-7 |
| SSH | 2 | 0 | 650 | 540 | gtol | 8.6e-9 | 2.7e-8 | 2250 | 5.2e-8 | 1316 | 1.0e-6 |
| SSH | 2 | 0.88 | 785 | 584 | gtol | 8.7e-9 | 3.0e-8 | 2100 | 7.4e-9 | 1577 | 3.8e-6 |
| SSH | 1 | $3\pi/4$ | 203 | 264 | gtol | 9.5e-9 | 2.1e-8 | 2400 | 1.1e-7 | 874 | 1.1e-7 |

Gradients and residuals are those of the L-BFGS end point, before polishing; after it every E28 residual is below $5\times10^{-13}$. The last two columns are the removed SciPy path (`ftol=1e-14`, `gtol=1e-8`, 1000 iterations) run back to back from the parent commit; its end points needed Newton shifts of $9\times10^{-8}$ to $1.3\times10^{-6}$. **The machine was shared and under heavy load, so each time is the smallest of four runs and only ratios are meaningful.** One search costs 0.8 to 1.3 ms. On an idle machine the earlier comparison measured 14 to 374 ms for Optax and 16 to 330 ms for SciPy on the same six probes: about the same time, for a gradient 4 to 440 times smaller. The host callbacks of SciPy suffer more from a busy machine than the compiled loop does. The Newton polish, dominated by the dense Hessian, takes 1.9 to 2.4 s in either version.

**Last row:** from vacuum the minimizer reaches $E=-1.7957627461$; continued from the preceding sector it reaches $-2.7278454320$, as SciPy did. Both end points are certified chart minima with positive-definite Hessians: a certificate is local. Do not infer a ground state from a small residual.

## Against the stored scan

The stored [bands](bands.csv) and [clouds](clouds.csv) were produced with SciPy L-BFGS-B followed by the same Newton steps. Eleven sectors re-run with the compiled minimizer (Holstein $g=1$ at $k=0,\pi/4,0.88$ and $g=1.375$ at $k=0$; SSH $g=1$ at $k=0,\pi/4,0.88,\pi/2,3\pi/4$ and $g=2$ at $k=0,0.88$; 20 starts with the continuation of the scan) agree with `bands.csv` within $4.5\times10^{-12}$ in $E$, $4.8\times10^{-13}$ in $Z$, $3.2\times10^{-12}$ in the squeezed occupation, $4.5\times10^{-13}$ in the lowest Hessian eigenvalue and $3.8\times10^{-13}$ in the spread over starts. The tables hold twelve digits, so this is their precision. [weak.csv](weak.csv) and [atomic.csv](atomic.csv) are reproduced to their ten stored digits ($5\times10^{-10}$ in $E$). The full 52-sector scan and `minimum.py` were not repeated.

## Batches

`minimizers.lbfgs` is pure, so starts of one shape can be minimized as one `vmap`. On this CPU that is slower, not faster: six starts of one Holstein sector take 0.83 s as a batch against 0.19 s in turn, and of one SSH sector 11 s against 0.71 s. The batch iterates until its slowest start stops, and the batched linear algebra is slower per start. The scan therefore minimizes its named starts in turn.
