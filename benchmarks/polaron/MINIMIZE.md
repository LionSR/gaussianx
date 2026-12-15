# LLP minimizers at N=50

**Keep SciPy for the reference scan, then polish with Newton steps.** Native Optimistix LBFGS was competitive on this CPU and needs no custom optimizer. Its stopping rule does not certify the gradient or select a unique branch. Optax gave tighter residuals when its zoom search passed, but the search reports roundoff-level curvature errors on a few starts.

## Why the default mode used to exit 1

`minimize.py` required every optimizer's own success flag, and Optax's flag includes zero zoom-search error. On the probe SSH $g=1$, $k=0.88$ the search ended at max gradient $8.5\times10^{-8}$ with curvature error $1.5\times10^{-15}$, hence "Not all minimizations passed". Which start trips this depends on rounding: an earlier run on the same CPU passed all 18.

The cause is the same for all three methods. A line search compares energies. Near the minimum a gradient $g$ changes the energy by about $g^2/\lambda$, with curvature $\lambda\approx0.2$–$0.25$ (the lowest Hessian eigenvalue of these sectors). At $|g|\sim10^{-7}$ that is $10^{-13}$–$10^{-14}$, the rounding of an energy of order 3–9. The requested gradient $10^{-8}$ therefore cannot be certified by energy comparisons in double precision. SciPy stops on its energy plateau (`ftol`), Optimistix on its Cauchy test, and Optax either reaches the gradient or reports a search error. All three end points lie within $2\times10^{-13}$ in energy.

The acceptance test is now independent of the stopping rule. From each end point `ground.polish` takes Cholesky Newton steps with the dense chart Hessian (1325 coordinates). An end point is **certified** when the Hessian is positive definite, Newton moves no coordinate by more than $10^{-4}$, the energy is unchanged within $10^{-10}$ and the polished gradient is below $10^{-11}$. Rows print `OK`, `STALLED` (certified, but the optimizer's own flag was false) or `FAILED`; only `FAILED` gives a nonzero exit. In the default mode all 18 end points are certified, with Newton shifts between $7\times10^{-9}$ and $1.9\times10^{-6}$; the Optax row above is the one `STALLED`. The exit status is 0.

The same plateau explains why the archived [bands](bands.csv) and [clouds](clouds.csv) did not regenerate digit for digit: see [the reference scan](README.md#acceptance-and-replay).

## Reproduce the six vacuum probes

From the FlowNGS root with the `figures` and `solvers` extras installed:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
.venv/bin/python -B -m benchmarks.polaron.minimize
```

[The script](minimize.py) writes no files. Each solve starts from the same vacuum in 1325 real coordinates with fresh optimizer state. [timing.py](../timing.py) warms up once, then takes the median of three synchronized calls. Times include SciPy host callbacks, not compilation or the independent final gradient and [unrestricted checks](README.md#acceptance-and-replay). The script certifies the final repeat as described above. Apple M5, CPU x64, Python 3.14.10, JAX 0.12.1, SciPy 1.18.1, Optax 0.2.9, Optimistix 0.1.0. No GPU measurements.

Each cell is **ms / maximum absolute E28 residual** at the optimizer's own end point, before polishing. The timings were taken on an idle machine before the certificate was added; the timed code is unchanged. These are not timings at matched gradient accuracy.

| Model | g | k | SciPy | Optax | Optimistix |
|---|---:|---:|---:|---:|---:|
| Holstein | 1 | 0.88 | 16.0 / 4.47e-8 | 14.1 / 1.01e-8 | 11.5 / 2.91e-8 |
| SSH | 1 | 0 | 43.2 / 2.37e-7 | 41.3 / 1.32e-8 | 25.4 / 8.84e-8 |
| SSH | 1 | 0.88 | 54.2 / 2.45e-7 | 52.1 / 2.12e-8 | 31.1 / 1.76e-7 |
| SSH | 2 | 0 | 315.6 / 2.21e-6 | 360.0 / 4.21e-8 | 261.0 / 1.38e-6 |
| SSH | 2 | 0.88 | 330.2 / 2.59e-6 | 374.2 / 3.77e-8 | 246.6 / 4.08e-6 |
| SSH | 1 | $3\pi/4$ | 94.4 / 1.90e-7 | 84.7 / 1.87e-8 | 52.8 / 1.39e-7 |

**Last row:** from vacuum SciPy and Optax reached $E=-1.7957627461$; Optimistix reached $-2.7278454320$. All three reached the latter from the preceding SciPy sector. Both end points are certified chart minima with positive-definite Hessians: a certificate is local. Do not infer a ground state from a small residual.

## Stopping rules

- SciPy L-BFGS-B, no bounds: unchanged `ftol=1e-14` **or** `gtol=1e-8`, 1000 iterations, 80 line-search steps. An energy plateau is not a gradient certificate.
- Optax `lbfgs()`: use its cached values and gradients, at most 1000 updates, gradient infinity norm at most 1e-8. Stop and reject on nonfinite data or nonzero zoom decrease or curvature error. No retries.
- Optimistix `minimise` with `LBFGS(rtol=0, atol=1e-8)`: built-in Armijo search and Cauchy test on changes of parameters and objective. Its 1000-step budget includes rejected trials. Check the returned status separately. Step counts are not comparable across methods.

## Reproduce the 100 matched starts

With the same environment, capture the per-start rows and summary in scratch:

```sh
log=$(mktemp)
.venv/bin/python -B -m benchmarks.polaron.minimize --matched > "$log"
grep -E "STALLED|FAILED" "$log"
tail -5 "$log"
```

[The reference scan](ground.py) supplies each named seed and its SciPy result. Optax and Optimistix each run **once** on that same vector. Only SciPy chooses the next continuation. No timings, retries or CSV writes. A failed SciPy start stops the scan after its sector; other failures are reported without interrupting the scan. Only methods passing every start enter the sector-minimum comparison.

**All 300 end points are certified minima** (a cluster Xeon node, 13 minutes on 8 cores, exit 0). SciPy stopped 81 times on the energy plateau and 19 times on the gradient; Optimistix reached gradient $10^{-8}$ on 49 starts and Optax on all 100. Largest accepted E28 right-hand side before polishing: $7.1\times10^{-6}$ (SciPy), $3.4\times10^{-6}$ (Optimistix), $4.3\times10^{-8}$ (Optax). Sector minima agree with SciPy within $1.4\times10^{-12}$ (Optimistix) and $3.8\times10^{-12}$ (Optax) over 52 sectors.

On that machine no Optax search stalled. An earlier replay on the Apple CPU had two stalls of the kind described above, both at roundoff-level curvature error with a small gradient; that replay was not repeated with the certificate:

| Model | g | k | Seed | Step | Curvature error | Max gradient | Max RHS |
|---|---:|---:|---|---:|---:|---:|---:|
| Holstein | 0.25 | 0 | vacuum | 37 | 1.32e-15 | 6.47e-8 | 1.29e-7 |
| SSH | 2 | 0.88 | preceding momentum | 481 | 1.25e-14 | 7.86e-7 | 1.57e-6 |
