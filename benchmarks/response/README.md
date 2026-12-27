# Local slope of a stationary branch

[Checkerboard response and six common tangents](CHARGE.md) · [Comparison figure](charge.pdf)

[Replay](matched.py) · [Implicit JVP](../../src/gaussianx/observable/response.py) · [Bloch equations](../../src/gaussianx/models/holstein/two_sublattice.py)

- **Target:** Implicit differentiation of the local chemical-potential slope $d\mu/d\nu$ along stationary two-sublattice Holstein branches at the first [temperature anchor](../temperature/cuts.py) ($50\times 50$ periodic lattice, $t = 1$, $g = 5$, $\omega_b = 10$, $T = 0.2$, filling $\nu = 0.60$ per spin).
- **Main result:** Matrix-free GMRES implicit differentiation yields $d\mu/d\nu = -6.93222601695$ (mixed branch) and $1.59305492879$ (uniform SC branch) with relative linear residuals below $10^{-11}$, matching Richardson-extrapolated finite differences to $10^{-9}$ while running $7.8\times$ to $11.2\times$ faster than a single finite-difference pair.
- **Run** from the `gaussianx` root:

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m benchmarks.response.matched
~~~

## Comparison at the $g = 5$, $T = 0.2$, $\nu = 0.60$ anchor

| Branch | $\mu$ | Implicit | True relative residual | FD, $h=2\times10^{-5}$ | Extrapolated FD | Implicit / FD (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| Mixed | −4.7925520262 | −6.93222601695 | 5.33e−12 | −6.93223887767 | −6.93222602090 | 85.4 / 958.8 |
| Uniform SC | −4.8450252879 | 1.59305492879 | 9.87e−12 | 1.59305492973 | 1.59305492881 | 66.1 / 512.4 |

## Method and validity conditions

- **Linearization:** For $x = (\mathrm{State}, \mu)$, `constrained_residual` is linearized once around the converged root. The field equations evaluate the physical negative $\lambda$ gradient in units of $\omega_b$ directly (excluding the iteration preconditioner), and thermal matrix JVPs use divided differences with the scalar derivative at degenerate eigenvalues.
- **Symmetry and full tangent:** On the uniform SC branch, $A/B$ exchange symmetry is restored on the stationary root and stationarity is rechecked. The linear solver operates on the full $20{,}001$-component tangent vector without subspace projection.
- **Linear solve and regularity:** GMRES solves $Jv = b$ with $J = F_x$ and $b = -F_\nu$ (restart $24$, up to $4$ cycles), requiring a finite output and an independently recomputed residual $\lVert Jv - b\rVert_2 / \lVert b\rVert_2 < 10^{-10}$. First derivatives require $T > 0$, positive definite $K_p$, full support of $\omega_b D + L$, and a regular constrained root; minimum eigenvalues are $10$ for $K_p$ and $4.28931$ (mixed) or $6.79381$ (SC) for $\omega_b D + L$. The residual verifies linear-system accuracy; conditioning and thermodynamic stability are assessed separately in [CHARGE.md](CHARGE.md).

## Finite-difference cross-check and timing

Both sides of the finite-difference benchmark are re-solved using the original preconditioned equations at $h = 2\times 10^{-5}$ and $h/2$, checking filling, signed order parameters, and raw stationarity (maximum residual $3.62\times 10^{-13}$, including the central anchors). Relative full-tangent differences against Richardson extrapolation $(4v_{h/2} - v_h)/3$ are $1.62\times 10^{-10}$ (mixed) and $8.60\times 10^{-9}$ (uniform SC).

Reported timings are synchronized warm medians of seven implicit calls (including linearization and checks) versus three single-spacing finite-difference pairs, excluding anchor construction and JIT compilation. All timings were recorded on an Apple M5 CPU with JAX 0.12.1 in float64 and vary with system load.
