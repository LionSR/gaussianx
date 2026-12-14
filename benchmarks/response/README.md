# Local slope of a stationary branch

[Checkerboard response and six common tangents](CHARGE.md) · [Comparison figure](charge.pdf)

[Replay](matched.py) · [Implicit JVP](../../src/flowngs/observable/response.py) · [Bloch equations](../../src/flowngs/models/holstein/two_sublattice.py)

From the FlowNGS root (JAX and SciPy installed):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m benchmarks.response.matched
~~~

Only the first [temperature anchor](../temperature/cuts.py): $50\times50$, $t=1$, $g=5$, $\omega_b=10$, $T=0.2$, filling $\nu=0.60$ **per spin**. The quantity is $d\mu/d\nu$, not a filling increment, an inverse slope or an equilibrium phase selection.

| Branch | $\mu$ | Implicit | True relative residual | FD, $h=2\times10^{-5}$ | Extrapolated FD | Implicit / FD (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| Mixed | −4.7925520262 | −6.93222601695 | 5.33e−12 | −6.93223887767 | −6.93222602090 | 85.4 / 958.8 |
| Uniform SC | −4.8450252879 | 1.59305492879 | 9.87e−12 | 1.59305492973 | 1.59305492881 | 66.1 / 512.4 |

For $x=(\mathrm{State},\mu)$, linearize `constrained_residual` once. The field equations use the physical negative λ gradient in units of $\omega_b$ instead of differentiating the iteration preconditioner. The thermal matrix JVPs use divided differences with the scalar derivative at a tie. Restore A/B exchange symmetry of the uniform **root only** and recheck stationarity. No projection of the 20,001-component tangent.

GMRES solves $Jv=b$ with $J=F_x$, $b=-F_\nu$ (restart 24, up to 4 cycles). Require a finite result and independently recompute $\lVert Jv-b\rVert_2/\lVert b\rVert_2$ below $10^{-10}$. First derivatives assume $T>0$, positive $K_p$, full support of $\omega_b D+L$ and a regular constrained root. Minimum eigenvalues were 10 for $K_p$ and 4.28931 (mixed), 6.79381 (SC) for the support matrix. A small residual does not certify conditioning or stability.

Re-solve both sides with the original preconditioned equations at $h$ and $h/2$, checking filling, signed orders and raw stationarity (maximum residual $3.62\times10^{-13}$ including centers). Relative full-tangent differences from $(4v_{h/2}-v_h)/3$ were 1.62e−10 and 8.60e−9. Times are synchronized warm medians of seven implicit calls including linearization and checks, versus three single-spacing FD pairs, excluding anchor construction and compilation. Apple M5 CPU, JAX 0.12.1, x64; timings depend on load.
