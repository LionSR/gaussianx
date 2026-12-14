# Fig. 1(a): five candidate coexistence boundaries

Run from the FlowNGS root with JAX and SciPy to regenerate [boundaries.csv](boundaries.csv):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m benchmarks.coexistence.boundaries.compare
~~~

Periodic $50\times50$ Holstein model, $t=1$, $\omega_b=10$, real inversion-even spin-balanced two-sublattice fields. The CSV reports `blue` and `root_minus_blue` in $g$ at fixed $T$, and in $T$ at fixed $g$.

| Fixed | Solve | Uniform endpoint | Common tangent | Fig. 1(a) blue |
|---|---|---|---:|---:|
| $T=0.20$ | $g$ | SC | 3.814940 | 4.3230 |
| $T=0.50$ | $g$ | SC | 4.075080 | 4.1986 |
| $g=4.3$ | upper $T$ | SC | 0.638940 | 0.6300 |
| $g=4.7$ | upper $T$ | normal | 0.862910 | 0.8630 |
| $g=5.0$ | upper $T$ | normal | 1.034443 | — |

At each trial, [solve](../../temperature/cuts.py) the uniform branch at $\nu=0.60$ per spin, then the charge-density wave (CDW) at that physical $\mu$ with **free filling**. Brent's method zeros $\Omega_{\mathrm{uniform}}-\Omega_{\mathrm{CDW}}$, where $\Omega=f-2\mu\nu$ per site. The CDW fraction goes to zero at this endpoint. Re-solving both phases at $\mu\pm h$ checks continuity, reversal of grand-potential order and positive $\chi=d\nu/d\mu$ ($h=0.0002$ at fixed $T$, $0.00002$ at fixed $g$).

The x64 run reproduced all five independent reference roots within $10^{-12}$. The largest absolute grand-potential mismatch was $3.3\times10^{-13}$ and the largest raw residual including probes was $4.1\times10^{-12}$ (rounded up).

[Blue vertices](fig1_blue.csv) are digitized strokes, **not author-supplied numerical tables**. We verified the [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) source `fig0.pdf` page stream against the article and recalibrated strokes 3264/3265 (zero-based) by linear fits to labeled ticks. Interpolate within each stroke, using only the upper one for fixed $g$. It ends near $4.90$; blank means no extrapolation. Allow roughly $10^{-4}$ for plot geometry, not solver accuracy. The paper's precise boundary criterion is uncertain.

**Not a full phase diagram.** These are selected branch crossings. At $g=4.7,5$ the uniform branch is seeded normal ($\Delta_0=0$), not superconducting. No search for competing phases, stability Hessian, spinodal, red boundary or domain simulation is implied.
