# Fig. 1(a): which boundary is the blue stroke?

[Figure](fig1.pdf) · [68 temperature cuts](criteria.csv) · [33 couplings](transitions.csv) · [blue vertices compared](blue.csv) · [red vertices compared](red.csv) · [size control](sizes.csv)

**The blue stroke of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) Fig. 1(a) is where the finite increment $\mu(0.60)-\mu(0.59)$ changes sign. It is not where a CDW–superconductor common tangent ends at $\nu=0.60$.** At all 21 digitized vertices the sign change lies within $0.0047$ of the stroke in $g/t$. The tangent end lies up to $0.53$ lower in $g/t$ at low temperature. The two agree only above $T/t\approx0.66$. The earlier "low-temperature coupling discrepancy" ($g/t=3.815$ against $4.323$ at $T/t=0.2$) compares these two different criteria; it is not a numerical disagreement.

Periodic $50\times50$ Holstein model, $t=1$, $\omega_b=10$, $\nu=0.60$ **per spin**, real inversion-even spin-balanced two-sublattice fields (ansatz ii). Energies are per site in units of $t$.

## Three criteria on each temperature cut

At fixed $T$ we continue four stationary roots from $g=5$ down to $3.6$ in steps of $0.05$: one family that starts with both orders and one uniform family, each at $\nu=0.59$ and $0.60$. On every cut we locate, in $g$:

| Criterion | Definition | Meaning |
|---|---|---|
| Increment | $\mu(0.60)-\mu(0.59)=0$ between the lower-$f$ tracked roots | Sign of a finite difference across two fillings, which can follow different families |
| Checkerboard soft | $(\partial b/\partial r)_\nu=0$ on the uniform root at $0.60$ | Local instability of the uniform state to staggered density |
| Tangent end | $\Omega_{\mathrm{uniform}}(\nu=0.60)=\Omega_{\mathrm{CDW}}$ at the same $\mu$, CDW filling free | The coexistence interval of the two reoptimized phases reaches $0.60$ |

The first is the quantity plotted as "compressibility" in Fig. 3(b), as found in the [temperature cuts](../../temperature/README.md). The paper states that negative values indicate phase separation and agree with the corresponding region of Fig. 1(a).

| $T$ | Increment | Blue stroke | Tangent end | Checkerboard soft |
|---:|---:|---:|---:|---:|
| 0 | 4.3364 | 4.3400 | 3.8127 | — |
| 0.235 | 4.3204 | 4.3200 | 3.8226 | 4.6106 |
| 0.28 | 4.3000 | 4.3000 | 3.8417 | 4.5906 |
| 0.40 | 4.2195 | 4.2200 | 3.9441 | 4.4548 |
| 0.47 | 4.1947 | 4.1900 | 4.0323 | 4.3509 |
| 0.55 | 4.2210 | 4.2200 | 4.1517 | 4.3073 |
| 0.63 | 4.2976 | 4.3000 | 4.2846 | 4.3569 |
| 0.695 | 4.3991 | 4.4000 | 4.3985 | 4.4351 |
| 0.863 | 4.7000 | 4.7000 | 4.7002 | 4.7076 |
| 0.976 | 4.8986 | 4.9000 | 4.8987 | 4.9062 |

Over the 21 vertices the increment zero minus the stroke ranges from $-0.0036$ to $+0.0047$ (median magnitude $0.0009$). The two largest values are the two ends of the lower stroke: its turning point at $T=0.47$ and its end on the $T=0$ axis. The published vertices sit on a grid of $0.01$–$0.02$ in $g$, so this is agreement within the resolution of the drawing. No stroke data enter any solve.

At the increment zero the $\nu=0.59$ root has both orders for $T\le0.648$ and charge order alone from $0.66$; the $0.60$ root is uniform. The increment therefore compares two different stationary families, as in the [merger analysis](../../temperature/README.md#why-a-finite-increment-can-change-sign).

## The equilibrium boundary within this family

The tangent end starts at $g=3.8127$ at $T=0$, has a shallow minimum $3.8120$ near $T=0.14$ and then rises monotonically. Between this curve and the blue stroke a uniform superconductor at $\nu=0.60$ is a stationary state with positive local stiffness and positive increment, yet a mixture of the reoptimized CDW and superconductor has lower free energy at the same mean filling. Within ansatz (ii), **the region labelled SC in Fig. 1(a) between the two curves is phase separated by the common-tangent criterion**. This omits interface cost and does not test states outside the two-sublattice family.

- **Which uniform phase coexists?** The uniform endpoint is a superconductor on all cuts through $T=0.68$ and normal from $0.695$. Interpolating the tangent-end curve against the pairing temperature of the uniform root puts the change near $g=4.39$, $T=0.69$. Below it the coexistence is CDW–SC, above it CDW–normal.
- **Do the criteria merge?** Above $T=0.66$ the increment zero and the tangent end differ by less than $0.001$ in $g$. The soft line stays about $0.008$ higher above $T=0.8$: the tangent end is a weakly first-order CDW–normal coexistence, not a continuous onset.
- **Reentrance.** The soft line is not monotonic: $g=4.62$ as $T\to0$, a minimum $4.3069$ near $T=0.54$, then rising. For $4.31\lesssim g\lesssim4.62$ the uniform root is unstable to checkerboard order only in a window of temperature.

Checks at every tangent end: both phases reoptimized at $\mu\pm2\times10^{-5}$ exchange their grand-potential order and satisfy $\partial_\mu\Omega=-2\nu$ within $10^{-6}$; both $\partial_\mu\nu\ge0$; the uniform endpoint has $(\partial b/\partial r)_\nu>0$ (at least $0.0150$); a seeded onsite pair field on the CDW endpoint decays to at most 4% after 300 damped updates. The last is a test in one direction, not a stability proof. The largest $|\Delta\Omega|$ is $6.1\times10^{-14}$ and the largest raw residual $1.8\times10^{-11}$.

Earlier fixed-$g$ roots are reproduced along this different path: $g=4.075080$ at $T=0.5$ and $3.814940$ at $T=0.2$ for the tangent end, and $g=4.321774$ at $T=0.5$ for the soft point.

## The red stroke

[transitions.py](transitions.py) heats the uniform superconductor at fixed $g$ from $T=0.05$ in steps of $0.01$. `T_pairing` extrapolates $\Delta_0^2$ quadratically through the last three paired points; expect an error of order $10^{-4}$. `T_soft_lower` and `T_soft_upper` bound the range in which the uniform root is unstable to checkerboard order.

Across all 29 red vertices, $g=3$ to $6$, the red stroke lies **above** the pairing temperature of the uniform root by $0.008$ to $0.023$ (mean $0.016$). It follows that temperature and not the soft temperature: at $g=6$ they are $1.649$ and $1.597$, against $1.670$ published. The published vertices lie on a grid of $0.005$ in $T$, which does not account for the offset. We do not know the threshold or convergence criterion behind the stroke and have not tried to match it.

| $g$ | Pairing ends | Soft, upper | Red stroke |
|---:|---:|---:|---:|
| 3.0 | 0.1322 | — | 0.140 |
| 4.0 | 0.4986 | — | 0.515 |
| 4.3 | 0.6442 | — | 0.660 |
| 4.7 | 0.8567 | 0.8587 | 0.875 |
| 5.0 | 1.0272 | 1.0299 | 1.050 |
| 6.0 | 1.6492 | 1.5971 | 1.670 |

## Size control

The same three zeros on $L\times L$ lattices at three temperatures ([sizes.csv](sizes.csv)), with the $50\times50$ values from the main table of cuts:

| $T$ | Criterion | $L=20$ | $30$ | $40$ | $50$ | $60$ | $80$ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.2 | Increment | 4.32991910 | 4.32991908 | 4.32991908 | 4.32991908 | 4.32991908 | 4.32991908 |
| 0.2 | Tangent end | 3.81495913 | 3.81493850 | 3.81493952 | 3.81493961 | 3.81493962 | 3.81493962 |
| 0.5 | Increment | 4.19751604 | 4.19751602 | 4.19751602 | 4.19751602 | 4.19751602 | 4.19751602 |
| 0.5 | Tangent end | 4.07508036 | 4.07508033 | 4.07508033 | 4.07508033 | 4.07508033 | 4.07508033 |
| 0.8 | Tangent end | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 |

From $L=40$ on, every zero including the soft point changes by less than $10^{-7}$ in $g$. The largest effect is $2\times10^{-5}$ for the tangent end at $T=0.2$ on $20\times20$. **Finite size does not explain any difference from the published strokes** at these temperatures. Below $T=0.2$ only $50\times50$ was run.

## Reproduction

From the gaussianx root with the `benchmarks` extra. `--jobs` sets the number of worker processes; each cut is independent once its starting roots at $g=5$ are known.

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m benchmarks.coexistence.boundaries.criteria --jobs 12
python -B -m benchmarks.coexistence.boundaries.transitions --jobs 6
python -B -m benchmarks.coexistence.boundaries.criteria --jobs 12 --sizes 20 30 40 60 80
python -B -m benchmarks.coexistence.boundaries.compare
~~~

Rerunning the cuts at $T=0.5$ and $0.863$ with the committed code reproduced every stored zero within $2\times10^{-12}$ in $g$; results are not byte-identical between runs. The 68 cuts took 6.4 CPU-hours in total on a shared Apple M1 Ultra, about 3 to 12 minutes each depending on load. The cost is dominated by small continuation steps where an order vanishes with a square-root onset.

**Method.** [`holstein.branch`](../../../src/gaussianx/models/holstein/branch.py) supplies the checked roots and the adaptive continuation; [`coexistence.endpoint` and `responses`](../../../src/gaussianx/observable/coexistence.py) the tangent end and its neighbor checks. Scalar zeros use the bracketed search [`solvers.zero`](../../../src/gaussianx/solvers.py) inside one grid cell, continuing only the families that the criterion needs; the continuation itself runs on the host as a callback.

**Where the solver gives up.** Newton–Krylov stalls within about $0.01$ in $g$ of the point where an ordered family merges into the uniform one. The scan then uses the uniform root for that family and records the coupling in the `lost` column. A cut aborts if this happens in the cell that contains the increment zero; it never did. The affected cells lie near the soft line or at $g\le4.15$, away from the reported increment zeros.

## Digitized strokes

[Blue](fig1_blue.csv) and [red](fig1_red.csv) vertices are **digitized from the vector paths of the arXiv source `fig0.pdf`, not author-supplied tables**. The blue strokes were calibrated by linear fits to the labeled ticks. The red stroke uses the same linear map, checked against the blue vertices to $2\times10^{-7}$. Allow about $10^{-4}$ for plot geometry.

## Limits

- One variational family: real, inversion-even, spin-balanced two-sublattice fields. No unrestricted real-space domains, incommensurate order or interface energy; see the [open real-space task](https://github.com/LionSR/gaussianx/issues/23).
- "Lower-$f$ tracked root" selects between two continued families at each filling. Disconnected stationary families are not excluded.
- The tangent is between a pure CDW and a uniform phase. A tangent that ends on a mixed-order state was not searched for.
- The cuts stop at $g=5$ and $T=1.02$. Beyond that only the uniform root was followed.
