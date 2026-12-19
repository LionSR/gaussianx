# Fig. 1(a): which boundary is the blue stroke?

Evaluates three phase-boundary criteria across 68 temperature cuts and 33 couplings on the periodic $50\times50$ Holstein lattice ($t=1$, $\omega_b=10$, $\nu=0.60$ **per spin**, real inversion-even spin-balanced two-sublattice ansatz (ii), energies per site in units of $t$) to identify the blue and red strokes of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) Fig. 1(a).

- **Blue stroke:** Tracks the sign change of the finite increment $\mu(0.60)-\mu(0.59)$ within $0.0047$ in $g/t$ across all 21 digitized vertices. By contrast, the CDW–superconductor common-tangent endpoint at $\nu=0.60$ lies up to $0.53$ lower in $g/t$ at low temperature and differs from the increment zero by less than $0.001$ on the sampled cuts above $T/t=0.66$. The earlier "low-temperature coupling discrepancy" ($g/t=3.815$ vs. $4.323$ at $T/t=0.2$) reflects the difference between these two criteria.
- **Red stroke & finite-size control:** Across all 29 digitized red vertices ($g=3\text{–}6$), the red stroke lies $0.008\text{–}0.023$ (mean $0.016$) above the uniform pairing temperature. At $T/t=0.2,0.5,0.8$, the shifts relative to $L=50$ are below $2\times10^{-5}$ for $20\le L\le80$ and below $8.88\times10^{-8}$ for $L\ge40$.
- **Run command:** `PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B -m benchmarks.coexistence.boundaries.criteria --jobs 12` (see [Reproduction](#reproduction) for all four scripts).

[Figure](fig1.pdf) · [68 temperature cuts](criteria.csv) · [33 couplings](transitions.csv) · [blue vertices compared](blue.csv) · [red vertices compared](red.csv) · [size control](sizes.csv)

## Three criteria on each temperature cut

At fixed $T$, we continue four stationary roots from $g=5$ down to $3.6$ in steps of $0.05$: one family starting with both orders and one uniform family, each at $\nu=0.59$ and $0.60$. On every cut we locate three couplings in $g$:

| Criterion | Definition | Meaning |
|---|---|---|
| Increment | $\mu(0.60)-\mu(0.59)=0$ between the lower-$f$ tracked roots | Sign of a finite difference across two fillings, which can follow different families |
| Checkerboard soft | $(\partial b/\partial r)_\nu=0$ on the uniform root at $0.60$ | Local instability of the uniform state to staggered density |
| Tangent end | $\Omega_{\mathrm{uniform}}(\nu=0.60)=\Omega_{\mathrm{CDW}}$ at the same $\mu$, CDW filling free | The coexistence interval of the two reoptimized phases reaches $0.60$ |

The first criterion is the quantity plotted as "compressibility" in Fig. 3(b), as shown in the [temperature cuts](../../temperature/README.md). The paper states that negative values indicate phase separation and match the corresponding region of Fig. 1(a).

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

Over all 21 vertices, the increment zero minus the stroke ranges from $-0.0036$ to $+0.0047$ (median magnitude $0.0009$), with the two largest deviations at the ends of the lower stroke ($T=0.47$ turning point and $T=0$ axis). Because the published vertices sit on a $0.01\text{–}0.02$ grid in $g$, this matches within drawing resolution; all solves run independently of the digitized strokes.

At the increment zero, the $\nu=0.59$ root carries both orders for $T\le0.648$ and charge order alone from $0.66$, while the $\nu=0.60$ root is uniform. The increment therefore compares two distinct stationary families, as analyzed in the [merger analysis](../../temperature/README.md#why-a-finite-increment-can-change-sign).

## The equilibrium boundary within this family

The tangent end starts at $g=3.8127$ at $T=0$, passes through a shallow minimum $3.8120$ near $T=0.14$, and rises monotonically thereafter. Between this curve and the blue stroke, the uniform superconductor at $\nu=0.60$ is locally stationary with positive stiffness and positive increment, yet a mixture of reoptimized CDW and superconductor achieves lower free energy at the same mean filling. Within ansatz (ii) and excluding interface energy, **the region labeled SC in Fig. 1(a) between the two curves is phase separated by the common-tangent criterion**.

- **Coexisting uniform phase:** The uniform endpoint is superconducting on all cuts through $T=0.68$ and normal from $0.695$. Interpolating the tangent-end curve against the uniform pairing temperature places the changeover near $g=4.39$, $T=0.69$ (CDW–SC below, CDW–normal above).
- **High-temperature merger:** Above $T=0.66$, the increment zero and tangent end differ by less than $0.001$ in $g$. The soft line stays about $0.008$ higher above $T=0.8$, confirming a weakly first-order CDW–normal coexistence.
- **Reentrance:** The soft line is non-monotonic, falling from $g=4.62$ as $T\to0$ to a minimum of $4.3069$ near $T=0.54$ before rising. For $4.31\lesssim g\lesssim4.62$, the uniform root is unstable to checkerboard order inside a finite temperature window.

At every tangent end, reoptimizing both phases at $\mu\pm2\times10^{-5}$ reverses their grand-potential ordering, satisfies $\partial_\mu\Omega=-2\nu$ within $10^{-6}$, and maintains $\partial_\mu\nu\ge0$; the uniform endpoint has $(\partial b/\partial r)_\nu\ge 0.0150$, and a seeded onsite pair field on the CDW endpoint decays to at most 4% after 300 damped updates (a single-direction stability check). Across all cuts, the largest $|\Delta\Omega|$ is $6.1\times10^{-14}$ and the largest raw residual is $1.8\times10^{-11}$.

Earlier fixed-$g$ roots are reproduced along this path: $g=4.075080$ at $T=0.5$ and $3.814940$ at $T=0.2$ for the tangent end, and $g=4.321774$ at $T=0.5$ for the soft point.

## The red stroke

[transitions.py](transitions.py) heats the uniform superconductor at fixed $g$ from $T=0.05$ in steps of $0.01$. `T_pairing` extrapolates $\Delta_0^2$ quadratically through the last three paired points (expected error of order $10^{-4}$), while `T_soft_lower` and `T_soft_upper` bracket the temperature range where the uniform root is unstable to checkerboard order.

Across all 29 red vertices ($g=3$ to $6$), the red stroke lies **above** the uniform pairing temperature by $0.008$ to $0.023$ (mean $0.016$). It tracks the pairing temperature closely while the soft temperature diverges at stronger coupling (at $g=6$: $1.649$ pairing vs. $1.597$ soft, against $1.670$ published). Because the published vertices lie on a $0.005$ grid in $T$—smaller than this offset—the threshold or convergence criterion behind the printed stroke remains unidentified and unmodeled.

| $g$ | Pairing ends | Soft, upper | Red stroke |
|---:|---:|---:|---:|
| 3.0 | 0.1322 | — | 0.140 |
| 4.0 | 0.4986 | — | 0.515 |
| 4.3 | 0.6442 | — | 0.660 |
| 4.7 | 0.8567 | 0.8587 | 0.875 |
| 5.0 | 1.0272 | 1.0299 | 1.050 |
| 6.0 | 1.6492 | 1.5971 | 1.670 |

## Size control

The same three zeros evaluated on $L\times L$ lattices at three temperatures ([sizes.csv](sizes.csv)), alongside the $50\times50$ values from the main table of cuts:

| $T$ | Criterion | $L=20$ | $30$ | $40$ | $50$ | $60$ | $80$ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.2 | Increment | 4.32991910 | 4.32991908 | 4.32991908 | 4.32991908 | 4.32991908 | 4.32991908 |
| 0.2 | Tangent end | 3.81495913 | 3.81493850 | 3.81493952 | 3.81493961 | 3.81493962 | 3.81493962 |
| 0.5 | Increment | 4.19751604 | 4.19751602 | 4.19751602 | 4.19751602 | 4.19751602 | 4.19751602 |
| 0.5 | Tangent end | 4.07508036 | 4.07508033 | 4.07508033 | 4.07508033 | 4.07508033 | 4.07508033 |
| 0.8 | Tangent end | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 | 4.58797830 |

From $L=40$ upward, every zero (including the soft point) lies within $8.88\times10^{-8}$ of the value at $L=50$. The largest finite-size shift is $2\times10^{-5}$ for the tangent end at $T=0.2$ on $20\times20$. **Finite-size effects are negligible relative to the offsets from the published strokes** at these temperatures. Below $T=0.2$, only $50\times50$ was run.

## Reproduction

From the `gaussianx` root with the `benchmarks` extra (`--jobs` sets the worker process count; each cut runs independently once its starting roots at $g=5$ are known). The couplings of `transitions` are a [`sweep`](../../../src/gaussianx/experiment/store.py): each is stored once under `runs/`, `--shard i n` heats one share of them (task `i` of a job array of `n`), and the call without `--shard` computes what is missing and writes the table.

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m benchmarks.coexistence.boundaries.criteria --jobs 12
python -B -m benchmarks.coexistence.boundaries.transitions --shard "$SLURM_ARRAY_TASK_ID" 4  # sbatch --array=0-3
python -B -m benchmarks.coexistence.boundaries.transitions
python -B -m benchmarks.coexistence.boundaries.criteria --jobs 12 --sizes 20 30 40 60 80
python -B -m benchmarks.coexistence.boundaries.compare
~~~

Rerunning the cuts at $T=0.5$ and $0.863$ with the committed code reproduced every stored zero within $2\times10^{-12}$ in $g$ (floating-point rounding varies at the $10^{-12}$ level across runs). All 68 cuts took 6.4 CPU-hours total on a shared Apple M1 Ultra (3–12 minutes per cut depending on load), dominated by small continuation steps near square-root order onsets. The 33 couplings of `transitions` took 2.0 CPU-hours as a four-task array on x86 (December 2026): `T_pairing` agrees with the stored table within $10^{-12}$ and the soft temperatures within $2.3\times10^{-10}$, and a second call recomputed nothing.

- **Method:** [`holstein.branch`](../../../src/gaussianx/models/holstein/branch.py) provides checked roots and adaptive continuation; [`coexistence.endpoint` and `responses`](../../../src/gaussianx/observable/coexistence.py) compute the tangent end and neighbor checks. Scalar zeros use the bracketed search [`solvers.zero`](../../../src/gaussianx/solvers.py) inside one grid cell, continuing only the needed families via a host callback.
- **Merger stalls:** Newton–Krylov stalls within about $0.01$ in $g$ of where an ordered family merges into the uniform branch, falling back to the uniform root and recording the coupling in `lost`. Cuts abort if this occurs inside the increment-zero cell; zero cuts triggered an abort, as affected cells lie near the soft line or at $g\le4.15$, well away from reported increment zeros.

## Digitized strokes

[Blue](fig1_blue.csv) and [red](fig1_red.csv) vertices are **digitized directly from the vector paths of the arXiv source `fig0.pdf`**. Blue strokes were calibrated by linear fits to labeled ticks, and the red stroke uses the same linear map (verified against blue vertices to $2\times10^{-7}$; allow $\sim 10^{-4}$ for plot geometry).

## Limits

- **Variational family:** Restricted to real, inversion-even, spin-balanced two-sublattice fields, excluding unrestricted real-space domains, incommensurate order, and interface energy (see the [open real-space task](https://github.com/LionSR/gaussianx/issues/23)).
- **Branch selection:** The "lower-$f$ tracked root" compares two continued families at each filling; additional disconnected stationary families remain possible.
- **Tangent endpoints:** Common tangents are searched between a pure CDW state and a uniform phase; tangents ending on a mixed-order state lie outside this search.
- **Parameter range:** Temperature cuts stop at $g=5$ and $T=1.02$; beyond that range, only the uniform root was continued.
