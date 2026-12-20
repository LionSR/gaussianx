# Guo et al. · 60-ion nonuniform Dicke echoes

**Partial reproduction of [arXiv:2603.27627v3](https://arxiv.org/abs/2603.27627v3), Figs. 1(c–g) and 8.** Task: [guo-dicke-echo](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-guo-dicke-echo). The model is tested on two initial states and all 17 times, not the distribution, tomography or entropy panels. The total-spin curves are new predictions, not the authors’ theory.

## M=60 · One spin per ion

The published panels stop at three groups. On the right each spin has its own digitized magnitude. The default uses three phase means, **not** three spin groups. Neither phase assumption recovers the missing individual phases. [Inputs, scores, convergence checks and the separate 200-site endpoint](individual/README.md).

| Published · Guo et al. v3 | M=60 · phase means | M=60 · zero phases |
|---|---|---|
| ![Fig. 1(c–f), published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig1cf.webp) | ![Fig. 1(c–f), phase means](../../docs/assets/benchmarks/guo_2026_dicke/fig1cf_group3.webp) | ![Fig. 1(c–f), zero phases](../../docs/assets/benchmarks/guo_2026_dicke/fig1cf_zero.webp) |
| ![Fig. 1(g), published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig1g.webp) | ![Fig. 1(g), phase means](../../docs/assets/benchmarks/guo_2026_dicke/fig1g_group3.webp) | ![Fig. 1(g), zero phases](../../docs/assets/benchmarks/guo_2026_dicke/fig1g_zero.webp) |
| ![Fig. 8, published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig8.webp) | ![Fig. 8, phase means](../../docs/assets/benchmarks/guo_2026_dicke/fig8_group3.webp) | ![Fig. 8, zero phases](../../docs/assets/benchmarks/guo_2026_dicke/fig8_zero.webp) |

The plot script reads the fixed 17-point site runs. It writes one comparison CSV per figure. The raw traces in Figs. 1 and 8 use the same measurement IDs. Cumulative means are derived quantities, not independent samples. The site predictions are marked inconclusive for interval scoring because their individual phases are unavailable. The second-moment archive lacks uncertainty estimates for all models.

## M=1, 2 and 3 · Grouped spins

| [Published, v3](https://arxiv.org/abs/2603.27627v3) | GaussianX |
|---|---|
| ![Fig. 1(c–f) raw and cumulative echoes published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig1cf.webp) | ![Fig. 1(c–f) raw and cumulative echoes GaussianX](../../docs/assets/benchmarks/guo_2026_dicke/repro_fig1cf.webp) |
| ![Fig. 1(g) normalized total spin published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig1g.webp) | ![Fig. 1(g) normalized total spin GaussianX](../../docs/assets/benchmarks/guo_2026_dicke/repro_fig1g.webp) |
| ![Fig. 8 subensemble comparison published](../../docs/assets/benchmarks/guo_2026_dicke/orig_fig8.webp) | ![Fig. 8 subensemble comparison GaussianX](../../docs/assets/benchmarks/guo_2026_dicke/repro_fig8.webp) |

The left column uses crops of Guo et al. [v3, p. 2](https://arxiv.org/pdf/2603.27627v3#page=2) and [p. 10](https://arxiv.org/pdf/2603.27627v3#page=10). To regenerate those assets, pass `--paper /path/to/2603.27627v3.pdf` to the plot script below (requires Poppler). The default redraws only the right column from the saved CSVs. The panels share the 0–4 ms time axis. In Fig. 1(g), the right axis extends below 0.5 to keep both late-time predictions visible. The measured second moments carry no errors in the archive. For (e,f), the experimental markers use cumulative means and the published plotting convention for error bars (mean of the first k standard errors divided by √k, dataplotrecord.py lines 266–269).

## Repeat the comparison

From the repository root with the benchmarks and tn extras installed:

```
env JAX_PLATFORMS=cpu python benchmarks/nonuniform_dicke/reproduce_2603_27627.py --action compare
python benchmarks/nonuniform_dicke/reproduce_2603_27627.py --action checks
MPLBACKEND=Agg python benchmarks/nonuniform_dicke/plot_echo.py
```

The calculations use no network access. The first command writes [echo.csv](echo.csv) and [scores.csv](scores.csv), the second writes [checks.csv](checks.csv). Both reuse content-addressed runs unless passed `--force`. A single custom run, e.g. `--groups 2 --steps 48 --bond 31`, writes only the cache. Use a fresh cache when changing the solver. Base revision 732eb2b7 plus the clustered solver and scripts here. Initial five-time profile on an M1 Ultra, both states batched: M=2 and 3 took 1.95 and 2.72 s cold, 0.20 and 1.38 s warm (12 substeps, bond 12).

| Clusters | Sites | Substeps per 0.125 ms | Bond cap | Run | χ² (−x, −y) | Archived χ² (−x, −y) |
|---|---|---:|---:|---|---|---|
| 1 | 60 | 192 | 1 | f1af48e4ef | 7068, 6118 | 6909, 6689 |
| 2 | 30 + 30 | 24 | 31 | 3ef7758588 | 4296, 2353 | 3688, 2543 |
| 3 | 20 + 20 + 20 | 24 | 21 | a746bb3a87 | 3189, 2272 | 2914, 2040 |

Cold times for the three source-setting runs were 2.40, 6.28, 31.92 s before the final API refactor and 2.44, 6.03, 32.06 s after it. Maximum absolute change across all seven output columns: 0.0.

**Verified source check.** The last column uses the archived numerical trajectories, not our calculation. For each trace sum squared residuals divided by squared experimental standard errors over the 17 times and three Pauli axes, including time zero (p. 10). All six values reproduce the published rounding. The independent solver reproduces the order of the scores but not their magnitudes. RMS columns are unweighted; the −y RMS from experiment actually rises from 0.149 to 0.153 in going from two to three groups. The cumulative columns are prefix means including time zero, not integrals.

**Numerics.** Double precision, mode vacuum, no fitted noise. The first cluster needs smaller steps: 24 vs 192 substeps changes a Pauli component by up to 0.032. Doubling 192 to 384 changes it by at most 0.000024. For two clusters doubling 24 to 48 changes Pauli components by at most 0.00059 and normalized total spin by less than 0.0001. For three clusters the combined 12-step/bond-12 vs 24-step/bond-21 change is at most 0.00214 for the spin components. These are sensitivity checks, not bounds on the variational error.

**Open.** At 4 ms with two clusters, normalized total spin is 0.671 vs 0.633 measured for −x, but 0.258 vs 0.596 for −y. The explicit oscillator check below explains only part of the difference. The 0.17 field label on the M=3 files might mean twice the Pauli coefficient. As an independent test, taking 85 Hz for M=2 decreases RMS error against archived theory for −y but increases it for −x. The baseline stays at 90 Hz.

## Source audit

[Figshare v6](https://doi.org/10.6084/m9.figshare.31307455.v6), S.-A. Guo et al., file 72267253, MD5 99c98af1072163108bc62151529cdab1. To regenerate [reference.csv](reference.csv), extract the archive with a RAR-capable tool, then run:

```
python benchmarks/nonuniform_dicke/reproduce_2603_27627.py --action extract --source '/path/to/Fig1 de & Fig8 60离子/60ions_final'
```

The extraction reads only JSON. The keys x and y in the initial column denote **negative** x and y. Match Exp ini_* to nsub=1, nsub=2 and the M=3 file at d=0.5. Reverse only the theoretical x component as in plot_exp_2026.12.ipynb. Each experimental row repeats across M. The s2 column is 60/62 times the sum of x_s2, y_s2 and z_s2 in data_evol. These second moments give the central value, not its uncertainty. The Pauli errors are the supplied standard errors over 200 shots.

## Library use

The benchmark uses [gaussianx.tn.ClusteredDicke](../../src/gaussianx/tn/clustered_dicke.py). The following is a separate example with unequal populations and a switchable force:

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
from gaussianx.tn import ClusteredDicke

with jax.enable_x64():
    model = ClusteredDicke((4, 3), jnp.array([0.1, 0.2j]), omega=-1.,
                           transverse=0.4, drive=0.3)
    state = model.product_state(phase=-jnp.pi / 2)
    opts = dict(steps=16, max_bond=4)
    mid = model.evolve(state, 0.1, **opts)
    final = replace(model, drive=-model.drive).evolve(mid, 0.1, **opts)
    print(model.measure(final).cluster_pauli)
    trace = model.echo(state, spacing=0.2, samples=5, **opts)
    print(trace.spin_squared)
```

The oscillator creation coefficient in Eq. (2) is the independent drive plus the sum of the complex forces times twice each cluster's longitudinal spin. For this paper set the forces to 2π times the tabulated kHz couplings times exp(−iφ)/√60, the drive to their population-weighted sum, the mode frequency to −2π × 0.5 and the transverse Pauli coefficient to 2π × 0.09, with time in ms. The midpoint echo reverses only the independent drive in the toggling frame. Every endpoint has its own midpoint.

The state stores a **merged spin center**, an affine conditional displacement, and common pure squeezing. Each block projects the moving-frame equations onto the spin, displacement and squeeze tangents, then splits the center with Quimb. The baseline keeps full spin rank. The oscillator has no imposed Fock cutoff but is restricted to that Gaussian form. This short-chain algorithm needs memory proportional to the product of cluster dimensions. Use model.spin_mps(state) for the bare reference MPS and model.measure(state) for the physical dressed observables. The state omits the overall phase.

## Independent oscillator check and scaling

At 4 ms with the negative y preparation, [check_fock.py](check_fock.py) constructs Eq. (2) using two spin-15 matrices and a finite oscillator. It prepares the lowest spin eigenstate directly, applies two sparse exponential actions with opposite independent forces and evaluates total spin from the three squared spin matrices. It does not import the clustered solver or the experimental data. This tests the variational approximation, **not** the choice of two groups or echo convention.

The [cutoff sweep](fock.csv) gives 0.371896, 0.280481, 0.280481 and 0.280481 for 24, 64, 96 and 128 oscillator levels. The final two agree within 5e-14 in normalized total spin. Replacing the Gaussian approximation (0.257907) by this reference closes only 0.022574 of the 0.338555 gap to the measured 0.596462. The remaining 0.315981 cannot be assigned uniquely to a particular cause. This is a one-endpoint check, not a validation of the full trace.

The largest spin array has dimension D = ∏ (N_j + 1), or (1 + N/M)^M for equal groups. Memory for the basis tables grows as M D. Fixed M gives polynomial growth with ion count, but one ion per group recovers 2^N. The small MPS cap does not avoid the merged center. Each K-point echo sweep takes (K−1)(K+2)/2 propagation blocks because only the first half can be shared. This is not a many-cluster MPS sweep.

[Fixed-work timings](scaling.csv) on Apple M1 Ultra, complex128: one 0.125 ms block, 12 RK4 substeps, bond cap 12, synchronized median of seven warm calls. At N=60, M=1,2,3,4 take 0.49, 8.68, 49.46, 231.78 ms. With M=2, N=30,60,120,200 take 2.48, 8.68, 33.20, 41.39 ms. The grid for timing is synthetic; 200 ions is a timing probe, not a simulation of the paper's entropy measurement. These are not matched-error timings.

Run from the repository root with the same extras:

    python benchmarks/nonuniform_dicke/check_fock.py
    JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false python benchmarks/nonuniform_dicke/scale.py

## One spin per site

The [site-resolved runs](individual/README.md) keep 60 distinct spins, with digitized magnitudes and two assumptions about missing phases. The separate 200-site workload checks one endpoint, not Fig. 3 entropy. The grouped baselines above are unchanged.
