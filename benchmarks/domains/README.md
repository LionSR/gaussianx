# Fig. 1(b): real-space states at fixed mean filling

[Figure](domains.pdf) · [63 converged states](states.csv) · [site-resolved fields](sites.csv) · [lowest state of each case](lowest.csv)

**At the point P of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) Fig. 1(a), every non-uniform seed converges to a state with a checkerboard domain and a superconducting domain, as in the published panels.** On $20\times20$ the lowest states found lie $0.0223$ ($\nu=0.56$) and $0.0080$ ($\nu=0.60$) per site below the uniform superconductor and $0.0044$ and $0.0046$ above the bulk common tangent. That excess falls as $1/L$, which is the cost of a domain wall of about $0.046\,t$ per lattice spacing. **The shape of the domain is not determined**: states with different shapes differ by $10^{-3}$ or less and the lowest one changes with lattice size. The onsite pair amplitude reaches $0.28$, where the published colour bar ends near $0.35$.

Periodic $L\times L$ Holstein model, $t=1$, $\omega_b=10$, $g=5$, $T=0.2$, fillings $\nu=0.56$ and $0.60$ **per spin**. These values are stated in the caption of Fig. 1 in the arXiv source; the published panels are $20\times20$. Energies are per site in units of $t$.

## Method

[`sublattice.solve_at_filling`](../../src/flowngs/models/holstein/sublattice.py) iterates the real-space mean-field equations with one independent density, pair field and displacement per site. A single chemical potential is moved after each step by half of the filling error, so the mean filling is fixed and nothing else is constrained. A state is accepted when the residual of the fields is below $10^{-10}$ and the filling error below $10^{-11}$; the largest stored residual is $1.0\times10^{-10}$.

Each case starts from six seeds and no field is kept after the first step:

| Seed | Start |
|---|---|
| uniform | Homogeneous superconductor |
| stripe | Superconducting slab of the lever-rule width in a checkerboard |
| diamond | Superconducting diamond of the lever-rule area, with diagonal walls |
| random 0–2 | Independent pair and staggered values on every site |

**Limits.** On $8\times8$ the solver agrees with the two-sublattice Bloch solution within $2\times10^{-9}$ for the uniform superconductor and for the checkerboard. The [test](../../test/variational/test_two_sublattice.py) repeats this on $4\times4$ at $T=0.5$. The uniform seed gives $f=-6.0562225448$ at $\nu=0.56$ on every lattice from $20\times20$.

## Free energies

The bulk reference is the $50\times50$ [common tangent](../coexistence/README.md) at the same $g$, $\omega_b$ and $T$, which joins a checkerboard at $\nu=0.500005$ to a superconductor at $0.686336$. It has no walls.

| $L$ | $\nu$ | Lowest seed | $f$ | Below uniform | Above tangent | $\times L$ |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 0.56 | diamond | −6.072840 | 0.016608 | 0.010069 | 0.0806 |
| 12 | 0.56 | random 2 | −6.076048 | 0.019826 | 0.006860 | 0.0823 |
| 16 | 0.56 | random 0 | −6.077622 | 0.021399 | 0.005287 | 0.0846 |
| 20 | 0.56 | random 0 | −6.078553 | 0.022331 | 0.004355 | 0.0871 |
| 24 | 0.56 | diamond | −6.079285 | 0.023063 | 0.003624 | 0.0870 |
| 32 | 0.56 | diamond | −6.080168 | 0.023945 | 0.002741 | 0.0877 |
| 8 | 0.60 | stripe | −6.447487 | 0.001132 | 0.011504 | 0.0920 |
| 12 | 0.60 | random 2 | −6.451367 | 0.005018 | 0.007624 | 0.0915 |
| 16 | 0.60 | stripe | −6.453254 | 0.006906 | 0.005737 | 0.0918 |
| 20 | 0.60 | stripe | −6.454388 | 0.008039 | 0.004603 | 0.0921 |
| 24 | 0.60 | stripe | −6.455141 | 0.008792 | 0.003850 | 0.0924 |

- **Phase separation is confirmed beyond the two-sublattice family.** The domain states lie below the uniform superconductor at every size, and the gain grows with $L$.
- **The excess is a wall cost.** A stripe has two straight walls of length $L$, so its excess per site is $2\sigma/L$. At $\nu=0.60$ the product is $0.0918$ to $0.0936$ from $L=8$ to $24$, giving $\sigma\approx0.046$. The $\nu=0.56$ stripes give $0.0921$ to $0.0941$ from $L=16$ to $32$.
- **A droplet is slightly lower than a stripe at $\nu=0.56$**, where the superconducting fraction is $0.32$: $0.087$ against $0.094$ in the same units. At $\nu=0.60$ (fraction $0.54$) the stripe is lower.
- **Seed dependence.** Excluding the uniform seed, the converged free energies of one case span $2\times10^{-4}$ to $1.5\times10^{-3}$. One random seed ($L=24$, $\nu=0.56$) stops $0.0049$ above the others. The reported minimum is the lowest of six seeds, not a proven global minimum.

## Comparison with the published panels

The published panels are images without a data table, so the comparison is qualitative: a checkerboard region with densities between $0.08$ and $0.92$ per spin next to a superconducting region of nearly uniform density, with the pair field confined to the latter. We reproduce that structure at both fillings.

**Open difference.** Our largest onsite $|\langle c_\downarrow c_\uparrow\rangle|$ is $0.2806$ on $20\times20$ and between $0.279$ and $0.281$ at every size. The colour bar of the published pair panel ends near $0.35$. We do not know the definition or normalization of the plotted quantity and have not rescaled ours. [sites.csv](sites.csv) also stores the onsite gap $V_{ii}F_{ii}$, which reaches $2.1$.

## Cost

Time per iteration on 16 cores of one TQO node, and iterations to convergence:

| $L$ | Seconds per step | Steps |
|---:|---:|---:|
| 8 | 0.0025 | 512–10521 |
| 12 | 0.013 | 512–15762 |
| 16 | 0.054 | 512–13371 |
| 20 | 0.134 | 512–14534 |
| 24 | 0.34 | 512–15575 |
| 32 | 1.59 | 534–8231 |

The step is a dense $2L^2\times2L^2$ diagonalization. The uniform seed needs about 500 steps and a random seed up to 16000, which is six hours at $L=32$.

## Limits

- **Incomplete cases.** Random seed 2 at $L=24$, $\nu=0.60$ and random seeds 1–2 at $L=32$, $\nu=0.56$ had not finished when these tables were written. $L=32$, $\nu=0.60$ is omitted because only its diamond seed had finished.
- **Small lattices.** On $4\times4$ at $\nu=0.56$ a random seed does not converge in 40000 steps. The script reports such a case and omits it.
- **Method.** A damped fixed-point iteration finds stationary states that are stable under the iteration. It does not enumerate stationary states and cannot rank shapes that differ by less than the seed spread.
- **Scope.** One point $(g,T)$ and two fillings. The $10\times10$ zero-temperature panels of [1707.05902](https://arxiv.org/abs/1707.05902) Figs. 12–13 were not run with this solver.

## Reproduction

From the FlowNGS root with the `benchmarks` extra:

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu
python -B -m benchmarks.domains.snapshots --sizes 20
python -B -m benchmarks.domains.figure
~~~

Without `--sizes` the script runs every lattice in sequence. The stored tables were produced one size per cluster task with `--output`, and merged in the order a single run writes. An $8\times8$ rerun on another machine reproduced the stored site fields to the six digits kept.
