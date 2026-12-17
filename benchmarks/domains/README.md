# Fig. 1(b): real-space states at fixed mean filling

[Figure](domains.pdf) · [64 converged states](states.csv) · [site-resolved fields](sites.csv) · [lowest state of each case](lowest.csv) · [pair-map candidates](gaps.csv) · [estimates for stored states](estimates.csv) · [published colour bars](fig1b_bars.csv)

**At the point P of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) Fig. 1(a), every non-uniform seed converges to a state with a checkerboard domain and a superconducting domain, as in the published panels.** On $20\times20$ the lowest states found lie $0.0223$ ($\nu=0.56$) and $0.0080$ ($\nu=0.60$) per site below the uniform superconductor and $0.0044$ and $0.0046$ above the bulk common tangent. That excess falls as $1/L$, which is the cost of a domain wall of about $0.046\,t$ per lattice spacing. **The shape of the domain is not determined**: states with different shapes differ by $10^{-3}$ or less and the lowest one changes with lattice size. **The published pair map is the anomalous density $F_{ii}$ of the Gaussian factor, without the polaron factor.** The contour levels of the $\nu=0.60$ panel imply a maximum of $0.4225\pm0.0011$; ours is $0.416$ to $0.428$ depending on the shape of the domain. The dressed $\langle c_\downarrow c_\uparrow\rangle$ reported before never exceeds $0.281$, below the top level $0.362$ that $38\%$ of the published panel exceeds.

Periodic $L\times L$ Holstein model, $t=1$, $\omega_b=10$, $g=5$, $T=0.2$, fillings $\nu=0.56$ and $0.60$ **per spin**. These values are stated in the caption of Fig. 1 in the arXiv source; the published panels are $20\times20$. Energies are per site in units of $t$.

## Method

[`sublattice.solve_at_filling`](../../src/vargaussx/models/holstein/sublattice.py) iterates the real-space mean-field equations with one independent density, pair field and displacement per site. A single chemical potential is moved after each step by half of the filling error, so the mean filling is fixed and nothing else is constrained. A state is accepted when the residual of the fields is below $10^{-10}$ and the filling error below $10^{-11}$; the largest stored residual is $1.0\times10^{-10}$.

Each case starts from six seeds and no field is kept after the first step:

| Seed | Start |
|---|---|
| uniform | Homogeneous superconductor |
| stripe | Superconducting slab of the lever-rule width in a checkerboard |
| diamond | Superconducting diamond of the lever-rule area, with diagonal walls |
| random 0–2 | Independent pair and staggered values on every site |

**Limits.** On $8\times8$ the solver agrees with the two-sublattice Bloch solution within $2\times10^{-9}$ for the uniform superconductor and for the checkerboard. The [test](../../test/variational/test_two_sublattice.py) repeats this on $4\times4$ at $T=0.5$. The uniform seed gives $f=-6.0562225448$ at $\nu=0.56$ on every lattice from $20\times20$.

**The residual is the gradient of the grand potential.** A second test takes a random $4\times4$ state far from stationarity (residual above $0.5$, a different source on every site, non-symmetric $\lambda$) at $T=0.7$, $T=0$ and at the parameters of this page. It checks three statements with JAX derivatives of the same functional that `observables` reports:

- The mean fields are the derivatives of $E-\sum_i\mu_in_i$ with respect to the density matrix, the anomalous matrix, the phonon covariance and $\lambda$, with their signs: largest deviation $2\times10^{-15}$.
- The gradient of $\Omega$ with respect to the stored generators equals the residual (field minus generator) contracted with the response of the covariances, at $T>0$ and at $T=0$: $2\times10^{-15}$. For $\lambda$ the residual is the gradient itself.
- $\Omega$ decreases to first order along the electronic, the phonon and the $\lambda$ part of the step, and central differences of $\Omega$ reproduce each slope within a relative $1.4\times10^{-9}$. The filling after a step grows with $\mu$, which fixes the sign of the $\mu$ update.

No disagreement was found. The test is local: it does not show that the damped iteration lowers $\Omega$ at a finite step, and the $\lambda$ step leaves the directions that its preconditioner does not support unchanged.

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

## Which quantity is the pair map

The Letter calls the lower panels "the SC order parameter" and defines $\Delta=V_{nn}\langle c_{n\downarrow}c_{n\uparrow}\rangle$ only for Fig. 3. [gaps.py](gaps.py) evaluates the candidates of the [zero-temperature comparison](../sublattice/scans/README.md) on domain states. [sites.csv](sites.csv) holds the onsite gap and the dressed pair amplitude but not $F_{ii}$, so twelve states were converged again: the stripe and diamond seeds on $8\times8$, $12\times12$ and $20\times20$ at both fillings. They reproduce the stored site fields to the six digits kept.

**Reading the figure.** [digitize.py](digitize.py) reads the figure rendered at 600 dpi. The bars are calibrated on the centres of their tick labels, with an error of 2 pixels. The panels are filled contour plots: each has a few flat colours, one per level and one below the lowest, and the bar runs from the minimum to the highest level. Counting the colours gives the level spacing. **These are pixel readings, not author-supplied values.**

| Bar | Bottom | Top | Colours, left and right panel | Level spacing | Implied maximum |
|---|---:|---:|---:|---:|---:|
| Density | 0.0831 | $0.7817\pm0.0016$ | 6, 6 | 0.1397 | $0.9215\pm0.0020$ |
| Pair | 0.0015 | $0.3624\pm0.0009$ | 9, 7 | 0.0601 | $0.4225\pm0.0011$ |

The implied maximum is one spacing above the bar. It assumes that the levels divide the range from the minimum to the maximum equally and that the bar belongs to the right panel ($\nu=0.60$), next to which it is printed. **The density panel confirms the rule**: the checkerboard density of our states reaches $0.9193$ to $0.9221$ ($0.9200$ and $0.9214$ for the two $20\times20$ states at $\nu=0.60$), against $0.9215$ implied, while the bar itself ends at $0.78$. The colours of the right panels sit within $0.009$ (density) and $0.0034$ (pair) of their equally spaced places on the bar. The left pair panel has more levels and no bar of its own, so it gives no number.

| Candidate | Largest value, twelve domain states | At $\nu=0.60$, $L=20$: stripe, diamond | Published |
|---|---:|---:|---:|
| Density | 0.9193–0.9221 | 0.9214, 0.9200 | $0.9215\pm0.0020$ |
| Anomalous density $\lvert F_{ii}\rvert$ of the Gaussian factor | 0.4157–0.4280 | 0.4157, 0.4280 | $0.4225\pm0.0011$ |
| Pair amplitude $\lvert\langle c_{i\downarrow}c_{i\uparrow}\rangle\rvert$ with the polaron factor | 0.2745–0.2806 | 0.2745, 0.2806 | $0.4225\pm0.0011$ |
| Onsite gap $\lvert V_{ii}F_{ii}\rvert$ | 2.0646–2.1284 | 2.0646, 2.1284 | $0.4225\pm0.0011$ |
| Smallest quasiparticle energy (one number per state) | 1.7234–1.8475 | 1.8104, 1.7360 | |

- **The map is $F_{ii}$.** Its maximum is the only one in the published range. It sits on the wall of the domain and depends on the shape: the published value lies between our stripe and our diamond, $0.007$ from the first and $0.006$ from the second, five to six times the reading error. The shape of the published domain is not reproduced, so this is agreement within our spread and not a comparison of one state with another.
- **The dressed pair amplitude is excluded without the rule.** The top colour of the right panel covers $38\%$ of it, so the plotted quantity exceeds the top level $0.3624$ there. The dressed amplitude reaches $0.2806$ at most. It is smaller than $F_{ii}$ by the polaron factor $e^{-2a_i}$, $1/1.514$ to $1/1.527$ at the maximum. The gap is five times too large.
- **The stored states agree.** $F_{ii}$ is the gap divided by $\lvert V_{ii}\rvert$, and the ratio of the two maxima is $4.967$ to $4.974$ on the twelve states. With its median, the stored gaps of the ten $20\times20$ domain states give maxima of $0.4152$ to $0.4281$ ([estimates.csv](estimates.csv)), within $0.0005$ of the four computed directly. The three random seeds at $\nu=0.60$ give $0.4213$, $0.4213$ and $0.4245$. Between $34\%$ and $40\%$ of the sites of the five $\nu=0.60$ states exceed $0.3624$, against $38\%$ of the published area. These are estimates.
- **The uniform superconductor** has $F_{ii}=0.4106$ at $\nu=0.56$ and $0.4041$ at $\nu=0.60$ on $12\times12$, below the published maximum.

A new run should store $F_{ii}$ (`anomalous` of `sublattice.observables`) for every site and the smallest quasiparticle energy for every state; neither can be recovered exactly from the stored tables.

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

- **Incomplete cases.** Random seeds 1–2 at $L=32$, $\nu=0.56$ had not finished when these tables were written. $L=32$, $\nu=0.60$ is omitted because only its diamond seed had finished.
- **Small lattices.** On $4\times4$ at $\nu=0.56$ a random seed does not converge in 40000 steps. The script reports such a case and omits it.
- **Method.** A damped fixed-point iteration finds stationary states that are stable under the iteration. It does not enumerate stationary states and cannot rank shapes that differ by less than the seed spread.
- **Pair map.** $F_{ii}$ was computed for the stripe and diamond seeds up to $20\times20$ and estimated from the stored gap for the random seeds, which give the lowest state in four cases. The level rule of the published contour plots is inferred from the density panel, and the plotting program was not reproduced.
- **Scope.** One point $(g,T)$ and two fillings. The $10\times10$ zero-temperature panels of [1707.05902](https://arxiv.org/abs/1707.05902) Figs. 12–13 were not run with this solver.

## Reproduction

From the VarGaussX root with the `benchmarks` extra:

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu
python -B -m benchmarks.domains.snapshots --sizes 20
python -B -m benchmarks.domains.figure
python -B -m benchmarks.domains.gaps
python -B -m benchmarks.domains.gaps --sizes 20 --fillings 0.56 --kinds stripe diamond
python -B -m benchmarks.domains.gaps --sizes 20 --fillings 0.6 --kinds stripe diamond
pdftoppm -r 600 -png fig0.pdf fig0 && python -B -m benchmarks.domains.digitize fig0-1.png
~~~

`gaps` replaces the rows of the given sizes and fillings in [gaps.csv](gaps.csv) and rewrites [estimates.csv](estimates.csv) from it and [fig1b_bars.csv](fig1b_bars.csv), so `digitize` runs first when the bars change. On an Apple M1 Ultra the first call took 64 s and each $20\times20$ call 4.5 minutes (9.5 CPU-minutes). `fig0.pdf` is in the arXiv source of the Letter; `digitize` needs the `digitize` extra.

Without `--sizes` the script runs every lattice in sequence. The stored tables were produced one size per cluster task with `--output`, and merged in the order a single run writes. An $8\times8$ rerun on another machine reproduced the stored site fields to the six digits kept.
