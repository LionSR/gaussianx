# Fig. 1(b): real-space states at fixed mean filling

Reproduces unrestricted site-resolved domain states at point P ($g=5$, $T=0.2$, $t=1$, $\omega_b=10$, fillings $\nu=0.56$ and $0.60$ **per spin**, energies per site in units of $t$) of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) Fig. 1(b) across periodic $L\times L$ lattices ($L=8\text{–}32$; published panels use $20\times20$).

On $20\times20$, each nonuniform start yields checkerboard and superconducting regions. The lowest free energies per site came from random seed 0 at $\nu=0.56$ and the stripe at $\nu=0.60$. They lie $0.0223$ and $0.0080$ below the uniform superconductor, and $0.0044$ and $0.0046$ above the bulk common tangent, respectively. If the stripe excess comes entirely from two straight interfaces, this gives a wall tension $\sigma\approx0.046\,t$ per lattice spacing.

The stripe and diamond solutions differ by $0.001242\,t$ per site at $L=20$, $\nu=0.60$. The full spread among nonuniform starts reaches $0.004851\,t$ per site at $L=24$, $\nu=0.56$. At $L=8$, $\nu=0.60$, three random starts give only a weak checkerboard modulation. The four $L=32$ runs all have $\nu=0.56$.

The lower right panel of the paper is consistent with the bare Gaussian anomalous density $|F_{ii}|$ if its contour levels are equally spaced and the adjacent bar applies to that panel. The estimated maximum $0.4225\pm0.0011$ lies between the stripe and diamond maxima. The pair amplitude plotted in the calculated maps includes the phonon displacement factor and stays below $0.281$.

- **Run command:** `PYTHONPATH=src JAX_PLATFORMS=cpu python -B -m benchmarks.domains.snapshots --sizes 20` (see [Reproduction](#reproduction) for figure, gap, and digitization commands).

[Figure](domains.pdf) · [64 converged states](states.csv) · [site-resolved fields](sites.csv) · [lowest state of each case](lowest.csv) · [pair-map candidates](gaps.csv) · [estimates for stored states](estimates.csv) · [published color bars](fig1b_bars.csv)

## Method

[`sublattice.solve_at_filling`](../../src/gaussianx/models/holstein/sublattice.py) iterates the real-space mean-field equations with an independent density, pair field, and displacement on every site. A single chemical potential shifts after each step by half the filling error, fixing the mean filling while leaving all site-resolved fields unconstrained. States are accepted once field residuals fall below $10^{-10}$ and filling error below $10^{-11}$ (largest stored residual: $1.0\times10^{-10}$).

For $L\le24$ every case uses the six initial states listed below. All site fields vary freely after the first step.

| Seed | Start |
|---|---|
| uniform | Homogeneous superconductor |
| stripe | Superconducting slab of the lever-rule width in a checkerboard |
| diamond | Superconducting diamond of the lever-rule area, with diagonal walls |
| random 0–2 | Independent pair and staggered values on every site |

- **Bloch cross-checks:** On $8\times8$, the solver agrees with the two-sublattice Bloch solution within $2\times10^{-9}$ for both the uniform superconductor and the checkerboard (repeated on $4\times4$ at $T=0.5$ in [`test_two_sublattice.py`](../../test/variational/test_two_sublattice.py)). The uniform seed yields $f=-6.0562225448$ at $\nu=0.56$ on every lattice from $20\times20$ upward.
- **Grand-potential gradient checks:** A separate JAX-differentiation test evaluates a nonstationary random $4\times4$ state (residual $>0.5$, distinct site sources, asymmetric $\lambda$) at $T=0.7$, $T=0$, and the benchmark parameters:
  - Mean fields equal derivatives of $E-\sum_i\mu_in_i$ with respect to the density matrix, anomalous matrix, phonon covariance, and $\lambda$ (signs included) to $2\times10^{-15}$.
  - The gradient of $\Omega$ with respect to stored generators equals the residual (field minus generator) contracted with the covariance response at both $T>0$ and $T=0$ to $2\times10^{-15}$; for $\lambda$, the residual is the gradient directly.
  - $\Omega$ decreases to first order along the electronic, phonon, and $\lambda$ step components (central differences match each slope to relative $1.4\times10^{-9}$), and post-step filling increases with $\mu$, fixing the sign of the $\mu$ update.

All three derivative checks pass within these tolerances. Because this test is local, it verifies first-order descent directions at infinitesimal steps (finite-step monotonicity is separate), and the $\lambda$ update acts exclusively within the support of its preconditioner.

## Free energies

The bulk reference is the wall-free $50\times50$ [common tangent](../coexistence/README.md) at the same $g$, $\omega_b$, and $T$, connecting a checkerboard at $\nu=0.500005$ to a superconductor at $\nu=0.686336$.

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

- **Phase separation beyond two sublattices:** Domain states beat the uniform superconductor at every size, with a gain that increases with $L$.
- **Domain-wall cost:** A stripe carries two straight walls of length $L$, giving excess free energy $2\sigma/L$ per site. At $\nu=0.60$, $L\,\Delta f$ spans $0.0918\text{–}0.0936$ across $L=8\text{–}24$ ($\sigma \approx 0.046$); $\nu=0.56$ stripes give $0.0921\text{–}0.0941$ across $L=16\text{–}32$.
- **Droplet vs. stripe geometry:** At $\nu=0.56$ (superconducting fraction $0.32$), a droplet sits slightly below a stripe ($0.087$ vs. $0.094$ in the same units); at $\nu=0.60$ (fraction $0.54$), the stripe is lower.
- **Seed spread:** Excluding the uniform seed, converged free energies per case span $2\times10^{-4}\text{–}1.5\times10^{-3}$ (one random seed at $L=24$, $\nu=0.56$ stops $0.0049$ above the rest). Each row reports the lowest free energy among the converged seeds available for that case, six for $L\le24$ and four for $L=32$.

## Comparison with the published panels

Because the published panels are raster images without accompanying tables, the spatial comparison is qualitative: a checkerboard region with densities spanning $0.08\text{–}0.92$ per spin adjacent to a nearly uniform superconducting region that confines the pair field. Our converged states reproduce this structure at both fillings.

## Which quantity is the pair map

The Letter calls the lower panels "the SC order parameter" and defines $\Delta=V_{nn}\langle c_{n\downarrow}c_{n\uparrow}\rangle$ only for Fig. 3. [gaps.py](gaps.py) evaluates the candidates from the [zero-temperature comparison](../sublattice/scans/README.md) on domain states. Because [sites.csv](sites.csv) stores the onsite gap and dressed pair amplitude without $F_{ii}$, twelve states (stripe and diamond seeds on $8\times8$, $12\times12$, and $20\times20$ at both fillings) were re-converged directly, reproducing the stored site fields to all six saved digits.

**Reading the figure:** [digitize.py](digitize.py) reads the figure rendered at 600 dpi, calibrating color bars on tick-label centers ($\pm 2$ pixel error). Each filled contour panel uses flat colors—one per level plus one below the lowest—with the bar running from the minimum to the highest level, so counting colors yields the level spacing. **These numbers are calibrated pixel readings from the rendered figure.**

| Bar | Bottom | Top | Colors, left and right panel | Level spacing | Implied maximum |
|---|---:|---:|---:|---:|---:|
| Density | 0.0831 | $0.7817\pm0.0016$ | 6, 6 | 0.1397 | $0.9215\pm0.0020$ |
| Pair | 0.0015 | $0.3624\pm0.0009$ | 9, 7 | 0.0601 | $0.4225\pm0.0011$ |

The implied maximum lies one spacing above the bar top, assuming equally spaced levels from minimum to maximum and that each bar belongs to the adjacent right panel ($\nu=0.60$). **The density panel confirms this rule:** our checkerboard density reaches $0.9193\text{–}0.9221$ ($0.9200$ and $0.9214$ for the two $20\times20$ states at $\nu=0.60$) against $0.9215$ implied, even though the printed bar ends at $0.78$.

Colors on the right panels sit within $0.009$ (density) and $0.0034$ (pair) of equally spaced bar positions. Because the left pair panel uses more contour levels and omits a separate bar, numerical extraction applies only to the right ($\nu=0.60$) panel.

| Candidate | Largest value, twelve domain states | At $\nu=0.60$, $L=20$: stripe, diamond | Published |
|---|---:|---:|---:|
| Density | 0.9193–0.9221 | 0.9214, 0.9200 | $0.9215\pm0.0020$ |
| Anomalous density $\lvert F_{ii}\rvert$ of the Gaussian factor | 0.4157–0.4280 | 0.4157, 0.4280 | $0.4225\pm0.0011$ |
| Pair amplitude $\lvert\langle c_{i\downarrow}c_{i\uparrow}\rangle\rvert$ with the polaron factor | 0.2745–0.2806 | 0.2745, 0.2806 | $0.4225\pm0.0011$ |
| Onsite gap $\lvert V_{ii}F_{ii}\rvert$ | 2.0646–2.1284 | 2.0646, 2.1284 | $0.4225\pm0.0011$ |
| Smallest quasiparticle energy (one number per state) | 1.7234–1.8475 | 1.8104, 1.7360 | |

- **Bare anomalous density $F_{ii}$ matches the range:** Its maximum sits on the domain wall and brackets the published reading between stripe ($0.4157$, offset $0.007$) and diamond ($0.4280$, offset $0.006$)—five to six times the reading error. Because the published domain shape differs from both seeds, this agreement holds across our shape spread.
- **Dressed pair amplitude and gap are excluded directly:** The top color covers $38\%$ of the right panel, so the plotted observable exceeds $0.3624$ over $38\%$ of the lattice. The dressed pair amplitude peaks at $0.2806$ (reduced from $F_{ii}$ by the polaron factor $e^{-2a_i}$, $1/1.514$ to $1/1.527$ at the maximum), while the onsite gap is five times too large.
- **Stored-state consistency:** Across the twelve directly recomputed states, $\lvert V_{ii}\rvert = \mathrm{gap}/F_{ii}$ spans $4.967\text{–}4.974$. Dividing stored gaps by the median ratio gives estimated $F_{ii}$ maxima of $0.4152\text{–}0.4281$ across all ten $20\times20$ domain states ([estimates.csv](estimates.csv)), matching the four directly computed values within $0.0005$ (random seeds at $\nu=0.60$ give $0.4213$, $0.4213$, and $0.4245$). Between $34\%$ and $40\%$ of sites in the five $\nu=0.60$ states exceed $0.3624$, matching the $38\%$ published area.
- **Uniform reference:** On $12\times12$, the uniform superconductor has $F_{ii}=0.4106$ ($\nu=0.56$) and $0.4041$ ($\nu=0.60$), below the published maximum.

Future runs should save $F_{ii}$ (`anomalous` from `sublattice.observables`) per site and the smallest quasiparticle energy per state, as existing CSV tables omit both quantities.

## Cost

Wall time per iteration on a 16-core CPU node and iteration counts to convergence:

| $L$ | Seconds per step | Steps |
|---:|---:|---:|
| 8 | 0.0025 | 512–10521 |
| 12 | 0.013 | 512–15762 |
| 16 | 0.054 | 512–13371 |
| 20 | 0.134 | 512–14534 |
| 24 | 0.34 | 512–15575 |
| 32 | 1.59 | 534–8231 |

Each step performs a dense $2L^2\times2L^2$ diagonalization; uniform seeds converge in ~500 steps while random seeds require up to 16000 steps (~6 hours at $L=32$).

## Limits

- The $L=32$ archive includes four initial states at $\nu=0.56$. It omits random seeds 1 and 2 at that filling and all runs at $\nu=0.60$.
- **Small lattices:** On $4\times4$ at $\nu=0.56$, a random seed failed to converge within 40000 steps and is reported and omitted by the script.
- **Fixed-point scope:** Damped fixed-point iteration locates locally stable stationary states; exhaustive enumeration of stationary points and ranking shapes separated by less than the seed spread lie outside this method.
- **Pair-map estimates:** $F_{ii}$ was computed directly for stripe and diamond seeds up to $20\times20$ and estimated from the stored gap ratio for random seeds (which give the lowest energy in four cases). The published contour-level rule is inferred from the density panel geometry.
- **Parameter scope:** Covers one coupling–temperature point $(g,T)=(5, 0.2)$ at two fillings ($\nu=0.56, 0.60$); the $10\times10$ zero-temperature panels of [1707.05902](https://arxiv.org/abs/1707.05902) Figs. 12–13 are evaluated separately in [sublattice/scans](../sublattice/scans/README.md).

## Reproduction

From the `gaussianx` root with the `benchmarks` extra:

~~~sh
export PYTHONPATH=src JAX_PLATFORMS=cpu
python -B -m benchmarks.domains.snapshots --sizes 20
python -B -m benchmarks.domains.figure
python -B -m benchmarks.domains.gaps
python -B -m benchmarks.domains.gaps --sizes 20 --fillings 0.56 --kinds stripe diamond
python -B -m benchmarks.domains.gaps --sizes 20 --fillings 0.6 --kinds stripe diamond
pdftoppm -r 600 -png fig0.pdf fig0 && python -B -m benchmarks.domains.digitize fig0-1.png
~~~

`gaps` updates matching rows in [gaps.csv](gaps.csv) and rewrites [estimates.csv](estimates.csv) from it and [fig1b_bars.csv](fig1b_bars.csv), so run `digitize` first whenever the bars change. On an Apple M1 Ultra, the first `gaps` call took 64 s and each $20\times20$ call took 4.5 minutes (9.5 CPU-minutes). `fig0.pdf` comes from the arXiv source of the Letter, and `digitize` requires the `digitize` extra.

Omitting `--sizes` runs every lattice in sequence. The stored tables were generated one lattice size per batch job with `--output` and merged in single-run order; an $8\times8$ rerun on a separate machine reproduced the stored site fields to all six kept digits.
