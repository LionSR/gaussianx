# Fig. 5 at $N=50$: vacuum injection

[Comparison PDF](comparison.pdf) · [Derived CSV](comparison.csv) · [Script](compare.py) · [Transform and controls](../SPECTRUM.md)

**Three tallest-bin frequencies fall inside the reading allowances; none of the four peak heights or widths do.** At strong SSH coupling the spectrum also has substantial negative weight. This is a comparison at the published parameters, not a reproduction of the line shapes. With an [undamped window of $T=100$](#an-undamped-long-window) all 14 printed features are found within their frequency allowances and the widths come out at the printed scale for the narrow peaks; heights remain unexplained.

| Fig. 5 series | $g$, $k$ | Printed $\omega$ | gaussianx bin | Bin − printed | Printed FWHM | gaussianx FWHM |
|---|---|---:|---:|---:|---:|---:|
| HB · Holstein | 0.5, 0 | −2.1684 ± .012 | −2.1667 | +.0016 | .059 ± .016 | .305 |
| HR · Holstein | 1, 0 | −2.7470 ± .015 | −2.7516 | −.0046 | .061 ± .019 | .356 |
| SB · SSH | 0.5, 0 | −2.2897 ± .012 | −2.3010 | −.0112 | .075 ± .016 | .303 |
| SR · SSH | 1, 0.88 | −2.8207 ± .025 | −2.8475 | −.0267 | .260 ± .045 | .330 |

Frequencies and widths are in $t_0$, heights in $1/t_0$. Here $t_0=1$, $\omega_0=0.5$; $k=0.88$ is in radians, not multiplied by $\pi$ or rounded to a grid point. Both $g$ and $k$ change for SSH. Each column of the PDF pairs the digitization (top) with the signed calculation (bottom), on aligned frequency axes with **individual linear ordinate scales**. The calculation extends left of the printed interval $[-4,0]$ to show the SSH trough.

## What was read

Tao Shi, Eugene Demler and J. Ignacio Cirac, *Variational Study of Fermionic and Bosonic Systems with Non-Gaussian States: Theory and Applications*, [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Fig. 5 p. 14, Sec. III B. [Digitized strokes](digitized.csv) and [peak readings](peaks.csv) are an independent reading of the embedded rasters, not author arrays. B/R denote blue solid/red dashed. The 210 hand-read knots retain pixel coordinates and literal plotted values. Tick calibrations (pixels right/down) are $(x,y)=(489.3+107.5\omega,363.333-13.95A)$ for (a) and $(484.1+103.2\omega,337.333-15.55A)$ for (b).

Only same-segment continuous (C) and dash (D) edges are drawn. Mixed links (M) and edges touching the unresolved frame are omitted; `hue2=0` flags weak or missing local color. Gaps are unknown, not zeros. The bars and CSV reading allowances reflect stroke thickness, dashes and local ambiguity, not statistical errors, model uncertainty or bounds on hidden structure. Extra digits preserve geometry. No shift, fit, rescaling, extrapolation or positivity correction.

Compare the **tallest** visible feature with the largest computed bin, not necessarily the lowest-energy excitation. For example, SR's first visible hump (−3.436 ± .055) is not its maximum; the first computed local maximum in the printed interval (−3.519) is outside that allowance. FWHM uses the nearest linearly interpolated crossings of half the peak height above zero, not half-prominence. Blank reference widths are unresolved. Printed heights for HB, HR, SB, SR are 24.36 ± .16, 10.31 ± .32, 20.38 ± .15, 2.11 ± .17, versus 1.754, .795, 1.655, .596. Even the HB stroke over about [−2.24, −2.11] gives roughly 1.45 by trapezoids. This is geometry, not a residue or evidence for a particular normalization factor.

## What was calculated

[Existing squeezed LLP injection](../spectrum.py), starting from the phonon vacuum with the electron added at $k$. With its complex return amplitude $C(t)$, the convention of Eqs. (66)–(68) gives our finite-window estimate

$$
A(\omega)=\frac{1}{\pi}\operatorname{Re}\int_0^T e^{(i\omega-\eta)t} C(t)\,dt .
$$

**Fig. 5 specifies no damping, time limit, sampling, window or extra plot normalization.** Unknown does not mean zero. We use $T=40$, $\eta=0.15$, sample spacing .02 and 32768 FFT bins. Padding gives spacing .00959, not physical resolution; SB is just inside and SR just outside the reading allowance by less than a bin. RK4 step refinement .005 to .0025 changed $A$ by at most $1.08\times10^{-6}$ across these runs on $|\omega|\le8$; this does not bound variational error.

* **Window dependence.** An isolated infinite-duration line with exponential damping has FWHM $2\eta=.30$, not a measured lifetime. The existing $\eta=.10$ control gives widths .204, .211, .204, .242 and moves SR's maximum one bin to −2.8379. No window is selected from the paper data. The CSV's `lower_eta_A` and `shorter_A` are maximum absolute changes on $|\omega|\le8$ for that damping and for $T=30$ separately.
* **Positivity.** The exact vacuum addition measure is nonnegative with unit total mass. The full FFT signed area is one by discrete orthogonality and $C(0)=1$, not a test of that theorem. The negative mass $\Delta\omega\sum\max(-A,0)$ is zero for both Holstein runs, $1.29\times10^{-8}$ for SB and .1466 for SR. SR reaches −.377 near −4.19 and −.181 even inside the printed frequency interval; the paper does not resolve sub-axis signs. A sharp cutoff can give negative sidelobes. With the triangular window $1-t/T$ at zero damping each exact line gives a nonnegative squared Fourier sum, yet **all four** projected estimates have negative minima. The projected evolution need not preserve this property.

## An undamped long window

[Feature by feature](windows.csv) · [script](windows.py) · [spectra and Gram-matrix analysis](../GRAM.md)

**The printed widths are the resolution of an undamped window of $T\approx100/t_0$, not of $T=40$ with $\eta=0.15$.** The three narrow printed peaks have FWHM $0.059$–$0.075$; a single line under a triangular window of $T=100$ has $0.056$, and $2\pi/T=0.063$. With the $N=50$ trajectories extended to $T=100$ and no damping, every one of the 14 printed features has a computed maximum of the published injection definition inside its reading allowance in frequency, for the rectangular and for the triangular window alike.

| Feature | Printed $\omega$ | Computed, triangular | Printed height | Rectangular | Triangular | Printed FWHM | Rectangular | Triangular |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HB 1 | $-2.168$ | $-2.171$ | 24.4 | 26.2 | 13.1 | 0.059 | 0.038 | 0.056 |
| HR 1 | $-2.747$ | $-2.754$ | 10.3 | 11.2 | 5.6 | 0.061 | 0.038 | 0.055 |
| HR 2 | $-2.235$ | $-2.226$ | 4.4 | 5.7 | 3.7 | 0.064 | 0.052 | 0.074 |
| SB 1 | $-2.290$ | $-2.301$ | 20.4 | 25.0 | 12.5 | 0.075 | 0.038 | 0.055 |
| SR 1 | $-3.436$ | $-3.480$ | 0.96 | 2.7 | 2.0 | 0.33 | | 0.09 |
| SR 2 | $-2.821$ | $-2.807$ | 2.1 | 3.2 | 2.4 | 0.26 | 0.08 | 0.13 |
| SR 3 | $-2.172$ | $-2.207$ | 1.3 | 1.3 | 1.0 | 0.26 | | |
| SR 4 | $-1.522$ | $-1.536$ | 0.70 | 0.83 | 0.66 | 0.25 | | |
| SR 5 | $-0.844$ | $-0.869$ | 0.32 | 0.42 | 0.38 | | | |

**The heights and widths are still not reproduced, and no window is fitted.** The three tall peaks have the height of a rectangular window (ratios 1.08, 1.09, 1.23 at $T=100$; a window near $T=93$ would give the HR height) but the width of a triangular one. The SR features are printed three times broader than either window gives, and its lowest feature half as high. The window, the damping and the normalization of the printed curves remain unidentified. The two-time Gram spectrum, a different observable, places 11 of 14 features and misses three SR positions by $0.08$–$0.10$.

## Reproduce

Use Python 3.14 with gaussianx and its benchmark dependencies installed (e.g. `uv pip install -e '.[benchmarks]'` or `uv pip install '.[benchmarks]'`). Run from the gaussianx checkout root in either case: the benchmark modules are not part of the wheel.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m benchmarks.overlap.fig5.compare
~~~

The module enables JAX x64, runs all four cases (about 12 minutes on the reference CPU) and writes the CSV and PDF here. **Testing only**, to regenerate them from prior full-grid outputs without running trajectories:

~~~sh
python -B -m benchmarks.overlap.fig5.compare --from-npz "$RUN_DIR"
~~~

Supply `hol05.npz`, `hol10.npz`, `ssh05.npz`, `ssh10.npz` in table order, each with the original ascending `omega` and signed `A` vectors. These files are not distributed. Both paths use the unmodified spectrum for the comparison. For window diagnostics only, the full grid encodes the Hermitian time sequence without overlap. The script inverts the discrete transform, undoes the known damping and last endpoint half-weight through $T$ only, and checks that the original transform recovers every bin within $10^{-12}$. For the supplied results, the reconstructed final overlaps and window diagnostics also agreed with the four original run summaries within $10^{-12}$. Replay alone cannot verify file labels or retest time evolution.
