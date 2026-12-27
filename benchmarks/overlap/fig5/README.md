# Fig. 5 at $N=50$: vacuum injection

Point-by-point comparison of $N=50$ squeezed LLP vacuum-injection spectra against the digitized curves of [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) (Fig. 5, p. 14, Sec. III B; $t_0=1$, $\omega_0=0.5$).

**Main results:**
- **Baseline damped window ($T=40$, $\eta=0.15$):** Three of four tallest-bin frequencies fall inside the digitization allowances, while all four peak heights and widths diverge from the print; strong-coupling SSH (SR) carries `0.1466` negative spectral weight.
- **[Undamped long window](#an-undamped-long-window) ($T=100$, $\eta=0$):** These settings are inferred from the printed widths of the narrow peaks; the paper does not state them. At $T=100$ each of the 14 printed features has a computed local maximum inside its frequency allowance, and the narrow-peak FWHM scale agrees (`0.055`–`0.074` vs. `0.059`–`0.075`, which is the quantity the window was chosen from). For the rectangular window 7 of the 14 position matches are automatic (see below). Printed peak heights and broad SR widths remain unexplained.

**Quick start:** `python -B -m benchmarks.overlap.fig5.compare` (see [Reproduce](#reproduce) for environment flags).

[Comparison PDF](comparison.pdf) · [Derived CSV](comparison.csv) · [Script](compare.py) · [Transform and controls](../SPECTRUM.md)

| Fig. 5 series | $g$, $k$ | Printed $\omega$ | gaussianx bin | Bin − printed | Printed FWHM | gaussianx FWHM |
|---|---|---:|---:|---:|---:|---:|
| HB · Holstein | 0.5, 0 | −2.1684 ± .012 | −2.1667 | +.0016 | .059 ± .016 | .305 |
| HR · Holstein | 1, 0 | −2.7470 ± .015 | −2.7516 | −.0046 | .061 ± .019 | .356 |
| SB · SSH | 0.5, 0 | −2.2897 ± .012 | −2.3010 | −.0112 | .075 ± .016 | .303 |
| SR · SSH | 1, 0.88 | −2.8207 ± .025 | −2.8475 | −.0267 | .260 ± .045 | .330 |

Frequencies and widths are in $t_0$, heights in $1/t_0$, with $t_0=1$ and $\omega_0=0.5$; $k=0.88$ radians is evaluated directly as a continuous LLP momentum parameter, and both $g$ and $k$ change for SSH. Each column of `comparison.pdf` pairs the digitization (top) with the signed calculation (bottom) on aligned frequency axes with **individual linear ordinate scales**, extending left of $[-4,0]$ to display the SSH trough.

## What was read

[Digitized strokes](digitized.csv) and [peak readings](peaks.csv) are extracted independently from the embedded rasters of [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) Fig. 5 (B/R denote blue solid and red dashed). The 210 hand-read knots retain pixel coordinates and literal plotted values using tick calibrations (pixels right/down) $(x,y)=(489.3+107.5\omega,363.333-13.95A)$ for (a) and $(484.1+103.2\omega,337.333-15.55A)$ for (b).

- **Stroke extraction & allowances:** Only same-segment continuous (C) and dash (D) edges are drawn; mixed links (M) and edges touching the unresolved frame are omitted, and `hue2=0` flags weak or missing local color. Omitted gaps represent occluded or ambiguous pixels. Error bars and CSV allowances measure geometric reading uncertainty from stroke thickness, dashing, and local ambiguity (extra digits preserve pixel geometry). All comparisons use raw spectra with zero shifting, fitting, rescaling, extrapolation, or positivity correction.
- **Peak matching & FWHM:** The table compares the **tallest** visible printed feature to the largest computed bin (which can sit above the lowest-energy excitation; e.g., SR's first visible hump at −3.436 ± .055 lies below its maximum, while the first computed local maximum in $[-4,0]$ sits at −3.519). Each FWHM uses the nearest linearly interpolated crossings at half the peak height above zero, and blank reference widths are unresolved.
- **Peak heights:** Printed heights for HB, HR, SB, SR are 24.36 ± .16, 10.31 ± .32, 20.38 ± .15, and 2.11 ± .17 versus 1.754, .795, 1.655, and .596; trapezoidal integration of the HB stroke over about [−2.24, −2.11] gives roughly 1.45, reflecting plotted stroke geometry directly.

## What was calculated

We run the [squeezed LLP injection driver](../spectrum.py), starting from the phonon vacuum with one electron added at momentum $k$. From its complex return amplitude $C(t)$, Eqs. (66)–(68) define the finite-window estimate

$$
A(\omega)=\frac{1}{\pi}\mathrm{Re}\thinspace\int_0^T e^{(i\omega-\eta)t} C(t)\thinspace dt .
$$

Because Fig. 5 omits the damping, time cutoff, sampling interval, window, and any extra plot normalization, we fix baseline parameters $T=40$, $\eta=0.15$, sample spacing .02, and 32768 FFT bins. Zero-padding interpolates onto spacing .00959 (finer than the physical resolution set by $T$ and $\eta$), placing SB just inside and SR just outside its reading allowance by less than one bin. Halving the RK4 step from .005 to .0025 changes $A$ by at most $1.08\times10^{-6}$ on $|\omega|\le8$, confirming time-integration convergence of the projected trajectories.

- **Window dependence.** Under exponential damping $\eta=.15$, an isolated infinite-duration line acquires a regulator-set FWHM of $2\eta=.30$. The $\eta=.10$ control gives widths .204, .211, .204, and .242 and shifts SR's maximum by one bin to −2.8379; the baseline window is not tuned to the paper data. The long window of the next section is: its length is inferred from the printed widths. In `comparison.csv`, `lower_eta_A` and `shorter_A` report maximum absolute changes on $|\omega|\le8$ for $\eta=.10$ and $T=30$ separately.
- **Positivity.** Discrete orthogonality and $C(0)=1$ guarantee unit signed FFT area automatically, while the exact vacuum-addition measure must also be nonnegative. Computed negative mass $\Delta\omega\sum\max(-A,0)$ is zero for both Holstein runs, $1.29\times10^{-8}$ for SB, and .1466 for SR (reaching −.377 near −4.19 and −.181 inside $[-4,0]$, where the printed plot clips at zero).
  Under the undamped triangular window $1-t/T$ (where every exact spectral line yields a nonnegative squared Fourier sum), **all four** projected estimates still take negative minima, confirming that projected Gaussian evolution violates spectral positivity.

## An undamped long window

[Feature by feature](windows.csv) · [Script](windows.py) · [Spectra and Gram-matrix analysis](../GRAM.md)

**Width scale at $T=100$.** The three narrow printed peaks have FWHM $0.059$ to $0.075$, matching the resolution scale of an undamped $T\approx100/t_0$ window (where a single line under a triangular window has FWHM $0.056$ and $2\pi/T=0.063$). Extending the $N=50$ trajectories to $T=100$ with zero damping gives, for every one of the 14 printed features, a computed local maximum inside its frequency reading allowance under both rectangular and triangular windows. The window length and zero damping are therefore inferred from the printed widths and are not stated in the paper. Each printed feature is matched to the nearest computed local maximum (`windows.py`). For the rectangular window this test is weak: `peaks_N50.csv` lists 32–55 local maxima in $[-4,0]$ per panel, spaced by $2\pi/T = 0.063$, so the 7 of 14 features whose reading allowance is at least $0.032$ lie within their allowance of some maximum automatically. The triangular window has 6–25 maxima in $[-4,0]$ per panel (median spacing $0.083$ to $0.12$) and is the more informative test.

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

**Unresolved line shapes (no window fitted).** The three tall peaks have the heights of a rectangular window (ratios 1.08, 1.09, and 1.23 at $T=100$; $T\approx 93$ matches the HR height) alongside the widths of a triangular window. Meanwhile, the printed SR features are three times broader than either window produces, and its lowest feature is half as high, leaving the published window, damping, and normalization unidentified. The two-time Gram spectrum (a distinct observable) places 11 of 14 features and misses three SR positions by $0.08$ to $0.10$.

## Reproduce

Use Python 3.14 with `gaussianx` and its benchmark dependencies installed (`uv pip install -e '.[benchmarks]'` or `uv pip install '.[benchmarks]'`) from the repository checkout root (the benchmark modules live outside the wheel):

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m benchmarks.overlap.fig5.compare
~~~

This enables JAX x64, runs all four cases (~12 minutes on the reference CPU), and writes `comparison.csv` and `comparison.pdf` here. For offline testing from precomputed full-grid outputs:

~~~sh
python -B -m benchmarks.overlap.fig5.compare --from-npz "$RUN_DIR"
~~~

Supply `hol05.npz`, `hol10.npz`, `ssh05.npz`, and `ssh10.npz` (stored locally outside the repository) in table order, each containing the original ascending `omega` and signed `A` vectors. Both paths compare the unmodified spectrum.

For window diagnostics, the full grid encodes the Hermitian time sequence without overlap: the script inverts the discrete transform, removes the known damping and final endpoint half-weight through $T$, and checks that the forward transform recovers every bin within $10^{-12}$. On the reference outputs, reconstructed final overlaps and window diagnostics also agreed with all four original run summaries within $10^{-12}$; offline replay verifies post-processing only and leaves file labeling and time evolution untested.
