# Figs. 6–7: phonon maps after injecting one electron

[Maps side by side](maps.pdf) · [color-bar limits](ranges.csv) · [map statistics](comparison.csv) · [central sites](center.csv) · [evolution](maps.py) · [reading and comparison](compare.py)

- **Target:** Real-time phonon-cloud evolution after injecting one bare electron into 50-site 1D Holstein ($k = 0, \pi/2$) and Su–Schrieffer–Heeger (SSH, $k = 0, 0.88$) chains over $0 \le t\,t_0 \le 100$ at $t_0 = g = 1$, $\omega_0 = 0.5$, reproducing [Shi, Demler & Cirac, `arXiv:1707.05902v1`](https://arxiv.org/abs/1707.05902v1), Sec. III B, Figs. 6–7. (The published captions omit the system size; the figure axes span sites $-25$ to $25$.)
- **Main result:** The peak variance $\langle\delta x_i^2\rangle$ in all four variance panels matches the printed color-bar limit within the pixel-reading allowance (ratios $0.9975$–$1.0026$).
- **Two unstated properties of the published figures:**
  - **Mean panels plot half of $\langle x_i\rangle$ and $\langle p_i\rangle$**, using $x = b + b^\dagger$ as in Figs. 2 and 4 and the variance panels. All eight printed limits of Fig. 6 are $1.85$–$2.08$ times smaller than our calculated values; the seven limits exceeding $0.5$ in magnitude give ratios $1.98$–$2.08$.
  - **Fig. 7(a), labeled $k = 0$, plots the $k = 0.88$ data from Fig. 7(d).** The two printed panels correlate at $0.989$ and share the same color limits. At $k = 0$, reflection oddness of the SSH displacement forces $\langle x_0\rangle = 0$ at all times and symmetric limits ($\pm 2.245$ here); the printed panel reaches $|\langle x_0\rangle|/2 \le 0.12$ with limits $[-0.98, 1.07]$, half of our $k = 0.88$ limits $[-1.98, 2.12]$. Panels 7(b) and 7(c) correspond to $k = 0$.
- **Run:** Extract the embedded panels from the [arXiv source](https://arxiv.org/e-print/1707.05902v1) into `"$img"`, then run from the repository root:

```sh
pdfimages -png RGtH1D.pdf "$img/RGtH1D"; pdfimages -png RGtS1D.pdf "$img/RGtS1D"
python -B -m benchmarks.polaron.quench.maps --output "$run" --spacing 0.05   # four cases, two steps
python -B -m benchmarks.polaron.quench.compare --source "$img" --maps "$run" --write
```

## What is evolved

One bare electron of momentum $k$ is injected into the phonon vacuum. In the [LLP frame](../README.md), the phonons start at $\Delta_R = 0$ and $\Gamma_b = I$ and evolve under the projected real-time equations (E29) for a general pure Gaussian state, integrated by RK4 in `driver.RealTime`.

At each stored time, `polaron.cloud` transforms the momentum-mode moments to sites relative to the electron (Eqs. 63–65), computing $\langle x_i\rangle$, $\langle p_i\rangle$, and the diagonal variance $\langle\delta x_i^2\rangle$ (which equals $1$ in the vacuum).

Control checks run before every evolution: zero coupling remains in the vacuum to $10^{-12}$, and the atomic limit $t_0 = 0$ tracks $x_0 = -(2g/\omega_0)(1 - \cos\omega_0 t)$ and $p_0 = -(2g/\omega_0)\sin\omega_0 t$ at unit variance within $1.8\times 10^{-11}$.

## Convergence

Each trajectory is sampled every $0.05/t_0$ ($2001$ snapshots per run) and integrated with RK4 time steps $0.005$ and $0.0025$.

| Case | Energy drift | Purity defect | Least covariance eigenvalue | Change of any limit, halved step |
|---|---:|---:|---:|---:|
| Holstein $k=0$ | $2.0\times10^{-11}$ | $3.2\times10^{-11}$ | 0.297 | $3.6\times10^{-9}$ |
| Holstein $k=\pi/2$ | $8.1\times10^{-12}$ | $1.8\times10^{-11}$ | 0.122 | $5.0\times10^{-10}$ |
| SSH $k=0$ | $7.1\times10^{-9}$ | $2.9\times10^{-9}$ | 0.063 | $3.1\times10^{-7}$ |
| SSH $k=0.88$ | $4.5\times10^{-8}$ | $8.0\times10^{-9}$ | 0.055 | $4.2\times10^{-6}$ |

Energy drift and the entrywise purity defect $|\Gamma_b\sigma\Gamma_b - \sigma|$ are maxima over the run at the finer step. **Fine sampling is required to resolve peak extrema.** Each variance peak lasts about one time unit; sampling every $0.25$ yields $12.31$ for the SSH $k = 0$ maximum compared to the resolved value $12.83$, creating an artificial $4\%$ discrepancy relative to the paper.

The first variance maximum depends on ring size even at $t \approx 5$: for SSH $k = 0$, it equals $12.71$, $13.82$, $12.85$, and $12.81$ on $12$, $16$, $24$, and $32$ sites (sampled every $0.125$) and $12.83$ on $50$ sites. Because the translation factor $\langle e^{iQ_b}\rangle$ couples all phonon momenta, the LLP frame has no strict light cone.

## Color-bar limits

MATLAB maps colors linearly to the minimum and maximum plotted values, so the two ends of each color bar record quantitative extrema. Each bar is calibrated from its tick marks with a reading uncertainty of $1.5$ pixels for any tick or bar end, giving the allowance column below.

| Panel | Quantity | Printed limits | Allowance | Calculated limits | Ratio (min, max) |
|---|---|---|---:|---|---|
| 6(a) | $x$, $k=0$ | $-1.878$, $0.206$ | 0.013 | $-3.756$, $0.382$ | 2.000, 1.85 |
| 6(b) | $p$, $k=0$ | $-0.670$, $0.705$ | 0.009 | $-1.373$, $1.394$ | 2.05, 1.98 |
| 6(c) | $\delta x^2$, $k=0$ | $0.819$, $2.986$ | 0.014 | $0.793$, $2.978$ | 0.968, 0.997 |
| 6(d) | $x$, $k=\pi/2$ | $-3.609$, $0.923$ | 0.029 | $-7.249$, $1.839$ | 2.008, 1.993 |
| 6(e) | $p$, $k=\pi/2$ | $-1.599$, $1.627$ | 0.021 | $-3.326$, $3.249$ | 2.08, 1.997 |
| 6(f) | $\delta x^2$, $k=\pi/2$ | $0.490$, $4.584$ | 0.026 | $0.457$, $4.587$ | 0.933, 1.0005 |
| 7(a) | $x$, labeled $k=0$ | $-0.983$, $1.066$ | 0.013 | $-2.245$, $2.245$ | 2.28, 2.11 |
| 7(b) | $p$, $k=0$ | $-0.544$, $0.557$ | 0.007 | $-1.112$, $1.112$ | 2.05, 1.995 |
| 7(c) | $\delta x^2$, $k=0$ | $0.741$, $12.84$ | 0.074 | $0.685$, $12.83$ | 0.925, 0.9995 |
| 7(d) | $x$, $k=0.88$ | $-0.974$, $1.065$ | 0.013 | $-1.983$, $2.124$ | 2.04, 1.996 |
| 7(e) | $p$, $k=0.88$ | $-0.562$, $0.609$ | 0.007 | $-1.145$, $1.213$ | 2.04, 1.992 |
| 7(f) | $\delta x^2$, $k=0.88$ | $0.714$, $13.29$ | 0.078 | $0.611$, $13.32$ | 0.855, 1.003 |

The printed variance minima exceed our calculated minima by $0.03$–$0.10$, beyond the pixel-reading allowance. Because these minima are narrow in time and the paper's sampling interval is unspecified, a coarser temporal grid would raise the smallest plotted value, though that cause remains unverified.

## Whole maps

Every map pixel is assigned the value of the nearest color on its own color bar. The panels are `pcolor` plots with $49$ flat cells for $50$ sites, where the cell between $i$ and $i+1$ displays site $i$ (making sites $-25$ to $23$ visible). Printed bin values are medians over each cell and unit time bin, while our values are means over the same bins.

| Panel | Correlation | Scale | Residual / printed range | Correlation with the other SSH momentum |
|---|---:|---:|---:|---:|
| 6(a) | 0.981 | 0.475 | 0.016 | |
| 6(b) | 0.947 | 0.449 | 0.018 | |
| 6(c) | 0.913 | 0.909 | 0.032 | |
| 6(d) | 0.919 | 0.387 | 0.022 | |
| 6(e) | 0.939 | 0.422 | 0.014 | |
| 6(f) | 0.930 | 0.905 | 0.027 | |
| 7(a) | 0.809 | 0.267 | 0.027 | **0.955** |
| 7(b) | 0.955 | 0.418 | 0.014 | 0.068 |
| 7(c) | 0.986 | 0.918 | 0.009 | 0.746 |
| 7(d) | 0.960 | 0.421 | 0.012 | 0.808 |
| 7(e) | 0.899 | 0.402 | 0.020 | 0.151 |
| 7(f) | 0.982 | 0.922 | 0.010 | 0.786 |

The `Scale` column gives the least-squares slope of the printed map regressed on our map after subtracting both means. JPEG compression, resampling, and minor misregistration smooth narrow features and attenuate linear slopes below $1$ (and below $0.5$ for the mean panels), whereas color-bar extrema remain unaffected.

**Accordingly, the pixel maps compare spatial–temporal patterns, while the factor of $1/2$ rests directly on the color-bar limits.** Central-site oscillation timing matches as well: after the broad double-peaked first maximum in Fig. 6(c), subsequent site-$0$ maxima fall in the unit bins centered at $t = 17.5, 28.5, 39.5, 51.5, 62.5$ in the printed map and at $t = 17.5, 27.5, 39.5, 51.5, 62.5$ in our simulation.

## Scope and reproduction notes

- **Variational dynamics:** The simulation integrates the projected Gaussian equations of the paper; the [two-time analysis](../../overlap/GRAM.md) quantifies how far this projected flow departs from exact unitary evolution on these states.
- **Raster resolution:** The printed rasters are $370 \times 300$ pixels per panel ($2.5$ pixels per time unit and $4.8$ pixels per site), since no published numerical arrays accompany the paper.
- **Finite-size checks:** Lattice sizes other than $50$ were evolved only to $t = 8$ for the SSH $k = 0$ case.
- **Runtime and options:** One case takes about $5$ minutes at the coarser step and $9$ minutes at the finer step on four CPU cores. Pass `--case fig7_k0 --n 16 --duration 8 --spacing 0.125 --steps 0.005` to `benchmarks.polaron.quench.maps` to run a single case at another system size. Full trajectory archives hold every sampled profile and are omitted from the repository.
