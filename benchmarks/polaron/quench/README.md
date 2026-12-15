# Figs. 6–7: phonon maps after injecting one electron

[Maps side by side](maps.pdf) · [colour-bar limits](ranges.csv) · [map statistics](comparison.csv) · [central sites](center.csv) · [evolution](maps.py) · [reading and comparison](compare.py)

**The published sizes, momenta and times are reproduced: 50 sites, $0\le t\,t_0\le100$, all four momenta.** The largest $\langle\delta x_i^2\rangle$ of each of the four variance panels agrees with the printed colour-bar limit within the reading allowance (ratios $0.9975$–$1.0026$). Two properties of the printed figures follow from the comparison and are not stated in the paper:

- **The mean panels show half of $\langle x_i\rangle$ and $\langle p_i\rangle$**, with $x=b+b^\dagger$ as in Figs. 2 and 4 and in the variance panels. The eight printed limits of Fig. 6 are $1.85$–$2.08$ times smaller than ours; the seven that exceed 0.5 in magnitude give $1.98$–$2.08$.
- **Fig. 7(a), labelled $k=0$, shows the $k=0.88$ data of Fig. 7(d).** The two printed panels correlate at $0.989$ and have the same colour limits. At $k=0$ the SSH displacement is odd under reflection, so $\langle x_0\rangle=0$ at all times and the limits are symmetric ($\pm2.245$ here); the printed panel has $|\langle x_0\rangle|/2$ up to $0.12$ and limits $[-0.98,1.07]$, which are half of our $k=0.88$ limits $[-1.98,2.12]$. Panels (b) and (c) do show $k=0$.

[Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. III B, Figs. 6–7. $t_0=g=1$, $\omega_0=0.5$; Holstein at $k=0,\pi/2$ and SSH at $k=0,0.88$. The captions give no system size; the axes span sites $-25$ to $25$.

## What is evolved

One bare electron of momentum $k$ is added to the phonon vacuum. In the [LLP frame](../README.md) the phonons start at $\Delta_R=0$, $\Gamma_b=I$ and follow the projected real-time equations (E29) for a general pure Gaussian state. `driver.RealTime` integrates with RK4. At each stored time `polaron.cloud` rotates the momentum-mode moments to sites relative to the electron (Eqs. 63–65): $\langle x_i\rangle$, $\langle p_i\rangle$ and the diagonal $\langle\delta x_i^2\rangle$, vacuum value 1.

Controls run before every evolution: zero coupling stays in the vacuum to $10^{-12}$, and the atomic limit $t_0=0$ follows $x_0=-(2g/\omega_0)(1-\cos\omega_0t)$, $p_0=-(2g/\omega_0)\sin\omega_0t$ at unit variance within $1.8\times10^{-11}$.

## Convergence

Samples every $0.05/t_0$ (2001 per run), RK4 steps $0.005$ and $0.0025$.

| Case | Energy drift | Purity defect | Least covariance eigenvalue | Change of any limit, halved step |
|---|---:|---:|---:|---:|
| Holstein $k=0$ | $2.0\times10^{-11}$ | $3.2\times10^{-11}$ | 0.297 | $3.6\times10^{-9}$ |
| Holstein $k=\pi/2$ | $8.1\times10^{-12}$ | $1.8\times10^{-11}$ | 0.122 | $5.0\times10^{-10}$ |
| SSH $k=0$ | $7.1\times10^{-9}$ | $2.9\times10^{-9}$ | 0.063 | $3.1\times10^{-7}$ |
| SSH $k=0.88$ | $4.5\times10^{-8}$ | $8.0\times10^{-9}$ | 0.055 | $4.2\times10^{-6}$ |

Drift and the entrywise defect $|\Gamma_b\sigma\Gamma_b-\sigma|$ are maxima over the run at the finer step. **Sample finely before quoting an extreme.** The variance peaks last about one time unit: sampling every $0.25$ gave $12.31$ for the SSH $k=0$ maximum instead of $12.83$, which looked like a 4% disagreement with the paper.

The first variance maximum depends on the ring size even at $t\approx5$: at $k=0$ SSH it is $12.71$, $13.82$, $12.85$, $12.81$ for 12, 16, 24, 32 sites (sampled every $0.125$) and $12.83$ for 50. The translation factor $\langle e^{iQ_b}\rangle$ couples all momenta, so there is no light cone in the LLP frame.

## Colour-bar limits

MATLAB scales the colours to the smallest and largest plotted value, so the two ends of each bar are numbers. Each bar was calibrated from its tick marks; a tick or a bar end is read within 1.5 pixels, which gives the allowance below.

| Panel | Quantity | Printed limits | Allowance | Calculated limits | Ratio (min, max) |
|---|---|---|---:|---|---|
| 6(a) | $x$, $k=0$ | $-1.878$, $0.206$ | 0.013 | $-3.756$, $0.382$ | 2.000, 1.85 |
| 6(b) | $p$, $k=0$ | $-0.670$, $0.705$ | 0.009 | $-1.373$, $1.394$ | 2.05, 1.98 |
| 6(c) | $\delta x^2$, $k=0$ | $0.819$, $2.986$ | 0.014 | $0.793$, $2.978$ | 0.968, 0.997 |
| 6(d) | $x$, $k=\pi/2$ | $-3.609$, $0.923$ | 0.029 | $-7.249$, $1.839$ | 2.008, 1.993 |
| 6(e) | $p$, $k=\pi/2$ | $-1.599$, $1.627$ | 0.021 | $-3.326$, $3.249$ | 2.08, 1.997 |
| 6(f) | $\delta x^2$, $k=\pi/2$ | $0.490$, $4.584$ | 0.026 | $0.457$, $4.587$ | 0.933, 1.0005 |
| 7(a) | $x$, labelled $k=0$ | $-0.983$, $1.066$ | 0.013 | $-2.245$, $2.245$ | 2.28, 2.11 |
| 7(b) | $p$, $k=0$ | $-0.544$, $0.557$ | 0.007 | $-1.112$, $1.112$ | 2.05, 1.995 |
| 7(c) | $\delta x^2$, $k=0$ | $0.741$, $12.84$ | 0.074 | $0.685$, $12.83$ | 0.925, 0.9995 |
| 7(d) | $x$, $k=0.88$ | $-0.974$, $1.065$ | 0.013 | $-1.983$, $2.124$ | 2.04, 1.996 |
| 7(e) | $p$, $k=0.88$ | $-0.562$, $0.609$ | 0.007 | $-1.145$, $1.213$ | 2.04, 1.992 |
| 7(f) | $\delta x^2$, $k=0.88$ | $0.714$, $13.29$ | 0.078 | $0.611$, $13.32$ | 0.855, 1.003 |

The printed variance minima are higher than ours by 0.03–0.10, more than the allowance. The minima are narrow in time, and the sampling interval of the printed maps is unknown; a coarser one raises the smallest plotted value. This is not established.

## Whole maps

Every map pixel was assigned the value of the nearest colour on its own bar. The panels are `pcolor` plots: 49 flat cells for 50 sites, the cell between $i$ and $i+1$ showing site $i$, so sites $-25$ to $23$ are visible. Values are medians over each cell and unit time bin; ours are means over the same bins.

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

Scale is the least-squares slope of the printed map on ours after removing both means. It is below $1$ (below $0.5$ for the means) because JPEG compression and resampling smooth the narrow features: a slope is biased low by any misregistration, the limits of the bars are not. **The maps are a pattern comparison; the factor one half rests on the bar limits.** The central-site oscillation has the same timing: in 6(c) the printed maxima of site 0 after the first fall in the unit bins centred at $t=17.5, 28.5, 39.5, 51.5, 62.5$ and ours at $17.5, 27.5, 39.5, 51.5, 62.5$. The first maximum is a broad double peak.

## Limits

- This is the projected Gaussian evolution, as in the paper, not exact dynamics. The [two-time analysis](../../overlap/GRAM.md) shows how far it is from a unitary group on these states.
- The printed rasters are 370 by 300 pixels per panel: 2.5 pixels per time unit and 4.8 per site. No published array was available.
- Sizes other than 50 were run only to $t=8$ for the SSH $k=0$ case.

## Reproduce

Extract the embedded panels of the [arXiv source](https://arxiv.org/e-print/1707.05902v1) into a directory of their own, then run from the repository root:

```sh
pdfimages -png RGtH1D.pdf "$img/RGtH1D"; pdfimages -png RGtS1D.pdf "$img/RGtS1D"
python -B -m benchmarks.polaron.quench.maps --output "$run" --spacing 0.05   # four cases, two steps
python -B -m benchmarks.polaron.quench.compare --source "$img" --maps "$run" --write
```

One case takes about 5 minutes at the coarser and 9 at the finer step on four cores of a cluster node; `--case fig7_k0 --n 16 --duration 8 --spacing 0.125 --steps 0.005` runs one case at another size. The archives hold every sampled profile and are not stored here.
