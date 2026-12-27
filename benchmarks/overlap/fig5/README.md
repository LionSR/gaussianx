# Fig. 5: how the published spectra are defined

Spectra of an electron that is added to the vacuum of the phonons, Fig. 5 of [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), against our calculation ([overview](../../polaron/README.md)).

| Curve | Model | $g$ | $k$ | Line in the figure |
|---|---|---:|---:|---|
| HB | Holstein | 0.5 | 0 | (a), blue |
| HR | Holstein | 1 | 0 | (a), red, dash-dotted |
| SB | SSH | 0.5 | 0 | (b), blue |
| SR | SSH | 1 | 0.88 | (b), red, dash-dotted |

With the overlap $C(t)$ of the state at the time $t$ with the initial state, the paper defines the spectrum $A(\omega) = \pi^{-1} \mathrm{Re} \int_0^\infty e^{i\omega t} C(t) dt$. It does not say how long the evolution lasted or how the integral was damped.

**The published curves are the integral from 0 to $T$ without damping, at the frequencies $2\pi j/T$ of a discrete Fourier transformation, joined by straight lines.** We calculated these lines for all $T$ between 20 and 100 in steps of 0.05 and compared them with 141 points that were read from the figure by hand. Only $T$ is fitted. Table: [`durations.csv`](../../polaron/data/durations.csv).

| Curve | Points | Best $T$ | Distance of the points from the line, in pixels: rms, largest | Best $T$ more than 3 away, and its rms |
|---|---:|---:|---:|---:|
| HB | 22 | 98.40 | 0.58, 0.93 | 92.65, 2.22 |
| HR | 35 | 98.15 | 0.50, 0.99 | 93.50, 1.17 |
| SB | 24 | 90.20 | 0.87, 1.84 | 98.35, 0.90 |
| SR | 60 | 28.95 | 0.49, 1.74 | 38.10, 1.28 |

So the frequencies are 0.064 to 0.070 apart in the first three curves and 0.217 in the last one, and the triangles in the figure have this width on each side of a maximum. A height depends on the distance of a line from the nearest frequency. For SB two values of $T$ fit equally well.

The largest values near the fourteen maxima that are visible in the figure ([`lines.csv`](../../polaron/data/lines.csv)):

| Curve | Maximum | Published $\omega$ | Calculated $\omega$ | Published $A$ | Calculated $A$ |
|---|---:|---:|---:|---:|---:|
| HB | 1 | $-2.168 \pm 0.012$ | $-2.171$ | $24.36 \pm 0.16$ | $25.78$ |
| HB | 2 | $-1.660 \pm 0.020$ | $-1.660$ | $1.03 \pm 0.16$ | $1.17$ |
| HB | 3 | $-1.417 \pm 0.050$ | $-1.405$ | $0.27 \pm 0.15$ | $0.34$ |
| HR | 1 | $-2.747 \pm 0.015$ | $-2.753$ | $10.31 \pm 0.32$ | $11.01$ |
| HR | 2 | $-2.235 \pm 0.018$ | $-2.241$ | $4.43 \pm 0.35$ | $4.64$ |
| HR | 3 | $-1.691 \pm 0.040$ | $-1.664$ | $1.11 \pm 0.32$ | $1.20$ |
| HR | 4 | $-1.138 \pm 0.045$ | $-1.152$ | $0.45 \pm 0.22$ | $0.56$ |
| SB | 1 | $-2.290 \pm 0.012$ | $-2.299$ | $20.38 \pm 0.15$ | $22.37$ |
| SB | 2 | $-1.580 \pm 0.022$ | $-1.602$ | $0.86 \pm 0.16$ | $0.91$ |
| SR | 1 | $-3.436 \pm 0.055$ | $-3.473$ | $0.96 \pm 0.18$ | $1.03$ |
| SR | 2 | $-2.821 \pm 0.025$ | $-2.821$ | $2.11 \pm 0.17$ | $2.32$ |
| SR | 3 | $-2.172 \pm 0.055$ | $-2.170$ | $1.34 \pm 0.25$ | $1.46$ |
| SR | 4 | $-1.522 \pm 0.035$ | $-1.519$ | $0.70 \pm 0.18$ | $0.72$ |
| SR | 5 | $-0.844 \pm 0.065$ | $-0.868$ | $0.32 \pm 0.16$ | $0.36$ |

All positions and ten of the heights agree within the errors of the reading. The maxima HB 1, HR 1, SB 1 and SR 2 are 6 to 10% higher in our calculation. With a factor $e^{-\eta t}$ in the integral, $\eta = 0.0012$ (Holstein) or $0.002$ (SSH), all heights would agree within the errors of the reading, and the root mean squares in the first table would change by at most 0.1 pixels. The paper does not mention such a factor.

## Readings

`digitized.csv` holds 210 points that were read by hand from the two bitmaps, and `peaks.csv` the fourteen maxima. The plotted values follow from the pixels $(x, y)$ by $x = 489.3 + 107.5\omega$ and $y = 363.333 - 13.95A$ in (a), and by $x = 484.1 + 103.2\omega$ and $y = 337.333 - 15.55A$ in (b). Points on the frame have `frame = 1` and are not used. `windows.csv` belongs to an earlier comparison with other windows. The [guide for contributions](../../contributions/README.md) uses it as an example.
