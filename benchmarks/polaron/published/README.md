# Figs. 1–4 point by point

The published curves of Figs. 1–4 of [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) against our calculation for 50 sites ([overview](../README.md)). The figures are bitmaps of about $560 \times 420$ pixels. [`digitize_1707_05902.py`](../digitize_1707_05902.py) finds the axes from the ticks and separates the curves by their colors.

- **Figs. 1(a, b) and 3(a, b):** the middle of the stroke halfway between two momenta $2\pi j/50$, where no marker covers it. The calculated values are joined by straight lines as in the figure.
- **Fig. 1(c, d):** the middle of the stroke at the multiples of 0.05 of $g$. The published lines have their corners at the multiples of 0.1, so our values for these couplings are joined by straight lines too.
- **Figs. 2(a, b) and 4(a, b):** the corners at the sites $-8$ to $8$ of a line that is fitted to all pixels of one color.

A stroke is read with an error of 1.5 pixels and a fitted corner with 2 pixels. A point counts as "within" if its distance from our curve is not larger than this error plus the slope of the curve times one pixel in the horizontal direction. All points are in [`published_curves.csv`](../data/published_curves.csv), and the table is [`agreement.csv`](../data/agreement.csv).

| Figure | Curve | Points | Within | Largest distance | Root mean square | Error of a value |
|---|---|---:|---:|---:|---:|---:|
| 1(a), $E_k$ | $g = 0.5$, 1, 1.5, 2 | 96 | 96 | 0.030 | 0.012 | 0.036 |
| 1(b), $Z_k$ | $g = 0.5$, 1 | 48 | 48 | 0.005 | 0.002 | 0.004 |
| 1(c), $E_0$ | | 36 | 36 | 0.017 | 0.008 | 0.025 |
| 1(d), $Z_0$ | | 25 | 24 | 0.011 | 0.005 | 0.004 |
| 2(a) | $\langle x_i \rangle$, $\langle p_i \rangle$ | 31 | 31 | 0.029 | 0.007 | 0.013 |
| 2(b) | $\langle x_i \rangle$, $\langle p_i \rangle$ | 30 | 30 | 0.046 | 0.015 | 0.021 |
| 3(a), $E_k$ | $g = 0.5$, 1, 1.5 | 72 | 72 | 0.025 | 0.015 | 0.042 |
| 3(a), $E_k$ | $g = 2$ | 16 | 13 | 0.088 | 0.033 | 0.042 |
| 3(b), $Z_k$ | $g = 0.5$, 1, 1.5 | 70 | 70 | 0.004 | 0.001 | 0.004 |
| 3(b), $Z_k$ | $g = 2$ | 24 | 6 | 0.057 | 0.019 | 0.004 |
| 4(a) | $\langle x_i \rangle$, $\langle p_i \rangle$ | 19 | 19 | 0.020 | 0.006 | 0.008 |
| 4(b) | $\langle x_i \rangle$, $\langle p_i \rangle$ | 31 | 31 | 0.046 | 0.010 | 0.010 |

**Fig. 3, $g = 2$.** Two minima of the energy compete. One has a strongly squeezed and hardly displaced cloud and is the lowest for $k \le 1.88$. The other one has a displaced cloud, is the lowest from $k = 2.01$ on and exists down to $k = 1.57$. The published points between $k = 1.57$ and $1.95$ belong to the second one:

| $k$ | Published $E$ | Lowest state | Second minimum | Published $Z$ | Lowest state | Second minimum |
|---:|---:|---:|---:|---:|---:|---:|
| 1.319 | $-8.964$ | $-8.965$ | | 0.118 | 0.105 | |
| 1.445 | $-8.824$ | $-8.838$ | | 0.102 | 0.106 | |
| 1.571 | $-8.613$ | $-8.677$ | $-8.624$ | 0.075 | 0.106 | 0.082 |
| 1.696 | $-8.403$ | $-8.491$ | $-8.401$ | 0.060 | 0.106 | 0.051 |
| 1.822 | $-8.221$ | $-8.285$ | $-8.239$ | 0.048 | 0.106 | 0.042 |
| 1.948 | $-8.081$ | $-8.090$ | $-8.082$ | 0.042 | 0.068 | 0.034 |
| 2.073 | hidden | $-7.929$ | | 0.034 | 0.028 | |

The values between two momenta of the ring are read from the lines, as everywhere on this page. At $k = 1.571$ the line of the second minimum starts from the lowest state at $k = 1.508$, where this minimum no longer exists. If the second minimum is used where it exists, all 16 energies agree. The published residues are larger than ours by 0.011 to 0.015 for $k < 1.4$ and by 0.003 to 0.009 for $k > 1.6$, where the error of the reading is 0.004. We do not know the reason. For $g \le 1.5$ there is no such difference.

The curves for $g = 1.5$ and $2$ in Fig. 1(b) lie less than one pixel above zero, and the legend covers the curve for $g = 2$ in Fig. 3(a) beyond $k = 2$.
