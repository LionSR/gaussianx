# Figs. 6 and 7: phonons after an electron is added

The maps of Figs. 6 and 7 of [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) against our calculation ([overview](../README.md)).

At the time $t = 0$ one electron with the momentum $k$ is added to the vacuum of the phonons, with $t_0 = g = 1$ and $\omega_0 = 0.5$. The Gaussian state of the phonons then follows the real-time equations of the paper until $t = 100$ on 50 sites. Every row of the figures belongs to one momentum and shows the means $\langle x_j \rangle$ and $\langle p_j \rangle$ and the variance $\langle \delta x_j^2 \rangle$ at the distance $j$ from the electron. In the vacuum the means vanish and the variance is 1.

[`digitize_1707_05902.py`](../digitize_1707_05902.py) gives every pixel of a published map the value of the nearest color of its color bar.

## Ends of the color bars

A color bar ends at the smallest and the largest value of its map. The published ends are read with an error of 1.5 pixels, and the calculated means are divided by two. Table: [`limits.csv`](../data/limits.csv).

| Map | Quantity | $k$ | Published | Calculated | Error of the reading |
|---|---|---:|---:|---:|---:|
| 6(a) | $\langle x_j \rangle / 2$ | $0$ | $-1.882$ to $0.193$ | $-1.878$ to $0.191$ | 0.013 |
| 6(b) | $\langle p_j \rangle / 2$ | $0$ | $-0.684$ to $0.696$ | $-0.686$ to $0.697$ | 0.009 |
| 6(c) | $\langle \delta x_j^2 \rangle$ | $0$ | $0.795$ to $2.972$ | $0.793$ to $2.978$ | 0.014 |
| 6(d) | $\langle x_j \rangle / 2$ | $\pi/2$ | $-3.619$ to $0.913$ | $-3.624$ to $0.920$ | 0.029 |
| 6(e) | $\langle p_j \rangle / 2$ | $\pi/2$ | $-1.662$ to $1.620$ | $-1.663$ to $1.624$ | 0.021 |
| 6(f) | $\langle \delta x_j^2 \rangle$ | $\pi/2$ | $0.464$ to $4.576$ | $0.457$ to $4.587$ | 0.026 |
| 7(a) | $\langle x_j \rangle / 2$ | $0$ | $-0.996$ to $1.062$ | $-1.122$ to $1.122$ | 0.013 |
| 7(b) | $\langle p_j \rangle / 2$ | $0$ | $-0.555$ to $0.555$ | $-0.556$ to $0.556$ | 0.007 |
| 7(c) | $\langle \delta x_j^2 \rangle$ | $0$ | $0.667$ to $12.815$ | $0.685$ to $12.833$ | 0.074 |
| 7(d) | $\langle x_j \rangle / 2$ | $0.88$ | $-0.987$ to $1.060$ | $-0.991$ to $1.062$ | 0.013 |
| 7(e) | $\langle p_j \rangle / 2$ | $0.88$ | $-0.564$ to $0.602$ | $-0.573$ to $0.606$ | 0.007 |
| 7(f) | $\langle \delta x_j^2 \rangle$ | $0.88$ | $0.636$ to $13.260$ | $0.611$ to $13.320$ | 0.078 |

- **The maps of the means show half of $\langle x_j \rangle$ and $\langle p_j \rangle$**, while Figs. 2 and 4 show the full means and the third column the full variance.
- **Fig. 7(a) shows the data of Fig. 7(d).** Its label is $k = 0$, where the reflection symmetry makes the smallest and the largest value of $\langle x_j \rangle$ opposite. The published ends are not opposite and agree with those for $k = 0.88$. The two published maps have the correlation 0.989.
- The lower end of 7(e) is 1.2 times the error of the reading away from ours, and the other 21 ends outside of 7(a) are within it.

Short maxima need many samples in time: with one sample every 0.25 instead of 0.05 the largest variance in 7(c) would be 12.31 instead of 12.83.

## Whole maps

Correlation of the published maps, averaged over intervals of 1 in time, with ours. Table: [`map_agreement.csv`](../data/map_agreement.csv).

| Map | a | b | c | d | e | f |
|---|---:|---:|---:|---:|---:|---:|
| Fig. 6 | 0.982 | 0.954 | 0.918 | 0.921 | 0.941 | 0.935 |
| Fig. 7 | 0.809 | 0.962 | 0.988 | 0.961 | 0.907 | 0.985 |
| Fig. 7 against the other momentum | 0.957 | 0.079 | 0.757 | 0.807 | 0.149 | 0.778 |

## Errors of the calculation

The equations are integrated with a Runge–Kutta method of fourth order and the time step 0.005. Twice this step changes the ends of the color bars by at most $7 \times 10^{-5}$. The energy changes during the evolution by at most $1.5 \times 10^{-6}$ ([`two_times.csv`](../data/two_times.csv), which also holds the deviation of the states from pure ones).
