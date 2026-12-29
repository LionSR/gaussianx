# Attractive Hubbard model at half filling: stored tables

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) of Shi, Demler and Cirac, [arXiv:1912.11907](https://arxiv.org/abs/1912.11907), quotes these tables for Fig. 2. The scripts that computed them are in the [folder at commit `3ce1acac`](https://github.com/LionSR/gaussianx/tree/3ce1acaca58dab0f37104714d06ce79cd9763764/benchmarks/shi_bcs). [`benchmarks/holstein`](../holstein/README.md) computes the figure.

The values are for the interaction $U = -2$ in units of the hopping, on $50 \times 50$ sites (`BCS50`, `finite50`) and in the thermodynamic limit (`BCSbulk`, `finiteBulk`).

| Table | Content |
|---|---|
| [`fig2.csv`](fig2.csv) with a [figure](fig2.pdf) | Gap, free energy $f$, $f - U / 4$ (`f_shifted`) and entropy per site: stationary states of the flow (`FEFVM`), solutions of the gap equation (`BCS50`, `BCSbulk`), flows that stop after the time 200 (`finite50`, `finiteBulk`), and imaginary-time evolution in the pairing fields $10^{-8}$ and $10^{-12}$ (`ITVM1e-8`, `ITVM1e-12`). The suffix `_refined` marks runs with half the time step |
| [`finite_time.csv`](finite_time.csv) | Gaps of flows with 21 first states and 30 lengths. The generator of the first state has the pairing field $2 \times$ `seed` |
| [`published_fig2.csv`](published_fig2.csv), [`comparison.csv`](comparison.csv) | 1,972 points of the published figure and their distances from the calculation |

The gap vanishes at $T = 0.205587588$, and in the thermodynamic limit at 0.205587576.
