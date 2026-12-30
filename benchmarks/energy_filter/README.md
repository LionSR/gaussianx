# Energy filters for a chain of free fermions (arXiv:2006.03032)

S. Lu, M. C. Bañuls, and J. I. Cirac, _Algorithms for Quantum Simulation at Finite Energies_, PRX Quantum **2**, 020321 (2021), [arXiv:2006.03032v3](https://arxiv.org/abs/2006.03032v3), calculate averages at a finite energy $E$ with the filter

$$
P_\delta(E) = \cos^M \frac{H - E}{N} \approx \sum_{m=-R}^{R} 2^{-M} \binom{M}{M / 2 - m}\thinspace e^{-i (H - E) t_m}, \qquad t_m = \frac{2 m}{N}, \qquad R = \frac{x N}{\delta}.
$$

$\delta$ is the width of the filter, and $M$ is the even integer nearest to $N^2 / \delta^2$. The filter passes eigenstates of the Hamiltonian $H$ whose energies differ from $E$ by about $\delta$ or less, and the paper takes $x = 3$. A quantum computer would measure the amplitudes $\langle \psi \vert e^{-i H t_m} \vert \psi \rangle$ of simple states $\psi$. The paper tests this with the periodic chain

$$
H = \frac{g}{2} \sum_{n=1}^{N} (a_n + a_n^\dagger) (a_{n+1} - a_{n+1}^\dagger) + h \sum_{n=1}^{N} \left( a_n^\dagger a_n - \tfrac{1}{2} \right)
$$

of $N$ fermion modes $a_n$, for which the amplitudes are known. Its simple states $\vert k \rangle$ have fixed occupation numbers, 0 or 1, of all momenta. They are not eigenstates of $H$. $E_k$ is their mean energy and $D_{\delta,k}(E) = \langle k \vert P_\delta(E) \vert k \rangle$ their weight under the filter.

- Fig. 2 shows $D_{\delta,k}(E_k)$ for 50 random states, $N = 100$, $g = 1$, $h = 2$ and $\delta = 0.1$. The original series above is compared with series that have $r \sqrt{N}$ in the place of $N$, with $r = 1$ and 0.4, and need fewer times.
- Fig. 3 shows the energy per site of such states after the filter, minus $E_k / N$, for $\delta = 0.1$ and 1.
- Fig. 4 shows the magnetization $M_\delta(E)$ of 20 sites, which is the mean number of fermions per site in the mixed state $P_\delta(E) / \mathrm{tr}\thinspace P_\delta(E)$. The lines are exact. The symbols are Monte Carlo averages (MC) over the states $\vert k \rangle$ with probabilities proportional to $D_{\delta,k}(E)$. The panel (a) has $g = 1$ and $h = 2$, and (b) has $g = 2$ and $h = 1$.
- Fig. 5 shows the same for 100 sites. Its inset contains $M_\delta(E) - 1/2 - 0.004 E$ and also averages without the states of $D_{\delta,k}(E) < 10^{-2}$, as if $D$ were measured with this precision.
- Fig. 6 shows the magnetization of 100 sites at the inverse temperature $\beta$, with $g = h = 0.4$ for the upper curve and $g = 0.3$, $h = 0.8$ for the lower one. It is sampled over the states and the energies $E$ with probabilities proportional to $e^{-\beta E} D_{\delta,k}(E)$.

Figs. 1 and 7 are drawings without data. We do not calculate Figs. 8 and 9, which belong to a chain with interactions.

~~~sh
python benchmarks/energy_filter/reproduce_2006_03032.py --workers 6      # sample the magnetization, 1.8 core-hours
python benchmarks/energy_filter/reproduce_2006_03032.py --stage collect  # write the tables and draw, 20 seconds
~~~

Our figures have the layout of the published ones: [2](figures/fig2.pdf), [3](figures/fig3.pdf), [4](figures/fig4.pdf), [5](figures/fig5.pdf) and [6](figures/fig6.pdf).

| Table | Content |
|---|---|
| [`filter.csv`](filter.csv), [`paper.csv`](paper.csv) | Our 50 states of Figs. 2 and 3, and the published symbols |
| [`magnetization.csv`](magnetization.csv), [`published.csv`](published.csv) | Our lines and symbols of Figs. 4 to 6 with statistical errors and exact values, and the published ones |
| [`thresholds.csv`](thresholds.csv) | The ordinary symbols of Figs. 4 to 6 for other values of the smallest weight, see below |
| [`spread.csv`](spread.csv), [`agreement.csv`](agreement.csv) | Differences from the published values |

[`digitization.md`](digitization.md) describes how we read the published values from the figures.

## Method

**Amplitudes.** $H$ connects a momentum $q$ only with $-q$, so that the amplitude of a state $\vert k \rangle$ is a product of factors for the pairs of momenta ([`filter_fock`](../../src/gaussianx/models/ising_filter.py)).

**Exact lines.** The trace of $P_\delta(E)$ is a sum of products over the modes, one product for each time $t_m$. At low energies these products cancel. For $\delta = 1$ and $E = -100$ in Fig. 5, for example, the largest one is 0.016 and the sum is $5 \times 10^{-24}$, both divided by $2^N$. The paper mentions this problem, and its solid lines end at $E = -24$ for $\delta = 1$ in Fig. 4, and at $-67.6$ for $\delta = 4$ and $-61.4$ for $\delta = 1$ in Fig. 5. [`filtered_magnetization`](../../src/gaussianx/models/ising_filter.py) writes the trace as an integral along a line in the complex plane on which nothing cancels. It agrees within $3 \times 10^{-14}$ with the 2819 values in [`tails.csv`](tails.csv), which an older script calculated with 64 digits.

**Monte Carlo.** A move changes one occupation number. In Fig. 6, half of the moves change $E$ by one step of its grid, which extends from $-N$ to $N$ in steps of 0.5. We average over 16 chains with 400,000 moves each, after 40,000 moves without measurement. The paper also changes one occupation number at a time and has $10^5$ samples for a symbol. It does not describe how $E$ changes in Fig. 6. If its chains are like ours, its statistical errors are eight times as large as ours, and the comparisons below assume this.

## Settings that we inferred from the figures

**Smallest weight.** The paper names the threshold $10^{-2}$ for some symbols in Figs. 5(a) and 6 and none for the others. All other symbols agree with the threshold $10^{-8}$: states with a smaller $D$ are rejected. We sampled them for seven thresholds. The table shows the mean square of the differences from the published symbols in units of their statistical error, which should be 1.

| Smallest weight | Fig. 4, 76 symbols | Fig. 5, 99 symbols | Fig. 6, 32 symbols |
|---|---:|---:|---:|
| none | 34 | 13000 | 23000 |
| $10^{-8}$ | 0.97 | 0.95 | 1.4 |
| $10^{-7}$ | 0.97 | 1.7 | 1.3 |
| $10^{-6}$ | 0.99 | 5.9 | 2.1 |
| $10^{-5}$ | 1.4 | 19 | 4.2 |
| $10^{-4}$ | 6.3 | 51 | 7.5 |
| $10^{-2}$ | 230 | 270 | 17 |

For seven symbols of the last row, no chain accepts a move (`accepted` is 0 in `thresholds.csv`), and four of these have no starting state with $D \ge 10^{-2}$. Without the seven symbols the row would be 240, 280 and 17.

A threshold is necessary, because the series ends at $x = 3$ and $D$ therefore has errors of about $2 \times 10^{-9}$. At low energies and temperatures, a chain without a threshold moves to states whose weights consist of these errors only. In a test with 32 chains of the published number of samples (`smallest=0, chains=32, warmup=0, moves=100_000`), this happened to all chains at every $\beta \ge 3$ in Fig. 6 and at every $E \le -91$ in Fig. 5(a).

The solid lines that end inside Figs. 4 and 5 fit the same number. The mean weight $2^{-N}\thinspace \mathrm{tr}\thinspace P_\delta(E)$ of all states is 1.2 to 2.6 times $10^{-8}$ at their last points. At the next points it would be below $10^{-8}$ for both lines in Fig. 5, and 1.04 times $10^{-8}$ in Fig. 4.

**Power of the filter for $\delta = 4$.** $N^2 / \delta^2$ is the odd number 25 in Fig. 4 and 625 in Fig. 5, which lies between two even ones. The solid lines have $M = 26$ and 626. Lines for $M = 24$ and 624 differ from them by up to 0.012 and 0.0001.

**Dotted lines in Fig. 4.** They are sums over all $2^{20}$ eigenstates with the weights $e^{-(H - E)^2 / 2 \delta^2}$. The filter $\cos^M$ gives values that differ from the published ones by up to 0.0002.

**Inset of Fig. 5(a).** It contains $M_\delta(E) - 1/2 - 0.004 E$, while the text and the caption have $0.004 E / N$ ([`digitization.md`](digitization.md)).

**Panel (b) of Fig. 4** belongs to $g = 2$ and $h = 1$ as in the caption. The text has $g = 1$ and $h = 2$.

## Comparison with the published figures

In the last column, the unit is the statistical error of the differences, and the expected value is 1.

| Figure | Curves | Values | Root mean square | Largest | Mean square in units of the error |
|---|---|---:|---:|---:|---:|
| 4 | Solid lines | 364 | $2 \times 10^{-8}$ | $2 \times 10^{-7}$ | |
| 4 | Dotted lines | 22 | $1 \times 10^{-8}$ | $2 \times 10^{-8}$ | |
| 5 | Solid lines | 252 | $9 \times 10^{-8}$ | $1 \times 10^{-6}$ | |
| 6 | Lines | 62 | $1 \times 10^{-8}$ | $2 \times 10^{-8}$ | |
| 4(a) | Symbols | 38 | 0.0017 | 0.0086 | 0.82 |
| 4(b) | Symbols | 38 | 0.0026 | 0.0073 | 1.12 |
| 5(a) | Symbols | 50 | 0.0007 | 0.0027 | 0.89 |
| 5(a) | Symbols, threshold $10^{-2}$ | 50 | 0.0006 | 0.0012 | 0.95 |
| 5(b) | Symbols | 49 | 0.0017 | 0.0035 | 1.02 |
| 6, lower | Symbols | 16 | 0.0042 | 0.0086 | 2.45 |
| 6, lower | Symbols, threshold $10^{-2}$ | 16 | 0.0030 | 0.0095 | 1.02 |
| 6, upper | Symbols | 16 | 0.0015 | 0.0029 | 0.27 |
| 6, upper | Symbols, threshold $10^{-2}$ | 16 | 0.0032 | 0.0070 | 1.21 |

**Low energies and temperatures.** Sampled values lie below the exact ones there, because the rejected states have a large weight together. In Fig. 5(b) at $E = -99.84$ and $\delta = 4$, the exact value is 0.3534, the published symbol 0.3382 and ours 0.3365. In Fig. 6 at $\beta = 5$ and $g = h = 0.4$ these values are 0.2205, 0.2013 and 0.2024. The paper mentions the bias in Fig. 6. In Fig. 5 its solid lines end before the bias becomes visible.

**Left end of Fig. 4, $\delta = 4$.** The filter $\cos^M$ repeats after the energy $\pi N = 62.8$. At $E = -30$, it therefore also passes eigenstates near the upper end of the spectrum, which is 21.3. They contribute 5% of the trace, and the exact lines rise. In the panel (a), our chains do not reach states of such energies. They give 0.1436, the value without them (0.1438, kind `lobe` in `magnetization.csv`), and the published symbol is 0.1412.

**Slow chains.** For $\delta = 1$ in Fig. 4, the chains accept 1% of the moves at $E = -24.75$ in the panel (a) and 2% at $E = -24$ in the panel (b). The averages of the 16 chains still differ there. Their Gelman-Rubin ratio, which is 1 for converged chains, is 1.04 and 1.09, and it is less than 1.01 for all other symbols. Our statistical errors are 0.003 and 0.010.

**Open question: the symbols for $r = 1$ in Fig. 2.** The published weights for $r = 1$ differ from the original ones by up to 0.0004, ours by less than 0.00001. For $r = 0.4$ the largest differences are 0.0010 and 0.0009. The text estimates these errors as $10^{-3}$ and $10^{-2}$. The published states are not known, so that only such differences can be compared ([`spread.csv`](spread.csv)). In a test, a series for $r = 1$ that ends at $x = 1.7$, compared with the original one for $x = 3$, had errors of the published size. In Fig. 3, the published symbols for $r = 1$ agree with the original ones as well as ours do.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/lu_2021_filter/) is older than this calculation. It names the tables `comparison.csv`, `ensemble.csv`, `tails.csv`, `mc4.csv` to `mc6.csv`, `guard4.csv` to `guard6.csv` and `positive4.csv` to `positive6.csv`. The scripts that wrote them are in the commit [`e66aec6f`](https://github.com/LionSR/gaussianx/tree/e66aec6f/benchmarks/energy_filter).

- It samples each symbol with four chains of 25,000 moves, and many of them have not converged. It calls the threshold $10^{-8}$ a numerical guard and compares the symbols with chains without a threshold, which differ from them by up to 0.4.
- It gives the difference of 0.0002 between the dotted lines and the filter $\cos^M$ without a reason.
