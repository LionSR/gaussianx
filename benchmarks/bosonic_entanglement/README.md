# Entanglement growth of two bosonic modes (arXiv:1710.04279)

L. Hackl, E. Bianchi, R. Modak, and M. Rigol, _Entanglement production in bosonic systems: Linear and logarithmic growth_, Phys. Rev. A **97**, 032321 (2018), [arXiv:1710.04279](https://arxiv.org/abs/1710.04279), study how fast two parts of a bosonic system become entangled. Their numerical examples use two modes with the Hamiltonian

$$
\hat H = \hat n_1 + \hat n_2 + \Delta (\hat a_1^\dagger \hat a_2^\dagger + \hat a_1 \hat a_2) + \frac{U}{2} (\hat n_1^2 + \hat n_2^2),
$$

where $\hat a_i$ annihilates a boson in mode $i$ and $\hat n_i = \hat a_i^\dagger \hat a_i$ counts the bosons in this mode. The term with $\Delta$ creates and destroys bosons in pairs, one in each mode, and $U$ is the strength of the interaction. The initial states are superpositions $\sum_n c_n |n,n\rangle$ of states with $n$ bosons in each mode. All figures show the entropy $S_A(t)$ of one mode in nats. Energies are in units of the frequency of the modes and times in units of its inverse.

- Fig. 1: without interaction, $U = 0$, the entropy grows linearly for $\Delta = 1.5$ and logarithmically for $\Delta = 1$, and oscillates for $\Delta = 0.5$. The initial state is $|0,0\rangle$ in (a) and $|1,1\rangle$ in (b).
- From Fig. 2 on, panel (a) has $\Delta = 1.5$ and panel (b) has $\Delta = 1$. Fig. 2 has the initial states $|n,n\rangle$ with $n = 50$, 10 and 1.
- Fig. 3 starts from a superposition with 101 random coefficients. The calculation keeps $T$ states $|n,n\rangle$, and the figure compares three values of $T$.
- In Figs. 4 to 7 a weak interaction ends the growth. It is $U = 10^{-4}$ in panel (a) and $U = 10^{-6}$ in panel (b), except for Fig. 5, which compares several values. The initial states are $|0,0\rangle$ in Figs. 4 and 5, $|n,n\rangle$ in Fig. 6 and the random state in Fig. 7. The insets of Fig. 5 show the first maximum of the entropy.

The lines in all figures belong to $U = 0$ and to the Gaussian state that has the same mean values of $\hat a_i^\dagger \hat a_j$ and $\hat a_i \hat a_j$ as the initial state. The symbols, and the dotted curves of Fig. 5, belong to the initial state itself.

~~~sh
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --workers 3      # fit the random state and compute the 48 evolutions, 3 minutes
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --stage collect  # the tables and the figures, 20 seconds
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --stage plot     # only the figures
~~~

The times are for a desktop. [`digitize_1710_04279.py`](digitize_1710_04279.py) reads the published points from the figure files in the arXiv source. Our figures have the layout of the published ones: [1](repro_1710_fig1.pdf), [2](repro_1710_fig2.pdf), [3](repro_1710_fig3.pdf), [4](repro_1710_fig4.pdf), [5](repro_1710_fig5.pdf), [6](repro_1710_fig6.pdf) and [7](repro_1710_fig7.pdf).

The tables `fig1.csv` to `fig7.csv` in [`data`](data) hold our curves, and [`published.csv`](data/published.csv) the published ones. The column `x` is the time, or $U$ in the insets, and `y` is the entropy. The column `curve` gives the value that distinguishes the curves of a panel: $\Delta$ (Fig. 1), $n$ (Figs. 2, 6), $T$ (Figs. 3, 4, 7) or $U$ (Fig. 5). The names of the lines begin with `Gaussian`, and the curve of an inset is called `maximum`.

## Method

- **Lines.** [`boson_gaussian_entanglement_trajectory`](../../src/gaussianx/observable/entanglement.py) evolves the covariance matrix of the two modes with a matrix exponential.
- **Symbols.** Between the states $|n,n\rangle$ with $n < T$ the Hamiltonian is a tridiagonal matrix. `pair_probabilities` in [`bosonic_instability.py`](../../src/gaussianx/models/bosonic_instability.py) evolves the state with Padé approximants of the exponential. It takes the time step from the energies that occur in the initial state. The [tests](../../test/variational/test_bosonic_entanglement_production.py) compare it with the eigenvectors of the matrix and with a calculation in the space of both modes. The column `edge` of [`runs.csv`](data/runs.csv) gives the total probability of the last 5% of the states, at the time where it is largest. The result depends on $T$ unless this number is very small.

## The random state

The paper does not list the 101 random coefficients of Figs. 3 and 7. The published curves determine them, up to their common factor. We fit them to 164 entropies: the symbols for the smallest $T$ in both panels of Figs. 3 and 7, and every tenth point of the lines in Fig. 3. Four of eight fits from random starting values end in the same state, with a root mean square deviation of $2.9 \cdot 10^{-4}$. The other four end at $2.4 \cdot 10^{-3}$ or more ([`fits.csv`](data/fits.csv)). [`random_state.csv`](data/random_state.csv) lists the normalized coefficients. Their standard errors lie between 0.001 and 0.003, and the largest coefficient is 0.19.

The eight other curves with symbols in Figs. 3 and 7 are not part of the fit. They agree within 0.02 with our calculation from these coefficients.

## Differences from the published values

The table compares all 5,132 published points, in nats ([`agreement.csv`](data/agreement.csv) lists the curves one by one). It uses the numbers of states that the next section explains.

| Figure | Points | Root mean square | Largest | in the curve |
|---|---:|---:|---:|---|
| 1 to 7, lines | 3,227 | $1.7 \cdot 10^{-4}$ | $6 \cdot 10^{-4}$ | 5(a) |
| 1(a) | 205 | $3 \cdot 10^{-4}$ | 0.004 | $\Delta = 1.5$ |
| 1(b) | 205 | $9 \cdot 10^{-4}$ | 0.008 | $\Delta = 1.5$ |
| 2(a) | 153 | $1.6 \cdot 10^{-4}$ | 0.0012 | $n = 50$ |
| 2(b) | 60 | 0.011 | 0.055 | $n = 50$ |
| 3(a) | 153 | $4 \cdot 10^{-4}$ | 0.0016 | $T = 25{,}000$ |
| 3(b) | 60 | 0.0016 | 0.005 | $T = 25{,}000$ |
| 4(a) | 153 | $8 \cdot 10^{-4}$ | 0.006 | $T = 10{,}000$ |
| 4(b) | 78 | 0.002 | 0.012 | $T = 3{,}000$ |
| 5(a) | 147 | 0.0015 | 0.007 | $U = 10^{-4}$ |
| 5(b) | 230 | 0.004 | 0.016 | $U = 10^{-6}$ |
| 5, insets | 8 | $1.5 \cdot 10^{-4}$ | $3 \cdot 10^{-4}$ | $\Delta = 1.5$ |
| 6(a) | 153 | 0.004 | 0.027 | $n = 1$ |
| 6(b) | 75 | 0.006 | 0.018 | $n = 1$ |
| 7(a) | 153 | 0.0012 | 0.005 | $T = 20{,}000$ |
| 7(b) | 72 | 0.005 | 0.018 | $T = 20{,}000$ |

The differences above 0.001 occur at late times, when the state has spread over hundreds or thousands of values of $n$. We do not know their origin. The largest ones are in Fig. 2(b), where the published symbols lie up to 0.055 above ours for the initial state $|50,50\rangle$ (from $t = 11$ on) and up to 0.033 for $|10,10\rangle$ (from $t = 16$ on). In this panel, with $\Delta = 1$ and $U = 0$, the probability $p_n(t)$ to find the state $|n,n\rangle$ at the time $t$ has a closed form for the initial state $|m,m\rangle$,

$$
p_n(t) = \frac{t^{2(n+m)}}{(1+t^2)^{n+m+1}} \left[ \sum_{k} \binom{n}{k} \binom{m}{k} \left( -\frac{1}{t^2} \right)^k \right]^2 .
$$

At the 15 times in question, the entropies from this formula, evaluated with exact integers, agree with ours within $10^{-8}$.

## Settings of the published figures

We inferred the following settings from the published points.

- **$T$ is the number of states**, $n = 0, \ldots, T - 1$. Eq. (79) of the paper has the states up to $n = T$. In Fig. 4(b), the root mean square difference for $T = 500$ is $6 \cdot 10^{-4}$ with 500 states and 0.017 with 501.
- **The curve for $U = 10^{-4}$ in Fig. 5(a) and the symbols in Fig. 6(a) belong to 10,000 states**, and not to 50,000 as the captions say. At this interaction the state spreads up to $n \approx 10{,}000$, so the end of the smaller space changes the entropy. With 50,000 states the entropy no longer depends on their number. It then differs from the published one by up to 0.07 in Fig. 5(a), and by up to 0.34, 0.27 and 0.18 for $n = 50$, 10 and 1 in Fig. 6(a). The first maximum for $U = 10^{-4}$ is 9.184 with 50,000 states and 9.176 with 10,000 states. The published inset of Fig. 5(a) shows the second value.
- **The circles in Fig. 7(a) belong to more than 10,000 states**, although the legend says $T = 10{,}000$. With 20,000 states they agree with our calculation within 0.005. With 10,000 states the difference reaches 0.56. The caption says that the results for the two largest $T$ overlap. This holds for the published symbols, but not for a calculation with 10,000 states.

The curves with the numbers of states in the captions and in the legend are in the same tables. Their names end in `as stated`. The column `states` of [`agreement.csv`](data/agreement.csv) gives the number of states in every calculation.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/hackl_2018_entanglement_production/) describes an earlier calculation with other random coefficients, and compares the figures by eye. It lists two open questions: the values of the published coefficients, and why the curves for the two largest $T$ overlap in Fig. 7(a). The sections on the random state and on the settings answer them. The pictures of the page belong to the earlier calculation. So do the tables [`dt_convergence.csv`](data/dt_convergence.csv), with the error of its time steps, and [`fig5_smax_vs_U.csv`](data/fig5_smax_vs_U.csv), with the first maximum of the entropy for 25 interactions in each inset of Fig. 5. The script above no longer computes them.
