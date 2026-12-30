# Gaussian states of lattice gauge theories on a chain (arXiv:1805.05190)

P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler, and J. I. Cirac, _Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions_, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190v2](https://arxiv.org/abs/1805.05190v2), study the string of electric flux between two charges. On an open chain of $N$ sites, the Hamiltonian is

$$
H = \varepsilon \sum_n (\phi_n^\dagger U_n \phi_{n+1} + \mathrm{h.c.}) + m \sum_n (-1)^n \phi_n^\dagger \phi_n + \frac{g^2}{2} \sum_n \mathbf{L}_n^2 .
$$

The sites are counted from one. The fermions $\phi_n$ have one component for the gauge group U(1) and two colors for SU(2). $U_n$ is the gauge field on the link between the sites $n$ and $n + 1$, and $\mathbf{L}_n$ its electric field. $\varepsilon$ is the hopping, $m$ the mass, $g$ the coupling, and $a$ the distance between neighboring sites.

- Fig. 1 shows the potential $V_Q(L)$ of the U(1) theory, the energy that two static charges $Q$ and $-Q$ at the distance $L$ add to the vacuum, for the lattice spacings $x = 1 / (a g)^2 = 100$ and 400. In this figure, $g$ is the coupling of the continuum theory, for which $\varepsilon = 1 / (2 a)$, and $g^2 a$ replaces $g^2$ in $H$. For massless fermions, the panel (a) shows the difference $\Delta$ between $V_Q / g$ and its value $\sqrt{\pi} / 2$ at large distances in the continuum.
- Figs. 2 and 3 show the electric field $\langle L_n \rangle$ in the time $t$ after a string was put between the sites 40 and 59 of a chain of 100. In Fig. 2 it ends at static charges. In Fig. 3, a fermion moves from the site 59 to the site 40, in the vacuum (a–c) or in the ground state without hopping (d–f), which the paper calls the bare vacuum.
- Table I contains the energies of the SU(2) vacuum on 40 sites.
- Fig. 4 belongs to two static color charges $\mathbf{q}_1$ and $\mathbf{q}_2$ of spin 1/2 on the sites 8 and $8 + L / a$ of 40. It shows their potential, the squared field $\langle \mathbf{L}_n^2 \rangle$ at a short and at a long distance, and the correlation $C_2 = \langle \mathbf{q}_1 \cdot \mathbf{q}_2 \rangle$, which is $-3/4$ if the two charges form a singlet.
- Fig. 5 shows the correlations of $\mathbf{q}_1$ with the charges of the fermions.
- Fig. 6 shows how $\langle \mathbf{L}_n^2 \rangle$ and $C_2$ evolve if two static charges in a singlet are put into the vacuum of 100 sites.

~~~sh
python benchmarks/lgt/reproduce_u1.py --workers 6            # Figs. 1 to 3, 2.5 core-hours
python benchmarks/lgt/reproduce_su2_static.py --workers 6    # Figs. 4 and 5, 0.4 core-hours
python benchmarks/lgt/reproduce_su2_dynamics.py --workers 3  # Fig. 6, 2 core-hours
~~~

The same commands with `--stage collect` write the tables and draw. Our figures have the layout of the published ones: [1](fig1_u1_potential.pdf), [2 and 3](fig2_3_u1_dynamics.pdf), [4](fig4_su2_static.pdf), [5](fig5_su2_correlations.pdf) and [6](fig6_su2_dynamics.pdf). The results of matrix product states (MPS) in them are those of the paper, read from its figures. The folder [`data`](data) holds our curves, all states with static color charges ([`su2_static.csv`](data/su2_static.csv)) and the distances from the published curves (`agreement_*.csv`). [`digitize_1805_05190.py`](digitize_1805_05190.py) reads the published curves from the TeX source of the paper into [`published.csv`](data/published.csv) and [`published_flux.nc`](data/published_flux.nc).

The proceedings _Gaussian states for the variational study of (1+1)-dimensional lattice gauge models_, PoS LATTICE2018, [arXiv:1811.04899v1](https://arxiv.org/abs/1811.04899v1), by the same authors show data of the paper once more. Their pictures of the field are equal to those of the paper pixel by pixel, and their lines agree after a change of scale. Three captions name other parameters. The last column gives those for which our results agree with the figures.

| Panel of the proceedings | Panel of the paper | Caption of the proceedings | Caption of the paper | Agreement for |
|---|---|---|---|---|
| 1(a) | 1(b) | | | |
| 1(b) | 1(c) | $x = 100$ | $x = 400$, in the text $x = 100$ | $x = 100$ |
| 1(c), 1(d) | 3(b), 3(e) | $m = 0.1$, $g = 0.1$ | $m = 0.1$, $g = 1$ | $m = 0.1$, $g = 1$ |
| 2(a) with its inset | 4(a), 4(j) | $m = 0.5$, $g = 1$ | $m = 1$, $g = 1$ | $m = 1$, $g = 1$ |
| 2(c), 2(d) | 6(b), 6(e) | | | |

## Method

**Without the gauge field.** By Gauss's law, the electric field on a link is the sum of all charges on the sites to its left. The fermions on the site $n$ have the charge $\phi_n^\dagger \phi_n - (1 - (-1)^n) / 2$ for U(1) and $\phi_n^\dagger \boldsymbol{\sigma} \phi_n / 2$ for SU(2). The electric energy is therefore an interaction

$$
\frac{g^2}{2} \sum_{nm} V_{nm} \mathbf{Q}_n \cdot \mathbf{Q}_m
$$

of the charges $\mathbf Q_n$, both of the fermions and of the static ones ([`Schwinger1D` and `SU2Gauge1D`](../../src/gaussianx/operator/schwinger.py)). For U(1), $V_{nm} = N - \max(n, m)$ is the number of links to the right of both sites. The next section gives $V_{nm}$ for SU(2). The state of the fermions is a Slater determinant.

**Static color charges.** The components of a static color charge do not commute, so that the charge cannot be replaced by a number. The paper applies two unitary transformations, after which the two charges appear only through conserved signs $s_1$ and $s_2$. The Hamiltonian then contains three parities, those of the numbers of fermions whose color spin points along $-x$, $-y$ and $-z$, so that the energy of a state takes three determinants. The transformation needs an even number of fermions.

**Ground states.** We minimize the energy over all Slater determinants with a given number of fermions, for every distance from several starts: the vacuum, the solution at the previous distance, and states in which fermions screen the static charges. Different starts can end in different states, and we keep the lowest one. All states that we keep are converged, with residuals below $4 \times 10^{-10}$.

**Evolution.** The orbitals evolve with fixed steps of the classical Runge–Kutta method of fourth order.

## Settings that we inferred from the figures

**Length of the chains in Fig. 1.** The paper does not state it. The potential of two charges near an end of the chain is lower, by a term that decays exponentially with the distance from the end, and the logarithmic axis of Fig. 1(a) makes this term visible. We computed it and fitted the numbers of sites on both sides of the charges to the published lines. The line for $x = 400$ consists of four ranges of distances with different chains. For Figs. 1(b, c) we use the chain in the first row.

| $x$ | Distances $L / a$ | $N$ | Site of the first charge | Largest difference of $\log_{10} \Delta$ |
|---:|---|---:|---:|---:|
| 100 | 1 to 149 | 350 | 100 | 0.0002 |
| 400 | 1 to 91 | 440 | 180 | 0.0001 |
| 400 | 93 to 151 | 510 | 180 | 0.0082 |
| 400 | 153 to 241 | 600 | 180 | 0.0177 |
| 400 | 243 to 299 | 700 | 200 | 0.0028 |

**Lattice spacing in Fig. 1(c).** The caption gives $x = 400$, the text and the proceedings $x = 100$. The published curves belong to $x = 100$.

**Constant in the interaction of the color charges.** The charges of a color singlet add up to zero, so that a constant added to $V_{nm}$ changes nothing. A Slater determinant is not an exact singlet, and its energy depends on the constant. Eq. (13) of the paper has $V_{nm} = - \vert n - m \vert / 2$, for which determinants with a large total charge have the lowest energies. The one-body term $3 N / 8$ in Eq. (B7) follows from $V_{nn} = N / 2$, and the published curves $C_2(t)$ agree with $V_{nm} = (N - \vert n - m \vert) / 2$. We use this form for all SU(2) results. For $(N - 1 - \vert n - m \vert) / 2$, which follows from the mean of $\mathbf{L}_n^2$ for the charges on the left and on the right, the root mean square of the differences until $t = 1.8$ would be seven to nine times larger.

**Squared field.** For the same reason, $\langle \mathbf{L}_n^2 \rangle$ is not unique for a determinant. The published values are $- \langle \mathbf{A}_n \cdot \mathbf{B}_n \rangle$ for the total charges $\mathbf{A}_n$ on the sites $1$ to $n$ and $\mathbf{B}_n$ on the other sites, which are opposite in a singlet. The mean of $\langle \mathbf{A}_n^2 \rangle$ and $\langle \mathbf{B}_n^2 \rangle$ differs from Fig. 6(a–c) by 0.03 to 0.05.

**Parameters of Fig. 4(l).** The published values belong to $m = 0.5$ and $g = 1.5$, with differences of at most 0.0022, and not to $m = 0.75$ and $g = 1.5$ as in the caption, where the largest difference is 0.20. Our figure shows both.

**Number of fermions in Figs. 4 and 5.** Figs. 4(b, c, j–l) show the state with the lowest energy among those with 38, 40 and 42 fermions. It has 40 of them at odd and at short distances. At even distances, it has 42 from $L / a = 8$ on for $g = 1$, and from $L / a = 4$ on for $g = 1.5$. Fig. 4(a) shows 40 fermions ($s_1 = s_2 = -1$) and 42 fermions ($s_1 = 1$, $s_2 = -1$), Figs. 4(d–i) and 5 show 40.

The paper minimizes in all four sectors of $s_1$ and $s_2$. One of them is enough for each number $\mathcal{N}$ of fermions, because all color singlets lie in the sector $s_1 = - i^{\mathcal{N}}$, $s_2 = -1$. In the other sectors, the squared total charge is at least 2. The energy is then at least $E_0 + g^2 (N + 1) / 4$, where $E_0$ is the lowest energy for $g = 0$. This is higher than the energy of every state in [`su2_static.csv`](data/su2_static.csv), which is that of the vacuum plus $V$, by at least 4.5.

**Time.** The steps are 0.02, 0.005 and 0.002 in the three columns of Figs. 2 and 3, and the energy changes by at most 0.0012. In Fig. 6 they are 0.0008 for $g = 1$ and 0.0003 for $g = 1.5$, and the energy changes by at most 0.0006. The published lines in Figs. 6(d–f) have one point for every 0.003, which may be their step. Our method would not conserve the energy with this step: it rises by 0.17 in the first column and by 5 in the second one. The published time axes do not begin at zero (column `origin` of the tables): we find 0.06 to 0.08 in Figs. 2(b, c) and 3, 0.02 to 0.03 in Figs. 6(a–c) and 0.003 in Figs. 6(d–f). The field in Fig. 2(a) does not change in time.

## Comparison with the published figures

The differences are in units of the axes.

| Figure | Quantity | Values | Root mean square | Largest |
|---|---|---:|---:|---:|
| 1(a) | $\log_{10} \Delta$, $x = 100$ | 71 | 0.0001 | 0.0002 |
| 1(a) | $\log_{10} \Delta$, $x = 400$ | 145 | 0.0050 | 0.0177 |
| 1(b) | $V_Q / g$, $m / g \le 1$ | 175 | 0.0002 | 0.0003 |
| 1(b) | $V_Q / g$, $m / g = 2$ | 36 | 0.0017 | 0.0096 |
| 1(c) | $V_Q / g$ | 113 | 0.0004 | 0.0023 |
| 2, 3 | $\langle L_n \rangle$ | 9 maps | 0.011 | 0.044 |
| 4(a–c) | $V_Q / \varepsilon$ | 83 | 0.0049 | 0.011 |
| 4(d–i) | $\langle \mathbf{L}_n^2 \rangle$ | 234 | 0.00002 | 0.00004 |
| 4(j, k), 4(l) with $m = 0.5$ | $C_2$ | 72 | 0.0007 | 0.0022 |
| 5(a) | Correlations | 120 | 0.00001 | 0.00002 |
| 5(b) | Correlations | 120 | 0.0001 | 0.0007 |
| 6(a–c) | $\langle \mathbf{L}_n^2 \rangle$ | 3 maps | 0.0022 | 0.034 |
| 6(d–f) | $C_2$ until $t = 5$ | 426 | 0.0002 | 0.0016 |
| 6(d–f) | $C_2$ from $t = 5$ to 30 | 2420 | 0.0043 | 0.021 |
| 6(d–f) | $C_2$ averaged over the time 0.2, until $t = 25$ | 756 | 0.0005 | 0.0022 |
| 6(d–f) | the same average from $t = 25$ to 30 | 147 | 0.0040 | 0.012 |

The colors of the maps in Figs. 2 and 3 have steps of 0.03 and end at $-1$ and $1$. Our field reaches 1.35 in Fig. 3(d), the value that the paper gives, and we cut it at $-1$ and $1$ before the comparison. The places of the markers in Figs. 4(a–c) are rounded to multiples of 0.0046, 0.0045 and 0.0063, and our values differ from them by at most two of these steps.

The energies of the SU(2) vacuum ([`table1.csv`](data/table1.csv)) are lower than the published ones by at most 0.00015:

| $m$ | $g$ | Our energy | Published energy | Published MPS energy |
|---:|---:|---:|---:|---:|
| 1 | 1 | −64.25595 | −64.2559 | −64.2760 |
| 0.5 | 1 | −51.95784 | −51.9578 | −52.0270 |
| 0.75 | 1.5 | −54.66421 | −54.6641 | −54.7920 |
| 0.5 | 1.5 | −48.24577 | −48.2457 | −48.4827 |
| 0.5 | 2 | −43.99305 | −43.9929 | −44.4673 |
| 0.5 | 3 | −36.11396 | −36.1139 | −36.8746 |

**Open question: Fig. 1(a), $x = 400$.** Between $L / a = 153$ and 201, the published line is irregular and lies 1 to 4% below ours. No length of the chain explains this.

**Open question: the fast oscillation in Figs. 6(d–f).** When the string breaks, $C_2$ begins to oscillate, with an angular frequency of about 64 for $g = 1$ and 140 for $g = 1.5$. The published oscillation has nearly the same amplitude, but its phase moves away from ours as long as the string is broken, by 1 radian until $t = 9$ in Fig. 6(d) and by 5 until $t = 13$ in Fig. 6(e). This is almost the whole difference between the lines, because averages over the time 0.2, which do not contain the oscillation, agree until $t = 25$. The oscillation belongs to the total color charge, which is zero in an exact singlet but not in a determinant: with a constant in $V_{nm}$ that is larger by 1%, it becomes faster by 0.8%. Smaller time steps, errors of the initial vacuum and small random changes of the initial state do not explain the phase. The paper does not name its integrator. A method of second order with steps of 0.003 would change $C_2$ by up to 0.15 before $t = 5$, where the published lines agree with ours.

**After $t = 25$,** our lines in Figs. 6(d, e) depend on the time step. The evolution conserves the reflection symmetry of the chain, but small errors that break it grow exponentially. In Fig. 6(b), the values of $\langle \mathbf{L}_n^2 \rangle$ on opposite links differ by up to 0.010 in our map after $t = 25$, and by up to 0.039 in the published one, where the difference begins after $t = 10$.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lgt/sala_2018_lgt/) is older than this calculation and has its own tables, which lie next to this file and not in `data`.

- Its chains for Fig. 1(a) have 320 and 640 sites, so that its lines at large distances differ from the published ones.
- Its SU(2) states with static charges minimize the energy for $V_{nm} = N - \max(n, m)$, and 37 of these 72 states miss their tolerance.
- The energies of its evolutions for Fig. 6 rise by 0.56 to 1.79, because the time steps are too long. Its squared field is $\langle \mathbf{A}_n^2 \rangle$ in Fig. 4, and in Fig. 6 the mean of $\langle \mathbf{A}_n^2 \rangle$ and $\langle \mathbf{B}_n^2 \rangle$.
- It estimates the parameters of Figs. 1(c, d) and 2(a) of the proceedings from the shape of the curves, gives no reason for the difference in Fig. 4(l), and leaves open whether other sectors have lower energies. The sections above answer this.
- The page names `reproduce_1811.py`, which drew the figures of the proceedings from these tables. Its last version is in the commit [`961bb028`](https://github.com/LionSR/gaussianx/tree/961bb028/benchmarks/lgt).
