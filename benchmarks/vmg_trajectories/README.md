# Quantum trajectories of driven cavities as sums of Gaussian wave packets (arXiv:2609.30225)

Z. Li and J. Tosca, _Variational Multi-Gaussian Quantum Trajectories_ (2026), [arXiv:2609.30225v1](https://arxiv.org/abs/2609.30225v1), study $N$ coupled cavities that a laser of the amplitude $F$ drives and that lose photons at the rate $\gamma$. The Hamiltonian is

$$
H = \sum_i \left( -\Delta a_i^\dagger a_i + \frac{U}{2} a_i^{\dagger 2} a_i^2 + F (a_i + a_i^\dagger) \right) - J \sum_{\langle i, j \rangle} (a_i^\dagger a_j + a_j^\dagger a_i) .
$$

$\Delta$ is the frequency of the laser minus that of a cavity, $U$ the interaction between photons in the same cavity, and $J$ the hopping between neighbors $\langle i, j \rangle$. If all lost light is measured by heterodyne detection, the cavities stay in a pure state $\vert \psi \rangle$, which follows the stochastic equation

$$
d \vert \psi \rangle = -\left( i H + \frac{\gamma}{2} \sum_i \left( a_i^\dagger a_i - 2 \langle a_i^\dagger \rangle a_i + \vert \langle a_i \rangle \vert^2 \right) \right) \vert \psi \rangle\thinspace dt + \sqrt{\gamma} \sum_i \left( a_i - \langle a_i \rangle \right) \vert \psi \rangle\thinspace dZ_i^\ast
$$

with complex noise $dZ_i$. Each solution is a trajectory. The mean over all trajectories obeys the master equation of the cavities. The paper writes the state as a sum of $N_c$ Gaussian wave packets,

$$
\psi(x) = \sum_{k=1}^{N_c} C_k \nu_k\thinspace e^{-(x - q_k)^T A_k (x - q_k) + i p_k^T (x - q_k)}, \qquad A_k = \mathrm{diag}(\lambda_k) + \Lambda_k \Lambda_k^T ,
$$

where $x$ are the positions of the $N$ oscillators, $\nu_k$ normalizes a packet, and $\Lambda_k$ is an $N \times K$ matrix. At every time step, the change of $\vert \psi \rangle$ is projected onto the changes that the parameters $C_k$, $q_k$, $p_k$, $\lambda_k$ and $\Lambda_k$ can produce. The paper calls the method sVMG, and GTA for $N_c = 1$.

The figures show the population $\langle n_\pi \rangle = \langle a_\pi^\dagger a_\pi \rangle$ of the mode $a_\pi = N^{-1/2} \sum_i (\pm 1) a_i$, whose sign alternates between neighbors. In mean-field theory (MF), there is a range of $F$ in which one sublattice is brighter than the other, and $\langle n_\pi \rangle / N$ is not zero there.

- Fig. 2(a) shows $\langle n_\pi \rangle$ along one trajectory of two cavities (a dimer) for $U = 2 \gamma$, $J = -2.5 \gamma$, $\Delta = -1.4 \gamma$ and $F = 3 \gamma$, for four packets and for the exact state with the same noise. Fig. 2(b) shows the relative errors for 1, 2, 4 and 6 packets.
- Fig. 2(c, d) shows averages in the stationary state of the dimer against $F$: $\langle n_\pi \rangle$, and the entropy $S_2 = -\ln \mathrm{tr}\thinspace \rho_1^2$ of one cavity with the density matrix $\rho_1$. It compares six packets, one packet and the exact values, and for $\langle n_\pi \rangle$ also the truncated Wigner approximation (TWA).
- Fig. 2(e, f) shows the same averages for the drive $F \sqrt{\mathcal N}$ and the interaction $U / \mathcal N$. They approach mean-field theory when $\mathcal N$ grows.
- Fig. 3(a, b) shows the populations of both sublattices along one trajectory of a ring of 36 cavities and of a $6 \times 6$ square lattice with periodic boundaries, for $U = \gamma$, $z J = -2.5 \gamma$, $\Delta = -1.4 \gamma$ and $F = 4 \gamma$, where $z$ is the number of neighbors.
- Fig. 3(c, d) shows the stationary $\langle n_\pi \rangle / N$ of rings and of square lattices against $F$, and Fig. A1 shows it at $F = 3.8 \gamma$ against the number of packets.

Fig. 1 is a drawing.

~~~sh
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --shard 0 4      # compute a quarter of the trajectories
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --stage collect  # write the data and draw the figures
~~~

On an NVIDIA A100, the runs for Figs. 2 and 3(a, b) took 0.3 hours and those of the table `lattices.csv` 16 hours. With `--figures lattices`, the script computes only the runs of this table.

Our figures have the layout of the published ones: [2](fig_2609_2_dimer.pdf), [3](fig_2609_3_lattices.pdf) and [A1](fig_2609_A1_convNc.pdf).

| File in `data_2609/` | Content |
|---|---|
| `fig2*.nc`, [`fig3ab_single_lattices.nc`](data_2609/fig3ab_single_lattices.nc), [`fig3cd_mean_field.nc`](data_2609/fig3cd_mean_field.nc) | Figs. 2 and 3(a, b), and the mean-field curve of Fig. 3(c, d) |
| [`lattices.csv`](data_2609/lattices.csv) | Our symbols of Figs. 3(c, d) and A1, the same curves for one packet, exact values for four sites, and calculations with other settings |
| [`published.csv`](data_2609/published.csv) | The published values, which [`digitize_2609_30225.py`](digitize_2609_30225.py) reads from the vector graphics |
| [`agreement.csv`](data_2609/agreement.csv) | Differences between the published values and ours |
| `fig3cd_1d_*.nc`, `fig3cd_2d_*.nc`, `figA1_*.nc`, `a1*.nc`, `dtconv_*.nc`, [`summary.csv`](data_2609/summary.csv), [`paper_readings.csv`](data_2609/paper_readings.csv), `*.json` | Older calculations, which the benchmark page describes (see [below](#differences-from-the-benchmark-page)) |

## Method

**Trajectories.** [`evolve_trajectory`](../../src/gaussianx/models/vmg_trajectories.py) integrates the projected equation with the Euler–Heun method, as the paper does. Several packets can represent nearly the same state, and then the metric of the parameters is nearly singular. As in the paper, we add a small number $\epsilon$ to its diagonal. A step that would change a width by more than 0.35 or a center by more than 2 is scaled down as a whole, together with its noise. If a packet could not be normalized after a step, its widths change by a smaller fraction.

**Exact values.** For the dimer, `exact_fock_sse` integrates the stochastic equation with 16 number states per cavity. For four sites, `exact_fock_lindblad` integrates the master equation with eight number states per cavity. Nine would change $\langle n_\pi \rangle / N$ at $F = 4.4 \gamma$ by 0.0002.

**Averages.** We average over a time interval in the stationary state and over the trajectories. All errors are standard errors over the trajectories.

| Figure | Method | Trajectories for each point | $\gamma\thinspace \delta t$ | Interval of $\gamma t$ | $\epsilon$ |
|---|---|---:|---:|---|---:|
| 2(c, d) | six packets | 24 | 0.0025 | 10 to 40 | $10^{-7}$ |
| 2(c, d) | one packet | 32 | 0.0025 | 10 to 40 | $10^{-7}$ |
| 2(c, d) | exact | 1024 | 0.001 | 10 to 40 | |
| 2(c) | TWA | 1024 | 0.005 | 10 to 30 | |
| 2(e, f) | four packets for $\mathcal N \le 64$, else two | 16 | 0.008 | 9.6 to 32 | $10^{-7}$ |
| 3(c, d), A1 | up to four packets, $K = 2$ | 256 for four sites, else 128 | 0.005 | 60 to 120 | $10^{-6}$ |

## Settings that the paper does not state

The paper gives the range $10^{-12}$ to $10^{-6}$ for $\epsilon$, and the time step $10^{-4} / \gamma$ for Fig. 2(a). It does not give the other time steps, the numbers of trajectories, the time intervals of the averages, or the packets at the beginning.

**Number of packets in Fig. 3(c, d).** The text says that at most four packets and $K = 2$ are used. At $F = 3.8 \gamma$, the published value of the ring of 32 sites is 0.0786. This is the value for four packets in Fig. A1, which has 0.0945, 0.0789 and 0.0769 for one, two and three. We use four packets for all curves.

**Packets at the beginning.** We begin with packets close to the vacuum. A packet whose weight $\vert C_k \vert^2$ is much smaller than $\epsilon$ hardly follows the state at first, and can lose its weight for good. This happened in our older calculations, in which all packets except the first one had weights of about $10^{-8}$. The table compares both choices at $F = 3.8 \gamma$. It counts the packets with more than 1% of the largest weight, averaged over the trajectories and the time.

| Lattice | $N_c$ | Published | Weights of order one | Packets left | Weights of about $10^{-8}$ | Packets left |
|---|---:|---:|---:|---:|---:|---:|
| $6 \times 6$ | 1 | 0.2105 | 0.2178(27) | 1.0 |  |  |
| $6 \times 6$ | 2 | 0.1856 | 0.2125(34) | 2.0 | 0.2209(24) | 1.0 |
| $6 \times 6$ | 3 | 0.1837 | 0.2058(32) | 2.9 | 0.2133(30) | 1.0 |
| $6 \times 6$ | 4 | 0.1853 | 0.1831(38) | 3.7 | 0.2168(30) | 1.3 |
| $6 \times 6$ | 6 |  | 0.1746(40) | 5.9 |  |  |
| Ring of 32 sites | 1 | 0.0945 | 0.1067(60) | 1.0 |  |  |
| Ring of 32 sites | 2 | 0.0789 | 0.0793(47) | 2.0 | 0.0882(52) | 1.9 |
| Ring of 32 sites | 3 | 0.0769 | 0.0741(40) | 2.9 | 0.0830(46) | 2.8 |
| Ring of 32 sites | 4 | 0.0786 | 0.0691(35) | 3.6 | 0.0826(47) | 3.5 |
| Ring of 32 sites | 6 |  | 0.0730(38) | 4.1 |  |  |

On the $6 \times 6$ lattice nearly all further packets of small weight were lost, so that the population stays close to that of one packet. All our figures use weights of order one. With them, six packets instead of four change the values in the table by less than two standard errors.

**Time step and $\epsilon$.** This table shows $\langle n_\pi \rangle / N$ of four sites with four packets at $F = 3.8 \gamma$. The exact value is 0.2847.

| $\epsilon$ | $\gamma\thinspace \delta t = 0.005$ | $\gamma\thinspace \delta t = 0.0025$ | $\gamma\thinspace \delta t = 0.00125$ | $\gamma\thinspace \delta t = 0.000625$ |
|---|---:|---:|---:|---:|
| $10^{-6}$ | 0.2807(18) |  | 0.2772(17) |  |
| $10^{-8}$ | 0.2453(17) | 0.2614(16) | 0.2675(18) | 0.2754(18) |
| $10^{-10}$ | 0.2413(18) | 0.2544(25) | 0.2574(25) | 0.2588(28) |

A smaller $\epsilon$ needs smaller time steps. Otherwise more steps exceed the limits above and are scaled down, and the averages are too small. In a test with $\epsilon = 10^{-10}$ and $\gamma\thinspace \delta t = 0.005$ this happened in 8% of the steps, and with $\epsilon = 10^{-6}$ in none.

## Comparison with the published figures

The table shows the root mean square and the largest value of the differences from the published symbols, and how many differences are within two of our standard errors. The errors of the published values are unknown.

| Figure | Values | Points | Within two errors | Root mean square | Largest |
|---|---|---:|---:|---:|---:|
| 2(c) | exact | 16 | 16 | 0.0009 | 0.0018 |
| 2(c) | six packets | 16 | 16 | 0.0065 | 0.0113 |
| 2(c) | one packet | 16 | 14 | 0.0049 | 0.0178 |
| 2(c) | TWA | 16 |  | 0.0083 | 0.0177 |
| 2(d) | exact | 16 | 15 | 0.0005 | 0.0011 |
| 2(d) | six packets | 16 | 16 | 0.0014 | 0.0022 |
| 2(d) | one packet | 16 | 15 | 0.0004 | 0.0015 |
| 2(e) | $\mathcal N = 8$ to 1024 | 64 |  | 0.0111 | 0.0283 |
| 2(f) | $\mathcal N = 8$ to 1024 | 64 |  | 0.0048 | 0.0114 |
| 3(c) | ring of 4 sites | 10 | 7 | 0.0019 | 0.0028 |
| 3(c) | ring of 8 sites | 10 | 5 | 0.0042 | 0.0100 |
| 3(c) | ring of 16 sites | 10 | 5 | 0.0027 | 0.0054 |
| 3(c) | ring of 32 sites | 7 | 3 | 0.0046 | 0.0095 |
| 3(d) | $2 \times 2$ lattice | 10 | 6 | 0.0015 | 0.0029 |
| 3(d) | $4 \times 4$ lattice | 10 | 8 | 0.0023 | 0.0053 |
| 3(d) | $6 \times 6$ lattice | 8 | 3 | 0.0052 | 0.0094 |
| A1 | ring of 32 sites | 4 | 2 | 0.0079 | 0.0122 |
| A1 | $6 \times 6$ lattice | 4 | 1 | 0.0178 | 0.0270 |
| 2(e, f), 3(c, d) | mean-field lines | 217 |  | 0.0002 | 0.0015 |

**Single trajectories, Fig. 2(b).** The errors depend on the noise. We calculated the median error for times above $0.5 / \gamma$ with 32 other realizations of the noise. It lies between 0.34 and 0.75 for one packet, 0.016 and 0.092 for two, 0.0009 and 0.020 for four, and 0.0003 and 0.0053 for six. The published curves have the medians 0.63, 0.079, 0.0078 and 0.0002, and ours 0.44, 0.020, 0.0011 and 0.0010.

**Four sites.** Our values for four packets are up to 2.3% smaller than the exact ones, which is more than the statistical errors. For $F \ge 3.2 \gamma$, the published values are also smaller than the exact ones, by 0.7 to 1.8%. The time step is not the reason, since a quarter of it changes nothing at $F = 4.4 \gamma$ and $6 \gamma$. More packets help. At $F = 3.8 \gamma$, one, two, three, four and six packets give 0.213, 0.272, 0.271, 0.281 and 0.286 with errors of 0.002, and the exact value is 0.285.

**Larger lattices.** About half of the differences in Fig. 3(c, d) are larger than two of our errors. The largest relative ones are at $F \ge 4.8 \gamma$ on the $6 \times 6$ lattice, and at $F = 3.2 \gamma$ for the ring of 32 sites. The published values for $6 \times 6$ sites at $F / \gamma = 4.8$, 5.4 and 6 are 0.0549, 0.0248 and 0.0141. Four packets give 0.0643(13), 0.0304(5) and 0.0192(2), and one packet gives 0.0556(12), 0.0234(5) and 0.0141(2), which is much closer.

**Open question: two and three packets on the $6 \times 6$ lattice.** In Fig. A1, the published values for two and three packets are 0.1856 and 0.1837, as for four packets. Ours are 0.2125(34) and 0.2058(32). They are closer to our value for one packet, 0.2178(27), than to that for four, 0.1831(38), although almost no packet is lost. Two packets that begin farther apart (`pos_spread=0.5` and 1.5 in the place of 0.05) give 0.2086(31) and 0.2193(23).

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/) describes older calculations for Figs. 3(c, d) and A1. Their data are in the files of the last row of the table above. The script that wrote them is in the commit [`a1d11209`](https://github.com/LionSR/gaussianx/tree/a1d11209/benchmarks/vmg_trajectories). The present script contains the same calculations. We repeated eight of the files with it. Their differences come from rounding errors, which grow along single trajectories.

- Its Fig. 3(c, d) has two packets and 32 trajectories for each point.
- All packets except the first one begin with weights of about $10^{-8}$, and on the $6 \times 6$ lattice most of them are lost, as explained above. This is why the page finds that the population falls more slowly with the number of packets than in the paper.
- The page finds smaller populations for every smaller $\epsilon$ and concludes that $\epsilon = 10^{-6}$ is too large. Its time step $0.005 / \gamma$ is too large for the smaller $\epsilon$, as the second table above shows for four sites.
- It has no exact values for lattices.
- Its published values were read from the figures by eye (`paper_readings.csv`).
