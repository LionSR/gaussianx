# Bosonic states as sums of Gaussians

Cat states, number states and the grid states of quantum error correction are not Gaussian, but sums of Gaussians describe them. The scripts in this folder use sums of Gaussian Wigner functions (`gaussianx.vqs.WignerGaussianSum`), also for mixed states, and superpositions of pure Gaussian states (`gaussianx.vqs.GaussianSum`).

| Script | Content | Data |
|---|---|---|
| [reproduce_2103_05530.py](reproduce_2103_05530.py), [figures_2103.py](figures_2103.py) | Bosonic qubits in optical circuits, [`arXiv:2103.05530`](https://arxiv.org/abs/2103.05530): Figs. 5 and 7–17, Table I | [data_2103/](data_2103/), `fig*_2103_*.pdf` |
| [reproduce_2507_14076.py](reproduce_2507_14076.py), [figures_2507.py](figures_2507.py), [exact_lattices.py](exact_lattices.py), [digitize_2507_14076.py](digitize_2507_14076.py) | Light in driven, lossy cavities, [`arXiv:2507.14076`](https://arxiv.org/abs/2507.14076): Figs. 2–4 and 6–8 | [data_2507/figures/](data_2507/figures/), `fig_2507_*.pdf` |
| [run_boson_tdvp.py](run_boson_tdvp.py) | Time evolution of superpositions, compared with exact results | [summary.csv](summary.csv), [kerr_trajectories.csv](kerr_trajectories.csv), [bose_hubbard_trajectories.csv](bose_hubbard_trajectories.csv), [fig1_boson_multi_gaussian_tdvp.pdf](fig1_boson_multi_gaussian_tdvp.pdf) |

The benchmark pages [Bosonic qubits in phase space](../../docs/benchmarks/lcgs/bourassa_2021_bosonic.yml) and [Light in driven, lossy cavities](../../docs/benchmarks/lcgs/tosca_2025_vmg.yml) compare the results with the papers.

## Bosonic qubits in optical circuits

J. E. Bourassa et al., *Fast Simulation of Bosonic Qubits via Gaussian Functions in Phase Space*, PRX Quantum 2, 040315 (2021). The script needs `gaussianx[benchmarks]` and QuTiP.

```sh
.venv/bin/python benchmarks/lcgs_boson/reproduce_2103_05530.py                   # less than a minute
.venv/bin/python benchmarks/lcgs_boson/reproduce_2103_05530.py --stage collect   # writes data_2103/ and the figures
```

`--cluster` takes 1,500 instead of 500 samples for Figs. 14, 16 and 17 and a finer grid for Fig. 14; `--stage collect` needs the same option to find these runs. `--stage plot` only draws the figures from the stored data.

The files in `data_2103/` come from an earlier version of the script. The present one gives the same results: whatever is not sampled agrees within $5\times 10^{-5}$. The samples in Figs. 10, 14, 16 and 17 are drawn in another way and agree within their statistical errors.

## Light in driven, lossy cavities

J. Tosca, F. Carnazza, L. Giacomelli and C. Ciuti, *Variational Multi-Gaussian Phase-Space Bosonic Dynamics via Automatic Differentiation*, Phys. Rev. X 16, 031077 (2026), [arXiv:2507.14076v2](https://arxiv.org/abs/2507.14076v2), study cavities in which photons interact, enter in pairs, and are lost. The Hamiltonian of $M$ cavities is

$$
H = \sum_j \left( -\Delta a_j^\dagger a_j + \frac{U}{2} a_j^{\dagger 2} a_j^2 + \frac{G}{2} a_j^{\dagger 2} + \frac{G^\ast}{2} a_j^2 \right) - \frac{J}{z} \sum_{\langle i, j \rangle} (a_i^\dagger a_j + a_j^\dagger a_i) .
$$

$\Delta$ is the detuning, $U$ the interaction of the photons in one cavity, $G$ the drive, and $J / z$ the hopping between a cavity and each of its $z$ neighbors. Every cavity loses single photons at the rate $\gamma$ and pairs of photons at the rate $\eta$ (jump operators $\sqrt \gamma\thinspace a_j$ and $\sqrt \eta\thinspace a_j^2$). The paper writes the Wigner function of the density matrix as a sum of $N_G$ Gaussians $g(\xi; \mu, \Sigma)$ with the complex centers $\mu_k$ and $-\mu_k$,

$$
W(\xi) = \sum_{k=1}^{N_G / 2} c_k\thinspace \mathrm{Re} \left( g(\xi; \mu_k, \Sigma_k) + g(\xi; -\mu_k, \Sigma_k) \right), \qquad \xi = (q_1, \ldots, q_M, p_1, \ldots, p_M) .
$$

At every moment, the change of $W$ that the master equation gives is projected onto the changes that the parameters $\theta = (c_k, \mu_k, \Sigma_k)$ can produce. This gives the linear equations $(T + \lambda) \dot \theta = V$, in which a small number $\lambda$ on the diagonal keeps the metric $T$ invertible.

- Fig. 2 shows the Wigner function of one cavity at $\eta t = 5$ for $\gamma = \Delta = 0$ and $G = (3 + 3i) \eta$, from the exact density matrix and from 32 Gaussians, and the difference of both.
- Fig. 3 shows the number of photons and the parity $\Pi = (-1)^{a^\dagger a}$ of one cavity against time for $\eta = 0$, $U = 0.2 \gamma$, $\Delta = 0.1 \gamma$ and $G = (0.3 + 0.3i) \gamma$, and the relative error of the parity for 6, 12 and 24 Gaussians.
- Fig. 4 shows the stationary state of a ring of three cavities without hopping for $\Delta = 0$, $\eta = \gamma$, $U = 10 \gamma$ and $\kappa = 2 \gamma$, $4 \gamma$ and $8 \gamma$, in which neighbors also lose photons together with the jump operators $\sqrt \kappa\thinspace (a_j + a_{j+1})$. It shows the number of photons $N$ in a cavity and the coherence $g^{(1)}_{1,2} = \langle a_1^\dagger a_2 \rangle / N$ against $G$, exact and from 128 Gaussians.
- Fig. 6 shows the parity $\Pi = (-1)^{\sum_j a_j^\dagger a_j}$ of $L \times L$ square lattices with periodic boundaries in the stationary state against $G$, for $\Delta = -20 \gamma$, $\eta = \gamma$, $U = 40 \gamma$, $J = 20 \gamma$ and 16 Gaussians. Fig. 6(a) compares $L = 6$ with the corner-space renormalization of another paper. Fig. 6(c) rescales both axes with the critical exponents of the Ising model in two dimensions of space and one of time, and the critical drive $G_c = \gamma$.
- Fig. 7 shows the number of photons on the $12 \times 12$ lattice against time, from a displaced start.
- Fig. 8 shows how the parity approaches its stationary value $\Pi_\mathrm{ss}$ at $G = \gamma$, and the rate of this approach against $G$, which the paper also calls $\lambda$.

Figs. 1 and 5 are drawings.

```sh
.venv/bin/python benchmarks/lcgs_boson/reproduce_2507_14076.py --shard 0 8         # compute an eighth of the runs
.venv/bin/python benchmarks/lcgs_boson/reproduce_2507_14076.py --stage collect     # write the tables and draw the figures
```

On a V100 or P100 card, a lattice takes 1 to 15 minutes, a ring 1 to 44 minutes, and all of them together about 18 hours. Each of the other runs takes at most four minutes on a CPU.

Our figures have the layout of the published ones: [2](fig_2507_fig2.pdf), [3](fig_2507_fig3.pdf), [4](fig_2507_fig4.pdf), [6](fig_2507_fig6.pdf), [7](fig_2507_fig7.pdf) and [8](fig_2507_fig8.pdf).

| Table in `data_2507/figures/` | Content |
|---|---|
| [`fig2.nc`](data_2507/figures/fig2.nc), `fig3.csv`, `fig4_*.csv`, `fig6.csv`, `fig7.csv`, `fig8_decay.csv`, `fig8_rates.csv` | Our values in the figures |
| [`starts.csv`](data_2507/figures/starts.csv) | Errors of all random starts of Figs. 2 and 3 |
| [`fig8_starts.csv`](data_2507/figures/fig8_starts.csv) | The curve for $L = 12$ in Fig. 8(a) for three other random starts |
| [`small_lattices.csv`](data_2507/figures/small_lattices.csv) | Parity of lattices with $L = 3$ to 5 in the exact state and from 16 Gaussians |
| [`published.csv`](data_2507/figures/published.csv) | The published points, which [`digitize_2507_14076.py`](digitize_2507_14076.py) reads from the vector graphics |
| [`agreement.csv`](data_2507/figures/agreement.csv) | Differences between the published points and ours |

### Method

**Equations of motion.** [`evolve_wigner_vmg`](../../src/gaussianx/models/wigner_vmg.py) integrates the equations with a Runge–Kutta method whose steps adapt to a given error. In the lattices, every $\Sigma_k$ consists of one $2 \times 2$ block per cavity. The overlap of two Gaussians is then a product over the cavities, and $T$ is the sum of blocks that belong to one cavity and of a matrix of low rank, so that the equations are solved without forming $T$. For the 6920 parameters of the $12 \times 12$ lattice, one evaluation of $\dot \theta$ takes 0.15 s on 18 CPU cores, where the solution with the whole matrix takes 2.6 s, and 5 ms on a V100 card. The ring has full covariances and uses the whole matrix.

**Exact values.** For one cavity, QuTiP integrates the master equation with 100 number states. For the ring and for small lattices, [`exact_lattices.py`](exact_lattices.py) finds the stationary density matrix $\rho$ with a largest number of photons (24 on the ring, 6, 5 and 4 on the lattices with $L = 3$, 4 and 5). In the stationary state $\rho$ does not change, so that

$$
K \rho + \rho K^\dagger = \sum_\mu J_\mu \rho J_\mu^\dagger, \qquad K = iH + \frac{1}{2} \sum_\mu J_\mu^\dagger J_\mu ,
$$

where $J_\mu$ are the jump operators. For a given $\rho$ on the right-hand side, this is a linear equation for a new matrix on the left-hand side, and Arnoldi's method finds the $\rho$ that this map leaves unchanged. In the basis of plane waves $\rho$ has one block for every total momentum and parity. The two largest numbers of photons have a probability below $7 \times 10^{-8}$ on the ring, and at most $10^{-5}$, 0.0024 and 0.024 on the lattices with $L = 3$, 4 and 5. For $L = 4$, a limit of four instead of six photons changes the parity by 0.0003 at $G = \gamma$ and by 0.0023 at $G = 1.5 \gamma$.

### Settings that we inferred

**Interaction in Fig. 2.** The caption states $U = \eta$. The published picture belongs to $U = 2 \eta$. We read the Wigner function along both axes from the colors of Fig. 2(a). It differs from our exact result by at most 0.021 for $U = 2 \eta$, and by up to 0.17 for $U = \eta$.

**Start.** All Gaussians begin next to the vacuum, with random parameters in the ranges of Appendix D. Figs. 7 and 8 begin from the state that the appendix calls $W_{\mathrm{init},1}$, with displacements between 0.13 and 0.14. This gives 2.6 photons on the $12 \times 12$ lattice, while the published curves begin at 0.61. Displacements between 0.062 and 0.067, about half of the stated ones, give the published value, and we use these.

**Axes.** The time axis of Fig. 3 shows $\gamma t / 100$. The vertical axis of Fig. 7 shows the number of photons on the whole lattice, while the text defines the mean per cavity. The curves of Fig. 8(a) have the value one at $\gamma t = 1$, where the label of the axis says $\gamma t = 2$.

**Regularization and steps.** The paper gives the typical values $\lambda = 10^{-12}$ for one cavity and $10^{-10}$ for the lattices, but no value for the ring, no integrator and no time step. With a small $\lambda$ the adaptive steps can become extremely short. We proceed as follows.

- One cavity: for 6, 12 and 24 Gaussians $\lambda = 10^{-6}$, $10^{-8}$ and $10^{-10}$, and $10^{-10}$ in Fig. 2. These are the smallest powers of ten for which all 16 random starts finish.
- Lattices: $\lambda = 10^{-10}$. An interval of $5 / \gamma$ that needs more than 5,000 steps is repeated with a ten times larger $\lambda$, and the next interval begins with $10^{-10}$ again.
- Ring: $\lambda = 10^{-7}$, and the same rule for intervals of $0.25 / \gamma$ and 2,000 steps.

`fig4_gaussians.csv` and `fig6.csv` contain the largest $\lambda$ of every run. It was raised in 10 of the 60 runs of the ring, to $10^{-5}$ at most, and in 13 of the 150 runs in `fig6.csv`, to $10^{-8}$ at most.

**Stationary values.** They are means over the last quarter of the evolution. The final times are those of the paper for the lattices ($20 / \gamma$ for $L = 5$ to $120 / \gamma$ for $L = 10$ and 12) and $40 / \kappa$ for the ring.

**Decay rates in Fig. 8(b).** The paper does not state which times enter the fit. We fit one exponential function and a constant to the whole evolution of the parity from the displaced start.

### Comparison with the published figures

The table compares the published values with ours. Where a figure has several curves, the median is that of the curve with the largest one.

| Figure | Curves | Points | Median difference | Largest difference |
|---|---|---|---|---|
| 2(a), exact, $U = 2 \eta$ | 2 | 122 | 0.0040 | 0.020 |
| 2(a), exact, $U = \eta$ | 2 | 122 | 0.017 | 0.17 |
| 3(a), photons | 1 | 50 | $7.4 \times 10^{-5}$ | 0.0014 |
| 3(b), parity | 1 | 100 | $4.6 \times 10^{-5}$ | 0.0018 |
| 4(a), $N$, exact | 3 | 60 | $1.8 \times 10^{-5}$ | 0.0037 |
| 4(a), $N$, Gaussians | 3 | 60 | $6.3 \times 10^{-4}$ | 0.0048 |
| 4(b), $g^{(1)}_{1,2}$, exact | 3 | 60 | $2.7 \times 10^{-6}$ | $2.5 \times 10^{-5}$ |
| 4(b), $g^{(1)}_{1,2}$, Gaussians | 3 | 60 | 0.0020 | 0.022 |
| 6(b), parity | 5 | 75 | 0.0082 | 0.034 |
| 7, photons | 11 | 672 | 0.043 | 0.17 |
| 8(a), distance from the stationary parity | 5 | 339 | 0.37 | 0.44 |
| 8(b), rate in units of $\gamma$ | 5 | 90 | 0.18 | 3.9 |

**One cavity.** The errors of the sums of Gaussians depend on the random start. In Fig. 2, the largest error of the Wigner function with 32 Gaussians lies between $2 \times 10^{-6}$ and $2 \times 10^{-4}$ for our 16 starts, with the median $4 \times 10^{-5}$. The published one is $1.4 \times 10^{-4}$. In Fig. 3(c), the medians over time of the relative error of the parity are as follows. Our figures show the start with the median error.

| Gaussians | Smallest of 16 starts | Median | Largest | Published |
|---|---|---|---|---|
| 6 | $5.6 \times 10^{-4}$ | $7.3 \times 10^{-3}$ | $2.1 \times 10^{-2}$ | $3.6 \times 10^{-3}$ |
| 12 | $4.4 \times 10^{-6}$ | $1.2 \times 10^{-4}$ | $1.1 \times 10^{-3}$ | $1.8 \times 10^{-4}$ |
| 24 | $9.6 \times 10^{-7}$ | $6.0 \times 10^{-6}$ | $1.4 \times 10^{-5}$ | $2.2 \times 10^{-6}$ |

**Ring.** With 128 Gaussians, $N$ agrees with the exact value within 1% at all 60 points. The coherence $g^{(1)}_{1,2}$ agrees within 1.6%, except for $\kappa = 2 \gamma$ and $G = 20 \gamma$, where it is −0.314 instead of −0.336. At this point it depends on the random start: three other starts gave −0.333, −0.324 and −0.322.

**Parity of the lattices.** Of the 75 published values in Fig. 6(b), 59 agree with ours within 0.01 and 70 within 0.02. The largest difference is 0.034, for $L = 12$ and $G = 1.4 \gamma$. For $L = 5$ and $G \geq 0.9 \gamma$, our values lie 0.012 to 0.030 below the published ones. The displaced starts lead to the same parities as the starts next to the vacuum, with a median difference of 0.002 and a largest one of 0.026.

**Repeated runs.** The small $\lambda$ amplifies rounding errors, so that a repeated run does not give the same digits. We calculated four lattices and two rings again on a V100 and on a P100 card. The parities differ from those in `fig6.csv` by up to 0.006, most for $L = 6$ and $G = \gamma$. For the rings, $N$ and $g^{(1)}_{1,2}$ differ from `fig4_gaussians.csv` by at most 0.0003 and 0.0008.

**Accuracy of 16 Gaussians.** For $L = 3$ and 4, the parity from 16 Gaussians deviates from the exact one by at most 0.005 and 0.015. For $L = 5$ and $G = 0.5 \gamma$, $\gamma$ and $1.5 \gamma$, the exact values are 0.936, 0.774 and 0.585, the published ones 0.933, 0.776 and 0.581, and ours 0.933, 0.763 and 0.552. At the two larger drives the published ones are closer to the exact ones. Our values for $L = 5$ depend on $\lambda$: a test at $G = \gamma$ with $\lambda = 10^{-6}$ gave 0.775.

**Approach to the stationary state.** In Fig. 8(a) the curves for $L = 10$ and 12 differ most from the published ones. The curve for $L = 12$ depends on the random start. For four starts, its largest value lies between 1.65 and 2.11, and its value at $\gamma t = 9$ between 0.20 and 0.81. The published curve has the largest value 1.26, below all of ours, and ends at 0.36.

In Fig. 8(b) our rates are within 19% of the published ones for $G \leq 0.6 \gamma$, and they have about the same size for $G \geq \gamma$ (0.5 to 1.2 times the published ones). In between, both curves drop, ours at a drive that is smaller by $0.05 \gamma$ to $0.1 \gamma$ and within one step of $0.05 \gamma$. In our runs the drop has a simple reason. The parity relaxes in two stages, which also show up in Fig. 7. For $G = 0.7 \gamma$, for instance, the number of photons first falls from 0.61 to 0.14 until $\gamma t = 2.2$, and then grows slowly to 0.21 at $\gamma t = 20$. At weak drive a single exponential function follows the first stage, and at strong drive the second one.

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/) describes older calculations. Their data are in [`data_2507/`](data_2507/), and the script that wrote them is in the commit [`d27683ac`](https://github.com/LionSR/gaussianx/tree/d27683ac/benchmarks/lcgs_boson).

- Fig. 2 has the stated interaction $U = \eta$ there.
- Fig. 4 has 12 Gaussians there, which start close to the expected state and evolve for a time of $2.5 / \gamma$, and the exact states have at most 11 photons. The page reports that a start next to the vacuum leads to positive $g^{(1)}_{1,2}$ at strong drive. With 128 Gaussians, all our runs from there reach the negative values of the exact state.
- Figs. 6 to 8 have lattices with $L = 2$ to 4 and 8 Gaussians there.
- In Fig. 7 the page reads the published axis as the number of photons in one cavity, and the calculation starts from a displacement of 0.78.

## Time evolution of superpositions

`run_boson_tdvp.py` evolves superpositions of $M$ coherent or squeezed states with `driver.RealTime` and compares them with the exact evolution in Fock space. The integrator is the Gauss–Legendre method of fourth order. The regularization of the equations of motion ($10^{-6}$) keeps the energy conserved.

```sh
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --workers 4      # about two minutes
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --stage collect  # writes the tables and the figure
```

The exact evolution starts from a coherent state. The $M$ states of the superposition start on a circle around it (one circle per site), with the amplitudes that give the largest overlap. The radii were set by hand for every $M$ and not scanned. The fidelity is $|\langle\Psi_\mathrm{exact}|\Psi\rangle|^2$.

### Collapse and revival of a Kerr oscillator

$$
H = \omega\thinspace n + \frac{U}{2}\thinspace n (n - 1), \qquad \omega = 1, \quad U = 0.5, \quad \alpha = 1.2.
$$

The interaction spreads the phase of the coherent state, so $\langle x \rangle$ collapses. At half the revival time $T_\mathrm{rev} = 2\pi/U$ the state is a cat state, and at $T_\mathrm{rev}$ the coherent state returns. A single Gaussian state misses all of this and keeps oscillating. The evolution takes steps of $0.0008$ up to $0.9986\thinspace T_\mathrm{rev}$, and the exact reference has at most 29 photons.

| $M$ | Fidelity at the start | Lowest fidelity | Fidelity at the end | Largest change of the energy |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.0040 | 0.0040 | $3\times 10^{-14}$ |
| 4 | 0.99984 | 0.9766 | 0.9766 | $2\times 10^{-9}$ |
| 6 | 0.9999997 | 0.9995 | 0.9998 | $7\times 10^{-10}$ |
| 8 | 0.9999999 | 0.9992 | 0.9993 | $2\times 10^{-10}$ |

### Tunneling between two sites

$$
H = -J\thinspace (b_0^\dagger b_1 + b_1^\dagger b_0) + \frac{U}{2} \sum_i n_i (n_i - 1), \qquad J = 1, \quad U = 0.8.
$$

At the start site 0 is in the coherent state with $\alpha = 1.2$ and site 1 is empty. The bosons tunnel back and forth, and the interaction damps the oscillation. The evolution takes steps of $0.005$, and the exact reference has at most 11 bosons per site.

| $M$ | States | Fidelity at the start | Lowest fidelity up to $Jt = 10$ | Largest error of $\langle n_0 - n_1 \rangle$ | Largest change of the energy |
|---:|---|---:|---:|---:|---:|
| 1 | coherent | 1 | 0.064 | 1.48 | $5\times 10^{-12}$ |
| 4 | coherent | 0.9915 | 0.584 | 0.66 | $2\times 10^{-8}$ |
| 4 | squeezed | 0.9915 | 0.907 | 0.14 | $7\times 10^{-8}$ |
| 8 | coherent | 0.9999 | 0.937 | 0.12 | $4\times 10^{-7}$ |

With $M = 4$, squeezed states come close to twice as many coherent states, although they start with the lower fidelity.
