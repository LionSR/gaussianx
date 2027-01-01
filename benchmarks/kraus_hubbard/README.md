# Gaussian and quartet states of the Hubbard model

This folder repeats the calculations of three papers by C. V. Kraus and coauthors.

| States | Paper | Script |
| --- | --- | --- |
| [Gaussian states of a square lattice](#gaussian-states-of-the-hubbard-model-arxiv10055284) | [arXiv:1005.5284v2](https://arxiv.org/abs/1005.5284v2) | [`reproduce_1005_5284.py`](reproduce_1005_5284.py) |
| [Quartet states of a square lattice](#quartet-states-of-the-hubbard-model-arxiv13054577) | [arXiv:1305.4577v2](https://arxiv.org/abs/1305.4577v2) | [`reproduce_1305_4577.py`](reproduce_1305_4577.py) |
| [Gaussian states of a ring in which spins flip](#spin-flips-on-a-ring-of-four-sites-arxiv12063102) | [arXiv:1206.3102v2](https://arxiv.org/abs/1206.3102v2) | [`reproduce_1206_3102.py`](reproduce_1206_3102.py) |

The scripts need the extra `benchmarks`. The one for the ring also needs QuTiP. The scripts [`density_bounds.py`](density_bounds.py), [`open_square.py`](open_square.py), [`population_bounds.py`](population_bounds.py), [`repulsive_bounds.py`](repulsive_bounds.py) and [`trap_bounds.py`](trap_bounds.py) prove bounds with interval arithmetic and need the extra `certify`.

The tables `published_*.csv` hold points of the published figures with their reading errors. The scripts `digitize_*.py` read them from the figures in the TeX source of a paper, which arXiv offers for download. They need the extra `digitize`:

~~~sh
python benchmarks/kraus_hubbard/digitize_1005_5284.py <folder of the TeX source>
~~~

## Gaussian states of the Hubbard model (arXiv:1005.5284)

This section repeats Table I and Figs. 2 to 24 of C. V. Kraus and J. I. Cirac, _New J. Phys._ **12**, 113004 (2010), [arXiv:1005.5284v2](https://arxiv.org/abs/1005.5284v2). The paper studies the Hubbard model

$$
H=\sum_{\langle x,y\rangle,\sigma}\left(a^\dagger_{x\sigma}a_{y\sigma}+a^\dagger_{y\sigma}a_{x\sigma}\right)+u\sum_x\left(n_{x\uparrow}-\frac12\right)\left(n_{x\downarrow}-\frac12\right)+\mu\sum_{x,\sigma}n_{x\sigma}
$$

with equal numbers of up and down spins. The hopping is the unit of energy, and its sign changes only the momenta, by $(\pi,\pi)$. The published momenta belong to the negative sign, which we use. The interaction is attractive for $u<0$ and repulsive for $u>0$. The lattice has 10×10 sites and periodic boundaries, and it is half filled for $\mu=0$. The states are restricted to Gaussian states, which are the ground states and the thermal states of Hamiltonians that are quadratic in the operators $a$ and $a^\dagger$. Slater determinants and BCS states are Gaussian states.

In a trap the boundaries are open, the interaction is $un_{x\uparrow}n_{x\downarrow}$, and the potential at the site $(h,v)$ is $\mu+V_t[(h-\frac{11}2)^2+(v-\frac{11}2)^2]$. The trap is called half filled if there is one particle at its center.

- Figs. 2 to 6 and Table I belong to attraction, and Fig. 2 also to repulsion. They show the energy, the free energy at the inverse temperature $\beta$ and the pairing $P=\frac1{100}\sum_{k,l}|\langle a^\dagger_ka^\dagger_l\rangle|^2$, where $k$ and $l$ run over all 200 modes. Table I gives the exponent $\gamma$ in $P\propto(T_c-T)^\gamma$.
- Figs. 7 to 12 belong to the ground states for repulsion. They show the relative difference between the energy and Monte Carlo results, the occupation of the momenta, the correlations $C(y)=\langle m_{x+y}m_x\rangle$ of the spins $m_x=n_{x\uparrow}-n_{x\downarrow}$, their Fourier transform $S(k)$, and the density for $u=6$.
- Figs. 13 and 14 show, for repulsion at finite temperatures, the correlations $A(d)=\langle n_{x\uparrow}n_{x+d,\downarrow}\rangle$ along a row and the fluctuations $O_M=\langle n_x^2\rangle-\langle n_x\rangle^2$ of the density $n_x=n_{x\uparrow}+n_{x\downarrow}$.
- Figs. 15 to 20 belong to the trap. They show the density, the pairing per particle in the ground states and at finite temperatures, and the wave function of the pairs.
- Figs. 21 to 24 show the energy and the pairing while $u$ or $V_t$ changes linearly in time.

Fig. 1 shows the algorithms as diagrams.

~~~sh
python benchmarks/kraus_hubbard/reproduce_1005_5284.py                  # compute the runs of the trap
python benchmarks/kraus_hubbard/reproduce_1005_5284.py --stage collect  # write the tables and draw, half a minute
python benchmarks/kraus_hubbard/reproduce_1005_5284.py --stage plot     # draw from the tables
~~~

The runs for attraction take 1.1 core hours. The 40 runs for repulsion take about one hour each on an A100 GPU, and two on a V100. With `--shard 0 40` the script computes one of 40 parts. A run for repulsion saves its results after every 25 particle numbers, and a stopped run continues from there.

[Our figures](figs_1005) have the layouts of the published ones.

| Table | Content |
| --- | --- |
| [`data_1005/figures/fig*.csv`](data_1005/figures) | The curves and maps of the figures |
| [`data_1005/figures/table1.csv`](data_1005/figures/table1.csv) | Table I |
| [`data_1005/figures/determinants.csv`](data_1005/figures/determinants.csv) | Lowest energies for every number of particles for repulsion |
| [`data_1005/figures/agreement.csv`](data_1005/figures/agreement.csv) | Comparison with the points of the published figures |
| `published_1005_5284_*.csv` | The points of the published figures. [`digitize_1005_5284.py`](digitize_1005_5284.py) reads all points of the comparison, and [earlier scripts](https://github.com/LionSR/gaussianx/tree/58a81a3b/benchmarks/kraus_hubbard) read the additional ones that the proofs and the benchmark page use |

### Method

**Uniform lattice.** V. Bach, E. H. Lieb and J. P. Solovej, [_J. Stat. Phys._ **76**, 3 (1994)](https://doi.org/10.1007/BF02188656), reduce the minimization over all Gaussian states to equations for one or two numbers. This is possible at half filling, and for attraction at every $\mu$. The functions in `gaussianx.models.hubbard_equilibrium` solve these equations. The paper instead evolves the ground states in imaginary time and iterates $\Gamma\to i\tanh[2i\beta h(\Gamma)]$ for thermal states, where $\Gamma$ is the covariance matrix and $h(\Gamma)$ the mean field. Both ways give the same energies in Figs. 2 to 4 up to $10^{-12}$.

**Trap with attraction.** We iterate the equations for the density and the pair amplitude of every site until they change by less than $10^{-9}$.

**Repulsion with any number of particles.** Gaussian ground states have no pairing for repulsion (Theorem 2.11 of the same article), so they are Slater determinants with a fixed number $N$ of particles. For every $N$ from 0 to 200 we look for the determinant with the lowest energy $E_N$. The orbitals are complex, so that the spins at different sites can point in any directions. A rotation of all spins leaves the energy unchanged and makes the mean numbers of up and down spins equal. The minimizations start from 16 random determinants, and then from the states for $N-1$ and $N+1$ until no energy falls. For a potential $\mu$ we take the state with the lowest $E_N+\mu N$. We compared the results with the older search of the benchmark page and, for 37 of the 40 pairs of $u>0$ and $V_t$, with a search among determinants with real orbitals. At 833 of the 840 combinations of $u>0$, $\mu$ and $V_t$ neither of them finds a lower state. At the other seven their states are lower by at most 0.053.

**Ramps.** The equation of motion $\dot\Gamma=4[h(\Gamma),\Gamma]$ is integrated with a Runge–Kutta method for the uniform lattice, and with products of exact evolutions under the hopping and under the interaction for the trap. Both are of fourth order in the time step.

### Comparison with the published figures

The table counts the points of the published figures that agree with our curves and maps within the reading error. The column "Text" counts the points that agree with the settings in the text of the paper. It is empty where our curves use these settings, or where the text leaves a setting open. The last column gives the settings that differ from the text or that the text does not state.

| Figure | Quantity | Points | Agree | Text | Settings from the published figure |
| --- | --- | --- | --- | --- | --- |
| 2 | Energy at half filling | 21 | 21 | | |
| 3 | Energy | 29 | 29 | 5 | The axis shows $\mu-\frac u2$ |
| 4 | Free energy | 130 | 130 | 0 | The energy does not contain the constant $\frac14uV$ with $V=100$ |
| 5 | Pairing | 600 | 600 | 432 | Share of the pairing; 100 updates for each temperature |
| 6 | Pairing | 110 | 105 | 98 | Share of the pairing |
| 7 | Difference from Monte Carlo energies for $u=2$, 4, 8 | 9 | 8 | | Monte Carlo energies |
| 8 | Occupation of the momenta | 310 | 310 | | |
| 9 | $C(0)$ | 11 | 10 | | |
| 10 | $C(y)$ | 160 | 160 | | Direction of the spins |
| 11 | $S(k)$ | 159 | 159 | | Direction of the spins |
| 12 | Density | 9 | 5 | | The axis shows $-\mu$ |
| 13 | $A(d)$ | 1000 | 1000 | 258 | Direction of the spins; one update for each temperature; the distance is $d-1$ |
| 14 | $A(1)$ | 396 | 396 | 393 | Direction of the spins; number of updates |
| 14 | $O_M$ | 400 | 400 | 400 | Number of updates |
| 15 | Density for $u<0$ | 800 | 798 | | Every cell has the color of its lower left corner. The density belongs to a site next to the center, and without a trap it is the mean over all sites |
| 15 | Density for $u\ge0$ | 800 | 662 | | The same |
| 16 | Density | 400 | 400 | | $\mu=-\frac u2$ |
| 17 | Pairing per particle | 484 | 484 | 239 | Axes exchanged; share of the pairing for $V_t=0$; no pairing for fewer than two particles |
| 17 | Lines of constant particle number | 187 | 187 | 9 | Axes exchanged |
| 18 | Pairing per particle for $u<0$ and $V_t>0$ | 30 | 27 | | $\mu=-\frac u2$ |
| 18 | Pairing per particle for $u\ge0$ | 44 | 39 | | $\mu=-\frac u2$ |
| 19 | Pairing per particle | 800 | 800 | 387 | Half of the trap strength $V_t$; share of the pairing for $V_t=0$ |
| 20 | Contour lines | 31 | 28 | 25 | Half of the trap strength $V_t$; definition of the wave function |
| 21 | Energy of the ground states | 24 | 24 | | |
| 21 | Energy during ramps | 377 | 377 | 243 | Rate of the ramps |
| 22 | Pairing | 162 | 162 | 82 | Rate of the ramps; share of the pairing at the start |
| 23 | Energy | 244 | 244 | | Energy relative to $\mathrm{tr}\thinspace H/\mathrm{tr}\thinspace1$ |
| 24 | Pairing per particle | 244 | 244 | | |

**Share of the pairing and direction of the spins.** At half filling the ground state is not unique. For repulsion all spins can be rotated together. For attraction the corresponding rotation turns a part of the pairing into a staggered density. The energy stays the same. The paper mentions this freedom for the pairing and does not state which states it shows. One number for each $u$ describes the choice. We take the share of the pairing from the points for $V_t=0$ in Fig. 18, and the direction of the spins from the points in Fig. 10. The same numbers then account for Figs. 5, 6, 11, 13, 17 and 19. For Fig. 14 the direction follows from the last point of every curve, and for Fig. 22 the share follows from the first point. The table does not count these points. Our Fig. 18 shows the states with the largest pairing.

**Number of updates.** The paper lowers $\beta$ in steps of 0.01 and starts the iteration for each temperature from the previous state. With the numbers of updates in the table the iteration gives the published curves. Close to the transition the iteration has not converged after so few updates. For Fig. 14 the steps are 0.001, with 200 updates for each temperature until the magnetization vanishes and one update afterwards, and always 200 for $u=25$. The first number can lie between 95 and 110 in [Fig. 5](proofs_1005_5284.md#the-approach-to-the-transition-in-fig-5-and-table-i), and between 184 and 218 in [Fig. 14](proofs_1005_5284.md#bounds-on-the-change-of-iteration-count).

**Table I.** The exponents are the slopes of $\log P$ against $\log(T_c-T)$ at the first nine temperatures below $T_c$, where $1/T_c$ is rounded to a multiple of 0.01. The paper does not state its temperatures, and we chose these because they give the published values. For converged states the exponent tends to 1 for $T\to T_c$.

| $u$ | −5 | −6 | −7 | −8 | −9 | −10 |
| --- | --- | --- | --- | --- | --- | --- |
| Paper | 0.87 | 0.90 | 0.80 | 1.04 | 1.14 | 1.00 |
| 100 updates | 0.87 | 0.90 | 0.80 | 1.05 | 1.14 | 1.00 |
| Converged states | 0.90 | 0.92 | 0.80 | 1.07 | 1.16 | 1.01 |

**Monte Carlo energies in Fig. 7.** The points agree with the energies per site of J. E. Hirsch, _Phys. Rev. B_ **31**, 4403 (1985), −1.17, −0.88 and −0.48 for $u=2$, 4 and 8. They are extrapolated to zero temperature, and the paper uses them for all three lattices.

**Axes of Fig. 17.** The published panels show at $(u,\mu)$ the state for the interaction $-2\mu$ and the potential $-\frac u2$.

**Wave function of the pairs in Fig. 20.** The paper writes a pure state as $\exp\left[\sum_{x,y}\phi(x,y)\thinspace a^\dagger_{x\uparrow}a^\dagger_{y\downarrow}\right]\vert0\rangle$ and defines its wave function in momentum space for uniform systems. We show $|\langle a_{-k\downarrow}a_{k\uparrow}\rangle|^2/(1-\langle n_{k\sigma}\rangle)^2$ for the momenta $k$ of the periodic lattice, which equals $|\phi(k)|^2$ in a uniform system. In the trap the matrix element $|\phi(k,-k)|^2$ is a different quantity and agrees with only 22 of the contour lines (rows `phi2_opposite` of [`1005_5284_fig20_comparison.csv`](1005_5284_fig20_comparison.csv)). A line agrees if our function can be constant along it within the reading error. The paper does not state the values at the lines, and our figure has the published number of lines at equal distances.

**Rate of the ramps in Figs. 21 and 22.** The text describes ramps from −7 to 7, from −2 to 2 and from 2 to −2 in the time $T_f$. The published curves agree if $u$ changes at the rate $20/T_f$ in all of them, as in a ramp from −10 to 10. In the main panel of Fig. 21 our ramps also start in the ground state at $u=-10$. For $T_f=1$ the published points need this start.

### Open questions

- **Fig. 7 at $u=10$.** The paper does not name the source of the Monte Carlo energy for each $u$. The three published points correspond to an energy of −0.401 per site for every lattice.
- **Fig. 12 at the abscissas −2, −1.5, 1.5 and 2.** The published densities are 0.740, 0.960, 1.080 and 1.260. The ground states at ±1.5 have [exactly one particle on every site](#the-charge-plateau-in-fig-12). At −2 our lowest state has the mean density 0.84.
- **Fig. 15.** Two cells for attraction, at $(u,\mu,V_t)=(-8,3,0.05)$ and $(-9,3.5,0.1)$, show higher densities than the ground states, and the difference is [not a numerical error](proofs_1005_5284.md#the-two-attractive-density-discrepancies-in-fig-15). For repulsion 138 of 800 cells differ. The published states may be local minima, since the paper starts from one arbitrary state.
- **Fig. 17.** For $V_t=0.1$ and 0.25 the published contour lines reach the edge that belongs to $u=0$ in our reading. There is [no pairing without an interaction](proofs_1005_5284.md#pairing-without-an-interaction-in-fig-17).
- **Fig. 18.** For $V_t=0.25$ and $u=-4$, −3 and −1 the published pairing is 0.332, 0.199 and 0.0012, and ours is 0.355, 0.209 and 0. The first two points agree with ground states for the potentials 1.9 and 1.4 in place of 2 and 1.5. Four points for repulsion, at $(u,V_t)=(1,0.05)$, $(3,0.05)$, $(4,0.1)$ and $(10,0.1)$, lie between 0.001 and 0.006, although [ground states have no pairing](#absence-of-pairing-on-a-whole-interval-of-potentials) there.

### Results for all Gaussian states

The following statements hold for every Gaussian state, and not only for the states that a minimization finds. The proofs are in [`proofs_1005_5284.md`](proofs_1005_5284.md).

#### Spin populations in Figs. 10 and 11

The mean numbers of up and down spins are equal in all ground states at half filling. The numbers themselves are fixed only if the spins are measured along the direction of the magnetic order. The published points exclude this direction for every $u$. For $u=6$, for example, they require a variance of $N_\uparrow-N_\downarrow$ between 6.55 and 6.66. ([Proof](proofs_1005_5284.md#spin-populations-in-figs-10-and-11))

#### The charge plateau in Fig. 12

For $u=6$ and $|\mu|\le1.5$ every ground state has exactly one particle on every site. ([Proof](proofs_1005_5284.md#the-charge-plateau-in-fig-12))

#### The plateau without any spin hypothesis

The proof for the density makes no assumption on the directions of the spins or on pairing. At $\mu=0$ the only ground states are Slater determinants with the magnetic order of a Néel state, and all of them follow from one by a rotation of all spins. For $\mu=2$ the density is not one: a state with 80 particles and a diagonal domain wall has a lower energy than the Néel state, which has the lowest energy of all states with a mean number of 100 particles. The exchange of particles and holes gives the same result for $\mu=-2$. ([Proof](proofs_1005_5284.md#the-plateau-without-any-spin-hypothesis))

#### Magnetization and temperature steps in Fig. 13

The published values at one temperature determine the magnetization and the direction of the spins. Between $\beta=0.39$ and 0.38 the magnetization falls by an amount that is possible with exactly one update of the iteration, and not with two. ([Proof](proofs_1005_5284.md#magnetization-and-temperature-steps-in-fig-13))

#### Bounds on the change of iteration count

In Fig. 14 the first temperatures at the transition need at least 139, 85, 95 and 51 updates for $u=25$, 50, 75 and 100. For $u=50$, 75 and 100 at least one higher temperature has only one update. A constant number of updates is therefore excluded for these three curves. ([Proof](proofs_1005_5284.md#bounds-on-the-change-of-iteration-count))

#### Absence of pairing on a whole interval of potentials

At the four points of Fig. 18 with pairing for repulsion, no ground state has pairing for any potential within 0.1 of $-\frac u2$. ([Proof](proofs_1005_5284.md#absence-of-pairing-on-a-whole-interval-of-potentials))

#### The free point in Figs. 9 and 18

For $u=0$ and $V_t=0$ the paper shows $C(0)=0.5067$ and $P=0.0303$, while the ground state with equally occupied orbitals has 0.5 and 0. Both published values are possible in one ground state, because 18 of the 100 orbitals for each spin have zero energy and can be filled in many ways. All ground states obey $P\le0.09$ and, averaged over the sites, $C(0)\le0.5+0.18\thinspace(0.09-P)$. ([Proof](proofs_1005_5284.md#the-free-point-in-figs-9-and-18))

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/) uses the tables `1005_5284_*.csv` in this folder and the files directly in [`data_1005`](data_1005), which belong to [earlier scripts](https://github.com/LionSR/gaussianx/tree/58a81a3b/benchmarks/kraus_hubbard). Its pictures have other layouts. For repulsion the page uses the states of an earlier search, once with equal numbers of up and down spins and once with equal mean numbers. They agree with 612 and 640 of the 800 cells of Fig. 15 with $u\ge0$. The energies in its table [`1005_5284_sector_minima.csv`](1005_5284_sector_minima.csv) lie above ours at 97 of the 840 combinations of $u>0$, $\mu$ and $V_t$ for equal mean numbers, by up to 0.72, and at 327 for equal numbers, by up to 3.07.

## Quartet states of the Hubbard model (arXiv:1305.4577)

This section repeats Table I and Fig. 2 of C. V. Kraus, M. Lewenstein and J. I. Cirac, _Phys. Rev. A_ **88**, 022335 (2013), [arXiv:1305.4577v2](https://arxiv.org/abs/1305.4577v2). The paper looks for the ground state of the Hubbard model on a periodic square lattice of 10×10 sites with equal numbers of up and down spins,

$$
H=-\sum_{\langle x,y\rangle,\sigma}\left(a^\dagger_{x\sigma}a_{y\sigma}+a^\dagger_{y\sigma}a_{x\sigma}\right)+U\sum_xn_{x\uparrow}n_{x\downarrow}+\mu\sum_{x,\sigma}n_{x\sigma},
$$

where the hopping is the unit of energy. It compares two classes of states. The Gaussian states are the ground states of Hamiltonians that are quadratic in the operators $a$ and $a^\dagger$ (`gHFT` in the paper). The quartet states (`FSBS` with $M'=4$ in the paper) divide the 200 modes into 50 groups of four,

$$
|\phi\rangle=V\prod_{n=1}^{50}\left(\cos\beta_n+\sin\beta_n\thinspace a^\dagger_{n1}a^\dagger_{n2}a^\dagger_{n3}a^\dagger_{n4}\right)|\Omega\rangle .
$$

Here $|\Omega\rangle$ is the state without fermions, the angles $\beta_n$ are free, and $V$ is any Bogoliubov transformation. Such a transformation replaces each operator $a$ by a linear combination of the operators $a$ and $a^\dagger$. The quartet states with $\beta_n=0$ are the Gaussian states.

- Table I gives the lowest energies of both classes for $(U,\mu)=(3,-0.5)$, $(5,-1)$ and $(6,-1.5)$ with $N=74$, 80 and 98 fermions, and a measure $\mathcal M$ of the pairing in the quartet states.
- Fig. 2 belongs to the quartet state for $(U,\mu)=(6,-1.5)$. With $m_x=n_{x\uparrow}-n_{x\downarrow}$ it shows (a) the spin correlations $C(y)=\langle m_{x+y}m_x\rangle$ on a path through the lattice, (b) their Fourier transform $S(k)=\sum_ye^{ik\cdot y}C(y)$ on a path through the Brillouin zone, and (c) the correlations $A(y)=\langle n_{x\uparrow}n_{x+y,\downarrow}\rangle$ on a line.

Figs. 1 and 3 are sketches.

~~~sh
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --workers 71     # minimize and iterate, 150 core hours
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage collect  # write the tables and draw, 5 to 20 minutes
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage plot     # draw from the tables
~~~

[Our figure](repro_1305_fig2.pdf) has the layout of the published one.

| Table | Content |
| --- | --- |
| [`data_1305/table1.csv`](data_1305/table1.csv) | Published and lowest energies |
| [`data_1305/minima.csv`](data_1305/minima.csv) | All minimizations |
| [`data_1305/free_number.csv`](data_1305/free_number.csv) | Final numbers of particles and energies of the minimizations with any number of particles |
| [`data_1305/order.csv`](data_1305/order.csv) | Pairing and magnetic order of the lowest quartet states |
| [`data_1305/iterations.csv`](data_1305/iterations.csv) | Energy and pairing during 50,000 steps of the iteration of the paper |
| [`data_1305/stopped.csv`](data_1305/stopped.csv) | Number of steps and pairing when the iteration reaches the published energy |
| [`data_1305/fig2.csv`](data_1305/fig2.csv) | Fig. 2 |
| [`data_1305/agreement.csv`](data_1305/agreement.csv) | Differences from the published points of Fig. 2 |
| [`published_1305_4577_fig2.csv`](published_1305_4577_fig2.csv) | The published points, read by [`digitize_1305_4577.py`](digitize_1305_4577.py) |

### Method

**States with a fixed number of particles.** For Gaussian states with $N/2$ fermions of each spin we use Slater determinants with separate orbitals for the two spins. For quartet states we use products of $N/2$ pairs. Pair $n$ occupies two orbitals $v_n$, $w_n$ of each spin that no other pair uses, and its state is

$$
\left(\cos\beta_n\thinspace v^\dagger_{n\downarrow}v^\dagger_{n\uparrow}-\sin\beta_n\thinspace w^\dagger_{n\downarrow}w^\dagger_{n\uparrow}\right)|\Omega\rangle .
$$

A Bogoliubov transformation that exchanges $a$ and $a^\dagger$ for two modes of a group gives this form.

**States with any number of particles.** Other minimizations use all Gaussian states or all quartet states. In every final state the number of particles is an even integer and does not fluctuate; its variance is below $10^{-10}$. None of these minimizations ends below the best state with the published number of particles. States with 100 fermions, which have a lower energy at $U=6$, are not found in this way.

**Minimization.** Each minimization starts from random orbitals and random angles and uses L-BFGS until every component of the gradient is smaller than $10^{-7}$. With the published number of particles there are 1,024 minimizations of quartet states for $U=6$ and 256 for every other row of Table I. With any number of particles there are 72 minimizations of Gaussian states for each $U$ and 24 of quartet states for $U=3$ and 5.

**Iteration of the paper.** The paper alternates between a step of the orbitals along the negative gradient and a minimization over the angles. It starts "from an arbitrary initial configuration" and gives results for about 50,000 iterations. Our version takes one gradient step for the angles in place of the minimization. The step lengths are not published. We use two choices of the step lengths for the orbitals and the angles, (0.08, 0.025) and (0.16, 0.05). For each choice and each $U$ there are 48 random products of pairs as starts. For $U=3$ and 6 the iterations with the longer steps are repeated until they reach the published energy, for at most 400,000 steps.

**Pairing.** Eq. (85) of the paper defines

$$
\mathcal M=\frac2N\max\sum_{k,l}\left|\langle a^\dagger_{2k-1}a^\dagger_{2k}a_{2l}a_{2l-1}\rangle\right|,
$$

where the maximum is over all bases of the modes. States without pairing have $\mathcal M\le1$. For a product of pairs the maximum is $\mathcal M=1+\frac2N\sum_n|\sin2\beta_n|$. The function `gaussianx.observable.pairing.geminal_pairing` contains the proof.

### Settings that we inferred

**Zero of the energy.** Eq. (84) of the paper has the interaction $U\sum_x(n_{x\uparrow}-\frac12)(n_{x\downarrow}-\frac12)$, which adds $25U-UN/2$ to the energy. The published energies agree with the interaction $Un_{x\uparrow}n_{x\downarrow}$ used here. With Eq. (84) our energies would be lower by 36, 75 and 144. The published numbers of particles below 100 also belong to the interaction used here, because a negative $\mu$ in Eq. (84) favors more than 100 particles.

**Site and directions in Fig. 2.** The paper does not state the site $x$, the orientation of the paths or the direction in which the spins are measured. The energy gives no hint, because translations and reflections of the lattice and rotations of all spins do not change it. The published value $S(0)=\langle m_x\sum_ym_y\rangle=0.48$ shows that the spins are not measured along an axis on which the numbers of up and down spins are fixed, because $\sum_ym_y=0$ on such an axis. Our states have one such axis. For every state we choose the site, the orientation and the angle between this axis and that of the measurement for which the sum of the squared distances from the 41 published points is smallest, in units of the heights of the panels. For the states compared below the angle is between 69.7° and 70.6°.

**State in Fig. 2.** We draw a state of the iteration at the published energy $-209.3691$. Among the 48 random starts it is the one that needs the fewest steps, 65,480. It also has the smallest sum of squared distances.

### Comparison with Table I

| $U$ | $N$ | States | Published energy | Lowest energy | Minimizations | At the published energy | Below it |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 74 | Gaussian | $-152.4284$ | $-152.4284$ | 256 | 256 | 0 |
| 3 | 74 | Quartet | $-155.0148$ | $-155.1126$ | 256 | 0 | 222 |
| 5 | 80 | Gaussian | $-166.9931$ | $-166.9958$ | 256 | 28 | 70 |
| 5 | 80 | Quartet | $-172.1345$ | $-172.1345$ | 256 | 207 | 0 |
| 6 | 98 | Gaussian | $-206.804$ | $-208.0882$ | 256 | 0 | 5 |
| 6 | 98 | Quartet | $-209.3691$ | $-210.2384$ | 1,024 | 0 | 1,022 |

**Gaussian states at $U=3$ and 5, quartet states at $U=5$.** The published energies are minima. At $U=5$ some Gaussian states have energies that are lower by up to 0.003.

**Quartet states at $U=3$ and 6.** The published energies lie above most of our minima. They agree with the iteration of the paper before it has converged:

| $U$ | Published energy | Energies after 50,000 steps | Published $\mathcal M$ | $\mathcal M$ of the iteration at the published energy | $\mathcal M$ of the lowest state |
| --- | --- | --- | --- | --- | --- |
| 3 | $-155.0148$ | $-155.092$ to $-154.933$ | 1.2 | 1.194 to 1.197 | 1.199 |
| 5 | $-172.1345$ | $-172.134$ to $-171.199$ | 1.3 | 1.275 (minimum) | 1.275 |
| 6 | $-209.3691$ | $-209.137$ to $-208.414$ | 1.1 | 1.097 to 1.117 | 1.223 |

The ranges are over the 48 random starts with the longer steps. At $U=5$ the published energy is that of the minimum. Within 1,000 steps the energy comes close to that of a Slater determinant, and afterwards it decreases slowly, as the paper describes. At $U=3$, 42 of 48 iterations reach the published energy, and at $U=6$ all of them do, after 65,000 to 150,000 steps. At $U=6$ the pairing then has the published value. All minima at $U=6$ below the published energy have a stronger pairing, $\mathcal M\ge1.179$.

**Open question: Gaussian energy at $U=6$.** None of our minimizations with 98 fermions ends at the published energy $-206.804$. The nearest minima are $-206.936$ and $-206.632$. When the number of fermions can change, 25 of 72 minimizations end with 96 fermions at energies from $-206.877$ to $-206.779$. The published energy may belong to 96 fermions, or to an iteration that has not converged.

**Other numbers of particles.** At the published chemical potential for $U=6$, states with 100 fermions have lower energies, $-209.270$ (Gaussian) and $-210.723$ (quartet). The published states at $U=6$ and the published Gaussian state at $U=5$ are not the lowest ones for any other chemical potential either, because for every chemical potential a state with more fermions or a state with fewer fermions has a lower energy. The script [`population_bounds.py`](population_bounds.py) derives this from rigorous upper bounds of the energies and writes [`1305_4577_population_bounds.csv`](1305_4577_population_bounds.csv).

**Magnetic order at $U=5$.** The paper reports correlations at $U=5$ similar to those at $U=6$. For the lowest quartet state at each $U$ we average $S(k)$ over the site $x$ and measure the spins along the axis with fixed numbers of up and down spins. At $U=5$ the largest value is 10.33 at $k=(\pi,\frac45\pi)$, and $S(\pi,\pi)=0.84$. The antiferromagnetic order is thus modulated along one direction. At $U=6$ the largest value is 55.2 at $(\pi,\pi)$. At $U=3$ all values are below 0.9.

### Comparison with Fig. 2

The table gives the root mean square of the differences from the published points. The reading error is the uncertainty of a published point, which we read from the graphics of the paper. The last column belongs to the 20 quartet states with the lowest energies at $U=6$.

| Panel | Reading error | Drawn state (largest difference) | 48 states at the published energy | 20 lowest minima |
| --- | --- | --- | --- | --- |
| (a) | 0.0012 | 0.0071 (0.0246) | 0.0030 to 0.0306 | 0.0037 to 0.0104 |
| (b) | 0.0065 | 0.104 (0.220) | 0.029 to 0.165 | 0.126 to 0.157 |
| (c) | 0.0001 | 0.0016 (0.0028) | 0.0011 to 0.0066 | 0.0032 to 0.0053 |

**Open question: start of the published calculation.** None of these states agrees with all points within the reading errors. In each of the 48 states at the published energy two sites hold only 0.55 to 0.61 fermions, and every other site holds at least 0.79. The arrangement of the two sites depends on the random start, which the paper does not give. The two sites are neighbors in 19 states, and in the others their distance is between 2.2 and 5.4 lattice constants. In the 20 lowest minima they are always neighbors. The differences of these minima from the published points are similar to those of the 48 states, so the figure does not show whether the published state had converged.

**Averages over the site.** The paper mentions no average over $x$. The three panels cannot all be averages over the 100 sites, for any state. The script [`correlation_bounds.py`](correlation_bounds.py) contains the proof.

### Equation (77)

Eq. (77) of the paper gives the ground state of the Hamiltonian of Eq. (76) for $t=0$ as the product of the states $(a^\dagger_{n1}a^\dagger_{n2}\pm a^\dagger_{n3}a^\dagger_{n4})|\Omega\rangle/\sqrt2$. This Hamiltonian creates or removes all four fermions of a group. The states of Eq. (77) have two fermions in each group, so their mean energy is zero. The ground state is the product of the states $(|\Omega\rangle-\mathrm{sgn}(U)\thinspace a^\dagger_{n1}a^\dagger_{n2}a^\dagger_{n3}a^\dagger_{n4}|\Omega\rangle)/\sqrt2$ with the energy $-|U|$ for each group. It is the quartet state with $\beta_n=-\mathrm{sgn}(U)\thinspace\pi/4$ and without a Bogoliubov transformation.

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/) uses the tables `1305_4577_*.csv` and the files `1305_4577_*.nc` of [earlier scripts](https://github.com/LionSR/gaussianx/tree/1490cf00/benchmarks/kraus_hubbard). Its lowest quartet energies, $-155.1054$ at $U=3$ and $-209.9278$ at $U=6$, are higher than those above. Its picture has another layout and shows a converged state.

## Spin flips on a ring of four sites (arXiv:1206.3102)

This section repeats Fig. 2 and tests Theorem 1 of C. V. Kraus and T. J. Osborne, _Phys. Rev. A_ **86**, 062115 (2012), [arXiv:1206.3102v2](https://arxiv.org/abs/1206.3102v2). Fermions on a ring of $L=4$ sites flip their spins from down to up with the rate $\kappa$. Their density matrix obeys

$$
\partial_t\rho=-i[H,\rho]+\kappa\sum_x\left(j_x\rho j_x^\dagger-\frac12\lbrace j_x^\dagger j_x,\rho\rbrace\right),\qquad j_x=a^\dagger_{x\uparrow}a_{x\downarrow},
$$

$$
H=J\sum_{x,\sigma}\left(a^\dagger_{x\sigma}a_{x+1,\sigma}+a^\dagger_{x+1,\sigma}a_{x\sigma}\right)+u\sum_xn_{x\uparrow}n_{x\downarrow}+\mu\sum_{x,\sigma}n_{x\sigma}.
$$

The paper writes only the first of the two hopping terms. The hopping $J$ is the unit of energy, and $u=4$, $\mu=-2$ and $\kappa=1$. The evolution begins in the ground state $\rho_0$ with four fermions.

The paper approximates $\rho(t)$ by a Gaussian state $\rho_G(t)$. The rate of change of $\rho_G$ is the right-hand side of the equation above for $\rho_G$, projected on the tangent space of the Gaussian states. By Theorem 1 the result is the same for a whole family of metrics, and it equals the following rule: after every time step the Gaussian state with the same mean values of all products $c_kc_l$ takes the place of the state. Here $c_k$ are the Majorana operators $a^\dagger+a$ and $-i(a^\dagger-a)$ of all sites and spins.

- Fig. 2(a) shows the antiferromagnetic order of the ground state (squares) and the steady state, in which all spins point up (circles).
- Fig. 2(b) shows the distances $\mathrm d\Gamma=\Vert\Gamma_{\rho_G}-\Gamma_\rho\Vert_2$ of the covariance matrices $\Gamma_{kl}=\frac i2\langle[c_k,c_l]\rangle$ and $\mathrm d\rho=\Vert\rho_G-\rho\Vert_2$ of the states. Both are Frobenius norms.
- Fig. 2(c) shows the purities $\mathrm{tr}\thinspace\rho^2$ and $\mathrm{tr}\thinspace\rho_G^2$.
- Fig. 2(d) shows the numbers of up spins and of down spins.

Fig. 1 is a drawing of the projection.

~~~sh
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage collect  # write the tables and draw, 20 seconds
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage plot     # draw from the tables
~~~

[Our figure](repro_1206_fig2.pdf) has the layout of the published one.

| Table | Content |
| --- | --- |
| [`data_1206/correlations.csv`](data_1206/correlations.csv) | Fig. 2(a) |
| [`data_1206/evolution.csv`](data_1206/evolution.csv) | Fig. 2(b) to (d) |
| [`data_1206/time_steps.csv`](data_1206/time_steps.csv) | Root mean square of the differences from the published curves for several time steps |
| [`data_1206/agreement.csv`](data_1206/agreement.csv) | Differences from the published points |
| [`data_1206/metrics.csv`](data_1206/metrics.csv) | Test of Theorem 1 |
| [`published_1206_3102_fig2.csv`](published_1206_3102_fig2.csv) | The published points, read by [`digitize_1206_3102.py`](digitize_1206_3102.py) |

### Method

**Exact evolution.** The density matrix connects only states with equal numbers of down spins and equal numbers of up spins, which leaves 4,900 of its 65,536 entries. QuTiP builds the generator as a sparse matrix, and SciPy applies its exponential.

**Gaussian states.** The state stays the same under translations and under separate changes of the phases of the up spins and of the down spins. A Gaussian state with these symmetries is a mixture of the 256 states in which the occupation numbers of all momenta are fixed for both spins, and eight mean occupation numbers determine it. Each of the 256 states evolves exactly during one time step, which gives a table of the mean occupation numbers at the end of the step. The result of a step from any Gaussian state is the average of this table with the probabilities of the 256 states in that Gaussian state.

**Slow relaxation of the Gaussian states.** A down spin can flip only on a site without an up spin. The density $q$ of the down spins therefore obeys $\partial_tq=-\kappa(q-d)$, where $d$ is the density of doubly occupied sites. The density of the up spins is $1-q$, and a Gaussian state with the symmetries above has $d=q(1-q)$. In the limit of short time steps this gives

$$
q(t)=\frac1{2+\kappa t},\qquad C(t)=C_\infty+2q(t)\thinspace[C(0)-C_\infty]
$$

for the matrix $C$ of the mean values $\langle a^\dagger_{x\sigma}a_{y\sigma}\rangle$, where $C_\infty$ belongs to the steady state. In the exact evolution the hopping separates the fermions on doubly occupied sites, and at late times the number of down spins decays exponentially. At $t=20/\kappa$ the exact purity in Fig. 2(c) is 0.998, and that of the Gaussian state is 0.48.

**Theorem 1.** For a random Gaussian state of two sites the script projects $\partial_t\rho$ on the derivatives of the Gaussian states with respect to their 28 parameters. It uses the metrics $\Omega_\rho^\alpha(\sigma)=\frac12(\rho^{-\alpha}\sigma\rho^{\alpha-1}+\rho^{\alpha-1}\sigma\rho^{-\alpha})$ of the paper with $\alpha=0,\frac14,\frac12$. The mean values of all products $c_kc_l$ then change at the exact rates, up to $3\cdot10^{-15}$. At a state with an interaction in the exponent of the density matrix, the same projection has errors of 0.14, 0.07 and 0.04.

### Settings that we inferred from the figure

**Quantity in Fig. 2(a).** The paper does not define it. The mean values $\langle n_{1\uparrow}n_{x\downarrow}\rangle$ in the ground state agree with the squares up to 0.0002. For the steady state we draw $\langle n_{1\uparrow}n_{x\uparrow}\rangle=1$.

**Time axis.** The published curves have corners at 1, 2, ..., 417 on the time axis. The published exact curves agree with ours if the corner at 1 is the initial state, so that the axis is shifted by one unit. Our figure uses the time $t$ itself.

**Time step.** The paper does not state it. With 20 steps in the time $1/\kappa$ all curves agree after the first point. The differences in $\mathrm d\Gamma$ have a root mean square of 0.0005, compared with 0.0007 for 19 or 21 steps, 0.005 for 10 steps and 0.011 for 50 steps. In the limit of short time steps $\mathrm d\Gamma(2)$ is 1.27, while the published value is 1.15.

**First step.** The published curves follow if the first step starts from the ground state and the first Gaussian state takes its place at $t=1/20$. If the evolution begins with the Gaussian state that belongs to $\rho_0$, the root mean square for $\mathrm d\Gamma$ is at least 0.0029 for every time step in `time_steps.csv`.

### Comparison with the published figure

The corners of the published curves lie on a grid with a spacing of 1/12 point. All differences in this table are smaller than the spacing. The table leaves out the points at $t=0$.

| Curve | Points | Root mean square of the differences | Largest difference | Spacing of the grid |
| --- | --- | --- | --- | --- |
| 2(a), ground state | 4 | 0.0001 | 0.0002 | 0.0004 |
| 2(b), $\mathrm d\Gamma$ | 197 | 0.0005 | 0.0010 | 0.0012 |
| 2(b), $\mathrm d\rho$ | 198 | 0.0005 | 0.0010 | 0.0012 |
| 2(c), exact | 28 | 0.0001 | 0.0003 | 0.0004 |
| 2(c), Gaussian | 368 | 0.0002 | 0.0003 | 0.0004 |
| 2(d), exact, each spin | 19 | 0.0007 | 0.0012 | 0.0016 |
| 2(d), Gaussian, each spin | 127 | 0.0007 | 0.0013 | 0.0016 |

**The first point of the Gaussian curves.** At $t=0$ the published Gaussian curves show 1.662 fermions of each spin, 3.324 instead of 4 in total. Their purity of 0.0025 is below 1/256 = 0.0039, the smallest value for a normalized density matrix on 256 states. Both numbers agree with the matrix $0.831\thinspace I/256$, where $I$ is the identity matrix. The published $\mathrm d\Gamma(0)$ and $\mathrm d\rho(0)$ agree with this matrix and with the maximally mixed state $I/256$. The later points do not depend on this one. Our curves begin with the state $I/256$.

**Open question: origin of the factor 0.831.** The paper says only that "the initial state for the Gaussified evolution is a large distance from the ground state".

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/) uses the tables `1206_3102_*.csv` and the file `1206_3102_fig2_data.nc` of [an earlier script](https://github.com/LionSR/gaussianx/blob/8749d933/benchmarks/kraus_hubbard/reproduce_1206_3102.py). Its curves for 20 steps agree with ours up to $2\cdot10^{-11}$ for $t\ge1$. The picture on the page has another layout and also shows the limit of short time steps.
