# Gaussian states of the Hubbard model on rings and squares (arXiv:2308.06700)

Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, _Gaussian variational method to Fermi–Hubbard model in one and two dimensions_, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700v1](https://arxiv.org/abs/2308.06700v1), approximate the ground state of the Hubbard model

$$
H = - \sum_{\langle i, j \rangle, \sigma} (c_{i \sigma}^\dagger c_{j \sigma} + \mathrm{h.c.}) + U \sum_i n_{i \uparrow} n_{i \downarrow}
$$

by a fermionic Gaussian state. The lattice is a ring of $L$ sites or a square of $L \times L$ sites with periodic boundaries, $V$ is the number of sites, and the hopping is the unit of energy. The number of electrons in a Gaussian state can fluctuate. $N_\uparrow$ and $N_\downarrow$ denote its mean values for the two spins, $\rho_\sigma = N_\sigma / V$ the fillings, and $d = \sum_i \langle n_{i \uparrow} n_{i \downarrow} \rangle / V$ the double occupancy.

- Fig. 1 shows the binding energy $E_b = - E - 4 D$ of two electrons, where $E$ is their energy and $D$ the dimension of the lattice. The exact line belongs to the infinite lattice.
- Figs. 2 and 3 show the energy per site and $d$ on rings with $\rho_\uparrow = \rho_\downarrow = \rho$ for the attraction $U < 0$. The paper compares them with matrix product states (MPS).
- Figs. 4 and 5 show the same for squares. Here the paper compares with quantum Monte Carlo (QMC).
- Fig. 6(a–c) belongs to $\rho_\downarrow = 1 - \rho_\uparrow$. Fig. 6(d) shows the double occupancy $\tilde d$ of the half-filled model with the repulsion $U > 0$.

~~~sh
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --workers 4      # the states of Fig. 6, 80 seconds
python benchmarks/hubbard_fgs/reproduce_2308_06700.py --stage collect  # the other states, the tables and the figures, 15 seconds
~~~

Our figures have the layout of the published ones: [1](fig1_binding_energy.pdf), [2](fig2_rings.pdf), [3](fig3_rings_double_occupancy.pdf), [4](fig4_squares.pdf), [5](fig5_squares_double_occupancy.pdf) and [6](fig6_different_fillings.pdf). They leave out the measured points of Figs. 5(c) and 6(d). The folder [`data`](data) holds our curves ([`figures.csv`](data/figures.csv)), all states of Fig. 6 ([`waves.csv`](data/waves.csv)) and their distances from the published points ([`agreement.csv`](data/agreement.csv)). [`digitize_2308_06700.py`](digitize_2308_06700.py) reads these points from the vector graphics of the arXiv PDF into [`published_2308_06700.csv`](published_2308_06700.csv).

## Method

**Equal numbers of both spins.** The Gaussian state of lowest energy contains pairs of electrons with opposite momenta and spins. An electron with the momentum $k$ and the kinetic energy $\epsilon_k$ is present with the probability

$$
n_k = \frac{1}{2} \Big( 1 - \frac{\epsilon_k - \nu}{E_k} \Big) , \qquad E_k = \sqrt{(\epsilon_k - \nu)^2 + \Delta^2} , \qquad \frac{1}{V} \sum_k n_k = \rho , \qquad \frac{1}{V} \sum_k \frac{1}{2 E_k} = \frac{1}{\vert U \vert} .
$$

The last two equations determine $\nu$ and the gap $\Delta$, and $d = \rho^2 + (\Delta / U)^2$. If they have no solution, $\Delta = 0$ and the electrons fill the lowest plane waves ([`fixed_filling`](../../src/gaussianx/models/hubbard_equilibrium.py)). The [user guide](../../docs/user_guide/hubbard_minimum.ipynb) proves that no Gaussian state with the same mean numbers has a lower energy. The lines in the insets of Fig. 1 join the values at neighboring integers $U$, as in the paper.

**Different numbers.** For $\rho_\downarrow = 1 - \rho_\uparrow$, the transformation $c_{i \downarrow} \to (-1)^i c_{i \downarrow}^\dagger$, whose sign alternates between neighboring sites, leads to a model with the repulsion $\vert U \vert$ and $N_\uparrow$ electrons of each spin. Its energy per site is larger by $\vert U \vert \rho_\uparrow$, and its double occupancy is $\tilde d = \rho_\uparrow - d$. In this model we evolve a Slater determinant in the imaginary time $\tau$. Its density matrix $C_{i \sigma, j \sigma'} = \langle c_{j \sigma'}^\dagger c_{i \sigma} \rangle$ obeys Eq. (14) of the paper, which reads here

$$
\frac{d C}{d \tau} = 2 C h C - h C - C h ,
$$

where $h$ is the mean-field Hamiltonian, the derivative of the energy with respect to $C$. On rings, every orbital keeps its spin. On squares, the evolution can mix the spins. If it ends with a net spin, a rotation of all spins makes the two numbers equal again without a change of the energy.

**References.** The energies and double occupancies on rings come from the Bethe ansatz, which is exact, and those on squares from [our own Monte Carlo calculation](#monte-carlo-calculation-on-squares).

## Settings of Fig. 6

The paper starts from a random state, evolves it until energy and particle number converge, and considers numbers of electrons that "fill up a degenerate energy level". Some of its energies are not the lowest ones of Gaussian states. For $N_\uparrow = 15$ on 60 sites and $U = -12$, for example, an [earlier search](2308_06700_fig6_imbalanced.csv) found a state whose energy per site is lower than the published one by 0.064. The following rule, which we infer from the published energies, gives 90 of the 104 energies in Fig. 6(a, c):

1. The state repeats from one unit cell to the next. On a ring, the unit cell has $L / \gcd(L, N_\uparrow)$ sites, the smallest number that contains whole periods of a spin wave with the wave number $2 k_F = 2 \pi N_\uparrow / L$. On the square, it has $2 \times 2$ sites.
2. The first state contains plane waves. For each spin, they fill one energy band of this lattice after the other, beginning with the lowest energies. A random rotation of the orbitals by a small angle follows, the same in every unit cell.
3. The evolution ends when all elements of $d C / d \tau$ are below $10^{-7}$, or at $\tau = 2000$. Of eight such calculations with different random rotations, we keep the one with the lowest energy.

The evolution conserves the number of electrons at every momentum of this lattice. The Fermi sea of 25 electrons per spin on the square has another distribution, so the evolution cannot reach it. Its energy per site is lower than that of the final state by 0.0117 for $U = -1$ to $-4$ and by 0.0032 for $U = -5$. The published curve shows the energy of the Fermi sea only at $U = 0$.

| Panel | $L$ | $N_\uparrow$ | Sites of the unit cell | Final state in the repulsive model | Energies that agree |
|---|---:|---:|---|---|---:|
| (a) | 40 | 5 | 8 | spin wave from $U = -2$ on | 10 of 13 |
| (a) | 60 | 15 | 4 | spin wave from $U = -2$ on | 13 of 13 |
| (a) | 40 | 15 | 8 | spin wave from $U = -3$ on | 13 of 13 |
| (a) | 60 | 30 | 2 | antiferromagnet | 5 of 13 |
| (c) | 10 | 5 | $2 \times 2$ | Fermi sea | 13 of 13 |
| (c) | 10 | 13 | $2 \times 2$ | Fermi sea, up to $U = -10$ | 10 of 13 |
| (c) | 10 | 25 | $2 \times 2$ | [two spin waves](#two-orthogonal-spin-waves-in-fig-6c) from $U = -5$ on | 13 of 13 |
| (c) | 10 | 50 | $2 \times 2$ | antiferromagnet | 13 of 13 |

The other 14 published energies differ from ours:

| $L$ | $N_\uparrow$ | $U$ | Published energy per site minus ours | State with the published energy |
|---:|---:|---|---|---|
| 40 | 5 | −2 | 0.0018 | Fermi sea |
| 40 | 5 | −11, −12 | 0.0002, 0.0003 | spin wave with its maximum on a site instead of between two sites |
| 60 | 30 | −4 to −9, −11, −12 | 0.0003 to 0.0012 | at −4, −8, −9 and −11 perhaps a [spiral](#spin-spirals-on-the-half-filled-ring), otherwise unknown |
| 10 (square) | 13 | −10 | −0.0065 | perhaps a [conical spiral](#a-conical-spiral-in-fig-6c) |
| 10 (square) | 13 | −11 | −0.0118 | perhaps an [excited, fully polarized state](#stationary-determinants-with-constant-charge-and-spin) |
| 10 (square) | 13 | −12 | −0.0357 | lowest state of the earlier search |

## Comparison with the published figures

A published value agrees with ours if their distance is below the accuracy of the reading, which lies between $1.5 \times 10^{-6}$ and $3.3 \times 10^{-4}$ in the different panels.

| Figure | Gaussian states | Points | Agree | Largest distance of the others |
|---|---|---:|---:|---:|
| 1 | Binding energy | 91 | 84 | 0.0037 |
| 1 | Binding energy, infinite lattice | 41 | 41 | |
| 2(a, b) | Energy | 26 | 26 | |
| 3 | Double occupancy | 78 | 78 | |
| 4(a, b) | Energy | 26 | 26 | |
| 5(a, b) | Double occupancy | 104 | 103 | 0.0013 |
| 5(c) | Double occupancy | 88 | 86 | 0.0013 |
| 6(a) | Energy | 52 | 41 | 0.0018 |
| 6(c) | Energy | 52 | 49 | 0.0357 |
| 6(d) | Double occupancy | 13 | 13 | |

**Open question: Fig. 1(a), 40 sites.** At $U = -8$ to $-2$, the seven published binding energies are larger than ours. No Gaussian state with two electrons on average reaches them. A mean number that is larger by less than 0.01 would explain them ([`2308_06700_binding_number.csv`](2308_06700_binding_number.csv)). The values for 20 and 60 sites agree.

**Open question: Fig. 5.** For $\rho = 1 / 4$ and $U = -12$ on $10 \times 10$ sites, the published double occupancy is 0.2291 in both panels and ours 0.2303. The energy of this state in Fig. 4(a) agrees with ours, but no Gaussian state with 50 electrons on average has [both published values](#consistency-of-the-published-curves). For $\rho = 0.1$ and $U = -2$, the figure shows 0.0108 and we find 0.0117.

The next table compares the published references with ours:

| Figure | Reference | Points | Agree | Largest distance |
|---|---|---:|---:|---:|
| 2(a) | Energy, MPS | 13 | 4 | 0.0088 |
| 2(b) | Energy, MPS | 13 | 6 | 0.0407 |
| 3 | Double occupancy, MPS | 78 | 64 | 0.0008 |
| 6(a) | Energy, MPS | 52 | 43 | 0.0083 |
| 4(a) | Energy, QMC | 13 | 1 | 0.0030 |
| 4(b) | Energy, QMC | 13 | 3 | 0.0120 |
| 5(a, b) | Double occupancy, QMC | 104 | 45 | 0.0017 |

Wherever a published MPS energy differs from the exact one, it is higher, as expected for a variational method. This concerns the rings of 60 sites. Some published errors in Figs. 2(c, d) and 6(b) are also lower than ours, by up to 0.0011 on 40 sites and 0.0019 on 60 sites, as expected if the published MPS energies behind them are higher than the exact ones. On 20 sites, all published errors agree with ours. The distances from the Monte Carlo values contain the statistical errors of both calculations and the effects of the finite time step.

## Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/) is older than this calculation.

- For Fig. 6(a, c), it shows the lowest energies from searches without a unit cell, 57 of which agree with the paper, and a second set of states that was selected at each point after a look at the published energies, 94 of which agree. The rule above gives 90.
- Its Figs. 2, 4 and 6 use the published MPS and QMC energies as references. Ours show the errors relative to the Bethe ansatz and our own Monte Carlo energies.
- Its figures contain the published points and additional states. Ours have the layout of the published ones.

## Monte Carlo calculation on squares

[`projector.py`](projector.py) computes $\langle v \vert e^{-\theta H / 2} O e^{-\theta H / 2} \vert v \rangle / \langle v \vert e^{-\theta H} \vert v \rangle$ for a Slater determinant $v$, which tends to the ground-state value of the operator $O$ for large $\theta$. The exponential is divided into steps of the length $\delta \tau$ ([`hubbard_projector`](../../src/gaussianx/models/hubbard_projector.py)). For $U < 0$ and equal numbers of both spins, the field that replaces the interaction acts on both spins in the same way. The weight of a path is then the square of a real determinant, and there is no sign problem. [Shi, Chiesa and Zhang](https://arxiv.org/abs/1504.00925) describe this decomposition in their Appendix A. A [test](../../test/variational/test_hubbard_projector.py) compares small systems with the sum over all configurations of the field.

Our figures use $\theta = 64$, $\delta \tau = 0.0125$ and eight chains per point, which discard 512 sweeps and keep 2,048 ([`projector_production.csv`](projector_production.csv)). The paper on the repulsive model by [Kraus and Cirac](../kraus_hubbard/README.md) uses the same calculations after a particle–hole transformation, and four chains on $12 \times 12$ sites with $\delta \tau = 0.025$. A weak random potential selects the first determinant where the lowest level is only partly filled. It is absent from the projection.

~~~sh
cd benchmarks/hubbard_fgs
python projector.py --grid sizes --length 64 --dt 0.0125 --seeds 8 --warmup 512 --samples 2048 --shard 0 128
python projector_analysis.py --from-runs  # collects the runs of all settings that the script lists
python projector_analysis.py              # evaluates the stored means over 32 sweeps
~~~

The means over 32 consecutive sweeps are stored in [`projector_blocks`](projector_blocks), the settings of each chain in [`projector_chains.csv`](projector_chains.csv), and the results of each setting in [`projector_estimates.csv`](projector_estimates.csv).

### Sampling checks and comparison with the drawings

There are 4,080 chains in 584 groups with the same parameters, 16 of them on rings with two and four sites and 4,064 on squares. The largest error of the trace of the density matrix is below $5 \times 10^{-9}$. The two papers use 100 of the groups, 96 with $L \le 10$ and four with $L = 12$. For these, the split $\widehat R$, which compares the variation between and within half-chains, is at most 1.123 for the energy and 1.096 for the double occupancy. It exceeds 1.05 in 17 and 13 cases.

The next table counts the changes that exceed twice their standard error. The first two rows compare values from the same chains, the others values from different chains.

| Change | Energy | Double occupancy | Cases |
| --- | ---: | ---: | ---: |
| Second half of the sweeps instead of the first | 7 | 6 | 100 |
| Central quarter of the path instead of the central half | 10 | 12 | 100 |
| Half the time step, $\theta = 32$ | 8 | 35 | 100 |
| Half the time step, $\theta = 64$ | 6 | 42 | 96 |
| $\theta$ from 32 to 64, $\delta \tau = 0.025$ | 14 | 16 | 100 |
| $\theta$ from 32 to 64, $\delta \tau = 0.0125$ | 16 | 14 | 96 |
| $\theta$ from 64 to 128, $\delta \tau = 0.025$ | 1 | 1 | 40 |
| Eight times as many sweeps, $\theta = 32$, $\delta \tau = 0.025$ | 2 | 3 | 24 |

The double occupancy thus still depends on the time step. The leading error of the product is quadratic in $\delta \tau$, so the combination $(4 x_{\delta \tau} - x_{2 \delta \tau}) / 3$ of two results $x$ would remove it. A third time step at $\theta = 32$ tests this assumption: 7 of 96 energies and 9 of 96 double occupancies change by more than the 95% interval ([`projector_steps.csv`](projector_steps.csv)). The figures contain no extrapolated values.

The next table counts the published points that agree with ours, without and with the 95% interval of our sampling error. At $U = 0$ we use free electrons ([`2308_06700_projector.csv`](2308_06700_projector.csv)).

| Panel | Without sampling error | With sampling error | Points |
| --- | ---: | ---: | ---: |
| 4(a), energy | 1 | 5 | 13 |
| 4(b), energy | 3 | 3 | 13 |
| 4(c), relative error | 4 | 21 | 52 |
| 4(d), relative error | 4 | 14 | 52 |
| 5(a), double occupancy | 25 | 31 | 52 |
| 5(b), double occupancy | 20 | 31 | 52 |

**Small systems.** On rings with two and four sites, the product of the steps can be evaluated without sampling. Eleven of twelve 95% intervals contain its value ([`projector_checks.csv`](projector_checks.csv)). On $4 \times 4$ sites at $U = -4$, all 14 intervals of the energy contain the exact ground-state energy, but only 8 of the 14 intervals of the double occupancy contain the exact value. At half filling, $\theta = 64$ and $\delta \tau = 0.0125$, we find $0.384675 \pm 0.000168$ instead of 0.384874.

**Another program.** We ran [SAFIRE 1.0](https://github.com/SFQMC/SAFIRE/tree/f80d1e5f5c91c2ef6a806285b6a080356fda9318) on $4 \times 4$ sites at $U = -4$ ([`2308_06700_safire.csv`](2308_06700_safire.csv)). It evolves a population of walkers, and its results depend on the trial state. With the sum of all paired determinants of the partly filled level as the trial state, it gives the energies per site −1.682199(142) and −2.850954(168) for four and eight electrons per spin. The exact values are −1.682471 and −2.851366. With the single determinant of our program as the trial state, it gives −1.667640(210) and −2.807777(301). The median time of four runs on one processor core was 96 and 174 seconds for SAFIRE and 32 and 42 seconds for our program, with different numbers of samples ([`2308_06700_projector_timing.csv`](2308_06700_projector_timing.csv)).

### Checking Figs. 4 and 5 at all twelve attractions

On $4 \times 4$ sites, exact diagonalization gives the energy $e$ per site and the double occupancy for four and eight electrons of each spin at $U = -1, \ldots, -12$ ([`2308_06700_exact_curve.csv`](2308_06700_exact_curve.csv)). We compare the published errors in Fig. 4(c, d) with $\vert 1 - G / e \vert$, where $G$ is the lowest energy of a Gaussian state, and the published double occupancies in Fig. 5(a, b) with the exact ones ([`2308_06700_ed_comparison.csv`](2308_06700_ed_comparison.csv)).

| Electrons of each spin | Published error higher | Equal | Lower | Double occupancies that agree |
|---:|---:|---:|---:|---:|
| 4 | 12 | 0 | 0 | 7 of 12 |
| 8 | 9 | 0 | 3 | 5 of 12 |

At half filling and $U = -12$, for example, the published error is 0.005840 and ours 0.008429. The paper does not state the Monte Carlo energies of this lattice, so the reason remains open. The two energies would have to change by the following amount. Let both of them change by at most $\eta$, let $r$ be the published error, and $p = 1 \pm r$. The equation $G' = p e'$ for the changed energies has a solution if $\vert G - p e \vert \le (1 + p) \eta$. For this example, the smallest $\eta$ is 0.0083. The column `minimum_common_shift` contains it for all points, with the uncertainties of $G$ and $r$ taken into account.

Our Monte Carlo calculation with $\theta = 64$ and $\delta \tau = 0.0125$ agrees with the exact results within the 95% intervals for all 24 energies and 21 of 24 double occupancies.

**Symmetry.** The diagonalization is restricted to states that do not change under translations, the symmetries of the square, or an exchange of the spins. This sector always contains a ground state for $U < 0$. To see this, write the wave function as a matrix $X$ whose rows and columns belong to the occupations of the two spins. The Hamiltonian acts as

$$
X \ \mapsto \ K X + X K - \vert U \vert \sum_i N_i X N_i ,
$$

where $K$ is the kinetic energy of one spin and $N_i$ the diagonal matrix of the occupation of site $i$. If $X$ is a ground state, so is $X^\dagger$, and we can choose $X$ Hermitian. Now replace its eigenvalues $\lambda_j$ by $\vert \lambda_j \vert$. The norm and the kinetic energy stay the same. The interaction energy cannot rise, because it is a sum of terms $- \vert U \vert \lambda_j \lambda_k \vert (N_i)_{j k} \vert^2$. Hence there is a ground state whose matrix $X$ has no negative eigenvalues. A symmetry of the lattice acts on $X$ from both sides with the same matrix, a permutation with signs. The average of $X$ over all symmetries is therefore again a ground state, and it is not zero because its trace is positive. The real part of this average has the same trace. It is symmetric, and since the number of electrons of each spin is even, the state does not change when the spins are exchanged.

At $U = -4$, a calculation that uses only the inversion of the square has the same energies and double occupancies within $10^{-14}$ ([all symmetries](2308_06700_exact_square.csv), [inversion](2308_06700_exact_square_inversion.csv)).

## States with the published energies of Fig. 6

The following sections derive bounds and examples for the energies in Fig. 6(a, c). They use the repulsive model with the repulsion $g = - U$ and $n = N_\uparrow$ electrons of each spin. The spin vector of a site is $\langle c^\dagger \boldsymbol\sigma c \rangle$ with the Pauli matrices $\boldsymbol\sigma$, so that its length is at most 1. All energies belong to the attractive model.

### Spin spirals on the half-filled ring

Eight published energies of the half-filled ring with 60 sites lie above the lowest one. An antiferromagnet whose spin direction makes one additional turn around the ring has the published energy at $g = 4, 8, 9$ and 11. At $g = 4$, for example, its energy per site is −2.467903, and the figure shows −2.467882. The published errors in Fig. 6(b), however, do not belong to this state. With the MPS energies of Fig. 6(a), the errors of the spiral differ from them by 0.00005 to 0.0004 more than the accuracy of the reading, while those of the lowest state agree ([`2308_06700_ring_spirals.csv`](2308_06700_ring_spirals.csv)). Other numbers of turns are impossible, as the following argument shows.

Consider a determinant with one electron per site. Let it be stationary, so that its projector $P$ commutes with the mean-field Hamiltonian $F = T - S$, where $T$ is the hopping matrix and $S_i$ the product of $g / 2$, the spin vector of site $i$ and the Pauli matrices. Up to a rotation of all spins, let

$$
S_i = z \sigma_z + R \thinspace [\cos(q i) \thinspace \sigma_x + \sin(q i) \thinspace \sigma_y] , \qquad q = \pi - \frac{2 \pi m}{L} , \qquad 0 \le m \le 30 .
$$

Reflections cover the opposite sense of rotation. With $x^2 = z^2 + R^2$, where $x \le g / 2$, the energy per site is $e = \mathrm{Tr}(F P) / L + x^2 / g - g / 4$. It has the lower bound

$$
e \ge \Phi(x^2) + \frac{z^2 + R^2 \sin^2(\pi m / L)}{(2 + x)^3} , \qquad \Phi(s) = \frac{s}{g} - \frac{g}{4} - \frac{1}{L} \sum_k \sqrt{\epsilon_k^2 + s} , \qquad \epsilon_k = - 2 \cos k .
$$

To derive it, use $\mathrm{Tr} (F P) \ge - \mathrm{Tr} \vert F \vert / 2$, which follows from $\mathrm{Tr} F = 0$, and compare $F^2 = D - (T S + S T)$ with $D = T^2 + x^2$. On the interval $[0, (2 + x)^2]$, the second derivative of $\sqrt u$ is at most $- 1 / [4 (2 + x)^3]$. Hence $\sqrt u$ lies below each of its tangents by at least $1 / [8 (2 + x)^3]$ times the square of the distance. Apply this to every pair of eigenvalues of $D$ and $F^2$, multiply by the squared overlap of the two eigenvectors, and add. The linear term vanishes because $S_i$ has no trace. The quadratic term is $\mathrm{Tr} (T S + S T)^2 = 16 L [z^2 + R^2 \sin^2(\pi m / L)]$, because every bond contributes the square of the sum of the fields at its ends.

For $g = 4, \ldots, 12$, the published energies exceed the minimum of $\Phi$ by less than 0.0015 including the accuracy of the reading. The function $\Phi$ decreases up to $s = 16 / 9$, where it still exceeds the published energy by more than 0.005. An agreement therefore requires $4 / 3 < x \le 6$. In this range $x^2 / (2 + x)^3 \ge 0.048$, and for $m \ge 4$ the second term of the bound is at least $0.048 \sin^2(\pi / 15) > 0.0020$, which is too much. Only $m = 0, 1, 2, 3$ remain. The same term limits $z^2$ to $0.0015 \times 8^3$, so that $R > 1$.

Let $b_k$ and $d_k$ be half the sum and half the difference of $\epsilon_k$ and $\epsilon_{k - q}$. The eigenvalues of $F$ are $b_k \pm w_k$ with $w_k = \sqrt{(d_k - z)^2 + R^2}$. Since $\vert b_k \vert \le 2 \sin(3 \pi / 60) < 0.313$, a gap of more than 1.37 separates the two bands. If $P$ is not the projector onto the lower band, the energy per site is higher by more than $1.37 / 60$, which is too much. For the lower band, the derivatives of the energy with respect to $R$ and $z$ give

$$
\frac{1}{L} \sum_k \frac{1}{w_k} = \frac{2}{g} , \qquad \sum_k \frac{d_k}{w_k} = 0 .
$$

The values $d_k$ occur in pairs with opposite signs, so the second equation requires $z = 0$. The first one then has a single positive solution. Its energy is the minimum of a convex function, $\Phi(s)$ with $d_k$ in place of $\epsilon_k$. The value of this function at the computed $s = R^2$ and its tangent there enclose the minimum within $2 \times 10^{-11}$. For $m = 2$ and 3, the energies are too high at all couplings, and for $m = 1$ they agree only at the four couplings named above.

### Uniform spin in the repulsive frame

This section gives a lower bound for the energy of a state whose spin vector is the same at every site. Let $B(m)$ be the sum of the $m$ lowest kinetic energies of one spin, with a linear interpolation between integers $m$. The energy per site is at least

$$
e_\mathrm{unif}(n, g) = \min_{j = 0, \ldots, n} \Big[ \frac{B(n + j) + B(n - j)}{V} - g \frac{n (V - n) + j^2}{V^2} \Big] .
$$

To derive this, choose the spin axis along the spin vector and call its length $2 j / V$. There are $n \pm j$ electrons with the two directions, and the variational principle for each of them gives the kinetic energies. If site $i$ contains $s_i$ electrons, Wick's theorem gives a double occupancy of at least $s_i^2 / 4 - j^2 / V^2$. The average of $s_i^2$ is at least $(2 n / V)^2$. Subtracting $g n / V$ leads back to the attractive model. Between integers the bound is a concave function of $j$, so its minimum lies at an integer. Plane waves have this energy. After a rotation of the spin vector into the plane perpendicular to the original axis, both spins have $n$ electrons again.

Of the 52 published energies in Fig. 6(c), 11 lie above this value and are thus not the lowest energies of Gaussian states. Another 20 lie below it and require a spin vector that varies in space ([`2308_06700_uniform_spin.csv`](2308_06700_uniform_spin.csv)). For $n = 13$ and $g = 10$ and 11, the minimum has $j = 8$ and lies 0.0022 and 0.0031 below the published energies.

### Stationary determinants with constant charge and spin

The published energies for $n = 13$ at $g = 10$ and 11 could belong to an excited state. We therefore ask whether a stationary determinant with the same charge and the same spin vector at every site has one of them. For $g = 10$ the answer is no. For $g = 11$ there is one, and all its spins are parallel. The orbitals need not be plane waves.

Let $2 j / V$ again be the length of the spin vector. For $j = 0$, the energy is at least that of two Fermi seas with 13 electrons, which lies above the published values. For $j > 0$, choose the spin axis along the vector. The projector onto the occupied orbitals commutes with the mean-field Hamiltonian, which is $F = T - (g j / V) \sigma_z$ up to a constant. The condition $N_\uparrow = N_\downarrow$ along the original axis adds no Lagrange multiplier to $F$, because a rotation of all spins changes $N_\uparrow - N_\downarrow$ to first order without a change of the energy.

The determinant is thus an eigenvector of the sum of $F$ over the 26 electrons. Expand it in determinants $I$ of plane waves with spins along the axis. Each of them belongs to the same eigenvalue. If $I$ contains $13 + k$ and $13 - k$ electrons with the two directions and has the kinetic energy $K_I$, this eigenvalue is $K_I - 2 g j k / V$, and the total energy is

$$
E = K_I - \frac{g}{V} [ 13 (100 - 13) + k^2 ] + \frac{g}{V} (j - k)^2 .
$$

This also holds if a degenerate level of $F$ is only partly filled. For a given $k$, the first two terms are lowest if the electrons fill the lowest levels. Call this value $B_k$. The table lists all $k$ for which $B_k$ lies below the published energy ([`2308_06700_uniform_excitations.csv`](2308_06700_uniform_excitations.csv)). It contains the difference $E - B_k$ that the published energy requires, the smallest positive energy that moves one electron to a higher level, and a lower bound for all larger excitations.

| $g$ | $\vert k \vert$ | Required $E - B_k$ | Smallest excitation | Next one at least |
|---:|---:|---:|---:|---:|
| 10 | 8 | 0.199630 to 0.241537 | 0.381966 | 0.763932 |
| 11 | 8 | 0.290453 to 0.332360 | 0.381966 | 0.763932 |
| 11 | 12 | 0.146181 to 0.188088 | 0.145898 | 0.291796 |
| 11 | 13 | 0.132249 to 0.174156 | 0.145898 | 0.236067 |

Since $g (j - k)^2 / V \le E - B_k < 0.333$, the distance between $j$ and $k$ is below 2. Hence $k$ is positive, and $k = 8$ cannot occur together with 12 or 13. For $k = 12$ and 13, the spins of the minority can only have zero momentum, because every other momentum costs at least 0.381966. The block of the projector for this spin therefore contains only the constant orbital $\vert 0 \rangle$, and the block between the two spins has the form $\vert v \rangle \langle 0 \vert$. Its diagonal elements in position space vanish, because the spin vector points along the axis at every site. The constant orbital is nowhere zero, so $v = 0$. The number of electrons with each direction is thus sharp. As $j$ is the mean value of $k$, $j = k$ in all cases, and the required $E - B_k$ must be an excitation energy. This holds only for $g = 11$ and $k = 13$. For $k = 12$, the smallest excitation misses the interval by 0.0003.

For $k = 13$, all 26 spins are parallel, and one electron moves from the momentum $(3, 0)$ to the empty momentum $(2, 2)$ in units of $2 \pi / 10$. The energy per site is −2.093951, and the figure shows $-2.093878 \pm 0.000210$. This state is not stable. Moving the electron back by a rotation of the orbitals lowers the energy. After the transformation to the attractive model, the difference of the two numbers is sharp, while the total number has the variance 26.

### A conical spiral in Fig. 6(c)

A state whose spin vector changes its direction but not its length can have the published energy at $n = 13$ and $g = 10$. Let $Q = (1, 1) \thinspace 2 \pi / 10$, and add to the hopping at each site $x$ the matrix

$$
\begin{pmatrix}
R \cos \phi & R \sin \phi + i A \cr
R \sin \phi - i A & - R \cos \phi
\end{pmatrix} , \qquad \phi = Q \cdot x ,
$$

in the order down, up. In a basis in which the constant field $A$ is diagonal, the rotating field $R$ couples the momenta $k$ and $k - Q$. With half the sum $b_k$ and half the difference $d_k$ of their kinetic energies, the two levels are $b_k \pm w_k$ with $w_k = \sqrt{(d_k - A)^2 + R^2}$. The electrons fill the lowest 26 levels. At four momenta $k$ both levels are filled, and at a set $S$ of 18 momenta only the lower one. The state is stationary if

$$
\frac{1}{V} \sum_{k \in S} \frac{1}{w_k} = \frac{2}{g} , \qquad \sum_{k \in S} \frac{d_k}{w_k} = 0 .
$$

Then every site contains 0.26 electrons, the length of the spin vector is $2 \sqrt{A^2 + R^2} / g$, and the energy per site is the sum of the filled levels divided by $V$, plus $(A^2 + R^2) / g - 13 (100 - 13) g / V^2$.

At $g = 10$, the solution $A = 0.576542$, $R = 0.494191$ has the energy −1.975299, and the figure shows $-1.975286 \pm 0.000210$. A gap of 0.120 separates the filled from the empty levels. With the same filling there are stationary states at $g = 8, 9$ and 11, but their energies do not agree ([`2308_06700_conical.csv`](2308_06700_conical.csv)). We selected this spiral after a look at the published value. It is an example and not a complete list of stationary spirals.

### Two orthogonal spin waves in Fig. 6(c)

For $n = 25$, the evolution in the $2 \times 2$ unit cell ends at a state with a closed form. Let the electrons move in the field

$$
K(h) = T + \frac{h}{\sqrt 2} [ (-1)^x \sigma_z + (-1)^y \sigma_x ] , \qquad h \ge 0 ,
$$

where $x$ and $y$ are the coordinates of a site. This field couples groups of four momenta, which differ by $(\pi, 0)$, $(0, \pi)$ and $(\pi, \pi)$. To label the groups, each component of $10 k / (2 \pi)$ runs over the integers from −2 to 2. Write $a = 2 \cos k_x$, $b = 2 \cos k_y$ and $z = h^2$. In each group, $K$ has the eigenvalues $\pm \omega_+$ and $\pm \omega_-$, each twice, with

$$
\omega_\pm = \sqrt{a^2 + b^2 + z \pm 2 r} , \qquad r = \sqrt{a^2 b^2 + z (a^2 + b^2) / 2} .
$$

This follows from $K = - a \tau_z - b \nu_z + h (\tau_x \sigma_z + \nu_x \sigma_x) / \sqrt 2$, where the Pauli matrices $\tau$ and $\nu$ act on the four momenta of a group: $\tau_x$ adds $(\pi, 0)$ and $\nu_x$ adds $(0, \pi)$. The square of $K$ is a constant plus three products of Pauli matrices that anticommute, with the coefficients $2 a b$, $- \sqrt 2 \thinspace h a$ and $- \sqrt 2 \thinspace h b$. The matrix $\tau_x \nu_x \sigma_y$ anticommutes with $K$.

Fill both levels $- \omega_+$ in each of the 25 groups. Their energy per site is $- \overline{\omega_+} / 2$, where the bar denotes the average over the groups. The state does not change under a translation by one site followed by a rotation of the spin by $\pi$. Together with the exchange of the two axes, this makes the charge constant and the spin vector proportional to the field. The derivative of the energy with respect to $h$ gives the length of this vector and the condition for a stationary state with $h > 0$,

$$
\frac{1}{g} = \chi(z) , \qquad \chi(z) = \frac{1}{4} \thinspace \overline{ \frac{1 + (a^2 + b^2) / (2 r)}{\omega_+} } .
$$

The function $\chi$ decreases to zero. The solution is therefore $h = 0$ up to $g_c = 1 / \chi(0) = 4.022416$ and a single $h > 0$ above. The energy per site is

$$
e = - \frac{\overline{\omega_+}}{2} + \frac{h^2}{g} - \frac{3 g}{16} .
$$

It agrees with all twelve published energies for $U < 0$, and with the end of the evolution within $10^{-12}$ ([`2308_06700_double_q.csv`](2308_06700_double_q.csv)). For $g \le 4$, the state contains the momenta $(\pm 2, \pm 2)$ in units of $2 \pi / 10$, while the Fermi sea contains $(\pm 3, 0)$ and $(0, \pm 3)$ instead. It is stationary but unstable against a rotation of these orbitals into each other. For $g = 5$ and 6, the earlier search found states with energies lower by 0.0108 and 0.0022.

### A constrained minimum on the square

The state of the previous section has the lowest energy of all Gaussian states with the same mean numbers that fulfil two conditions in the repulsive model:

1. The spin vector is a sum of the three patterns $(-1)^x$, $(-1)^y$ and $(-1)^{x + y}$. The vectors that multiply them are orthogonal to each other, and some of them may vanish.
2. Each of the 25 groups of momenta contains two electrons on average, both spins together.

Neither the charge of each site nor pairing is restricted. To prove this, let $\mathbf m_i$ be the spin vector and choose the field $\mathbf h_i = - g \mathbf m_i / 2$. By the first condition, it has the same length $\sqrt z$ at all sites. The bound on the double occupancy in the section on uniform spin then gives

$$
\frac{E}{V} \ge \frac{\mathrm{Tr} [(T + \mathbf h \cdot \boldsymbol\sigma) \gamma]}{V} + \frac{z}{g} - \frac{3 g}{16} ,
$$

where $\gamma$ is the density matrix. Choose the spin axes such that the three patterns have the coefficients $A \sigma_z$, $B \sigma_x$ and $C \sigma_y$ with $z = A^2 + B^2 + C^2$. The third term anticommutes with the kinetic energy and with the first two terms. The levels therefore have the same form as above with

$$
r^2 = a^2 b^2 + a^2 B^2 + b^2 A^2 .
$$

By the second condition and $0 \le \gamma \le 1$, each group contributes at least $- 2 \omega_+$. For a given $z$, $\omega_+$ is an increasing and concave function of $r^2$. Shifting $C^2$ to $A^2$ and $B^2$ and averaging over the exchange of the two axes therefore shows that the average of $\omega_+$ is largest for $A^2 = B^2 = z / 2$ and $C = 0$. The bound then becomes the formula for $e$ above. Its derivative with respect to $z$ is $1 / g - \chi(z)$, so its minimum is the stationary state, which attains the bound.

The second condition is essential. The Fermi sea has the same mean numbers, but four of the groups contain four electrons and four others none, and for $g \le 4$ its energy is lower. The evolution in imaginary time in the $2 \times 2$ unit cell conserves these numbers. In our calculations, a first state that fills the lowest band ends at the constrained minimum, which has the published energies.

## Consistency of the published curves

These tests use the published points and bounds, without our own states.

- **Half-filled ring with 60 sites.** Figs. 2 and 6 both show it. Their errors agree at all 13 couplings. The MPS energies of Fig. 6(a) lead to these errors at all 13 couplings, those of Fig. 2(b) at 7 ([`2308_06700_shared_ring.csv`](2308_06700_shared_ring.csv)).
- **Energy and double occupancy of the same state.** Let $E(g)$ be the energy of any Gaussian state at $U = - g$, $d$ its double occupancy, and $B(g')$ the lowest energy of a Gaussian state with the same mean numbers at another attraction $g'$. Then $E(g) + (g - g') V d \ge B(g')$. Of 107 pairs of published values, two violate this inequality, both for $\rho = 1 / 4$ and $U = -12$ on $10 \times 10$ sites ([`2308_06700_joint_bounds.csv`](2308_06700_joint_bounds.csv)). A mean number that differs by at least 0.0028 from 50 would be necessary to fulfil it.
- **Slope of the Monte Carlo energies.** The ground state at $g$ is a trial state at $g + 1$ and vice versa, so that $d(g) \le e(g) - e(g + 1) \le d(g + 1)$ for the energy $e$ per site. On $10 \times 10$ sites at half filling, the published values violate this at $g = 8, 9$ and 11. At least one energy would have to change by 0.0040 ([`2308_06700_qmc_slopes.csv`](2308_06700_qmc_slopes.csv)). The errors in Fig. 4(c, d) allow a similar test on all squares, which 10 of 88 pairs of neighboring couplings fail ([`2308_06700_ratio_slopes.csv`](2308_06700_ratio_slopes.csv)).
- **Slope in Fig. 6(c).** The lowest energy per site of any fixed set of states with these mean numbers changes by at most $\rho_\uparrow$ if $U$ changes by 1. For $\rho_\uparrow = 0.13$ the published energy changes by 0.139 between $U = -12$ and $-11$. The curve therefore does not follow the lowest energy of one set of states.

## Timings

[`hubbard_states.py`](../methods/hubbard_states.py) compares two ways to compute the same Gaussian states, on an Apple M1 Ultra with JAX 0.12.1. "Full" uses the covariance matrix of all sites and "reduced" the momenta for equal numbers of both spins and the occupied orbitals otherwise. The table gives the median time of five calls after compilation ([`hubbard_states.csv`](../methods/hubbard_states.csv)). The second and third rows contain 30 steps of the evolution in imaginary time.

| Calculation | Full (s) | Reduced (s) | Difference of the total energy |
| --- | ---: | ---: | ---: |
| Square, $L = 10$, 25 electrons of each spin, twelve couplings | 0.02850 | 0.000257 | $6 \times 10^{-13}$ |
| Ring, $L = 40$, five electrons of each spin in the repulsive model | 0.05994 | 0.001340 | $6 \times 10^{-13}$ |
| Square, $L = 10$, 25 electrons of each spin in the repulsive model | 0.16400 | 0.030881 | $7 \times 10^{-11}$ |

Before the covariance matrix was built by Fourier transforms, the first row took [0.157 s](../methods/hubbard_states_before_fft.csv).

## Tables of the earlier calculation

The benchmark page refers to the following tables. `data/figures.csv` replaces the first four. The scripts that wrote the tables, and longer notes, are in the [version of 29 December 2026](https://github.com/LionSR/gaussianx/tree/4aff0544/benchmarks/hubbard_fgs).

| Table `2308_06700_….csv` | Content |
|---|---|
| [`fig1_two_body`](2308_06700_fig1_two_body.csv), [`fig2_3_1d`](2308_06700_fig2_3_1d.csv), [`fig4_5_2d`](2308_06700_fig4_5_2d.csv), [`fig6_imbalanced`](2308_06700_fig6_imbalanced.csv) | Curves of the figures. The last one contains the lowest energies from searches without a unit cell. |
| [`balanced`](2308_06700_balanced.csv), [`solution_checks`](2308_06700_solution_checks.csv), [`real_space`](2308_06700_real_space.csv) | States with equal numbers of both spins from the gap equation and from an evolution in imaginary time, their repetition with another root finder, and four calculations with the covariance matrix of all sites |
| [`gaussian_bounds`](2308_06700_gaussian_bounds.csv), [`bound_comparison`](2308_06700_bound_comparison.csv), [`auxiliary_bounds`](2308_06700_auxiliary_bounds.csv), [`occupancy_cost`](2308_06700_occupancy_cost.csv), [`joint_bounds`](2308_06700_joint_bounds.csv), [`binding_number`](2308_06700_binding_number.csv) | Rigorous bounds on the lowest energy of Gaussian states with equal mean numbers, and what they imply for the published points |
| [`comparison`](2308_06700_comparison.csv), [`published_ratios`](2308_06700_published_ratios.csv), [`shared_ring`](2308_06700_shared_ring.csv) | Published points and the older calculated values, and published errors recomputed from the published energies |
| [`spin_starts`](2308_06700_spin_starts.csv), [`spin_families`](2308_06700_spin_families.csv) | All searches for Fig. 6 without a unit cell, and their summary |
| [`waves`](2308_06700_waves.csv), [`branches`](2308_06700_branches.csv), [`ratios`](2308_06700_ratios.csv), [`square_examples`](2308_06700_square_examples.csv) | Spin waves on the rings, all stationary states compared with Fig. 6(a, c) and with (b), and one state for each published energy on the square |
| [`ring_spirals`](2308_06700_ring_spirals.csv), [`uniform_spin`](2308_06700_uniform_spin.csv), [`uniform_excitations`](2308_06700_uniform_excitations.csv), [`conical`](2308_06700_conical.csv), [`double_q`](2308_06700_double_q.csv) | States of the section on Fig. 6 |
| [`exact_square`](2308_06700_exact_square.csv), [`exact_square_inversion`](2308_06700_exact_square_inversion.csv), [`exact_curve`](2308_06700_exact_curve.csv), [`ed_comparison`](2308_06700_ed_comparison.csv) | Exact diagonalization on $4 \times 4$ sites |
| [`qmc_slopes`](2308_06700_qmc_slopes.csv), [`ratio_slopes`](2308_06700_ratio_slopes.csv) | Inequalities between the published Monte Carlo values |
| [`projector`](2308_06700_projector.csv) | Our Monte Carlo results next to the published ones, written by [`projector_analysis.py`](projector_analysis.py) |
| [`safire`](2308_06700_safire.csv), [`projector_timing`](2308_06700_projector_timing.csv) | Results and run times of SAFIRE and of our program |
