# Energy gradients from samples on the open 2 × 4 Hubbard ladder

On a large lattice, the energy gradient of a rotated Slater state has to come from samples. This benchmark compares the four estimators of [`gaussianx.observable.fock_estimators`](../../src/gaussianx/observable/fock_estimators.py) on a lattice where the exact gradient is known: eight sites in two rows with open ends, four electrons of each spin, and the Hamiltonian

$$H = - \sum_{\langle i, j \rangle, \sigma} \bigl( c^\dagger_{i \sigma} c_{j \sigma} + \mathrm{h.c.} \bigr) + U \sum_i n_{i \downarrow} n_{i \uparrow} ~.$$

~~~sh
python benchmarks/hubbard_2x4/benchmark_estimators.py --figures minima --workers 2  # the minimizations
python benchmarks/hubbard_2x4/benchmark_estimators.py                               # the estimators, one after the other
python benchmarks/hubbard_2x4/benchmark_estimators.py --stage collect               # the tables in `data/`
~~~

The 64 minimizations take about 25 minutes on two cores and the eight comparisons of the estimators about 6 minutes on one. The exact values come from [`gaussianx.ed`](../../src/gaussianx/ed), which needs the extra `quspin`.

## The state

A Slater determinant $\rho_0$, or at $T = 1$ a canonical ensemble with four electrons of each spin, is changed by a unitary $R$. It rotates the orbitals of the up electrons by a matrix that depends on the numbers $d_k = 0, 1$ of down electrons on the sites $k$:

$$\rho = R \rho_0 R^\dagger ~, \qquad R_\uparrow(d) = \exp \Bigl( B_0 + \sum_k d_k B_k \Bigr) P(d) ~,$$

with real antisymmetric matrices $B$. The chart `linear` has $P = 1$ and starts from the mean-field state. In the chart `conditional_permutation`, $P(d)$ first moves the up electrons to the sites without a down electron, which gives the thermal state of the atomic limit at $T = 1$. The unitary does not change the entropy of $\rho_0$, which is known exactly.

## Lowest states

Total free energies in units of the hopping, with the mean number of doubly occupied sites per site and the mean of $S^z_i S^z_j$ over the bonds ([`states.csv`](data/states.csv)):

| $U$ | $T$ | exact | mean field | atomic limit | lowest state | its chart | double occupancy: exact, lowest state | $\langle S^z_i S^z_j \rangle$: exact, lowest state |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 4 | 0 | −5.0125 | −4.2976 | 0 | −4.7929 | `linear` | 0.0985, 0.1020 | −0.0950, −0.1183 |
| 4 | 1 | −7.5861 | −5.1209 | −4.5149 | −6.4924 | `linear` | 0.0996, 0.1635 | −0.0507, −0.0396 |
| 8 | 0 | −3.0259 | −2.3963 | 0 | −2.8010 | `linear` | 0.0386, 0.0373 | −0.1264, −0.1692 |
| 8 | 1 | −5.8439 | −2.4077 | −4.2539 | −5.0660 | `conditional_permutation` | 0.0268, 0.0144 | −0.0553, −0.0359 |

For every point, eight minimizations of the free energy start in each chart, one from $R_\uparrow = P$ and seven from random matrices $B$ ([`minima.csv`](data/minima.csv)). All of them converge. They use the exact energy, a sum over the 70 configurations of the down electrons (`operator.fock_hubbard.enumerated_energy`). At $T = 1$, at least seven of the eight starts in the better chart end in the lowest state. At $T = 0$ they end in different states, and the second lowest is higher by 0.0012 for $U = 4$ and by 0.0039 for $U = 8$. Still lower states may exist.

The unitary leaves the distribution of the down electrons unchanged. At $T = 0$ it stays that of a Slater determinant, in which the densities on two sites are never positively correlated. In the exact ground state, the largest correlation $\langle n_i n_j \rangle - \langle n_i \rangle \langle n_j \rangle$ of the down electrons is positive, 0.041 for $U = 4$ and 0.066 for $U = 8$, so no state of this form is exact.

## Estimators

A sample consists of the sites of all electrons and of the occupied orbitals of $\rho_0$, drawn without a Markov chain.

| Estimator | What is summed exactly for each sample | Configurations at which the state vanishes |
|---|---|---|
| `covariance` | nothing: covariance of the local energy and the logarithmic derivative | their contribution is missing |
| `connected_ket` | nothing: derivatives at the sample and at all configurations that $H$ connects with it | included |
| `full_fock` | the occupied orbitals of $\rho_0$ | missing at $T = 0$, where it equals `covariance` |
| `down_marginal` | the occupied orbitals of $\rho_0$ and the sites of the up electrons | included, except where the probability of the down electrons vanishes |

The table compares the gradients from 4,096 samples with the exact one, in the coordinates that the minimizer uses. The two numbers are the norms of the error for the parameters of the down electrons, and for those of the up electrons and the unitary: the median of 16 independent sets of samples. The last column is the time per sample of `down_marginal` in units of that of `covariance`, which takes about 20 µs on one core of an Apple M1 Ultra. [`estimators.csv`](data/estimators.csv) also has the errors with 256 samples, the variances of the energy and all times.

| $U$ | $T$ | state | `covariance` | `connected_ket` | `full_fock` | `down_marginal` | time |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 0 | mean field | 0.24, 0.43 | 0.55, 1.19 | as `covariance` | 0, 0.067 | 1.1 |
| 4 | 0 | lowest | 0.16, 0.35 | 0.46, 1.12 | as `covariance` | 0.051, 0.025 | 1.4 |
| 4 | 1 | mean field | 0.50, 0.77 | 0.53, 1.03 | 0.21, 0.33 | 0.057, 0.10 | 6.5 |
| 4 | 1 | lowest | 0.36, 0.89 | 0.39, 1.09 | 0.089, 0.23 | 0.042, 0.039 | 6.2 |
| 8 | 0 | mean field | 0.25, 0.40 | 1.04, 1.85 | as `covariance` | 0, 0.045 | 1.1 |
| 8 | 0 | lowest | 0.31, 0.35 | 0.57, 1.87 | as `covariance` | 0.15, 0.025 | 1.4 |
| 8 | 1 | atomic limit | 0.029, 3.57 | 0.029, 0.22 | 0.029, 7.36 | 0, 0.12 | 16 |
| 8 | 1 | lowest | 0.62, 1.81 | 0.28, 1.77 | 0.083, 0.91 | 0.020, 0.019 | 13 |

- **Smallest error.** `down_marginal` is the most accurate in all cases. For the up electrons and the unitary its errors at the lowest states are 14 to 94 times smaller than those of `covariance`. For the same accuracy `covariance` would need at least 190 times as many samples, while a sample of `down_marginal` takes at most 13 times as long there.
- **Mean-field states at $T = 0$.** There the average over the up electrons turns $H$ into a one-body Hamiltonian, and the determinant of the down electrons is its eigenstate. The variance of the energy and the error for the down electrons vanish for `down_marginal`.
- **Rare samples.** With 16 times as many samples the errors should fall by a factor of 4. Those of `covariance` at the lowest state for $U = 8$, $T = 0$ fall only from 0.35 to 0.31 and from 0.45 to 0.35, because they come from rare samples close to the zeros of the state. A variance that is estimated from the same samples does not show this.
- **Atomic limit.** All eigenstates of $\rho_0$ are single configurations here, so `covariance` misses nearly the whole gradient, which has the norm 3.62, however many samples it takes. The gradient of `full_fock` comes only from the samples with a doubly occupied site. They are 0.5% of all samples, and single ones contribute up to $10^4$.

The exact gradient takes 4 to 20 ms, as long as 70 to 180 samples of `down_marginal`, because the ladder has only 70 configurations of the down electrons. On a 4 × 4 lattice there are 12,870.
