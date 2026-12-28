# Self-bound dipolar condensates (arXiv:2002.11298)

Y. Wang, L. Guo, S. Yi, and T. Shi, _Theory for Self-Bound States of Dipolar Bose-Einstein Condensates_, Phys. Rev. Research **2**, 043074 (2020), [arXiv:2002.11298](https://arxiv.org/abs/2002.11298), describe clouds of 400 to 12,000 dysprosium atoms that hold together without a trap. The magnetic dipoles all point along $z$, so that a long cloud attracts itself, and a repulsion $g_3$ between three atoms keeps the density finite. The state is a Gaussian state: $N_c$ of the $N$ atoms form a condensate, and the others are pairs of atoms in squeezed modes. Which state has the lowest energy depends on $N$ and on the ratio $\varepsilon_{dd} = a_{dd} / a_s$ of the dipolar length to the scattering length.

- If $N$ or $\varepsilon_{dd}$ is too small, no state is bound, and the cloud expands (the expanding gas, EG in Fig. 2).
- Next comes a self-bound gas (SBG) with one squeezed mode. Its coherent fraction $f_c = N_c / N$ lies between 0 and 0.66.
- For larger values, the cloud is a self-bound liquid (SBL). At the transition $f_c$ jumps to about 0.8 and the density rises. In the liquid, up to 15 modes hold at least 0.5% of the squeezed atoms.

~~~sh
python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage run --workers 4  # 109 runs, 8 hours of processes with two threads
python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage collect          # the tables and the figures
python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage plot             # only the figures
~~~

[`fig1.pdf`](fig1.pdf) to [`fig6.pdf`](fig6.pdf) show the six figures of the paper. [`digitize_2002_11298.py`](digitize_2002_11298.py) reads the published curves and maps from the figure files in the arXiv source.

## Settings that the paper does not state

We inferred four settings from the published numbers. The same four give all six figures.

- **Unit of Fig. 2(c).** The energies are energies per atom in $10^{-6}\thinspace\hbar^2 / (M a_B^2)$, which is 1.049 µK.
- **Mass.** $M$ is 164 times the mass of the proton. With the printed magnetic moment of 9.93 Bohr magnetons, this gives $a_{dd} = 131.8\thinspace a_B$. The mass of the atom would give $130.8\thinspace a_B$.
- **Squeezed modes.** They have no angular momentum around $z$.
- **Grid.** The distance between the nodes grows with the cloud. Our grid has 16 nodes in $\rho$ and 20 in $\vert z \vert$, in a box of 7.5 and 5.4 times the root mean squares of $\rho$ and $z$. We repeat every minimization until the box fits the cloud. A larger box with the same distance between the nodes gives the same energy, but a smaller distance does not, as shown below.

## Differences from the published values

[`agreement.csv`](data/agreement.csv) compares all curves and maps. The table gives the absolute values of the differences. Those of Fig. 4 are relative to the published value, those of Fig. 6 to the maximum of the curve. The radius $\sigma_\rho$ is the distance from the $z$ axis at which the density in the plane $z = 0$ has fallen by a factor $e^2$.

| Figure | Quantity | Points | Median | Largest |
|---|---|---:|---:|---:|
| 1 | probability per 50 atoms | 25 | 0.001 | 0.016 |
| 2(a) | coherent fraction | 1,231 | 0.008 | 0.22 |
| 2(a) | number of atoms at the transition from gas to liquid | 39 | 8 | 37 |
| 2(a) | number of atoms above which there is a condensate (dotted line) | 13 | 14 | 34 |
| 2(b) | coherent fraction for $N = 1000$ | 60 | 0.001 | 0.030 |
| 2(b) | coherent fraction for $\varepsilon_{dd} = 1.92$ | 102 | 0.002 | 0.10 |
| 2(c) | parts of the energy, between 0 and 1.7 | 180 | 0.001 | 0.016 |
| 3(a) | decimal logarithm of the largest density | 1,231 | 0.019 | 0.27 |
| 3(b) | radius $\sigma_\rho$, between 0.08 and 0.27 µm | 1,231 | 0.0009 µm | 0.027 µm |
| 4 | smallest liquid droplet | 22 | 1.5% | 3.2% |
| 5 | number of squeezed modes with at least 0.5% of the squeezed atoms | 1,231 | 0 | 9 |
| 6 | densities | 964 | 0.3% | 8.6% |

- **Transition.** It causes the largest differences. At 13 of the 1,231 points of the maps, the paper finds the other phase. Without these points the coherent fractions differ by at most 0.083 and the numbers of modes by at most 4. Our rows are 25 atoms apart, so our transition is uncertain by 12 atoms.
- **Clouds that expand.** The published maps contain 25 more points, one or two for each $N$, at the smallest values of $\varepsilon_{dd}$. We find no bound state there.
- **Number of modes.** The published Fig. 5 has a step at $\varepsilon_{dd} = 2$: for most $N$ from 750 to 1400, the number rises by one there. This suggests that the grid of the paper changes at this point. Our map has no such step.

**Fig. 1.** The figure shows the distribution of the number of atoms, which is not fixed in a Gaussian state. The paper gives the mean $N = 790$, but not $\varepsilon_{dd}$. Of six values between 1.96 and 2.04, $\varepsilon_{dd} = 2.006$ fits the published distribution best ([`distribution_fits.csv`](data/distribution_fits.csv)). This distribution follows from Eq. (9) of the paper. The formula belongs to a squeezing with the opposite sign of the one in Eq. (7), the state of the paper. In our ground state, nine tenths of the squeezed atoms are in a mode with the sign of Eq. (7). With this sign the distribution is nearly flat: no bin of 50 atoms holds more than 5.4%, where the measured distribution has a peak of 27% ([`distribution.csv`](data/distribution.csv), column `ground_state`).

**Fig. 4.** The published numbers for the Gaussian state are multiples of 20 up to 2,860 atoms and of 100 above. Ours are up to 3% larger. The dashed line belongs to the extended Gross–Pitaevskii equation, a condensate with the Lee–Huang–Yang energy of its quantum fluctuations. The paper takes it from Böttcher et al., Phys. Rev. Research **1**, 033088 (2019). Our dashed line is the smallest number of atoms for which this equation has a bound state. As in the legend of the figure, the dipolar length is $129\thinspace a_B$ for the Gaussian state and $131\thinspace a_B$ for this equation. Our dashed line lies 11 to 15% above the published one, and we do not know why ([`critical_numbers.csv`](data/critical_numbers.csv)).

## The energy depends on the grid

The calculation uses the contact and the dipolar interaction as they are. Their Fourier transform $U(\mathbf k)$ does not decay for large momenta, so pairs of atoms can lower the energy by taking up arbitrarily large momenta. For a uniform condensate of density $n$, second-order perturbation theory gives the energy $-n^2 \Lambda \langle U^2 \rangle / (4 \pi^2)$ per volume, with $\hbar = M = 1$, the largest momentum $\Lambda$ of the grid and the mean square of $U(\mathbf k)$ over all directions. This term grows without limit as the grid becomes finer. For a contact interaction, one usually removes this term by renormalizing the coupling. The paper mentions neither a largest momentum nor a renormalization.

[`refinement.csv`](data/refinement.csv) shows the effect for 1000 atoms in the liquid ($\varepsilon_{dd} = 2.22$) and in the gas ($\varepsilon_{dd} = 1.43$), with the energy $E$ per atom in the unit of Fig. 2(c):

| Grid | Liquid: $E$ | $f_c$ | $V$ | Gas: $E$ | $f_c$ | $V$ |
|---|---:|---:|---:|---:|---:|---:|
| 12 × 15 nodes | −0.481 | 0.938 | −0.042 | −0.0467 | 0.223 | −0.0015 |
| 16 × 20 nodes, as in the figures | −0.495 | 0.950 | −0.067 | −0.0477 | 0.227 | −0.0034 |
| 20 × 25 nodes | −0.513 | 0.956 | −0.095 | −0.0486 | 0.236 | −0.0050 |
| 24 × 30 nodes | −0.533 | 0.963 | −0.128 | −0.0497 | 0.247 | −0.0066 |
| 24 × 30 nodes in a box 1.5 times as large | −0.495 | 0.950 | −0.066 | −0.0477 | 0.226 | −0.0034 |
| 16 × 20 nodes, angular momenta up to 2 | −0.549 | 0.978 | −0.143 | −0.0491 | 0.250 | −0.0050 |
| 12 × 15 nodes, one squeezed mode | −0.461 | 0.937 | 0.003 | −0.0459 | 0.216 | 0.0003 |
| 24 × 30 nodes, one squeezed mode | −0.461 | 0.940 | 0.0001 | −0.0462 | 0.214 | 0.0000 |

$E$ is the sum of the kinetic energy $E_{\mathrm{kin}}$, the energy $E_{2B}$ of the interactions between two atoms and the energy $E_{3B}$ of the repulsion between three atoms. The combination $V = 2 E_{\mathrm{kin}} + 3 E_{2B} + 6 E_{3B}$ measures the influence of the grid: when all its distances grow by 1%, the energy falls by $0.01\thinspace V$. For a state that does not depend on the grid, $V = 0$. A single squeezed mode reaches this limit, all modes together do not. The energies in the published Fig. 2(c) depend on the grid in the same way: at $\varepsilon_{dd} = 2$ they give $V = -0.053$, ours $-0.051$.

## Results that are not yet on the benchmark page

- The four settings. The page takes the energies of Fig. 2(c) for µK and uses the mass of the atom and boxes of fixed size.
- The dependence on the grid. The page calls the results converged within 1 to 3%.
- The ratio $\varepsilon_{dd} = 2.006$ of Fig. 1. The page uses 2.10.
- The line of the extended Gross–Pitaevskii equation. The page's line $\mu = 0$, where the chemical potential vanishes, comes from a box with $\rho < 2.8$ µm and $\vert z \vert < 18$ µm. This box holds clouds together that expand in a larger one, so the line lies up to a third too low.

The page also links [`data_2002_11298.nc`](data_2002_11298.nc) and names `fig6_peak_densities.csv`, results of an earlier script that are kept as they were.
