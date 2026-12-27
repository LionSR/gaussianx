# An emitter in an array of cavities at any light–matter coupling

Calculations for Figs. 2–7, 9 and 10 of

> Y. Ashida, T. Yokota, A. İmamoğlu, and E. Demler, *Nonperturbative waveguide quantum electrodynamics*, Physical Review Research **4**, 023194 (2022), [arXiv:2105.08833v5](https://arxiv.org/abs/2105.08833v5).

A charged particle in the double well $V(Q) = v(1 - Q^2/d^2)^2$ sits in the middle one of $L$ cavities, whose photons have the frequency $\omega_c = 1$ and hop with $J$. It couples with the strength $g$ to the vector potential of its cavity. A unitary transformation to the asymptotically decoupled (AD) frame absorbs the photons bound to the emitter into its mass and its potential, so that a few dressed photons describe the system at any $g$. Figs. 1 and 8 are sketches and are not redrawn.

The [benchmark page](../../docs/benchmarks/cavity_qed/ashida_2022_waveguide_qed.yml) shows each published figure next to an earlier calculation. The model code is [`gaussianx.models.waveguide_qed`](../../src/gaussianx/models/waveguide_qed.py).

`reproduce_2105_08833.py` makes the files in `data/`, and `figures_2105.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/waveguide_qed/reproduce_2105_08833.py                  # the runs with other photon cutoffs
python benchmarks/waveguide_qed/reproduce_2105_08833.py --stage collect  # the data files and the figures
python benchmarks/waveguide_qed/reproduce_2105_08833.py --stage plot     # only the figures
python -m pytest test/variational/test_waveguide_qed.py
~~~

The 21 runs behind `quench_cutoffs.nc` have up to 4.2 million basis states and take 25 minutes in all on one V100 GPU. Everything else takes ten minutes on a desktop CPU.

| File in `data/` | Content | Figure |
|---|---|---|
| `modes.nc` | frequencies and displacements of the dressed modes | 2(a, b) |
| `photons.csv` | photons of the two lowest states in the AD frame and in the Coulomb gauge | 2(c) |
| `spectrum.nc` | the 42 lowest excitations with their parity | 3 |
| `barrier.csv`, `wells.csv` | height of the barrier and shape of the dressed potential | 4 |
| `two_level.csv` | first excitation energy, exact and with two levels of the emitter | 5 |
| `quench_a.nc`, `quench_b.nc`, `quench_c.nc` | photons after a sudden change of $d$, and weights of the eigenstates | 6 |
| `two_emitters.csv` | coupling and mass of two emitters | 7 |
| `phase_boundary.csv` | localization of a Josephson junction on a transmission line | 9 |
| `levels.csv` | seven lowest excitations for up to four dressed photons | 10 |
| `published.csv`, `agreement.csv` | published values, and their differences from ours | 2–7, 9, 10 |
| `quench_cutoffs.nc` | photons at the emitter for up to ten dressed photons | not in the paper |
| `scattering.nc`, `continuum.csv` | transmission of one photon, and an emitter in a bath of 200 modes | not in the paper |

## Agreement with the published figures

`digitize_2105_08833.py` reads `published.csv` from the figures in the TeX source of the paper. All of them except Fig. 9 are bitmaps, and their lines lie up to three pixels beside the ticks. In Fig. 2(a, b) this is 2% of the value.

| Figure | Published values | Largest difference | Root mean square |
|---|---|---|---|
| 2(a, b) | 549 points on 16 curves | 3.4% | 2.0% |
| 2(c) | 168 points on four curves | 3.5% | 1.0% |
| 3, close-ups | 363 levels | 0.19% | 0.08% |
| 4 | 190 points on two curves | 0.0007 | 0.0003 |
| 5(a), exact | 86 points | 0.8% | 0.3% |
| 5(a), rotating-wave model in the Coulomb gauge | 35 points | 2.9% | 0.7% |
| 5(a), rotating-wave model in the AD frame | 9 circles | 36% | 15% |
| 5(b), from $1$ down to $10^{-10}$ | 60 points, 18 circles | 21%, 12% | 6%, 6% |
| 6(d), (e), (f) | 471, 467, 395 points | 0.020, 0.034, 0.008 | 0.008, 0.012, 0.004 |
| 6(g), (h), (i) | 6, 20, 7 circles | 3%, 14%, 1.4% | 2%, 5%, 1.2% |
| 7(a) | 210 points on three curves | 0.007 | 0.002 |
| 7(b) | 220 points on three curves | 4% | 1% |
| 9, $\eta \le 1$ | 51 points | 0.7 of 197 | 0.13 |
| 9, $\eta > 1$ | 29 points | not reproduced | |
| 10 | 147 circles | 0.011 | 0.002 |

The table compares every published level in Figs. 3 and 10 with the nearest calculated one, and every circle in Fig. 6 with the nearest state. The maps in Fig. 6(a–c) are compared by eye.

## Definitions that the paper leaves open

- **Photon cutoff.** The paper keeps the states with at most $N_c$ dressed photons (Eq. 31) and prints the normal-ordered Hamiltonian in this space (Eq. B6). Its values follow from another matrix. The displacement $\hat\Xi$ of the emitter is projected onto the retained states, and this matrix is inserted into $V(\hat Q + \hat\Xi)$. With $N_c = 2$ this gives Figs. 2(c), 3, 5 and 6, and with $N_c = 0$ to 4 it gives Fig. 10. For $N_c = 0$ the first level lies at 0.996, 0.695 and 0.340 for $g = 0.1$, 0.5 and 1, as published, where Eq. (B6) has 1.023, 1.020 and 0.698. In the library this is `truncate="displacement"`. The default projects the Hamiltonian, which gives upper bounds of the energies. Both have the same limit.
- **Fig. 2.** Panels (a, b) belong to $L = 79$ cavities with 40 even modes. The values of all modes except the dominant one are sorted at every $g$, and the dashed lines are the 5th, 10th, …, 35th and 39th of them. Panel (c) has $L = 19$.
- **Fig. 5(a).** Up to $g \approx 0.5$ the circles follow the model of the text, whose coupling contains the matrix element $\langle\psi_1|V_\mathrm{eff}'|\psi_2\rangle$. From $g = 0.7$ on they belong to the constant 0.88 in place of this element, which falls to 0.05. We found no reason for this number.
- **Fig. 6.** The arrays have $L = 39$ cavities in the columns (a, d, g) and (b, e, h) and $L = 19$ in (c, f, i). The emitter has 11, 10 and 20 levels. The published curves in (d–f) show $\exp(\log_{10} n) = n^{0.434}$ and not the photon number $n$. Our axis keeps the published shape, and its ticks give $n$. The maps show the photon numbers themselves.
- **Fig. 9.** The paper names the local potential approximation of the functional renormalization group and refers to other work for the equations. We use a quartic potential and a constant regulator, as in the later paper of [Yokota, Masuki and Ashida](https://arxiv.org/abs/2208.14107). With half of the kinetic term of the Hamiltonian, this flow gives the published curve up to $\eta = 1$. The full kinetic term gives a much larger localized region, with $1/v_c = 203$ instead of $7.3$ at $\eta = 0.5$. Above $\eta = 1$ the boundary drops at once to $1/v_c \approx 1$ to $2$ with either kinetic term, whereas the published curve falls smoothly, from 197 at $\eta = 1$ to 21 at $\eta = 1.1$. We cannot explain this part.

## How far the results are from the limit of many photons

| Quantity | $N_c$ | projected displacement (as published) | projected Hamiltonian |
|---|---|---|---|
| Fig. 2(c): largest error of the four photon numbers for ten $g$ from 0.1 to 5 | 2 | 6% | 13% |
| | 4 | 0.6% | 0.6% |
| Fig. 3(a): $g$ at which the bound state crosses $\omega_c$ | 2 | 1.127 | 1.155 |
| | 4 | 1.128 | 1.133 |
| | 6 | 1.129 | 1.130 |
| Fig. 10: first excitation at $g = 1$ | 2 | 0.459 | 0.482 |
| | 4 | 0.473 | 0.475 |

The errors in the first rows refer to the mean of both results for $N_c = 4$, with 14 levels of the emitter. The crossing was computed with 28 levels.

The published traces of Fig. 6(d, e) have not converged. With 24 levels of the emitter and $N_c = 10$, 8 and 6 the photon number at the emitter differs from that for the settings of the paper by up to 0.21, 0.12 and 0.04 in (d), (e) and (f). In (d) the number itself ranges from 0.07 to 0.37. The last increase of $N_c$ by two changes the three traces by at most 0.003, 0.002 and 0.0001. In (g) the second group of states has an excited emitter and one more photon. On 21 cavities its energies are 1.34 to 1.53 for $N_c = 2$ and 1.31 to 1.50 for $N_c = 4$.

## Results that are not yet on the benchmark page

The text and the pictures of the page belong to an earlier calculation, which projected the Hamiltonian and used other array lengths. The present results differ in these points:

- **Open questions.** The definitions above answer the questions on the array length in Fig. 2, on the levels without photons in Fig. 10 and on the photon number in Fig. 6(d–f). They narrow down the one on the circles in Fig. 5(a).
- **Fig. 2(c).** The numbers of dressed photons have their maxima 0.0132 and 0.0535 near $g = 0.67$ and $0.50$. The page has 0.011 and 0.047.
- **Fig. 3.** The bound state crosses $\omega_c$ at $g = 1.127$ as in the paper, and not at 1.185.
- **Fig. 9.** The page shows a Gaussian ansatz, which has only the position of the cusp in common with the published curve.

The page also needs the files `settings.json`, `fig_xi_size_scan.csv`, `fig_quench_cutoff.csv`, `fig_quench_cutoff_traces.csv`, `published_fig5_digitized.csv` and `published_fig9_digitized.csv` of the earlier scripts.
