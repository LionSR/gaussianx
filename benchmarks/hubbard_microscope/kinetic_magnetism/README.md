# Kinetic magnetism with diagonal hopping

[Qiu et al., arXiv:2612.33146v1](https://arxiv.org/abs/2612.33146v1) image the spins around holes and doublons in the $t$–$t'$ Hubbard model. This folder computes the same correlation functions in thermal equilibrium at the temperature of the experiment. One calculation is a signed sum of Gaussian operators and has no variational error. The other is an approximate mixture of Gaussian states with positive weights. Both are compared with the measurements and with the published tensor-network curves.

> **Numerical status:** the checked-in signed estimates and all fitted predictions below are historical. They used a pooled estimator across the four boundary twists, before sign normalization. The reducer now normalizes each twist and averages physical moments with equal weights; the raw cluster bins are required to regenerate the signed tables, thermometer, error bars and plots. The values below must not be interpreted as an independently validated equal-twist result until that re-reduction is complete. The exact diagonalization control used periodic chains only and is not affected by this mixing.

The signed sum has no adjustable parameter beyond the temperature. It reproduces the main trends of the paper, including the sign change of $C^{(2)}(2)$, which it places at $\delta=0.130(2)$ against the measured 0.13(1). Four differences remain.

- The spins across a hole and the bond between two diagonal holes are more antiparallel in the experiment.
- Beyond $|\delta|=0.15$ the calculated diagonal correlation (2B) is too high, by 0.009 on average. For doublons it changes sign at $\delta=0.27$, in the experiment at 0.19. The published cylinder is too high by the same amount.
- The calculated difference between holes and doublons is too large for the square bond (3C) up to $|\delta|=0.2$, across a dopant (3E) up to 0.16 and for the two spin patterns (3F) below 0.1. It is too small for the diamond bond (3D) below 0.1 and across a diagonal pair (4D) at all dopings.
- On the doublon side the inferred temperatures are higher than the published ones.

The unsigned mixture is far less accurate. Near half filling it gives half of the measured nearest-neighbour correlation and two thirds of the diagonal one. The antiparallel spins across a dopant are absent. For the square bond (3C) and the two spin patterns (3F) its mean deviation is 1.4 times that of the signed sum. For holes beyond $\delta=-0.15$ it gives less than a third of the measured square bond.

| Panel | Correlation | Points | Error bar | Signed sum | Unsigned mixture | Published cylinder |
|---|---|---:|---:|---:|---:|---:|
| 2A | Nearest neighbours | 34 | 0.0018 | sets $T$ | 0.1032 | 0.0132 |
| 2B | Diagonal neighbours | 34 | 0.0018 | 0.0051 | 0.0211 | 0.0086 |
| 2C | Distance two | 34 | 0.0019 | 0.0035 | 0.0113 | 0.0071 |
| 3C | Square bond | 15 | 0.0014 | 0.0052 | 0.0074 | 0.0060 |
| 3D | Diamond bond | 15 | 0.0019 | 0.0070 | 0.0417 | 0.0066 |
| 3E | Across a dopant | 15 | 0.0033 | 0.0101 | 0.0429 | 0.0090 |
| 3F | Split over alternating | 15 | 0.032 | 0.068 | 0.096 | 0.073 |
| 4C | Opposite an axial pair | 15 | 0.0067 | 0.0124 | 0.0475 | 0.0210 |
| 4D | Across a diagonal pair | 15 | 0.0089 | 0.0211 | 0.1104 | 0.0172 |

The last three columns give the mean absolute deviation from the experiment, and the fourth column the median error bar of the measurement. For 39 of the 158 predicted points the signed sum lies within the published error bar, and 85 agree within two combined standard errors. For the unsigned mixture these numbers are 7 and 17 of 192 points. The published curves have $T/t=0.25$ at every doping.

## Model

$$
H=-\sum_{ij\sigma}t_{ij}c_{i\sigma}^\dagger c_{j\sigma}+U\sum_i n_{i\uparrow}n_{i\downarrow}-\mu\sum_i n_i
$$

on a periodic square lattice, with $t_{ij}=t$ between nearest neighbours, $t'=0.14t$ along both diagonals, $t''=-0.027t$ at distance two along the axes and $U=11.2t$. These are the calibrated values of the main lattice of the experiment. The hoppings along the two diagonals differ by $\pm0.013t$ in the experiment, and we use their mean. The published cylinder has the same $U$ and $t'$ with $t''=0$, and the published Monte Carlo $U=11t$, $t'=0.14t$ and $t''=0$.

## Signed sum of Gaussian operators

A Trotter step and Hirsch's transformation replace the interaction by an Ising field at every site and time slice. For one configuration $s$ of the fields, the product of all steps is a Gaussian operator $\rho_s$ with the real trace $w_s=\det(1+B_\downarrow(s))\det(1+B_\uparrow(s))$. The thermal state is

$$
\frac{e^{-H/T}}{Z}=\frac{\sum_s w_s\,\hat\rho_s}{\sum_s w_s},\qquad \hat\rho_s=\rho_s/w_s .
$$

The operators $\hat\rho_s$ are not Hermitian and therefore not density matrices, and $w_s$ can be negative. The sampler draws $s$ with probability proportional to $|w_s|$ and keeps the sign of $w_s$. All correlation functions of the paper follow from Wick's theorem in $\hat\rho_s$, including those with two dopants and two spins. This is determinant quantum Monte Carlo. It involves no variational approximation. The remaining errors come from sampling, from the time step and from the size of the lattice. The number of samples needed for a given error grows as the inverse square of the mean sign, which limits the lattice size and the temperature on both doped sides.

[`gaussianx.models.hubbard_paths`](../../../src/gaussianx/models/hubbard_paths.py) contains the sampler. [`ChargedBonds` and `occupation_patterns`](../../../src/gaussianx/observable/microscope.py) evaluate the correlations next to dopants. [observables.py](observables.py) selects the bonds of this paper and averages them over the symmetries of the lattice.

## Unsigned mixture of Gaussian states

[Cruz, Cirac and Wild, Eq. (13)](https://arxiv.org/abs/2611.19313v1), write the thermal state as a mixture of Slater determinants with positive weights. Every Fock state evolves for the imaginary time $1/(2T)$ within the set of Slater determinants, and its squared norm is the weight. This is an approximation, but it has no sign problem. [trajectories.py](trajectories.py) samples it on the 8 × 8 torus at fixed particle number, for the 21 even particle numbers from 44 to 84. The temperatures in [trajectories.csv](trajectories.csv) follow the smooth curve described below within $0.003t$.

The Fock states have spins along $z$, so this mixture breaks the spin symmetry. At half filling the nearest-neighbour correlation is $-0.41$ along $z$ and $-0.01$ perpendicular to it. We therefore average over all directions of the spin axis, which gives another mixture of Gaussian states with positive weights. For the patterns of four spins, [observables.py](observables.py) uses a quadrature that is exact.

Any mixture of Gaussian states with positive weights and full spin symmetry satisfies $C^{(2)}(1)+\tfrac12C^{(2)}(\sqrt2)\ge-0.187$ in a disk of radius 6.5, the analysis region of the experiment. The [proof](../bounds.md) uses integer arithmetic. The measured values lie below this bound at the five settings with $|\delta|<0.03$, so no such mixture can reproduce them. The bound does not apply to the signed sum, because its operators are not density matrices. This is so even where all weights are positive, as at half filling without $t'$.

## From the samples to the predictions

[plan.csv](plan.csv) lists the lattices, temperatures, chemical potentials and time steps. [reduce.py](reduce.py) reduces the stored chains of each point with a stratified delete-one-chain jackknife. For a raw observable $O$ and twist $a$, write $s_a=\mathbb E_{|w_a|}[\mathrm{sign}(w_a)]$, $m_a=\mathbb E_{|w_a|}[\mathrm{sign}(w_a)O]$. The equal-twist moment is

$$
\overline{O}=\frac14\sum_a\frac{m_a}{s_a},
$$

not $\sum_a m_a/\sum_a s_a$. The latter weights twists according to their mean signs, even for equal chain counts. Dopant-conditioned ratios are formed only after averaging the physical joint and charge probabilities. Each jackknife replicate removes a chain from exactly one twist; the variance sums the independent contributions with each twist's own chain count. The unsigned mixture has one stratum. Every boundary condition must resolve its mean sign before a point enters the fits (`min sign significance` in the revised table); the old pooled-sign threshold is retained only for historical tables.

The chain index restarts in each saved batch and identifies the four twists through its residue modulo four. Existing batches can therefore be re-reduced without sampling again. For example, to preserve the old tables while verifying the correction:

```sh
python reduce.py --root /path/to/existing/runs/kinetic-magnetism --output /tmp/points-twist-resolved.csv
python -m pytest -q test_twist_average.py
```

Use a copy of the benchmark folder with the newly reduced file as `points.csv` for the comparison and refit. Recheck the fit-order choice, thermometry, spin symmetry and all prediction statistics before replacing the historical outputs.

The longitudinal and transverse parts of $C^{(2)}$ are equal in the thermal state. The table contains both and their weighted average, which enters the fits.

[compare.py](compare.py) then fits every correlation function on either side of half filling by a polynomial in doping and temperature. Points whose mean sign is below ten standard errors are left out, because the ratio of two averages is not reliable there. Six points at half filling and $T/t<0.23$ are also left out, because their two spin components differ. The fit contains corrections for the squared time step, for the 8 × 8 lattice relative to 6 × 6, and for $t''$. Among 1,512 choices for the orders of these polynomials we take the one with the lowest $\chi^2+2k$, summed over all correlation functions, where $k$ is the number of parameters. `python checks.py --search` repeats this search. The fit is evaluated on the 8 × 8 lattice with $t''=-0.027t$ and $\Delta\tau=0$.

The nearest-neighbour correlation of Fig. 2A fixes the temperature of every setting ([temperatures.csv](temperatures.csv)). It is the highest sampled temperature at which the fit equals the measured value. The signed sum therefore makes no prediction for this panel. All other panels are predictions without a further parameter. The doping bins of Figs. 3 and 4 contain snapshots from several settings. For them and for the unsigned mixture we use a smooth curve through the temperatures, a cubic polynomial in doping on either side of half filling. The temperatures of the settings scatter around it by $0.008t$, with a chi-square of 1.6 per degree of freedom.

[comparison.csv](comparison.csv) contains one row per measurement and theory. `mc_se` combines the error of the fit and that of the temperature. For the signed sum, `numerical_err` and `temperature_err` give them separately, and further columns show the size of corrections. An empty cell was not estimated.

- `fixed_number` is the effect of subtracting the background at a fixed number of dopants in the analysis region, as the published estimator does. It is included in the prediction.
- `recombination` is the shift expected if 30 % of the virtual doublon–hole pairs recombine before the image. The paper gives this fraction. The shift is estimated for single dopants and is not included.
- `fidelity` is the shift expected if the detection fidelity were 0.99 and not the 0.98 used in the paper. It is estimated for single holes and is not included.
- `lattice_shift` and `second_shift` are the changes from 6 × 6 to 8 × 8 and from $t''=0$ to $-0.027t$.
- `cylinder` is the published curve at $T/t=0.25$.

[asymmetry.csv](asymmetry.csv) contains the differences between holes and doublons at equal distance from half filling. [temperature_scan.csv](temperature_scan.csv) shows how the agreement of each panel changes when all temperatures are multiplied by a common factor.

## Measured values

The paper announces a release of the data upon publication. Until then, [measured.csv](measured.csv) contains the positions of the markers and error bars in the vector graphics of v1, converted with the axis ticks. The reading error is far below the error bars. [tensor_network.csv](tensor_network.csv) contains the published lines and bands, and [monte_carlo.csv](monte_carlo.csv) the published determinant Monte Carlo. The panel names follow the paper. `S7B` holds the published temperatures. The cylinder in panels `S7C` to `S7E` is interpolated in temperature at $T/t=1/3$ and 0.29, as in the paper.

The figures of the paper are under the [arXiv non-exclusive licence](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html). [figure.py](figure.py) redraws the panels from the digitized values.

## Checks

[checks.py](checks.py) prints the numbers of this section and the next, except those of the exact diagonalization.

- **Exact diagonalization.** [exact.py](exact.py) compares the sampler with a 3 × 3 torus solved by QuSpin in momentum sectors, at $T/t=1/3$ and $1/2$ and four chemical potentials. The 264 values in [exact.csv](exact.csv), extrapolated from $\Delta\tau=0.025$ and 0.05, agree with the exact ones, with a chi-square of 1.11 per value. The largest deviation is 3.2 standard errors. The mean signs lie between 0.61 and 0.96. Without the extrapolation the chi-square is 9.3 at $\Delta\tau=0.025$ and 129 at 0.05.
- **Stationary chains.** The column `halves` of [points.csv](points.csv) compares the first and the second half of the chains by the squared difference in units of its variance, averaged over all quantities. Its mean is 1.03 over the 339 points away from half filling, and the largest value is 3.1. At half filling the chains relax slowly. The mean there is 1.33 over 26 points and the largest value is 4.4. For the unsigned mixture the mean is 0.86 and the largest value 1.6.
- **Spin symmetry.** In the 359 points of the fits the longitudinal and transverse parts of $C^{(2)}$ agree, with a chi-square of 1.03 per value over 2,154 values. In the six points at half filling and $T/t<0.23$ they do not. The longitudinal nearest-neighbour correlation is more negative there by 0.0047(9) on average, and the single differences lie between 0 and 4.5 standard errors. The sampler changes one field at a time, and at large $U/t$ such updates are [known to be insufficient](https://doi.org/10.1103/PhysRevB.44.10502). A fit to the longitudinal part of all other points predicts the transverse part of the six points, with a chi-square of 0.3 per value for nearest neighbours, but not their longitudinal part, with 5.9. At larger distances the errors are too large to decide. We therefore leave the six points out. With them and the same orders of the fit, no temperature changes by more than $0.0003t$ and no prediction by more than 0.2 experimental errors.
- **Published determinant Monte Carlo.** The paper contains determinant Monte Carlo on an 8 × 8 torus with periodic boundary conditions at $U/t=11$, $t''=0$ and $\Delta\tau=0.02$, for $T/t$ between 0.20 and 0.5. Over 31 dopings and temperatures per distance, the mean difference to the fit is $+0.0017$ for nearest neighbours, $-0.0017$ for diagonal neighbours and $-0.0008$ at distance two. The different $U$ is expected to contribute $+0.0012$, $-0.0008$ and $-0.0005$. With the fit corrected for $U$ and $\Delta\tau$, the chi-square is 1.3 per value over all 93 values. The largest deviations are at half filling. At $T/t=0.5$ the published nearest-neighbour correlation is more negative by 0.006, or 2.7 standard errors after the corrections. At $T/t=0.2$ the published correlations are stronger by 0.004, 0.007 and 0.010, or 1.2, 2.1 and 2.8 standard errors after the corrections. Our samples of the 8 × 8 lattice end at $T/t=0.22$, so the fit extrapolates there.
- **Published cylinder.** The published curves have $T/t=0.25$ and $t''=0$. At these settings and $0.03\le|\delta|\le0.16$, the fit follows them within 0.008 for $C^{(2)}(\sqrt2)$, $C^{(2)}(2)$ and $C^{(3)}$. For nearest neighbours it is more negative, by up to 0.005 for holes and 0.013 for doublons. On average it gives $\tilde C^{(3)}$ more negative by 0.01, $C^{(4)}$ for holes less negative by 0.016, and $E_{\mathcal S}/E_{\mathcal A}$ larger by 0.05.
- **Orders of the fit.** With four other choices of the orders, the median change of a prediction stays below 0.3 experimental errors in every panel. The largest change is 1.4 experimental errors, for $C^{(2)}(2)$ at $\delta=0.04$ with the lowest orders. Thresholds for the sign between 5 and 14 standard errors change no prediction by more than 0.04 experimental errors.
- **Temperature of the bins.** With the mean temperature of the settings within 0.02 of a bin in place of the smooth curve, the predictions of Figs. 3 and 4 change by 0.1 experimental errors in the median and by at most 1.0.

## Limits

- **Detection.** We take the published correction for detection errors as it stands. The paper states that other detection models change $C^{(3)}$ by at most 0.02 and $C^{(4)}$ by at most 0.04, mainly in the first bin on either side of half filling.
- **Equilibrium.** The calculation assumes a homogeneous thermal state at the temperature that reproduces $C^{(2)}(1)$. Beyond $\delta\approx0.2$ this correlation depends weakly on temperature, so the temperature is uncertain there.
- **Lattice.** Going from 6 × 6 to 8 × 8 changes $C^{(2)}(\sqrt2)$ by at most 0.008, $C^{(2)}(2)$ by 0.014, the correlations next to dopants by 0.006 and $E_{\mathcal S}/E_{\mathcal A}$ by 0.03. We do not extrapolate to an infinite lattice. The paper estimates that an 8 × 8 torus overestimates short-range correlations by 1 to 3 %.
- **Interaction.** The calibration gives $U/t=11.2(4)$. A change of $\pm0.4$ at $T/t=1/3$ moves $C^{(2)}(1)$, $C^{(3)}$, $\tilde C^{(3)}$ and $C^{(4)}$ by at most 0.004 and $E_{\mathcal S}/E_{\mathcal A}$ by at most 0.008.

## Reproduction

Install GaussianX with the `benchmarks` extra from the repository root and run the following in this directory. The commands use the saved tables, and each takes less than a minute. The last one repeats the search for the orders of the fit.

```sh
python compare.py
python checks.py
python figure.py --pdf figures
python checks.py --search --workers 6
```

The samples need a cluster. Each task of a job array runs one shard, and `reduce.py` pools whatever has finished. The numbers of tasks and workers below are examples.

```sh
PJRT_NPROC=1 python sample.py --shard $SLURM_ARRAY_TASK_ID 440 --workers 72
python trajectories.py --shard $SLURM_ARRAY_TASK_ID 42 --workers 24
python reduce.py
python reduce.py --root runs/kinetic-magnetism-trajectories --output unsigned.csv --unsigned
```

The check against exact diagonalization needs the `quspin` extra.

```sh
PJRT_NPROC=1 python sample.py --plan exact-plan.csv --workers 72
python exact.py --workers 24
```
