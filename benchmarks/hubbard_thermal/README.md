# Thermal Hubbard chains with spin-controlled non-Gaussian states

Comparison with M. Boll, T. A. Hilker, G. Salomon, A. Omran, J. Nespolo, L. Pollet, I. Bloch, and C. Gross, *Spin- and density-resolved microscopy of antiferromagnetic correlations in Fermi–Hubbard chains*, Science **353**, 1257 (2016), [arXiv:1605.05661v3](https://arxiv.org/abs/1605.05661v3).

## System

Half-filled repulsive Hubbard ring with $L = 6$ sites in the grand-canonical ensemble at $\mu = U/2$, with $t = 1$ and $k_B = 1$:

$$
H - \mu N = -t \sum_{i,\sigma} \bigl(c_{i\sigma}^\dagger c_{i+1,\sigma} + \mathrm{h.c.}\bigr) + U \sum_i n_{i\downarrow} n_{i\uparrow} - \frac{U}{2} \sum_{i,\sigma} n_{i\sigma}.
$$

The experiment measures, in chains of ${}^6$Li atoms at $t = h \times 125(9)$ Hz, the connected spin correlator $C(d) = 4\bigl(\langle S^z_i S^z_{i+d}\rangle - \langle S^z_i\rangle\langle S^z_{i+d}\rangle\bigr)$ and the fractions of doubly occupied and empty sites. All grand potentials below are totals for the ring, the entropy $s$ is per particle, and the doublon and hole fractions are per site.

## Variational family

A single fermionic Gaussian state cannot hold the spin entropy $\ln 2$ per site of a Mott insulator while keeping the charge frozen. The family used here is a block-diagonal mixture over the particle-number sectors,

$$
\rho = \bigoplus_{N_\downarrow, N_\uparrow} p_{N_\downarrow N_\uparrow}\; U_K \cdots U_1\, \rho_0\, U_1^\dagger \cdots U_K^\dagger .
$$

- $\rho_0$ is a `vqs.CanonicalSpinSlater`: a thermal state of a quadratic Hamiltonian projected onto fixed $(N_\downarrow, N_\uparrow)$, with variational orbital frames and mode costs.
- Each $U_k$ is a `transformations.SpinControlledRotation`, $U = \sum_d |d\rangle\langle d|_\downarrow \otimes \mathcal{D}\bigl(e^{A(d)}\bigr)_\uparrow$ with $A(d)$ linear in the spin-down occupations $d$. Odd layers let spin-down occupations rotate spin-up orbitals. Even layers use the mirrored assignment.
- $K = 0$ is the Gaussian reference alone.

The layers are unitary, so the entropy of a sector is the exact canonical entropy of $\rho_0$ and the free energy $F = \mathrm{tr}(\rho H) - T S$ is an upper bound in every sector. Each sector is evaluated without sampling in its Fock space (`fock.density_matrix`, `fock.apply_transformation`), and minimized with `minimizers.lbfgs`. The optimal sector weights are $p \propto e^{-\Omega_{\mathrm{sector}}/T}$ with $\Omega_{\mathrm{sector}} = F - \mu N$, so the total $\Omega = -T \ln \sum e^{-\Omega_{\mathrm{sector}}/T}$ is an upper bound on the exact grand potential. Spin flip and particle–hole conjugation at $\mu = U/2$ reduce the 49 sectors of the 6-site ring to 16 representatives.

The mixture over sectors matters for the spin correlator. A ring with fixed $S^z_{\mathrm{tot}} = 0$ carries a built-in anticorrelation of order $-1/(L-1)$ at every distance, which the grand-canonical ensemble does not have.

## What is exact and what is variational

| Quantity | Status |
|---|---|
| ED curves (`ed-L6`, `ed-L8`) | Exact for the finite ring: full spectrum of every sector |
| Sector free energies, $\Omega$ | Variational upper bounds, evaluated exactly for the given parameters |
| Entropy of the variational state | Exact for that state |
| $C(d)$, doublons, holes of the variational state | Exact expectation values in that state. They carry no bound |
| Experimental points | Digitized from the vector graphics of Figs. 2 and 3 of the arXiv PDF with `digitize_1605_05661.py` |

The paper assigns its entropies ($s = 0.51(5)$ and $0.61(1)$ at $U/t = 12.6$) by matching the measured $C(d)$ to quantum Monte Carlo. Agreement of $C(1)$ with theory at those entropies is therefore built in. The independent content is the dependence on distance, on $U/t$, and the doublon and hole fractions.

## Reproduce

```sh
python -B benchmarks/hubbard_thermal/digitize_1605_05661.py <path to arXiv PDF>   # optional: regenerate the two CSV files
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage ed
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage variational --resources.workers 4
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage plot
```

Runs are cached under `runs/` (not tracked). Every sector and layer count is solved in a fresh worker process, and a finished layer count is checkpointed. `results_1605_05661.csv` holds every plotted number.

## Results

Figure: [compare_1605_05661.pdf](compare_1605_05661.pdf). Table of every plotted value: [results_1605_05661.csv](results_1605_05661.csv).

All variational numbers are for the 6-site ring with layer counts $K = 0, \dots, 3$, at 18 points $(U/t, T/t)$. The temperatures are those at which exact diagonalization (ED) of the same ring has the entropy per particle quoted by the paper, so variational and exact states are compared at equal temperature.

### Distance dependence at $U/t = 12.6$ (paper Fig. 2)

| | $T/t$ | $\Omega$ (total) | $s$ | $C(1)$ | $C(2)$ | $C(3)$ | doublons |
|---|---|---|---|---|---|---|---|
| Experiment, tight filter | 0.22(4) | | 0.51(5) | −0.342 | +0.088 | −0.102 | 0.03 |
| ED, $L = 8$ at $s = 0.51$ | 0.221 | | 0.510 | −0.345 | +0.090 | −0.034 | 0.012 |
| ED, $L = 6$ | 0.223 | −39.4565 | 0.510 | −0.346 | +0.097 | −0.061 | 0.012 |
| $K = 3$ | 0.223 | −39.4075 | 0.495 | −0.307 | +0.116 | −0.121 | 0.012 |
| $K = 2$ | 0.223 | −39.3667 | 0.471 | −0.263 | +0.045 | −0.022 | 0.012 |
| $K = 1$ | 0.223 | −39.2438 | 0.348 | −0.222 | +0.019 | −0.009 | 0.013 |
| $K = 0$ (Gaussian) | 0.223 | −38.8569 | 0.199 | −0.287 | +0.363 | −0.279 | 0.010 |
| Experiment, loose filter | | | 0.61(1) | −0.220 | +0.045 | −0.019 | 0.05 |
| ED, $L = 8$ at $s = 0.61$ | 0.346 | | 0.610 | −0.232 | +0.043 | −0.010 | 0.010 |
| ED, $L = 6$ | 0.346 | −39.8763 | 0.610 | −0.232 | +0.045 | −0.019 | 0.010 |
| $K = 3$ | 0.346 | −39.8539 | 0.614 | −0.159 | −0.003 | −0.052 | 0.010 |
| $K = 2$ | 0.346 | −39.7690 | 0.613 | −0.090 | −0.013 | −0.029 | 0.010 |
| $K = 1$ | 0.346 | −39.5868 | 0.560 | −0.102 | +0.012 | +0.006 | 0.009 |
| $K = 0$ (Gaussian) | 0.346 | −39.0294 | 0.260 | −0.247 | +0.453 | −0.242 | 0.009 |

- ED of the 6- and 8-site rings agrees for $C(1)$ to $10^{-3}$ and reproduces the paper's Monte Carlo values ($-0.349$, $+0.092$ at $s = 0.51$; $-0.224$, $+0.039$ at $s = 0.61$). $C(3)$ is the largest distance on the 6-site ring and changes with $L$.
- The Gaussian state ($K = 0$) orders as a spin-density wave. It has a third to a half of the entropy and long-range correlations of the wrong size.
- The grand potential drops monotonically with $K$ and the gap to ED at $K = 3$ is $0.02$–$0.06\,t$ out of $39\,t$. The entropy at $K = 3$ is within $0.015$ of exact.
- $C(1)$ at $K = 3$ reaches 89% of the exact value at the tight-filter temperature and 68% at the loose-filter temperature. The first agrees with the measurement within its error bar; the second lies $0.06$ above the measured $-0.220(5)$.

### Interaction dependence (paper Fig. 3)

At the nine measured $U/t$ and the temperature where ED has $s = 0.625$ (between $T = 0.29\,t$ at $U/t = 17$ and $0.52\,t$ at $U/t = 8.4$, in line with the paper's inferred $0.3\,t$ to $0.6\,t$):

- The relative gap of $\Omega$ to ED at $K = 3$ is between $4 \times 10^{-5}$ and $5 \times 10^{-3}$ over all 18 points, largest near $U/t \approx 4$.
- Doublon fractions at $K = 3$ follow ED within $0.003$ for every $U/t$.
- For $U/t > 8$, $C(1)$ at $K = 3$ is 50%–93% of the exact value over all points, so it lies above the loose-filter data, which ED matches. $C(1)$ is not monotone in $K$ (at $U/t = 17$, $K = 2$ gives $-0.191$ and $K = 3$ gives $-0.128$): only $\Omega$ is bounded.
- At $U/t = 0.19$ the Gaussian state is already within $4 \times 10^{-4}$ of the exact $\Omega$.

### Differences from the experiment that the model does not address

- Measured doublon fractions saturate at 3%–5% and hole fractions at 7%–12% for large $U/t$; the half-filled homogeneous ring has about 1% of each. The paper quotes these values without a homogeneous-theory comparison.
- At $U/t \approx 0.2$–$7$ the measured $|C(1)|$ is smaller than the isentropic half-filled value. The paper reports the same deviation near $U/t \approx 5$ and attributes it to the trap.

## Limits

- 6-site ring. The experiment analyses chain segments selected by a density filter in a trap; the paper's theory is Monte Carlo for a homogeneous chain.
- The optimization stops after 3000 L-BFGS steps per start. The largest remaining gradient component is $1.6 \times 10^{-2}$ (cold path, sector $(2,4)$); most sectors reach $10^{-5}$. Each solve uses three starts (one layer fewer, the previous point, one random), so the $K \ge 1$ values are upper bounds that further starts could lower. The $K = 0$ curve jumps between Gaussian local minima.
- Mode costs of the reference are confined to $|x| < 8$ to keep the canonical weights well conditioned in double precision. This caps how pure a sector reference can become.
- The cost per sector grows with the Fock dimension, so this exact evaluation does not extend to long chains. Sampling estimators for the same family are in `benchmarks/hubbard_2x4`.
- Wall time: 9100 s for the four variational paths with 4 worker processes on a 4-core cloud container (no cluster was available); ED takes 10 s ($L = 6$) and 20 s ($L = 8$, one $U$).
