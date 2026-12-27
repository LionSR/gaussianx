# Quantum Sherrington–Kirkpatrick model

- **Paper:** P. M. Schindler, T. Guaita, T. Shi, E. Demler and J. I. Cirac, *A Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model*, [`arXiv:2204.02923v2`](https://arxiv.org/abs/2204.02923v2). The states come from T. Guaita, L. Hackl, T. Shi, E. Demler and J. I. Cirac, [`arXiv:2012.12162`](https://arxiv.org/abs/2012.12162).
- **Results:** the [benchmark page](../../docs/benchmarks/spin_glasses/schindler_2022_qsk.yml) compares Figs. 1–6 with the tables in this folder.
- **Library:** [models/qsk.py](../../src/gaussianx/models/qsk.py) (states and solvers), [geometry/spin_cartan.py](../../src/gaussianx/geometry/spin_cartan.py) (moments and metric), `observable.entanglement.renyi2_purity_mc` (entropies).

[reproduce_qsk.py](reproduce_qsk.py) contains all calculations and tables, and [figures_qsk.py](figures_qsk.py) draws the figures. Both need `gaussianx[benchmarks]`, and the exact comparisons also `gaussianx[quspin]`.

```sh
# Small version with fewer realizations and smaller systems (about half an hour), then its tables and figures
.venv/bin/python benchmarks/qsk/reproduce_qsk.py --workers 4
.venv/bin/python benchmarks/qsk/reproduce_qsk.py --stage collect

# Sizes and realizations of the stored tables, as part 0 of 100 of a job array
.venv/bin/python benchmarks/qsk/reproduce_qsk.py --cluster --shard 0 100
```

Finished calculations are kept in `runs/`, so a repeated command only computes what is missing. The small version writes its tables and figures to `runs/small/`. [submit_slurm.sh](submit_slurm.sh) submits the job array, and `--cluster --stage collect` then replaces the stored tables. `--cluster --stage plot` draws the figures from the stored tables.

| Figure | Tables | Content |
|---|---|---|
| [fig1_energy.pdf](fig1_energy.pdf) | [fig1_energy.csv](fig1_energy.csv) | Fig. 1: errors of the energy for $N = 8, 12, 16, 22$ spins, and the energy gained by the pair phases up to $N = 100$ |
| [fig2_chi_sg.pdf](fig2_chi_sg.pdf) | [fig2_chi_sg.csv](fig2_chi_sg.csv), [published_fig2_left.csv](published_fig2_left.csv) | Fig. 2: spin-glass susceptibility against exact and published values, and for $N = 20$ to $200$ |
| [fig3_4_entropy.pdf](fig3_4_entropy.pdf) | [fig3_entropy.csv](fig3_entropy.csv), [fig4_C_vs_g.csv](fig4_C_vs_g.csv) | Fig. 3: entropy of $L$ spins at $g = J$ and for random graph states. Fig. 4: its slope at small $L$ |
| [fig5_finite_h_and_thermal.pdf](fig5_finite_h_and_thermal.pdf) | [fig5_finite_h.csv](fig5_finite_h.csv), [thermal_qsk.csv](thermal_qsk.csv) | Fig. 5: longitudinal fields for $N = 150$. Fig. 6: magnetization. Not in the paper: eight spins at finite temperature |

[digitize.py](digitize.py) read `published_fig2_left.csv` from the picture in the TeX source of the paper. The tables [gcs_cap_check.csv](gcs_cap_check.csv) and [thermal_qsk_lower_caps.csv](thermal_qsk_lower_caps.csv) compare step limits of an earlier version of the script.

## Model and states

$N$ spins in a transverse field $g$ are all coupled along $z$ (Eq. 1 of the paper):

$$
H = -\frac12 \sum_{n \neq m} J_{nm}\thinspace \sigma^z_n \sigma^z_m - g \sum_n \sigma^x_n - \sum_n h_n \sigma^z_n,
$$

with random numbers $J_{nm} = J_{mn}$ of variance $J^2/N$ and $h_n$ of variance $h^2$. The unit of energy is $J = 1$. $h$ is zero except in Fig. 5.

- **Coherent states (CS)** are product states $\bigotimes_n |\phi_n\rangle$. For large $N$ the state with all spins along $x$ becomes unstable at $g = 2$, the largest eigenvalue of the couplings.
- **Generalized coherent states (GCS)** add a phase for every pair of spins and a rotation $w_n$ of every spin:

$$
|\Psi\rangle = \bigotimes_n w_n~ V(M) \bigotimes_n |\phi_n\rangle, \qquad V(M) = \exp\Big(-\frac{i}{4} \sum_{p\lt q} M_{pq}\thinspace \sigma^z_p \sigma^z_q\Big).
$$

- **Ground states**, `optimize_product_spin` and `optimize_chart_b`: the GCS follow the natural gradient, with $O(N^3)$ operations and $O(N^2)$ memory per step. With $w_n = 1$ and $M = 0$ the energy of a product state in the $xz$ plane is stationary in $M$, so the minimization would not leave the product states. The starts therefore have $w_n = \exp(-i\pi\sigma^x_n/8)$ and $M \propto J$. For large $g$ the lowest state has $M = J/g$ in this frame, and the average energy per spin is lower than that of the CS by $\frac{N-1}{N}\frac{J^2}{8g}$, the result of second-order perturbation theory.
- **Thermal states**, `optimize_thermal_chart_b`: every $|\phi_n\rangle$ is replaced by a mixed state of the spin. There are many local minima, and the script keeps the lowest of eleven solutions at every temperature.
- **Exact results** come from `gaussianx.ed` for the ground states and from the full spectrum of eight spins for the thermal states.

## Quantities

- **Error of the energy:** $\varepsilon = \overline{E - E_\mathrm{min}} \thinspace/\thinspace \overline{E_\mathrm{max} - E_\mathrm{min}}$ with the exact lowest and highest energies. The bar is the average over the realizations.
- **Spin-glass susceptibility** (Eq. 5): $\chi_\mathrm{sg} = \frac1N \sum_{n,m} \overline{\langle\sigma^z_n\sigma^z_m\rangle^2}$, including $n = m$. It is $N$ at $g = h = 0$ and approaches $1$ for large $g$.
- **Magnetization** (Fig. 6): $M_x = \sum_n \overline{\langle\sigma^x_n\rangle}$.
- **Entropy of $L$ spins** (Figs. 3 and 4): the Rényi-2 entropy $S_2(L)$ in bits. Its fit with Eq. 6, written with the slope $C$ at small $L$, is

$$
S_2(L) = \frac{C N}{B} \ln\Big[1 + \frac{B}{\pi} \sin\frac{\pi L}{N}\Big].
$$

- **Entropy of thermal states:** the von Neumann entropy in nats.

## Differences from the text of the paper

- **Random graph states, Fig. 3 (bottom).** All spins point along $x$, and the phases $M_{pq}$ are random. Eq. 21 gives them the variance $1/N$. For large $N$ one spin then has the entropy $-\log_2[(1 + e^{-1/4})/2] = 0.169$ bits, and half of $N = 50, 100, 150, 200$ spins have $2.12$, $4.25$, $6.37$ and $8.50$ bits. The published curves reach only about $1.07$, $2.15$, $3.23$ and $4.30$ bits. The variance $1/(2N)$ gives $1.10$, $2.19$, $3.28$ and $4.37$ bits, so the figure was probably made with it. The remaining difference of 2% is larger than the statistical error of $0.002$ bits. The table contains both ensembles.
- **Pair phases in the Supplemental Material.** The sum over all $p, q$ is twice the sum over $p < q$, and the text changes between them without adapting the prefactor of $V(M)$.

## Stored results and present code

The stored tables come from an earlier version of the script and are kept because the benchmark page describes them. The present code gives, on the same couplings unless stated otherwise:

- **Ground states of 8, 12 and 16 spins** (1,000 realizations each). The exact results are the same. For $g \geq 0.75$ the energies of the GCS agree within $10^{-8}$ per spin, and for $g \geq 1.15$ also those of the CS. At smaller fields the new energies are lower, most of all at $g = 0$. There the stored calculation took the lowest of eight product states from random starts and missed the classical ground state in 3, 6 and 11% of the realizations, now 0.7, 1.3 and 2.4%. The errors $\varepsilon$ of the CS at $g = 0$ fall from $2.7\times 10^{-4}$, $6.4\times 10^{-4}$ and $1.3\times 10^{-3}$ to less than $3\times 10^{-5}$. The energy gained by the pair phases at $N = 16$ and $g = 0.1$ is $2.6\times 10^{-4}$ per spin instead of $1.1\times 10^{-3}$. One average is higher than the stored one: the GCS at $N = 16$, $g = 0.1$ by $3\times 10^{-5}$ per spin, because five realizations end in another local minimum.
- **Thermal states** (the 64 realizations of the stored table; the script draws others). In the stored calculation up to 13 of the 64 minimizations at $g = 0.5$ stopped at the limit of 80,000 steps, because a spin that is nearly unpolarized moves very slowly in the metric of its purification. Now all converge in fewer than 1,000 steps, and more starts find lower minima. At $g = 0.5$ the distance to the exact free energy becomes 6 to 21% smaller, most of all at $T = 0.4$ and $0.6$, where it is $0.026$ and $0.036$ per spin instead of $0.033$ and $0.046$. At $g = 1.2$ the change is below $10^{-4}$ per spin.
- **Errors of the slope $C$.** The stored `C_se` is the error of the fit in Fig. 4 and a jackknife over the realizations in Fig. 5. The script now uses a jackknife for both.
- **Larger systems.** For $N = 20$, $30$, $50$ and $150$ the averages agree within their statistical errors at $g \geq 1$. At small fields the stored calculation again ended in states that are too high, because every field started from the best of six random product states. The script now also continues from the next larger field. For 1,000 realizations with $N = 50$ at $g = 0.1$, the earlier script gives energies that are $8\times 10^{-3}$ per spin higher on average, an entropy of half the spins of $0.049(3)$ instead of $0.033(2)$ bits and a slope $C$ of $0.0030(2)$ instead of $0.0021(2)$. The table has $0.0049$ for other couplings. The limits of 100 to 140 steps in the stored calculation are not the reason: with 130 instead of 1,000 steps the new script gives the same slope.

Most of the time of `--cluster` goes to the largest systems. One realization with all its fields takes about 1 minute on one core for $N = 50$ and 17 minutes for $N = 150$ with entropies, and 9 minutes for the exact comparison with $N = 22$.
