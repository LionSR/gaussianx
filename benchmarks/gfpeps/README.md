# Gaussian fermionic PEPS and chiral states

Figures of three papers on projected entangled-pair states (PEPS) that are Gaussian states of fermions:

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, _Fermionic Projected Entangled Pair States_, Phys. Rev. A **81**, 052338 (2010), [arXiv:0904.4667](https://arxiv.org/abs/0904.4667).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, _Projected Entangled-Pair States Can Describe Chiral Topological States_, Phys. Rev. Lett. **111**, 236805 (2013), [arXiv:1308.0316](https://arxiv.org/abs/1308.0316).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, _Symmetries and boundary theories for chiral Projected Entangled Pair States_, Phys. Rev. B **90**, 115133 (2014), [arXiv:1405.0447](https://arxiv.org/abs/1405.0447).

~~~sh
python benchmarks/gfpeps/reproduce_gfpeps.py --stage run --workers 4  # 69 runs, 20 minutes of computation
python benchmarks/gfpeps/reproduce_gfpeps.py --stage collect          # the tables and the figures, 80 seconds
python benchmarks/gfpeps/reproduce_gfpeps.py --stage plot             # only the figures
~~~

[`fig1_kraus_0904_gfpeps.pdf`](fig1_kraus_0904_gfpeps.pdf), [`fig2_wahl_1308_chiral.pdf`](fig2_wahl_1308_chiral.pdf) and [`fig3_wahl_1405_boundary.pdf`](fig3_wahl_1405_boundary.pdf) show the figures of the three papers. [`digitize_gfpeps.py`](digitize_gfpeps.py) reads the published values from the figure files in the arXiv sources into [`published.csv`](published.csv). Their distances from ours, in units of the width and the height of the published frames ([`agreement.csv`](agreement.csv)):

| Figure | Quantity | Points | rms | Largest |
|---|---|---:|---:|---:|
| (1) 3(b) | correlations of the critical state | 60 | 0.0003 | 0.0006 |
| (1) 3(b) | their asymptotic law | 3,948 | 0.0002 | 0.0006 |
| (2) 3(a) | distance, entropy and Hall error of the fits | 12 | 0.10 | 0.27 |
| (2) 3(b) | Hall conductivity | 66 | 0.003 | 0.014 |
| (2) 3(c) | free energy | 32 | 0.012 | 0.044 |
| (2) 3(d) | ground-state energy | 11 | 0.0005 | 0.0013 |
| (3) 2 | correlations, for the markers that stand apart | 30 | 0.0002 | 0.0004 |
| (3) 5 | gap with random potentials, means of the samples | 10 | 0.008 | 0.021 |
| (3) 7, 12 (top), 13 | bands of the edge | 7,971 | 0.0003 | 0.013 |
| (3) 8, 12 (middle, bottom) | bands of the edge, covariances | 6,276 | 0.0001 | 0.0002 |
| (3) 9, 10 | entropies, hopping amplitudes | 1,855 | 0.0001 | 0.0003 |

In Figs. 7, 12 (top) and 13 only the last one or two points before a pole differ by more than 0.001. The sections below explain the other differences. Below, $\chi$ is the number of virtual Majorana modes per bond.

## Fermionic Projected Entangled Pair States

**Fig. 3(b).** Along four of the six directions, the correlations $p$ or $q$ of the critical state vanish on every second site. The printed abscissa $n_1 = 1, 3, 7, \dots, 1003$ is an index $j$ that skips these sites:

| Curve | Site $(n_1, n_2)$ | Curve | Site $(n_1, n_2)$ |
|---|---|---|---|
| $p$, $n_2 = 1$ | $(2j, 1)$ | $q$, $n_2 = 1$ | $(2j + 1, 1)$ |
| $p$, $n_2 = n_1 + 1$ | $(j + 1, j + 2)$ | $q$, $n_2 = n_1$ | $(j, j)$ |
| $p$, $n_2 = 2 n_1$ | $(2j - 1, 4j - 2)$ | $q$, $n_2 = 2 n_1$ | $(2j, 4j)$ |

At these sites the symbols agree with an infinite lattice, and the lines with the asymptotic law of Appendix B.

**Sign of $B_{2,8}$ in Appendix B.** With the printed $-1/2$ the state is not pure (largest defect 0.5). With $+1/2$ it is pure and gives Eq. (9) ([`check_reproduction.py`](../methods/check_reproduction.py)).

**Two examples that are not in the paper.** A deformation with the parameter $m$ opens a gap, and the correlations decay exponentially ([`kraus_0904_gapped_decay.csv`](kraus_0904_gapped_decay.csv)). The lowest states of a chiral $p$-wave superconductor on 10 × 10 sites have the relative energy errors 0.037, 0.0056 and 0.00008 for $\chi = 1, 2, 3$, all with the Chern number −1 ([`kraus_0904_var_chi.csv`](kraus_0904_var_chi.csv)).

## Projected Entangled-Pair States Can Describe Chiral Topological States

Fig. 3 compares states on 10 × 10 sites with a Chern insulator that has the mass $2 - \cos k_x - \cos k_y - e_S$. Its ground state has the Chern number $C = 0$ for $e_S < 0$ and $C = -1$ for $0 < e_S < 2$. Panels (a) to (c) are for $e_S = 1$.

**Fig. 3(a).** The state is fitted to the exact ground state, so that the largest distance $\delta$ of their covariances among all momenta is as small as possible. $S / N^2$ is its entropy per site, and the Hall error is the distance of its Hall conductivity from the quantized value ([`wahl_1308_fits.csv`](wahl_1308_fits.csv)):

| $\chi$ | $\delta$, published | $\delta$, ours | $S / N^2$, published | $S / N^2$, ours | Hall error, published | Hall error, ours |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.796 | 0.787 | 0.617 | 0.607 | 0.174 | 0.205 |
| 4 | 0.0890 | 0.0779 | 0.066 | 0.014 | 0.019 | 0.009 |
| 6 | 0.0123 | 0.0109 | 0.020 | 0.013 | 0.0028 | 0.0017 |
| 8 | 0.0015 | 0.0008 | 0.0022 | 0.0001 | 0.0001 | 0.00001 |

At $\chi = 2$ there is a second minimum with $\delta = 0.793$, $S / N^2 = 0.606$ and the Hall error 0.173, which is closer to the published point. The fits with $\chi = 6$ and 8 ended before the gradient reached the tolerance, so the smallest distances may be lower still.

**Fig. 3(b, c).** The temperatures $T = 0, 0.1, 0.15, \dots, 1, 1.1, 1.5, \dots, 200$ follow from the published entropies. Up to $T = 0.9$ the published states agree with ours, which are the states of lowest free energy from 16 random starts. At higher temperatures ours have lower free energies: at $T = 1.5$ the relative error of the free energy is 0.0005 instead of 0.0027. There the published Hall conductivity lies 4% below the exact one, ours 0.4% above it ([`wahl_1308_thermal.csv`](wahl_1308_thermal.csv)).

**Fig. 3(d).** The published energies at $\chi = 2$ are those of our lowest states that have the Chern number of the exact ground state. But the state with $C = -1$ has the lower energy for all calculated values from $e_S = -1.4$ to 1: at $e_S = -1$ the relative errors are 0.0236 for $C = -1$ and 0.0272 for $C = 0$. The lowest state changes its Chern number between $e_S = -1.6$ and $-1.4$ ([`wahl_1308_ground_states.csv`](wahl_1308_ground_states.csv)).

**Fig. 2 is not reproduced.** The published values are not the trace norms that the caption names, and we do not know which quantity they show ([`check_wahl_fig2.py`](check_wahl_fig2.py)):

- Along an axis they are 15 times larger than the calculated ones at 10 steps and 400 times larger at 100 steps.
- Both published curves begin at the same value, so the first point probably belongs to $r = 0$. Counted from there, the values fall like $r^{-1.5}$ along an axis and like $r^{-2.5}$ along the diagonal, the calculated ones like $r^{-3}$ along both.
- The inset shows the parent Hamiltonian of the polynomial in version 1 of the paper, not of that in version 3.

## Symmetries and boundary theories for chiral PEPS

**Fig. 2.** The markers show the Frobenius norms of the correlations times $N^2$, not the trace norms, and they stand at $r + 1$ instead of $r$. The norms fall like $r^{-3.00}$ along an axis and like $r^{-3.05}$ along the diagonal between 10 and 500 steps (printed: $r^{-3.05}$).

**Fig. 5.** The figure file contains 225 samples of every size, except 223 for $N_v = 60$. Their means agree with ours within the statistical errors. The fit of $a e^{-b N_v} + c$ gives $a = 0.101$, $b = 0.033$, $c = 1.204$ for the published samples, as printed, and 0.112, 0.040, 1.207 for ours ([`wahl_1405_fits.json`](wahl_1405_fits.json)).

**Fig. 10.** The point at the abscissa $1 + y$ shows the hopping amplitude over the distance $y$, multiplied by the 20,000 sites around the cylinder. The boundary conditions around the cylinder are periodic. Antiperiodic ones would give amplitudes that are up to 6% larger.

**Figs. 3 and 4** are drawn from the parent Hamiltonian and not compared point by point.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/) describes an earlier version of these calculations. It has Fig. 3(b) of the first paper at the printed sites of a finite lattice, a superconductor whose starts had even parity, other fits and fewer temperatures for Fig. 3 of the second paper, and the trace norms at the distance $r$ for Fig. 2 of the third. `kraus_0904_correlations.csv`, `kraus_0904_fock_check.csv`, `wahl_1308_chi_convergence.csv`, `wahl_1308_es_scan.csv` and `timings.json` belong to that version. The comparison with states in Fock space is now a test of the library ([`test_gaussian_peps.py`](../../test/variational/test_gaussian_peps.py)).
