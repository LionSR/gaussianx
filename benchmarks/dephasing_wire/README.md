# Fermions on a ring with one dephased site (arXiv:2004.07797)

P. E. Dolgirev, J. Marino, D. Sels, and E. Demler, _Non-Gaussian correlations imprinted by local dephasing in fermionic wires_, Phys. Rev. B **102**, 100301(R) (2020), [arXiv:2004.07797](https://arxiv.org/abs/2004.07797), study spinless fermions that hop between neighboring sites of a ring with the amplitude $J$. A fluctuating potential acts on site 0. Averaged over the potential, it dephases this site at the rate $\gamma$. The fermions start in the Fermi sea with the momenta $|k| \le \pi/4$, which fills a quarter of the sites. Times are in units of $1/J$ and rates in units of $J$.

- Fig. 2 shows the density $n_x$ at the sites $x$ around the dephased site and the decay of $n_0$ to its value $n_0^\infty$ in the steady state of an infinite chain.
- Fig. 3 shows the fraction $f$ of the fermions that left the Fermi sea, and the density and the local density of states at site 0 in the steady state.
- Fig. 5(a) shows, for three single realizations of the potential, how far $n_0$ is from its average over all realizations. The other panels concern the numbers $N_L$ and $N_R$ of fermions on the five sites to the left and on the five to the right of site 0: their covariance $\Delta_{\mathrm{LR}}$, the variance $\Delta$ of $N_L - N_R$, and the part of $\Delta_{\mathrm{LR}}$ that a Gaussian state with the same two-point function $\langle c_i^\dagger c_j \rangle$ would not have.
- Fig. S3 of the supplement shows, on 20 sites, how averages over realizations converge, and the non-Gaussian part of the density correlations.

~~~sh
python benchmarks/dephasing_wire/reproduce_2004_07797.py                  # compute the 100 runs
python benchmarks/dephasing_wire/reproduce_2004_07797.py --stage collect  # the tables and the figures, 6 seconds
python benchmarks/dephasing_wire/reproduce_2004_07797.py --stage plot     # only the figures
~~~

The 12 rates of Fig. 5 take 25 seconds each on one NVIDIA V100 GPU, and about 6 minutes each on a desktop with 20 cores (extrapolated from the first steps). All other runs take 5 minutes together on the desktop. [`digitize_2004_07797.py`](digitize_2004_07797.py) reads the published curves from the figure files in the arXiv source. Our figures have the layout of the published ones: [2](fig2_lindblad.pdf), [3](fig3_ness.pdf), [5](fig5_sse.pdf) and [S3](figS3_ngmap.pdf). Figs. 1, 4, S1 and S2 are sketches and diagrams.

The tables `fig2.csv`, `fig3.csv`, `fig5.csv` and `figS3.csv` in [`data`](data) hold our curves, and [`published.csv`](data/published.csv) the published ones, both in the coordinates of the panels. The column `curve` gives the time (Fig. 2a), the rate (Figs. 2b, 2c, 3a inset, 3c, 5b), the number of sites (Fig. 3a), the realization (Fig. 5a), the number of realizations (Figs. S3a, S3b) or the site $j$ (Fig. S3c).

## Method

The library module is [`dephasing_wire.py`](../../src/gaussianx/models/dephasing_wire.py).

- **Two-point function** (Figs. 2, 3). Dephasing damps the orbitals of the Fermi sea and releases the missing fermions at site 0. Therefore the density at this site follows from its own past alone, and it fixes the two-point function of the whole ring. `evolve_local_dephasing_momentum_strang` computes 500 sites up to the time 200 with two step sizes in about 3 seconds.
- **Density correlations** (Figs. 5b, 5c, S3). The paper calls the equation for the four-point function a challenge for extended systems and averages over realizations instead. It can be solved for 200 sites. The reduced density matrix of two fermions obeys the master equation of two particles. Of the 200 modes of the ring, only the 101 that are even under $x \to -x$ have an amplitude at site 0, so that the matrix has 5,050 rows. `evolve_local_dephasing_pairs` evolves it. The result has no statistical error.
- **Single realizations** (Figs. 5a, S3a, S3b). `evolve_local_dephasing_sse` evolves the orbitals of one realization and averages over many. The averages over $10^4$, $10^5$ and $10^6$ realizations on 20 sites take less than two minutes in all.

The runs of the first two kinds repeat the calculation with half of the time step and remove the error of second order. [`runs.csv`](data/runs.csv) gives the largest error of the smaller step before this correction, at most $2.1 \cdot 10^{-4}$.

## Differences from the published values

The table gives the differences in the units of the vertical axis or, for Fig. S3(c), of the color bar ([`agreement.csv`](data/agreement.csv)). The published values of Figs. 5(b, c, d) and S3(b, c) are averages over realizations, while ours are exact. These rows therefore contain the statistical error of the published averages.

| Figure | Quantity | Points | Root mean square | Largest | Height of the axis |
|---|---|---:|---:|---:|---:|
| 2(a) | $n_x$ at four times | 484 | $2 \cdot 10^{-6}$ | $5 \cdot 10^{-6}$ | 0.14 |
| | inset, steady state | 159 | $3 \cdot 10^{-7}$ | $5 \cdot 10^{-7}$ | 0.002 |
| 2(b) | $\log(n_0 - n_0^\infty)$, $\gamma = 1$ | 999 | $3 \cdot 10^{-5}$ | $1.5 \cdot 10^{-4}$ | 8 |
| 2(c) | $n_0 - n_0^\infty$, $\gamma = 15$ | 800 | $2 \cdot 10^{-10}$ | $3 \cdot 10^{-10}$ | $4.5 \cdot 10^{-5}$ |
| | inset, logarithm for three rates | 303 | $1.4 \cdot 10^{-5}$ | $4 \cdot 10^{-5}$ | 8 |
| 3(a) | $f$ on 250 and 500 sites | 48 | $2 \cdot 10^{-6}$ | $5 \cdot 10^{-6}$ | 0.24 |
| | $f$ on 1000 sites | 24 | $2.4 \cdot 10^{-4}$ | $2.4 \cdot 10^{-4}$ | 0.24 |
| | inset, momentum distribution | 516 | 0.0011 | 0.006 | 1.1 |
| 3(b) | $n_0$ on the ring and on the infinite chain | 124 | $3 \cdot 10^{-6}$ | $1.5 \cdot 10^{-5}$ | 0.18 |
| 3(c) | local density of states | 1,390 | $2 \cdot 10^{-5}$ | $4 \cdot 10^{-4}$ | 0.72 |
| 5(b) | non-Gaussian share of $\Delta_{\mathrm{LR}}$ | 601 | 0.0013 | 0.0037 | 0.6 |
| 5(c) | $\Delta_{\mathrm{LR}}$ | 12 | $2.4 \cdot 10^{-4}$ | $6 \cdot 10^{-4}$ | 0.08 |
| 5(d) | $\Delta$ | 12 | 0.0011 | 0.0021 | 0.7 |
| | inset, equilibrium | 76 | $4 \cdot 10^{-6}$ | $1.0 \cdot 10^{-5}$ | 0.6 |
| S3(b) | norm for $10^4$, $10^5$, $10^6$ realizations | 243 | $1.3 \cdot 10^{-4}$ | $4.5 \cdot 10^{-4}$ | 0.06 |
| S3(c) | map | 121 | $8 \cdot 10^{-5}$ | $1.6 \cdot 10^{-4}$ | 0.015 |

The 24 circles for 1000 sites in Fig. 3(a) are all shifted by the same distance, so this difference comes from the drawing. The inset of Fig. 3(a) is a bitmap whose pixels have a height of 0.0035. One step of the color map of Fig. S3(c) corresponds to $2.3 \cdot 10^{-4}$, and only the four darkest cells differ by more than half of this, because their value $-0.01505$ lies beyond the end of the color bar. Figs. 5(a) and S3(a) show random numbers, of which only the size can be compared. Their root mean square over time is 0.11 to 0.12 in the published Fig. 5(a) and 0.10 to 0.11 in ours. In Fig. S3(a) it is $1.2 \cdot 10^{-3}$, $3.0 \cdot 10^{-4}$ and $1.0 \cdot 10^{-4}$ for $10^4$, $10^5$ and $10^6$ realizations, and $1.2 \cdot 10^{-3}$, $3.8 \cdot 10^{-4}$ and $1.0 \cdot 10^{-4}$ in ours.

## Settings of the published figures

The agreement in the table needs the following settings, which we inferred from the figure files.

- **Fig. 3(a) belongs to the time $0.478 N / J$.** The text and the caption give $N / 2 v_m = 0.25 N / J$, with the largest velocity $v_m = 2J$. At the stated time, $f$ is about half as large: at $\gamma = 2J$ it is 0.084, 0.080 and 0.078 for 250, 500 and 1000 sites, while the published 0.153, 0.149 and 0.147 agree with the later time. This is shortly before $0.5 N / J$, when the density fronts have gone around the ring and are back at site 0. The inset belongs to $\gamma = J$, 500 sites and the time 239. The caption calls $f$ the fraction of fermions left inside the Fermi sea. The figure shows the fraction that left it, as the text says.
- **Fig. 2 belongs to 500 sites and 125 fermions.** The paper does not state the size. The published fit in Fig. 2(c) tends to a density $3.7 \cdot 10^{-6}$ below $n_0^\infty$, because the ring is finite. This offset depends strongly on the size, because the Fermi sea with all momenta $|k| \le \pi/4$ does not fill exactly a quarter of every ring. At $\gamma = 15 J$ and the times of Fig. 3(a), the density at site 0 minus $n_0^\infty$ is $+2.1 \cdot 10^{-3}$ on 250 sites (63 fermions), $-3.0 \cdot 10^{-6}$ on 500 sites and $+1.1 \cdot 10^{-3}$ on 1000 sites (251 fermions). The column `excess` of [`runs.csv`](data/runs.csv) gives this difference for every ring.
- **Fig. 3(b)** shows $n_0$ on 500 sites at the time 200.
- **Figs. 5(b, c, d)** belong to 200 sites, the size that the paper gives for Fig. 5(a). The averages of Figs. 5(c, d) run over the times from 30 to 90, as the text says.
- **Fig. 5(d).** The dashed line is $\Delta$ in the initial state, 0.8488. The inset keeps the density at 1/4 at all temperatures.
- **Fig. S3(b)** shows the spectral norm, the largest singular value, of the matrix with the 11 sites $|x| \le 5$. The supplement states these sites, but not the norm.

## The variance $\Delta$ has no non-Gaussian part

Dephasing at site 0 acts only on the modes that are even under $x \to -x$. The odd modes keep their initial Gaussian state and stay uncorrelated with the even ones. Every term of $N_L - N_R$ moves a fermion between an even and an odd mode. Therefore $\Delta = \langle (N_L - N_R)^2 \rangle$ contains only products of one two-point function of the even modes and one of the odd modes. It follows exactly from $\langle c_i^\dagger c_j \rangle$, so that the closed equation for this two-point function, Eq. (3) of the paper, gives Fig. 5(d) without an average over realizations. The four-point equation on 12 sites at $\gamma = J$, which does not use this symmetry, confirms it: the elements of the non-Gaussian part of $\langle n_i n_j \rangle$ reach 0.028, and their contribution to $\Delta$ is zero up to rounding. In contrast, the non-Gaussian share of $\Delta_{\mathrm{LR}}$ in the steady state grows from 23% at $\gamma = 0.25 J$ to 48% at $5 J$.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/dolgirev_2020_dephasing/) describes an earlier calculation. It uses other sizes and times in Figs. 2, 3 and 5 and asks three questions, on the time of Fig. 3(a), the size in Fig. 2(c) and the norm in Fig. S3(b), which the settings above answer. Its pictures belong to that calculation, and so do [`fig_exact_fock_and_diffusive.pdf`](fig_exact_fock_and_diffusive.pdf) and [`diffusive_wire_ness.csv`](diffusive_wire_ness.csv), for a wire of four sites and for wires with a particle reservoir at each end. These two are not in the paper, and the script above no longer computes them. [`test_open_non_gaussianity.py`](../../test/variational/test_open_non_gaussianity.py) checks both cases.
